//! Solid meshing.
//!
//! * Tetrahedra: a Kuhn lattice (6 tetrahedra per cube) of spacing `size`, offset by irrational
//!   fractions of `size` so its planes do not coincide with faces of the part, is refined by
//!   Rivara longest-edge bisection (LEPP, always conforming) wherever the size field
//!   `h(x) = min(size, min_size + (growth − 1)·d(x))` is smaller than the element, with `d` the
//!   distance to the boundary. The lattice is then fitted to the surface by isosurface stuffing
//!   (Labelle & Shewchuk 2007): vertices close to the surface move onto it, the tetrahedra still
//!   crossing it are cut along it, so every boundary vertex lies on the exact surface. Sharp
//!   edges and corners of the solid are recovered until no boundary face spans two surface
//!   patches (box faces, cylinder sides and caps, ...): boundary vertices move onto them, mesh
//!   edges across them are removed (boundary edge flips) or split on them, and faces cutting a
//!   corner off are split at the corner. Edges much shorter than their surroundings are
//!   collapsed, and the elements are improved by smoothing (interior vertices freely, boundary
//!   vertices within their patch or along their edge); no operation may lower the worst
//!   adjacent element quality below a small bound.
//! * Hexahedra (uniform, size `size`): a core of grid cells well inside the solid and a boundary
//!   layer to the surface (pillowing). The surface faces are labelled with the surface patch they
//!   lie on, charts whose staircase outline would put three corners of a face on one edge curve
//!   get a sheet of hexahedra under them, surface nodes go onto their patch, edge curve or corner,
//!   and the layer is relaxed by a regularized untangling and smoothing of the corner and Gauss
//!   point Jacobians (see `hex_pillow`). A part that is a single
//!   unrotated box gets an exact structured grid.
//! * Quadratic elements add mid-edge nodes. On the boundary they are placed on the patches shared
//!   by both end nodes (on the curve for an edge along an edge of the solid); an edge whose
//!   curving would nearly fold an element (det J < 2 % at a node or, for hexahedra, at a Gauss
//!   point) stays straight and is reported.

use super::geom::{Aabb, MultiDomain, SdfEval, Solid, V3, add, cross, dist, dot, norm, scale, sub, unit};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape, tet_volume};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// Compact decimal / scientific formatter for mesh warning diagnostics.
fn fmt_num(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.4e}")
    } else {
        let s = format!("{v:.6}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        s.to_string()
    }
}

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    // imported volume mesh replaces the mesher
    if let Some(f) = part.features.iter().find(|f| matches!(f.shape, Shape::VolumeMesh { .. })) {
        let Shape::VolumeMesh { path, scale: sc, offset } = &f.shape else { unreachable!() };
        if path.is_empty() {
            return Err("choose a volume mesh file (.msh, .inp, .node/.ele)".into());
        }
        let mut m = super::io::read_volume_mesh(path)?;
        for n in m.nodes.iter_mut() {
            *n = add(scale(*n, *sc), *offset);
        }
        return convert(m, p.shape);
    }
    let hex = p.shape.linear() == ElemShape::Hex8;
    // the mesh follows the surface patches of an import (B-rep faces, groups, smooth regions), so
    // that its sharp edges and corners are kept like those of a box
    let h = if hex { p.size } else { p.min_size.min(p.size) };
    let solid = Solid::with_import_patches(&part.features, h)?;
    match mesh_solid(&solid, p, hex) {
        // patches that the tetrahedral mesher cannot follow: the surface as a whole
        Err(e) if !hex && e != super::CANCELLED && solid.n_patches() > 1 => {
            let whole = Solid::new(&part.features)?;
            if whole.n_patches() == solid.n_patches() { Err(e) } else { mesh_solid(&whole, p, hex) }
        }
        r => r,
    }
}

fn mesh_solid(solid: &Solid, p: &MeshParams, hex: bool) -> Result<Mesh, String> {
    let build = |p: &MeshParams, sources: &[(V3, f64)]| -> Result<Mesh, String> {
        let mut m = if hex { hex_mesh(solid, p)? } else { tet_mesh_with_sources(solid, p, sources)? };
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        m.to_quadratic(p.shape, &|_| None);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        place_mid_nodes(&mut m, solid);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        m.finalize();
        Ok(m)
    };
    // A boundary that is too coarse for the geometry (small holes, thin walls, sharp curvature)
    // leaves surface nodes off the true surface: a jagged, spiky boundary. Tetrahedral meshes are
    // first refined locally around the offending spots via point sources (`tet_mesh_with_sources`),
    // avoiding global element-count explosions; global `min_size` halving is used only as a
    // fallback when the problem covers a large fraction of the boundary or localized refinement
    // cannot shrink it.
    let mut pp = *p;
    let mut sources: Vec<(V3, f64)> = Vec::new();
    let mut m = build(&pp, &sources)?;
    if super::cancelled() {
        return Err(super::CANCELLED.into());
    }
    let (mut q, mut spots) = jaggedness_with_pts(&m, solid);
    if super::cancelled() {
        return Err(super::CANCELLED.into());
    }
    let mut last = m.elems.len();
    let first_min = p.min_size.min(p.size);
    let min_src_h = (first_min * 0.125).max(pp.size * 0.04);
    let mut tries = 0;
    let mut trial = pp;
    let mut used_min = first_min;
    let mut used_local = 0usize;
    let mut used_local_h = first_min;
    let mut prev_local_ok = true;
    let refine = |q: &Jaggedness, m: &Mesh| {
        q.frac > JAGGED_FRACTION || q.missed > 0 || (q.spanning > 0 && m.elems.len() < 40_000)
    };
    while !hex && refine(&q, &m) && tries < 6 && m.elems.len() < 150_000 {
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let localized = prev_local_ok
            && !spots.is_empty()
            && spots.len() <= 250
            && (q.boundary == 0 || spots.len() * 4 <= q.boundary);
        let mut trial_sources = sources.clone();
        let mut trial_p = trial;
        if localized {
            if last > 120_000 {
                break;
            }
            let mut tightened = 0usize;
            for &(pt, h_loc) in &spots {
                let target_h = (0.5 * h_loc).max(min_src_h);
                if let Some(existing) =
                    trial_sources.iter_mut().find(|(sp, sh)| dist(*sp, pt) < 0.5 * sh.min(target_h))
                {
                    if target_h < existing.1 * 0.95 {
                        existing.1 = target_h;
                        tightened += 1;
                    }
                } else if trial_sources.len() < 256 {
                    trial_sources.push((pt, target_h));
                    tightened += 1;
                }
            }
            if tightened == 0 {
                prev_local_ok = false;
                continue;
            }
        } else {
            if last > 25_000 {
                break;
            }
            trial_p.min_size = trial_p.min_size.min(trial_p.size) * 0.5;
        }
        // too many elements: keep the best mesh so far (reported below if still jagged)
        let m2 = match build(&trial_p, &trial_sources) {
            Ok(m2) => m2,
            Err(e) if e == super::CANCELLED => return Err(e),
            Err(_) => break,
        };
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let (q2, spots2) = jaggedness_with_pts(&m2, solid);
        last = m2.elems.len();
        if std::env::var("OMP_MESH_VERBOSE").is_ok() {
            eprintln!(
                "mesh refinement ({}): min size {}, {} sources → jagged {:.4} ({} of {} outside, {} missed, {} spanning, {} elements)",
                if localized { "local" } else { "global" },
                trial_p.min_size,
                trial_sources.len(),
                q2.frac,
                q2.outside,
                q2.jagged,
                q2.missed,
                q2.spanning,
                m2.elems.len()
            );
        }
        // worth its extra elements only if it clearly improves the boundary
        let (lost, lost2) = (q.missed + q.spanning, q2.missed + q2.spanning);
        if lost2 < lost || (lost2 == lost && q2.frac < 0.7 * q.frac) {
            tries += 1;
            m = m2;
            q = q2;
            spots = spots2;
            trial = trial_p;
            sources = trial_sources;
            used_min = trial.min_size;
            if localized {
                used_local = sources.len();
                used_local_h = sources.iter().map(|s| s.1).fold(used_local_h, f64::min);
            }
            prev_local_ok = true;
        } else if localized {
            prev_local_ok = false;
        } else {
            tries += 1;
            trial = trial_p;
            sources = trial_sources;
        }
    }
    pp.min_size = used_min;
    if used_min < first_min {
        m.warnings.push(format!(
            "the boundary was refined automatically to follow the geometry: minimum element size {} → {} (set the minimum size to keep this mesh without the extra passes)",
            fmt_num(first_min),
            fmt_num(pp.min_size)
        ));
    } else if used_local > 0 {
        m.warnings.push(format!(
            "the boundary was refined locally near {} geometric feature(s) (local target size {} → {})",
            used_local,
            fmt_num(first_min),
            fmt_num(used_local_h)
        ));
    }
    if q.bad() {
        let at = q
            .worst
            .map(|w| format!(" (worst near ({}, {}, {}))", fmt_num(w[0]), fmt_num(w[1]), fmt_num(w[2])))
            .unwrap_or_default();
        let suggest = fmt_num(pp.min_size.min(pp.size) * 0.4);
        let mut what: Vec<String> = vec![];
        if q.jagged > 0 {
            what.push(format!(
                "{} of {} surface nodes and faces lie off the true surface by up to {:.0} % of the local element size",
                q.jagged,
                q.boundary,
                100.0 * q.max_dev
            ));
        }
        if q.missed > 0 {
            what.push(format!(
                "{} parts of the surface have no mesh boundary near them (a hole or gap narrower than the elements)",
                q.missed
            ));
        }
        if q.spanning > 0 {
            what.push(format!("{} boundary faces cut across a sharp edge of the solid", q.spanning));
        }
        if q.missed == 0 && q.frac <= JAGGED_FRACTION && q.jagged <= q.spanning {
            // the shape is right; a few faces take a short cut
            m.warnings.push(format!(
                "{} of {} boundary faces cut across a sharp edge of the solid{at}",
                q.spanning, q.boundary
            ));
        } else {
            m.warnings.push(format!(
            "jagged boundary{at}: {}. The elements are too large for small features of the geometry (holes, fillets, thin walls, edges meeting at a small angle). {}",
            what.join("; "),
            if hex { format!("Hexahedra are uniform: reduce the element size (e.g. ≤ {}) or use tetrahedra, which refine towards the boundary.", fmt_num(pp.size * 0.4)) } else { format!("Reduce the minimum size (e.g. ≤ {suggest}) and the growth rate, or the element size.") }
        ));
        }
    }
    m.jagged = q.frac;
    if !q.face_patch.is_empty() {
        m.face_patch = q.face_patch.clone();
    }
    if m.elem_region.len() != m.elems.len() {
        m.elem_region = vec![0; m.elems.len()];
    }
    Ok(m)
}

/// Fraction of surface nodes (tetrahedra: and faces) off the surface above which a mesh counts
/// as jagged.
pub const JAGGED_FRACTION: f64 = 0.04;

/// How far the mesh boundary is from the true surface.
#[derive(Clone, Debug, Default)]
pub struct Jaggedness {
    /// surface nodes, and those off the surface: outside by more than 20 % of their local element
    /// size (spikes) or inside by more than 50 % (notches)
    pub boundary: usize,
    pub jagged: usize,
    pub frac: f64,
    /// jagged nodes outside the solid (spikes; the others are inside: voids or steps)
    pub outside: usize,
    /// largest distance / local element size
    pub max_dev: f64,
    pub worst: Option<V3>,
    /// tetrahedra: points of the true surface with no boundary node within about one element
    /// size (features narrower than the elements, missing from the mesh)
    pub missed: usize,
    /// boundary faces cutting across a sharp edge of the solid (on no single surface patch; faces
    /// across a tangent junction, a round meeting a plane, are on the patch they follow)
    pub spanning: usize,
    /// surface patch of each boundary face (`Mesh::face_patch`)
    pub face_patch: Vec<u32>,
}

impl Jaggedness {
    /// Too far from the true geometry (refined automatically, or reported).
    pub fn bad(&self) -> bool {
        self.frac > JAGGED_FRACTION || self.missed > 0 || self.spanning > 0
    }
}

/// Distance of the boundary nodes (tetrahedra: also of the boundary faces, and elements over
/// voids) from the true surface, relative to the local element size.
pub fn jaggedness(m: &Mesh, solid: &Solid) -> Jaggedness {
    jaggedness_with_pts(m, solid).0
}

/// Computes boundary jaggedness metrics and a deduplicated list of `(point, target_h)` spots
/// where localized refinement resolves missed features, curved chord errors, or spanning faces.
fn jaggedness_with_pts(m: &Mesh, solid: &Solid) -> (Jaggedness, Vec<(V3, f64)>) {
    let corners = match m.shape.linear() {
        ElemShape::Hex8 => 8,
        _ => 4,
    };
    let mut hloc = vec![f64::INFINITY; m.nodes.len()];
    for e in &m.elems {
        let c = &e[..corners.min(e.len())];
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                let l = dist(m.nodes[c[i] as usize], m.nodes[c[j] as usize]);
                hloc[c[i] as usize] = hloc[c[i] as usize].min(l);
                hloc[c[j] as usize] = hloc[c[j] as usize].min(l);
            }
        }
    }
    let mut q = Jaggedness::default();
    let mut raw_spots: Vec<(V3, f64)> = Vec::new();
    let bnodes: Vec<usize> =
        (0..m.boundary.len()).filter(|&i| m.boundary[i] && hloc[i].is_finite()).collect();
    let node_res: Vec<(bool, bool, f64)> = par_map(bnodes.len(), |idx| {
        let i = bnodes[idx];
        let sd = solid.sdf(m.nodes[i]);
        let dev = sd.abs() / hloc[i];
        let is_jagged = (sd > 0.0 && dev > 0.2) || (sd < 0.0 && dev > 0.5);
        (is_jagged, sd > 0.0, dev)
    });
    for (&i, (is_jagged, is_out, dev)) in bnodes.iter().zip(node_res) {
        q.boundary += 1;
        // spikes: nodes outside the solid; notches: nodes deep inside (shallow steps at concave
        // edges between primitives are the normal approximation error of the lattice mesher)
        if is_jagged {
            q.jagged += 1;
            if is_out {
                q.outside += 1;
            }
            raw_spots.push((m.nodes[i], hloc[i]));
        }
        if dev > q.max_dev {
            q.max_dev = dev;
            q.worst = Some(m.nodes[i]);
        }
    }
    let mean_h = m.mean_edge().max(1e-12);
    let pm = PatchMap::build(solid, mean_h);
    // every boundary face on one surface patch (not across a sharp edge)
    let (fp, spanning, at) = face_patches_pm(m, solid, &pm);
    q.face_patch = fp;
    q.spanning = spanning;
    if spanning > 0 && q.max_dev < 1.0 {
        q.max_dev = 1.0;
        q.worst = at;
    }
    if corners == 4 {
        // tetrahedra: the boundary nodes lie on the surface, but faces far from it (chords of a
        // curvature too strong for the element size, faces bridging a narrow gap) and elements
        // covering a void (a hole narrower than the elements) show an unresolved geometry
        let size = |c: &[u32]| {
            let mut s = 0.0;
            let mut n = 0;
            for i in 0..c.len() {
                for j in i + 1..c.len() {
                    s += dist(m.nodes[c[i] as usize], m.nodes[c[j] as usize]);
                    n += 1;
                }
            }
            s / n as f64
        };
        let centroid =
            |c: &[u32]| scale(c.iter().fold([0.0; 3], |a, k| add(a, m.nodes[*k as usize])), 1.0 / c.len() as f64);
        let face_res: Vec<(V3, f64, f64, bool)> = par_map(m.bfaces.len(), |fi| {
            let c = &m.bfaces[fi].nodes[..3];
            let x = centroid(c);
            let fsz = size(c);
            let dev = solid.sdf(x).abs() / fsz;
            let span = q.face_patch.get(fi).copied() == Some(u32::MAX);
            (x, fsz, dev, span)
        });
        for (x, fsz, dev, span) in face_res {
            q.boundary += 1;
            if dev > 0.1 {
                q.jagged += 1;
                raw_spots.push((x, fsz));
            } else if span {
                raw_spots.push((x, fsz));
            }
            if dev > q.max_dev {
                q.max_dev = dev;
                q.worst = Some(x);
            }
        }
        // BVH over boundary triangles replaces the unbounded (-n..=n)^3 grid scan on graded meshes.
        let btris: Vec<[u32; 3]> = m.bfaces.iter().map(|f| [f.nodes[0], f.nodes[1], f.nodes[2]]).collect();
        let diag = {
            let bb = m.bbox();
            if bb.is_valid() { bb.diag() } else { mean_h }
        };
        let bvh = super::geom::Bvh::build(&m.nodes, &btris, (0..btris.len() as u32).collect(), diag);
        let near = |x: V3, r: f64| -> bool {
            let mut hit = false;
            bvh.near(&m.nodes, &btris, x, r, &mut |_fi| {
                hit = true;
            });
            hit
        };
        let elem_res: Vec<(Option<(V3, f64, f64)>, Option<(V3, f64)>)> = par_map(m.elems.len(), |ei| {
            let c = &m.elems[ei][..4];
            let x = centroid(c);
            let l = size(c);
            let sd = solid.sdf(x);
            let out_spot = if sd > 0.1 * l { Some((x, l, sd / l)) } else { None };
            let mut miss_spot = None;
            if sd.abs() < l {
                let p = solid.project(x, l);
                // a point of the surface that bounds the solid (outside on one side, inside on the
                // other), not of a face buried in it: two primitives that meet face to face, like a
                // boss on a flange, have a zero of the distance on their common face
                if solid.sdf(p).abs() < 1e-6 * l && !near(p, 0.25 * l) {
                    let n = unit(solid.grad(p, 1e-3 * l));
                    let bounds = (solid.sdf(add(p, scale(n, 0.05 * l))) > 0.0)
                        != (solid.sdf(sub(p, scale(n, 0.05 * l))) > 0.0);
                    if bounds {
                        miss_spot = Some((p, 0.7 * l));
                    }
                }
            }
            (out_spot, miss_spot)
        });
        for (out_spot, miss_spot) in elem_res {
            if let Some((x, l, dev)) = out_spot {
                q.jagged += 1;
                q.outside += 1;
                raw_spots.push((x, l));
                if dev > q.max_dev {
                    q.max_dev = dev;
                    q.worst = Some(x);
                }
            }
            if let Some((p, hp)) = miss_spot {
                q.missed += 1;
                raw_spots.push((p, hp));
                if q.max_dev < 1.0 {
                    q.max_dev = 1.0;
                    q.worst = Some(p);
                }
            }
        }
    }
    q.frac = q.jagged as f64 / q.boundary.max(1) as f64;
    // Deduplicate refinement spots on a coarse spatial grid to keep localized source sets compact.
    let cell = (0.5 * mean_h).max(1e-12);
    let mut grid: HashMap<[i64; 3], (V3, f64)> = HashMap::new();
    for (pt, h_local) in raw_spots {
        let k = pt.map(|c| (c / cell).floor() as i64);
        grid.entry(k)
            .and_modify(|e| {
                if h_local < e.1 {
                    *e = (pt, h_local);
                }
            })
            .or_insert((pt, h_local));
    }
    let mut keys: Vec<[i64; 3]> = grid.keys().copied().collect();
    keys.sort_unstable();
    let spots: Vec<(V3, f64)> = keys.into_iter().map(|k| grid[&k]).collect();
    (q, spots)
}

/// Surface patch of every boundary face of a solid mesh (`u32::MAX` for a face that cuts across a
/// sharp edge of the solid or has a corner off the surface), the number of such faces and the
/// centre of one of them. A face whose corners share no patch but which follows the patches at
/// each corner within 15° (the tangent junction of a round and a plane) is on the patch closest
/// to its own orientation.
#[cfg(test)]
pub(crate) fn face_patches(m: &Mesh, solid: &Solid) -> (Vec<u32>, usize, Option<V3>) {
    let pm = PatchMap::build(solid, m.mean_edge().max(1e-12));
    face_patches_pm(m, solid, &pm)
}

fn face_patches_pm(m: &Mesh, solid: &Solid, pm: &PatchMap) -> (Vec<u32>, usize, Option<V3>) {
    let nc = if m.shape.linear() == ElemShape::Hex8 { 4 } else { 3 };
    // Compute local edge scale and canonical patch sets once per unique boundary vertex in parallel.
    let mut vh = vec![0.0f64; m.nodes.len()];
    let mut vc = vec![0u32; m.nodes.len()];
    for f in &m.bfaces {
        let c = &f.nodes[..nc];
        let p: [V3; 4] = std::array::from_fn(|i| m.nodes[c[i.min(nc - 1)] as usize]);
        let h = (0..nc).map(|i| dist(p[i], p[(i + 1) % nc])).sum::<f64>() / nc as f64;
        for &k in c {
            vh[k as usize] += h;
            vc[k as usize] += 1;
        }
    }
    let bverts: Vec<u32> = (0..m.nodes.len() as u32).filter(|&k| vc[k as usize] > 0).collect();
    let vpatches: Vec<Vec<u16>> = par_map(bverts.len(), |idx| {
        let k = bverts[idx] as usize;
        bpatches_pm(solid, pm, m.nodes[k], vh[k] / vc[k] as f64)
    });
    let mut vpos = vec![u32::MAX; m.nodes.len()];
    for (idx, &k) in bverts.iter().enumerate() {
        vpos[k as usize] = idx as u32;
    }
    let cos = 15f64.to_radians().cos();
    let res: Vec<(u32, V3)> = par_map(m.bfaces.len(), |fi| {
        let c = &m.bfaces[fi].nodes[..nc];
        let p: [V3; 4] = std::array::from_fn(|i| m.nodes[c[i.min(nc - 1)] as usize]);
        let h = (0..nc).map(|i| dist(p[i], p[(i + 1) % nc])).sum::<f64>() / nc as f64;
        let sets: [&[u16]; 4] = std::array::from_fn(|i| vpatches[vpos[c[i.min(nc - 1)] as usize] as usize].as_slice());
        let cen = scale((0..nc).fold([0.0; 3], |a, i| add(a, p[i])), 1.0 / nc as f64);
        let nf = unit(if nc == 3 {
            cross(sub(p[1], p[0]), sub(p[2], p[0]))
        } else {
            cross(sub(p[2], p[0]), sub(p[3], p[1]))
        });
        let align = |k: u16, x: V3| {
            let a = dot(solid.patch_normal(k as usize, x, 1e-7 * h), nf).abs();
            if a.is_finite() { a } else { 0.0 }
        };
        let pick = |cands: &[u16]| {
            cands
                .iter()
                .copied()
                .max_by(|a, b| align(*a, cen).partial_cmp(&align(*b, cen)).unwrap_or(std::cmp::Ordering::Equal))
        };
        let mut shared = sets[0].to_vec();
        for s in &sets[1..nc] {
            shared.retain(|x| s.contains(x));
        }
        let k = if !shared.is_empty() {
            pick(&shared)
        } else if (0..nc).all(|i| sets[i].iter().any(|k| align(*k, p[i]) > cos)) {
            let mut all = sets[0].to_vec();
            for s in &sets[1..nc] {
                all = union_of(&all, s);
            }
            pick(&all)
        } else {
            None
        };
        (k.map_or(u32::MAX, |id| id as u32), cen)
    });
    let mut out = Vec::with_capacity(res.len());
    let (mut bad, mut worst) = (0, None);
    for (id, cen) in res {
        out.push(id);
        if id == u32::MAX {
            bad += 1;
            worst = Some(cen);
        }
    }
    (out, bad, worst)
}

/// Converts an imported mesh to the requested element shape where possible.
fn convert(mut m: Mesh, target: ElemShape) -> Result<Mesh, String> {
    if m.shape.dim() != 3 {
        return Err(format!("the imported mesh contains {:?} elements, not solid elements", m.shape));
    }
    if m.shape.linear() != target.linear() {
        return Err(format!("the imported mesh has {:?} elements but the part uses {:?} elements", m.shape, target));
    }
    if m.shape != target {
        if target == target.linear() {
            // drop mid nodes
            let nc = target.n_nodes();
            for e in m.elems.iter_mut() {
                e.truncate(nc);
            }
            m.shape = target;
            m.compact();
        } else {
            m.to_quadratic(target, &|_| None);
        }
    }
    orient(&mut m);
    m.finalize();
    if m.elem_region.len() != m.elems.len() {
        m.elem_region = vec![0; m.elems.len()];
    }
    Ok(m)
}

/// Makes every element positively oriented.
fn orient(m: &mut Mesh) {
    let lin = m.shape.linear();
    for e in m.elems.iter_mut() {
        let p = |k: usize| m.nodes[e[k] as usize];
        let v = match lin {
            ElemShape::Tet4 => tet_volume(p(0), p(1), p(2), p(3)),
            ElemShape::Hex8 => tet_volume(p(0), p(1), p(3), p(4)),
            _ => 1.0,
        };
        if v < 0.0 {
            match m.shape {
                ElemShape::Tet4 => e.swap(1, 2),
                ElemShape::Tet10 => {
                    // swap corners 1,2: edges 01<->02, 13<->23, 12 stays
                    e.swap(1, 2);
                    e.swap(4, 6);
                    e.swap(8, 9);
                }
                ElemShape::Hex8 => {
                    e.swap(1, 3);
                    e.swap(5, 7);
                }
                ElemShape::Hex20 => {
                    // mirror corner order (0 3 2 1 / 4 7 6 5)
                    let old = e.clone();
                    let corner = [0, 3, 2, 1, 4, 7, 6, 5];
                    for k in 0..8 {
                        e[k] = old[corner[k]];
                    }
                    // new edge k joins mirrored corners: 01→30, 12→23, 23→12, 30→01, 45→74, 56→67,
                    // 67→56, 74→45, 04→04, 15→37, 26→26, 37→15 (old edge indices below)
                    let edge = [3, 2, 1, 0, 7, 6, 5, 4, 8, 11, 10, 9];
                    for k in 0..12 {
                        e[8 + k] = old[8 + edge[k]];
                    }
                }
                _ => {}
            }
        }
    }
}

// ------------------------------------------------------------------ tetrahedra

struct TetMesh {
    v: Vec<V3>,
    t: Vec<[u32; 4]>,
    alive: Vec<bool>,
    edge_tets: HashMap<(u32, u32), Vec<u32>>,
}

fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

impl TetMesh {
    fn add_tet(&mut self, t: [u32; 4]) {
        let id = self.t.len() as u32;
        self.t.push(t);
        self.alive.push(true);
        for e in TET_EDGES {
            self.edge_tets.entry(ek(t[e[0]], t[e[1]])).or_default().push(id);
        }
    }
    fn kill(&mut self, id: u32) {
        self.alive[id as usize] = false;
        let t = self.t[id as usize];
        for e in TET_EDGES {
            if let Some(l) = self.edge_tets.get_mut(&ek(t[e[0]], t[e[1]])) {
                l.retain(|x| *x != id);
            }
        }
    }
    fn longest_with_len(&self, id: u32) -> ((u32, u32), f64) {
        let t = self.t[id as usize];
        let mut best = (f64::NEG_INFINITY, (0, 0));
        for e in TET_EDGES {
            let k = ek(t[e[0]], t[e[1]]);
            let l = dist(self.v[k.0 as usize], self.v[k.1 as usize]);
            // Break ties within 1e-9 relative tolerance by vertex id so congruent lattice edges
            // refine symmetrically instead of following IEEE-754 rounding noise; `refine_edge`
            // breaks any non-transitive cycle via `!stack.contains(&l)`.
            if l > best.0 * (1.0 + 1e-9) || ((l - best.0).abs() <= best.0 * 1e-9 && k > best.1) {
                best = (l, k);
            }
        }
        (best.1, best.0)
    }
    fn longest(&self, id: u32) -> (u32, u32) {
        self.longest_with_len(id).0
    }
    fn centroid(&self, id: u32) -> V3 {
        let t = self.t[id as usize];
        let mut c = [0.0; 3];
        for k in t {
            c = add(c, self.v[k as usize]);
        }
        scale(c, 0.25)
    }
    /// Rivara longest-edge propagation: bisects edge `e0` (and whatever is needed to keep the
    /// mesh conforming with longest-edge bisections only).
    fn refine_edge(&mut self, e0: (u32, u32)) {
        let mut stack = vec![e0];
        let mut guard = 0;
        while let Some(&e) = stack.last() {
            guard += 1;
            if guard > 1_000_000 {
                break;
            }
            let ts: Vec<u32> = self.edge_tets.get(&e).cloned().unwrap_or_default();
            if ts.is_empty() {
                stack.pop();
                continue;
            }
            if let Some(l) = ts.iter().find_map(|&t| {
                let l = self.longest(t);
                (l != e).then_some(l)
            }) {
                if !stack.contains(&l) {
                    stack.push(l);
                    continue;
                }
            }
            // bisect e in every tet around it
            let m = self.v.len() as u32;
            self.v.push(scale(add(self.v[e.0 as usize], self.v[e.1 as usize]), 0.5));
            for t in ts {
                let old = self.t[t as usize];
                self.kill(t);
                let mut a = old;
                let mut b = old;
                for k in 0..4 {
                    if old[k] == e.1 {
                        a[k] = m;
                    }
                    if old[k] == e.0 {
                        b[k] = m;
                    }
                }
                self.add_tet(a);
                self.add_tet(b);
            }
            stack.pop();
        }
    }
}

fn lattice(lo: V3, hi: V3, h: f64, exact: bool) -> ([usize; 3], V3, V3) {
    let mut n = [0usize; 3];
    let mut o = lo;
    let mut d = [h; 3];
    for k in 0..3 {
        let len = hi[k] - lo[k];
        if exact {
            n[k] = ((len / h).round() as usize).max(1);
            d[k] = len / n[k] as f64;
        } else {
            n[k] = ((len / h).ceil() as usize + 2).max(1);
            o[k] = lo[k] - 0.5 * (n[k] as f64 * h - len);
        }
    }
    (n, o, d)
}

/// Canonical equivalence map unifying identical infinite surface patches across primitives of a
/// CSG solid (e.g., coplanar box faces and cylinder caps sharing the same plane and outward
/// orientation, or coaxial cylinders of equal radius). Parallel planes at different offsets,
/// opposing coplanar faces, and bounded curved patches are never merged.
struct PatchMap {
    canon: Vec<u16>,
    identity: bool,
}

impl PatchMap {
    fn identity(np: usize) -> Self {
        let len = np.min(u16::MAX as usize + 1);
        PatchMap { canon: (0..len).map(|i| i as u16).collect(), identity: true }
    }

    fn build(solid: &Solid, h: f64) -> Self {
        let np = solid.n_patches();
        if np <= 1 || np > u16::MAX as usize {
            return Self::identity(np);
        }
        let bb = solid.bbox();
        if !bb.is_valid() {
            return Self::identity(np);
        }
        let diag = bb.diag();
        if !(diag > 0.0) || !diag.is_finite() {
            return Self::identity(np);
        }
        let center = bb.center();
        let h_eff = if h.is_finite() && h > 0.0 { h } else { diag * 0.05 };
        let tol = (1e-4 * h_eff).min(1e-5 * diag).max(1e-12 * diag);
        let eps_n = 1e-7 * diag;
        const COS_TOL: f64 = 1.0 - 1e-4;
        const PROBE_OFFS: [V3; 4] = [
            [0.37, 0.19, 0.53],
            [-0.41, 0.29, 0.17],
            [0.23, -0.47, 0.31],
            [-0.13, -0.33, -0.59],
        ];
        let probes: [V3; 4] = std::array::from_fn(|i| add(center, scale(PROBE_OFFS[i], 0.5 * diag)));

        let mut parent: Vec<usize> = (0..np).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let unite = |parent: &mut [usize], a: usize, b: usize| {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra < rb {
                parent[rb] = ra;
            } else if rb < ra {
                parent[ra] = rb;
            }
        };

        struct PlaneSig {
            id: usize,
            n: V3,
            d_local: f64,
            q: [V3; 4],
        }
        struct CurvedSig {
            id: usize,
            q: [V3; 4],
            n: [V3; 4],
        }
        let mut planar: Vec<PlaneSig> = Vec::new();
        let mut curved: Vec<CurvedSig> = Vec::new();

        for k in 0..np {
            let mut q = [[0.0; 3]; 4];
            let mut n = [[0.0; 3]; 4];
            let mut ok = true;
            for i in 0..4 {
                let Some(qi) = solid.project_patches(&[k as u16], probes[i], diag) else {
                    ok = false;
                    break;
                };
                if solid.patch_value(k, qi).abs() > tol {
                    ok = false;
                    break;
                }
                let ni = solid.patch_normal(k, qi, eps_n);
                if !ni.iter().all(|v| v.is_finite()) || norm(ni) < 0.5 {
                    ok = false;
                    break;
                }
                // Require orthogonal infinite-surface projection so bounded triangle patches
                // (whose closest point clamps to a patch rim) are never unified.
                if norm(cross(sub(probes[i], qi), ni)) > 1e-4 * diag {
                    ok = false;
                    break;
                }
                q[i] = qi;
                n[i] = ni;
            }
            if !ok {
                continue;
            }
            let n0 = n[0];
            let d0 = dot(n0, sub(q[0], center));
            let is_plane = (1..4).all(|i| dot(n[i], n0) > 1.0 - 1e-6 && (dot(n0, sub(q[i], center)) - d0).abs() <= tol);
            if is_plane {
                planar.push(PlaneSig { id: k, n: n0, d_local: d0, q });
            } else if np <= 256 {
                curved.push(CurvedSig { id: k, q, n });
            }
        }

        let same_plane = |a: &PlaneSig, b: &PlaneSig| -> bool {
            dot(a.n, b.n) > COS_TOL
                && (0..4).all(|i| solid.patch_value(b.id, a.q[i]).abs() <= tol)
                && solid.patch_value(a.id, b.q[0]).abs() <= tol
        };

        if planar.len() <= 256 {
            for i in 0..planar.len() {
                for j in (i + 1)..planar.len() {
                    if same_plane(&planar[i], &planar[j]) {
                        unite(&mut parent, planar[i].id, planar[j].id);
                    }
                }
            }
        } else {
            let n_step = 0.02;
            let d_step = (tol * 4.0).max(1e-4 * diag);
            let mut buckets: HashMap<[i64; 4], Vec<usize>> = HashMap::new();
            for (idx, p) in planar.iter().enumerate() {
                let key = [
                    (p.n[0] / n_step).round() as i64,
                    (p.n[1] / n_step).round() as i64,
                    (p.n[2] / n_step).round() as i64,
                    (p.d_local / d_step).round() as i64,
                ];
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            for dd in -1..=1 {
                                if let Some(list) = buckets.get(&[key[0] + dx, key[1] + dy, key[2] + dz, key[3] + dd]) {
                                    for &oi in list {
                                        if same_plane(&planar[oi], p) {
                                            unite(&mut parent, planar[oi].id, p.id);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                buckets.entry(key).or_default().push(idx);
            }
        }

        if curved.len() <= 128 {
            for i in 0..curved.len() {
                for j in (i + 1)..curved.len() {
                    let (a, b) = (&curved[i], &curved[j]);
                    let fwd = (0..4).all(|m| {
                        solid.patch_value(b.id, a.q[m]).abs() <= tol
                            && dot(a.n[m], solid.patch_normal(b.id, a.q[m], eps_n)) > COS_TOL
                    });
                    if fwd
                        && solid.patch_value(a.id, b.q[0]).abs() <= tol
                        && dot(b.n[0], solid.patch_normal(a.id, b.q[0], eps_n)) > COS_TOL
                    {
                        unite(&mut parent, a.id, b.id);
                    }
                }
            }
        }

        let mut canon = Vec::with_capacity(np);
        let mut identity = true;
        for k in 0..np {
            let r = find(&mut parent, k) as u16;
            if r as usize != k {
                identity = false;
            }
            canon.push(r);
        }
        PatchMap { canon, identity }
    }

    #[inline]
    fn canon(&self, p: u16) -> u16 {
        self.canon.get(p as usize).copied().unwrap_or(p)
    }

    /// Canonical patch IDs passing through `p` within `tol`, sorted and deduplicated.
    fn patches_at(&self, solid: &Solid, p: V3, tol: f64) -> Vec<u16> {
        let mut ps = solid.patches_at(p, tol);
        if self.identity || ps.is_empty() {
            return ps;
        }
        for k in &mut ps {
            *k = self.canon(*k);
        }
        ps.sort_unstable();
        ps.dedup();
        ps
    }

    /// True if every canonical patch ID in `ks` is represented among `raw_at`.
    fn contains_all(&self, raw_at: &[u16], ks: &[u16]) -> bool {
        if self.identity {
            ks.iter().all(|k| raw_at.contains(k))
        } else {
            ks.iter().all(|k| raw_at.iter().any(|&r| self.canon(r) == *k))
        }
    }
}

fn tet_mesh(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    tet_mesh_with_sources(solid, p, &[])
}

fn tet_mesh_with_sources(solid: &Solid, p: &MeshParams, sources: &[(V3, f64)]) -> Result<Mesh, String> {
    let bb = solid.bbox();
    if !bb.is_valid() {
        return Err("empty geometry".into());
    }
    let h = p.size;
    let exact = solid.single_box();
    let (lo, hi) = match exact {
        Some(b) => (b.lo, b.hi),
        None => (bb.lo, bb.hi),
    };
    let (mut n, mut o, d) = lattice(lo, hi, h, exact.is_some());
    if exact.is_none() {
        // shift the lattice by irrational fractions of the spacing, so that its planes do not
        // coincide with faces of the part (whole planes of vertices on the surface up to
        // round-off would count as inside or outside at random)
        for (k, f) in [0.2763932, 0.1458980, 0.3819660].into_iter().enumerate() {
            o[k] -= f * h;
            n[k] += 1;
        }
    }
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the part (≈{total} lattice nodes)"));
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut tm = TetMesh { v: vec![[0.0; 3]; total], t: vec![], alive: vec![], edge_tets: HashMap::new() };
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                tm.v[vid(i, j, k) as usize] = [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
            }
        }
    }
    let diag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let ncell = n[0] * n[1] * n[2];
    let keep_cell: Vec<bool> = if exact.is_some() {
        vec![true; ncell]
    } else {
        par_map(ncell, |ci| {
            let k = ci % n[2];
            let j = (ci / n[2]) % n[1];
            let i = ci / (n[1] * n[2]);
            let c = [o[0] + (i as f64 + 0.5) * d[0], o[1] + (j as f64 + 0.5) * d[1], o[2] + (k as f64 + 0.5) * d[2]];
            solid.sdf(c) <= diag
        })
    };
    if super::cancelled() {
        return Err(super::CANCELLED.into());
    }
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if !keep_cell[(i * n[1] + j) * n[2] + k] {
                    continue;
                }
                for pm in perms {
                    let mut cur = [i, j, k];
                    let mut t = [vid(i, j, k), 0, 0, 0];
                    for s in 0..3 {
                        cur[pm[s]] += 1;
                        t[s + 1] = vid(cur[0], cur[1], cur[2]);
                    }
                    tm.add_tet(t);
                }
            }
        }
    }
    // graded refinement towards the boundary (and any localized refinement sources)
    let hmin = p.min_size.clamp(h * 0.02, h);
    let g = p.growth.max(1.0);
    if hmin < h * 0.99 || !sources.is_empty() {
        let gm1 = g - 1.0;
        let gm1_src = if gm1 > 1e-6 { gm1 } else { 0.3 };
        let gm1_src2 = gm1_src * gm1_src;
        let src_info: Vec<(V3, f64, f64)> = sources
            .iter()
            .map(|&(sp, sh)| {
                let r = ((h - sh) / gm1_src).max(0.0);
                (sp, sh, r * r)
            })
            .collect();
        let target = |x: V3, sd: f64| -> f64 {
            let mut t = (hmin + gm1 * sd.abs()).min(h);
            for &(sp, sh, r2_max) in &src_info {
                if sh >= t {
                    continue;
                }
                let dx = x[0] - sp[0];
                let dy = x[1] - sp[1];
                let dz = x[2] - sp[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= r2_max {
                    continue;
                }
                let gap = t - sh;
                if d2 * gm1_src2 < gap * gap {
                    t = sh + gm1_src * d2.sqrt();
                }
            }
            t
        };
        let mut skip = vec![false; tm.t.len()];
        for _pass in 0..12 {
            if super::cancelled() {
                return Err(super::CANCELLED.into());
            }
            skip.resize(tm.t.len(), false);
            let live_ids: Vec<u32> =
                (0..tm.t.len() as u32).filter(|&id| tm.alive[id as usize] && !skip[id as usize]).collect();
            let flags: Vec<(bool, Option<(u32, u32)>)> = par_map(live_ids.len(), |idx| {
                let id = live_ids[idx];
                let (e, l) = tm.longest_with_len(id);
                let c = tm.centroid(id);
                let sd = solid.sdf(c);
                if sd > 2.5 * l {
                    return (true, None);
                }
                if sd > l {
                    return (false, None);
                }
                // Kuhn tets have longest edge √3·h at size h
                if l > 1.8 * target(c, sd) { (false, Some(e)) } else { (false, None) }
            });
            if super::cancelled() {
                return Err(super::CANCELLED.into());
            }
            let mut todo = vec![];
            for (&id, (do_skip, edge)) in live_ids.iter().zip(flags) {
                if do_skip {
                    skip[id as usize] = true;
                } else if let Some(e) = edge {
                    todo.push(e);
                }
            }
            if todo.is_empty() {
                break;
            }
            for (ei, e) in todo.into_iter().enumerate() {
                if ei & 255 == 0 && super::cancelled() {
                    return Err(super::CANCELLED.into());
                }
                tm.refine_edge(e);
                if tm.t.len() > 4_000_000 {
                    return Err("graded mesh too large: increase the minimum size or the growth rate".into());
                }
            }
        }
    }
    // Evaluate SDF in parallel over unique vertices of live tetrahedra, then compact before
    // stuffing so all downstream feature-recovery and smoothing passes use dense Vec indexing.
    let alive: Vec<u32> = (0..tm.t.len() as u32).filter(|i| tm.alive[*i as usize]).collect();
    let mut remap = vec![u32::MAX; tm.v.len()];
    let mut active_old: Vec<u32> = Vec::new();
    for &id in &alive {
        for &k in &tm.t[id as usize] {
            let ku = k as usize;
            if remap[ku] == u32::MAX {
                remap[ku] = active_old.len() as u32;
                active_old.push(k);
            }
        }
    }
    let mut verts: Vec<V3> = active_old.iter().map(|&k| tm.v[k as usize]).collect();
    let mut phi: Vec<f64> = if exact.is_some() {
        vec![-1.0; verts.len()]
    } else {
        par_map(verts.len(), |i| solid.sdf(verts[i]))
    };
    if super::cancelled() {
        return Err(super::CANCELLED.into());
    }
    let mut cand: Vec<[u32; 4]> = vec![];
    for id in alive {
        let mut t = tm.t[id as usize].map(|k| remap[k as usize]);
        if t.iter().any(|&k| phi[k as usize] < 0.0) {
            if tet_volume(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize]) < 0.0
            {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    let tets = if exact.is_some() {
        cand
    } else {
        let pm = PatchMap::build(solid, hmin);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let mut tets = stuff(&mut verts, &cand, &mut phi, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        conform_features(&mut verts, &tets, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        split_feature_edges(&mut verts, &mut tets, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        collapse_short_edges(&verts, &mut tets, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        clean_slivers(&verts, &mut tets, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        smooth(&mut verts, &tets, solid, &pm);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        if tets.iter().any(|t| {
            let p = t.map(|k| verts[k as usize]);
            tet_sliver_score(p[0], p[1], p[2], p[3]) < SLIVER_SCORE_TARGET
        }) {
            collapse_short_edges(&verts, &mut tets, solid, &pm);
            clean_slivers(&verts, &mut tets, solid, &pm);
            smooth(&mut verts, &tets, solid, &pm);
        }
        tets
    };
    let keep: Vec<Vec<u32>> = tets.iter().map(|t| t.to_vec()).collect();
    let mut m = Mesh { nodes: verts, elems: keep, shape: ElemShape::Tet4, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

/// Target combined quality/dihedral score below which a tetrahedron enters sliver cleanup
/// (corresponds to `tet_quality < 0.125` or dihedral angle `< 12°` / `> 168°`).
const SLIVER_SCORE_TARGET: f64 = 0.125;

/// Smallest sine among the six interior dihedral angles of a positively-oriented tetrahedron
/// (penalizes both sharp wedges near 0° and flat slivers/caps near 180°). Returns <= 0 for flat
/// or inverted elements.
fn tet_min_sin_dihedral(a: V3, b: V3, c: V3, d: V3) -> f64 {
    if tet_volume(a, b, c, d) <= 0.0 {
        return -1.0;
    }
    let n = [
        cross(sub(c, a), sub(b, a)),
        cross(sub(d, a), sub(c, a)),
        cross(sub(b, a), sub(d, a)),
        cross(sub(c, b), sub(d, b)),
    ];
    let mut nu = [[0.0; 3]; 4];
    for i in 0..4 {
        let l = norm(n[i]);
        if l <= 1e-300 {
            return 0.0;
        }
        nu[i] = scale(n[i], 1.0 / l);
    }
    let mut max_abs_dot = 0.0f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let cij = dot(nu[i], nu[j]).abs();
            if cij > max_abs_dot {
                max_abs_dot = cij;
            }
        }
    }
    (1.0 - max_abs_dot * max_abs_dot).max(0.0).sqrt()
}

/// Combined mean-ratio and minimum-dihedral score for sliver elimination (`<= 0` for degenerate
/// or inverted elements; `0.125` corresponds roughly to `q = 0.125` or `12°` dihedral angle).
fn tet_sliver_score(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let q = tet_quality(a, b, c, d);
    if q <= 0.0 {
        return q;
    }
    q.min(0.6 * tet_min_sin_dihedral(a, b, c, d))
}

/// Mean-ratio style quality of a tetrahedron: 6√2·V / l_rms³ (1 for the regular tetrahedron,
/// ≤ 0 for a flat or inverted one).
pub fn tet_quality(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let v = tet_volume(a, b, c, d);
    let p = [a, b, c, d];
    let mut s = 0.0;
    for e in TET_EDGES {
        let l = dist(p[e[0]], p[e[1]]);
        s += l * l;
    }
    let lr = (s / 6.0).sqrt();
    if lr <= 0.0 { 0.0 } else { 6.0 * std::f64::consts::SQRT_2 * v / (lr * lr * lr) }
}

/// Cut points closer than this fraction of the edge length to a lattice vertex move the vertex
/// onto the surface instead (no slivers between the cut and the vertex).
const WARP: f64 = 0.3;

/// A vertex is not moved onto the surface if a tetrahedron around it would then have all its
/// vertices on the surface (and be dropped) although its centre lies deeper inside than this
/// fraction of its size (a layer about one lattice cell thick).
const DEPTH: f64 = 0.1;

/// Point where the segment a→b (signed distances fa < 0 < fb or the reverse) crosses the
/// surface (Illinois regula falsi on the exact signed distance).
fn edge_root(solid: &Solid, a: V3, fa: f64, b: V3, fb: f64) -> V3 {
    let l = dist(a, b);
    let at = |t: f64| add(a, scale(sub(b, a), t));
    let (mut t0, mut f0, mut t1, mut f1) = (0.0, fa, 1.0, fb);
    let mut side = 0;
    let mut t = 0.5;
    for _ in 0..80 {
        t = if (f1 - f0).abs() > 0.0 { (t0 * f1 - t1 * f0) / (f1 - f0) } else { 0.5 * (t0 + t1) };
        if !(t > t0 && t < t1) {
            t = 0.5 * (t0 + t1);
        }
        let f = solid.sdf(at(t));
        if f.abs() <= 1e-13 * l || (t1 - t0) <= 1e-14 {
            break;
        }
        if (f < 0.0) == (f0 < 0.0) {
            t0 = t;
            f0 = f;
            if side == 1 {
                f1 *= 0.5;
            }
            side = 1;
        } else {
            t1 = t;
            f1 = f;
            if side == -1 {
                f0 *= 0.5;
            }
            side = -1;
        }
    }
    at(t)
}

/// Centroid of a tetrahedron.
fn tet_centroid(verts: &[V3], t: [u32; 4]) -> V3 {
    scale(
        add(add(verts[t[0] as usize], verts[t[1] as usize]), add(verts[t[2] as usize], verts[t[3] as usize])),
        0.25,
    )
}

/// Detects whether the line segment `a -> b` exits the solid into the exterior across two distinct
/// surface patches (a sharp concave re-entrant corner rather than chord sagitta of a smooth
/// concave bore). Returns `(t_peak, sdf_peak, entry_patches, exit_patches)` when bridging.
fn segment_bridge_info(solid: &Solid, pm: &PatchMap, a: V3, b: V3, h: f64) -> Option<(f64, f64, Vec<u16>, Vec<u16>)> {
    let l = dist(a, b);
    if l <= 1e-12 * h {
        return None;
    }
    let ba = sub(b, a);
    let mut best_t = 0.0;
    let mut best_sd = 0.0;
    for i in 1..8 {
        let t = i as f64 / 8.0;
        let sd = solid.sdf(add(a, scale(ba, t)));
        if sd > best_sd {
            best_sd = sd;
            best_t = t;
        }
    }
    if best_sd <= 1e-3 * l {
        return None;
    }
    let fa = solid.sdf(a);
    let fb = solid.sdf(b);
    let pk = add(a, scale(ba, best_t));
    let pa_s = if fa >= -1e-6 * l { a } else { edge_root(solid, a, fa, pk, best_sd) };
    let pb_s = if fb >= -1e-6 * l { b } else { edge_root(solid, pk, best_sd, b, fb) };
    let p1 = bpatches_pm(solid, pm, pa_s, l);
    let p2 = bpatches_pm(solid, pm, pb_s, l);
    if !p1.is_empty() && !p2.is_empty() && common(&p1, &p2).is_empty() {
        Some((best_t, best_sd, p1, p2))
    } else {
        None
    }
}

/// Isosurface stuffing (after Labelle & Shewchuk, 2007) on the graded lattice: every vertex
/// with a crossing of the surface on one of its edges close to it is moved onto the surface,
/// then the tetrahedra still crossing the surface are cut along it with fixed stencils (quads
/// split along the diagonal through their lowest vertex number, so neighbours conform). Every
/// boundary vertex of the result lies on the surface.
///
/// For multi-patch solids with concave re-entrant junctions, interior `neg-neg` lattice edges
/// that exit the solid across two distinct patches are pre-split directly onto the crease curve
/// (when all resulting tetrahedra keep good quality), and vertex warps that would introduce such
/// a concave bridging edge are refused.
fn stuff(verts: &mut Vec<V3>, tets: &[[u32; 4]], phi: &mut Vec<f64>, solid: &Solid, pm: &PatchMap) -> Vec<[u32; 4]> {
    let mut work: Vec<[u32; 4]> = tets.to_vec();
    let multi_patch = solid.n_patches() > 1;
    if multi_patch {
        for _pass in 0..2 {
            let mut et: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            for (i, t) in work.iter().enumerate() {
                for e in TET_EDGES {
                    et.entry(ek(t[e[0]], t[e[1]])).or_default().push(i);
                }
            }
            let mut edges: Vec<(u32, u32)> = et
                .keys()
                .copied()
                .filter(|&(a, b)| {
                    if phi[a as usize] >= 0.0 || phi[b as usize] >= 0.0 {
                        return false;
                    }
                    let l = dist(verts[a as usize], verts[b as usize]);
                    phi[a as usize] > -l && phi[b as usize] > -l
                })
                .collect();
            edges.sort_unstable();
            let mut touched = vec![false; work.len()];
            let mut splits = 0usize;
            for (a, b) in edges {
                let Some(around) = et.get(&(a, b)) else { continue };
                if around.iter().any(|&ti| touched[ti]) {
                    continue;
                }
                let (pa, pb) = (verts[a as usize], verts[b as usize]);
                let l = dist(pa, pb);
                let Some((best_t, _, p1, p2)) = segment_bridge_info(solid, pm, pa, pb, l) else { continue };
                let pk = add(pa, scale(sub(pb, pa), best_t));
                let mut best_x: Option<(f64, V3)> = None;
                for &ka in &p1 {
                    for &kb in &p2 {
                        let ks = union_of(&[ka], &[kb]);
                        let Some(x) = solid.project_patches(&ks, pk, l) else { continue };
                        let d = dist(x, pk);
                        if d < 0.75 * l && solid.sdf(x).abs() < 1e-6 * l && best_x.is_none_or(|b0| d < b0.0) {
                            best_x = Some((d, x));
                        }
                    }
                }
                let Some((_, x)) = best_x else { continue };
                let m = verts.len() as u32;
                verts.push(x);
                let ok = around.iter().all(|&ti| {
                    let t = work[ti];
                    let t1 = t.map(|k| if k == b { m } else { k });
                    let t2 = t.map(|k| if k == a { m } else { k });
                    let q1 = tet_quality(
                        verts[t1[0] as usize],
                        verts[t1[1] as usize],
                        verts[t1[2] as usize],
                        verts[t1[3] as usize],
                    );
                    let q2 = tet_quality(
                        verts[t2[0] as usize],
                        verts[t2[1] as usize],
                        verts[t2[2] as usize],
                        verts[t2[3] as usize],
                    );
                    q1 > 0.02 && q2 > 0.02
                });
                if !ok {
                    verts.pop();
                    continue;
                }
                phi.push(0.0);
                for &ti in around {
                    let t = work[ti];
                    let t1 = t.map(|k| if k == b { m } else { k });
                    let t2 = t.map(|k| if k == a { m } else { k });
                    work[ti] = t1;
                    work.push(t2);
                    touched[ti] = true;
                }
                splits += 1;
            }
            if splits == 0 {
                break;
            }
        }
    }
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (i, t) in work.iter().enumerate() {
        for &k in t {
            vt[k as usize].push(i);
        }
        for e in TET_EDGES {
            nb[t[e[0]] as usize].push(t[e[1]]);
            nb[t[e[1]] as usize].push(t[e[0]]);
        }
    }
    for l in &mut nb {
        if l.len() > 1 {
            l.sort_unstable();
            l.dedup();
        }
    }
    let mut roots: HashMap<(u32, u32), V3> = HashMap::new();
    let mut root = |verts: &[V3], phi: &[f64], a: u32, b: u32| -> V3 {
        *roots.entry(ek(a, b)).or_insert_with(|| {
            let (i, j) = ek(a, b);
            edge_root(solid, verts[i as usize], phi[i as usize], verts[j as usize], phi[j as usize])
        })
    };
    // warp vertices onto nearby cut points, nearest to the surface first
    let mut order: Vec<u32> = (0..nv as u32).filter(|&v| !nb[v as usize].is_empty()).collect();
    order.sort_by(|a, b| {
        phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    });
    for v in order {
        let f = phi[v as usize];
        if f == 0.0 {
            continue;
        }
        let x0 = verts[v as usize];
        let mut best: Option<(f64, V3)> = None;
        for &w in &nb[v as usize] {
            let g = phi[w as usize];
            if !(f * g < 0.0) {
                continue;
            }
            let c = root(verts, phi, v, w);
            let frac = dist(c, x0) / dist(verts[w as usize], x0).max(1e-300);
            if frac < WARP && best.is_none_or(|b| frac < b.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        // Refuse warps that turn an edge into a concave bridge across two distinct surface patches.
        if multi_patch
            && nb[v as usize].iter().any(|&w| {
                if phi[w as usize] > 0.0 {
                    return false;
                }
                let lw = dist(c, verts[w as usize]);
                phi[w as usize] > -lw && segment_bridge_info(solid, pm, c, verts[w as usize], lw).is_some()
            })
        {
            continue;
        }
        verts[v as usize] = c;
        // the tetrahedra that will be kept (any other vertex inside) must stay positive
        let ok = vt[v as usize].iter().all(|&ti| {
            let t = work[ti];
            if !t.iter().any(|k| *k != v && phi[*k as usize] < 0.0) {
                // all its other vertices on the surface or outside: if none is outside and its centre
                // is well inside (a layer about one cell thick) the tetrahedron would be lost
                if t.iter().all(|k| *k == v || phi[*k as usize] == 0.0) {
                    let p = t.map(|k| verts[k as usize]);
                    let size = TET_EDGES.iter().map(|e| dist(p[e[0]], p[e[1]])).sum::<f64>() / 6.0;
                    return solid.sdf(scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25)) >= -DEPTH * size;
                }
                return true;
            }
            let p = t.map(|k| verts[k as usize]);
            tet_quality(p[0], p[1], p[2], p[3]) > 1e-3
        });
        if ok {
            phi[v as usize] = 0.0;
        } else {
            verts[v as usize] = x0;
        }
    }
    // cut along the surface
    let mut cuts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut out: Vec<[u32; 4]> = vec![];
    for t in &work {
        let (mut neg, mut zer, mut pos) = (vec![], vec![], vec![]);
        for &k in t {
            let f = phi[k as usize];
            if f < 0.0 {
                neg.push(k);
            } else if f > 0.0 {
                pos.push(k);
            } else {
                zer.push(k);
            }
        }
        if pos.is_empty() {
            // (all four on the surface: a cap over an edge of the solid, dropped; the moves above keep
            // a vertex inside where that would drop material deep inside)
            if !neg.is_empty() {
                out.push(*t);
            }
            continue;
        }
        if neg.is_empty() {
            continue;
        }
        let mut cut = |verts: &mut Vec<V3>, phi: &mut Vec<f64>, a: u32, b: u32| -> u32 {
            if let Some(id) = cuts.get(&ek(a, b)) {
                return *id;
            }
            let c = root(verts, phi, a, b);
            let id = verts.len() as u32;
            verts.push(c);
            phi.push(0.0);
            cuts.insert(ek(a, b), id);
            id
        };
        let mut pieces: Vec<[u32; 4]> = vec![];
        match (neg.len(), zer.len(), pos.len()) {
            (3, 0, 1) => {
                let d = pos[0];
                let q = [cut(verts, phi, neg[0], d), cut(verts, phi, neg[1], d), cut(verts, phi, neg[2], d)];
                prism([neg[0], neg[1], neg[2]], q, &mut pieces);
            }
            (2, 0, 2) => {
                let (a, b) = (neg[0], neg[1]);
                let pa = [a, cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1])];
                let pb = [b, cut(verts, phi, b, pos[0]), cut(verts, phi, b, pos[1])];
                prism(pa, pb, &mut pieces);
            }
            (1, 0, 3) => {
                let a = neg[0];
                pieces.push([a, cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1]), cut(verts, phi, a, pos[2])]);
            }
            (2, 1, 1) => {
                let (a, b, d) = (neg[0], neg[1], pos[0]);
                let quad = [a, b, cut(verts, phi, b, d), cut(verts, phi, a, d)];
                pyramid(zer[0], quad, &mut pieces);
            }
            (1, 1, 2) => {
                let a = neg[0];
                pieces.push([a, zer[0], cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1])]);
            }
            (1, 2, 1) => {
                let a = neg[0];
                pieces.push([a, zer[0], zer[1], cut(verts, phi, a, pos[0])]);
            }
            _ => {}
        }
        for mut pc in pieces {
            let p = pc.map(|k| verts[k as usize]);
            if tet_volume(p[0], p[1], p[2], p[3]) < 0.0 {
                pc.swap(1, 2);
            }
            out.push(pc);
        }
    }
    // degenerate pieces (cuts through a vertex whose warp was refused) carry no volume
    out.retain(|t| {
        let p = t.map(|k| verts[k as usize]);
        tet_quality(p[0], p[1], p[2], p[3]) > 1e-6
    });
    out
}

/// Splits the pyramid with apex `z` over the quad `q` (cyclic) along the quad diagonal through
/// its lowest vertex number.
fn pyramid(z: u32, q: [u32; 4], out: &mut Vec<[u32; 4]>) {
    let m = *q.iter().min().unwrap();
    if m == q[0] || m == q[2] {
        out.push([z, q[0], q[1], q[2]]);
        out.push([z, q[0], q[2], q[3]]);
    } else {
        out.push([z, q[1], q[2], q[3]]);
        out.push([z, q[1], q[3], q[0]]);
    }
}

/// Splits the prism with triangles `p`, `q` (edges p[i]–q[i]) into three tetrahedra whose quad
/// diagonals run through the lowest vertex number of each quad (always possible, conforming).
/// Preserves positive orientation when `(p[1] - p[0]) × (p[2] - p[0])` points toward `q`.
fn prism(p: [u32; 3], q: [u32; 3], out: &mut Vec<[u32; 4]>) {
    let all = [p[0], p[1], p[2], q[0], q[1], q[2]];
    let im = (0..6).min_by_key(|i| all[*i]).unwrap();
    let r = im % 3;
    if im < 3 {
        let (p0, p1, p2) = (p[r], p[(r + 1) % 3], p[(r + 2) % 3]);
        let (q0, q1, q2) = (q[r], q[(r + 1) % 3], q[(r + 2) % 3]);
        out.push([p0, q0, q1, q2]);
        pyramid(p0, [p1, p2, q2, q1], out);
    } else {
        // Swapping p <-> q reverses the cap normal unless we reverse the triangle cycle as well.
        let (p0, p1, p2) = (q[r], q[(r + 2) % 3], q[(r + 1) % 3]);
        let (q0, q1, q2) = (p[r], p[(r + 2) % 3], p[(r + 1) % 3]);
        out.push([p0, q0, q1, q2]);
        pyramid(p0, [p1, p2, q2, q1], out);
    }
}

/// Boundary faces (faces of one tetrahedron only).
fn boundary_faces(tets: &[[u32; 4]]) -> Vec<[u32; 3]> {
    let mut faces: HashMap<[u32; 3], u32> = HashMap::new();
    for t in tets {
        for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
            let mut k = f;
            k.sort_unstable();
            *faces.entry(k).or_insert(0) += 1;
        }
    }
    let mut out: Vec<[u32; 3]> = faces.into_iter().filter(|(_, c)| *c == 1).map(|(f, _)| f).collect();
    out.sort_unstable();
    out
}

/// Smallest quality of the tetrahedra around a vertex.
fn star_quality(verts: &[V3], tets: &[[u32; 4]], star: &[usize]) -> f64 {
    star.iter()
        .map(|&ti| {
            let p = tets[ti].map(|k| verts[k as usize]);
            tet_quality(p[0], p[1], p[2], p[3])
        })
        .fold(f64::INFINITY, f64::min)
}

fn common(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter().filter(|x| b.contains(x)).copied().collect()
}

fn union_of(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut u = a.to_vec();
    for x in b {
        if !u.contains(x) {
            u.push(*x);
        }
    }
    u.sort_unstable();
    u
}

/// Is patch `b` a boundary of the solid near the point `x` on it, apart from the patches `on`
/// (a true edge between `on` and `b`, not the seam of two coplanar faces or a face buried in
/// the solid)?
fn genuine(solid: &Solid, b: u16, x: V3, on: &[u16], h: f64) -> bool {
    let eps = 0.1 * h;
    let n = solid.patch_normal(b as usize, x, 1e-7 * h);
    let u = unit(cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
    let w = cross(n, u);
    (0..8).any(|j| {
        let th = j as f64 * std::f64::consts::FRAC_PI_4;
        let y0 = add(x, add(scale(u, eps * th.cos()), scale(w, eps * th.sin())));
        let Some(y) = solid.project_patches(&[b], y0, h) else { return false };
        solid.sdf(y).abs() < 1e-6 * h && on.iter().all(|a| solid.patch_value(*a as usize, y).abs() > 0.05 * eps)
    })
}

/// Surface patches through the boundary point `x` that bound the solid near it (`h` the local
/// element size): a patch buried in the solid (the face of a subtracted box filled again by a
/// union) or meeting `x` only at its edge is left out; coincident/coplanar patches are unified via
/// `pm`.
fn bpatches_pm(solid: &Solid, pm: &PatchMap, x: V3, h: f64) -> Vec<u16> {
    let all = pm.patches_at(solid, x, 1e-6 * h);
    if all.len() < 2 {
        return all;
    }
    let n: Vec<V3> = all.iter().map(|k| solid.patch_normal(*k as usize, x, 1e-7 * h)).collect();
    let real: Vec<u16> = (0..all.len())
        .filter(|&i| {
            let others: Vec<u16> =
                (0..all.len()).filter(|&j| j != i && dot(n[i], n[j]).abs() < 0.999).map(|j| all[j]).collect();
            genuine(solid, all[i], x, &others, h)
        })
        .map(|i| all[i])
        .collect();
    if real.is_empty() { all } else { real }
}

fn bpatches(solid: &Solid, x: V3, h: f64) -> Vec<u16> {
    let all = solid.patches_at(x, 1e-6 * h);
    if all.len() < 2 {
        return all;
    }
    let n: Vec<V3> = all.iter().map(|k| solid.patch_normal(*k as usize, x, 1e-7 * h)).collect();
    let real: Vec<u16> = (0..all.len())
        .filter(|&i| {
            let others: Vec<u16> =
                (0..all.len()).filter(|&j| j != i && dot(n[i], n[j]).abs() < 0.999).map(|j| all[j]).collect();
            genuine(solid, all[i], x, &others, h)
        })
        .map(|i| all[i])
        .collect();
    if real.is_empty() { all } else { real }
}

/// Sharp edges and corners: boundary vertices close to an edge (corner) of the solid are moved
/// onto it, and every boundary face is made to lie on one surface patch (no face spans an edge
/// of the solid, so the faces of a cylinder bore or of a flat face are exactly those whose
/// vertices all lie on it).
fn conform_features(verts: &mut [V3], tets: &[[u32; 4]], solid: &Solid, pm: &PatchMap) {
    let faces = boundary_faces(tets);
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut hsum: Vec<(f64, u32)> = vec![(0.0, 0); nv];
    for (i, t) in tets.iter().enumerate() {
        for &k in t {
            vt[k as usize].push(i);
        }
        for e in TET_EDGES {
            let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
            for k in [t[e[0]], t[e[1]]] {
                hsum[k as usize].0 += l;
                hsum[k as usize].1 += 1;
            }
        }
    }
    let hl = |v: u32| hsum[v as usize].0 / hsum[v as usize].1.max(1) as f64;
    let mut bnb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for f in &faces {
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    bnb[f[i] as usize].push(f[j]);
                }
            }
        }
    }
    let mut bv: Vec<u32> = Vec::new();
    for (v, l) in bnb.iter_mut().enumerate() {
        if !l.is_empty() {
            l.sort_unstable();
            l.dedup();
            bv.push(v as u32);
        }
    }
    let mut on: Vec<Vec<u16>> = vec![Vec::new(); nv];
    let bv_patches: Vec<Vec<u16>> = par_map(bv.len(), |idx| {
        let v = bv[idx];
        bpatches_pm(solid, pm, verts[v as usize], hl(v))
    });
    for (&v, ps) in bv.iter().zip(bv_patches) {
        on[v as usize] = ps;
    }
    // a move must keep every tetrahedron around the vertex reasonably shaped
    let try_move = |verts: &mut [V3], v: u32, x: V3| -> bool {
        let x0 = verts[v as usize];
        let q0 = star_quality(verts, tets, &vt[v as usize]);
        verts[v as usize] = x;
        let q = star_quality(verts, tets, &vt[v as usize]);
        if q > 0.02f64.min(0.5 * q0) {
            true
        } else {
            verts[v as usize] = x0;
            false
        }
    };
    // (1) vertices near an edge or a corner onto it
    for _pass in 0..2 {
        for &v in &bv {
            let vu = v as usize;
            let pv = on[vu].clone();
            if pv.is_empty() || pv.len() >= 3 {
                continue;
            }
            let h = hl(v);
            let x0 = verts[vu];
            let mut cands: Vec<u16> = vec![];
            for &w in &bnb[vu] {
                for b in &on[w as usize] {
                    if !pv.contains(b) && !cands.contains(b) {
                        cands.push(*b);
                    }
                }
            }
            let mut opts: Vec<(f64, V3)> = vec![];
            for b in cands {
                let ks = union_of(&pv, &[b]);
                let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                let d = dist(x, x0);
                if d < 1e-9 * h || d > 0.35 * h || solid.sdf(x).abs() > 1e-6 * h || !genuine(solid, b, x, &pv, h) {
                    continue;
                }
                opts.push((d, x));
            }
            opts.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, x) in opts {
                if try_move(verts, v, x) {
                    on[vu] = bpatches_pm(solid, pm, x, h);
                    break;
                }
            }
        }
    }
    // (2) faces spanning an edge or cutting a corner: move one vertex onto the edge or corner
    for _pass in 0..6 {
        let mut changed = false;
        for f in &faces {
            let f0 = &on[f[0] as usize];
            let f1 = &on[f[1] as usize];
            let f2 = &on[f[2] as usize];
            if !common(&common(f0, f1), f2).is_empty() {
                continue;
            }
            let all_face_patches = union_of(&union_of(f0, f1), f2);
            let mut opts: Vec<(f64, u32, V3)> = vec![];
            if all_face_patches.len() == 3 {
                // Direct 3-patch corner candidate so a face spanning three faces snaps cleanly.
                for &v in f {
                    if on[v as usize].len() >= 3 {
                        continue;
                    }
                    let h = hl(v);
                    let x0 = verts[v as usize];
                    if let Some(x) = solid.project_patches(&all_face_patches, x0, h) {
                        let d = dist(x, x0);
                        if d <= 0.7 * h && solid.sdf(x).abs() <= 1e-6 * h {
                            let bp = bpatches_pm(solid, pm, x, h);
                            if all_face_patches.iter().all(|b| bp.contains(b)) {
                                opts.push((d / h, v, x));
                            }
                        }
                    }
                }
            }
            for i in 0..3 {
                let v = f[i];
                let (w1, w2) = (f[(i + 1) % 3], f[(i + 2) % 3]);
                let mut shared = common(&on[w1 as usize], &on[w2 as usize]);
                if shared.is_empty() {
                    shared = union_of(&on[w1 as usize], &on[w2 as usize]);
                }
                let h = hl(v);
                let x0 = verts[v as usize];
                for b in shared {
                    let ks = union_of(&on[v as usize], &[b]);
                    if ks.len() > 3 || on[v as usize].contains(&b) {
                        continue;
                    }
                    let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                    let d = dist(x, x0);
                    if d > 0.7 * h || solid.sdf(x).abs() > 1e-6 * h {
                        continue;
                    }
                    if !bpatches_pm(solid, pm, x, h).contains(&b) {
                        continue;
                    }
                    opts.push((d / h, v, x));
                }
            }
            opts.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, v, x) in opts {
                if try_move(verts, v, x) {
                    let h = hl(v);
                    on[v as usize] = bpatches_pm(solid, pm, x, h);
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// The four faces of a tetrahedron (sorted vertex numbers).
fn tet_faces(t: [u32; 4]) -> [[u32; 3]; 4] {
    [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]].map(|mut f| {
        f.sort_unstable();
        f
    })
}

/// The ring of vertices around the boundary edge a–b, in order from one boundary face to the
/// other (None if the tetrahedra around it do not form one open chain).
fn ring_chain(tets: &[[u32; 4]], around: &[usize], a: u32, b: u32) -> Option<Vec<u32>> {
    if around.len() < 2 || around.len() > 8 {
        return None;
    }
    let links: Vec<(u32, u32)> = around
        .iter()
        .map(|ti| {
            let o: Vec<u32> = tets[*ti].iter().copied().filter(|k| *k != a && *k != b).collect();
            (o[0], o[1])
        })
        .collect();
    let mut deg: HashMap<u32, usize> = HashMap::new();
    for (u, v) in &links {
        *deg.entry(*u).or_default() += 1;
        *deg.entry(*v).or_default() += 1;
    }
    let ends: Vec<u32> = deg.iter().filter(|(_, d)| **d == 1).map(|(k, _)| *k).collect();
    if ends.len() != 2 || deg.values().any(|d| *d > 2) {
        return None;
    }
    let mut chain = vec![ends[0].min(ends[1])];
    let mut used = vec![false; links.len()];
    while chain.len() <= links.len() {
        let c = *chain.last().unwrap();
        let i = (0..links.len()).find(|i| !used[*i] && (links[*i].0 == c || links[*i].1 == c))?;
        used[i] = true;
        chain.push(if links[i].0 == c { links[i].1 } else { links[i].0 });
    }
    Some(chain)
}

/// Removes the boundary edge a–b: its ring chain c0 … ck is triangulated (a fan) and coned to a
/// and to b, so the new boundary faces are a c0 ck and b c0 ck. Every new tetrahedron must be
/// reasonably shaped, new inner faces must not exist yet, a new boundary face may only close
/// against a boundary face of the tetrahedron behind it, and the volume may only change by
/// the tetrahedron a b c0 ck (nothing overlaps). The best fan is returned.
#[allow(clippy::too_many_arguments)]
fn remove_edge(
    tets: &[[u32; 4]],
    around: &[usize],
    faces_of: &HashMap<[u32; 3], Vec<usize>>,
    dead: &[bool],
    verts: &[V3],
    a: u32,
    b: u32,
    chain: &[u32],
    min_q: f64,
) -> Option<Vec<[u32; 4]>> {
    remove_edge_with(tets, around, faces_of, dead, verts, a, b, chain, min_q, tet_quality)
}

#[allow(clippy::too_many_arguments)]
fn remove_edge_with(
    tets: &[[u32; 4]],
    around: &[usize],
    faces_of: &HashMap<[u32; 3], Vec<usize>>,
    dead: &[bool],
    verts: &[V3],
    a: u32,
    b: u32,
    chain: &[u32],
    min_q: f64,
    score_fn: impl Fn(V3, V3, V3, V3) -> f64,
) -> Option<Vec<[u32; 4]>> {
    let key = |mut f: [u32; 3]| {
        f.sort_unstable();
        f
    };
    let vol = |t: [u32; 4]| {
        tet_volume(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize])
    };
    let old: f64 = around.iter().map(|ti| vol(tets[*ti]).abs()).sum();
    let (p, q) = (chain[0], chain[chain.len() - 1]);
    let cap = vol([a, b, p, q]).abs();
    let n = chain.len();
    let mut best: Option<(f64, Vec<[u32; 4]>)> = None;
    for apex in 0..n {
        // fan of the closed polygon c0 … ck from c_apex
        let tris: Vec<[u32; 3]> = (0..n)
            .filter(|i| *i != apex && (i + 1) % n != apex)
            .map(|i| [chain[apex], chain[i], chain[(i + 1) % n]])
            .collect();
        let mut new = vec![];
        let mut ok = true;
        for tri in &tris {
            // the triangle is inner (between the a and the b tetrahedron): must be new
            if faces_of.get(&key(*tri)).is_some_and(|l| l.iter().any(|&z| !dead[z])) {
                ok = false;
            }
            for s in [a, b] {
                let mut t = [s, tri[0], tri[1], tri[2]];
                if vol(t) < 0.0 {
                    t.swap(2, 3);
                }
                new.push(t);
            }
        }
        // new boundary faces s p q
        for s in [a, b] {
            let live: Vec<usize> =
                faces_of.get(&key([s, p, q])).map(|l| l.iter().copied().filter(|&z| !dead[z]).collect()).unwrap_or_default();
            if !live.is_empty() {
                let inner = new
                    .iter()
                    .find(|t| t.contains(&s) && t.contains(&p) && t.contains(&q))
                    .and_then(|t| t.iter().copied().find(|k| *k != s && *k != p && *k != q));
                let other = tets[live[0]].iter().copied().find(|k| *k != s && *k != p && *k != q);
                match (live.len(), inner, other) {
                    (1, Some(x), Some(y)) => {
                        let (ps, pp, pq) = (verts[s as usize], verts[p as usize], verts[q as usize]);
                        if tet_volume(ps, pp, pq, verts[x as usize]) * tet_volume(ps, pp, pq, verts[y as usize]) >= 0.0
                        {
                            ok = false;
                        }
                    }
                    _ => ok = false,
                }
            }
        }
        if !ok {
            continue;
        }
        let total: f64 = new.iter().map(|t| vol(*t)).sum();
        if (total - (old + cap)).abs() > 1e-9 * old && (total - (old - cap)).abs() > 1e-9 * old {
            continue;
        }
        let qmin = new
            .iter()
            .map(|t| {
                let v = t.map(|k| verts[k as usize]);
                score_fn(v[0], v[1], v[2], v[3])
            })
            .fold(f64::INFINITY, f64::min);
        if qmin > min_q && best.as_ref().is_none_or(|b| qmin > b.0) {
            best = Some((qmin, new));
        }
    }
    best.map(|b| b.1)
}

/// Returns true when boundary face `f` spans two patches (no patch shared by all three vertices)
/// and its centroid protrudes outside the solid across a concave junction.
fn is_concave_spanning_face(
    solid: &Solid,
    verts: &[V3],
    f: [u32; 3],
    h: f64,
    getp: &mut impl FnMut(&[V3], u32, f64) -> Vec<u16>,
) -> bool {
    let p0 = getp(verts, f[0], h);
    let p1 = getp(verts, f[1], h);
    let p2 = getp(verts, f[2], h);
    if !common(&common(&p0, &p1), &p2).is_empty() {
        return false;
    }
    let cen = scale(add(add(verts[f[0] as usize], verts[f[1] as usize]), verts[f[2] as usize]), 1.0 / 3.0);
    solid.sdf(cen) > 0.01 * h
}

/// Inserts crease point `x` into a local star-shaped cavity expanded from `start_tets`.
/// Boundary faces containing `(a, b)`, concave-spanning faces protruding outside the solid (when
/// `allow_concave_drop`), and near-coplanar clean faces on a patch shared with `x` are replaced by
/// the cone from `x` to the cavity boundary loop, preserving manifoldness, outward patch
/// orientation (for both union and subtract primitives), and positive tetrahedron quality `> min_q`.
#[allow(clippy::too_many_arguments)]
fn cavity_insert(
    verts: &mut Vec<V3>,
    tets: &[[u32; 4]],
    faces_of: &HashMap<[u32; 3], Vec<usize>>,
    dead: &[bool],
    start_tets: &[usize],
    a: u32,
    b: u32,
    x: V3,
    solid: &Solid,
    pm: &PatchMap,
    h: f64,
    min_q: f64,
    allow_concave_drop: bool,
    getp: &mut impl FnMut(&[V3], u32, f64) -> Vec<u16>,
) -> Option<(Vec<[u32; 4]>, Vec<usize>, u32)> {
    use std::collections::{BTreeMap, BTreeSet};
    const MAX_C: usize = 32;
    let mut cav: BTreeSet<usize> = BTreeSet::new();
    for &ti in start_tets {
        if dead[ti] {
            return None;
        }
        cav.insert(ti);
    }
    if cav.is_empty() {
        return None;
    }
    let px = bpatches_pm(solid, pm, x, h.max(1e-6));
    if px.is_empty() {
        return None;
    }
    let m = verts.len() as u32;
    verts.push(x);
    let mut accepted = false;
    let result = (|| -> Option<(Vec<[u32; 4]>, Vec<usize>, u32)> {
        for _ in 0..MAX_C {
            let mut finfo: BTreeMap<[u32; 3], (u8, [u32; 3])> = BTreeMap::new();
            for &ti in &cav {
                let t = tets[ti];
                for f_raw in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
                    let mut fk = f_raw;
                    fk.sort_unstable();
                    if let Some(entry) = finfo.get_mut(&fk) {
                        entry.0 = 2;
                    } else {
                        let opp = t.iter().copied().find(|k| !f_raw.contains(k)).unwrap();
                        let mut tri = f_raw;
                        if tet_volume(
                            verts[tri[0] as usize],
                            verts[tri[1] as usize],
                            verts[tri[2] as usize],
                            verts[opp as usize],
                        ) < 0.0
                        {
                            tri.swap(1, 2);
                        }
                        finfo.insert(fk, (1, tri));
                    }
                }
            }
            let mut expand: BTreeSet<usize> = BTreeSet::new();
            let mut hole: BTreeSet<[u32; 3]> = BTreeSet::new();
            let mut keep: Vec<[u32; 3]> = Vec::new();
            let mut cop_sign: BTreeMap<u16, f64> = BTreeMap::new();
            let mut failed_bnd = false;
            for (&fk, &(cnt, tri)) in &finfo {
                if cnt != 1 {
                    continue;
                }
                let inc: Vec<usize> = faces_of
                    .get(&fk)
                    .map(|l| l.iter().copied().filter(|&k| !dead[k] && !cav.contains(&k)).collect())
                    .unwrap_or_default();
                if inc.is_empty() {
                    if (fk.contains(&a) && fk.contains(&b))
                        || (allow_concave_drop && is_concave_spanning_face(solid, verts, fk, h, getp))
                    {
                        hole.insert(fk);
                    } else {
                        let q = tet_quality(verts[tri[0] as usize], verts[tri[1] as usize], verts[tri[2] as usize], x);
                        if q > min_q {
                            keep.push(tri);
                        } else {
                            let fp = common(&common(&getp(verts, fk[0], h), &getp(verts, fk[1], h)), &getp(verts, fk[2], h));
                            let sh = common(&fp, &px);
                            if !sh.is_empty() && q >= -0.05 {
                                // `tri` is oriented with `+` into the cavity, so outward normal is (t2-t0) x (t1-t0).
                                let p0 = verts[tri[0] as usize];
                                let p1 = verts[tri[1] as usize];
                                let p2 = verts[tri[2] as usize];
                                let n_fk_out = cross(sub(p2, p0), sub(p1, p0));
                                let fcen = scale(add(add(p0, p1), p2), 1.0 / 3.0);
                                for p in sh {
                                    let np = solid.patch_normal(p as usize, fcen, 1e-7 * h);
                                    cop_sign.insert(p, if dot(np, n_fk_out) >= 0.0 { 1.0 } else { -1.0 });
                                }
                                hole.insert(fk);
                            } else {
                                failed_bnd = true;
                            }
                        }
                    }
                } else {
                    let q = tet_quality(verts[tri[0] as usize], verts[tri[1] as usize], verts[tri[2] as usize], x);
                    let t_out = inc[0];
                    if q <= min_q {
                        expand.insert(t_out);
                    } else if allow_concave_drop && solid.sdf(tet_centroid(verts, tets[t_out])) > 0.01 * h {
                        let has_conc_bf = tet_faces(tets[t_out]).into_iter().any(|ofk| {
                            let live_cnt = faces_of.get(&ofk).map_or(0, |l| l.iter().filter(|&&z| !dead[z]).count());
                            live_cnt == 1 && is_concave_spanning_face(solid, verts, ofk, h, getp)
                        });
                        if has_conc_bf {
                            expand.insert(t_out);
                        } else {
                            keep.push(tri);
                        }
                    } else {
                        keep.push(tri);
                    }
                }
            }
            if failed_bnd {
                return None;
            }
            if !expand.is_empty() {
                if cav.len() + expand.len() > MAX_C {
                    return None;
                }
                cav.extend(expand);
                continue;
            }
            if hole.is_empty() || keep.is_empty() {
                return None;
            }
            // Boundary loop of `keep` (edges with net count +1).
            let mut ecnt: BTreeMap<(u32, u32), i32> = BTreeMap::new();
            for &tri in &keep {
                for i in 0..3 {
                    let e = (tri[i], tri[(i + 1) % 3]);
                    let re = (e.1, e.0);
                    if let Some(c) = ecnt.get_mut(&re) {
                        *c -= 1;
                        if *c == 0 {
                            ecnt.remove(&re);
                        }
                    } else {
                        *ecnt.entry(e).or_insert(0) += 1;
                    }
                }
            }
            if ecnt.values().any(|&c| c != 1) {
                return None;
            }
            for &(u, v) in ecnt.keys() {
                let mut nf = [u, v, m];
                nf.sort_unstable();
                if faces_of.get(&nf).is_some_and(|l| l.iter().any(|&k| !dead[k] && !cav.contains(&k))) {
                    return None;
                }
                let pu = getp(verts, u, h);
                let pv = getp(verts, v, h);
                if pu.is_empty() || pv.is_empty() {
                    return None;
                }
                let sh = common(&common(&pu, &pv), &px);
                if !cop_sign.is_empty() && sh.is_empty() {
                    return None;
                }
                if allow_concave_drop && hole.len() > 2 && sh.is_empty() {
                    return None;
                }
                let fcen = scale(add(add(verts[u as usize], verts[v as usize]), x), 1.0 / 3.0);
                if sh.is_empty() && solid.sdf(fcen) > 0.05 * h {
                    return None;
                }
                if !sh.is_empty() {
                    // Outward normal of new boundary face [v, u, x] (away from third vertex of tri) is (x - v) x (u - v).
                    let n_out = cross(sub(x, verts[v as usize]), sub(verts[u as usize], verts[v as usize]));
                    let a2 = norm(n_out);
                    if a2 <= 1e-10 * h * h {
                        return None;
                    }
                    if !cop_sign.is_empty()
                        && let Some(&p) = sh.iter().find(|p| cop_sign.contains_key(p))
                    {
                        let np = scale(solid.patch_normal(p as usize, fcen, 1e-7 * h), cop_sign[&p]);
                        if dot(n_out, np) <= 0.1 * a2 {
                            return None;
                        }
                    }
                }
            }
            for &tri in &keep {
                for &k in &tri {
                    if dist(verts[k as usize], x) < 1e-6 * h {
                        return None;
                    }
                }
            }
            let new_tets: Vec<[u32; 4]> = keep.iter().map(|&tri| [tri[0], tri[1], tri[2], m]).collect();
            if new_tets.iter().any(|t| {
                tet_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize])
                    <= min_q
            }) {
                return None;
            }
            let mut uniq: BTreeSet<[u32; 4]> = BTreeSet::new();
            for &t in &new_tets {
                let mut s = t;
                s.sort_unstable();
                if !uniq.insert(s) {
                    return None;
                }
            }
            let removed: Vec<usize> = cav.into_iter().collect();
            return Some((new_tets, removed, m));
        }
        None
    })();
    if result.is_some() {
        accepted = true;
    }
    if !accepted {
        verts.pop();
    }
    result
}

/// Attempts to recover a convex spanning boundary edge `(a, b)` by attaching a 2-tetrahedron
/// outward wedge cap onto the two boundary faces containing `(a, b)` without modifying existing
/// tetrahedra (solves notches where direct splitting inverts an adjacent tetrahedron).
#[allow(clippy::too_many_arguments)]
fn try_convex_edge_cap(
    verts: &mut Vec<V3>,
    tets: &[[u32; 4]],
    faces_of: &HashMap<[u32; 3], Vec<usize>>,
    dead: &[bool],
    around: &[usize],
    a: u32,
    b: u32,
    x: V3,
    solid: &Solid,
    h: f64,
    min_q: f64,
) -> Option<(Vec<[u32; 4]>, u32)> {
    let mut bfs: Vec<([u32; 3], u32, u32)> = Vec::new();
    for &ti in around {
        let t = tets[ti];
        for f in tet_faces(t) {
            if f.contains(&a)
                && f.contains(&b)
                && faces_of.get(&f).map_or(0, |l| l.iter().filter(|&&z| !dead[z]).count()) == 1
            {
                let opp = t.iter().copied().find(|k| !f.contains(k)).unwrap();
                let c = f.iter().copied().find(|&k| k != a && k != b).unwrap();
                bfs.push((f, c, opp));
            }
        }
    }
    if bfs.len() != 2 || bfs[0].1 == bfs[1].1 {
        return None;
    }
    let m = verts.len() as u32;
    verts.push(x);
    let mut shared_f = [a, b, m];
    shared_f.sort_unstable();
    let result = (|| -> Option<(Vec<[u32; 4]>, u32)> {
        let mut caps: Vec<[u32; 4]> = Vec::with_capacity(2);
        for &(f, _, opp) in &bfs {
            let pf = f.map(|k| verts[k as usize]);
            let s_opp = tet_volume(pf[0], pf[1], pf[2], verts[opp as usize]);
            let s_x = tet_volume(pf[0], pf[1], pf[2], x);
            if s_opp * s_x >= 0.0 {
                return None;
            }
            let mut tcap = [f[0], f[1], f[2], m];
            if s_x < 0.0 {
                tcap.swap(1, 2);
            }
            let q = tet_quality(
                verts[tcap[0] as usize],
                verts[tcap[1] as usize],
                verts[tcap[2] as usize],
                verts[tcap[3] as usize],
            );
            if q <= min_q || solid.sdf(tet_centroid(verts, tcap)) > 1e-6 * h {
                return None;
            }
            for nf in tet_faces(tcap) {
                if nf == f || nf == shared_f {
                    continue;
                }
                if faces_of.get(&nf).is_some_and(|l| l.iter().any(|&z| !dead[z])) {
                    return None;
                }
            }
            caps.push(tcap);
        }
        // Reject if any vertex of the incident tetrahedra sits inside either new cap tetrahedron.
        for &ti in around {
            for &k in &tets[ti] {
                for &tcap in &caps {
                    if tcap.contains(&k) {
                        continue;
                    }
                    let pt = tcap.map(|j| verts[j as usize]);
                    let vt0 = tet_volume(pt[0], pt[1], pt[2], pt[3]);
                    let pk = verts[k as usize];
                    let inside = (0..4).all(|i| {
                        let mut q = pt;
                        q[i] = pk;
                        tet_volume(q[0], q[1], q[2], q[3]) >= -1e-12 * vt0
                    });
                    if inside {
                        return None;
                    }
                }
            }
        }
        Some((caps, m))
    })();
    if result.is_none() {
        verts.pop();
    }
    result
}

/// Boundary faces still spanning an edge of the solid (where no vertex could be moved onto the
/// edge without flattening an element): a mesh edge crossing the edge of the solid is removed
/// (including peeling a single exterior concave ear tet), split at the point of the edge nearest
/// to its middle, recovered via star-shaped cavity crease insertion (handling both concave
/// bridging gussets and inverted convex rim splits), or capped with a 2-tet outward wedge on
/// convex notches; a face cutting a corner off is capped or split at the corner.
fn split_feature_edges(verts: &mut Vec<V3>, tets: &mut Vec<[u32; 4]>, solid: &Solid, pm: &PatchMap) {
    let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
    let spans = |p: &[Vec<u16>; 3]| common(&common(&p[0], &p[1]), &p[2]).is_empty();
    let mut left = 0;
    let mut relaxed = 0u8;
    for _round in 0..16 {
        let faces = boundary_faces(tets);
        // Compute local vertex edge lengths once per round so sliver faces never shrink `bpatches_pm`
        // tolerance below vertex projection residual.
        let mut hsum: Vec<(f64, u32)> = vec![(0.0, 0); verts.len()];
        for t in tets.iter() {
            for e in TET_EDGES {
                let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
                for k in [t[e[0]], t[e[1]]] {
                    hsum[k as usize].0 += l;
                    hsum[k as usize].1 += 1;
                }
            }
        }
        let patches = |verts: &[V3], on: &mut HashMap<u32, Vec<u16>>, v: u32, fallback_h: f64| -> Vec<u16> {
            let hv = if (v as usize) < hsum.len() && hsum[v as usize].1 > 0 {
                hsum[v as usize].0 / hsum[v as usize].1 as f64
            } else {
                fallback_h
            };
            on.entry(v).or_insert_with(|| bpatches_pm(solid, pm, verts[v as usize], hv)).clone()
        };
        // edges to split and the patch sets their new vertex must lie on
        let mut cross: Vec<((u32, u32), Vec<u16>)> = vec![];
        let mut corners: Vec<([u32; 3], V3)> = vec![];
        left = 0;
        for f in &faces {
            let h = (dist(verts[f[0] as usize], verts[f[1] as usize])
                + dist(verts[f[1] as usize], verts[f[2] as usize])
                + dist(verts[f[2] as usize], verts[f[0] as usize]))
                / 3.0;
            let p = [patches(verts, &mut on, f[0], h), patches(verts, &mut on, f[1], h), patches(verts, &mut on, f[2], h)];
            if !spans(&p) {
                continue;
            }
            left += 1;
            let mut any = false;
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                if common(&p[i], &p[j]).is_empty() {
                    any = true;
                    for ka in &p[i] {
                        for kb in &p[j] {
                            cross.push((ek(f[i], f[j]), union_of(&[*ka], &[*kb])));
                        }
                    }
                }
            }
            if !any {
                // every pair of vertices shares a patch but not all three: the face cuts a
                // corner off: cap or split its tetrahedron at the corner
                let ks = union_of(&union_of(&p[0], &p[1]), &p[2]);
                let c = scale(add(add(verts[f[0] as usize], verts[f[1] as usize]), verts[f[2] as usize]), 1.0 / 3.0);
                if let Some(x) = solid.project_patches(&ks, c, h)
                    && solid.sdf(x).abs() < 1e-6 * h
                    && dist(x, c) < h
                {
                    corners.push((*f, x));
                }
            }
        }
        if cross.is_empty() && corners.is_empty() {
            break;
        }
        cross.sort();
        cross.dedup();
        let mut sets: Vec<((u32, u32), Vec<Vec<u16>>)> = vec![];
        for (e, ks) in cross {
            match sets.last_mut() {
                Some((e0, l)) if *e0 == e => l.push(ks),
                _ => sets.push((e, vec![ks])),
            }
        }
        let mut et: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for e in TET_EDGES {
                et.entry(ek(t[e[0]], t[e[1]])).or_default().push(i);
            }
        }
        let mut faces_of: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for f in tet_faces(*t) {
                faces_of.entry(f).or_default().push(i);
            }
        }
        let mut dead = vec![false; tets.len()];
        let mut touched = vec![false; tets.len()];
        let min_q = if relaxed < 2 { 0.02 } else { 0.005 };
        // new vertices must not coincide with existing ones (that would open a crack)
        let cell = 1e-6
            * verts
                .iter()
                .fold(Aabb::empty(), |mut b, p| {
                    b.add(*p);
                    b
                })
                .diag()
                .max(1e-300);
        let key = |x: V3| x.map(|c| (c / cell).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        for t in tets.iter() {
            for k in t {
                grid.entry(key(verts[*k as usize])).or_default().push(*k);
            }
        }
        let taken = |grid: &HashMap<[i64; 3], Vec<u32>>, verts: &[V3], x: V3| {
            let c = key(x);
            (-1..=1).any(|i| {
                (-1..=1).any(|j| {
                    (-1..=1).any(|k| {
                        grid.get(&[c[0] + i, c[1] + j, c[2] + k])
                            .is_some_and(|l| l.iter().any(|v| dist(verts[*v as usize], x) < cell))
                    })
                })
            })
        };
        let mut split = 0;
        for ((a, b), cands) in sets {
            let around: Vec<usize> =
                et.get(&(a, b)).map(|l| l.iter().copied().filter(|&ti| !dead[ti]).collect()).unwrap_or_default();
            if around.is_empty() || around.iter().any(|&ti| touched[ti]) {
                continue;
            }
            let l = dist(verts[a as usize], verts[b as usize]);
            // (a) Single-tet exterior concave ear peel: both opposite faces are internal and lie
            // cleanly on the patches of `a` and `b`.
            if around.len() == 1 {
                let ti = around[0];
                let t = tets[ti];
                let o: Vec<u32> = t.iter().copied().filter(|&k| k != a && k != b).collect();
                let mut fa = [a, o[0], o[1]];
                let mut fb = [b, o[0], o[1]];
                fa.sort_unstable();
                fb.sort_unstable();
                let fa_live = faces_of.get(&fa).map_or(0, |v| v.iter().filter(|&&z| !dead[z]).count());
                let fb_live = faces_of.get(&fb).map_or(0, |v| v.iter().filter(|&&z| !dead[z]).count());
                if fa_live == 2 && fb_live == 2 && solid.sdf(tet_centroid(verts, t)) > 0.0 {
                    let pa = patches(verts, &mut on, a, l);
                    let pb = patches(verts, &mut on, b, l);
                    let po0 = patches(verts, &mut on, o[0], l);
                    let po1 = patches(verts, &mut on, o[1], l);
                    if !common(&common(&pa, &po0), &po1).is_empty() && !common(&common(&pb, &po0), &po1).is_empty() {
                        dead[ti] = true;
                        touched[ti] = true;
                        for f in tet_faces(t) {
                            if let Some(v) = faces_of.get_mut(&f) {
                                v.retain(|&z| z != ti);
                            }
                        }
                        split += 1;
                        continue;
                    }
                }
            }
            // (b) Boundary edge whose ring of tetrahedra ends in vertices p, q on the edge of the solid:
            // remove it (faces a p q and b p q then each lie on one patch).
            if let Some(chain) = ring_chain(tets, &around, a, b) {
                let (p, q) = (chain[0], chain[chain.len() - 1]);
                let (pp, pq, pa, pb) = (
                    patches(verts, &mut on, p, l),
                    patches(verts, &mut on, q, l),
                    patches(verts, &mut on, a, l),
                    patches(verts, &mut on, b, l),
                );
                let pq_ = common(&pp, &pq);
                if !common(&pq_, &pa).is_empty()
                    && !common(&pq_, &pb).is_empty()
                    && let Some(new) = remove_edge(tets, &around, &faces_of, &dead, verts, a, b, &chain, min_q)
                {
                    for &ti in &around {
                        dead[ti] = true;
                        touched[ti] = true;
                        for f in tet_faces(tets[ti]) {
                            if let Some(v) = faces_of.get_mut(&f) {
                                v.retain(|&z| z != ti);
                            }
                        }
                    }
                    for t in new {
                        let idx = tets.len();
                        tets.push(t);
                        dead.push(false);
                        touched.push(true);
                        for f in tet_faces(t) {
                            faces_of.entry(f).or_default().push(idx);
                        }
                        for e in TET_EDGES {
                            et.entry(ek(t[e[0]], t[e[1]])).or_default().push(idx);
                        }
                    }
                    split += 1;
                    continue;
                }
            }
            let mid = scale(add(verts[a as usize], verts[b as usize]), 0.5);
            let mut best: Option<(f64, V3)> = None;
            for ks in &cands {
                let Some(x) = solid.project_patches(ks, mid, l) else { continue };
                let d = dist(x, mid);
                if d < 0.75 * l && solid.sdf(x).abs() < 1e-6 * l && best.is_none_or(|b| d < b.0) {
                    best = Some((d, x));
                }
            }
            let Some((_, x)) = best else { continue };
            if taken(&grid, verts, x) {
                continue;
            }
            // (c) Standard split: both halves of every tetrahedron around the edge must stay valid.
            let mut new: Vec<(usize, [u32; 4], [u32; 4])> = vec![];
            let m = verts.len() as u32;
            verts.push(x);
            let ok = around.iter().all(|&ti| {
                let t = tets[ti];
                let t1 = t.map(|k| if k == b { m } else { k });
                let t2 = t.map(|k| if k == a { m } else { k });
                let q = |t: [u32; 4]| {
                    let p = t.map(|k| verts[k as usize]);
                    tet_quality(p[0], p[1], p[2], p[3])
                };
                new.push((ti, t1, t2));
                q(t1) > min_q && q(t2) > min_q
            });
            if ok {
                grid.entry(key(x)).or_default().push(m);
                for (ti, t1, t2) in new {
                    dead[ti] = true;
                    touched[ti] = true;
                    for f in tet_faces(tets[ti]) {
                        if let Some(v) = faces_of.get_mut(&f) {
                            v.retain(|&z| z != ti);
                        }
                    }
                    for nt in [t1, t2] {
                        let idx = tets.len();
                        tets.push(nt);
                        dead.push(false);
                        touched.push(true);
                        for f in tet_faces(nt) {
                            faces_of.entry(f).or_default().push(idx);
                        }
                        for e in TET_EDGES {
                            et.entry(ek(nt[e[0]], nt[e[1]])).or_default().push(idx);
                        }
                    }
                }
                split += 1;
                continue;
            }
            verts.pop();
            // (d) Star-shaped cavity insertion handles concave gusset fans and inverted convex splits.
            let is_conc = solid.sdf(mid) > 0.01 * l;
            let h_cav = {
                let ha = if (a as usize) < hsum.len() && hsum[a as usize].1 > 0 {
                    hsum[a as usize].0 / hsum[a as usize].1 as f64
                } else {
                    l
                };
                let hb = if (b as usize) < hsum.len() && hsum[b as usize].1 > 0 {
                    hsum[b as usize].0 / hsum[b as usize].1 as f64
                } else {
                    l
                };
                0.5 * (ha + hb)
            };
            let cav_res = {
                let mut getp = |vs: &[V3], v: u32, hv: f64| patches(vs, &mut on, v, hv);
                cavity_insert(
                    verts, tets, &faces_of, &dead, &around, a, b, x, solid, pm, h_cav, min_q, is_conc, &mut getp,
                )
            };
            if let Some((new_tets, removed, m_cav)) = cav_res {
                grid.entry(key(x)).or_default().push(m_cav);
                for ti in removed {
                    dead[ti] = true;
                    touched[ti] = true;
                    for f in tet_faces(tets[ti]) {
                        if let Some(v) = faces_of.get_mut(&f) {
                            v.retain(|&z| z != ti);
                        }
                    }
                }
                for nt in new_tets {
                    let idx = tets.len();
                    tets.push(nt);
                    dead.push(false);
                    touched.push(true);
                    for f in tet_faces(nt) {
                        faces_of.entry(f).or_default().push(idx);
                    }
                    for e in TET_EDGES {
                        et.entry(ek(nt[e[0]], nt[e[1]])).or_default().push(idx);
                    }
                }
                split += 1;
                continue;
            }
            // (e) Convex notch fallback: attach a 2-tet outward wedge cap without modifying existing tets.
            if !is_conc
                && let Some((caps, m_cap)) =
                    try_convex_edge_cap(verts, tets, &faces_of, &dead, &around, a, b, x, solid, h_cav, min_q)
            {
                grid.entry(key(x)).or_default().push(m_cap);
                for &ti in &around {
                    touched[ti] = true;
                }
                for nt in caps {
                    let idx = tets.len();
                    tets.push(nt);
                    dead.push(false);
                    touched.push(true);
                    for f in tet_faces(nt) {
                        faces_of.entry(f).or_default().push(idx);
                    }
                    for e in TET_EDGES {
                        et.entry(ek(nt[e[0]], nt[e[1]])).or_default().push(idx);
                    }
                }
                split += 1;
                continue;
            }
        }
        let mut keep_i = 0usize;
        tets.retain(|_| {
            let keep = !dead[keep_i];
            keep_i += 1;
            keep
        });
        // (f) Corners: prefer attaching an outward cap tetrahedron, else fall back to a 1->3 split.
        let mut ft: HashMap<[u32; 3], usize> = HashMap::new();
        let mut corner_faces: HashMap<[u32; 3], usize> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for f in tet_faces(*t) {
                ft.insert(f, i);
                *corner_faces.entry(f).or_insert(0) += 1;
            }
        }
        let mut ctouch = vec![false; tets.len()];
        for (f, x) in corners {
            let Some(&ti) = ft.get(&f) else { continue };
            if taken(&grid, verts, x) || ctouch.get(ti).copied().unwrap_or(true) {
                continue;
            }
            let t = tets[ti];
            let opp = t.iter().copied().find(|k| !f.contains(k)).unwrap();
            let pf = f.map(|k| verts[k as usize]);
            let s_opp = tet_volume(pf[0], pf[1], pf[2], verts[opp as usize]);
            let s_x = tet_volume(pf[0], pf[1], pf[2], x);
            let h_f = (dist(pf[0], pf[1]) + dist(pf[1], pf[2]) + dist(pf[2], pf[0])) / 3.0;
            if s_opp * s_x < 0.0 {
                let m = verts.len() as u32;
                let mut cap = [f[0], f[1], f[2], m];
                if s_x < 0.0 {
                    cap.swap(1, 2);
                }
                verts.push(x);
                let new_fs = [[f[0], f[1], m], [f[1], f[2], m], [f[2], f[0], m]].map(|mut nf| {
                    nf.sort_unstable();
                    nf
                });
                let cap_q = tet_quality(
                    verts[cap[0] as usize],
                    verts[cap[1] as usize],
                    verts[cap[2] as usize],
                    verts[cap[3] as usize],
                );
                if cap_q > min_q
                    && solid.sdf(tet_centroid(verts, cap)) <= 1e-6 * h_f
                    && new_fs.iter().all(|nf| !corner_faces.contains_key(nf))
                {
                    grid.entry(key(x)).or_default().push(m);
                    tets.push(cap);
                    ctouch.push(true);
                    ctouch[ti] = true;
                    for nf in new_fs {
                        *corner_faces.entry(nf).or_insert(0) += 1;
                    }
                    split += 1;
                    continue;
                }
                verts.pop();
            }
            let m = verts.len() as u32;
            verts.push(x);
            let new: Vec<[u32; 4]> = f.iter().map(|v| t.map(|k| if k == *v { m } else { k })).collect();
            let ok = new.iter().all(|t| {
                let p = t.map(|k| verts[k as usize]);
                tet_quality(p[0], p[1], p[2], p[3]) > min_q
            });
            if !ok {
                verts.pop();
                continue;
            }
            grid.entry(key(x)).or_default().push(m);
            tets[ti] = new[0];
            tets.push(new[1]);
            tets.push(new[2]);
            ctouch[ti] = true;
            ctouch.push(true);
            ctouch.push(true);
            split += 1;
        }
        if split == 0 {
            // Collapse + sliver cleanup + smooth unlocks blocked feature splits next to tight rims
            // and corners; allow one pass keeping quality > 0.02 and a second relaxing to > 0.005.
            if left > 0 && relaxed < 2 {
                relaxed += 1;
                collapse_short_edges(verts, tets, solid, pm);
                clean_slivers(verts, tets, solid, pm);
                smooth(verts, tets, solid, pm);
                on.clear();
                continue;
            }
            break;
        }
    }
    if std::env::var("OMP_MESH_VERBOSE").is_ok() {
        eprintln!("mesh features: {left} boundary faces still span an edge of the solid");
    }
}

/// Collapses edges much shorter than their surroundings (left by cuts and splits next to an
/// existing vertex): vertex v merges into its neighbour w if v lies on no patch that w is not
/// on (boundary faces stay on their patches), a boundary pair is joined by a boundary edge, the
/// link condition holds and the worst tetrahedron around them gets better.
fn collapse_short_edges(verts: &[V3], tets: &mut Vec<[u32; 4]>, solid: &Solid, pm: &PatchMap) {
    let nv = verts.len();
    let cos_crease = 45f64.to_radians().cos();
    for _pass in 0..6 {
        let faces = boundary_faces(tets);
        let mut bedge: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::with_capacity(faces.len() * 2);
        let mut bset = vec![false; nv];
        let mut bf_normals: Vec<Vec<V3>> = vec![Vec::new(); nv];
        for f in &faces {
            let fnrm = unit(cross(
                sub(verts[f[1] as usize], verts[f[0] as usize]),
                sub(verts[f[2] as usize], verts[f[0] as usize]),
            ));
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                bedge.insert(ek(f[i], f[j]));
            }
            for &k in f {
                bset[k as usize] = true;
                bf_normals[k as usize].push(fnrm);
            }
        }
        let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        let mut hs: Vec<(f64, u32)> = vec![(0.0, 0); nv];
        for (i, t) in tets.iter().enumerate() {
            for &k in t {
                vt[k as usize].push(i);
            }
            for e in TET_EDGES {
                let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
                for (a, b) in [(t[e[0]], t[e[1]]), (t[e[1]], t[e[0]])] {
                    nb[a as usize].push(b);
                    hs[a as usize].0 += l;
                    hs[a as usize].1 += 1;
                }
            }
        }
        for l in &mut nb {
            if l.len() > 1 {
                l.sort_unstable();
                l.dedup();
            }
        }
        let mean = |v: u32| hs[v as usize].0 / hs[v as usize].1.max(1) as f64;
        let mut edges: Vec<(f64, u32, u32)> = vec![];
        for a in 0..nv {
            let au = a as u32;
            for &b in &nb[a] {
                if au < b {
                    let d = dist(verts[a], verts[b as usize]);
                    if d < 0.3 * 0.5 * (mean(au) + mean(b)) {
                        edges.push((d, au, b));
                    }
                }
            }
        }
        // and the edges of poorly shaped or sliver-dihedral tetrahedra
        for t in tets.iter() {
            let p = t.map(|k| verts[k as usize]);
            if tet_quality(p[0], p[1], p[2], p[3]) < 0.15 || tet_sliver_score(p[0], p[1], p[2], p[3]) < SLIVER_SCORE_TARGET {
                for e in TET_EDGES {
                    let (a, b) = ek(t[e[0]], t[e[1]]);
                    edges.push((dist(p[e[0]], p[e[1]]), a, b));
                }
            }
        }
        edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        edges.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);
        let mut on: Vec<Option<Vec<u16>>> = vec![None; nv];
        let mut dead = vec![false; tets.len()];
        let mut busy = vec![false; nv];
        let mut done = 0;
        let is_sharp_v = |v: usize| -> bool {
            let ns = &bf_normals[v];
            for i in 0..ns.len() {
                for j in (i + 1)..ns.len() {
                    if dot(ns[i], ns[j]).abs() < cos_crease {
                        return true;
                    }
                }
            }
            false
        };
        let mut ring: Vec<u32> = Vec::new();
        for (_, a, b) in edges {
            // one collapse per neighbourhood and pass (the adjacency above stays valid)
            if busy[a as usize] || busy[b as usize] {
                continue;
            }
            if bset[a as usize] && bset[b as usize] && !bedge.contains(&ek(a, b)) {
                continue;
            }
            ring.clear();
            for &ti in &vt[a as usize] {
                let t = tets[ti];
                if t.contains(&b) {
                    for &k in &t {
                        if k != a && k != b {
                            ring.push(k);
                        }
                    }
                }
            }
            ring.sort_unstable();
            ring.dedup();
            // Two-pointer check that common neighbours of a and b equal the edge ring (link condition).
            let na = &nb[a as usize];
            let nb_ = &nb[b as usize];
            let (mut ia, mut ib, mut ir) = (0usize, 0usize, 0usize);
            let mut link_ok = true;
            while ia < na.len() && ib < nb_.len() {
                match na[ia].cmp(&nb_[ib]) {
                    std::cmp::Ordering::Less => ia += 1,
                    std::cmp::Ordering::Greater => ib += 1,
                    std::cmp::Ordering::Equal => {
                        if ir >= ring.len() || ring[ir] != na[ia] {
                            link_ok = false;
                            break;
                        }
                        ir += 1;
                        ia += 1;
                        ib += 1;
                    }
                }
            }
            if !link_ok || ir != ring.len() {
                continue;
            }
            let mut pat = |v: u32| -> Vec<u16> {
                if !bset[v as usize] {
                    return vec![];
                }
                if let Some(p) = &on[v as usize] {
                    return p.clone();
                }
                let p = bpatches_pm(solid, pm, verts[v as usize], mean(v));
                on[v as usize] = Some(p.clone());
                p
            };
            let (pa, pb) = (pat(a), pat(b));
            let mut best: Option<(f64, u32, u32)> = None;
            for (v, w, pv, pw) in [(a, b, &pa, &pb), (b, a, &pb, &pa)] {
                if bset[v as usize] && (!bset[w as usize] || pv.is_empty() || pw.is_empty()) {
                    continue;
                }
                if !pv.iter().all(|k| pw.contains(k)) {
                    continue;
                }
                // Protect unsegmented/merged-patch sharp creases from collapsing onto flat neighbors.
                if pv.len() == 1 && pw.len() == 1 && is_sharp_v(v as usize) && !is_sharp_v(w as usize) {
                    continue;
                }
                let mut q_old = f64::INFINITY;
                let mut q_new = f64::INFINITY;
                let mut s_old = f64::INFINITY;
                let mut s_new = f64::INFINITY;
                let mut surviving = false;
                for &ti in &vt[v as usize] {
                    let t = tets[ti];
                    let p = t.map(|k| verts[k as usize]);
                    q_old = q_old.min(tet_quality(p[0], p[1], p[2], p[3]));
                    s_old = s_old.min(tet_sliver_score(p[0], p[1], p[2], p[3]));
                    if t.contains(&w) {
                        continue;
                    }
                    surviving = true;
                    let p = t.map(|k| verts[if k == v { w } else { k } as usize]);
                    q_new = q_new.min(tet_quality(p[0], p[1], p[2], p[3]));
                    s_new = s_new.min(tet_sliver_score(p[0], p[1], p[2], p[3]));
                }
                // Allow improving severe slivers (< 0.02) strictly without blocking on the 0.02 floor.
                let ok = surviving
                    && ((q_new > q_old && q_new > 0.02)
                        || (s_old < 0.02 && s_new > s_old && s_new > 0.0 && q_new > 0.0));
                if ok && best.is_none_or(|bq| s_new > bq.0) {
                    best = Some((s_new, v, w));
                }
            }
            let Some((_, v, w)) = best else { continue };
            for &ti in &vt[v as usize] {
                if tets[ti].contains(&w) {
                    dead[ti] = true;
                } else {
                    tets[ti] = tets[ti].map(|k| if k == v { w } else { k });
                }
            }
            for &k in nb[v as usize].iter().chain(nb[w as usize].iter()) {
                busy[k as usize] = true;
            }
            busy[v as usize] = true;
            busy[w as usize] = true;
            done += 1;
        }
        let mut i = 0;
        tets.retain(|_| {
            i += 1;
            !dead[i - 1]
        });
        if done == 0 {
            break;
        }
    }
}

/// Removes flat slivers and small-dihedral tetrahedra via patch-preserving local topological
/// operations (after Freitag & Ollivier-Gooch 1997; Shewchuk 2002; Klingner & Shewchuk 2007):
/// interior 2-3 face flips, exact-DP interior `k -> (2k - 4)` edge removal (`k = 3..=7`), and
/// smooth same-patch boundary 2-2 diagonal flips.
fn clean_slivers(verts: &[V3], tets: &mut Vec<[u32; 4]>, solid: &Solid, pm: &PatchMap) {
    if tets.is_empty() {
        return;
    }
    let mut et: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(tets.len() * 2);
    let mut faces_of: HashMap<[u32; 3], Vec<usize>> = HashMap::with_capacity(tets.len() * 2);
    for (i, t) in tets.iter().enumerate() {
        for e in TET_EDGES {
            et.entry(ek(t[e[0]], t[e[1]])).or_default().push(i);
        }
        for f in tet_faces(*t) {
            faces_of.entry(f).or_default().push(i);
        }
    }
    let mut dead = vec![false; tets.len()];
    let mut bpatch_cache: HashMap<u32, Vec<u16>> = HashMap::new();
    let cos_flat = 10f64.to_radians().cos();

    let tet_score = |t: [u32; 4]| {
        let p = t.map(|k| verts[k as usize]);
        tet_sliver_score(p[0], p[1], p[2], p[3])
    };
    let tet_vol = |t: [u32; 4]| {
        tet_volume(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize])
    };
    let kill_tet = |ti: usize,
                    tets: &[[u32; 4]],
                    dead: &mut [bool],
                    et: &mut HashMap<(u32, u32), Vec<usize>>,
                    faces_of: &mut HashMap<[u32; 3], Vec<usize>>| {
        dead[ti] = true;
        let t = tets[ti];
        for e in TET_EDGES {
            if let Some(l) = et.get_mut(&ek(t[e[0]], t[e[1]])) {
                l.retain(|&z| z != ti);
            }
        }
        for f in tet_faces(t) {
            if let Some(l) = faces_of.get_mut(&f) {
                l.retain(|&z| z != ti);
            }
        }
    };
    let add_tet = |t: [u32; 4],
                   tets: &mut Vec<[u32; 4]>,
                   dead: &mut Vec<bool>,
                   et: &mut HashMap<(u32, u32), Vec<usize>>,
                   faces_of: &mut HashMap<[u32; 3], Vec<usize>>| {
        let idx = tets.len();
        tets.push(t);
        dead.push(false);
        for e in TET_EDGES {
            et.entry(ek(t[e[0]], t[e[1]])).or_default().push(idx);
        }
        for f in tet_faces(t) {
            faces_of.entry(f).or_default().push(idx);
        }
    };
    let has_live_face = |faces_of: &HashMap<[u32; 3], Vec<usize>>, f: [u32; 3]| -> bool {
        let mut k = f;
        k.sort_unstable();
        faces_of.get(&k).is_some_and(|l| !l.is_empty())
    };
    let has_live_edge = |et: &HashMap<(u32, u32), Vec<usize>>, a: u32, b: u32| -> bool {
        et.get(&ek(a, b)).is_some_and(|l| !l.is_empty())
    };

    for _round in 0..4 {
        if super::cancelled() {
            break;
        }
        let mut bad: Vec<usize> = (0..tets.len())
            .filter(|&ti| !dead[ti] && tet_score(tets[ti]) < SLIVER_SCORE_TARGET)
            .collect();
        if bad.is_empty() {
            break;
        }
        bad.sort_by(|&i, &j| tet_score(tets[i]).total_cmp(&tet_score(tets[j])).then(i.cmp(&j)));
        let mut flips = 0usize;

        for (bi, &ti0) in bad.iter().enumerate() {
            if bi & 127 == 0 && super::cancelled() {
                break;
            }
            if dead[ti0] {
                continue;
            }
            let s0 = tet_score(tets[ti0]);
            if s0 >= SLIVER_SCORE_TARGET {
                continue;
            }
            // (1) Interior 2-3 face flip.
            let mut flipped = false;
            for f in tet_faces(tets[ti0]) {
                let (t0, t1) = match faces_of.get(&f).map(|v| v.as_slice()) {
                    Some(&[x, y]) if !dead[x] && !dead[y] => (x, y),
                    _ => continue,
                };
                let d = tets[t0].iter().copied().find(|k| !f.contains(k)).unwrap();
                let e = tets[t1].iter().copied().find(|k| !f.contains(k)).unwrap();
                if d == e || has_live_edge(&et, d, e) {
                    continue;
                }
                let (mut a, mut b, c) = (f[0], f[1], f[2]);
                if tet_vol([a, b, c, d]) < 0.0 {
                    std::mem::swap(&mut a, &mut b);
                }
                if !(tet_vol([a, b, c, d]) > 0.0 && tet_vol([a, b, c, e]) < 0.0) {
                    continue;
                }
                let old_s = tet_score(tets[t0]).min(tet_score(tets[t1]));
                let old_v = tet_vol(tets[t0]) + tet_vol(tets[t1]);
                let nt = [[a, b, e, d], [b, c, e, d], [c, a, e, d]];
                let mut new_v = 0.0;
                let mut new_s = f64::INFINITY;
                let mut ok = true;
                for &t in &nt {
                    let v = tet_vol(t);
                    if !(v > 0.0) {
                        ok = false;
                        break;
                    }
                    new_v += v;
                    new_s = new_s.min(tet_score(t));
                }
                if !ok || (new_v - old_v).abs() > 1e-9 * old_v || new_s <= old_s + 1e-12 {
                    continue;
                }
                kill_tet(t0, tets, &mut dead, &mut et, &mut faces_of);
                kill_tet(t1, tets, &mut dead, &mut et, &mut faces_of);
                for t in nt {
                    add_tet(t, tets, &mut dead, &mut et, &mut faces_of);
                }
                flips += 1;
                flipped = true;
                break;
            }
            if flipped {
                continue;
            }

            // (2) Interior k -> (2k - 4) edge removal (exact DP polygon triangulation, k = 3..=7).
            let t_cur = tets[ti0];
            for e in TET_EDGES {
                let (a, b) = ek(t_cur[e[0]], t_cur[e[1]]);
                let around: Vec<usize> = match et.get(&(a, b)) {
                    Some(l) if l.len() >= 3 && l.len() <= 7 => l.clone(),
                    _ => continue,
                };
                if around.iter().any(|&z| dead[z]) {
                    continue;
                }
                // Build closed link cycle c_0 .. c_{k-1}.
                let k = around.len();
                let mut links = [(0u32, 0u32); 7];
                for (li, &ti) in around.iter().enumerate() {
                    let mut o = [0u32; 2];
                    let mut oi = 0;
                    for &v in &tets[ti] {
                        if v != a && v != b {
                            o[oi] = v;
                            oi += 1;
                        }
                    }
                    links[li] = (o[0], o[1]);
                }
                let mut chain = [0u32; 7];
                let mut used = [false; 7];
                chain[0] = links[0].0;
                chain[1] = links[0].1;
                used[0] = true;
                let mut cycle_ok = true;
                for pos in 2..k {
                    let prev = chain[pos - 1];
                    let Some(ni) = (0..k).find(|&i| !used[i] && (links[i].0 == prev || links[i].1 == prev)) else {
                        cycle_ok = false;
                        break;
                    };
                    used[ni] = true;
                    chain[pos] = if links[ni].0 == prev { links[ni].1 } else { links[ni].0 };
                }
                if !cycle_ok {
                    continue;
                }
                // Closing edge must return to chain[0].
                let last_c = chain[k - 1];
                if !(0..k).any(|i| {
                    !used[i]
                        && ((links[i].0 == last_c && links[i].1 == chain[0])
                            || (links[i].1 == last_c && links[i].0 == chain[0]))
                }) {
                    continue;
                }
                if tet_vol([a, b, chain[0], chain[1]]) < 0.0 {
                    chain[..k].reverse();
                }
                if !(tet_vol([a, b, chain[0], chain[1]]) > 0.0) {
                    continue;
                }
                let old_s = around.iter().map(|&z| tet_score(tets[z])).fold(f64::INFINITY, f64::min);
                let old_v: f64 = around.iter().map(|&z| tet_vol(tets[z])).sum();
                let mut dp = [[f64::NEG_INFINITY; 7]; 7];
                let mut mid = [[0usize; 7]; 7];
                for i in 0..(k - 1) {
                    dp[i][i + 1] = f64::INFINITY;
                }
                for len in 2..k {
                    for i in 0..(k - len) {
                        let j = i + len;
                        let mut best = (f64::NEG_INFINITY, i + 1);
                        if (i > 0 || j < k - 1)
                            && (has_live_face(&faces_of, [a, chain[i], chain[j]])
                                || has_live_face(&faces_of, [b, chain[i], chain[j]]))
                        {
                            dp[i][j] = f64::NEG_INFINITY;
                            continue;
                        }
                        for m in (i + 1)..j {
                            let prev_sc = dp[i][m].min(dp[m][j]);
                            if prev_sc <= old_s + 1e-12 || prev_sc <= best.0 {
                                continue;
                            }
                            if has_live_face(&faces_of, [chain[i], chain[m], chain[j]]) {
                                continue;
                            }
                            let ta = [chain[i], chain[j], chain[m], a];
                            let tb = [chain[i], chain[m], chain[j], b];
                            if !(tet_vol(ta) > 0.0 && tet_vol(tb) > 0.0) {
                                continue;
                            }
                            let sc = tet_score(ta).min(tet_score(tb)).min(prev_sc);
                            if sc > best.0 {
                                best = (sc, m);
                            }
                        }
                        dp[i][j] = best.0;
                        mid[i][j] = best.1;
                    }
                }
                if dp[0][k - 1] <= old_s + 1e-12 {
                    continue;
                }
                let mut new_tets = Vec::with_capacity(2 * (k - 2));
                let mut new_v = 0.0;
                let mut stack = [(0usize, k - 1); 16];
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let (i, j) = stack[sp];
                    if j <= i + 1 {
                        continue;
                    }
                    let m = mid[i][j];
                    let ta = [chain[i], chain[j], chain[m], a];
                    let tb = [chain[i], chain[m], chain[j], b];
                    new_v += tet_vol(ta) + tet_vol(tb);
                    new_tets.push(ta);
                    new_tets.push(tb);
                    stack[sp] = (i, m);
                    stack[sp + 1] = (m, j);
                    sp += 2;
                }
                if (new_v - old_v).abs() > 1e-9 * old_v {
                    continue;
                }
                for ti in around {
                    kill_tet(ti, tets, &mut dead, &mut et, &mut faces_of);
                }
                for nt in new_tets {
                    add_tet(nt, tets, &mut dead, &mut et, &mut faces_of);
                }
                flips += 1;
                flipped = true;
                break;
            }
            if flipped {
                continue;
            }

            // (3) Smooth same-patch boundary diagonal flip (2-2 or open chain via `remove_edge_with`).
            for e in TET_EDGES {
                let (a, b) = ek(t_cur[e[0]], t_cur[e[1]]);
                let around: Vec<usize> = match et.get(&(a, b)) {
                    Some(l) if l.len() >= 2 && l.len() <= 8 => l.clone(),
                    _ => continue,
                };
                if around.iter().any(|&z| dead[z]) {
                    continue;
                }
                let Some(chain) = ring_chain(tets, &around, a, b) else { continue };
                let (p, q) = (chain[0], chain[chain.len() - 1]);
                if p == q || has_live_edge(&et, p, q) {
                    continue;
                }
                let h_loc = dist(verts[a as usize], verts[b as usize]).max(1e-12);
                let mut getp = |v: u32| -> Vec<u16> {
                    bpatch_cache.entry(v).or_insert_with(|| bpatches_pm(solid, pm, verts[v as usize], h_loc)).clone()
                };
                let (pa, pb, pp, pq) = (getp(a), getp(b), getp(p), getp(q));
                let shared_ab = common(&pa, &pb);
                // Strictly stay on one canonical patch (never flip across a sharp crease edge).
                if shared_ab.len() != 1 || !pp.contains(&shared_ab[0]) || !pq.contains(&shared_ab[0]) {
                    continue;
                }
                let fnrm = |u: u32, v: u32, w: u32| {
                    unit(cross(sub(verts[v as usize], verts[u as usize]), sub(verts[w as usize], verts[u as usize])))
                };
                let (n1, n2) = (fnrm(a, b, p), fnrm(a, b, q));
                let (nn1, nn2) = (fnrm(a, p, q), fnrm(b, p, q));
                if dot(n1, n2).abs() < cos_flat
                    || dot(nn1, nn2).abs() < cos_flat
                    || dot(nn1, n1).abs() < cos_flat
                {
                    continue;
                }
                let c1 = scale(add(add(verts[a as usize], verts[p as usize]), verts[q as usize]), 1.0 / 3.0);
                let c2 = scale(add(add(verts[b as usize], verts[p as usize]), verts[q as usize]), 1.0 / 3.0);
                if solid.sdf(c1).abs() > 0.01 * h_loc || solid.sdf(c2).abs() > 0.01 * h_loc {
                    continue;
                }
                let old_s = around.iter().map(|&z| tet_score(tets[z])).fold(f64::INFINITY, f64::min);
                if let Some(new_tets) =
                    remove_edge_with(tets, &around, &faces_of, &dead, verts, a, b, &chain, old_s + 1e-12, tet_sliver_score)
                {
                    for ti in around {
                        kill_tet(ti, tets, &mut dead, &mut et, &mut faces_of);
                    }
                    for nt in new_tets {
                        add_tet(nt, tets, &mut dead, &mut et, &mut faces_of);
                    }
                    flips += 1;
                    break;
                }
            }
        }
        if flips == 0 {
            break;
        }
    }
    let mut i = 0usize;
    tets.retain(|_| {
        let keep = !dead[i];
        i += 1;
        keep
    });
}

/// Improves the tetrahedra: interior vertices move towards the centroid of their neighbours,
/// boundary vertices the same way within their surface patch (or along their edge), with damped
/// backtracking and an optimization-based pattern search for poor elements (including opposite-face
/// normal directions and local sub-steps for flat slivers); corners, branching crease junctions,
/// and sharp crease turns stay strictly pinned.
fn smooth(verts: &mut [V3], tets: &[[u32; 4]], solid: &Solid, pm: &PatchMap) {
    let faces = boundary_faces(tets);
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (i, t) in tets.iter().enumerate() {
        for &k in t {
            vt[k as usize].push(i);
        }
        for e in TET_EDGES {
            nb[t[e[0]] as usize].push(t[e[1]]);
            nb[t[e[1]] as usize].push(t[e[0]]);
        }
    }
    let mut bnb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut bf_normals: Vec<Vec<V3>> = vec![Vec::new(); nv];
    for f in &faces {
        let fnrm = unit(cross(
            sub(verts[f[1] as usize], verts[f[0] as usize]),
            sub(verts[f[2] as usize], verts[f[0] as usize]),
        ));
        for i in 0..3 {
            bf_normals[f[i] as usize].push(fnrm);
            for j in 0..3 {
                if i != j {
                    bnb[f[i] as usize].push(f[j]);
                }
            }
        }
    }
    for l in nb.iter_mut().chain(bnb.iter_mut()) {
        if l.len() > 1 {
            l.sort_unstable();
            l.dedup();
        }
    }
    let ids: Vec<u32> = (0..nv as u32).filter(|&v| !nb[v as usize].is_empty()).collect();
    let hl = |verts: &[V3], v: u32| {
        nb[v as usize].iter().map(|w| dist(verts[*w as usize], verts[v as usize])).sum::<f64>()
            / nb[v as usize].len().max(1) as f64
    };
    let mut is_bnd = vec![false; nv];
    let mut on: Vec<Vec<u16>> = vec![Vec::new(); nv];
    let mut pinned = vec![false; nv];
    let cos_single_sharp = 45f64.to_radians().cos();
    let cos_crease_turn = 60f64.to_radians().cos();
    let bverts: Vec<u32> = (0..nv as u32).filter(|&v| !bnb[v as usize].is_empty()).collect();
    let bv_patches: Vec<Vec<u16>> = par_map(bverts.len(), |idx| {
        let v = bverts[idx];
        bpatches_pm(solid, pm, verts[v as usize], hl(verts, v))
    });
    for (&v, pv) in bverts.iter().zip(bv_patches) {
        let vu = v as usize;
        is_bnd[vu] = true;
        if pv.is_empty() || pv.len() >= 3 {
            pinned[vu] = true;
        } else if pv.len() == 1 {
            // Guard corners/creases inside a single merged or unsegmented patch.
            let ns = &bf_normals[vu];
            for i in 0..ns.len() {
                for j in (i + 1)..ns.len() {
                    if dot(ns[i], ns[j]).abs() < cos_single_sharp {
                        pinned[vu] = true;
                        break;
                    }
                }
                if pinned[vu] {
                    break;
                }
            }
        }
        on[vu] = pv;
    }
    // Pin branching crease junctions and sharp turns along 2-patch crease chains before smoothing.
    for v in 0..nv {
        if !is_bnd[v] || pinned[v] || on[v].len() != 2 {
            continue;
        }
        let pv = &on[v];
        let same: Vec<u32> =
            bnb[v].iter().copied().filter(|w| pv.iter().all(|k| on[*w as usize].contains(k))).collect();
        if same.len() != 2 {
            pinned[v] = true;
        } else {
            let x0 = verts[v];
            let u0 = unit(sub(x0, verts[same[0] as usize]));
            let u1 = unit(sub(verts[same[1] as usize], x0));
            if dot(u0, u1) < cos_crease_turn {
                pinned[v] = true;
            }
        }
    }
    let project_valid = |raw: V3, x0: V3, h: f64, pv: &[u16]| -> Option<V3> {
        let x = solid.project_patches(pv, raw, h)?;
        if dist(x, x0) > 0.5 * h || solid.sdf(x).abs() > 1e-6 * h {
            return None;
        }
        if bpatches_pm(solid, pm, x, h) != pv {
            return None;
        }
        Some(x)
    };
    let star_score = |vs: &[V3], star: &[usize]| -> (f64, usize) {
        let mut worst = f64::INFINITY;
        let mut w_ti = star.first().copied().unwrap_or(0);
        for &ti in star {
            let p = tets[ti].map(|k| vs[k as usize]);
            let s = tet_sliver_score(p[0], p[1], p[2], p[3]);
            if s < worst {
                worst = s;
                w_ti = ti;
            }
        }
        (worst, w_ti)
    };
    for _sweep in 0..4 {
        if super::cancelled() {
            return;
        }
        for (vi, &v) in ids.iter().enumerate() {
            if vi & 127 == 0 && super::cancelled() {
                return;
            }
            let vu = v as usize;
            if pinned[vu] {
                continue;
            }
            let x0 = verts[vu];
            let target = if is_bnd[vu] {
                let pv = &on[vu];
                let same: Vec<u32> =
                    bnb[vu].iter().copied().filter(|w| pv.iter().all(|k| on[*w as usize].contains(k))).collect();
                if same.len() < 2 {
                    continue;
                }
                let c = scale(same.iter().fold([0.0; 3], |a, w| add(a, verts[*w as usize])), 1.0 / same.len() as f64);
                let h = hl(verts, v);
                let Some(x) = project_valid(c, x0, h, pv) else { continue };
                x
            } else {
                scale(nb[vu].iter().fold([0.0; 3], |a, w| add(a, verts[*w as usize])), 1.0 / nb[vu].len() as f64)
            };
            let q0 = star_quality(verts, tets, &vt[vu]);
            let s0 = star_score(verts, &vt[vu]).0;
            let h = hl(verts, v);
            let mut accepted = false;
            for alpha in [1.0, 0.5, 0.25] {
                let cand = if alpha == 1.0 {
                    target
                } else {
                    let raw = add(x0, scale(sub(target, x0), alpha));
                    if is_bnd[vu] {
                        let Some(x) = project_valid(raw, x0, h, &on[vu]) else { continue };
                        x
                    } else {
                        raw
                    }
                };
                verts[vu] = cand;
                let q1 = star_quality(verts, tets, &vt[vu]);
                let s1 = star_score(verts, &vt[vu]).0;
                if q1 > q0 && s1 >= s0.min(SLIVER_SCORE_TARGET) {
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                verts[vu] = x0;
            }
        }
    }
    // Optimization-based local search targets flat slivers with opposite-face normal directions
    // and sub-steps scaled to the worst incident tetrahedron.
    for _round in 0..5 {
        if super::cancelled() {
            return;
        }
        let mut improved = 0usize;
        for (vi, &v) in ids.iter().enumerate() {
            if vi & 63 == 0 && super::cancelled() {
                return;
            }
            let vu = v as usize;
            if pinned[vu] {
                continue;
            }
            let (s0, worst_ti) = star_score(verts, &vt[vu]);
            let q0 = star_quality(verts, tets, &vt[vu]);
            if q0 >= 0.30 && s0 >= SLIVER_SCORE_TARGET {
                continue;
            }
            let x0 = verts[vu];
            let h = hl(verts, v);
            let wt = tets[worst_ti];
            let opp: [u32; 3] = {
                let mut o = [0u32; 3];
                let mut oi = 0;
                for &k in &wt {
                    if k != v {
                        o[oi] = k;
                        oi += 1;
                    }
                }
                o
            };
            let p_opp = opp.map(|k| verts[k as usize]);
            let mut n_opp = cross(sub(p_opp[1], p_opp[0]), sub(p_opp[2], p_opp[0]));
            if norm(n_opp) > 1e-300 {
                n_opp = unit(n_opp);
                if dot(n_opp, sub(x0, p_opp[0])) < 0.0 {
                    n_opp = scale(n_opp, -1.0);
                }
            } else {
                n_opp = [0.0; 3];
            }
            let h_tet = {
                let p = wt.map(|k| verts[k as usize]);
                (TET_EDGES.iter().map(|e| dist(p[e[0]], p[e[1]])).sum::<f64>() / 6.0).min(h)
            };
            let mut dirs = [[0.0; 3]; 4];
            let mut ndir = 0usize;
            if is_bnd[vu] {
                let pv = &on[vu];
                if pv.len() == 1 {
                    let n = solid.patch_normal(pv[0] as usize, x0, 1e-7 * h);
                    if norm(n_opp) > 0.5 {
                        let proj = sub(n_opp, scale(n, dot(n_opp, n)));
                        if norm(proj) > 1e-3 {
                            dirs[ndir] = unit(proj);
                            ndir += 1;
                        }
                    }
                    let u = unit(cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
                    dirs[ndir] = u;
                    dirs[ndir + 1] = cross(n, u);
                    ndir += 2;
                } else if pv.len() == 2 {
                    let n0 = solid.patch_normal(pv[0] as usize, x0, 1e-7 * h);
                    let n1 = solid.patch_normal(pv[1] as usize, x0, 1e-7 * h);
                    let t = cross(n0, n1);
                    if norm(t) < 1e-3 {
                        continue;
                    }
                    dirs[ndir] = unit(t);
                    ndir += 1;
                } else {
                    continue;
                }
            } else {
                if norm(n_opp) > 0.5 {
                    dirs[ndir] = n_opp;
                    ndir += 1;
                }
                dirs[ndir] = [1.0, 0.0, 0.0];
                dirs[ndir + 1] = [0.0, 1.0, 0.0];
                dirs[ndir + 2] = [0.0, 0.0, 1.0];
                ndir += 3;
            }
            let optimize_sliver = s0 < SLIVER_SCORE_TARGET;
            let obj0 = if optimize_sliver { s0 } else { q0 };
            let mut best = (obj0, x0);
            let fracs: &[f64] = if optimize_sliver {
                &[0.25, 0.12, 0.05, 0.02, 0.008, 0.003]
            } else {
                &[0.15, 0.075, 0.03]
            };
            for &frac in fracs {
                let step = frac * h_tet;
                for &d in &dirs[..ndir] {
                    for sg in [-1.0, 1.0] {
                        let raw = add(x0, scale(d, sg * step));
                        let cand = if is_bnd[vu] {
                            let Some(x) = project_valid(raw, x0, h, &on[vu]) else { continue };
                            x
                        } else {
                            raw
                        };
                        verts[vu] = cand;
                        let val = if optimize_sliver {
                            star_score(verts, &vt[vu]).0
                        } else {
                            star_quality(verts, tets, &vt[vu])
                        };
                        if val > best.0 {
                            best = (val, cand);
                        }
                    }
                }
                if best.0 > obj0 {
                    break;
                }
            }
            verts[vu] = best.1;
            if best.0 > obj0 {
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }
}

/// Places the mid-edge nodes of boundary edges of a quadratic tetrahedral mesh on the surface
/// patches shared by both end nodes (on the curve for an edge along a sharp edge of the solid).
fn place_mid_nodes(m: &mut Mesh, solid: &Solid) {
    let mids = m.shape.mid_edges();
    if mids.is_empty() {
        return;
    }
    let pm = PatchMap::build(solid, m.mean_edge().max(1e-12));
    let nc = m.shape.n_corners();
    let mut on: Vec<Option<Vec<u16>>> = vec![None; m.nodes.len()];
    let mut done = vec![false; m.nodes.len()];
    for ei in 0..m.elems.len() {
        if ei & 255 == 0 && super::cancelled() {
            return;
        }
        for (mi, me) in mids.iter().enumerate() {
            let e = &m.elems[ei];
            let (a, b, c) = (e[me[0]], e[me[1]], e[nc + mi]);
            if done[c as usize] || !m.boundary[c as usize] {
                continue;
            }
            done[c as usize] = true;
            let l = dist(m.nodes[a as usize], m.nodes[b as usize]);
            for k in [a, b] {
                if on[k as usize].is_none() {
                    on[k as usize] = Some(bpatches_pm(solid, &pm, m.nodes[k as usize], l));
                }
            }
            let ks = common(on[a as usize].as_deref().unwrap(), on[b as usize].as_deref().unwrap());
            if ks.is_empty() {
                continue;
            }
            let x0 = m.nodes[c as usize];
            if let Some(x) = solid.project_patches(&ks, x0, l)
                && dist(x, x0) < 0.25 * l
                && solid.sdf(x).abs() < 1e-6 * l
            {
                m.nodes[c as usize] = x;
            }
        }
    }
    // a curved edge must not (nearly) fold an element: det J at every node above 2 % of the
    // straight element; flatten only the edge(s) with the largest curvature offset until valid
    let mut moved: Vec<Option<V3>> = vec![None; m.nodes.len()];
    for e in &m.elems {
        for (mi, me) in mids.iter().enumerate() {
            let c = e[nc + mi];
            let chord = scale(add(m.nodes[e[me[0]] as usize], m.nodes[e[me[1]] as usize]), 0.5);
            if dist(chord, m.nodes[c as usize]) > 0.0 {
                moved[c as usize] = Some(chord);
            }
        }
    }
    let mut straight = 0;
    for _ in 0..mids.len().max(4) {
        if super::cancelled() {
            return;
        }
        let mut any = false;
        for (ei, e) in m.elems.iter().enumerate() {
            if ei & 127 == 0 && super::cancelled() {
                return;
            }
            let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
            if quad_min_jacobian(&x) > 0.02 {
                continue;
            }
            // Flatten the single curved edge with the largest offset from its chord first so the
            // remaining curved edges of the element stay on the true cylinder/sphere surface.
            let culprit = (0..mids.len())
                .filter_map(|mi| {
                    let nid = e[nc + mi] as usize;
                    let ch = moved[nid]?;
                    Some((dist(ch, m.nodes[nid]), nid, ch))
                })
                .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
            if let Some((_, nid, ch)) = culprit {
                moved[nid] = None;
                m.nodes[nid] = ch;
                straight += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    if straight > 0 {
        m.warnings.push(format!("{straight} curved boundary edges were left straight: curving them would nearly fold quadratic elements (det J below 2 % of the straight element); refine the mesh near the curved surfaces"));
    }
}

/// Smallest det J of a 10-node tetrahedron at its nodes and centroid, relative to 6·V of its
/// straight-sided corner tetrahedron (1 everywhere for straight edges).
fn tet10_min_jacobian(x: &[V3]) -> f64 {
    let v6 = 6.0 * tet_volume(x[0], x[1], x[2], x[3]);
    if v6 <= 0.0 {
        return 0.0;
    }
    let mut pts: Vec<[f64; 4]> = vec![];
    for i in 0..4 {
        let mut l = [0.0; 4];
        l[i] = 1.0;
        pts.push(l);
    }
    for e in ElemShape::Tet10.mid_edges() {
        let mut l = [0.0; 4];
        l[e[0]] = 0.5;
        l[e[1]] = 0.5;
        pts.push(l);
    }
    pts.push([0.25; 4]);
    let mut worst = f64::INFINITY;
    for l in pts {
        // dN/dL per node, Jacobian columns d x / d L_c − d x / d L_0 (c = 1..3)
        let mut dn = [[0.0f64; 4]; 10];
        for i in 0..4 {
            dn[i][i] = 4.0 * l[i] - 1.0;
        }
        for (k, e) in ElemShape::Tet10.mid_edges().iter().enumerate() {
            dn[4 + k][e[0]] = 4.0 * l[e[1]];
            dn[4 + k][e[1]] = 4.0 * l[e[0]];
        }
        let mut j = [[0.0f64; 3]; 3];
        for n in 0..10 {
            for c in 0..3 {
                let d = dn[n][c + 1] - dn[n][0];
                for r in 0..3 {
                    j[r][c] += x[n][r] * d;
                }
            }
        }
        let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
        worst = worst.min(det / v6);
    }
    worst
}

// ------------------------------------------------------------------ hexahedra

fn hex_mesh(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let Some(b) = solid.single_box() else { return hex_pillow(solid, p) };
    // a single unrotated box: the exact structured grid
    let h = p.size;
    let (n, o, d) = lattice(b.lo, b.hi, h, true);
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the part (≈{total} grid nodes)"));
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut verts = vec![[0.0; 3]; total];
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                verts[vid(i, j, k) as usize] = [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
            }
        }
    }
    let mut elems: Vec<Vec<u32>> = vec![];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                elems.push(vec![
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i + 1, j + 1, k),
                    vid(i, j + 1, k),
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i + 1, j + 1, k + 1),
                    vid(i, j + 1, k + 1),
                ]);
            }
        }
    }
    let mut m = Mesh { nodes: verts, elems, shape: ElemShape::Hex8, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

/// Corner neighbours of the 8 corners of a hexahedron (Chrono order), right-handed.
const HEX_CORNERS: [[usize; 4]; 8] =
    [[0, 1, 3, 4], [1, 2, 0, 5], [2, 3, 1, 6], [3, 0, 2, 7], [4, 7, 5, 0], [5, 4, 6, 1], [6, 5, 7, 2], [7, 6, 4, 3]];

/// Smallest scaled Jacobian of a hexahedron: det of the three unit edge vectors at each corner
/// (1 for a cube, ≤ 0 for an inverted corner).
pub fn hex_scaled_jacobian(p: &[V3]) -> f64 {
    HEX_CORNERS
        .iter()
        .map(|c| {
            let (e1, e2, e3) = (sub(p[c[1]], p[c[0]]), sub(p[c[2]], p[c[0]]), sub(p[c[3]], p[c[0]]));
            let l = super::geom::norm(e1) * super::geom::norm(e2) * super::geom::norm(e3);
            if l <= 0.0 { -1.0 } else { dot(e1, cross(e2, e3)) / l }
        })
        .fold(f64::INFINITY, f64::min)
}

/// Smallest det J of a trilinear hexahedron at its 2×2×2 Gauss points relative to the mean (1 for a
/// parallelepiped, ≤ 0 if the element is invalid for integration).
pub fn hex_gauss_jacobian(p: &[V3]) -> f64 {
    let c = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0f64],
    ];
    let g = 1.0 / 3f64.sqrt();
    let mut dets = [0.0f64; 8];
    for (gi, det) in dets.iter_mut().enumerate() {
        let r = [if gi & 1 == 0 { -g } else { g }, if gi & 2 == 0 { -g } else { g }, if gi & 4 == 0 { -g } else { g }];
        let mut j = [[0.0f64; 3]; 3];
        for n in 0..8 {
            let s = c[n];
            let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
            for k in 0..3 {
                let d = 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3];
                for rr in 0..3 {
                    j[rr][k] += p[n][rr] * d;
                }
            }
        }
        *det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
    }
    let mean = dets.iter().sum::<f64>() / 8.0;
    if mean <= 0.0 { -1.0 } else { dets.iter().fold(f64::INFINITY, |a, d| a.min(*d)) / mean }
}

/// Faces of a hexahedron (corner indices, outward), as `ElemShape::Hex8.faces()`.
const HEX_FACES: [[usize; 4]; 6] = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];

/// Element quality used by the hexahedral mesher: the smaller of the corner scaled Jacobian and
/// the Gauss-point Jacobian ratio (≤ 0: inverted or flat).
fn hex_quality(x: &[V3]) -> f64 {
    let q = hex_scaled_jacobian(x).min(hex_gauss_jacobian(x));
    if q <= 0.0 { q } else { q.min(hex_gauss27_jacobian(x)) }
}

/// Smallest det J of a trilinear hexahedron at the 3×3×3 Gauss points (the rule of 20-node
/// elements) relative to its mean.
fn hex_gauss27_jacobian(p: &[V3]) -> f64 {
    let c = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0f64],
    ];
    let g = 0.6f64.sqrt();
    let w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let (mut m, mut vol) = (f64::INFINITY, 0.0);
    for (ia, a) in [-g, 0.0, g].into_iter().enumerate() {
        for (ib, bb) in [-g, 0.0, g].into_iter().enumerate() {
            for (ie, e) in [-g, 0.0, g].into_iter().enumerate() {
                let r = [a, bb, e];
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    let s = c[n];
                    let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                    for k in 0..3 {
                        let d = 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3];
                        for rr in 0..3 {
                            j[rr][k] += p[n][rr] * d;
                        }
                    }
                }
                let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
                    - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
                    + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                m = m.min(det);
                vol += w[ia] * w[ib] * w[ie] * det;
            }
        }
    }
    if vol <= 0.0 { -1.0 } else { m / (vol / 8.0) }
}

/// Evaluates `f(i)` for `i` in `0..n` on all cores; every result lands at its own index, so the
/// output does not depend on the number of threads.
fn par_map<T: Send + Clone + Default, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    super::with_cancel(|cancel| {
        let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1).min(16);
        if threads <= 1 || n < 2048 {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if i & 63 == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    out.resize(n, T::default());
                    return out;
                }
                out.push(f(i));
            }
            return out;
        }
        let mut out = vec![T::default(); n];
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, part) in out.chunks_mut(chunk).enumerate() {
                let f = &f;
                s.spawn(move || {
                    for (k, o) in part.iter_mut().enumerate() {
                        if k & 63 == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return;
                        }
                        *o = f(ci * chunk + k);
                    }
                });
            }
        });
        out
    })
}

/// Compressed adjacency lists: `row(i)` lists the values paired with key `i`, in input order.
struct Csr {
    off: Vec<u32>,
    val: Vec<u32>,
}

impl Csr {
    fn new(n: usize, pairs: &[(u32, u32)]) -> Csr {
        let mut off = vec![0u32; n + 1];
        for (k, _) in pairs {
            off[*k as usize + 1] += 1;
        }
        for i in 0..n {
            off[i + 1] += off[i];
        }
        let mut fill = off.clone();
        let mut val = vec![0u32; pairs.len()];
        for (k, v) in pairs {
            val[fill[*k as usize] as usize] = *v;
            fill[*k as usize] += 1;
        }
        Csr { off, val }
    }
    fn row(&self, i: usize) -> &[u32] {
        &self.val[self.off[i] as usize..self.off[i + 1] as usize]
    }
}

/// The background grid of the hexahedral mesher.
#[derive(Clone, Copy)]
struct Grid {
    n: [usize; 3],
    o: V3,
    d: V3,
}

impl Grid {
    fn vid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.n[1] + 1) + j) * (self.n[2] + 1) + k
    }
    fn cid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.n[1] + j) * self.n[2] + k
    }
    fn vijk(&self, v: usize) -> [usize; 3] {
        let k = v % (self.n[2] + 1);
        let j = (v / (self.n[2] + 1)) % (self.n[1] + 1);
        [v / ((self.n[1] + 1) * (self.n[2] + 1)), j, k]
    }
    fn cijk(&self, c: usize) -> [usize; 3] {
        [c / (self.n[1] * self.n[2]), (c / self.n[2]) % self.n[1], c % self.n[2]]
    }
    fn at(&self, i: usize, j: usize, k: usize) -> V3 {
        [self.o[0] + i as f64 * self.d[0], self.o[1] + j as f64 * self.d[1], self.o[2] + k as f64 * self.d[2]]
    }
    /// grid vertex of corner `c` (Chrono hexahedron order) of cell (i, j, k)
    fn corner(&self, i: usize, j: usize, k: usize, c: usize) -> usize {
        let (di, dj, dk) = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)][c];
        self.vid(i + di, j + dj, k + dk)
    }
    fn is(&self, core: &[bool], i: i64, j: i64, k: i64) -> bool {
        i >= 0
            && j >= 0
            && k >= 0
            && (i as usize) < self.n[0]
            && (j as usize) < self.n[1]
            && (k as usize) < self.n[2]
            && core[self.cid(i as usize, j as usize, k as usize)]
    }
}

/// Makes the set of core cells manifold: no two cells meeting only along an edge or at a corner,
/// every grid vertex with one face-connected set of core cells and one of other cells around it.
/// The shallowest core cell at an offending vertex is dropped until none is left; only vertices
/// of dropped cells are checked again.
fn manifold_core(g: &Grid, core: &mut [bool], csdf: &[f64]) {
    let nv = (g.n[0] + 1) * (g.n[1] + 1) * (g.n[2] + 1);
    let mut todo: Vec<usize> = (0..nv).collect();
    for _round in 0..200 {
        let mut drop: Vec<usize> = vec![];
        for &v in &todo {
            let [i, j, k] = g.vijk(v).map(|x| x as i64);
            // the 8 cells around grid vertex (i, j, k): bit b = (dx, dy, dz)
            let cells: [(i64, i64, i64); 8] = std::array::from_fn(|b| {
                (i - 1 + (b & 1) as i64, j - 1 + ((b >> 1) & 1) as i64, k - 1 + ((b >> 2) & 1) as i64)
            });
            let inn: [bool; 8] = std::array::from_fn(|b| g.is(core, cells[b].0, cells[b].1, cells[b].2));
            let cnt = inn.iter().filter(|x| **x).count();
            if cnt == 0 || cnt == 8 {
                continue;
            }
            let comps = |want: bool| -> usize {
                let mut seen = [false; 8];
                let mut c = 0;
                for s in 0..8 {
                    if inn[s] != want || seen[s] {
                        continue;
                    }
                    c += 1;
                    let mut st = [0usize; 8];
                    let mut top = 1;
                    st[0] = s;
                    seen[s] = true;
                    while top > 0 {
                        top -= 1;
                        let x = st[top];
                        for bit in [1, 2, 4] {
                            let y = x ^ bit;
                            if inn[y] == want && !seen[y] {
                                seen[y] = true;
                                st[top] = y;
                                top += 1;
                            }
                        }
                    }
                }
                c
            };
            if comps(true) > 1 || comps(false) > 1 {
                // drop the shallowest core cell around the vertex
                let cid = |c: (i64, i64, i64)| g.cid(c.0 as usize, c.1 as usize, c.2 as usize);
                if let Some(s) = (0..8).filter(|s| inn[*s]).max_by(|a, b| {
                    csdf[cid(cells[*a])].partial_cmp(&csdf[cid(cells[*b])]).unwrap_or(std::cmp::Ordering::Equal)
                }) {
                    drop.push(cid(cells[s]));
                }
            }
        }
        if drop.is_empty() {
            break;
        }
        drop.sort_unstable();
        drop.dedup();
        todo.clear();
        for &c in &drop {
            core[c] = false;
            let [i, j, k] = g.cijk(c);
            for q in 0..8 {
                todo.push(g.corner(i, j, k, q));
            }
        }
        todo.sort_unstable();
        todo.dedup();
    }
}

/// First point where the ray `x + t·n` (from `x` inside the solid) leaves it, for `t ≤ tmax`:
/// sphere tracing on the signed distance (a lower bound of the distance to the surface for CSG
/// of exact primitive distances), then regula falsi on the crossing.
fn ray_exit(solid: &Solid, x: V3, n: V3, h: f64, tmax: f64) -> Option<V3> {
    let (mut t0, mut f0) = (0.0, solid.sdf(x));
    if f0 >= 0.0 {
        return Some(x);
    }
    while t0 < tmax {
        let t1 = (t0 + (0.9 * -f0).max(0.02 * h)).min(tmax);
        let y = add(x, scale(n, t1));
        let f1 = solid.sdf(y);
        if f1 >= 0.0 {
            return Some(edge_root(solid, add(x, scale(n, t0)), f0, y, f1));
        }
        t0 = t1;
        f0 = f1;
    }
    None
}

/// Surface patch through the boundary point `y` whose normal is closest to the direction `n`; of
/// coincident/coplanar patches the canonical (lowest) number, so neighbouring faces on the same
/// plane share one label.
fn facing_patch(solid: &Solid, pm: &PatchMap, y: V3, n: V3, h: f64) -> Option<u16> {
    let ps = pm.patches_at(solid, y, 1e-6 * h);
    let nk: Vec<V3> = ps.iter().map(|k| solid.patch_normal(*k as usize, y, 1e-7 * h)).collect();
    let best = (0..ps.len())
        .max_by(|a, b| dot(nk[*a], n).abs().partial_cmp(&dot(nk[*b], n).abs()).unwrap_or(std::cmp::Ordering::Equal))?;
    (0..ps.len()).filter(|i| dot(nk[*i], nk[best]).abs() > 0.999).map(|i| ps[i]).min()
}

/// Surface points nearest to `x` (inside the solid) along the 26 directions of the grid (faces,
/// edges and corners of a cube) within `tmax`: (distance, point). A robust stand-in for the closest
/// surface point, which the signed distance of a CSG union does not give inside (it follows the
/// nearest surface of one primitive, which may be buried in another).
fn ray_star(solid: &Solid, x: V3, h: f64, tmax: f64) -> Vec<(f64, V3)> {
    let mut out = vec![];
    for i in -1..=1i32 {
        for j in -1..=1i32 {
            for k in -1..=1i32 {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                let n = unit([i as f64, j as f64, k as f64]);
                if let Some(y) = ray_exit(solid, x, n, h, tmax) {
                    out.push((dist(x, y), y));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Surface patch for the boundary face of the core with centre `c` and outward normal `n`: the
/// patch hit by the ray along `n` (within 2.5·`h`), else of the patches hit by rays in the grid
/// directions the one whose normal is closest to `n` and that is near (score
/// |n_k·n| − 0.5·distance/`h`). Coincident/coplanar patches share their canonical label.
fn face_label(solid: &Solid, pm: &PatchMap, c: V3, n: V3, h: f64) -> u16 {
    if let Some(y) = ray_exit(solid, c, n, h, 2.5 * h)
        && let Some(k) = facing_patch(solid, pm, y, n, h)
    {
        return k;
    }
    let mut best: Option<(f64, u16)> = None;
    let mut hits = ray_star(solid, c, h, 4.0 * h);
    if hits.is_empty() {
        hits = ray_star(solid, c, h, 100.0 * h);
    }
    for (dy, y) in hits {
        let ps = pm.patches_at(solid, y, 1e-6 * h);
        for &k in &ps {
            let nk = solid.patch_normal(k as usize, y, 1e-7 * h);
            let sc = dot(nk, n).abs() - 0.5 * dy / h;
            if best.is_none_or(|bb| sc > bb.0 + 1e-9) {
                let kk = ps
                    .iter()
                    .copied()
                    .filter(|j| dot(solid.patch_normal(*j as usize, y, 1e-7 * h), nk).abs() > 0.999)
                    .min()
                    .unwrap_or(k);
                best = Some((sc, kk));
            }
        }
    }
    best.map(|b| b.1).unwrap_or(0)
}

/// Do patches `a` and `b` meet smoothly near `x` (a tangent junction, a round meeting a plane, or
/// coincident patches: normals within 15°), so that a node on both is a surface node, not an
/// edge node?
fn smooth_join(solid: &Solid, a: u16, b: u16, x: V3, h: f64) -> bool {
    let Some(pa) = solid.project_patches(&[a], x, h) else { return false };
    if dist(pa, x) > 3.0 * h || solid.patch_value(b as usize, pa).abs() > 0.25 * h {
        return false;
    }
    let (na, nb) = (solid.patch_normal(a as usize, pa, 1e-7 * h), solid.patch_normal(b as usize, pa, 1e-7 * h));
    dot(na, nb).abs() > 15f64.to_radians().cos()
}

/// Surface patches `ls` (sorted) of the faces around a boundary node at `x`, grouped into smooth
/// surfaces (`smooth_join`).
fn patch_groups(solid: &Solid, x: V3, ls: &[u16], h: f64) -> Vec<Vec<u16>> {
    let mut grp: Vec<Vec<u16>> = vec![];
    for &a in ls {
        let hit: Vec<usize> =
            (0..grp.len()).filter(|gi| grp[*gi].iter().any(|b| smooth_join(solid, a, *b, x, h))).collect();
        if hit.is_empty() {
            grp.push(vec![a]);
        } else {
            let mut g = vec![a];
            for gi in hit.iter().rev() {
                g.extend(grp.remove(*gi));
            }
            g.sort_unstable();
            grp.push(g);
        }
    }
    grp.sort();
    grp
}

/// Where a boundary node of the hexahedral mesh may be: anywhere (interior), on one smooth
/// surface (one patch, or patches meeting smoothly), on the curve where two such surfaces meet
/// (a sharp edge of the solid), or fixed (a corner of the solid).
#[derive(Clone, Debug, Default, PartialEq)]
enum Ent {
    #[default]
    Free,
    Surf(Vec<u16>),
    Curve(Vec<u16>, Vec<u16>),
    Fixed,
}

/// Point of the entity nearest to `y` (Gauss–Newton projection onto the patches), on the true
/// surface and within 2·`h` of `y`; None if there is none.
fn place(solid: &Solid, pm: &PatchMap, h: f64, ent: &Ent, y: V3) -> Option<V3> {
    place_on(solid, pm, h, ent, y, false)
}

/// `place`, and an edge node only where both patches bound the solid near the point (not where
/// one of them runs on buried inside the solid, past a tangent junction).
fn place_strict(solid: &Solid, pm: &PatchMap, h: f64, ent: &Ent, y: V3) -> Option<V3> {
    place_on(solid, pm, h, ent, y, true)
}

fn place_on(solid: &Solid, pm: &PatchMap, h: f64, ent: &Ent, y: V3, strict: bool) -> Option<V3> {
    // on the true surface, and on the part of each patch that belongs to its primitive (not on
    // the extension of a face plane or of an intersection curve)
    let ok = |z: V3, ks: &[u16]| {
        solid.sdf(z).abs() <= 1e-6 * h && dist(z, y) <= 2.0 * h && {
            let at = solid.patches_at(z, 1e-6 * h);
            pm.contains_all(&at, ks)
        }
    };
    match ent {
        Ent::Free => Some(y),
        Ent::Fixed => None,
        Ent::Surf(g) => {
            if g.len() == 1 {
                let z = solid.project_patches(g, y, h)?;
                ok(z, g).then_some(z)
            } else {
                let z = solid.project(y, h);
                ok(z, &[]).then_some(z)
            }
        }
        Ent::Curve(g1, g2) => {
            let mut best: Option<(f64, V3)> = None;
            for a in g1 {
                for b in g2 {
                    let ks = if a < b { [*a, *b] } else { [*b, *a] };
                    let Some(z0) = solid.project_patches(&ks, y, h) else { continue };
                    // past the end of the edge (the intersection curve goes on beyond a corner
                    // of the solid): along the curve back onto the edge
                    let t = unit(cross(
                        solid.patch_normal(ks[0] as usize, z0, 1e-7 * h),
                        solid.patch_normal(ks[1] as usize, z0, 1e-7 * h),
                    ));
                    for s in [0.0, 0.1, -0.1, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0] {
                        if let Some(z) =
                            if s == 0.0 { Some(z0) } else { solid.project_patches(&ks, add(z0, scale(t, s * h)), h) }
                            && ok(z, &ks)
                            && (!strict
                                || (genuine(solid, ks[0], z, &ks[1..], h) && genuine(solid, ks[1], z, &ks[..1], h)))
                        {
                            if best.is_none_or(|bb| dist(z, y) < bb.0) {
                                best = Some((dist(z, y), z));
                            }
                            break;
                        }
                    }
                }
            }
            best.map(|b| b.1)
        }
    }
}

/// Corner of the solid where three of the smooth surfaces `groups` meet, nearest to `y`.
fn corner_point(solid: &Solid, pm: &PatchMap, h: f64, groups: &[Vec<u16>], y: V3) -> Option<V3> {
    let mut best: Option<(f64, V3)> = None;
    for i in 0..groups.len() {
        for j in i + 1..groups.len() {
            for k in j + 1..groups.len() {
                for a in &groups[i] {
                    for b in &groups[j] {
                        for c in &groups[k] {
                            let mut ks = [*a, *b, *c];
                            ks.sort_unstable();
                            if let Some(z) = solid.project_patches(&ks, y, h)
                                && solid.sdf(z).abs() <= 1e-6 * h
                                && dist(z, y) <= 2.0 * h
                                && {
                                    let at = solid.patches_at(z, 1e-6 * h);
                                    pm.contains_all(&at, &ks)
                                }
                                && (0..3).all(|i| genuine(solid, ks[i], z, &[ks[(i + 1) % 3], ks[(i + 2) % 3]], h))
                                && best.is_none_or(|bb| dist(z, y) < bb.0)
                            {
                                best = Some((dist(z, y), z));
                            }
                        }
                    }
                }
            }
        }
    }
    best.map(|b| b.1)
}

/// Directions in which a node on `ent` at `x` may move (orthonormal), returned on the stack.
fn ent_basis_stack(solid: &Solid, h: f64, ent: &Ent, x: V3) -> ([V3; 3], usize) {
    let plane = |n: V3| {
        let u = unit(cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
        ([u, cross(n, u), [0.0; 3]], 2)
    };
    match ent {
        Ent::Free => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 3),
        Ent::Fixed => ([[0.0; 3]; 3], 0),
        Ent::Surf(g) => plane(if g.len() == 1 {
            solid.patch_normal(g[0] as usize, x, 1e-7 * h)
        } else {
            unit(solid.grad(x, 1e-4 * h))
        }),
        Ent::Curve(g1, g2) => {
            for a in g1 {
                for b in g2 {
                    if solid.patch_value(*a as usize, x).abs() <= 1e-5 * h
                        && solid.patch_value(*b as usize, x).abs() <= 1e-5 * h
                    {
                        let t = cross(
                            solid.patch_normal(*a as usize, x, 1e-7 * h),
                            solid.patch_normal(*b as usize, x, 1e-7 * h),
                        );
                        if norm(t) > 1e-3 {
                            return ([unit(t), [0.0; 3], [0.0; 3]], 1);
                        }
                    }
                }
            }
            ([[0.0; 3]; 3], 0)
        }
    }
}

/// Hexahedral mesh under construction: nodes, elements, and the boundary faces (element, face
/// of `HEX_FACES`) with the surface patch each lies on.
#[derive(Clone)]
struct HexBuild {
    nodes: Vec<V3>,
    elems: Vec<[u32; 8]>,
    outer: Vec<(u32, u8)>,
    label: Vec<u16>,
    /// patches near each boundary face of the pillow layer (the labels it may take)
    cand: Vec<Vec<u16>>,
}

impl HexBuild {
    fn quad(&self, i: usize) -> [u32; 4] {
        let (e, f) = self.outer[i];
        HEX_FACES[f as usize].map(|c| self.elems[e as usize][c])
    }
    /// boundary faces around every node
    fn node_quads(&self) -> Csr {
        let mut pairs = Vec::with_capacity(4 * self.outer.len());
        for i in 0..self.outer.len() {
            for v in self.quad(i) {
                pairs.push((v, i as u32));
            }
        }
        Csr::new(self.nodes.len(), &pairs)
    }
    /// the two boundary faces on each boundary edge (sorted node pair)
    fn edge_quads(&self) -> HashMap<(u32, u32), [u32; 2]> {
        let mut m: HashMap<(u32, u32), [u32; 2]> = HashMap::with_capacity(2 * self.outer.len());
        for i in 0..self.outer.len() {
            let q = self.quad(i);
            for k in 0..4 {
                let e = ek(q[k], q[(k + 1) % 4]);
                m.entry(e).and_modify(|x| x[1] = i as u32).or_insert([i as u32, u32::MAX]);
            }
        }
        m
    }
    /// elements around every node
    fn node_elems(&self) -> Csr {
        let mut pairs = Vec::with_capacity(8 * self.elems.len());
        for (ei, e) in self.elems.iter().enumerate() {
            for v in e {
                pairs.push((*v, ei as u32));
            }
        }
        Csr::new(self.nodes.len(), &pairs)
    }
    /// boundary nodes, sorted
    fn surface_nodes(&self) -> Vec<u32> {
        let mut s: Vec<u32> = (0..self.outer.len()).flat_map(|i| self.quad(i)).collect();
        s.sort_unstable();
        s.dedup();
        s
    }
    fn elem_x(&self, e: usize) -> [V3; 8] {
        self.elems[e].map(|k| self.nodes[k as usize])
    }
}

/// Topology of the surface patches around a boundary node: the patch groups (smooth surfaces) of
/// its faces, the group of each face around it, and the number of boundary edges at the node that
/// separate two groups (a node on a sharp edge has 2, a corner of the solid 3; more means the
/// groups do not form one fan each around the node).
struct NodePatches {
    groups: Vec<Vec<u16>>,
    quads: Vec<(u32, usize)>,
    trans: usize,
}

fn node_patches(
    b: &HexBuild,
    nq: &Csr,
    eq: &HashMap<(u32, u32), [u32; 2]>,
    solid: &Solid,
    h: f64,
    v: u32,
) -> NodePatches {
    let row = nq.row(v as usize);
    let mut ls: Vec<u16> = row.iter().map(|q| b.label[*q as usize]).collect();
    ls.sort_unstable();
    ls.dedup();
    let groups = if ls.len() == 1 { vec![ls] } else { patch_groups(solid, b.nodes[v as usize], &ls, h) };
    let gi = |l: u16| groups.iter().position(|g| g.contains(&l)).unwrap_or(0);
    let quads: Vec<(u32, usize)> = row.iter().map(|q| (*q, gi(b.label[*q as usize]))).collect();
    let mut trans = 0;
    if groups.len() > 1 {
        for &q in row {
            let c = b.quad(q as usize);
            let k = c.iter().position(|x| *x == v).unwrap_or(0);
            // count each boundary edge at v once: from the first of its two faces
            for w in [c[(k + 1) % 4], c[(k + 3) % 4]] {
                if let Some(pq) = eq.get(&ek(v, w))
                    && pq[0] == q
                    && pq[1] != u32::MAX
                    && gi(b.label[pq[0] as usize]) != gi(b.label[pq[1] as usize])
                {
                    trans += 1;
                }
            }
        }
    }
    NodePatches { groups, quads, trans }
}

/// The boundary faces sharing an edge with face `qi`.
fn quad_neighbours(b: &HexBuild, eq: &HashMap<(u32, u32), [u32; 2]>, qi: usize) -> [u32; 4] {
    let c = b.quad(qi);
    std::array::from_fn(|k| {
        eq.get(&ek(c[k], c[(k + 1) % 4])).map(|pq| if pq[0] as usize == qi { pq[1] } else { pq[0] }).unwrap_or(u32::MAX)
    })
}

/// Makes the patch labels of the boundary faces consistent: no face surrounded on three sides
/// by one other patch, and around every node the faces of each smooth surface form one fan, with
/// the sharp edge (corner) where they meet near the node. Offending faces take the label of their
/// neighbours. Returns the number of nodes still in conflict.
fn fix_labels(b: &mut HexBuild, solid: &Solid, pm: &PatchMap, h: f64) -> usize {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let sv = b.surface_nodes();
    let mut conflicts = 0;
    // every face may change its label a few times only (no runaway relabelling)
    let mut flips = vec![0u8; b.outer.len()];
    let lim = 4u8;
    for _it in 0..40 {
        if super::cancelled() {
            return conflicts;
        }
        let mut changed = false;
        for qi in 0..b.outer.len() {
            let nb = quad_neighbours(b, &eq, qi);
            let mut best: Option<(usize, u16)> = None;
            for &x in &nb {
                if x == u32::MAX {
                    continue;
                }
                let l = b.label[x as usize];
                let c = nb.iter().filter(|y| **y != u32::MAX && b.label[**y as usize] == l).count();
                if l != b.label[qi] && c >= 3 && best.is_none_or(|bb| c > bb.0 || (c == bb.0 && l < bb.1)) {
                    best = Some((c, l));
                }
            }
            if let Some((_, l)) = best
                && flips[qi] < lim
                && b.cand[qi].contains(&l)
            {
                b.label[qi] = l;
                flips[qi] += 1;
                changed = true;
            }
        }
        conflicts = 0;
        for (vi, &v) in sv.iter().enumerate() {
            if vi & 63 == 0 && super::cancelled() {
                return conflicts;
            }
            let np = node_patches(b, &nq, &eq, solid, h, v);
            let ng = np.groups.len();
            if ng < 2 {
                continue;
            }
            let x = b.nodes[v as usize];
            let placeable = if ng == 2 {
                place_strict(solid, pm, h, &Ent::Curve(np.groups[0].clone(), np.groups[1].clone()), x).is_some()
            } else {
                corner_point(solid, pm, h, &np.groups, x).is_some()
            };
            if np.trans == ng && placeable {
                continue;
            }
            conflicts += 1;
            // the least frequent label around the node gives way
            let mut cnt: Vec<(usize, u16)> = vec![];
            for (q, _) in &np.quads {
                let l = b.label[*q as usize];
                match cnt.iter_mut().find(|c| c.1 == l) {
                    Some(c) => c.0 += 1,
                    None => cnt.push((1, l)),
                }
            }
            cnt.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let m = cnt[0].1;
            let major = cnt.last().map(|c| c.1).unwrap_or(m);
            for (q, _) in &np.quads {
                if b.label[*q as usize] != m || flips[*q as usize] >= lim {
                    continue;
                }
                let nb = quad_neighbours(b, &eq, *q as usize);
                let mut tally: Vec<(usize, u16)> = vec![];
                for y in nb.iter().filter(|y| **y != u32::MAX) {
                    let l = b.label[*y as usize];
                    if l == m {
                        continue;
                    }
                    match tally.iter_mut().find(|c| c.1 == l) {
                        Some(c) => c.0 += 1,
                        None => tally.push((1, l)),
                    }
                }
                tally.retain(|t| b.cand[*q as usize].contains(&t.1));
                tally.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                let nl = tally.first().map(|t| t.1).unwrap_or(major);
                if !b.cand[*q as usize].contains(&nl) {
                    continue;
                }
                b.label[*q as usize] = nl;
                flips[*q as usize] += 1;
                changed = true;
            }
        }
        // edges with both ends on one edge curve of the solid must separate its two surfaces (a
        // face between two such edges of the same surface would be flat)
        let sv_groups: Vec<Vec<Vec<u16>>> =
            par_map(sv.len(), |idx| node_patches(b, &nq, &eq, solid, h, sv[idx]).groups);
        let groups: HashMap<u32, Vec<Vec<u16>>> = sv.iter().copied().zip(sv_groups).collect();
        let mut edges: Vec<((u32, u32), [u32; 2])> = eq.iter().map(|(k, v)| (*k, *v)).collect();
        edges.sort_unstable();
        for ((u, w), pq) in edges {
            if pq[1] == u32::MAX {
                continue;
            }
            let (gu, gw) = (&groups[&u], &groups[&w]);
            if gu.len() < 2 || gw.len() < 2 {
                continue;
            }
            let shared: Vec<&Vec<u16>> =
                gu.iter().filter(|g| gw.iter().any(|x| x.iter().any(|l| g.contains(l)))).collect();
            if shared.len() < 2 {
                continue;
            }
            let (l1, l2) = (b.label[pq[0] as usize], b.label[pq[1] as usize]);
            let g1 = shared.iter().position(|g| g.contains(&l1));
            let g2 = shared.iter().position(|g| g.contains(&l2));
            if g1.is_none() || g1 != g2 {
                continue;
            }
            // both faces (a strip along the curve, or a face folded onto it) go to the other
            // surface; the faces of a strip flip together
            let Some(other) = shared.iter().find(|g| !g.contains(&l1)) else { continue };
            for q in pq {
                if flips[q as usize] >= lim {
                    continue;
                }
                let nb = quad_neighbours(b, &eq, q as usize);
                let Some(pick) = other.iter().copied().filter(|l| b.cand[q as usize].contains(l)).max_by_key(|l| {
                    (
                        nb.iter().filter(|y| **y != u32::MAX && b.label[**y as usize] == *l).count(),
                        std::cmp::Reverse(*l),
                    )
                }) else {
                    continue;
                };
                b.label[q as usize] = pick;
                flips[q as usize] += 1;
                changed = true;
            }
            conflicts += 1;
        }
        if !changed {
            break;
        }
    }
    conflicts
}

/// Angle that patch `g` spans around the corner `p` of the solid between its edges with patches
/// `a` and `b` (in (0, 2π): above π at a reflex corner); None if an edge is not found.
fn sector_angle(solid: &Solid, pm: &PatchMap, h: f64, p: V3, g: u16, a: u16, b: u16) -> Option<f64> {
    let eps = 0.1 * h;
    let on = |z: V3, ks: &[u16]| {
        solid.sdf(z).abs() <= 1e-6 * h && {
            let at = solid.patches_at(z, 1e-6 * h);
            pm.contains_all(&at, ks)
        }
    };
    let ng = solid.patch_normal(g as usize, p, 1e-7 * h);
    // direction of the edge between g and o leaving the corner
    let edge = |o: u16| -> Option<V3> {
        let t = cross(ng, solid.patch_normal(o as usize, p, 1e-7 * h));
        if norm(t) < 1e-6 {
            return None;
        }
        let t = unit(t);
        let ks = if g < o { [g, o] } else { [o, g] };
        [t, scale(t, -1.0)]
            .into_iter()
            .find(|d| solid.project_patches(&ks, add(p, scale(*d, eps)), h).is_some_and(|z| on(z, &ks)))
    };
    let (t1, t2) = (edge(a)?, edge(b)?);
    let th0 = dot(t1, t2).clamp(-1.0, 1.0).acos();
    let m = if norm(add(t1, t2)) > 1e-6 { unit(add(t1, t2)) } else { unit(cross(ng, t1)) };
    // the patch covers the bisector of the two edges: the smaller angle, else the reflex one
    let inside =
        [m, scale(m, -1.0)].map(|d| solid.project_patches(&[g], add(p, scale(d, eps)), h).is_some_and(|z| on(z, &[g])));
    Some(if inside[0] && !inside[1] {
        th0.max(1e-3)
    } else if inside[1] && !inside[0] {
        2.0 * std::f64::consts::PI - th0
    } else {
        th0.max(std::f64::consts::PI)
    })
}

/// Labels whose chart (faces of one smooth surface) has a single face at a node on a sharp edge:
/// that face has three corners on the edge curve, an angle of nearly 180°, and its hexahedron a
/// flat corner. A sheet of hexahedra inserted under the chart (`insert_sheet`) gives every node of
/// its boundary two faces of the chart.
fn deficient_labels(b: &HexBuild, solid: &Solid, pm: &PatchMap, h: f64) -> Vec<u16> {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let mut out: Vec<u16> = vec![];
    for v in b.surface_nodes() {
        let np = node_patches(b, &nq, &eq, solid, h, v);
        let ng = np.groups.len();
        if ng < 2 || np.trans != ng {
            continue;
        }
        for g in 0..ng {
            let qs: Vec<u32> = np.quads.iter().filter(|q| q.1 == g).map(|q| q.0).collect();
            if qs.len() != 1 {
                continue;
            }
            if ng >= 3 {
                // a corner of the solid: one face is enough unless the surface spans more than
                // 150° around it there (a reflex corner, or a corner on a smooth edge)
                let q = qs[0] as usize;
                let c = b.quad(q);
                let k = c.iter().position(|x| *x == v).unwrap_or(0);
                let other = |w: u32| -> Option<u16> {
                    let pq = eq.get(&ek(v, w))?;
                    let o = if pq[0] as usize == q { pq[1] } else { pq[0] };
                    (o != u32::MAX).then(|| b.label[o as usize])
                };
                let (Some(la), Some(lz)) = (other(c[(k + 3) % 4]), other(c[(k + 1) % 4])) else { continue };
                let p = corner_point(solid, pm, h, &np.groups, b.nodes[v as usize]).unwrap_or(b.nodes[v as usize]);
                let th = sector_angle(solid, pm, h, p, b.label[q], la, lz).unwrap_or(0.0);
                if th < 150f64.to_radians() {
                    continue;
                }
            }
            out.push(b.label[qs[0] as usize]);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Pillowing (Mitchell & Tautges 1995) of the shrink set of hexahedra with a boundary face
/// labelled `lab`: the nodes on the faces between the set and the other hexahedra are duplicated
/// (the copies, moved a little into the set, go to the set), and every such face becomes a new
/// hexahedron between the copies and the originals. Its faces on the surface (along the boundary
/// of the chart) are labelled `lab`.
fn insert_sheet(b: &mut HexBuild, lab: u16) {
    let ne = b.elems.len();
    let mut in_s = vec![false; ne];
    for (i, (e, _)) in b.outer.iter().enumerate() {
        if b.label[i] == lab {
            in_s[*e as usize] = true;
        }
    }
    let ns = b.node_elems();
    let key = |f: [u32; 4]| {
        let mut k = f;
        k.sort_unstable();
        k
    };
    // faces of the set shared with a hexahedron outside it
    let mut iface: Vec<(u32, u8)> = vec![];
    for e in 0..ne {
        if !in_s[e] {
            continue;
        }
        for (fi, f) in HEX_FACES.iter().enumerate() {
            let fv = f.map(|c| b.elems[e][c]);
            let k = key(fv);
            let other =
                ns.row(fv[0] as usize).iter().copied().find(|&e2| {
                    e2 as usize != e && HEX_FACES.iter().any(|g| key(g.map(|c| b.elems[e2 as usize][c])) == k)
                });
            if let Some(e2) = other
                && !in_s[e2 as usize]
            {
                iface.push((e as u32, fi as u8));
            }
        }
    }
    if iface.is_empty() {
        return;
    }
    // copies of the interface nodes, a quarter of the way to the centre of the set around them
    // (on the surface: to the centre of the faces of the chart around them)
    let mut dup = vec![u32::MAX; b.nodes.len()];
    let mut ids: Vec<u32> =
        iface.iter().flat_map(|(e, f)| HEX_FACES[*f as usize].map(|c| b.elems[*e as usize][c])).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut chart_c: HashMap<u32, (V3, usize)> = HashMap::new();
    for i in 0..b.outer.len() {
        if b.label[i] == lab {
            let q = b.quad(i);
            let fc = scale(q.iter().fold([0.0; 3], |a, v| add(a, b.nodes[*v as usize])), 0.25);
            for v in q {
                let e = chart_c.entry(v).or_insert(([0.0; 3], 0));
                e.0 = add(e.0, fc);
                e.1 += 1;
            }
        }
    }
    for v in ids {
        let (mut c, mut k) = chart_c.get(&v).copied().unwrap_or(([0.0; 3], 0));
        if k == 0 {
            for e in ns.row(v as usize) {
                if in_s[*e as usize] {
                    let x = b.elem_x(*e as usize);
                    c = add(c, scale(x.iter().fold([0.0; 3], |a, y| add(a, *y)), 0.125));
                    k += 1;
                }
            }
        }
        let x = b.nodes[v as usize];
        let y = if k > 0 { add(x, scale(sub(scale(c, 1.0 / k as f64), x), 0.25)) } else { x };
        dup[v as usize] = b.nodes.len() as u32;
        b.nodes.push(y);
    }
    let first_new = b.elems.len();
    for (e, f) in &iface {
        let fv = HEX_FACES[*f as usize].map(|c| b.elems[*e as usize][c]);
        b.elems.push([
            dup[fv[0] as usize],
            dup[fv[1] as usize],
            dup[fv[2] as usize],
            dup[fv[3] as usize],
            fv[0],
            fv[1],
            fv[2],
            fv[3],
        ]);
    }
    for e in 0..ne {
        if in_s[e] {
            for k in 0..8 {
                let v = b.elems[e][k] as usize;
                if dup[v] != u32::MAX {
                    b.elems[e][k] = dup[v];
                }
            }
        }
    }
    // side faces of the new hexahedra not shared with another new one lie on the surface
    let mut cnt: HashMap<[u32; 4], (u32, (u32, u8))> = HashMap::new();
    for e in first_new..b.elems.len() {
        for fi in 2..6 {
            let fv = HEX_FACES[fi].map(|c| b.elems[e][c]);
            cnt.entry(key(fv)).and_modify(|x| x.0 += 1).or_insert((1, (e as u32, fi as u8)));
        }
    }
    let mut new: Vec<(u32, u8)> = cnt.values().filter(|x| x.0 == 1).map(|x| x.1).collect();
    new.sort_unstable();
    for f in new {
        b.outer.push(f);
        b.label.push(lab);
        b.cand.push(vec![lab]);
    }
}

/// Natural-coordinate gradients of the 8 trilinear shape functions at the 8 corners and at the
/// 2×2×2 Gauss points of a hexahedron.
fn hex_sample_grads() -> [[[f64; 3]; 8]; 16] {
    let c = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0f64],
    ];
    let g = 1.0 / 3f64.sqrt();
    let mut out = [[[0.0; 3]; 8]; 16];
    for (k, o) in out.iter_mut().enumerate() {
        let r = if k < 8 { c[k] } else { c[k - 8].map(|x| x * g) };
        for n in 0..8 {
            let s = c[n];
            let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
            for a in 0..3 {
                o[n][a] = 0.125 * s[a] * f[(a + 1) % 3] * f[(a + 2) % 3];
            }
        }
    }
    out
}

/// Regularized shape measure of a Jacobian matrix `j` (scaled so that a cube of the target size
/// has `j = I`): η = |J|²_F / (3·h(σ)^(2/3)), σ = det J, h(σ) = (σ + √(σ² + 4δ²))/2 (Escobar et
/// al. 2003, "Simultaneous untangling and smoothing of tetrahedral meshes", CMAME 192, eqs. 6–10,
/// applied to the corner and Gauss-point Jacobians of hexahedra as in Knupp 2000). η ≥ 1, equal to
/// 1 for a cube; with δ = 0 it is a barrier (infinite for σ ≤ 0), with δ > 0 it is finite for
/// inverted elements and their minimization untangles them. Returns η and dη/dJ.
fn eta(j: &[[f64; 3]; 3], d2: f64, grad: bool) -> (f64, [[f64; 3]; 3]) {
    let cof = [
        [
            j[1][1] * j[2][2] - j[1][2] * j[2][1],
            j[1][2] * j[2][0] - j[1][0] * j[2][2],
            j[1][0] * j[2][1] - j[1][1] * j[2][0],
        ],
        [
            j[0][2] * j[2][1] - j[0][1] * j[2][2],
            j[0][0] * j[2][2] - j[0][2] * j[2][0],
            j[0][1] * j[2][0] - j[0][0] * j[2][1],
        ],
        [
            j[0][1] * j[1][2] - j[0][2] * j[1][1],
            j[0][2] * j[1][0] - j[0][0] * j[1][2],
            j[0][0] * j[1][1] - j[0][1] * j[1][0],
        ],
    ];
    let s = j[0][0] * cof[0][0] + j[0][1] * cof[0][1] + j[0][2] * cof[0][2];
    let f: f64 = j.iter().flatten().map(|x| x * x).sum();
    let root = (s * s + 4.0 * d2).sqrt();
    let hs = 0.5 * (s + root);
    if !(hs > 1e-300) {
        return (f64::INFINITY, [[0.0; 3]; 3]);
    }
    let h23 = hs.cbrt().powi(2);
    let shape = f / (3.0 * h23);
    let e = shape + SIZE_WEIGHT * (1.0 / hs + hs);
    if !grad {
        return (e, [[0.0; 3]; 3]);
    }
    let hp = if root > 0.0 { 0.5 * (1.0 + s / root) } else { 1.0 };
    let a = 2.0 / (3.0 * h23);
    let b = (2.0 / 3.0 * shape / hs - SIZE_WEIGHT * (1.0 - 1.0 / (hs * hs))) * hp;
    let mut de = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            de[r][c] = a * j[r][c] - b * cof[r][c];
        }
    }
    (e, de)
}

/// Elements below this quality (`hex_quality`) have their nodes relaxed; the others (most of
/// the layer on flat faces, all of the core) are left as they are.
const RELAX_BELOW: f64 = 0.5;

/// Weight of the size term κ·(1/h(σ) + h(σ)) added to the shape measure in `eta` (minimal for
/// elements of the target size; keeps elements from collapsing while surface nodes slide).
const SIZE_WEIGHT: f64 = 0.05;

/// Node relaxation of a hexahedral mesh: minimizes the sum of `eta` over the corner and Gauss
/// point Jacobians of the elements around one node at a time.
struct Relax<'a> {
    elems: &'a [[u32; 8]],
    ne: &'a Csr,
    g: [[[f64; 3]; 8]; 16],
    /// 2 / target size (natural coordinates span 2)
    s: f64,
}

impl Relax<'_> {
    /// Objective of the elements around `v` with `v` at `x`, and its gradient with respect to `x`.
    fn eval(&self, nodes: &[V3], v: u32, x: V3, d2: f64, grad: bool) -> (f64, V3) {
        let (mut f, mut gr) = (0.0, [0.0; 3]);
        for &e in self.ne.row(v as usize) {
            let el = &self.elems[e as usize];
            let p: [V3; 8] = std::array::from_fn(|k| if el[k] == v { x } else { nodes[el[k] as usize] });
            for gk in &self.g {
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    for r in 0..3 {
                        for c in 0..3 {
                            j[r][c] += p[n][r] * gk[n][c];
                        }
                    }
                }
                for row in j.iter_mut() {
                    for x in row.iter_mut() {
                        *x *= self.s;
                    }
                }
                let (e, de) = eta(&j, d2, grad);
                f += e;
                if !f.is_finite() {
                    return (f64::INFINITY, [0.0; 3]);
                }
                if grad {
                    for n in 0..8 {
                        if el[n] == v {
                            for r in 0..3 {
                                gr[r] += self.s * (de[r][0] * gk[n][0] + de[r][1] * gk[n][1] + de[r][2] * gk[n][2]);
                            }
                        }
                    }
                }
            }
        }
        (f, gr)
    }

    /// Smallest det J (scaled) at the samples of the elements around `v`.
    fn min_det(&self, nodes: &[V3], v: u32) -> f64 {
        let mut m = f64::INFINITY;
        for &e in self.ne.row(v as usize) {
            let p = self.elems[e as usize].map(|k| nodes[k as usize]);
            for gk in &self.g {
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    for r in 0..3 {
                        for c in 0..3 {
                            j[r][c] += p[n][r] * gk[n][c] * self.s;
                        }
                    }
                }
                let d = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
                    - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
                    + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                m = m.min(d);
            }
        }
        m
    }

    /// One damped Newton step of node `v` within its entity (Hessian by differences of the
    /// analytic gradient in the allowed directions, backtracking line search with the node
    /// projected back onto its entity). True if the node moved.
    fn step(&self, nodes: &mut [V3], v: u32, ent: &Ent, solid: &Solid, pm: &PatchMap, h: f64) -> bool {
        let x0 = nodes[v as usize];
        let (basis, m) = ent_basis_stack(solid, h, ent, x0);
        if m == 0 {
            return false;
        }
        // regularization only where an element around the node is (nearly) inverted
        let eps = 0.01;
        let sm = self.min_det(nodes, v);
        let d2 = if sm < eps { eps * (eps - sm) } else { 0.0 };
        let (f0, g0) = self.eval(nodes, v, x0, d2, true);
        if !f0.is_finite() {
            return false;
        }
        let mut gr = [0.0f64; 3];
        let mut g2 = 0.0;
        for i in 0..m {
            gr[i] = dot(basis[i], g0);
            g2 += gr[i] * gr[i];
        }
        if g2.sqrt() * h < 1e-10 * f0 {
            return false;
        }
        let fd = 1e-5 * h;
        let mut hm = [[0.0f64; 3]; 3];
        for i in 0..m {
            let (_, gi) = self.eval(nodes, v, add(x0, scale(basis[i], fd)), d2, true);
            for k in 0..m {
                hm[k][i] = (dot(basis[k], gi) - gr[k]) / fd;
            }
        }
        for i in 0..m {
            for k in 0..i {
                let a = 0.5 * (hm[i][k] + hm[k][i]);
                hm[i][k] = a;
                hm[k][i] = a;
            }
        }
        // Levenberg damping until the reduced Hessian is positive definite (Cholesky)
        let tr = (0..m).map(|i| hm[i][i].abs()).sum::<f64>() / m as f64;
        let mut mu = 0.0;
        let dir = loop {
            let mut a = hm;
            for i in 0..m {
                a[i][i] += mu;
            }
            if let Some(x) = chol_solve(&a, &gr, m) {
                break x;
            }
            mu = if mu == 0.0 { 1e-6 * tr.max(1e-30) } else { mu * 10.0 };
            if mu > 1e12 * tr.max(1e-30) {
                return false;
            }
        };
        let mut st = [0.0; 3];
        for i in 0..m {
            st = sub(st, scale(basis[i], dir[i]));
        }
        let l = norm(st);
        if l > 0.3 * h {
            st = scale(st, 0.3 * h / l);
        }
        for a in [1.0, 0.5, 0.25, 0.1] {
            let Some(y) = place(solid, pm, h, ent, add(x0, scale(st, a))) else { continue };
            let (f, _) = self.eval(nodes, v, y, d2, false);
            if f < f0 - 1e-12 * f0.abs() {
                nodes[v as usize] = y;
                return true;
            }
        }
        false
    }
}

/// Solves the symmetric positive definite m×m system a·x = b (Cholesky); None if not positive.
fn chol_solve(a: &[[f64; 3]; 3], b: &[f64], m: usize) -> Option<[f64; 3]> {
    let mut l = [[0.0f64; 3]; 3];
    for i in 0..m {
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if !(s > 0.0) {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0; 3];
    for i in 0..m {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    let mut x = [0.0; 3];
    for i in (0..m).rev() {
        x[i] = (y[i] - (i + 1..m).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    Some(x)
}

/// Hexahedra of a CSG solid by a boundary layer on a grid ("pillowing"), after Maréchal 2009
/// ("Advances in octree-based all-hexahedral mesh generation: handling sharp features", IMR 18)
/// and Gao et al. 2019 ("Feature preserving octree-based hexahedral meshing", CGF 38(5)):
///
/// 1. the grid cells well inside the solid (all corners deeper than 0.4·`size`) form a core, made
///    manifold (no two cells meeting only along an edge or at a corner);
/// 2. one layer of hexahedra joins every boundary face of the core to its image on the surface
///    (the core vertices moved along their normals onto the surface);
/// 3. every surface face is labelled with the surface patch (box face, cylinder side or cap, ...)
///    that the ray along its core face normal hits; the labels are made consistent, so that the
///    faces of each smooth surface form one fan around every node and the patches met at a node
///    have an edge (corner) of the solid near it;
/// 4. a chart (the faces of one label) with a single face at a node on a sharp edge (or spanning
///    more than 150° at a corner) gets a sheet of hexahedra under it (pillowing), so that no face
///    has three corners on one edge curve;
/// 5. surface nodes are put on their patch, on the edge curve between two patches, or on the
///    corner of three, and the nodes of the elements below a quality of `RELAX_BELOW` are relaxed
///    by minimizing a regularized shape measure of every corner and Gauss-point Jacobian (`eta`:
///    untangles inverted elements, then keeps them valid), surface nodes sliding within their
///    patch or along their edge; a pattern search then raises the worst elements;
/// 6. where elements remain inverted or flat, the core cells near them are removed and the layer
///    rebuilt; if that fails too, the layer is built without feature capture (surface nodes free
///    on the surface: valid elements, faces across sharp edges reported as a jagged boundary).
///    The best of the attempts is kept.
///
/// Elements still inverted or with a flat corner, and regions too thin for a core, are reported
/// (warnings proposing tetrahedra).
fn hex_pillow(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let bb = solid.bbox();
    if !bb.is_valid() {
        return Err("empty geometry".into());
    }
    let h = p.size;
    let verbose = std::env::var("OMP_MESH_VERBOSE").is_ok();
    let t0 = std::time::Instant::now();
    let tick = |what: &str| {
        if verbose {
            eprintln!("hex mesh: {what} at {:.3} s", t0.elapsed().as_secs_f64());
        }
    };
    let pm = PatchMap::build(solid, h);
    let count_thin = |g: &Grid, core: &[bool], csdf: &[f64]| -> (usize, Option<V3>) {
        let ncell = g.n[0] * g.n[1] * g.n[2];
        let mut thin = 0usize;
        let mut thin_at = None;
        for c in 0..ncell {
            if csdf[c] < -0.15 * h && !core[c] {
                let [i, j, k] = g.cijk(c).map(|x| x as i64);
                let near = (-2..=2i64)
                    .any(|a| (-2..=2i64).any(|bb| (-2..=2i64).any(|cc| g.is(core, i + a, j + bb, k + cc))));
                if !near {
                    thin += 1;
                    thin_at = Some(add(g.at(i as usize, j as usize, k as usize), scale(g.d, 0.5)));
                }
            }
        }
        (thin, thin_at)
    };
    let build_grid = |dshift: [f64; 3]| -> Result<(Grid, Vec<f64>, Vec<f64>), String> {
        let (mut n, mut o, d) = lattice(bb.lo, bb.hi, h, false);
        for (k, f) in [0.2763932, 0.1458980, 0.3819660].into_iter().enumerate() {
            o[k] -= (f + dshift[k]) * h;
            n[k] += if dshift[k] > 0.0 { 2 } else { 1 };
        }
        let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
        if total > 3_000_000 {
            return Err(format!("element size {h} is too small for the part (≈{total} grid nodes)"));
        }
        let g = Grid { n, o, d };
        let phi: Vec<f64> = par_map(total, |v| {
            let [i, j, k] = g.vijk(v);
            solid.sdf(g.at(i, j, k))
        });
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let ncell = n[0] * n[1] * n[2];
        let csdf: Vec<f64> = par_map(ncell, |c| {
            let [i, j, k] = g.cijk(c);
            solid.sdf(add(g.at(i, j, k), scale(d, 0.5)))
        });
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        Ok((g, phi, csdf))
    };
    let core_at_margin = |g: &Grid, phi: &[f64], csdf: &[f64], margin: f64| -> (Vec<bool>, usize, usize, Option<V3>) {
        let ncell = g.n[0] * g.n[1] * g.n[2];
        let deep: Vec<bool> = (0..ncell)
            .map(|c| {
                let [i, j, k] = g.cijk(c);
                (0..8).all(|q| phi[g.corner(i, j, k, q)] < -margin * h)
            })
            .collect();
        let mut core = deep.clone();
        manifold_core(g, &mut core, csdf);
        let core_cnt = core.iter().filter(|&&c| c).count();
        let (thin, thin_at) = count_thin(g, &core, csdf);
        (deep, core_cnt, thin, thin_at)
    };
    // Default grid with full 0.4·h margin keeps thick solids unchanged; when thin regions remain
    // unmeshed, adaptively relax the margin (0.20·h, 0.15·h) and test half-cell origin shifts so
    // thin webs (e.g., t ~ 1.8–2.4·h) receive a manifold interior core.
    struct CoreCand {
        g: Grid,
        csdf: Vec<f64>,
        deep: Vec<bool>,
        cnt: usize,
        thin: usize,
        at: Option<V3>,
    }
    let is_better_core = |cnt: usize, thin: usize, cur: &CoreCand| {
        cnt > 0 && (cur.cnt == 0 || (thin, usize::MAX - cnt) < (cur.thin, usize::MAX - cur.cnt))
    };
    let (g0, phi0, csdf0) = build_grid([0.0, 0.0, 0.0])?;
    let (deep0, cnt0, thin0, at0) = core_at_margin(&g0, &phi0, &csdf0, 0.4);
    let mut best = CoreCand { g: g0, csdf: csdf0.clone(), deep: deep0, cnt: cnt0, thin: thin0, at: at0 };
    if best.thin > 0 || best.cnt == 0 {
        const SHIFTS: [[f64; 3]; 7] = [
            [0.0, 0.0, 0.5],
            [0.0, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
        ];
        // Build shifted grids once and search margins in descending quality order so thin webs
        // first attempt a centered core with generous pillow clearance before relaxing the margin.
        let mut shifted_grids: Vec<(Grid, Vec<f64>, Vec<f64>)> = Vec::with_capacity(SHIFTS.len());
        'search: for m in [0.4, 0.3, 0.20, 0.15] {
            if m < 0.4 {
                let (deep, cnt, thin, at) = core_at_margin(&g0, &phi0, &csdf0, m);
                if is_better_core(cnt, thin, &best) {
                    best = CoreCand { g: g0, csdf: csdf0.clone(), deep, cnt, thin, at };
                }
                if best.thin == 0 && best.cnt > 0 {
                    break 'search;
                }
            }
            if shifted_grids.is_empty() {
                for ds in SHIFTS {
                    if super::cancelled() {
                        return Err(super::CANCELLED.into());
                    }
                    shifted_grids.push(build_grid(ds)?);
                }
            }
            for (gs, phis, csdfs) in &shifted_grids {
                let (deep, cnt, thin, at) = core_at_margin(gs, phis, csdfs, m);
                if is_better_core(cnt, thin, &best) {
                    best = CoreCand { g: gs.clone(), csdf: csdfs.clone(), deep, cnt, thin, at };
                }
                if best.thin == 0 && best.cnt > 0 {
                    break 'search;
                }
            }
        }
    }
    let CoreCand { g, csdf, deep, cnt: init_core_cnt, thin: init_thin, at: init_thin_at } = best;
    let ncell = g.n[0] * g.n[1] * g.n[2];
    if init_core_cnt == 0 {
        return Err(format!(
            "the part is too thin for hexahedra of size {}: no grid cell lies deeper than 0.15 element sizes inside it. Reduce the element size or use tetrahedra.",
            fmt_num(h)
        ));
    }
    if init_thin >= 4 && init_thin * 50 > init_core_cnt {
        let w = init_thin_at
            .map(|x| format!(" (near ({}, {}, {}))", fmt_num(x[0]), fmt_num(x[1]), fmt_num(x[2])))
            .unwrap_or_default();
        return Err(format!(
            "the part is too thin for hexahedra of size {}: {init_thin} grid cells{w} cannot fit an interior core. Reduce the element size or use tetrahedra.",
            fmt_num(h)
        ));
    }
    tick("grid");
    // attempt 0: the full method; 1: the same with the core cells near inverted elements removed
    // (a thicker layer there); 2: without feature capture, surface nodes free to slide on the
    // surface (valid elements where the geometry is too fine for the element size; faces across
    // sharp edges are reported as a jagged boundary). The best mesh is kept.
    let mut removed = vec![false; ncell];
    let mut out: Option<(HexBuild, Vec<bool>, (usize, usize, f64))> = None;
    for attempt in 0..3 {
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let free = attempt == 2;
        let mut core: Vec<bool> = (0..ncell).map(|c| deep[c] && !(attempt == 1 && removed[c])).collect();
        manifold_core(&g, &mut core, &csdf);
        if !core.iter().any(|c| *c) {
            if out.is_some() {
                continue;
            }
            return Err(format!(
                "the part is too thin for hexahedra of size {}: no grid cell lies deeper than 0.15 element sizes inside it. Reduce the element size or use tetrahedra.",
                fmt_num(h)
            ));
        }
        let (mut b, grid_of, ncore) = pillow_layer(&g, &core, solid, &pm, h);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        tick("pillow layer");
        let mut conflicts = 0;
        let mut done: Vec<u16> = vec![];
        let (ent, unresolved) = if free {
            let mut ent = vec![Ent::Free; b.nodes.len()];
            for (vi, v) in b.surface_nodes().into_iter().enumerate() {
                if vi & 63 == 0 && super::cancelled() {
                    return Err(super::CANCELLED.into());
                }
                b.nodes[v as usize] = solid.project(b.nodes[v as usize], h);
                ent[v as usize] = Ent::Surf(vec![]);
            }
            (ent, 0)
        } else {
            conflicts = fix_labels(&mut b, solid, &pm, h);
            if super::cancelled() {
                return Err(super::CANCELLED.into());
            }
            tick("labels");
            for _ in 0..2 {
                if super::cancelled() {
                    return Err(super::CANCELLED.into());
                }
                let def: Vec<u16> =
                    deficient_labels(&b, solid, &pm, h).into_iter().filter(|l| !done.contains(l)).collect();
                if def.is_empty() {
                    break;
                }
                for l in def {
                    if super::cancelled() {
                        return Err(super::CANCELLED.into());
                    }
                    insert_sheet(&mut b, l);
                    done.push(l);
                }
            }
            tick("sheets");
            surface_entities(&mut b, solid, &pm, h)
        };
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        tick("surface nodes");
        relax_layer(&mut b, solid, &pm, h, ncore, &ent);
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        tick("relaxation");
        let q: Vec<f64> = par_map(b.elems.len(), |e| hex_quality(&b.elem_x(e)));
        let bad: Vec<usize> = (0..b.elems.len()).filter(|e| q[*e] <= 0.0).collect();
        let invalid = (0..b.elems.len()).filter(|e| q[*e] <= 0.0 && hex_gauss_jacobian(&b.elem_x(*e)) <= 0.0).count();
        let key = (invalid, bad.len(), -q.iter().fold(f64::INFINITY, |a, x| a.min(*x)));
        if verbose {
            eprintln!(
                "hex mesh attempt {attempt}: {} elements, {conflicts} label conflicts, {unresolved} surface nodes off their patches, sheets under {:?}, {} inverted or flat",
                b.elems.len(),
                done,
                bad.len()
            );
        }
        let better = out
            .as_ref()
            .is_none_or(|o| key.0 < o.2.0 || (key.0 == o.2.0 && (key.1 < o.2.1 || (key.1 == o.2.1 && key.2 < o.2.2))));
        let ok = bad.is_empty();
        if better {
            out = Some((b.clone(), core.clone(), key));
        }
        if ok {
            break;
        }
        if attempt == 0 {
            // thicker layer where elements stay inverted: the core cells around their nodes go
            for e in bad {
                for v in b.elems[e] {
                    let Some(gv) = grid_of.get(&v) else { continue };
                    let [i, j, k] = g.vijk(*gv).map(|x| x as i64);
                    for c in 0..8i64 {
                        let (a, bb, cc) = (i - 1 + (c & 1), j - 1 + ((c >> 1) & 1), k - 1 + ((c >> 2) & 1));
                        if g.is(&core, a, bb, cc) {
                            removed[g.cid(a as usize, bb as usize, cc as usize)] = true;
                        }
                    }
                }
            }
        }
    }
    let (b, core, _) = out.expect("at least one attempt");
    // regions too thin for the core (inside, but more than two cells from it): not meshed
    let (thin, thin_at) = count_thin(&g, &core, &csdf);
    let mut m = Mesh {
        nodes: b.nodes,
        elems: b.elems.iter().map(|e| e.to_vec()).collect(),
        shape: ElemShape::Hex8,
        ..Default::default()
    };
    m.compact();
    m.finalize();
    tick("done");
    // validity: det J at the Gauss points (integration), and the corners (distortion)
    let (mut invalid, mut flat, mut at_invalid, mut at_flat) = (0, 0, None, None);
    for e in &m.elems {
        let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
        let centre = || scale(x.iter().fold([0.0; 3], |a, y| add(a, *y)), 0.125);
        if hex_gauss_jacobian(&x) <= 0.0 {
            invalid += 1;
            at_invalid = at_invalid.or(Some(centre()));
        } else if hex_scaled_jacobian(&x) <= 0.0 {
            flat += 1;
            at_flat = at_flat.or(Some(centre()));
        }
    }
    let near = |at: Option<V3>| {
        at.map(|x| format!(" near ({}, {}, {})", fmt_num(x[0]), fmt_num(x[1]), fmt_num(x[2]))).unwrap_or_default()
    };
    // an element that is invalid at a Gauss point gives a wrong (or negative) stiffness and mass: the model check turns this warning into an error
    if invalid > 0 {
        m.warnings.push(format!("invalid hexahedra: {invalid} hexahedra of the boundary layer{} have a non-positive Jacobian determinant at a Gauss point (the layer cannot follow a curved edge of the solid): use tetrahedra, or a finer mesh (smaller element size)", near(at_invalid)));
    }
    if flat > 0 {
        m.warnings.push(format!("flat hexahedron corners: {flat} hexahedra of the boundary layer{} have a flat corner (strongly distorted, still valid at the Gauss points): use tetrahedra, or a smaller element size", near(at_flat)));
    }
    if thin > 0 {
        let w = thin_at
            .map(|x| format!(" (near ({}, {}, {}))", fmt_num(x[0]), fmt_num(x[1]), fmt_num(x[2])))
            .unwrap_or_default();
        m.warnings.push(format!("{thin} grid cells of the part{w} are too thin for the hexahedral core and are not meshed: use tetrahedra or a smaller element size"));
    }
    if p.min_size < 0.99 * h {
        m.warnings.push("hexahedral meshes are uniform: minimum size and growth rate apply to tetrahedra only".into());
    }
    Ok(m)
}

/// Core hexahedra and one layer of hexahedra from the core boundary to the surface, the surface
/// faces labelled with the patch they face. Returns the mesh, the grid vertex of every core node
/// and the number of core hexahedra (they come first).
fn pillow_layer(g: &Grid, core: &[bool], solid: &Solid, pm: &PatchMap, h: f64) -> (HexBuild, HashMap<u32, usize>, usize) {
    let n = g.n;
    let mut node_of: HashMap<usize, u32> = HashMap::new();
    let mut grid_of: HashMap<u32, usize> = HashMap::new();
    let mut nodes: Vec<V3> = vec![];
    let mut elems: Vec<[u32; 8]> = vec![];
    let mut quads: Vec<[u32; 4]> = vec![];
    let mut qnorm: Vec<V3> = vec![];
    let faces: [([usize; 4], (i64, i64, i64)); 6] = [
        ([0, 3, 2, 1], (0, 0, -1)),
        ([4, 5, 6, 7], (0, 0, 1)),
        ([0, 1, 5, 4], (0, -1, 0)),
        ([1, 2, 6, 5], (1, 0, 0)),
        ([2, 3, 7, 6], (0, 1, 0)),
        ([3, 0, 4, 7], (-1, 0, 0)),
    ];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if !core[g.cid(i, j, k)] {
                    continue;
                }
                let e: [u32; 8] = std::array::from_fn(|c| {
                    let gv = g.corner(i, j, k, c);
                    *node_of.entry(gv).or_insert_with(|| {
                        let [a, b, cc] = g.vijk(gv);
                        nodes.push(g.at(a, b, cc));
                        grid_of.insert((nodes.len() - 1) as u32, gv);
                        (nodes.len() - 1) as u32
                    })
                });
                for (f, dn) in faces {
                    if !g.is(core, i as i64 + dn.0, j as i64 + dn.1, k as i64 + dn.2) {
                        quads.push(f.map(|c| e[c]));
                        qnorm.push([dn.0 as f64, dn.1 as f64, dn.2 as f64]);
                    }
                }
                elems.push(e);
            }
        }
    }
    let ncore = elems.len();
    // images of the core boundary vertices: along the vertex normal onto the surface
    let mut vnorm: HashMap<u32, V3> = HashMap::new();
    for (q, nq) in quads.iter().zip(&qnorm) {
        for v in q {
            let e = vnorm.entry(*v).or_insert([0.0; 3]);
            *e = add(*e, *nq);
        }
    }
    let mut bv: Vec<u32> = vnorm.keys().copied().collect();
    bv.sort_unstable();
    let imgs: Vec<V3> = par_map(bv.len(), |i| {
        let x = nodes[bv[i] as usize];
        ray_exit(solid, x, unit(vnorm[&bv[i]]), h, 4.0 * h)
            .or_else(|| ray_star(solid, x, h, 100.0 * h).first().map(|r| r.1))
            .unwrap_or(x)
    });
    let mut img: HashMap<u32, u32> = HashMap::new();
    for (v, y) in bv.iter().zip(imgs) {
        nodes.push(y);
        img.insert(*v, (nodes.len() - 1) as u32);
    }
    // patch label of every surface face: the patch hit by the ray along the core face normal
    let lc: Vec<(u16, Vec<u16>)> = par_map(quads.len(), |qi| {
        let q = quads[qi];
        let c = scale(q.iter().fold([0.0; 3], |a, v| add(a, nodes[*v as usize])), 0.25);
        let l = face_label(solid, pm, c, qnorm[qi], h);
        // the patches near the face (coincident/coplanar ones share their canonical label)
        let mut cand = vec![l];
        for (_, y) in ray_star(solid, c, h, 3.0 * h) {
            let ps = pm.patches_at(solid, y, 1e-6 * h);
            for &k in &ps {
                let nk = solid.patch_normal(k as usize, y, 1e-7 * h);
                let kk = ps
                    .iter()
                    .copied()
                    .filter(|j| dot(solid.patch_normal(*j as usize, y, 1e-7 * h), nk).abs() > 0.999)
                    .min()
                    .unwrap_or(k);
                if !cand.contains(&kk) {
                    cand.push(kk);
                }
            }
        }
        (l, cand)
    });
    let (labels, cand): (Vec<u16>, Vec<Vec<u16>>) = lc.into_iter().unzip();
    let mut outer = vec![];
    for q in &quads {
        elems.push([q[0], q[1], q[2], q[3], img[&q[0]], img[&q[1]], img[&q[2]], img[&q[3]]]);
        outer.push(((elems.len() - 1) as u32, 1u8));
    }
    (HexBuild { nodes, elems, outer, label: labels, cand }, grid_of, ncore)
}

/// Entity of every surface node from the labels of its faces (smooth surface, edge curve between
/// two, corner of three or more), and the node placed on it. Returns the entities (Free for
/// interior nodes) and the number of nodes that could not be placed (left on the nearest surface
/// point).
fn surface_entities(b: &mut HexBuild, solid: &Solid, pm: &PatchMap, h: f64) -> (Vec<Ent>, usize) {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let sv = b.surface_nodes();
    let mut ent = vec![Ent::Free; b.nodes.len()];
    let mut groups: HashMap<u32, Vec<Vec<u16>>> = HashMap::new();
    for &v in &sv {
        let np = node_patches(b, &nq, &eq, solid, h, v);
        let e = match np.groups.len() {
            1 => Ent::Surf(np.groups[0].clone()),
            2 => Ent::Curve(np.groups[0].clone(), np.groups[1].clone()),
            _ => Ent::Fixed,
        };
        ent[v as usize] = e;
        groups.insert(v, np.groups);
    }
    // surface neighbours of every node
    let nbr: HashMap<u32, Vec<u32>> = sv
        .iter()
        .map(|&v| {
            let mut w: Vec<u32> =
                nq.row(v as usize).iter().flat_map(|q| b.quad(*q as usize)).filter(|x| *x != v).collect();
            w.sort_unstable();
            w.dedup();
            (v, w)
        })
        .collect();
    let mut failed = 0;
    // corners, then edge nodes, then surface nodes; a node whose nearest point of its entity is
    // off the true surface (past the end of an edge, beyond the rim of a face) is tried again
    // from points towards its neighbours
    for pass in 0..3 {
        if super::cancelled() {
            return (ent, failed);
        }
        for (vi, &v) in sv.iter().enumerate() {
            if vi & 63 == 0 && super::cancelled() {
                return (ent, failed);
            }
            let rank = match &ent[v as usize] {
                Ent::Fixed => 0,
                Ent::Curve(..) => 1,
                _ => 2,
            };
            if rank != pass {
                continue;
            }
            let x = b.nodes[v as usize];
            let mut y = if rank == 0 {
                corner_point(solid, pm, h, &groups[&v], x)
            } else {
                place_strict(solid, pm, h, &ent[v as usize], x)
            };
            if y.is_none() && rank > 0 {
                let nb = &nbr[&v];
                let m =
                    scale(nb.iter().fold([0.0; 3], |a, w| add(a, b.nodes[*w as usize])), 1.0 / nb.len().max(1) as f64);
                y = [0.25, 0.5, 0.75, 1.0]
                    .into_iter()
                    .find_map(|s| place_strict(solid, pm, h, &ent[v as usize], add(x, scale(sub(m, x), s))));
            }
            match y {
                Some(y) => b.nodes[v as usize] = y,
                None => {
                    // no consistent place (a feature too small for the elements): the node slides
                    // freely on the surface
                    failed += 1;
                    b.nodes[v as usize] = solid.project(x, h);
                    ent[v as usize] = Ent::Surf(vec![]);
                }
            }
        }
    }
    (ent, failed)
}

/// Relaxes the nodes of the boundary layer and of the outer two rings of the core (`relax`),
/// caching per-element quality and updating only the elements around moved vertices.
fn relax_layer(b: &mut HexBuild, solid: &Solid, pm: &PatchMap, h: f64, ncore: usize, ent: &[Ent]) {
    let ne = b.node_elems();
    // active nodes: those of the layer elements and of core elements touching them, twice
    let mut act = vec![false; b.nodes.len()];
    for e in ncore..b.elems.len() {
        for v in b.elems[e] {
            act[v as usize] = true;
        }
    }
    for _ring in 0..2 {
        let mut add_: Vec<u32> = vec![];
        for e in 0..ncore {
            if b.elems[e].iter().any(|v| act[*v as usize]) {
                add_.extend(b.elems[e]);
            }
        }
        for v in add_ {
            act[v as usize] = true;
        }
    }
    let rx = Relax { elems: &b.elems, ne: &ne, g: hex_sample_grads(), s: 2.0 / h };
    let nodes = &mut b.nodes;
    let mut q: Vec<f64> = par_map(rx.elems.len(), |e| hex_quality(&rx.elems[e].map(|k| nodes[k as usize])));
    if super::cancelled() {
        return;
    }
    let update_star_q = |q: &mut [f64], nodes: &[V3], v: u32| {
        for &e in rx.ne.row(v as usize) {
            q[e as usize] = hex_quality(&rx.elems[e as usize].map(|k| nodes[k as usize]));
        }
    };
    // sweeps over the nodes of the elements still below a good quality (most of the layer on
    // flat faces is boxes already, and the core is cubes)
    let mut mark = vec![false; nodes.len()];
    for sweep in 0..20 {
        if sweep >= 12 && q.iter().all(|&x| x > 0.0) {
            break;
        }
        if super::cancelled() {
            return;
        }
        mark.fill(false);
        for (e, el) in rx.elems.iter().enumerate() {
            if q[e] < RELAX_BELOW {
                for v in el {
                    mark[*v as usize] = act[*v as usize];
                }
            }
        }
        let mut moved = 0;
        for v in 0..nodes.len() as u32 {
            if v & 63 == 0 && super::cancelled() {
                return;
            }
            if mark[v as usize] && rx.step(nodes, v, &ent[v as usize], solid, pm, h) {
                update_star_q(&mut q, nodes, v);
                moved += 1;
            }
        }
        if moved == 0 {
            break;
        }
    }
    // the poor elements: more sweeps on their nodes
    for _round in 0..20 {
        if super::cancelled() {
            return;
        }
        let mut poor: Vec<u32> = (0..rx.elems.len())
            .filter(|&e| q[e] < 0.2)
            .flat_map(|e| rx.elems[e])
            .collect();
        if poor.is_empty() {
            break;
        }
        poor.sort_unstable();
        poor.dedup();
        let mut moved = 0;
        for (pi, &v) in poor.iter().enumerate() {
            if pi & 31 == 0 && super::cancelled() {
                return;
            }
            for _ in 0..3 {
                if rx.step(nodes, v, &ent[v as usize], solid, pm, h) {
                    update_star_q(&mut q, nodes, v);
                    moved += 1;
                } else {
                    break;
                }
            }
        }
        if moved == 0 {
            break;
        }
    }
    // the worst elements: a pattern search on their nodes for the largest smallest quality around
    // each (the shape measure above favours the average)
    let star_q = |nodes: &[V3], v: u32| {
        rx.ne
            .row(v as usize)
            .iter()
            .map(|e| hex_quality(&rx.elems[*e as usize].map(|k| nodes[k as usize])))
            .fold(f64::INFINITY, f64::min)
    };
    for _round in 0..12 {
        if super::cancelled() {
            return;
        }
        let mut poor: Vec<u32> = (0..rx.elems.len())
            .filter(|&e| q[e] < 0.15)
            .flat_map(|e| rx.elems[e])
            .collect();
        if poor.is_empty() {
            break;
        }
        poor.sort_unstable();
        poor.dedup();
        let mut improved = 0;
        for (pi, &v) in poor.iter().enumerate() {
            if pi & 15 == 0 && super::cancelled() {
                return;
            }
            let e = &ent[v as usize];
            let x0 = nodes[v as usize];
            let (basis, m) = ent_basis_stack(solid, h, e, x0);
            if m == 0 {
                continue;
            }
            let q0 = star_q(nodes, v);
            let mut best = (q0, x0);
            let steps: &[f64] = if q0 <= 0.0 {
                &[0.2, 0.1, 0.05, 0.02, 0.005]
            } else {
                &[0.2, 0.1, 0.05, 0.02]
            };
            for &frac in steps {
                let st = frac * h;
                for &d in &basis[..m] {
                    for sg in [-1.0, 1.0] {
                        let Some(y) = place(solid, pm, h, e, add(x0, scale(d, sg * st))) else { continue };
                        nodes[v as usize] = y;
                        let qv = star_q(nodes, v);
                        if qv > best.0 {
                            best = (qv, y);
                        }
                    }
                }
                if best.0 > q0 {
                    break;
                }
            }
            // If axial directions stall on a pinched element, also probe basis diagonals and
            // relaxation toward the surrounding element centroid.
            if best.0 <= q0 && q0 <= 0.05 {
                let mut diags: Vec<V3> = Vec::new();
                for i in 0..m {
                    for j in (i + 1)..m {
                        diags.push(unit(add(basis[i], basis[j])));
                        diags.push(unit(sub(basis[i], basis[j])));
                    }
                }
                let mut avg = [0.0; 3];
                let mut cnt = 0usize;
                for &ei in rx.ne.row(v as usize) {
                    for &w in &rx.elems[ei as usize] {
                        if w != v {
                            avg = add(avg, nodes[w as usize]);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let pull = sub(scale(avg, 1.0 / cnt as f64), x0);
                    if norm(pull) > 1e-12 * h {
                        diags.push(unit(pull));
                    }
                }
                for &frac in &[0.35, 0.18, 0.08, 0.03] {
                    let st = frac * h;
                    for &d in &diags {
                        for sg in [-1.0, 1.0] {
                            let Some(y) = place(solid, pm, h, e, add(x0, scale(d, sg * st))) else { continue };
                            nodes[v as usize] = y;
                            let qv = star_q(nodes, v);
                            if qv > best.0 {
                                best = (qv, y);
                            }
                        }
                    }
                    if best.0 > q0 {
                        break;
                    }
                }
            }
            nodes[v as usize] = best.1;
            if best.0 > q0 {
                update_star_q(&mut q, nodes, v);
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }
}

/// Smallest det J of a quadratic element (10-node tetrahedron or 20-node hexahedron) relative to
/// its straight-sided corner element.
fn quad_min_jacobian(x: &[V3]) -> f64 {
    if x.len() == 20 { hex20_min_jacobian(x) } else { tet10_min_jacobian(x) }
}

/// Smallest det J of a 20-node hexahedron (corners, then mid-edges 01 12 23 30 45 56 67 74 04 15 26
/// 37) at its nodes, centre and 3×3×3 Gauss points, relative to that of its straight-sided (8-node)
/// shape there.
fn hex20_min_jacobian(x: &[V3]) -> f64 {
    let c: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let edges = ElemShape::Hex20.mid_edges();
    let mut nat: Vec<[f64; 3]> = c.to_vec();
    for e in edges {
        nat.push([(c[e[0]][0] + c[e[1]][0]) * 0.5, (c[e[0]][1] + c[e[1]][1]) * 0.5, (c[e[0]][2] + c[e[1]][2]) * 0.5]);
    }
    // gradients of the serendipity shape functions at r = (ξ, η, ζ)
    let grad20 = |r: [f64; 3]| -> Vec<[f64; 3]> {
        (0..20)
            .map(|i| {
                let s = nat[i];
                if i < 8 {
                    let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                    let g = r[0] * s[0] + r[1] * s[1] + r[2] * s[2] - 2.0;
                    std::array::from_fn(|k| {
                        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                        0.125 * s[k] * f[a] * f[b] * (g + f[k])
                    })
                } else {
                    // the mid node's zero natural coordinate: (1 − r_m²)·(1 + r_a s_a)(1 + r_b s_b)/4
                    let mz = (0..3).find(|k| s[*k] == 0.0).unwrap();
                    let (a, b) = ((mz + 1) % 3, (mz + 2) % 3);
                    let (fa, fb, q) = (1.0 + r[a] * s[a], 1.0 + r[b] * s[b], 1.0 - r[mz] * r[mz]);
                    let mut g = [0.0; 3];
                    g[mz] = -0.5 * r[mz] * fa * fb;
                    g[a] = 0.25 * q * s[a] * fb;
                    g[b] = 0.25 * q * fa * s[b];
                    g
                }
            })
            .collect()
    };
    let grad8 = |r: [f64; 3]| -> Vec<[f64; 3]> {
        (0..8)
            .map(|i| {
                let s = c[i];
                let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                std::array::from_fn(|k| 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3])
            })
            .collect()
    };
    let det = |g: &[[f64; 3]]| {
        let mut j = [[0.0f64; 3]; 3];
        for (n, gn) in g.iter().enumerate() {
            for r in 0..3 {
                for cc in 0..3 {
                    j[r][cc] += x[n][r] * gn[cc];
                }
            }
        }
        j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0])
    };
    // nodes, centre and the 3×3×3 Gauss points (integration needs det J > 0 there)
    let mut pts = nat.clone();
    pts.push([0.0; 3]);
    let gp = 0.6f64.sqrt();
    for a in [-gp, 0.0, gp] {
        for b in [-gp, 0.0, gp] {
            for e in [-gp, 0.0, gp] {
                pts.push([a, b, e]);
            }
        }
    }
    let mut worst = f64::INFINITY;
    let scale8 = det(&grad8([0.0; 3])).abs().max(1e-300);
    for r in pts {
        let (d8, d20) = (det(&grad8(r)), det(&grad20(r)));
        if d8 > 1e-3 * scale8 {
            worst = worst.min(d20 / d8);
        } else if d20 < d8 {
            // a corner already flat in the straight element: curving must not make it worse
            return 0.0;
        }
    }
    if worst.is_finite() { worst } else { 1.0 }
}

// ------------------------------------------------------------------ multi-region 3D meshing

type MultiDomain3<'a> = super::geom::MultiDomain<'a, Solid, V3>;

fn is_even_perm4(orig: [u32; 4], perm: [u32; 4]) -> bool {
    let mut idx = [0usize; 4];
    for (i, &p) in perm.iter().enumerate() {
        idx[i] = orig.iter().position(|&x| x == p).unwrap_or(0);
    }
    let mut inv = 0usize;
    for i in 0..4 {
        for j in (i + 1)..4 {
            if idx[i] > idx[j] {
                inv += 1;
            }
        }
    }
    inv % 2 == 0
}

fn edge_root_union_3d<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, v_in: V3, v_out: V3) -> (V3, f64) {
    let (mut t0, mut t1) = (0.0, 1.0);
    for _ in 0..48 {
        let tm = 0.5 * (t0 + t1);
        let p = add(v_in, scale(sub(v_out, v_in), tm));
        if dom.union_sdf(p) <= 0.0 {
            t0 = tm;
        } else {
            t1 = tm;
        }
    }
    let t = 0.5 * (t0 + t1);
    (add(v_in, scale(sub(v_out, v_in), t)), t)
}

/// Effective interface function between regions `lu` and `lv` (`lu, lv < dom.m`) ignoring
/// clamping by any higher-priority region `k > max(lu, lv)` so grazing through a higher-priority
/// region cannot create a flat-zero plateau.
fn interface_fn_prefix<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, lu: usize, lv: usize, p: V3) -> f64 {
    if lu == lv {
        return 0.0;
    }
    let lo = lu.min(lv);
    let hi = lu.max(lv);
    let mut suf = f64::NEG_INFINITY;
    let mut p_lu = 0.0;
    let mut p_lv = 0.0;
    for i in (lo..=hi).rev() {
        let r = dom.regions[i].1.eval_sdf(p);
        let v = r.max(suf);
        if i == lu {
            p_lu = v;
        }
        if i == lv {
            p_lv = v;
        }
        suf = suf.max(-r);
    }
    p_lu - p_lv
}

fn edge_root_fn_3d<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, lu: usize, lv: usize, a: V3, b: V3) -> (V3, f64) {
    if lu == dom.m {
        let (pt, t) = edge_root_union_3d(dom, b, a);
        return (pt, 1.0 - t);
    }
    if lv == dom.m {
        return edge_root_union_3d(dom, a, b);
    }
    let l = dist(a, b);
    let at = |t: f64| add(a, scale(sub(b, a), t));
    let (mut t0, mut f0) = (0.0, interface_fn_prefix(dom, lu, lv, a));
    let (mut t1, mut f1) = (1.0, interface_fn_prefix(dom, lu, lv, b));
    let mut side = 0i32;
    let mut t = 0.5;
    for _ in 0..80 {
        t = if (f1 - f0).abs() > 0.0 { (t0 * f1 - t1 * f0) / (f1 - f0) } else { 0.5 * (t0 + t1) };
        if !(t > t0 && t < t1) {
            t = 0.5 * (t0 + t1);
        }
        let f = interface_fn_prefix(dom, lu, lv, at(t));
        if f.abs() <= 1e-13 * l || (t1 - t0) <= 1e-14 {
            break;
        }
        if (f < 0.0) == (f0 < 0.0) {
            t0 = t;
            f0 = f;
            if side == 1 {
                f1 *= 0.5;
            }
            side = 1;
        } else {
            t1 = t;
            f1 = f;
            if side == -1 {
                f0 *= 0.5;
            }
            side = -1;
        }
    }
    (at(t), t)
}

/// Barycentric coordinates of projection of `pt` onto triangle `(pa, pb, pe)` in 3D.
fn bary_tri_3d(pa: V3, pb: V3, pe: V3, pt: V3) -> [f64; 3] {
    let e0 = sub(pa, pe);
    let e1 = sub(pb, pe);
    let rhs = sub(pt, pe);
    let m00 = dot(e0, e0);
    let m01 = dot(e0, e1);
    let m11 = dot(e1, e1);
    let det = m00 * m11 - m01 * m01;
    if det.abs() < 1e-24 {
        return [1.0 / 3.0; 3];
    }
    let r0 = dot(e0, rhs);
    let r1 = dot(e1, rhs);
    let l0 = (r0 * m11 - m01 * r1) / det;
    let l1 = (m00 * r1 - r0 * m01) / det;
    [l0, l1, 1.0 - l0 - l1]
}

fn solve_3x3(mut a: [[f64; 4]; 3]) -> Option<V3> {
    for c in 0..3 {
        let piv = (c..3).max_by(|i, j| a[*i][c].abs().total_cmp(&a[*j][c].abs())).unwrap();
        a.swap(c, piv);
        if a[c][c].abs() < 1e-16 {
            return None;
        }
        for r in 0..3 {
            if r != c {
                let f = a[r][c] / a[c][c];
                for j in c..4 {
                    a[r][j] -= f * a[c][j];
                }
            }
        }
    }
    Some([a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]])
}

fn bary_tet_3d(pts: [V3; 4], q: V3) -> Option<[f64; 4]> {
    let e0 = sub(pts[1], pts[0]);
    let e1 = sub(pts[2], pts[0]);
    let e2 = sub(pts[3], pts[0]);
    let rhs = sub(q, pts[0]);
    let mat = [[e0[0], e1[0], e2[0], rhs[0]], [e0[1], e1[1], e2[1], rhs[1]], [e0[2], e1[2], e2[2], rhs[2]]];
    let [l1, l2, l3] = solve_3x3(mat)?;
    Some([1.0 - l1 - l2 - l3, l1, l2, l3])
}

/// Evaluates the 2-component triple-junction residual for sorted region labels
/// `sorted = [r0, r1, r2]` (`r0 < r1 < r2`) without clamping `(r0, r1)` by `r2`, preventing
/// flat-zero Jacobian degeneracy inside `r2`.
fn eval_triple_residual_3d<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, sorted: [usize; 3], p: V3) -> [f64; 2] {
    let [r0, r1, r2] = sorted;
    let mut suf_no2 = f64::NEG_INFINITY;
    let mut suf_all = f64::NEG_INFINITY;
    let mut p0_no2 = 0.0;
    let mut p1_no2 = 0.0;
    let mut p2_all = 0.0;
    for i in (r0..dom.m).rev() {
        let r = dom.regions[i].1.eval_sdf(p);
        let v_all = r.max(suf_all);
        if i == r2 {
            p2_all = v_all;
        }
        suf_all = suf_all.max(-r);

        if i != r2 {
            let v_no2 = r.max(suf_no2);
            if i == r1 {
                p1_no2 = v_no2;
            } else if i == r0 {
                p0_no2 = v_no2;
            }
            suf_no2 = suf_no2.max(-r);
        }
    }
    [p0_no2 - p1_no2, p2_all - 0.5 * (p0_no2 + p1_no2)]
}

/// Evaluates the 3-component quadruple-junction residual for sorted region labels
/// `sorted = [r0, r1, r2, r3]` (`r0 < r1 < r2 < r3`) without clamping lower pairs by higher
/// junction labels, preventing flat-zero Jacobian degeneracy inside `r2` or `r3`.
fn eval_quad_residual_3d<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, sorted: [usize; 4], p: V3) -> [f64; 3] {
    let [r0, r1, r2, r3] = sorted;
    let mut suf_01 = f64::NEG_INFINITY;
    let mut suf_2 = f64::NEG_INFINITY;
    let mut suf_3 = f64::NEG_INFINITY;
    let (mut p0, mut p1, mut p2, mut p3) = (0.0, 0.0, 0.0, 0.0);
    for i in (r0..dom.m).rev() {
        let r = dom.regions[i].1.eval_sdf(p);
        let v3 = r.max(suf_3);
        if i == r3 {
            p3 = v3;
        }
        suf_3 = suf_3.max(-r);

        if i != r3 {
            let v2 = r.max(suf_2);
            if i == r2 {
                p2 = v2;
            }
            suf_2 = suf_2.max(-r);
        }

        if i != r3 && i != r2 {
            let v01 = r.max(suf_01);
            if i == r1 {
                p1 = v01;
            } else if i == r0 {
                p0 = v01;
            }
            suf_01 = suf_01.max(-r);
        }
    }
    [p0 - p1, p2 - 0.5 * (p0 + p1), p3 - (p0 + p1 + p2) / 3.0]
}

fn triple_point_with_ext_3d<S: SdfEval<V3>>(
    dom: &MultiDomain<'_, S, V3>,
    a: usize,
    b: usize,
    pa: V3,
    pb: V3,
    pe: V3,
) -> V3 {
    let (c_ae, _) = edge_root_union_3d(dom, pa, pe);
    let (c_be, _) = edge_root_union_3d(dom, pb, pe);
    let eps = 1e-4;
    let c_ae_in = add(c_ae, scale(sub(pa, c_ae), eps));
    let c_be_in = add(c_be, scale(sub(pb, c_be), eps));
    let fa = interface_fn_prefix(dom, a, b, c_ae_in);
    let fb = interface_fn_prefix(dom, a, b, c_be_in);
    let u = if fa * fb < 0.0 {
        let (_, u) = edge_root_fn_3d(dom, a, b, c_ae_in, c_be_in);
        u.clamp(0.02, 0.98)
    } else if fa >= 0.0 && fb >= 0.0 {
        0.02
    } else {
        0.98
    };
    let q = add(c_ae, scale(sub(c_be, c_ae), u));
    let h_tri = dist(pa, pb).max(dist(pa, pe)).max(1e-12);
    let mut lam = if fa * fb < 0.0 && dom.union_sdf(q).abs() > 1e-6 * h_tri {
        // When c_ae and c_be sit on different outer faces or a curved boundary, trace the
        // union_sdf == 0 curve inside triangle (pa, pb, pe) directly via rays from [pa, pb] -> pe.
        let (mut s0, mut s1) = (0.0, 1.0);
        let mut p_s = q;
        for _ in 0..32 {
            let sm = 0.5 * (s0 + s1);
            let base = add(pa, scale(sub(pb, pa), sm));
            let (pt, _) = edge_root_union_3d(dom, base, pe);
            p_s = pt;
            let fm = interface_fn_prefix(dom, a, b, add(pt, scale(sub(base, pt), eps)));
            if fm.abs() <= 1e-12 * h_tri {
                break;
            }
            if (fm < 0.0) == (fa < 0.0) {
                s0 = sm;
            } else {
                s1 = sm;
            }
        }
        bary_tri_3d(pa, pb, pe, p_s)
    } else {
        let mut lam = bary_tri_3d(pa, pb, pe, q);
        let sum01 = (lam[0] + lam[1]).max(1e-12);
        let dir_base = add(scale(pa, lam[0] / sum01), scale(pb, lam[1] / sum01));
        if dom.union_sdf(dir_base) <= 0.0 && dom.union_sdf(pe) > 0.0 {
            let (pt, _) = edge_root_union_3d(dom, dir_base, pe);
            lam = bary_tri_3d(pa, pb, pe, pt);
        }
        lam
    };
    for l in &mut lam {
        *l = (*l).max(1e-4);
    }
    let s: f64 = lam.iter().sum();
    for l in &mut lam {
        *l /= s;
    }
    add(add(scale(pa, lam[0]), scale(pb, lam[1])), scale(pe, lam[2]))
}

fn triple_point_3d_face<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, vs: [usize; 3], pts: [V3; 3]) -> V3 {
    if let Some(ei) = vs.iter().position(|&l| l == dom.m) {
        let i0 = (ei + 1) % 3;
        let i1 = (ei + 2) % 3;
        return triple_point_with_ext_3d(dom, vs[i0], vs[i1], pts[i0], pts[i1], pts[ei]);
    }
    let mut sorted = vs;
    sorted.sort_unstable();
    let (p0, p1, p2) = (pts[0], pts[1], pts[2]);
    let rs = [
        eval_triple_residual_3d(dom, sorted, p0),
        eval_triple_residual_3d(dom, sorted, p1),
        eval_triple_residual_3d(dom, sorted, p2),
    ];
    let m0 = [rs[0][0], rs[1][0], rs[2][0]];
    let m1 = [rs[0][1], rs[1][1], rs[2][1]];
    let d00 = m0[1] - m0[0];
    let d01 = m0[2] - m0[0];
    let d10 = m1[1] - m1[0];
    let d11 = m1[2] - m1[0];
    let det0 = d00 * d11 - d01 * d10;
    let mut lam = [1.0 / 3.0; 3];
    if det0.abs() > 1e-14 {
        let l1 = (-m0[0] * d11 + m1[0] * d01) / det0;
        let l2 = (-d00 * m1[0] + d10 * m0[0]) / det0;
        let l0 = 1.0 - l1 - l2;
        if l0 > 0.02 && l1 > 0.02 && l2 > 0.02 {
            lam = [l0, l1, l2];
        }
    }
    let h = dist(p0, p1).max(dist(p0, p2)).max(1e-12);
    let d1 = sub(p1, p0);
    let d2 = sub(p2, p0);
    let mut x = add(add(scale(p0, lam[0]), scale(p1, lam[1])), scale(p2, lam[2]));
    let [mut f0, mut f1] = eval_triple_residual_3d(dom, sorted, x);
    let mut res = f0.hypot(f1);
    for _ in 0..10 {
        if res < 1e-12 * h {
            break;
        }
        let step = 1e-6;
        let pp1 = eval_triple_residual_3d(dom, sorted, add(x, scale(d1, step)));
        let pm1 = eval_triple_residual_3d(dom, sorted, sub(x, scale(d1, step)));
        let pp2 = eval_triple_residual_3d(dom, sorted, add(x, scale(d2, step)));
        let pm2 = eval_triple_residual_3d(dom, sorted, sub(x, scale(d2, step)));
        let j00 = (pp1[0] - pm1[0]) / (2.0 * step);
        let j10 = (pp1[1] - pm1[1]) / (2.0 * step);
        let j01 = (pp2[0] - pm2[0]) / (2.0 * step);
        let j11 = (pp2[1] - pm2[1]) / (2.0 * step);
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-18 {
            break;
        }
        let dl1 = (-f0 * j11 + f1 * j01) / det;
        let dl2 = (-j00 * f1 + j10 * f0) / det;
        let mut accepted = false;
        for alpha in [1.0, 0.5, 0.25, 0.125] {
            let mut nl = [lam[0] - alpha * (dl1 + dl2), lam[1] + alpha * dl1, lam[2] + alpha * dl2];
            for v in &mut nl {
                *v = (*v).max(0.01);
            }
            let s: f64 = nl.iter().sum();
            for v in &mut nl {
                *v /= s;
            }
            let nx = add(add(scale(p0, nl[0]), scale(p1, nl[1])), scale(p2, nl[2]));
            let [nf0, nf1] = eval_triple_residual_3d(dom, sorted, nx);
            let nres = nf0.hypot(nf1);
            if nres < res || nres < 1e-12 * h {
                lam = nl;
                x = nx;
                f0 = nf0;
                f1 = nf1;
                res = nres;
                accepted = true;
                break;
            }
        }
        if !accepted {
            let g1 = j00 * f0 + j10 * f1;
            let g2 = j01 * f0 + j11 * f1;
            let gn = g1.hypot(g2);
            if gn > 1e-18 {
                for step_g in [0.1, 0.03, 0.01, 0.003] {
                    let mut nl =
                        [lam[0] + step_g * (g1 + g2) / gn, lam[1] - step_g * g1 / gn, lam[2] - step_g * g2 / gn];
                    for v in &mut nl {
                        *v = (*v).max(0.01);
                    }
                    let s: f64 = nl.iter().sum();
                    for v in &mut nl {
                        *v /= s;
                    }
                    let nx = add(add(scale(p0, nl[0]), scale(p1, nl[1])), scale(p2, nl[2]));
                    let [nf0, nf1] = eval_triple_residual_3d(dom, sorted, nx);
                    let nres = nf0.hypot(nf1);
                    if nres < res {
                        lam = nl;
                        x = nx;
                        f0 = nf0;
                        f1 = nf1;
                        res = nres;
                        accepted = true;
                        break;
                    }
                }
            }
        }
        if !accepted {
            break;
        }
    }
    for l in &mut lam {
        *l = (*l).max(0.01);
    }
    let s: f64 = lam.iter().sum();
    for l in &mut lam {
        *l /= s;
    }
    add(add(scale(p0, lam[0]), scale(p1, lam[1])), scale(p2, lam[2]))
}

fn quad_point_3d<S: SdfEval<V3>>(dom: &MultiDomain<'_, S, V3>, ls: [usize; 4], pts: [V3; 4]) -> V3 {
    let mut sorted = ls;
    sorted.sort_unstable();
    let rs = [
        eval_quad_residual_3d(dom, sorted, pts[0]),
        eval_quad_residual_3d(dom, sorted, pts[1]),
        eval_quad_residual_3d(dom, sorted, pts[2]),
        eval_quad_residual_3d(dom, sorted, pts[3]),
    ];
    let mut mat = [[0.0; 4]; 3];
    for col in 1..4 {
        mat[0][col - 1] = rs[col][0] - rs[0][0];
        mat[1][col - 1] = rs[col][1] - rs[0][1];
        mat[2][col - 1] = rs[col][2] - rs[0][2];
    }
    mat[0][3] = -rs[0][0];
    mat[1][3] = -rs[0][1];
    mat[2][3] = -rs[0][2];
    let mut lam = [0.25; 4];
    if let Some([l1, l2, l3]) = solve_3x3(mat) {
        let l0 = 1.0 - l1 - l2 - l3;
        if l0 > 0.02 && l1 > 0.02 && l2 > 0.02 && l3 > 0.02 {
            lam = [l0, l1, l2, l3];
        }
    }
    let h = dist(pts[0], pts[1]).max(dist(pts[0], pts[2])).max(dist(pts[0], pts[3])).max(1e-12);
    let dirs = [sub(pts[1], pts[0]), sub(pts[2], pts[0]), sub(pts[3], pts[0])];
    let eval_x =
        |l: [f64; 4]| add(add(scale(pts[0], l[0]), scale(pts[1], l[1])), add(scale(pts[2], l[2]), scale(pts[3], l[3])));
    let mut x = eval_x(lam);
    let mut f = eval_quad_residual_3d(dom, sorted, x);
    let mut res = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    for _ in 0..10 {
        if res < 1e-12 * h {
            break;
        }
        let step = 1e-6;
        let mut jac = [[0.0; 4]; 3];
        for (col, dv) in dirs.iter().enumerate() {
            let pp = eval_quad_residual_3d(dom, sorted, add(x, scale(*dv, step)));
            let pm = eval_quad_residual_3d(dom, sorted, sub(x, scale(*dv, step)));
            jac[0][col] = (pp[0] - pm[0]) / (2.0 * step);
            jac[1][col] = (pp[1] - pm[1]) / (2.0 * step);
            jac[2][col] = (pp[2] - pm[2]) / (2.0 * step);
        }
        jac[0][3] = -f[0];
        jac[1][3] = -f[1];
        jac[2][3] = -f[2];
        let Some([dl1, dl2, dl3]) = solve_3x3(jac) else { break };
        let mut accepted = false;
        for alpha in [1.0, 0.5, 0.25, 0.125] {
            let nl =
                [lam[0] - alpha * (dl1 + dl2 + dl3), lam[1] + alpha * dl1, lam[2] + alpha * dl2, lam[3] + alpha * dl3];
            if nl.iter().all(|&v| v >= 0.01) {
                let nx = eval_x(nl);
                let nf = eval_quad_residual_3d(dom, sorted, nx);
                let nres = (nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]).sqrt();
                if nres < res || nres < 1e-12 * h {
                    lam = nl;
                    x = nx;
                    f = nf;
                    res = nres;
                    accepted = true;
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }
    for l in &mut lam {
        *l = (*l).max(0.01);
    }
    let s: f64 = lam.iter().sum();
    for l in &mut lam {
        *l /= s;
    }
    eval_x(lam)
}

fn collapse_short_edges_multiregion<S: SdfEval<V3>>(
    verts: &[V3],
    tets: &mut Vec<[u32; 4]>,
    regs: &mut Vec<usize>,
    dom: &MultiDomain<'_, S, V3>,
) {
    let nv = verts.len();
    for _pass in 0..10 {
        let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        let mut hs: Vec<(f64, u32)> = vec![(0.0, 0); nv];
        let mut v_regs: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut face_regs: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
        for (ti, (t, &r)) in tets.iter().zip(regs.iter()).enumerate() {
            for &k in t {
                vt[k as usize].push(ti);
                v_regs[k as usize].push(r);
            }
            for f in tet_faces(*t) {
                face_regs.entry(f).or_default().push(r);
            }
            for e in TET_EDGES {
                let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
                for (a, b) in [(t[e[0]], t[e[1]]), (t[e[1]], t[e[0]])] {
                    nb[a as usize].push(b);
                    hs[a as usize].0 += l;
                    hs[a as usize].1 += 1;
                }
            }
        }
        let mut iface_nbrs: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (f, rs) in &face_regs {
            if rs.len() == 1 {
                for &k in f {
                    v_regs[k as usize].push(dom.m);
                }
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    iface_nbrs[f[i] as usize].push(f[j]);
                    iface_nbrs[f[j] as usize].push(f[i]);
                }
            } else if rs.len() == 2 && rs[0] != rs[1] {
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    iface_nbrs[f[i] as usize].push(f[j]);
                    iface_nbrs[f[j] as usize].push(f[i]);
                }
            }
        }
        for l in &mut nb {
            if l.len() > 1 {
                l.sort_unstable();
                l.dedup();
            }
        }
        for rs in &mut v_regs {
            if rs.len() > 1 {
                rs.sort_unstable();
                rs.dedup();
            }
        }
        for ifs in &mut iface_nbrs {
            if ifs.len() > 1 {
                ifs.sort_unstable();
                ifs.dedup();
            }
        }
        let mean = |v: u32| hs[v as usize].0 / hs[v as usize].1.max(1) as f64;
        let mut edges: Vec<(f64, u32, u32)> = Vec::new();
        for a in 0..nv {
            let au = a as u32;
            for &b in &nb[a] {
                if au < b {
                    let d = dist(verts[a], verts[b as usize]);
                    if d < 0.35 * 0.5 * (mean(au) + mean(b)) {
                        edges.push((d, au, b));
                    }
                }
            }
        }
        for t in tets.iter() {
            let p = t.map(|k| verts[k as usize]);
            if tet_quality(p[0], p[1], p[2], p[3]) < 0.15 {
                for e in TET_EDGES {
                    let (a, b) = ek(t[e[0]], t[e[1]]);
                    edges.push((dist(p[e[0]], p[e[1]]), a, b));
                }
            }
        }
        edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        edges.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);

        let mut dead = vec![false; tets.len()];
        let mut busy = vec![false; nv];
        let mut done = 0usize;
        for (_, a, b) in edges {
            if busy[a as usize] || busy[b as usize] {
                continue;
            }
            let shared: Vec<u32> = nb[a as usize].iter().copied().filter(|k| nb[b as usize].contains(k)).collect();
            let mut ring: Vec<u32> = vt[a as usize]
                .iter()
                .filter(|ti| tets[**ti].contains(&b))
                .flat_map(|ti| tets[*ti])
                .filter(|&k| k != a && k != b)
                .collect();
            ring.sort_unstable();
            ring.dedup();
            if shared != ring {
                continue;
            }
            let is_iface = iface_nbrs[a as usize].contains(&b);
            let ra = &v_regs[a as usize];
            let rb = &v_regs[b as usize];
            let mut best: Option<(f64, u32, u32)> = None;
            for (v, w, rv, rw) in [(a, b, ra, rb), (b, a, rb, ra)] {
                if !rv.iter().all(|r| rw.contains(r)) {
                    continue;
                }
                if rv.len() >= 2 && !is_iface {
                    continue;
                }
                let mut q_old = f64::INFINITY;
                let mut q_new = f64::INFINITY;
                let mut has_surviving = false;
                for &ti in &vt[v as usize] {
                    if dead[ti] {
                        continue;
                    }
                    let t = tets[ti];
                    let p = t.map(|k| verts[k as usize]);
                    let qo = tet_quality(p[0], p[1], p[2], p[3]);
                    if !qo.is_finite() {
                        q_old = -1.0;
                        break;
                    }
                    q_old = q_old.min(qo);
                    if t.contains(&w) {
                        continue;
                    }
                    has_surviving = true;
                    let pn = t.map(|k| verts[if k == v { w } else { k } as usize]);
                    let vn = tet_volume(pn[0], pn[1], pn[2], pn[3]);
                    let qn = tet_quality(pn[0], pn[1], pn[2], pn[3]);
                    if !vn.is_finite() || vn <= 0.0 || !qn.is_finite() {
                        q_new = -1.0;
                        break;
                    }
                    q_new = q_new.min(qn);
                }
                if has_surviving
                    && q_old.is_finite()
                    && q_new.is_finite()
                    && q_new > q_old
                    && q_new > 1e-6
                    && best.is_none_or(|bq| q_new > bq.0)
                {
                    best = Some((q_new, v, w));
                }
            }
            let Some((_, v, w)) = best else { continue };
            for &ti in &vt[v as usize] {
                if tets[ti].contains(&w) {
                    dead[ti] = true;
                } else {
                    tets[ti] = tets[ti].map(|k| if k == v { w } else { k });
                }
            }
            for &k in &nb[v as usize] {
                busy[k as usize] = true;
            }
            for &k in &nb[w as usize] {
                busy[k as usize] = true;
            }
            busy[v as usize] = true;
            busy[w as usize] = true;
            done += 1;
        }
        let mut keep_t = Vec::with_capacity(tets.len());
        let mut keep_r = Vec::with_capacity(regs.len());
        for ti in 0..tets.len() {
            if !dead[ti] {
                keep_t.push(tets[ti]);
                keep_r.push(regs[ti]);
            }
        }
        *tets = keep_t;
        *regs = keep_r;
        if done == 0 {
            break;
        }
    }
}

fn conform_features_multiregion(verts: &mut [V3], tets: &[[u32; 4]], regs: &[usize], dom: &MultiDomain3<'_>) {
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut hsum: Vec<(f64, u32)> = vec![(0.0, 0); nv];
    let mut v_regs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut face_owner: HashMap<[u32; 3], Vec<(usize, [u32; 3])>> = HashMap::new();
    for (ti, (t, &r)) in tets.iter().zip(regs.iter()).enumerate() {
        for &k in t {
            vt[k as usize].push(ti);
            v_regs[k as usize].push(r);
        }
        for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
            let mut key = f;
            key.sort_unstable();
            face_owner.entry(key).or_default().push((r, f));
        }
        for e in TET_EDGES {
            let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
            for k in [t[e[0]], t[e[1]]] {
                hsum[k as usize].0 += l;
                hsum[k as usize].1 += 1;
            }
        }
    }
    for rs in &mut v_regs {
        if rs.len() > 1 {
            rs.sort_unstable();
            rs.dedup();
        }
    }
    let hl = |v: u32| hsum[v as usize].0 / hsum[v as usize].1.max(1) as f64;
    let mut bnb: Vec<(usize, Vec<u32>)> = vec![(usize::MAX, Vec::new()); nv];
    for list in face_owner.values() {
        if list.len() == 1 {
            let (r, f) = list[0];
            // Only snap exterior vertices exclusively adjacent to region `r` (not interface junctions)
            if f.iter().all(|v| v_regs[*v as usize].len() == 1) {
                for i in 0..3 {
                    for j in 0..3 {
                        if i != j {
                            let e = &mut bnb[f[i] as usize];
                            e.0 = r;
                            e.1.push(f[j]);
                        }
                    }
                }
            }
        }
    }
    let mut keys: Vec<(u32, usize)> = Vec::new();
    for (v, (r, l)) in bnb.iter_mut().enumerate() {
        if *r != usize::MAX {
            l.sort_unstable();
            l.dedup();
            keys.push((v as u32, *r));
        }
    }
    let mut on: Vec<Vec<u16>> = vec![Vec::new(); nv];
    for &(v, r) in &keys {
        on[v as usize] = bpatches(&dom.regions[r].1, verts[v as usize], hl(v));
    }
    for _pass in 0..2 {
        for &(v, r) in &keys {
            let vu = v as usize;
            let solid = &dom.regions[r].1;
            let pv = on[vu].clone();
            if pv.is_empty() || pv.len() >= 3 {
                continue;
            }
            let h = hl(v);
            let x0 = verts[vu];
            let mut cands: Vec<u16> = Vec::new();
            for &w in &bnb[vu].1 {
                for b in &on[w as usize] {
                    if !pv.contains(b) && !cands.contains(b) {
                        cands.push(*b);
                    }
                }
            }
            let mut opts: Vec<(f64, V3)> = Vec::new();
            for b in cands {
                let ks = union_of(&pv, &[b]);
                let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                let d = dist(x, x0);
                if d < 1e-9 * h || d > 0.35 * h || dom.union_sdf(x).abs() > 1e-6 * h || !genuine(solid, b, x, &pv, h) {
                    continue;
                }
                opts.push((d, x));
            }
            opts.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, x) in opts {
                let q0 = star_quality(verts, tets, &vt[vu]);
                verts[vu] = x;
                let q = star_quality(verts, tets, &vt[vu]);
                if q > 0.02f64.min(0.5 * q0) {
                    on[vu] = bpatches(solid, x, h);
                    break;
                }
                verts[vu] = x0;
            }
        }
    }
}

fn smooth_multiregion_3d<S: SdfEval<V3>>(
    verts: &mut [V3],
    tets: &[[u32; 4]],
    regs: &[usize],
    dom: &MultiDomain<'_, S, V3>,
) {
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut v_regs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut face_map: HashMap<[u32; 3], Vec<(usize, [u32; 3])>> = HashMap::new();
    for (ti, (t, &r)) in tets.iter().zip(regs.iter()).enumerate() {
        for &k in t {
            vt[k as usize].push(ti);
            v_regs[k as usize].push(r);
        }
        for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
            let mut key = f;
            key.sort_unstable();
            face_map.entry(key).or_default().push((r, f));
        }
        for e in TET_EDGES {
            nb[t[e[0]] as usize].push(t[e[1]]);
            nb[t[e[1]] as usize].push(t[e[0]]);
        }
    }
    let mut surf_normals: Vec<Vec<V3>> = vec![Vec::new(); nv];
    for list in face_map.values() {
        let f = list[0].1;
        let is_outer = list.len() == 1;
        let is_iface = list.len() == 2 && list[0].0 != list[1].0;
        if is_outer {
            for &k in &f {
                v_regs[k as usize].push(dom.m);
            }
        }
        if is_outer || is_iface {
            let n = unit(cross(
                sub(verts[f[1] as usize], verts[f[0] as usize]),
                sub(verts[f[2] as usize], verts[f[0] as usize]),
            ));
            for &k in &f {
                surf_normals[k as usize].push(n);
            }
        }
    }
    for l in &mut nb {
        if l.len() > 1 {
            l.sort_unstable();
            l.dedup();
        }
    }
    for rs in &mut v_regs {
        if rs.len() > 1 {
            rs.sort_unstable();
            rs.dedup();
        }
    }
    let hl = |verts: &[V3], v: u32| {
        nb[v as usize].iter().map(|w| dist(verts[*w as usize], verts[v as usize])).sum::<f64>()
            / nb[v as usize].len() as f64
    };
    let ids: Vec<u32> = (0..nv as u32).filter(|&v| !nb[v as usize].is_empty()).collect();
    for _sweep in 0..4 {
        if super::cancelled() {
            return;
        }
        for (vi, &v) in ids.iter().enumerate() {
            if vi & 127 == 0 && super::cancelled() {
                return;
            }
            let vu = v as usize;
            let rv = &v_regs[vu];
            let x0 = verts[vu];
            let target = if rv.len() == 1 {
                let n = nb[vu].len() as f64;
                nb[vu].iter().fold([0.0; 3], |acc, &w| add(acc, scale(verts[w as usize], 1.0 / n)))
            } else if rv.len() == 2 {
                // Pin vertices along sharp surface/interface ridges or corners so smoothing never rounds edges
                let ns = &surf_normals[vu];
                let mut sharp = false;
                for i in 0..ns.len() {
                    for j in (i + 1)..ns.len() {
                        if dot(ns[i], ns[j]).abs() < 0.85 {
                            sharp = true;
                            break;
                        }
                    }
                    if sharp {
                        break;
                    }
                }
                if sharp {
                    continue;
                }
                let (ra, rb) = (rv[0], rv[1]);
                let same: Vec<u32> =
                    nb[vu].iter().copied().filter(|w| rv.iter().all(|r| v_regs[*w as usize].contains(r))).collect();
                if same.len() < 3 {
                    continue;
                }
                let n = same.len() as f64;
                let c = same.iter().fold([0.0; 3], |acc, &w| add(acc, scale(verts[w as usize], 1.0 / n)));
                let h = hl(verts, v);
                if !h.is_finite() || h <= 1e-15 {
                    continue;
                }
                let eps = 1e-5 * h;
                let eval_if = |pt: V3| {
                    if ra < dom.m && rb < dom.m {
                        interface_fn_prefix(dom, ra, rb, pt)
                    } else {
                        dom.interface_fn(ra, rb, pt)
                    }
                };
                let mut x = c;
                let mut ok = true;
                for _ in 0..5 {
                    let f = eval_if(x);
                    if !f.is_finite() {
                        ok = false;
                        break;
                    }
                    if f.abs() < 1e-10 * h {
                        break;
                    }
                    let mut g = [0.0; 3];
                    for ax in 0..3 {
                        let mut xp = x;
                        let mut xm = x;
                        xp[ax] += eps;
                        xm[ax] -= eps;
                        g[ax] = (eval_if(xp) - eval_if(xm)) / (2.0 * eps);
                    }
                    let gg = dot(g, g);
                    if !gg.is_finite() || gg < 1e-20 {
                        ok = false;
                        break;
                    }
                    x = sub(x, scale(g, f / gg));
                    if !x.iter().all(|c| c.is_finite()) {
                        ok = false;
                        break;
                    }
                }
                let fx = eval_if(x);
                if !ok || !fx.is_finite() || dist(x, x0) > 0.5 * h || fx.abs() > 1e-5 * h {
                    continue;
                }
                x
            } else {
                continue;
            };
            if !target.iter().all(|c| c.is_finite()) {
                continue;
            }
            let star_q_strict = |vs: &[V3], star: &[usize]| -> Option<f64> {
                if star.is_empty() {
                    return None;
                }
                let mut worst = f64::INFINITY;
                for &ti in star {
                    let p = tets[ti].map(|k| vs[k as usize]);
                    let vol = tet_volume(p[0], p[1], p[2], p[3]);
                    if !vol.is_finite() || vol <= 1e-18 {
                        return None;
                    }
                    let q = tet_quality(p[0], p[1], p[2], p[3]);
                    if !q.is_finite() || q <= 0.0 {
                        return None;
                    }
                    if q < worst {
                        worst = q;
                    }
                }
                worst.is_finite().then_some(worst)
            };
            let Some(q0) = star_q_strict(verts, &vt[vu]) else {
                continue;
            };
            let mut accepted = false;
            for alpha in [1.0, 0.5, 0.25] {
                verts[vu] = if alpha == 1.0 { target } else { add(x0, scale(sub(target, x0), alpha)) };
                if star_q_strict(verts, &vt[vu]).is_some_and(|q1| q1 > q0) {
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                verts[vu] = x0;
            }
        }
    }
}

fn is_axis_aligned_planes(solid: &Solid) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if let Some(b) = solid.single_box() {
        return Some((vec![b.lo[0], b.hi[0]], vec![b.lo[1], b.hi[1]], vec![b.lo[2], b.hi[2]]));
    }
    let np = solid.n_patches();
    if np == 0 {
        return None;
    }
    let bb = solid.bbox();
    if !bb.is_valid() {
        return None;
    }
    let d = bb.diag().max(1.0);
    let c = bb.center();
    let p2 = add(c, [0.13 * d, 0.27 * d, 0.41 * d]);
    let p3 = add(c, [-0.19 * d, 0.31 * d, -0.23 * d]);
    let eps = 1e-5 * d;
    let (mut xs, mut ys, mut zs) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..np {
        let n1 = solid.patch_normal(k, c, eps);
        let n2 = solid.patch_normal(k, p2, eps);
        if norm(sub(n1, n2)) > 1e-7 {
            return None;
        }
        let ax = (0..3).max_by(|&a, &b| n1[a].abs().total_cmp(&n1[b].abs()))?;
        let s = n1[ax];
        if (s.abs() - 1.0).abs() > 1e-7 {
            return None;
        }
        let sgn = s.signum();
        // Check linearity along normal axis and invariance orthogonally
        let coord1 = c[ax] - sgn * solid.patch_value(k, c);
        let coord2 = p2[ax] - sgn * solid.patch_value(k, p2);
        let coord3 = p3[ax] - sgn * solid.patch_value(k, p3);
        if (coord1 - coord2).abs() > 1e-6 * d || (coord1 - coord3).abs() > 1e-6 * d {
            return None;
        }
        match ax {
            0 => xs.push(coord1),
            1 => ys.push(coord1),
            _ => zs.push(coord1),
        }
    }
    Some((xs, ys, zs))
}

fn hex_multiregion_structured(
    regions: &[(u32, Solid)],
    p: &MeshParams,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for (_, s) in regions {
        let Some((rx, ry, rz)) = is_axis_aligned_planes(s) else {
            return Err("multi-region Hex8/Hex20 meshing requires axis-aligned box regions in v1; use Tet4/Tet10 for curved or rotated multi-region geometry".into());
        };
        xs.extend(rx);
        ys.extend(ry);
        zs.extend(rz);
    }
    let h = p.size;
    let build_axis = |mut coords: Vec<f64>| -> Vec<f64> {
        coords.sort_by(|a, b| a.total_cmp(b));
        let mut uniq: Vec<f64> = Vec::new();
        for x in coords {
            if uniq.last().is_none_or(|&prev| (x - prev).abs() > 1e-8 * h.max(1.0)) {
                uniq.push(x);
            }
        }
        let mut grid = Vec::new();
        if uniq.is_empty() {
            return grid;
        }
        grid.push(uniq[0]);
        for w in uniq.windows(2) {
            let len = w[1] - w[0];
            let n = (len / h).round().max(1.0) as usize;
            for i in 1..=n {
                grid.push(w[0] + len * (i as f64 / n as f64));
            }
        }
        grid
    };
    let gx = build_axis(xs);
    let gy = build_axis(ys);
    let gz = build_axis(zs);
    if gx.len() < 2 || gy.len() < 2 || gz.len() < 2 {
        return Err("axis-aligned multi-region domain has zero thickness".into());
    }
    let (nx, ny, nz) = (gx.len() - 1, gy.len() - 1, gz.len() - 1);
    let total = (nx + 1) * (ny + 1) * (nz + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the multi-region Hex8 grid (≈{total} nodes)"));
    }
    let dom = MultiDomain3::new(regions);
    let vid = |i: usize, j: usize, k: usize| ((i * (ny + 1) + j) * (nz + 1) + k) as u32;
    let mut nodes = vec![[0.0; 3]; total];
    for (i, &x) in gx.iter().enumerate() {
        for (j, &y) in gy.iter().enumerate() {
            for (k, &z) in gz.iter().enumerate() {
                nodes[vid(i, j, k) as usize] = [x, y, z];
            }
        }
    }
    let mut elems = Vec::new();
    let mut elem_region = Vec::new();
    for i in 0..nx {
        if super::cancelled() || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(super::CANCELLED.into());
        }
        for j in 0..ny {
            for k in 0..nz {
                let cen = [0.5 * (gx[i] + gx[i + 1]), 0.5 * (gy[j] + gy[j + 1]), 0.5 * (gz[k] + gz[k + 1])];
                let lbl = dom.label(cen);
                if lbl < dom.m {
                    elems.push(vec![
                        vid(i, j, k),
                        vid(i + 1, j, k),
                        vid(i + 1, j + 1, k),
                        vid(i, j + 1, k),
                        vid(i, j, k + 1),
                        vid(i + 1, j, k + 1),
                        vid(i + 1, j + 1, k + 1),
                        vid(i, j + 1, k + 1),
                    ]);
                    elem_region.push(regions[lbl].0);
                }
            }
        }
    }
    if elems.is_empty() {
        return Err("multi-region Hex8 grid produced no interior elements".into());
    }
    let mut m = Mesh { nodes, elems, shape: ElemShape::Hex8, elem_region, ..Default::default() };
    m.compact();
    if p.shape == ElemShape::Hex20 {
        m.to_quadratic(ElemShape::Hex20, &|_| None);
    }
    m.finalize();
    Ok(m)
}

/// Meshes multiple 3D regions on a shared conforming mesh with exact shared interfaces and
/// per-element region IDs (`Mesh::elem_region` holds each element's caller `u32` region ID).
pub fn mesh_multiregion_3d(
    regions: &[(u32, Solid)],
    p: &MeshParams,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    if !(p.size > 0.0) {
        return Err("element size must be positive".into());
    }
    if regions.is_empty() {
        return Err("at least one 3D region is required".into());
    }
    let check_cancel = || super::cancelled() || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }
    let hex = p.shape.linear() == ElemShape::Hex8;
    if regions.len() == 1 {
        let (reg_id, ref solid) = regions[0];
        let mut m = if hex { hex_mesh(solid, p)? } else { tet_mesh(solid, p)? };
        m.to_quadratic(p.shape, &|_| None);
        place_mid_nodes(&mut m, solid);
        m.finalize();
        m.elem_region = vec![reg_id; m.elems.len()];
        return Ok(m);
    }
    if hex {
        return hex_multiregion_structured(regions, p, cancel);
    }

    let mut bb = Aabb::empty();
    for (_, s) in regions {
        bb.merge(&s.bbox());
    }
    if !bb.is_valid() {
        return Err("empty multi-region geometry".into());
    }
    cleave_multiregion_3d_core(regions, bb.lo, bb.hi, p, 12, Some(&conform_features_multiregion), cancel)
}

/// Core 3D multi-region lattice-cleaving tetrahedral mesher (`Tet4` / `Tet10`) generic over any
/// [`SdfEval<V3>`] region evaluator.
pub(crate) fn cleave_multiregion_3d_core<S: SdfEval<V3>>(
    regions: &[(u32, S)],
    lo: V3,
    hi: V3,
    p: &MeshParams,
    refine_passes: usize,
    conform_hook: Option<&dyn Fn(&mut [V3], &[[u32; 4]], &[usize], &MultiDomain<'_, S, V3>)>,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    let check_cancel = || super::cancelled() || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }
    let dom = MultiDomain::new(regions);
    let h = p.size;
    let (mut n, mut o, d) = lattice(lo, hi, h, false);
    for (k, f) in [0.2763932, 0.1458980, 0.3819660].into_iter().enumerate() {
        o[k] -= f * h;
        n[k] += 1;
    }
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the multi-region domain (≈{total} lattice nodes)"));
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut tm = TetMesh { v: vec![[0.0; 3]; total], t: Vec::new(), alive: Vec::new(), edge_tets: HashMap::new() };
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                tm.v[vid(i, j, k) as usize] = [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
            }
        }
    }
    let diag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c =
                    [o[0] + (i as f64 + 0.5) * d[0], o[1] + (j as f64 + 0.5) * d[1], o[2] + (k as f64 + 0.5) * d[2]];
                if dom.union_sdf(c) > diag {
                    continue;
                }
                for pm in perms {
                    let mut cur = [i, j, k];
                    let mut t = [vid(i, j, k), 0, 0, 0];
                    for s in 0..3 {
                        cur[pm[s]] += 1;
                        t[s + 1] = vid(cur[0], cur[1], cur[2]);
                    }
                    tm.add_tet(t);
                }
            }
        }
    }

    // Graded longest-edge refinement towards interfaces and outer boundary
    let hmin = p.min_size.clamp(h * 0.02, h);
    let g = p.growth.max(1.0);
    if refine_passes > 0 && hmin < h * 0.99 {
        let mut start = 0usize;
        for _pass in 0..refine_passes {
            if check_cancel() {
                return Err(super::CANCELLED.into());
            }
            let end = tm.t.len();
            let mut todo = Vec::new();
            for idt in start..end {
                if !tm.alive[idt] {
                    continue;
                }
                let idt_u = idt as u32;
                let c = tm.centroid(idt_u);
                let e = tm.longest(idt_u);
                let l = dist(tm.v[e.0 as usize], tm.v[e.1 as usize]);
                let (ud, sd) = dom.union_and_iface_dist(c);
                if ud > l {
                    continue;
                }
                if l > 1.5 * (hmin + (g - 1.0) * sd).min(h) {
                    todo.push(e);
                }
            }
            if todo.is_empty() {
                break;
            }
            start = end;
            for (ei, e) in todo.into_iter().enumerate() {
                if ei & 255 == 0 && check_cancel() {
                    return Err(super::CANCELLED.into());
                }
                tm.refine_edge(e);
            }
        }
    }

    // Resolve lattice edges that cross an internal interface before exiting the outer boundary
    // (or straddle a third region), so multi-label face triple points stay on both surfaces.
    if dom.m >= 2 {
        let min_edge = 0.15 * hmin;
        let mut v_lbl: Vec<usize> = Vec::new();
        for _pass in 0..4 {
            if check_cancel() {
                return Err(super::CANCELLED.into());
            }
            if v_lbl.len() < tm.v.len() {
                let old_len = v_lbl.len();
                v_lbl.resize(tm.v.len(), dom.m);
                let mut touched = vec![false; tm.v.len() - old_len];
                for idt in 0..tm.t.len() {
                    if !tm.alive[idt] {
                        continue;
                    }
                    for &k in &tm.t[idt] {
                        let ku = k as usize;
                        if ku >= old_len && !touched[ku - old_len] {
                            touched[ku - old_len] = true;
                            v_lbl[ku] = dom.label(tm.v[ku]);
                        }
                    }
                }
            }
            let mut checked: HashMap<(u32, u32), bool> = HashMap::new();
            let mut todo: Vec<(u32, u32)> = Vec::new();
            for idt in 0..tm.t.len() {
                if !tm.alive[idt] {
                    continue;
                }
                let t = tm.t[idt];
                for e in TET_EDGES {
                    let (u, v) = ek(t[e[0]], t[e[1]]);
                    let (lu, lv) = (v_lbl[u as usize], v_lbl[v as usize]);
                    if lu == lv {
                        continue;
                    }
                    if checked.contains_key(&(u, v)) {
                        continue;
                    }
                    checked.insert((u, v), true);
                    let (pu, pv) = (tm.v[u as usize], tm.v[v as usize]);
                    let len = dist(pu, pv);
                    if len <= min_edge {
                        continue;
                    }
                    let bad = if lu == dom.m || lv == dom.m {
                        let (p_in, l_in, p_out) = if lu == dom.m { (pv, lv, pu) } else { (pu, lu, pv) };
                        let (c, _) = edge_root_union_3d(&dom, p_in, p_out);
                        let c_in = add(c, scale(sub(p_in, c), 1e-4));
                        dom.label(c_in) != l_in
                    } else {
                        let mid = scale(add(pu, pv), 0.5);
                        let lm = dom.label(mid);
                        lm != lu && lm != lv
                    };
                    if bad {
                        todo.push((u, v));
                    }
                }
            }
            if todo.is_empty() {
                break;
            }
            for (ei, e) in todo.into_iter().enumerate() {
                if ei & 255 == 0 && check_cancel() {
                    return Err(super::CANCELLED.into());
                }
                tm.refine_edge(e);
            }
        }
    }

    let n_grid_v = tm.v.len();
    let mut used = vec![false; n_grid_v];
    let mut active = Vec::new();
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        for &k in &tm.t[idt] {
            let ku = k as usize;
            if !used[ku] {
                used[ku] = true;
                active.push(k);
            }
        }
    }
    let eval_active = |&k: &u32| dom.label_dist(tm.v[k as usize]);
    let res: Vec<(usize, f64)> = if active.len() >= 1024 {
        use rayon::prelude::*;
        active.par_iter().map(eval_active).collect()
    } else {
        active.iter().map(eval_active).collect()
    };
    let mut labels = vec![dom.m; n_grid_v];
    let mut psi_dist = vec![0.0f64; n_grid_v];
    for (&k, (l, d)) in active.iter().zip(res) {
        labels[k as usize] = l;
        psi_dist[k as usize] = d;
    }
    let mut cand: Vec<[u32; 4]> = Vec::new();
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        let mut t = tm.t[idt];
        if t.iter().any(|&k| labels[k as usize] < dom.m) {
            if tet_volume(tm.v[t[0] as usize], tm.v[t[1] as usize], tm.v[t[2] as usize], tm.v[t[3] as usize]) < 0.0 {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    let mut verts = tm.v;
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n_grid_v];
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); n_grid_v];
    for (ti, t) in cand.iter().enumerate() {
        for &k in t {
            vt[k as usize].push(ti);
        }
        for e in TET_EDGES {
            nb[t[e[0]] as usize].push(t[e[1]]);
            nb[t[e[1]] as usize].push(t[e[0]]);
        }
    }
    for l in &mut nb {
        if l.len() > 1 {
            l.sort_unstable();
            l.dedup();
        }
    }

    // 2-ring pure 2-label warping
    let mut pure_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut order: Vec<u32> = Vec::new();
    for v in 0..n_grid_v {
        if nb[v].is_empty() {
            continue;
        }
        let mut s1 = vec![labels[v]];
        for &w in &nb[v] {
            let lw = labels[w as usize];
            if !s1.contains(&lw) {
                s1.push(lw);
            }
        }
        if s1.len() == 2 {
            let ok = nb[v].iter().all(|&w| nb[w as usize].iter().all(|&u| s1.contains(&labels[u as usize])));
            if ok {
                pure_pair[v] = Some((s1[0].min(s1[1]), s1[0].max(s1[1])));
                order.push(v as u32);
            }
        }
    }

    let mut zero_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut warp_cuts: HashMap<(u32, u32), V3> = HashMap::new();
    order.sort_by(|&a, &b| psi_dist[a as usize].total_cmp(&psi_dist[b as usize]).then(a.cmp(&b)));
    for v in order {
        let vu = v as usize;
        let (a, b) = pure_pair[vu].unwrap();
        if nb[vu].iter().any(|&w| zero_pair[w as usize].is_some_and(|p| p != (a, b))) {
            continue;
        }
        // Never warp away an isolated 1-vertex-thick interior seed (e.g. thin wall or TPMS strut).
        if labels[vu] < dom.m
            && !nb[vu].iter().any(|&w| labels[w as usize] == labels[vu] && zero_pair[w as usize].is_none())
        {
            continue;
        }
        let x0 = verts[vu];
        let mut best: Option<(f64, V3)> = None;
        for &w in &nb[vu] {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                continue;
            }
            let key = ek(v, w);
            let c = *warp_cuts
                .entry(key)
                .or_insert_with(|| edge_root_fn_3d(&dom, labels[vu], labels[wu], verts[vu], verts[wu]).0);
            let frac = dist(c, x0) / dist(verts[wu], x0).max(1e-300);
            if frac.is_finite() && frac < WARP && best.is_none_or(|bn| frac < bn.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        if !c.iter().all(|v| v.is_finite()) {
            continue;
        }
        // Prevent thin-wall pinchoff when opposing sides of `v` both cross into a different label.
        let dv = sub(c, x0);
        let dv_len = norm(dv);
        if nb[vu].iter().any(|&w| {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                return false;
            }
            let dw = sub(verts[wu], x0);
            let dw_len = norm(dw);
            dot(dw, dv) < -0.1 * dv_len * dw_len
        }) {
            continue;
        }
        verts[vu] = c;
        let mut ok = true;
        for &ti in &vt[vu] {
            let t = cand[ti];
            let p = t.map(|k| verts[k as usize]);
            let vol = tet_volume(p[0], p[1], p[2], p[3]);
            let q = tet_quality(p[0], p[1], p[2], p[3]);
            if !vol.is_finite() || vol <= 0.0 || !q.is_finite() || q <= 1e-3 {
                ok = false;
                break;
            }
            let has_other = t.iter().any(|&k| k != v && zero_pair[k as usize].is_none());
            let has_other_same =
                t.iter().any(|&k| k != v && labels[k as usize] == labels[vu] && zero_pair[k as usize].is_none());
            if !has_other || (labels[vu] < dom.m && !has_other_same) {
                let size = TET_EDGES.iter().map(|e| dist(p[e[0]], p[e[1]])).sum::<f64>() / 6.0;
                let cen = scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25);
                let [pa, pb] = dom.psi_subset([a, b], cen);
                if pa.min(pb) < -DEPTH * size {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            zero_pair[vu] = Some((a, b));
        } else {
            verts[vu] = x0;
        }
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    let mut edge_cut_id: HashMap<(u32, u32), u32> = HashMap::new();
    let mut face_triple_id: HashMap<[u32; 3], u32> = HashMap::new();
    let get_edge_cut = |u: u32, v: u32, verts: &mut Vec<V3>, cache: &mut HashMap<(u32, u32), u32>| -> u32 {
        let key = ek(u, v);
        if let Some(&id) = cache.get(&key) {
            return id;
        }
        let (pa, pb) = (verts[key.0 as usize], verts[key.1 as usize]);
        let (mut pt, t) = edge_root_fn_3d(&dom, labels[key.0 as usize], labels[key.1 as usize], pa, pb);
        if t < 1e-5 {
            pt = add(pa, scale(sub(pb, pa), 1e-5));
        } else if t > 1.0 - 1e-5 {
            pt = add(pa, scale(sub(pb, pa), 1.0 - 1e-5));
        }
        let idx = verts.len() as u32;
        verts.push(pt);
        cache.insert(key, idx);
        idx
    };
    let get_face_triple = |u: u32, v: u32, w: u32, verts: &mut Vec<V3>, cache: &mut HashMap<[u32; 3], u32>| -> u32 {
        let mut key = [u, v, w];
        key.sort_unstable();
        if let Some(&id) = cache.get(&key) {
            return id;
        }
        let ls = [labels[key[0] as usize], labels[key[1] as usize], labels[key[2] as usize]];
        let pts = [verts[key[0] as usize], verts[key[1] as usize], verts[key[2] as usize]];
        let pt = triple_point_3d_face(&dom, ls, pts);
        let idx = verts.len() as u32;
        verts.push(pt);
        cache.insert(key, idx);
        idx
    };

    let mut out_tets: Vec<[u32; 4]> = Vec::new();
    let mut out_regs: Vec<usize> = Vec::new();
    let mut rejected = 0usize;
    let emit =
        |t: [u32; 4], reg: usize, verts: &[V3], out_t: &mut Vec<[u32; 4]>, out_r: &mut Vec<usize>, rej: &mut usize| {
            if reg >= dom.m {
                return;
            }
            let vol =
                tet_volume(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize]);
            if !vol.is_finite() || vol <= 0.0 {
                *rej += 1;
                return;
            }
            out_t.push(t);
            out_r.push(reg);
        };

    for t in cand {
        let z_vs: Vec<u32> = t.iter().copied().filter(|&k| zero_pair[k as usize].is_some()).collect();
        if !z_vs.is_empty() {
            let (a, b) = zero_pair[z_vs[0] as usize].unwrap();
            let a_vs: Vec<u32> =
                t.iter().copied().filter(|&k| zero_pair[k as usize].is_none() && labels[k as usize] == a).collect();
            let b_vs: Vec<u32> =
                t.iter().copied().filter(|&k| zero_pair[k as usize].is_none() && labels[k as usize] == b).collect();
            if a_vs.is_empty() && b_vs.is_empty() {
                let cen = scale(
                    add(
                        add(verts[t[0] as usize], verts[t[1] as usize]),
                        add(verts[t[2] as usize], verts[t[3] as usize]),
                    ),
                    0.25,
                );
                let l = dom.label(cen);
                emit(t, l, &verts, &mut out_tets, &mut out_regs, &mut rejected);
            } else if b_vs.is_empty() {
                emit(t, a, &verts, &mut out_tets, &mut out_regs, &mut rejected);
            } else if a_vs.is_empty() {
                emit(t, b, &verts, &mut out_tets, &mut out_regs, &mut rejected);
            } else {
                let (na, nz, nb_c) = (a_vs.len(), z_vs.len(), b_vs.len());
                if (na, nz, nb_c) == (2, 1, 1) {
                    let (mut m0, mut m1, z, d) = (a_vs[0], a_vs[1], z_vs[0], b_vs[0]);
                    if !is_even_perm4(t, [m0, m1, z, d]) {
                        std::mem::swap(&mut m0, &mut m1);
                    }
                    let c0 = get_edge_cut(m0, d, &mut verts, &mut edge_cut_id);
                    let c1 = get_edge_cut(m1, d, &mut verts, &mut edge_cut_id);
                    let mut pcs = Vec::new();
                    pyramid(z, [m0, m1, c1, c0], &mut pcs);
                    for pc in pcs {
                        emit(pc, a, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    }
                    emit([d, z, c1, c0], b, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                } else if (na, nz, nb_c) == (1, 1, 2) {
                    let (mut m0, mut m1, z, d) = (b_vs[0], b_vs[1], z_vs[0], a_vs[0]);
                    if !is_even_perm4(t, [m0, m1, z, d]) {
                        std::mem::swap(&mut m0, &mut m1);
                    }
                    let c0 = get_edge_cut(m0, d, &mut verts, &mut edge_cut_id);
                    let c1 = get_edge_cut(m1, d, &mut verts, &mut edge_cut_id);
                    let mut pcs = Vec::new();
                    pyramid(z, [m0, m1, c1, c0], &mut pcs);
                    for pc in pcs {
                        emit(pc, b, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    }
                    emit([d, z, c1, c0], a, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                } else if (na, nz, nb_c) == (1, 2, 1) {
                    let (a0, mut z0, mut z1, b0) = (a_vs[0], z_vs[0], z_vs[1], b_vs[0]);
                    if !is_even_perm4(t, [a0, z0, z1, b0]) {
                        std::mem::swap(&mut z0, &mut z1);
                    }
                    let c = get_edge_cut(a0, b0, &mut verts, &mut edge_cut_id);
                    emit([a0, z0, z1, c], a, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    emit([b0, z1, z0, c], b, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                }
            }
            continue;
        }

        let ls = [labels[t[0] as usize], labels[t[1] as usize], labels[t[2] as usize], labels[t[3] as usize]];
        let mut uniq: Vec<usize> = ls.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() == 1 {
            emit(t, uniq[0], &verts, &mut out_tets, &mut out_regs, &mut rejected);
        } else if uniq.len() == 2 {
            let c0 = ls.iter().filter(|&&l| l == uniq[0]).count();
            if c0 == 3 || c0 == 1 {
                let (maj, mn) = if c0 == 3 { (uniq[0], uniq[1]) } else { (uniq[1], uniq[0]) };
                let a_vs: Vec<u32> = t.iter().copied().filter(|&k| labels[k as usize] == maj).collect();
                let d = t.iter().copied().find(|&k| labels[k as usize] == mn).unwrap();
                let (a0, mut a1, mut a2) = (a_vs[0], a_vs[1], a_vs[2]);
                if !is_even_perm4(t, [a0, a1, a2, d]) {
                    std::mem::swap(&mut a1, &mut a2);
                }
                let q = [
                    get_edge_cut(a0, d, &mut verts, &mut edge_cut_id),
                    get_edge_cut(a1, d, &mut verts, &mut edge_cut_id),
                    get_edge_cut(a2, d, &mut verts, &mut edge_cut_id),
                ];
                let mut pcs = Vec::new();
                prism([a0, a1, a2], q, &mut pcs);
                for pc in pcs {
                    emit(pc, maj, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                }
                emit([q[0], q[1], q[2], d], mn, &verts, &mut out_tets, &mut out_regs, &mut rejected);
            } else {
                let (a, b) = (uniq[0], uniq[1]);
                let a_vs: Vec<u32> = t.iter().copied().filter(|&k| labels[k as usize] == a).collect();
                let b_vs: Vec<u32> = t.iter().copied().filter(|&k| labels[k as usize] == b).collect();
                let (a0, a1, mut b0, mut b1) = (a_vs[0], a_vs[1], b_vs[0], b_vs[1]);
                if !is_even_perm4(t, [a0, a1, b0, b1]) {
                    std::mem::swap(&mut b0, &mut b1);
                }
                let c00 = get_edge_cut(a0, b0, &mut verts, &mut edge_cut_id);
                let c01 = get_edge_cut(a0, b1, &mut verts, &mut edge_cut_id);
                let c10 = get_edge_cut(a1, b0, &mut verts, &mut edge_cut_id);
                let c11 = get_edge_cut(a1, b1, &mut verts, &mut edge_cut_id);
                let mut pcs_a = Vec::new();
                prism([a0, c00, c01], [a1, c10, c11], &mut pcs_a);
                for pc in pcs_a {
                    emit(pc, a, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                }
                let mut pcs_b = Vec::new();
                prism([b0, c00, c10], [b1, c01, c11], &mut pcs_b);
                for pc in pcs_b {
                    emit(pc, b, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                }
            }
        } else if uniq.len() == 3 {
            let maj = *uniq.iter().find(|&&u| ls.iter().filter(|&&l| l == u).count() == 2).unwrap();
            let mns: Vec<usize> = uniq.iter().copied().filter(|&u| u != maj).collect();
            let a_vs: Vec<u32> = t.iter().copied().filter(|&k| labels[k as usize] == maj).collect();
            let b_v = t.iter().copied().find(|&k| labels[k as usize] == mns[0]).unwrap();
            let c_v = t.iter().copied().find(|&k| labels[k as usize] == mns[1]).unwrap();
            let t0 = get_face_triple(a_vs[0], b_v, c_v, &mut verts, &mut face_triple_id);
            let t1 = get_face_triple(a_vs[1], b_v, c_v, &mut verts, &mut face_triple_id);
            let mut s_pt = scale(add(verts[t0 as usize], verts[t1 as usize]), 0.5);
            if ls.contains(&dom.m) {
                let t_pts = t.map(|k| verts[k as usize]);
                let h_t = TET_EDGES.iter().map(|e| dist(t_pts[e[0]], t_pts[e[1]])).fold(0.0f64, f64::max).max(1e-12);
                if dom.union_sdf(s_pt).abs() > 1e-6 * h_t {
                    let (mut p_in, mut n_in, mut p_out, mut n_out) = ([0.0; 3], 0usize, [0.0; 3], 0usize);
                    for k in 0..4 {
                        if ls[k] == dom.m {
                            p_out = add(p_out, t_pts[k]);
                            n_out += 1;
                        } else {
                            p_in = add(p_in, t_pts[k]);
                            n_in += 1;
                        }
                    }
                    p_in = scale(p_in, 1.0 / n_in.max(1) as f64);
                    p_out = scale(p_out, 1.0 / n_out.max(1) as f64);
                    let reg_pair: Vec<usize> = uniq.iter().copied().filter(|&u| u != dom.m).collect();
                    let mut x = s_pt;
                    if reg_pair.len() == 2 {
                        let (ra, rb) = (reg_pair[0], reg_pair[1]);
                        let eps_g = 1e-5 * h_t;
                        let eps_in = 1e-4 * h_t;
                        for _ in 0..6 {
                            let u_val = dom.union_sdf(x);
                            let mut g_u = [0.0; 3];
                            for ax in 0..3 {
                                let (mut xp, mut xm) = (x, x);
                                xp[ax] += eps_g;
                                xm[ax] -= eps_g;
                                g_u[ax] = (dom.union_sdf(xp) - dom.union_sdf(xm)) / (2.0 * eps_g);
                            }
                            let gu_n = norm(g_u);
                            let n_u = if gu_n > 1e-12 { scale(g_u, 1.0 / gu_n) } else { unit(sub(p_out, p_in)) };
                            let x_in = sub(x, scale(n_u, eps_in));
                            let f_val = interface_fn_prefix(&dom, ra, rb, x_in);
                            let mut g_f = [0.0; 3];
                            for ax in 0..3 {
                                let (mut xp, mut xm) = (x_in, x_in);
                                xp[ax] += eps_g;
                                xm[ax] -= eps_g;
                                g_f[ax] = (interface_fn_prefix(&dom, ra, rb, xp)
                                    - interface_fn_prefix(&dom, ra, rb, xm))
                                    / (2.0 * eps_g);
                            }
                            let m00 = dot(g_u, g_u);
                            let m01 = dot(g_u, g_f);
                            let m11 = dot(g_f, g_f);
                            let det = m00 * m11 - m01 * m01;
                            let dx = if det > 1e-16 * m00 * m11 {
                                let c0 = (-u_val * m11 + f_val * m01) / det;
                                let c1 = (u_val * m01 - f_val * m00) / det;
                                add(scale(g_u, c0), scale(g_f, c1))
                            } else if m00 > 1e-20 {
                                scale(g_u, -u_val / m00)
                            } else {
                                break;
                            };
                            let dl = norm(dx);
                            let step = if dl > 0.5 * h_t { scale(dx, 0.5 * h_t / dl) } else { dx };
                            x = add(x, step);
                            if u_val.abs() <= 1e-7 * h_t && f_val.abs() <= 1e-7 * h_t {
                                break;
                            }
                        }
                    }
                    let valid_in_tet = |cand_x: V3| -> bool {
                        bary_tet_3d(t_pts, cand_x).is_some_and(|l| l.iter().all(|&v| v >= 1e-4))
                    };
                    if dom.union_sdf(x).abs() <= 1e-5 * h_t && valid_in_tet(x) {
                        s_pt = x;
                    } else if dom.union_sdf(s_pt) <= 0.0 && dom.union_sdf(p_out) > 0.0 {
                        let (pt, _) = edge_root_union_3d(&dom, s_pt, p_out);
                        if valid_in_tet(pt) {
                            s_pt = pt;
                        }
                    } else if dom.union_sdf(s_pt) > 0.0 && dom.union_sdf(p_in) <= 0.0 {
                        let (pt, _) = edge_root_union_3d(&dom, p_in, s_pt);
                        if valid_in_tet(pt) {
                            s_pt = pt;
                        }
                    }
                }
            } else if uniq.len() == 3 {
                let t_pts = t.map(|k| verts[k as usize]);
                let h_t = TET_EDGES.iter().map(|e| dist(t_pts[e[0]], t_pts[e[1]])).fold(0.0f64, f64::max).max(1e-12);
                let mut sorted = [uniq[0], uniq[1], uniq[2]];
                sorted.sort_unstable();
                let mut x = s_pt;
                let r0 = eval_triple_residual_3d(&dom, sorted, x);
                let mut res = r0[0].hypot(r0[1]);
                let eps_g = 1e-5 * h_t;
                for _ in 0..6 {
                    let f = eval_triple_residual_3d(&dom, sorted, x);
                    let cur_res = f[0].hypot(f[1]);
                    if cur_res <= 1e-10 * h_t {
                        break;
                    }
                    let mut j = [[0.0; 3]; 2];
                    for ax in 0..3 {
                        let (mut xp, mut xm) = (x, x);
                        xp[ax] += eps_g;
                        xm[ax] -= eps_g;
                        let fp = eval_triple_residual_3d(&dom, sorted, xp);
                        let fm = eval_triple_residual_3d(&dom, sorted, xm);
                        j[0][ax] = (fp[0] - fm[0]) / (2.0 * eps_g);
                        j[1][ax] = (fp[1] - fm[1]) / (2.0 * eps_g);
                    }
                    let m00 = dot(j[0], j[0]);
                    let m01 = dot(j[0], j[1]);
                    let m11 = dot(j[1], j[1]);
                    let det = m00 * m11 - m01 * m01;
                    if det <= 1e-16 * m00 * m11 {
                        break;
                    }
                    let c0 = (-f[0] * m11 + f[1] * m01) / det;
                    let c1 = (f[0] * m01 - f[1] * m00) / det;
                    let dx = add(scale(j[0], c0), scale(j[1], c1));
                    let dl = norm(dx);
                    let step = if dl > 0.5 * h_t { scale(dx, 0.5 * h_t / dl) } else { dx };
                    let nx = add(x, step);
                    let nf = eval_triple_residual_3d(&dom, sorted, nx);
                    let nres = nf[0].hypot(nf[1]);
                    if nres < cur_res {
                        x = nx;
                        res = nres;
                    } else {
                        break;
                    }
                }
                if res < r0[0].hypot(r0[1]) && bary_tet_3d(t_pts, x).is_some_and(|l| l.iter().all(|&v| v >= 1e-4)) {
                    s_pt = x;
                }
            }
            let s_id = verts.len() as u32;
            verts.push(s_pt);
            for fi in ElemShape::Tet4.faces() {
                let f = [t[fi[0]], t[fi[1]], t[fi[2]]];
                let fls = [labels[f[0] as usize], labels[f[1] as usize], labels[f[2] as usize]];
                if fls[0] != fls[1] && fls[1] != fls[2] && fls[0] != fls[2] {
                    let tf = get_face_triple(f[0], f[1], f[2], &mut verts, &mut face_triple_id);
                    let c01 = get_edge_cut(f[0], f[1], &mut verts, &mut edge_cut_id);
                    let c12 = get_edge_cut(f[1], f[2], &mut verts, &mut edge_cut_id);
                    let c20 = get_edge_cut(f[2], f[0], &mut verts, &mut edge_cut_id);
                    for (tri, reg) in [
                        ([f[0], c01, tf], fls[0]),
                        ([f[0], tf, c20], fls[0]),
                        ([f[1], c12, tf], fls[1]),
                        ([f[1], tf, c01], fls[1]),
                        ([f[2], c20, tf], fls[2]),
                        ([f[2], tf, c12], fls[2]),
                    ] {
                        emit([s_id, tri[0], tri[1], tri[2]], reg, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    }
                } else {
                    let xi = (0..3).find(|&k| fls[k] != maj).unwrap();
                    let (x_v, a0, a1) = (f[xi], f[(xi + 1) % 3], f[(xi + 2) % 3]);
                    let lx = fls[xi];
                    let c0 = get_edge_cut(x_v, a0, &mut verts, &mut edge_cut_id);
                    let c1 = get_edge_cut(x_v, a1, &mut verts, &mut edge_cut_id);
                    emit([s_id, x_v, c0, c1], lx, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    let q = [a0, a1, c1, c0];
                    let m = *q.iter().min().unwrap();
                    if m == q[0] || m == q[2] {
                        emit([s_id, q[0], q[1], q[2]], maj, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                        emit([s_id, q[0], q[2], q[3]], maj, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    } else {
                        emit([s_id, q[1], q[2], q[3]], maj, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                        emit([s_id, q[1], q[3], q[0]], maj, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                    }
                }
            }
        } else {
            let (v0, v1, v2, v3) = (t[0], t[1], t[2], t[3]);
            let qp = if ls.contains(&dom.m) {
                let mut sum = [0.0; 3];
                for fi in ElemShape::Tet4.faces() {
                    let tid = get_face_triple(t[fi[0]], t[fi[1]], t[fi[2]], &mut verts, &mut face_triple_id);
                    sum = add(sum, verts[tid as usize]);
                }
                let mut q_pt = scale(sum, 0.25);
                let t_pts = t.map(|k| verts[k as usize]);
                let h_t = TET_EDGES.iter().map(|e| dist(t_pts[e[0]], t_pts[e[1]])).fold(0.0f64, f64::max).max(1e-12);
                if dom.union_sdf(q_pt).abs() > 1e-6 * h_t {
                    let (mut p_in, mut n_in, mut p_out, mut n_out) = ([0.0; 3], 0usize, [0.0; 3], 0usize);
                    for k in 0..4 {
                        if ls[k] == dom.m {
                            p_out = add(p_out, t_pts[k]);
                            n_out += 1;
                        } else {
                            p_in = add(p_in, t_pts[k]);
                            n_in += 1;
                        }
                    }
                    p_in = scale(p_in, 1.0 / n_in.max(1) as f64);
                    p_out = scale(p_out, 1.0 / n_out.max(1) as f64);
                    let pt = if dom.union_sdf(q_pt) <= 0.0 && dom.union_sdf(p_out) > 0.0 {
                        Some(edge_root_union_3d(&dom, q_pt, p_out).0)
                    } else if dom.union_sdf(q_pt) > 0.0 && dom.union_sdf(p_in) <= 0.0 {
                        Some(edge_root_union_3d(&dom, p_in, q_pt).0)
                    } else {
                        None
                    };
                    if let Some(pt) = pt
                        && bary_tet_3d(t_pts, pt).is_some_and(|l| l.iter().all(|&v| v >= 1e-4))
                    {
                        q_pt = pt;
                    }
                }
                q_pt
            } else {
                quad_point_3d(
                    &dom,
                    ls,
                    [verts[v0 as usize], verts[v1 as usize], verts[v2 as usize], verts[v3 as usize]],
                )
            };
            let q_id = verts.len() as u32;
            verts.push(qp);
            for fi in ElemShape::Tet4.faces() {
                let f = [t[fi[0]], t[fi[1]], t[fi[2]]];
                let tf = get_face_triple(f[0], f[1], f[2], &mut verts, &mut face_triple_id);
                let c01 = get_edge_cut(f[0], f[1], &mut verts, &mut edge_cut_id);
                let c12 = get_edge_cut(f[1], f[2], &mut verts, &mut edge_cut_id);
                let c20 = get_edge_cut(f[2], f[0], &mut verts, &mut edge_cut_id);
                for (tri, reg) in [
                    ([f[0], c01, tf], labels[f[0] as usize]),
                    ([f[0], tf, c20], labels[f[0] as usize]),
                    ([f[1], c12, tf], labels[f[1] as usize]),
                    ([f[1], tf, c01], labels[f[1] as usize]),
                    ([f[2], c20, tf], labels[f[2] as usize]),
                    ([f[2], tf, c12], labels[f[2] as usize]),
                ] {
                    emit([q_id, tri[0], tri[1], tri[2]], reg, &verts, &mut out_tets, &mut out_regs, &mut rejected);
                }
            }
        }
    }

    if out_tets.is_empty() {
        return Err("multi-region 3D meshing produced no elements".into());
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    collapse_short_edges_multiregion(&verts, &mut out_tets, &mut out_regs, &dom);
    if let Some(hook) = conform_hook {
        hook(&mut verts, &out_tets, &out_regs, &dom);
    }
    smooth_multiregion_3d(&mut verts, &out_tets, &out_regs, &dom);

    let mut m = Mesh {
        nodes: verts,
        elems: out_tets.into_iter().map(|t| t.to_vec()).collect(),
        shape: ElemShape::Tet4,
        elem_region: out_regs.into_iter().map(|idx| regions[idx].0).collect(),
        ..Default::default()
    };
    if rejected > 0 {
        m.warnings.push(format!("rejected {rejected} non-positive cut tetrahedron(s) in multi-region 3D mesh"));
    }
    m.compact();
    if p.shape == ElemShape::Tet10 {
        m.to_quadratic(ElemShape::Tet10, &|_| None);
        // Project mid-edge nodes only on actual boundary or 2-region interface facet edges,
        // so interior edges spanning across thin/concave regions stay straight, guarding element Jacobian.
        let mut face_regs: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
        for (ei, e) in m.elems.iter().enumerate() {
            let r_idx = regions.iter().position(|(id, _)| *id == m.elem_region[ei]).unwrap_or(0);
            for f in tet_faces([e[0], e[1], e[2], e[3]]) {
                face_regs.entry(f).or_default().push(r_idx);
            }
        }
        let mut edge_ifaces: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
        for (f, rs) in face_regs {
            let pair = if rs.len() == 1 {
                Some((rs[0], dom.m))
            } else if rs.len() == 2 && rs[0] != rs[1] {
                Some((rs[0].min(rs[1]), rs[0].max(rs[1])))
            } else {
                None
            };
            if let Some(pair) = pair {
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    let list = edge_ifaces.entry(ek(f[i], f[j])).or_default();
                    if !list.contains(&pair) {
                        list.push(pair);
                    }
                }
            }
        }
        let mids = ElemShape::Tet10.mid_edges();
        let mut moved: Vec<Option<V3>> = vec![None; m.nodes.len()];
        let mut done = vec![false; m.nodes.len()];
        for ei in 0..m.elems.len() {
            for (mi, me) in mids.iter().enumerate() {
                let (a, b, c) = (m.elems[ei][me[0]], m.elems[ei][me[1]], m.elems[ei][4 + mi]);
                if done[c as usize] {
                    continue;
                }
                done[c as usize] = true;
                let Some(pairs) = edge_ifaces.get(&ek(a, b)) else { continue };
                if pairs.len() != 1 {
                    continue;
                }
                let (ra, rb) = pairs[0];
                let chord = m.nodes[c as usize];
                let l = dist(m.nodes[a as usize], m.nodes[b as usize]);
                if l < 1e-12 {
                    continue;
                }
                let eps = 1e-5 * l;
                let mut x = chord;
                for _ in 0..5 {
                    let f = dom.interface_fn(ra, rb, x);
                    if f.abs() < 1e-8 * l {
                        break;
                    }
                    let mut g = [0.0; 3];
                    for ax in 0..3 {
                        let (mut xp, mut xm) = (x, x);
                        xp[ax] += eps;
                        xm[ax] -= eps;
                        g[ax] = (dom.interface_fn(ra, rb, xp) - dom.interface_fn(ra, rb, xm)) / (2.0 * eps);
                    }
                    let gg = dot(g, g);
                    if gg < 1e-20 {
                        break;
                    }
                    x = sub(x, scale(g, f / gg));
                }
                if dist(x, chord) < 0.25 * l && dom.interface_fn(ra, rb, x).abs() < 1e-4 * l {
                    moved[c as usize] = Some(chord);
                    m.nodes[c as usize] = x;
                }
            }
        }
        for _ in 0..4 {
            let mut any = false;
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                if quad_min_jacobian(&x) > 0.02 {
                    continue;
                }
                for mi in 0..mids.len() {
                    if let Some(ch) = moved[e[4 + mi] as usize].take() {
                        m.nodes[e[4 + mi] as usize] = ch;
                        any = true;
                    }
                }
            }
            if !any {
                break;
            }
        }
    }
    m.finalize();
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::super::{BoolOp, Feature, PartDim, Plane};
    use super::*;

    fn u(s: Shape) -> Feature {
        Feature { op: BoolOp::Union, shape: s }
    }
    fn s(s: Shape) -> Feature {
        Feature { op: BoolOp::Subtract, shape: s }
    }
    fn bx(c: V3, size: V3) -> Shape {
        Shape::Box { center: c, size, rot: [0.0; 3] }
    }

    /// Solids with curved and sharp, convex and concave edges, and an element size that resolves
    /// them (two or more elements across every feature).
    fn resolved() -> Vec<(&'static str, Vec<Feature>, f64)> {
        let (ri, ro, l) = (0.05, 0.1, 0.03);
        let rc = 0.02;
        vec![
            ("cylinder", vec![u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.1], r: 0.05 })], 0.01),
            ("sphere", vec![u(Shape::Sphere { center: [0.01, -0.02, 0.003], r: 0.1 })], 0.02),
            (
                "tube",
                vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.1 }),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, 0.06], r: 0.06 }),
                ],
                0.01,
            ),
            (
                "quarter ring",
                vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: ro }),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, l + 0.01], r: ri }),
                    s(bx([-0.5, 0.0, l / 2.0], [1.0, 2.0, 1.0])),
                    s(bx([0.0, -0.5, l / 2.0], [2.0, 1.0, 1.0])),
                ],
                0.005,
            ),
            (
                "block with round and pocket",
                vec![
                    u(bx([0.0; 3], [0.2, 0.12, 0.1])),
                    s(bx([0.1, 0.0, 0.05], [2.0 * rc, 0.2, 2.0 * rc])),
                    u(Shape::Cylinder { a: [0.1 - rc, -0.06, 0.05 - rc], b: [0.1 - rc, 0.06, 0.05 - rc], r: rc }),
                    s(Shape::Sphere { center: [-0.03, 0.0, 0.05], r: 0.035 }),
                ],
                0.01,
            ),
            (
                "plate with hole",
                vec![
                    u(bx([0.0; 3], [0.2, 0.1, 0.04])),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.005,
            ),
            ("frustum", vec![u(Shape::Cone { a: [0.0; 3], b: [0.0, 0.0, 0.1], ra: 0.05, rb: 0.025 })], 0.01),
            ("L notch", vec![u(bx([0.0; 3], [0.1, 0.1, 0.1])), s(bx([0.03, 0.0, 0.03], [0.06, 0.2, 0.06]))], 0.01),
            (
                "groove",
                vec![
                    u(bx([0.0; 3], [0.12, 0.08, 0.06])),
                    s(Shape::Cylinder { a: [0.0, -0.1, 0.03], b: [0.0, 0.1, 0.03], r: 0.025 }),
                ],
                0.005,
            ),
            (
                "boss on plate",
                vec![
                    u(bx([0.0; 3], [0.12, 0.12, 0.02])),
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.0075,
            ),
            (
                "rotated box",
                vec![u(Shape::Box { center: [0.0; 3], size: [0.1, 0.06, 0.04], rot: [0.0, 0.0, 30.0] })],
                0.01,
            ),
            (
                "torus",
                vec![u(Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.08, minor: 0.03 })],
                0.01,
            ),
        ]
    }

    fn part(f: Vec<Feature>) -> FePart {
        FePart { dim: PartDim::Solid, features: f, plane: Plane::default(), areas: vec![] }
    }

    fn params(shape: ElemShape, h: f64) -> MeshParams {
        MeshParams { shape, size: h, min_size: h, growth: 1.3 }
    }

    /// Every hexahedron valid with margin (scaled Jacobian at the corners, det J at the Gauss
    /// points, both above 0.1), every boundary node on the true surface, no boundary face across a
    /// sharp edge, and no quality warning.
    #[test]
    fn hex_quality_on_resolved_solids() {
        for (name, f, h) in resolved() {
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            let mut worst = f64::INFINITY;
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                worst = worst.min(hex_scaled_jacobian(&x)).min(hex_gauss_jacobian(&x));
            }
            assert!(worst > 0.1, "{name}: smallest scaled / Gauss-point Jacobian {worst}");
            let off = m
                .nodes
                .iter()
                .zip(&m.boundary)
                .filter(|(_, b)| **b)
                .map(|(x, _)| solid.sdf(*x).abs())
                .fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            if name != "block with round and pocket" {
                // (its round has a radius of two elements: faces across the tangent junction
                // cover more than 15° of it)
                assert!(!m.face_patch.contains(&u32::MAX), "{name}: boundary faces across a sharp edge");
            }
            assert!(
                !m.warnings.iter().any(|w| w.starts_with("invalid hexahedra") || w.starts_with("flat hexahedron")),
                "{name}: {:?}",
                m.warnings
            );
        }
    }

    /// An imported surface is meshed with its surface patches (B-rep faces, groups, smooth
    /// regions): the sharp edges and corners of a cube and the rims of a cylinder are mesh edges,
    /// like those of the primitives, so no boundary face cuts across an edge and nothing is
    /// reported.
    #[test]
    fn hex_keeps_the_edges_of_an_imported_surface() {
        use super::super::patch::fixtures::{circle, cube, prism, stl_solid, tmp_file};
        let shapes = [("cube", cube(), 0.1), ("cylinder", prism(&circle(48, 0.5), 1.0), 0.07)];
        for (name, (v, t), h) in shapes {
            let path = tmp_file(&format!("hex_{name}"), "stl", stl_solid(name, &v, &t).as_bytes());
            let f = vec![u(Shape::SurfaceMesh { path, scale: 1.0, offset: [0.0; 3], crease: 30.0 })];
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            assert!(
                !m.face_patch.is_empty() && !m.face_patch.contains(&u32::MAX),
                "{name}: boundary faces across a sharp edge"
            );
            assert!(m.warnings.is_empty(), "{name}: {:?}", m.warnings);
            let off = m
                .nodes
                .iter()
                .zip(&m.boundary)
                .filter(|(_, b)| **b)
                .map(|(x, _)| solid.sdf(*x).abs())
                .fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex_quality(&x) > 0.0, "{name}: element invalid or with a flat corner");
            }
        }
    }

    /// Geometry too fine for the element size (walls two to three elements thick, rounds of one
    /// element): the elements stay valid; what the mesh cannot follow is reported as a jagged
    /// boundary, not as invalid elements.
    #[test]
    fn hex_valid_on_coarse_solids() {
        let cases = [
            (
                "tube",
                vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.1 }),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, 0.06], r: 0.06 }),
                ],
                0.015,
            ),
            (
                "plate with hole",
                vec![
                    u(bx([0.0; 3], [0.2, 0.1, 0.04])),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.01,
            ),
            (
                "boss on plate",
                vec![
                    u(bx([0.0; 3], [0.12, 0.12, 0.02])),
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.01,
            ),
        ];
        for (name, f, h) in cases {
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex_quality(&x) > 0.0, "{name}: element invalid or with a flat corner");
            }
            assert!(!m.warnings.iter().any(|w| w.starts_with("invalid hexahedra")), "{name}: {:?}", m.warnings);
        }
    }

    /// Quadratic hexahedra: mid nodes on the surface, det J positive at the 3×3×3 Gauss points.
    #[test]
    fn hex20_on_curved_solids() {
        for (name, f, h) in
            resolved().into_iter().filter(|c| ["cylinder", "quarter ring", "groove", "torus"].contains(&c.0))
        {
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex20, h)).unwrap();
            let off = m
                .nodes
                .iter()
                .zip(&m.boundary)
                .filter(|(_, b)| **b)
                .map(|(x, _)| solid.sdf(*x).abs())
                .fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex20_min_jacobian(&x) > 0.0, "{name}: 20-node element folded");
            }
        }
    }

    /// The same input gives the same nodes and elements (parallel parts write by index).
    #[test]
    fn hex_mesh_deterministic() {
        let (_, f, h) = resolved().into_iter().find(|c| c.0 == "boss on plate").unwrap();
        let a = mesh(&part(f.clone()), &params(ElemShape::Hex8, h)).unwrap();
        let b = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
        assert_eq!(a.elems, b.elems);
        assert!(a.nodes.iter().zip(&b.nodes).all(|(x, y)| x == y));
    }

    /// Sharp concave junctions and convex circular rims on stepped shafts, crankshaft-like CSG
    /// unions, and bored plates must be recovered without bridging gusset pyramids or rim notches,
    /// while staying closed 2-manifold with positive-volume elements.
    #[test]
    fn tet_preserves_sharp_concave_and_convex_edges() {
        let cases: Vec<(&str, Vec<Feature>, f64, f64)> = vec![
            (
                "boss on plate",
                vec![
                    u(bx([0.0; 3], [0.12, 0.12, 0.02])),
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.0075,
                0.02,
            ),
            (
                "stepped shaft",
                vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.04], r: 0.05 }),
                    u(Shape::Cylinder { a: [0.0, 0.0, 0.04], b: [0.0, 0.0, 0.09], r: 0.025 }),
                ],
                0.010,
                0.02,
            ),
            (
                "crankshaft cyl web",
                vec![
                    u(Shape::Cylinder { a: [0.0, 0.0, -0.04], b: [0.0, 0.0, 0.0], r: 0.020 }),
                    u(Shape::Cylinder { a: [0.0, 0.0, 0.0], b: [0.0, 0.0, 0.015], r: 0.055 }),
                    u(Shape::Cylinder { a: [0.025, 0.0, 0.015], b: [0.025, 0.0, 0.055], r: 0.018 }),
                ],
                0.006,
                0.02,
            ),
            (
                "crankshaft rect web",
                vec![
                    u(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.0], r: 0.020 }),
                    u(bx([0.015, 0.0, 0.012], [0.09, 0.06, 0.024])),
                    u(Shape::Cylinder { a: [0.030, 0.0, 0.024], b: [0.030, 0.0, 0.070], r: 0.018 }),
                ],
                0.010,
                0.02,
            ),
            (
                "plate with hole",
                vec![
                    u(bx([0.0; 3], [0.2, 0.1, 0.04])),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 }),
                ],
                0.005,
                0.08,
            ),
        ];
        for (name, f, h, max_out_frac) in cases {
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Tet4, h)).unwrap();
            let (_, spanning, worst) = face_patches(&m, &solid);
            assert_eq!(spanning, 0, "{name}: {spanning} spanning boundary faces (worst near {worst:?})");
            let mut max_out = f64::NEG_INFINITY;
            let mut min_in = f64::INFINITY;
            let mut bedge: HashMap<(u32, u32), usize> = HashMap::new();
            for bf in &m.bfaces {
                let c = &bf.nodes[..3];
                let cen = scale(
                    add(add(m.nodes[c[0] as usize], m.nodes[c[1] as usize]), m.nodes[c[2] as usize]),
                    1.0 / 3.0,
                );
                let sd = solid.sdf(cen);
                max_out = max_out.max(sd);
                min_in = min_in.min(sd);
                for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                    *bedge.entry(ek(c[i], c[j])).or_insert(0) += 1;
                }
            }
            assert!(
                max_out <= max_out_frac * h,
                "{name}: boundary face protrudes outside solid by {:.3}h (limit {:.3}h)",
                max_out / h,
                max_out_frac
            );
            assert!(
                min_in >= -0.20 * h,
                "{name}: boundary face cuts inside solid by {:.3}h (limit -0.200h)",
                min_in / h
            );
            assert!(
                bedge.values().all(|&cnt| cnt == 2),
                "{name}: boundary is not a closed 2-manifold"
            );
            let mut qmin = f64::INFINITY;
            for e in &m.elems {
                let p = [m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize]];
                assert!(tet_volume(p[0], p[1], p[2], p[3]) > 0.0, "{name}: non-positive tet volume");
                qmin = qmin.min(tet_quality(p[0], p[1], p[2], p[3]));
            }
            assert!(qmin > 0.02, "{name}: minimum tet quality {qmin:.4} <= 0.02");
        }
    }

    /// Slider-crank `Crank` CSG solid (coplanar 14 mm front/rear webs joined to counterweight,
    /// pin boss, crank pin, and main journals): verifies coplanar patch unification, thin-web
    /// Hex8 core recovery / thinness error trigger, and localized Tet4 refinement with clean
    /// dihedral angles and bounded element count.
    #[test]
    fn slider_crank_crank_hex_and_tet() {
        let cyl = |x: f64, z0: f64, z1: f64, r: f64| {
            u(Shape::Cylinder { a: [x, 0.0, z0], b: [x, 0.0, z1], r })
        };
        let feats = vec![
            u(bx([0.0, 0.0, 0.022], [0.2, 0.05, 0.014])),
            u(bx([0.0, 0.0, -0.022], [0.2, 0.05, 0.014])),
            cyl(-0.1, 0.015, 0.029, 0.055),
            cyl(-0.1, -0.029, -0.015, 0.055),
            cyl(0.1, 0.015, 0.029, 0.034),
            cyl(0.1, -0.029, -0.015, 0.034),
            cyl(0.1, -0.02, 0.02, 0.0248),
            cyl(-0.1, 0.02, 0.07, 0.025),
            cyl(-0.1, -0.07, -0.02, 0.025),
        ];
        let solid = Solid::new(&feats).unwrap();

        // Coplanar planes (z = ±0.029, z = ±0.015) must share canonical IDs while staying distinct.
        let pm = PatchMap::build(&solid, 0.006);
        assert_eq!(pm.canon(5), pm.canon(14));
        assert_eq!(pm.canon(5), pm.canon(20));
        assert_ne!(pm.canon(4), pm.canon(5));
        assert_ne!(pm.canon(10), pm.canon(11));
        assert_ne!(pm.canon(4), pm.canon(11));

        // Too-coarse Hex8 must report "too thin for hexahedra" rather than silently dropping webs.
        let err = mesh(&part(feats.clone()), &params(ElemShape::Hex8, 0.010)).unwrap_err();
        assert!(err.contains("too thin for hexahedra"), "unexpected Hex8 coarse error: {err}");

        // Resolved Hex8 (h = 0.006 m): valid Jacobians, no dropped webs, single component.
        let mh = mesh(&part(feats.clone()), &params(ElemShape::Hex8, 0.006)).unwrap();
        assert!(
            !mh.warnings.iter().any(|w| w.contains("too thin")),
            "Hex8 dropped thin web cells: {:?}",
            mh.warnings
        );
        let mut min_sj = f64::INFINITY;
        for e in &mh.elems {
            let x: Vec<V3> = e.iter().map(|k| mh.nodes[*k as usize]).collect();
            let gj = hex_gauss_jacobian(&x);
            let sj = hex_scaled_jacobian(&x);
            assert!(gj > 0.0, "Hex8 inverted Gauss Jacobian {gj}");
            min_sj = min_sj.min(sj);
        }
        assert!(min_sj > 0.05, "Hex8 min scaled Jacobian {min_sj:.4} <= 0.05");
        // Single connected component via node union-find over elements.
        let mut parent: Vec<usize> = (0..mh.elems.len()).collect();
        let find = |p: &mut [usize], mut x: usize| {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        let mut owner = vec![usize::MAX; mh.nodes.len()];
        for (ei, e) in mh.elems.iter().enumerate() {
            for &nid in e {
                let nu = nid as usize;
                if owner[nu] == usize::MAX {
                    owner[nu] = ei;
                } else {
                    let ra = find(&mut parent, owner[nu]);
                    let rb = find(&mut parent, ei);
                    if ra != rb {
                        parent[rb] = ra;
                    }
                }
            }
        }
        let root0 = find(&mut parent, 0);
        assert!(
            (1..mh.elems.len()).all(|ei| find(&mut parent, ei) == root0),
            "Hex8 mesh is disconnected into multiple components"
        );

        // Tet4 Medium / Fine-like sizing: localized refinement (no 295k explosion), clean surface,
        // positive volume, and healthy dihedral angles.
        for (label, p) in [
            ("medium", MeshParams { shape: ElemShape::Tet4, size: 0.022, min_size: 0.00926, growth: 1.35 }),
            ("fine", MeshParams { shape: ElemShape::Tet4, size: 0.015, min_size: 0.00634, growth: 1.25 }),
        ] {
            let mt = mesh(&part(feats.clone()), &p).unwrap();
            let q = jaggedness(&mt, &solid);
            assert!(mt.elems.len() < 80_000, "Tet4 {label} exploded to {} elems", mt.elems.len());
            assert_eq!(q.missed, 0, "Tet4 {label} missed {} surface spot(s)", q.missed);
            assert_eq!(q.spanning, 0, "Tet4 {label} has {} spanning face(s)", q.spanning);
            let mut min_sin = f64::INFINITY;
            for e in &mt.elems {
                let x = [mt.nodes[e[0] as usize], mt.nodes[e[1] as usize], mt.nodes[e[2] as usize], mt.nodes[e[3] as usize]];
                assert!(tet_volume(x[0], x[1], x[2], x[3]) > 0.0, "Tet4 {label} non-positive volume");
                min_sin = min_sin.min(tet_min_sin_dihedral(x[0], x[1], x[2], x[3]));
            }
            let min_deg = min_sin.clamp(0.0, 1.0).asin().to_degrees();
            assert!(min_deg >= 8.0, "Tet4 {label} min dihedral {min_deg:.2}° < 8°");
        }
    }

    /// The shape measure: 1 for a cube (plus the size term 2κ at the target size), its gradient
    /// equal to finite differences, and finite for an inverted element only when regularized.
    #[test]
    fn eta_measure() {
        let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (e, de) = eta(&i3, 0.0, true);
        assert!((e - (1.0 + 2.0 * SIZE_WEIGHT)).abs() < 1e-12);
        assert!(de.iter().flatten().all(|x| x.abs() < 1e-12), "cube is stationary: {de:?}");
        let j = [[1.1, 0.2, -0.1], [0.05, 0.8, 0.3], [-0.2, 0.1, 1.3]];
        for d2 in [0.0, 1e-4] {
            let (e0, de) = eta(&j, d2, true);
            for r in 0..3 {
                for c in 0..3 {
                    let mut jp = j;
                    jp[r][c] += 1e-7;
                    let fd = (eta(&jp, d2, false).0 - e0) / 1e-7;
                    assert!(
                        (fd - de[r][c]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "d eta / d J[{r}][{c}]: {fd} vs {}",
                        de[r][c]
                    );
                }
            }
        }
        let inv = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(eta(&inv, 0.0, false).0.is_infinite());
        assert!(eta(&inv, 1e-4, false).0.is_finite());
    }
}

//! CAD Defeaturing, Mesh Healing, Midsurface/Beam Extraction, and Fluid Volume Prep (`omp-cad`).
//!
//! Governing formulations:
//! - **Cross-Sectional Beam Properties** (Green's theorem on sliced 2D closed polygons in
//!   principal-axis coordinates $(y, z)$ perpendicular to longitudinal PCA axis $\mathbf{e}_1$):
//!   $$A = \frac{1}{2}\sum_i (y_i z_{i+1} - y_{i+1} z_i), \qquad
//!     I_{yy} = \frac{1}{12}\sum_i (z_i^2 + z_i z_{i+1} + z_{i+1}^2)(y_i z_{i+1} - y_{i+1} z_i) - A z_c^2,$$
//!   $$I_{zz} = \frac{1}{12}\sum_i (y_i^2 + y_i y_{i+1} + y_{i+1}^2)(y_i z_{i+1} - y_{i+1} z_i) - A y_c^2.$$
//! - **External CFD Enclosure:** outer box $[x_{\min}-p_x^-, x_{\max}+p_x^+] \times \dots$ with
//!   outward-tagged boundary faces (`inlet`, `outlet`, `wall_*`) minus inverted obstacle (`body_wall`),
//!   yielding exact fluid volume $V_{\text{fluid}} = V_{\text{box}} - V_{\text{solid}}$.

use crate::brep::{
    CadEntityId, EvaluatedSolid, MeshBuilder, add3, build_evaluated_solid, cross3, dot3, len3,
    norm3, ortho_basis, scale3, sub3,
};
use crate::sketch::polygon_signed_area;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;

/// Diagnostic report returned by [`heal_mesh`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealReport {
    pub original_verts: usize,
    pub welded_verts: usize,
    pub removed_degenerate_tris: usize,
    pub removed_duplicate_tris: usize,
    pub flipped_tris: usize,
    pub open_boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub is_watertight: bool,
}

/// Weld nearby vertices, remove degenerate/duplicate triangles, and enforce consistent outward winding.
pub fn heal_mesh(solid: &EvaluatedSolid, weld_tol: f64) -> (EvaluatedSolid, HealReport) {
    let orig_verts = solid.verts.len();
    let tol = weld_tol.max(1e-12);
    let inv_tol = 1.0 / tol;
    let tol_sq = tol * tol;

    // 1. Spatial-grid vertex welding (checking 27 neighbor cells to prevent boundary misses).
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut new_verts: Vec<[f64; 3]> = Vec::new();
    let mut remap = vec![0u32; orig_verts];
    let mut welded_count = 0usize;

    for (i, &p) in solid.verts.iter().enumerate() {
        let cell = [
            (p[0] * inv_tol).floor() as i64,
            (p[1] * inv_tol).floor() as i64,
            (p[2] * inv_tol).floor() as i64,
        ];
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let nc = [cell[0] + dx, cell[1] + dy, cell[2] + dz];
                    if let Some(bucket) = grid.get(&nc) {
                        for &cand in bucket {
                            let q = new_verts[cand as usize];
                            let d2 = dot3(sub3(p, q), sub3(p, q));
                            if d2 <= tol_sq {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if let Some(idx) = found {
            remap[i] = idx;
            welded_count += 1;
        } else {
            let idx = new_verts.len() as u32;
            new_verts.push(p);
            grid.entry(cell).or_default().push(idx);
            remap[i] = idx;
        }
    }

    // 2. Remap triangles, removing degenerate and duplicate triples.
    let orig_tags = solid.tri_face_ids();
    let mut seen_tris: HashSet<[u32; 3]> = HashSet::new();
    let mut new_tris: Vec<[u32; 3]> = Vec::new();
    let mut new_tags: Vec<CadEntityId> = Vec::new();
    let mut removed_degen = 0usize;
    let mut removed_dup = 0usize;

    for (ti, &[a, b, c]) in solid.tris.iter().enumerate() {
        let ia = remap[a as usize];
        let ib = remap[b as usize];
        let ic = remap[c as usize];
        if ia == ib || ib == ic || ic == ia {
            removed_degen += 1;
            continue;
        }
        let pa = new_verts[ia as usize];
        let pb = new_verts[ib as usize];
        let pc = new_verts[ic as usize];
        let area2 = len3(cross3(sub3(pb, pa), sub3(pc, pa)));
        if area2 < 1e-15 {
            removed_degen += 1;
            continue;
        }
        let mut key = [ia, ib, ic];
        key.sort_unstable();
        if !seen_tris.insert(key) {
            removed_dup += 1;
            continue;
        }
        new_tris.push([ia, ib, ic]);
        new_tags.push(
            orig_tags
                .get(ti)
                .cloned()
                .unwrap_or_else(|| CadEntityId::face(0, "surface")),
        );
    }

    // 3. Enforce consistent edge-to-edge winding per connected component, then outward volume sign.
    let mut edge_to_tris: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
    for (ti, &[a, b, c]) in new_tris.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (ek, forward) = if u < v { ((u, v), true) } else { ((v, u), false) };
            edge_to_tris.entry(ek).or_default().push((ti, forward));
        }
    }

    let n_tris = new_tris.len();
    let mut visited = vec![false; n_tris];
    let mut flipped_tris = 0usize;

    for start in 0..n_tris {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut comp = vec![start];
        let mut q = VecDeque::new();
        q.push_back(start);

        while let Some(t_idx) = q.pop_front() {
            let [a, b, c] = new_tris[t_idx];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (ek, my_fwd) = if u < v { ((u, v), true) } else { ((v, u), false) };
                if let Some(inc) = edge_to_tris.get(&ek) {
                    if inc.len() == 2 {
                        for &(nb, nb_orig_fwd) in inc {
                            if !visited[nb] {
                                visited[nb] = true;
                                // Adjacent triangles in a consistent manifold must traverse the shared edge in opposite directions.
                                if nb_orig_fwd == my_fwd {
                                    new_tris[nb].swap(1, 2);
                                    flipped_tris += 1;
                                }
                                comp.push(nb);
                                q.push_back(nb);
                            }
                        }
                    }
                }
            }
        }

        // Flip component if signed volume is negative.
        let mut vol6 = 0.0_f64;
        for &ti in &comp {
            let [a, b, c] = new_tris[ti];
            vol6 += dot3(
                new_verts[a as usize],
                cross3(new_verts[b as usize], new_verts[c as usize]),
            );
        }
        if vol6 < -1e-18 {
            for &ti in &comp {
                new_tris[ti].swap(1, 2);
                flipped_tris += 1;
            }
        }
    }

    // 4. Watertightness audit (boundary & non-manifold edges).
    let mut dir_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut undir_edges: HashMap<(u32, u32), usize> = HashMap::new();
    for &[a, b, c] in &new_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *dir_edges.entry((u, v)).or_insert(0) += 1;
            let k = if u < v { (u, v) } else { (v, u) };
            *undir_edges.entry(k).or_insert(0) += 1;
        }
    }
    let open_boundary_edges = dir_edges
        .iter()
        .filter(|&(&(u, v), &cnt)| cnt == 1 && !dir_edges.contains_key(&(v, u)))
        .count();
    let non_manifold_edges = undir_edges.values().filter(|&&cnt| cnt > 2).count();
    let is_watertight = open_boundary_edges == 0 && non_manifold_edges == 0 && !new_tris.is_empty();

    let healed = build_evaluated_solid(new_verts, new_tris, new_tags, solid.param_hash);
    let report = HealReport {
        original_verts: orig_verts,
        welded_verts: welded_count,
        removed_degenerate_tris: removed_degen,
        removed_duplicate_tris: removed_dup,
        flipped_tris,
        open_boundary_edges,
        non_manifold_edges,
        is_watertight,
    };
    (healed, report)
}

/// Diagnostic report returned by [`defeature_solid`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DefeatureReport {
    pub removed_small_faces: usize,
    pub removed_fillet_faces: usize,
    pub removed_sliver_tris: usize,
    pub heal: HealReport,
}

/// Simplify a CAD solid by collapsing tiny faces, small-radius fillet faces, and sliver triangles.
pub fn defeature_solid(
    solid: &EvaluatedSolid,
    min_face_area: f64,
    max_fillet_radius: f64,
    sliver_aspect: f64,
) -> (EvaluatedSolid, DefeatureReport) {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        let (h, hr) = heal_mesh(solid, 1e-7);
        return (
            h,
            DefeatureReport {
                removed_small_faces: 0,
                removed_fillet_faces: 0,
                removed_sliver_tris: 0,
                heal: hr,
            },
        );
    }

    let mut verts = solid.verts.clone();
    let mut tris = solid.tris.clone();
    let tags = solid.tri_face_ids();

    // 1. Detect tiny faces and small-radius fillet faces.
    let mut small_face_ids: HashSet<CadEntityId> = HashSet::new();
    let mut fillet_face_ids: HashSet<CadEntityId> = HashSet::new();

    for f in &solid.faces {
        if f.area < min_face_area {
            small_face_ids.insert(f.id.clone());
            continue;
        }
        if max_fillet_radius > 0.0 && f.tri_indices.len() >= 2 {
            // Estimate curvature radius from dihedral angles between triangles within this face.
            let mut r_sum = 0.0;
            let mut r_cnt = 0usize;
            for w in f.tri_indices.windows(2) {
                let n0 = tri_normal(&verts, tris[w[0]]);
                let n1 = tri_normal(&verts, tris[w[1]]);
                let cos_a = dot3(n0, n1).clamp(-1.0, 1.0);
                let ang = cos_a.acos();
                if ang > 0.02 && ang < 1.4 {
                    let c0 = tri_centroid(&verts, tris[w[0]]);
                    let c1 = tri_centroid(&verts, tris[w[1]]);
                    let chord = len3(sub3(c1, c0));
                    let r_est = chord / (2.0 * (0.5 * ang).sin()).max(1e-6);
                    r_sum += r_est;
                    r_cnt += 1;
                }
            }
            if r_cnt > 0 && (r_sum / (r_cnt as f64)) <= max_fillet_radius {
                fillet_face_ids.insert(f.id.clone());
            }
        }
    }

    // Collapse vertices of tiny/fillet faces onto their face centroids (topology-preserving contraction).
    let mut collapsed_faces = small_face_ids.clone();
    collapsed_faces.extend(fillet_face_ids.iter().cloned());
    for f in &solid.faces {
        if collapsed_faces.contains(&f.id) {
            for &ti in &f.tri_indices {
                for vi in tris[ti] {
                    verts[vi as usize] = f.centroid;
                }
            }
        }
    }

    // 2. Collapse shortest edge of sliver triangles exceeding `sliver_aspect`.
    let mut removed_sliver_tris = 0usize;
    let max_aspect = sliver_aspect.max(2.0);
    for t in &mut tris {
        let p = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
        let e01 = len3(sub3(p[1], p[0]));
        let e12 = len3(sub3(p[2], p[1]));
        let e20 = len3(sub3(p[0], p[2]));
        let l_max = e01.max(e12).max(e20);
        let area = 0.5 * len3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])));
        if l_max > 1e-12 {
            let h_min = 2.0 * area / l_max;
            let aspect = if h_min > 1e-15 { l_max / h_min } else { f64::INFINITY };
            if aspect > max_aspect {
                // Collapse shortest edge to its midpoint.
                let (u, v) = if e01 <= e12 && e01 <= e20 {
                    (t[0], t[1])
                } else if e12 <= e20 {
                    (t[1], t[2])
                } else {
                    (t[2], t[0])
                };
                let mid = scale3(add3(verts[u as usize], verts[v as usize]), 0.5);
                verts[u as usize] = mid;
                verts[v as usize] = mid;
                removed_sliver_tris += 1;
            }
        }
    }

    let tmp = build_evaluated_solid(verts, tris, tags, solid.param_hash);
    let weld_tol = (min_face_area.sqrt() * 1e-3).clamp(1e-7, 1e-4);
    let (healed, heal) = heal_mesh(&tmp, weld_tol);

    let report = DefeatureReport {
        removed_small_faces: small_face_ids.len(),
        removed_fillet_faces: fillet_face_ids.len(),
        removed_sliver_tris,
        heal,
    };
    (healed, report)
}

/// Midsurface shell extraction result ready for OMP `fe_shell`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MidsurfaceResult {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub normals: Vec<[f64; 3]>,
    /// Local shell wall thickness per triangle (`m`).
    pub thickness_per_tri: Vec<f64>,
    pub mean_thickness: f64,
    pub pair_count: usize,
}

/// Extract a mid-plane shell mesh and per-triangle thickness field from a thin-walled solid.
pub fn extract_midsurface(
    solid: &EvaluatedSolid,
    max_thickness: f64,
) -> Result<MidsurfaceResult, String> {
    if max_thickness <= 0.0 {
        return Err("max_thickness must be positive".into());
    }
    if solid.faces.len() < 2 {
        return Err("extract_midsurface requires a solid with at least 2 faces".into());
    }

    // Score candidate opposing parallel face pairs.
    let mut candidates: Vec<(usize, usize, f64, f64)> = Vec::new();
    for i in 0..solid.faces.len() {
        for j in (i + 1)..solid.faces.len() {
            let fa = &solid.faces[i];
            let fb = &solid.faces[j];
            if fa.area < 1e-12 || fb.area < 1e-12 {
                continue;
            }
            let ndot = dot3(fa.normal, fb.normal);
            if ndot > -0.95 {
                continue;
            }
            // Outward normals point away from each other => (c_a - c_b) . n_a == wall thickness > 0.
            let t = dot3(sub3(fa.centroid, fb.centroid), fa.normal);
            if t <= 1e-9 || t > max_thickness {
                continue;
            }
            // Verify projected 2D overlap perpendicular to n_a.
            let (u, v) = ortho_basis(fa.normal);
            if projected_bbox_overlaps(fa.bbox, fb.bbox, u, v) {
                let area_score = fa.area.min(fb.area);
                candidates.push((i, j, t, area_score));
            }
        }
    }

    // Greedily accept largest-area opposing pairs first.
    candidates.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
    let mut used = vec![false; solid.faces.len()];
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut normals = Vec::new();
    let mut thickness_per_tri = Vec::new();
    let mut pair_count = 0usize;

    for (i, j, t, _) in candidates {
        if used[i] || used[j] {
            continue;
        }
        used[i] = true;
        used[j] = true;
        pair_count += 1;

        let primary = if solid.faces[i].area >= solid.faces[j].area {
            &solid.faces[i]
        } else {
            &solid.faces[j]
        };
        let shift = scale3(primary.normal, -0.5 * t);

        for &ti in &primary.tri_indices {
            let [a, b, c] = solid.tris[ti];
            let base = verts.len() as u32;
            for vi in [a, b, c] {
                verts.push(add3(solid.verts[vi as usize], shift));
                normals.push(primary.normal);
            }
            tris.push([base, base + 1, base + 2]);
            thickness_per_tri.push(t);
        }
    }

    if tris.is_empty() {
        return Err(format!(
            "no opposing parallel face pairs found within max_thickness = {max_thickness} m"
        ));
    }

    let mean_thickness =
        thickness_per_tri.iter().sum::<f64>() / (thickness_per_tri.len() as f64);

    Ok(MidsurfaceResult {
        verts,
        tris,
        normals,
        thickness_per_tri,
        mean_thickness,
        pair_count,
    })
}

fn projected_bbox_overlaps(
    a: ([f64; 3], [f64; 3]),
    b: ([f64; 3], [f64; 3]),
    u: [f64; 3],
    v: [f64; 3],
) -> bool {
    let proj = |bb: ([f64; 3], [f64; 3])| -> ([f64; 2], [f64; 2]) {
        let mut mn = [f64::INFINITY; 2];
        let mut mx = [f64::NEG_INFINITY; 2];
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let p = [
                        if ix == 0 { bb.0[0] } else { bb.1[0] },
                        if iy == 0 { bb.0[1] } else { bb.1[1] },
                        if iz == 0 { bb.0[2] } else { bb.1[2] },
                    ];
                    let pu = dot3(p, u);
                    let pv = dot3(p, v);
                    mn[0] = mn[0].min(pu);
                    mx[0] = mx[0].max(pu);
                    mn[1] = mn[1].min(pv);
                    mx[1] = mx[1].max(pv);
                }
            }
        }
        (mn, mx)
    };
    let (a0, a1) = proj(a);
    let (b0, b1) = proj(b);
    a0[0] <= b1[0] + 1e-6 && a1[0] >= b0[0] - 1e-6 && a0[1] <= b1[1] + 1e-6 && a1[1] >= b0[1] - 1e-6
}

/// Equivalent 1D beam cross-section profile classification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BeamProfile {
    Rect { width: f64, height: f64 },
    Circle { radius: f64 },
    Tube { outer_radius: f64, inner_radius: f64 },
    IBeam { width: f64, height: f64, flange_t: f64, web_t: f64 },
}

/// Result of 3D solid -> 1D beam centerline and cross-section extraction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BeamExtractResult {
    pub centerline: Vec<[f64; 3]>,
    pub principal_axis: [f64; 3],
    pub length: f64,
    pub area: f64,
    pub i_yy: f64,
    pub i_zz: f64,
    pub i_yz: f64,
    pub profile: BeamProfile,
}

/// Extract a 1D beam centerline, cross-section area $A$, moments of inertia $I_{yy}, I_{zz}$,
/// and equivalent profile from a slender 3D [`EvaluatedSolid`].
pub fn extract_beam_centerline(solid: &EvaluatedSolid) -> Result<BeamExtractResult, String> {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        return Err("cannot extract beam centerline from empty solid".into());
    }

    // 1. Area-weighted centroid and 3x3 covariance matrix for PCA principal axis.
    let mut w_sum = 0.0;
    let mut mean = [0.0; 3];
    for &[a, b, c] in &solid.tris {
        let p0 = solid.verts[a as usize];
        let p1 = solid.verts[b as usize];
        let p2 = solid.verts[c as usize];
        let area = 0.5 * len3(cross3(sub3(p1, p0), sub3(p2, p0)));
        let cent = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        mean = add3(mean, scale3(cent, area));
        w_sum += area;
    }
    if w_sum <= 1e-18 {
        return Err("degenerate mesh with zero surface area".into());
    }
    mean = scale3(mean, 1.0 / w_sum);

    let mut cov = [[0.0_f64; 3]; 3];
    for &[a, b, c] in &solid.tris {
        let p0 = solid.verts[a as usize];
        let p1 = solid.verts[b as usize];
        let p2 = solid.verts[c as usize];
        let area = 0.5 * len3(cross3(sub3(p1, p0), sub3(p2, p0)));
        // Exact second-moment integral over triangle (invariant to face triangulation diagonals):
        // ∫_T (x-μ)(x-μ)^T dA = (A/12) * ((q0+q1+q2)(q0+q1+q2)^T + q0 q0^T + q1 q1^T + q2 q2^T)
        let q0 = sub3(p0, mean);
        let q1 = sub3(p1, mean);
        let q2 = sub3(p2, mean);
        let qs = add3(add3(q0, q1), q2);
        let w = area / 12.0;
        for r in 0..3 {
            for col in 0..3 {
                cov[r][col] += w * (qs[r] * qs[col] + q0[r] * q0[col] + q1[r] * q1[col] + q2[r] * q2[col]);
            }
        }
    }

    let (evals, evecs) = jacobi_sym3(cov);
    // Sort eigenvalues descending -> e1 is longitudinal axis.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| evals[b].partial_cmp(&evals[a]).unwrap_or(std::cmp::Ordering::Equal));
    let e1 = norm3(evecs[order[0]]);
    let e2 = norm3(evecs[order[1]]);
    let e3 = norm3(cross3(e1, e2));
    let e2 = norm3(cross3(e3, e1));

    // Longitudinal extent along e1.
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for &v in &solid.verts {
        let s = dot3(sub3(v, mean), e1);
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    let length = s_max - s_min;
    if length <= 1e-9 {
        return Err("solid has zero longitudinal extent".into());
    }

    // 2. Slice mesh at interior stations perpendicular to e1 and compute exact 2D section integrals.
    let n_slices = 9usize;
    let mut centerline = Vec::with_capacity(n_slices + 2);
    let mut sum_area = 0.0;
    let mut sum_iyy = 0.0;
    let mut sum_izz = 0.0;
    let mut sum_iyz = 0.0;
    let mut sum_w = 0.0;
    let mut sum_h = 0.0;
    let mut valid_slices = 0usize;
    let mut has_hole = false;

    for k in 0..n_slices {
        let frac = 0.08 + 0.84 * (k as f64) / ((n_slices - 1) as f64);
        let s = s_min + frac * length;
        let loops = slice_mesh_plane(solid, mean, e1, e2, e3, s);
        if loops.is_empty() {
            continue;
        }
        if loops.len() >= 2 {
            has_hole = true;
        }

        // Accumulate Green's theorem integrals (outer CCW > 0, inner hole CW < 0).
        let mut area_tot = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        let mut iyy0 = 0.0;
        let mut izz0 = 0.0;
        let mut iyz0 = 0.0;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut zmin = f64::INFINITY;
        let mut zmax = f64::NEG_INFINITY;

        for lp in &loops {
            for &p in lp {
                ymin = ymin.min(p[0]);
                ymax = ymax.max(p[0]);
                zmin = zmin.min(p[1]);
                zmax = zmax.max(p[1]);
            }
            let (a, my, mz, iyy_l, izz_l, iyz_l) = polygon_section_integrals(lp);
            area_tot += a;
            sy += my;
            sz += mz;
            iyy0 += iyy_l;
            izz0 += izz_l;
            iyz0 += iyz_l;
        }

        if area_tot.abs() > 1e-12 {
            let sign = if area_tot < 0.0 { -1.0 } else { 1.0 };
            let a = area_tot.abs();
            let yc = sy / area_tot;
            let zc = sz / area_tot;
            let iyy = (sign * iyy0 - a * zc * zc).max(0.0);
            let izz = (sign * izz0 - a * yc * yc).max(0.0);
            let iyz = sign * iyz0 - a * yc * zc;

            let pt3 = add3(
                mean,
                add3(scale3(e1, s), add3(scale3(e2, yc), scale3(e3, zc))),
            );
            centerline.push(pt3);
            sum_area += a;
            sum_iyy += iyy;
            sum_izz += izz;
            sum_iyz += iyz;
            sum_w += ymax - ymin;
            sum_h += zmax - zmin;
            valid_slices += 1;
        }
    }

    if valid_slices == 0 {
        return Err("failed to obtain valid cross-section slices along principal axis".into());
    }

    let inv_k = 1.0 / (valid_slices as f64);
    let area = sum_area * inv_k;
    let i_yy = sum_iyy * inv_k;
    let i_zz = sum_izz * inv_k;
    let i_yz = sum_iyz * inv_k;
    let width = sum_w * inv_k;
    let height = sum_h * inv_k;

    // Extrapolate start and end centerline points to [s_min, s_max].
    let first_c = centerline[0];
    let last_c = *centerline.last().unwrap();
    let s_first = dot3(sub3(first_c, mean), e1);
    let s_last = dot3(sub3(last_c, mean), e1);
    let p_start = add3(first_c, scale3(e1, s_min - s_first));
    let p_end = add3(last_c, scale3(e1, s_max - s_last));
    let mut full_cl = Vec::with_capacity(centerline.len() + 2);
    full_cl.push(p_start);
    full_cl.extend(centerline);
    full_cl.push(p_end);

    // Classify equivalent beam profile from fill ratio A/(w*h) and circularity.
    let bbox_area = (width * height).max(1e-18);
    let fill = area / bbox_area;
    let aspect = (width / height.max(1e-12)).max(height / width.max(1e-12));

    let profile = if has_hole && aspect < 1.15 {
        let r_out = 0.25 * (width + height);
        let r_in = (r_out * r_out - area / PI).max(0.0).sqrt();
        BeamProfile::Tube { outer_radius: r_out, inner_radius: r_in }
    } else if fill > 0.90 {
        BeamProfile::Rect { width, height }
    } else if aspect < 1.15 && (fill - PI / 4.0).abs() < 0.08 {
        BeamProfile::Circle { radius: (area / PI).sqrt() }
    } else if fill < 0.72 {
        // Estimate I-beam flange & web thickness matching area and bounding box.
        let t_est = (area / (2.0 * width + height).max(1e-9)).clamp(1e-4, 0.25 * width.min(height));
        BeamProfile::IBeam {
            width,
            height,
            flange_t: t_est,
            web_t: t_est,
        }
    } else {
        BeamProfile::Rect { width, height }
    };

    Ok(BeamExtractResult {
        centerline: full_cl,
        principal_axis: e1,
        length,
        area,
        i_yy,
        i_zz,
        i_yz,
        profile,
    })
}

/// Slice a closed triangle mesh with a plane at `s` along `e1` and stitch intersection segments into 2D loops.
fn slice_mesh_plane(
    solid: &EvaluatedSolid,
    origin: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    e3: [f64; 3],
    s: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for &[a, b, c] in &solid.tris {
        let p = [
            solid.verts[a as usize],
            solid.verts[b as usize],
            solid.verts[c as usize],
        ];
        let d = [
            dot3(sub3(p[0], origin), e1) - s,
            dot3(sub3(p[1], origin), e1) - s,
            dot3(sub3(p[2], origin), e1) - s,
        ];
        let mut hits = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if (d[i] >= 0.0 && d[j] < 0.0) || (d[i] < 0.0 && d[j] >= 0.0) {
                let t = d[i] / (d[i] - d[j]);
                let q = add3(p[i], scale3(sub3(p[j], p[i]), t));
                let rel = sub3(q, origin);
                hits.push([dot3(rel, e2), dot3(rel, e3)]);
            }
        }
        if hits.len() == 2 {
            let dx = hits[1][0] - hits[0][0];
            let dy = hits[1][1] - hits[0][1];
            if dx * dx + dy * dy > 1e-16 {
                segs.push((hits[0], hits[1]));
            }
        }
    }

    // Stitch undirected segments into closed loops.
    let mut used = vec![false; segs.len()];
    let mut raw_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    let tol = 1e-4;

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut poly = vec![segs[i].0, segs[i].1];
        loop {
            let head = poly[0];
            let tail = *poly.last().unwrap();
            if poly.len() >= 3 && dist2_2d(head, tail) <= tol {
                poly.pop();
                if polygon_signed_area(&poly).abs() > 1e-12 {
                    raw_loops.push(poly);
                }
                break;
            }
            let mut next = None;
            let mut best_d = tol;
            for (j, &(sa, sb)) in segs.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let da = dist2_2d(tail, sa);
                if da <= best_d {
                    best_d = da;
                    next = Some((j, sb));
                }
                let db = dist2_2d(tail, sb);
                if db <= best_d {
                    best_d = db;
                    next = Some((j, sa));
                }
            }
            if let Some((j, pt)) = next {
                used[j] = true;
                poly.push(pt);
            } else {
                break;
            }
        }
    }

    // Orient outer loop CCW (positive) and inner hole loops CW (negative).
    raw_loops.sort_by(|a, b| {
        polygon_signed_area(b)
            .abs()
            .partial_cmp(&polygon_signed_area(a).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (idx, lp) in raw_loops.iter_mut().enumerate() {
        let a = polygon_signed_area(lp);
        if idx == 0 && a < 0.0 {
            lp.reverse();
        } else if idx > 0 && a > 0.0 {
            lp.reverse();
        }
    }
    raw_loops
}

fn polygon_section_integrals(pts: &[[f64; 2]]) -> (f64, f64, f64, f64, f64, f64) {
    let n = pts.len();
    let mut a2 = 0.0;
    let mut cy6 = 0.0;
    let mut cz6 = 0.0;
    let mut iyy12 = 0.0;
    let mut izz12 = 0.0;
    let mut iyz24 = 0.0;
    for i in 0..n {
        let [y0, z0] = pts[i];
        let [y1, z1] = pts[(i + 1) % n];
        let cr = y0 * z1 - y1 * z0;
        a2 += cr;
        cy6 += (y0 + y1) * cr;
        cz6 += (z0 + z1) * cr;
        iyy12 += (z0 * z0 + z0 * z1 + z1 * z1) * cr;
        izz12 += (y0 * y0 + y0 * y1 + y1 * y1) * cr;
        iyz24 += (y0 * z1 + 2.0 * y0 * z0 + 2.0 * y1 * z1 + y1 * z0) * cr;
    }
    (
        0.5 * a2,
        cy6 / 6.0,
        cz6 / 6.0,
        iyy12 / 12.0,
        izz12 / 12.0,
        iyz24 / 24.0,
    )
}

/// Fluid domain extraction mode for CFD simulation prep.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum FluidVolumeMode {
    /// External bounding enclosure around the solid with `-x`/`+x` inlet/outlet and `body_wall`.
    Enclosure {
        pad_neg: [f64; 3],
        pad_pos: [f64; 3],
    },
    /// Internal fluid cavity extracted from a hollow shell/pipe solid by capping open ends.
    InternalCavity {
        cap_faces: Vec<CadEntityId>,
    },
}

/// Extract an external CFD enclosure or internal fluid cavity volume from a solid mesh.
pub fn extract_fluid_volume(
    solid: &EvaluatedSolid,
    mode: FluidVolumeMode,
) -> Result<EvaluatedSolid, String> {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        return Err("cannot extract fluid volume from empty solid".into());
    }

    match mode {
        FluidVolumeMode::Enclosure { pad_neg, pad_pos } => {
            let (bmin, bmax) = solid.bbox;
            let x0 = bmin[0] - pad_neg[0].abs();
            let y0 = bmin[1] - pad_neg[1].abs();
            let z0 = bmin[2] - pad_neg[2].abs();
            let x1 = bmax[0] + pad_pos[0].abs();
            let y1 = bmax[1] + pad_pos[1].abs();
            let z1 = bmax[2] + pad_pos[2].abs();

            let mut mb = MeshBuilder::new();
            let v = [
                mb.push_vert([x0, y0, z0]),
                mb.push_vert([x1, y0, z0]),
                mb.push_vert([x1, y1, z0]),
                mb.push_vert([x0, y1, z0]),
                mb.push_vert([x0, y0, z1]),
                mb.push_vert([x1, y0, z1]),
                mb.push_vert([x1, y1, z1]),
                mb.push_vert([x0, y1, z1]),
            ];
            let fid = 9001u32;
            mb.push_quad(v[0], v[4], v[7], v[3], CadEntityId::face(fid, "inlet"));
            mb.push_quad(v[1], v[2], v[6], v[5], CadEntityId::face(fid, "outlet"));
            mb.push_quad(v[0], v[1], v[5], v[4], CadEntityId::face(fid, "wall_ymin"));
            mb.push_quad(v[3], v[7], v[6], v[2], CadEntityId::face(fid, "wall_ymax"));
            mb.push_quad(v[0], v[3], v[2], v[1], CadEntityId::face(fid, "wall_zmin"));
            mb.push_quad(v[4], v[5], v[6], v[7], CadEntityId::face(fid, "wall_zmax"));

            // Embed inverted solid obstacle tagged "body_wall" so fluid volume = V_box - V_solid.
            let body_tag = CadEntityId::face(fid, "body_wall");
            let off = mb.verts.len() as u32;
            for &p in &solid.verts {
                mb.push_vert(p);
            }
            for &[a, b, c] in &solid.tris {
                mb.push_tri(off + a, off + c, off + b, body_tag.clone());
            }

            Ok(mb.finalize(solid.param_hash))
        }
        FluidVolumeMode::InternalCavity { cap_faces } => {
            let tri_tags = solid.tri_face_ids();
            let has_shell_inner = solid.faces.iter().any(|f| f.id.tag == "shell_inner");
            let fid = 9002u32;

            let mut mb = MeshBuilder::new();
            let mut vmap: HashMap<u32, u32> = HashMap::new();
            let mut kept_tris: Vec<[u32; 3]> = Vec::new();
            let wall_tag = CadEntityId::face(fid, "cavity_wall");

            for (ti, &[a, b, c]) in solid.tris.iter().enumerate() {
                let tag = &tri_tags[ti];
                let keep = if has_shell_inner {
                    tag.tag == "shell_inner"
                } else if !cap_faces.is_empty() {
                    !cap_faces.contains(tag)
                } else {
                    true
                };
                if !keep {
                    continue;
                }
                let mut mapped = [0u32; 3];
                for (k, orig_i) in [a, b, c].into_iter().enumerate() {
                    let ni = *vmap.entry(orig_i).or_insert_with(|| mb.push_vert(solid.verts[orig_i as usize]));
                    mapped[k] = ni;
                }
                // Flip inner wall normals so cavity fluid faces outward.
                let flipped = [mapped[0], mapped[2], mapped[1]];
                mb.push_tri(flipped[0], flipped[1], flipped[2], wall_tag.clone());
                kept_tris.push(flipped);
            }

            if kept_tris.is_empty() {
                return Err("InternalCavity: no inner wall triangles matched".into());
            }

            // Detect open boundary directed edges (u -> v with no twin v -> u) and cap each loop.
            let mut dir_edges: HashSet<(u32, u32)> = HashSet::new();
            for &[a, b, c] in &kept_tris {
                dir_edges.insert((a, b));
                dir_edges.insert((b, c));
                dir_edges.insert((c, a));
            }
            let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
            for &(u, v) in &dir_edges {
                if !dir_edges.contains(&(v, u)) {
                    // Cap must traverse reverse direction (v -> u) to close manifold consistently.
                    next_map.entry(v).or_default().push(u);
                }
            }

            let mut visited_edges: HashSet<(u32, u32)> = HashSet::new();
            let mut cap_idx = 0usize;
            let keys: Vec<u32> = next_map.keys().copied().collect();
            for start in keys {
                let targets = next_map.get(&start).cloned().unwrap_or_default();
                for nxt in targets {
                    if !visited_edges.insert((start, nxt)) {
                        continue;
                    }
                    let mut loop_verts = vec![start, nxt];
                    let mut cur = nxt;
                    let mut guard = kept_tris.len() + 16;
                    while cur != start && guard > 0 {
                        guard -= 1;
                        if let Some(cands) = next_map.get(&cur) {
                            if let Some(&cand) =
                                cands.iter().find(|&&c| !visited_edges.contains(&(cur, c)))
                            {
                                visited_edges.insert((cur, cand));
                                cur = cand;
                                if cur != start {
                                    loop_verts.push(cur);
                                }
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    if cur == start && loop_verts.len() >= 3 {
                        let mut cent = [0.0; 3];
                        for &vi in &loop_verts {
                            cent = add3(cent, mb.verts[vi as usize]);
                        }
                        cent = scale3(cent, 1.0 / (loop_verts.len() as f64));
                        let ci = mb.push_vert(cent);
                        let cap_tag = CadEntityId::face(fid, format!("cavity_cap_{cap_idx}"));
                        cap_idx += 1;
                        for k in 0..loop_verts.len() {
                            let u = loop_verts[k];
                            let v = loop_verts[(k + 1) % loop_verts.len()];
                            mb.push_tri(ci, u, v, cap_tag.clone());
                        }
                    }
                }
            }

            mb.ensure_outward_winding();
            Ok(mb.finalize(solid.param_hash))
        }
    }
}

/// Exact Jacobi eigenvalue solver for a 3x3 symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_as_rows)`.
fn jacobi_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let evals = [a[0][0], a[1][1], a[2][2]];
    let evecs = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    (evals, evecs)
}

fn tri_normal(verts: &[[f64; 3]], t: [u32; 3]) -> [f64; 3] {
    norm3(cross3(
        sub3(verts[t[1] as usize], verts[t[0] as usize]),
        sub3(verts[t[2] as usize], verts[t[0] as usize]),
    ))
}

fn tri_centroid(verts: &[[f64; 3]], t: [u32; 3]) -> [f64; 3] {
    scale3(
        add3(
            add3(verts[t[0] as usize], verts[t[1] as usize]),
            verts[t[2] as usize],
        ),
        1.0 / 3.0,
    )
}

fn dist2_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep::{
        CadFeatureKind, CadPart, FeatureOp, compute_mass_props, evaluate_part,
    };
    use crate::sketch::DimValue;
    use std::collections::BTreeMap;

    #[test]
    fn midsurface_extracts_thin_plate_thickness() {
        let mut part = CadPart::new("plate", "ThinPlate");
        part.add_feature(
            "PlateBox",
            CadFeatureKind::PrimitiveBox {
                center: [0.0, 0.0, 0.0],
                size: [
                    DimValue::Value(0.40),
                    DimValue::Value(0.30),
                    DimValue::Value(0.005),
                ],
                op: FeatureOp::NewBody,
            },
        );
        let solid = evaluate_part(&part, &BTreeMap::new()).unwrap();
        let mid = extract_midsurface(&solid, 0.02).expect("midsurface failed");
        assert_eq!(mid.pair_count, 1);
        assert!((mid.mean_thickness - 0.005).abs() < 1e-9);
        assert!(mid.verts.iter().all(|v| v[2].abs() < 1e-9));
    }

    #[test]
    fn beam_centerline_rect_area_and_inertia() {
        let l = 1.0_f64;
        let w = 0.04_f64;
        let h = 0.06_f64;
        let mut part = CadPart::new("beam", "RectBeam");
        part.add_feature(
            "BeamBox",
            CadFeatureKind::PrimitiveBox {
                center: [0.5 * l, 0.0, 0.0],
                size: [DimValue::Value(l), DimValue::Value(w), DimValue::Value(h)],
                op: FeatureOp::NewBody,
            },
        );
        let solid = evaluate_part(&part, &BTreeMap::new()).unwrap();
        let beam = extract_beam_centerline(&solid).expect("beam extraction failed");
        assert!((beam.length - l).abs() < 1e-6);
        assert!((beam.principal_axis[0].abs() - 1.0).abs() < 1e-6);
        assert!((beam.area - w * h).abs() / (w * h) < 1e-4);

        let i_min_exact = (w * h.powi(3) / 12.0).min(h * w.powi(3) / 12.0);
        let i_max_exact = (w * h.powi(3) / 12.0).max(h * w.powi(3) / 12.0);
        let i_min = beam.i_yy.min(beam.i_zz);
        let i_max = beam.i_yy.max(beam.i_zz);
        assert!((i_min - i_min_exact).abs() / i_min_exact < 1e-3);
        assert!((i_max - i_max_exact).abs() / i_max_exact < 1e-3);
        assert!(matches!(beam.profile, BeamProfile::Rect { .. }));
    }

    #[test]
    fn fluid_enclosure_and_internal_cavity() {
        let mut part = CadPart::new("cube", "Cube");
        part.add_feature(
            "CubeBox",
            CadFeatureKind::PrimitiveBox {
                center: [0.0; 3],
                size: [DimValue::Value(0.1), DimValue::Value(0.1), DimValue::Value(0.1)],
                op: FeatureOp::NewBody,
            },
        );
        let solid = evaluate_part(&part, &BTreeMap::new()).unwrap();
        let enc = extract_fluid_volume(
            &solid,
            FluidVolumeMode::Enclosure {
                pad_neg: [0.2, 0.1, 0.1],
                pad_pos: [0.4, 0.1, 0.1],
            },
        )
        .expect("enclosure failed");
        assert!(enc.faces.iter().any(|f| f.id.tag == "inlet"));
        assert!(enc.faces.iter().any(|f| f.id.tag == "outlet"));
        assert!(enc.faces.iter().any(|f| f.id.tag == "body_wall"));
        let mp = compute_mass_props(&enc, 1.0);
        let expected_v = (0.1 + 0.2 + 0.4) * (0.1 + 0.2) * (0.1 + 0.2) - 0.001;
        assert!((mp.volume - expected_v).abs() < 1e-9);

        // Shelled box with open top -> internal cavity extraction.
        let mut shell_part = CadPart::new("cup", "OpenShell");
        shell_part.add_feature(
            "Outer",
            CadFeatureKind::PrimitiveBox {
                center: [0.0; 3],
                size: [DimValue::Value(0.1), DimValue::Value(0.1), DimValue::Value(0.1)],
                op: FeatureOp::NewBody,
            },
        );
        shell_part.add_feature(
            "ShellWall",
            CadFeatureKind::Shell {
                thickness: DimValue::Value(0.01),
                open_faces: vec![CadEntityId::face(1, "box_z1")],
            },
        );
        let shelled = evaluate_part(&shell_part, &BTreeMap::new()).unwrap();
        let cav = extract_fluid_volume(
            &shelled,
            FluidVolumeMode::InternalCavity { cap_faces: Vec::new() },
        )
        .expect("cavity failed");
        assert!(cav.faces.iter().any(|f| f.id.tag == "cavity_cap_0"));
        let cav_mp = compute_mass_props(&cav, 1.0);
        assert!(cav_mp.volume > 1e-4 && cav_mp.volume < 0.001);
    }

    #[test]
    fn heal_welds_stl_soup_into_watertight_solid() {
        // Build an unwelded box (24 separate vertices per face) and verify heal_mesh makes it watertight.
        let mut part = CadPart::new("b", "Box");
        part.add_feature(
            "B",
            CadFeatureKind::PrimitiveBox {
                center: [0.0; 3],
                size: [DimValue::Value(0.2), DimValue::Value(0.2), DimValue::Value(0.2)],
                op: FeatureOp::NewBody,
            },
        );
        let solid = evaluate_part(&part, &BTreeMap::new()).unwrap();
        // Explode into triangle soup with flipped first triangle.
        let mut soup_v = Vec::new();
        let mut soup_t = Vec::new();
        let mut soup_tags = Vec::new();
        for (i, &[a, b, c]) in solid.tris.iter().enumerate() {
            let base = soup_v.len() as u32;
            soup_v.push(solid.verts[a as usize]);
            soup_v.push(solid.verts[b as usize]);
            soup_v.push(solid.verts[c as usize]);
            if i == 0 {
                soup_t.push([base, base + 2, base + 1]);
            } else {
                soup_t.push([base, base + 1, base + 2]);
            }
            soup_tags.push(CadEntityId::face(1, "soup"));
        }
        let soup = build_evaluated_solid(soup_v, soup_t, soup_tags, 0);
        let (healed, rep) = heal_mesh(&soup, 1e-6);
        assert!(rep.is_watertight);
        assert_eq!(healed.verts.len(), 8);
        assert_eq!(rep.open_boundary_edges, 0);
        let mp = compute_mass_props(&healed, 1.0);
        assert!((mp.volume - 0.008).abs() < 1e-9);
    }
}

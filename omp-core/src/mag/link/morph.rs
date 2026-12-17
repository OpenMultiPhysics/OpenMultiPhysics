//! ALE harmonic mesh morphing and kinematic extraction for coupled structural FE deformation
//! (`mag_motion_link` / `mag_reluctance` wired to `fe_part`).
//!
//! Structural nodal displacements are interpolated onto the coupled magnetic region(s) (with
//! rotational lever terms for beam/shell `XyzRot` nodes), propagated smoothly across surrounding
//! air-gap elements by a Stein–Tezduyar inverse-size-weighted harmonic Laplacian (Laplace mesh
//! smoothing), and safeguarded against element inversion by invariant bisection on element
//! Jacobian determinants ($\det J \ge 0.05\,\det J_0$).

use super::{FeMotionMeta, MagRegionKind};
use crate::fe::Mesh;
use crate::scene::NodeSet;
use std::collections::{HashMap, HashSet};

const MIN_DET_RATIO: f64 = 0.05;
const PCG_TOL: f64 = 1e-10;

#[inline]
pub(super) fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub(super) fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
pub(super) fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n <= 1e-15 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

#[inline]
fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Builds a smooth displacement-interpolation map from structural `NodeSet` vertices onto every
/// magnetic mesh node belonging to `region_ids`.
///
/// Exact/coincident columns receive uniform column weights (`1/count`). Offset or coarser
/// structural meshes (e.g. a beam centerline or coarse surface mesh) fall back to inverse-distance
/// weights across up to 4 nearest distinct structural positions, augmented by rotational cross-section
/// levers inside `eval_fe_target_displacements` when `set.rot == true`.
pub(super) fn build_deform_node_map(
    mesh: &Mesh,
    region_ids: &[u32],
    set: &NodeSet,
    is_3d: bool,
) -> Vec<(usize, Vec<(usize, f64)>)> {
    if set.nodes.is_empty() || set.pos.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &mesh.nodes {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let l_char = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
        .sqrt()
        .max(1e-6);

    let reg_set: HashSet<u32> = region_ids.iter().copied().collect();
    let mut mag_nodes = HashSet::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if reg_set.is_empty() || reg_set.contains(&mesh.elem_region_of(ei)) {
            for &nd in e {
                mag_nodes.insert(nd as usize);
            }
        }
    }
    let mut sorted_mag: Vec<usize> = mag_nodes.into_iter().collect();
    sorted_mag.sort_unstable();

    // Cluster extruded axial structural columns in 2D planar / axi mode so all z/theta layers
    // matching one (x, y) location share equal weight.
    let mut map = Vec::with_capacity(sorted_mag.len());
    let dist2 = |mp: [f64; 3], sp: [f64; 3]| -> f64 {
        if is_3d {
            (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2)
        } else {
            (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2)
        }
    };

    for m_idx in sorted_mag {
        let mp = mesh.nodes[m_idx];
        let mut d2s: Vec<(usize, f64)> = set.pos.iter().enumerate().map(|(j, &sp)| (j, dist2(mp, sp))).collect();
        d2s.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let d_min = d2s[0].1.sqrt();
        if d_min <= 1e-4 * l_char {
            let tol2 = (1.05 * d_min + 1e-9 * l_char).powi(2);
            let cols: Vec<usize> = d2s.iter().take_while(|(_, d2)| *d2 <= tol2).map(|(j, _)| *j).collect();
            let w = 1.0 / (cols.len().max(1) as f64);
            map.push((m_idx, cols.into_iter().map(|j| (j, w)).collect()));
        } else {
            // Up to 4 nearest structural samples (and their coincident columns) with IDW weights
            let mut chosen: Vec<(usize, f64)> = Vec::new();
            let mut last_ref: Option<[f64; 3]> = None;
            let eps2 = (1e-6 * l_char).powi(2);
            let mut n_groups = 0usize;
            for (j, d2) in &d2s {
                let sp = set.pos[*j];
                let same_col = last_ref.is_some_and(|r| dist2(r, sp) <= 1e-10 * l_char * l_char);
                if !same_col {
                    if n_groups >= 4 {
                        break;
                    }
                    n_groups += 1;
                    last_ref = Some(sp);
                }
                chosen.push((*j, 1.0 / (*d2 + eps2)));
            }
            let sum_w: f64 = chosen.iter().map(|(_, w)| *w).sum();
            if sum_w > 0.0 {
                for (_, w) in &mut chosen {
                    *w /= sum_w;
                }
                map.push((m_idx, chosen));
            }
        }
    }
    map
}

/// Evaluates current kinematics (`disp`, `vel`, per-node displacements/quaternions) of a coupled
/// structural FE `NodeSet` from Chrono.
pub(super) fn read_fe_set_kinematics(
    sim: &mut crate::chrono::Sim,
    set: &NodeSet,
    q0: &[[f64; 4]],
    origin: [f64; 3],
    axis: [f64; 3],
    rotational: bool,
    prev_disp: f64,
) -> (f64, f64, Vec<[f64; 3]>, Vec<[f64; 4]>, Vec<[f64; 3]>) {
    let n = set.nodes.len();
    if n == 0 || set.pos.len() != n {
        return (0.0, 0.0, Vec::new(), Vec::new(), Vec::new());
    }
    let mut pos = vec![[0.0; 3]; n];
    let mut vel = vec![[0.0; 3]; n];
    let mut quats = vec![[1.0, 0.0, 0.0, 0.0]; n];
    let mut angvel = vec![[0.0; 3]; n];

    if let Some(mp_id) = set.mp {
        let raw = sim.mp_nodes(mp_id);
        for (k, &nid) in set.nodes.iter().enumerate() {
            let i = nid as usize;
            if 4 * i + 3 < raw.len() {
                pos[k] = [raw[4 * i], raw[4 * i + 1], raw[4 * i + 2]];
            } else {
                pos[k] = set.pos[k];
            }
        }
    } else {
        let st = sim.nodes_state(&set.nodes);
        for (k, row) in st.iter().enumerate() {
            pos[k] = [row[0], row[1], row[2]];
            vel[k] = [row[3], row[4], row[5]];
            if set.rot {
                quats[k] = [row[6], row[7], row[8], row[9]];
                angvel[k] = [row[10], row[11], row[12]];
            } else if k < q0.len() {
                quats[k] = q0[k];
            }
        }
    }

    let mut disp_nodes = Vec::with_capacity(n);
    let mut mean_u = [0.0; 3];
    let mut mean_v = [0.0; 3];
    for k in 0..n {
        let u = sub3(pos[k], set.pos[k]);
        disp_nodes.push(u);
        for d in 0..3 {
            mean_u[d] += u[d];
            mean_v[d] += vel[k][d];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for d in 0..3 {
        mean_u[d] *= inv_n;
        mean_v[d] *= inv_n;
    }

    let (disp, vel_scalar) = if rotational {
        let mut num = 0.0;
        let mut den = 0.0;
        let mut w_num = 0.0;
        let mut w_den = 0.0;
        for k in 0..n {
            let r0 = sub3(set.pos[k], origin);
            let r1 = sub3(pos[k], origin);
            let a0 = dot3(r0, axis);
            let a1 = dot3(r1, axis);
            let p0 = [r0[0] - a0 * axis[0], r0[1] - a0 * axis[1], r0[2] - a0 * axis[2]];
            let p1 = [r1[0] - a1 * axis[0], r1[1] - a1 * axis[1], r1[2] - a1 * axis[2]];
            let n0 = dot3(p0, p0);
            let n1 = dot3(p1, p1);
            if n0 > 1e-24 && n1 > 1e-24 {
                num += dot3(cross3(p0, p1), axis);
                den += dot3(p0, p1);
                w_num += dot3(cross3(p1, vel[k]), axis);
                w_den += n1;
            }
        }
        let ang = if den.abs() + num.abs() > 1e-24 {
            crate::mag::wrench::unwrap_angle(num.atan2(den), prev_disp)
        } else {
            prev_disp
        };
        let omega = if w_den > 1e-24 {
            w_num / w_den
        } else if set.rot {
            let mut sum = 0.0;
            for w in &angvel {
                sum += dot3(*w, axis);
            }
            sum * inv_n
        } else {
            0.0
        };
        (ang, omega)
    } else {
        (dot3(mean_u, axis), dot3(mean_v, axis))
    };

    (disp, vel_scalar, disp_nodes, quats, vel)
}

/// Evaluates magnetic-node displacements from `FeMotionMeta::deform_node_map` and live FE nodal state.
pub(super) fn motion_node_displacements(
    mot: &FeMotionMeta,
    mag_nodes: &[[f64; 3]],
) -> Vec<(usize, [f64; 3])> {
    let Some(set) = &mot.target_fe else {
        return Vec::new();
    };
    if mot.fe_last_disp.len() != set.pos.len() || mot.deform_node_map.is_empty() {
        return Vec::new();
    }
    let use_rot = set.rot && mot.fe_last_q.len() == set.pos.len() && mot.fe_q0.len() == set.pos.len();
    let drs: Vec<[[f64; 3]; 3]> = if use_rot {
        mot.fe_last_q
            .iter()
            .zip(&mot.fe_q0)
            .map(|(&qc, &q0)| quat_to_mat3(quat_mul(qc, quat_conj(q0))))
            .collect()
    } else {
        Vec::new()
    };

    let mut out = Vec::with_capacity(mot.deform_node_map.len());
    for (m_idx, targets) in &mot.deform_node_map {
        let xm = mag_nodes[*m_idx];
        let mut u_m = [0.0; 3];
        for &(j, w) in targets {
            let uj = mot.fe_last_disp[j];
            if use_rot {
                let lever = sub3(xm, set.pos[j]);
                let rotated = mat3_mul_vec(drs[j], lever);
                let d_rot = sub3(rotated, lever);
                for d in 0..3 {
                    u_m[d] += w * (uj[d] + d_rot[d]);
                }
            } else {
                for d in 0..3 {
                    u_m[d] += w * uj[d];
                }
            }
        }
        out.push((*m_idx, u_m));
    }
    out
}

/// ALE weighted-harmonic mesh morpher for one 2D, axisymmetric, or 3D magnetic mesh.
#[derive(Clone, Debug, Default)]
pub(super) struct MeshMorphCache {
    is_3d: bool,
    n_nodes: usize,
    base_nodes: Vec<[f64; 3]>,
    elem_corners: Vec<[usize; 4]>,
    base_det: Vec<f64>,
    midedge_parents: Vec<(usize, usize, usize, [f64; 3])>,
    lap_row_ptr: Vec<usize>,
    lap_col: Vec<u32>,
    lap_vals: Vec<f64>,
    lap_diag: Vec<usize>,
    always_fixed: Vec<bool>,
    is_corner: Vec<bool>,
    last_u: Vec<[f64; 3]>,
    pub(super) morphed: bool,
}

impl MeshMorphCache {
    pub(super) fn build_2d(
        nodes_2d: &[[f64; 2]],
        mesh: &Mesh,
        elems: &[Vec<usize>],
        is_tri6: bool,
        region_kinds: &[MagRegionKind],
        fe_moving_regs: &HashSet<u32>,
        extra_pinned: &[usize],
    ) -> Self {
        let base_nodes: Vec<[f64; 3]> = nodes_2d.iter().map(|p| [p[0], p[1], 0.0]).collect();
        let elems_u32: Vec<[usize; 4]> = elems.iter().map(|e| [e[0], e[1], e[2], 0]).collect();
        let mut midedge_parents = Vec::new();
        let mut is_corner = vec![false; nodes_2d.len()];
        let mut mid_seen = HashSet::new();
        for e in elems {
            for k in 0..3 {
                is_corner[e[k]] = true;
            }
            if is_tri6 && e.len() >= 6 {
                for (mi, a, b) in [(3, 0, 1), (4, 1, 2), (5, 2, 0)] {
                    let mid = e[mi];
                    if mid_seen.insert(mid) {
                        let ca = e[a];
                        let cb = e[b];
                        let mid0 = base_nodes[mid];
                        let chord = [
                            0.5 * (base_nodes[ca][0] + base_nodes[cb][0]),
                            0.5 * (base_nodes[ca][1] + base_nodes[cb][1]),
                            0.0,
                        ];
                        midedge_parents.push((mid, ca, cb, sub3(mid0, chord)));
                    }
                }
            }
        }
        Self::build_common(
            false,
            base_nodes,
            elems_u32,
            mesh,
            is_corner,
            midedge_parents,
            region_kinds,
            fe_moving_regs,
            extra_pinned,
        )
    }

    pub(super) fn build_3d(
        mesh: &Mesh,
        region_kinds: &[MagRegionKind],
        fe_moving_regs: &HashSet<u32>,
        extra_pinned: &[usize],
    ) -> Self {
        let n = mesh.nodes.len();
        let elems_u32: Vec<[usize; 4]> = mesh
            .elems
            .iter()
            .map(|e| [e[0] as usize, e[1] as usize, e[2] as usize, e[3] as usize])
            .collect();
        let mut midedge_parents = Vec::new();
        let mut is_corner = vec![false; n];
        let mut mid_seen = HashSet::new();
        for e in &mesh.elems {
            for k in 0..4 {
                is_corner[e[k] as usize] = true;
            }
            if e.len() >= 10 {
                for (mi, a, b) in [(4, 0, 1), (5, 1, 2), (6, 2, 0), (7, 0, 3), (8, 1, 3), (9, 2, 3)] {
                    let mid = e[mi] as usize;
                    if mid_seen.insert(mid) {
                        let ca = e[a] as usize;
                        let cb = e[b] as usize;
                        let mid0 = mesh.nodes[mid];
                        let chord = [
                            0.5 * (mesh.nodes[ca][0] + mesh.nodes[cb][0]),
                            0.5 * (mesh.nodes[ca][1] + mesh.nodes[cb][1]),
                            0.5 * (mesh.nodes[ca][2] + mesh.nodes[cb][2]),
                        ];
                        midedge_parents.push((mid, ca, cb, sub3(mid0, chord)));
                    }
                }
            }
        }
        Self::build_common(
            true,
            mesh.nodes.clone(),
            elems_u32,
            mesh,
            is_corner,
            midedge_parents,
            region_kinds,
            fe_moving_regs,
            extra_pinned,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_common(
        is_3d: bool,
        base_nodes: Vec<[f64; 3]>,
        elem_corners: Vec<[usize; 4]>,
        mesh: &Mesh,
        is_corner: Vec<bool>,
        midedge_parents: Vec<(usize, usize, usize, [f64; 3])>,
        region_kinds: &[MagRegionKind],
        fe_moving_regs: &HashSet<u32>,
        extra_pinned: &[usize],
    ) -> Self {
        let nn = base_nodes.len();
        let ne = elem_corners.len();
        let n_v = if is_3d { 4 } else { 3 };

        let mut always_fixed = vec![false; nn];
        let mut touches_moving = vec![false; nn];
        let mut touches_stationary_solid = vec![false; nn];
        for (ei, e) in elem_corners.iter().enumerate() {
            let rid = mesh.elem_region_of(ei);
            let is_mov = fe_moving_regs.contains(&rid);
            let kind = region_kinds.get(rid as usize).copied().unwrap_or(MagRegionKind::Air);
            for k in 0..n_v {
                let ni = e[k];
                if is_mov {
                    touches_moving[ni] = true;
                } else if kind != MagRegionKind::Air {
                    touches_stationary_solid[ni] = true;
                }
            }
        }
        for i in 0..nn {
            if !is_corner[i] || touches_stationary_solid[i] {
                always_fixed[i] = true;
            }
        }
        for &pi in extra_pinned {
            if pi < nn && !touches_moving[pi] {
                always_fixed[pi] = true;
            }
        }

        // Compute reference Jacobian determinants and Stein-Tezduyar element weights
        let mut base_det = Vec::with_capacity(ne);
        let mut grads_2d: Vec<[[f64; 2]; 3]> = if !is_3d { Vec::with_capacity(ne) } else { Vec::new() };
        let mut grads_3d: Vec<[[f64; 3]; 4]> = if is_3d { Vec::with_capacity(ne) } else { Vec::new() };
        let mut vols = Vec::with_capacity(ne);

        for e in &elem_corners {
            if !is_3d {
                let (p0, p1, p2) = (base_nodes[e[0]], base_nodes[e[1]], base_nodes[e[2]]);
                let d = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
                base_det.push(d);
                let area = d.abs() * 0.5;
                vols.push(area);
                let inv = if d.abs() > 1e-30 { 1.0 / d } else { 0.0 };
                let g = [
                    [(p1[1] - p2[1]) * inv, (p2[0] - p1[0]) * inv],
                    [(p2[1] - p0[1]) * inv, (p0[0] - p2[0]) * inv],
                    [(p0[1] - p1[1]) * inv, (p1[0] - p0[0]) * inv],
                ];
                grads_2d.push(g);
            } else {
                let (p0, p1, p2, p3) =
                    (base_nodes[e[0]], base_nodes[e[1]], base_nodes[e[2]], base_nodes[e[3]]);
                let a = [sub3(p1, p0), sub3(p2, p0), sub3(p3, p0)];
                let d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                    - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                    + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
                base_det.push(d);
                vols.push(d.abs() / 6.0);
                let inv_det = if d.abs() > 1e-30 { 1.0 / d } else { 0.0 };
                let inv = [
                    [
                        (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_det,
                        (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_det,
                        (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det,
                    ],
                    [
                        (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_det,
                        (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det,
                        (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_det,
                    ],
                    [
                        (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_det,
                        (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_det,
                        (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det,
                    ],
                ];
                let mut g = [[0.0; 3]; 4];
                for k in 0..3 {
                    g[k + 1] = [inv[0][k], inv[1][k], inv[2][k]];
                }
                g[0] = [-(g[1][0] + g[2][0] + g[3][0]), -(g[1][1] + g[2][1] + g[3][1]), -(g[1][2] + g[2][2] + g[3][2])];
                grads_3d.push(g);
            }
        }

        let mut sorted_v: Vec<f64> = vols.iter().copied().filter(|&v| v > 0.0).collect();
        sorted_v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_v = if sorted_v.is_empty() { 1.0 } else { sorted_v[sorted_v.len() / 2] };

        // Build corner CSR pattern
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nn];
        for e in &elem_corners {
            for a in 0..n_v {
                for b in 0..n_v {
                    nb[e[a]].push(e[b] as u32);
                }
            }
        }
        let mut lap_row_ptr = Vec::with_capacity(nn + 1);
        let mut lap_col = Vec::new();
        lap_row_ptr.push(0);
        for (i, l) in nb.iter_mut().enumerate() {
            l.push(i as u32);
            l.sort_unstable();
            l.dedup();
            lap_col.extend_from_slice(l);
            lap_row_ptr.push(lap_col.len());
        }
        let mut lap_vals = vec![0.0; lap_col.len()];
        let find = |r: usize, c: u32| -> usize {
            lap_row_ptr[r] + lap_col[lap_row_ptr[r]..lap_row_ptr[r + 1]].binary_search(&c).unwrap()
        };
        let lap_diag: Vec<usize> = (0..nn).map(|i| find(i, i as u32)).collect();

        for (ei, e) in elem_corners.iter().enumerate() {
            let v = vols[ei];
            if v <= 0.0 {
                continue;
            }
            if !is_3d {
                let weight = (med_v / v).clamp(1.0, 50.0) * v;
                let g = &grads_2d[ei];
                for a in 0..3 {
                    for b in 0..3 {
                        let val = weight * (g[a][0] * g[b][0] + g[a][1] * g[b][1]);
                        lap_vals[find(e[a], e[b] as u32)] += val;
                    }
                }
            } else {
                let h_e = v.cbrt();
                let weight = (med_v.cbrt() / h_e).clamp(1.0, 50.0) * (v / h_e.max(1e-18));
                let g = &grads_3d[ei];
                for a in 0..4 {
                    for b in 0..4 {
                        let val = weight * dot3(g[a], g[b]);
                        lap_vals[find(e[a], e[b] as u32)] += val;
                    }
                }
            }
        }
        // Keep isolated non-corner diagonal positive
        for &d in &lap_diag {
            if lap_vals[d] <= 0.0 {
                lap_vals[d] = 1.0;
            }
        }

        Self {
            is_3d,
            n_nodes: nn,
            base_nodes,
            elem_corners,
            base_det,
            midedge_parents,
            lap_row_ptr,
            lap_col,
            lap_vals,
            lap_diag,
            always_fixed,
            is_corner,
            last_u: vec![[0.0; 3]; nn],
            morphed: false,
        }
    }

    pub(super) fn base_nodes(&self) -> &[[f64; 3]] {
        &self.base_nodes
    }

    /// Computes morphed coordinates from prescribed `(mag_node_idx, disp)` pairs.
    /// Returns `Ok(Some((morphed_nodes, clamped)))` when nodes moved beyond `1e-13 * l_char`,
    /// or `Ok(None)` when already at current geometry.
    pub(super) fn compute_morphed_nodes(
        &mut self,
        prescribed: &[(usize, [f64; 3])],
    ) -> Result<Option<(Vec<[f64; 3]>, bool)>, String> {
        if self.n_nodes == 0 || prescribed.is_empty() {
            return Ok(None);
        }
        let mut fixed = self.always_fixed.clone();
        let mut u = self.last_u.clone();
        for i in 0..self.n_nodes {
            if fixed[i] {
                u[i] = [0.0; 3];
            }
        }
        let mut max_presc = 0.0_f64;
        for &(idx, val) in prescribed {
            if idx < self.n_nodes && self.is_corner[idx] && !self.always_fixed[idx] {
                fixed[idx] = true;
                u[idx] = val;
                max_presc = max_presc.max(val[0].abs()).max(val[1].abs()).max(val[2].abs());
            }
        }
        if max_presc <= 1e-14 && !self.morphed {
            return Ok(None);
        }
        if max_presc <= 1e-14 && self.morphed {
            self.last_u.fill([0.0; 3]);
            self.morphed = false;
            return Ok(Some((self.base_nodes.clone(), false)));
        }

        let ndim = if self.is_3d { 3 } else { 2 };
        let nn = self.n_nodes;
        let mut comp = vec![0.0; nn];
        for d in 0..ndim {
            for i in 0..nn {
                comp[i] = u[i][d];
            }
            self.solve_laplace_dir(&fixed, &mut comp)?;
            for i in 0..nn {
                u[i][d] = comp[i];
            }
        }
        if !self.is_3d {
            for ui in &mut u {
                ui[2] = 0.0;
            }
        }

        // Propagate corner motion smoothly to quadratic mid-edge nodes
        for &(mid, ca, cb, curv0) in &self.midedge_parents {
            for d in 0..ndim {
                u[mid][d] = 0.5 * (u[ca][d] + u[cb][d]);
            }
            let _ = curv0;
        }

        // Compare against previous morphed displacement to skip redundant rebuilds
        let mut max_diff = 0.0_f64;
        for i in 0..nn {
            for d in 0..ndim {
                max_diff = max_diff.max((u[i][d] - self.last_u[i][d]).abs());
            }
        }
        if max_diff <= 1e-13 && self.morphed {
            return Ok(None);
        }

        // Invariant anti-inversion bisection on alpha in [0, 1] keeping det >= MIN_DET_RATIO * det0
        let cand_pos = |alpha: f64| -> Vec<[f64; 3]> {
            let mut out = Vec::with_capacity(nn);
            for i in 0..nn {
                out.push([
                    self.base_nodes[i][0] + alpha * u[i][0],
                    self.base_nodes[i][1] + alpha * u[i][1],
                    self.base_nodes[i][2] + alpha * u[i][2],
                ]);
            }
            // Re-enforce curved offset for quadratic mid-edge nodes when corners scale
            for &(mid, ca, cb, curv0) in &self.midedge_parents {
                for d in 0..ndim {
                    out[mid][d] = 0.5 * (out[ca][d] + out[cb][d]) + curv0[d];
                }
            }
            out
        };
        let valid_alpha = |pts: &[[f64; 3]]| -> bool {
            for (ei, e) in self.elem_corners.iter().enumerate() {
                let d0 = self.base_det[ei];
                let d = if !self.is_3d {
                    let (p0, p1, p2) = (pts[e[0]], pts[e[1]], pts[e[2]]);
                    (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
                } else {
                    let (p0, p1, p2, p3) = (pts[e[0]], pts[e[1]], pts[e[2]], pts[e[3]]);
                    let a = [sub3(p1, p0), sub3(p2, p0), sub3(p3, p0)];
                    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
                };
                if d0 > 0.0 && d < MIN_DET_RATIO * d0 {
                    return false;
                }
                if d0 < 0.0 && d > MIN_DET_RATIO * d0 {
                    return false;
                }
            }
            true
        };

        let mut pts = cand_pos(1.0);
        let mut clamped = false;
        if !valid_alpha(&pts) {
            clamped = true;
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if valid_alpha(&cand_pos(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            pts = cand_pos(lo);
            for ui in &mut u {
                ui[0] *= lo;
                ui[1] *= lo;
                ui[2] *= lo;
            }
        }
        self.last_u = u;
        self.morphed = true;
        Ok(Some((pts, clamped)))
    }

    fn solve_laplace_dir(&self, fixed: &[bool], x: &mut [f64]) -> Result<(), String> {
        let n = self.n_nodes;
        let mul = |v: &[f64], out: &mut [f64]| {
            for i in 0..n {
                let mut s = 0.0;
                for p in self.lap_row_ptr[i]..self.lap_row_ptr[i + 1] {
                    s += self.lap_vals[p] * v[self.lap_col[p] as usize];
                }
                out[i] = s;
            }
        };
        let mut r = vec![0.0; n];
        mul(x, &mut r);
        for i in 0..n {
            r[i] = if fixed[i] { 0.0 } else { -r[i] };
        }
        let r0 = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r0 <= 1e-30 {
            return Ok(());
        }
        let minv: Vec<f64> = (0..n)
            .map(|i| if fixed[i] || self.lap_vals[self.lap_diag[i]] <= 0.0 { 0.0 } else { 1.0 / self.lap_vals[self.lap_diag[i]] })
            .collect();
        let mut z: Vec<f64> = r.iter().zip(&minv).map(|(a, m)| a * m).collect();
        let mut p = z.clone();
        let mut ap = vec![0.0; n];
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let max_it = 10 * n + 200;
        for _ in 0..max_it {
            mul(&p, &mut ap);
            for i in 0..n {
                if fixed[i] {
                    ap[i] = 0.0;
                }
            }
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if rn <= PCG_TOL * r0 {
                return Ok(());
            }
            for i in 0..n {
                z[i] = r[i] * minv[i];
            }
            let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            if rz.abs() <= 1e-300 {
                break;
            }
            let beta = rz2 / rz;
            rz = rz2;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        Ok(())
    }
}

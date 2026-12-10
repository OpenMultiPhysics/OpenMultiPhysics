//! Runtime assembly, Chrono/Thermal two-way coupling, visualization export, and validation for SPH domains.

use std::collections::{HashMap, HashSet};

use crate::assemble::{Ctx, P, Probe, euler_quat, qrot};
use crate::cfd::geom as cgeom;
use crate::cfd::viz::{
    CfdViz, DomainViz, ExtraMeta, ExtraPlane, FieldFrame, LiquidAppearance, ObjKind, ObjViz,
    PartFrame, PartSetViz, ProbeViz, QField, VolFrame, plane_axes, weld,
};
use crate::chrono::{FrameRef, Sim};
use crate::geom::eval::{EvaluatedPrimitive, case_env, eval_asset_cached};
use crate::model::{Component, FnSpec, Project};
use crate::sph::defs::{
    BODY_DETAIL_LEVELS, DETAIL_LEVELS, OUTPUT_DETAILS, REGION_DETAIL_LEVELS, fluid_props, is_sph,
    packing_code, resolve_body_dx, resolve_dx, resolve_output_grid, resolve_region_dx,
};
use crate::sph::grid::SpatialGrid;
use crate::sph::kernel::{Kernel, KernelKind};
use crate::sph::solver::{
    BodyHeatMode, EmitterShape, RheologyMode, SolverMode, SphBody, SphEmitter, SphParams,
    SphSolver, WallMode, ortho_basis,
};
use crate::thermal_net::Runtime as ThermalRt;
use crate::validate::Issue;

#[inline]
fn hash_unit(seed: u64, ia: isize, ib: isize, ic: isize, salt: u64) -> f64 {
    let mut x = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (ia as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (ib as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (ic as u64).wrapping_mul(0x2545_f491_4f6c_dd1d)
        ^ salt;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 11) as f64) / ((1u64 << 52) as f64) - 1.0
}

#[inline]
fn packing_shift(packing: u8, seed: u64, ia: isize, ib: isize, ic: isize, dx: f64, dim3: bool) -> [f64; 3] {
    match packing {
        // Staggered half-cell alternating shifts preserving exact cell volume dx^d.
        1 => {
            let sa = if ((ib + ic) & 1) == 0 { -0.25 } else { 0.25 } * dx;
            let sb = if dim3 {
                (if (ic & 1) == 0 { -0.25 } else { 0.25 }) * dx
            } else {
                0.0
            };
            [sa, sb, 0.0]
        }
        // Deterministic anti-aliasing jitter within ±0.15 * dx.
        2 => [
            0.15 * dx * hash_unit(seed, ia, ib, ic, 0x1010_2020),
            0.15 * dx * hash_unit(seed, ia, ib, ic, 0x3030_4040),
            if dim3 { 0.15 * dx * hash_unit(seed, ia, ib, ic, 0x5050_6060) } else { 0.0 },
        ],
        _ => [0.0, 0.0, 0.0],
    }
}

/// Akinci et al. (2012, ACM TOG 31(4)) boundary volume normalization:
/// `ψ_b = ρ₀ / Σ_{b'} W(||x_b - x_{b'}||, h)`, clamped to `[0.1 · mass_b, 2.5 · mass_b]`.
/// Enables sub-Δx or single-layer CAD/gear boundary sampling without fluid density bias.
fn normalize_akinci_boundary(
    samples: &mut [([f64; 3], f64)],
    kern: &Kernel,
    dim3: bool,
    rho0: f64,
    mass_b: f64,
) {
    if samples.is_empty() {
        return;
    }
    let pts: Vec<[f64; 3]> = samples.iter().map(|&(p, _)| p).collect();
    let mut grid = SpatialGrid::new();
    grid.build(&pts, kern.r_sup, dim3);
    let psi_lo = 0.1 * mass_b;
    let psi_hi = 2.5 * mass_b;
    for (i, &q) in pts.iter().enumerate() {
        let mut w_sum = 0.0;
        grid.for_each_neighbor(&pts, q, kern.r_sup2, |_, _, r2| {
            w_sum += kern.w(r2.sqrt());
        });
        samples[i].1 = (rho0 / w_sum.max(1e-12)).clamp(psi_lo, psi_hi);
    }
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn project_pose_to_2d(pos: [f64; 3], quat: [f64; 4], axes: [usize; 3]) -> ([f64; 3], [f64; 4]) {
    let p2 = [pos[axes[0]], pos[axes[1]], 0.0];
    // Extract yaw angle around plane normal axis axes[2]
    let mut e_a = [0.0; 3];
    e_a[axes[0]] = 1.0;
    let r = qrot(quat, e_a);
    let ang = r[axes[1]].atan2(r[axes[0]]);
    let half = 0.5 * ang;
    let q2 = [half.cos(), 0.0, 0.0, half.sin()];
    (p2, q2)
}

fn world_from_solver(p: [f64; 3], dim3: bool, axes: [usize; 3], plane_world: f64) -> [f64; 3] {
    if dim3 {
        p
    } else {
        let mut w = [0.0; 3];
        w[axes[0]] = p[0];
        w[axes[1]] = p[1];
        w[axes[2]] = plane_world;
        w
    }
}

fn solver_from_world(w: [f64; 3], dim3: bool, axes: [usize; 3]) -> [f64; 3] {
    if dim3 {
        w
    } else {
        [w[axes[0]], w[axes[1]], 0.0]
    }
}

fn force_world_from_solver(f: [f64; 3], dim3: bool, axes: [usize; 3], depth_n: f64) -> [f64; 3] {
    if dim3 {
        f
    } else {
        let mut w = [0.0; 3];
        w[axes[0]] = f[0] * depth_n;
        w[axes[1]] = f[1] * depth_n;
        w
    }
}

fn torque_world_from_solver(t: [f64; 3], dim3: bool, axes: [usize; 3], depth_n: f64) -> [f64; 3] {
    if dim3 {
        t
    } else {
        let mut w = [0.0; 3];
        w[axes[2]] = t[2] * depth_n;
        w
    }
}

/// Closest point distance squared from `p` to triangle `[a, b, c]` (Ericson, Real-Time Collision Detection).
fn point_tri_dist2(p: [f64; 3], tri: [cgeom::V3; 3]) -> f64 {
    let [a, b, c] = tri;
    let ab = cgeom::sub(b, a);
    let ac = cgeom::sub(c, a);
    let ap = cgeom::sub(p, a);
    let d1 = cgeom::dot(ab, ap);
    let d2 = cgeom::dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return cgeom::dot(ap, ap);
    }
    let bp = cgeom::sub(p, b);
    let d3 = cgeom::dot(ab, bp);
    let d4 = cgeom::dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return cgeom::dot(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = cgeom::add(a, cgeom::scale(ab, v));
        let d = cgeom::sub(p, q);
        return cgeom::dot(d, d);
    }
    let cp = cgeom::sub(p, c);
    let d5 = cgeom::dot(ab, cp);
    let d6 = cgeom::dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cgeom::dot(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = cgeom::add(a, cgeom::scale(ac, w));
        let d = cgeom::sub(p, q);
        return cgeom::dot(d, d);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = cgeom::add(b, cgeom::scale(cgeom::sub(c, b), w));
        let d = cgeom::sub(p, q);
        return cgeom::dot(d, d);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = cgeom::add(a, cgeom::add(cgeom::scale(ab, v), cgeom::scale(ac, w)));
    let d = cgeom::sub(p, q);
    cgeom::dot(d, d)
}

/// Signed point-in-closed-triangle-mesh test via +X ray parity (Möller–Trumbore).
fn point_in_mesh(p: [f64; 3], tris: &[cgeom::Tri], tri_aabbs: &[([f64; 3], [f64; 3])]) -> bool {
    let mut hits = 0usize;
    let eps = 1e-11;
    // Slight deterministic perturbation avoids grazing edges/vertices cleanly.
    let py = p[1] + 1.13e-7;
    let pz = p[2] + 1.71e-7;
    for (idx, &[v0, v1, v2]) in tris.iter().enumerate() {
        let (lo, hi) = tri_aabbs[idx];
        if hi[0] < p[0] || py < lo[1] || py > hi[1] || pz < lo[2] || pz > hi[2] {
            continue;
        }
        let e1 = cgeom::sub(v1, v0);
        let e2 = cgeom::sub(v2, v0);
        // Ray direction D = [1, 0, 0] -> h = D x e2 = [0, -e2[2], e2[1]]
        let h = [0.0, -e2[2], e2[1]];
        let a = cgeom::dot(e1, h);
        if a.abs() < eps {
            continue;
        }
        let f = 1.0 / a;
        let s = [p[0] - v0[0], py - v0[1], pz - v0[2]];
        let u = f * cgeom::dot(s, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cgeom::cross(s, e1);
        let v = f * q[0];
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * cgeom::dot(e2, q);
        if t > eps {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// 2D point-in-polygon winding/ray test.
fn point_in_poly_2d(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

enum VolumeShape {
    Mesh {
        tris: Vec<cgeom::Tri>,
        aabbs: Vec<([f64; 3], [f64; 3])>,
        lo: [f64; 3],
        hi: [f64; 3],
    },
    Poly2d {
        polys: Vec<Vec<[f64; 2]>>,
        lo: [f64; 3],
        hi: [f64; 3],
    },
}

fn tri_aabbs(tris: &[cgeom::Tri]) -> (Vec<([f64; 3], [f64; 3])>, [f64; 3], [f64; 3]) {
    let mut aabbs = Vec::with_capacity(tris.len());
    let mut glo = [f64::INFINITY; 3];
    let mut ghi = [f64::NEG_INFINITY; 3];
    for &[a, b, c] in tris {
        let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
        let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
        for k in 0..3 {
            glo[k] = glo[k].min(lo[k]);
            ghi[k] = ghi[k].max(hi[k]);
        }
        aabbs.push((lo, hi));
    }
    (aabbs, glo, ghi)
}

fn translate_rot_tris(tris: &[cgeom::Tri], offset: [f64; 3], rot_deg: [f64; 3]) -> Vec<cgeom::Tri> {
    let q = euler_quat(rot_deg);
    tris.iter()
        .map(|&[a, b, c]| {
            [
                cgeom::add(offset, qrot(q, a)),
                cgeom::add(offset, qrot(q, b)),
                cgeom::add(offset, qrot(q, c)),
            ]
        })
        .collect()
}

fn extract_asset_shape(
    project: &Project,
    case: usize,
    asset_id: u32,
    dim3: bool,
    axes: [usize; 3],
) -> Result<(VolumeShape, Vec<cgeom::Tri>), String> {
    let asset = project
        .geometry(asset_id)
        .ok_or_else(|| format!("Geometry asset {asset_id} not found"))?;
    let env = case_env(&project.cases, case);
    if let Ok(Some(prim)) = asset.single_primitive(&env) {
        match prim {
            EvaluatedPrimitive::Box { center, size, rot_deg } => {
                let tris = translate_rot_tris(&cgeom::box_mesh(size), center, rot_deg);
                let (aabbs, lo, hi) = tri_aabbs(&tris);
                return Ok((VolumeShape::Mesh { tris: tris.clone(), aabbs, lo, hi }, tris));
            }
            EvaluatedPrimitive::Sphere { center, radius } => {
                let tris = translate_rot_tris(&cgeom::sphere_mesh(radius, 24), center, [0.0; 3]);
                let (aabbs, lo, hi) = tri_aabbs(&tris);
                return Ok((VolumeShape::Mesh { tris: tris.clone(), aabbs, lo, hi }, tris));
            }
            EvaluatedPrimitive::Cylinder { a, b, radius } => {
                let d = cgeom::sub(b, a);
                let len = vec_norm(d).max(1e-9);
                let mid = cgeom::scale(cgeom::add(a, b), 0.5);
                let dir = cgeom::scale(d, 1.0 / len);
                let q = cgeom::q_from_z(dir);
                let tris: Vec<cgeom::Tri> = cgeom::cylinder_mesh(radius, len, 28)
                    .into_iter()
                    .map(|[v0, v1, v2]| [cgeom::add(mid, qrot(q, v0)), cgeom::add(mid, qrot(q, v1)), cgeom::add(mid, qrot(q, v2))])
                    .collect();
                let (aabbs, lo, hi) = tri_aabbs(&tris);
                return Ok((VolumeShape::Mesh { tris: tris.clone(), aabbs, lo, hi }, tris));
            }
            EvaluatedPrimitive::Rect { center, size, angle_deg } if !dim3 => {
                let rad = angle_deg.to_radians();
                let (ca, sa) = (rad.cos(), rad.sin());
                let (hx, hy) = (0.5 * size[0], 0.5 * size[1]);
                let corners = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]
                    .map(|[lx, ly]| [center[0] + ca * lx - sa * ly, center[1] + sa * lx + ca * ly]);
                let lo = [
                    corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
                    corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
                    0.0,
                ];
                let hi = [
                    corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
                    corners.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
                    0.0,
                ];
                let tris = cgeom::extrude(&corners, 0.05);
                return Ok((VolumeShape::Poly2d { polys: vec![corners.to_vec()], lo, hi }, tris));
            }
            EvaluatedPrimitive::Circle { center, radius } if !dim3 => {
                let mut poly = Vec::with_capacity(32);
                for k in 0..32 {
                    let th = 2.0 * std::f64::consts::PI * (k as f64) / 32.0;
                    poly.push([center[0] + radius * th.cos(), center[1] + radius * th.sin()]);
                }
                let lo = [center[0] - radius, center[1] - radius, 0.0];
                let hi = [center[0] + radius, center[1] + radius, 0.0];
                let tris = cgeom::extrude(&poly, 0.05);
                return Ok((VolumeShape::Poly2d { polys: vec![poly], lo, hi }, tris));
            }
            _ => {}
        }
    }

    let out = eval_asset_cached(asset, &env, Some(&project.geometries))?;
    if !out.preview.tris.is_empty() {
        let tris: Vec<cgeom::Tri> = out
            .preview
            .tris
            .iter()
            .filter_map(|&[a, b, c]| {
                Some([
                    *out.preview.verts.get(a as usize)?,
                    *out.preview.verts.get(b as usize)?,
                    *out.preview.verts.get(c as usize)?,
                ])
            })
            .collect();
        let (aabbs, lo, hi) = tri_aabbs(&tris);
        return Ok((VolumeShape::Mesh { tris: tris.clone(), aabbs, lo, hi }, tris));
    }
    if !dim3
        && let Some(g2) = out.geom2d.as_ref()
    {
        let rings = g2.region(g2.auto_tol());
        let mut polys = Vec::new();
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut tris = Vec::new();
        for ring in &rings {
            if ring.len() >= 3 {
                let p2: Vec<[f64; 2]> = ring.iter().map(|v| [v[0], v[1]]).collect();
                for &[x, y] in &p2 {
                    lo[0] = lo[0].min(x);
                    lo[1] = lo[1].min(y);
                    hi[0] = hi[0].max(x);
                    hi[1] = hi[1].max(y);
                }
                tris.extend(cgeom::extrude(&p2, 0.05));
                polys.push(p2);
            }
        }
        if !polys.is_empty() {
            lo[2] = 0.0;
            hi[2] = 0.0;
            return Ok((VolumeShape::Poly2d { polys, lo, hi }, tris));
        }
    }
    let _ = axes;
    Err(format!("Geometry asset '{}' contains no solid or surface mesh for SPH", asset.name))
}

fn shape_contains(shape: &VolumeShape, p_world: [f64; 3], axes: [usize; 3]) -> bool {
    match shape {
        VolumeShape::Mesh { tris, aabbs, lo, hi } => {
            if p_world[0] < lo[0]
                || p_world[0] > hi[0]
                || p_world[1] < lo[1]
                || p_world[1] > hi[1]
                || p_world[2] < lo[2]
                || p_world[2] > hi[2]
            {
                return false;
            }
            point_in_mesh(p_world, tris, aabbs)
        }
        VolumeShape::Poly2d { polys, lo, hi } => {
            let x = p_world[axes[0]];
            let y = p_world[axes[1]];
            if x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] {
                return false;
            }
            polys.iter().any(|poly| point_in_poly_2d(x, y, poly))
        }
    }
}

/// Sample an inward `layers`-thick dummy-particle shell inside a closed triangle mesh (or Akinci surface fallback).
fn sample_body_local_particles(
    tris: &[cgeom::Tri],
    dx: f64,
    layers: usize,
    dim3: bool,
    axes: [usize; 3],
    rho0: f64,
    mass: f64,
) -> Vec<([f64; 3], f64)> {
    if tris.is_empty() {
        return Vec::new();
    }
    let (aabbs, lo, hi) = tri_aabbs(tris);
    let shell_r = (layers.clamp(1, 4) as f64) * dx;
    let shell_r2 = shell_r * shell_r;
    let mut pts = Vec::new();

    if dim3 {
        let nx = ((hi[0] - lo[0]) / dx).ceil().max(1.0) as isize;
        let ny = ((hi[1] - lo[1]) / dx).ceil().max(1.0) as isize;
        let nz = ((hi[2] - lo[2]) / dx).ceil().max(1.0) as isize;
        if nx * ny * nz <= 4_000_000 {
            for ix in 0..nx {
                let x = lo[0] + (ix as f64 + 0.5) * dx;
                for iy in 0..ny {
                    let y = lo[1] + (iy as f64 + 0.5) * dx;
                    for iz in 0..nz {
                        let z = lo[2] + (iz as f64 + 0.5) * dx;
                        let p = [x, y, z];
                        if !point_in_mesh(p, tris, &aabbs) {
                            continue;
                        }
                        let mut d2_min = f64::INFINITY;
                        for (t_idx, &tri) in tris.iter().enumerate() {
                            let (tlo, thi) = aabbs[t_idx];
                            if p[0] < tlo[0] - shell_r
                                || p[0] > thi[0] + shell_r
                                || p[1] < tlo[1] - shell_r
                                || p[1] > thi[1] + shell_r
                                || p[2] < tlo[2] - shell_r
                                || p[2] > thi[2] + shell_r
                            {
                                continue;
                            }
                            d2_min = d2_min.min(point_tri_dist2(p, tri));
                            if d2_min <= shell_r2 {
                                break;
                            }
                        }
                        if d2_min <= shell_r2 {
                            pts.push((p, mass));
                        }
                    }
                }
            }
        }
    } else {
        // 2D cross-section at plane mid-normal coordinate
        let mid_n = 0.5 * (lo[axes[2]] + hi[axes[2]]);
        let na = ((hi[axes[0]] - lo[axes[0]]) / dx).ceil().max(1.0) as isize;
        let nb = ((hi[axes[1]] - lo[axes[1]]) / dx).ceil().max(1.0) as isize;
        if na * nb <= 1_000_000 {
            for ia in 0..na {
                let pa = lo[axes[0]] + (ia as f64 + 0.5) * dx;
                for ib in 0..nb {
                    let pb = lo[axes[1]] + (ib as f64 + 0.5) * dx;
                    let mut p = [0.0; 3];
                    p[axes[0]] = pa;
                    p[axes[1]] = pb;
                    p[axes[2]] = mid_n;
                    if !point_in_mesh(p, tris, &aabbs) {
                        continue;
                    }
                    let mut d2_min = f64::INFINITY;
                    for (t_idx, &tri) in tris.iter().enumerate() {
                        let (tlo, thi) = aabbs[t_idx];
                        if p[0] < tlo[0] - shell_r
                            || p[0] > thi[0] + shell_r
                            || p[1] < tlo[1] - shell_r
                            || p[1] > thi[1] + shell_r
                        {
                            continue;
                        }
                        d2_min = d2_min.min(point_tri_dist2(p, tri));
                        if d2_min <= shell_r2 {
                            break;
                        }
                    }
                    if d2_min <= shell_r2 {
                        pts.push(([pa, pb, 0.0], mass));
                    }
                }
            }
        }
    }

    // Fallback for thin/open surfaces with zero enclosed volume: sample surface triangles directly
    if pts.is_empty() {
        let mut raw = Vec::new();
        for &[a, b, c] in tris {
            let e1 = cgeom::sub(b, a);
            let e2 = cgeom::sub(c, a);
            let nu = (vec_norm(e1) / dx).ceil().max(1.0) as usize;
            let nv = (vec_norm(e2) / dx).ceil().max(1.0) as usize;
            for iu in 0..=nu {
                let u = iu as f64 / nu as f64;
                for iv in 0..=nv {
                    let v = iv as f64 / nv as f64;
                    if u + v <= 1.0001 {
                        let w = 1.0 - u - v;
                        let p = [
                            w * a[0] + u * b[0] + v * c[0],
                            w * a[1] + u * b[1] + v * c[1],
                            w * a[2] + u * b[2] + v * c[2],
                        ];
                        let sp = if dim3 { p } else { [p[axes[0]], p[axes[1]], 0.0] };
                        raw.push(sp);
                    }
                }
            }
        }
        // Spatial deduplicate at 0.7 * dx
        let cell = 0.7 * dx;
        let mut seen = HashSet::<(i32, i32, i32)>::new();
        for p in raw {
            let key = (
                (p[0] / cell).round() as i32,
                (p[1] / cell).round() as i32,
                if dim3 { (p[2] / cell).round() as i32 } else { 0 },
            );
            if seen.insert(key) {
                pts.push((p, 0.65 * rho0 * if dim3 { dx * dx * dx } else { dx * dx }));
            }
        }
    }
    pts
}

struct BodyLink {
    body_idx: usize,
    chrono_body: Option<i32>,
    loads_fns: Option<[i32; 6]>,
    heat_ext: Option<usize>,
    t_wall_fn: FnSpec,
    initial_pos: [f64; 3],
    initial_quat: [f64; 4],
    ch_start: usize,
}

struct EmitterLink {
    em_idx: usize,
    speed_fn: FnSpec,
    temp_fn: FnSpec,
}

struct ProbeLink {
    _comp: String,
    _id: u32,
    _pos_world: [f64; 3],
    pos_solver: [f64; 3],
    radius_scale: f64,
    ch_start: usize,
}

struct SphDom {
    comp: String,
    dim3: bool,
    thermal: bool,
    axes: [usize; 3],
    lo: [f64; 3],
    size: [f64; 3],
    _plane_at: f64,
    plane_world: f64,
    depth_n: f64,
    frame_px: usize,
    vol_cells: usize,
    particle_stride: usize,
    viz_max_particles: usize,
    solver: SphSolver,
    body_links: Vec<BodyLink>,
    emitter_links: Vec<EmitterLink>,
    probe_links: Vec<ProbeLink>,
    dom_ch_start: usize,
    viz: DomainViz,
}

pub struct SphRt {
    domains: Vec<SphDom>,
    pub out: Vec<f64>,
    pub want_field: bool,
    _t_end: f64,
    warnings: Vec<String>,
}

impl SphRt {
    pub fn build(
        cx: &mut Ctx,
        project: &Project,
        case: usize,
        mech_interfaces: &HashMap<(u32, String), FrameRef>,
        thermal: &mut Option<ThermalRt>,
    ) -> Result<Option<Self>, String> {
        let dom_comps: Vec<&Component> = project
            .components
            .iter()
            .filter(|c| c.kind == "sph_domain")
            .collect();
        if dom_comps.is_empty() {
            return Ok(None);
        }

        let mut rt = Self {
            domains: Vec::with_capacity(dom_comps.len()),
            out: Vec::new(),
            want_field: true,
            _t_end: project.study.t_end,
            warnings: Vec::new(),
        };

        // Map Domain::Fluid connections: sph_domain id <-> child component ids
        let mut children_of: HashMap<u32, Vec<u32>> = HashMap::new();
        for conn in &project.connections {
            let a = project.components.iter().find(|c| c.id == conn.a.comp);
            let b = project.components.iter().find(|c| c.id == conn.b.comp);
            if let (Some(ca), Some(cb)) = (a, b) {
                if ca.kind == "sph_domain" && conn.a.interface == "objects" && is_sph(&cb.kind) {
                    children_of.entry(ca.id).or_default().push(cb.id);
                } else if cb.kind == "sph_domain" && conn.b.interface == "objects" && is_sph(&ca.kind) {
                    children_of.entry(cb.id).or_default().push(ca.id);
                }
            }
        }

        for dcomp in dom_comps {
            let p = P { comp: dcomp, project, case };
            let dim3 = p.choice("dim").starts_with("3D");
            let plane_str = p.choice("plane");
            let normal_axis = if !dim3 {
                2
            } else if plane_str.starts_with("x–z") {
                1
            } else if plane_str.starts_with("y–z") {
                0
            } else {
                2
            };
            let (ax0, ax1) = plane_axes(normal_axis);
            let axes = [ax0, ax1, normal_axis];

            let wall_str = p.choice("wall_mode");
            let wall_mode = if wall_str.starts_with("Closed") {
                WallMode::ClosedBox
            } else if wall_str.starts_with("Open all") {
                WallMode::OpenAll
            } else if wall_str.starts_with("Geometry") {
                WallMode::GeometryAsset
            } else {
                WallMode::OpenTop
            };

            // Determine domain bounding box and optional asset walls before resolving dx from box span
            let mut center = p.vec3("center")?;
            let mut size = p.vec3("size")?;
            for s in &mut size {
                *s = s.abs().max(1e-4);
            }
            let mut asset_wall_shape: Option<VolumeShape> = None;
            if wall_mode == WallMode::GeometryAsset
                && let Some(gref) = dcomp.geom.as_ref()
            {
                let (shape, tris) = extract_asset_shape(project, case, gref.asset_id, dim3, axes)?;
                let (_, glo, ghi) = tri_aabbs(&tris);
                if glo[0].is_finite() {
                    for k in 0..3 {
                        size[k] = (ghi[k] - glo[k]).max(1e-4);
                        center[k] = 0.5 * (glo[k] + ghi[k]);
                    }
                }
                asset_wall_shape = Some(shape);
            }

            // Backwards compatibility: saved models specifying explicit `dx` without `detail` keep exact `dx`.
            let detail_str = if !dcomp.params.contains_key("detail") && dcomp.params.contains_key("dx") {
                DETAIL_LEVELS[5].to_string()
            } else {
                p.choice("detail")
            };
            let particles_across = p.int("particles_across").unwrap_or(40) as i64;
            let explicit_dx = p.num("dx").unwrap_or(0.025);
            let dx_dom = resolve_dx(&detail_str, dim3, size, particles_across, explicit_dx);

            let h_ratio = p.num("h_ratio").unwrap_or(1.3).clamp(1.05, 2.0);
            let boundary_layers = p.int("boundary_layers").unwrap_or(3).clamp(1, 4) as isize;
            let dfsph_tol = p.num("dfsph_tol").unwrap_or(1e-4).clamp(1e-6, 1e-2);

            let kernel = if p.choice("kernel").starts_with("Cubic") {
                KernelKind::CubicSpline
            } else {
                KernelKind::WendlandC2
            };
            let solver_mode = if p.choice("solver").contains("WCSPH") {
                SolverMode::DeltaWcsph
            } else {
                SolverMode::Dfsph
            };

            let fluid_name = p.choice("fluid");
            let (mut rho0, mut nu, mut k_th, mut cp, mut beta_th, def_sigma, def_t0) =
                fluid_props(&fluid_name);
            if fluid_name == "Custom" {
                rho0 = p.num("rho")?.max(1.0);
                nu = p.num("nu")?.max(0.0);
                k_th = p.num("k")?.max(0.0);
                cp = p.num("cp")?.max(1.0);
                beta_th = p.num("beta")?;
            }
            let sigma = p.num("surface_tension").unwrap_or(def_sigma).max(0.0);
            let contact_angle = p.num("contact_angle")?.clamp(0.0, 180.0);
            let thermal_on = p.boolean("thermal");
            let t0 = p.num("T0").unwrap_or(def_t0).max(1.0);
            let buoyancy = p.boolean("buoyancy");
            let use_grav = p.boolean("gravity");
            let g_world = if use_grav { project.study.gravity } else { [0.0; 3] };

            let rheology = if p.choice("rheology").starts_with("Carreau") {
                RheologyMode::CarreauYasuda {
                    nu0: p.num("cy_nu0")?.max(1e-8),
                    nu_inf: p.num("cy_nu_inf")?.max(1e-8),
                    lambda: p.num("cy_lambda")?.max(0.0),
                    n: p.num("cy_n")?.max(0.05),
                    a: p.num("cy_a")?.max(0.1),
                }
            } else {
                RheologyMode::Newtonian
            };

            let c0 = p.num("c0")?.max(0.0);
            let delta_sph = p.num("delta_sph")?.max(0.0);
            let xsph = p.num("xsph")?.clamp(0.0, 0.5);
            let alpha_visc = p.num("alpha_visc")?.max(0.0);
            let cfl = p.num("cfl")?.clamp(0.05, 0.9);
            let output_detail = if !dcomp.params.contains_key("output_detail")
                && (dcomp.params.contains_key("frame_px") || dcomp.params.contains_key("vol_cells"))
            {
                OUTPUT_DETAILS[1].to_string()
            } else {
                p.choice("output_detail")
            };
            let custom_frame_px = p.int("frame_px").unwrap_or(120) as i64;
            let custom_vol_cells = p.int("vol_cells").unwrap_or(48) as i64;
            let particle_stride = p.int("particle_stride").unwrap_or(1).clamp(1, 64) as usize;
            let viz_max_particles = p.int("viz_max_particles").unwrap_or(100_000).clamp(1_000, 500_000) as usize;
            let max_particles = (p.int("max_particles")? as usize).clamp(100, 2_000_000);

            let child_ids = children_of.get(&dcomp.id).cloned().unwrap_or_default();
            let child_comps: Vec<&Component> = project
                .components
                .iter()
                .filter(|c| child_ids.contains(&c.id))
                .collect();

            // Pre-resolve all wired liquid regions and emitters BEFORE creating the solver and
            // container walls so the smoothing length h, wall particle lattice, and "Match domain"
            // bodies match the active fluid resolution (avoiding wall-gap spikes and oversized
            // kernels when all fluid regions are refined below dx_dom).
            enum PreparedLiquidGeom {
                Asset { shape: VolumeShape, smin: [f64; 3], smax: [f64; 3] },
                Sphere { c_s: [f64; 3], r_raw: f64 },
                Cylinder { c_s: [f64; 3], r_raw: f64, h_raw: f64 },
                Box { c_s: [f64; 3], sz_s: [f64; 3] },
            }
            struct PreparedLiquid {
                dx_l: f64,
                vel0_s: [f64; 3],
                t_init: f64,
                packing: u8,
                seed: u64,
                geom: PreparedLiquidGeom,
            }
            struct PreparedEmitter {
                comp: String,
                pos_s: [f64; 3],
                dir: [f64; 3],
                tan_u: [f64; 3],
                tan_v: [f64; 3],
                dx_e: f64,
                packing: u8,
                layer_spacing: f64,
                is_circle: bool,
                raw_a: f64,
                raw_b: f64,
                raw_r: f64,
                speed_fn: FnSpec,
                temp_fn: FnSpec,
                t_start: f64,
                t_end: f64,
                max_particles: usize,
            }

            let mut prepared_liquids = Vec::new();
            for lc in child_comps.iter().filter(|c| c.kind == "sph_liquid") {
                let lp = P { comp: lc, project, case };
                let src = lp.choice("source");
                let center_l = lp.vec3("center")?;
                let vel0_w = lp.vec3("vel0")?;
                let vel0_s = solver_from_world(vel0_w, dim3, axes);
                let t_init = if thermal_on { lp.num("T0")?.max(1.0) } else { t0 };
                let l_detail = if !lc.params.contains_key("detail") && lc.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    lp.choice("detail")
                };
                let l_across = lp.int("particles_across").unwrap_or(24) as i64;
                let l_explicit_dx = lp.num("dx").unwrap_or(dx_dom);
                let packing = packing_code(&lp.choice("packing"));
                let seed = (lc.id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;

                let (dx_l, geom) = if src.starts_with("Geometry")
                    && let Some(gref) = lc.geom.as_ref()
                {
                    let (shape, tris) = extract_asset_shape(project, case, gref.asset_id, dim3, axes)?;
                    let (_, glo, ghi) = tri_aabbs(&tris);
                    let smin = solver_from_world(glo, dim3, axes);
                    let smax = solver_from_world(ghi, dim3, axes);
                    let span = if dim3 {
                        (smax[0] - smin[0]).abs().max((smax[1] - smin[1]).abs()).max((smax[2] - smin[2]).abs())
                    } else {
                        (smax[0] - smin[0]).abs().max((smax[1] - smin[1]).abs())
                    };
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, span, l_across, l_explicit_dx);
                    (dx_l, PreparedLiquidGeom::Asset { shape, smin, smax })
                } else if src.starts_with("Sphere") {
                    let r_raw = lp.num("radius")?.abs().max(1e-4);
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, 2.0 * r_raw, l_across, l_explicit_dx);
                    let c_s = solver_from_world(center_l, dim3, axes);
                    (dx_l, PreparedLiquidGeom::Sphere { c_s, r_raw })
                } else if src.starts_with("Cylinder") {
                    let r_raw = lp.num("radius")?.abs().max(1e-4);
                    let h_raw = lp.num("height")?.abs().max(1e-4);
                    let span = (2.0 * r_raw).max(h_raw);
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, span, l_across, l_explicit_dx);
                    let c_s = solver_from_world(center_l, dim3, axes);
                    (dx_l, PreparedLiquidGeom::Cylinder { c_s, r_raw, h_raw })
                } else {
                    let sz = lp.vec3("size")?;
                    let c_s = solver_from_world(center_l, dim3, axes);
                    let sz_s = if dim3 {
                        [sz[0].abs(), sz[1].abs(), sz[2].abs()]
                    } else {
                        [sz[axes[0]].abs(), sz[axes[1]].abs(), 0.0]
                    };
                    let span = if dim3 {
                        sz_s[0].max(sz_s[1]).max(sz_s[2])
                    } else {
                        sz_s[0].max(sz_s[1])
                    };
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, span, l_across, l_explicit_dx);
                    (dx_l, PreparedLiquidGeom::Box { c_s, sz_s })
                };
                prepared_liquids.push(PreparedLiquid { dx_l, vel0_s, t_init, packing, seed, geom });
            }

            let mut prepared_emitters = Vec::new();
            for ec in child_comps.iter().filter(|c| c.kind == "sph_inlet") {
                let ep = P { comp: ec, project, case };
                let pos_w = ep.vec3("pos")?;
                let dir_w = ep.vec3("dir")?;
                let pos_s = solver_from_world(pos_w, dim3, axes);
                let dir_s = solver_from_world(dir_w, dim3, axes);
                let (dir, tan_u, tan_v) = ortho_basis(dir_s);

                let e_detail = if !ec.params.contains_key("detail") && ec.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    ep.choice("detail")
                };
                let e_across = ep.int("particles_across").unwrap_or(8) as i64;
                let e_explicit_dx = ep.num("dx").unwrap_or(dx_dom);
                let packing = packing_code(&ep.choice("packing"));
                let layer_spacing = ep.num("layer_spacing").unwrap_or(1.0).clamp(0.6, 1.5);

                let is_circle = ep.choice("opening").starts_with("Circle");
                let (span, raw_a, raw_b, raw_r) = if is_circle {
                    let r = ep.num("radius")?.abs().max(1e-4);
                    (2.0 * r, 0.0, 0.0, r)
                } else {
                    let sa = ep.num("size_a")?.abs().max(1e-4);
                    let sb = ep.num("size_b")?.abs().max(1e-4);
                    (if dim3 { sa.max(sb) } else { sa }, sa, sb, 0.0)
                };
                let dx_e = resolve_region_dx(&e_detail, dx_dom, dim3, span, e_across, e_explicit_dx);
                prepared_emitters.push(PreparedEmitter {
                    comp: ec.name.clone(),
                    pos_s,
                    dir,
                    tan_u,
                    tan_v,
                    dx_e,
                    packing,
                    layer_spacing,
                    is_circle,
                    raw_a,
                    raw_b,
                    raw_r,
                    speed_fn: ep.func("speed"),
                    temp_fn: ep.func("T"),
                    t_start: ep.num("t_start")?,
                    t_end: ep.num("t_end")?,
                    max_particles: (ep.int("max_particles")? as usize).max(1),
                });
            }

            // Effective kernel & wall spacing: coarsest active fluid spacing (or domain dx if empty).
            let dx = prepared_liquids
                .iter()
                .map(|l| l.dx_l)
                .chain(prepared_emitters.iter().map(|e| e.dx_e))
                .reduce(f64::max)
                .unwrap_or(dx_dom);
            // In multi-region mixed-resolution domains, keep inter-region spacing ratio <= 2.5×
            // so neighbor lists stay compact and well-conditioned under the shared smoothing length.
            let min_mixed_dx = (0.4 * dx).max(1e-5);
            for l in &mut prepared_liquids {
                l.dx_l = l.dx_l.clamp(min_mixed_dx, dx);
            }
            for e in &mut prepared_emitters {
                e.dx_e = e.dx_e.clamp(min_mixed_dx, dx);
            }

            for s in &mut size {
                *s = s.max(2.0 * dx);
            }
            let (frame_px, vol_cells) = resolve_output_grid(
                &output_detail,
                dim3,
                [size[axes[0]], size[axes[1]]],
                size,
                dx,
                custom_frame_px,
                custom_vol_cells,
            );

            let lo = [center[0] - 0.5 * size[0], center[1] - 0.5 * size[1], center[2] - 0.5 * size[2]];
            let hi = [center[0] + 0.5 * size[0], center[1] + 0.5 * size[1], center[2] + 0.5 * size[2]];
            let bounds_min = solver_from_world(lo, dim3, axes);
            let bounds_max = solver_from_world(hi, dim3, axes);
            let g_solver = solver_from_world(g_world, dim3, axes);
            let plane_at = 0.5 * size[axes[2]];
            let plane_world = lo[axes[2]] + plane_at;
            let depth_n = size[axes[2]].max(dx);

            let sparams = SphParams {
                dim3,
                solver: solver_mode,
                dx,
                h_ratio,
                dfsph_tol,
                kernel,
                rho0,
                nu,
                k_th,
                cp,
                beta_th,
                t0,
                rheology,
                surface_tension: sigma,
                contact_angle_deg: contact_angle,
                thermal: thermal_on,
                buoyancy,
                gravity: g_solver,
                c0,
                delta_sph,
                xsph,
                alpha_visc,
                cfl,
                wall_mode,
                max_particles,
                bounds_min,
                bounds_max,
            };
            let mut solver = SphSolver::new(sparams, kernel);

            // Seed container wall boundary particles
            match wall_mode {
                WallMode::OpenAll => {}
                WallMode::GeometryAsset => {
                    if let Some(shape) = asset_wall_shape.as_ref() {
                        let pad = boundary_layers as f64 * dx;
                        if dim3 {
                            let nx = ((bounds_max[0] - bounds_min[0] + 2.0 * pad) / dx).round() as isize;
                            let ny = ((bounds_max[1] - bounds_min[1] + 2.0 * pad) / dx).round() as isize;
                            let nz = ((bounds_max[2] - bounds_min[2] + 2.0 * pad) / dx).round() as isize;
                            for ix in 0..nx {
                                let x = bounds_min[0] - pad + (ix as f64 + 0.5) * dx;
                                for iy in 0..ny {
                                    let y = bounds_min[1] - pad + (iy as f64 + 0.5) * dx;
                                    for iz in 0..nz {
                                        let z = bounds_min[2] - pad + (iz as f64 + 0.5) * dx;
                                        let pw = [x, y, z];
                                        if !shape_contains(shape, pw, axes)
                                            && (x < bounds_min[0] + pad
                                                || x > bounds_max[0] - pad
                                                || y < bounds_min[1] + pad
                                                || y > bounds_max[1] - pad
                                                || z < bounds_min[2] + pad
                                                || z > bounds_max[2] - pad)
                                        {
                                            // Keep boundary_layers shell just outside container boundary
                                            if let VolumeShape::Mesh { tris, aabbs, .. } = shape {
                                                let mut d2m = f64::INFINITY;
                                                for (ti, &tri) in tris.iter().enumerate() {
                                                    let (tlo, thi) = aabbs[ti];
                                                    if x < tlo[0] - pad || x > thi[0] + pad || y < tlo[1] - pad || y > thi[1] + pad || z < tlo[2] - pad || z > thi[2] + pad {
                                                        continue;
                                                    }
                                                    d2m = d2m.min(point_tri_dist2(pw, tri));
                                                    if d2m <= pad * pad {
                                                        break;
                                                    }
                                                }
                                                if d2m <= pad * pad {
                                                    solver.push_static_boundary(pw, solver.mass, u32::MAX);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            let na = ((bounds_max[0] - bounds_min[0] + 2.0 * pad) / dx).round() as isize;
                            let nb = ((bounds_max[1] - bounds_min[1] + 2.0 * pad) / dx).round() as isize;
                            for ia in 0..na {
                                let pa = bounds_min[0] - pad + (ia as f64 + 0.5) * dx;
                                for ib in 0..nb {
                                    let pb = bounds_min[1] - pad + (ib as f64 + 0.5) * dx;
                                    let pw = world_from_solver([pa, pb, 0.0], false, axes, plane_world);
                                    if !shape_contains(shape, pw, axes) {
                                        // Check if close to interior (within boundary_layers * dx of interior sample)
                                        let near_in = [[-pad, 0.0], [pad, 0.0], [0.0, -pad], [0.0, pad], [-0.5 * pad, -0.5 * pad], [0.5 * pad, 0.5 * pad], [-0.5 * pad, 0.5 * pad], [0.5 * pad, -0.5 * pad]]
                                            .iter()
                                            .any(|&[da, db]| {
                                                let q = world_from_solver([pa + da, pb + db, 0.0], false, axes, plane_world);
                                                shape_contains(shape, q, axes)
                                            });
                                        if near_in {
                                            solver.push_static_boundary([pa, pb, 0.0], solver.mass, u32::MAX);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                WallMode::ClosedBox | WallMode::OpenTop => {
                    let nx = ((bounds_max[0] - bounds_min[0]) / dx).round().max(1.0) as isize;
                    let ny = ((bounds_max[1] - bounds_min[1]) / dx).round().max(1.0) as isize;
                    let nz = if dim3 { ((bounds_max[2] - bounds_min[2]) / dx).round().max(1.0) as isize } else { 1 };
                    // Identify "top" open face for OpenTop as face opposing dominant solver gravity (default +y in 2D, +z in 3D).
                    let (up_ax, up_pos) = {
                        let mut best_a = if dim3 { 2 } else { 1 };
                        let mut best_v = 0.0f64;
                        let n_axes = if dim3 { 3 } else { 2 };
                        for a in 0..n_axes {
                            if g_solver[a].abs() > best_v {
                                best_v = g_solver[a].abs();
                                best_a = a;
                            }
                        }
                        if best_v > 1e-9 {
                            (best_a, g_solver[best_a] < 0.0)
                        } else {
                            (best_a, true)
                        }
                    };
                    let open_face = |ix: isize, iy: isize, iz: isize| -> bool {
                        if wall_mode != WallMode::OpenTop {
                            return false;
                        }
                        let idx = [ix, iy, iz][up_ax];
                        let lim = [nx, ny, nz][up_ax];
                        if up_pos { idx >= lim } else { idx < 0 }
                    };
                    let z_rng = if dim3 { -boundary_layers..nz + boundary_layers } else { 0..1 };
                    for ix in -boundary_layers..nx + boundary_layers {
                        for iy in -boundary_layers..ny + boundary_layers {
                            for iz in z_rng.clone() {
                                let in_x = ix >= 0 && ix < nx;
                                let in_y = iy >= 0 && iy < ny;
                                let in_z = !dim3 || (iz >= 0 && iz < nz);
                                if in_x && in_y && in_z {
                                    continue;
                                }
                                if open_face(ix, iy, iz) {
                                    continue;
                                }
                                let p_s = [
                                    bounds_min[0] + (ix as f64 + 0.5) * dx,
                                    bounds_min[1] + (iy as f64 + 0.5) * dx,
                                    if dim3 { bounds_min[2] + (iz as f64 + 0.5) * dx } else { 0.0 },
                                ];
                                solver.push_static_boundary(p_s, solver.mass, u32::MAX);
                            }
                        }
                    }
                }
            }

            // 1) Seed initial liquid regions with independent per-region detail & packing
            for pl in &prepared_liquids {
                let dx_l = pl.dx_l;
                let mass_l = if dim3 { rho0 * dx_l * dx_l * dx_l } else { rho0 * dx_l * dx_l };
                let vel0_s = pl.vel0_s;
                let t_init = pl.t_init;
                let packing = pl.packing;
                let seed = pl.seed;

                match &pl.geom {
                    PreparedLiquidGeom::Asset { shape, smin, smax } => {
                        let na = ((smax[0] - smin[0]) / dx_l).ceil().max(1.0) as isize;
                        let nb = ((smax[1] - smin[1]) / dx_l).ceil().max(1.0) as isize;
                        let nc = if dim3 { ((smax[2] - smin[2]) / dx_l).ceil().max(1.0) as isize } else { 1 };
                        for ia in 0..na {
                            let a0 = smin[0] + (ia as f64 + 0.5) * dx_l;
                            for ib in 0..nb {
                                let b0 = smin[1] + (ib as f64 + 0.5) * dx_l;
                                for ic in 0..nc {
                                    let c0 = if dim3 { smin[2] + (ic as f64 + 0.5) * dx_l } else { 0.0 };
                                    let sh = packing_shift(packing, seed, ia, ib, ic, dx_l, dim3);
                                    let p_s = [a0 + sh[0], b0 + sh[1], if dim3 { c0 + sh[2] } else { 0.0 }];
                                    let pw = world_from_solver(p_s, dim3, axes, plane_world);
                                    if shape_contains(shape, pw, axes) {
                                        solver.push_fluid_particle_with_mass(p_s, vel0_s, t_init, mass_l);
                                    }
                                }
                            }
                        }
                    }
                    PreparedLiquidGeom::Sphere { c_s, r_raw } => {
                        let r = r_raw.max(0.5 * dx_l);
                        let nr = (r / dx_l).ceil() as isize;
                        let kc = if dim3 { -nr..=nr } else { 0..=0 };
                        for ia in -nr..=nr {
                            let da0 = ia as f64 * dx_l;
                            for ib in -nr..=nr {
                                let db0 = ib as f64 * dx_l;
                                for ic in kc.clone() {
                                    let dc0 = ic as f64 * dx_l;
                                    let sh = packing_shift(packing, seed, ia, ib, ic, dx_l, dim3);
                                    let da = da0 + sh[0];
                                    let db = db0 + sh[1];
                                    let dc = if dim3 { dc0 + sh[2] } else { 0.0 };
                                    if da * da + db * db + dc * dc <= r * r {
                                        solver.push_fluid_particle_with_mass(
                                            [c_s[0] + da, c_s[1] + db, c_s[2] + dc],
                                            vel0_s,
                                            t_init,
                                            mass_l,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    PreparedLiquidGeom::Cylinder { c_s, r_raw, h_raw } => {
                        let r = r_raw.max(0.5 * dx_l);
                        let h_cyl = h_raw.max(dx_l);
                        let nr = (r / dx_l).ceil() as isize;
                        let ny = (h_cyl / dx_l).round().max(1.0) as isize;
                        let kc = if dim3 { -nr..=nr } else { 0..=0 };
                        let y_lo = c_s[1] - 0.5 * h_cyl;
                        let y_hi = c_s[1] + 0.5 * h_cyl;
                        for iy in 0..ny {
                            let y0 = y_lo + (iy as f64 + 0.5) * dx_l;
                            for ia in -nr..=nr {
                                let da0 = ia as f64 * dx_l;
                                for ic in kc.clone() {
                                    let dc0 = ic as f64 * dx_l;
                                    let sh = packing_shift(packing, seed, ia, iy, ic, dx_l, dim3);
                                    let da = da0 + sh[0];
                                    let y = (y0 + sh[1]).clamp(y_lo, y_hi);
                                    let dc = if dim3 { dc0 + sh[2] } else { 0.0 };
                                    if da * da + dc * dc <= r * r {
                                        solver.push_fluid_particle_with_mass(
                                            [c_s[0] + da, y, c_s[2] + dc],
                                            vel0_s,
                                            t_init,
                                            mass_l,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    PreparedLiquidGeom::Box { c_s, sz_s } => {
                        let na = (sz_s[0] / dx_l).round().max(1.0) as isize;
                        let nb = (sz_s[1] / dx_l).round().max(1.0) as isize;
                        let nc = if dim3 { (sz_s[2] / dx_l).round().max(1.0) as isize } else { 1 };
                        let a_lo = c_s[0] - 0.5 * sz_s[0];
                        let a_hi = c_s[0] + 0.5 * sz_s[0];
                        let b_lo = c_s[1] - 0.5 * sz_s[1];
                        let b_hi = c_s[1] + 0.5 * sz_s[1];
                        let c_lo = c_s[2] - 0.5 * sz_s[2];
                        let c_hi = c_s[2] + 0.5 * sz_s[2];
                        for ia in 0..na {
                            let a0 = a_lo + (ia as f64 + 0.5) * dx_l;
                            for ib in 0..nb {
                                let b0 = b_lo + (ib as f64 + 0.5) * dx_l;
                                for ic in 0..nc {
                                    let c0 = if dim3 { c_lo + (ic as f64 + 0.5) * dx_l } else { 0.0 };
                                    let sh = packing_shift(packing, seed, ia, ib, ic, dx_l, dim3);
                                    let a = (a0 + sh[0]).clamp(a_lo, a_hi);
                                    let b = (b0 + sh[1]).clamp(b_lo, b_hi);
                                    let c = if dim3 { (c0 + sh[2]).clamp(c_lo, c_hi) } else { 0.0 };
                                    solver.push_fluid_particle_with_mass([a, b, c], vel0_s, t_init, mass_l);
                                }
                            }
                        }
                    }
                }
            }

            // 2) Register emitters
            let mut emitter_links = Vec::new();
            for pe in prepared_emitters {
                let dx_e = pe.dx_e;
                let mass_e = if dim3 { rho0 * dx_e * dx_e * dx_e } else { rho0 * dx_e * dx_e };
                solver.dx_min = solver.dx_min.min(dx_e);

                let shape = if pe.is_circle {
                    EmitterShape::Circle { radius: pe.raw_r.max(0.5 * dx_e) }
                } else {
                    EmitterShape::Rect {
                        size_a: pe.raw_a.max(dx_e),
                        size_b: pe.raw_b.max(dx_e),
                    }
                };
                let em_idx = solver.emitters.len();
                solver.emitters.push(SphEmitter {
                    comp: pe.comp,
                    pos: pe.pos_s,
                    dir: pe.dir,
                    tan_u: pe.tan_u,
                    tan_v: pe.tan_v,
                    shape,
                    dx: dx_e,
                    mass: mass_e,
                    packing: pe.packing,
                    layer_spacing: pe.layer_spacing,
                    speed: pe.speed_fn.eval(0.0).max(0.0),
                    temp: if thermal_on { pe.temp_fn.eval(0.0).max(1.0) } else { t0 },
                    t_start: pe.t_start,
                    t_end: pe.t_end,
                    max_particles: pe.max_particles,
                    emitted: 0,
                    phase: dx_e * pe.layer_spacing,
                    layer_count: 0,
                });
                emitter_links.push(EmitterLink { em_idx, speed_fn: pe.speed_fn, temp_fn: pe.temp_fn });
            }

            // 3) Build coupled rigid bodies (static bodies before moving bodies so n_static_b stays contiguous)
            let mut body_links = Vec::new();
            let mut shapes = Vec::new();
            let mut body_comps: Vec<(&Component, Option<i32>)> = child_comps
                .iter()
                .filter(|c| c.kind == "sph_body")
                .map(|bc| {
                    let cb = mech_interfaces
                        .get(&(bc.id, "body".to_string()))
                        .and_then(|f| f.body_id())
                        .filter(|b| *b >= 0);
                    (*bc, cb)
                })
                .collect();
            body_comps.sort_by_key(|(_, cb)| cb.is_some());

            for (bc, chrono_body) in body_comps {
                let bp = P { comp: bc, project, case };
                let src = bp.choice("source");
                let loads = bp.boolean("loads") && chrono_body.is_some();
                let heat_mode = if bp.choice("heat").starts_with("Resolved") {
                    BodyHeatMode::Resolved
                } else {
                    BodyHeatMode::Adiabatic
                };
                let t_wall_fn = bp.func("T_wall");
                let h_wall = bp.num("h_wall")?.max(0.0);
                let adhesion = bp.num("adhesion")?.max(0.0);
                let b_detail = if !bc.params.contains_key("detail") && bc.params.contains_key("surface_detail") {
                    BODY_DETAIL_LEVELS[4].to_string()
                } else if !bc.params.contains_key("detail") && bc.params.contains_key("dx") {
                    BODY_DETAIL_LEVELS[5].to_string()
                } else {
                    bp.choice("detail")
                };
                let b_factor = bp.num("surface_detail").unwrap_or(1.5);
                let b_explicit_dx = bp.num("dx").unwrap_or(dx);
                let dx_b = resolve_body_dx(&b_detail, dx, b_factor, b_explicit_dx);
                let b_layers = bp.int("boundary_layers").unwrap_or(3).clamp(1, 4) as usize;
                let mass_b = if dim3 { rho0 * dx_b * dx_b * dx_b } else { rho0 * dx_b * dx_b };

                let heat_ext = if heat_mode == BodyHeatMode::Resolved {
                    if let Some(th) = thermal.as_mut() {
                        th.ext_attach(bc.id, "heat")?
                    } else {
                        None
                    }
                } else {
                    None
                };

                let (pos_w, quat_w, vel_w, omega_w, local_tris): ([f64; 3], [f64; 4], [f64; 3], [f64; 3], Vec<cgeom::Tri>) =
                    if src.starts_with("Geometry")
                        && let Some(gref) = bc.geom.as_ref()
                    {
                        let (_, tris) = extract_asset_shape(project, case, gref.asset_id, dim3, axes)?;
                        if let Some(b) = chrono_body {
                            let s = cx.sim.body_get(b);
                            ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], [s[7], s[8], s[9]], [s[10], s[11], s[12]], tris)
                        } else {
                            (bp.vec3("pos")?, euler_quat(bp.vec3("rot")?), [0.0; 3], [0.0; 3], tris)
                        }
                    } else if let Some(b) = chrono_body {
                        let s = cx.sim.body_get(b);
                        let (verts, raw_tris, _) = cx.sim.body_visual(b);
                        let tris: Vec<cgeom::Tri> = raw_tris
                            .iter()
                            .filter_map(|&[i0, i1, i2]| {
                                let a = *verts.get(i0 as usize)?;
                                let b = *verts.get(i1 as usize)?;
                                let c = *verts.get(i2 as usize)?;
                                Some([
                                    [a[0] as f64, a[1] as f64, a[2] as f64],
                                    [b[0] as f64, b[1] as f64, b[2] as f64],
                                    [c[0] as f64, c[1] as f64, c[2] as f64],
                                ])
                            })
                            .collect();
                        let tris = if tris.is_empty() {
                            let r = bp.num("radius")?.max(dx_b);
                            cgeom::sphere_mesh(r, 20)
                        } else {
                            tris
                        };
                        ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], [s[7], s[8], s[9]], [s[10], s[11], s[12]], tris)
                    } else {
                        let shape = bp.choice("shape");
                        let tris = if shape == "Box" {
                            cgeom::box_mesh(bp.vec3("size")?)
                        } else if shape == "Cylinder" {
                            cgeom::cylinder_mesh(bp.num("radius")?.max(dx_b), bp.num("height")?.max(dx_b), 24)
                        } else {
                            cgeom::sphere_mesh(bp.num("radius")?.max(dx_b), 20)
                        };
                        (bp.vec3("pos")?, euler_quat(bp.vec3("rot")?), [0.0; 3], [0.0; 3], tris)
                    };

                let (pos_s, quat_s) = if dim3 { (pos_w, quat_w) } else { project_pose_to_2d(pos_w, quat_w, axes) };
                let vel_s = solver_from_world(vel_w, dim3, axes);
                let omega_s = if dim3 { omega_w } else { [0.0, 0.0, omega_w[axes[2]]] };
                let mut local_samples = sample_body_local_particles(&local_tris, dx_b, b_layers, dim3, axes, rho0, mass_b);
                if (dx_b - dx).abs() > 1e-3 * dx || b_layers == 1 {
                    normalize_akinci_boundary(&mut local_samples, &solver.kern, dim3, rho0, mass_b);
                }
                let body_idx = solver.bodies.len();
                let b_start = solver.b_pos.len();
                let is_static = chrono_body.is_none();
                for (lp_s, psi) in local_samples {
                    if is_static {
                        let rl = qrot(quat_s, lp_s);
                        let wp = [
                            pos_s[0] + rl[0],
                            pos_s[1] + rl[1],
                            if dim3 { pos_s[2] + rl[2] } else { 0.0 },
                        ];
                        solver.push_static_boundary(wp, psi, body_idx as u32);
                    } else {
                        solver.push_moving_boundary(lp_s, psi, body_idx as u32);
                    }
                }
                let b_end = solver.b_pos.len();

                let t_init = if let (Some(th), Some(ei)) = (thermal.as_ref(), heat_ext) {
                    th.ext_temp(ei)
                } else {
                    t_wall_fn.eval(0.0)
                };

                solver.bodies.push(SphBody {
                    comp: bc.name.clone(),
                    is_static,
                    loads,
                    heat_mode,
                    t_wall: t_init,
                    h_wall,
                    adhesion,
                    pos: pos_s,
                    quat: quat_s,
                    vel: vel_s,
                    omega: omega_s,
                    b_start,
                    b_end,
                    force_avg: [0.0; 3],
                    torque_avg: [0.0; 3],
                    heat_to_fluid_avg: 0.0,
                    contact_count: 0,
                });

                let loads_fns = if let (true, Some(b)) = (loads, chrono_body) {
                    let mut f = [0i32; 6];
                    for (k, slot) in f.iter_mut().enumerate() {
                        let fid = cx.sim.function(0, &[0.0])?;
                        let mut e = [0.0; 3];
                        e[k % 3] = 1.0;
                        cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                        *slot = fid;
                    }
                    Some(f)
                } else {
                    None
                };

                let ch_start = rt.out.len();
                for ax in ["x", "y", "z"] {
                    let idx = rt.out.len();
                    rt.out.push(0.0);
                    cx.ch(&bc.name, &format!("fluid force {ax}"), "N", Probe::Sph(idx));
                }
                for ax in ["x", "y", "z"] {
                    let idx = rt.out.len();
                    rt.out.push(0.0);
                    cx.ch(&bc.name, &format!("fluid torque {ax}"), "N·m", Probe::Sph(idx));
                }
                {
                    let idx = rt.out.len();
                    rt.out.push(0.0);
                    cx.ch(&bc.name, "heat transfer to fluid", "W", Probe::Sph(idx));
                }
                {
                    let idx = rt.out.len();
                    rt.out.push(0.0);
                    cx.ch(&bc.name, "wetted particles", "-", Probe::Sph(idx));
                }

                shapes.push(ObjViz {
                    comp: bc.name.clone(),
                    id: bc.id,
                    kind: ObjKind::Body,
                    surf: if chrono_body.is_some() { None } else { Some(weld(&local_tris)) },
                    radius: 0.0,
                    hub: 0.0,
                    blades: 0,
                    body: chrono_body,
                    nodes: Vec::new(),
                });

                body_links.push(BodyLink {
                    body_idx,
                    chrono_body,
                    loads_fns,
                    heat_ext,
                    t_wall_fn,
                    initial_pos: pos_w,
                    initial_quat: quat_w,
                    ch_start,
                });
            }

            solver.finalize_setup();
            solver.remove_fluid_overlapping_boundaries(0.75 * solver.dx_min.min(dx));

            // 4) Register flow probes
            let mut probe_links = Vec::new();
            let mut probes2 = Vec::new();
            let mut probes3 = Vec::new();
            for pc in child_comps.iter().filter(|c| c.kind == "sph_probe") {
                let pp = P { comp: pc, project, case };
                let pos_w = pp.vec3("pos")?;
                let pos_s = solver_from_world(pos_w, dim3, axes);
                let radius_scale = pp.num("radius_scale").unwrap_or(1.0).clamp(0.5, 3.0);
                let ch_start = rt.out.len();
                let sample = solver.sample_probe_scaled(pos_s, radius_scale);
                let vw = force_world_from_solver(sample.vel, dim3, axes, 1.0);
                let spd = vec_norm(vw);

                for (ax, val) in ["x", "y", "z"].iter().zip(vw.iter()) {
                    let idx = rt.out.len();
                    rt.out.push(*val);
                    cx.ch(&pc.name, &format!("velocity {ax}"), "m/s", Probe::Sph(idx));
                }
                {
                    let idx = rt.out.len();
                    rt.out.push(spd);
                    cx.ch(&pc.name, "speed", "m/s", Probe::Sph(idx));
                }
                {
                    let idx = rt.out.len();
                    rt.out.push(sample.pressure);
                    cx.ch(&pc.name, "pressure", "Pa", Probe::Sph(idx));
                }
                {
                    let idx = rt.out.len();
                    rt.out.push(sample.phi);
                    cx.ch(&pc.name, "fill fraction φ", "-", Probe::Sph(idx));
                }
                if thermal_on {
                    let idx = rt.out.len();
                    rt.out.push(sample.temp);
                    cx.ch(&pc.name, "temperature", "K", Probe::Sph(idx));
                }

                probes2.push((pc.name.clone(), [pos_w[axes[0]] - lo[axes[0]], pos_w[axes[1]] - lo[axes[1]]]));
                probes3.push(ProbeViz {
                    comp: pc.name.clone(),
                    id: pc.id,
                    rel: [pos_w[0] - lo[0], pos_w[1] - lo[1], pos_w[2] - lo[2]],
                });
                probe_links.push(ProbeLink {
                    _comp: pc.name.clone(),
                    _id: pc.id,
                    _pos_world: pos_w,
                    pos_solver: pos_s,
                    radius_scale,
                    ch_start,
                });
            }

            // Domain aggregate channels
            let dom_ch_start = rt.out.len();
            {
                let idx = rt.out.len();
                rt.out.push(solver.total_mass() * if dim3 { 1.0 } else { depth_n });
                cx.ch(&dcomp.name, "liquid mass", "kg", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(solver.total_volume() * if dim3 { 1.0 } else { depth_n });
                cx.ch(&dcomp.name, "liquid volume", "m³", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(solver.pos.len() as f64);
                cx.ch(&dcomp.name, "active particles", "-", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(0.0);
                cx.ch(&dcomp.name, "max speed", "m/s", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(solver.kinetic_energy() * if dim3 { 1.0 } else { depth_n });
                cx.ch(&dcomp.name, "kinetic energy", "J", Probe::Sph(idx));
            }

            let extent = [size[axes[0]], size[axes[1]]];
            let cells = [
                (extent[0] / dx).round().max(1.0) as usize,
                (extent[1] / dx).round().max(1.0) as usize,
                if dim3 { (size[axes[2]] / dx).round().max(1.0) as usize } else { 1 },
            ];
            let g_mag = vec_norm(g_world);
            let u_ref = (g_mag * size[axes[1]]).sqrt().max(1.0);

            let viz = DomainViz {
                comp: dcomp.name.clone(),
                dim3,
                thermal: thermal_on,
                plane: plane_str,
                axes,
                extent,
                cells,
                dx,
                dt: 0.4 * dx / u_ref,
                u_ref,
                objects: child_comps.iter().map(|c| c.name.clone()).collect(),
                probes: probes2,
                frames: Vec::new(),
                size,
                plane_at,
                probes3,
                shapes,
                surfs: Vec::new(),
                extras: vec![ExtraMeta {
                    name: "fill fraction φ".into(),
                    unit: "-".into(),
                    group: "Free surface".into(),
                    signed: false,
                }],
                free_surface: true,
                liquid_style: LiquidAppearance::from_fluid_name(&fluid_name),
                is_sph: true,
                subdomains: Vec::new(),
                part_sets: vec![PartSetViz {
                    comp: dcomp.name.clone(),
                    id: 0,
                    coupled: true,
                    diameter: dx,
                    density: rho0,
                    is_liquid: true,
                }],
            };

            let dom = SphDom {
                comp: dcomp.name.clone(),
                dim3,
                thermal: thermal_on,
                axes,
                lo,
                size,
                _plane_at: plane_at,
                plane_world,
                depth_n,
                frame_px,
                vol_cells,
                particle_stride,
                viz_max_particles,
                solver,
                body_links,
                emitter_links,
                probe_links,
                dom_ch_start,
                viz,
            };
            rt.domains.push(dom);
        }

        // Capture initial t = 0 frame cleanly
        rt.record_frames_all(0.0);
        rt.want_field = false;
        Ok(Some(rt))
    }

    pub fn step(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut ThermalRt>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        let field = std::mem::take(&mut self.want_field);
        let t_mid = t0 + 0.5 * dt;
        let mut t_bodies: Vec<[f64; 3]> = Vec::new();

        for d in &mut self.domains {
            // Update body kinematics and thermal wall temperatures from Chrono & ThermalNet
            for bl in &d.body_links {
                if let Some(b) = bl.chrono_body {
                    let s = sim.body_get(b);
                    let pos_w = [s[0], s[1], s[2]];
                    let quat_w = [s[3], s[4], s[5], s[6]];
                    let vel_w = [s[7], s[8], s[9]];
                    let omg_w = [s[10], s[11], s[12]];
                    let (pos_s, quat_s) = if d.dim3 {
                        (pos_w, quat_w)
                    } else {
                        project_pose_to_2d(pos_w, quat_w, d.axes)
                    };
                    let vel_s = solver_from_world(vel_w, d.dim3, d.axes);
                    let omg_s = if d.dim3 { omg_w } else { [0.0, 0.0, omg_w[d.axes[2]]] };
                    d.solver.update_body_kinematics(bl.body_idx, pos_s, quat_s, vel_s, omg_s);
                }
                let tw = if let (Some(th), Some(ei)) = (thermal.as_deref(), bl.heat_ext) {
                    th.ext_temp(ei)
                } else {
                    bl.t_wall_fn.eval(t_mid)
                };
                if let Some(b) = d.solver.bodies.get_mut(bl.body_idx) {
                    b.t_wall = tw.max(1.0);
                }
            }

            // Update emitter inflow velocities & temperatures
            for el in &d.emitter_links {
                if let Some(em) = d.solver.emitters.get_mut(el.em_idx) {
                    em.speed = el.speed_fn.eval(t_mid).max(0.0);
                    em.temp = if d.thermal { el.temp_fn.eval(t_mid).max(1.0) } else { d.solver.p.t0 };
                }
            }

            d.solver.step_outer(dt);

            // Send FSI forces & torques back to Chrono and heat flux back to ThermalNet
            for bl in &d.body_links {
                let body_state = &d.solver.bodies[bl.body_idx];
                let fw = force_world_from_solver(body_state.force_avg, d.dim3, d.axes, d.depth_n);
                let tw = torque_world_from_solver(body_state.torque_avg, d.dim3, d.axes, d.depth_n);
                let qw = body_state.heat_to_fluid_avg * if d.dim3 { 1.0 } else { d.depth_n };

                if let (Some(fns), Some(b)) = (bl.loads_fns, bl.chrono_body) {
                    let s = sim.body_get(b);
                    let bq = [s[3], s[4], s[5], s[6]];
                    let fl = qrot(qconj(bq), fw);
                    let tl = qrot(qconj(bq), tw);
                    for k in 0..3 {
                        sim.function_set_const(fns[k], fl[k]);
                        sim.function_set_const(fns[3 + k], tl[k]);
                    }
                }
                if let (Some(th), Some(ei)) = (thermal.as_deref_mut(), bl.heat_ext) {
                    th.ext_set(ei, 0.0, body_state.t_wall, qw);
                }

                // Update body scalar channels
                let c0 = bl.ch_start;
                self.out[c0] = fw[0];
                self.out[c0 + 1] = fw[1];
                self.out[c0 + 2] = fw[2];
                self.out[c0 + 3] = tw[0];
                self.out[c0 + 4] = tw[1];
                self.out[c0 + 5] = tw[2];
                self.out[c0 + 6] = qw;
                self.out[c0 + 7] = body_state.contact_count as f64;
            }

            // Update probe scalar channels
            for pl in &d.probe_links {
                let sample = d.solver.sample_probe_scaled(pl.pos_solver, pl.radius_scale);
                let vw = force_world_from_solver(sample.vel, d.dim3, d.axes, 1.0);
                let spd = vec_norm(vw);
                let c0 = pl.ch_start;
                self.out[c0] = vw[0];
                self.out[c0 + 1] = vw[1];
                self.out[c0 + 2] = vw[2];
                self.out[c0 + 3] = spd;
                self.out[c0 + 4] = sample.pressure;
                self.out[c0 + 5] = sample.phi;
                if d.thermal {
                    self.out[c0 + 6] = sample.temp;
                }
            }

            // Update domain aggregate channels
            let d0 = d.dom_ch_start;
            let scale_d = if d.dim3 { 1.0 } else { d.depth_n };
            self.out[d0] = d.solver.total_mass() * scale_d;
            self.out[d0 + 1] = d.solver.total_volume() * scale_d;
            self.out[d0 + 2] = d.solver.pos.len() as f64;
            self.out[d0 + 3] = d.solver.max_speed;
            self.out[d0 + 4] = d.solver.kinetic_energy() * scale_d;

            if field {
                let poses = collect_body_poses(d, sim, &mut t_bodies);
                let fr = build_field_frame(d, t0 + dt, poses);
                d.viz.frames.push(fr);
            }
        }
        Ok(())
    }

    fn record_frames_all(&mut self, t: f64) {
        for d in &mut self.domains {
            let poses: Vec<[f32; 7]> = d
                .body_links
                .iter()
                .map(|bl| {
                    let p = bl.initial_pos;
                    let q = bl.initial_quat;
                    [p[0] as f32, p[1] as f32, p[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
                })
                .collect();
            let fr = build_field_frame(d, t, poses);
            d.viz.frames.push(fr);
        }
    }

    pub fn set_live(&mut self, comp_name: &str, key: &str, val: Option<f64>) {
        let Some(val) = val else { return };
        for d in &mut self.domains {
            for em in &mut d.solver.emitters {
                if em.comp == comp_name {
                    match key {
                        "speed" => em.speed = val.max(0.0),
                        "T" => em.temp = val.max(1.0),
                        _ => {}
                    }
                }
            }
            for b in &mut d.solver.bodies {
                if b.comp == comp_name && key == "T_wall" {
                    b.t_wall = val.max(1.0);
                }
            }
        }
    }

    pub fn viz(&mut self) -> Option<CfdViz> {
        if self.domains.is_empty() {
            return None;
        }
        let domains = self.domains.iter_mut().map(|d| std::mem::take(&mut d.viz)).collect();
        Some(CfdViz { domains })
    }

    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        for d in &self.domains {
            let scale_d = if d.dim3 { 1.0 } else { d.depth_n };
            out.push((d.comp.clone(), "final active particles".into(), d.solver.pos.len() as f64, "-".into()));
            out.push((d.comp.clone(), "final liquid mass".into(), d.solver.total_mass() * scale_d, "kg".into()));
            out.push((d.comp.clone(), "substeps taken".into(), d.solver.substeps_taken as f64, "-".into()));
            out.push((d.comp.clone(), "max speed".into(), d.solver.max_speed, "m/s".into()));
            for b in &d.solver.bodies {
                let fw = force_world_from_solver(b.force_avg, d.dim3, d.axes, d.depth_n);
                let fmag = vec_norm(fw);
                out.push((b.comp.clone(), "final fluid force |F|".into(), fmag, "N".into()));
            }
        }
    }

    pub fn has_live_input(&self, comp_name: &str, key: &str) -> bool {
        self.domains.iter().any(|d| {
            d.solver.emitters.iter().any(|em| em.comp == comp_name && matches!(key, "speed" | "T"))
                || d.solver.bodies.iter().any(|b| b.comp == comp_name && key == "T_wall")
        })
    }

    pub fn take_console(&mut self) -> Vec<String> {
        let mut logs = std::mem::take(&mut self.warnings);
        for d in &self.domains {
            if d.solver.drained_particles > 0 {
                logs.push(format!(
                    "{}: drained {} particles leaving domain bounds",
                    d.comp, d.solver.drained_particles
                ));
            }
        }
        logs
    }
}

impl crate::assemble::Built {
    /// Advances SPH fluid domains over a study step and exchanges FSI forces/torques and thermal heat flows.
    pub(crate) fn sph_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(s) = self.sph.as_mut() {
            s.step(&mut self.sim, self.thermal.as_mut(), t0, dt)?;
        }
        Ok(())
    }
}

fn collect_body_poses(d: &SphDom, sim: &mut Sim, _scratch: &mut Vec<[f64; 3]>) -> Vec<[f32; 7]> {
    d.body_links
        .iter()
        .map(|bl| {
            let (p, q) = if let Some(b) = bl.chrono_body {
                let s = sim.body_get(b);
                ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
            } else {
                (bl.initial_pos, bl.initial_quat)
            };
            [p[0] as f32, p[1] as f32, p[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
        })
        .collect()
}

fn build_field_frame(d: &SphDom, t: f64, poses: Vec<[f32; 7]>) -> FieldFrame {
    let ext = d.viz.extent;
    let px = d.frame_px;
    let (w, h) = if ext[0] >= ext[1] {
        (px, ((px as f64 * ext[1] / ext[0].max(1e-9)).round() as usize).clamp(8, px))
    } else {
        (((px as f64 * ext[0] / ext[1].max(1e-9)).round() as usize).clamp(8, px), px)
    };
    let len = w * h;
    let mut ua = vec![0.0f32; len];
    let mut ub = vec![0.0f32; len];
    let mut un = vec![0.0f32; len];
    let mut p_out = vec![0.0f32; len];
    let mut t_out = if d.thermal { vec![0.0f32; len] } else { Vec::new() };
    let mut solid = vec![0u8; len];
    let mut phi = vec![0.0f32; len];

    let origin_ab = [d.lo[d.axes[0]], d.lo[d.axes[1]]];
    let cell_ab = [ext[0] / w as f64, ext[1] / h as f64];
    d.solver.splat_plane(
        w,
        h,
        origin_ab,
        cell_ab,
        d.axes,
        d.plane_world,
        d.thermal,
        &mut ua,
        &mut ub,
        &mut un,
        &mut p_out,
        &mut t_out,
        &mut solid,
        &mut phi,
    );

    let vol = if d.dim3 {
        let max_s = d.size[0].max(d.size[1]).max(d.size[2]).max(1e-9);
        let vc = d.vol_cells as f64;
        let n = [
            ((vc * d.size[0] / max_s).round() as usize).clamp(8, 192),
            ((vc * d.size[1] / max_s).round() as usize).clamp(8, 192),
            ((vc * d.size[2] / max_s).round() as usize).clamp(8, 192),
        ];
        let vlen = n[0] * n[1] * n[2];
        let mut ux = vec![0.0f32; vlen];
        let mut uy = vec![0.0f32; vlen];
        let mut uz = vec![0.0f32; vlen];
        let mut vp = vec![0.0f32; vlen];
        let mut vt = if d.thermal { vec![0.0f32; vlen] } else { Vec::new() };
        let mut vsol = vec![0u8; vlen];
        let mut vphi = vec![0.0f32; vlen];
        let hi = [d.lo[0] + d.size[0], d.lo[1] + d.size[1], d.lo[2] + d.size[2]];
        d.solver.splat_volume(n, d.lo, hi, d.thermal, &mut ux, &mut uy, &mut uz, &mut vp, &mut vt, &mut vsol, &mut vphi);
        Some(Box::new(VolFrame {
            n,
            ux: QField::new(&ux),
            uy: QField::new(&uy),
            uz: QField::new(&uz),
            p: QField::new(&vp),
            temp: if d.thermal { QField::new(&vt) } else { QField::default() },
            solid: vsol,
            extra: vec![QField::new(&vphi)],
        }))
    } else {
        None
    };

    // Export particle frames (honor user particle_stride and viz_max_particles cap)
    let nf = d.solver.pos.len();
    let budget_stride = if nf > d.viz_max_particles {
        (nf + d.viz_max_particles - 1) / d.viz_max_particles
    } else {
        1
    };
    let stride = d.particle_stride.max(1).max(budget_stride);
    let cap = (nf + stride - 1) / stride;
    let mut p_pos = Vec::with_capacity(cap);
    let mut p_vel = Vec::with_capacity(cap);
    let mut p_press = Vec::with_capacity(cap);
    let mut p_temp = Vec::with_capacity(cap);
    let mut p_splash = Vec::with_capacity(cap);
    for idx in (0..nf).step_by(stride) {
        let pw = world_from_solver(d.solver.pos[idx], d.dim3, d.axes, d.plane_world);
        let vw = force_world_from_solver(d.solver.vel[idx], d.dim3, d.axes, 1.0);
        p_pos.push([pw[0] as f32, pw[1] as f32, pw[2] as f32]);
        p_vel.push([vw[0] as f32, vw[1] as f32, vw[2] as f32]);
        p_press.push(d.solver.pressure[idx] as f32);
        p_temp.push(d.solver.temp[idx] as f32);
        p_splash.push(d.solver.splash[idx] as f32);
    }

    FieldFrame {
        t,
        w,
        h,
        origin: origin_ab,
        ua,
        ub,
        un,
        p: p_out,
        temp: t_out,
        solid,
        lo_n: d.lo[d.axes[2]],
        poses,
        surf_p: Vec::new(),
        vol,
        extra: vec![ExtraPlane { v: phi }],
        particles: vec![PartFrame {
            set_id: 0,
            pos: p_pos,
            vel: p_vel,
            pressure: p_press,
            temp: p_temp,
            splash: p_splash,
        }],
    }
}

/// Model-time validation rules for SPH components and connections.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, c: u32, msg: String| out.push(Issue { error: true, comp: Some(c), conn: None, msg });
    let warn = |out: &mut Vec<Issue>, c: u32, msg: String| out.push(Issue { error: false, comp: Some(c), conn: None, msg });

    let sph_comps: Vec<&Component> = p.components.iter().filter(|c| is_sph(&c.kind)).collect();
    if sph_comps.is_empty() {
        return;
    }
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|c| (c.a.comp == id && c.a.interface == interface) || (c.b.comp == id && c.b.interface == interface))
    };

    for c in &sph_comps {
        let pv = P { comp: c, project: p, case: 0 };
        match c.kind.as_str() {
            "sph_domain" => {
                let detail_str = if !c.params.contains_key("detail") && c.params.contains_key("dx") {
                    DETAIL_LEVELS[5].to_string()
                } else {
                    pv.choice("detail")
                };
                if detail_str == DETAIL_LEVELS[5]
                    && let Ok(dx) = pv.num("dx")
                    && dx <= 0.0
                {
                    err(out, c.id, format!("{}: particle spacing Δx must be positive", c.name));
                }
                if detail_str == DETAIL_LEVELS[4]
                    && let Ok(n_across) = pv.int("particles_across")
                {
                    if n_across < 4 {
                        err(out, c.id, format!("{}: particles along longest side must be at least 4", c.name));
                    } else if n_across > 512 {
                        warn(out, c.id, format!("{}: particles along longest side ({n_across}) will be clamped to 512", c.name));
                    }
                }
                if let Ok(hr) = pv.num("h_ratio") {
                    if hr <= 1.0 || hr > 2.5 {
                        err(out, c.id, format!("{}: smoothing length ratio h / Δx must lie in (1.0, 2.5]", c.name));
                    } else if !(1.05..=2.0).contains(&hr) {
                        warn(out, c.id, format!("{}: smoothing length ratio h / Δx ({hr}) will be clamped to [1.05, 2.0]", c.name));
                    }
                }
                if let Ok(bl) = pv.int("boundary_layers")
                    && !(1..=4).contains(&bl)
                {
                    err(out, c.id, format!("{}: wall boundary layers must lie in 1..=4", c.name));
                }
                if pv.choice("solver") == crate::sph::defs::SOLVERS[0]
                    && let Ok(tol) = pv.num("dfsph_tol")
                    && tol <= 0.0
                {
                    err(out, c.id, format!("{}: DFSPH incompressibility tolerance must be positive", c.name));
                }
                if let Ok(ps) = pv.int("particle_stride")
                    && !(1..=64).contains(&ps)
                {
                    err(out, c.id, format!("{}: stored particle stride must lie in 1..=64", c.name));
                }
                if let Ok(vm) = pv.int("viz_max_particles")
                    && vm < 100
                {
                    err(out, c.id, format!("{}: max stored particles / frame must be at least 100", c.name));
                }
                if let Ok(cfl) = pv.num("cfl")
                    && (cfl <= 0.0 || cfl > 1.0)
                {
                    err(out, c.id, format!("{}: CFL number must lie in (0, 1]", c.name));
                }
                if let Ok(sz) = pv.vec3("size") {
                    let dim3 = pv.choice("dim").starts_with("3D");
                    if sz[0].abs() <= 0.0 || sz[1].abs() <= 0.0 || (dim3 && sz[2].abs() <= 0.0) {
                        err(out, c.id, format!("{}: domain box dimensions must be positive", c.name));
                    } else {
                        let explicit_dx = pv.num("dx").unwrap_or(0.025);
                        let n_across = pv.int("particles_across").unwrap_or(40) as i64;
                        let dx_eff = resolve_dx(&detail_str, dim3, sz, n_across, explicit_dx);
                        if dx_eff > 0.0 {
                            let n_est = if dim3 {
                                (sz[0].abs() / dx_eff) * (sz[1].abs() / dx_eff) * (sz[2].abs() / dx_eff)
                            } else {
                                (sz[0].abs() / dx_eff) * (sz[1].abs() / dx_eff)
                            };
                            let max_p = pv.int("max_particles").unwrap_or(120_000).max(1) as f64;
                            if n_est > 2.0 * max_p {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "{}: full-domain fill (~{:.0} particles at Δx = {:.4} m) exceeds particle budget ({max_p:.0})",
                                        c.name, n_est, dx_eff
                                    ),
                                );
                            }
                        }
                    }
                }
                if pv.choice("wall_mode").starts_with("Geometry") && c.geom.is_none() {
                    err(out, c.id, format!("{}: container mode 'Geometry asset' requires a bound Geometry Asset", c.name));
                }
                if !wired(c.id, "objects") {
                    warn(out, c.id, format!("{}: no liquid region, body, inlet, or probe wired to 'objects'", c.name));
                }
            }
            "sph_liquid" => {
                if !wired(c.id, "domain") {
                    err(out, c.id, format!("{}: 'domain' must be wired to an SPH Fluid Domain", c.name));
                }
                if pv.choice("source").starts_with("Geometry") && c.geom.is_none() {
                    err(out, c.id, format!("{}: 'Geometry asset' selected, but no Geometry Asset is bound", c.name));
                }
                let l_detail = pv.choice("detail");
                if l_detail == REGION_DETAIL_LEVELS[5]
                    && let Ok(na) = pv.int("particles_across")
                    && na < 2
                {
                    err(out, c.id, format!("{}: particles along longest side must be at least 2", c.name));
                }
                if l_detail == REGION_DETAIL_LEVELS[6]
                    && let Ok(dx_l) = pv.num("dx")
                    && dx_l <= 0.0
                {
                    err(out, c.id, format!("{}: particle spacing Δx must be positive", c.name));
                }
            }
            "sph_body" => {
                if !wired(c.id, "domain") {
                    err(out, c.id, format!("{}: 'domain' must be wired to an SPH Fluid Domain", c.name));
                }
                if pv.choice("source").starts_with("Geometry") && c.geom.is_none() {
                    err(out, c.id, format!("{}: 'Geometry asset' selected, but no Geometry Asset is bound", c.name));
                }
                if pv.choice("source").starts_with("Wired") && !wired(c.id, "body") {
                    warn(out, c.id, format!("{}: 'Wired body' selected, but 'body' is not connected (using fallback shape)", c.name));
                }
                let b_detail = if !c.params.contains_key("detail") && c.params.contains_key("surface_detail") {
                    BODY_DETAIL_LEVELS[4].to_string()
                } else {
                    pv.choice("detail")
                };
                if b_detail == BODY_DETAIL_LEVELS[4]
                    && let Ok(sd) = pv.num("surface_detail")
                {
                    if sd <= 0.0 {
                        err(out, c.id, format!("{}: boundary sampling factor must be positive", c.name));
                    } else if !(0.5..=2.5).contains(&sd) {
                        warn(out, c.id, format!("{}: boundary sampling factor ({sd}) will be clamped to [0.5, 2.5]", c.name));
                    }
                }
                if b_detail == BODY_DETAIL_LEVELS[5]
                    && let Ok(dx_b) = pv.num("dx")
                    && dx_b <= 0.0
                {
                    err(out, c.id, format!("{}: boundary particle spacing Δx must be positive", c.name));
                }
                if let Ok(bl) = pv.int("boundary_layers")
                    && !(1..=4).contains(&bl)
                {
                    err(out, c.id, format!("{}: boundary shell layers must lie in 1..=4", c.name));
                }
            }
            "sph_inlet" => {
                if !wired(c.id, "domain") {
                    err(out, c.id, format!("{}: 'domain' must be wired to an SPH Fluid Domain", c.name));
                }
                if let Ok(d) = pv.vec3("dir")
                    && vec_norm(d) < 1e-12
                {
                    err(out, c.id, format!("{}: inflow direction cannot be zero", c.name));
                }
                if let (Ok(ts), Ok(te)) = (pv.num("t_start"), pv.num("t_end"))
                    && te < ts
                {
                    err(out, c.id, format!("{}: end time t_end must be >= t_start", c.name));
                }
                let e_detail = pv.choice("detail");
                if e_detail == REGION_DETAIL_LEVELS[5]
                    && let Ok(na) = pv.int("particles_across")
                    && na < 2
                {
                    err(out, c.id, format!("{}: particles across nozzle must be at least 2", c.name));
                }
                if e_detail == REGION_DETAIL_LEVELS[6]
                    && let Ok(dx_e) = pv.num("dx")
                    && dx_e <= 0.0
                {
                    err(out, c.id, format!("{}: particle spacing Δx must be positive", c.name));
                }
                if let Ok(ls) = pv.num("layer_spacing") {
                    if ls <= 0.0 {
                        err(out, c.id, format!("{}: streamwise emission spacing must be positive", c.name));
                    } else if !(0.6..=1.5).contains(&ls) {
                        warn(out, c.id, format!("{}: streamwise emission spacing ({ls}) will be clamped to [0.6, 1.5]", c.name));
                    }
                }
            }
            "sph_probe" => {
                if !wired(c.id, "domain") {
                    err(out, c.id, format!("{}: 'domain' must be wired to an SPH Fluid Domain", c.name));
                }
                if let Ok(rs) = pv.num("radius_scale") {
                    if rs <= 0.0 {
                        err(out, c.id, format!("{}: sampling kernel scale must be positive", c.name));
                    } else if !(0.5..=3.0).contains(&rs) {
                        warn(out, c.id, format!("{}: sampling kernel scale ({rs}) will be clamped to [0.5, 3.0]", c.name));
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Connection, InterfaceRef, StudyKind, Value};

    #[test]
    fn splat_and_viz_export_produce_smooth_fill_fraction_and_decimation() {
        let params = SphParams {
            dim3: false,
            solver: SolverMode::Dfsph,
            dx: 0.05,
            h_ratio: 1.3,
            dfsph_tol: 1e-4,
            kernel: KernelKind::WendlandC2,
            rho0: 1000.0,
            nu: 1e-3,
            k_th: 0.6,
            cp: 4184.0,
            beta_th: 2e-4,
            t0: 293.15,
            rheology: RheologyMode::Newtonian,
            surface_tension: 0.0728,
            contact_angle_deg: 90.0,
            thermal: true,
            buoyancy: false,
            gravity: [0.0, -9.81, 0.0],
            c0: 0.0,
            delta_sph: 0.1,
            xsph: 0.05,
            alpha_visc: 0.02,
            cfl: 0.4,
            wall_mode: WallMode::OpenTop,
            max_particles: 10_000,
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [0.5, 0.5, 0.0],
        };
        let mut solver = SphSolver::new(params, KernelKind::WendlandC2);
        for ix in 0..4 {
            for iy in 0..4 {
                solver.push_fluid_particle([(ix as f64 + 0.5) * 0.05, (iy as f64 + 0.5) * 0.05, 0.0], [0.2, 0.0, 0.0], 310.0);
            }
        }
        solver.finalize_setup();
        solver.step_outer(0.01);

        let (w, h) = (20, 20);
        let len = w * h;
        let mut ua = vec![0.0f32; len];
        let mut ub = vec![0.0f32; len];
        let mut un = vec![0.0f32; len];
        let mut p_out = vec![0.0f32; len];
        let mut t_out = vec![0.0f32; len];
        let mut solid = vec![0u8; len];
        let mut phi = vec![0.0f32; len];
        solver.splat_plane(
            w,
            h,
            [0.0, 0.0],
            [0.025, 0.025],
            [0, 1, 2],
            0.0,
            true,
            &mut ua,
            &mut ub,
            &mut un,
            &mut p_out,
            &mut t_out,
            &mut solid,
            &mut phi,
        );
        // Inside seeded liquid region [0, 0.2] x [0, 0.2], fill fraction should be near 1, outside 0
        let inside_phi = phi[2 * w + 2];
        let outside_phi = phi[18 * w + 18];
        assert!(inside_phi > 0.7, "inside fill fraction {inside_phi}");
        assert!(outside_phi < 1e-4, "outside fill fraction {outside_phi}");
        assert!((t_out[2 * w + 2] - 310.0).abs() < 1.0);
    }

    #[test]
    fn validate_catches_unwired_sph_children_and_invalid_dx() {
        use std::collections::BTreeMap;
        let mk = |id: u32, kind: &str, name: &str, pos: [f32; 2]| Component {
            id,
            kind: kind.into(),
            name: name.into(),
            pos,
            params: BTreeMap::new(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
        };
        let mut p = Project::default();
        p.study.kind = StudyKind::Transient;
        let mut dom = mk(1, "sph_domain", "SPH1", [0.0, 0.0]);
        dom.params.insert("dx".into(), Value::Num(-0.01));
        let liq = mk(2, "sph_liquid", "Water", [0.0, 100.0]);
        p.components.push(dom);
        p.components.push(liq);

        let mut issues = Vec::new();
        validate(&p, &mut issues);
        assert!(issues.iter().any(|i| i.error && i.comp == Some(1)));
        assert!(issues.iter().any(|i| i.error && i.comp == Some(2)));

        p.components[0].params.insert("dx".into(), Value::Num(0.02));
        p.connections.push(Connection {
            a: InterfaceRef { comp: 1, interface: "objects".into() },
            b: InterfaceRef { comp: 2, interface: "domain".into() },
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        });
        issues.clear();
        validate(&p, &mut issues);
        assert!(!issues.iter().any(|i| i.error), "unexpected errors: {issues:?}");
    }
}

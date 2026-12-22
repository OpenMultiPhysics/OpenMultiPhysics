//! Runtime assembly, Chrono/Thermal two-way coupling, visualization export, and validation for SPH domains.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::assemble::{Ctx, Probe};
use crate::cfd::geom as cgeom;
use crate::cfd::viz::{
    CfdViz, DomainViz, ExtraMeta, ExtraPlane, FieldFrame, LiquidAppearance, ObjKind, ObjViz, PartFrame, PartSetViz,
    ProbeViz, QField, VolFrame, plane_axes, weld,
};
use crate::chrono::{FrameRef, Sim};
use crate::exec::run_with_budget;
use crate::geom::eval::{EvaluatedPrimitive, case_env, eval_asset_cached};
use crate::issue::Issue;
use crate::math::{euler_quat, qrot};
use crate::model::{Component, FnSpec, Project};
use crate::params::P;
use crate::sph::defs::{
    BODY_DETAIL_LEVELS, DETAIL_LEVELS, OUTPUT_DETAILS, REGION_DETAIL_LEVELS, SphBodyParams, SphDomainParams,
    SphInletParams, SphLiquidParams, SphProbeParams, fluid_props, is_sph, packing_code, resolve_body_dx, resolve_dx,
    resolve_output_grid, resolve_region_dx,
};
use crate::sph::grid::SpatialGrid;
use crate::sph::kernel::{Kernel, KernelKind};
use crate::sph::solver::{
    BodyHeatMode, EmitterShape, RheologyMode, SolverMode, SphBody, SphEmitter, SphParams, SphSolver, WallMode,
    ortho_basis,
};
use crate::thermal_net::Runtime as ThermalRt;

#[inline]
fn hash_unit(seed: u64, ia: isize, ib: isize, ic: isize, salt: u64) -> f64 {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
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
            let sb = if dim3 { (if (ic & 1) == 0 { -0.25 } else { 0.25 }) * dx } else { 0.0 };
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

/// Akinci et al. (2012, ACM TOG 31(4)) boundary volume normalization for single-layer surface shells:
/// `ψ_b = ρ₀ / Σ_{b'} W(||x_b - x_{b'}||, h)`, clamped to `[0.1 · mass_b, max(6.0 · mass_b, 2.5 · fluid_mass)]`.
///
/// Applied strictly to true single-layer surface shells (`boundary_layers == 1` or open/zero-volume
/// fallback surfaces). Multi-layer volumetric shells use exact geometric volume mass `ρ₀ · Δx_b^d`
/// to avoid the +10–20% outer-face over-pressurization caused by half-space kernel sums.
fn normalize_akinci_boundary(
    samples: &mut [([f64; 3], f64)],
    kern: &Kernel,
    dim3: bool,
    rho0: f64,
    mass_b: f64,
    fluid_mass: f64,
) {
    if samples.is_empty() {
        return;
    }
    let pts: Vec<[f64; 3]> = samples.iter().map(|&(p, _)| p).collect();
    let mut grid = SpatialGrid::new();
    grid.build(&pts, kern.r_sup, dim3);
    let psi_lo = 0.1 * mass_b;
    let psi_hi = (6.0 * mass_b).max(2.5 * fluid_mass);
    run_with_budget(|| {
        samples.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let q = pts[i];
            let mut w_sum = 0.0;
            grid.for_each_neighbor(&pts, q, kern.r_sup2, |_, _, r2| {
                w_sum += kern.w(r2.sqrt());
            });
            slot.1 = (rho0 / w_sum.max(1e-12)).clamp(psi_lo, psi_hi);
        });
    });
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
    if dim3 { w } else { [w[axes[0]], w[axes[1]], 0.0] }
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

/// Handedness sign of `(axes[0], axes[1], axes[2])`: `+1` for right-handed `x–y` (`z` normal)
/// and `y–z` (`x` normal), `-1` for `x–z` (`e_x × e_z = -e_y`).
#[inline]
fn plane_handedness(axes: [usize; 3]) -> f64 {
    if axes[2] == 1 { -1.0 } else { 1.0 }
}

fn torque_world_from_solver(t: [f64; 3], dim3: bool, axes: [usize; 3], depth_n: f64) -> [f64; 3] {
    if dim3 {
        t
    } else {
        let mut w = [0.0; 3];
        w[axes[2]] = plane_handedness(axes) * t[2] * depth_n;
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

/// Spatial acceleration grids for fast point-in-mesh (+X ray parity) and bounded
/// point-to-surface distance queries on closed or open triangle meshes.
struct TriAccel {
    tris: Vec<cgeom::Tri>,
    aabbs: Vec<([f64; 3], [f64; 3])>,
    normals: Vec<[f64; 3]>,
    lo: [f64; 3],
    hi: [f64; 3],
    // 2D (y, z) uniform grid for +X ray parity (Möller–Trumbore).
    ny_ray: usize,
    nz_ray: usize,
    inv_dy_ray: f64,
    inv_dz_ray: f64,
    ray_offsets: Vec<u32>,
    ray_tris: Vec<u32>,
    // 3D uniform grid for bounded point-to-surface distance queries within `pad`.
    nx_3d: usize,
    ny_3d: usize,
    nz_3d: usize,
    inv_cell_3d: [f64; 3],
    grid_offsets: Vec<u32>,
    grid_tris: Vec<u32>,
}

impl TriAccel {
    fn build(tris: Vec<cgeom::Tri>) -> Self {
        if tris.is_empty() {
            return Self {
                tris,
                aabbs: Vec::new(),
                normals: Vec::new(),
                lo: [f64::INFINITY; 3],
                hi: [f64::NEG_INFINITY; 3],
                ny_ray: 0,
                nz_ray: 0,
                inv_dy_ray: 0.0,
                inv_dz_ray: 0.0,
                ray_offsets: Vec::new(),
                ray_tris: Vec::new(),
                nx_3d: 0,
                ny_3d: 0,
                nz_3d: 0,
                inv_cell_3d: [0.0; 3],
                grid_offsets: Vec::new(),
                grid_tris: Vec::new(),
            };
        }
        let (aabbs, lo, hi) = tri_aabbs(&tris);
        let normals: Vec<[f64; 3]> = tris
            .iter()
            .map(|&[a, b, c]| {
                let n = cgeom::cross(cgeom::sub(b, a), cgeom::sub(c, a));
                let len = vec_norm(n);
                if len > 1e-18 { cgeom::scale(n, 1.0 / len) } else { [0.0; 3] }
            })
            .collect();

        let spans = [(hi[0] - lo[0]).max(1e-9), (hi[1] - lo[1]).max(1e-9), (hi[2] - lo[2]).max(1e-9)];
        let t_f = tris.len().max(1) as f64;

        // 1) 2D (y, z) uniform grid for +X ray parity queries
        let (ny_ray, nz_ray) = if tris.len() <= 32 {
            (1usize, 1usize)
        } else {
            let cell_yz = ((spans[1] * spans[2]) / (0.5 * t_f)).sqrt().max(1e-9);
            (
                (spans[1] / cell_yz).ceil().clamp(1.0, 96.0) as usize,
                (spans[2] / cell_yz).ceil().clamp(1.0, 96.0) as usize,
            )
        };
        let inv_dy_ray = ny_ray as f64 / spans[1];
        let inv_dz_ray = nz_ray as f64 / spans[2];
        let eps_ray = 1e-6;
        let ray_range = |tlo: [f64; 3], thi: [f64; 3]| -> (usize, usize, usize, usize) {
            let iy0 =
                (((tlo[1] - eps_ray - lo[1]) * inv_dy_ray).floor() as isize).clamp(0, ny_ray as isize - 1) as usize;
            let iy1 =
                (((thi[1] + eps_ray - lo[1]) * inv_dy_ray).floor() as isize).clamp(0, ny_ray as isize - 1) as usize;
            let iz0 =
                (((tlo[2] - eps_ray - lo[2]) * inv_dz_ray).floor() as isize).clamp(0, nz_ray as isize - 1) as usize;
            let iz1 =
                (((thi[2] + eps_ray - lo[2]) * inv_dz_ray).floor() as isize).clamp(0, nz_ray as isize - 1) as usize;
            (iy0, iy1, iz0, iz1)
        };
        let n_ray_cells = ny_ray * nz_ray;
        let mut ray_counts = vec![0u32; n_ray_cells];
        for &(tlo, thi) in &aabbs {
            let (iy0, iy1, iz0, iz1) = ray_range(tlo, thi);
            for iy in iy0..=iy1 {
                for iz in iz0..=iz1 {
                    ray_counts[iy * nz_ray + iz] += 1;
                }
            }
        }
        let mut ray_offsets = vec![0u32; n_ray_cells + 1];
        let mut acc = 0u32;
        for c in 0..n_ray_cells {
            ray_offsets[c] = acc;
            acc += ray_counts[c];
            ray_counts[c] = ray_offsets[c];
        }
        ray_offsets[n_ray_cells] = acc;
        let mut ray_tris = vec![0u32; acc as usize];
        for (idx, &(tlo, thi)) in aabbs.iter().enumerate() {
            let (iy0, iy1, iz0, iz1) = ray_range(tlo, thi);
            for iy in iy0..=iy1 {
                for iz in iz0..=iz1 {
                    let cell = iy * nz_ray + iz;
                    let dst = ray_counts[cell] as usize;
                    ray_counts[cell] = (dst + 1) as u32;
                    ray_tris[dst] = idx as u32;
                }
            }
        }

        // 2) 3D uniform grid for bounded surface distance queries
        let (mut nx_3d, mut ny_3d, mut nz_3d) = if tris.len() <= 32 {
            (1usize, 1usize, 1usize)
        } else {
            let max_s = spans[0].max(spans[1]).max(spans[2]);
            let vol = spans[0].max(1e-3 * max_s) * spans[1].max(1e-3 * max_s) * spans[2].max(1e-3 * max_s);
            let h0 = (vol / (0.5 * t_f)).cbrt().max(max_s / 48.0).max(1e-9);
            let mut nx = (spans[0] / h0).ceil().clamp(1.0, 48.0) as usize;
            let mut ny = (spans[1] / h0).ceil().clamp(1.0, 48.0) as usize;
            let mut nz = (spans[2] / h0).ceil().clamp(1.0, 48.0) as usize;
            while nx * ny * nz > 32_768 {
                if nx >= ny && nx >= nz {
                    nx = (nx / 2).max(1);
                } else if ny >= nz {
                    ny = (ny / 2).max(1);
                } else {
                    nz = (nz / 2).max(1);
                }
            }
            (nx, ny, nz)
        };
        let mut inv_cell_3d = [nx_3d as f64 / spans[0], ny_3d as f64 / spans[1], nz_3d as f64 / spans[2]];
        let mut total_refs: usize = 0;
        for &(tlo, thi) in &aabbs {
            let ix0 = (((tlo[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let ix1 = (((thi[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let iy0 = (((tlo[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iy1 = (((thi[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iz0 = (((tlo[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            let iz1 = (((thi[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            total_refs = total_refs.saturating_add((ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1));
        }
        if total_refs > 16_000_000 {
            nx_3d = 1;
            ny_3d = 1;
            nz_3d = 1;
            inv_cell_3d = [1.0 / spans[0], 1.0 / spans[1], 1.0 / spans[2]];
        }
        let n_3d_cells = nx_3d * ny_3d * nz_3d;
        let mut grid_counts = vec![0u32; n_3d_cells];
        for &(tlo, thi) in &aabbs {
            let ix0 = (((tlo[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let ix1 = (((thi[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let iy0 = (((tlo[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iy1 = (((thi[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iz0 = (((tlo[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            let iz1 = (((thi[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    let row = (ix * ny_3d + iy) * nz_3d;
                    for iz in iz0..=iz1 {
                        grid_counts[row + iz] += 1;
                    }
                }
            }
        }
        let mut grid_offsets = vec![0u32; n_3d_cells + 1];
        let mut gacc = 0u32;
        for c in 0..n_3d_cells {
            grid_offsets[c] = gacc;
            gacc += grid_counts[c];
            grid_counts[c] = grid_offsets[c];
        }
        grid_offsets[n_3d_cells] = gacc;
        let mut grid_tris = vec![0u32; gacc as usize];
        for (idx, &(tlo, thi)) in aabbs.iter().enumerate() {
            let ix0 = (((tlo[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let ix1 = (((thi[0] - lo[0]) * inv_cell_3d[0]).floor() as isize).clamp(0, nx_3d as isize - 1) as usize;
            let iy0 = (((tlo[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iy1 = (((thi[1] - lo[1]) * inv_cell_3d[1]).floor() as isize).clamp(0, ny_3d as isize - 1) as usize;
            let iz0 = (((tlo[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            let iz1 = (((thi[2] - lo[2]) * inv_cell_3d[2]).floor() as isize).clamp(0, nz_3d as isize - 1) as usize;
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    let row = (ix * ny_3d + iy) * nz_3d;
                    for iz in iz0..=iz1 {
                        let cell = row + iz;
                        let dst = grid_counts[cell] as usize;
                        grid_counts[cell] = (dst + 1) as u32;
                        grid_tris[dst] = idx as u32;
                    }
                }
            }
        }

        Self {
            tris,
            aabbs,
            normals,
            lo,
            hi,
            ny_ray,
            nz_ray,
            inv_dy_ray,
            inv_dz_ray,
            ray_offsets,
            ray_tris,
            nx_3d,
            ny_3d,
            nz_3d,
            inv_cell_3d,
            grid_offsets,
            grid_tris,
        }
    }

    /// Signed point-in-closed-triangle-mesh test via accelerated +X ray parity (Möller–Trumbore).
    fn contains(&self, p: [f64; 3]) -> bool {
        if self.tris.is_empty()
            || p[0] < self.lo[0]
            || p[0] > self.hi[0]
            || p[1] < self.lo[1]
            || p[1] > self.hi[1]
            || p[2] < self.lo[2]
            || p[2] > self.hi[2]
        {
            return false;
        }
        let eps = 1e-11;
        // Slight deterministic perturbation avoids grazing edges/vertices cleanly.
        let py = p[1] + 1.13e-7;
        let pz = p[2] + 1.71e-7;
        let iy = (((py - self.lo[1]) * self.inv_dy_ray).floor() as isize).clamp(0, self.ny_ray as isize - 1) as usize;
        let iz = (((pz - self.lo[2]) * self.inv_dz_ray).floor() as isize).clamp(0, self.nz_ray as isize - 1) as usize;
        let cell = iy * self.nz_ray + iz;
        let start = self.ray_offsets[cell] as usize;
        let end = self.ray_offsets[cell + 1] as usize;
        let mut hits = 0usize;
        for &idx_u32 in &self.ray_tris[start..end] {
            let idx = idx_u32 as usize;
            let (tlo, thi) = self.aabbs[idx];
            if thi[0] < p[0] || py < tlo[1] || py > thi[1] || pz < tlo[2] || pz > thi[2] {
                continue;
            }
            let [v0, v1, v2] = self.tris[idx];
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

    /// Returns `true` if `p` lies within distance `r` of any triangle (optionally skipping
    /// triangles whose unit normal is nearly aligned with `skip_normal_axis`, e.g. 2D extrusion end caps).
    fn is_within_dist(&self, p: [f64; 3], r: f64, skip_normal_axis: Option<usize>) -> bool {
        if self.tris.is_empty()
            || p[0] < self.lo[0] - r
            || p[0] > self.hi[0] + r
            || p[1] < self.lo[1] - r
            || p[1] > self.hi[1] + r
            || p[2] < self.lo[2] - r
            || p[2] > self.hi[2] + r
        {
            return false;
        }
        let ix0 = (((p[0] - r - self.lo[0]) * self.inv_cell_3d[0]).floor() as isize).clamp(0, self.nx_3d as isize - 1)
            as usize;
        let ix1 = (((p[0] + r - self.lo[0]) * self.inv_cell_3d[0]).floor() as isize).clamp(0, self.nx_3d as isize - 1)
            as usize;
        let iy0 = (((p[1] - r - self.lo[1]) * self.inv_cell_3d[1]).floor() as isize).clamp(0, self.ny_3d as isize - 1)
            as usize;
        let iy1 = (((p[1] + r - self.lo[1]) * self.inv_cell_3d[1]).floor() as isize).clamp(0, self.ny_3d as isize - 1)
            as usize;
        let iz0 = (((p[2] - r - self.lo[2]) * self.inv_cell_3d[2]).floor() as isize).clamp(0, self.nz_3d as isize - 1)
            as usize;
        let iz1 = (((p[2] + r - self.lo[2]) * self.inv_cell_3d[2]).floor() as isize).clamp(0, self.nz_3d as isize - 1)
            as usize;
        let r2 = r * r;
        for ix in ix0..=ix1 {
            for iy in iy0..=iy1 {
                let row = (ix * self.ny_3d + iy) * self.nz_3d;
                for iz in iz0..=iz1 {
                    let cell = row + iz;
                    let start = self.grid_offsets[cell] as usize;
                    let end = self.grid_offsets[cell + 1] as usize;
                    for &t_idx_u32 in &self.grid_tris[start..end] {
                        let t_idx = t_idx_u32 as usize;
                        if let Some(ax) = skip_normal_axis
                            && self.normals[t_idx][ax].abs() > 0.9
                        {
                            continue;
                        }
                        let (tlo, thi) = self.aabbs[t_idx];
                        if p[0] < tlo[0] - r
                            || p[0] > thi[0] + r
                            || p[1] < tlo[1] - r
                            || p[1] > thi[1] + r
                            || p[2] < tlo[2] - r
                            || p[2] > thi[2] + r
                        {
                            continue;
                        }
                        if point_tri_dist2(p, self.tris[t_idx]) <= r2 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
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

/// Squared distance from 2D point `(px, py)` to segment `[a, b]`.
#[inline]
fn point_seg_dist2_2d(px: f64, py: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let apx = px - a[0];
    let apy = py - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-24 { ((apx * abx + apy * aby) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let dx = apx - t * abx;
    let dy = apy - t * aby;
    dx * dx + dy * dy
}

/// Squared distance from 2D point `(px, py)` to the boundary of a set of closed 2D polygons.
fn point_polys_dist2_2d(px: f64, py: f64, polys: &[Vec<[f64; 2]>]) -> f64 {
    let mut best = f64::INFINITY;
    for poly in polys {
        let n = poly.len();
        if n < 2 {
            continue;
        }
        let mut j = n - 1;
        for i in 0..n {
            best = best.min(point_seg_dist2_2d(px, py, poly[j], poly[i]));
            j = i;
        }
    }
    best
}

/// Extrude a 2D polygon along `axes[2]` with coordinates `(axes[0], axes[1])`.
fn extrude_in_plane(poly: &[[f64; 2]], thick: f64, axes: [usize; 3]) -> Vec<cgeom::Tri> {
    let raw = cgeom::extrude(poly, thick);
    if axes == [0, 1, 2] {
        return raw;
    }
    let map_v = |v: [f64; 3]| -> [f64; 3] {
        let mut p = [0.0; 3];
        p[axes[0]] = v[0];
        p[axes[1]] = v[1];
        p[axes[2]] = v[2];
        p
    };
    raw.into_iter().map(|[a, b, c]| [map_v(a), map_v(b), map_v(c)]).collect()
}

enum VolumeShape {
    Mesh(TriAccel),
    Poly2d { polys: Vec<Vec<[f64; 2]>>, lo: [f64; 3], hi: [f64; 3] },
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
            [cgeom::add(offset, qrot(q, a)), cgeom::add(offset, qrot(q, b)), cgeom::add(offset, qrot(q, c))]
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
    let asset = project.geometry(asset_id).ok_or_else(|| format!("Geometry asset {asset_id} not found"))?;
    let env = case_env(&project.cases, case);
    if let Ok(Some(prim)) = asset.single_primitive(&env) {
        match prim {
            EvaluatedPrimitive::Box { center, size, rot_deg } => {
                let tris = translate_rot_tris(&cgeom::box_mesh(size), center, rot_deg);
                return Ok((VolumeShape::Mesh(TriAccel::build(tris.clone())), tris));
            }
            EvaluatedPrimitive::Sphere { center, radius } => {
                let tris = translate_rot_tris(&cgeom::sphere_mesh(radius, 24), center, [0.0; 3]);
                return Ok((VolumeShape::Mesh(TriAccel::build(tris.clone())), tris));
            }
            EvaluatedPrimitive::Cylinder { a, b, radius } => {
                let d = cgeom::sub(b, a);
                let len = vec_norm(d).max(1e-9);
                let mid = cgeom::scale(cgeom::add(a, b), 0.5);
                let dir = cgeom::scale(d, 1.0 / len);
                let q = cgeom::q_from_z(dir);
                let tris: Vec<cgeom::Tri> = cgeom::cylinder_mesh(radius, len, 28)
                    .into_iter()
                    .map(|[v0, v1, v2]| {
                        [cgeom::add(mid, qrot(q, v0)), cgeom::add(mid, qrot(q, v1)), cgeom::add(mid, qrot(q, v2))]
                    })
                    .collect();
                return Ok((VolumeShape::Mesh(TriAccel::build(tris.clone())), tris));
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
                let tris = extrude_in_plane(&corners, 0.05, axes);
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
                let tris = extrude_in_plane(&poly, 0.05, axes);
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
        return Ok((VolumeShape::Mesh(TriAccel::build(tris.clone())), tris));
    }
    if !dim3 && let Some(g2) = out.geom2d.as_ref() {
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
                tris.extend(extrude_in_plane(&p2, 0.05, axes));
                polys.push(p2);
            }
        }
        if !polys.is_empty() {
            lo[2] = 0.0;
            hi[2] = 0.0;
            return Ok((VolumeShape::Poly2d { polys, lo, hi }, tris));
        }
    }
    Err(format!("Geometry asset '{}' contains no solid or surface mesh for SPH", asset.name))
}

fn shape_contains(shape: &VolumeShape, p_world: [f64; 3], axes: [usize; 3]) -> bool {
    match shape {
        VolumeShape::Mesh(accel) => accel.contains(p_world),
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

enum LocalSolidShape {
    Mesh3d { accel: TriAccel },
    Poly2d { polys: Vec<Vec<[f64; 2]>>, lo: [f64; 2], hi: [f64; 2] },
    MeshSlice2d { accel: TriAccel, mid_n: f64, axes: [usize; 3] },
}

struct SolidCuller {
    shape: LocalSolidShape,
    pos_s: [f64; 3],
    q_inv: [f64; 4],
    dim3: bool,
}

impl SolidCuller {
    fn contains(&self, p_s: [f64; 3]) -> bool {
        let rel =
            [p_s[0] - self.pos_s[0], p_s[1] - self.pos_s[1], if self.dim3 { p_s[2] - self.pos_s[2] } else { 0.0 }];
        let lp = qrot(self.q_inv, rel);
        match &self.shape {
            LocalSolidShape::Mesh3d { accel } => accel.contains(lp),
            LocalSolidShape::Poly2d { polys, lo, hi } => {
                lp[0] >= lo[0]
                    && lp[0] <= hi[0]
                    && lp[1] >= lo[1]
                    && lp[1] <= hi[1]
                    && polys.iter().any(|poly| point_in_poly_2d(lp[0], lp[1], poly))
            }
            LocalSolidShape::MeshSlice2d { accel, mid_n, axes } => {
                let mut p3 = [0.0; 3];
                p3[axes[0]] = lp[0];
                p3[axes[1]] = lp[1];
                p3[axes[2]] = *mid_n;
                accel.contains(p3)
            }
        }
    }
}

/// Sample an inward `layers`-thick dummy-particle shell inside a closed triangle mesh or 2D polygon
/// on a body-fitted midpoint lattice so boundary particles sit exactly `0.5 * dx_a` inside the
/// geometric faces and carry exact local cell mass `rho0 * prod(dx_a)` (falling back to single-layer
/// surface sampling for open/zero-volume meshes).
/// Returns `(samples, is_surface_shell, closed_solid_shape)` where `is_surface_shell` is `true` for
/// true single-layer shells (`layers == 1` or surface fallback) that require Akinci normalization,
/// and `closed_solid_shape` is `Some(...)` for closed volumetric solids so fluid strictly inside the
/// body interior can be culled regardless of shell thickness.
fn sample_body_local_particles(
    tris: &[cgeom::Tri],
    poly2d: Option<&[Vec<[f64; 2]>]>,
    dx: f64,
    layers: usize,
    dim3: bool,
    axes: [usize; 3],
    rho0: f64,
    mass: f64,
) -> (Vec<([f64; 3], f64)>, bool, Option<LocalSolidShape>) {
    if tris.is_empty() && poly2d.is_none_or(|p| p.is_empty()) {
        return (Vec::new(), false, None);
    }
    let clamped_layers = layers.clamp(1, 8);
    let shell_r = (clamped_layers as f64) * dx;
    let shell_r2 = shell_r * shell_r;
    let mut pts: Vec<([f64; 3], f64)> = Vec::new();
    let mut solid_shape: Option<LocalSolidShape> = None;

    if dim3 {
        let accel = TriAccel::build(tris.to_vec());
        let lo = accel.lo;
        let hi = accel.hi;
        let sx = hi[0] - lo[0];
        let sy = hi[1] - lo[1];
        let sz = hi[2] - lo[2];
        if sx >= 0.25 * dx && sy >= 0.25 * dx && sz >= 0.25 * dx {
            let nx = (sx / dx - 1e-6).ceil().max(1.0) as isize;
            let ny = (sy / dx - 1e-6).ceil().max(1.0) as isize;
            let nz = (sz / dx - 1e-6).ceil().max(1.0) as isize;
            if nx.saturating_mul(ny).saturating_mul(nz) <= 4_000_000 {
                let dx_x = sx / (nx as f64);
                let dx_y = sy / (ny as f64);
                let dx_z = sz / (nz as f64);
                let vol_cell = dx_x * dx_y * dx_z;
                let mass_cell = rho0 * vol_cell;
                let x0 = lo[0] + 0.5 * dx_x;
                let y0 = lo[1] + 0.5 * dx_y;
                let z0 = lo[2] + 0.5 * dx_z;
                pts = run_with_budget(|| {
                    (0..nx)
                        .into_par_iter()
                        .flat_map(|ix| {
                            let x = x0 + (ix as f64) * dx_x;
                            let mut slice = Vec::new();
                            for iy in 0..ny {
                                let y = y0 + (iy as f64) * dx_y;
                                for iz in 0..nz {
                                    let z = z0 + (iz as f64) * dx_z;
                                    let p = [x, y, z];
                                    if accel.is_within_dist(p, shell_r, None) && accel.contains(p) {
                                        slice.push((p, mass_cell));
                                    }
                                }
                            }
                            slice
                        })
                        .collect()
                });
                if !pts.is_empty() {
                    let fully_filled = 0.5 * sx.min(sy).min(sz) <= shell_r - 1e-9;
                    if fully_filled {
                        let v_exact = cgeom::volume_centroid(tris).0;
                        let v_samp = (pts.len() as f64) * vol_cell;
                        if v_exact > 1e-18 && v_samp > 1e-18 {
                            let scale = (v_exact / v_samp).clamp(0.85, 1.15);
                            for slot in &mut pts {
                                slot.1 *= scale;
                            }
                        }
                    }
                    solid_shape = Some(LocalSolidShape::Mesh3d { accel });
                }
            }
        }
    } else if let Some(polys) = poly2d.filter(|p| !p.is_empty()) {
        let mut alo = f64::INFINITY;
        let mut ahi = f64::NEG_INFINITY;
        let mut blo = f64::INFINITY;
        let mut bhi = f64::NEG_INFINITY;
        for poly in polys {
            for &[u, v] in poly {
                alo = alo.min(u);
                ahi = ahi.max(u);
                blo = blo.min(v);
                bhi = bhi.max(v);
            }
        }
        if alo.is_finite() && blo.is_finite() {
            let sa = ahi - alo;
            let sb = bhi - blo;
            if sa >= 0.25 * dx && sb >= 0.25 * dx {
                let na = (sa / dx - 1e-6).ceil().max(1.0) as isize;
                let nb = (sb / dx - 1e-6).ceil().max(1.0) as isize;
                if na.saturating_mul(nb) <= 1_000_000 {
                    let dx_a = sa / (na as f64);
                    let dx_b = sb / (nb as f64);
                    let area_cell = dx_a * dx_b;
                    let mass_cell = rho0 * area_cell;
                    let a0 = alo + 0.5 * dx_a;
                    let b0 = blo + 0.5 * dx_b;
                    pts = run_with_budget(|| {
                        (0..na)
                            .into_par_iter()
                            .flat_map(|ia| {
                                let pa = a0 + (ia as f64) * dx_a;
                                let mut col = Vec::new();
                                for ib in 0..nb {
                                    let pb = b0 + (ib as f64) * dx_b;
                                    if point_polys_dist2_2d(pa, pb, polys) <= shell_r2
                                        && polys.iter().any(|poly| point_in_poly_2d(pa, pb, poly))
                                    {
                                        col.push(([pa, pb, 0.0], mass_cell));
                                    }
                                }
                                col
                            })
                            .collect()
                    });
                    if !pts.is_empty() {
                        let fully_filled = 0.5 * sa.min(sb) <= shell_r - 1e-9;
                        if fully_filled && polys.len() == 1 {
                            let a_exact = cgeom::poly_area_perimeter(&polys[0]).0;
                            let a_samp = (pts.len() as f64) * area_cell;
                            if a_exact > 1e-18 && a_samp > 1e-18 {
                                let scale = (a_exact / a_samp).clamp(0.85, 1.15);
                                for slot in &mut pts {
                                    slot.1 *= scale;
                                }
                            }
                        }
                        solid_shape =
                            Some(LocalSolidShape::Poly2d { polys: polys.to_vec(), lo: [alo, blo], hi: [ahi, bhi] });
                    }
                }
            }
        }
    } else {
        // 2D cross-section of a 3D mesh at plane mid-normal coordinate, skipping extrusion end caps.
        let accel = TriAccel::build(tris.to_vec());
        let lo = accel.lo;
        let hi = accel.hi;
        let mid_n = 0.5 * (lo[axes[2]] + hi[axes[2]]);
        let sa = hi[axes[0]] - lo[axes[0]];
        let sb = hi[axes[1]] - lo[axes[1]];
        if sa >= 0.25 * dx && sb >= 0.25 * dx {
            let na = (sa / dx - 1e-6).ceil().max(1.0) as isize;
            let nb = (sb / dx - 1e-6).ceil().max(1.0) as isize;
            if na.saturating_mul(nb) <= 1_000_000 {
                let dx_a = sa / (na as f64);
                let dx_b = sb / (nb as f64);
                let mass_cell = rho0 * dx_a * dx_b;
                let a0 = lo[axes[0]] + 0.5 * dx_a;
                let b0 = lo[axes[1]] + 0.5 * dx_b;
                pts = run_with_budget(|| {
                    (0..na)
                        .into_par_iter()
                        .flat_map(|ia| {
                            let pa = a0 + (ia as f64) * dx_a;
                            let mut col = Vec::new();
                            for ib in 0..nb {
                                let pb = b0 + (ib as f64) * dx_b;
                                let mut p = [0.0; 3];
                                p[axes[0]] = pa;
                                p[axes[1]] = pb;
                                p[axes[2]] = mid_n;
                                if accel.is_within_dist(p, shell_r, Some(axes[2])) && accel.contains(p) {
                                    col.push(([pa, pb, 0.0], mass_cell));
                                }
                            }
                            col
                        })
                        .collect()
                });
                if !pts.is_empty() {
                    solid_shape = Some(LocalSolidShape::MeshSlice2d { accel, mid_n, axes });
                }
            }
        }
    }

    // Fallback for thin/open surfaces with zero enclosed volume: sample surface triangles directly
    if pts.is_empty() {
        let mut raw = Vec::new();
        let has_side_2d = !dim3
            && tris.iter().any(|&[a, b, c]| {
                let n = cgeom::cross(cgeom::sub(b, a), cgeom::sub(c, a));
                let len = vec_norm(n);
                len > 1e-18 && (n[axes[2]] / len).abs() <= 0.9
            });
        for &[a, b, c] in tris {
            if has_side_2d {
                let n = cgeom::cross(cgeom::sub(b, a), cgeom::sub(c, a));
                let len = vec_norm(n);
                if len > 1e-18 && (n[axes[2]] / len).abs() > 0.9 {
                    continue;
                }
            }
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
                pts.push((p, mass));
            }
        }
        return (pts, true, None);
    }
    (pts, clamped_layers == 1, solid_shape)
}

struct BodyLink {
    body_idx: usize,
    chrono_body: Option<i32>,
    loads_fns: Option<[i32; 6]>,
    heat_ext: Option<usize>,
    t_wall_fn: FnSpec,
    initial_pos: [f64; 3],
    initial_quat: [f64; 4],
    cached_pos: [f64; 3],
    cached_quat: [f64; 4],
    body_mass: f64,
    body_inertia: f64,
    added_mass: f64,
    added_inertia: f64,
    has_app: bool,
    f_app: [f64; 3],
    t_app: [f64; 3],
    heat_sph_cum: f64,
    heat_last_th_t: f64,
    heat_acc_e: f64,
    heat_acc_g_dt: f64,
    heat_acc_t_dt: f64,
    heat_acc_dt: f64,
    heat_debt: f64,
    ch_start: usize,
}

struct EmitterLink {
    comp_id: u32,
    em_idx: usize,
    speed_fn: FnSpec,
    temp_fn: FnSpec,
    liquid: bool,
    area_phys: f64,
    p_amb: f64,
    probe_pos_s: [f64; 3],
}

struct ProbeLink {
    _comp: String,
    _id: u32,
    _pos_world: [f64; 3],
    pos_solver: [f64; 3],
    radius_scale: f64,
    ch_start: usize,
}

/// Default cap on stored 3D SPH volume frames per domain (overridable via `OMP_SPH_MAX_VOL_FRAMES`).
const DEFAULT_SPH_MAX_VOL_FRAMES: usize = 60;
/// Default byte budget for stored 3D SPH volume frames per domain (256 MiB) so coarse or fine
/// voxel grids (e.g. 160^3 at ~45 MB/frame) cannot exhaust RAM during long transient runs.
const DEFAULT_SPH_VOL_BUDGET_BYTES: usize = 256 * 1024 * 1024;
/// Environment variable overriding the per-domain SPH 3D volume frame cap (`0` = unlimited).
const SPH_MAX_VOL_FRAMES_ENV: &str = "OMP_SPH_MAX_VOL_FRAMES";

fn sph_vol_grid_dims(dim3: bool, size: [f64; 3], vol_cells: usize) -> [usize; 3] {
    if !dim3 {
        return [0, 0, 0];
    }
    let max_s = size[0].max(size[1]).max(size[2]).max(1e-9);
    let vc = vol_cells as f64;
    [
        ((vc * size[0] / max_s).round() as usize).clamp(8, 192),
        ((vc * size[1] / max_s).round() as usize).clamp(8, 192),
        ((vc * size[2] / max_s).round() as usize).clamp(8, 192),
    ]
}

fn approx_sph_vol_bytes(n: [usize; 3], thermal: bool) -> usize {
    let vlen = n[0].saturating_mul(n[1]).saturating_mul(n[2]);
    // Quantized QFields: ux, uy, uz, p, phi (5 * u16) + optional temp (u16) + solid (u8).
    let bytes_per_voxel = if thermal { 13 } else { 11 };
    vlen.saturating_mul(bytes_per_voxel)
}

fn effective_sph_vol_cap_with(n: [usize; 3], thermal: bool, env_override: Option<usize>) -> Option<usize> {
    if n[0] == 0 || n[1] == 0 || n[2] == 0 {
        return None;
    }
    if let Some(v) = env_override {
        return if v == 0 { None } else { Some(v) };
    }
    let frame_bytes = approx_sph_vol_bytes(n, thermal).max(1);
    let by_bytes = (DEFAULT_SPH_VOL_BUDGET_BYTES / frame_bytes).max(2);
    Some(DEFAULT_SPH_MAX_VOL_FRAMES.min(by_bytes))
}

fn effective_sph_vol_cap(n: [usize; 3], thermal: bool) -> Option<usize> {
    let env_override = std::env::var(SPH_MAX_VOL_FRAMES_ENV).ok().and_then(|s| s.trim().parse::<usize>().ok());
    effective_sph_vol_cap_with(n, thermal, env_override)
}

/// Decimates stored 3D SPH volume payloads across `frames` by stripping `vol` from odd-indexed
/// volume-bearing frames until at most `max_vol_frames` remain, preserving the first and last
/// volume keyframes while leaving 2D slice planes and particle frames intact.
fn decimate_sph_vol_frames(frames: &mut [FieldFrame], max_vol_frames: usize) -> usize {
    let mut vol_idx: Vec<usize> = frames.iter().enumerate().filter_map(|(i, f)| f.vol.is_some().then_some(i)).collect();
    if vol_idx.len() <= max_vol_frames {
        return vol_idx.len();
    }
    if max_vol_frames == 0 {
        for idx in vol_idx {
            frames[idx].vol = None;
        }
        return 0;
    }
    if max_vol_frames == 1 {
        let last = *vol_idx.last().unwrap();
        for &idx in &vol_idx {
            if idx != last {
                frames[idx].vol = None;
            }
        }
        return 1;
    }
    while vol_idx.len() > max_vol_frames {
        let last_pos = vol_idx.len() - 1;
        let mut kept = Vec::with_capacity(vol_idx.len().div_ceil(2) + 1);
        for (pos, &idx) in vol_idx.iter().enumerate() {
            if pos % 2 == 0 || pos == last_pos {
                kept.push(idx);
            } else {
                frames[idx].vol = None;
            }
        }
        vol_idx = kept;
    }
    vol_idx.len()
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
    vol_frame_cap: Option<usize>,
    vol_stride: usize,
    vol_seq: usize,
    vol_stored: usize,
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
    pub(crate) mr_acc: f64,
    _t_end: f64,
    warnings: Vec<String>,
}

impl SphRt {
    /// Returns `(gpu_active, cumulative_gpu_busy_secs)` across all SPH domains.
    pub fn gpu_telemetry(&self) -> (bool, f64) {
        let mut active = false;
        let mut busy = 0.0;
        for d in &self.domains {
            if d.solver.gpu_dispatches > 0 {
                active = true;
                busy += d.solver.gpu_busy_secs;
            }
        }
        (active, busy)
    }

    pub fn build(
        cx: &mut Ctx,
        project: &Project,
        case: usize,
        mech_interfaces: &HashMap<(u32, String), FrameRef>,
        thermal: &mut Option<ThermalRt>,
    ) -> Result<Option<Self>, String> {
        let dom_comps: Vec<&Component> = project.components.iter().filter(|c| c.kind == "sph_domain").collect();
        if dom_comps.is_empty() {
            return Ok(None);
        }

        let mut rt = Self {
            domains: Vec::with_capacity(dom_comps.len()),
            out: Vec::new(),
            want_field: true,
            mr_acc: 0.0,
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
            let dp = SphDomainParams::try_read(&p)?;
            let dim3 = dp.dim.starts_with("3D");
            let plane_str = dp.plane;
            let normal_axis = if plane_str.starts_with("x–z") {
                1
            } else if plane_str.starts_with("y–z") {
                0
            } else {
                2
            };
            let (ax0, ax1) = plane_axes(normal_axis);
            let axes = [ax0, ax1, normal_axis];

            let wall_str = dp.wall_mode;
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
            let mut center = dp.center;
            let mut size = dp.size;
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
                dp.detail
            };
            let particles_across = dp.particles_across;
            let explicit_dx = dp.dx;
            let size_plane = if dim3 { size } else { [size[axes[0]], size[axes[1]], size[axes[2]]] };
            let dx_dom = resolve_dx(&detail_str, dim3, size_plane, particles_across, explicit_dx);

            let h_ratio = dp.h_ratio.clamp(1.05, 2.0);
            let boundary_layers = dp.boundary_layers.clamp(1, 4) as isize;
            let dfsph_tol = dp.dfsph_tol.clamp(1e-6, 1e-2);

            let kernel = if dp.kernel.starts_with("Cubic") { KernelKind::CubicSpline } else { KernelKind::WendlandC2 };
            let solver_mode = if dp.solver.contains("WCSPH") { SolverMode::DeltaWcsph } else { SolverMode::Dfsph };

            let fluid_name = dp.fluid;
            let (mut rho0, mut nu, mut k_th, mut cp, mut beta_th, _def_sigma, _def_t0) = fluid_props(&fluid_name);
            if fluid_name == "Custom" {
                rho0 = dp.rho.max(1.0);
                nu = dp.nu.max(0.0);
                k_th = dp.k.max(0.0);
                cp = dp.cp.max(1.0);
                beta_th = dp.beta;
            }
            let sigma = dp.surface_tension.max(0.0);
            let contact_angle = dp.contact_angle.clamp(0.0, 180.0);
            let thermal_on = dp.thermal;
            let t0 = dp.t0.max(1.0);
            let buoyancy = dp.buoyancy;
            let use_grav = dp.gravity;
            let g_world = if use_grav { project.study.gravity } else { [0.0; 3] };

            let rheology = if dp.rheology.starts_with("Carreau") {
                RheologyMode::CarreauYasuda {
                    nu0: dp.cy_nu0.max(1e-8),
                    nu_inf: dp.cy_nu_inf.max(1e-8),
                    lambda: dp.cy_lambda.max(0.0),
                    n: dp.cy_n.max(0.05),
                    a: dp.cy_a.max(0.1),
                }
            } else {
                RheologyMode::Newtonian
            };

            let c0 = dp.c0.max(0.0);
            let delta_sph = dp.delta_sph.max(0.0);
            let xsph = dp.xsph.clamp(0.0, 0.5);
            let alpha_visc = dp.alpha_visc.max(0.0);
            let cfl = dp.cfl.clamp(0.05, 0.9);
            let output_detail = if !dcomp.params.contains_key("output_detail")
                && (dcomp.params.contains_key("frame_px") || dcomp.params.contains_key("vol_cells"))
            {
                OUTPUT_DETAILS[1].to_string()
            } else {
                dp.output_detail
            };
            let custom_frame_px = dp.frame_px;
            let custom_vol_cells = dp.vol_cells;
            let particle_stride = dp.particle_stride.clamp(1, 64) as usize;
            let viz_max_particles = dp.viz_max_particles.clamp(1_000, 500_000) as usize;
            let max_particles = (dp.max_particles as usize).clamp(100, 2_000_000);

            let child_ids = children_of.get(&dcomp.id).cloned().unwrap_or_default();
            let child_comps: Vec<&Component> =
                project.components.iter().filter(|c| child_ids.contains(&c.id)).collect();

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
                comp_id: u32,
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
                liquid: bool,
                p_amb: f64,
            }

            let mut prepared_liquids = Vec::new();
            for lc in child_comps.iter().filter(|c| c.kind == "sph_liquid") {
                let lp = P { comp: lc, project, case };
                let lparams = SphLiquidParams::try_read(&lp)?;
                let src = lparams.source;
                let center_l = lparams.center;
                let vel0_w = lparams.vel0;
                let vel0_s = solver_from_world(vel0_w, dim3, axes);
                let t_init = if thermal_on { lparams.t0.max(1.0) } else { t0 };
                let l_detail = if !lc.params.contains_key("detail") && lc.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    lparams.detail
                };
                let l_across = lparams.particles_across;
                let l_explicit_dx = lparams.dx;
                let packing = packing_code(&lparams.packing);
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
                    let r_raw = lparams.radius.abs().max(1e-4);
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, 2.0 * r_raw, l_across, l_explicit_dx);
                    let c_s = solver_from_world(center_l, dim3, axes);
                    (dx_l, PreparedLiquidGeom::Sphere { c_s, r_raw })
                } else if src.starts_with("Cylinder") {
                    let r_raw = lparams.radius.abs().max(1e-4);
                    let h_raw = lparams.height.abs().max(1e-4);
                    let span = (2.0 * r_raw).max(h_raw);
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, span, l_across, l_explicit_dx);
                    let c_s = solver_from_world(center_l, dim3, axes);
                    (dx_l, PreparedLiquidGeom::Cylinder { c_s, r_raw, h_raw })
                } else {
                    let sz = lparams.size;
                    let c_s = solver_from_world(center_l, dim3, axes);
                    let sz_s = if dim3 {
                        [sz[0].abs(), sz[1].abs(), sz[2].abs()]
                    } else {
                        [sz[axes[0]].abs(), sz[axes[1]].abs(), 0.0]
                    };
                    let span = if dim3 { sz_s[0].max(sz_s[1]).max(sz_s[2]) } else { sz_s[0].max(sz_s[1]) };
                    let dx_l = resolve_region_dx(&l_detail, dx_dom, dim3, span, l_across, l_explicit_dx);
                    (dx_l, PreparedLiquidGeom::Box { c_s, sz_s })
                };
                prepared_liquids.push(PreparedLiquid { dx_l, vel0_s, t_init, packing, seed, geom });
            }

            let mut prepared_emitters = Vec::new();
            for ec in child_comps.iter().filter(|c| c.kind == "sph_inlet") {
                let ep = P { comp: ec, project, case };
                let eparams = SphInletParams::try_read(&ep)?;
                let pos_w = eparams.pos;
                let dir_w = eparams.dir;
                let pos_s = solver_from_world(pos_w, dim3, axes);
                let dir_s = solver_from_world(dir_w, dim3, axes);
                let (dir, tan_u, tan_v) = ortho_basis(dir_s);

                let e_detail = if !ec.params.contains_key("detail") && ec.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    eparams.detail
                };
                let e_across = eparams.particles_across;
                let e_explicit_dx = eparams.dx;
                let packing = packing_code(&eparams.packing);
                let layer_spacing = eparams.layer_spacing.clamp(0.6, 1.5);

                let is_circle = eparams.opening.starts_with("Circle");
                let (span, raw_a, raw_b, raw_r) = if is_circle {
                    let r = eparams.radius.abs().max(1e-4);
                    (2.0 * r, 0.0, 0.0, r)
                } else {
                    let sa = eparams.size_a.abs().max(1e-4);
                    let sb = eparams.size_b.abs().max(1e-4);
                    (if dim3 { sa.max(sb) } else { sa }, sa, sb, 0.0)
                };
                let dx_e = resolve_region_dx(&e_detail, dx_dom, dim3, span, e_across, e_explicit_dx);
                let liquid = crate::sph::defs::inlet_liquid_wired(project, ec.id);
                prepared_emitters.push(PreparedEmitter {
                    comp_id: ec.id,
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
                    speed_fn: eparams.speed,
                    temp_fn: eparams.temp,
                    t_start: eparams.t_start,
                    t_end: eparams.t_end,
                    max_particles: (eparams.max_particles as usize).max(1),
                    liquid,
                    p_amb: eparams.p_amb.max(1.0),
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

            // Out-of-plane depth of a 2D run (mass per unit depth is scaled by it): the physical domain depth, not the
            // widened box below, so liquid and emitted masses do not depend on the particle spacing.
            let depth_n = size[axes[2]];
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
            let mut wall_samples: Vec<([f64; 3], f64)> = Vec::new();
            match wall_mode {
                WallMode::OpenAll => {}
                WallMode::GeometryAsset => {
                    if let Some(shape) = asset_wall_shape.as_ref() {
                        let pad = boundary_layers as f64 * dx;
                        let pad2 = pad * pad;
                        let wall_mass = solver.mass;
                        if dim3 {
                            let nx = ((bounds_max[0] - bounds_min[0] + 2.0 * pad) / dx).round().max(1.0) as isize;
                            let ny = ((bounds_max[1] - bounds_min[1] + 2.0 * pad) / dx).round().max(1.0) as isize;
                            let nz = ((bounds_max[2] - bounds_min[2] + 2.0 * pad) / dx).round().max(1.0) as isize;
                            if let VolumeShape::Mesh(accel) = shape {
                                wall_samples = run_with_budget(|| {
                                    (0..nx)
                                        .into_par_iter()
                                        .flat_map(|ix| {
                                            let x = bounds_min[0] - pad + (ix as f64 + 0.5) * dx;
                                            let mut slice = Vec::new();
                                            for iy in 0..ny {
                                                let y = bounds_min[1] - pad + (iy as f64 + 0.5) * dx;
                                                for iz in 0..nz {
                                                    let z = bounds_min[2] - pad + (iz as f64 + 0.5) * dx;
                                                    let pw = [x, y, z];
                                                    // Sample wall shell everywhere within `pad` outside the container surface
                                                    // (no outer-AABB face restriction, so curved/recessed vessels are watertight).
                                                    if accel.is_within_dist(pw, pad, None) && !accel.contains(pw) {
                                                        slice.push((pw, wall_mass));
                                                    }
                                                }
                                            }
                                            slice
                                        })
                                        .collect()
                                });
                            }
                        } else {
                            let na = ((bounds_max[0] - bounds_min[0] + 2.0 * pad) / dx).round().max(1.0) as isize;
                            let nb = ((bounds_max[1] - bounds_min[1] + 2.0 * pad) / dx).round().max(1.0) as isize;
                            wall_samples = run_with_budget(|| {
                                (0..na)
                                    .into_par_iter()
                                    .flat_map(|ia| {
                                        let pa = bounds_min[0] - pad + (ia as f64 + 0.5) * dx;
                                        let mut col = Vec::new();
                                        for ib in 0..nb {
                                            let pb = bounds_min[1] - pad + (ib as f64 + 0.5) * dx;
                                            let pw = world_from_solver([pa, pb, 0.0], false, axes, plane_world);
                                            let near_surface = match shape {
                                                VolumeShape::Poly2d { polys, .. } => {
                                                    point_polys_dist2_2d(pa, pb, polys) <= pad2
                                                }
                                                VolumeShape::Mesh(accel) => {
                                                    accel.is_within_dist(pw, pad, Some(axes[2]))
                                                }
                                            };
                                            if near_surface && !shape_contains(shape, pw, axes) {
                                                col.push(([pa, pb, 0.0], wall_mass));
                                            }
                                        }
                                        col
                                    })
                                    .collect()
                            });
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
                        if best_v > 1e-9 { (best_a, g_solver[best_a] < 0.0) } else { (best_a, true) }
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
                                wall_samples.push((p_s, solver.mass));
                            }
                        }
                    }
                }
            }
            if boundary_layers == 1 && !wall_samples.is_empty() {
                normalize_akinci_boundary(&mut wall_samples, &solver.kern, dim3, rho0, solver.mass, solver.mass);
            }
            for (pw, psi) in wall_samples {
                solver.push_static_boundary(pw, psi, u32::MAX);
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
                        let seeded: Vec<[f64; 3]> = run_with_budget(|| {
                            (0..na)
                                .into_par_iter()
                                .flat_map(|ia| {
                                    let a0 = smin[0] + (ia as f64 + 0.5) * dx_l;
                                    let mut slice = Vec::new();
                                    for ib in 0..nb {
                                        let b0 = smin[1] + (ib as f64 + 0.5) * dx_l;
                                        for ic in 0..nc {
                                            let c0 = if dim3 { smin[2] + (ic as f64 + 0.5) * dx_l } else { 0.0 };
                                            let sh = packing_shift(packing, seed, ia, ib, ic, dx_l, dim3);
                                            let p_s = [a0 + sh[0], b0 + sh[1], if dim3 { c0 + sh[2] } else { 0.0 }];
                                            let pw = world_from_solver(p_s, dim3, axes, plane_world);
                                            if shape_contains(shape, pw, axes) {
                                                slice.push(p_s);
                                            }
                                        }
                                    }
                                    slice
                                })
                                .collect()
                        });
                        for p_s in seeded {
                            solver.push_fluid_particle_with_mass(p_s, vel0_s, t_init, mass_l);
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
                        let dx_a = sz_s[0] / na as f64;
                        let dx_b = sz_s[1] / nb as f64;
                        let dx_c = if dim3 { sz_s[2] / nc as f64 } else { 1.0 };
                        let mass_box = if dim3 { rho0 * dx_a * dx_b * dx_c } else { rho0 * dx_a * dx_b };
                        let a_lo = c_s[0] - 0.5 * sz_s[0];
                        let a_hi = c_s[0] + 0.5 * sz_s[0];
                        let b_lo = c_s[1] - 0.5 * sz_s[1];
                        let b_hi = c_s[1] + 0.5 * sz_s[1];
                        let c_lo = c_s[2] - 0.5 * sz_s[2];
                        let c_hi = c_s[2] + 0.5 * sz_s[2];
                        for ia in 0..na {
                            let a0 = a_lo + (ia as f64 + 0.5) * dx_a;
                            for ib in 0..nb {
                                let b0 = b_lo + (ib as f64 + 0.5) * dx_b;
                                for ic in 0..nc {
                                    let c0 = if dim3 { c_lo + (ic as f64 + 0.5) * dx_c } else { 0.0 };
                                    let sh = packing_shift(packing, seed, ia, ib, ic, dx_l, dim3);
                                    let a = (a0 + sh[0]).clamp(a_lo, a_hi);
                                    let b = (b0 + sh[1]).clamp(b_lo, b_hi);
                                    let c = if dim3 { (c0 + sh[2]).clamp(c_lo, c_hi) } else { 0.0 };
                                    solver.push_fluid_particle_with_mass([a, b, c], vel0_s, t_init, mass_box);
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
                    EmitterShape::Rect { size_a: pe.raw_a.max(dx_e), size_b: pe.raw_b.max(dx_e) }
                };
                let eff_area_s = if pe.is_circle {
                    let r = pe.raw_r.max(0.5 * dx_e);
                    if dim3 { std::f64::consts::PI * r * r } else { 2.0 * r }
                } else {
                    let sa = pe.raw_a.max(dx_e);
                    let sb = pe.raw_b.max(dx_e);
                    if dim3 { sa * sb } else { sa }
                };
                let area_phys = if dim3 { eff_area_s } else { eff_area_s * depth_n };
                let probe_pos_s = [
                    pe.pos_s[0] + dx_e * pe.dir[0],
                    pe.pos_s[1] + dx_e * pe.dir[1],
                    if dim3 { pe.pos_s[2] + dx_e * pe.dir[2] } else { 0.0 },
                ];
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
                    speed: if pe.liquid { 0.0 } else { pe.speed_fn.eval(0.0).max(0.0) },
                    temp: if thermal_on { pe.temp_fn.eval(0.0).max(1.0) } else { t0 },
                    t_start: pe.t_start,
                    t_end: pe.t_end,
                    max_particles: pe.max_particles,
                    emitted: 0,
                    phase: dx_e * pe.layer_spacing,
                    layer_count: 0,
                });
                emitter_links.push(EmitterLink {
                    comp_id: pe.comp_id,
                    em_idx,
                    speed_fn: pe.speed_fn,
                    temp_fn: pe.temp_fn,
                    liquid: pe.liquid,
                    area_phys,
                    p_amb: pe.p_amb,
                    probe_pos_s,
                });
            }

            // 3) Build coupled rigid bodies (static bodies before moving bodies so n_static_b stays contiguous)
            let mut body_links = Vec::new();
            let mut shapes = Vec::new();
            let mut solid_cullers: Vec<SolidCuller> = Vec::new();
            let mut body_comps: Vec<(&Component, Option<i32>)> = child_comps
                .iter()
                .filter(|c| c.kind == "sph_body")
                .map(|bc| {
                    let cb =
                        mech_interfaces.get(&(bc.id, "body".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
                    (*bc, cb)
                })
                .collect();
            body_comps.sort_by_key(|(_, cb)| cb.is_some());

            for (bc, chrono_body) in body_comps {
                let bp = P { comp: bc, project, case };
                let bparams = SphBodyParams::try_read(&bp)?;
                let src = bparams.source;
                let loads = bparams.loads && chrono_body.is_some();
                let heat_mode =
                    if bparams.heat.starts_with("Resolved") { BodyHeatMode::Resolved } else { BodyHeatMode::Adiabatic };
                let t_wall_fn = bparams.t_wall;
                let h_wall = bparams.h_wall.max(0.0);
                let adhesion = bparams.adhesion.max(0.0);
                let b_detail = if !bc.params.contains_key("detail") && bc.params.contains_key("surface_detail") {
                    BODY_DETAIL_LEVELS[4].to_string()
                } else if !bc.params.contains_key("detail") && bc.params.contains_key("dx") {
                    BODY_DETAIL_LEVELS[5].to_string()
                } else {
                    bparams.detail
                };
                let b_factor = bparams.surface_detail;
                let b_explicit_dx = bparams.dx;
                let dx_b = resolve_body_dx(&b_detail, dx, b_factor, b_explicit_dx);
                let b_layers = bparams.boundary_layers.clamp(1, 4) as usize;
                let mass_b = if dim3 { rho0 * dx_b * dx_b * dx_b } else { rho0 * dx_b * dx_b };

                let heat_ext = if heat_mode == BodyHeatMode::Resolved {
                    if let Some(th) = thermal.as_mut() { th.ext_attach(bc.id, "heat")? } else { None }
                } else {
                    None
                };

                let mut local_poly2d: Option<Vec<Vec<[f64; 2]>>> = None;
                let (pos_w, quat_w, vel_w, omega_w, local_tris): (
                    [f64; 3],
                    [f64; 4],
                    [f64; 3],
                    [f64; 3],
                    Vec<cgeom::Tri>,
                ) = if src.starts_with("Geometry")
                    && let Some(gref) = bc.geom.as_ref()
                {
                    let (shape, mut tris) = extract_asset_shape(project, case, gref.asset_id, dim3, axes)?;
                    let mut poly2d = match shape {
                        VolumeShape::Poly2d { polys, .. } => Some(polys),
                        VolumeShape::Mesh(_) => None,
                    };
                    let (vol_m, vc_m) = cgeom::volume_centroid(&tris);
                    let (_, glo, ghi) = tri_aabbs(&tris);
                    let c_mesh = if vol_m > 1e-18 {
                        vc_m
                    } else if glo[0].is_finite() {
                        [0.5 * (glo[0] + ghi[0]), 0.5 * (glo[1] + ghi[1]), 0.5 * (glo[2] + ghi[2])]
                    } else {
                        [0.0; 3]
                    };
                    if let Some(b) = chrono_body {
                        let s = cx.sim.body_get(b);
                        let b_pos = [s[0], s[1], s[2]];
                        let b_quat = [s[3], s[4], s[5], s[6]];
                        // If the asset was authored in world coordinates near the Chrono body pose
                        // rather than body-local coordinates around the origin, transform vertices
                        // cleanly into the Chrono body's local frame so torque lever arms stay exact.
                        if vec_norm(b_pos) > 1e-6 && vec_norm(cgeom::sub(c_mesh, b_pos)) < vec_norm(c_mesh) {
                            let qb_inv = qconj(b_quat);
                            for tri in &mut tris {
                                for v in tri.iter_mut() {
                                    *v = qrot(qb_inv, cgeom::sub(*v, b_pos));
                                }
                            }
                            if let Some(polys) = poly2d.as_mut() {
                                let (bp2, bq2) = project_pose_to_2d(b_pos, b_quat, axes);
                                let q2_inv = qconj(bq2);
                                for poly in polys.iter_mut() {
                                    for pt in poly.iter_mut() {
                                        let lp = qrot(q2_inv, [pt[0] - bp2[0], pt[1] - bp2[1], 0.0]);
                                        *pt = [lp[0], lp[1]];
                                    }
                                }
                            }
                        }
                        local_poly2d = poly2d;
                        (b_pos, b_quat, [s[7], s[8], s[9]], [s[10], s[11], s[12]], tris)
                    } else {
                        // Unwired Geometry asset: use world-positioned asset coordinates directly
                        // without double-translating/rotating by `pos`/`rot`. Shift vertices by
                        // `-c_mesh` into local frame and set `pos_w = c_mesh` for accurate torques.
                        for tri in &mut tris {
                            for v in tri.iter_mut() {
                                *v = cgeom::sub(*v, c_mesh);
                            }
                        }
                        let mut pos_asset = c_mesh;
                        if let Some(polys) = poly2d.as_mut() {
                            for poly in polys.iter_mut() {
                                for pt in poly.iter_mut() {
                                    pt[0] -= c_mesh[axes[0]];
                                    pt[1] -= c_mesh[axes[1]];
                                }
                            }
                            pos_asset[axes[2]] = plane_world;
                        }
                        local_poly2d = poly2d;
                        (pos_asset, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], tris)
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
                        let r = bparams.radius.max(dx_b);
                        cgeom::sphere_mesh(r, 20)
                    } else {
                        tris
                    };
                    ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], [s[7], s[8], s[9]], [s[10], s[11], s[12]], tris)
                } else {
                    let shape = bparams.shape;
                    let tris = if shape == "Box" {
                        cgeom::box_mesh(bparams.size)
                    } else if shape == "Cylinder" {
                        cgeom::cylinder_mesh(bparams.radius.max(dx_b), bparams.height.max(dx_b), 24)
                    } else {
                        cgeom::sphere_mesh(bparams.radius.max(dx_b), 20)
                    };
                    (bparams.pos, euler_quat(bparams.rot), [0.0; 3], [0.0; 3], tris)
                };

                let (pos_s, quat_s) = if dim3 { (pos_w, quat_w) } else { project_pose_to_2d(pos_w, quat_w, axes) };
                let vel_s = solver_from_world(vel_w, dim3, axes);
                let omega_s = if dim3 { omega_w } else { [0.0, 0.0, plane_handedness(axes) * omega_w[axes[2]]] };
                // Multi-layer volumetric bodies (`b_layers >= 2`) expand inward shell thickness to
                // cover kernel support `R = 2h` and keep exact geometric volume mass `rho0 * dx_b^d`
                // without half-space Akinci division. True single-layer shells (`b_layers == 1` or
                // open thin surfaces) apply Akinci surface normalization.
                let eff_layers =
                    if b_layers >= 2 { b_layers.max((solver.kern.r_sup / dx_b).ceil() as usize).min(8) } else { 1 };
                let (mut local_samples, is_surface_shell, solid_shape) = sample_body_local_particles(
                    &local_tris,
                    local_poly2d.as_deref(),
                    dx_b,
                    eff_layers,
                    dim3,
                    axes,
                    rho0,
                    mass_b,
                );
                if let Some(shape) = solid_shape {
                    solid_cullers.push(SolidCuller { shape, pos_s, q_inv: qconj(quat_s), dim3 });
                }
                if is_surface_shell {
                    normalize_akinci_boundary(&mut local_samples, &solver.kern, dim3, rho0, mass_b, solver.mass);
                }
                let body_idx = solver.bodies.len();
                let b_start = solver.b_pos.len();
                let is_static = chrono_body.is_none();
                for (lp_s, psi) in local_samples {
                    if is_static {
                        let rl = qrot(quat_s, lp_s);
                        let wp = [pos_s[0] + rl[0], pos_s[1] + rl[1], if dim3 { pos_s[2] + rl[2] } else { 0.0 }];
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
                    wall_conductance_avg: 0.0,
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

                // Rigid-body mass, planar/3D rotational inertia scale, and displaced-fluid
                // translational added mass & rotational added inertia for Causin et al. (2005)
                // partitioned FSI stabilization of light bodies.
                let body_mass = chrono_body.map_or(0.0, |b| cx.sim.body_get_ext(b)[10].max(0.0));
                let (_, blo, bhi) = tri_aabbs(&local_tris);
                let (body_inertia, added_mass, added_inertia) = if dim3 {
                    let (dx_s, dy_s, dz_s) = if blo[0].is_finite() {
                        (
                            (bhi[0] - blo[0]).abs().max(dx_b),
                            (bhi[1] - blo[1]).abs().max(dx_b),
                            (bhi[2] - blo[2]).abs().max(dx_b),
                        )
                    } else {
                        (dx_b, dx_b, dx_b)
                    };
                    let i_geom = (dx_s * dx_s + dy_s * dy_s + dz_s * dz_s) / 18.0;
                    let vol = cgeom::volume_centroid(&local_tris).0;
                    let m_disp = if vol > 1e-18 { rho0 * vol } else { rho0 * dx_s * dy_s * dz_s };
                    (body_mass * i_geom, 0.65 * m_disp, 0.25 * m_disp * i_geom)
                } else {
                    let (d0, d1, area_2d) = if let Some(polys) = local_poly2d.as_ref() {
                        let mut alo = f64::INFINITY;
                        let mut ahi = f64::NEG_INFINITY;
                        let mut blo2 = f64::INFINITY;
                        let mut bhi2 = f64::NEG_INFINITY;
                        let mut area = 0.0;
                        for poly in polys {
                            area += cgeom::poly_area_perimeter(poly).0;
                            for &[u, v] in poly {
                                alo = alo.min(u);
                                ahi = ahi.max(u);
                                blo2 = blo2.min(v);
                                bhi2 = bhi2.max(v);
                            }
                        }
                        let d0 = if alo.is_finite() { (ahi - alo).abs().max(dx_b) } else { dx_b };
                        let d1 = if blo2.is_finite() { (bhi2 - blo2).abs().max(dx_b) } else { dx_b };
                        (d0, d1, area.max(0.0))
                    } else {
                        let d0 = if blo[0].is_finite() { (bhi[axes[0]] - blo[axes[0]]).abs().max(dx_b) } else { dx_b };
                        let d1 = if blo[0].is_finite() { (bhi[axes[1]] - blo[axes[1]]).abs().max(dx_b) } else { dx_b };
                        let vol = cgeom::volume_centroid(&local_tris).0;
                        let thick =
                            if blo[0].is_finite() { (bhi[axes[2]] - blo[axes[2]]).abs().max(1e-6) } else { 0.05 };
                        (d0, d1, (vol / thick).max(0.0))
                    };
                    let i_geom = (d0 * d0 + d1 * d1) / 12.0;
                    let m_disp = rho0 * area_2d * depth_n;
                    (body_mass * i_geom, 0.75 * m_disp, 0.30 * m_disp * i_geom)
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
                    cached_pos: pos_w,
                    cached_quat: quat_w,
                    body_mass,
                    body_inertia,
                    added_mass,
                    added_inertia,
                    has_app: false,
                    f_app: [0.0; 3],
                    t_app: [0.0; 3],
                    heat_sph_cum: 0.0,
                    heat_last_th_t: 0.0,
                    heat_acc_e: 0.0,
                    heat_acc_g_dt: 0.0,
                    heat_acc_t_dt: 0.0,
                    heat_acc_dt: 0.0,
                    heat_debt: 0.0,
                    ch_start,
                });
            }

            solver.finalize_setup();
            // Cull any fluid particles strictly inside closed volumetric solid interiors first
            // (prevents trapped fluid inside hollow boundary shells at fine dx), then remove
            // remaining particle-level overlaps symmetrically at 0.60 * dx_min.
            if !solid_cullers.is_empty() {
                solver.remove_fluid_if(|p_s| solid_cullers.iter().any(|sc| sc.contains(p_s)));
            }
            solver.remove_fluid_overlapping_boundaries(0.60 * solver.dx_min.min(dx));

            // 4) Register flow probes
            let mut probe_links = Vec::new();
            let mut probes2 = Vec::new();
            let mut probes3 = Vec::new();
            for pc in child_comps.iter().filter(|c| c.kind == "sph_probe") {
                let pp = P { comp: pc, project, case };
                let pparams = SphProbeParams::try_read(&pp)?;
                let pos_w = pparams.pos;
                let pos_s = solver_from_world(pos_w, dim3, axes);
                let radius_scale = pparams.radius_scale.clamp(0.5, 3.0);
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
            let init_mass = solver.total_mass() * if dim3 { 1.0 } else { depth_n };
            {
                let idx = rt.out.len();
                rt.out.push(init_mass);
                cx.ch(&dcomp.name, "liquid mass", "kg", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(init_mass / rho0.max(1e-12));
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
            {
                let idx = rt.out.len();
                rt.out.push(solver.density_error());
                cx.ch(&dcomp.name, "density error", "-", Probe::Sph(idx));
            }
            {
                let idx = rt.out.len();
                rt.out.push(solver.drained_mass * if dim3 { 1.0 } else { depth_n });
                cx.ch(&dcomp.name, "drained mass", "kg", Probe::Sph(idx));
            }
            let init_com = world_from_solver(solver.center_of_mass(), dim3, axes, plane_world);
            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                let idx = rt.out.len();
                rt.out.push(init_com[k]);
                cx.ch(&dcomp.name, &format!("center of mass {ax}"), "m", Probe::Sph(idx));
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

            let vol_n = sph_vol_grid_dims(dim3, size, vol_cells);
            let vol_frame_cap = effective_sph_vol_cap(vol_n, thermal_on);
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
                vol_frame_cap,
                vol_stride: 1,
                vol_seq: 0,
                vol_stored: 0,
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

    /// Whether any SPH domain has an inlet wired on its `liquid` hydraulic network interface.
    pub fn has_liquid_inlets(&self) -> bool {
        self.domains.iter().any(|d| d.emitter_links.iter().any(|el| el.liquid))
    }

    /// Gather phase of an SPH macro step: snapshots Chrono body kinematics and thermal wall temperatures
    /// at `t0` and updates emitter targets without mutating `sim` or `thermal`. Returns `want_field`.
    pub(crate) fn prepare_step(&mut self, sim: &mut Sim, thermal: Option<&ThermalRt>, t0: f64, dt: f64) -> bool {
        self.prepare_step_with_hyd(sim, thermal, None, t0, dt)
    }

    /// Gather phase with optional hydraulic network coupling feeding `sph_inlet.liquid`.
    pub(crate) fn prepare_step_with_hyd(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&ThermalRt>,
        hyd: Option<&crate::hyd::link::HydRt>,
        t0: f64,
        dt: f64,
    ) -> bool {
        let field = std::mem::take(&mut self.want_field);
        let t_mid = t0 + 0.5 * dt;

        for d in &mut self.domains {
            let hand = plane_handedness(d.axes);
            // Update body kinematics and thermal wall temperatures from Chrono & ThermalNet
            for bl in &mut d.body_links {
                if let Some(b) = bl.chrono_body {
                    let s = sim.body_get(b);
                    let pos_w = [s[0], s[1], s[2]];
                    let quat_w = [s[3], s[4], s[5], s[6]];
                    let vel_w = [s[7], s[8], s[9]];
                    let omg_w = [s[10], s[11], s[12]];
                    bl.cached_pos = pos_w;
                    bl.cached_quat = quat_w;
                    let (pos_s, quat_s) =
                        if d.dim3 { (pos_w, quat_w) } else { project_pose_to_2d(pos_w, quat_w, d.axes) };
                    let vel_s = solver_from_world(vel_w, d.dim3, d.axes);
                    let omg_s = if d.dim3 { omg_w } else { [0.0, 0.0, hand * omg_w[d.axes[2]]] };
                    d.solver.update_body_kinematics(bl.body_idx, pos_s, quat_s, vel_s, omg_s);
                }
                let tw = if let (Some(th), Some(ei)) = (thermal, bl.heat_ext) {
                    th.ext_temp(ei)
                } else {
                    bl.t_wall_fn.eval(t_mid)
                };
                if let Some(b) = d.solver.bodies.get_mut(bl.body_idx) {
                    b.t_wall = tw.max(1.0);
                }
            }

            // Update emitter inflow velocities & temperatures
            let rho0 = d.solver.p.rho0.max(1e-12);
            for el in &d.emitter_links {
                if let Some(em) = d.solver.emitters.get_mut(el.em_idx) {
                    if el.liquid
                        && let Some(h) = hyd
                        && let Some((mdot_hyd, _q_vol, t_flow, _rho_hyd, _cp_hyd)) = h.liquid_inlet_flow(el.comp_id)
                    {
                        let mdot = mdot_hyd.max(0.0);
                        em.speed = (mdot / (rho0 * el.area_phys.max(1e-12))).max(0.0);
                        em.temp = if d.thermal { t_flow.max(1.0) } else { d.solver.p.t0 };
                    } else {
                        em.speed = el.speed_fn.eval(t_mid).max(0.0);
                        em.temp = if d.thermal { el.temp_fn.eval(t_mid).max(1.0) } else { d.solver.p.t0 };
                    }
                }
            }
        }
        field
    }

    /// Pure-Rust SPH particle solve phase across all domains under the active CPU thread budget.
    /// Touches no Chrono FFI or ThermalNet state so it may overlap with disjoint Wave-A domains.
    pub(crate) fn solve_step(&mut self, dt: f64) {
        run_with_budget(|| {
            for d in &mut self.domains {
                d.solver.step_outer(dt);
            }
        });
    }

    /// Scatter phase of an SPH macro step: writes stabilized FSI wrenches to Chrono, Robin heat exchange
    /// to ThermalNet, channel samples, and optional visualization field frames.
    pub(crate) fn finish_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut ThermalRt>,
        t0: f64,
        dt: f64,
        field: bool,
    ) {
        self.finish_step_with_hyd(sim, thermal, None, t0, dt, field);
    }

    pub(crate) fn finish_step_with_hyd(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut ThermalRt>,
        mut hyd: Option<&mut crate::hyd::link::HydRt>,
        t0: f64,
        dt: f64,
        field: bool,
    ) {
        for d in &mut self.domains {
            let scale_d = if d.dim3 { 1.0 } else { d.depth_n };

            // Send FSI forces & torques back to Chrono and Robin heat flux back to ThermalNet
            for bl in &mut d.body_links {
                let body_state = &d.solver.bodies[bl.body_idx];
                let fw = force_world_from_solver(body_state.force_avg, d.dim3, d.axes, d.depth_n);
                let tw = torque_world_from_solver(body_state.torque_avg, d.dim3, d.axes, d.depth_n);
                let qw = body_state.heat_to_fluid_avg * scale_d;
                let g_eff = body_state.wall_conductance_avg * scale_d;

                let (f_out, t_out) = if let Some(fns) = bl.loads_fns {
                    // Clean-room added-mass / added-inertia under-relaxation (Causin, Gerbeau &
                    // Nobile 2005: ω·(1 + m_a/m_s) < 2) with separate translational and rotational
                    // factors and exact initialization on the first step (no step-1 buoyancy drop
                    // and no velocity-opposing clipping of hydrostatic buoyancy or restoring torque).
                    let (f_stab, t_stab) = if !bl.has_app {
                        bl.has_app = true;
                        (fw, tw)
                    } else {
                        let mu_a = if bl.body_mass > 1e-12 { bl.added_mass / bl.body_mass } else { 0.0 };
                        let mu_ar = if bl.body_inertia > 1e-12 { bl.added_inertia / bl.body_inertia } else { 0.0 };
                        let omega_f = if mu_a > 0.5 { (1.5 / (1.0 + mu_a)).clamp(0.20, 1.0) } else { 1.0 };
                        let omega_t = if mu_ar > 0.5 { (1.5 / (1.0 + mu_ar)).clamp(0.20, 1.0) } else { 1.0 };
                        let fs = if omega_f < 1.0 {
                            [
                                omega_f * fw[0] + (1.0 - omega_f) * bl.f_app[0],
                                omega_f * fw[1] + (1.0 - omega_f) * bl.f_app[1],
                                omega_f * fw[2] + (1.0 - omega_f) * bl.f_app[2],
                            ]
                        } else {
                            fw
                        };
                        let ts = if omega_t < 1.0 {
                            [
                                omega_t * tw[0] + (1.0 - omega_t) * bl.t_app[0],
                                omega_t * tw[1] + (1.0 - omega_t) * bl.t_app[1],
                                omega_t * tw[2] + (1.0 - omega_t) * bl.t_app[2],
                            ]
                        } else {
                            tw
                        };
                        (fs, ts)
                    };
                    bl.f_app = f_stab;
                    bl.t_app = t_stab;
                    let fl = qrot(qconj(bl.cached_quat), f_stab);
                    let tl = qrot(qconj(bl.cached_quat), t_stab);
                    for k in 0..3 {
                        sim.function_set_const(fns[k], fl[k]);
                        sim.function_set_const(fns[3 + k], tl[k]);
                    }
                    (f_stab, t_stab)
                } else {
                    (fw, tw)
                };

                // Robin SPH–ThermalNet boundary coupling with exact multi-rate energy accumulation
                // and unpaid-debt conservation:
                //   Q_node(T) = q_bar + g_bar·(T − T_w,bar) + debt / Δt_win
                //             = g_bar·(T − (T_w,bar − q_bar / g_bar)) + debt / Δt_win
                if let (Some(th), Some(ei)) = (thermal.as_deref_mut(), bl.heat_ext) {
                    let (e_th_cum, t_th_cum, _) = th.ext_energy(ei);
                    if t_th_cum > bl.heat_last_th_t + 1e-15 {
                        bl.heat_debt = bl.heat_sph_cum - e_th_cum;
                        bl.heat_acc_e = 0.0;
                        bl.heat_acc_g_dt = 0.0;
                        bl.heat_acc_t_dt = 0.0;
                        bl.heat_acc_dt = 0.0;
                        bl.heat_last_th_t = t_th_cum;
                    }
                    if dt > 0.0 {
                        bl.heat_sph_cum += qw * dt;
                        bl.heat_acc_e += qw * dt;
                        bl.heat_acc_g_dt += g_eff * dt;
                        bl.heat_acc_t_dt += body_state.t_wall * dt;
                        bl.heat_acc_dt += dt;
                    }
                    let dt_win = bl.heat_acc_dt.max(1e-30);
                    let q_bar = bl.heat_acc_e / dt_win;
                    let g_bar = bl.heat_acc_g_dt / dt_win;
                    let tw_bar = bl.heat_acc_t_dt / dt_win;
                    let cap = th.ext_capacity(ei);
                    // Bound debt correction by the node's own sensible enthalpy scale so a massless
                    // or very low-heat-capacity node (C -> 0) relaxes smoothly to fluid temperature
                    // without violating the Second Law or dropping below absolute zero.
                    let raw_debt_rate = bl.heat_debt / dt_win;
                    let max_flux = if cap.is_finite() { 0.25 * cap * tw_bar.max(1.0) / dt_win } else { f64::INFINITY };
                    let debt_rate = if g_bar > 1e-12 && cap.is_finite() {
                        let stiff_scale = cap / (cap + g_bar * dt_win);
                        (raw_debt_rate * stiff_scale).clamp(-max_flux, max_flux)
                    } else {
                        raw_debt_rate.clamp(-max_flux, max_flux)
                    };
                    if cap.is_finite() && bl.heat_debt.abs() > max_flux * dt_win * 4.0 {
                        bl.heat_debt = bl.heat_debt.clamp(-max_flux * dt_win * 4.0, max_flux * dt_win * 4.0);
                    }
                    if g_bar > 1e-12 {
                        let t_eq = (tw_bar - q_bar / g_bar).clamp(1.0, 1.0e5);
                        th.ext_set(ei, g_bar, t_eq, debt_rate);
                    } else {
                        let q_tot = (q_bar + debt_rate).clamp(-max_flux, max_flux);
                        th.ext_set(ei, 0.0, tw_bar.clamp(1.0, 1.0e5), q_tot);
                    }
                }

                // Update body scalar channels (static, one-way, and two-way bodies)
                let c0 = bl.ch_start;
                self.out[c0] = f_out[0];
                self.out[c0 + 1] = f_out[1];
                self.out[c0 + 2] = f_out[2];
                self.out[c0 + 3] = t_out[0];
                self.out[c0 + 4] = t_out[1];
                self.out[c0 + 5] = t_out[2];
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
            let mass_tot = d.solver.total_mass() * scale_d;
            self.out[d0] = mass_tot;
            self.out[d0 + 1] = mass_tot / d.solver.p.rho0.max(1e-12);
            self.out[d0 + 2] = d.solver.pos.len() as f64;
            self.out[d0 + 3] = d.solver.max_speed;
            self.out[d0 + 4] = d.solver.kinetic_energy() * scale_d;
            self.out[d0 + 5] = d.solver.density_error();
            self.out[d0 + 6] = d.solver.drained_mass * scale_d;
            let com_w = world_from_solver(d.solver.center_of_mass(), d.dim3, d.axes, d.plane_world);
            self.out[d0 + 7] = com_w[0];
            self.out[d0 + 8] = com_w[1];
            self.out[d0 + 9] = com_w[2];

            // Push sampled local back-pressures at nozzle exits to connected hydraulic boundary nodes
            if let Some(h) = hyd.as_deref_mut() {
                for el in &d.emitter_links {
                    if !el.liquid {
                        continue;
                    }
                    let sample = d.solver.sample_probe_scaled(el.probe_pos_s, 1.5);
                    let p_gauge = if sample.phi > 0.15 { sample.pressure } else { 0.0 };
                    let p_back = (el.p_amb + p_gauge).max(1.0);
                    h.set_liquid_inlet_back_pressure(el.comp_id, p_back);
                }
            }

            if field {
                let poses = collect_body_poses(d);
                let fr = build_field_frame(d, t0 + dt, poses);
                push_sph_frame(d, fr);
            }
        }
    }

    pub fn step(&mut self, sim: &mut Sim, thermal: Option<&mut ThermalRt>, t0: f64, dt: f64) -> Result<(), String> {
        self.step_with_hyd(sim, thermal, None, t0, dt)
    }

    pub(crate) fn step_with_hyd(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut ThermalRt>,
        hyd: Option<&mut crate::hyd::link::HydRt>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        let field = self.prepare_step_with_hyd(sim, thermal.as_deref(), hyd.as_deref(), t0, dt);
        self.solve_step(dt);
        self.finish_step_with_hyd(sim, thermal, hyd, t0, dt, field);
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
            push_sph_frame(d, fr);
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
        let domains = self
            .domains
            .iter_mut()
            .map(|d| {
                // Ensure the final frame carries a 3D volume snapshot even when stride decimation skipped it.
                if d.dim3
                    && d.vol_frame_cap != Some(0)
                    && d.viz.frames.last().is_some_and(|f| f.vol.is_none())
                {
                    let vol = splat_sph_vol_frame(d);
                    if let Some(last) = d.viz.frames.last_mut() {
                        last.vol = Some(Box::new(vol));
                        d.vol_stored += 1;
                    }
                    if let Some(cap) = d.vol_frame_cap
                        && d.vol_stored > cap
                    {
                        d.vol_stored = decimate_sph_vol_frames(&mut d.viz.frames, cap);
                    }
                }
                std::mem::take(&mut d.viz)
            })
            .collect();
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
    /// Advances SPH fluid domains over a study step and exchanges FSI forces/torques, heat flows, and hydraulic inlets.
    pub(crate) fn sph_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(mut s) = self.domains.take_typed::<SphRt>() {
            let mut h = self.domains.take_typed::<crate::hyd::link::HydRt>();
            let r = s.step_with_hyd(
                &mut self.sim,
                self.domains.get_mut_typed::<crate::thermal_net::Runtime>(),
                h.as_deref_mut(),
                t0,
                dt,
            );
            if let Some(h) = h {
                self.domains.put_typed(h);
            }
            self.domains.put_typed(s);
            r?;
        }
        Ok(())
    }
}

fn collect_body_poses(d: &SphDom) -> Vec<[f32; 7]> {
    d.body_links
        .iter()
        .map(|bl| {
            let p = bl.cached_pos;
            let q = bl.cached_quat;
            [p[0] as f32, p[1] as f32, p[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
        })
        .collect()
}

fn splat_sph_vol_frame(d: &SphDom) -> VolFrame {
    let n = sph_vol_grid_dims(d.dim3, d.size, d.vol_cells);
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
    VolFrame {
        n,
        ux: QField::new(&ux),
        uy: QField::new(&uy),
        uz: QField::new(&uz),
        p: QField::new(&vp),
        temp: if d.thermal { QField::new(&vt) } else { QField::default() },
        solid: vsol,
        extra: vec![QField::new(&vphi)],
    }
}

fn push_sph_frame(d: &mut SphDom, fr: FieldFrame) {
    let has_vol = fr.vol.is_some();
    d.viz.frames.push(fr);
    if has_vol {
        d.vol_stored += 1;
        if let Some(cap) = d.vol_frame_cap
            && d.vol_stored > cap
        {
            d.vol_stored = decimate_sph_vol_frames(&mut d.viz.frames, cap);
            d.vol_stride = d.vol_stride.saturating_mul(2).max(2);
        }
    }
}

fn build_field_frame(d: &mut SphDom, t: f64, poses: Vec<[f32; 7]>) -> FieldFrame {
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

    let seq = d.vol_seq;
    d.vol_seq += 1;
    let want_vol = d.dim3 && (d.vol_stride <= 1 || seq % d.vol_stride == 0);
    let vol = if want_vol { Some(Box::new(splat_sph_vol_frame(d))) } else { None };

    // Refresh per-particle splash/surface indicator on demand right before frame export.
    d.solver.refresh_splash();

    // Export particle frames (honor user particle_stride and viz_max_particles cap)
    let nf = d.solver.pos.len();
    let budget_stride = if nf > d.viz_max_particles { (nf + d.viz_max_particles - 1) / d.viz_max_particles } else { 1 };
    let stride = d.particle_stride.max(1).max(budget_stride);
    let cap = (nf + stride - 1) / stride;
    let mut p_pos = Vec::with_capacity(cap);
    let mut p_vel = Vec::with_capacity(cap);
    let mut p_press = Vec::with_capacity(cap);
    let mut p_temp = if d.thermal { Vec::with_capacity(cap) } else { Vec::new() };
    let mut p_splash = Vec::with_capacity(cap);
    for idx in (0..nf).step_by(stride) {
        let pw = world_from_solver(d.solver.pos[idx], d.dim3, d.axes, d.plane_world);
        let vw = force_world_from_solver(d.solver.vel[idx], d.dim3, d.axes, 1.0);
        p_pos.push([pw[0] as f32, pw[1] as f32, pw[2] as f32]);
        p_vel.push([vw[0] as f32, vw[1] as f32, vw[2] as f32]);
        p_press.push(d.solver.pressure[idx] as f32);
        if d.thermal {
            p_temp.push(d.solver.temp[idx] as f32);
        }
        p_splash.push(d.solver.splash[idx] as f32);
    }
    let eff_dx = if stride > 1 && nf > p_pos.len() {
        (d.solver.p.dx * (nf as f64 / p_pos.len().max(1) as f64).powf(if d.dim3 { 1.0 / 3.0 } else { 0.5 })) as f32
    } else {
        0.0
    };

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
            eff_dx,
        }],
    }
}

/// Model-time validation rules for SPH components and connections.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err =
        |out: &mut Vec<Issue>, c: u32, msg: String| out.push(Issue { error: true, comp: Some(c), conn: None, msg });
    let warn =
        |out: &mut Vec<Issue>, c: u32, msg: String| out.push(Issue { error: false, comp: Some(c), conn: None, msg });

    let sph_comps: Vec<&Component> = p.components.iter().filter(|c| is_sph(&c.kind)).collect();
    if sph_comps.is_empty() {
        return;
    }
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|c| (c.a.comp == id && c.a.interface == interface) || (c.b.comp == id && c.b.interface == interface))
    };

    // Map child SPH component id -> wired parent sph_domain for cross-component checks.
    let mut parent_dom: HashMap<u32, &Component> = HashMap::new();
    for conn in &p.connections {
        let a = p.components.iter().find(|c| c.id == conn.a.comp);
        let b = p.components.iter().find(|c| c.id == conn.b.comp);
        if let (Some(ca), Some(cb)) = (a, b) {
            if ca.kind == "sph_domain" && conn.a.interface == "objects" && is_sph(&cb.kind) {
                parent_dom.insert(cb.id, ca);
            } else if cb.kind == "sph_domain" && conn.b.interface == "objects" && is_sph(&ca.kind) {
                parent_dom.insert(ca.id, cb);
            }
        }
    }
    let dom_axes = |dom: &Component| -> [usize; 3] {
        let dp = P { comp: dom, project: p, case: 0 };
        let plane_str = dp.choice("plane");
        let normal_axis = if plane_str.starts_with("x–z") {
            1
        } else if plane_str.starts_with("y–z") {
            0
        } else {
            2
        };
        let (ax0, ax1) = plane_axes(normal_axis);
        [ax0, ax1, normal_axis]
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
                        warn(
                            out,
                            c.id,
                            format!("{}: particles along longest side ({n_across}) will be clamped to 512", c.name),
                        );
                    }
                }
                if let Ok(hr) = pv.num("h_ratio") {
                    if hr <= 1.0 || hr > 2.5 {
                        err(out, c.id, format!("{}: smoothing length ratio h / Δx must lie in (1.0, 2.5]", c.name));
                    } else if !(1.05..=2.0).contains(&hr) {
                        warn(
                            out,
                            c.id,
                            format!("{}: smoothing length ratio h / Δx ({hr}) will be clamped to [1.05, 2.0]", c.name),
                        );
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
                    let axes = dom_axes(c);
                    if sz[axes[0]].abs() <= 0.0 || sz[axes[1]].abs() <= 0.0 || (dim3 && sz[axes[2]].abs() <= 0.0) {
                        err(out, c.id, format!("{}: domain box dimensions must be positive", c.name));
                    } else {
                        let explicit_dx = pv.num("dx").unwrap_or(0.025);
                        let n_across = pv.int("particles_across").unwrap_or(40) as i64;
                        let sz_plane = if dim3 { sz } else { [sz[axes[0]], sz[axes[1]], sz[axes[2]]] };
                        let dx_eff = resolve_dx(&detail_str, dim3, sz_plane, n_across, explicit_dx);
                        if dx_eff > 0.0 {
                            let n_est = if dim3 {
                                (sz[0].abs() / dx_eff) * (sz[1].abs() / dx_eff) * (sz[2].abs() / dx_eff)
                            } else {
                                (sz[axes[0]].abs() / dx_eff) * (sz[axes[1]].abs() / dx_eff)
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
                    err(
                        out,
                        c.id,
                        format!("{}: container mode 'Geometry asset' requires a bound Geometry Asset", c.name),
                    );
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
                let l_detail = if !c.params.contains_key("detail") && c.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    pv.choice("detail")
                };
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
                    warn(
                        out,
                        c.id,
                        format!(
                            "{}: 'Wired body' selected, but 'body' is not connected (using fallback shape)",
                            c.name
                        ),
                    );
                }
                let b_detail = if !c.params.contains_key("detail") && c.params.contains_key("surface_detail") {
                    BODY_DETAIL_LEVELS[4].to_string()
                } else if !c.params.contains_key("detail") && c.params.contains_key("dx") {
                    BODY_DETAIL_LEVELS[5].to_string()
                } else {
                    pv.choice("detail")
                };
                if b_detail == BODY_DETAIL_LEVELS[4]
                    && let Ok(sd) = pv.num("surface_detail")
                {
                    if sd <= 0.0 {
                        err(out, c.id, format!("{}: boundary sampling factor must be positive", c.name));
                    } else if !(0.5..=2.5).contains(&sd) {
                        warn(
                            out,
                            c.id,
                            format!("{}: boundary sampling factor ({sd}) will be clamped to [0.5, 2.5]", c.name),
                        );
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
                if let Ok(d) = pv.vec3("dir") {
                    if vec_norm(d) < 1e-12 {
                        err(out, c.id, format!("{}: inflow direction cannot be zero", c.name));
                    } else if let Some(&dom) = parent_dom.get(&c.id) {
                        let dpv = P { comp: dom, project: p, case: 0 };
                        let dim3 = dpv.choice("dim").starts_with("3D");
                        if !dim3 {
                            let axes = dom_axes(dom);
                            if d[axes[0]].hypot(d[axes[1]]) < 1e-12 {
                                err(
                                    out,
                                    c.id,
                                    format!(
                                        "{}: inflow direction is perpendicular to the 2D simulation plane (zero in-plane component)",
                                        c.name
                                    ),
                                );
                            }
                        }
                    }
                }
                if let Some(&dom) = parent_dom.get(&c.id) {
                    let dpv = P { comp: dom, project: p, case: 0 };
                    if !dpv.choice("wall_mode").starts_with("Geometry")
                        && let (Ok(pos), Ok(ctr), Ok(sz)) = (pv.vec3("pos"), dpv.vec3("center"), dpv.vec3("size"))
                    {
                        let dim3 = dpv.choice("dim").starts_with("3D");
                        let axes = dom_axes(dom);
                        let outside = if dim3 {
                            (0..3).any(|ax| {
                                let half = 0.5 * sz[ax].abs();
                                pos[ax] < ctr[ax] - half - 1e-9 || pos[ax] > ctr[ax] + half + 1e-9
                            })
                        } else {
                            [axes[0], axes[1]].into_iter().any(|ax| {
                                let half = 0.5 * sz[ax].abs();
                                pos[ax] < ctr[ax] - half - 1e-9 || pos[ax] > ctr[ax] + half + 1e-9
                            })
                        };
                        if outside {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "{}: nozzle position lies outside parent domain '{}' bounds (emitted particles will be drained immediately)",
                                    c.name, dom.name
                                ),
                            );
                        }
                    }
                }
                if let (Ok(ts), Ok(te)) = (pv.num("t_start"), pv.num("t_end"))
                    && te < ts
                {
                    err(out, c.id, format!("{}: end time t_end must be >= t_start", c.name));
                }
                let e_detail = if !c.params.contains_key("detail") && c.params.contains_key("dx") {
                    REGION_DETAIL_LEVELS[6].to_string()
                } else {
                    pv.choice("detail")
                };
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
                        warn(
                            out,
                            c.id,
                            format!("{}: streamwise emission spacing ({ls}) will be clamped to [0.6, 1.5]", c.name),
                        );
                    }
                }
                if pv.num("p_amb").unwrap_or(101_325.0) <= 0.0 {
                    err(out, c.id, format!("{}: ambient pressure p_amb must be positive", c.name));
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
                        warn(
                            out,
                            c.id,
                            format!("{}: sampling kernel scale ({rs}) will be clamped to [0.5, 3.0]", c.name),
                        );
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
                solver.push_fluid_particle(
                    [(ix as f64 + 0.5) * 0.05, (iy as f64 + 0.5) * 0.05, 0.0],
                    [0.2, 0.0, 0.0],
                    310.0,
                );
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
            cad_link: None,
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

    #[test]
    fn sph_vol_cap_bounds_large_volumes_and_decimates_preserving_endpoints() {
        // 160^3 volume (~45 MB/frame) must be capped tightly under the 256 MiB default budget.
        let cap_160 = effective_sph_vol_cap_with([160, 160, 160], false, None).unwrap();
        assert!(cap_160 >= 2 && cap_160 <= 6, "unexpected 160^3 cap: {cap_160}");
        assert!(cap_160 * approx_sph_vol_bytes([160, 160, 160], false) <= DEFAULT_SPH_VOL_BUDGET_BYTES);
        // Coarse volume hits the default 60-frame cap; explicit 0 disables the cap.
        assert_eq!(effective_sph_vol_cap_with([16, 16, 16], false, None), Some(DEFAULT_SPH_MAX_VOL_FRAMES));
        assert_eq!(effective_sph_vol_cap_with([160, 160, 160], false, Some(0)), None);
        assert_eq!(effective_sph_vol_cap_with([160, 160, 160], false, Some(12)), Some(12));

        let mut frames: Vec<FieldFrame> = (0..25)
            .map(|i| FieldFrame {
                t: i as f64,
                vol: Some(Box::new(VolFrame { n: [2, 2, 2], ..Default::default() })),
                ..Default::default()
            })
            .collect();
        let kept = decimate_sph_vol_frames(&mut frames, 8);
        assert!(kept <= 8 && kept >= 2, "kept={kept}");
        assert!(frames.first().unwrap().vol.is_some(), "first keyframe must be retained");
        assert!(frames.last().unwrap().vol.is_some(), "last keyframe must be retained");
        assert_eq!(frames.iter().filter(|f| f.vol.is_some()).count(), kept);
    }
}

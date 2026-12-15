//! Analytical and sparse-voxel 3D Signed Distance Fields (`HydroSdf`, `SparseVoxelSdf`).
//!
//! # Sign and Normal Convention (SI units)
//! - Lengths in meters `[m]`, angles in radians `[rad]`, pressure in pascals `[Pa]`.
//! - $\phi(\mathbf{x}) < 0$ strictly inside the solid, $\phi(\mathbf{x}) = 0$ on the boundary
//!   $\partial\Omega$, and $\phi(\mathbf{x}) > 0$ outside the solid.
//! - Outward unit normal $\hat{\mathbf{n}}(\mathbf{x}) = \nabla\phi(\mathbf{x}) / \|\nabla\phi(\mathbf{x})\|$
//!   points out of the solid (direction of increasing $\phi$).
//!
//! # Hydroelastic Pressure Field (Elandt et al. 2019)
//! $$p(\mathbf{x}) = E_h \, \frac{\max(0,\, -\phi(\mathbf{x}))}{d_{\mathrm{ref}}} \quad [\mathrm{Pa}]$$
//! where $E_h > 0$ [Pa] is the hydroelastic elastic modulus and $d_{\mathrm{ref}} > 0$ [m] is the
//! characteristic compliant layer thickness.
//!
//! # References
//! - Elandt, R., Drumwright, E., Sherman, M., & Ruina, A. (2019). *A pressure field model for fast,
//!   robust approximation of net contact force and moment between nominally rigid objects*. IEEE/RSJ IROS.
//! - Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013). *Robust inside-outside segmentation
//!   using generalized winding numbers*. ACM Trans. Graph. 32(4).
//! - Van Oosterom, A., & Strackee, J. (1983). *The solid angle of a plane triangle*. IEEE Trans.
//!   Biomed. Eng. 30(2), 125–126.
//! - Ericson, C. (2005). *Real-Time Collision Detection*, §5.1.5 (closest point on triangle).
//! - ISO 68-1: *ISO general purpose metric screw threads — Basic profile*.

use crate::assemble::TriSurf;
use crate::fe::geom::closest_on_tri;
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

// ------------------------------------------------------------------ 3D vector & quaternion helpers

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Fast 2D Euclidean norm avoiding libm `hypot` PLT/DYLD-stub overhead at engineering scales.
#[inline(always)]
fn hypot2(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

#[inline]
pub fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-15 {
        scale3(a, 1.0 / n)
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
pub fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let t = scale3(cross3(u, v), 2.0);
    add3(add3(v, scale3(t, q[0])), cross3(u, t))
}

#[inline]
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
pub fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-15 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Alias requested by phase specification.
pub type VoxelGrid = SparseVoxelSdf;

// ------------------------------------------------------------------ BVH + generalized winding number

#[derive(Clone, Debug)]
struct BvhNode {
    lo: [f64; 3],
    hi: [f64; 3],
    /// Inner node: right-child index (left child is `id + 1`). Leaf: offset into `order`.
    a: u32,
    /// Number of triangles in leaf, or `0` for inner node.
    n: u32,
    /// Total oriented vector area $\sum_f \frac{1}{2}(\mathbf{b}_f - \mathbf{a}_f)\times(\mathbf{c}_f - \mathbf{a}_f)$.
    area_vec: [f64; 3],
    /// Area-weighted centroid for far-field solid-angle dipole expansion.
    cen: [f64; 3],
    /// Bounding sphere radius around `cen`.
    radius: f64,
}

#[derive(Clone, Debug)]
struct TriBvh {
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
}

const BVH_LEAF: usize = 4;
const DIPOLE_BETA: f64 = 2.5;

#[inline]
pub(crate) fn box_dist2(lo: [f64; 3], hi: [f64; 3], p: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let e = (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0);
        d2 += e * e;
    }
    d2
}

/// Exact solid-angle contribution $w_f(\mathbf{p}) = \Omega_f / (4\pi)$ of one oriented triangle
/// (Van Oosterom & Strackee 1983; Jacobson et al. 2013).
#[inline]
pub fn triangle_solid_angle_wn(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let va = sub3(a, p);
    let vb = sub3(b, p);
    let vc = sub3(c, p);
    let la = norm3(va);
    let lb = norm3(vb);
    let lc = norm3(vc);
    if la < 1e-15 || lb < 1e-15 || lc < 1e-15 {
        return 0.0;
    }
    let det = dot3(va, cross3(vb, vc));
    let denom = la * lb * lc + dot3(va, vb) * lc + dot3(vb, vc) * la + dot3(vc, va) * lb;
    det.atan2(denom) / TAU
}

impl TriBvh {
    fn build(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Self {
        let n = tris.len();
        if n == 0 {
            return Self { nodes: Vec::new(), order: Vec::new() };
        }
        let mut tri_meta: Vec<([f64; 3], [f64; 3], [f64; 3], [f64; 3], f64)> = Vec::with_capacity(n);
        for t in tris {
            let va = verts[t[0] as usize];
            let vb = verts[t[1] as usize];
            let vc = verts[t[2] as usize];
            let lo = [
                va[0].min(vb[0]).min(vc[0]),
                va[1].min(vb[1]).min(vc[1]),
                va[2].min(vb[2]).min(vc[2]),
            ];
            let hi = [
                va[0].max(vb[0]).max(vc[0]),
                va[1].max(vb[1]).max(vc[1]),
                va[2].max(vb[2]).max(vc[2]),
            ];
            let nv = scale3(cross3(sub3(vb, va), sub3(vc, va)), 0.5);
            let ar = norm3(nv);
            let cen = scale3(add3(add3(va, vb), vc), 1.0 / 3.0);
            tri_meta.push((lo, hi, cen, nv, ar));
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(n / 2 + 1);
        Self::split(&mut nodes, verts, tris, &tri_meta, &mut order, 0);
        Self { nodes, order }
    }

    fn split(
        nodes: &mut Vec<BvhNode>,
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        meta: &[([f64; 3], [f64; 3], [f64; 3], [f64; 3], f64)],
        order: &mut [u32],
        offset: usize,
    ) -> usize {
        let id = nodes.len();
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut clo = [f64::INFINITY; 3];
        let mut chi = [f64::NEG_INFINITY; 3];
        let mut area_vec = [0.0; 3];
        let mut cen_num = [0.0; 3];
        let mut area_tot = 0.0;

        for &ti in order.iter() {
            let m = &meta[ti as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(m.0[k]);
                hi[k] = hi[k].max(m.1[k]);
                clo[k] = clo[k].min(m.2[k]);
                chi[k] = chi[k].max(m.2[k]);
            }
            area_vec = add3(area_vec, m.3);
            cen_num = add3(cen_num, scale3(m.2, m.4));
            area_tot += m.4;
        }
        let cen = if area_tot > 1e-18 {
            scale3(cen_num, 1.0 / area_tot)
        } else {
            scale3(add3(lo, hi), 0.5)
        };
        let mut rad2 = 0.0f64;
        for &ti in order.iter() {
            let t = tris[ti as usize];
            for vi in t {
                let d = sub3(verts[vi as usize], cen);
                rad2 = rad2.max(dot3(d, d));
            }
        }
        let radius = rad2.sqrt();

        nodes.push(BvhNode {
            lo,
            hi,
            a: offset as u32,
            n: order.len() as u32,
            area_vec,
            cen,
            radius,
        });
        if order.len() <= BVH_LEAF {
            return id;
        }
        let ext = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |x, y| {
            meta[*x as usize].2[axis]
                .partial_cmp(&meta[*y as usize].2[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.cmp(y))
        });
        let (l, r) = order.split_at_mut(mid);
        Self::split(nodes, verts, tris, meta, l, offset);
        let right = Self::split(nodes, verts, tris, meta, r, offset + mid);
        nodes[id].a = right as u32;
        nodes[id].n = 0;
        id
    }

    fn closest_dist(&self, verts: &[[f64; 3]], tris: &[[u32; 3]], p: [f64; 3]) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut best2 = f64::INFINITY;
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if box_dist2(nd.lo, nd.hi, p) >= best2 {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    let t = tris[self.order[(nd.a + k) as usize] as usize];
                    let q = closest_on_tri(
                        p,
                        verts[t[0] as usize],
                        verts[t[1] as usize],
                        verts[t[2] as usize],
                    );
                    let d = sub3(p, q);
                    let d2 = dot3(d, d);
                    if d2 < best2 {
                        best2 = d2;
                    }
                }
            } else {
                let l = id + 1;
                let r = nd.a as usize;
                let dl = box_dist2(self.nodes[l].lo, self.nodes[l].hi, p);
                let dr = box_dist2(self.nodes[r].lo, self.nodes[r].hi, p);
                let (first, second) = if dl <= dr { (l, r) } else { (r, l) };
                if sp + 2 <= stack.len() {
                    stack[sp] = second as u32;
                    stack[sp + 1] = first as u32;
                    sp += 2;
                }
            }
        }
        best2.sqrt()
    }

    /// Returns `(dist, closest_point, closest_triangle_outward_normal)` via BVH traversal.
    fn closest_point(&self, verts: &[[f64; 3]], tris: &[[u32; 3]], p: [f64; 3]) -> (f64, [f64; 3], [f64; 3]) {
        if self.nodes.is_empty() {
            return (0.0, p, [0.0, 0.0, 1.0]);
        }
        let mut best2 = f64::INFINITY;
        let mut best_q = p;
        let mut best_tri = 0u32;
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if box_dist2(nd.lo, nd.hi, p) >= best2 {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    let ti = self.order[(nd.a + k) as usize];
                    let t = tris[ti as usize];
                    let q = closest_on_tri(
                        p,
                        verts[t[0] as usize],
                        verts[t[1] as usize],
                        verts[t[2] as usize],
                    );
                    let d = sub3(p, q);
                    let d2 = dot3(d, d);
                    if d2 < best2 {
                        best2 = d2;
                        best_q = q;
                        best_tri = ti;
                    }
                }
            } else {
                let l = id + 1;
                let r = nd.a as usize;
                let dl = box_dist2(self.nodes[l].lo, self.nodes[l].hi, p);
                let dr = box_dist2(self.nodes[r].lo, self.nodes[r].hi, p);
                let (first, second) = if dl <= dr { (l, r) } else { (r, l) };
                if sp + 2 <= stack.len() {
                    stack[sp] = second as u32;
                    stack[sp + 1] = first as u32;
                    sp += 2;
                }
            }
        }
        let t = tris[best_tri as usize];
        let va = verts[t[0] as usize];
        let vb = verts[t[1] as usize];
        let vc = verts[t[2] as usize];
        let tri_n = unit3(cross3(sub3(vb, va), sub3(vc, va)));
        (best2.sqrt(), best_q, tri_n)
    }

    fn winding_number(&self, verts: &[[f64; 3]], tris: &[[u32; 3]], p: [f64; 3]) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut wn = 0.0;
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if nd.n > 0 {
                for k in 0..nd.n {
                    let t = tris[self.order[(nd.a + k) as usize] as usize];
                    wn += triangle_solid_angle_wn(
                        p,
                        verts[t[0] as usize],
                        verts[t[1] as usize],
                        verts[t[2] as usize],
                    );
                }
            } else {
                let d = sub3(nd.cen, p);
                let r = norm3(d);
                if r > DIPOLE_BETA * nd.radius && r > 1e-15 {
                    wn += dot3(d, nd.area_vec) / (2.0 * TAU * r * r * r);
                } else if sp + 2 <= stack.len() {
                    stack[sp] = nd.a;
                    stack[sp + 1] = (id + 1) as u32;
                    sp += 2;
                }
            }
        }
        wn
    }
}

// ------------------------------------------------------------------ SparseVoxelSdf (VoxelGrid)

const BRICK_CELLS: usize = 4;
const BRICK_STRIDE: usize = BRICK_CELLS + 1;
const BRICK_LEN: usize = BRICK_STRIDE * BRICK_STRIDE * BRICK_STRIDE;

#[derive(Clone, Copy, Debug, PartialEq)]
enum BrickDirEntry {
    /// Conservative 1-Lipschitz lower-bound unsigned distance `(dc - half_b_diag) as f32` (> 0).
    Exterior(f32),
    Interior,
    Data(u32),
}

/// Narrow-band brick-sparse 3D Signed Distance Field built from a closed triangle mesh.
///
/// Uses $4\times 4\times 4$ cell bricks storing $5\times 5\times 5$ corner SDF values for $O(1)$
/// cache-local trilinear $\phi(\mathbf{x})$ interpolation and exact analytical trilinear
/// gradient $\nabla\phi(\mathbf{x})$, retaining [`TriBvh`] for exact interior evaluation and
/// thin/high-aspect-ratio fallback. Also retains the boundary surface mesh for quadrature.
#[derive(Clone, Debug)]
pub struct SparseVoxelSdf {
    origin: [f64; 3],
    h: f64,
    nb: [usize; 3],
    dims: [usize; 3],
    dir: Vec<BrickDirEntry>,
    bricks: Vec<[f64; BRICK_LEN]>,
    bvh: TriBvh,
    exact_bvh: bool,
    pub(crate) lo: [f64; 3],
    pub(crate) hi: [f64; 3],
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
}

impl SparseVoxelSdf {
    /// Builds a `SparseVoxelSdf` from a `TriSurf` mesh.
    pub fn from_tri_surf(
        surf: &TriSurf,
        resolution: usize,
        band_width: Option<f64>,
    ) -> Result<Self, String> {
        let verts: Vec<[f64; 3]> = surf
            .verts
            .iter()
            .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
            .collect();
        Self::from_tri_mesh(&verts, &surf.tris, resolution, band_width)
    }

    /// Builds a `SparseVoxelSdf` from double-precision vertices and triangle indices.
    ///
    /// * `resolution`: target number of grid samples along the longest bounding-box axis (`>= 8`).
    /// * `band_width`: narrow-band half-width [m] around $\partial\Omega$. `None` uses $0.55 \times \text{diag}$
    ///   (covering the full solid interior for deep contact while leaving far exterior sparse).
    pub fn from_tri_mesh(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        resolution: usize,
        band_width: Option<f64>,
    ) -> Result<Self, String> {
        if verts.is_empty() || tris.is_empty() {
            return Err("SparseVoxelSdf requires a non-empty triangle mesh".into());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let span = ext[0].max(ext[1]).max(ext[2]).max(1e-6);
        let min_extent = ext[0].min(ext[1]).min(ext[2]).max(0.0);
        let diag = norm3(sub3(hi, lo)).max(1e-6);
        let pad_cells = 2usize;
        let res = resolution.clamp(8, 256);
        let mut h = span / (res - 2 * pad_cells).max(4) as f64;

        let bvh = TriBvh::build(verts, tris);

        // Guard thin/high-aspect-ratio meshes against vanishing in coarse voxels: tighten
        // resolution up to 96 if sufficient, else evaluate exact signed distance via TriBvh.
        let mut exact_bvh = false;
        if min_extent < 2.5 * h {
            if min_extent > 1e-9 {
                let req_res = ((2.5 * span / min_extent).ceil() as usize + 2 * pad_cells).clamp(res, 96);
                let h_tight = span / (req_res - 2 * pad_cells).max(4) as f64;
                if min_extent >= 2.5 * h_tight {
                    h = h_tight;
                } else {
                    exact_bvh = true;
                }
            } else {
                exact_bvh = true;
            }
        }

        if exact_bvh {
            return Ok(Self {
                origin: lo,
                h,
                nb: [0; 3],
                dims: [0; 3],
                dir: Vec::new(),
                bricks: Vec::new(),
                bvh,
                exact_bvh: true,
                lo,
                hi,
                verts: verts.to_vec(),
                tris: tris.to_vec(),
            });
        }

        let origin = [
            lo[0] - (pad_cells as f64) * h,
            lo[1] - (pad_cells as f64) * h,
            lo[2] - (pad_cells as f64) * h,
        ];

        let mut nb = [1usize; 3];
        let mut dims = [0usize; 3];
        for k in 0..3 {
            let cells = ((hi[k] - origin[k]) / h).ceil() as usize + pad_cells;
            nb[k] = cells.div_ceil(BRICK_CELLS).max(1);
            dims[k] = nb[k] * BRICK_CELLS + 1;
        }
        let band = band_width.unwrap_or(0.55 * diag).max(2.0 * h);

        let half_b_diag = 0.5 * (3.0f64).sqrt() * (BRICK_CELLS as f64) * h;

        let n_bricks = nb[0] * nb[1] * nb[2];
        let brick_coords: Vec<(usize, usize, usize)> = (0..n_bricks)
            .map(|idx| {
                let bx = idx / (nb[1] * nb[2]);
                let rem = idx % (nb[1] * nb[2]);
                let by = rem / nb[2];
                let bz = rem % nb[2];
                (bx, by, bz)
            })
            .collect();

        // Parallel evaluation of narrow-band bricks using BVH + generalized winding numbers
        let results: Vec<Result<[f64; BRICK_LEN], Option<f32>>> = brick_coords
            .par_iter()
            .map(|&(bx, by, bz)| {
                let pc = [
                    origin[0] + ((bx * BRICK_CELLS) as f64 + 0.5 * BRICK_CELLS as f64) * h,
                    origin[1] + ((by * BRICK_CELLS) as f64 + 0.5 * BRICK_CELLS as f64) * h,
                    origin[2] + ((bz * BRICK_CELLS) as f64 + 0.5 * BRICK_CELLS as f64) * h,
                ];
                let dc = bvh.closest_dist(verts, tris, pc);
                if dc > half_b_diag + band {
                    let inside = bvh.winding_number(verts, tris, pc) >= 0.5;
                    if inside {
                        return Err(None);
                    }
                    // Shrink by 1e-6 so f32 rounding remains a strict 1-Lipschitz lower bound.
                    let lb = ((dc - half_b_diag) * (1.0 - 1e-6)).max(0.0) as f32;
                    return Err(Some(lb));
                }
                let mut arr = [0.0f64; BRICK_LEN];
                for li in 0..BRICK_STRIDE {
                    let gx = origin[0] + ((bx * BRICK_CELLS + li) as f64) * h;
                    for lj in 0..BRICK_STRIDE {
                        let gy = origin[1] + ((by * BRICK_CELLS + lj) as f64) * h;
                        for lk in 0..BRICK_STRIDE {
                            let gz = origin[2] + ((bz * BRICK_CELLS + lk) as f64) * h;
                            let p = [gx, gy, gz];
                            let d = bvh.closest_dist(verts, tris, p);
                            let inside = bvh.winding_number(verts, tris, p) >= 0.5;
                            arr[(li * BRICK_STRIDE + lj) * BRICK_STRIDE + lk] =
                                if inside { -d } else { d };
                        }
                    }
                }
                Ok(arr)
            })
            .collect();

        let mut dir = Vec::with_capacity(n_bricks);
        let mut bricks = Vec::new();
        for res_b in results {
            match res_b {
                Ok(arr) => {
                    let id = bricks.len() as u32;
                    bricks.push(arr);
                    dir.push(BrickDirEntry::Data(id));
                }
                Err(None) => dir.push(BrickDirEntry::Interior),
                Err(Some(lb)) => dir.push(BrickDirEntry::Exterior(lb)),
            }
        }

        Ok(Self {
            origin,
            h,
            nb,
            dims,
            dir,
            bricks,
            bvh,
            exact_bvh: false,
            lo,
            hi,
            verts: verts.to_vec(),
            tris: tris.to_vec(),
        })
    }

    #[inline]
    fn grid_coords(&self, p: [f64; 3]) -> ([usize; 3], [f64; 3], [f64; 3], f64) {
        let mut uc = [0.0; 3];
        let mut idx = [0usize; 3];
        let mut s = [0.0; 3];
        let mut p_clamped = [0.0; 3];

        for k in 0..3 {
            let u = (p[k] - self.origin[k]) / self.h;
            let max_u = (self.dims[k] - 1) as f64 - 1e-9;
            uc[k] = u.clamp(0.0, max_u);
            idx[k] = (uc[k] as usize).min(self.dims[k] - 2);
            s[k] = (uc[k] - idx[k] as f64).clamp(0.0, 1.0);
            p_clamped[k] = self.origin[k] + uc[k] * self.h;
        }

        let diff = sub3(p, p_clamped);
        let dn = norm3(diff);
        (idx, s, diff, dn)
    }

    /// Evaluates trilinearly interpolated (or exact BVH) $\phi(\mathbf{x})$ [m] without computing gradients.
    pub fn eval_val(&self, p: [f64; 3]) -> f64 {
        if self.exact_bvh {
            let d = self.bvh.closest_dist(&self.verts, &self.tris, p);
            if box_dist2(self.lo, self.hi, p) > 0.0 {
                return d;
            }
            return if self.bvh.winding_number(&self.verts, &self.tris, p) >= 0.5 { -d } else { d };
        }

        let (idx, s, _diff, dn) = self.grid_coords(p);
        let bx = idx[0] / BRICK_CELLS;
        let by = idx[1] / BRICK_CELLS;
        let bz = idx[2] / BRICK_CELLS;
        let didx = (bx * self.nb[1] + by) * self.nb[2] + bz;

        match self.dir[didx] {
            BrickDirEntry::Exterior(lb) => {
                let lb = lb as f64;
                if dn > 1e-12 { hypot2(lb, dn) } else { lb }
            }
            BrickDirEntry::Interior => {
                let d = self.bvh.closest_dist(&self.verts, &self.tris, p);
                if dn > 1e-12 { d } else { -d }
            }
            BrickDirEntry::Data(bi) => {
                let brick = &self.bricks[bi as usize];
                let li = idx[0] - bx * BRICK_CELLS;
                let lj = idx[1] - by * BRICK_CELLS;
                let lk = idx[2] - bz * BRICK_CELLS;
                let c = |a: usize, b: usize, d: usize| -> f64 {
                    brick[((li + a) * BRICK_STRIDE + (lj + b)) * BRICK_STRIDE + (lk + d)]
                };
                let wx = [1.0 - s[0], s[0]];
                let wy = [1.0 - s[1], s[1]];
                let wz = [1.0 - s[2], s[2]];

                let mut val = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        for d in 0..2 {
                            val += c(a, b, d) * wx[a] * wy[b] * wz[d];
                        }
                    }
                }
                if dn > 1e-12 {
                    if val > 0.0 { hypot2(val, dn) } else { val + dn }
                } else {
                    val
                }
            }
        }
    }

    /// Evaluates trilinearly interpolated (or exact BVH) $\phi(\mathbf{x})$ and outward unit gradient $\nabla\phi(\mathbf{x})/\|\nabla\phi\|$.
    pub fn eval_grad(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        if self.exact_bvh {
            let (d, q, tri_n) = self.bvh.closest_point(&self.verts, &self.tris, p);
            let inside = box_dist2(self.lo, self.hi, p) == 0.0
                && self.bvh.winding_number(&self.verts, &self.tris, p) >= 0.5;
            if inside {
                let g = if d > 1e-15 { scale3(sub3(q, p), 1.0 / d) } else { tri_n };
                return (-d, g);
            } else {
                let g = if d > 1e-15 { scale3(sub3(p, q), 1.0 / d) } else { tri_n };
                return (d, g);
            }
        }

        let (idx, s, diff, dn) = self.grid_coords(p);
        let bx = idx[0] / BRICK_CELLS;
        let by = idx[1] / BRICK_CELLS;
        let bz = idx[2] / BRICK_CELLS;
        let didx = (bx * self.nb[1] + by) * self.nb[2] + bz;

        match self.dir[didx] {
            BrickDirEntry::Exterior(lb) => {
                let lb = lb as f64;
                if dn > 1e-12 {
                    (hypot2(lb, dn), scale3(diff, 1.0 / dn))
                } else {
                    (lb, [0.0, 0.0, 1.0])
                }
            }
            BrickDirEntry::Interior => {
                let (d, q, tri_n) = self.bvh.closest_point(&self.verts, &self.tris, p);
                if dn > 1e-12 {
                    let g = if d > 1e-15 { scale3(sub3(p, q), 1.0 / d) } else { tri_n };
                    (d, g)
                } else {
                    let g = if d > 1e-15 { scale3(sub3(q, p), 1.0 / d) } else { tri_n };
                    (-d, g)
                }
            }
            BrickDirEntry::Data(bi) => {
                let brick = &self.bricks[bi as usize];
                let li = idx[0] - bx * BRICK_CELLS;
                let lj = idx[1] - by * BRICK_CELLS;
                let lk = idx[2] - bz * BRICK_CELLS;
                let c = |a: usize, b: usize, d: usize| -> f64 {
                    brick[((li + a) * BRICK_STRIDE + (lj + b)) * BRICK_STRIDE + (lk + d)]
                };
                let wx = [1.0 - s[0], s[0]];
                let wy = [1.0 - s[1], s[1]];
                let wz = [1.0 - s[2], s[2]];

                let mut val = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        for d in 0..2 {
                            val += c(a, b, d) * wx[a] * wy[b] * wz[d];
                        }
                    }
                }
                if dn > 1e-12 {
                    let phi = if val > 0.0 { hypot2(val, dn) } else { val + dn };
                    return (phi, scale3(diff, 1.0 / dn));
                }
                let mut gx = 0.0;
                for b in 0..2 {
                    for d in 0..2 {
                        gx += (c(1, b, d) - c(0, b, d)) * wy[b] * wz[d];
                    }
                }
                let mut gy = 0.0;
                for a in 0..2 {
                    for d in 0..2 {
                        gy += (c(a, 1, d) - c(a, 0, d)) * wx[a] * wz[d];
                    }
                }
                let mut gz = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        gz += (c(a, b, 1) - c(a, b, 0)) * wx[a] * wy[b];
                    }
                }
                let inv_h = 1.0 / self.h;
                let grad = [gx * inv_h, gy * inv_h, gz * inv_h];
                (val, unit3(grad))
            }
        }
    }

    /// Evaluates $\phi(\mathbf{x})$ [m] using the value-only query path.
    #[inline]
    pub fn eval(&self, p: [f64; 3]) -> f64 {
        self.eval_val(p)
    }

    /// Number of allocated narrow-band bricks vs total grid bricks.
    pub fn brick_counts(&self) -> (usize, usize) {
        (self.bricks.len(), self.dir.len())
    }

    /// Grid voxel spacing [m].
    pub fn voxel_size(&self) -> f64 {
        self.h
    }

    /// Half minimum AABB extent [m] used as default $d_{\mathrm{ref}}$.
    pub fn default_d_ref(&self) -> f64 {
        let half_x = 0.5 * (self.hi[0] - self.lo[0]);
        let half_y = 0.5 * (self.hi[1] - self.lo[1]);
        let half_z = 0.5 * (self.hi[2] - self.lo[2]);
        half_x.min(half_y).min(half_z).max(1e-6)
    }

    /// Source mesh vertices and triangles in local coordinates.
    pub fn mesh(&self) -> (&[[f64; 3]], &[[u32; 3]]) {
        (&self.verts, &self.tris)
    }
}

// ------------------------------------------------------------------ Analytical SDFs

/// Analytical and voxelized 3D Signed Distance Field representations.
#[derive(Clone, Debug)]
pub enum HydroSdf {
    /// Axis-aligned box with half-extents `[hx, hy, hz]` [m].
    Box { half: [f64; 3] },
    /// Sphere of radius `r` [m].
    Sphere { r: f64 },
    /// Z-aligned finite cylinder of radius `r` [m] and half-height `half_h` [m].
    Cylinder { r: f64, half_h: f64 },
    /// Z-aligned capsule of radius `r` [m] and spine half-height `half_h` [m].
    Capsule { r: f64, half_h: f64 },
    /// Half-space `{x : x · normal <= offset}` with outward unit normal and offset [m].
    Plane { normal: [f64; 3], offset: f64 },
    /// Analytical helical ISO-metric 60° thread along local Z axis (`is_internal` = nut bore).
    ThreadedScrew {
        major_r: f64,
        minor_r: f64,
        pitch: f64,
        length: f64,
        is_internal: bool,
    },
    /// Narrow-band brick-sparse voxelized SDF built from any closed triangle mesh.
    VoxelGrid(Arc<SparseVoxelSdf>),
    /// Rigidly transformed child SDF (local offset `pos` and unit quaternion `quat`).
    Transformed {
        inner: Arc<HydroSdf>,
        pos: [f64; 3],
        quat: [f64; 4],
    },
}

#[inline]
pub(crate) fn wrap_period(x: f64, period: f64) -> f64 {
    x - period * (x / period).round()
}

#[inline]
fn closest_point_seg2d(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64, f64) {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let l2 = vx * vx + vy * vy;
    let t = if l2 > 1e-30 {
        ((wx * vx + wy * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + t * vx);
    let dy = py - (ay + t * vy);
    (hypot2(dx, dy), dx, dy)
}

#[inline]
fn dist_point_seg2d(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    closest_point_seg2d(px, py, ax, ay, bx, by).0
}

#[inline]
pub(crate) fn screw_profile_params(major_r: f64, minor_r: f64, pitch: f64) -> (f64, f64, f64) {
    let h = (major_r - minor_r).max(1e-9);
    let half_p = 0.5 * pitch;
    let inv_sqrt3 = 1.0 / 3.0f64.sqrt();
    let mut w_c = (0.25 * pitch - 0.5 * h * inv_sqrt3).max(0.0);
    let mut w_r = (0.25 * pitch + 0.5 * h * inv_sqrt3).min(half_p);
    if w_r <= w_c + 1e-12 {
        w_c = (0.25 * pitch - 1e-6 * pitch).max(0.0);
        w_r = (0.25 * pitch + 1e-6 * pitch).min(half_p);
    }
    (w_c, w_r, half_p)
}

#[inline]
fn screw_envelope_r(ua: f64, major_r: f64, minor_r: f64, pitch: f64) -> f64 {
    let (w_c, w_r, _) = screw_profile_params(major_r, minor_r, pitch);
    if ua <= w_c {
        major_r
    } else if ua >= w_r {
        minor_r
    } else {
        let t = (ua - w_c) / (w_r - w_c);
        major_r - t * (major_r - minor_r)
    }
}

/// Evaluates analytical $(\phi(\mathbf{x}),\, \hat{\mathbf{n}}(\mathbf{x}))$ of the helical
/// ISO-metric 60° thread SDF in a single evaluation using the cylindrical basis
/// $(\hat{\mathbf{e}}_r,\, \hat{\mathbf{e}}_\theta,\, \hat{\mathbf{e}}_z)$:
/// $\nabla r = \hat{\mathbf{e}}_r$, $\nabla z_{\mathrm{hel}} = \hat{\mathbf{e}}_z - \frac{P}{2\pi r}\hat{\mathbf{e}}_\theta$.
pub(crate) fn eval_threaded_screw_grad(
    p: [f64; 3],
    major_r: f64,
    minor_r: f64,
    pitch: f64,
    length: f64,
    is_internal: bool,
) -> (f64, [f64; 3]) {
    let [x, y, z] = p;
    let r = hypot2(x, y);
    if r < 1e-12 {
        let val = eval_threaded_screw_sdf(p, major_r, minor_r, pitch, length, is_internal);
        let phi_z = z.abs() - 0.5 * length;
        let phi_rad = if !is_internal { -minor_r } else { minor_r };
        let g = if phi_z >= phi_rad {
            [0.0, 0.0, if z >= 0.0 { 1.0 } else { -1.0 }]
        } else {
            [1.0, 0.0, 0.0]
        };
        return (val, g);
    }

    let inv_r = 1.0 / r;
    let er = [x * inv_r, y * inv_r, 0.0];
    let etheta = [-y * inv_r, x * inv_r, 0.0];
    let theta = y.atan2(x);
    let z_hel = z - (pitch / TAU) * theta;
    let u = wrap_period(z_hel, pitch);
    let ua = u.abs();
    let sigma_u = if u > 1e-15 {
        1.0
    } else if u < -1e-15 {
        -1.0
    } else {
        0.0
    };

    let h = (major_r - minor_r).max(1e-9);
    let (w_c, w_r, half_p) = screw_profile_params(major_r, minor_r, pitch);

    let r_floor = 0.25 * minor_r.max(1e-6);
    let r_eff = r.max(r_floor);
    let tan_lam = pitch / (TAU * r_eff);
    let inv_sec2 = 1.0 / (1.0 + tan_lam * tan_lam);
    let cos_lam = inv_sec2.sqrt();
    let sin2_lam = (tan_lam * tan_lam) * inv_sec2;

    let s = ua * cos_lam;
    let s_c = w_c * cos_lam;
    let s_r = w_r * cos_lam;
    let s_p = half_p * cos_lam;

    let segs = [
        (0.0, major_r, s_c, major_r),
        (s_c, major_r, s_r, minor_r),
        (s_r, minor_r, s_p, minor_r),
    ];
    let mut best_k = 0usize;
    let mut d_unsigned = f64::INFINITY;
    let mut best_ds = 0.0;
    let mut best_dr = 0.0;
    for (k, &(ax, ay, bx, by)) in segs.iter().enumerate() {
        let (dk, ds, dr) = closest_point_seg2d(s, r, ax, ay, bx, by);
        if dk < d_unsigned {
            d_unsigned = dk;
            best_ds = ds;
            best_dr = dr;
            best_k = k;
        }
    }

    let r_env = screw_envelope_r(ua, major_r, minor_r, pitch);

    let (d_du, d_dr) = if d_unsigned > 1e-15 {
        let dcos_dr_term = if r > r_floor { best_ds * best_ds * sin2_lam / r_eff } else { 0.0 };
        ((best_ds * cos_lam) / d_unsigned, (best_dr + dcos_dr_term) / d_unsigned)
    } else {
        match best_k {
            1 => {
                let ns = major_r - minor_r;
                let nr = s_r - s_c;
                let nl = hypot2(ns, nr).max(1e-15);
                ((ns / nl) * cos_lam, nr / nl)
            }
            _ => (0.0, 1.0),
        }
    };

    let (phi_rad, g_u, g_r) = if !is_internal {
        let sign_rad = if d_unsigned > 1e-15 {
            if r >= r_env { 1.0 } else { -1.0 }
        } else {
            1.0
        };
        (sign_rad * d_unsigned, sign_rad * sigma_u * d_du, sign_rad * d_dr)
    } else {
        let r_outer = major_r + (0.5 * major_r).max(2.0 * h);
        let sign_inner = if d_unsigned > 1e-15 {
            if r >= r_env { -1.0 } else { 1.0 }
        } else {
            -1.0
        };
        let phi_inner = sign_inner * d_unsigned;
        let phi_outer = r - r_outer;
        if phi_outer > phi_inner {
            (phi_outer, 0.0, 1.0)
        } else {
            (phi_inner, sign_inner * sigma_u * d_du, sign_inner * d_dr)
        }
    };

    let coeff_theta = -g_u * (pitch * inv_r / TAU);
    let grad_rad = [
        g_r * er[0] + coeff_theta * etheta[0],
        g_r * er[1] + coeff_theta * etheta[1],
        g_u,
    ];

    let phi_z = z.abs() - 0.5 * length;
    let sz = if z >= 0.0 { 1.0 } else { -1.0 };
    let grad_z = [0.0, 0.0, sz];
    let or = phi_rad.max(0.0);
    let oz = phi_z.max(0.0);
    let on = hypot2(or, oz);
    let phi = phi_rad.max(phi_z).min(0.0) + on;
    let grad = if on > 1e-15 {
        add3(scale3(grad_rad, or / on), scale3(grad_z, oz / on))
    } else if phi_rad >= phi_z {
        grad_rad
    } else {
        grad_z
    };
    (phi, unit3(grad))
}
fn eval_threaded_screw_sdf(
    p: [f64; 3],
    major_r: f64,
    minor_r: f64,
    pitch: f64,
    length: f64,
    is_internal: bool,
) -> f64 {
    let [x, y, z] = p;
    let r = hypot2(x, y);
    let theta = y.atan2(x);
    let z_hel = z - (pitch / TAU) * theta;
    let u = wrap_period(z_hel, pitch);
    let ua = u.abs();

    let h = (major_r - minor_r).max(1e-9);
    let (w_c, w_r, half_p) = screw_profile_params(major_r, minor_r, pitch);

    // Map meridional coordinate into the locally helix-normal plane so ||grad phi|| = 1 on flanks
    let r_eff = r.max(0.25 * minor_r.max(1e-6));
    let tan_lam = pitch / (TAU * r_eff);
    let cos_lam = 1.0 / (1.0 + tan_lam * tan_lam).sqrt();

    let s = ua * cos_lam;
    let s_c = w_c * cos_lam;
    let s_r = w_r * cos_lam;
    let s_p = half_p * cos_lam;

    let d1 = dist_point_seg2d(s, r, 0.0, major_r, s_c, major_r);
    let d2 = dist_point_seg2d(s, r, s_c, major_r, s_r, minor_r);
    let d3 = dist_point_seg2d(s, r, s_r, minor_r, s_p, minor_r);
    let d_unsigned = d1.min(d2).min(d3);

    let r_env = screw_envelope_r(ua, major_r, minor_r, pitch);

    let phi_rad = if !is_internal {
        if r >= r_env { d_unsigned } else { -d_unsigned }
    } else {
        let r_outer = major_r + (0.5 * major_r).max(2.0 * h);
        let phi_inner = if r >= r_env { -d_unsigned } else { d_unsigned };
        phi_inner.max(r - r_outer)
    };

    let phi_z = z.abs() - 0.5 * length;
    phi_rad.max(phi_z).min(0.0) + hypot2(phi_rad.max(0.0), phi_z.max(0.0))
}

impl HydroSdf {
    /// Evaluates the signed distance $\phi(\mathbf{x})$ [m] at local coordinate `p` [m].
    pub fn eval(&self, p: [f64; 3]) -> f64 {
        match self {
            HydroSdf::Box { half } => {
                let q = [
                    p[0].abs() - half[0],
                    p[1].abs() - half[1],
                    p[2].abs() - half[2],
                ];
                let out = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                norm3(out) + q[0].max(q[1]).max(q[2]).min(0.0)
            }
            HydroSdf::Sphere { r } => norm3(p) - *r,
            HydroSdf::Cylinder { r, half_h } => {
                let dx = hypot2(p[0], p[1]) - *r;
                let dy = p[2].abs() - *half_h;
                dx.max(dy).min(0.0) + hypot2(dx.max(0.0), dy.max(0.0))
            }
            HydroSdf::Capsule { r, half_h } => {
                let zc = p[2].clamp(-*half_h, *half_h);
                norm3([p[0], p[1], p[2] - zc]) - *r
            }
            HydroSdf::Plane { normal, offset } => dot3(p, unit3(*normal)) - *offset,
            HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                pitch,
                length,
                is_internal,
            } => eval_threaded_screw_sdf(p, *major_r, *minor_r, *pitch, *length, *is_internal),
            HydroSdf::VoxelGrid(grid) => grid.eval(p),
            HydroSdf::Transformed { inner, pos, quat } => {
                let pl = qrot(qconj(*quat), sub3(p, *pos));
                inner.eval(pl)
            }
        }
    }

    /// Evaluates $(\phi(\mathbf{x}),\, \hat{\mathbf{n}}(\mathbf{x}))$ where $\hat{\mathbf{n}}$
    /// is the outward unit gradient $\nabla\phi / \|\nabla\phi\|$.
    pub fn eval_grad(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        match self {
            HydroSdf::Box { half } => {
                let q = [
                    p[0].abs() - half[0],
                    p[1].abs() - half[1],
                    p[2].abs() - half[2],
                ];
                let out = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                let on = norm3(out);
                let phi = on + q[0].max(q[1]).max(q[2]).min(0.0);
                let grad = if on > 1e-15 {
                    [
                        if out[0] > 0.0 { (out[0] / on).copysign(p[0]) } else { 0.0 },
                        if out[1] > 0.0 { (out[1] / on).copysign(p[1]) } else { 0.0 },
                        if out[2] > 0.0 { (out[2] / on).copysign(p[2]) } else { 0.0 },
                    ]
                } else {
                    let idx = if q[0] >= q[1] && q[0] >= q[2] {
                        0
                    } else if q[1] >= q[2] {
                        1
                    } else {
                        2
                    };
                    let mut g = [0.0; 3];
                    g[idx] = if p[idx] >= 0.0 { 1.0 } else { -1.0 };
                    g
                };
                (phi, grad)
            }
            HydroSdf::Sphere { r } => {
                let n = norm3(p);
                if n > 1e-15 {
                    (n - *r, scale3(p, 1.0 / n))
                } else {
                    (-*r, [0.0, 0.0, 1.0])
                }
            }
            HydroSdf::Cylinder { r, half_h } => {
                let pr = hypot2(p[0], p[1]);
                let dx = pr - *r;
                let dy = p[2].abs() - *half_h;
                let or = dx.max(0.0);
                let oz = dy.max(0.0);
                let on = hypot2(or, oz);
                let phi = dx.max(dy).min(0.0) + on;
                let er = if pr > 1e-15 { [p[0] / pr, p[1] / pr, 0.0] } else { [1.0, 0.0, 0.0] };
                let ez = [0.0, 0.0, if p[2] >= 0.0 { 1.0 } else { -1.0 }];
                let grad = if on > 1e-15 {
                    add3(scale3(er, or / on), scale3(ez, oz / on))
                } else if dx >= dy {
                    er
                } else {
                    ez
                };
                (phi, grad)
            }
            HydroSdf::Capsule { r, half_h } => {
                let zc = p[2].clamp(-*half_h, *half_h);
                let d = [p[0], p[1], p[2] - zc];
                let n = norm3(d);
                if n > 1e-15 {
                    (n - *r, scale3(d, 1.0 / n))
                } else {
                    (-*r, [1.0, 0.0, 0.0])
                }
            }
            HydroSdf::Plane { normal, offset } => {
                let n = unit3(*normal);
                (dot3(p, n) - *offset, n)
            }
            HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                pitch,
                length,
                is_internal,
            } => eval_threaded_screw_grad(p, *major_r, *minor_r, *pitch, *length, *is_internal),
            HydroSdf::VoxelGrid(grid) => grid.eval_grad(p),
            HydroSdf::Transformed { inner, pos, quat } => {
                let pl = qrot(qconj(*quat), sub3(p, *pos));
                let (phi, gl) = inner.eval_grad(pl);
                (phi, unit3(qrot(*quat, gl)))
            }
        }
    }

    /// Evaluates the static hydroelastic pressure $p(\mathbf{x}) = E_h \max(0, -\phi(\mathbf{x})) / d_{\mathrm{ref}}$ [Pa].
    #[inline]
    pub fn pressure(&self, p: [f64; 3], hydro_modulus: f64, d_ref: f64) -> f64 {
        let phi = self.eval(p);
        if phi >= 0.0 || d_ref <= 0.0 || hydro_modulus <= 0.0 {
            0.0
        } else {
            hydro_modulus * (-phi) / d_ref
        }
    }

    /// Returns true if this SDF is an infinite half-space (`Plane`).
    pub fn is_infinite(&self) -> bool {
        match self {
            HydroSdf::Plane { .. } => true,
            HydroSdf::Transformed { inner, .. } => inner.is_infinite(),
            _ => false,
        }
    }

    /// Tight local axis-aligned bounding box `(lo, hi)` [m] of all points with $\phi(\mathbf{x}) \le 0$
    /// (`None` for infinite `Plane`).
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        match self {
            HydroSdf::Box { half } => Some(([-half[0], -half[1], -half[2]], *half)),
            HydroSdf::Sphere { r } => Some(([-*r, -*r, -*r], [*r, *r, *r])),
            HydroSdf::Cylinder { r, half_h } => Some(([-*r, -*r, -*half_h], [*r, *r, *half_h])),
            HydroSdf::Capsule { r, half_h } => {
                let hz = *half_h + *r;
                Some(([-*r, -*r, -hz], [*r, *r, hz]))
            }
            HydroSdf::Plane { .. } => None,
            HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                length,
                is_internal,
                ..
            } => {
                let r_max = if *is_internal {
                    let h = (*major_r - *minor_r).max(1e-9);
                    *major_r + (0.5 * *major_r).max(2.0 * h)
                } else {
                    *major_r
                };
                let hl = 0.5 * *length;
                Some(([-r_max, -r_max, -hl], [r_max, r_max, hl]))
            }
            HydroSdf::VoxelGrid(grid) => Some((grid.lo, grid.hi)),
            HydroSdf::Transformed { inner, pos, quat } => {
                let (ilo, ihi) = inner.bounds()?;
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for ix in [ilo[0], ihi[0]] {
                    for iy in [ilo[1], ihi[1]] {
                        for iz in [ilo[2], ihi[2]] {
                            let w = add3(*pos, qrot(*quat, [ix, iy, iz]));
                            for k in 0..3 {
                                lo[k] = lo[k].min(w[k]);
                                hi[k] = hi[k].max(w[k]);
                            }
                        }
                    }
                }
                Some((lo, hi))
            }
        }
    }

    /// Default characteristic thickness $d_{\mathrm{ref}}$ [m] derived from geometry half-extent.
    pub fn default_d_ref(&self) -> f64 {
        match self {
            HydroSdf::Box { half } => half[0].min(half[1]).min(half[2]).max(1e-6),
            HydroSdf::Sphere { r } => r.max(1e-6),
            HydroSdf::Cylinder { r, half_h } => r.min(*half_h).max(1e-6),
            HydroSdf::Capsule { r, .. } => r.max(1e-6),
            HydroSdf::Plane { .. } => 1.0,
            HydroSdf::ThreadedScrew { major_r, minor_r, .. } => (*major_r - *minor_r).max(1e-6),
            HydroSdf::VoxelGrid(grid) => grid.default_d_ref(),
            HydroSdf::Transformed { inner, .. } => inner.default_d_ref(),
        }
    }

    /// Projects a local point `p` back onto the analytical curved surface when applicable
    /// (used during adaptive triangle subdivision on `Sphere`, `Capsule`, `Cylinder`, `ThreadedScrew`).
    pub fn project_surface_local(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        match self {
            HydroSdf::Sphere { r } => Some(scale3(unit3(p), *r)),
            HydroSdf::Capsule { r, half_h } => {
                let zc = p[2].clamp(-*half_h, *half_h);
                let d = unit3([p[0], p[1], p[2] - zc]);
                Some([d[0] * *r, d[1] * *r, zc + d[2] * *r])
            }
            HydroSdf::Cylinder { r, half_h } => {
                if p[2].abs() < *half_h - 1e-9 {
                    let pr = hypot2(p[0], p[1]);
                    if pr > 1e-12 {
                        return Some([p[0] * (*r / pr), p[1] * (*r / pr), p[2]]);
                    }
                }
                None
            }
            HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                pitch,
                length,
                ..
            } => {
                if p[2].abs() < 0.5 * *length - 1e-9 {
                    let r = hypot2(p[0], p[1]);
                    if r > 0.5 * (*minor_r).max(1e-6) {
                        let theta = p[1].atan2(p[0]);
                        let ua = wrap_period(p[2] - (*pitch / TAU) * theta, *pitch).abs();
                        let r_env = screw_envelope_r(ua, *major_r, *minor_r, *pitch);
                        let s = r_env / r;
                        return Some([p[0] * s, p[1] * s, p[2]]);
                    }
                }
                None
            }
            HydroSdf::Transformed { inner, pos, quat } => {
                let pl = qrot(qconj(*quat), sub3(p, *pos));
                inner
                    .project_surface_local(pl)
                    .map(|q| add3(*pos, qrot(*quat, q)))
            }
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ Surface Quadrature Mesh Generation

/// Spatially compact triangle chunk on [`SurfaceQuadMesh`] for fast coarse bounding-sphere and AABB culling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MeshBlock {
    pub start: u32,
    pub len: u32,
    pub cen: [f64; 3],
    pub half: [f64; 3],
    pub rad: f64,
}

const MESH_BLOCK_SIZE: usize = 32;

/// Outward-oriented triangulated surface mesh for hydroelastic pressure-patch quadrature.
#[derive(Clone, Debug)]
pub struct SurfaceQuadMesh {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub(crate) cen: [f64; 3],
    pub(crate) rad: f64,
    pub(crate) blocks: Vec<MeshBlock>,
}

impl SurfaceQuadMesh {
    /// Constructs a `SurfaceQuadMesh`, spatially clustering `tris` into bounded blocks for O(1)
    /// coarse culling and work-stealing parallel quadrature.
    pub fn new(verts: Vec<[f64; 3]>, mut tris: Vec<[u32; 3]>) -> Self {
        if tris.is_empty() || verts.is_empty() {
            return Self {
                verts,
                tris,
                cen: [0.0; 3],
                rad: 0.0,
                blocks: Vec::new(),
            };
        }

        let mut g_lo = [f64::INFINITY; 3];
        let mut g_hi = [f64::NEG_INFINITY; 3];
        for t in &tris {
            for &vi in t {
                let p = verts[vi as usize];
                for k in 0..3 {
                    g_lo[k] = g_lo[k].min(p[k]);
                    g_hi[k] = g_hi[k].max(p[k]);
                }
            }
        }
        let g_cen = scale3(add3(g_lo, g_hi), 0.5);
        let mut g_rad2 = 0.0f64;
        for t in &tris {
            for &vi in t {
                let d = sub3(verts[vi as usize], g_cen);
                g_rad2 = g_rad2.max(dot3(d, d));
            }
        }
        let g_rad = g_rad2.sqrt();

        let n = tris.len();
        let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(n);
        for t in &tris {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            centroids.push(scale3(add3(add3(a, b), c), 1.0 / 3.0));
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut blocks = Vec::with_capacity(n.div_ceil(MESH_BLOCK_SIZE));

        fn build_blocks(
            verts: &[[f64; 3]],
            tris: &[[u32; 3]],
            centroids: &[[f64; 3]],
            order: &mut [u32],
            offset: usize,
            blocks: &mut Vec<MeshBlock>,
        ) {
            if order.len() <= MESH_BLOCK_SIZE {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for &ti in order.iter() {
                    for vi in tris[ti as usize] {
                        let p = verts[vi as usize];
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                }
                let cen = scale3(add3(lo, hi), 0.5);
                let half = scale3(sub3(hi, lo), 0.5);
                let mut rad2 = 0.0f64;
                for &ti in order.iter() {
                    for vi in tris[ti as usize] {
                        let d = sub3(verts[vi as usize], cen);
                        rad2 = rad2.max(dot3(d, d));
                    }
                }
                blocks.push(MeshBlock {
                    start: offset as u32,
                    len: order.len() as u32,
                    cen,
                    half,
                    rad: rad2.sqrt(),
                });
                return;
            }
            let mut clo = [f64::INFINITY; 3];
            let mut chi = [f64::NEG_INFINITY; 3];
            for &ti in order.iter() {
                let c = centroids[ti as usize];
                for k in 0..3 {
                    clo[k] = clo[k].min(c[k]);
                    chi[k] = chi[k].max(c[k]);
                }
            }
            let ext = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = order.len() / 2;
            order.select_nth_unstable_by(mid, |x, y| {
                centroids[*x as usize][axis]
                    .partial_cmp(&centroids[*y as usize][axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(x.cmp(y))
            });
            let (l, r) = order.split_at_mut(mid);
            build_blocks(verts, tris, centroids, l, offset, blocks);
            build_blocks(verts, tris, centroids, r, offset + mid, blocks);
        }

        build_blocks(&verts, &tris, &centroids, &mut order, 0, &mut blocks);
        let reordered: Vec<[u32; 3]> = order.iter().map(|&ti| tris[ti as usize]).collect();
        tris = reordered;

        Self {
            verts,
            tris,
            cen: g_cen,
            rad: g_rad,
            blocks,
        }
    }
}

/// Clips triangle `(a, b, c)` against scalar values `(pa, pb, pc)` keeping the $\le 0$ side
/// on the stack (0, 1, or 2 triangles) with zero heap allocation.
#[inline]
pub(crate) fn clip_tri_halfspace(
    pts: [[f64; 3]; 3],
    phis: [f64; 3],
) -> ([[[f64; 3]; 3]; 2], usize) {
    let mut neg = [0usize; 3];
    let mut pos = [0usize; 3];
    let mut n_neg = 0usize;
    let mut n_pos = 0usize;
    for i in 0..3 {
        if phis[i] < 0.0 {
            neg[n_neg] = i;
            n_neg += 1;
        } else {
            pos[n_pos] = i;
            n_pos += 1;
        }
    }
    if n_neg == 3 {
        return ([pts, [[0.0; 3]; 3]], 1);
    }
    if n_neg == 0 {
        return ([[[0.0; 3]; 3]; 2], 0);
    }
    let interp = |i: usize, j: usize| -> [f64; 3] {
        let denom = phis[i] - phis[j];
        let t = if denom.abs() > 1e-15 {
            (phis[i] / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        add3(pts[i], scale3(sub3(pts[j], pts[i]), t))
    };
    if n_neg == 1 {
        let i0 = neg[0];
        let i1 = (i0 + 1) % 3;
        let i2 = (i0 + 2) % 3;
        ([[pts[i0], interp(i0, i1), interp(i0, i2)], [[0.0; 3]; 3]], 1)
    } else {
        let i0 = pos[0];
        let i1 = (i0 + 1) % 3;
        let i2 = (i0 + 2) % 3;
        let p1 = interp(i0, i1);
        let p2 = interp(i0, i2);
        ([[pts[i1], pts[i2], p2], [pts[i1], p2, p1]], 2)
    }
}

pub fn build_box_surface_mesh(half: [f64; 3], n: usize) -> SurfaceQuadMesh {
    let n = n.max(1);
    let mut verts = Vec::with_capacity(6 * (n + 1) * (n + 1));
    let mut tris = Vec::with_capacity(12 * n * n);
    let faces = [
        ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    for (nd, mut ud, mut vd) in faces {
        if dot3(cross3(ud, vd), nd) < 0.0 {
            std::mem::swap(&mut ud, &mut vd);
        }
        let base = verts.len() as u32;
        for iu in 0..=n {
            let su = -1.0 + 2.0 * (iu as f64) / (n as f64);
            for iv in 0..=n {
                let sv = -1.0 + 2.0 * (iv as f64) / (n as f64);
                verts.push([
                    (nd[0] + su * ud[0] + sv * vd[0]) * half[0],
                    (nd[1] + su * ud[1] + sv * vd[1]) * half[1],
                    (nd[2] + su * ud[2] + sv * vd[2]) * half[2],
                ]);
            }
        }
        let stride = (n + 1) as u32;
        for iu in 0..(n as u32) {
            for iv in 0..(n as u32) {
                let i00 = base + iu * stride + iv;
                let i10 = i00 + stride;
                let i01 = i00 + 1;
                let i11 = i10 + 1;
                tris.push([i00, i10, i11]);
                tris.push([i00, i11, i01]);
            }
        }
    }
    SurfaceQuadMesh::new(verts, tris)
}

pub fn build_icosphere_surface_mesh(r: f64, subdiv: usize) -> SurfaceQuadMesh {
    let t = 0.5 * (1.0 + 5.0f64.sqrt());
    let mut verts: Vec<[f64; 3]> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .into_iter()
    .map(unit3)
    .collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdiv {
        let mut cache = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        let mut midpoint = |i1: u32, i2: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
            let key = (i1.min(i2), i1.max(i2));
            if let Some(&idx) = cache.get(&key) {
                return idx;
            }
            let m = unit3(scale3(add3(vs[i1 as usize], vs[i2 as usize]), 0.5));
            let idx = vs.len() as u32;
            vs.push(m);
            cache.insert(key, idx);
            idx
        };
        for [i0, i1, i2] in tris {
            let a = midpoint(i0, i1, &mut verts);
            let b = midpoint(i1, i2, &mut verts);
            let c = midpoint(i2, i0, &mut verts);
            next_tris.push([i0, a, c]);
            next_tris.push([i1, b, a]);
            next_tris.push([i2, c, b]);
            next_tris.push([a, b, c]);
        }
        tris = next_tris;
    }
    for v in &mut verts {
        *v = scale3(*v, r);
    }
    SurfaceQuadMesh::new(verts, tris)
}

pub fn build_cylinder_surface_mesh(r: f64, half_h: f64, n_theta: usize, n_ax: usize) -> SurfaceQuadMesh {
    let nt = n_theta.max(8);
    let nz = n_ax.max(2);
    let nr = (n_ax / 2).max(2);
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // Barrel
    let base = verts.len() as u32;
    for iz in 0..=nz {
        let z = -half_h + 2.0 * half_h * (iz as f64) / (nz as f64);
        for it in 0..nt {
            let th = TAU * (it as f64) / (nt as f64);
            verts.push([r * th.cos(), r * th.sin(), z]);
        }
    }
    let stride = nt as u32;
    for iz in 0..(nz as u32) {
        for it in 0..stride {
            let it_n = (it + 1) % stride;
            let i00 = base + iz * stride + it;
            let i10 = base + iz * stride + it_n;
            let i01 = base + (iz + 1) * stride + it;
            let i11 = base + (iz + 1) * stride + it_n;
            tris.push([i00, i10, i11]);
            tris.push([i00, i11, i01]);
        }
    }

    // End caps (+half_h and -half_h) with radial rings for accurate non-uniform pressure integration
    for &top in &[true, false] {
        let z = if top { half_h } else { -half_h };
        let center_idx = verts.len() as u32;
        verts.push([0.0, 0.0, z]);
        let ring_base = verts.len() as u32;
        for ir in 1..=nr {
            let rr = r * (ir as f64) / (nr as f64);
            for it in 0..nt {
                let th = TAU * (it as f64) / (nt as f64);
                verts.push([rr * th.cos(), rr * th.sin(), z]);
            }
        }
        for it in 0..stride {
            let it_n = (it + 1) % stride;
            if top {
                tris.push([center_idx, ring_base + it, ring_base + it_n]);
            } else {
                tris.push([center_idx, ring_base + it_n, ring_base + it]);
            }
        }
        for ir in 0..(nr as u32 - 1) {
            let r0 = ring_base + ir * stride;
            let r1 = r0 + stride;
            for it in 0..stride {
                let it_n = (it + 1) % stride;
                if top {
                    tris.push([r0 + it, r1 + it, r1 + it_n]);
                    tris.push([r0 + it, r1 + it_n, r0 + it_n]);
                } else {
                    tris.push([r0 + it, r1 + it_n, r1 + it]);
                    tris.push([r0 + it, r0 + it_n, r1 + it_n]);
                }
            }
        }
    }
    SurfaceQuadMesh::new(verts, tris)
}

pub fn build_capsule_surface_mesh(r: f64, half_h: f64, n_theta: usize, n_lat: usize) -> SurfaceQuadMesh {
    let nt = n_theta.max(8);
    let nl = n_lat.max(3);
    let nz = n_lat.max(2);
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // Build latitude rings from south pole (-half_h - r) to north pole (+half_h + r)
    let mut rings: Vec<(usize, bool)> = Vec::new();
    // Bottom pole
    let south_pole = verts.len() as u32;
    verts.push([0.0, 0.0, -half_h - r]);
    // Bottom hemisphere rings (excluding pole, including equator at -half_h)
    for il in 1..=nl {
        let phi = -0.5 * PI + (0.5 * PI) * (il as f64) / (nl as f64);
        let z = -half_h + r * phi.sin();
        let rr = r * phi.cos();
        let base = verts.len();
        for it in 0..nt {
            let th = TAU * (it as f64) / (nt as f64);
            verts.push([rr * th.cos(), rr * th.sin(), z]);
        }
        rings.push((base, true));
    }
    // Cylinder barrel intermediate rings
    for iz in 1..nz {
        let z = -half_h + 2.0 * half_h * (iz as f64) / (nz as f64);
        let base = verts.len();
        for it in 0..nt {
            let th = TAU * (it as f64) / (nt as f64);
            verts.push([r * th.cos(), r * th.sin(), z]);
        }
        rings.push((base, false));
    }
    // Top hemisphere rings (including equator at +half_h, excluding pole)
    for il in 0..nl {
        let phi = (0.5 * PI) * (il as f64) / (nl as f64);
        let z = half_h + r * phi.sin();
        let rr = r * phi.cos();
        let base = verts.len();
        for it in 0..nt {
            let th = TAU * (it as f64) / (nt as f64);
            verts.push([rr * th.cos(), rr * th.sin(), z]);
        }
        rings.push((base, true));
    }
    let north_pole = verts.len() as u32;
    verts.push([0.0, 0.0, half_h + r]);

    let stride = nt as u32;
    let first_ring = rings[0].0 as u32;
    for it in 0..stride {
        let it_n = (it + 1) % stride;
        tris.push([south_pole, first_ring + it_n, first_ring + it]);
    }
    for w in rings.windows(2) {
        let b0 = w[0].0 as u32;
        let b1 = w[1].0 as u32;
        for it in 0..stride {
            let it_n = (it + 1) % stride;
            tris.push([b0 + it, b0 + it_n, b1 + it_n]);
            tris.push([b0 + it, b1 + it_n, b1 + it]);
        }
    }
    let last_ring = rings.last().unwrap().0 as u32;
    for it in 0..stride {
        let it_n = (it + 1) % stride;
        tris.push([north_pole, last_ring + it, last_ring + it_n]);
    }
    SurfaceQuadMesh::new(verts, tris)
}

/// Parametric helical thread surface mesh cleanly clipped at $z \in [-L/2, +L/2]$ without flattening flanks.
pub fn build_screw_surface_mesh(
    major_r: f64,
    minor_r: f64,
    pitch: f64,
    length: f64,
    is_internal: bool,
    n_theta: usize,
) -> SurfaceQuadMesh {
    let nt = n_theta.max(16);
    let (w_c, w_r, half_p) = screw_profile_params(major_r, minor_r, pitch);

    let prof = [
        (-half_p, minor_r),
        (-w_r, minor_r),
        (-w_c, major_r),
        (w_c, major_r),
        (w_r, minor_r),
        (half_p, minor_r),
    ];

    let half_l = 0.5 * length;
    // Anchor helix turns to integer pitch multiples so mesh crests match eval_threaded_screw_sdf
    // regardless of whether `length` is an even or odd multiple of `pitch`.
    let k_min = ((-half_l - pitch) / pitch).floor() as isize;
    let k_max = ((half_l + pitch) / pitch).ceil() as isize;
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    for k in k_min..=k_max {
        for iu in 0..(prof.len() - 1) {
            let (u0, r0) = prof[iu];
            let (u1, r1) = prof[iu + 1];
            let n_sub = if (r1 - r0).abs() > 1e-12 { 2 } else { 1 };
            for s in 0..n_sub {
                let t0 = (s as f64) / (n_sub as f64);
                let t1 = ((s + 1) as f64) / (n_sub as f64);
                let ua = u0 + t0 * (u1 - u0);
                let ra = r0 + t0 * (r1 - r0);
                let ub = u0 + t1 * (u1 - u0);
                let rb = r0 + t1 * (r1 - r0);

                let mut strip = Vec::with_capacity(2 * (nt + 1));
                for it in 0..=nt {
                    let th = TAU * (it as f64) / (nt as f64);
                    let za = (k as f64) * pitch + (pitch / TAU) * th + ua;
                    let zb = (k as f64) * pitch + (pitch / TAU) * th + ub;
                    let (sn, cs) = th.sin_cos();
                    strip.push([ra * cs, ra * sn, za]);
                    strip.push([rb * cs, rb * sn, zb]);
                }

                for it in 0..nt {
                    let p00 = strip[2 * it];
                    let p01 = strip[2 * it + 1];
                    let p10 = strip[2 * it + 2];
                    let p11 = strip[2 * it + 3];
                    let raw_tris = if !is_internal {
                        [[p00, p10, p11], [p00, p11, p01]]
                    } else {
                        [[p00, p11, p10], [p00, p01, p11]]
                    };
                    for tri_pts in raw_tris {
                        let zmin = tri_pts[0][2].min(tri_pts[1][2]).min(tri_pts[2][2]);
                        let zmax = tri_pts[0][2].max(tri_pts[1][2]).max(tri_pts[2][2]);
                        if zmax <= -half_l || zmin >= half_l {
                            continue;
                        }
                        if zmin >= -half_l && zmax <= half_l {
                            let cr = cross3(
                                sub3(tri_pts[1], tri_pts[0]),
                                sub3(tri_pts[2], tri_pts[0]),
                            );
                            if norm3(cr) > 1e-18 {
                                let base = verts.len() as u32;
                                verts.extend_from_slice(&tri_pts);
                                tris.push([base, base + 1, base + 2]);
                            }
                            continue;
                        }
                        // Linearly clip against z >= -half_l (phi = -half_l - z <= 0) then z <= +half_l
                        let (clipped_low, n_low) = clip_tri_halfspace(
                            tri_pts,
                            [
                                -half_l - tri_pts[0][2],
                                -half_l - tri_pts[1][2],
                                -half_l - tri_pts[2][2],
                            ],
                        );
                        for &sub_t in &clipped_low[..n_low] {
                            let (clipped_hi, n_hi) = clip_tri_halfspace(
                                sub_t,
                                [
                                    sub_t[0][2] - half_l,
                                    sub_t[1][2] - half_l,
                                    sub_t[2][2] - half_l,
                                ],
                            );
                            for &final_t in &clipped_hi[..n_hi] {
                                let cr = cross3(
                                    sub3(final_t[1], final_t[0]),
                                    sub3(final_t[2], final_t[0]),
                                );
                                if norm3(cr) > 1e-18 {
                                    let base = verts.len() as u32;
                                    verts.extend_from_slice(&final_t);
                                    tris.push([base, base + 1, base + 2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Add flat end disks of radius minor_r for external bolts (harmless inside nut bore)
    if !is_internal {
        for &top in &[true, false] {
            let z = if top { half_l } else { -half_l };
            let c_idx = verts.len() as u32;
            verts.push([0.0, 0.0, z]);
            let r_base = verts.len() as u32;
            for it in 0..nt {
                let th = TAU * (it as f64) / (nt as f64);
                verts.push([minor_r * th.cos(), minor_r * th.sin(), z]);
            }
            for it in 0..(nt as u32) {
                let it_n = (it + 1) % (nt as u32);
                if top {
                    tris.push([c_idx, r_base + it, r_base + it_n]);
                } else {
                    tris.push([c_idx, r_base + it_n, r_base + it]);
                }
            }
        }
    }

    SurfaceQuadMesh::new(verts, tris)
}

impl HydroSdf {
    /// Generates an outward-oriented surface quadrature mesh in the SDF's local frame.
    /// Returns `None` for infinite half-spaces (`Plane`).
    pub fn build_surface_mesh(&self, samples: usize) -> Option<SurfaceQuadMesh> {
        let s = samples.clamp(4, 128);
        match self {
            HydroSdf::Box { half } => Some(build_box_surface_mesh(*half, (s / 2).clamp(2, 16))),
            HydroSdf::Sphere { r } => {
                let subdiv = if s < 12 {
                    2
                } else if s < 32 {
                    3
                } else {
                    4
                };
                Some(build_icosphere_surface_mesh(*r, subdiv))
            }
            HydroSdf::Cylinder { r, half_h } => {
                Some(build_cylinder_surface_mesh(*r, *half_h, s.max(12), (s / 2).clamp(2, 16)))
            }
            HydroSdf::Capsule { r, half_h } => {
                Some(build_capsule_surface_mesh(*r, *half_h, s.max(12), (s / 3).clamp(3, 12)))
            }
            HydroSdf::Plane { .. } => None,
            HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                pitch,
                length,
                is_internal,
            } => Some(build_screw_surface_mesh(
                *major_r,
                *minor_r,
                *pitch,
                *length,
                *is_internal,
                (s * 3).clamp(32, 128),
            )),
            HydroSdf::VoxelGrid(grid) => {
                let (v, t) = grid.mesh();
                Some(SurfaceQuadMesh::new(v.to_vec(), t.to_vec()))
            }
            HydroSdf::Transformed { inner, pos, quat } => {
                let mut m = inner.build_surface_mesh(samples)?;
                for v in &mut m.verts {
                    *v = add3(*pos, qrot(*quat, *v));
                }
                m.cen = add3(*pos, qrot(*quat, m.cen));
                let rx = qrot(*quat, [1.0, 0.0, 0.0]);
                let ry = qrot(*quat, [0.0, 1.0, 0.0]);
                let rz = qrot(*quat, [0.0, 0.0, 1.0]);
                for blk in &mut m.blocks {
                    blk.cen = add3(*pos, qrot(*quat, blk.cen));
                    let h = blk.half;
                    blk.half = [
                        rx[0].abs() * h[0] + ry[0].abs() * h[1] + rz[0].abs() * h[2],
                        rx[1].abs() * h[0] + ry[1].abs() * h[1] + rz[1].abs() * h[2],
                        rx[2].abs() * h[0] + ry[2].abs() * h[1] + rz[2].abs() * h[2],
                    ];
                }
                Some(m)
            }
        }
    }
}

//! Surface-to-surface (S2S) thermal radiation of gray-diffuse enclosures (`th_s2s_enclosure`): view
//! factors by BVH ray casting or closed form, the radiosity network, solar loads with shading, and the
//! coupling to the lumped thermal network (`thermal_net.rs`).
//!
//! # Governing equations (SI units)
//!
//! ## View factors
//! The view factor $F_{ij}$ is the fraction of the diffuse radiation leaving surface $i$ that reaches
//! surface $j$ directly:
//! $$F_{ij} = \frac{1}{A_i}\int_{A_i}\int_{A_j}\frac{\cos\theta_i\cos\theta_j}{\pi r^2}\,V\,dA_j\,dA_i,$$
//! with the visibility $V\in\{0,1\}$. It obeys reciprocity $A_iF_{ij}=A_jF_{ji}$ and, in an enclosure,
//! summation $\sum_jF_{ij}=1$. [`view_factors_raycast`] emits cosine-weighted rays (Lambert's law) from
//! low-discrepancy (Halton) points of each surface and counts the surfaces they hit first; a BVH over
//! the triangles makes the closest-hit search $O(\log N)$ per ray. For a cosine-weighted ray the hit
//! fraction is exactly $F_{ij}$, so the estimator is unbiased with a quasi-Monte-Carlo error of about
//! $N^{-1}$ to $N^{-1/2}$. [`ViewFactors::enforce_reciprocity`] projects the estimate on the
//! reciprocity (and, for closed enclosures, summation) constraints by a symmetric matrix scaling
//! (Sinkhorn). Rays that leave through an opening, or hit the back side of a surface, are accounted to
//! the environment (`f_env`). Closed forms used as references and as the `Analytic` method: aligned
//! parallel rectangles, coaxial parallel disks, perpendicular rectangles with a common edge
//! (Howell catalog C-11, C-41 / C-14), Hottel's crossed strings for 2D channels.
//!
//! ## Gray-diffuse radiosity network
//! With emissivity $\varepsilon_i$ ($\rho_i=1-\varepsilon_i$, opaque), radiosity $J_i$, black-body
//! emissive power $E_{b,i}=\sigma T_i^4$ and irradiation $G_i=\sum_jF_{ij}J_j$:
//! $$J_i=\varepsilon_iE_{b,i}+\rho_iG_i,\qquad Q_i=A_i(J_i-G_i),$$
//! $Q_i$ [W] being the net radiative heat leaving surface $i$. Solving $J=(I-\rho F)^{-1}\varepsilon E_b$
//! gives $Q=C\,E_b$ with $C=A\,(I-F)(I-\rho F)^{-1}\mathrm{diag}(\varepsilon)$. Every row of $C$ sums to
//! zero (an isothermal enclosure does not exchange heat), hence
//! $$Q_i=\sum_{j\neq i}K_{ij}\,\sigma\left(T_i^4-T_j^4\right),\qquad K_{ij}=-C_{ij}=K_{ji}\ge0\ [\mathrm{m^2}],$$
//! the exchange areas of Oppenheim's network. Two parallel plates ($F_{12}=1$) give
//! $K_{12}=A/(1/\varepsilon_1+1/\varepsilon_2-1)$. Any opening of the enclosure is closed by a black
//! environment surface at $T_\infty$ of area $A_\infty=\sum_iA_iF_{i,\infty}$ ($F_{\infty,\infty}=0$);
//! its exchange areas are $K_{i,\infty}$. Every pair $(i,j)$ is then a plain radiative link
//! $K_{ij}\sigma(T_i^4-T_j^4)$ of the thermal network, which is what [`stamp_s2s_into_thermal_net`]
//! hands to the network (the same `Path::Rad` links as `th_radiation`), so the network's damped Newton
//! iteration treats the nonlinearity $\sigma T^4$ and the implicit (backward-Euler) coupling with the
//! node heat capacities, conduction, convection and FE surfaces. [`Enclosure::solve_nodal`] is the
//! same implicit step standalone, with the exact tangent $\partial Q_i/\partial T_j=-4\sigma T_j^3K_{ij}$,
//! $\partial Q_i/\partial T_i=4\sigma T_i^3(\sum_jK_{ij}+K_{i\infty})$.
//!
//! ## Solar load
//! Direct sunlight of irradiance $G_n$ [W/m²] normal to the rays arrives from the unit direction
//! $\hat s$ (pointing from the surface towards the sun). A triangle of area $A_t$ and normal $\hat n$
//! absorbs $\alpha_s\,G_n\,\max(\hat n\cdot\hat s,0)\,A_t\,v$ with the lit fraction $v$ estimated by
//! shadow rays against the whole BVH (any surface casts a shadow, also on itself). The absorbed
//! power is a heat source of the surface node (the re-emission and exchange follow from the network,
//! with the infrared emissivity $\varepsilon$ distinct from the solar absorptivity $\alpha_s$).
//! Direction: azimuth $\psi$ from +y towards +x, elevation $\gamma$ above the x–y plane (z up):
//! $\hat s=(\cos\gamma\sin\psi,\ \cos\gamma\cos\psi,\ \sin\gamma)$. The irradiance may vary in time;
//! the sun direction (and so the shading) is constant over a run. Reflection of sunlight is not
//! traced (specular / diffuse solar reflections are neglected).

use super::params::ThS2sEnclosureParams;
use crate::cfd::geom::{V3, add, cross, dot, norm, scale, sub, unit};
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, FnSpec, Value};
use crate::params::P;
use crate::thermal_net::SIGMA;
use rayon::prelude::*;
use std::f64::consts::PI;

// ------------------------------------------------------------------------------------------------
// Dense linear algebra (small systems)
// ------------------------------------------------------------------------------------------------

/// Solves `A X = B` for `m × m` row-major `a` and `m × nrhs` row-major `b` (overwritten by X) by
/// Gaussian elimination with partial pivoting.
fn solve_dense(a: &mut [f64], b: &mut [f64], m: usize, nrhs: usize) -> Result<(), String> {
    for col in 0..m {
        let mut piv = col;
        let mut best = a[col * m + col].abs();
        for r in col + 1..m {
            let v = a[r * m + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-300 || !best.is_finite() {
            return Err("singular matrix in the radiation network".into());
        }
        if piv != col {
            for c in 0..m {
                a.swap(col * m + c, piv * m + c);
            }
            for c in 0..nrhs {
                b.swap(col * nrhs + c, piv * nrhs + c);
            }
        }
        let d = a[col * m + col];
        for r in col + 1..m {
            let f = a[r * m + col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..m {
                a[r * m + c] -= f * a[col * m + c];
            }
            for c in 0..nrhs {
                b[r * nrhs + c] -= f * b[col * nrhs + c];
            }
        }
    }
    for col in (0..m).rev() {
        for c in 0..nrhs {
            let mut s = b[col * nrhs + c];
            for k in col + 1..m {
                s -= a[col * m + k] * b[k * nrhs + c];
            }
            b[col * nrhs + c] = s / a[col * m + col];
        }
    }
    Ok(())
}

/// Radical inverse of `i` in `base` (Halton sequence).
fn halton(mut i: u64, base: u64) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    let b = base as f64;
    while i > 0 {
        f /= b;
        r += f * (i % base) as f64;
        i /= base;
    }
    r
}

// ------------------------------------------------------------------------------------------------
// Surfaces, scene and BVH
// ------------------------------------------------------------------------------------------------

/// A radiating surface: a set of triangles whose right-handed normals point to the side that radiates.
#[derive(Clone, Debug)]
pub struct Surface {
    pub name: String,
    pub tris: Vec<[V3; 3]>,
    /// infrared emissivity (= absorptivity for gray surfaces), in (0, 1]
    pub emissivity: f64,
    /// solar absorptivity in [0, 1]
    pub absorptivity: f64,
}

impl Surface {
    /// Convex planar polygon, counter-clockwise seen from the radiating side (fan triangulation).
    pub fn from_polygon(name: &str, poly: &[V3], emissivity: f64, absorptivity: f64) -> Result<Surface, String> {
        if poly.len() < 3 {
            return Err(format!("surface '{name}': a polygon needs at least 3 vertices"));
        }
        let tris: Vec<[V3; 3]> = (1..poly.len() - 1).map(|k| [poly[0], poly[k], poly[k + 1]]).collect();
        let s = Surface { name: name.to_string(), tris, emissivity, absorptivity };
        if !(s.area() > 0.0) {
            return Err(format!("surface '{name}' has zero area"));
        }
        Ok(s)
    }

    /// Rectangle with corner `origin` and edge vectors `u`, `v`; the radiating side is that of `u × v`.
    pub fn rectangle(name: &str, origin: V3, u: V3, v: V3, emissivity: f64, absorptivity: f64) -> Surface {
        let p0 = origin;
        let p1 = add(origin, u);
        let p2 = add(add(origin, u), v);
        let p3 = add(origin, v);
        Surface { name: name.to_string(), tris: vec![[p0, p1, p2], [p0, p2, p3]], emissivity, absorptivity }
    }

    /// Total area [m²].
    pub fn area(&self) -> f64 {
        self.tris.iter().map(|t| 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0])))).sum()
    }
}

#[derive(Clone, Debug)]
struct TriRec {
    v0: V3,
    e1: V3,
    e2: V3,
    n: V3,
    area: f64,
    surf: u32,
}

#[derive(Clone, Copy, Debug)]
struct BNode {
    lo: V3,
    hi: V3,
    /// leaf: first index into `order`; inner: left child
    a: u32,
    /// leaf: triangle count; inner: right child
    b: u32,
    leaf: bool,
}

struct TriBox {
    lo: V3,
    hi: V3,
    c: V3,
}

#[derive(Clone, Debug)]
struct Bvh {
    nodes: Vec<BNode>,
    order: Vec<u32>,
}

fn build_rec(nodes: &mut Vec<BNode>, order: &mut Vec<u32>, tb: &[TriBox], start: usize, end: usize) -> u32 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut clo = [f64::INFINITY; 3];
    let mut chi = [f64::NEG_INFINITY; 3];
    for &t in &order[start..end] {
        let b = &tb[t as usize];
        for k in 0..3 {
            lo[k] = lo[k].min(b.lo[k]);
            hi[k] = hi[k].max(b.hi[k]);
            clo[k] = clo[k].min(b.c[k]);
            chi[k] = chi[k].max(b.c[k]);
        }
    }
    let idx = nodes.len() as u32;
    let n = end - start;
    nodes.push(BNode { lo, hi, a: start as u32, b: n as u32, leaf: true });
    if n <= 4 {
        return idx;
    }
    let ext = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] <= 0.0 {
        return idx;
    }
    order[start..end].sort_by(|&x, &y| {
        tb[x as usize].c[axis].partial_cmp(&tb[y as usize].c[axis]).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = start + n / 2;
    let l = build_rec(nodes, order, tb, start, mid);
    let r = build_rec(nodes, order, tb, mid, end);
    nodes[idx as usize] = BNode { lo, hi, a: l, b: r, leaf: false };
    idx
}

/// The triangles of all surfaces with a bounding volume hierarchy for closest-hit and occlusion queries.
#[derive(Clone, Debug)]
pub struct Scene {
    tris: Vec<TriRec>,
    /// triangle indices of every surface
    surf_tris: Vec<Vec<u32>>,
    area: Vec<f64>,
    bvh: Bvh,
    /// smallest ray parameter accepted as a hit (avoids self-intersection at the ray origin)
    tmin: f64,
}

#[inline]
fn inv_dir(d: f64) -> f64 {
    if d.abs() < 1e-300 { 1e300 } else { 1.0 / d }
}

impl Scene {
    pub fn new(surfaces: &[Surface]) -> Result<Scene, String> {
        if surfaces.is_empty() {
            return Err("an enclosure needs at least one surface".into());
        }
        let mut tris = vec![];
        let mut surf_tris = vec![vec![]; surfaces.len()];
        let mut area = vec![0.0; surfaces.len()];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (si, s) in surfaces.iter().enumerate() {
            for t in &s.tris {
                let e1 = sub(t[1], t[0]);
                let e2 = sub(t[2], t[0]);
                let c = cross(e1, e2);
                let a = 0.5 * norm(c);
                if !(a > 0.0) || !a.is_finite() {
                    continue;
                }
                for p in t {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                surf_tris[si].push(tris.len() as u32);
                area[si] += a;
                tris.push(TriRec { v0: t[0], e1, e2, n: unit(c), area: a, surf: si as u32 });
            }
            if !(area[si] > 0.0) {
                return Err(format!("surface '{}' has no area", s.name));
            }
        }
        let diag = norm(sub(hi, lo)).max(1e-12);
        let pad = 1e-7 * diag;
        let tb: Vec<TriBox> = tris
            .iter()
            .map(|t| {
                let p = [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)];
                let mut l = [f64::INFINITY; 3];
                let mut h = [f64::NEG_INFINITY; 3];
                for q in &p {
                    for k in 0..3 {
                        l[k] = l[k].min(q[k]);
                        h[k] = h[k].max(q[k]);
                    }
                }
                let c = [(l[0] + h[0]) * 0.5, (l[1] + h[1]) * 0.5, (l[2] + h[2]) * 0.5];
                TriBox { lo: [l[0] - pad, l[1] - pad, l[2] - pad], hi: [h[0] + pad, h[1] + pad, h[2] + pad], c }
            })
            .collect();
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = vec![];
        let n = order.len();
        build_rec(&mut nodes, &mut order, &tb, 0, n);
        Ok(Scene { tris, surf_tris, area, bvh: Bvh { nodes, order }, tmin: 1e-9 * diag })
    }

    /// Number of surfaces.
    pub fn n_surfaces(&self) -> usize {
        self.area.len()
    }

    /// Surface areas [m²].
    pub fn areas(&self) -> &[f64] {
        &self.area
    }

    /// Number of triangles.
    pub fn n_triangles(&self) -> usize {
        self.tris.len()
    }

    /// Closest hit of the ray `o + t·d` (unit `d`) with `t` in (tmin, tmax): ray parameter and triangle index.
    pub fn intersect(&self, o: V3, d: V3, tmax: f64) -> Option<(f64, usize)> {
        let inv = [inv_dir(d[0]), inv_dir(d[1]), inv_dir(d[2])];
        let mut best = tmax;
        let mut hit = None;
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let nd = &self.bvh.nodes[stack[sp] as usize];
            let (mut t0, mut t1) = (self.tmin, best);
            let mut miss = false;
            for k in 0..3 {
                let a = (nd.lo[k] - o[k]) * inv[k];
                let b = (nd.hi[k] - o[k]) * inv[k];
                let (near, far) = if a < b { (a, b) } else { (b, a) };
                t0 = t0.max(near);
                t1 = t1.min(far);
                if t0 > t1 {
                    miss = true;
                    break;
                }
            }
            if miss {
                continue;
            }
            if nd.leaf {
                for k in nd.a..nd.a + nd.b {
                    let ti = self.bvh.order[k as usize] as usize;
                    let t = &self.tris[ti];
                    // Möller–Trumbore
                    let p = cross(d, t.e2);
                    let det = dot(t.e1, p);
                    if det.abs() < 1e-15 * t.area {
                        continue;
                    }
                    let id = 1.0 / det;
                    let s = sub(o, t.v0);
                    let u = dot(s, p) * id;
                    if !(-1e-12..=1.0 + 1e-12).contains(&u) {
                        continue;
                    }
                    let q = cross(s, t.e1);
                    let v = dot(d, q) * id;
                    if v < -1e-12 || u + v > 1.0 + 1e-12 {
                        continue;
                    }
                    let tt = dot(t.e2, q) * id;
                    if tt > self.tmin && tt < best {
                        best = tt;
                        hit = Some((tt, ti));
                    }
                }
            } else {
                stack[sp] = nd.a;
                stack[sp + 1] = nd.b;
                sp += 2;
            }
        }
        hit
    }

    /// Whether anything blocks the ray (any side of any triangle).
    pub fn occluded(&self, o: V3, d: V3) -> bool {
        self.intersect(o, d, f64::INFINITY).is_some()
    }

    /// Point in triangle `ti` from two uniform numbers (uniform over the area).
    fn tri_point(&self, ti: usize, u1: f64, u2: f64) -> V3 {
        let t = &self.tris[ti];
        let r1 = u1.sqrt();
        let (b1, b2) = (r1 * (1.0 - u2), r1 * u2);
        add(t.v0, add(scale(t.e1, b1), scale(t.e2, b2)))
    }

    /// View factors `F_{p -> k}` from an interior infinitesimal sphere at `point` to every surface
    /// `k`, plus the environment fraction `f_env` (misses and back-side hits), computed by
    /// quasi-Monte-Carlo Fibonacci-sphere ray casting over the full `4π` solid angle.
    ///
    /// Every ray represents an equal solid angle `dΩ = 4π / N`, so `Σ_k F_{p -> k} + f_env = 1`.
    pub fn point_view_factors(&self, point: [f64; 3], n_rays: usize) -> (Vec<f64>, f64) {
        let n_surf = self.n_surfaces();
        let n_rays = n_rays.max(1);
        let golden_angle = 2.0 * PI / (0.5 * (1.0 + 5.0_f64.sqrt()));
        let chunk = 4096usize;
        let n_chunks = n_rays.div_ceil(chunk);
        let counts: Vec<u64> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let mut cnt = vec![0u64; n_surf + 1];
                let k0 = c * chunk;
                let k1 = ((c + 1) * chunk).min(n_rays);
                for k in k0..k1 {
                    let z = 1.0 - 2.0 * (k as f64 + 0.5) / n_rays as f64;
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let phi = golden_angle * (k as f64);
                    let dir = [r * phi.cos(), r * phi.sin(), z];
                    match self.intersect(point, dir, f64::INFINITY) {
                        Some((_, h)) => {
                            let tr = &self.tris[h];
                            if dot(dir, tr.n) < 0.0 {
                                cnt[tr.surf as usize] += 1;
                            } else {
                                cnt[n_surf] += 1;
                            }
                        }
                        None => cnt[n_surf] += 1,
                    }
                }
                cnt
            })
            .reduce(
                || vec![0u64; n_surf + 1],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let inv = 1.0 / (n_rays as f64);
        let f_surf = (0..n_surf).map(|k| counts[k] as f64 * inv).collect();
        let f_env = counts[n_surf] as f64 * inv;
        (f_surf, f_env)
    }

    /// Interior Mean Radiant Temperature `T_MRT` [K] at `point` from per-surface radiosities
    /// `J_k` [W/m²] (diffuse intensity `I_k = J_k / π`) and blackbody environment radiosity
    /// `env_radiosity` [W/m²] for rays leaving through openings (`n_rays` Fibonacci-sphere rays
    /// over `4π` sr):
    ///
    /// $$G(\mathbf{p}) = \frac{1}{N}\sum_{r=1}^{N} 4\pi\,\frac{J_{k(r)}}{\pi} = \frac{4}{N}\sum_{r=1}^{N} J_{k(r)},
    /// \qquad T_{\mathrm{MRT}} = \left(\frac{G(\mathbf{p})}{4\sigma}\right)^{1/4} = \left(\frac{1}{N\sigma}\sum_{r=1}^{N} J_{k(r)}\right)^{1/4}.$$
    ///
    /// For black surfaces (`ε = 1`), pass `J_k = σ T_k^4`; for gray-diffuse enclosures, solve
    /// [`Enclosure::radiosity`] first and pass the resulting `J`.
    pub fn mean_radiant_temperature_with_env(
        &self,
        point: [f64; 3],
        surface_radiosity: &[f64],
        env_radiosity: f64,
        n_rays: usize,
    ) -> f64 {
        let (f_surf, f_env) = self.point_view_factors(point, n_rays);
        let mut g_over_4 = f_env * env_radiosity.max(0.0);
        for (&fk, &jk) in f_surf.iter().zip(surface_radiosity.iter()) {
            g_over_4 += fk * jk.max(0.0);
        }
        (g_over_4 / SIGMA).max(0.0).powf(0.25)
    }

    /// Interior Mean Radiant Temperature `T_MRT` [K] at `point` inside a closed enclosure from
    /// per-surface radiosities `J_k` [W/m²] (`G = (4/N) Σ J_k`, `T_MRT = (G / (4σ))^{1/4}`),
    /// casting `n_rays` quasi-Monte-Carlo Fibonacci-sphere rays over `4π` sr against the BVH.
    ///
    /// Rays that do not hit the radiating front side of any surface contribute zero irradiation;
    /// for open enclosures with a nonzero environment temperature, use
    /// [`Self::mean_radiant_temperature_with_env`]. For black surfaces specified by temperature
    /// `T_k` [K] directly, use [`Self::mean_radiant_temperature_from_temps`].
    pub fn mean_radiant_temperature(
        &self,
        point: [f64; 3],
        surface_radiosity_or_temps: &[f64],
        n_rays: usize,
    ) -> f64 {
        self.mean_radiant_temperature_with_env(point, surface_radiosity_or_temps, 0.0, n_rays)
    }

    /// Interior Mean Radiant Temperature `T_MRT` [K] at `point` assuming blackbody surfaces at
    /// temperatures `surface_temps` [K] and environment at `t_env` [K] (`J_k = σ T_k^4`).
    pub fn mean_radiant_temperature_from_temps(
        &self,
        point: [f64; 3],
        surface_temps: &[f64],
        t_env: f64,
        n_rays: usize,
    ) -> f64 {
        let j: Vec<f64> = surface_temps.iter().map(|&t| SIGMA * t.max(0.0).powi(4)).collect();
        let j_env = SIGMA * t_env.max(0.0).powi(4);
        self.mean_radiant_temperature_with_env(point, &j, j_env, n_rays)
    }
}

/// Exact Mean Radiant Temperature `T_MRT` [K] from known point-to-surface view factors
/// `f_pt_to_surf` (`Σ F_k = 1` for a closed enclosure) and surface radiosities `J_k` [W/m²]:
///
/// $$T_{\mathrm{MRT}} = \left(\frac{1}{\sigma}\sum_k F_{\mathbf{p}\to k}\,J_k\right)^{1/4}.$$
pub fn mrt_from_view_factors(f_pt_to_surf: &[f64], surface_radiosity: &[f64]) -> f64 {
    let g_over_4: f64 = f_pt_to_surf
        .iter()
        .zip(surface_radiosity.iter())
        .map(|(&fk, &jk)| fk.max(0.0) * jk.max(0.0))
        .sum();
    (g_over_4 / SIGMA).max(0.0).powf(0.25)
}

/// Exact Mean Radiant Temperature `T_MRT` [K] from known point-to-surface view factors
/// `f_pt_to_surf` and blackbody surface temperatures `T_k` [K] (`J_k = σ T_k^4`):
///
/// $$T_{\mathrm{MRT}} = \left(\sum_k F_{\mathbf{p}\to k}\,T_k^4\right)^{1/4}.$$
pub fn mrt_from_view_factors_temps(f_pt_to_surf: &[f64], surface_temps: &[f64]) -> f64 {
    let t4: f64 = f_pt_to_surf
        .iter()
        .zip(surface_temps.iter())
        .map(|(&fk, &tk)| fk.max(0.0) * tk.max(0.0).powi(4))
        .sum();
    t4.max(0.0).powf(0.25)
}

// ------------------------------------------------------------------------------------------------
// View factors by ray casting
// ------------------------------------------------------------------------------------------------

/// View factors of `n` surfaces; `f_env[i]` is the share of the radiation of surface `i` that does not
/// reach another surface (openings, back sides).
#[derive(Clone, Debug)]
pub struct ViewFactors {
    pub n: usize,
    pub area: Vec<f64>,
    /// `F_ij`, row-major `n × n`
    pub f: Vec<f64>,
    pub f_env: Vec<f64>,
    /// rays per surface (0 for closed-form factors)
    pub rays: usize,
}

impl ViewFactors {
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.f[i * self.n + j]
    }

    /// Row sum `Σ_j F_ij` (environment excluded).
    pub fn row_sum(&self, i: usize) -> f64 {
        (0..self.n).map(|j| self.get(i, j)).sum()
    }

    /// Largest `|A_i F_ij − A_j F_ji| / max(A_i F_ij)`.
    pub fn reciprocity_error(&self) -> f64 {
        let mut worst = 0.0f64;
        let mut big = 1e-300f64;
        for i in 0..self.n {
            for j in 0..self.n {
                let a = self.area[i] * self.get(i, j);
                let b = self.area[j] * self.get(j, i);
                worst = worst.max((a - b).abs());
                big = big.max(a);
            }
        }
        worst / big
    }

    /// Whether (almost) nothing leaves to the environment.
    pub fn is_closed(&self, tol: f64) -> bool {
        self.f_env.iter().all(|x| *x < tol)
    }

    /// Projects the factors on reciprocity `A_iF_ij = A_jF_ji` and, with `closed`, on the summation rule
    /// `Σ_jF_ij = 1`; otherwise row sums above one are scaled down to one. The exchange areas
    /// `S_ij = ½(A_iF_ij + A_jF_ji)` are scaled symmetrically, `S'_ij = d_i S_ij d_j` (Sinkhorn
    /// iteration `d_i ← √(d_i t_i / Σ_j S_ij d_j)`), the smallest change of this form that satisfies the
    /// constraints. The remainder `1 − Σ_jF_ij` goes to the environment.
    pub fn enforce_reciprocity(&mut self, closed: bool) {
        let n = self.n;
        let mut s = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                s[i * n + j] = 0.5 * (self.area[i] * self.get(i, j) + self.area[j] * self.get(j, i));
            }
        }
        let mut d = vec![1.0; n];
        for _ in 0..500 {
            let mut worst = 0.0f64;
            let mut dn = d.clone();
            for i in 0..n {
                let y: f64 = (0..n).map(|j| s[i * n + j] * d[j]).sum();
                if y <= 0.0 {
                    continue;
                }
                let rs = d[i] * y;
                let target = if closed { self.area[i] } else { rs.min(self.area[i]) };
                dn[i] = (d[i] * target / y).sqrt();
                worst = worst.max((rs - target).abs() / self.area[i]);
            }
            d = dn;
            if worst < 1e-13 {
                break;
            }
        }
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                let v = s[i * n + j] * d[i] * d[j] / self.area[i];
                self.f[i * n + j] = v;
                sum += v;
            }
            self.f_env[i] = (1.0 - sum).max(0.0);
        }
    }
}

/// Cosine-weighted ray casting: `rays` rays per surface from Halton points of its triangles
/// (area-weighted choice), directions with density `cosθ/π` about the triangle normal.
pub fn view_factors_raycast(scene: &Scene, rays: usize) -> ViewFactors {
    let n = scene.n_surfaces();
    let rays = rays.max(1);
    let chunk = 4096usize;
    let n_chunks = rays.div_ceil(chunk);
    let mut f = vec![0.0; n * n];
    let mut f_env = vec![0.0; n];
    for i in 0..n {
        let tris = &scene.surf_tris[i];
        let mut cum = Vec::with_capacity(tris.len());
        let mut acc = 0.0;
        for &t in tris {
            acc += scene.tris[t as usize].area;
            cum.push(acc);
        }
        let counts: Vec<u64> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let mut cnt = vec![0u64; n + 1];
                let k0 = c * chunk;
                let k1 = ((c + 1) * chunk).min(rays);
                for k in k0..k1 {
                    let idx = k as u64 + 1;
                    let u = [halton(idx, 2), halton(idx, 3), halton(idx, 5), halton(idx, 7), halton(idx, 11)];
                    let target = u[0] * acc;
                    let pos = cum.partition_point(|x| *x < target).min(tris.len() - 1);
                    let ti = tris[pos] as usize;
                    let p = scene.tri_point(ti, u[1], u[2]);
                    let nrm = scene.tris[ti].n;
                    let helper = if nrm[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                    let t1 = unit(cross(nrm, helper));
                    let t2 = cross(nrm, t1);
                    let (st, ct) = (u[3].sqrt(), (1.0 - u[3]).sqrt());
                    let ph = 2.0 * PI * u[4];
                    let dir = add(add(scale(t1, ph.cos() * st), scale(t2, ph.sin() * st)), scale(nrm, ct));
                    match scene.intersect(p, dir, f64::INFINITY) {
                        Some((_, h)) => {
                            let tr = &scene.tris[h];
                            if dot(dir, tr.n) < 0.0 {
                                cnt[tr.surf as usize] += 1;
                            } else {
                                cnt[n] += 1;
                            }
                        }
                        None => cnt[n] += 1,
                    }
                }
                cnt
            })
            .reduce(
                || vec![0u64; n + 1],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        for j in 0..n {
            f[i * n + j] = counts[j] as f64 / rays as f64;
        }
        f_env[i] = counts[n] as f64 / rays as f64;
    }
    ViewFactors { n, area: scene.area.clone(), f, f_env, rays }
}

// ------------------------------------------------------------------------------------------------
// Closed-form view factors
// ------------------------------------------------------------------------------------------------

/// Aligned parallel rectangles `a × b` a distance `c` apart (Howell C-11).
pub fn f_parallel_rectangles(a: f64, b: f64, c: f64) -> f64 {
    let (x, y) = (a / c, b / c);
    let sx = (1.0 + x * x).sqrt();
    let sy = (1.0 + y * y).sqrt();
    let t = 0.5 * ((1.0 + x * x) * (1.0 + y * y) / (1.0 + x * x + y * y)).ln()
        + x * sy * (x / sy).atan()
        + y * sx * (y / sx).atan()
        - x * x.atan()
        - y * y.atan();
    2.0 / (PI * x * y) * t
}

/// Coaxial parallel disks of radii `r1`, `r2` a distance `h` apart, from disk 1 to disk 2.
pub fn f_coaxial_disks(r1: f64, r2: f64, h: f64) -> f64 {
    let (a, b) = (r1 / h, r2 / h);
    let s = 1.0 + (1.0 + b * b) / (a * a);
    0.5 * (s - (s * s - 4.0 * (b / a) * (b / a)).sqrt())
}

/// Perpendicular rectangles with a common edge of length `x`: rectangle 1 is `x × y`, rectangle 2 is
/// `x × z`; the factor from 1 to 2 (Incropera Fig. 13.4; the unit cube gives 0.2).
pub fn f_perpendicular_rectangles(x: f64, y: f64, z: f64) -> f64 {
    let (h, w) = (z / x, y / x);
    let h2 = h * h;
    let w2 = w * w;
    let s = (h2 + w2).sqrt();
    let log_arg = ((1.0 + w2) * (1.0 + h2) / (1.0 + w2 + h2))
        * (w2 * (1.0 + w2 + h2) / ((1.0 + w2) * (w2 + h2))).powf(w2)
        * (h2 * (1.0 + h2 + w2) / ((1.0 + h2) * (h2 + w2))).powf(h2);
    (w * (1.0 / w).atan() + h * (1.0 / h).atan() - s * (1.0 / s).atan() + 0.25 * log_arg.ln()) / (PI * w)
}

/// Hottel's crossed strings for 2D (infinitely long) surfaces: the factor from the segment `a1–a2` to the
/// segment `b1–b2` in a plane, `(crossed − uncrossed) / (2 · length of the first)`, where the strings
/// join `a1–b2` and `a2–b1` (crossed) and `a1–b1` and `a2–b2` (uncrossed). The segments must be
/// ordered so that `a1→a2` and `b1→b2` run the same way (as the sides of a trapezoid).
pub fn f_crossed_strings(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> f64 {
    let d = |p: [f64; 2], q: [f64; 2]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
    let crossed = d(a1, b2) + d(a2, b1);
    let uncrossed = d(a1, b1) + d(a2, b2);
    (crossed - uncrossed) / (2.0 * d(a1, a2))
}

// ------------------------------------------------------------------------------------------------
// Standard geometries
// ------------------------------------------------------------------------------------------------

/// Two aligned parallel plates `a × b` a distance `gap` apart; surface 0 at z = 0 faces +z, surface 1 at
/// z = gap faces −z.
pub fn plates_parallel(a: f64, b: f64, gap: f64, eps: [f64; 2], alpha: [f64; 2]) -> Vec<Surface> {
    vec![
        Surface::rectangle("bottom", [0.0; 3], [a, 0.0, 0.0], [0.0, b, 0.0], eps[0], alpha[0]),
        Surface::rectangle("top", [0.0, 0.0, gap], [0.0, b, 0.0], [a, 0.0, 0.0], eps[1], alpha[1]),
    ]
}

/// Names of the faces of [`box_surfaces`]: x0, x1, y0, y1, z0, z1 (the face at coordinate 0 / at the size).
pub const BOX_FACES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

/// The six inward-facing faces of the box `[0, lx] × [0, ly] × [0, lz]`, in the order of [`BOX_FACES`].
pub fn box_surfaces(l: [f64; 3], eps: [f64; 6], alpha: [f64; 6]) -> Vec<Surface> {
    let [lx, ly, lz] = l;
    let r = |k: usize, o: V3, u: V3, v: V3| Surface::rectangle(BOX_FACES[k], o, u, v, eps[k], alpha[k]);
    vec![
        r(0, [0.0, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]),
        r(1, [lx, 0.0, 0.0], [0.0, 0.0, lz], [0.0, ly, 0.0]),
        r(2, [0.0, 0.0, 0.0], [0.0, 0.0, lz], [lx, 0.0, 0.0]),
        r(3, [0.0, ly, 0.0], [lx, 0.0, 0.0], [0.0, 0.0, lz]),
        r(4, [0.0, 0.0, 0.0], [lx, 0.0, 0.0], [0.0, ly, 0.0]),
        r(5, [0.0, 0.0, lz], [0.0, ly, 0.0], [lx, 0.0, 0.0]),
    ]
}

/// Closed-form view factors of the faces of a box (opposite faces: parallel rectangles; adjacent faces:
/// perpendicular rectangles with a common edge), faces in the order of [`BOX_FACES`].
pub fn box_view_factors(l: [f64; 3]) -> ViewFactors {
    let area_of = |k: usize| {
        let ax = k / 2;
        let (b, c) = ((ax + 1) % 3, (ax + 2) % 3);
        l[b] * l[c]
    };
    let area: Vec<f64> = (0..6).map(area_of).collect();
    let mut f = vec![0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            let (ai, aj) = (i / 2, j / 2);
            if i == j {
                continue;
            }
            f[i * 6 + j] = if ai == aj {
                let (b, c) = ((ai + 1) % 3, (ai + 2) % 3);
                f_parallel_rectangles(l[b], l[c], l[ai])
            } else {
                // common edge along the third axis
                let c = 3 - ai - aj;
                f_perpendicular_rectangles(l[c], l[aj], l[ai])
            };
        }
    }
    let f_env = vec![0.0; 6];
    ViewFactors { n: 6, area, f, f_env, rays: 0 }
}

/// Closed-form view factors of two aligned parallel plates (the rest of the surroundings is the environment).
pub fn plates_view_factors(a: f64, b: f64, gap: f64) -> ViewFactors {
    let f12 = f_parallel_rectangles(a, b, gap);
    ViewFactors { n: 2, area: vec![a * b; 2], f: vec![0.0, f12, f12, 0.0], f_env: vec![1.0 - f12; 2], rays: 0 }
}

// ------------------------------------------------------------------------------------------------
// Radiosity network of an enclosure
// ------------------------------------------------------------------------------------------------

/// A gray-diffuse enclosure as a network of radiative exchange areas (see the module documentation).
#[derive(Clone, Debug)]
pub struct Enclosure {
    pub n: usize,
    pub area: Vec<f64>,
    pub eps: Vec<f64>,
    /// view factors, row-major `n × n`, and the share of each surface that goes to the environment
    pub f: Vec<f64>,
    pub f_env: Vec<f64>,
    /// exchange areas `K_ij` [m²], symmetric, zero diagonal, row-major `n × n`
    pub k: Vec<f64>,
    /// exchange areas with the environment `K_i∞` [m²]
    pub k_env: Vec<f64>,
    /// largest asymmetry `|C_ij − C_ji|` of the radiosity matrix relative to its largest entry (zero for factors
    /// that obey reciprocity)
    pub asymmetry: f64,
}

impl Enclosure {
    /// Builds the network from view factors and emissivities. The environment share of every surface
    /// is `1 − Σ_jF_ij`, which must not be negative (beyond 1e-6).
    pub fn new(vf: &ViewFactors, eps: &[f64]) -> Result<Enclosure, String> {
        let n = vf.n;
        if eps.len() != n {
            return Err("one emissivity per surface is needed".into());
        }
        if eps.iter().any(|e| !(*e > 0.0 && *e <= 1.0)) {
            return Err("emissivities must lie in (0, 1]".into());
        }
        let mut f_env = vec![0.0; n];
        for i in 0..n {
            let rem = 1.0 - vf.row_sum(i);
            if rem < -1e-6 {
                return Err(format!("view factors of surface {i} sum to {} > 1", vf.row_sum(i)));
            }
            f_env[i] = rem.max(0.0);
        }
        let a_env: f64 = (0..n).map(|i| vf.area[i] * f_env[i]).sum();
        let with_env = a_env > 1e-12 * vf.area.iter().sum::<f64>();
        let m = if with_env { n + 1 } else { n };
        // extended view factor matrix F, emissivities, areas
        let mut fe = vec![0.0; m * m];
        for i in 0..n {
            for j in 0..n {
                fe[i * m + j] = vf.get(i, j);
            }
            if with_env {
                fe[i * m + n] = f_env[i];
                fe[n * m + i] = vf.area[i] * f_env[i] / a_env;
            }
        }
        let mut epsx: Vec<f64> = eps.to_vec();
        let mut ax: Vec<f64> = vf.area.clone();
        if with_env {
            epsx.push(1.0);
            ax.push(a_env);
        }
        // M = (I − ρF)⁻¹ diag(ε)
        let mut a = vec![0.0; m * m];
        let mut mm = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                a[i * m + j] = (if i == j { 1.0 } else { 0.0 }) - (1.0 - epsx[i]) * fe[i * m + j];
            }
            mm[i * m + i] = epsx[i];
        }
        solve_dense(&mut a, &mut mm, m, m)?;
        // C = A (M − F M)
        let mut c = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut fm = 0.0;
                for k in 0..m {
                    fm += fe[i * m + k] * mm[k * m + j];
                }
                c[i * m + j] = ax[i] * (mm[i * m + j] - fm);
            }
        }
        let cmax = c.iter().fold(1e-300f64, |a, b| a.max(b.abs()));
        let mut asym = 0.0f64;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    asym = asym.max((c[i * m + j] - c[j * m + i]).abs() / cmax);
                    k[i * n + j] = -0.5 * (c[i * m + j] + c[j * m + i]);
                }
            }
        }
        let mut k_env = vec![0.0; n];
        if with_env {
            for i in 0..n {
                k_env[i] = -0.5 * (c[i * m + n] + c[n * m + i]);
            }
        }
        Ok(Enclosure { n, area: vf.area.clone(), eps: eps.to_vec(), f: vf.f.clone(), f_env, k, k_env, asymmetry: asym })
    }

    /// Net radiative heat leaving every surface [W] at the temperatures `t` [K], the environment at `t_env`.
    pub fn net_flux(&self, t: &[f64], t_env: f64) -> Vec<f64> {
        let n = self.n;
        let eb: Vec<f64> = t.iter().map(|x| SIGMA * x.powi(4)).collect();
        let ee = SIGMA * t_env.powi(4);
        (0..n)
            .map(|i| {
                let mut q = self.k_env[i] * (eb[i] - ee);
                for j in 0..n {
                    q += self.k[i * n + j] * (eb[i] - eb[j]);
                }
                q
            })
            .collect()
    }

    /// Net heat leaving the enclosure to the environment [W] (the sum of `net_flux` of all surfaces is its
    /// exact value, since the exchange areas are symmetric).
    pub fn env_flux(&self, t: &[f64], t_env: f64) -> f64 {
        let ee = SIGMA * t_env.powi(4);
        (0..self.n).map(|i| self.k_env[i] * (SIGMA * t[i].powi(4) - ee)).sum()
    }

    /// Jacobian `∂Q_i/∂T_j` of [`net_flux`](Self::net_flux), row-major `n × n`.
    pub fn jacobian(&self, t: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut jm = vec![0.0; n * n];
        for i in 0..n {
            let mut diag = self.k_env[i];
            for j in 0..n {
                if j != i {
                    jm[i * n + j] = -4.0 * SIGMA * t[j].powi(3) * self.k[i * n + j];
                    diag += self.k[i * n + j];
                }
            }
            jm[i * n + i] = 4.0 * SIGMA * t[i].powi(3) * diag;
        }
        jm
    }

    /// Classical radiosity solution `(J, Q)` (independent of the exchange-area network): `J = (I − ρF)⁻¹ ε E_b`,
    /// `Q_i = A_i (J_i − Σ_j F_ij J_j)`; the environment is a black surface of area `Σ A_iF_i∞`.
    pub fn radiosity(&self, t: &[f64], t_env: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = self.n;
        let a_env: f64 = (0..n).map(|i| self.area[i] * self.f_env[i]).sum();
        let with_env = a_env > 1e-12 * self.area.iter().sum::<f64>();
        let m = if with_env { n + 1 } else { n };
        let mut fe = vec![0.0; m * m];
        let mut eb = vec![0.0; m];
        let mut epsx = self.eps.clone();
        let mut ax = self.area.clone();
        for i in 0..n {
            for j in 0..n {
                fe[i * m + j] = self.f[i * n + j];
            }
            eb[i] = SIGMA * t[i].powi(4);
            if with_env {
                fe[i * m + n] = self.f_env[i];
                fe[n * m + i] = self.area[i] * self.f_env[i] / a_env;
            }
        }
        if with_env {
            eb[n] = SIGMA * t_env.powi(4);
            epsx.push(1.0);
            ax.push(a_env);
        }
        let mut a = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        for i in 0..m {
            for j in 0..m {
                a[i * m + j] = (if i == j { 1.0 } else { 0.0 }) - (1.0 - epsx[i]) * fe[i * m + j];
            }
            rhs[i] = epsx[i] * eb[i];
        }
        solve_dense(&mut a, &mut rhs, m, 1)?;
        let q: Vec<f64> =
            (0..n).map(|i| ax[i] * (rhs[i] - (0..m).map(|j| fe[i * m + j] * rhs[j]).sum::<f64>())).collect();
        Ok((rhs[..n].to_vec(), q))
    }

    /// One implicit step (or, with `dt = 0`, the steady state) of the enclosure alone: for every surface without a
    /// prescribed temperature `c_i (T_i − T_i^n)/dt + Q_i(T) = q_in_i` (`q_in` the heat input [W] of the surface
    /// from outside the enclosure, `c` its heat capacity [J/K]), solved by damped Newton iteration with the exact
    /// Jacobian. Returns the new temperatures, the net radiative heat leaving every surface and the iteration count.
    pub fn solve_nodal(
        &self,
        t_prev: &[f64],
        c: &[f64],
        dt: f64,
        q_in: &[f64],
        t_fixed: &[Option<f64>],
        t_env: f64,
    ) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
        let n = self.n;
        let free: Vec<usize> = (0..n).filter(|i| t_fixed[*i].is_none()).collect();
        let mut t: Vec<f64> = (0..n).map(|i| t_fixed[i].unwrap_or(t_prev[i])).collect();
        let mut iters = 0;
        for it in 0..100 {
            iters = it + 1;
            let q = self.net_flux(&t, t_env);
            let jm = self.jacobian(&t);
            let m = free.len();
            if m == 0 {
                return Ok((t, q, 0));
            }
            let mut a = vec![0.0; m * m];
            let mut r = vec![0.0; m];
            for (ri, &i) in free.iter().enumerate() {
                let storage = if dt > 0.0 { c[i] * (t[i] - t_prev[i]) / dt } else { 0.0 };
                r[ri] = -(storage + q[i] - q_in[i]);
                for (cj, &j) in free.iter().enumerate() {
                    a[ri * m + cj] = jm[i * n + j] + if i == j && dt > 0.0 { c[i] / dt } else { 0.0 };
                }
            }
            solve_dense(&mut a, &mut r, m, 1)?;
            let tmax = t.iter().cloned().fold(1.0, f64::max);
            let mut lam = 1.0;
            let mx = r.iter().zip(&free).map(|(d, &i)| d.abs() / t[i].max(1.0)).fold(0.0, f64::max);
            if mx > 0.5 {
                lam = 0.5 / mx;
            }
            let dmax = r.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            for (ri, &i) in free.iter().enumerate() {
                t[i] = (t[i] + lam * r[ri]).max(1.0);
            }
            if lam == 1.0 && dmax < 1e-11 * tmax {
                break;
            }
            if it == 99 {
                return Err("the radiation network did not converge".into());
            }
        }
        let q = self.net_flux(&t, t_env);
        Ok((t, q, iters))
    }

    /// Interior Mean Radiant Temperature `T_MRT` [K] at `point` inside this gray-diffuse enclosure:
    /// solves the exact radiosity system `J = (I - ρF)^{-1} ε σ T^4` for `surface_temps` [K] and
    /// `t_env` [K], then casts `n_rays` Fibonacci-sphere rays against `scene`.
    pub fn mean_radiant_temperature(
        &self,
        scene: &Scene,
        point: [f64; 3],
        surface_temps: &[f64],
        t_env: f64,
        n_rays: usize,
    ) -> Result<f64, String> {
        let (j, _) = self.radiosity(surface_temps, t_env)?;
        let j_env = SIGMA * t_env.max(0.0).powi(4);
        Ok(scene.mean_radiant_temperature_with_env(point, &j, j_env, n_rays))
    }
}

// ------------------------------------------------------------------------------------------------
// Solar load
// ------------------------------------------------------------------------------------------------

/// Unit vector from a surface towards the sun for the azimuth `az_deg` (from +y towards +x) and the
/// elevation `el_deg` above the x–y plane (z up).
pub fn sun_direction(az_deg: f64, el_deg: f64) -> V3 {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    [el.cos() * az.sin(), el.cos() * az.cos(), el.sin()]
}

/// Direct solar power absorbed by every surface [W]: `α G_n Σ_t cosθ_t A_t v_t` for the irradiance
/// `irradiance` [W/m²] normal to the rays from the unit direction `dir` (towards the sun). The lit fraction `v_t`
/// of a triangle comes from `samples` shadow rays per surface (distributed over its triangles by area, at
/// least 16 each) against all triangles.
pub fn solar_absorbed(scene: &Scene, absorptivity: &[f64], dir: V3, irradiance: f64, samples: usize) -> Vec<f64> {
    let d = unit(dir);
    (0..scene.n_surfaces())
        .into_par_iter()
        .map(|si| {
            let mut q = 0.0;
            for &ti in &scene.surf_tris[si] {
                let t = &scene.tris[ti as usize];
                let cos = dot(t.n, d);
                if cos <= 0.0 {
                    continue;
                }
                let ns = ((samples as f64 * t.area / scene.area[si]).round() as usize).max(16);
                let mut lit = 0usize;
                for k in 0..ns {
                    let idx = k as u64 + 1;
                    let p = scene.tri_point(ti as usize, halton(idx, 2), halton(idx, 3));
                    if !scene.occluded(p, d) {
                        lit += 1;
                    }
                }
                q += absorptivity[si] * irradiance * cos * t.area * lit as f64 / ns as f64;
            }
            q
        })
        .collect()
}

/// `f(t)·k` for a time function (table values are scaled).
pub fn scale_fn(f: &FnSpec, k: f64) -> FnSpec {
    match f {
        FnSpec::Const { v } => FnSpec::Const { v: v * k },
        FnSpec::Ramp { y0, slope } => FnSpec::Ramp { y0: y0 * k, slope: slope * k },
        FnSpec::Sine { amp, freq, phase, offset } => {
            FnSpec::Sine { amp: amp * k, freq: *freq, phase: *phase, offset: offset * k }
        }
        FnSpec::Step { t0, y0, t1, y1 } => FnSpec::Step { t0: *t0, y0: y0 * k, t1: *t1, y1: y1 * k },
        FnSpec::Pulse { t_on, t_off, value } => FnSpec::Pulse { t_on: *t_on, t_off: *t_off, value: value * k },
        FnSpec::Table { pts } => FnSpec::Table { pts: pts.iter().map(|p| [p[0], p[1] * k]).collect() },
        FnSpec::Poly { c } => FnSpec::Poly { c: c.iter().map(|x| x * k).collect() },
        FnSpec::File { path, x_col, y_col, scale, pts } => FnSpec::File {
            path: path.clone(),
            x_col: *x_col,
            y_col: *y_col,
            scale: *scale,
            pts: pts.iter().map(|p| [p[0], p[1] * k]).collect(),
        },
    }
}

// ------------------------------------------------------------------------------------------------
// Component `th_s2s_enclosure`
// ------------------------------------------------------------------------------------------------

pub const S2S_KIND: &str = "th_s2s_enclosure";
pub const GEOM_MODES: &[&str] = &["Parallel plates", "Box (6 faces)", "Polygon list"];
pub const VF_METHODS: &[&str] = &["Ray casting (BVH)", "Analytic (plates, box)"];
/// Heat interfaces `s1 … s16` of the component (the geometry uses the first `n`).
pub const MAX_SURFACES: usize = 16;

/// Whether `kind` is the S2S radiation enclosure.
pub fn is_s2s(kind: &str) -> bool {
    kind == S2S_KIND
}

fn hp(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Heat, false, side)
}

fn port_side(i: usize) -> Side {
    [Side::Left, Side::Right, Side::Top, Side::Bottom][i % 4]
}

fn comp_text(c: &Component, key: &str, default: &str) -> String {
    match c.params.get(key) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
        _ => default.to_string(),
    }
}

/// Number of surfaces of the enclosure geometry of a placed component.
pub fn surface_count(c: &Component) -> usize {
    match comp_text(c, "geometry", GEOM_MODES[0]).as_str() {
        m if m == GEOM_MODES[1] => 6,
        m if m == GEOM_MODES[2] => comp_text(c, "polygons", DEFAULT_POLYGONS)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
            .clamp(1, MAX_SURFACES),
        _ => 2,
    }
}

/// Interfaces of a placed `th_s2s_enclosure` (for `library::interfaces_of`): `s1 … sN`.
pub fn s2s_interfaces(c: &Component) -> Vec<InterfaceDef> {
    (0..surface_count(c)).map(|i| hp(&format!("s{}", i + 1), port_side(i))).collect()
}

pub(crate) const DEFAULT_POLYGONS: &str = "0 0 0; 1 0 0; 1 1 0; 0 1 0\n0 0 1; 0 1 1; 1 1 1; 1 0 1";

/// Library definition of `th_s2s_enclosure`.
pub fn s2s_defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: S2S_KIND,
        name: "S2S Radiation Enclosure",
        dim: Dim::D0,
        cat: Cat::Thermal,
        also: &[Dim::D3],
        icon: "☼",
        chrono: "Thermal network: gray-diffuse surface-to-surface radiosity enclosure (view factors by BVH ray casting, exchange-area links K_ij·σ(T_i⁴ − T_j⁴)), optional solar load",
        description: "Gray-diffuse surface-to-surface (S2S) radiation between N surfaces. View factors come from cosine-weighted ray casting against a BVH of the surface triangles (with reciprocity / summation correction) or from closed forms (parallel plates, box). The radiosity equations J = εσT⁴ + (1 − ε)ΣF·J are reduced to radiative exchange links K_ij·σ(T_i⁴ − T_j⁴) between the surface nodes s1…sN (Oppenheim network), so the lumped thermal network solves the nonlinear σT⁴ implicitly together with heat capacities, conduction, convection and fixed temperatures wired to the surfaces (each surface interface is a heat node or a painted FE surface). Whatever a surface does not see (openings) exchanges with a black environment at 'Environment temperature'. With 'Solar load' on, sunlight of the given irradiance and direction is absorbed (solar absorptivity) with shading by all surfaces and becomes a heat source of each surface node. Parallel plates, box and polygon lists (convex planar polygons, normal by right-hand rule towards the radiating side) are supported.",
        interfaces: (0..MAX_SURFACES).map(|i| hp(&format!("s{}", i + 1), port_side(i))).collect(),
        params: ThS2sEnclosureParams::param_defs(),
    }]
}

fn parse_floats(s: &str) -> Result<Vec<f64>, String> {
    s.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().map_err(|_| format!("'{t}' is not a number")))
        .collect()
}

fn parse_polygons(s: &str) -> Result<Vec<Vec<V3>>, String> {
    let mut out = vec![];
    for (ln, line) in s.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut poly = vec![];
        for v in line.split(';').filter(|v| !v.trim().is_empty()) {
            let x = parse_floats(&v.replace(',', " ")).map_err(|e| format!("polygon line {}: {e}", ln + 1))?;
            if x.len() != 3 {
                return Err(format!(
                    "polygon line {}: a vertex needs 3 coordinates (x y z), got '{}'",
                    ln + 1,
                    v.trim()
                ));
            }
            poly.push([x[0], x[1], x[2]]);
        }
        if poly.len() < 3 {
            return Err(format!("polygon line {}: at least 3 vertices are needed", ln + 1));
        }
        out.push(poly);
    }
    if out.is_empty() {
        return Err("the polygon list is empty".into());
    }
    if out.len() > MAX_SURFACES {
        return Err(format!("at most {MAX_SURFACES} surfaces are supported"));
    }
    Ok(out)
}

/// Geometry class of an expanded enclosure (selects the closed-form view factors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GeomClass {
    Plates { a: f64, b: f64, gap: f64 },
    Box { l: [f64; 3] },
    Polygons,
}

/// The surfaces of a placed `th_s2s_enclosure` from its attributes (cheap: no ray casting).
pub fn build_surfaces(p: &P<'_>) -> Result<(Vec<Surface>, GeomClass), String> {
    let ctx = |e: String| format!("{}: {e}", p.comp.name);
    let sp = ThS2sEnclosureParams::try_read(p).map_err(ctx)?;
    let n = surface_count(p.comp);
    let el = parse_floats(&sp.eps_list).map_err(|e| ctx(format!("emissivity list: {e}")))?;
    let al = parse_floats(&sp.alpha_list).map_err(|e| ctx(format!("absorptivity list: {e}")))?;
    let eps: Vec<f64> = (0..n).map(|i| el.get(i).copied().unwrap_or(sp.emissivity)).collect();
    let alpha: Vec<f64> = (0..n).map(|i| al.get(i).copied().unwrap_or(sp.absorptivity)).collect();
    for e in &eps {
        if !(*e > 0.0 && *e <= 1.0) {
            return Err(ctx("emissivities must lie in (0, 1]".into()));
        }
    }
    for a in &alpha {
        if !(0.0..=1.0).contains(a) {
            return Err(ctx("solar absorptivities must lie in [0, 1]".into()));
        }
    }
    let pos = |k: &str, v: f64| -> Result<f64, String> {
        if v > 0.0 && v.is_finite() { Ok(v) } else { Err(ctx(format!("'{k}' must be positive"))) }
    };
    if sp.geometry == GEOM_MODES[1] {
        let l = [pos("lx", sp.lx)?, pos("ly", sp.ly)?, pos("lz", sp.lz)?];
        Ok((
            box_surfaces(
                l,
                [eps[0], eps[1], eps[2], eps[3], eps[4], eps[5]],
                [alpha[0], alpha[1], alpha[2], alpha[3], alpha[4], alpha[5]],
            ),
            GeomClass::Box { l },
        ))
    } else if sp.geometry == GEOM_MODES[2] {
        let polys = parse_polygons(&sp.polygons).map_err(ctx)?;
        let mut s = vec![];
        for (i, poly) in polys.iter().enumerate() {
            s.push(Surface::from_polygon(&format!("s{}", i + 1), poly, eps[i], alpha[i]).map_err(ctx)?);
        }
        Ok((s, GeomClass::Polygons))
    } else {
        let (a, b, gap) = (pos("a", sp.a)?, pos("b", sp.b)?, pos("gap", sp.gap)?);
        Ok((plates_parallel(a, b, gap, [eps[0], eps[1]], [alpha[0], alpha[1]]), GeomClass::Plates { a, b, gap }))
    }
}

/// Everything the thermal network needs of an enclosure.
#[derive(Clone, Debug)]
pub struct S2sExpansion {
    pub comp_name: String,
    /// interface names `s1 …`
    pub ports: Vec<String>,
    /// surface names (channel labels)
    pub names: Vec<String>,
    pub enclosure: Enclosure,
    /// heat capacity added to each surface node [J/K] and its initial temperature [K]
    pub c_surf: f64,
    pub t0: f64,
    pub t_env: f64,
    /// solar load: irradiance function [W/m²] and absorbed power per unit irradiance [m²] of every surface
    pub solar: Option<(FnSpec, Vec<f64>)>,
}

/// Expands a placed `th_s2s_enclosure` (view factors, exchange areas, solar load).
pub fn expand_s2s(p: &P<'_>) -> Result<S2sExpansion, String> {
    let ctx = |e: String| format!("{}: {e}", p.comp.name);
    let sp = ThS2sEnclosureParams::try_read(p).map_err(ctx)?;
    let (surfaces, class) = build_surfaces(p)?;
    let n = surfaces.len();
    let eps: Vec<f64> = surfaces.iter().map(|s| s.emissivity).collect();
    let alpha: Vec<f64> = surfaces.iter().map(|s| s.absorptivity).collect();
    let analytic = sp.view_method == VF_METHODS[1];
    let scene = Scene::new(&surfaces).map_err(ctx)?;
    let mut vf = if analytic {
        match class {
            GeomClass::Plates { a, b, gap } => plates_view_factors(a, b, gap),
            GeomClass::Box { l } => box_view_factors(l),
            GeomClass::Polygons => {
                return Err(ctx("closed-form view factors exist for the plates and box geometries only".into()));
            }
        }
    } else {
        let rays = sp.n_rays.round();
        if !(100.0..=5.0e7).contains(&rays) {
            return Err(ctx("rays per surface must lie in 100 … 5e7".into()));
        }
        let mut vf = view_factors_raycast(&scene, rays as usize);
        if sp.smooth {
            let closed = vf.is_closed(0.01);
            vf.enforce_reciprocity(closed);
        }
        vf
    };
    if analytic && sp.smooth {
        let closed = vf.is_closed(1e-9);
        vf.enforce_reciprocity(closed);
    }
    let enclosure = Enclosure::new(&vf, &eps).map_err(ctx)?;
    let solar = if sp.solar {
        let dir = sun_direction(sp.sun_azimuth, sp.sun_elevation);
        let ns = sp.sun_samples.round().max(16.0) as usize;
        Some((sp.sun_irradiance, solar_absorbed(&scene, &alpha, dir, 1.0, ns)))
    } else {
        None
    };
    Ok(S2sExpansion {
        comp_name: p.comp.name.clone(),
        ports: (0..n).map(|i| format!("s{}", i + 1)).collect(),
        names: surfaces.iter().map(|s| s.name.clone()).collect(),
        enclosure,
        c_surf: sp.c_surf,
        t0: sp.t0,
        t_env: sp.t_env,
        solar,
    })
}

/// Stamps a `th_s2s_enclosure` into the lumped thermal network with three caller-supplied callbacks:
/// * `ensure_node(port, label, add_cap, t0) -> TNode`: resolves the surface interface `port` to its wired thermal
///   node / FE surface (or a floating node when open), adds the heat capacity `add_cap` [J/K], initializes its
///   temperature to `t0` [K] when still unset, and registers the channel label `label` (`"<comp> [<surface>]"`).
/// * `add_rad(link_label, a, b, k, t_env)`: a radiative link `Q = k·(T_a⁴ − T_b⁴)` [W] with `k = K_ij·σ` [W/K⁴]
///   (`Path::Rad(k)`); `b = None` is the environment at `t_env` [K] (an open `th_radiation` end).
/// * `add_source(label, node, p)`: a heat source `p(t)` [W] at the node (solar absorption).
pub fn stamp_s2s_into_thermal_net<TNode, FNode, FLink, FSource>(
    p: &P<'_>,
    mut ensure_node: FNode,
    mut add_rad: FLink,
    mut add_source: FSource,
) -> Result<S2sExpansion, String>
where
    TNode: Copy,
    FNode: FnMut(&str, &str, f64, f64) -> Result<TNode, String>,
    FLink: FnMut(String, TNode, Option<TNode>, f64, f64) -> Result<(), String>,
    FSource: FnMut(String, TNode, FnSpec) -> Result<(), String>,
{
    let exp = expand_s2s(p)?;
    let n = exp.enclosure.n;
    let mut nodes: Vec<TNode> = Vec::with_capacity(n);
    for i in 0..n {
        let label = format!("{} [{}]", exp.comp_name, exp.names[i]);
        nodes.push(ensure_node(&exp.ports[i], &label, exp.c_surf, exp.t0)?);
    }
    let kmax = exp.enclosure.k.iter().chain(exp.enclosure.k_env.iter()).cloned().fold(0.0, f64::max);
    for i in 0..n {
        for j in i + 1..n {
            let k = exp.enclosure.k[i * n + j];
            if k > 1e-12 * kmax {
                add_rad(
                    format!("{} [{}-{}]", exp.comp_name, exp.names[i], exp.names[j]),
                    nodes[i],
                    Some(nodes[j]),
                    k * SIGMA,
                    exp.t_env,
                )?;
            }
        }
        let ke = exp.enclosure.k_env[i];
        if ke > 1e-12 * kmax {
            add_rad(format!("{} [{}-env]", exp.comp_name, exp.names[i]), nodes[i], None, ke * SIGMA, exp.t_env)?;
        }
    }
    if let Some((g, q)) = &exp.solar {
        for i in 0..n {
            if q[i] > 0.0 {
                add_source(format!("{} [{}] solar", exp.comp_name, exp.names[i]), nodes[i], scale_fn(g, q[i]))?;
            }
        }
    }
    Ok(exp)
}

/// Model checks of `th_s2s_enclosure` components (no ray casting).
pub fn validate_s2s(project: &crate::model::Project, out: &mut Vec<Issue>) {
    for c in project.components.iter().filter(|c| is_s2s(&c.kind)) {
        let p = P { comp: c, project, case: 0 };
        let err = |msg: String| Issue { error: true, comp: Some(c.id), conn: None, msg };
        if let Err(e) = build_surfaces(&p) {
            // the model check names the component itself
            out.push(err(e.strip_prefix(&format!("{}: ", c.name)).map(str::to_string).unwrap_or(e)));
            continue;
        }
        let num = |k: &str| p.num(k).unwrap_or(f64::NAN);
        if p.choice("view_method") == VF_METHODS[1] && p.choice("geometry") == GEOM_MODES[2] {
            out.push(err("closed-form view factors exist for the plates and box geometries only".to_string()));
        }
        if p.choice("view_method") == VF_METHODS[0] && !(100.0..=5.0e7).contains(&num("n_rays")) {
            out.push(err("rays per surface must lie in 100 … 5e7".to_string()));
        }
        if !(num("t_env") > 0.0) || !(num("T0") > 0.0) {
            out.push(err("environment and initial temperatures must be positive [K]".to_string()));
        }
        if !(num("c_surf") >= 0.0) {
            out.push(err("the surface heat capacity must not be negative".to_string()));
        }
        let wired = |iface: &str| {
            project.connections.iter().any(|cn| {
                (cn.a.comp == c.id && cn.a.interface == iface) || (cn.b.comp == c.id && cn.b.interface == iface)
            })
        };
        if !(1..=surface_count(c)).any(|i| wired(&format!("s{i}"))) {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "no surface interface is connected (the surfaces only exchange heat with each other and the environment)".to_string() });
        }
    }
}

#[cfg(test)]
mod mrt_tests {
    use super::*;

    #[test]
    fn mrt_isothermal_and_symmetric_cube_exact() {
        // Unit cube [0, 1]^3 with 6 inward-facing walls.
        let surfs = box_surfaces([1.0, 1.0, 1.0], [1.0; 6], [1.0; 6]);
        let scene = Scene::new(&surfs).expect("scene");

        // 1. Isothermal cube at T = 300 K => exact T_MRT = 300 K.
        let t_iso: f64 = 300.0;
        let j_iso = [SIGMA * t_iso.powi(4); 6];
        let mrt_iso = scene.mean_radiant_temperature([0.5, 0.5, 0.5], &j_iso, 4096);
        assert!((mrt_iso - t_iso).abs() < 1e-9, "isothermal MRT mismatch: {mrt_iso}");

        // 2. Center of cube sees every face with view factor 1/6.
        //    One hot wall at 400 K, five walls at 290 K => exact T_MRT = ((400^4 + 5*290^4)/6)^(1/4).
        let temps: [f64; 6] = [400.0, 290.0, 290.0, 290.0, 290.0, 290.0];
        let j_mix: Vec<f64> = temps.iter().map(|&t| SIGMA * t.powi(4)).collect();
        let expected = ((400.0_f64.powi(4) + 5.0 * 290.0_f64.powi(4)) / 6.0).powf(0.25);
        let mrt_ray = scene.mean_radiant_temperature([0.5, 0.5, 0.5], &j_mix, 16384);
        assert!((mrt_ray - expected).abs() < 0.25, "cube center MRT: ray={mrt_ray}, expected={expected}");

        let f_exact = [1.0 / 6.0; 6];
        let mrt_vf = mrt_from_view_factors(&f_exact, &j_mix);
        let mrt_vft = mrt_from_view_factors_temps(&f_exact, &temps);
        assert!((mrt_vf - expected).abs() < 1e-12);
        assert!((mrt_vft - expected).abs() < 1e-12);
    }
}

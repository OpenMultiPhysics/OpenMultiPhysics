//! Generic conforming multi-region 2D and 3D implicit signed-distance meshing.
//!
//! Wraps OpenMultiPhysics's Bronson lattice-cleaving infrastructure
//! ([`super::geom::MultiDomain`], [`super::mesh2d`], [`super::mesh3d`]) so arbitrary
//! closure-based or trait-object signed-distance functions (`Fn([f64; 2]) -> f64 + Sync`
//! and `Fn([f64; 3]) -> f64 + Sync`) can be meshed directly into conforming multi-region
//! finite-element meshes without B-rep or CSG primitive restrictions.
//!
//! # Governing Equations & Conventions
//!
//! * **Sign convention**: Each region signed distance $\phi_k : \mathbb{R}^d \to \mathbb{R}$ [m]
//!   is negative inside region $k$, zero on its boundary, and positive outside.
//! * **Priority-ordered multi-region domain** (Bronson et al., 2014, *Lattice Cleaving*,
//!   IEEE TVCG 20(2):223–237; Labelle & Shewchuk, 2007, *Isosurface Stuffing*, ACM TOG 26(3)):
//!   Given $M$ regions in painter's order (later entries override earlier ones), the effective
//!   signed distances are
//!   $$\tilde{\phi}_k(\mathbf{x}) = \max\!\Big(\phi_k(\mathbf{x}),\, \max_{j > k} \big(-\phi_j(\mathbf{x})\big)\Big), \qquad
//!     \tilde{\phi}_M(\mathbf{x}) = -\min_{0 \le k < M} \tilde{\phi}_k(\mathbf{x}),$$
//!   where label $M$ denotes exterior void. The material label is
//!   $L(\mathbf{x}) = \arg\min_{0 \le k \le M} \tilde{\phi}_k(\mathbf{x})$, the distance to the
//!   nearest interface or outer boundary is
//!   $d_{\Gamma}(\mathbf{x}) = \tfrac{1}{2}\big(\tilde{\phi}_{(1)}(\mathbf{x}) - \tilde{\phi}_{(0)}(\mathbf{x})\big) \ge 0$ [m],
//!   and the implicit seam between distinct labels $a$ and $b$ is $f_{ab}(\mathbf{x}) = \tilde{\phi}_a(\mathbf{x}) - \tilde{\phi}_b(\mathbf{x}) = 0$.
//! * **Thin-feature adaptive refinement** (Rivara, 1984, longest-edge bisection):
//!   Cells near interfaces are bisected conformingly whenever their longest edge exceeds
//!   $1.5\, h_{\text{target}}(\mathbf{x})$, with
//!   $$h_{\text{target}}(\mathbf{x}) = \min\!\big(h,\, h_{\min} + (g - 1)\, d_{\Gamma}(\mathbf{x})\big),$$
//!   and $h_{\min} \le t_{\text{thin}} / 3$ within the band $d_{\Gamma}(\mathbf{x}) < 1.5\, t_{\text{thin}}$
//!   when `thin_feature_size = Some(t_thin)` is provided.
//! * **Polar-structured sector pinning** ([`SectorPinSpec`]):
//!   For electric-machine sectors and cyclic disks on $[r_{\text{in}}, r_{\text{out}}] \times [\theta_{\text{start}}, \theta_{\text{end}}]$,
//!   the background triangulation is constructed on the exact polar lattice
//!   $$r_i = r_{\text{in}} + (r_{\text{out}} - r_{\text{in}})\frac{i}{n_{\text{rad}}}, \qquad
//!     \theta_j = \theta_{\text{start}} + (\theta_{\text{end}} - \theta_{\text{start}})\frac{j}{n_{\text{arc}}}, \qquad
//!     \mathbf{x}_{i,j} = \mathbf{c} + (r_i \cos\theta_j,\; r_i \sin\theta_j).$$
//!   Inner arc, outer arc, and radial boundary edges are protected from Rivara splitting, vertex
//!   warping, edge collapse, and smoothing, guaranteeing exact uniform angular spacing on
//!   $r = r_{\text{out}}$ (for 1D sliding-band mortar coupling), exact nodes on $r = r_{\text{in}}$,
//!   and exact node-for-node radial pairing on $\theta = \theta_{\text{start}}$ and
//!   $\theta = \theta_{\text{end}}$ (for static cyclic symmetry and anti-periodic EM BCs).

use super::geom::{MultiDomain, SdfEval, V2, V3};
use super::mesh2d::{
    DEPTH, TriMesh, WARP, area, collapse_short_edges_multiregion_2d_with_pins, d2,
    edge_root_fn_2d, ek, smooth_multiregion_2d_with_pins, tri_quality,
    tri_to_quad_multiregion_uv_with, triple_point_2d_tri,
};
use super::mesh3d::cleave_multiregion_3d_core;
use super::{ElemShape, Mesh, MeshParams, tet_volume};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

// ------------------------------------------------------------------ SDF wrappers

/// Wrapper adapting any 2D signed-distance function, closure, or trait object to [`SdfEval<V2>`].
pub struct FnSdf2D<F: ?Sized>(pub F);

impl<F: Clone> Clone for FnSdf2D<F> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<F: Copy> Copy for FnSdf2D<F> {}

impl<F: Fn([f64; 2]) -> f64 + Sync + ?Sized> FnSdf2D<F> {
    /// Evaluates the wrapped 2D signed distance function at `p` [m].
    #[inline]
    pub fn eval(&self, p: [f64; 2]) -> f64 {
        (self.0)(p)
    }
}

impl<F: Fn([f64; 2]) -> f64 + Sync + ?Sized> SdfEval<V2> for FnSdf2D<F> {
    #[inline]
    fn eval_sdf(&self, p: V2) -> f64 {
        (self.0)(p)
    }
}

/// Wrapper adapting any 3D signed-distance function, closure, or trait object to [`SdfEval<V3>`].
pub struct FnSdf3D<F: ?Sized>(pub F);

impl<F: Clone> Clone for FnSdf3D<F> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<F: Copy> Copy for FnSdf3D<F> {}

impl<F: Fn([f64; 3]) -> f64 + Sync + ?Sized> FnSdf3D<F> {
    /// Evaluates the wrapped 3D signed distance function at `p` [m].
    #[inline]
    pub fn eval(&self, p: [f64; 3]) -> f64 {
        (self.0)(p)
    }
}

impl<F: Fn([f64; 3]) -> f64 + Sync + ?Sized> SdfEval<V3> for FnSdf3D<F> {
    #[inline]
    fn eval_sdf(&self, p: V3) -> f64 {
        (self.0)(p)
    }
}

// ------------------------------------------------------------------ 2D options & sector pinning

/// Polar sector pinning specification for conforming background triangulations on
/// $[r_{\text{in}}, r_{\text{out}}] \times [\theta_{\text{start}}, \theta_{\text{end}}]$.
///
/// Distances `center`, `r_in`, `r_out` are in [m]; angles `theta_start`, `theta_end` are in [rad].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectorPinSpec {
    /// Polar origin `[cx, cy]` [m].
    pub center: [f64; 2],
    /// Inner radius `r_in` [m] (e.g. shaft bore radius; `r_in >= 0.0`).
    pub r_in: f64,
    /// Outer radius `r_out` [m] (e.g. air-gap sliding-band midline; `r_out > r_in`).
    pub r_out: f64,
    /// Start angle `theta_start` [rad].
    pub theta_start: f64,
    /// End angle `theta_end` [rad] (`theta_end > theta_start`, span `<= 2*PI`).
    pub theta_end: f64,
    /// Number of angular divisions along the circular arcs (`>= 1`).
    pub n_arc: usize,
    /// Number of radial rings between `r_in` and `r_out` (`>= 1`).
    pub n_rad: usize,
}

/// Options for [`mesh_implicit_multiregion_2d`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImplicitMesh2dOpts {
    /// Maximum number of Rivara longest-edge refinement passes near interfaces and thin features.
    pub refine_passes: usize,
    /// Optional target thin-feature thickness [m] (e.g. narrow rotor bridges or ribs).
    /// When set, cells within `1.5 * thin_feature_size` of an interface are refined toward
    /// `min(params.min_size, thin_feature_size / 3.0)` so narrow bridges receive at least ~3
    /// elements across their thickness.
    pub thin_feature_size: Option<f64>,
    /// Optional polar sector pinning specification. When `Some`, builds a polar-structured
    /// conforming background triangulation and pins the inner arc, outer arc, and radial
    /// periodic boundaries on their exact curves.
    pub sector_pin: Option<SectorPinSpec>,
}

impl Default for ImplicitMesh2dOpts {
    fn default() -> Self {
        Self {
            refine_passes: 6,
            thin_feature_size: None,
            sector_pin: None,
        }
    }
}

/// Extracted boundary node and edge sets for a polar-pinned sector mesh.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SectorBoundarySets {
    /// Node indices on the inner circular arc `r = r_in`, sorted by increasing angle `theta`.
    pub inner_arc_nodes: Vec<usize>,
    /// Node indices on the outer circular arc `r = r_out`, sorted by increasing angle `theta`.
    pub outer_arc_nodes: Vec<usize>,
    /// Outer arc boundary edges `[n0, n1, mid_or_u32max]` ordered by increasing angle `theta`,
    /// directly matching [`crate::mag::sliding::SlidingInterface`] (`u32::MAX` for linear edges,
    /// mid-edge node index for quadratic `Tri6`/`Quad8` edges).
    pub outer_arc_edges: Vec<[u32; 3]>,
    /// Exact radius-matched periodic pairs `(low_angle_node, high_angle_node)` sorted by
    /// increasing radius `r`.
    pub periodic_pairs: Vec<(usize, usize)>,
}

// Bitflags classifying pinned sector boundary curves on background and cut vertices.
const PIN_INNER: u8 = 1 << 0;
const PIN_OUTER: u8 = 1 << 1;
const PIN_TH_LO: u8 = 1 << 2;
const PIN_TH_HI: u8 = 1 << 3;

#[inline]
fn is_full_annulus(spec: &SectorPinSpec) -> bool {
    ((spec.theta_end - spec.theta_start) - 2.0 * PI).abs() <= 1e-9
}

fn validate_sector_spec(spec: &SectorPinSpec) -> Result<(), String> {
    if !spec.center[0].is_finite()
        || !spec.center[1].is_finite()
        || !spec.r_in.is_finite()
        || !spec.r_out.is_finite()
        || !spec.theta_start.is_finite()
        || !spec.theta_end.is_finite()
    {
        return Err("sector pin specification contains non-finite values".into());
    }
    if spec.r_in < 0.0 || !(spec.r_out > spec.r_in) {
        return Err("sector pin requires 0 <= r_in < r_out".into());
    }
    let dtheta = spec.theta_end - spec.theta_start;
    if !(dtheta > 0.0) || dtheta > 2.0 * PI + 1e-9 {
        return Err("sector pin requires 0 < theta_end - theta_start <= 2*pi".into());
    }
    if spec.n_arc == 0 || spec.n_rad == 0 {
        return Err("sector pin requires n_arc >= 1 and n_rad >= 1".into());
    }
    if is_full_annulus(spec) && spec.n_arc < 3 {
        return Err("full-annulus sector pin requires n_arc >= 3".into());
    }
    if dtheta / (spec.n_arc as f64) >= PI - 1e-6 {
        return Err("sector pin angular step (theta_end - theta_start) / n_arc must be < pi".into());
    }
    Ok(())
}

/// Converts Cartesian point `p` to polar `(r, theta)` with `theta` unwrapped continuously around
/// the sector midpoint `0.5 * (theta_start + theta_end)`.
#[inline]
fn sector_polar(p: V2, spec: &SectorPinSpec) -> (f64, f64) {
    let dx = p[0] - spec.center[0];
    let dy = p[1] - spec.center[1];
    let r = dx.hypot(dy);
    let mid = 0.5 * (spec.theta_start + spec.theta_end);
    let raw = dy.atan2(dx);
    let mut d = (raw - mid) % (2.0 * PI);
    if d > PI {
        d -= 2.0 * PI;
    } else if d <= -PI {
        d += 2.0 * PI;
    }
    (r, mid + d)
}

/// Projects point `p` radially onto the circle `(center, radius)`.
#[inline]
fn project_to_circle(p: V2, center: [f64; 2], radius: f64) -> V2 {
    let dx = p[0] - center[0];
    let dy = p[1] - center[1];
    let r = dx.hypot(dy);
    if r < 1e-300 {
        return [center[0] + radius, center[1]];
    }
    let s = radius / r;
    [center[0] + dx * s, center[1] + dy * s]
}

/// Computes the unit inward normal pointing from a pinned sector boundary point into the sector
/// interior, combining normals at sector corners.
fn sector_inward_normal(p: V2, tag: u8, spec: &SectorPinSpec) -> V2 {
    let mut nx = 0.0;
    let mut ny = 0.0;
    let dx = p[0] - spec.center[0];
    let dy = p[1] - spec.center[1];
    let r = dx.hypot(dy);
    if (tag & PIN_INNER) != 0 {
        if r > 1e-300 {
            nx += dx / r;
            ny += dy / r;
        } else {
            let mid = 0.5 * (spec.theta_start + spec.theta_end);
            nx += mid.cos();
            ny += mid.sin();
        }
    }
    if (tag & PIN_OUTER) != 0 && r > 1e-300 {
        nx -= dx / r;
        ny -= dy / r;
    }
    if (tag & PIN_TH_LO) != 0 {
        nx -= spec.theta_start.sin();
        ny += spec.theta_start.cos();
    }
    if (tag & PIN_TH_HI) != 0 {
        nx += spec.theta_end.sin();
        ny -= spec.theta_end.cos();
    }
    let len = nx.hypot(ny);
    if len > 1e-300 { [nx / len, ny / len] } else { [0.0, 0.0] }
}

/// Classifies a mesh vertex against a [`SectorPinSpec`] within geometric tolerance `tol` [m].
fn classify_sector_point(p: V2, spec: &SectorPinSpec, tol: f64) -> u8 {
    let dx = p[0] - spec.center[0];
    let dy = p[1] - spec.center[1];
    let r = dx.hypot(dy);
    let mut tag = 0u8;
    if (r - spec.r_in).abs() <= tol {
        tag |= PIN_INNER;
    }
    if (r - spec.r_out).abs() <= tol {
        tag |= PIN_OUTER;
    }
    if !is_full_annulus(spec) {
        let u_lo = [spec.theta_start.cos(), spec.theta_start.sin()];
        let n_lo = [-spec.theta_start.sin(), spec.theta_start.cos()];
        let proj_lo = dx * u_lo[0] + dy * u_lo[1];
        let perp_lo = dx * n_lo[0] + dy * n_lo[1];
        if proj_lo >= spec.r_in - tol && proj_lo <= spec.r_out + tol && perp_lo.abs() <= tol {
            tag |= PIN_TH_LO;
        }
        let u_hi = [spec.theta_end.cos(), spec.theta_end.sin()];
        let n_hi = [-spec.theta_end.sin(), spec.theta_end.cos()];
        let proj_hi = dx * u_hi[0] + dy * u_hi[1];
        let perp_hi = dx * n_hi[0] + dy * n_hi[1];
        if proj_hi >= spec.r_in - tol && proj_hi <= spec.r_out + tol && perp_hi.abs() <= tol {
            tag |= PIN_TH_HI;
        }
    }
    tag
}

/// Builds a polar-structured conforming background triangulation on
/// `[r_in, r_out] × [theta_start, theta_end]`, returning `(tri_mesh, pin_tags, locked_edges)`.
fn build_polar_background(
    spec: &SectorPinSpec,
) -> Result<(TriMesh, Vec<u8>, HashSet<(u32, u32)>), String> {
    validate_sector_spec(spec)?;
    let full = is_full_annulus(spec);
    let dtheta = spec.theta_end - spec.theta_start;
    let n_arc = spec.n_arc;
    let n_rad = spec.n_rad;
    let n_j = if full { n_arc } else { n_arc + 1 };
    let est_verts = (n_rad + 1).saturating_mul(n_j);
    if est_verts > 4_000_000 {
        return Err("polar sector grid exceeds 4,000,000 vertices".into());
    }

    let mut tm = TriMesh {
        v: Vec::with_capacity(est_verts),
        t: Vec::with_capacity(2 * n_rad * n_arc),
        alive: Vec::with_capacity(2 * n_rad * n_arc),
        et: HashMap::new(),
    };
    let mut pin_tags = Vec::with_capacity(est_verts);
    let mut locked = HashSet::new();

    if spec.r_in > 0.0 {
        for i in 0..=n_rad {
            let r = spec.r_in + (spec.r_out - spec.r_in) * (i as f64 / n_rad as f64);
            for j in 0..n_j {
                let th = spec.theta_start + dtheta * (j as f64 / n_arc as f64);
                tm.v.push([spec.center[0] + r * th.cos(), spec.center[1] + r * th.sin()]);
                let mut tag = 0u8;
                if i == 0 {
                    tag |= PIN_INNER;
                }
                if i == n_rad {
                    tag |= PIN_OUTER;
                }
                if !full && j == 0 {
                    tag |= PIN_TH_LO;
                }
                if !full && j == n_arc {
                    tag |= PIN_TH_HI;
                }
                pin_tags.push(tag);
            }
        }
        let vid = |i: usize, j: usize| (i * n_j + j) as u32;
        for i in 0..n_rad {
            for j in 0..n_arc {
                let j1 = if full { (j + 1) % n_arc } else { j + 1 };
                let p00 = vid(i, j);
                let p10 = vid(i + 1, j);
                let p11 = vid(i + 1, j1);
                let p01 = vid(i, j1);
                if (i + j) % 2 == 0 {
                    tm.add([p00, p10, p11]);
                    tm.add([p00, p11, p01]);
                } else {
                    tm.add([p00, p10, p01]);
                    tm.add([p10, p11, p01]);
                }
            }
        }
        for j in 0..n_arc {
            let j1 = if full { (j + 1) % n_arc } else { j + 1 };
            locked.insert(ek(vid(0, j), vid(0, j1)));
            locked.insert(ek(vid(n_rad, j), vid(n_rad, j1)));
        }
        if !full {
            for i in 0..n_rad {
                locked.insert(ek(vid(i, 0), vid(i + 1, 0)));
                locked.insert(ek(vid(i, n_arc), vid(i + 1, n_arc)));
            }
        }
    } else {
        // Degenerate inner radius r_in == 0: fan around the single center vertex 0.
        tm.v.push(spec.center);
        let center_tag = if full {
            PIN_INNER
        } else {
            PIN_INNER | PIN_TH_LO | PIN_TH_HI
        };
        pin_tags.push(center_tag);
        for i in 1..=n_rad {
            let r = spec.r_out * (i as f64 / n_rad as f64);
            for j in 0..n_j {
                let th = spec.theta_start + dtheta * (j as f64 / n_arc as f64);
                tm.v.push([spec.center[0] + r * th.cos(), spec.center[1] + r * th.sin()]);
                let mut tag = 0u8;
                if i == n_rad {
                    tag |= PIN_OUTER;
                }
                if !full && j == 0 {
                    tag |= PIN_TH_LO;
                }
                if !full && j == n_arc {
                    tag |= PIN_TH_HI;
                }
                pin_tags.push(tag);
            }
        }
        let vid = |i: usize, j: usize| (1 + (i - 1) * n_j + j) as u32;
        for j in 0..n_arc {
            let j1 = if full { (j + 1) % n_arc } else { j + 1 };
            tm.add([0, vid(1, j), vid(1, j1)]);
        }
        for i in 1..n_rad {
            for j in 0..n_arc {
                let j1 = if full { (j + 1) % n_arc } else { j + 1 };
                let p00 = vid(i, j);
                let p10 = vid(i + 1, j);
                let p11 = vid(i + 1, j1);
                let p01 = vid(i, j1);
                if (i + j) % 2 == 0 {
                    tm.add([p00, p10, p11]);
                    tm.add([p00, p11, p01]);
                } else {
                    tm.add([p00, p10, p01]);
                    tm.add([p10, p11, p01]);
                }
            }
        }
        for j in 0..n_arc {
            let j1 = if full { (j + 1) % n_arc } else { j + 1 };
            locked.insert(ek(vid(n_rad, j), vid(n_rad, j1)));
        }
        if !full {
            locked.insert(ek(0, vid(1, 0)));
            locked.insert(ek(0, vid(1, n_arc)));
            for i in 1..n_rad {
                locked.insert(ek(vid(i, 0), vid(i + 1, 0)));
                locked.insert(ek(vid(i, n_arc), vid(i + 1, n_arc)));
            }
        }
    }

    Ok((tm, pin_tags, locked))
}

/// Rivara longest-edge bisection starting at `e0` that never bisects any edge in `locked`.
///
/// Uses an $O(1)$ membership `HashSet` and stack-buffered triangle incidence to avoid heap
/// allocation per edge. When an incident triangle's longest edge is locked, propagation stops at
/// that triangle instead of aborting so free incident edges can still be refined conformingly
/// without splitting any locked boundary edge.
fn refine_edge_respecting_locks(tm: &mut TriMesh, e0: (u32, u32), locked: &HashSet<(u32, u32)>) {
    if locked.contains(&e0) {
        return;
    }

    let mut stack = vec![e0];
    let mut stack_set: HashSet<(u32, u32)> = HashSet::with_capacity(16);
    stack_set.insert(e0);
    let mut guard = 0usize;
    let mut overflow: Vec<u32> = Vec::new();

    while let Some(&e) = stack.last() {
        guard += 1;
        if guard > 1_000_000 || locked.contains(&e) {
            return;
        }
        let mut ts_buf = [0u32; 4];
        let ts_len: usize;
        let use_overflow: bool;
        match tm.et.get(&e) {
            Some(ts) if !ts.is_empty() => {
                ts_len = ts.len();
                if ts_len <= 4 {
                    ts_buf[..ts_len].copy_from_slice(ts);
                    use_overflow = false;
                } else {
                    overflow.clear();
                    overflow.extend_from_slice(ts);
                    use_overflow = true;
                }
            }
            _ => {
                if let Some(popped) = stack.pop() {
                    stack_set.remove(&popped);
                }
                continue;
            }
        }
        let ts_slice: &[u32] = if use_overflow {
            &overflow
        } else {
            &ts_buf[..ts_len]
        };

        // Propagate to the longest unlocked edge of any incident triangle whose longest edge is
        // longer than `e` and unlocked; triangles whose longest edge is locked are bisected
        // directly along `e`, strictly preserving mesh conformity and locked edges.
        let mut next_edge: Option<(u32, u32)> = None;
        for &t in ts_slice {
            let l = tm.longest(t);
            if l != e && !locked.contains(&l) && !stack_set.contains(&l) {
                next_edge = Some(l);
                break;
            }
        }
        if let Some(l) = next_edge {
            stack_set.insert(l);
            stack.push(l);
            continue;
        }

        let m = tm.v.len() as u32;
        let (a, b) = (tm.v[e.0 as usize], tm.v[e.1 as usize]);
        tm.v.push([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
        for &t in ts_slice {
            let old = tm.t[t as usize];
            tm.kill(t);
            let mut x = old;
            let mut y = old;
            for k in 0..3 {
                if old[k] == e.1 {
                    x[k] = m;
                }
                if old[k] == e.0 {
                    y[k] = m;
                }
            }
            tm.add(x);
            tm.add(y);
        }
        if let Some(popped) = stack.pop() {
            stack_set.remove(&popped);
        }
    }
}

/// Minimum ratio of curved `Tri6` Jacobian determinant to straight-sided corner Jacobian across
/// corners, edge midpoints, centroid, and interior sample points.
fn tri6_min_jacobian_ratio(pts: &[V2; 6]) -> f64 {
    let det0 = 2.0 * area(pts[0], pts[1], pts[2]);
    if !(det0 > 1e-300) {
        return 0.0;
    }
    const SAMPLES: [(f64, f64); 10] = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (0.5, 0.5),
        (0.0, 0.5),
        (1.0 / 3.0, 1.0 / 3.0),
        (1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0),
    ];
    let mut worst = f64::INFINITY;
    for (r, s) in SAMPLES {
        let l0 = 1.0 - r - s;
        let l1 = r;
        let l2 = s;
        let dnr = [
            1.0 - 4.0 * l0,
            4.0 * l1 - 1.0,
            0.0,
            4.0 * (l0 - l1),
            4.0 * l2,
            -4.0 * l2,
        ];
        let dns = [
            1.0 - 4.0 * l0,
            0.0,
            4.0 * l2 - 1.0,
            -4.0 * l1,
            4.0 * l1,
            4.0 * (l0 - l2),
        ];
        let (mut xr, mut yr, mut xs, mut ys) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..6 {
            xr += dnr[k] * pts[k][0];
            yr += dnr[k] * pts[k][1];
            xs += dns[k] * pts[k][0];
            ys += dns[k] * pts[k][1];
        }
        let det = xr * ys - yr * xs;
        worst = worst.min(det / det0);
    }
    worst
}

/// Minimum ratio of curved 8-node Serendipity `Quad8` Jacobian determinant to the mean straight
/// `Quad4` Jacobian (`Area / 4`) across the 4 corners and all 9 points of the 3x3 Gauss rule.
///
/// Node ordering matches [`ElemShape::Quad8`]: corners `0..4` CCW `(-1,-1), (1,-1), (1,1), (-1,1)`,
/// followed by mid-edges `4..8` on `0-1, 1-2, 2-3, 3-0`.
fn quad8_min_jacobian_ratio(pts: &[V2; 8]) -> f64 {
    let quad_area = area(pts[0], pts[1], pts[2]) + area(pts[0], pts[2], pts[3]);
    let det0 = 0.25 * quad_area;
    if !(det0 > 1e-300) {
        return 0.0;
    }
    const G: f64 = 0.7745966692414834; // sqrt(3 / 5)
    const SAMPLES: [(f64, f64); 13] = [
        (-1.0, -1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (-G, -G),
        (0.0, -G),
        (G, -G),
        (-G, 0.0),
        (0.0, 0.0),
        (G, 0.0),
        (-G, G),
        (0.0, G),
        (G, G),
    ];
    let mut worst = f64::INFINITY;
    for (xi, eta) in SAMPLES {
        let dxi = [
            0.25 * (1.0 - eta) * (2.0 * xi + eta),
            0.25 * (1.0 - eta) * (2.0 * xi - eta),
            0.25 * (1.0 + eta) * (2.0 * xi + eta),
            0.25 * (1.0 + eta) * (2.0 * xi - eta),
            -xi * (1.0 - eta),
            0.5 * (1.0 - eta * eta),
            -xi * (1.0 + eta),
            -0.5 * (1.0 - eta * eta),
        ];
        let deta = [
            0.25 * (1.0 - xi) * (xi + 2.0 * eta),
            0.25 * (1.0 + xi) * (-xi + 2.0 * eta),
            0.25 * (1.0 + xi) * (xi + 2.0 * eta),
            0.25 * (1.0 - xi) * (-xi + 2.0 * eta),
            -0.5 * (1.0 - xi * xi),
            -eta * (1.0 + xi),
            0.5 * (1.0 - xi * xi),
            -eta * (1.0 - xi),
        ];
        let (mut x_xi, mut y_xi, mut x_eta, mut y_eta) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..8 {
            x_xi += dxi[k] * pts[k][0];
            y_xi += dxi[k] * pts[k][1];
            x_eta += deta[k] * pts[k][0];
            y_eta += deta[k] * pts[k][1];
        }
        let det = x_xi * y_eta - y_xi * x_eta;
        worst = worst.min(det / det0);
    }
    worst
}

/// Projects point `seed` onto the zero contour `dom.interface_fn(ra, rb, x) == 0` via damped
/// Newton-Raphson along the finite-difference gradient.
fn project_interface_2d<S: SdfEval<V2>>(
    dom: &MultiDomain<'_, S, V2>,
    ra: usize,
    rb: usize,
    seed: V2,
    h: f64,
) -> Option<V2> {
    if h < 1e-12 {
        return None;
    }
    let eps = 1e-5 * h;
    let mut x = seed;
    for _ in 0..5 {
        let f = dom.interface_fn(ra, rb, x);
        if f.abs() < 1e-8 * h {
            break;
        }
        let gx = (dom.interface_fn(ra, rb, [x[0] + eps, x[1]])
            - dom.interface_fn(ra, rb, [x[0] - eps, x[1]]))
            / (2.0 * eps);
        let gy = (dom.interface_fn(ra, rb, [x[0], x[1] + eps])
            - dom.interface_fn(ra, rb, [x[0], x[1] - eps]))
            / (2.0 * eps);
        let gg = gx * gx + gy * gy;
        if gg < 1e-20 {
            return None;
        }
        x = [x[0] - gx * f / gg, x[1] - gy * f / gg];
    }
    if d2(x, seed) < 0.25 * h && dom.interface_fn(ra, rb, x).abs() < 1e-4 * h {
        Some(x)
    } else {
        None
    }
}

// ------------------------------------------------------------------ 2D implicit multi-region mesher

/// Meshes arbitrary priority-ordered 2D implicit SDF regions into a conforming multi-region
/// `Tri3`, `Tri6`, `Quad4`, or `Quad8` finite-element mesh with `Mesh::elem_region` populated
/// from each region's caller `u32` ID.
///
/// Later regions in `regions` override earlier ones (painter's order). When `opts.sector_pin`
/// is `Some(spec)`, a polar-structured conforming background triangulation is constructed on
/// `[r_in, r_out] × [theta_start, theta_end]` and its inner arc, outer arc, and radial periodic
/// boundaries are pinned on their exact geometric curves.
pub fn mesh_implicit_multiregion_2d(
    regions: &[(u32, &(dyn Fn([f64; 2]) -> f64 + Sync))],
    bbox: ([f64; 2], [f64; 2]),
    params: &MeshParams,
    opts: &ImplicitMesh2dOpts,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    if !(params.size > 0.0) || !params.size.is_finite() {
        return Err("element size must be positive and finite".into());
    }
    if regions.is_empty() {
        return Err("at least one 2D region is required".into());
    }
    let lin = params.shape.linear();
    if lin != ElemShape::Tri3 && lin != ElemShape::Quad4 {
        return Err(format!(
            "2D implicit meshing requires Tri3, Tri6, Quad4, or Quad8 (got {:?})",
            params.shape
        ));
    }
    let check_cancel = || super::cancelled() || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    let wrapped: Vec<_> = regions.iter().map(|&(id, f)| (id, FnSdf2D(f))).collect();
    let dom = MultiDomain::new(&wrapped);
    let h = params.size;
    let quad = lin == ElemShape::Quad4;

    // 1. Background triangulation (polar sector or Cartesian criss-cross lattice)
    let (mut tm, mut pin_tags, locked_edges) = if let Some(ref spec) = opts.sector_pin {
        build_polar_background(spec)?
    } else {
        let (lo, hi) = bbox;
        if !(hi[0] > lo[0] && hi[1] > lo[1])
            || !lo[0].is_finite()
            || !lo[1].is_finite()
            || !hi[0].is_finite()
            || !hi[1].is_finite()
        {
            return Err("invalid 2D bounding box".into());
        }
        let nx = ((hi[0] - lo[0]) / h).ceil() as usize + 3;
        let ny = ((hi[1] - lo[1]) / h).ceil() as usize + 3;
        if (nx + 1).saturating_mul(ny + 1) > 4_000_000 {
            return Err("element size too small for the multi-region 2D domain".into());
        }
        let ox = lo[0] - 0.5 * ((nx - 1) as f64 * h - (hi[0] - lo[0])) - 0.2763932 * h;
        let oy = lo[1] - 0.5 * ((ny - 1) as f64 * h - (hi[1] - lo[1])) - 0.1458980 * h;
        let id = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
        let mut tm = TriMesh {
            v: Vec::with_capacity((nx + 1) * (ny + 1)),
            t: Vec::new(),
            alive: Vec::new(),
            et: HashMap::new(),
        };
        for i in 0..=nx {
            for j in 0..=ny {
                tm.v.push([ox + i as f64 * h, oy + j as f64 * h]);
            }
        }
        let mut corner_sdf = vec![f64::NAN; tm.v.len()];
        let mut get_corner_sdf = |k: u32, verts: &[V2]| -> f64 {
            let ku = k as usize;
            let v = corner_sdf[ku];
            if v.is_nan() {
                let s = dom.union_sdf(verts[ku]);
                corner_sdf[ku] = s;
                s
            } else {
                v
            }
        };
        for i in 0..nx {
            for j in 0..ny {
                let c = [ox + (i as f64 + 0.5) * h, oy + (j as f64 + 0.5) * h];
                let c00 = id(i, j);
                let c10 = id(i + 1, j);
                let c11 = id(i + 1, j + 1);
                let c01 = id(i, j + 1);
                // Require both the cell center and all 4 cell corners to lie strictly outside
                // so non-Eikonal SDFs are never accidentally culled.
                if dom.union_sdf(c) > 1.5 * h
                    && get_corner_sdf(c00, &tm.v) > 0.0
                    && get_corner_sdf(c10, &tm.v) > 0.0
                    && get_corner_sdf(c11, &tm.v) > 0.0
                    && get_corner_sdf(c01, &tm.v) > 0.0
                {
                    continue;
                }
                if (i + j) % 2 == 0 {
                    tm.add([c00, c10, c11]);
                    tm.add([c00, c11, c01]);
                } else {
                    tm.add([c00, c10, c01]);
                    tm.add([c10, c11, c01]);
                }
            }
        }
        let tags = vec![0u8; tm.v.len()];
        (tm, tags, HashSet::new())
    };

    // 2. Rivara longest-edge refinement near interfaces and thin features
    let mut hmin = params.min_size.clamp(h * 0.01, h);
    if let Some(tf) = opts.thin_feature_size
        && tf > 0.0
    {
        hmin = hmin.min((tf / 3.0).max(h * 0.005));
    }
    let g = params.growth.max(1.0);
    let need_refine = opts.refine_passes > 0
        && (hmin < 0.99 * h || opts.thin_feature_size.is_some_and(|tf| tf > 0.0));
    if need_refine {
        let mut start = 0usize;
        for _pass in 0..opts.refine_passes {
            if check_cancel() {
                return Err(super::CANCELLED.into());
            }
            let end = tm.t.len();
            let mut todo = Vec::new();
            let mut queued: HashSet<(u32, u32)> = HashSet::new();
            for idt in start..end {
                if !tm.alive[idt] {
                    continue;
                }
                let t = tm.t[idt];
                let c = [
                    (tm.v[t[0] as usize][0] + tm.v[t[1] as usize][0] + tm.v[t[2] as usize][0]) / 3.0,
                    (tm.v[t[0] as usize][1] + tm.v[t[1] as usize][1] + tm.v[t[2] as usize][1]) / 3.0,
                ];
                // Select the longest unlocked edge so triangles incident to locked boundary
                // curves can still refine their free edges near thin features.
                let (e, l) = if locked_edges.is_empty() {
                    let e = tm.longest(idt as u32);
                    (e, d2(tm.v[e.0 as usize], tm.v[e.1 as usize]))
                } else {
                    let mut best: Option<((u32, u32), f64)> = None;
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        let edge = ek(a, b);
                        if locked_edges.contains(&edge) {
                            continue;
                        }
                        let len = d2(tm.v[edge.0 as usize], tm.v[edge.1 as usize]);
                        if best.is_none_or(|(_, bl)| len > bl) {
                            best = Some((edge, len));
                        }
                    }
                    let Some(pair) = best else {
                        continue;
                    };
                    pair
                };
                let (ud, sd) = dom.union_and_iface_dist(c);
                if opts.sector_pin.is_none() && ud > l {
                    continue;
                }
                let mut target = (hmin + (g - 1.0) * sd).min(h);
                if let Some(tf) = opts.thin_feature_size
                    && tf > 0.0
                    && sd < 1.5 * tf
                {
                    target = target.min(hmin);
                }
                if l > 1.5 * target && queued.insert(e) {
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
                if locked_edges.is_empty() {
                    tm.refine_edge(e);
                } else {
                    refine_edge_respecting_locks(&mut tm, e, &locked_edges);
                }
            }
            if tm.t.len() > 2_000_000 {
                return Err("2D implicit refinement exceeded 2,000,000 background triangles".into());
            }
        }
    }
    pin_tags.resize(tm.v.len(), 0);

    // 3. Evaluate region labels and interface distances on active vertices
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

    let sector_nudge_eps = opts.sector_pin.map(|spec| {
        let dr = (spec.r_out - spec.r_in) / spec.n_rad as f64;
        let ds = spec.r_out * (spec.theta_end - spec.theta_start) / spec.n_arc as f64;
        (1e-6 * dr.min(ds)).max(1e-12 * spec.r_out.max(1.0))
    });
    let eval_active = |&k: &u32| {
        let ku = k as usize;
        let p = tm.v[ku];
        if let (Some(spec), Some(eps)) = (opts.sector_pin, sector_nudge_eps)
            && pin_tags[ku] != 0
        {
            // Nudge slightly inward along the sector interior normal so SDFs whose zero level
            // coincides with r_in, r_out, theta_start, or theta_end resolve cleanly and
            // symmetrically across periodic boundaries.
            let n = sector_inward_normal(p, pin_tags[ku], &spec);
            return dom.label_dist([p[0] + eps * n[0], p[1] + eps * n[1]]);
        }
        dom.label_dist(p)
    };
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

    let mut cand: Vec<[u32; 3]> = Vec::new();
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        let mut t = tm.t[idt];
        if t.iter().any(|&k| labels[k as usize] < dom.m) {
            if area(tm.v[t[0] as usize], tm.v[t[1] as usize], tm.v[t[2] as usize]) < 0.0 {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    // 4. 2-ring pure-2-label safe warping (never warps pinned sector boundary vertices)
    let mut verts = tm.v;
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n_grid_v];
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); n_grid_v];
    for (ti, t) in cand.iter().enumerate() {
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            nb[u as usize].push(v);
            nb[v as usize].push(u);
            vt[u as usize].push(ti);
        }
    }
    for ls in &mut nb {
        if ls.len() > 1 {
            ls.sort_unstable();
            ls.dedup();
        }
    }

    let mut pure_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut order: Vec<u32> = Vec::new();
    for v in 0..n_grid_v {
        if nb[v].is_empty() || pin_tags[v] != 0 {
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
            let ok = nb[v].iter().all(|&w| {
                nb[w as usize].iter().all(|&u| s1.contains(&labels[u as usize]))
            });
            if ok {
                let (a, b) = (s1[0].min(s1[1]), s1[0].max(s1[1]));
                pure_pair[v] = Some((a, b));
                order.push(v as u32);
            }
        }
    }

    let mut zero_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut warp_cuts: HashMap<(u32, u32), V2> = HashMap::new();
    order.sort_by(|&a, &b| {
        psi_dist[a as usize]
            .total_cmp(&psi_dist[b as usize])
            .then(a.cmp(&b))
    });

    for v in order {
        let vu = v as usize;
        let (a, b) = pure_pair[vu].unwrap();
        if nb[vu]
            .iter()
            .any(|&w| zero_pair[w as usize].is_some_and(|p| p != (a, b)))
        {
            continue;
        }
        let x0 = verts[vu];
        let mut best: Option<(f64, V2)> = None;
        for &w in &nb[vu] {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                continue;
            }
            let key = ek(v, w);
            let c = *warp_cuts.entry(key).or_insert_with(|| {
                edge_root_fn_2d(&dom, labels[vu], labels[wu], verts[vu], verts[wu]).0
            });
            let frac = d2(c, x0) / d2(verts[wu], x0).max(1e-300);
            if frac < WARP && best.is_none_or(|bn| frac < bn.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        let dv = [c[0] - x0[0], c[1] - x0[1]];
        let dv_len = dv[0].hypot(dv[1]);
        if nb[vu].iter().any(|&w| {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                return false;
            }
            let dw = [verts[wu][0] - x0[0], verts[wu][1] - x0[1]];
            let dw_len = dw[0].hypot(dw[1]);
            (dw[0] * dv[0] + dw[1] * dv[1]) < -0.1 * dv_len * dw_len
        }) {
            continue;
        }
        verts[vu] = c;
        let mut ok = true;
        for &ti in &vt[vu] {
            let t = cand[ti];
            let p = [
                verts[t[0] as usize],
                verts[t[1] as usize],
                verts[t[2] as usize],
            ];
            let ar = area(p[0], p[1], p[2]);
            if !ar.is_finite() || ar <= 1e-18 || tri_quality(p[0], p[1], p[2]) <= 1e-3 {
                ok = false;
                break;
            }
            let has_other = t.iter().any(|&k| k != v && zero_pair[k as usize].is_none());
            if !has_other {
                let size = (d2(p[0], p[1]) + d2(p[1], p[2]) + d2(p[2], p[0])) / 3.0;
                let cen = [
                    (p[0][0] + p[1][0] + p[2][0]) / 3.0,
                    (p[0][1] + p[1][1] + p[2][1]) / 3.0,
                ];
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

    // 5. Conforming multi-label triangle cleaving
    let mut edge_cut_id: HashMap<(u32, u32), u32> = HashMap::new();
    let get_edge_cut = |u: u32,
                        v: u32,
                        verts: &mut Vec<V2>,
                        tags: &mut Vec<u8>,
                        cache: &mut HashMap<(u32, u32), u32>|
     -> u32 {
        let key = ek(u, v);
        if let Some(&id) = cache.get(&key) {
            return id;
        }
        let (ua, va) = (key.0 as usize, key.1 as usize);
        let pa = verts[ua];
        let pb = verts[va];
        let shared_pin = tags[ua] & tags[va];
        let pt = if let Some(spec) = opts.sector_pin
            && shared_pin != 0
        {
            // Evaluate along an inwardly nudged line parallel to the pinned sector curve so
            // SDFs clipped to the sector keep a non-degenerate interface crossing.
            let mid = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
            let n = sector_inward_normal(mid, shared_pin, &spec);
            let eps = (1e-6 * d2(pa, pb)).max(1e-12 * spec.r_out.max(1.0));
            let pa_in = [pa[0] + eps * n[0], pa[1] + eps * n[1]];
            let pb_in = [pb[0] + eps * n[0], pb[1] + eps * n[1]];
            let (_, t_raw) = edge_root_fn_2d(&dom, labels[ua], labels[va], pa_in, pb_in);
            let t = t_raw.clamp(1e-6, 1.0 - 1e-6);
            let q = [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t];
            if (shared_pin & (PIN_TH_LO | PIN_TH_HI)) != 0 {
                q
            } else if (shared_pin & PIN_OUTER) != 0 {
                project_to_circle(q, spec.center, spec.r_out)
            } else if (shared_pin & PIN_INNER) != 0 && spec.r_in > 0.0 {
                project_to_circle(q, spec.center, spec.r_in)
            } else {
                q
            }
        } else {
            let (mut pt, t) = edge_root_fn_2d(&dom, labels[ua], labels[va], pa, pb);
            if t < 1e-6 {
                pt = [pa[0] + (pb[0] - pa[0]) * 1e-6, pa[1] + (pb[1] - pa[1]) * 1e-6];
            } else if t > 1.0 - 1e-6 {
                pt = [
                    pa[0] + (pb[0] - pa[0]) * (1.0 - 1e-6),
                    pa[1] + (pb[1] - pa[1]) * (1.0 - 1e-6),
                ];
            }
            pt
        };
        let idx = verts.len() as u32;
        verts.push(pt);
        tags.push(shared_pin);
        cache.insert(key, idx);
        idx
    };

    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut out_regs: Vec<usize> = Vec::new();
    let mut rejected = 0usize;
    let emit = |t: [u32; 3],
                reg: usize,
                verts: &[V2],
                out_t: &mut Vec<[u32; 3]>,
                out_r: &mut Vec<usize>,
                rej: &mut usize| {
        if reg >= dom.m {
            return;
        }
        if area(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) <= 0.0 {
            *rej += 1;
            return;
        }
        out_t.push(t);
        out_r.push(reg);
    };
    let emit_quad = |q: [u32; 4],
                     reg: usize,
                     verts: &[V2],
                     out_t: &mut Vec<[u32; 3]>,
                     out_r: &mut Vec<usize>,
                     rej: &mut usize| {
        let m = *q.iter().min().unwrap();
        if m == q[0] || m == q[2] {
            emit([q[0], q[1], q[2]], reg, verts, out_t, out_r, rej);
            emit([q[0], q[2], q[3]], reg, verts, out_t, out_r, rej);
        } else {
            emit([q[1], q[2], q[3]], reg, verts, out_t, out_r, rej);
            emit([q[1], q[3], q[0]], reg, verts, out_t, out_r, rej);
        }
    };

    for t in cand {
        let mut z_vs = [0u32; 3];
        let mut nz = 0usize;
        for &k in &t {
            if zero_pair[k as usize].is_some() {
                z_vs[nz] = k;
                nz += 1;
            }
        }
        if nz > 0 {
            let (a, b) = zero_pair[z_vs[0] as usize].unwrap();
            let mut na = 0usize;
            let mut nb_c = 0usize;
            for &k in &t {
                if zero_pair[k as usize].is_none() {
                    let lk = labels[k as usize];
                    if lk == a {
                        na += 1;
                    } else if lk == b {
                        nb_c += 1;
                    }
                }
            }
            if na == 0 && nb_c == 0 {
                let cen = [
                    (verts[t[0] as usize][0] + verts[t[1] as usize][0] + verts[t[2] as usize][0])
                        / 3.0,
                    (verts[t[0] as usize][1] + verts[t[1] as usize][1] + verts[t[2] as usize][1])
                        / 3.0,
                ];
                let l = dom.label(cen);
                emit(t, l, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if nb_c == 0 {
                emit(t, a, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if na == 0 {
                emit(t, b, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if na == 1 && nb_c == 1 && nz == 1 {
                let zi = t.iter().position(|&k| k == z_vs[0]).unwrap();
                let (z, u, w) = (t[zi], t[(zi + 1) % 3], t[(zi + 2) % 3]);
                let c = get_edge_cut(u, w, &mut verts, &mut pin_tags, &mut edge_cut_id);
                emit(
                    [z, u, c],
                    labels[u as usize],
                    &verts,
                    &mut out_tris,
                    &mut out_regs,
                    &mut rejected,
                );
                emit(
                    [z, c, w],
                    labels[w as usize],
                    &verts,
                    &mut out_tris,
                    &mut out_regs,
                    &mut rejected,
                );
            }
            continue;
        }

        let ls = [
            labels[t[0] as usize],
            labels[t[1] as usize],
            labels[t[2] as usize],
        ];
        let mut uniq = [0usize; 3];
        let mut n_uniq = 0usize;
        for &l in &ls {
            if !uniq[..n_uniq].contains(&l) {
                uniq[n_uniq] = l;
                n_uniq += 1;
            }
        }
        if n_uniq == 1 {
            emit(t, uniq[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
        } else if n_uniq == 2 {
            let c0 = ls.iter().filter(|&&l| l == uniq[0]).count();
            let (maj, mn) = if c0 == 2 {
                (uniq[0], uniq[1])
            } else {
                (uniq[1], uniq[0])
            };
            let bi = ls.iter().position(|&l| l == mn).unwrap();
            let (b_v, a0, a1) = (t[bi], t[(bi + 1) % 3], t[(bi + 2) % 3]);
            let ca = get_edge_cut(b_v, a0, &mut verts, &mut pin_tags, &mut edge_cut_id);
            let cb = get_edge_cut(b_v, a1, &mut verts, &mut pin_tags, &mut edge_cut_id);
            emit([b_v, ca, cb], mn, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit_quad(
                [a0, a1, cb, ca],
                maj,
                &verts,
                &mut out_tris,
                &mut out_regs,
                &mut rejected,
            );
        } else {
            let (v0, v1, v2) = (t[0], t[1], t[2]);
            let c01 = get_edge_cut(v0, v1, &mut verts, &mut pin_tags, &mut edge_cut_id);
            let c12 = get_edge_cut(v1, v2, &mut verts, &mut pin_tags, &mut edge_cut_id);
            let c20 = get_edge_cut(v2, v0, &mut verts, &mut pin_tags, &mut edge_cut_id);
            let tp = triple_point_2d_tri(
                &dom,
                ls,
                [
                    verts[v0 as usize],
                    verts[v1 as usize],
                    verts[v2 as usize],
                ],
            );
            let ti = verts.len() as u32;
            verts.push(tp);
            pin_tags.push(0);
            emit([v0, c01, ti], ls[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v0, ti, c20], ls[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v1, c12, ti], ls[1], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v1, ti, c01], ls[1], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v2, c20, ti], ls[2], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v2, ti, c12], ls[2], &verts, &mut out_tris, &mut out_regs, &mut rejected);
        }
    }

    if out_tris.is_empty() {
        return Err("implicit multi-region 2D meshing produced no elements".into());
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    // 6. Post-cleaving edge collapse & interface-preserving smoothing (respecting pinned vertices)
    let pinned: Vec<bool> = pin_tags.iter().map(|&tag| tag != 0).collect();
    collapse_short_edges_multiregion_2d_with_pins(
        &verts,
        &mut out_tris,
        &mut out_regs,
        &dom,
        &pinned,
    );
    smooth_multiregion_2d_with_pins(&mut verts, &out_tris, &out_regs, &dom, &pinned);

    // 7. Optional Quad4 conversion preserving exact pinned sector arcs & radial rays
    let (final_uv, final_elems, final_reg_idx, shape) = if quad {
        let (qv, qelems, qregs) = if let Some(spec) = opts.sector_pin {
            let pin_mid = |a: u32, b: u32, pa: V2, pb: V2| -> Option<V2> {
                let shared = pin_tags.get(a as usize).copied().unwrap_or(0)
                    & pin_tags.get(b as usize).copied().unwrap_or(0);
                if shared == 0 {
                    return None;
                }
                let mid = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
                if (shared & (PIN_TH_LO | PIN_TH_HI)) != 0 {
                    Some(mid)
                } else if (shared & PIN_OUTER) != 0 {
                    Some(project_to_circle(mid, spec.center, spec.r_out))
                } else if (shared & PIN_INNER) != 0 && spec.r_in > 0.0 {
                    Some(project_to_circle(mid, spec.center, spec.r_in))
                } else {
                    Some(mid)
                }
            };
            tri_to_quad_multiregion_uv_with(&verts, &out_tris, &out_regs, &dom, Some(&pin_mid))
        } else {
            tri_to_quad_multiregion_uv_with(&verts, &out_tris, &out_regs, &dom, None)
        };
        (qv, qelems, qregs, ElemShape::Quad4)
    } else {
        (
            verts,
            out_tris.into_iter().map(|t| t.to_vec()).collect(),
            out_regs,
            ElemShape::Tri3,
        )
    };

    let mut m = Mesh {
        nodes: final_uv.into_iter().map(|q| [q[0], q[1], 0.0]).collect(),
        elems: final_elems,
        shape,
        elem_region: final_reg_idx.into_iter().map(|idx| regions[idx].0).collect(),
        ..Default::default()
    };
    if rejected > 0 {
        m.warnings.push(format!(
            "rejected {rejected} non-positive cut triangle(s) in implicit multi-region 2D mesh"
        ));
    }
    m.compact();

    // 8. Optional quadratic promotion (Tri6 / Quad8) with pinned-curve exactness & Jacobian guard
    let target_shape = params.shape;
    if target_shape != m.shape {
        m.to_quadratic(target_shape, &|_| None);

        // Classify edges by incident region indices so boundary and 2-region interface mid-nodes
        // project accurately onto curved interfaces without distorting straight interior edges.
        let mut edge_regs: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        let lin_faces = target_shape.linear().faces();
        let reg_id_to_idx: HashMap<u32, usize> = regions
            .iter()
            .enumerate()
            .map(|(idx, &(rid, _))| (rid, idx))
            .collect();
        for (ei, e) in m.elems.iter().enumerate() {
            let r_idx = reg_id_to_idx.get(&m.elem_region[ei]).copied().unwrap_or(0);
            for f in lin_faces {
                edge_regs.entry(ek(e[f[0]], e[f[1]])).or_default().push(r_idx);
            }
        }

        let mids = target_shape.mid_edges();
        let n_lin = target_shape.linear().n_nodes();
        let mut done = vec![false; m.nodes.len()];
        let mut moved_soft: Vec<Option<V3>> = vec![None; m.nodes.len()];
        let pin_tol = opts
            .sector_pin
            .map(|spec| (1e-7 * spec.r_out.max(1.0)).min(1e-4 * (spec.r_out - spec.r_in)))
            .unwrap_or(0.0);

        for ei in 0..m.elems.len() {
            for (mi, me) in mids.iter().enumerate() {
                let a = m.elems[ei][me[0]];
                let b = m.elems[ei][me[1]];
                let c = m.elems[ei][n_lin + mi];
                if done[c as usize] {
                    continue;
                }
                done[c as usize] = true;
                let pa = [m.nodes[a as usize][0], m.nodes[a as usize][1]];
                let pb = [m.nodes[b as usize][0], m.nodes[b as usize][1]];
                let chord = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];

                if let Some(spec) = opts.sector_pin {
                    let ta = classify_sector_point(pa, &spec, pin_tol);
                    let tb = classify_sector_point(pb, &spec, pin_tol);
                    let shared = ta & tb;
                    if (shared & (PIN_TH_LO | PIN_TH_HI)) != 0 {
                        // Exact straight midpoint on radial periodic boundary.
                        m.nodes[c as usize] = [chord[0], chord[1], 0.0];
                        continue;
                    }
                    if (shared & PIN_OUTER) != 0 {
                        let q = project_to_circle(chord, spec.center, spec.r_out);
                        m.nodes[c as usize] = [q[0], q[1], 0.0];
                        continue;
                    }
                    if (shared & PIN_INNER) != 0 && spec.r_in > 0.0 {
                        let q = project_to_circle(chord, spec.center, spec.r_in);
                        m.nodes[c as usize] = [q[0], q[1], 0.0];
                        continue;
                    }
                }

                let Some(rs) = edge_regs.get(&ek(a, b)) else {
                    continue;
                };
                let pair = if rs.len() == 1 {
                    Some((rs[0], dom.m))
                } else if rs.len() == 2 && rs[0] != rs[1] {
                    Some((rs[0].min(rs[1]), rs[0].max(rs[1])))
                } else {
                    None
                };
                if let Some((ra, rb)) = pair {
                    let l = d2(pa, pb);
                    if let Some(q) = project_interface_2d(&dom, ra, rb, chord, l) {
                        moved_soft[c as usize] = Some(m.nodes[c as usize]);
                        m.nodes[c as usize] = [q[0], q[1], 0.0];
                    }
                }
            }
        }

        // Revert any soft-curved mid-edge node that would degrade a Tri6 or Quad8 Jacobian below 5%.
        if target_shape == ElemShape::Tri6 || target_shape == ElemShape::Quad8 {
            for _ in 0..4 {
                let mut any = false;
                for e in &m.elems {
                    let ok = match target_shape {
                        ElemShape::Tri6 => {
                            let pts: [V2; 6] = std::array::from_fn(|k| {
                                let n = m.nodes[e[k] as usize];
                                [n[0], n[1]]
                            });
                            tri6_min_jacobian_ratio(&pts) > 0.05
                        }
                        ElemShape::Quad8 => {
                            let pts: [V2; 8] = std::array::from_fn(|k| {
                                let n = m.nodes[e[k] as usize];
                                [n[0], n[1]]
                            });
                            quad8_min_jacobian_ratio(&pts) > 0.05
                        }
                        _ => true,
                    };
                    if ok {
                        continue;
                    }
                    for mi in 0..mids.len() {
                        let mid_id = e[n_lin + mi] as usize;
                        if let Some(ch) = moved_soft[mid_id].take() {
                            m.nodes[mid_id] = ch;
                            any = true;
                        }
                    }
                }
                if !any {
                    break;
                }
            }
        }
    }

    m.finalize();
    Ok(m)
}

// ------------------------------------------------------------------ sector boundary extraction

/// Extracts sorted inner arc nodes, outer arc nodes, outer arc edges (in
/// [`crate::mag::sliding::SlidingInterface`] `[n0, n1, mid_or_u32max]` format), and exact
/// radius-matched periodic node pairs `(low_angle_node, high_angle_node)` from a 2D sector mesh.
pub fn extract_sector_boundary_sets(
    mesh: &Mesh,
    spec: &SectorPinSpec,
    tol: f64,
) -> SectorBoundarySets {
    let tol = tol.abs();
    let full = is_full_annulus(spec);
    let mut inner: Vec<(f64, usize)> = Vec::new();
    let mut outer: Vec<(f64, usize)> = Vec::new();
    let mut lo_wall: Vec<(f64, usize)> = Vec::new();
    let mut hi_wall: Vec<(f64, usize)> = Vec::new();

    let u_lo = [spec.theta_start.cos(), spec.theta_start.sin()];
    let n_lo = [-spec.theta_start.sin(), spec.theta_start.cos()];
    let u_hi = [spec.theta_end.cos(), spec.theta_end.sin()];
    let n_hi = [-spec.theta_end.sin(), spec.theta_end.cos()];

    for (idx, n) in mesh.nodes.iter().enumerate() {
        let p = [n[0], n[1]];
        let (r, th) = sector_polar(p, spec);
        let ang_tol = (tol / r.max(1e-12)).max(1e-9);
        let in_sector =
            full || (th >= spec.theta_start - ang_tol && th <= spec.theta_end + ang_tol);

        if (r - spec.r_in).abs() <= tol && (spec.r_in <= tol || in_sector) {
            inner.push((th, idx));
        }
        if (r - spec.r_out).abs() <= tol && in_sector {
            outer.push((th, idx));
        }
        if !full {
            let dx = p[0] - spec.center[0];
            let dy = p[1] - spec.center[1];
            let proj_lo = dx * u_lo[0] + dy * u_lo[1];
            let perp_lo = dx * n_lo[0] + dy * n_lo[1];
            if proj_lo >= spec.r_in - tol
                && proj_lo <= spec.r_out + tol
                && perp_lo.abs() <= tol
                && (spec.r_in > 0.0 || proj_lo > tol)
            {
                lo_wall.push((proj_lo, idx));
            }
            let proj_hi = dx * u_hi[0] + dy * u_hi[1];
            let perp_hi = dx * n_hi[0] + dy * n_hi[1];
            if proj_hi >= spec.r_in - tol
                && proj_hi <= spec.r_out + tol
                && perp_hi.abs() <= tol
                && (spec.r_in > 0.0 || proj_hi > tol)
            {
                hi_wall.push((proj_hi, idx));
            }
        }
    }

    inner.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    outer.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    lo_wall.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    hi_wall.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    // Pair low-angle and high-angle radial boundary nodes by matching radius within `tol`
    // using an O(N) two-pointer sweep over the radius-sorted walls.
    let mut periodic_pairs = Vec::new();
    if !full && !lo_wall.is_empty() && !hi_wall.is_empty() {
        let mut used_hi = vec![false; hi_wall.len()];
        let mut hi_start = 0usize;
        for &(r_lo, id_lo) in &lo_wall {
            while hi_start < hi_wall.len() && hi_wall[hi_start].0 < r_lo - tol {
                hi_start += 1;
            }
            let mut best: Option<(f64, usize, usize)> = None;
            let mut j = hi_start;
            while j < hi_wall.len() && hi_wall[j].0 <= r_lo + tol {
                let (r_hi, id_hi) = hi_wall[j];
                if !used_hi[j] && id_hi != id_lo {
                    let dr = (r_hi - r_lo).abs();
                    if best.is_none_or(|b| dr < b.0) {
                        best = Some((dr, j, id_hi));
                    }
                }
                j += 1;
            }
            if let Some((_, hi_pos, id_hi)) = best {
                used_hi[hi_pos] = true;
                periodic_pairs.push((id_lo, id_hi));
            }
        }
    }

    // Extract outer arc boundary edges in `[n0, n1, mid_or_u32max]` format.
    let raw_bedges: Vec<[u32; 3]> = if !mesh.bfaces.is_empty() {
        mesh.bfaces
            .iter()
            .filter_map(|bf| {
                if bf.nodes.len() >= 2 {
                    let mid = if bf.nodes.len() >= 3 {
                        bf.nodes[2]
                    } else {
                        u32::MAX
                    };
                    Some([bf.nodes[0], bf.nodes[1], mid])
                } else {
                    None
                }
            })
            .collect()
    } else {
        // Fallback when called on an unfinalized mesh.
        let lin = mesh.shape.linear();
        let lin_faces = lin.faces();
        let mids = mesh.shape.mid_edges();
        let n_lin = lin.n_nodes();
        let mut edge_cnt: HashMap<(u32, u32), (usize, [u32; 3])> = HashMap::new();
        for e in &mesh.elems {
            for f in lin_faces {
                let a = e[f[0]];
                let b = e[f[1]];
                let mid = mids
                    .iter()
                    .position(|me| {
                        (me[0] == f[0] && me[1] == f[1]) || (me[0] == f[1] && me[1] == f[0])
                    })
                    .map(|mi| e[n_lin + mi])
                    .unwrap_or(u32::MAX);
                let ent = edge_cnt.entry(ek(a, b)).or_insert((0, [a, b, mid]));
                ent.0 += 1;
            }
        }
        edge_cnt
            .into_values()
            .filter_map(|(cnt, ed)| (cnt == 1).then_some(ed))
            .collect()
    };

    let ang_tol_out = (tol / spec.r_out.max(1e-12)).max(1e-9);
    let mut arc_edges_sorted: Vec<(f64, [u32; 3])> = Vec::new();
    for [mut n0, mut n1, mid] in raw_bedges {
        let p0 = [mesh.nodes[n0 as usize][0], mesh.nodes[n0 as usize][1]];
        let p1 = [mesh.nodes[n1 as usize][0], mesh.nodes[n1 as usize][1]];
        let (r0, mut th0) = sector_polar(p0, spec);
        let (r1, mut th1) = sector_polar(p1, spec);
        if (r0 - spec.r_out).abs() > tol || (r1 - spec.r_out).abs() > tol {
            continue;
        }
        if mid != u32::MAX {
            let pm = [mesh.nodes[mid as usize][0], mesh.nodes[mid as usize][1]];
            let (rm, _) = sector_polar(pm, spec);
            if (rm - spec.r_out).abs() > tol {
                continue;
            }
        }
        if !full
            && (th0 < spec.theta_start - ang_tol_out
                || th0 > spec.theta_end + ang_tol_out
                || th1 < spec.theta_start - ang_tol_out
                || th1 > spec.theta_end + ang_tol_out)
        {
            continue;
        }
        if full {
            // Unwrap th1 relative to th0 so |th1 - th0| <= PI
            let diff = th1 - th0;
            if diff > PI {
                th1 -= 2.0 * PI;
            } else if diff < -PI {
                th1 += 2.0 * PI;
            }
        }
        if th1 < th0 {
            std::mem::swap(&mut n0, &mut n1);
            std::mem::swap(&mut th0, &mut th1);
        }
        arc_edges_sorted.push((th0, [n0, n1, mid]));
    }
    arc_edges_sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    SectorBoundarySets {
        inner_arc_nodes: inner.into_iter().map(|(_, id)| id).collect(),
        outer_arc_nodes: outer.into_iter().map(|(_, id)| id).collect(),
        outer_arc_edges: arc_edges_sorted.into_iter().map(|(_, ed)| ed).collect(),
        periodic_pairs,
    }
}

// ------------------------------------------------------------------ 3D implicit multi-region mesher

/// Meshes arbitrary priority-ordered 3D implicit SDF regions into a conforming multi-region
/// `Tet4` or `Tet10` finite-element mesh with `Mesh::elem_region` populated from each region's
/// caller `u32` ID.
///
/// Later regions in `regions` override earlier ones (painter's order). When `params.min_size <
/// params.size`, up to `refine_passes` Rivara longest-edge bisection passes refine the background
/// Kuhn lattice toward region interfaces and outer boundaries before 2-ring safe warping,
/// multi-label cleaving, short-edge collapse, and interface-preserving smoothing.
pub fn mesh_implicit_multiregion_3d(
    regions: &[(u32, &(dyn Fn([f64; 3]) -> f64 + Sync))],
    bbox: ([f64; 3], [f64; 3]),
    params: &MeshParams,
    refine_passes: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    if !(params.size > 0.0) || !params.size.is_finite() {
        return Err("element size must be positive and finite".into());
    }
    if regions.is_empty() {
        return Err("at least one 3D region is required".into());
    }
    if params.shape != ElemShape::Tet4 && params.shape != ElemShape::Tet10 {
        return Err(format!(
            "3D implicit meshing requires Tet4 or Tet10 (got {:?})",
            params.shape
        ));
    }
    let (lo, hi) = bbox;
    for k in 0..3 {
        if !lo[k].is_finite() || !hi[k].is_finite() || !(hi[k] > lo[k]) {
            return Err("invalid 3D bounding box".into());
        }
    }

    let wrapped: Vec<_> = regions.iter().map(|&(id, f)| (id, FnSdf3D(f))).collect();
    let mut mesh = cleave_multiregion_3d_core(&wrapped, lo, hi, params, refine_passes, None, cancel)?;
    sanitize_implicit_tet_mesh(&mut mesh, regions.len() == 1)?;
    Ok(mesh)
}

#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[inline]
fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

/// Canonical sorted face key and cyclic orientation parity (`true` iff `f` is an even
/// permutation of its sorted ascending vertex triple).
#[inline]
fn face_key_and_parity(f: [u32; 3]) -> ([u32; 3], bool) {
    let mut k = f;
    k.sort_unstable();
    let even = (f[0] == k[0] && f[1] == k[1])
        || (f[0] == k[1] && f[1] == k[2])
        || (f[0] == k[2] && f[1] == k[0]);
    (k, even)
}

/// Outward-oriented corner faces of a positively oriented `Tet4` element (`tet_volume > 0`),
/// matching [`ElemShape::faces`] for [`ElemShape::Tet4`].
#[inline]
fn oriented_tet_faces(el: &[u32]) -> [[u32; 3]; 4] {
    [
        [el[1], el[2], el[3]],
        [el[0], el[3], el[2]],
        [el[0], el[1], el[3]],
        [el[0], el[2], el[1]],
    ]
}

/// Final post-pass on 3D implicit `Tet4`/`Tet10` meshes:
/// 1. Drops true zero-volume degenerate boundary/coplanar slivers (`|vol| <= 1e-18` or non-finite).
/// 2. Repairs orientation (`swap(1, 2)`) on a negative-volume tet ONLY when flipping strictly
///    restores opposing shared-face winding relative to all face-adjacent positive neighbors
///    (proving it is an orientation-parity flip rather than a folded/overlapping tet).
///    Never silently drops non-degenerate inverted interior tets; returns an `Err` if any
///    unrepairable non-degenerate inverted tetrahedron remains.
/// 3. For single-region implicit solids, removes tiny disconnected floating islands and tiny
///    vertex/edge-hinged 1–2 tet dangling slivers (`< 0.5%` of total solid volume) so downstream
///    3D FEA never encounters unconstrained rigid-body singularities.
fn sanitize_implicit_tet_mesh(mesh: &mut Mesh, is_single_region: bool) -> Result<(), String> {
    const MIN_TET_VOL: f64 = 1e-18;
    const SLIVER_VOL_FRAC: f64 = 0.005;

    if mesh.elems.is_empty() {
        return Err("implicit 3D meshing produced no elements".into());
    }

    let sorted_tet_faces = |el: &[u32]| -> [[u32; 3]; 4] {
        oriented_tet_faces(el).map(|f| face_key_and_parity(f).0)
    };

    // Pass 1: classify elements, record face incidence across non-degenerate tets, and collect
    // outward face winding parities of all initially positive-volume tetrahedra.
    let mut non_degen_face_cnt: HashMap<[u32; 3], usize> = HashMap::with_capacity(mesh.elems.len() * 2);
    let mut kept_face_parities: HashMap<[u32; 3], Vec<bool>> =
        HashMap::with_capacity(mesh.elems.len() * 2);
    let mut kept_elems: Vec<Vec<u32>> = Vec::with_capacity(mesh.elems.len());
    let mut kept_regs: Vec<u32> = Vec::with_capacity(mesh.elems.len());
    let mut kept_vols: Vec<f64> = Vec::with_capacity(mesh.elems.len());
    let mut inverted_indices: Vec<usize> = Vec::new();
    let mut dropped_slivers = 0usize;
    let mut repaired_orient = 0usize;

    for (ei, el) in mesh.elems.iter().enumerate() {
        if el.len() < 4 {
            dropped_slivers += 1;
            continue;
        }
        let all_finite = el.iter().all(|&nd| {
            let p = mesh.nodes[nd as usize];
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
        });
        if !all_finite {
            dropped_slivers += 1;
            continue;
        }
        let p0 = mesh.nodes[el[0] as usize];
        let p1 = mesh.nodes[el[1] as usize];
        let p2 = mesh.nodes[el[2] as usize];
        let p3 = mesh.nodes[el[3] as usize];
        let vol = tet_volume(p0, p1, p2, p3);
        if !vol.is_finite() || vol.abs() <= MIN_TET_VOL {
            dropped_slivers += 1;
            continue;
        }
        for f in oriented_tet_faces(el) {
            let (key, parity) = face_key_and_parity(f);
            *non_degen_face_cnt.entry(key).or_insert(0) += 1;
            if vol > MIN_TET_VOL {
                kept_face_parities.entry(key).or_default().push(parity);
            }
        }
        if vol > MIN_TET_VOL {
            let reg = mesh.elem_region.get(ei).copied().unwrap_or(0);
            kept_elems.push(el.clone());
            kept_regs.push(reg);
            kept_vols.push(vol);
        } else {
            inverted_indices.push(ei);
        }
    }

    // Pass 2: attempt strictly parity-verified orientation repair on non-degenerate inverted tets.
    // Never silently drop a non-degenerate inverted tet (which would punch an interior void).
    let mut unrepairable_inverted = 0usize;
    for ei in inverted_indices {
        let el = &mesh.elems[ei];
        let reg = mesh.elem_region.get(ei).copied().unwrap_or(0);
        let mut fixed = el.clone();
        fixed.swap(1, 2);
        if mesh.shape == ElemShape::Tet10 && fixed.len() >= 10 {
            // Preserve Tet10 mid-edge ordering when swapping corners 1 <-> 2.
            fixed.swap(4, 6);
            fixed.swap(8, 9);
        }
        let v_fixed = tet_volume(
            mesh.nodes[fixed[0] as usize],
            mesh.nodes[fixed[1] as usize],
            mesh.nodes[fixed[2] as usize],
            mesh.nodes[fixed[3] as usize],
        );
        let fixed_faces = oriented_tet_faces(&fixed).map(face_key_and_parity);
        let parity_safe = v_fixed.is_finite()
            && v_fixed > MIN_TET_VOL
            && fixed_faces.iter().all(|&(key, parity)| {
                let cnt_ok = non_degen_face_cnt.get(&key).copied().unwrap_or(0) <= 2;
                let winding_ok = kept_face_parities
                    .get(&key)
                    .is_none_or(|ps| ps.iter().all(|&nbr_p| nbr_p != parity));
                cnt_ok && winding_ok
            });
        if parity_safe {
            for (key, parity) in fixed_faces {
                kept_face_parities.entry(key).or_default().push(parity);
            }
            kept_elems.push(fixed);
            kept_regs.push(reg);
            kept_vols.push(v_fixed);
            repaired_orient += 1;
        } else {
            unrepairable_inverted += 1;
        }
    }

    if unrepairable_inverted > 0 {
        return Err(format!(
            "implicit 3D mesh contains {unrepairable_inverted} unrepairable non-degenerate inverted tetrahedron(s) (flipping would create overlapping shared-face winding)"
        ));
    }

    if kept_elems.is_empty() {
        return Err("implicit 3D meshing produced no valid positive-volume tetrahedra".into());
    }

    let mut dropped_floating = 0usize;
    if is_single_region && kept_elems.len() > 1 {
        // Pass A: Remove tiny strictly disconnected floating islands (< 0.5% of total solid volume).
        {
            let ne = kept_elems.len();
            let mut parent: Vec<usize> = (0..ne).collect();
            let mut node_owner: HashMap<u32, usize> = HashMap::with_capacity(mesh.nodes.len());
            for (ei, el) in kept_elems.iter().enumerate() {
                for &nd in &el[..4] {
                    if let Some(&prev) = node_owner.get(&nd) {
                        uf_union(&mut parent, prev, ei);
                    } else {
                        node_owner.insert(nd, ei);
                    }
                }
            }
            let mut comp_vol: HashMap<usize, f64> = HashMap::new();
            let mut total_vol = 0.0;
            for ei in 0..ne {
                let r = uf_find(&mut parent, ei);
                *comp_vol.entry(r).or_insert(0.0) += kept_vols[ei];
                total_vol += kept_vols[ei];
            }
            if comp_vol.len() > 1 && total_vol > 0.0 {
                let main_root = comp_vol
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
                    .map(|(&r, _)| r)
                    .unwrap();
                let vol_thresh = SLIVER_VOL_FRAC * total_vol;
                let mut next_elems = Vec::with_capacity(ne);
                let mut next_regs = Vec::with_capacity(ne);
                let mut next_vols = Vec::with_capacity(ne);
                for ei in 0..ne {
                    let r = uf_find(&mut parent, ei);
                    if r != main_root && comp_vol[&r] < vol_thresh {
                        dropped_floating += 1;
                    } else {
                        next_elems.push(std::mem::take(&mut kept_elems[ei]));
                        next_regs.push(kept_regs[ei]);
                        next_vols.push(kept_vols[ei]);
                    }
                }
                if !next_elems.is_empty() {
                    kept_elems = next_elems;
                    kept_regs = next_regs;
                    kept_vols = next_vols;
                }
            }
        }

        // Pass B: Remove tiny 1–2 tet dangling slivers attached only by a single vertex or edge
        // (zero shared faces with the main body and < 0.5% of total solid volume).
        if kept_elems.len() > 2 {
            let ne = kept_elems.len();
            let mut parent: Vec<usize> = (0..ne).collect();
            let mut face_owner: HashMap<[u32; 3], usize> = HashMap::with_capacity(ne * 2);
            for (ei, el) in kept_elems.iter().enumerate() {
                for f in sorted_tet_faces(el) {
                    if let Some(&prev) = face_owner.get(&f) {
                        uf_union(&mut parent, prev, ei);
                    } else {
                        face_owner.insert(f, ei);
                    }
                }
            }
            let mut fcomp_vol: HashMap<usize, f64> = HashMap::new();
            let mut fcomp_cnt: HashMap<usize, usize> = HashMap::new();
            let mut total_vol = 0.0;
            for ei in 0..ne {
                let r = uf_find(&mut parent, ei);
                *fcomp_vol.entry(r).or_insert(0.0) += kept_vols[ei];
                *fcomp_cnt.entry(r).or_insert(0) += 1;
                total_vol += kept_vols[ei];
            }
            if fcomp_vol.len() > 1 && total_vol > 0.0 {
                let main_root = fcomp_vol
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
                    .map(|(&r, _)| r)
                    .unwrap();
                let vol_thresh = SLIVER_VOL_FRAC * total_vol;
                let mut next_elems = Vec::with_capacity(ne);
                let mut next_regs = Vec::with_capacity(ne);
                for ei in 0..ne {
                    let r = uf_find(&mut parent, ei);
                    if r != main_root && fcomp_cnt[&r] <= 2 && fcomp_vol[&r] < vol_thresh {
                        dropped_floating += 1;
                    } else {
                        next_elems.push(std::mem::take(&mut kept_elems[ei]));
                        next_regs.push(kept_regs[ei]);
                    }
                }
                if !next_elems.is_empty() {
                    kept_elems = next_elems;
                    kept_regs = next_regs;
                }
            }
        }
    }

    if dropped_slivers > 0 || dropped_floating > 0 || repaired_orient > 0 {
        mesh.elems = kept_elems;
        mesh.elem_region = kept_regs;
        if dropped_slivers > 0 {
            mesh.warnings.push(format!(
                "dropped {dropped_slivers} degenerate/inverted sliver tetrahedron(s) in implicit 3D mesh"
            ));
        }
        if dropped_floating > 0 {
            mesh.warnings.push(format!(
                "removed {dropped_floating} tiny disconnected floating sliver tetrahedron(s) in implicit 3D mesh"
            ));
        }
        mesh.compact();
        mesh.finalize();
    }

    Ok(())
}

// ------------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Smooth polynomial minimum (C1 blend of radius `k > 0`) for smooth implicit fillets.
    fn smin_poly(a: f64, b: f64, k: f64) -> f64 {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * k * 0.25
    }

    /// 2D capsule SDF (distance to line segment `a`–`b` minus radius `r`).
    fn sdf_capsule_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], r: f64) -> f64 {
        let pa = [p[0] - a[0], p[1] - a[1]];
        let ba = [b[0] - a[0], b[1] - a[1]];
        let denom = ba[0] * ba[0] + ba[1] * ba[1];
        let h = if denom > 1e-30 {
            ((pa[0] * ba[0] + pa[1] * ba[1]) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (pa[0] - ba[0] * h).hypot(pa[1] - ba[1] * h) - r
    }

    /// Rotated 2D box SDF centered at `c` with half-extents `half` and rotation `angle` [rad].
    fn sdf_rot_rect_2d(p: [f64; 2], c: [f64; 2], half: [f64; 2], angle: f64) -> f64 {
        let dx = p[0] - c[0];
        let dy = p[1] - c[1];
        let (s, cs) = angle.sin_cos();
        let lx = (dx * cs + dy * s).abs() - half[0];
        let ly = (-dx * s + dy * cs).abs() - half[1];
        lx.max(0.0).hypot(ly.max(0.0)) + lx.max(ly).min(0.0)
    }

    /// 3D axis-aligned box SDF centered at `c` with half-extents `half`.
    fn sdf_box_3d(p: [f64; 3], c: [f64; 3], half: [f64; 3]) -> f64 {
        let q = [
            (p[0] - c[0]).abs() - half[0],
            (p[1] - c[1]).abs() - half[1],
            (p[2] - c[2]).abs() - half[2],
        ];
        let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
        out + q[0].max(q[1].max(q[2])).min(0.0)
    }

    /// Verifies that a 2D mesh (`Tri3`, `Tri6`, or `Quad4`) has zero non-manifold edges and
    /// strictly positive element orientation.
    fn assert_valid_2d_mesh(mesh: &Mesh) {
        assert!(!mesh.elems.is_empty(), "mesh must have elements");
        assert_eq!(mesh.elem_region.len(), mesh.elems.len());
        let lin = mesh.shape.linear();
        let mut edge_use: HashMap<(u32, u32), usize> = HashMap::new();
        for e in &mesh.elems {
            for f in lin.faces() {
                *edge_use.entry(ek(e[f[0]], e[f[1]])).or_insert(0) += 1;
            }
            match mesh.shape {
                ElemShape::Tri3 => {
                    let p0 = [mesh.nodes[e[0] as usize][0], mesh.nodes[e[0] as usize][1]];
                    let p1 = [mesh.nodes[e[1] as usize][0], mesh.nodes[e[1] as usize][1]];
                    let p2 = [mesh.nodes[e[2] as usize][0], mesh.nodes[e[2] as usize][1]];
                    assert!(area(p0, p1, p2) > 0.0, "inverted Tri3 element");
                }
                ElemShape::Tri6 => {
                    let pts: [V2; 6] = std::array::from_fn(|k| {
                        let n = mesh.nodes[e[k] as usize];
                        [n[0], n[1]]
                    });
                    assert!(area(pts[0], pts[1], pts[2]) > 0.0, "inverted Tri6 corner triangle");
                    assert!(
                        tri6_min_jacobian_ratio(&pts) > 0.0,
                        "folded Tri6 quadratic Jacobian"
                    );
                }
                ElemShape::Quad4 => {
                    let p = |k: usize| [mesh.nodes[e[k] as usize][0], mesh.nodes[e[k] as usize][1]];
                    assert!(
                        area(p(0), p(1), p(2)) > 0.0 && area(p(0), p(2), p(3)) > 0.0,
                        "inverted Quad4 element"
                    );
                }
                ElemShape::Quad8 => {
                    let pts: [V2; 8] = std::array::from_fn(|k| {
                        let n = mesh.nodes[e[k] as usize];
                        [n[0], n[1]]
                    });
                    assert!(
                        area(pts[0], pts[1], pts[2]) > 0.0 && area(pts[0], pts[2], pts[3]) > 0.0,
                        "inverted Quad8 corner quad"
                    );
                    assert!(
                        quad8_min_jacobian_ratio(&pts) > 0.0,
                        "folded Quad8 quadratic Jacobian"
                    );
                }
                other => panic!("unexpected 2D shape {other:?}"),
            }
        }
        for (&edge, &cnt) in &edge_use {
            assert!(
                cnt == 1 || cnt == 2,
                "non-manifold edge {edge:?} shared by {cnt} elements"
            );
        }
    }

    #[test]
    fn polar_sector_pinning_exact_boundaries_and_periodicity() {
        let spec = SectorPinSpec {
            center: [0.0, 0.0],
            r_in: 0.020,
            r_out: 0.060,
            theta_start: 0.0,
            theta_end: PI / 4.0,
            n_arc: 16,
            n_rad: 10,
        };
        let r_steel = 0.054;
        let airgap = |p: [f64; 2]| {
            let r = p[0].hypot(p[1]);
            (spec.r_in - r).max(r - spec.r_out)
        };
        let rotor_steel = |p: [f64; 2]| {
            let r = p[0].hypot(p[1]);
            (spec.r_in - r).max(r - r_steel)
        };
        let regs: &[(u32, &(dyn Fn([f64; 2]) -> f64 + Sync))] = &[(1, &airgap), (2, &rotor_steel)];
        let bbox = ([0.0, 0.0], [spec.r_out, spec.r_out]);
        let opts = ImplicitMesh2dOpts {
            refine_passes: 2,
            thin_feature_size: None,
            sector_pin: Some(spec),
        };

        for shape in [ElemShape::Tri3, ElemShape::Tri6, ElemShape::Quad4, ElemShape::Quad8] {
            let params = MeshParams {
                shape,
                size: 0.005,
                min_size: 0.005,
                growth: 1.3,
            };
            let mesh = mesh_implicit_multiregion_2d(regs, bbox, &params, &opts, None)
                .expect("sector mesh should succeed");
            assert_valid_2d_mesh(&mesh);
            assert_eq!(mesh.regions_present(), vec![1, 2]);

            let sets = extract_sector_boundary_sets(&mesh, &spec, 1e-6);
            let expected_edges = if matches!(shape, ElemShape::Quad4 | ElemShape::Quad8) {
                2 * spec.n_arc
            } else {
                spec.n_arc
            };
            assert_eq!(
                sets.outer_arc_edges.len(),
                expected_edges,
                "outer arc edge count mismatch for {shape:?}"
            );
            let expected_arc_nodes = match shape {
                ElemShape::Tri3 => spec.n_arc + 1,
                ElemShape::Tri6 | ElemShape::Quad4 => 2 * spec.n_arc + 1,
                ElemShape::Quad8 => 4 * spec.n_arc + 1,
                _ => unreachable!(),
            };
            assert_eq!(sets.outer_arc_nodes.len(), expected_arc_nodes);
            assert_eq!(sets.inner_arc_nodes.len(), expected_arc_nodes);

            for &nid in &sets.outer_arc_nodes {
                let p = mesh.nodes[nid];
                let r = p[0].hypot(p[1]);
                assert!(
                    (r - spec.r_out).abs() < 1e-12,
                    "outer arc node {nid} off r_out: err={}",
                    (r - spec.r_out).abs()
                );
            }
            for &nid in &sets.inner_arc_nodes {
                let p = mesh.nodes[nid];
                let r = p[0].hypot(p[1]);
                assert!(
                    (r - spec.r_in).abs() < 1e-12,
                    "inner arc node {nid} off r_in: err={}",
                    (r - spec.r_in).abs()
                );
            }
            for ed in &sets.outer_arc_edges {
                if matches!(shape, ElemShape::Tri6 | ElemShape::Quad8) {
                    assert_ne!(ed[2], u32::MAX, "{shape:?} outer arc edge must carry mid-node");
                } else {
                    assert_eq!(ed[2], u32::MAX, "linear outer arc edge must use u32::MAX");
                }
            }
            if shape == ElemShape::Tri3 {
                // Verify exact uniform angular spacing on outer arc
                let dth = (spec.theta_end - spec.theta_start) / spec.n_arc as f64;
                for (k, &nid) in sets.outer_arc_nodes.iter().enumerate() {
                    let p = mesh.nodes[nid];
                    let (_, th) = sector_polar([p[0], p[1]], &spec);
                    let expected = spec.theta_start + k as f64 * dth;
                    assert!(
                        (th - expected).abs() < 1e-12,
                        "non-uniform outer arc angle at {k}: got {th}, expected {expected}"
                    );
                }
            }

            // Every node on theta_start must pair 1-to-1 with a node at identical radius on theta_end
            assert!(
                sets.periodic_pairs.len() >= spec.n_rad + 1,
                "expected at least n_rad + 1 periodic pairs"
            );
            let mut n_lo = 0usize;
            let mut n_hi = 0usize;
            let (u_lo, n_lo_v) = (
                [spec.theta_start.cos(), spec.theta_start.sin()],
                [-spec.theta_start.sin(), spec.theta_start.cos()],
            );
            let (u_hi, n_hi_v) = (
                [spec.theta_end.cos(), spec.theta_end.sin()],
                [-spec.theta_end.sin(), spec.theta_end.cos()],
            );
            for p in &mesh.nodes {
                let proj_lo = p[0] * u_lo[0] + p[1] * u_lo[1];
                let perp_lo = p[0] * n_lo_v[0] + p[1] * n_lo_v[1];
                if proj_lo >= spec.r_in - 1e-6 && proj_lo <= spec.r_out + 1e-6 && perp_lo.abs() <= 1e-6 {
                    n_lo += 1;
                }
                let proj_hi = p[0] * u_hi[0] + p[1] * u_hi[1];
                let perp_hi = p[0] * n_hi_v[0] + p[1] * n_hi_v[1];
                if proj_hi >= spec.r_in - 1e-6 && proj_hi <= spec.r_out + 1e-6 && perp_hi.abs() <= 1e-6 {
                    n_hi += 1;
                }
            }
            assert_eq!(n_lo, n_hi, "unmatched periodic wall node counts for {shape:?}");
            assert_eq!(
                sets.periodic_pairs.len(),
                n_lo,
                "zero unpaired periodic nodes required for {shape:?}"
            );
            for &(lo_id, hi_id) in &sets.periodic_pairs {
                let r_lo = mesh.nodes[lo_id][0].hypot(mesh.nodes[lo_id][1]);
                let r_hi = mesh.nodes[hi_id][0].hypot(mesh.nodes[hi_id][1]);
                assert!(
                    (r_lo - r_hi).abs() < 1e-10,
                    "periodic pair radial mismatch: {r_lo} vs {r_hi}"
                );
            }
        }
    }

    #[test]
    fn multiregion_2d_sector_capsule_pockets_and_magnet_inserts() {
        let spec = SectorPinSpec {
            center: [0.0, 0.0],
            r_in: 0.020,
            r_out: 0.055,
            theta_start: -PI / 8.0,
            theta_end: PI / 8.0,
            n_arc: 20,
            n_rad: 14,
        };
        let r_rotor = 0.052;
        let airgap = |p: [f64; 2]| {
            let r = p[0].hypot(p[1]);
            (spec.r_in - r).max(r - spec.r_out)
        };
        let iron = |p: [f64; 2]| {
            let r = p[0].hypot(p[1]);
            (spec.r_in - r).max(r - r_rotor)
        };
        // Smooth capsule flux-barrier pockets forming a symmetric V-shaped barrier
        let pockets = |p: [f64; 2]| {
            let cap_top = sdf_capsule_2d(p, [0.036, 0.002], [0.0455, 0.0105], 0.0030);
            let cap_bot = sdf_capsule_2d(p, [0.036, -0.002], [0.0455, -0.0105], 0.0030);
            smin_poly(cap_top, cap_bot, 0.0015)
        };
        // Rectangular magnet inserts seated inside the upper and lower barrier pockets
        let magnets = |p: [f64; 2]| {
            let ang = 0.0085_f64.atan2(0.0095);
            let m_top = sdf_rot_rect_2d(p, [0.04075, 0.00625], [0.0042, 0.0016], ang);
            let m_bot = sdf_rot_rect_2d(p, [0.04075, -0.00625], [0.0042, 0.0016], -ang);
            m_top.min(m_bot)
        };

        let regs: &[(u32, &(dyn Fn([f64; 2]) -> f64 + Sync))] = &[
            (10, &airgap),
            (20, &iron),
            (30, &pockets),
            (40, &magnets),
        ];
        let bbox = ([0.0, -spec.r_out], [spec.r_out, spec.r_out]);
        let opts = ImplicitMesh2dOpts {
            refine_passes: 3,
            thin_feature_size: Some(0.0025),
            sector_pin: Some(spec),
        };

        for shape in [ElemShape::Tri3, ElemShape::Tri6] {
            let params = MeshParams {
                shape,
                size: 0.003,
                min_size: 0.0012,
                growth: 1.35,
            };
            let mesh = mesh_implicit_multiregion_2d(regs, bbox, &params, &opts, None)
                .expect("multi-region sector mesh should succeed");
            assert_valid_2d_mesh(&mesh);
            assert_eq!(mesh.regions_present(), vec![10, 20, 30, 40]);

            let sets = extract_sector_boundary_sets(&mesh, &spec, 1e-6);
            assert_eq!(sets.outer_arc_edges.len(), spec.n_arc);
            assert!(sets.periodic_pairs.len() >= spec.n_rad + 1);
            for &(lo_id, hi_id) in &sets.periodic_pairs {
                let r_lo = mesh.nodes[lo_id][0].hypot(mesh.nodes[lo_id][1]);
                let r_hi = mesh.nodes[hi_id][0].hypot(mesh.nodes[hi_id][1]);
                assert!((r_lo - r_hi).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn multiregion_3d_smooth_blended_box_and_sphere_cavity() {
        // Smooth-blended box + boss sphere with an internal spherical cavity, plus an embedded core.
        let housing = |p: [f64; 3]| {
            let bx = sdf_box_3d(p, [0.0, 0.0, 0.0], [0.040, 0.030, 0.030]);
            let boss = (p[0] - 0.035).powi(2) + p[1].powi(2) + p[2].powi(2);
            let boss_d = boss.sqrt() - 0.022;
            let blended = smin_poly(bx, boss_d, 0.008);
            let cav = ((p[0] + 0.012).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt() - 0.014;
            // Subtract spherical cavity
            blended.max(-cav)
        };
        let core_insert = |p: [f64; 3]| {
            ((p[0] - 0.026).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt() - 0.011
        };

        let regs: &[(u32, &(dyn Fn([f64; 3]) -> f64 + Sync))] = &[(1, &housing), (2, &core_insert)];
        let bbox = ([-0.045, -0.035, -0.035], [0.062, 0.035, 0.035]);
        let params = MeshParams {
            shape: ElemShape::Tet4,
            size: 0.012,
            min_size: 0.008,
            growth: 1.4,
        };
        let mesh = mesh_implicit_multiregion_3d(regs, bbox, &params, 2, None)
            .expect("3D implicit multi-region mesh should succeed");

        assert!(!mesh.elems.is_empty());
        assert_eq!(mesh.shape, ElemShape::Tet4);
        assert_eq!(mesh.elem_region.len(), mesh.elems.len());
        assert_eq!(mesh.regions_present(), vec![1, 2]);

        let mut total_vol = 0.0;
        let mut face_cnt: HashMap<[u32; 3], usize> = HashMap::new();
        for e in &mesh.elems {
            let v = tet_volume(
                mesh.nodes[e[0] as usize],
                mesh.nodes[e[1] as usize],
                mesh.nodes[e[2] as usize],
                mesh.nodes[e[3] as usize],
            );
            assert!(v > 0.0, "non-positive tet volume {v}");
            total_vol += v;
            for f in [[e[0], e[1], e[2]], [e[0], e[1], e[3]], [e[0], e[2], e[3]], [e[1], e[2], e[3]]]
            {
                let mut key = f;
                key.sort_unstable();
                *face_cnt.entry(key).or_insert(0) += 1;
            }
        }
        assert!(total_vol > 1e-5, "unexpectedly tiny volume {total_vol}");

        // Every internal face shared by 2 tets; every boundary face edge shared by 2 boundary faces
        let mut bedge_cnt: HashMap<(u32, u32), usize> = HashMap::new();
        for (f, cnt) in face_cnt {
            assert!(
                cnt == 1 || cnt == 2,
                "non-manifold tet face {f:?} shared by {cnt} tets"
            );
            if cnt == 1 {
                for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    *bedge_cnt.entry(ek(a, b)).or_insert(0) += 1;
                }
            }
        }
        assert!(!bedge_cnt.is_empty(), "expected closed boundary surface");
        for (edge, cnt) in bedge_cnt {
            assert_eq!(
                cnt, 2,
                "boundary edge {edge:?} shared by {cnt} boundary faces (expected watertight 2)"
            );
        }
    }

    #[test]
    fn thin_wall_3d_shell_and_floating_sliver_pruning() {
        // Thin-walled hollow shell (8 mm wall, representative of a gearbox housing) meshed on a
        // 20 mm coarse lattice with 2 Rivara refinement passes down to 7 mm (exercising thin-wall
        // warping preservation without pinchoff), plus a tiny isolated floating droplet (4 mm
        // radius, ~0.02% of shell volume < 0.5% threshold) that is captured by the lattice and
        // must be pruned for single-region FEA stability.
        let shell_with_speck = |p: [f64; 3]| {
            let outer = sdf_box_3d(p, [0.0, 0.0, 0.0], [0.11, 0.08, 0.07]);
            let cavity = sdf_box_3d(p, [0.0, 0.0, 0.0], [0.102, 0.072, 0.062]);
            let shell = outer.max(-cavity);
            let speck = ((p[0] - 0.145).powi(2) + p[1].powi(2) + p[2].powi(2)).sqrt() - 0.004;
            shell.min(speck)
        };
        let regs: &[(u32, &(dyn Fn([f64; 3]) -> f64 + Sync))] = &[(1, &shell_with_speck)];
        let bbox = ([-0.125, -0.095, -0.085], [0.165, 0.095, 0.085]);
        let params = MeshParams {
            shape: ElemShape::Tet4,
            size: 0.020,
            min_size: 0.007,
            growth: 1.4,
        };
        let mesh = mesh_implicit_multiregion_3d(regs, bbox, &params, 2, None)
            .expect("thin-wall shell mesh should succeed without pinchoff or inversions");
        assert!(!mesh.elems.is_empty());
        for e in &mesh.elems {
            let v = tet_volume(
                mesh.nodes[e[0] as usize],
                mesh.nodes[e[1] as usize],
                mesh.nodes[e[2] as usize],
                mesh.nodes[e[3] as usize],
            );
            assert!(v.is_finite() && v > 1e-18, "invalid tet volume {v:e}");
        }
        // Verify the tiny floating droplet at x = 0.145 was pruned (or never emitted)
        let max_x = mesh
            .nodes
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_x < 0.13,
            "expected tiny floating speck at x=0.145 to be pruned, got max_x={max_x}"
        );

        // Deterministic check of sanitize_implicit_tet_mesh: repairs an inverted tet, drops a
        // zero-volume sliver, and prunes a tiny disconnected floating tet (< 0.5% volume).
        let mut synth = Mesh {
            nodes: vec![
                // Main tet (vol = 1/6)
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                // Second face-adjacent tet, intentionally inverted (vol = -1/6)
                [1.0, 1.0, 1.0],
                // Degenerate coplanar vertex for zero-volume sliver
                [0.5, 0.5, 0.0],
                // Tiny disconnected floating tet (side = 0.05 -> vol ~ 2.1e-5 << 0.5% of 1/3)
                [5.0, 0.0, 0.0],
                [5.05, 0.0, 0.0],
                [5.0, 0.05, 0.0],
                [5.0, 0.0, 0.05],
            ],
            elems: vec![
                vec![0, 1, 2, 3], // positive main tet
                vec![1, 3, 2, 4], // inverted adjacent tet -> should be flipped positive
                vec![0, 1, 2, 5], // coplanar zero-volume sliver -> should be dropped
                vec![6, 7, 8, 9], // tiny disconnected floating tet -> should be pruned
            ],
            shape: ElemShape::Tet4,
            elem_region: vec![1, 1, 1, 1],
            ..Default::default()
        };
        synth.finalize();
        sanitize_implicit_tet_mesh(&mut synth, true).expect("sanitizer should succeed");
        assert_eq!(synth.elems.len(), 2, "expected 2 valid main tets after sanitizing");
        for e in &synth.elems {
            let v = tet_volume(
                synth.nodes[e[0] as usize],
                synth.nodes[e[1] as usize],
                synth.nodes[e[2] as usize],
                synth.nodes[e[3] as usize],
            );
            assert!(v > 1e-18, "sanitized tet must have strictly positive volume, got {v}");
        }

        // Verify a genuinely folded/overlapping inverted tet (whose (1, 2) flip would create
        // same-winding shared-face overlap with its neighbor) is rejected with an Err rather
        // than being silently flipped or dropped.
        let mut folded = Mesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.1, 0.1, 0.1], // folded onto the SAME side of face {1,2,3} as node 0
            ],
            elems: vec![
                vec![0, 1, 2, 3], // positive main tet
                vec![1, 2, 3, 4], // originally opposing face winding, now folded negative
            ],
            shape: ElemShape::Tet4,
            elem_region: vec![1, 1],
            ..Default::default()
        };
        folded.finalize();
        assert!(
            sanitize_implicit_tet_mesh(&mut folded, true).is_err(),
            "folded overlapping inverted tet must return Err instead of flipping or dropping"
        );
    }
}

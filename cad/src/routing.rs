//! Obstacle-Avoiding 3D Cable, Wire-Harness, and Hose Auto-Router (`omp-cad`).
//!
//! # Governing Equations & Geometry Pipeline
//!
//! All quantities use SI units (`m` for lengths and radii, dimensionless unit vectors for directions).
//!
//! 1. **Obstacle Signed-Distance & Collar Exclusion:**
//!    Every non-[`PhysicsRole::Ignore`] [`crate::assembly::PartInstance`] is evaluated to world-space
//!    triangles. For any centerline query point $\mathbf{p} \in \mathbb{R}^3$, exact surface distance
//!    uses broad-phase AABB pruning followed by Ericson (2004) Voronoi-region point-to-triangle
//!    projection. Interior containment is tested via Jordan ray-casting along $+X$, yielding a signed
//!    distance $d_{\text{sdf}}(\mathbf{p})$ (negative inside an obstacle, positive outside).
//!    Connector collar zones within $2 D$ ($D = \text{diameter\_m}$) of `start_pos` and `end_pos` are
//!    excluded so cables can emerge cleanly from bulkhead glands and port faces.
//!
//! 2. **Adaptive 3D Grid A\* Pathfinding:**
//!    A 26-connected voxel grid spans the padded assembly + waypoint envelope with cell spacing
//!    $h$ adaptively bounded to keep the grid compact ($\le 90\,000$ cells) and lazy SDF evaluation.
//!    Cells with $d_{\text{sdf}} < R_{\text{cable}} + c_{\text{req}}$ (where $R_{\text{cable}} = D/2$
//!    and $c_{\text{req}} = \text{clearance\_m}$) are blocked; nearby free cells carry a soft
//!    clearance penalty to keep routes off obstacle walls. Optional `waypoints_hint` are chained as
//!    sequential A\* legs. Line-of-sight string-pulling removes stair-step voxel jitter.
//!
//! 3. **Tangent-Matched Cubic Spline Smoothing & Bend-Radius Verification:**
//!    Start and end tangents follow outward port normals: the centerline departs `start_pos` along
//!    $+\hat{\mathbf{d}}_{\text{start}}$ and arrives at `end_pos` along $-\hat{\mathbf{d}}_{\text{end}}$
//!    (i.e. both `start_dir` and `end_dir` point outward from their respective ports into free space,
//!    matching [`crate::simready::ConnectionPort::normal`]). Centripetal Catmull–Rom / cubic Hermite
//!    resampling is coupled with iterative obstacle repulsion and Menger curvature relaxation.
//!    Discrete curvature $\kappa_i$ and achieved bend radius $R_i$ at every interior sample
//!    $(\mathbf{p}_{i-1}, \mathbf{p}_i, \mathbf{p}_{i+1})$ follow the exact circumcircle formula:
//!    $$\kappa_i = \frac{2\,\|(\mathbf{p}_i - \mathbf{p}_{i-1}) \times (\mathbf{p}_{i+1} - \mathbf{p}_i)\|}
//!                      {\|\mathbf{p}_i - \mathbf{p}_{i-1}\|\,\|\mathbf{p}_{i+1} - \mathbf{p}_i\|\,\|\mathbf{p}_{i+1} - \mathbf{p}_{i-1}\|},
//!      \qquad R_i = \frac{1}{\kappa_i}.$$
//!    Surface-to-surface clearance is $c_i = d_{\text{sdf}}(\mathbf{p}_i) - R_{\text{cable}}$.
//!
//! 4. **Watertight Tube Sweep via Parallel-Transport (Bishop, 1975) Frames:**
//!    Unlike Frenet–Serret frames, Bishop's minimal-twist rotation-minimizing frame transports
//!    $\mathbf{N}_{i+1} = \operatorname{Rot}(\hat{\mathbf{k}}_i, \theta_i)\,\mathbf{N}_i$ where
//!    $\mathbf{k}_i = \mathbf{T}_i \times \mathbf{T}_{i+1}$ and
//!    $\theta_i = \operatorname{atan2}(\|\mathbf{k}_i\|, \mathbf{T}_i \cdot \mathbf{T}_{i+1})$,
//!    avoiding 180° twist flips through straight sections and inflection points. Both ends are sealed
//!    with outward-oriented caps to form a closed, watertight triangle mesh.
//!
//! References:
//! - Bishop, R. L. (1975). *There is more than one way to frame a curve*. Amer. Math. Monthly,
//!   82(3), 246–251.
//! - Ericson, C. (2004). *Real-Time Collision Detection*. Morgan Kaufmann — §5.1.5 Voronoi closest
//!   point on triangle.
//! - Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). *A Formal Basis for the Heuristic
//!   Determination of Minimum Cost Paths*. IEEE Trans. Syst. Sci. Cybern., 4(2), 100–107.

use crate::assembly::{AssemblyAsset, PhysicsRole};
use crate::brep::{
    CadFeatureKind, CadParam, CadPart, add3, cross3, dot3, evaluate_part, len3, norm3, scale3,
    sub3,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::f64::consts::TAU;

/// Large finite sentinel reported for `min_achieved_bend_radius_m` on a perfectly straight route
/// or `min_obstacle_clearance_m` when the assembly has no obstacle geometry (JSON-safe).
const STRAIGHT_OR_UNOBSTRUCTED_M: f64 = 1.0e6;

/// Number of circumferential facets around the swept cylindrical cable cross-section.
const TUBE_RADIAL_SEGMENTS: usize = 16;

/// Specification for routing a single 3D cable, wire harness, or hydraulic/pneumatic hose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CableRouteSpec {
    /// Human-readable cable / hose identifier.
    pub name: String,
    /// Start anchor position in world/assembly coordinates (`m`).
    pub start_pos: [f64; 3],
    /// Outward departure unit direction at `start_pos` (centerline tangent at $s = 0$ is `+start_dir`).
    pub start_dir: [f64; 3],
    /// End anchor position in world/assembly coordinates (`m`).
    pub end_pos: [f64; 3],
    /// Outward port normal at `end_pos` (centerline arrives moving along `-end_dir`).
    pub end_dir: [f64; 3],
    /// Outer jacket diameter (`m`, must be `> 0`).
    pub diameter_m: f64,
    /// Minimum permissible centerline bend radius (`m`, `>= 0`).
    pub min_bend_radius_m: f64,
    /// Minimum required surface-to-surface clearance between cable jacket and obstacles (`m`, `>= 0`).
    pub clearance_m: f64,
    /// Display color `[r, g, b, a]` in `[0, 1]`.
    pub color_rgba: [f32; 4],
    /// Optional ordered 3D intermediate guide waypoints (`m`) that the route passes near/through.
    #[serde(default)]
    pub waypoints_hint: Vec<[f64; 3]>,
}

/// Output of [`route_cable_around_assembly`]: verified centerline, geometry metrics, and watertight tube mesh.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CableRouteResult {
    /// Cable / hose name copied from [`CableRouteSpec::name`].
    pub name: String,
    /// Ordered 3D centerline points from `start_pos` to `end_pos` (`m`).
    pub centerline: Vec<[f64; 3]>,
    /// Total polyline arc length of `centerline` (`m`).
    pub length_m: f64,
    /// Minimum achieved discrete circumcircle bend radius along interior centerline points (`m`).
    pub min_achieved_bend_radius_m: f64,
    /// Minimum achieved outer-jacket-to-obstacle clearance outside start/end collar zones (`m`).
    pub min_obstacle_clearance_m: f64,
    /// `true` when `min_achieved_bend_radius_m >= spec.min_bend_radius_m` (within numerical tolerance).
    pub bend_radius_ok: bool,
    /// `true` when `min_obstacle_clearance_m >= spec.clearance_m` (within numerical tolerance).
    pub clearance_ok: bool,
    /// Watertight swept cylindrical mesh vertices (`m`).
    pub swept_verts: Vec<[f64; 3]>,
    /// Watertight swept cylindrical mesh outward-oriented triangles (indices into `swept_verts`).
    pub swept_tris: Vec<[u32; 3]>,
}

// =========================================================================
// Obstacle World & Exact Signed Distance
// =========================================================================

struct ObstacleMesh {
    bbox: ([f64; 3], [f64; 3]),
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
}

struct ObstacleField {
    meshes: Vec<ObstacleMesh>,
    start_pos: [f64; 3],
    end_pos: [f64; 3],
    collar_r: f64,
}

impl ObstacleField {
    fn from_assembly(asm: &AssemblyAsset, start_pos: [f64; 3], end_pos: [f64; 3], diameter_m: f64) -> Self {
        let mut meshes = Vec::new();
        let empty_params = BTreeMap::new();
        for inst in &asm.instances {
            if inst.physics_role == PhysicsRole::Ignore {
                continue;
            }
            let Some(part) = asm.part(&inst.part_id) else {
                continue;
            };
            let Ok(solid) = evaluate_part(part, &empty_params) else {
                continue;
            };
            if solid.verts.is_empty() || solid.tris.is_empty() {
                continue;
            }
            let mut verts = Vec::with_capacity(solid.verts.len());
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            for &v in &solid.verts {
                let w = inst.transform.transform_point(v);
                for k in 0..3 {
                    bmin[k] = bmin[k].min(w[k]);
                    bmax[k] = bmax[k].max(w[k]);
                }
                verts.push(w);
            }
            meshes.push(ObstacleMesh {
                bbox: (bmin, bmax),
                verts,
                tris: solid.tris,
            });
        }
        Self {
            meshes,
            start_pos,
            end_pos,
            collar_r: 2.0 * diameter_m,
        }
    }

    fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    fn in_collar(&self, p: [f64; 3]) -> bool {
        let r2 = self.collar_r * self.collar_r;
        dist_sq3(p, self.start_pos) <= r2 || dist_sq3(p, self.end_pos) <= r2
    }

    /// Exact signed distance `d_sdf(p)` and outward push direction from nearest obstacle surface.
    /// Returns `(STRAIGHT_OR_UNOBSTRUCTED_M, [0, 0, 1])` when `self.meshes` is empty.
    fn signed_dist_and_grad(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        if self.meshes.is_empty() {
            return (STRAIGHT_OR_UNOBSTRUCTED_M, [0.0, 0.0, 1.0]);
        }

        let mut best_abs_sq = f64::INFINITY;
        let mut best_closest = p;
        let mut inside_any = false;
        let mut best_inside_sq = f64::INFINITY;
        let mut best_inside_closest = p;

        for mesh in &self.meshes {
            let aabb_d2 = point_aabb_dist_sq(p, mesh.bbox);
            let inside_aabb = aabb_d2 == 0.0;
            if !inside_aabb && aabb_d2 >= best_abs_sq {
                continue;
            }

            let mut mesh_d2 = f64::INFINITY;
            let mut mesh_closest = p;
            for &tri in &mesh.tris {
                let a = mesh.verts[tri[0] as usize];
                let b = mesh.verts[tri[1] as usize];
                let c = mesh.verts[tri[2] as usize];
                let q = closest_pt_on_tri(p, [a, b, c]);
                let d2 = dist_sq3(p, q);
                if d2 < mesh_d2 {
                    mesh_d2 = d2;
                    mesh_closest = q;
                }
            }

            let inside = inside_aabb && point_inside_closed_mesh(p, &mesh.verts, &mesh.tris);
            if inside {
                inside_any = true;
                if mesh_d2 < best_inside_sq {
                    best_inside_sq = mesh_d2;
                    best_inside_closest = mesh_closest;
                }
            }
            if mesh_d2 < best_abs_sq {
                best_abs_sq = mesh_d2;
                best_closest = mesh_closest;
            }
        }

        if inside_any {
            let d = best_inside_sq.sqrt();
            // Pointing from interior p toward surface best_inside_closest pushes outward.
            let dir = sub3(best_inside_closest, p);
            let g = if len3(dir) > 1e-12 { norm3(dir) } else { [0.0, 0.0, 1.0] };
            (-d, g)
        } else {
            let d = best_abs_sq.sqrt();
            let dir = sub3(p, best_closest);
            let g = if len3(dir) > 1e-12 { norm3(dir) } else { [0.0, 0.0, 1.0] };
            (d, g)
        }
    }

    /// Signed distance respecting collar exclusion (returns `+STRAIGHT_OR_UNOBSTRUCTED_M` inside collar).
    fn effective_sdf(&self, p: [f64; 3]) -> f64 {
        if self.in_collar(p) {
            STRAIGHT_OR_UNOBSTRUCTED_M
        } else {
            self.signed_dist_and_grad(p).0
        }
    }

    fn world_bounds(&self, extra_pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &p in extra_pts {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
        for m in &self.meshes {
            for k in 0..3 {
                bmin[k] = bmin[k].min(m.bbox.0[k]);
                bmax[k] = bmax[k].max(m.bbox.1[k]);
            }
        }
        (bmin, bmax)
    }
}

fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

fn point_aabb_dist_sq(p: [f64; 3], bbox: ([f64; 3], [f64; 3])) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        if p[k] < bbox.0[k] {
            let d = bbox.0[k] - p[k];
            sum += d * d;
        } else if p[k] > bbox.1[k] {
            let d = p[k] - bbox.1[k];
            sum += d * d;
        }
    }
    sum
}

/// Ericson (2004) §5.1.5 Voronoi-region closest point on a 3D triangle to point `p`.
fn closest_pt_on_tri(p: [f64; 3], t: [[f64; 3]; 3]) -> [f64; 3] {
    let [a, b, c] = t;
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

/// Odd-even Jordan ray-casting containment test along a slightly jittered `+X` ray to avoid
/// coplanar edge/vertex degeneracies.
fn point_inside_closed_mesh(p: [f64; 3], verts: &[[f64; 3]], tris: &[[u32; 3]]) -> bool {
    let dir = norm3([1.0, 1.317e-4, 2.719e-4]);
    let mut hits = 0usize;
    for &tri in tris {
        let v0 = verts[tri[0] as usize];
        let v1 = verts[tri[1] as usize];
        let v2 = verts[tri[2] as usize];
        let e1 = sub3(v1, v0);
        let e2 = sub3(v2, v0);
        let h = cross3(dir, e2);
        let a = dot3(e1, h);
        if a.abs() < 1e-14 {
            continue;
        }
        let f = 1.0 / a;
        let s = sub3(p, v0);
        let u = f * dot3(s, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cross3(s, e1);
        let v = f * dot3(dir, q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * dot3(e2, q);
        if t > 1e-12 {
            hits += 1;
        }
    }
    (hits & 1) == 1
}

// =========================================================================
// Adaptive 3D Grid A* Pathfinding
// =========================================================================

struct VoxelGrid {
    origin: [f64; 3],
    h: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    sdf_cache: Vec<f32>,
}

impl VoxelGrid {
    fn new(bmin: [f64; 3], bmax: [f64; 3], ideal_h: f64, max_cells: usize) -> Self {
        let ext = [
            (bmax[0] - bmin[0]).max(0.05),
            (bmax[1] - bmin[1]).max(0.05),
            (bmax[2] - bmin[2]).max(0.05),
        ];
        let mut h = ideal_h.max(0.004);
        loop {
            let nx = ((ext[0] / h).ceil() as usize).clamp(4, 64);
            let ny = ((ext[1] / h).ceil() as usize).clamp(4, 64);
            let nz = ((ext[2] / h).ceil() as usize).clamp(4, 64);
            if nx * ny * nz <= max_cells {
                return Self {
                    origin: bmin,
                    h,
                    nx,
                    ny,
                    nz,
                    sdf_cache: vec![f32::NAN; nx * ny * nz],
                };
            }
            h *= 1.12;
        }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    #[inline]
    fn coords(&self, id: usize) -> (usize, usize, usize) {
        let ix = id % self.nx;
        let rem = id / self.nx;
        let iy = rem % self.ny;
        let iz = rem / self.ny;
        (ix, iy, iz)
    }

    #[inline]
    fn center(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            self.origin[0] + (ix as f64 + 0.5) * self.h,
            self.origin[1] + (iy as f64 + 0.5) * self.h,
            self.origin[2] + (iz as f64 + 0.5) * self.h,
        ]
    }

    #[inline]
    fn world_to_cell(&self, p: [f64; 3]) -> (usize, usize, usize) {
        let ix = ((p[0] - self.origin[0]) / self.h).floor() as isize;
        let iy = ((p[1] - self.origin[1]) / self.h).floor() as isize;
        let iz = ((p[2] - self.origin[2]) / self.h).floor() as isize;
        (
            ix.clamp(0, (self.nx - 1) as isize) as usize,
            iy.clamp(0, (self.ny - 1) as isize) as usize,
            iz.clamp(0, (self.nz - 1) as isize) as usize,
        )
    }

    fn sdf_at(&mut self, id: usize, field: &ObstacleField) -> f64 {
        let cached = self.sdf_cache[id];
        if !cached.is_nan() {
            return cached as f64;
        }
        let (ix, iy, iz) = self.coords(id);
        let p = self.center(ix, iy, iz);
        let d = field.effective_sdf(p);
        self.sdf_cache[id] = d as f32;
        d
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    f: f64,
    g: f64,
    id: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.id == other.id
    }
}
impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on f-score.
        other
            .f
            .partial_cmp(&self.f)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// 26-connected 3D grid A* between `a` and `b` with hard clearance threshold `min_sdf` and soft
/// wall-repulsion cost.
fn astar_leg(
    grid: &mut VoxelGrid,
    field: &ObstacleField,
    a: [f64; 3],
    b: [f64; 3],
    min_sdf: f64,
    soft_margin: f64,
) -> Option<Vec<[f64; 3]>> {
    let sc = grid.world_to_cell(a);
    let gc = grid.world_to_cell(b);
    let start_id = grid.idx(sc.0, sc.1, sc.2);
    let goal_id = grid.idx(gc.0, gc.1, gc.2);
    if start_id == goal_id {
        return Some(vec![a, b]);
    }

    let n_total = grid.nx * grid.ny * grid.nz;
    let mut g_score = vec![f64::INFINITY; n_total];
    let mut came_from = vec![usize::MAX; n_total];
    let mut closed = vec![false; n_total];

    let goal_pos = grid.center(gc.0, gc.1, gc.2);
    let start_pos = grid.center(sc.0, sc.1, sc.2);
    g_score[start_id] = 0.0;

    let mut open = BinaryHeap::new();
    open.push(HeapEntry {
        f: len3(sub3(goal_pos, start_pos)),
        g: 0.0,
        id: start_id,
    });

    while let Some(cur) = open.pop() {
        if cur.id == goal_id {
            let mut rev = Vec::new();
            let mut u = goal_id;
            while u != usize::MAX {
                let (ix, iy, iz) = grid.coords(u);
                rev.push(grid.center(ix, iy, iz));
                if u == start_id {
                    break;
                }
                u = came_from[u];
            }
            rev.reverse();
            if let Some(first) = rev.first_mut() {
                *first = a;
            }
            if let Some(last) = rev.last_mut() {
                *last = b;
            }
            return Some(rev);
        }
        if closed[cur.id] {
            continue;
        }
        closed[cur.id] = true;

        let (cx, cy, cz) = grid.coords(cur.id);
        for dz in -1isize..=1 {
            let nz_i = cz as isize + dz;
            if nz_i < 0 || nz_i >= grid.nz as isize {
                continue;
            }
            for dy in -1isize..=1 {
                let ny_i = cy as isize + dy;
                if ny_i < 0 || ny_i >= grid.ny as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let nx_i = cx as isize + dx;
                    if nx_i < 0 || nx_i >= grid.nx as isize {
                        continue;
                    }
                    let nid = grid.idx(nx_i as usize, ny_i as usize, nz_i as usize);
                    if closed[nid] {
                        continue;
                    }
                    let sdf = grid.sdf_at(nid, field);
                    if nid != goal_id && sdf < min_sdf {
                        continue;
                    }

                    let step_len =
                        ((dx * dx + dy * dy + dz * dz) as f64).sqrt() * grid.h;
                    // Soft clearance penalty biases paths away from grazing obstacle faces.
                    let soft_band = (min_sdf + soft_margin).max(min_sdf + 1e-4);
                    let penalty = if sdf < soft_band {
                        let frac = ((soft_band - sdf) / soft_margin.max(1e-4)).clamp(0.0, 2.0);
                        0.65 * step_len * frac * frac
                    } else {
                        0.0
                    };
                    let tentative_g = cur.g + step_len + penalty;
                    if tentative_g < g_score[nid] {
                        g_score[nid] = tentative_g;
                        came_from[nid] = cur.id;
                        let npos = grid.center(nx_i as usize, ny_i as usize, nz_i as usize);
                        let h = len3(sub3(goal_pos, npos));
                        open.push(HeapEntry {
                            f: tentative_g + h,
                            g: tentative_g,
                            id: nid,
                        });
                    }
                }
            }
        }
    }
    None
}

/// Checks if a straight segment `[a, b]` maintains `effective_sdf >= min_sdf`.
fn segment_is_clear(field: &ObstacleField, a: [f64; 3], b: [f64; 3], min_sdf: f64, step: f64) -> bool {
    let d = len3(sub3(b, a));
    if d <= 1e-12 {
        return true;
    }
    let n = ((d / step.max(1e-4)).ceil() as usize).clamp(2, 128);
    for i in 1..n {
        let t = i as f64 / n as f64;
        let p = add3(scale3(a, 1.0 - t), scale3(b, t));
        if field.effective_sdf(p) < min_sdf {
            return false;
        }
    }
    true
}

/// Greedy line-of-sight shortcutting of a voxel polyline while keeping `min_sdf`.
fn shortcut_polyline(
    pts: &[[f64; 3]],
    field: &ObstacleField,
    min_sdf: f64,
    sample_step: f64,
) -> Vec<[f64; 3]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut out = vec![pts[0]];
    let mut i = 0usize;
    while i + 1 < pts.len() {
        let mut best = i + 1;
        for j in (i + 2..pts.len()).rev() {
            if segment_is_clear(field, pts[i], pts[j], min_sdf, sample_step) {
                best = j;
                break;
            }
        }
        out.push(pts[best]);
        i = best;
    }
    out
}

// =========================================================================
// Spline Smoothing, Repulsion & Bend-Radius Enforcement
// =========================================================================

fn resample_polyline_uniform(pts: &[[f64; 3]], n_out: usize) -> Vec<[f64; 3]> {
    if pts.len() <= 1 || n_out <= 1 {
        return pts.to_vec();
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for i in 1..pts.len() {
        cum.push(cum[i - 1] + len3(sub3(pts[i], pts[i - 1])));
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1e-12 {
        return vec![pts[0]; n_out];
    }

    let mut out = Vec::with_capacity(n_out);
    let mut seg = 0usize;
    for k in 0..n_out {
        let s = total * (k as f64) / ((n_out - 1) as f64);
        while seg + 2 < pts.len() && cum[seg + 1] < s {
            seg += 1;
        }
        let ds = cum[seg + 1] - cum[seg];
        let alpha = if ds > 1e-15 {
            ((s - cum[seg]) / ds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(add3(scale3(pts[seg], 1.0 - alpha), scale3(pts[seg + 1], alpha)));
    }
    out[0] = pts[0];
    *out.last_mut().unwrap() = *pts.last().unwrap();
    out
}

/// Evaluate a cubic Hermite segment between `(p0, t0)` and `(p1, t1)` at `u in [0, 1]`.
fn eval_hermite(p0: [f64; 3], t0: [f64; 3], p1: [f64; 3], t1: [f64; 3], u: f64) -> [f64; 3] {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    [
        h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0],
        h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1],
        h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2],
    ]
}

/// Build a $C^1$ tangent-matched cubic Hermite / centripetal Catmull-Rom curve from control points
/// with exact start tangent `+start_dir` and end arrival tangent `-end_dir`.
fn build_tangent_spline(
    ctrl: &[[f64; 3]],
    start_dir: [f64; 3],
    end_dir: [f64; 3],
    subs_per_seg: usize,
) -> Vec<[f64; 3]> {
    let n = ctrl.len();
    if n < 2 {
        return ctrl.to_vec();
    }
    // Compute unit-like Catmull-Rom tangents scaled to segment chord lengths.
    let mut tangents = vec![[0.0; 3]; n];
    let first_len = len3(sub3(ctrl[1], ctrl[0])).max(1e-4);
    let last_len = len3(sub3(ctrl[n - 1], ctrl[n - 2])).max(1e-4);
    tangents[0] = scale3(start_dir, first_len);
    tangents[n - 1] = scale3(end_dir, -last_len);

    for i in 1..n - 1 {
        let d_prev = len3(sub3(ctrl[i], ctrl[i - 1])).max(1e-6);
        let d_next = len3(sub3(ctrl[i + 1], ctrl[i])).max(1e-6);
        // Centripetal-weighted finite difference avoids overshoots on uneven chord lengths.
        let t1 = scale3(sub3(ctrl[i], ctrl[i - 1]), 1.0 / d_prev);
        let t2 = scale3(sub3(ctrl[i + 1], ctrl[i]), 1.0 / d_next);
        let dir = add3(scale3(t1, d_next), scale3(t2, d_prev));
        let unit = if len3(dir) > 1e-12 { norm3(dir) } else { t2 };
        let scale = 0.5 * (d_prev + d_next);
        tangents[i] = scale3(unit, scale);
    }

    let subs = subs_per_seg.max(2);
    let mut out = Vec::with_capacity((n - 1) * subs + 1);
    for i in 0..n - 1 {
        let seg_len = len3(sub3(ctrl[i + 1], ctrl[i])).max(1e-6);
        let t0 = if i == 0 {
            scale3(start_dir, seg_len)
        } else {
            let l = len3(tangents[i]);
            if l > 1e-12 {
                scale3(tangents[i], seg_len / l)
            } else {
                tangents[i]
            }
        };
        let t1 = if i + 1 == n - 1 {
            scale3(end_dir, -seg_len)
        } else {
            let l = len3(tangents[i + 1]);
            if l > 1e-12 {
                scale3(tangents[i + 1], seg_len / l)
            } else {
                tangents[i + 1]
            }
        };
        for s in 0..subs {
            let u = s as f64 / subs as f64;
            out.push(eval_hermite(ctrl[i], t0, ctrl[i + 1], t1, u));
        }
    }
    out.push(ctrl[n - 1]);
    out
}

/// Exact discrete circumcircle (Menger) curvature $\kappa_i = 1 / R_i$ at `b` for triplet `(a, b, c)`.
fn menger_curvature(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = sub3(b, a);
    let v = sub3(c, b);
    let w = sub3(c, a);
    let lu = len3(u);
    let lv = len3(v);
    let lw = len3(w);
    let denom = lu * lv * lw;
    if denom <= 1e-18 {
        return 0.0;
    }
    let cross_mag = len3(cross3(u, v));
    2.0 * cross_mag / denom
}

/// Minimum discrete bend radius along interior points of a polyline (`STRAIGHT_OR_UNOBSTRUCTED_M` if straight).
fn compute_min_bend_radius(pts: &[[f64; 3]]) -> f64 {
    if pts.len() < 3 {
        return STRAIGHT_OR_UNOBSTRUCTED_M;
    }
    let mut max_kappa = 0.0f64;
    for i in 1..pts.len() - 1 {
        let k = menger_curvature(pts[i - 1], pts[i], pts[i + 1]);
        if k > max_kappa {
            max_kappa = k;
        }
    }
    if max_kappa <= 1e-9 {
        STRAIGHT_OR_UNOBSTRUCTED_M
    } else {
        (1.0 / max_kappa).min(STRAIGHT_OR_UNOBSTRUCTED_M)
    }
}

fn polyline_length(pts: &[[f64; 3]]) -> f64 {
    pts.windows(2).map(|w| len3(sub3(w[1], w[0]))).sum()
}

/// Iterative projection enforcing obstacle clearance, endpoint tangents, and minimum bend radius.
fn relax_centerline(
    pts: &mut Vec<[f64; 3]>,
    field: &ObstacleField,
    start_pos: [f64; 3],
    start_dir: [f64; 3],
    end_pos: [f64; 3],
    end_dir: [f64; 3],
    required_centerline_r: f64,
    min_bend_radius_m: f64,
    iters: usize,
) {
    let n = pts.len();
    if n < 4 {
        return;
    }
    let target_r = required_centerline_r + 0.002;
    let kappa_max = if min_bend_radius_m > 1e-6 {
        1.0 / (1.03 * min_bend_radius_m)
    } else {
        f64::INFINITY
    };

    let mut next = pts.clone();
    for iter in 0..iters {
        // Re-pin endpoints and tangent-aligned first/last interior steps.
        let ds_start = len3(sub3(pts[1], start_pos)).max(1e-4);
        let ds_end = len3(sub3(pts[n - 2], end_pos)).max(1e-4);
        next[0] = start_pos;
        next[1] = add3(start_pos, scale3(start_dir, ds_start));
        next[n - 1] = end_pos;
        next[n - 2] = add3(end_pos, scale3(end_dir, ds_end));

        for i in 2..n - 2 {
            let p_prev = pts[i - 1];
            let p_cur = pts[i];
            let p_next = pts[i + 1];
            let mid = scale3(add3(p_prev, p_next), 0.5);

            // Gentle baseline fairness + stronger relaxation where curvature violates min bend radius.
            let k_here = menger_curvature(p_prev, p_cur, p_next);
            let k_prev = if i >= 2 {
                menger_curvature(pts[i - 2], p_prev, p_cur)
            } else {
                0.0
            };
            let k_next = if i + 2 < n {
                menger_curvature(p_cur, p_next, pts[i + 2])
            } else {
                0.0
            };
            let k_local = k_here.max(0.5 * k_prev).max(0.5 * k_next);

            let alpha = if k_local > kappa_max {
                let excess = ((k_local - kappa_max) / kappa_max).clamp(0.0, 2.0);
                (0.25 + 0.30 * excess).min(0.65)
            } else if iter < iters / 2 {
                0.08
            } else {
                0.02
            };
            next[i] = add3(scale3(p_cur, 1.0 - alpha), scale3(mid, alpha));
        }

        // Project interior points outside obstacle clearance envelope.
        if !field.is_empty() {
            for i in 1..n - 1 {
                if field.in_collar(next[i]) {
                    continue;
                }
                let (sdf, grad) = field.signed_dist_and_grad(next[i]);
                if sdf < target_r {
                    let push = (target_r - sdf).min(0.15);
                    let shifted = add3(next[i], scale3(grad, push));
                    if i == 1 {
                        // Keep point 1 along start_dir if push stays roughly compatible.
                        let proj = dot3(sub3(shifted, start_pos), start_dir).max(ds_start);
                        next[1] = add3(start_pos, scale3(start_dir, proj));
                    } else if i == n - 2 {
                        let proj = dot3(sub3(shifted, end_pos), end_dir).max(ds_end);
                        next[n - 2] = add3(end_pos, scale3(end_dir, proj));
                    } else {
                        next[i] = shifted;
                    }
                }
            }
        }

        std::mem::swap(pts, &mut next);
    }

    // Final exact clearance projection pass (never leave a point violating required_centerline_r).
    if !field.is_empty() {
        for _ in 0..8 {
            let mut any_pushed = false;
            for i in 2..n - 2 {
                if field.in_collar(pts[i]) {
                    continue;
                }
                let (sdf, grad) = field.signed_dist_and_grad(pts[i]);
                if sdf < required_centerline_r + 1e-4 {
                    pts[i] = add3(pts[i], scale3(grad, required_centerline_r + 5e-4 - sdf));
                    any_pushed = true;
                }
            }
            if !any_pushed {
                break;
            }
        }
    }
}

// =========================================================================
// Parallel-Transport (Bishop, 1975) Watertight Tube Sweep
// =========================================================================

fn rodrigues_rotate(v: [f64; 3], axis_unit: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(axis_unit, v);
    let kdv = dot3(axis_unit, v);
    add3(
        add3(scale3(v, c), scale3(kxv, s)),
        scale3(axis_unit, kdv * (1.0 - c)),
    )
}

/// Compute minimum-twist Bishop frames `(T_i, N_i, B_i)` along a polyline.
fn compute_bishop_frames(pts: &[[f64; 3]]) -> Vec<([f64; 3], [f64; 3], [f64; 3])> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            sub3(pts[1], pts[0])
        } else if i + 1 == n {
            sub3(pts[n - 1], pts[n - 2])
        } else {
            let t_prev = norm3(sub3(pts[i], pts[i - 1]));
            let t_next = norm3(sub3(pts[i + 1], pts[i]));
            let sum = add3(t_prev, t_next);
            if len3(sum) > 1e-12 { sum } else { t_next }
        };
        tangents.push(if len3(t) > 1e-12 { norm3(t) } else { [1.0, 0.0, 0.0] });
    }

    let t0 = tangents[0];
    let ref_axis = if t0[0].abs() < 0.85 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let n0 = norm3(cross3(t0, ref_axis));
    let b0 = norm3(cross3(t0, n0));

    let mut frames = Vec::with_capacity(n);
    frames.push((t0, n0, b0));

    for i in 1..n {
        let (t_prev, n_prev, _) = frames[i - 1];
        let t_cur = tangents[i];
        let k = cross3(t_prev, t_cur);
        let k_len = len3(k);
        let mut n_cur = if k_len > 1e-12 {
            let axis = scale3(k, 1.0 / k_len);
            let angle = k_len.atan2(dot3(t_prev, t_cur).clamp(-1.0, 1.0));
            rodrigues_rotate(n_prev, axis, angle)
        } else {
            n_prev
        };
        // Gram-Schmidt re-orthogonalize against t_cur.
        n_cur = sub3(n_cur, scale3(t_cur, dot3(n_cur, t_cur)));
        n_cur = if len3(n_cur) > 1e-12 {
            norm3(n_cur)
        } else {
            let alt = if t_cur[0].abs() < 0.85 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            norm3(cross3(t_cur, alt))
        };
        let b_cur = norm3(cross3(t_cur, n_cur));
        frames.push((t_cur, n_cur, b_cur));
    }
    frames
}

/// Sweep a closed, watertight, outward-oriented cylindrical tube along `centerline`.
fn sweep_watertight_tube(
    centerline: &[[f64; 3]],
    radius: f64,
    n_seg: usize,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let n = centerline.len();
    if n < 2 || radius <= 0.0 || n_seg < 3 {
        return (Vec::new(), Vec::new());
    }
    let frames = compute_bishop_frames(centerline);
    let mut verts = Vec::with_capacity(n * n_seg + 2);
    let mut tris = Vec::with_capacity((n - 1) * n_seg * 2 + 2 * n_seg);

    for (i, &p) in centerline.iter().enumerate() {
        let (_, n_vec, b_vec) = frames[i];
        for j in 0..n_seg {
            let phi = TAU * (j as f64) / (n_seg as f64);
            let (s, c) = phi.sin_cos();
            let offset = add3(scale3(n_vec, radius * c), scale3(b_vec, radius * s));
            verts.push(add3(p, offset));
        }
    }

    // Side quad strips: since (T, N, B) is right-handed (N x B = T, B x T = N),
    // advancing +phi then +T yields outward CCW triangles (+N normal).
    for i in 0..n - 1 {
        let r0 = (i * n_seg) as u32;
        let r1 = ((i + 1) * n_seg) as u32;
        for j in 0..n_seg {
            let jn = (j + 1) % n_seg;
            let v00 = r0 + j as u32;
            let v01 = r0 + jn as u32;
            let v10 = r1 + j as u32;
            let v11 = r1 + jn as u32;
            tris.push([v00, v01, v11]);
            tris.push([v00, v11, v10]);
        }
    }

    // Start cap (normal = -T_0) and end cap (normal = +T_{n-1}).
    let start_center_idx = verts.len() as u32;
    verts.push(centerline[0]);
    let end_center_idx = verts.len() as u32;
    verts.push(centerline[n - 1]);

    let last_ring = ((n - 1) * n_seg) as u32;
    for j in 0..n_seg {
        let jn = (j + 1) % n_seg;
        // Start cap faces -T_0 -> reverse winding.
        tris.push([start_center_idx, jn as u32, j as u32]);
        // End cap faces +T_{n-1} -> forward winding.
        tris.push([end_center_idx, last_ring + j as u32, last_ring + jn as u32]);
    }

    (verts, tris)
}

// =========================================================================
// Public API
// =========================================================================

/// Route a 3D cable or hose around all non-ignored obstacle solids in `asm`.
///
/// Evaluates obstacle AABBs and world-space triangle meshes (excluding `2 * diameter_m` start/end
/// connector collar zones), runs adaptive 3D grid A\* honoring optional `waypoints_hint`, fits a
/// tangent-matched smooth spline with obstacle repulsion and minimum bend-radius relaxation,
/// verifies discrete curvature and surface clearance, and sweeps a watertight cylindrical tube
/// using rotation-minimizing Bishop frames.
pub fn route_cable_around_assembly(
    asm: &AssemblyAsset,
    spec: &CableRouteSpec,
) -> Result<CableRouteResult, String> {
    if !(spec.diameter_m > 0.0 && spec.diameter_m.is_finite()) {
        return Err("cable diameter_m must be finite and > 0".into());
    }
    if !(spec.min_bend_radius_m >= 0.0 && spec.min_bend_radius_m.is_finite()) {
        return Err("cable min_bend_radius_m must be finite and >= 0".into());
    }
    if !(spec.clearance_m >= 0.0 && spec.clearance_m.is_finite()) {
        return Err("cable clearance_m must be finite and >= 0".into());
    }
    for (label, p) in [("start_pos", spec.start_pos), ("end_pos", spec.end_pos)] {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(format!("{label} contains non-finite coordinate"));
        }
    }
    let chord_vec = sub3(spec.end_pos, spec.start_pos);
    let chord = len3(chord_vec);
    if chord <= 1e-6 {
        return Err("start_pos and end_pos must be distinct".into());
    }

    let fallback_start_dir = scale3(chord_vec, 1.0 / chord);
    let start_dir = if len3(spec.start_dir) > 1e-12 && spec.start_dir.iter().all(|v| v.is_finite()) {
        norm3(spec.start_dir)
    } else {
        fallback_start_dir
    };
    let end_dir = if len3(spec.end_dir) > 1e-12 && spec.end_dir.iter().all(|v| v.is_finite()) {
        norm3(spec.end_dir)
    } else {
        scale3(fallback_start_dir, -1.0)
    };

    let cable_r = 0.5 * spec.diameter_m;
    let required_centerline_r = cable_r + spec.clearance_m;
    let field = ObstacleField::from_assembly(asm, spec.start_pos, spec.end_pos, spec.diameter_m);

    // Lead-out points along outward port normals so endpoints leave bulkheads cleanly.
    let lead = (1.5 * spec.diameter_m)
        .max(0.35 * spec.min_bend_radius_m)
        .min(0.22 * chord);
    let start_lead = add3(spec.start_pos, scale3(start_dir, lead));
    let end_lead = add3(spec.end_pos, scale3(end_dir, lead));

    // Assemble ordered leg anchors: start_lead -> [waypoints_hint...] -> end_lead.
    let mut anchors = Vec::with_capacity(spec.waypoints_hint.len() + 2);
    anchors.push(start_lead);
    for &wp in &spec.waypoints_hint {
        if wp.iter().all(|v| v.is_finite()) {
            anchors.push(wp);
        }
    }
    anchors.push(end_lead);

    // Build adaptive 3D voxel grid around all obstacles + anchors.
    let mut all_pts = vec![spec.start_pos, spec.end_pos];
    all_pts.extend_from_slice(&anchors);
    let (mut bmin, mut bmax) = field.world_bounds(&all_pts);
    let span = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(chord);
    let pad = (4.0 * required_centerline_r)
        .max(2.0 * spec.min_bend_radius_m)
        .max(0.25 * span)
        .max(0.15);
    for k in 0..3 {
        bmin[k] -= pad;
        bmax[k] += pad;
    }

    let ideal_h = (0.5 * required_centerline_r).max(span / 36.0).max(0.008);
    let mut grid = VoxelGrid::new(bmin, bmax, ideal_h, 90_000);
    let soft_margin = (2.0 * required_centerline_r).max(0.02);

    // Run A* leg-by-leg with progressive fallback if clearance envelope is very tight.
    let mut rough_pts: Vec<[f64; 3]> = vec![spec.start_pos];
    let gh = grid.h;
    for leg in anchors.windows(2) {
        let a = leg[0];
        let b = leg[1];
        let leg_path = if field.is_empty()
            || segment_is_clear(&field, a, b, required_centerline_r + 0.25 * gh, 0.5 * gh)
        {
            vec![a, b]
        } else if let Some(p) = astar_leg(
            &mut grid,
            &field,
            a,
            b,
            required_centerline_r + 0.15 * gh,
            soft_margin,
        ) {
            shortcut_polyline(&p, &field, required_centerline_r + 0.1 * gh, 0.4 * gh)
        } else if let Some(p) = astar_leg(&mut grid, &field, a, b, required_centerline_r, soft_margin) {
            shortcut_polyline(&p, &field, required_centerline_r, 0.4 * gh)
        } else if let Some(p) = astar_leg(&mut grid, &field, a, b, 0.5 * required_centerline_r, soft_margin) {
            shortcut_polyline(&p, &field, 0.5 * required_centerline_r, 0.4 * gh)
        } else {
            return Err(format!(
                "cable '{}': no collision-free route found between [{:.3}, {:.3}, {:.3}] and [{:.3}, {:.3}, {:.3}] (target may be enclosed or clearance unreachable)",
                spec.name, a[0], a[1], a[2], b[0], b[1], b[2]
            ));
        };

        for pt in leg_path {
            if rough_pts
                .last()
                .is_none_or(|prev| len3(sub3(pt, *prev)) > 1e-6)
            {
                rough_pts.push(pt);
            }
        }
    }
    if rough_pts
        .last()
        .is_none_or(|prev| len3(sub3(spec.end_pos, *prev)) > 1e-6)
    {
        rough_pts.push(spec.end_pos);
    }

    // Fit tangent-matched cubic spline and resample uniformly along arc length.
    let dense_spline = build_tangent_spline(&rough_pts, start_dir, end_dir, 10);
    let approx_len = polyline_length(&dense_spline).max(chord);
    let target_step = if spec.min_bend_radius_m > 1e-4 {
        (0.25 * spec.min_bend_radius_m).clamp(0.005, 0.04)
    } else {
        (approx_len / 60.0).clamp(0.005, 0.05)
    };
    let n_samples = ((approx_len / target_step).ceil() as usize).clamp(28, 220);
    let mut centerline = resample_polyline_uniform(&dense_spline, n_samples);

    // Relax curvature and enforce clearance outside collar zones.
    relax_centerline(
        &mut centerline,
        &field,
        spec.start_pos,
        start_dir,
        spec.end_pos,
        end_dir,
        required_centerline_r,
        spec.min_bend_radius_m,
        90,
    );
    // Re-uniformize spacing and do a final short curvature/clearance polish.
    centerline = resample_polyline_uniform(&centerline, n_samples);
    relax_centerline(
        &mut centerline,
        &field,
        spec.start_pos,
        start_dir,
        spec.end_pos,
        end_dir,
        required_centerline_r,
        spec.min_bend_radius_m,
        35,
    );

    // Exact metrics along final centerline.
    let length_m = polyline_length(&centerline);
    let min_achieved_bend_radius_m = compute_min_bend_radius(&centerline);
    let min_obstacle_clearance_m = if field.is_empty() {
        STRAIGHT_OR_UNOBSTRUCTED_M
    } else {
        let mut min_clr = STRAIGHT_OR_UNOBSTRUCTED_M;
        let sample_step = (0.5 * cable_r).clamp(0.003, 0.015);
        for seg in centerline.windows(2) {
            let p0 = seg[0];
            let p1 = seg[1];
            let d = len3(sub3(p1, p0));
            let steps = ((d / sample_step).ceil() as usize).max(1);
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let p = add3(p0, scale3(sub3(p1, p0), t));
                if field.in_collar(p) {
                    continue;
                }
                let (sdf, _) = field.signed_dist_and_grad(p);
                let surface_gap = sdf - cable_r;
                if surface_gap < min_clr {
                    min_clr = surface_gap;
                }
            }
        }
        min_clr
    };

    let bend_radius_ok = min_achieved_bend_radius_m + 1e-6 >= spec.min_bend_radius_m;
    let clearance_ok = min_obstacle_clearance_m + 1e-6 >= spec.clearance_m;

    let (swept_verts, swept_tris) = sweep_watertight_tube(&centerline, cable_r, TUBE_RADIAL_SEGMENTS);

    Ok(CableRouteResult {
        name: spec.name.clone(),
        centerline,
        length_m,
        min_achieved_bend_radius_m,
        min_obstacle_clearance_m,
        bend_radius_ok,
        clearance_ok,
        swept_verts,
        swept_tris,
    })
}

/// Convert a routed [`CableRouteResult`] into a watertight [`CadPart`] ready for insertion into an
/// [`AssemblyAsset`] (carrying routing verification metrics as exposed [`CadParam`] entries).
pub fn route_to_cad_part(res: &CableRouteResult, part_id: &str) -> CadPart {
    let mut part = CadPart::new(part_id, &res.name);
    part.add_param(CadParam::new("length_m", res.length_m, "m"));
    part.add_param(CadParam::new(
        "min_achieved_bend_radius_m",
        res.min_achieved_bend_radius_m,
        "m",
    ));
    part.add_param(CadParam::new(
        "min_obstacle_clearance_m",
        res.min_obstacle_clearance_m,
        "m",
    ));
    part.add_feature(
        format!("routed_cable_{}", res.name),
        CadFeatureKind::ImportedMesh {
            verts: res.swept_verts.clone(),
            tris: res.swept_tris.clone(),
            tag: res.name.clone(),
            face_ids: Vec::new(),
        },
    );
    part
}

/// Simplify a routed cable centerline into at most `max_waypoints` 3D routing waypoints (always
/// preserving exact start and end anchors) suitable for dynamic `spatial_tendon` binding.
///
/// Uses iterative Ramer–Douglas–Peucker farthest-point selection so high-curvature bends retain
/// higher waypoint density while straight segments collapse cleanly.
pub fn route_to_tendon_waypoints(res: &CableRouteResult, max_waypoints: usize) -> Vec<[f64; 3]> {
    let pts = &res.centerline;
    if pts.len() <= 2 || max_waypoints <= 2 {
        return match (pts.first(), pts.last()) {
            (Some(&a), Some(&b)) if pts.len() >= 2 => vec![a, b],
            (Some(&a), _) => vec![a],
            _ => Vec::new(),
        };
    }
    if pts.len() <= max_waypoints {
        return pts.clone();
    }

    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let mut kept_count = 2usize;

    // Greedily insert the vertex with maximum perpendicular deviation from its active chord.
    while kept_count < max_waypoints {
        let mut best_idx = None;
        let mut best_dist = -1.0f64;

        let mut seg_start = 0usize;
        for i in 1..pts.len() {
            if !keep[i] {
                continue;
            }
            let a = pts[seg_start];
            let b = pts[i];
            for k in (seg_start + 1)..i {
                let d = point_to_segment_dist(pts[k], a, b);
                if d > best_dist {
                    best_dist = d;
                    best_idx = Some(k);
                }
            }
            seg_start = i;
        }

        match best_idx {
            Some(idx) if best_dist > 1e-9 => {
                keep[idx] = true;
                kept_count += 1;
            }
            _ => break,
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect()
}

fn point_to_segment_dist(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ab2 = dot3(ab, ab);
    if ab2 <= 1e-18 {
        return len3(sub3(p, a));
    }
    let t = (dot3(sub3(p, a), ab) / ab2).clamp(0.0, 1.0);
    let q = add3(a, scale3(ab, t));
    len3(sub3(p, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::{PartInstance, Transform3D};
    use crate::brep::{FeatureOp, compute_mass_props};
    use crate::sketch::DimValue;
    use std::collections::HashMap;

    fn make_box_assembly(center: [f64; 3], size: [f64; 3]) -> AssemblyAsset {
        let mut asm = AssemblyAsset::new("obstacle_cell");
        let mut part = CadPart::new("box_obs", "ObstacleBox");
        part.add_feature(
            "box",
            CadFeatureKind::PrimitiveBox {
                center: [0.0; 3],
                size: [
                    DimValue::Value(size[0]),
                    DimValue::Value(size[1]),
                    DimValue::Value(size[2]),
                ],
                op: FeatureOp::Add,
            },
        );
        asm.parts.push(part);
        asm.instances.push(PartInstance {
            id: "obs_1".into(),
            name: "Obstacle 1".into(),
            part_id: "box_obs".into(),
            transform: Transform3D::from_translation(center),
            fixed: true,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
        asm
    }

    #[test]
    fn routes_around_central_obstacle_with_bend_radius_and_clearance() {
        // Obstacle box centered at [0.5, 0.0, 0.25], spanning x in [0.35, 0.65], y in [-0.20, 0.20], z in [0.05, 0.45]
        let asm = make_box_assembly([0.5, 0.0, 0.25], [0.30, 0.40, 0.40]);
        let spec = CableRouteSpec {
            name: "servo_power_harness".into(),
            start_pos: [0.0, 0.0, 0.25],
            start_dir: [1.0, 0.0, 0.0],
            end_pos: [1.0, 0.0, 0.25],
            end_dir: [-1.0, 0.0, 0.0],
            diameter_m: 0.020,
            min_bend_radius_m: 0.060,
            clearance_m: 0.015,
            color_rgba: [0.95, 0.55, 0.1, 1.0],
            waypoints_hint: Vec::new(),
        };

        let res = route_cable_around_assembly(&asm, &spec).expect("routing should succeed");
        assert!(res.centerline.len() >= 20);
        // Must detour around the box, so arc length exceeds the 1.0 m straight chord.
        assert!(res.length_m > 1.08, "expected detour length > 1.08 m, got {}", res.length_m);
        assert!(
            res.clearance_ok,
            "clearance violation: min_clr = {:.4} m < {:.4} m",
            res.min_obstacle_clearance_m,
            spec.clearance_m
        );
        assert!(
            res.bend_radius_ok,
            "bend radius violation: min_R = {:.4} m < {:.4} m",
            res.min_achieved_bend_radius_m,
            spec.min_bend_radius_m
        );

        // Verify swept tube is closed & watertight (every directed edge has an exact reverse partner)
        // and has positive polyhedral volume consistent with pi * r^2 * L.
        let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
        for &[a, b, c] in &res.swept_tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *edge_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        assert!(!edge_counts.is_empty());
        for (&(u, v), &cnt) in &edge_counts {
            assert_eq!(cnt, 1, "non-manifold directed edge ({u}, {v})");
            assert_eq!(
                edge_counts.get(&(v, u)).copied().unwrap_or(0),
                1,
                "open boundary edge ({u}, {v})"
            );
        }

        // Verify CadPart conversion, evaluation, and polyhedral volume matching pi * r^2 * L.
        let part = route_to_cad_part(&res, "harness_part");
        assert_eq!(part.id, "harness_part");
        let eval = evaluate_part(&part, &BTreeMap::new()).expect("routed CadPart should evaluate");
        assert_eq!(eval.tris.len(), res.swept_tris.len());
        let props = compute_mass_props(&eval, 1000.0);
        let r = 0.5 * spec.diameter_m;
        let v_cyl = std::f64::consts::PI * r * r * res.length_m;
        let rel_err = (props.volume - v_cyl).abs() / v_cyl;
        assert!(
            rel_err < 0.08,
            "tube volume {:.6e} should match pi*r^2*L {:.6e} (rel_err={:.3})",
            props.volume,
            v_cyl,
            rel_err
        );

        let wps = route_to_tendon_waypoints(&res, 8);
        assert!(wps.len() <= 8 && wps.len() >= 3);
        assert_eq!(wps[0], spec.start_pos);
        assert_eq!(*wps.last().unwrap(), spec.end_pos);
    }

    #[test]
    fn honors_waypoints_hint_and_unobstructed_straight_run() {
        let asm = AssemblyAsset::new("empty_cell");
        let spec = CableRouteSpec {
            name: "pneumatic_hose".into(),
            start_pos: [0.0, 0.0, 0.0],
            start_dir: [0.0, 0.0, 1.0],
            end_pos: [1.0, 0.0, 0.0],
            end_dir: [0.0, 0.0, 1.0],
            diameter_m: 0.012,
            min_bend_radius_m: 0.050,
            clearance_m: 0.010,
            color_rgba: [0.1, 0.5, 0.9, 1.0],
            waypoints_hint: vec![[0.5, 0.0, 0.35]],
        };
        let res = route_cable_around_assembly(&asm, &spec).expect("unobstructed route failed");
        assert!(res.bend_radius_ok);
        assert!(res.clearance_ok);
        // Arch should rise cleanly in +Z toward the hint waypoint.
        let max_z = res
            .centerline
            .iter()
            .map(|p| p[2])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_z > 0.20, "expected arched cable height > 0.20 m, got {max_z}");
    }
}

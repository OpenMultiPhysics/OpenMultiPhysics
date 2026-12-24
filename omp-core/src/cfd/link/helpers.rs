use super::{Corr, SpeciesSet};
use crate::cfd::defs::{BODY_SOURCES, FACES, HEAT_MODES, INLET, INLET_MODES, OPENINGS, PARTICLE_REGIONS};
use crate::cfd::geom::{self, Tri, V3, add, cross, dot, norm, qaxis, qrot, scale, sub, unit};
use crate::cfd::react::{self, REACTIONS};
use crate::math::euler_quat;
use crate::model::Project;
use crate::params::P;
use std::collections::HashMap;
use std::f64::consts::PI;

pub(super) fn connected_comp_iface(project: &Project, comp: u32, iface: &str) -> Option<(u32, String)> {
    project.connections.iter().find_map(|c| {
        if c.a.comp == comp && c.a.interface == iface {
            Some((c.b.comp, c.b.interface.clone()))
        } else if c.b.comp == comp && c.b.interface == iface {
            Some((c.a.comp, c.a.interface.clone()))
        } else {
            None
        }
    })
}

pub(super) fn connected_comp_ifaces(project: &Project, comp: u32, iface: &str) -> Vec<(u32, String)> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.interface == iface {
                Some((c.b.comp, c.b.interface.clone()))
            } else if c.b.comp == comp && c.b.interface == iface {
                Some((c.a.comp, c.a.interface.clone()))
            } else {
                None
            }
        })
        .collect()
}

/// All other components sharing the same `(comp, interface)` connection group as `(comp, iface)`
/// (matching `assemble.rs` union-find over interface nodes without crossing between distinct
/// interfaces of the same component), deduplicated in deterministic discovery order.
pub(super) fn mech_group_comps<'a>(project: &'a Project, comp: u32, iface: &str) -> Vec<&'a crate::model::Component> {
    use std::collections::{HashSet, VecDeque};
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut queue: VecDeque<(u32, String)> = VecDeque::new();
    let start = (comp, iface.to_string());
    visited.insert(start.clone());
    queue.push_back(start);
    let mut seen_comp: HashSet<u32> = HashSet::new();
    seen_comp.insert(comp);
    let mut out = Vec::new();
    while let Some((cur_c, cur_i)) = queue.pop_front() {
        for (nc, ni) in connected_comp_ifaces(project, cur_c, &cur_i) {
            if visited.insert((nc, ni.clone())) {
                queue.push_back((nc, ni));
            }
            if seen_comp.insert(nc)
                && let Some(c) = project.comp(nc)
            {
                out.push(c);
            }
        }
    }
    out
}

/// Deterministic SplitMix64 generator returning uniform values in `[0, 1)`.
fn next_u01(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub(super) fn point_in_poly_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect = ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn ray_x_hits_tri(p: V3, t: &Tri) -> bool {
    let (v0, v1, v2) = (t[0], t[1], t[2]);
    let e1 = sub(v1, v0);
    let e2 = sub(v2, v0);
    // ray direction d = (1, 0, 0) => d x e2 = (0, -e2_z, e2_y)
    let h = [0.0, -e2[2], e2[1]];
    let a = dot(e1, h);
    if a.abs() < 1e-14 {
        return false;
    }
    let f = 1.0 / a;
    let s = sub(p, v0);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = cross(s, e1);
    let v = f * q[0];
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let dist = f * dot(e2, q);
    dist > 1e-12
}

fn point_in_mesh_3d(p: V3, mesh: &[Tri]) -> bool {
    let mut hits = 0usize;
    for t in mesh {
        if ray_x_hits_tri(p, t) {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// Generates deterministic world-meter initial positions `[x, y, z]` for a `cfd_particles` component.
/// `limit`: optional cap (used by 3D scene preview for large particle counts).
pub(in crate::cfd) fn seed_particle_positions(
    project: &Project,
    case: usize,
    comp: &crate::model::Component,
    dim3: bool,
    z_plane: f64,
    limit: Option<usize>,
) -> Result<Vec<V3>, String> {
    let mp = P { comp, project, case };
    let total = mp.int("count")?;
    if total <= 0 {
        return Err(format!("{}: particle count must be positive ({total})", comp.name));
    }
    let total = total as usize;
    let n = limit.map_or(total, |cap| total.min(cap));
    let mut rng = (mp.int("seed")? as u64) ^ 0xA076_1D64_78BD_642F;
    let region = mp.choice("region");
    if region == PARTICLE_REGIONS[1] {
        let mut c = mp.vec3("center")?;
        if !dim3 {
            c[2] = z_plane;
        }
        return Ok(vec![c; n]);
    }
    if region == PARTICLE_REGIONS[0] {
        let c = mp.vec3("center")?;
        let sz = mp.vec3("size")?;
        if sz[0] < 0.0 || sz[1] < 0.0 || (dim3 && sz[2] < 0.0) {
            return Err(format!("{}: seed box size must be non-negative", comp.name));
        }
        let mut pts = Vec::with_capacity(n);
        for _ in 0..n {
            let x = c[0] + (next_u01(&mut rng) - 0.5) * sz[0];
            let y = c[1] + (next_u01(&mut rng) - 0.5) * sz[1];
            let z = if dim3 { c[2] + (next_u01(&mut rng) - 0.5) * sz[2] } else { z_plane };
            pts.push([x, y, z]);
        }
        return Ok(pts);
    }
    // Geometry asset
    let Some(gr) = &comp.geom else {
        return Err(format!("{}: bind a Geometry Asset for seed region '{}'", comp.name, PARTICLE_REGIONS[2]));
    };
    let asset = project
        .geometry(gr.asset_id)
        .ok_or_else(|| format!("{}: Geometry Asset #{} not found", comp.name, gr.asset_id))?;
    let (mesh, poly, _) = asset_to_cfd_geom(project, case, asset, dim3, None)?;
    if dim3 {
        if mesh.is_empty() {
            return Err(format!("{}: bound Geometry Asset produced an empty 3D mesh", comp.name));
        }
        let (lo, hi) = geom::bounds(&mesh);
        let mut pts = Vec::with_capacity(n);
        let max_tries = (n * 500).max(10_000);
        let mut tries = 0usize;
        while pts.len() < n && tries < max_tries {
            tries += 1;
            let p = [
                lo[0] + next_u01(&mut rng) * (hi[0] - lo[0]),
                lo[1] + next_u01(&mut rng) * (hi[1] - lo[1]),
                lo[2] + next_u01(&mut rng) * (hi[2] - lo[2]),
            ];
            if point_in_mesh_3d(p, &mesh) {
                pts.push(p);
            }
        }
        if pts.len() < n {
            return Err(format!(
                "{}: bound Geometry Asset has zero or degenerate interior volume for particle seeding",
                comp.name
            ));
        }
        Ok(pts)
    } else {
        if poly.len() < 3 {
            return Err(format!("{}: bound Geometry Asset produced an empty 2D polygon", comp.name));
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &poly {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
        let mut pts = Vec::with_capacity(n);
        let max_tries = (n * 500).max(10_000);
        let mut tries = 0usize;
        while pts.len() < n && tries < max_tries {
            tries += 1;
            let x = lo[0] + next_u01(&mut rng) * (hi[0] - lo[0]);
            let y = lo[1] + next_u01(&mut rng) * (hi[1] - lo[1]);
            if point_in_poly_2d([x, y], &poly) {
                pts.push([x, y, z_plane]);
            }
        }
        if pts.len() < n {
            return Err(format!(
                "{}: bound Geometry Asset has zero or degenerate 2D area for particle seeding",
                comp.name
            ));
        }
        Ok(pts)
    }
}

/// Parses comma-separated non-negative device ids (empty string -> empty Vec).
pub(super) fn parse_device_ids(raw: &str) -> Result<Vec<i32>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(vec![]);
    }
    let mut ids = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        let id = t.parse::<i32>().map_err(|_| {
            format!("invalid device id '{t}' in devices list '{raw}' (expected comma-separated non-negative integers)")
        })?;
        if id < 0 {
            return Err(format!("device id {id} in '{raw}' must be >= 0"));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// Parsed `device_weights` specification for `omp-lbm` `INIT weights=...`.
pub(super) enum ParsedDeviceWeights {
    Default,
    Auto,
    Uniform,
    Explicit(Vec<f64>),
}

impl ParsedDeviceWeights {
    pub(super) fn to_init_arg(&self) -> Option<String> {
        match self {
            Self::Default => None,
            Self::Auto => Some("auto".to_string()),
            Self::Uniform => Some("uniform".to_string()),
            Self::Explicit(ws) => Some(ws.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",")),
        }
    }
}

/// Parses and validates optional `device_weights` (`""`, `"auto"`, `"uniform"`, or comma-separated
/// positive finite numbers matching `expected_count` when `Some`).
pub(super) fn parse_device_weights(raw: &str, expected_count: Option<usize>) -> Result<ParsedDeviceWeights, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ParsedDeviceWeights::Default);
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(ParsedDeviceWeights::Auto);
    }
    if trimmed.eq_ignore_ascii_case("uniform") {
        return Ok(ParsedDeviceWeights::Uniform);
    }
    let mut vals = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        let w = t.parse::<f64>().map_err(|_| {
            format!("invalid device weight '{t}' in 'Device weights' '{raw}' (expected 'auto', 'uniform', or comma-separated positive numbers)")
        })?;
        if !(w.is_finite() && w > 0.0) {
            return Err(format!("device weight '{t}' in 'Device weights' '{raw}' must be positive and finite"));
        }
        vals.push(w);
    }
    if let Some(n) = expected_count
        && vals.len() != n
    {
        return Err(format!(
            "'Device weights' has {} entries, which does not match {} selected device(s)",
            vals.len(),
            n
        ));
    }
    Ok(ParsedDeviceWeights::Explicit(vals))
}

/// Computes `(unique_device_id, fraction_of_total_bytes)` for each distinct device in `dev_ids`,
/// using explicit `device_weights` when provided (and matching `dev_ids.len()`) or uniform slot
/// shares otherwise.
pub(super) fn per_device_weight_shares(dev_ids: &[i32], weights: Option<&ParsedDeviceWeights>) -> Vec<(i32, f64)> {
    if dev_ids.is_empty() {
        return vec![];
    }
    let mut uniq = dev_ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let explicit_ws = match weights {
        Some(ParsedDeviceWeights::Explicit(ws)) if ws.len() == dev_ids.len() => Some(ws.as_slice()),
        _ => None,
    };
    let w_sum: f64 = explicit_ws.map(|ws| ws.iter().sum::<f64>()).unwrap_or(0.0);
    uniq.into_iter()
        .map(|did| {
            let share = if let Some(ws) = explicit_ws
                && w_sum > 0.0
            {
                let dev_w: f64 = dev_ids.iter().zip(ws.iter()).filter(|&(&id, _)| id == did).map(|(_, &w)| w).sum();
                dev_w / w_sum
            } else {
                let cnt = dev_ids.iter().filter(|&&id| id == did).count() as f64;
                cnt / dev_ids.len() as f64
            };
            (did, share)
        })
        .collect()
}

/// Center and extent `[dx, dy, dz]` of a `cfd_domain` from its bound `GeometryAsset`
/// (or legacy `center`/`size` params if unbound).
pub(in crate::cfd) fn domain_bounds(
    project: &Project,
    case: usize,
    d: &crate::model::Component,
    dim3: bool,
) -> Result<(V3, V3), String> {
    if let Some(gr) = &d.geom {
        let asset = project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: Geometry Asset #{} not found", d.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&project.cases, case);
        let depth_or = |dz: f64| -> f64 {
            if dim3 {
                dz
            } else if asset.dim == crate::geom::GeomDim::D2 || d.params.contains_key("depth") {
                P { comp: d, project, case }.num("depth").unwrap_or(1.0)
            } else if dz > 0.0 {
                dz
            } else {
                P { comp: d, project, case }.num("depth").unwrap_or(1.0)
            }
        };
        match asset.single_primitive(&env)? {
            Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg })
                if rot_deg.iter().all(|a| a.abs() < 1e-12) =>
            {
                return Ok((center, [size[0], size[1], depth_or(size[2])]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius }) => {
                let d2 = 2.0 * radius;
                return Ok((center, [d2, d2, depth_or(d2)]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Rect { center, size, angle_deg })
                if angle_deg.abs() < 1e-12 && !dim3 && asset.plane == crate::fe::Plane::default() =>
            {
                return Ok(([center[0], center[1], 0.0], [size[0], size[1], depth_or(0.0)]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Circle { center, radius })
                if !dim3 && asset.plane == crate::fe::Plane::default() =>
            {
                let d2 = 2.0 * radius;
                return Ok(([center[0], center[1], 0.0], [d2, d2, depth_or(0.0)]));
            }
            _ => {}
        }
        let preview = crate::geom::eval::eval_preview(asset, &env, Some(&project.geometries))?;
        let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
        if !pts.is_empty() {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
            let size = [hi[0] - lo[0], hi[1] - lo[1], depth_or(hi[2] - lo[2])];
            return Ok((center, size));
        }
    }
    if d.params.contains_key("size") {
        let dp = P { comp: d, project, case };
        let mut sz = dp.vec3("size")?;
        if !dim3 && d.params.contains_key("depth") {
            sz[2] = dp.num("depth").unwrap_or(sz[2]);
        }
        return Ok((dp.vec3("center").unwrap_or([0.0; 3]), sz));
    }
    Err(format!("{}: bind a Geometry Asset to define the CFD domain box", d.name))
}

/// Converts a `GeometryAsset` into a 3D triangle mesh (when `dim3`) or a 2D closed polygon outline
/// (when `!dim3`), plus an optional `(Corr, l_char)` hint for forced-convection correlations.
pub(in crate::cfd) fn asset_to_cfd_geom(
    project: &Project,
    case: usize,
    asset: &crate::geom::GeometryAsset,
    dim3: bool,
    tilt_q: Option<[f64; 4]>,
) -> Result<(Vec<Tri>, Vec<[f64; 2]>, Option<(Corr, f64)>), String> {
    asset_to_cfd_geom_dx(project, case, asset, dim3, tilt_q, None)
}

/// `asset_to_cfd_geom` for a lattice of cell size `dx` [m]: the spheres, cylinders and circles are tessellated with
/// a chord sagitta of at most 0.005 cells (`geom::round_segments`; at least 96 segments, a sphere at most 512 around
/// its equator, about 260 000 triangles). `None` (views and seeding, no lattice): the coarse default tessellation
/// (sphere 24 rings, cylinder 48 and circle 96 segments). Other round shapes (an ellipsoid, shapes of a CAD asset)
/// come from the geometry preview mesh with its own tolerance.
pub(in crate::cfd) fn asset_to_cfd_geom_dx(
    project: &Project,
    case: usize,
    asset: &crate::geom::GeometryAsset,
    dim3: bool,
    tilt_q: Option<[f64; 4]>,
    dx: Option<f64>,
) -> Result<(Vec<Tri>, Vec<[f64; 2]>, Option<(Corr, f64)>), String> {
    use crate::geom::GeomDim;
    use crate::geom::eval::EvaluatedPrimitive;
    let env = crate::geom::eval::case_env(&project.cases, case);
    let single = asset.single_primitive(&env)?;
    let corr_hint = match &single {
        Some(EvaluatedPrimitive::Sphere { radius, .. }) => {
            Some((if dim3 { Corr::Sphere } else { Corr::Cylinder }, 2.0 * radius))
        }
        Some(EvaluatedPrimitive::Cylinder { radius, .. } | EvaluatedPrimitive::Circle { radius, .. }) => {
            Some((Corr::Cylinder, 2.0 * radius))
        }
        _ => None,
    };
    if dim3 {
        match single {
            Some(EvaluatedPrimitive::Box { center, size, rot_deg }) => {
                let q = euler_quat(rot_deg);
                let m = geom::box_mesh(size).into_iter().map(|t| t.map(|p| add(center, qrot(q, p)))).collect();
                return Ok((m, vec![], corr_hint));
            }
            Some(EvaluatedPrimitive::Sphere { center, radius }) => {
                // `sphere_mesh` takes half of the equator's segments as its argument
                let n = dx.map_or(24, |dx| geom::round_segments(radius, dx, geom::SPHERE_SEGMENTS_MAX).div_ceil(2));
                let m = geom::sphere_mesh(radius, n).into_iter().map(|t| t.map(|p| add(center, p))).collect();
                return Ok((m, vec![], corr_hint));
            }
            Some(EvaluatedPrimitive::Cylinder { a, b, radius }) => {
                let ax = sub(b, a);
                let len = norm(ax);
                if len > 1e-12 {
                    let ctr = scale(add(a, b), 0.5);
                    let q = geom::q_from_z(ax);
                    let n = dx.map_or(48, |dx| geom::round_segments(radius, dx, geom::ROUND_SEGMENTS_MAX));
                    let m = geom::cylinder_mesh(radius, len, n)
                        .into_iter()
                        .map(|t| t.map(|p| add(ctr, qrot(q, p))))
                        .collect();
                    return Ok((m, vec![], corr_hint));
                }
            }
            _ => {}
        }
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
        let v = &outcome.preview.verts;
        let mesh: Vec<Tri> =
            outcome.preview.tris.iter().map(|t| [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]]).collect();
        return Ok((mesh, vec![], corr_hint));
    }

    // 2D domain: exact 2D region rings if 2D asset, else convex hull of projected 3D vertices
    let map_2d = |p: [f64; 2]| -> [f64; 2] {
        let w = if asset.plane == crate::fe::Plane::default() { [p[0], p[1], 0.0] } else { asset.plane.to_world(p) };
        let r = match tilt_q {
            Some(qt) => qrot(qt, w),
            None => w,
        };
        [r[0], r[1]]
    };
    // Single union Circle uses at least 96 segments before region(auto_tol()) (50-gon has 0.26% area deficit).
    if asset.dim == GeomDim::D2
        && let Some(EvaluatedPrimitive::Circle { center, radius }) = single
    {
        let n = dx.map_or(96, |dx| geom::round_segments(radius, dx, geom::ROUND_SEGMENTS_MAX));
        let poly: Vec<[f64; 2]> =
            geom::circle(radius, n).into_iter().map(|p| map_2d([center[0] + p[0], center[1] + p[1]])).collect();
        return Ok((vec![], poly, corr_hint));
    }
    let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
    if asset.dim == GeomDim::D2
        && let Some(ref g2) = outcome.geom2d
    {
        let tol = g2.auto_tol();
        let rings = g2.region(tol);
        if let Some(ring) = rings.into_iter().find(|r| crate::geom2d::ring_area(r) > 0.0) {
            let poly: Vec<[f64; 2]> = if asset.plane == crate::fe::Plane::default() && tilt_q.is_none() {
                ring
            } else {
                ring.into_iter().map(map_2d).collect()
            };
            return Ok((vec![], poly, corr_hint));
        }
    }
    let pts: Vec<[f64; 2]> = outcome
        .preview
        .verts
        .iter()
        .map(|p| {
            let r = match tilt_q {
                Some(qt) => qrot(qt, *p),
                None => *p,
            };
            [r[0], r[1]]
        })
        .collect();
    let poly = geom::convex_hull(pts);
    Ok((vec![], poly, corr_hint))
}

#[derive(Clone)]
pub(in crate::cfd) enum InletOpening {
    AllFace,
    Rect { u: f64, v: f64, hw: f64, hh: f64 },
    Circle { u: f64, v: f64, r: f64 },
    Polys { rings: Vec<Vec<[f64; 2]>> },
    Selectors { sels: Vec<crate::geom::GeomSelector> },
    Box3D { lo: V3, hi: V3 },
}

pub(in crate::cfd) struct InletSpec {
    pub fi: usize,
    pub label: String,
    pub opening: InletOpening,
}

impl InletSpec {
    pub fn contains_uv(&self, u: f64, v: f64, p3: V3, dim3: bool) -> bool {
        match &self.opening {
            InletOpening::AllFace => true,
            InletOpening::Rect { u: cu, v: cv, hw, hh } => (u - cu).abs() <= *hw && (!dim3 || (v - cv).abs() <= *hh),
            InletOpening::Circle { u: cu, v: cv, r } => {
                if dim3 {
                    (u - cu).hypot(v - cv) <= *r
                } else {
                    (u - cu).abs() <= *r
                }
            }
            InletOpening::Polys { rings } => {
                if dim3 {
                    crate::geom2d::point_in_region([u, v], rings)
                } else {
                    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
                    for r in rings {
                        for p in r {
                            umin = umin.min(p[0]);
                            umax = umax.max(p[0]);
                        }
                    }
                    u >= umin && u <= umax
                }
            }
            InletOpening::Selectors { sels } => sels.iter().any(|s| match s {
                crate::geom::GeomSelector::Box { min, max } => (0..3).all(|k| p3[k] >= min[k] && p3[k] <= max[k]),
                crate::geom::GeomSelector::Sphere { center, radius } => norm(sub(p3, *center)) <= *radius,
                _ => false,
            }),
            InletOpening::Box3D { lo, hi } => {
                let (b0, b1) = match self.fi / 2 {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                u >= lo[b0] && u <= hi[b0] && (!dim3 || (v >= lo[b1] && v <= hi[b1]))
            }
        }
    }

    pub fn center_uv(&self, lo: V3, bsize: V3) -> (f64, f64) {
        let (b0, b1) = match self.fi / 2 {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        match &self.opening {
            InletOpening::Rect { u, v, .. } | InletOpening::Circle { u, v, .. } => (*u, *v),
            InletOpening::Polys { rings } => {
                let (mut u0, mut u1, mut v0, mut v1) =
                    (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for r in rings {
                    for p in r {
                        u0 = u0.min(p[0]);
                        u1 = u1.max(p[0]);
                        v0 = v0.min(p[1]);
                        v1 = v1.max(p[1]);
                    }
                }
                if u0.is_finite() {
                    (0.5 * (u0 + u1), 0.5 * (v0 + v1))
                } else {
                    (lo[b0] + 0.5 * bsize[b0], lo[b1] + 0.5 * bsize[b1])
                }
            }
            InletOpening::Box3D { lo: blo, hi: bhi } => (0.5 * (blo[b0] + bhi[b0]), 0.5 * (blo[b1] + bhi[b1])),
            _ => (lo[b0] + 0.5 * bsize[b0], lo[b1] + 0.5 * bsize[b1]),
        }
    }

    pub fn area(&self, bsize: V3, dim3: bool, span: f64) -> f64 {
        let (b0, b1) = match self.fi / 2 {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        match &self.opening {
            InletOpening::AllFace => bsize[b0] * if dim3 { bsize[b1] } else { span },
            InletOpening::Rect { hw, hh, .. } => (2.0 * hw) * if dim3 { 2.0 * hh } else { span },
            InletOpening::Circle { r, .. } => {
                if dim3 {
                    PI * r * r
                } else {
                    2.0 * r * span
                }
            }
            InletOpening::Polys { rings } => {
                if dim3 {
                    rings.iter().map(|r| crate::geom2d::ring_area(r)).sum::<f64>().abs()
                } else {
                    let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
                    for r in rings {
                        for p in r {
                            u0 = u0.min(p[0]);
                            u1 = u1.max(p[0]);
                        }
                    }
                    (u1 - u0).max(0.0) * span
                }
            }
            InletOpening::Box3D { lo, hi } => {
                (hi[b0] - lo[b0]).abs() * if dim3 { (hi[b1] - lo[b1]).abs() } else { span }
            }
            InletOpening::Selectors { .. } => bsize[b0] * if dim3 { bsize[b1] } else { span },
        }
    }
}

pub(in crate::cfd) fn inlet_spec(
    project: &Project,
    case: usize,
    dom_comp: &crate::model::Component,
    inlet_comp: &crate::model::Component,
    lo: V3,
    bsize: V3,
    dim3: bool,
) -> Result<InletSpec, String> {
    use crate::geom::eval::EvaluatedPrimitive;
    use crate::geom::{GeomDim, GeomSelector};
    let (_, dom_iface) = connected_comp_iface(project, inlet_comp.id, "domain")
        .ok_or_else(|| format!("{}: not wired to a CFD domain", inlet_comp.name))?;
    let dom_asset = dom_comp.geom.as_ref().and_then(|g| project.geometry(g.asset_id));
    let dom_idef = dom_asset.and_then(|a| a.interfaces.iter().find(|i| i.name == dom_iface));
    let mp = P { comp: inlet_comp, project, case };

    let fi: usize = if let Some(idef) = dom_idef {
        if let Some((point, normal)) = idef.selectors.iter().find_map(|s| match s {
            GeomSelector::Plane { point, normal, .. } => Some((*point, *normal)),
            _ => None,
        }) {
            let ax = if normal[0].abs() >= normal[1].abs() && normal[0].abs() >= normal[2].abs() {
                0
            } else if normal[1].abs() >= normal[2].abs() {
                1
            } else {
                2
            };
            let hi_side = (point[ax] - lo[ax]) > 0.5 * bsize[ax];
            2 * ax + usize::from(hi_side)
        } else {
            match idef.name.as_str() {
                "face x0" | "x min" => 0,
                "face x1" | "x max" => 1,
                "face y0" | "y min" => 2,
                "face y1" | "y max" => 3,
                "face z0" | "z min" => 4,
                "face z1" | "z max" => 5,
                _ => {
                    let pt = idef.selectors.iter().find_map(|s| match s {
                        GeomSelector::Box { min, max } => Some(scale(add(*min, *max), 0.5)),
                        GeomSelector::Sphere { center, .. } | GeomSelector::Nearest { point: center } => Some(*center),
                        _ => None,
                    });
                    let Some(pt) = pt else {
                        return Err(format!(
                            "{}: cannot determine domain box face for interface '{}'",
                            inlet_comp.name, dom_iface
                        ));
                    };
                    let mut best = (0usize, f64::INFINITY);
                    for k in 0..(if dim3 { 3 } else { 2 }) {
                        let d0 = (pt[k] - lo[k]).abs();
                        let d1 = (pt[k] - (lo[k] + bsize[k])).abs();
                        if d0 < best.1 {
                            best = (2 * k, d0);
                        }
                        if d1 < best.1 {
                            best = (2 * k + 1, d1);
                        }
                    }
                    best.0
                }
            }
        }
    } else if inlet_comp.params.contains_key("face") {
        let f = mp.choice("face");
        FACES.iter().position(|x| *x == f).unwrap_or(2)
    } else if dom_iface != "objects" {
        match dom_iface.as_str() {
            "face x0" | "x min" => 0,
            "face x1" | "x max" => 1,
            "face y0" | "y min" => 2,
            "face y1" | "y max" => 3,
            "face z0" | "z min" => 4,
            "face z1" | "z max" => 5,
            _ => return Err(format!("{}: wire 'domain' to a face interface on {}", inlet_comp.name, dom_comp.name)),
        }
    } else {
        return Err(format!(
            "{}: wire 'domain' to a face interface on {} (e.g. 'face y0')",
            inlet_comp.name, dom_comp.name
        ));
    };

    let (b0, b1) = match fi / 2 {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let label =
        dom_idef.map(|i| i.name.clone()).unwrap_or_else(|| FACES.get(fi).copied().unwrap_or("face").to_string());

    let opening = if let Some(gr) = &inlet_comp.geom {
        let asset = project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: Geometry Asset #{} not found", inlet_comp.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&project.cases, case);
        if asset.dim == GeomDim::D2 && asset.plane == crate::fe::Plane::default() {
            match asset.single_primitive(&env)? {
                Some(EvaluatedPrimitive::Circle { center, radius }) => {
                    if dim3 {
                        InletOpening::Circle { u: center[0], v: center[1], r: radius }
                    } else {
                        InletOpening::Circle { u: center[b0], v: 0.0, r: radius }
                    }
                }
                Some(EvaluatedPrimitive::Rect { center, size, angle_deg }) if angle_deg.abs() < 1e-9 => {
                    if dim3 {
                        InletOpening::Rect { u: center[0], v: center[1], hw: 0.5 * size[0], hh: 0.5 * size[1] }
                    } else {
                        InletOpening::Rect { u: center[b0], v: 0.0, hw: 0.5 * size[b0], hh: 0.0 }
                    }
                }
                _ => {
                    let out = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
                    let g2 = out
                        .geom2d
                        .as_ref()
                        .ok_or_else(|| format!("{}: 2D opening geometry invalid", inlet_comp.name))?;
                    let rings = g2.region(g2.auto_tol());
                    let rings = if dim3 {
                        rings
                    } else {
                        rings.into_iter().map(|ring| ring.into_iter().map(|p| [p[b0], 0.0]).collect()).collect()
                    };
                    InletOpening::Polys { rings }
                }
            }
        } else if asset.dim == GeomDim::D2 {
            let out = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
            let g2 = out.geom2d.as_ref().ok_or_else(|| format!("{}: 2D opening geometry invalid", inlet_comp.name))?;
            let rings: Vec<Vec<[f64; 2]>> = if asset.plane == crate::fe::Plane::default() {
                let raw = g2.region(g2.auto_tol());
                if dim3 {
                    raw
                } else {
                    raw.into_iter().map(|ring| ring.into_iter().map(|p| [p[b0], 0.0]).collect()).collect()
                }
            } else {
                g2.region(g2.auto_tol())
                    .into_iter()
                    .map(|ring| {
                        ring.into_iter()
                            .map(|p| {
                                let w = asset.plane.to_world(p);
                                [w[b0], w[b1]]
                            })
                            .collect()
                    })
                    .collect()
            };
            InletOpening::Polys { rings }
        } else {
            let preview = crate::geom::eval::eval_preview(asset, &env, Some(&project.geometries))?;
            let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
            let mut blo = [f64::INFINITY; 3];
            let mut bhi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    blo[k] = blo[k].min(p[k]);
                    bhi[k] = bhi[k].max(p[k]);
                }
            }
            InletOpening::Box3D { lo: blo, hi: bhi }
        }
    } else if let Some(idef) = dom_idef
        && idef.selectors.iter().any(|s| matches!(s, GeomSelector::Box { .. } | GeomSelector::Sphere { .. }))
    {
        let sels: Vec<_> = idef
            .selectors
            .iter()
            .filter(|s| matches!(s, GeomSelector::Box { .. } | GeomSelector::Sphere { .. }))
            .cloned()
            .collect();
        InletOpening::Selectors { sels }
    } else if inlet_comp.params.contains_key("shape") || inlet_comp.params.contains_key("pos") {
        let pos = mp.vec3("pos").unwrap_or([0.0; 3]);
        if mp.choice("shape") == OPENINGS[1] {
            InletOpening::Circle { u: pos[b0], v: pos[b1], r: 0.5 * mp.num("diameter").unwrap_or(0.02) }
        } else {
            InletOpening::Rect {
                u: pos[b0],
                v: pos[b1],
                hw: 0.5 * mp.num("width").unwrap_or(0.02),
                hh: 0.5 * mp.num("height").unwrap_or(0.02),
            }
        }
    } else {
        InletOpening::AllFace
    };

    Ok(InletSpec { fi, label, opening })
}

pub(super) fn connected_domain(project: &Project, comp: u32) -> Vec<u32> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.interface == "domain" {
                Some(c.b.comp)
            } else if c.b.comp == comp && c.b.interface == "domain" {
                Some(c.a.comp)
            } else {
                None
            }
        })
        .filter(|id| project.comp(*id).is_some_and(|c| c.kind == "cfd_domain"))
        .collect()
}

/// Factor of the startup ramp at time `t` [s]: the quintic smooth step over `t_ramp` that the lattice applies to its
/// far field and initial flow (`STARTUP`), 1 without a ramp.
pub(super) fn startup_ramp(t: f64, t_ramp: f64) -> f64 {
    if t_ramp <= 0.0 {
        return 1.0;
    }
    let x = (t / t_ramp).clamp(0.0, 1.0);
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

/// Hydrostatic pressure difference ρ·g·(r_i − r_j) [Pa] that a probe pair adds to the difference of the lattice
/// pressures of probe `i` and its reference `j` (`dr` = r_i − r_j [m], `g` [m/s²], `rho` [kg/m³]). The lattice leaves
/// the weight of the fluid out unless it carries gravity as a volume force without Boussinesq buoyancy
/// (`lattice_weight`: a free surface, or coupled particles in a box closed along gravity); then its pressure field
/// holds the hydrostatic part, c_s²·∇ρ = f, and adding it again would count it twice.
pub fn probe_dp_hydro(rho: f64, g: V3, dr: V3, lattice_weight: bool) -> f64 {
    if lattice_weight { 0.0 } else { rho * dot(g, dr) }
}

pub(super) fn fmt(v: f64) -> String {
    crate::model::fmt_num(v)
}

/// Two unit vectors perpendicular to the unit vector `a` and to each other (right-handed with `a`).
pub(super) fn perp(a: V3) -> (V3, V3) {
    let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = unit(cross(a, h));
    (e1, cross(a, e1))
}

/// Yaw angle of a quaternion (rotation about z).
pub(super) fn yaw(q: [f64; 4]) -> f64 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

/// Centre (middle of the bounding box) and radius about it (largest distance of a point) of a shape given by its
/// points in the object frame. The approach flow of a heated object is sampled around this sphere, not around the
/// object's origin, which can be far from the shape (a circle asset at an offset, a body whose reference point is
/// elsewhere).
pub(super) fn shape_sphere(pts: impl Iterator<Item = V3> + Clone) -> (V3, f64) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in pts.clone() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if !lo[0].is_finite() {
        return ([0.0; 3], 0.0);
    }
    let c = scale(add(lo, hi), 0.5);
    (c, pts.map(|p| norm(sub(p, c))).fold(0.0, f64::max))
}

/// World position of the shape centre `shape_c` (object frame) of an object at `c` with orientation `q`; in 2D the
/// orientation is its yaw about z.
pub(super) fn shape_centre_world(c: V3, q: [f64; 4], shape_c: V3, dim3: bool) -> V3 {
    if dim3 { add(c, qrot(q, shape_c)) } else { add(c, qrot(qaxis([0.0, 0.0, 1.0], yaw(q)), shape_c)) }
}

/// Points at which the approach flow of a heated object is sampled, around the sphere (`centre`, `radius`) of its shape:
/// the ring at `radius + 2 dx` (see `ring_dirs`), then the upstream point one characteristic length (at least two
/// cells) off the shape against `flow_dir` with the cross of lateral points over the frontal extent
/// (0.75 radius), and the point two cells downstream.
pub(super) fn approach_samples(dim3: bool, centre: V3, radius: f64, l_char: f64, flow_dir: V3, dx: f64) -> Vec<V3> {
    let r = radius + 2.0 * dx;
    let r_up = radius + (2.0 * dx).max(l_char);
    let mut v: Vec<V3> = ring_dirs(dim3).into_iter().map(|d| add(centre, scale(d, r))).collect();
    let up = sub(centre, scale(flow_dir, r_up));
    let lat: Vec<V3> = if dim3 {
        let (e1, e2) = perp(flow_dir);
        vec![e1, scale(e1, -1.0), e2, scale(e2, -1.0)]
    } else {
        let e = [-flow_dir[1], flow_dir[0], 0.0];
        vec![e, scale(e, -1.0)]
    };
    v.push(up);
    for e in lat {
        v.push(add(up, scale(e, 0.75 * radius)));
    }
    v.push(sub(centre, scale(flow_dir, r)));
    v
}

/// Directions of the ring of approach-flow samples around an object: 8 in the x–y plane (2D), the 6 axes and the
/// 8 diagonals (3D).
pub(super) fn ring_dirs(dim3: bool) -> Vec<V3> {
    if dim3 {
        let mut v: Vec<V3> = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let s = 1.0 / 3f64.sqrt();
        for x in [-s, s] {
            for y in [-s, s] {
                for z in [-s, s] {
                    v.push([x, y, z]);
                }
            }
        }
        v
    } else {
        (0..8)
            .map(|k| {
                let a = k as f64 * PI / 4.0;
                [a.cos(), a.sin(), 0.0]
            })
            .collect()
    }
}

/// Mean Nusselt number of forced convection.
pub(super) fn nusselt(c: Corr, re: f64, pr: f64) -> f64 {
    let re = re.max(0.0);
    match c {
        // Ranz–Marshall
        Corr::Sphere => 2.0 + 0.6 * re.sqrt() * pr.cbrt(),
        // Churchill–Bernstein
        Corr::Cylinder => {
            0.3 + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25)
                * (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8)
        }
        // flat plate, laminar / mixed
        Corr::Plate => {
            if re < 5e5 {
                0.664 * re.sqrt() * pr.cbrt()
            } else {
                (0.037 * re.powf(0.8) - 871.0) * pr.cbrt()
            }
        }
    }
}

/// Mean Nusselt number of natural convection at Rayleigh number `ra` (Churchill–Chu: horizontal cylinder, sphere,
/// vertical plate).
pub(super) fn nusselt_natural(c: Corr, ra: f64, pr: f64) -> f64 {
    let ra = ra.max(0.0);
    match c {
        Corr::Cylinder => {
            (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2)
        }
        Corr::Sphere => 2.0 + 0.589 * ra.powf(0.25) / (1.0 + (0.469 / pr).powf(9.0 / 16.0)).powf(4.0 / 9.0),
        Corr::Plate => {
            (0.825 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2)
        }
    }
}

/// The species a domain carries: the transported ones of its 'species' list (names of the Gas Setup's mechanism), the
/// ambient composition ('y_amb', else the oxidizer of the Gas Setup) and the lumped rest (the ambient species that are not
/// transported; N2 when there are none).
pub(super) fn species_set(project: &Project, case: usize, dp: &P, names: &[String]) -> Result<SpeciesSet, String> {
    let su = crate::gas::link::setup(project, case)?;
    let mech = crate::gas::thermo::load(&su.file, &su.phase)?;
    let amb = dp.text("y_amb");
    let amb = if amb.trim().is_empty() { su.oxidizer.clone() } else { amb };
    let y_amb = mech.y_of_x(&amb).map_err(|e| format!("ambient composition: {e}"))?;
    let mut idx: Vec<usize> = vec![];
    for n in names {
        let k = mech
            .index(n)
            .ok_or_else(|| format!("species '{n}' is not in the mechanism {} of the Gas Setup", mech.file))?;
        if !idx.contains(&k) {
            idx.push(k);
        }
    }
    let names = idx.iter().map(|k| mech.species[*k].name.clone()).collect();
    let (mut ys, mut inv, mut rn) = (0.0, 0.0, vec![]);
    for (k, y) in y_amb.iter().enumerate() {
        if *y > 1e-12 && !idx.contains(&k) {
            ys += y;
            inv += y / mech.species[k].w;
            rn.push(mech.species[k].name.clone());
        }
    }
    let (rest, w_rest) = if ys > 1e-12 && inv > 0.0 { (rn.join(", "), ys / inv) } else { ("N2".to_string(), 28.0134) };
    Ok(SpeciesSet { mech, names, idx, rest, w_rest, y_amb })
}

/// The largest difference to the fluid temperature T0 [K] the thermal lattice of a domain will see, as far as it is known
/// before the run: the wall temperatures of heated bodies (their function over the run, or the temperature of the thermal
/// node wired to them at the start), the temperatures of inlets with their own flow, the adiabatic temperature rise of
/// the reactions of the ambient mixture. Also what sets it, and whether temperatures not known before the run take part
/// (thermal nodes, gas networks). Heat interfaces of bodies are attached to the thermal network here (`pre_ext`).
pub(super) fn temperature_range(
    project: &Project,
    case: usize,
    dp: &P,
    members: &[&crate::model::Component],
    thermal: &mut Option<crate::thermal_net::Runtime>,
    pre_ext: &mut HashMap<u32, Option<usize>>,
    t0: f64,
    cp: f64,
    t_end: f64,
) -> Result<(f64, String, bool), String> {
    let (mut dt_max, mut from, mut unknown) = (0.0f64, "the temperatures known before the run".to_string(), false);
    let mut bump = |v: f64, what: &dyn Fn() -> String| {
        if v.is_finite() && v > dt_max {
            dt_max = v;
            from = what();
        }
    };
    let ns = 400;
    let at = |i: usize| t_end * i as f64 / ns as f64;
    for m in members {
        let mp = P { comp: m, project, case };
        if m.kind == "cfd_body" && mp.choice("source") != BODY_SOURCES[2] && mp.choice("heat") != HEAT_MODES[0] {
            let node = match thermal.as_mut() {
                Some(th) => {
                    let e = th.ext_attach(m.id, "heat").map_err(|e| format!("{}: {e}", m.name))?;
                    pre_ext.insert(m.id, e);
                    e.map(|i| th.ext_temp(i))
                }
                None => None,
            };
            match node {
                Some(tn) => {
                    unknown = true;
                    bump((tn - t0).abs(), &|| format!("the thermal node of {}", m.name));
                }
                None => {
                    let f = mp.func("T_wall");
                    for i in 0..=ns {
                        bump((f.eval(at(i)) - t0).abs(), &|| format!("the wall temperature of {}", m.name));
                    }
                }
            }
        } else if m.kind == INLET && mp.choice("mode") != INLET_MODES[1] {
            if crate::cfd::defs::inlet_gas_wired(project, m.id) {
                unknown = true;
            } else {
                let f = mp.func("T");
                for i in 0..=ns {
                    bump((f.eval(at(i)) - t0).abs(), &|| format!("the gas of {}", m.name));
                }
            }
        }
    }
    // the ambient mixture (and any fuel-bearing unwired inlet mixed with ambient) burnt completely
    // (a provisional table: its heat release does not depend on the scale)
    if REACTIONS[1..].contains(&dp.choice("reaction").as_str()) {
        let dta = (|| -> Result<(f64, Vec<(String, f64)>), String> {
            let mut names: Vec<String> = dp
                .text("species")
                .split([',', ';', ' '])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let s0 = species_set(project, case, dp, &names)?;
            let fuels = react::fuels(&s0.mech, &dp.text("r_fuels"), &s0.idx)?;
            let added: Vec<String> =
                react::species_needed(&s0.mech, &fuels)?.into_iter().filter(|n| !s0.names.contains(n)).collect();
            names.extend(added);
            let s = species_set(project, case, dp, &names)?;
            let su = crate::gas::link::setup(project, case)?;
            let tab = react::Table::build(
                &s.mech,
                &s.idx,
                &fuels,
                &s.y_amb,
                s.w_rest,
                react::Rate { mult: 1.0, ea: None },
                t0,
                cp,
                1.0,
                true,
                su.p_amb,
                1.0,
                1.0,
            )?;
            let y_amb = s.pick(&s.y_amb);
            let dt_amb = tab.dt_ad(&y_amb);
            let mut dt_inlets = vec![];
            for m in members {
                if m.kind != INLET
                    || (P { comp: m, project, case }).choice("mode") == INLET_MODES[1]
                    || crate::cfd::defs::inlet_gas_wired(project, m.id)
                {
                    continue;
                }
                let mp = P { comp: m, project, case };
                let x = mp.text("x_in");
                if x.trim().is_empty() {
                    continue;
                }
                let Ok(y_own) = s.mech.y_of_x(&x) else { continue };
                let y_in = s.pick(&y_own);
                let f_t = mp.func("T");
                let mut t_hi = t0;
                for i in 0..=ns {
                    t_hi = t_hi.max(f_t.eval(at(i)));
                }
                // Check pure inlet (f = 1) and the stoichiometric mixture fraction with ambient for each reaction step
                let mut fracs = vec![1.0];
                for st in &tab.steps {
                    let denom = (y_in[st.i_f] - y_amb[st.i_f]) - (y_in[st.i_o] - y_amb[st.i_o]) / st.s_o;
                    if denom.abs() > 1e-12 {
                        let f_st = (y_amb[st.i_o] / st.s_o - y_amb[st.i_f]) / denom;
                        if f_st > 0.0 && f_st < 1.0 {
                            fracs.push(f_st);
                        }
                    }
                }
                let mut best = 0.0f64;
                for f in fracs {
                    let y_mix: Vec<f64> = y_amb.iter().zip(&y_in).map(|(a, b)| a + f * (b - a)).collect();
                    best = best.max((f * (t_hi - t0) + tab.dt_ad(&y_mix)).abs());
                }
                if best > 0.0 {
                    dt_inlets.push((m.name.clone(), best));
                }
            }
            Ok((dt_amb, dt_inlets))
        })();
        // errors are reported where the reactions are set up
        if let Ok((v, dt_inlets)) = dta {
            bump(v, &|| "the burning ambient mixture".to_string());
            for (iname, dv) in dt_inlets {
                bump(dv, &|| format!("the burning gas of {iname}"));
            }
        }
    }
    Ok((dt_max, from, unknown))
}

#[cfg(test)]
mod approach_tests {
    use super::*;

    #[test]
    fn shape_sphere_is_the_bounding_sphere_about_the_box_centre() {
        // a circle of radius 0.005 m at (-0.07, -0.08), far from the object origin
        let pts: Vec<V3> = (0..100)
            .map(|i| {
                let a = 2.0 * PI * i as f64 / 100.0;
                [-0.07 + 0.005 * a.cos(), -0.08 + 0.005 * a.sin(), 0.0]
            })
            .collect();
        let (c, r) = shape_sphere(pts.iter().copied());
        assert!((c[0] + 0.07).abs() < 1e-6 && (c[1] + 0.08).abs() < 1e-6, "{c:?}");
        assert!((r - 0.005).abs() < 1e-6, "{r}");
        assert_eq!(shape_sphere(std::iter::empty()), ([0.0; 3], 0.0));
    }

    #[test]
    fn approach_samples_surround_a_shape_that_is_offset_from_the_origin() {
        let (dx, l_char) = (0.0005, 0.01);
        // the shape sits 0.07 m from the origin in x and the object is turned by 90 degrees about z
        let q = qaxis([0.0, 0.0, 1.0], 0.5 * PI);
        let ctr = shape_centre_world([0.0; 3], q, [0.07, 0.0, 0.0], false);
        assert!(ctr[0].abs() < 1e-12 && (ctr[1] - 0.07).abs() < 1e-12, "{ctr:?}");
        let flow = [1.0, 0.0, 0.0];
        let s = approach_samples(false, ctr, 0.005, l_char, flow, dx);
        let ring = ring_dirs(false).len();
        // ring: 2 dx off the shape; upstream point: one characteristic length off it; downstream: 2 dx off it
        for p in &s[..ring] {
            assert!((norm(sub(*p, ctr)) - (0.005 + 2.0 * dx)).abs() < 1e-12);
        }
        let up = s[ring];
        assert!((norm(sub(up, ctr)) - (0.005 + l_char)).abs() < 1e-12);
        assert!(up[0] < ctr[0], "upstream is against the flow");
        let down = s[s.len() - 1];
        assert!((norm(sub(down, ctr)) - (0.005 + 2.0 * dx)).abs() < 1e-12);
        // the lateral points sit 0.75 radius off the upstream point, across the flow
        for p in &s[ring + 1..s.len() - 1] {
            assert!((norm(sub(*p, up)) - 0.75 * 0.005).abs() < 1e-12);
        }
        assert_eq!(s.len(), ring + 1 + 2 + 1);
    }
}

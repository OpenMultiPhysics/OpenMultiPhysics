//! Model-map extraction for topology optimization analysis components.
//!
//! Resolves connected physics parts/domains (`fe_solid`, `fe_shell`, `cfd_domain`,
//! `mag_domain_2d`, `rf_waveguide_2d`, `ac_domain`) and their wired boundary conditions,
//! loads, springs, thermal sources/sinks, shafts, windings, magnets, inlets, and acoustic
//! sources/microphones directly from [`Project::components`], [`Project::connections`],
//! [`Project::geoms`], and [`Project::assemblies`].

use std::collections::{HashSet, VecDeque};
use std::f64::consts::PI;

use crate::assemble::P;
use crate::geom::implicit::{DomainRole, Implicit3D, ImplicitRegion3D, MultiRegionImplicit3D};
use crate::geom::{BoolOpOrMod, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, ParamEnv, eval_v2, eval_v3};
use crate::library::{self, Domain};
use crate::model::{Component, Project, Value};
use crate::pde::rf_topopt_comps::{RF_WAVEGUIDE_2D, TOPOPT_SIMP_2D};
use crate::pde::topopt::{PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater};

use super::cad_geom::{CadDomainSdf3D, cad_assembly_to_domain_2d, cad_assembly_to_multiregion_sdf_3d};
use super::comps::is_topopt_comp;
use super::eval_assembly::{CustomSolid3DBcSpec, CustomSolid3DLoadZone, CustomSolid3DZone};
use super::{TopOptAnnotation2D, TopOptAnnotation3D};

/// Whether `kind` is any of the 6 topology optimization analysis components.
pub fn is_any_topopt_comp(kind: &str) -> bool {
    kind == TOPOPT_SIMP_2D || is_topopt_comp(kind)
}

/// Whether `project` contains any topology optimization analysis component.
pub fn has_any_topopt_comp(p: &Project) -> bool {
    p.components.iter().any(|c| is_any_topopt_comp(&c.kind))
}

/// Whether `comp_id` is connected (directly or through a shared interface net) to any
/// topology optimization analysis component in `project`.
pub fn is_wired_to_topopt(p: &Project, comp_id: u32) -> bool {
    if !has_any_topopt_comp(p) {
        return false;
    }
    let mut visited: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    visited.insert(comp_id);
    queue.push_back(comp_id);
    while let Some(cur) = queue.pop_front() {
        if cur != comp_id
            && p.comp(cur)
                .is_some_and(|c| is_any_topopt_comp(&c.kind))
        {
            return true;
        }
        for con in &p.connections {
            let next = if con.a.comp == cur {
                Some(con.b.comp)
            } else if con.b.comp == cur {
                Some(con.a.comp)
            } else {
                None
            };
            if let Some(nid) = next
                && visited.insert(nid)
            {
                queue.push_back(nid);
            }
        }
    }
    false
}

/// Returns all `(component, interface_name)` endpoints reachable in the same interface net
/// as `(comp_id, iface)` (excluding `(comp_id, iface)` itself).
pub fn connected_components_on_iface<'a>(
    project: &'a Project,
    comp_id: u32,
    iface: &str,
) -> Vec<(&'a Component, String)> {
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut queue: VecDeque<(u32, String)> = VecDeque::new();
    let start = (comp_id, iface.to_string());
    visited.insert(start.clone());
    queue.push_back(start);

    let mut out = Vec::new();
    while let Some((cur_c, cur_i)) = queue.pop_front() {
        for con in &project.connections {
            let next = if con.a.comp == cur_c && con.a.interface == cur_i {
                Some((con.b.comp, con.b.interface.clone()))
            } else if con.b.comp == cur_c && con.b.interface == cur_i {
                Some((con.a.comp, con.a.interface.clone()))
            } else {
                None
            };
            if let Some(nk) = next
                && visited.insert(nk.clone())
            {
                if nk.0 != comp_id
                    && let Some(comp) = project.comp(nk.0)
                {
                    out.push((comp, nk.1.clone()));
                }
                queue.push_back(nk);
            }
        }
    }
    out
}

/// Finds the first component of one of `allowed_kinds` wired to `(topopt_id, iface)`.
pub fn find_connected_part<'a>(
    project: &'a Project,
    topopt_id: u32,
    iface: &str,
    allowed_kinds: &[&str],
) -> Option<&'a Component> {
    connected_components_on_iface(project, topopt_id, iface)
        .into_iter()
        .find(|(c, _)| allowed_kinds.contains(&c.kind.as_str()))
        .map(|(c, _)| c)
}

/// A boundary condition, load, spring, probe, or companion physics item wired to a part/domain.
#[derive(Clone, Debug)]
pub struct WiredBc<'a> {
    pub comp: &'a Component,
    pub part_iface: String,
    pub bc_iface: String,
    pub geom_iface: Option<GeomInterfaceDef>,
}

/// Finds all non-topopt components wired to any interface of `part_id`.
pub fn find_wired_bcs<'a>(project: &'a Project, part_id: u32) -> Vec<WiredBc<'a>> {
    let Some(part) = project.comp(part_id) else {
        return Vec::new();
    };
    let asset = part
        .geom
        .as_ref()
        .and_then(|g| project.geometry(g.asset_id));

    let part_ifaces: Vec<String> = library::interfaces_of(part)
        .into_iter()
        .map(|i| i.name)
        .collect();
    let mut seen: HashSet<(u32, String, String)> = HashSet::new();
    let mut out = Vec::new();

    for p_if in part_ifaces {
        let g_if = asset.and_then(|a| a.interfaces.iter().find(|gi| gi.name == p_if).cloned());
        for (other, o_if) in connected_components_on_iface(project, part_id, &p_if) {
            if other.id == part_id || is_any_topopt_comp(&other.kind) {
                continue;
            }
            if seen.insert((other.id, p_if.clone(), o_if.clone())) {
                out.push(WiredBc {
                    comp: other,
                    part_iface: p_if.clone(),
                    bc_iface: o_if,
                    geom_iface: g_if.clone(),
                });
            }
        }
    }
    out
}

// -------------------------------------------------------------------------------------------------
// Parameter evaluation helpers
// -------------------------------------------------------------------------------------------------

pub fn eval_num(project: &Project, case: usize, comp: &Component, key: &str) -> Option<f64> {
    let p = P { comp, project, case };
    if comp.params.contains_key(key) {
        if let Ok(v) = p.num(key)
            && v.is_finite()
        {
            return Some(v);
        }
    }
    match library::def(&comp.kind)
        .and_then(|d| d.param(key))
        .map(|pd| &pd.default)
    {
        Some(Value::Num(v)) if v.is_finite() => Some(*v),
        Some(Value::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

pub fn eval_bool(project: &Project, case: usize, comp: &Component, key: &str, default: bool) -> bool {
    let _ = (project, case);
    match comp.params.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => match library::def(&comp.kind)
            .and_then(|d| d.param(key))
            .map(|pd| &pd.default)
        {
            Some(Value::Bool(b)) => *b,
            _ => default,
        },
    }
}

pub fn eval_choice(project: &Project, case: usize, comp: &Component, key: &str) -> String {
    let p = P { comp, project, case };
    if comp.params.contains_key(key) {
        let c = p.choice(key);
        if !c.is_empty() {
            return c;
        }
    }
    library::def(&comp.kind)
        .and_then(|d| d.param(key))
        .map(|pd| pd.default.display())
        .unwrap_or_default()
}

pub fn eval_vec3(project: &Project, case: usize, comp: &Component, key: &str) -> [f64; 3] {
    let p = P { comp, project, case };
    if comp.params.contains_key(key)
        && let Ok(v) = p.vec3(key)
    {
        return v;
    }
    match library::def(&comp.kind)
        .and_then(|d| d.param(key))
        .map(|pd| &pd.default)
    {
        Some(Value::Vec3(v)) => *v,
        _ => [0.0; 3],
    }
}

pub fn eval_func_const(project: &Project, case: usize, comp: &Component, key: &str) -> Option<f64> {
    if comp.params.contains_key(key) {
        let p = P { comp, project, case };
        let v = p.func(key).eval(0.0);
        if v.is_finite() {
            return Some(v);
        }
    }
    match library::def(&comp.kind)
        .and_then(|d| d.param(key))
        .map(|pd| &pd.default)
    {
        Some(Value::Func(fs)) => {
            let v = fs.eval(0.0);
            v.is_finite().then_some(v)
        }
        Some(Value::Num(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn build_param_env(project: &Project, case: usize) -> ParamEnv {
    let mut env = ParamEnv::new();
    for cp in &project.cases.params {
        if let Some(&v) = cp.values.get(case).or_else(|| cp.values.first()) {
            env.insert(cp.name.clone(), (v, cp.unit.clone()));
        }
    }
    env
}

// -------------------------------------------------------------------------------------------------
// 2D Geometry CSG Rasterization & Selector Node Mapping
// -------------------------------------------------------------------------------------------------

/// Evaluates whether 2D point `(x, y)` lies inside a single [`GeomOp`] shape (XY projection).
fn point_in_geom_op_2d(op: &GeomOp, x: f64, y: f64, env: &ParamEnv) -> Option<bool> {
    match op {
        GeomOp::Box { center, size, .. } => {
            let c = eval_v3(center, env, "m").ok()?;
            let s = eval_v3(size, env, "m").ok()?;
            let hx = 0.5 * s[0].abs();
            let hy = 0.5 * s[1].abs();
            Some((x - c[0]).abs() <= hx + 1e-12 && (y - c[1]).abs() <= hy + 1e-12)
        }
        GeomOp::Rect { center, size, angle_deg } => {
            let c = eval_v2(center, env, "m").ok()?;
            let s = eval_v2(size, env, "m").ok()?;
            let ang = angle_deg.eval_unit(env, "deg").unwrap_or(0.0).to_radians();
            let (sa, ca) = ang.sin_cos();
            let dx = x - c[0];
            let dy = y - c[1];
            let lx = dx * ca + dy * sa;
            let ly = -dx * sa + dy * ca;
            Some(lx.abs() <= 0.5 * s[0].abs() + 1e-12 && ly.abs() <= 0.5 * s[1].abs() + 1e-12)
        }
        GeomOp::Cylinder { a, b, radius } => {
            let pa = eval_v3(a, env, "m").ok()?;
            let pb = eval_v3(b, env, "m").ok()?;
            let r = radius.eval_unit(env, "m").ok()?.abs();
            let cx = 0.5 * (pa[0] + pb[0]);
            let cy = 0.5 * (pa[1] + pb[1]);
            // Z-aligned cylinder projects to circle; X/Y-aligned cylinder projects to capsule/rect.
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let len_xy = dx.hypot(dy);
            if len_xy <= 1e-9 {
                Some((x - cx).hypot(y - cy) <= r + 1e-12)
            } else {
                let t = (((x - pa[0]) * dx + (y - pa[1]) * dy) / (len_xy * len_xy)).clamp(0.0, 1.0);
                let px = pa[0] + t * dx;
                let py = pa[1] + t * dy;
                Some((x - px).hypot(y - py) <= r + 1e-12)
            }
        }
        GeomOp::Circle { center, radius } => {
            let c = eval_v2(center, env, "m").ok()?;
            let r = radius.eval_unit(env, "m").ok()?.abs();
            Some((x - c[0]).hypot(y - c[1]) <= r + 1e-12)
        }
        GeomOp::Sphere { center, radius } => {
            let c = eval_v3(center, env, "m").ok()?;
            let r = radius.eval_unit(env, "m").ok()?.abs();
            Some((x - c[0]).hypot(y - c[1]) <= r + 1e-12)
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            let c = eval_v2(center, env, "m").ok()?;
            let s = eval_v2(semi, env, "m").ok()?;
            if s[0].abs() <= 1e-12 || s[1].abs() <= 1e-12 {
                return Some(false);
            }
            let ang = angle_deg.eval_unit(env, "deg").unwrap_or(0.0).to_radians();
            let (sa, ca) = ang.sin_cos();
            let dx = x - c[0];
            let dy = y - c[1];
            let lx = (dx * ca + dy * sa) / s[0];
            let ly = (-dx * sa + dy * ca) / s[1];
            Some(lx * lx + ly * ly <= 1.0 + 1e-12)
        }
        GeomOp::Polygon { pts } => {
            let mut poly = Vec::with_capacity(pts.len());
            for pt in pts {
                if let Ok(p) = eval_v2(pt, env, "m") {
                    poly.push(p);
                }
            }
            if poly.len() < 3 {
                return Some(false);
            }
            let mut inside = false;
            let mut j = poly.len() - 1;
            for i in 0..poly.len() {
                let (xi, yi) = (poly[i][0], poly[i][1]);
                let (xj, yj) = (poly[j][0], poly[j][1]);
                let intersects = ((yi > y) != (yj > y))
                    && (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-30) + xi);
                if intersects {
                    inside = !inside;
                }
                j = i;
            }
            Some(inside)
        }
        _ => None,
    }
}

/// Computes the 3D axis-aligned bounding box of a [`GeometryAsset`]'s enabled additive features.
pub fn geom_asset_bounds_3d(asset: &GeometryAsset, env: &ParamEnv) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut expand = |pmin: [f64; 3], pmax: [f64; 3]| {
        for k in 0..3 {
            lo[k] = lo[k].min(pmin[k]);
            hi[k] = hi[k].max(pmax[k]);
        }
    };
    for f in &asset.features {
        if !f.enabled || matches!(f.op, BoolOpOrMod::Subtract | BoolOpOrMod::Modify) {
            continue;
        }
        match &f.shape {
            GeomOp::Box { center, size, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v3(center, env, "m"), eval_v3(size, env, "m")) {
                    expand(
                        [c[0] - 0.5 * s[0].abs(), c[1] - 0.5 * s[1].abs(), c[2] - 0.5 * s[2].abs()],
                        [c[0] + 0.5 * s[0].abs(), c[1] + 0.5 * s[1].abs(), c[2] + 0.5 * s[2].abs()],
                    );
                }
            }
            GeomOp::Rect { center, size, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v2(center, env, "m"), eval_v2(size, env, "m")) {
                    expand(
                        [c[0] - 0.5 * s[0].abs(), c[1] - 0.5 * s[1].abs(), 0.0],
                        [c[0] + 0.5 * s[0].abs(), c[1] + 0.5 * s[1].abs(), 0.01],
                    );
                }
            }
            GeomOp::Cylinder { a, b, radius } => {
                if let (Ok(pa), Ok(pb), Ok(r)) = (
                    eval_v3(a, env, "m"),
                    eval_v3(b, env, "m"),
                    radius.eval_unit(env, "m"),
                ) {
                    let r = r.abs();
                    expand(
                        [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                        [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                    );
                }
            }
            GeomOp::Sphere { center, radius } => {
                if let (Ok(c), Ok(r)) = (eval_v3(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    expand([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                }
            }
            GeomOp::Circle { center, radius } => {
                if let (Ok(c), Ok(r)) = (eval_v2(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    expand([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.01]);
                }
            }
            GeomOp::Polygon { pts } => {
                for pt in pts {
                    if let Ok(p) = eval_v2(pt, env, "m") {
                        expand([p[0], p[1], 0.0], [p[0], p[1], 0.01]);
                    }
                }
            }
            _ => {}
        }
    }
    if lo[0].is_finite() && hi[0] > lo[0] && hi[1] > lo[1] {
        Some((lo, hi))
    } else {
        None
    }
}

/// Rasterizes a [`GeometryAsset`] onto a column-major `nx x ny` 2D cell grid (`ix * ny + iy`).
/// Returns `(lo, hi, passive)` where `0 = active design cell`, `2 = passive void cutout`.
pub fn rasterize_geom_asset_2d(
    asset: &GeometryAsset,
    env: &ParamEnv,
    nx: usize,
    ny: usize,
) -> Option<([f64; 3], [f64; 3], Vec<u8>)> {
    let (lo, hi) = geom_asset_bounds_3d(asset, env)?;
    let lx = (hi[0] - lo[0]).max(1e-9);
    let ly = (hi[1] - lo[1]).max(1e-9);
    let hx = lx / nx as f64;
    let hy = ly / ny as f64;

    let mut passive = vec![0u8; nx * ny];
    let has_csg = asset.features.iter().filter(|f| f.enabled).count() > 1
        || asset.features.iter().any(|f| {
            f.enabled
                && (matches!(f.op, BoolOpOrMod::Subtract | BoolOpOrMod::Intersect)
                    || !matches!(
                        &f.shape,
                        GeomOp::Box { .. }
                            | GeomOp::Rect { .. }
                    )
                    || match &f.shape {
                        GeomOp::Rect { angle_deg, .. } => {
                            angle_deg.eval_unit(env, "deg").unwrap_or(0.0).abs() > 1e-6
                        }
                        _ => false,
                    })
        });

    if has_csg {
        for ix in 0..nx {
            let x = lo[0] + (ix as f64 + 0.5) * hx;
            for iy in 0..ny {
                let y = lo[1] + (iy as f64 + 0.5) * hy;
                let mut inside = false;
                for f in &asset.features {
                    if !f.enabled {
                        continue;
                    }
                    let Some(hit) = point_in_geom_op_2d(&f.shape, x, y, env) else {
                        continue;
                    };
                    match f.op {
                        BoolOpOrMod::Union | BoolOpOrMod::Partition => inside |= hit,
                        BoolOpOrMod::Subtract => {
                            if hit {
                                inside = false;
                            }
                        }
                        BoolOpOrMod::Intersect => inside &= hit,
                        BoolOpOrMod::Modify => {}
                    }
                }
                if !inside {
                    passive[ix * ny + iy] = 2;
                }
            }
        }
    }
    Some((lo, hi, passive))
}

/// Evaluates whether a grid node `(ix, iy)` touches at least one non-void cell.
fn node_is_active(ix: usize, iy: usize, nx: usize, ny: usize, passive: &[u8]) -> bool {
    if passive.len() != nx * ny {
        return true;
    }
    let x0 = ix.saturating_sub(1);
    let x1 = ix.min(nx.saturating_sub(1));
    let y0 = iy.saturating_sub(1);
    let y1 = iy.min(ny.saturating_sub(1));
    for ex in x0..=x1 {
        for ey in y0..=y1 {
            if passive[ex * ny + ey] != 2 {
                return true;
            }
        }
    }
    false
}

/// Selects 2D grid nodes `(ix, iy)` matching a [`GeomInterfaceDef`]'s selectors.
pub fn select_grid_nodes_for_iface(
    geom_iface: &GeomInterfaceDef,
    lo: [f64; 3],
    hi: [f64; 3],
    nx: usize,
    ny: usize,
    passive: &[u8],
) -> Vec<(usize, usize)> {
    let lx = (hi[0] - lo[0]).max(1e-9);
    let ly = (hi[1] - lo[1]).max(1e-9);
    let hx = lx / nx as f64;
    let hy = ly / ny as f64;
    let h_tol = 0.55 * hx.max(hy);

    let mut nodes: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();

    for sel in &geom_iface.selectors {
        match sel {
            GeomSelector::Plane { point, normal, tol } => {
                let nlen = normal[0].hypot(normal[1]);
                if nlen <= 1e-12 {
                    continue;
                }
                let nx_u = normal[0] / nlen;
                let ny_u = normal[1] / nlen;
                let eff_tol = tol.abs().max(h_tol);
                for ix in 0..=nx {
                    let x = lo[0] + ix as f64 * hx;
                    for iy in 0..=ny {
                        if !node_is_active(ix, iy, nx, ny, passive) {
                            continue;
                        }
                        let y = lo[1] + iy as f64 * hy;
                        let dist = ((x - point[0]) * nx_u + (y - point[1]) * ny_u).abs();
                        if dist <= eff_tol && seen.insert((ix, iy)) {
                            nodes.push((ix, iy));
                        }
                    }
                }
            }
            GeomSelector::Box { min, max } => {
                let bmin_x = min[0].min(max[0]) - 0.55 * hx;
                let bmax_x = min[0].max(max[0]) + 0.55 * hx;
                let bmin_y = min[1].min(max[1]) - 0.55 * hy;
                let bmax_y = min[1].max(max[1]) + 0.55 * hy;
                for ix in 0..=nx {
                    let x = lo[0] + ix as f64 * hx;
                    if x < bmin_x || x > bmax_x {
                        continue;
                    }
                    for iy in 0..=ny {
                        if !node_is_active(ix, iy, nx, ny, passive) {
                            continue;
                        }
                        let y = lo[1] + iy as f64 * hy;
                        if y >= bmin_y && y <= bmax_y && seen.insert((ix, iy)) {
                            nodes.push((ix, iy));
                        }
                    }
                }
                if nodes.is_empty() {
                    // Fallback: nearest active node to box center
                    let cx = 0.5 * (min[0] + max[0]);
                    let cy = 0.5 * (min[1] + max[1]);
                    if let Some(best) = nearest_active_node(cx, cy, lo, hx, hy, nx, ny, passive)
                        && seen.insert(best)
                    {
                        nodes.push(best);
                    }
                }
            }
            GeomSelector::Sphere { center, radius } => {
                let r = radius.abs().max(h_tol);
                for ix in 0..=nx {
                    let x = lo[0] + ix as f64 * hx;
                    for iy in 0..=ny {
                        if !node_is_active(ix, iy, nx, ny, passive) {
                            continue;
                        }
                        let y = lo[1] + iy as f64 * hy;
                        if (x - center[0]).hypot(y - center[1]) <= r && seen.insert((ix, iy)) {
                            nodes.push((ix, iy));
                        }
                    }
                }
            }
            GeomSelector::Nearest { point } => {
                if let Some(best) =
                    nearest_active_node(point[0], point[1], lo, hx, hy, nx, ny, passive)
                    && seen.insert(best)
                {
                    nodes.push(best);
                }
            }
            GeomSelector::Paint { pts, radius } => {
                let r = radius.abs().max(h_tol);
                for pt in pts {
                    for ix in 0..=nx {
                        let x = lo[0] + ix as f64 * hx;
                        for iy in 0..=ny {
                            if !node_is_active(ix, iy, nx, ny, passive) {
                                continue;
                            }
                            let y = lo[1] + iy as f64 * hy;
                            if (x - pt[0]).hypot(y - pt[1]) <= r && seen.insert((ix, iy)) {
                                nodes.push((ix, iy));
                            }
                        }
                    }
                }
            }
            GeomSelector::All => {
                for ix in 0..=nx {
                    for iy in 0..=ny {
                        if node_is_active(ix, iy, nx, ny, passive) && seen.insert((ix, iy)) {
                            nodes.push((ix, iy));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    nodes
}

fn nearest_active_node(
    cx: f64,
    cy: f64,
    lo: [f64; 3],
    hx: f64,
    hy: f64,
    nx: usize,
    ny: usize,
    passive: &[u8],
) -> Option<(usize, usize)> {
    let mut best = None;
    let mut best_d2 = f64::INFINITY;
    for ix in 0..=nx {
        let x = lo[0] + ix as f64 * hx;
        for iy in 0..=ny {
            if !node_is_active(ix, iy, nx, ny, passive) {
                continue;
            }
            let y = lo[1] + iy as f64 * hy;
            let d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some((ix, iy));
            }
        }
    }
    best
}

// -------------------------------------------------------------------------------------------------
// 1. 2D Structural / Thermal Map Extraction (`topopt_simp_2d`, `topopt_solid_adv`)
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MapSupport2D {
    pub name: String,
    pub part_iface: String,
    pub cx: bool,
    pub cy: bool,
    pub cz: bool,
    pub nodes: Vec<(usize, usize)>,
    pub bbox_xy: [f64; 4],
}

#[derive(Clone, Debug)]
pub struct MapForce2D {
    pub name: String,
    pub part_iface: String,
    pub fx: f64,
    pub fy: f64,
    pub fz: f64,
    pub nodes: Vec<(usize, usize)>,
    pub center_xy: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct MapSpring2D {
    pub name: String,
    pub part_iface: String,
    pub k: f64,
    pub nodes: Vec<(usize, usize)>,
    pub center_xy: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct MapThermalBc2D {
    pub name: String,
    pub kind: String,
    pub part_iface: String,
    pub value: f64,
    pub nodes: Vec<(usize, usize)>,
    pub bbox_xy: [f64; 4],
}

#[derive(Clone, Debug)]
pub struct ExtractedSolid2D {
    pub part_name: String,
    pub nx: usize,
    pub ny: usize,
    pub lx: f64,
    pub ly: f64,
    pub thickness: f64,
    pub bounds_lo: [f64; 3],
    pub bounds_hi: [f64; 3],
    /// Column-major (`ix * ny + iy`) passive flags: `0 = active`, `1 = keep-in solid`, `2 = void`.
    pub passive_col_major: Vec<u8>,
    pub e0: f64,
    pub nu: f64,
    pub rho: f64,
    pub k_solid: f64,
    pub supports: Vec<MapSupport2D>,
    pub forces: Vec<MapForce2D>,
    pub springs: Vec<MapSpring2D>,
    pub thermal_bcs: Vec<MapThermalBc2D>,
    pub has_left_x_symmetry: bool,
    pub has_bottom_y_symmetry: bool,
    pub cad_assembly_name: Option<String>,
    pub annotations: Vec<TopOptAnnotation2D>,
}

/// Extracts complete 2D solid/thermal problem data from a connected `fe_solid` / `fe_shell`
/// component and all BCs, loads, springs, and thermal items wired to it on the model map.
pub fn extract_solid_2d_from_map(
    project: &Project,
    case: usize,
    part_comp: &Component,
    nx: usize,
    ny: usize,
) -> ExtractedSolid2D {
    let env = build_param_env(project, case);
    let e0 = eval_num(project, case, part_comp, "E").unwrap_or(210.0e9);
    let nu = eval_num(project, case, part_comp, "nu").unwrap_or(0.30);
    let rho = eval_num(project, case, part_comp, "rho").unwrap_or(7850.0);
    let k_solid = eval_num(project, case, part_comp, "k").unwrap_or(200.0);
    let shell_t = eval_num(project, case, part_comp, "t");

    let cad_assembly_name = part_comp
        .cad_link
        .as_ref()
        .map(|l| l.assembly_id.clone())
        .filter(|s| !s.is_empty());

    let asset = part_comp
        .geom
        .as_ref()
        .and_then(|g| project.geometry(g.asset_id));

    let (bounds_lo, bounds_hi, mut passive_col_major) =
        if let Some(a) = asset
            && let Some(r) = rasterize_geom_asset_2d(a, &env, nx, ny)
        {
            r
        } else if let Some(asm_name) = &cad_assembly_name
            && let Ok(mask) = cad_assembly_to_domain_2d(project, asm_name, nx, ny)
        {
            let passive_u8: Vec<u8> = mask
                .passive
                .iter()
                .map(|p| match p {
                    Some(true) => 1,
                    Some(false) => 2,
                    None => 0,
                })
                .collect();
            (
                [mask.bbox.0[0], mask.bbox.0[1], 0.0],
                [mask.bbox.1[0], mask.bbox.1[1], 0.01],
                passive_u8,
            )
        } else {
            ([0.0, 0.0, 0.0], [0.30, 0.10, 0.01], vec![0u8; nx * ny])
        };

    let lx = (bounds_hi[0] - bounds_lo[0]).max(1e-6);
    let ly = (bounds_hi[1] - bounds_lo[1]).max(1e-6);
    let thickness = shell_t
        .unwrap_or_else(|| (bounds_hi[2] - bounds_lo[2]).max(1e-4))
        .max(1e-4);
    let hx = lx / nx as f64;
    let hy = ly / ny as f64;

    let wired = find_wired_bcs(project, part_comp.id);
    let mut supports = Vec::new();
    let mut forces = Vec::new();
    let mut springs = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut annotations = Vec::new();
    let mut has_left_x_symmetry = false;
    let mut has_bottom_y_symmetry = false;

    for w in wired {
        let nodes = if let Some(gi) = &w.geom_iface {
            select_grid_nodes_for_iface(gi, bounds_lo, bounds_hi, nx, ny, &passive_col_major)
        } else {
            Vec::new()
        };
        let (bbox_xy, center_xy) = nodes_bbox_and_center(&nodes, bounds_lo, hx, hy, lx, ly);

        match w.comp.kind.as_str() {
            "fixed_support" => {
                let cx = eval_bool(project, case, w.comp, "cx", true);
                let cy = eval_bool(project, case, w.comp, "cy", true);
                let cz = eval_bool(project, case, w.comp, "cz", true);
                if cx && !cy && !nodes.is_empty() && nodes.iter().all(|&(ix, _)| ix == 0) {
                    has_left_x_symmetry = true;
                    annotations.push(TopOptAnnotation2D::SymmetryAxis {
                        a: [0.0, 0.0],
                        b: [0.0, ly],
                        label: format!("Symmetry ({})", w.comp.name),
                    });
                } else if !cx && cy && !nodes.is_empty() && nodes.iter().all(|&(_, iy)| iy == 0) {
                    has_bottom_y_symmetry = true;
                    annotations.push(TopOptAnnotation2D::SymmetryAxis {
                        a: [0.0, 0.0],
                        b: [lx, 0.0],
                        label: format!("Symmetry ({})", w.comp.name),
                    });
                } else {
                    annotations.push(TopOptAnnotation2D::FixedEdge {
                        a: [bbox_xy[0], bbox_xy[1]],
                        b: [bbox_xy[2], bbox_xy[3]],
                        label: w.comp.name.clone(),
                    });
                }
                supports.push(MapSupport2D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    cx,
                    cy,
                    cz,
                    nodes,
                    bbox_xy,
                });
            }
            "force" => {
                let dir = eval_vec3(project, case, w.comp, "dir");
                let fx = dir[0];
                let fy = if dir[0].abs() <= 1e-15 && dir[1].abs() <= 1e-15 && dir[2].abs() > 0.0 {
                    dir[2]
                } else {
                    dir[1]
                };
                let fz = dir[2];
                let mag = fx.hypot(fy);
                let label = if mag >= 1e3 {
                    format!("F = {:.2} kN", mag * 1e-3)
                } else {
                    format!("F = {:.1} N", mag)
                };
                annotations.push(TopOptAnnotation2D::ForceArrow {
                    origin: [center_xy[0] - bounds_lo[0], center_xy[1] - bounds_lo[1]],
                    dir: if mag > 1e-12 {
                        [fx / mag, fy / mag]
                    } else {
                        [0.0, -1.0]
                    },
                    label,
                });
                // Mark a tiny keep-in solid pad right next to loaded nodes if interior cutout exists
                if passive_col_major.iter().any(|&v| v == 2) {
                    for &(ix, iy) in &nodes {
                        let ex = ix.min(nx.saturating_sub(1));
                        let ey = iy.min(ny.saturating_sub(1));
                        if passive_col_major[ex * ny + ey] == 0 {
                            passive_col_major[ex * ny + ey] = 1;
                        }
                    }
                }
                forces.push(MapForce2D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    fx,
                    fy,
                    fz,
                    nodes,
                    center_xy,
                });
            }
            "pressure" => {
                let p_val = eval_num(project, case, w.comp, "p").unwrap_or(1000.0);
                let flip = eval_bool(project, case, w.comp, "flip", false);
                let sign = if flip { 1.0 } else { -1.0 };
                let dx_e = bbox_xy[2] - bbox_xy[0];
                let dy_e = bbox_xy[3] - bbox_xy[1];
                let span = dx_e.hypot(dy_e).max(hx);
                // Extract surface normal from Plane selector, or perpendicular to edge bbox.
                let mut n_xy = [0.0, 1.0];
                let mut got_n = false;
                if let Some(gi) = &w.geom_iface {
                    for sel in &gi.selectors {
                        if let GeomSelector::Plane { normal, .. } = sel {
                            let nl = normal[0].hypot(normal[1]);
                            if nl > 1e-12 {
                                n_xy = [normal[0] / nl, normal[1] / nl];
                                got_n = true;
                                break;
                            }
                        }
                    }
                }
                if !got_n {
                    if dx_e.abs() >= dy_e.abs() {
                        n_xy = [0.0, 1.0];
                    } else {
                        n_xy = [1.0, 0.0];
                    }
                }
                let f_tot = sign * p_val * span * thickness;
                forces.push(MapForce2D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    fx: f_tot * n_xy[0],
                    fy: f_tot * n_xy[1],
                    fz: 0.0,
                    nodes,
                    center_xy,
                });
            }
            "tsda" => {
                let k = eval_num(project, case, w.comp, "k").unwrap_or(1.0).max(1e-9);
                springs.push(MapSpring2D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    k,
                    nodes,
                    center_xy,
                });
            }
            "temperature_bc" => {
                let t = eval_func_const(project, case, w.comp, "T").unwrap_or(293.15);
                annotations.push(TopOptAnnotation2D::PortZone {
                    min: [bbox_xy[0] - bounds_lo[0], bbox_xy[1] - bounds_lo[1]],
                    max: [bbox_xy[2] - bounds_lo[0], bbox_xy[3] - bounds_lo[1]],
                    label: format!("T = {:.0} K", t),
                    color: [60, 145, 240, 200],
                });
                thermal_bcs.push(MapThermalBc2D {
                    name: w.comp.name.clone(),
                    kind: w.comp.kind.clone(),
                    part_iface: w.part_iface,
                    value: t,
                    nodes,
                    bbox_xy,
                });
            }
            "heat_flux_bc" | "heat_source" => {
                let q = eval_func_const(project, case, w.comp, "q").unwrap_or(1e4);
                thermal_bcs.push(MapThermalBc2D {
                    name: w.comp.name.clone(),
                    kind: w.comp.kind.clone(),
                    part_iface: w.part_iface,
                    value: q,
                    nodes,
                    bbox_xy,
                });
            }
            _ => {}
        }
    }

    // Shift annotations into local [0, lx] x [0, ly] domain coordinates for FixedEdge
    for ann in &mut annotations {
        if let TopOptAnnotation2D::FixedEdge { a, b, .. } = ann {
            a[0] -= bounds_lo[0];
            a[1] -= bounds_lo[1];
            b[0] -= bounds_lo[0];
            b[1] -= bounds_lo[1];
        }
    }

    ExtractedSolid2D {
        part_name: part_comp.name.clone(),
        nx,
        ny,
        lx,
        ly,
        thickness,
        bounds_lo,
        bounds_hi,
        passive_col_major,
        e0,
        nu,
        rho,
        k_solid,
        supports,
        forces,
        springs,
        thermal_bcs,
        has_left_x_symmetry,
        has_bottom_y_symmetry,
        cad_assembly_name,
        annotations,
    }
}

fn nodes_bbox_and_center(
    nodes: &[(usize, usize)],
    lo: [f64; 3],
    hx: f64,
    hy: f64,
    lx: f64,
    ly: f64,
) -> ([f64; 4], [f64; 2]) {
    if nodes.is_empty() {
        return ([lo[0], lo[1], lo[0] + lx, lo[1] + ly], [lo[0] + 0.5 * lx, lo[1] + 0.5 * ly]);
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for &(ix, iy) in nodes {
        let x = lo[0] + ix as f64 * hx;
        let y = lo[1] + iy as f64 * hy;
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
        sx += x;
        sy += y;
    }
    let n = nodes.len() as f64;
    ([x0, y0, x1, y1], [sx / n, sy / n])
}

/// Builds a 2D Q4 [`TopOptProblem`] directly from an [`ExtractedSolid2D`] map graph.
#[allow(clippy::too_many_arguments)]
pub fn build_simp_problem_from_map(
    ext: &ExtractedSolid2D,
    vol_frac: f64,
    penal: f64,
    r_min: f64,
    heaviside_beta: f64,
    filter: TopOptFilter,
    updater: TopOptUpdater,
    max_iter: usize,
) -> Result<TopOptProblem, String> {
    let nx = ext.nx;
    let ny = ext.ny;
    let hx = ext.lx / nx as f64;
    let hy = ext.ly / ny as f64;
    let dof_idx = |ix: usize, iy: usize, axis: usize| -> usize { 2 * (ix * (ny + 1) + iy) + axis };

    let mut fixed_dofs: Vec<usize> = Vec::new();
    for sup in &ext.supports {
        for &(ix, iy) in &sup.nodes {
            if sup.cx {
                fixed_dofs.push(dof_idx(ix, iy, 0));
            }
            if sup.cy {
                fixed_dofs.push(dof_idx(ix, iy, 1));
            }
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();
    if fixed_dofs.is_empty() {
        return Err(format!(
            "connected part '{}' has no fixed_support boundary conditions wired to it",
            ext.part_name
        ));
    }

    let ndof = 2 * (nx + 1) * (ny + 1);
    let mut loads = vec![0.0_f64; ndof];
    let mut any_load = false;
    for frc in &ext.forces {
        if frc.nodes.is_empty() {
            continue;
        }
        let n = frc.nodes.len() as f64;
        for &(ix, iy) in &frc.nodes {
            if frc.fx.abs() > 0.0 {
                loads[dof_idx(ix, iy, 0)] += frc.fx / n;
                any_load = true;
            }
            if frc.fy.abs() > 0.0 {
                loads[dof_idx(ix, iy, 1)] += frc.fy / n;
                any_load = true;
            }
        }
    }
    if !any_load {
        return Err(format!(
            "connected part '{}' has no nonzero force/pressure loads wired to it",
            ext.part_name
        ));
    }

    let has_passive = ext.passive_col_major.iter().any(|&v| v != 0);
    let passive = if has_passive {
        Some(
            ext.passive_col_major
                .iter()
                .map(|&v| match v {
                    1 => Some(true),
                    2 => Some(false),
                    _ => None,
                })
                .collect(),
        )
    } else {
        None
    };

    Ok(TopOptProblem {
        nx,
        ny,
        nz: 1,
        dim: 2,
        h: [hx, hy, ext.thickness],
        e0: ext.e0,
        e_min: 1e-9 * ext.e0,
        nu: ext.nu,
        plane: PlaneMode::PlaneStress,
        vol_frac,
        penal,
        r_min,
        filter,
        updater,
        solver: TopOptSolver::Auto,
        move_limit: 0.2,
        max_iter,
        tol_change: 1e-3,
        fixed_dofs,
        loads,
        passive,
        heaviside_beta_max: if heaviside_beta > 0.0 {
            Some(heaviside_beta)
        } else {
            None
        },
        heaviside_eta: 0.5,
    })
}

// -------------------------------------------------------------------------------------------------
// 2. 3D Implicit Housing / TPMS Extraction (`topopt_implicit_housing`)
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExtractedImplicit3D {
    pub part_name: String,
    pub e_pa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
    pub bounds_size: Option<[f64; 3]>,
    pub cad_assembly_name: Option<String>,
    pub support_count: usize,
    pub bearing_radial_load_n: Option<f64>,
    pub bearing_axial_load_n: Option<f64>,
    pub total_load_n: Option<f64>,
}

/// Extracts 3D material properties, CAD twin link, and wired support/bearing/tip loads from
/// a connected `fe_solid` part for `topopt_implicit_housing`.
pub fn extract_implicit_3d_from_map(
    project: &Project,
    case: usize,
    part_comp: &Component,
) -> ExtractedImplicit3D {
    let env = build_param_env(project, case);
    let e_pa = eval_num(project, case, part_comp, "E").unwrap_or(71.0e9);
    let nu = eval_num(project, case, part_comp, "nu").unwrap_or(0.33);
    let rho_kg_m3 = eval_num(project, case, part_comp, "rho").unwrap_or(2680.0);
    let cad_assembly_name = part_comp
        .cad_link
        .as_ref()
        .map(|l| l.assembly_id.clone())
        .filter(|s| !s.is_empty());
    let bounds_size = part_comp
        .geom
        .as_ref()
        .and_then(|g| project.geometry(g.asset_id))
        .and_then(|a| geom_asset_bounds_3d(a, &env))
        .map(|(lo, hi)| [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);

    let wired = find_wired_bcs(project, part_comp.id);
    let mut support_count = 0usize;
    let mut radial_max: f64 = 0.0;
    let mut axial_max: f64 = 0.0;
    let mut total_mag: f64 = 0.0;
    let mut force_count = 0usize;

    for w in wired {
        match w.comp.kind.as_str() {
            "fixed_support" => support_count += 1,
            "force" => {
                let d = eval_vec3(project, case, w.comp, "dir");
                let rad = d[0].hypot(d[1]);
                let ax = d[2].abs();
                let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                radial_max = radial_max.max(rad);
                axial_max = axial_max.max(ax);
                total_mag += mag;
                force_count += 1;
            }
            _ => {}
        }
    }

    ExtractedImplicit3D {
        part_name: part_comp.name.clone(),
        e_pa,
        nu,
        rho_kg_m3,
        bounds_size,
        cad_assembly_name,
        support_count,
        bearing_radial_load_n: (radial_max > 0.0).then_some(radial_max),
        bearing_axial_load_n: (axial_max > 0.0).then_some(axial_max),
        total_load_n: (force_count > 0 && total_mag > 0.0).then_some(total_mag),
    }
}

// -------------------------------------------------------------------------------------------------
// 3. 2D Fluid / CHT Extraction (`topopt_fluid_cht`)
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExtractedFluidCht {
    pub domain_name: String,
    pub lx_m: Option<f64>,
    pub ly_m: Option<f64>,
    pub lz_m: Option<f64>,
    pub fluid_rho: f64,
    pub fluid_nu: f64,
    pub fluid_k: f64,
    pub fluid_cp: f64,
    pub t_inlet_k: f64,
    pub inlet_mass_flow_kg_s: Option<f64>,
    pub total_heat_w: Option<f64>,
    pub solid_body_count: usize,
}

/// Extracts fluid properties, domain dimensions, inlet speed/temperature, and coupled thermal
/// heat loads from a connected `cfd_domain` (+ wired `cfd_inlet`, `cfd_body`, `th_heat_source`).
pub fn extract_fluid_cht_from_map(
    project: &Project,
    case: usize,
    cfd_dom: &Component,
    topopt_comp: &Component,
) -> ExtractedFluidCht {
    let env = build_param_env(project, case);
    let preset = eval_choice(project, case, cfd_dom, "fluid");
    let (mut rho, mut nu, mut k, mut cp) = crate::cfd::defs::fluid_props(&preset)
        .map(|a| (a[0], a[1], a[2], a[3]))
        .unwrap_or((998.2, 1.004e-6, 0.598, 4182.0));
    if preset == "Custom" {
        if let Some(v) = eval_num(project, case, cfd_dom, "rho") {
            rho = v;
        }
        if let Some(v) = eval_num(project, case, cfd_dom, "nu") {
            nu = v;
        }
        if let Some(v) = eval_num(project, case, cfd_dom, "k") {
            k = v;
        }
        if let Some(v) = eval_num(project, case, cfd_dom, "cp") {
            cp = v;
        }
    }
    let mut t_inlet_k = eval_num(project, case, cfd_dom, "T0").unwrap_or(298.15);
    let (lx_m, ly_m, lz_m) = cfd_dom
        .geom
        .as_ref()
        .and_then(|g| project.geometry(g.asset_id))
        .and_then(|a| geom_asset_bounds_3d(a, &env))
        .map(|(lo, hi)| {
            (
                Some((hi[0] - lo[0]).max(1e-5)),
                Some((hi[1] - lo[1]).max(1e-5)),
                Some((hi[2] - lo[2]).max(1e-5)),
            )
        })
        .unwrap_or_else(|| (None, None, eval_num(project, case, cfd_dom, "depth").filter(|&v| v > 1e-5)));

    let mut inlet_mass_flow_kg_s = None;
    let mut total_heat_w = 0.0;
    let mut solid_body_count = 0usize;
    let mut seen_heat_sources: HashSet<u32> = HashSet::new();

    // Scan children wired to cfd_domain."objects"
    for w in find_wired_bcs(project, cfd_dom.id) {
        match w.comp.kind.as_str() {
            "cfd_inlet" => {
                if let Some(m_dot) = eval_func_const(project, case, w.comp, "flow")
                    && m_dot.abs() > 0.0
                {
                    inlet_mass_flow_kg_s = Some(m_dot.abs());
                }
                if let Some(t) = eval_func_const(project, case, w.comp, "T")
                    .or_else(|| eval_func_const(project, case, w.comp, "T_in"))
                    && t > 100.0
                {
                    t_inlet_k = t;
                }
            }
            "cfd_body" => {
                solid_body_count += 1;
                // Follow thermal network attached to cfd_body."heat"
                collect_thermal_heat_w(
                    project,
                    case,
                    w.comp.id,
                    "heat",
                    &mut seen_heat_sources,
                    &mut total_heat_w,
                );
            }
            _ => {}
        }
    }
    // Also follow thermal network wired directly to topopt_fluid_cht."heat"
    collect_thermal_heat_w(
        project,
        case,
        topopt_comp.id,
        "heat",
        &mut seen_heat_sources,
        &mut total_heat_w,
    );

    ExtractedFluidCht {
        domain_name: cfd_dom.name.clone(),
        lx_m,
        ly_m,
        lz_m,
        fluid_rho: rho,
        fluid_nu: nu,
        fluid_k: k,
        fluid_cp: cp,
        t_inlet_k,
        inlet_mass_flow_kg_s,
        total_heat_w: (total_heat_w > 0.0).then_some(total_heat_w),
        solid_body_count,
    }
}

fn collect_thermal_heat_w(
    project: &Project,
    case: usize,
    start_comp: u32,
    start_iface: &str,
    seen_sources: &mut HashSet<u32>,
    total_w: &mut f64,
) {
    // BFS through Heat-domain connections to find all connected th_heat_source components
    let mut visited_comps: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<(u32, String)> = VecDeque::new();
    visited_comps.insert(start_comp);
    queue.push_back((start_comp, start_iface.to_string()));
    while let Some((cid, iface)) = queue.pop_front() {
        for (other, o_if) in connected_components_on_iface(project, cid, &iface) {
            if other.kind == "th_heat_source" && seen_sources.insert(other.id) {
                if let Some(pw) = eval_func_const(project, case, other, "P")
                    && pw > 0.0
                {
                    *total_w += pw;
                }
            }
            if visited_comps.insert(other.id) {
                for oi in library::interfaces_of(other) {
                    if oi.domain == Domain::Heat && oi.name != o_if {
                        queue.push_back((other.id, oi.name));
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 4. IPM Motor Extraction (`topopt_ipm_motor`)
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExtractedIpmMotor {
    pub machine_name: String,
    pub stack_length_m: Option<f64>,
    pub speed_max_rpm: Option<f64>,
    pub winding_turns: Option<usize>,
    pub winding_peak_a: Option<f64>,
    pub magnet_material: Option<String>,
}

/// Extracts machine stack length, rotor speed, stator winding, and magnet properties from a
/// connected `mag_domain_2d` (+ wired `mag_winding`, `mag_magnet`, `mag_motion_link`, `shaft`).
pub fn extract_ipm_motor_from_map(
    project: &Project,
    case: usize,
    mag_dom: &Component,
    topopt_comp: &Component,
) -> ExtractedIpmMotor {
    let stack_length_m = eval_num(project, case, mag_dom, "depth").filter(|&v| v > 1e-4);
    let mut speed_max_rpm: Option<f64> = None;
    let mut winding_turns: Option<usize> = None;
    let mut winding_peak_a: Option<f64> = None;
    let mut magnet_material: Option<String> = None;

    // Check direct shaft port on topopt_ipm_motor."shaft"
    if let Some(sh) = find_connected_part(project, topopt_comp.id, "shaft", &["shaft"])
        && let Some(w0) = eval_num(project, case, sh, "speed0")
        && w0.abs() > 1.0
    {
        speed_max_rpm = Some(w0.abs() * 30.0 / PI);
    }

    for w in find_wired_bcs(project, mag_dom.id) {
        match w.comp.kind.as_str() {
            "mag_winding" => {
                if let Some(n) = eval_num(project, case, w.comp, "turns")
                    && n >= 1.0
                {
                    winding_turns = Some(n.round() as usize);
                }
                if let Some(i_pk) = eval_func_const(project, case, w.comp, "i_src")
                    .or_else(|| eval_func_const(project, case, w.comp, "I"))
                    .or_else(|| eval_func_const(project, case, w.comp, "current"))
                    && i_pk.abs() > 0.0
                {
                    winding_peak_a = Some(i_pk.abs());
                }
            }
            "mag_magnet" => {
                let mat = eval_choice(project, case, w.comp, "grade");
                let mat = if mat.is_empty() {
                    eval_choice(project, case, w.comp, "material")
                } else {
                    mat
                };
                if !mat.is_empty() {
                    magnet_material = Some(mat);
                }
            }
            "mag_motion_link" => {
                if speed_max_rpm.is_none()
                    && let Some(sh) = find_connected_part(project, w.comp.id, "shaft", &["shaft"])
                    && let Some(w0) = eval_num(project, case, sh, "speed0")
                    && w0.abs() > 1.0
                {
                    speed_max_rpm = Some(w0.abs() * 30.0 / PI);
                }
            }
            _ => {}
        }
    }

    ExtractedIpmMotor {
        machine_name: mag_dom.name.clone(),
        stack_length_m,
        speed_max_rpm,
        winding_turns,
        winding_peak_a,
        magnet_material,
    }
}

// -------------------------------------------------------------------------------------------------
// 5. Wave Inverse Design Extraction (`topopt_wave`)
// -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExtractedRfWaveguide {
    pub name: String,
    pub width_a: f64,
    pub length_l: f64,
    pub eps_r: f64,
    pub f_start: f64,
    pub f_stop: f64,
    pub polarization: String,
    pub mode: usize,
}

#[derive(Clone, Debug)]
pub struct ExtractedAcousticDomain {
    pub name: String,
    pub c_air: f64,
    pub rho_air: f64,
    pub length: Option<f64>,
    pub height: Option<f64>,
    pub has_source: bool,
    pub has_mic: bool,
}

#[derive(Clone, Debug)]
pub struct ExtractedWave {
    pub rf: Option<ExtractedRfWaveguide>,
    pub acoustic: Option<ExtractedAcousticDomain>,
}

/// Extracts connected RF waveguide (`rf_waveguide_2d`) and/or acoustic domain (`ac_domain` +
/// wired `ac_source` / `ac_plane_wave` / `ac_mic`) from `topopt_wave`'s ports.
pub fn extract_wave_from_map(
    project: &Project,
    case: usize,
    topopt_comp: &Component,
) -> ExtractedWave {
    let env = build_param_env(project, case);

    let rf = find_connected_part(project, topopt_comp.id, "waveguide", &[RF_WAVEGUIDE_2D]).map(|wg| {
        ExtractedRfWaveguide {
            name: wg.name.clone(),
            width_a: eval_num(project, case, wg, "width_a").unwrap_or(0.02286),
            length_l: eval_num(project, case, wg, "length_l").unwrap_or(0.06),
            eps_r: eval_num(project, case, wg, "slab_eps_r").unwrap_or(4.0).max(1.05),
            f_start: eval_num(project, case, wg, "f_start").unwrap_or(9.8e9),
            f_stop: eval_num(project, case, wg, "f_stop").unwrap_or(10.2e9),
            polarization: eval_choice(project, case, wg, "polarization"),
            mode: eval_num(project, case, wg, "mode").unwrap_or(1.0).max(0.0).round() as usize,
        }
    });

    let acoustic = find_connected_part(project, topopt_comp.id, "acoustic", &["ac_domain"]).map(|ac| {
        let c_air = eval_num(project, case, ac, "c").unwrap_or(343.0);
        let rho_air = eval_num(project, case, ac, "rho").unwrap_or(1.225);
        let (length, height) = ac
            .geom
            .as_ref()
            .and_then(|g| project.geometry(g.asset_id))
            .and_then(|a| geom_asset_bounds_3d(a, &env))
            .map(|(lo, hi)| (Some((hi[0] - lo[0]).max(1e-3)), Some((hi[1] - lo[1]).max(1e-3))))
            .unwrap_or((None, None));
        let wired = find_wired_bcs(project, ac.id);
        let has_source = wired
            .iter()
            .any(|w| matches!(w.comp.kind.as_str(), "ac_source" | "ac_plane_wave"));
        let has_mic = wired.iter().any(|w| w.comp.kind == "ac_mic");
        ExtractedAcousticDomain {
            name: ac.name.clone(),
            c_air,
            rho_air,
            length,
            height,
            has_source,
            has_mic,
        }
    });

    ExtractedWave { rf, acoustic }
}

/// Validates whether a component has a connected physics target of one of `allowed_kinds` on `iface`.
pub fn has_connected_target(
    project: &Project,
    topopt_id: u32,
    iface: &str,
    allowed_kinds: &[&str],
) -> bool {
    find_connected_part(project, topopt_id, iface, allowed_kinds).is_some()
}

// -------------------------------------------------------------------------------------------------
// 6. General 3D Solid / Thermal Map Extraction (`topopt_solid_3d`, `CustomSolid3DTopOpt`)
// -------------------------------------------------------------------------------------------------

/// Extracted 3D Dirichlet mechanical support wired to an `fe_solid` part.
#[derive(Clone, Debug)]
pub struct MapSupport3D {
    pub name: String,
    pub part_iface: String,
    pub cx: bool,
    pub cy: bool,
    pub cz: bool,
    pub zone: CustomSolid3DZone,
    pub bbox_3d: [[f64; 3]; 2],
}

/// Extracted 3D force or pressure load wired to an `fe_solid` part.
#[derive(Clone, Debug)]
pub struct MapForce3D {
    pub name: String,
    pub part_iface: String,
    /// Total applied 3D force vector `[Fx, Fy, Fz]` [N].
    pub force_n: [f64; 3],
    pub zone: CustomSolid3DZone,
    pub center_3d: [f64; 3],
}

/// Extracted 3D thermal boundary condition (`th_temp`, `temperature_bc`, `th_heat_source`,
/// `heat_flux_bc`, `heat_source`) wired to an `fe_solid` part or connected thermal network.
#[derive(Clone, Debug)]
pub struct MapThermalBc3D {
    pub name: String,
    pub kind: String,
    pub part_iface: String,
    /// Value in SI units (`K` for temperature BCs, `W` for `th_heat_source`, `W/m^2` or `W/m^3`).
    pub value: f64,
    pub zone: CustomSolid3DZone,
}

/// Complete 3D continuum/implicit solid & thermo-elastic specification extracted from a connected
/// `fe_solid` component, its CAD assembly / geometry asset (`DesignZone`, `PassiveSolid`,
/// `PassiveVoid`), and all wired 3D structural and thermal boundary conditions on the model map.
#[derive(Clone, Debug)]
pub struct ExtractedSolid3D {
    pub part_id: u32,
    pub part_name: String,
    pub bounds_lo: [f64; 3],
    pub bounds_hi: [f64; 3],
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub e0: f64,
    pub nu: f64,
    pub rho: f64,
    pub k_solid: f64,
    pub cad_assembly_name: Option<String>,
    /// Multi-region 3D CAD SDF (`DesignZone` -> `PassiveSolid` -> `PassiveVoid`) when resolved
    /// from `Project::assemblies` or `Project::geoms`.
    pub cad_sdf: Option<CadDomainSdf3D>,
    pub supports: Vec<MapSupport3D>,
    pub forces: Vec<MapForce3D>,
    pub thermal_bcs: Vec<MapThermalBc3D>,
    /// Ready-to-use boundary condition & load specification for [`super::CustomSolid3DTopOpt`].
    pub bc_spec: CustomSolid3DBcSpec,
    pub annotations_3d: Vec<TopOptAnnotation3D>,
}

/// Converts a [`GeomInterfaceDef`] on a 3D part into a [`CustomSolid3DZone`] and approximate
/// axis-aligned 3D bounding box `[min, max]` [m].
fn geom_iface_to_zone_3d(
    geom_iface: Option<&GeomInterfaceDef>,
    lo: [f64; 3],
    hi: [f64; 3],
) -> (CustomSolid3DZone, [[f64; 3]; 2], Option<[f64; 3]>) {
    let span = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1e-4);
    let default_tol = (0.04 * span).max(1e-4);
    let mut plane_normal: Option<[f64; 3]> = None;

    if let Some(gi) = geom_iface {
        for sel in &gi.selectors {
            match sel {
                GeomSelector::Box { min, max } => {
                    let bmin = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
                    let bmax = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];
                    return (
                        CustomSolid3DZone::Box {
                            min: bmin,
                            max: bmax,
                        },
                        [bmin, bmax],
                        None,
                    );
                }
                GeomSelector::Sphere { center, radius } => {
                    let r = radius.abs().max(default_tol);
                    let bmin = [center[0] - r, center[1] - r, center[2] - r];
                    let bmax = [center[0] + r, center[1] + r, center[2] + r];
                    return (
                        CustomSolid3DZone::Sphere {
                            center: *center,
                            radius: r,
                        },
                        [bmin, bmax],
                        None,
                    );
                }
                GeomSelector::Plane { point, normal, tol } => {
                    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                        .sqrt()
                        .max(1e-12);
                    let n = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
                    plane_normal = Some(n);
                    let ax = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
                        0usize
                    } else if n[1].abs() >= n[2].abs() {
                        1usize
                    } else {
                        2usize
                    };
                    let eff_tol = tol.abs().max(default_tol);
                    let mut bmin = lo;
                    let mut bmax = hi;
                    bmin[ax] = point[ax] - eff_tol;
                    bmax[ax] = point[ax] + eff_tol;
                    return (
                        CustomSolid3DZone::PlaneSlice {
                            axis: ax,
                            coord: point[ax],
                            tol: eff_tol,
                        },
                        [bmin, bmax],
                        plane_normal,
                    );
                }
                GeomSelector::Nearest { point } => {
                    let r = default_tol;
                    let bmin = [point[0] - r, point[1] - r, point[2] - r];
                    let bmax = [point[0] + r, point[1] + r, point[2] + r];
                    return (
                        CustomSolid3DZone::Sphere {
                            center: *point,
                            radius: r,
                        },
                        [bmin, bmax],
                        None,
                    );
                }
                GeomSelector::Paint { pts, radius } if !pts.is_empty() => {
                    let r = radius.abs().max(default_tol);
                    let mut bmin = [f64::INFINITY; 3];
                    let mut bmax = [f64::NEG_INFINITY; 3];
                    for pt in pts {
                        for k in 0..3 {
                            bmin[k] = bmin[k].min(pt[k] - r);
                            bmax[k] = bmax[k].max(pt[k] + r);
                        }
                    }
                    return (
                        CustomSolid3DZone::Box {
                            min: bmin,
                            max: bmax,
                        },
                        [bmin, bmax],
                        None,
                    );
                }
                _ => {}
            }
        }
    }

    (
        CustomSolid3DZone::Box { min: lo, max: hi },
        [lo, hi],
        plane_normal,
    )
}

/// Tests whether a 3D point `pt` lies inside a [`CustomSolid3DZone`] with padding `pad` [m].
fn zone_contains_3d(zone: &CustomSolid3DZone, pt: [f64; 3], pad: f64) -> bool {
    match *zone {
        CustomSolid3DZone::Box { min, max } => {
            pt[0] >= min[0].min(max[0]) - pad
                && pt[0] <= min[0].max(max[0]) + pad
                && pt[1] >= min[1].min(max[1]) - pad
                && pt[1] <= min[1].max(max[1]) + pad
                && pt[2] >= min[2].min(max[2]) - pad
                && pt[2] <= min[2].max(max[2]) + pad
        }
        CustomSolid3DZone::Sphere { center, radius } => {
            let r = radius.abs() + pad;
            let dx = pt[0] - center[0];
            let dy = pt[1] - center[1];
            let dz = pt[2] - center[2];
            dx * dx + dy * dy + dz * dz <= r * r
        }
        CustomSolid3DZone::PlaneSlice { axis, coord, tol } => {
            let ax = axis.min(2);
            (pt[ax] - coord).abs() <= tol.abs() + pad
        }
    }
}

/// Builds a fallback [`CadDomainSdf3D`] directly from a [`GeometryAsset`]'s analytic 3D primitives
/// when mesh-based CAD evaluation is unavailable.
fn geom_asset_to_fallback_sdf_3d(asset: &GeometryAsset, env: &ParamEnv) -> Option<CadDomainSdf3D> {
    let (lo, hi) = geom_asset_bounds_3d(asset, env)?;
    let mut regions = Vec::new();
    let mut next_id = 1u32;

    for f in &asset.features {
        if !f.enabled || matches!(f.op, BoolOpOrMod::Modify) {
            continue;
        }
        let sdf_opt = match &f.shape {
            GeomOp::Box { center, size, .. } => {
                let c = eval_v3(center, env, "m").ok()?;
                let s = eval_v3(size, env, "m").ok()?;
                Some(Implicit3D::Box {
                    center: c,
                    half_extents: [0.5 * s[0].abs(), 0.5 * s[1].abs(), 0.5 * s[2].abs()],
                })
            }
            GeomOp::Cylinder { a, b, radius } => {
                let pa = eval_v3(a, env, "m").ok()?;
                let pb = eval_v3(b, env, "m").ok()?;
                let r = radius.eval_unit(env, "m").ok()?.abs();
                Some(Implicit3D::Cylinder {
                    a: pa,
                    b: pb,
                    radius: r,
                })
            }
            GeomOp::Sphere { center, radius } => {
                let c = eval_v3(center, env, "m").ok()?;
                let r = radius.eval_unit(env, "m").ok()?.abs();
                Some(Implicit3D::Sphere {
                    center: c,
                    radius: r,
                })
            }
            _ => None,
        };
        let Some(sdf) = sdf_opt else {
            continue;
        };
        let role = match f.op {
            BoolOpOrMod::Subtract => DomainRole::PassiveVoid,
            _ => DomainRole::DesignZone,
        };
        regions.push(ImplicitRegion3D {
            id: next_id,
            name: format!("{}_{next_id}", asset.name),
            role,
            sdf,
            bbox: [lo, hi],
        });
        next_id += 1;
    }

    if regions.is_empty() {
        return None;
    }
    let vol = (hi[0] - lo[0]).abs() * (hi[1] - lo[1]).abs() * (hi[2] - lo[2]).abs();
    Some(CadDomainSdf3D {
        sdf: MultiRegionImplicit3D::new(regions),
        bbox: [lo, hi],
        volume_m3: vol,
        part_names: vec![asset.name.clone()],
    })
}

/// Resolves a 3D solid & thermo-elastic topology optimization specification from the model map
/// for component `comp_id` (case `0`).
///
/// Accepts either a `topopt_*` analysis component id (resolving its connected `fe_solid` part on
/// `"part"`) or an `fe_solid` component id directly. Resolves CAD assemblies / geometry assets via
/// [`cad_assembly_to_multiregion_sdf_3d`] (`DesignZone`, `PassiveSolid`, `PassiveVoid`) and wired
/// 3D `fixed_support`, `force`, `pressure`, `th_temp` / `temperature_bc`, and `th_heat_source` /
/// `heat_flux_bc` / `heat_source` boundary conditions.
pub fn extract_solid_3d_from_map(project: &Project, comp_id: u32) -> Result<ExtractedSolid3D, String> {
    extract_solid_3d_from_map_case(project, 0, comp_id)
}

/// Case-aware variant of [`extract_solid_3d_from_map`], evaluating case-parametric material
/// properties, geometry expressions, and boundary loads for `case`.
pub fn extract_solid_3d_from_map_case(
    project: &Project,
    case: usize,
    comp_id: u32,
) -> Result<ExtractedSolid3D, String> {
    let target = project
        .comp(comp_id)
        .ok_or_else(|| format!("component id {comp_id} not found in project"))?;

    let part_comp = if target.kind == "fe_solid" {
        target
    } else {
        find_connected_part(project, comp_id, "part", &["fe_solid"]).ok_or_else(|| {
            format!(
                "component '{}' has no connected 3D FE Solid Part (fe_solid) on interface 'part'",
                target.name
            )
        })?
    };

    let env = build_param_env(project, case);
    let e0 = eval_num(project, case, part_comp, "E").unwrap_or(110.0e9);
    let nu = eval_num(project, case, part_comp, "nu").unwrap_or(0.33);
    let rho = eval_num(project, case, part_comp, "rho").unwrap_or(4430.0);
    let k_solid = eval_num(project, case, part_comp, "k").unwrap_or(160.0);

    let cad_assembly_name = part_comp
        .cad_link
        .as_ref()
        .map(|l| l.assembly_id.clone())
        .filter(|s| !s.is_empty());

    let asset = part_comp
        .geom
        .as_ref()
        .and_then(|g| project.geometry(g.asset_id));

    // Resolve multi-region 3D CAD SDF (prefer linked AssemblyAsset, then GeometryAsset, then analytic fallback).
    let cad_sdf = if let Some(ref asm_name) = cad_assembly_name {
        cad_assembly_to_multiregion_sdf_3d(project, asm_name, [28, 24, 20]).ok()
    } else {
        None
    }
    .or_else(|| {
        asset.and_then(|a| {
            cad_assembly_to_multiregion_sdf_3d(project, &a.name, [28, 24, 20])
                .ok()
                .or_else(|| geom_asset_to_fallback_sdf_3d(a, &env))
        })
    });

    let (bounds_lo, bounds_hi) = if let Some(a) = asset
        && let Some((lo, hi)) = geom_asset_bounds_3d(a, &env)
    {
        (lo, hi)
    } else if let Some(ref cs) = cad_sdf {
        (cs.bbox[0], cs.bbox[1])
    } else {
        ([0.0, 0.0, 0.0], [0.16, 0.06, 0.08])
    };

    let lx = (bounds_hi[0] - bounds_lo[0]).max(1e-5);
    let ly = (bounds_hi[1] - bounds_lo[1]).max(1e-5);
    let lz = (bounds_hi[2] - bounds_lo[2]).max(1e-5);

    let wired = find_wired_bcs(project, part_comp.id);
    let mut supports = Vec::new();
    let mut forces = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut bc_spec = CustomSolid3DBcSpec::default();
    let mut annotations_3d = Vec::new();

    for w in wired {
        let (zone, bbox_3d, plane_normal) =
            geom_iface_to_zone_3d(w.geom_iface.as_ref(), bounds_lo, bounds_hi);
        let center_3d = [
            0.5 * (bbox_3d[0][0] + bbox_3d[1][0]),
            0.5 * (bbox_3d[0][1] + bbox_3d[1][1]),
            0.5 * (bbox_3d[0][2] + bbox_3d[1][2]),
        ];
        let half_ext = [
            (0.5 * (bbox_3d[1][0] - bbox_3d[0][0]).abs()).max(1e-3),
            (0.5 * (bbox_3d[1][1] - bbox_3d[0][1]).abs()).max(1e-3),
            (0.5 * (bbox_3d[1][2] - bbox_3d[0][2]).abs()).max(1e-3),
        ];

        match w.comp.kind.as_str() {
            "fixed_support" => {
                let cx = eval_bool(project, case, w.comp, "cx", true);
                let cy = eval_bool(project, case, w.comp, "cy", true);
                let cz = eval_bool(project, case, w.comp, "cz", true);
                bc_spec
                    .fixed_zones
                    .push((zone.clone(), w.comp.name.clone()));
                annotations_3d.push(TopOptAnnotation3D::FixedSupport {
                    center: [center_3d[0] as f32, center_3d[1] as f32, center_3d[2] as f32],
                    half_extents: [half_ext[0] as f32, half_ext[1] as f32, half_ext[2] as f32],
                    label: w.comp.name.clone(),
                });
                supports.push(MapSupport3D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    cx,
                    cy,
                    cz,
                    zone,
                    bbox_3d,
                });
            }
            "force" => {
                let f = eval_vec3(project, case, w.comp, "dir");
                let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                let label = if mag >= 1e3 {
                    format!("{} ({:.2} kN)", w.comp.name, mag * 1e-3)
                } else {
                    format!("{} ({:.1} N)", w.comp.name, mag)
                };
                let dir_u = if mag > 1e-12 {
                    [(f[0] / mag) as f32, (f[1] / mag) as f32, (f[2] / mag) as f32]
                } else {
                    [0.0, 0.0, -1.0]
                };
                bc_spec.load_zones.push(CustomSolid3DLoadZone {
                    zone: zone.clone(),
                    force_n: f,
                    label: label.clone(),
                });
                annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                    origin: [center_3d[0] as f32, center_3d[1] as f32, center_3d[2] as f32],
                    dir: dir_u,
                    label,
                });
                forces.push(MapForce3D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    force_n: f,
                    zone,
                    center_3d,
                });
            }
            "pressure" => {
                let p_val = eval_num(project, case, w.comp, "p").unwrap_or(1000.0);
                let flip = eval_bool(project, case, w.comp, "flip", false);
                let sign = if flip { 1.0 } else { -1.0 };
                let sx = (bbox_3d[1][0] - bbox_3d[0][0]).abs();
                let sy = (bbox_3d[1][1] - bbox_3d[0][1]).abs();
                let sz = (bbox_3d[1][2] - bbox_3d[0][2]).abs();
                let (n, area) = if let Some(pn) = plane_normal {
                    let ax = if pn[0].abs() >= pn[1].abs() && pn[0].abs() >= pn[2].abs() {
                        0
                    } else if pn[1].abs() >= pn[2].abs() {
                        1
                    } else {
                        2
                    };
                    let a = match ax {
                        0 => sy.max(1e-4) * sz.max(1e-4),
                        1 => sx.max(1e-4) * sz.max(1e-4),
                        _ => sx.max(1e-4) * sy.max(1e-4),
                    };
                    (pn, a)
                } else if sz <= sx && sz <= sy {
                    ([0.0, 0.0, 1.0], sx.max(1e-4) * sy.max(1e-4))
                } else if sy <= sx {
                    ([0.0, 1.0, 0.0], sx.max(1e-4) * sz.max(1e-4))
                } else {
                    ([1.0, 0.0, 0.0], sy.max(1e-4) * sz.max(1e-4))
                };
                let f_tot = sign * p_val * area;
                let force_n = [f_tot * n[0], f_tot * n[1], f_tot * n[2]];
                let mag = f_tot.abs();
                let label = format!("{} ({:.2} kN)", w.comp.name, mag * 1e-3);
                bc_spec.load_zones.push(CustomSolid3DLoadZone {
                    zone: zone.clone(),
                    force_n,
                    label: label.clone(),
                });
                annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                    origin: [center_3d[0] as f32, center_3d[1] as f32, center_3d[2] as f32],
                    dir: [
                        (sign * n[0]) as f32,
                        (sign * n[1]) as f32,
                        (sign * n[2]) as f32,
                    ],
                    label,
                });
                forces.push(MapForce3D {
                    name: w.comp.name.clone(),
                    part_iface: w.part_iface,
                    force_n,
                    zone,
                    center_3d,
                });
            }
            "th_temp" | "temperature_bc" => {
                let t = eval_func_const(project, case, w.comp, "T")
                    .or_else(|| eval_num(project, case, w.comp, "T"))
                    .unwrap_or(298.15);
                thermal_bcs.push(MapThermalBc3D {
                    name: w.comp.name.clone(),
                    kind: w.comp.kind.clone(),
                    part_iface: w.part_iface,
                    value: t,
                    zone,
                });
            }
            "th_heat_source" => {
                let pw = eval_func_const(project, case, w.comp, "P")
                    .or_else(|| eval_num(project, case, w.comp, "P"))
                    .unwrap_or(100.0);
                thermal_bcs.push(MapThermalBc3D {
                    name: w.comp.name.clone(),
                    kind: w.comp.kind.clone(),
                    part_iface: w.part_iface,
                    value: pw,
                    zone,
                });
            }
            "heat_flux_bc" | "heat_source" => {
                let q = eval_func_const(project, case, w.comp, "q")
                    .or_else(|| eval_num(project, case, w.comp, "q"))
                    .unwrap_or(1.0e4);
                thermal_bcs.push(MapThermalBc3D {
                    name: w.comp.name.clone(),
                    kind: w.comp.kind.clone(),
                    part_iface: w.part_iface,
                    value: q,
                    zone,
                });
            }
            _ => {}
        }
    }

    // Add keep-in / keep-out zone annotations from resolved CAD SDF regions.
    if let Some(ref cs) = cad_sdf {
        for r in &cs.sdf.regions {
            let is_void = match r.role {
                DomainRole::PassiveSolid => false,
                DomainRole::PassiveVoid => true,
                _ => continue,
            };
            let cen = [
                (0.5 * (r.bbox[0][0] + r.bbox[1][0])) as f32,
                (0.5 * (r.bbox[0][1] + r.bbox[1][1])) as f32,
                (0.5 * (r.bbox[0][2] + r.bbox[1][2])) as f32,
            ];
            let he = [
                (0.5 * (r.bbox[1][0] - r.bbox[0][0]).abs()).max(1e-3) as f32,
                (0.5 * (r.bbox[1][1] - r.bbox[0][1]).abs()).max(1e-3) as f32,
                (0.5 * (r.bbox[1][2] - r.bbox[0][2]).abs()).max(1e-3) as f32,
            ];
            annotations_3d.push(TopOptAnnotation3D::KeepZone {
                center: cen,
                half_extents: he,
                is_void,
                label: r.name.clone(),
            });
        }
    }

    Ok(ExtractedSolid3D {
        part_id: part_comp.id,
        part_name: part_comp.name.clone(),
        bounds_lo,
        bounds_hi,
        lx,
        ly,
        lz,
        e0,
        nu,
        rho,
        k_solid,
        cad_assembly_name,
        cad_sdf,
        supports,
        forces,
        thermal_bcs,
        bc_spec,
        annotations_3d,
    })
}

impl ExtractedSolid3D {
    /// Builds a structured 3D `Hex8` [`TopOptProblem`] on an `(nx, ny, nz)` grid spanning
    /// `[bounds_lo, bounds_hi]`, applying resolved CAD passive masks (`DesignZone`, `PassiveSolid`,
    /// `PassiveVoid`), exact per-axis fixed DOFs from `supports`, and exact 3D force vectors from
    /// `forces`.
    pub fn to_topopt_problem_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        vol_frac: f64,
        r_min: f64,
    ) -> Result<TopOptProblem, String> {
        let nx = nx.max(2);
        let ny = ny.max(2);
        let nz = nz.max(2);

        let mut prob = if let Some(ref cad) = self.cad_sdf {
            TopOptProblem::from_cad_sdf_3d(
                cad,
                nx,
                ny,
                nz,
                Vec::new(),
                Vec::new(),
                [0.0, 0.0, -1.0],
                vol_frac,
                r_min,
            )?
        } else {
            let mut p = TopOptProblem::cantilever_3d(nx, ny, nz, vol_frac, r_min);
            p.h = [
                self.lx / nx as f64,
                self.ly / ny as f64,
                self.lz / nz as f64,
            ];
            p
        };

        // Recompute exact domain origin & cell dimensions consistent with the problem grid.
        let (orig, hx, hy, hz) = if let Some(ref cad) = self.cad_sdf {
            (
                cad.bbox[0],
                ((cad.bbox[1][0] - cad.bbox[0][0]).abs() / nx as f64).max(1e-6),
                ((cad.bbox[1][1] - cad.bbox[0][1]).abs() / ny as f64).max(1e-6),
                ((cad.bbox[1][2] - cad.bbox[0][2]).abs() / nz as f64).max(1e-6),
            )
        } else {
            (
                self.bounds_lo,
                (self.lx / nx as f64).max(1e-6),
                (self.ly / ny as f64).max(1e-6),
                (self.lz / nz as f64).max(1e-6),
            )
        };
        prob.h = [hx, hy, hz];
        prob.e0 = self.e0.max(1.0);
        prob.e_min = (1e-9 * prob.e0).max(1e-6);
        prob.nu = self.nu.clamp(0.01, 0.49);

        let pad = 0.60 * hx.max(hy).max(hz);
        let n_nodes = prob.n_nodes();
        let ndof = prob.ndof();
        let nidx = |ix: usize, iy: usize, iz: usize| (ix * (ny + 1) + iy) * (nz + 1) + iz;
        let node_pos = |ix: usize, iy: usize, iz: usize| -> [f64; 3] {
            [
                orig[0] + ix as f64 * hx,
                orig[1] + iy as f64 * hy,
                orig[2] + iz as f64 * hz,
            ]
        };

        // Override fixed DOFs from wired 3D supports when present.
        if !self.supports.is_empty() {
            let mut fixed_dofs = Vec::new();
            for sup in &self.supports {
                let mut matched = 0usize;
                for ix in 0..=nx {
                    for iy in 0..=ny {
                        for iz in 0..=nz {
                            if zone_contains_3d(&sup.zone, node_pos(ix, iy, iz), pad) {
                                let n = nidx(ix, iy, iz);
                                if sup.cx {
                                    fixed_dofs.push(3 * n);
                                }
                                if sup.cy {
                                    fixed_dofs.push(3 * n + 1);
                                }
                                if sup.cz {
                                    fixed_dofs.push(3 * n + 2);
                                }
                                matched += 1;
                            }
                        }
                    }
                }
                if matched == 0 {
                    // Fallback: clamp closest face nodes to support bbox center
                    let cx = 0.5 * (sup.bbox_3d[0][0] + sup.bbox_3d[1][0]);
                    let cy = 0.5 * (sup.bbox_3d[0][1] + sup.bbox_3d[1][1]);
                    let cz = 0.5 * (sup.bbox_3d[0][2] + sup.bbox_3d[1][2]);
                    let ix = (((cx - orig[0]) / hx).round() as isize).clamp(0, nx as isize) as usize;
                    let iy = (((cy - orig[1]) / hy).round() as isize).clamp(0, ny as isize) as usize;
                    let iz = (((cz - orig[2]) / hz).round() as isize).clamp(0, nz as isize) as usize;
                    let n = nidx(ix, iy, iz);
                    if sup.cx {
                        fixed_dofs.push(3 * n);
                    }
                    if sup.cy {
                        fixed_dofs.push(3 * n + 1);
                    }
                    if sup.cz {
                        fixed_dofs.push(3 * n + 2);
                    }
                }
            }
            fixed_dofs.sort_unstable();
            fixed_dofs.dedup();
            if !fixed_dofs.is_empty() {
                prob.fixed_dofs = fixed_dofs;
            }
        }

        // Override nodal loads from wired 3D forces/pressures when present.
        if !self.forces.is_empty() {
            let mut fixed_node = vec![false; n_nodes];
            for &d in &prob.fixed_dofs {
                if d / 3 < n_nodes {
                    fixed_node[d / 3] = true;
                }
            }
            let mut loads = vec![0.0_f64; ndof];
            let mut any_load = false;
            for frc in &self.forces {
                let mut matched = Vec::new();
                for ix in 0..=nx {
                    for iy in 0..=ny {
                        for iz in 0..=nz {
                            let n = nidx(ix, iy, iz);
                            if !fixed_node[n] && zone_contains_3d(&frc.zone, node_pos(ix, iy, iz), pad) {
                                matched.push(n);
                            }
                        }
                    }
                }
                if matched.is_empty() {
                    let ix = (((frc.center_3d[0] - orig[0]) / hx).round() as isize)
                        .clamp(0, nx as isize) as usize;
                    let iy = (((frc.center_3d[1] - orig[1]) / hy).round() as isize)
                        .clamp(0, ny as isize) as usize;
                    let iz = (((frc.center_3d[2] - orig[2]) / hz).round() as isize)
                        .clamp(0, nz as isize) as usize;
                    let n = nidx(ix, iy, iz);
                    if !fixed_node[n] {
                        matched.push(n);
                    }
                }
                if !matched.is_empty() {
                    let inv = 1.0 / matched.len() as f64;
                    for n in matched {
                        loads[3 * n] += frc.force_n[0] * inv;
                        loads[3 * n + 1] += frc.force_n[1] * inv;
                        loads[3 * n + 2] += frc.force_n[2] * inv;
                    }
                    any_load = true;
                }
            }
            if any_load {
                prob.loads = loads;
            }
        }

        Ok(prob)
    }
}

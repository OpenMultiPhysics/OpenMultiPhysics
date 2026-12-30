//! Geometry-bound helpers, particle packing, and solver / Chrono::Multicore detection.

use super::{P, PERI_MATERIALS, dot3, qrot};
use crate::fe;
use crate::library::{self, Domain};
use crate::math::{v3_add as add, v3_cross as cross, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use crate::model::{ContactMethod, LinearSolver, Project, Value};
use std::collections::HashMap;
use std::sync::Arc;

/// Returns `true` when `c` is a rigid body bound to a single unmodified axis-aligned `Box`
/// centered at `[0, 0, 0]` (assembled as an exact analytic `ChBodyEasyBox`).
fn is_single_origin_box(project: &Project, c: &crate::model::Component, case: usize) -> bool {
    let Some(gr) = &c.geom else { return false };
    let Some(asset) = project.geometry(gr.asset_id) else { return false };
    let env = crate::geom::eval::case_env(&project.cases, case);
    matches!(
        asset.single_primitive(&env),
        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center, rot_deg, .. }))
            if norm(center) < 1e-12 && norm(rot_deg) < 1e-12
    )
}

pub(super) fn outcome_bbox(
    outcome: &crate::geom::eval::EvalOutcome,
    default_lo: [f64; 3],
    default_hi: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &outcome.preview.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo[0].is_finite() {
        for (_, s) in &outcome.regions_3d {
            let bb = s.bbox();
            if bb.is_valid() {
                for k in 0..3 {
                    lo[k] = lo[k].min(bb.lo[k]);
                    hi[k] = hi[k].max(bb.hi[k]);
                }
            }
        }
    }
    if lo[0].is_finite() { (lo, hi) } else { (default_lo, default_hi) }
}

pub(super) fn transform_aabb(lo: [f64; 3], hi: [f64; 3], pos: [f64; 3], quat: [f64; 4]) -> ([f64; 3], [f64; 3]) {
    let mut wlo = [f64::INFINITY; 3];
    let mut whi = [f64::NEG_INFINITY; 3];
    for sx in [lo[0], hi[0]] {
        for sy in [lo[1], hi[1]] {
            for sz in [lo[2], hi[2]] {
                let w = add(pos, qrot(quat, [sx, sy, sz]));
                for k in 0..3 {
                    wlo[k] = wlo[k].min(w[k]);
                    whi[k] = whi[k].max(w[k]);
                }
            }
        }
    }
    (wlo, whi)
}

pub(super) fn selector_bbox_local(
    sel: &crate::geom::GeomSelector,
    asset: &crate::geom::GeometryAsset,
    outcome: &crate::geom::eval::EvalOutcome,
    pad: f64,
) -> Option<([f64; 3], [f64; 3])> {
    use crate::geom::GeomSelector;
    match sel {
        GeomSelector::Box { min, max } => Some((*min, *max)),
        GeomSelector::Sphere { center, radius } => Some((
            [center[0] - radius, center[1] - radius, center[2] - radius],
            [center[0] + radius, center[1] + radius, center[2] + radius],
        )),
        GeomSelector::Paint { pts, radius } if !pts.is_empty() => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] - radius);
                    hi[k] = hi[k].max(p[k] + radius);
                }
            }
            Some((lo, hi))
        }
        GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => {
            Some(([point[0] - pad, point[1] - pad, point[2] - pad], [point[0] + pad, point[1] + pad, point[2] + pad]))
        }
        GeomSelector::Plane { point, normal, tol } => {
            let n = {
                let l = norm(*normal);
                if l > 1e-12 { scale(*normal, 1.0 / l) } else { [0.0, 0.0, 1.0] }
            };
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &v in &outcome.preview.verts {
                if dot3(sub(v, *point), n).abs() <= *tol + pad {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k] - pad);
                        hi[k] = hi[k].max(v[k] + pad);
                    }
                }
            }
            if lo[0].is_finite() {
                Some((lo, hi))
            } else {
                Some((
                    [point[0] - 1e3, point[1] - 1e3, point[2] - tol],
                    [point[0] + 1e3, point[1] + 1e3, point[2] + tol],
                ))
            }
        }
        GeomSelector::Region { name } => {
            let rid = asset.region_index(Some(name))?;
            outcome.regions_3d.iter().find(|(r, _)| *r == rid).map(|(_, s)| {
                let bb = s.bbox();
                (bb.lo, bb.hi)
            })
        }
        GeomSelector::CadFace { face, .. } => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for (t, &fid) in outcome.preview.tris.iter().zip(&outcome.preview.face_ids) {
                if fid == *face {
                    for &vi in t {
                        let v = outcome.preview.verts[vi as usize];
                        for k in 0..3 {
                            lo[k] = lo[k].min(v[k] - pad);
                            hi[k] = hi[k].max(v[k] + pad);
                        }
                    }
                }
            }
            lo[0].is_finite().then_some((lo, hi))
        }
        GeomSelector::CadVertex { vertex, .. } => outcome
            .preview
            .vertices
            .get(*vertex as usize)
            .map(|v| ([v[0] - pad, v[1] - pad, v[2] - pad], [v[0] + pad, v[1] + pad, v[2] + pad])),
        GeomSelector::All => Some(([-1e9; 3], [1e9; 3])),
        _ => None,
    }
}

pub(super) fn resolve_geom_iface_anchor(
    iface: &crate::geom::GeomInterfaceDef,
    preview: Option<&crate::geom::PreviewMesh>,
) -> Option<([f64; 3], Option<[f64; 3]>)> {
    use crate::geom::GeomSelector;
    let sel = iface.selectors.first()?;
    match sel {
        GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => Some((*point, iface.frame_axis)),
        GeomSelector::Sphere { center, .. } => Some((*center, iface.frame_axis)),
        GeomSelector::Paint { pts, .. } if !pts.is_empty() => {
            let acc = pts.iter().fold([0.0; 3], |a, &p| add(a, p));
            Some((scale(acc, 1.0 / pts.len() as f64), iface.frame_axis))
        }
        GeomSelector::Box { min, max } => {
            Some(([0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])], iface.frame_axis))
        }
        GeomSelector::Plane { point, normal, tol } => {
            let pos = if let Some(prev) = preview {
                let l = norm(*normal);
                let n = if l > 1e-12 { scale(*normal, 1.0 / l) } else { [0.0, 0.0, 1.0] };
                let mut acc = [0.0; 3];
                let mut cnt = 0usize;
                for &v in &prev.verts {
                    if dot3(sub(v, *point), n).abs() <= *tol {
                        acc = add(acc, v);
                        cnt += 1;
                    }
                }
                if cnt > 0 { scale(acc, 1.0 / cnt as f64) } else { *point }
            } else {
                *point
            };
            Some((pos, iface.frame_axis.or(Some(*normal))))
        }
        GeomSelector::CadVertex { vertex, .. } => {
            preview.and_then(|p| p.vertices.get(*vertex as usize).copied()).map(|pt| (pt, iface.frame_axis))
        }
        GeomSelector::CadEdge { edge, .. } => {
            let prev = preview?;
            let mut acc = [0.0; 3];
            let mut cnt = 0usize;
            for (seg, &eid) in prev.edge_segs.iter().zip(&prev.edge_ids) {
                if eid == *edge {
                    acc = add(acc, scale(add(prev.edge_pts[seg[0] as usize], prev.edge_pts[seg[1] as usize]), 0.5));
                    cnt += 1;
                }
            }
            (cnt > 0).then(|| (scale(acc, 1.0 / cnt as f64), iface.frame_axis))
        }
        GeomSelector::CadFace { face, .. } => {
            let prev = preview?;
            let mut area_sum = 0.0;
            let mut cen_acc = [0.0; 3];
            let mut nrm_acc = [0.0; 3];
            for (t, &fid) in prev.tris.iter().zip(&prev.face_ids) {
                if fid == *face {
                    let a = prev.verts[t[0] as usize];
                    let b = prev.verts[t[1] as usize];
                    let c = prev.verts[t[2] as usize];
                    let cr = cross(sub(b, a), sub(c, a));
                    let da = 0.5 * norm(cr);
                    let tri_c = scale(add(add(a, b), c), 1.0 / 3.0);
                    cen_acc = add(cen_acc, scale(tri_c, da));
                    nrm_acc = add(nrm_acc, scale(cr, 0.5));
                    area_sum += da;
                }
            }
            if area_sum > 1e-18 {
                let nlen = norm(nrm_acc);
                let ax = iface.frame_axis.or_else(|| (nlen > 1e-12).then(|| scale(nrm_acc, 1.0 / nlen)));
                Some((scale(cen_acc, 1.0 / area_sum), ax))
            } else {
                None
            }
        }
        GeomSelector::All => preview.map(|p| (p.props.centroid, iface.frame_axis)),
        _ => None,
    }
}

/// Evaluates the fill bounding box `[lo, hi]` and cached evaluation bundle
/// from a component's bound `GeometryAsset`, falling back to `(default_lo, default_hi)` if unbound.
pub(super) fn geom_fill_bounds(
    project: &Project,
    comp: &crate::model::Component,
    case: usize,
    default_lo: [f64; 3],
    default_hi: [f64; 3],
) -> Result<([f64; 3], [f64; 3], Option<Arc<crate::geom::eval::EvalOutcome>>), String> {
    let Some(gr) = &comp.geom else {
        return Ok((default_lo, default_hi, None));
    };
    let asset = project
        .geometry(gr.asset_id)
        .ok_or_else(|| format!("{}: references missing Geometry Asset #{}", comp.name, gr.asset_id))?;
    let env = crate::geom::eval::case_env(&project.cases, case);
    let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &outcome.preview.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo[0].is_finite() {
        for (_, s) in &outcome.regions_3d {
            let bb = s.bbox();
            if bb.is_valid() {
                for k in 0..3 {
                    lo[k] = lo[k].min(bb.lo[k]);
                    hi[k] = hi[k].max(bb.hi[k]);
                }
            }
        }
    }
    if !lo[0].is_finite() {
        lo = default_lo;
        hi = default_hi;
    }
    Ok((lo, hi, Some(outcome)))
}

pub(super) fn filter_centers_by_geom(centers: &mut Vec<[f64; 3]>, regions: &[(u32, crate::fe::geom::Solid)]) {
    if !regions.is_empty() {
        centers.retain(|&pt| regions.iter().any(|(_, s)| s.sdf(pt) <= 0.0));
    }
}

/// Generates non-overlapping sphere centers (radius `r`) for a `particle_cloud` strictly inside
/// its bound geometry (or fallback axis-aligned box `[lo, hi]`), up to `max_n` particles.
///
/// For a single oriented box, the lattice is generated in the box's local frame and transformed
/// into world coordinates so the particle cloud matches the box's tilt and every sphere stays
/// completely inside `[-h, +h]`. For general 3D solids, candidate centers inside `[lo + r, hi - r]`
/// are filtered with `sdf(pt) <= -r` so spheres do not protrude past the geometry bounds.
pub fn particle_cloud_centers(
    lo: [f64; 3],
    hi: [f64; 3],
    regions: &[(u32, crate::fe::geom::Solid)],
    r: f64,
    max_n: usize,
    seed: u64,
) -> Vec<[f64; 3]> {
    if max_n == 0 || !(r > 0.0) {
        return vec![];
    }
    let h_step = 2.1 * r;
    let jit = 0.03 * r;
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    };
    let mut fill_local = |b_lo: [f64; 3], b_hi: [f64; 3], limit: usize| -> Vec<[f64; 3]> {
        let mut starts = [0.0; 3];
        let mut counts = [0usize; 3];
        for k in 0..3 {
            let span = b_hi[k] - b_lo[k] - 2.0 * r;
            if span < -1e-9 {
                return vec![];
            }
            let span = span.max(0.0);
            let c = (span / h_step).floor() as usize + 1;
            let used = (c - 1) as f64 * h_step;
            starts[k] = b_lo[k] + r + 0.5 * (span - used);
            counts[k] = c;
        }
        let cap = counts[0].saturating_mul(counts[1]).saturating_mul(counts[2]).min(limit);
        let mut out = Vec::with_capacity(cap);
        for iz in 0..counts[2] {
            for iy in 0..counts[1] {
                for ix in 0..counts[0] {
                    if out.len() >= limit {
                        return out;
                    }
                    let px = (starts[0] + ix as f64 * h_step + jit * rnd()).clamp(b_lo[0] + r, b_hi[0] - r);
                    let py = (starts[1] + iy as f64 * h_step + jit * rnd()).clamp(b_lo[1] + r, b_hi[1] - r);
                    let pz = (starts[2] + iz as f64 * h_step).clamp(b_lo[2] + r, b_hi[2] - r);
                    out.push([px, py, pz]);
                }
            }
        }
        out
    };

    if regions.len() == 1
        && let Some((center, half, rot_w2l)) = regions[0].1.single_oriented_box()
    {
        let local_pts = fill_local([-half[0], -half[1], -half[2]], half, max_n);
        return local_pts
            .into_iter()
            .map(|q| crate::fe::geom::add(center, crate::fe::geom::mat_t_vec(rot_w2l, q)))
            .collect();
    }

    if !regions.is_empty() {
        let candidates = fill_local(lo, hi, usize::MAX);
        return candidates
            .into_iter()
            .filter(|&pt| regions.iter().any(|(_, s)| s.sdf(pt) <= -r + 1e-9))
            .take(max_n)
            .collect();
    }

    fill_local(lo, hi, max_n)
}

/// Sphere centers of a granular bed: a lattice of spacing 2.02 r filling the box [lo, hi] layer
/// by layer from the bottom (at most `layers` layers, 0 = no limit), with small deterministic
/// random offsets (as Chrono's utils::Generator) so the spheres do not stack symmetrically.
pub fn granular_centers(lo: [f64; 3], hi: [f64; 3], r: f64, layers: usize, seed: u64) -> Vec<[f64; 3]> {
    let d = 2.02 * r;
    let count = |a: f64, b: f64| if b - a >= 2.0 * r { ((b - a - 2.0 * r) / d).floor() as usize + 1 } else { 0 };
    let (nx, ny) = (count(lo[0], hi[0]), count(lo[1], hi[1]));
    let mut nz = count(lo[2], hi[2]);
    if layers > 0 {
        nz = nz.min(layers);
    }
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    };
    let mut out = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let jit = 0.005 * r;
                out.push([
                    lo[0] + r + i as f64 * d + jit * rnd(),
                    lo[1] + r + j as f64 * d + jit * rnd(),
                    lo[2] + r + k as f64 * d,
                ]);
            }
        }
    }
    out
}

/// Kinds of components a Chrono::Multicore system handles (rigid bodies, contact, kinematic
/// joints, speed motors, probes).
const MULTICORE_KINDS: &[&str] = &[
    "ground",
    "floor",
    "heightfield",
    "body",
    "granular",
    "fixed_joint",
    "revolute",
    "spherical",
    "prismatic",
    "cylindrical",
    "universal",
    "motor_rot",
    "motor_lin",
    "point_probe",
    "relative_probe",
    "energy_probe",
];

/// Whether any joint of the project has its limits (end stops) switched on.
pub fn has_joint_limits(project: &Project) -> bool {
    project.components.iter().any(joint_limited)
}

/// Why the transient study must use the linearized Euler rule, if it must: one-sided constraints
/// (joint end stops, non-smooth NSC contacts). The Newton integrators (Euler implicit, HHT, Newmark)
/// iterate on multiplier increments, whose sign says nothing about a one-sided constraint: NSC
/// contacts then pull or explode.
pub fn needs_linearized_euler(project: &Project) -> Option<&'static str> {
    if has_joint_limits(project) {
        return Some("joint limits");
    }
    if project.study.contact_method == crate::model::ContactMethod::Nsc
        && project.components.iter().any(crate::scope::has_contact)
    {
        return Some("NSC contact");
    }
    // Wheeled vehicles are not in this list: Chrono::Vehicle couples engine, transmission and driveline
    // by overwriting shaft speeds (ChShaft::SetPosDt) before every step, and the Newton integrators
    // (Euler implicit, HHT, Newmark) remove that mismatch on constraints without a position residual
    // (ChShaftsGearbox, ChShaftBodyRotation) with the velocity prediction at the start of each step.
    // Tracked vehicles: HHT integrates them with the iterative solver of their track contacts (each HHT
    // step starts its Newton iteration from zero multipliers, so the inexact solutions do not accumulate),
    // about eight times slower than the linearized rule. Euler implicit (Newton) and Newmark still diverge
    // on the track contacts (M113: not-a-number within 0.1 s) and stay on the linearized rule.
    if project.study.integrator != crate::model::Integrator::Hht
        && project.components.iter().any(|c| c.kind == "vehicle_tracked")
    {
        return Some("a tracked vehicle (Euler implicit and Newmark diverge on the track contacts; HHT works)");
    }
    // Electrostatics parts with conduction are first-order in time (C_r dV/dt + C V = I): the second-order
    // integrators HHT and Newmark do not apply to them
    if matches!(project.study.integrator, crate::model::Integrator::Hht | crate::model::Integrator::Newmark)
        && project.components.iter().any(|c| {
            c.kind == "fe_solid"
                && matches!(c.params.get("physics"), Some(crate::model::Value::Choice(s)) if s.contains("electro"))
        })
    {
        return Some("electrostatics parts (first-order field equation)");
    }
    // Implicit bond-based peridynamics: its compliant bond constraints assume one solve per step for the
    // total impulses with c = 1/h (Chrono ChMatterPeriBBimplicit); the Newton integrators make the bonds rigid
    if project.components.iter().any(|c| {
        c.kind == "peri_solid"
            && matches!(c.params.get("material"), Some(crate::model::Value::Choice(s)) if s == PERI_MATERIALS[1])
    }) {
        return Some("implicit bond-based peridynamics (its compliant bonds assume one linearized solve per step)");
    }
    // Matrix-free peridynamics (explicit bond-based, state-based linear elastic, springs, liquid):
    // none of these models assemble K/R tangent stiffness matrices, so multi-iteration EulerImplicit
    // reduces to undamped Picard iteration with contraction factor (h·ω_max)², which diverges for
    // h·ω_max > 1 even inside the single-step CFL bound h·ω_max < 2.
    if project.study.integrator == crate::model::Integrator::EulerImplicit
        && project.components.iter().any(|c| {
            c.kind == "peri_solid"
                && !matches!(c.params.get("material"), Some(crate::model::Value::Choice(s)) if s == PERI_MATERIALS[1])
        })
    {
        return Some(
            "matrix-free peridynamics (no tangent stiffness matrix; Euler implicit Picard iteration diverges)",
        );
    }
    None
}

fn joint_limited(c: &crate::model::Component) -> bool {
    c.kind == "clearance_joint"
        || (matches!(c.kind.as_str(), "revolute" | "prismatic")
            && matches!(c.params.get("limits"), Some(crate::model::Value::Bool(true))))
}

/// Whether the project can run on a Chrono::Multicore system: Ok(number of colliding bodies) or
/// the reason it cannot.
pub fn multicore_compatible(project: &Project) -> Result<usize, String> {
    if project.study.kind != crate::model::StudyKind::Transient {
        return Err("Chrono::Multicore only integrates transient studies".into());
    }
    let mut colliders = 0usize;
    for c in &project.components {
        if !MULTICORE_KINDS.contains(&c.kind.as_str()) {
            let n = library::def(&c.kind).map(|d| d.name).unwrap_or(c.kind.as_str());
            return Err(format!(
                "{} ({n}) is not supported by Chrono::Multicore (rigid bodies, contact, kinematic joints and speed motors only)",
                c.name
            ));
        }
        let choice = |k: &str| match c.params.get(k) {
            Some(crate::model::Value::Choice(s)) => s.clone(),
            _ => library::def(&c.kind).and_then(|d| d.param(k)).map(|p| p.default.display()).unwrap_or_default(),
        };
        if matches!(c.kind.as_str(), "motor_rot" | "motor_lin") && choice("mode") != "Speed" {
            return Err(format!("{}: Chrono::Multicore drives motors in speed mode only", c.name));
        }
        if joint_limited(c) {
            return Err(format!("{}: Chrono::Multicore does not enforce joint limits", c.name));
        }
        match c.kind.as_str() {
            "floor" | "heightfield" => colliders += 1,
            "body" if matches!(c.params.get("collide"), Some(crate::model::Value::Bool(true))) => colliders += 1,
            "granular" => {
                let num = |k: &str, d: f64| match c.params.get(k) {
                    Some(crate::model::Value::Num(v)) => *v,
                    _ => d,
                };
                let layers = match c.params.get("layers") {
                    Some(crate::model::Value::Int(i)) => (*i).max(0) as usize,
                    _ => 8,
                };
                let (lo, hi, outcome) = geom_fill_bounds(project, c, 0, [-0.2, -0.2, 0.0], [0.2, 0.2, 0.4])
                    .unwrap_or(([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], None));
                let mut centers = granular_centers(lo, hi, num("radius", 0.02), layers, 1);
                if let Some(ref o) = outcome {
                    filter_centers_by_geom(&mut centers, &o.regions_3d);
                }
                colliders += centers.len();
            }
            _ => {}
        }
    }
    Ok(colliders)
}

/// Minimum number of colliding bodies for which `MulticoreMode::Auto` picks Chrono::Multicore.
pub const MULTICORE_AUTO_BODIES: usize = 64;

/// Whether a project requires a live Chrono C++ system (`Sim::new_ex`).
///
/// Conservative allowlist: returns `false` only when the study kind does not require a Chrono
/// mechanical/eigen/buckling/arc-length solve, every component belongs to a verified non-Chrono
/// subsystem (circuits, lumped thermal/DELPHI/S2S, control/PLC/life, gas, hydraulics,
/// refrigeration, magnetics, acoustics/WBM, thermal ROM, pure CFD/SPH/MPM, or standalone
/// analyses), and no connection couples a mechanical, shaft, or vehicle interface.
pub fn needs_chrono(project: &Project) -> bool {
    use crate::model::{StaticContinuation, StudyKind};
    match project.study.kind {
        StudyKind::Modal | StudyKind::Buckling | StudyKind::RandomVibration => return true,
        StudyKind::Static if project.study.static_continuation == StaticContinuation::ArcLength => return true,
        _ => {}
    }
    if project.components.is_empty() {
        return false;
    }
    let is_non_chrono_kind = |k: &str| -> bool {
        crate::circuit::is_circuit(k)
            || (crate::thermal_net::is_thermal(k) && k != "th_pump")
            || crate::delphi_dc::is_delphi(k)
            || crate::radiation::is_s2s(k)
            || crate::control::is_control(k)
            || crate::control_blocks::is_block_kind(k)
            || crate::plc::is_plc(k)
            || crate::life::is_life(k)
            || crate::rotordyn::is_rotordyn(k)
            || crate::gas::is_gas(k)
            || crate::hyd::is_hyd(k)
            || crate::refrig::is_refrig(k)
            || crate::mag::is_magnetic(k)
            || crate::wbm_link::is_wbm(k)
            || crate::wbm_link::is_acoustic(k)
            || crate::acoustics1d::is_acoustics1d(k)
            || crate::pde::vibroacoustic_cavity::is_cavity(k)
            || crate::rom::couple::is_rom_thermal(k)
            || crate::chem::is_chem(k)
            || crate::cfd::is_cfd(k)
            || crate::sph::is_sph(k)
            || crate::mpm::is_mpm(k)
            || crate::pde::field2d::is_pde(k)
            || crate::pde::fvm::model::is_fvm(k)
            || crate::pde::fvm::twofluid_model::is_twofluid(k)
            || crate::pde::solid::model::is_solid(k)
            || crate::pde::rf_topopt_comps::is_rf_topopt(k)
            || crate::rf::is_rf(k)
            || crate::topopt::comps::is_topopt_comp(k)
            || crate::electrochem::comps::is_echem(k)
            || crate::mhd::comps::is_mhd(k)
            || crate::soft::cavity_link::is_soft(k)
            || crate::am::is_am(k)
    };
    for c in &project.components {
        if c.sub.is_some() || !is_non_chrono_kind(&c.kind) {
            return true;
        }
    }
    // Even if every component belongs to a non-Chrono family, wiring two shaft/mech/vehicle
    // interfaces together (e.g. `el_dc_motor:shaft` <-> `hyd_pump:shaft` without an explicit
    // `shaft` component) causes assembly to create an implicit Chrono `ChShaft` or frame.
    let mut iface_domain: HashMap<(u32, String), Domain> = HashMap::new();
    for c in &project.components {
        for p in library::interfaces_of(c) {
            iface_domain.insert((c.id, p.name), p.domain);
        }
    }
    for con in &project.connections {
        let da = iface_domain.get(&(con.a.comp, con.a.interface.clone()));
        let db = iface_domain.get(&(con.b.comp, con.b.interface.clone()));
        if matches!(da, Some(Domain::Mech | Domain::Shaft | Domain::Vehicle))
            || matches!(db, Some(Domain::Mech | Domain::Shaft | Domain::Vehicle))
        {
            return true;
        }
    }
    false
}

/// Whether the project runs on a Chrono::Multicore system (study setting, compatibility, build).
pub fn use_multicore(project: &Project) -> bool {
    use crate::model::MulticoreMode;
    if project.study.multicore == MulticoreMode::Off || !needs_chrono(project) {
        return false;
    }
    if !crate::chrono::multicore_available() {
        return false;
    }
    match (project.study.multicore, multicore_compatible(project)) {
        (MulticoreMode::Off, _) | (_, Err(_)) => false,
        (MulticoreMode::On, Ok(_)) => true,
        (MulticoreMode::Auto, Ok(n)) => n >= MULTICORE_AUTO_BODIES,
    }
}

/// True when curved collision shapes can touch the boxes of the model (a collide-enabled body that is not a box, FE contact
/// surfaces, particles, vehicles): slender boxes then collide as compounds of short segments (single-precision GJK against
/// curved shapes loses accuracy on long shapes; box-box contact is exact at any aspect ratio and needs no split).
pub(super) fn curved_contacts(project: &Project, case: usize) -> bool {
    project.components.iter().any(|c| match c.kind.as_str() {
        "heightfield" => true,
        "body" => {
            let on = matches!(c.params.get("collide"), Some(Value::Bool(true)));
            let builtin_curved =
                matches!(c.params.get("shape"), Some(Value::Choice(s)) if matches!(s.as_str(), "Capsule" | "Cone"));
            on && (builtin_curved || (c.geom.is_some() && !is_single_origin_box(project, c, case)))
        }
        "particle_cloud" | "granular" | "peri_solid" => true,
        k if crate::vehicle::is_vehicle(k) => true,
        k if crate::library::is_kind_family(k, "fe") => {
            matches!(c.params.get("contact"), Some(Value::Choice(s)) if s != "None")
        }
        _ => false,
    })
}

/// Returns `true` when `c`'s string attribute `key` (or any case value of its `[param]`
/// choice reference) satisfies `pred`.
fn attr_matches_str(
    project: &Project,
    c: &crate::model::Component,
    key: &str,
    pred: impl Fn(&str) -> bool,
) -> bool {
    match c.params.get(key) {
        Some(Value::Choice(s) | Value::Text(s)) => pred(s),
        Some(Value::Param(pname)) => project
            .cases
            .choice_params
            .iter()
            .find(|p| p.name == *pname)
            .is_some_and(|p| p.values.iter().any(|v| pred(v))),
        _ => false,
    }
}

/// Returns `true` when `c` configures deformable Soil Contact Model (SCM) terrain.
fn is_scm_terrain_comp(project: &Project, c: &crate::model::Component) -> bool {
    attr_matches_str(project, c, "type", |s| {
        let low = s.to_ascii_lowercase();
        low.contains("scm") || low.contains("deformable")
    })
}

/// Returns `true` when a tire model choice or Chrono tire JSON path selects an FE tire
/// (ANCF shell, Reissner shell, or corotational FEA).
fn is_fe_tire_str(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains("ancf") || low.contains("reissner") || low.contains("fea")
}

/// Returns `true` when a vehicle or tire component selects a finite-element deformable tire.
fn is_fe_tire_comp(project: &Project, c: &crate::model::Component) -> bool {
    match c.kind.as_str() {
        "fe_tire" => true,
        "vehicle_wheeled" => attr_matches_str(project, c, "tire", is_fe_tire_str),
        "vehicle_json" => attr_matches_str(project, c, "tire_file", is_fe_tire_str),
        "veh_tire" => attr_matches_str(project, c, "file", is_fe_tire_str),
        _ => false,
    }
}

/// Selects Chrono's OpenMP thread count from estimated mechanical complexity and the active case
/// [`crate::run::thread_budget`], eliminating OpenMP fork-join barrier thrash on small rigid/shaft
/// systems while never oversubscribing outer-parallel studies (multi-case, Opt, MC).
///
/// * Explicit `project.study.threads > 0` always overrides automatic sizing (capped to `budget`).
/// * Automatic sizing (`project.study.threads == 0`) is additionally capped to
///   [`crate::exec::performance_cores`] so efficiency cores do not stall OpenMP barriers.
/// * Chrono::Multicore uses one thread per 250 colliding bodies in `2..=8` (capped to `auto_cap`).
/// * Standard Chrono systems with FEA, peridynamics, DEM clouds, SCM deformable soil terrain, or
///   FE tires (ANCF / Reissner / corotational) receive full `auto_cap` threads; lighter rigid/shaft
///   systems scale with body/DOF complexity:
///   - `n_bodies < 8 && est_dofs < 60`: 1 thread;
///   - `est_dofs < 250`: `auto_cap.min(2)` threads;
///   - otherwise: full `auto_cap`.
fn estimate_fe_elem_count(project: &Project, c: &crate::model::Component) -> usize {
    use crate::geom::{BoolOpOrMod, GeomOp, MeshPreset, eval_v3};
    if let Some(gr) = &c.geom
        && let Some(asset) = project.geometry(gr.asset_id)
        && let Some(ms) = &asset.mesh_spec
    {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut any = false;
        let mut add_box = |bmin: [f64; 3], bmax: [f64; 3]| {
            any = true;
            for k in 0..3 {
                lo[k] = lo[k].min(bmin[k]);
                hi[k] = hi[k].max(bmax[k]);
            }
        };
        let env = crate::geom::ParamEnv::default();
        for feat in asset.features.iter().filter(|f| f.enabled) {
            if matches!(feat.op, BoolOpOrMod::Subtract) {
                continue;
            }
            match &feat.shape {
                GeomOp::Box { center, size, rot_deg } => {
                    if let (Ok(cc), Ok(s)) = (eval_v3(center, &env, "m"), eval_v3(size, &env, "m")) {
                        let rot = eval_v3(rot_deg, &env, "deg").unwrap_or([0.0; 3]);
                        if rot.iter().any(|a| a.abs() > 1e-6) {
                            let r = 0.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                            add_box([cc[0] - r, cc[1] - r, cc[2] - r], [cc[0] + r, cc[1] + r, cc[2] + r]);
                        } else {
                            add_box(
                                [cc[0] - 0.5 * s[0].abs(), cc[1] - 0.5 * s[1].abs(), cc[2] - 0.5 * s[2].abs()],
                                [cc[0] + 0.5 * s[0].abs(), cc[1] + 0.5 * s[1].abs(), cc[2] + 0.5 * s[2].abs()],
                            );
                        }
                    }
                }
                GeomOp::Sphere { center, radius } => {
                    if let (Ok(cc), Ok(r)) = (eval_v3(center, &env, "m"), radius.eval_unit(&env, "m")) {
                        let r = r.abs();
                        add_box([cc[0] - r, cc[1] - r, cc[2] - r], [cc[0] + r, cc[1] + r, cc[2] + r]);
                    }
                }
                GeomOp::Cylinder { a, b, radius } => {
                    if let (Ok(pa), Ok(pb), Ok(r)) =
                        (eval_v3(a, &env, "m"), eval_v3(b, &env, "m"), radius.eval_unit(&env, "m"))
                    {
                        let r = r.abs();
                        add_box(
                            [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                            [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                        );
                    }
                }
                _ => {
                    // Complex CAD/extrude/revolve geometry: conservatively treat as medium-large mesh.
                    return 600;
                }
            }
        }
        if any {
            let size = [
                (hi[0] - lo[0]).abs().max(1e-3),
                (hi[1] - lo[1]).abs().max(1e-3),
                (hi[2] - lo[2]).abs().max(1e-3),
            ];
            let lmax = size[0].max(size[1]).max(size[2]).max(1e-3);
            let h = match ms.preset {
                Some(MeshPreset::VeryCoarse) => lmax / 10.0,
                Some(MeshPreset::Coarse) => lmax / 16.0,
                Some(MeshPreset::Medium) => lmax / 24.0,
                Some(MeshPreset::Fine) => lmax / 36.0,
                Some(MeshPreset::VeryFine) => lmax / 52.0,
                None => ms.size.max(1e-4),
            };
            return match c.kind.as_str() {
                "fe_solid" => {
                    let vol = (size[0] * size[1] * size[2]).max(1e-9);
                    let is_hex = matches!(
                        c.params.get("element"),
                        Some(crate::model::Value::Choice(s)) if s.contains("Hexa")
                    );
                    let raw = if is_hex { vol / (h * h * h) } else { vol / (0.118 * h * h * h) };
                    raw.clamp(4.0, 2.0e6) as usize
                }
                "fe_shell" => {
                    let mut dims = size;
                    dims.sort_by(|a, b| b.total_cmp(a));
                    ((dims[0] * dims[1]).max(1e-6) / (h * h)).clamp(4.0, 5.0e5) as usize
                }
                "fe_line" => {
                    let len = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt().max(1e-3);
                    (len / h).clamp(1.0, 1.0e5) as usize
                }
                _ => 0,
            };
        }
    }
    // Non-asset FE components: inspect explicit mesh count attributes when available.
    let get_u = |k: &str| match c.params.get(k) {
        Some(crate::model::Value::Int(v)) if *v > 0 => Some(*v as usize),
        Some(crate::model::Value::Num(v)) if v.is_finite() && *v > 0.0 => Some((*v).round() as usize),
        _ => None,
    };
    if let (Some(nx), Some(ny)) = (get_u("nx"), get_u("ny")) {
        let nz = get_u("nz").unwrap_or(1);
        return nx.saturating_mul(ny).saturating_mul(nz);
    }
    if let Some(n) = get_u("n_elems").or_else(|| get_u("n")) {
        return n;
    }
    match c.kind.as_str() {
        "fe_line" => 16,
        "fe_shell" => 120,
        _ => 400,
    }
}

pub(super) fn auto_chrono_threads(project: &Project, multicore: bool, budget: usize) -> usize {
    let budget = budget.max(1);
    if project.study.threads > 0 {
        return project.study.threads.min(budget).max(1);
    }
    if let Some(env_n) = omp_env::value("OMP_THREADS")
        .or_else(|| std::env::var("OMP_NUM_THREADS").ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return env_n.min(budget).max(1);
    }
    let hw_cap = crate::exec::hardware_settings().default_threads;
    if hw_cap > 0 {
        return hw_cap.min(budget).max(1);
    }
    let p_cores = crate::exec::performance_cores().max(1);
    let auto_cap = budget.min(p_cores).max(1);
    if multicore {
        return (multicore_compatible(project).unwrap_or(0) / 250).clamp(2, 8).min(auto_cap).max(1);
    }
    let mut has_fe = false;
    let mut fe_elems: usize = 0;
    let mut has_dem = false;
    let mut has_scm = false;
    let mut has_fe_tire = false;
    let mut n_bodies: usize = 0;
    let mut est_dofs: usize = 0;
    for c in &project.components {
        if c.sub.is_some() {
            est_dofs = est_dofs.saturating_add(250);
            continue;
        }
        let k = c.kind.as_str();
        if crate::library::is_kind_family(k, "fe") || k == "peri_solid" {
            has_fe = true;
            if k == "peri_solid" {
                fe_elems = fe_elems.saturating_add(2_000);
            } else {
                fe_elems = fe_elems.saturating_add(estimate_fe_elem_count(project, c));
            }
        } else if matches!(k, "granular" | "particle_cloud") {
            has_dem = true;
        } else if k == "vehicle_terrain" || k == "veh_terrain" || k.starts_with("scm_") {
            if k.starts_with("scm_") || is_scm_terrain_comp(project, c) {
                has_scm = true;
            }
        } else if k == "veh_tire" || k == "fe_tire" {
            if is_fe_tire_comp(project, c) {
                has_fe_tire = true;
            }
        } else if k == "vehicle_tracked" {
            n_bodies = n_bodies.saturating_add(120);
            est_dofs = est_dofs.saturating_add(720);
        } else if crate::vehicle::is_vehicle(k) {
            n_bodies = n_bodies.saturating_add(24);
            est_dofs = est_dofs.saturating_add(144);
            if is_fe_tire_comp(project, c) {
                has_fe_tire = true;
            }
        } else if matches!(k, "body" | "hydro_body") {
            n_bodies = n_bodies.saturating_add(1);
            est_dofs = est_dofs.saturating_add(6);
        } else if k == "shaft" {
            est_dofs = est_dofs.saturating_add(1);
        }
    }
    if has_dem || has_scm || has_fe_tire {
        return auto_cap;
    }
    if has_fe {
        let fe_t = if fe_elems < 120 {
            1
        } else if fe_elems < 600 {
            3.min(p_cores)
        } else if fe_elems < 2_000 {
            6.min(p_cores)
        } else {
            p_cores
        };
        return fe_t.min(auto_cap).max(1);
    }
    if n_bodies < 8 && est_dofs < 60 {
        1
    } else if est_dofs < 250 {
        auto_cap.min(2).max(1)
    } else {
        auto_cap
    }
}

/// Returns the linear solver recommended for a real-time fast run of `project`.
///
/// Selects [`LinearSolver::PardisoMkl`] (backed by Apple Accelerate `LDL^T`/`LU` on macOS) when
/// available and when `project` contains at least one FEA part (`fe_line`, `fe_shell`, `fe_solid`),
/// uses a default direct solver (`SparseLU` or `SparseQR`), has no active topopt, and requires no
/// VI / NSC contact solver (`clutch`, `brake`, `freewheel`, `peri_solid`, or NSC contact).
/// Otherwise preserves `project.study.effective_solver()`.
pub fn recommended_rt_fe_solver(project: &Project) -> LinearSolver {
    let base = project.study.effective_solver();
    if !LinearSolver::PardisoMkl.available()
        || crate::topopt::map_extract::has_any_topopt_comp(project)
        || !matches!(base, LinearSolver::SparseLU | LinearSolver::SparseQR)
    {
        return base;
    }
    let has_fe = project.components.iter().any(|c| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid"));
    if !has_fe {
        return base;
    }
    let has_vi =
        project.components.iter().any(|c| matches!(c.kind.as_str(), "clutch" | "brake" | "freewheel" | "peri_solid"));
    let has_nsc_contact =
        project.study.contact_method == ContactMethod::Nsc && project.components.iter().any(crate::scope::has_contact);
    if has_vi || has_nsc_contact { base } else { LinearSolver::PardisoMkl }
}

/// Returns `true` if `project` contains any linear 6-DOF structural beam/shell FE part
/// (`fe_line` or `fe_shell`, element code `0..=3 | 20`) with a bound Geometry Asset and at least
/// one interface connection that is currently unreduced (`reduce == false`), contact-free, and
/// non-plastic — meaning Craig-Bampton modal reduction is safe to enable in real-time fast profiles.
pub fn has_unreduced_linear_fea(project: &Project) -> bool {
    for comp in &project.components {
        if !matches!(comp.kind.as_str(), "fe_line" | "fe_shell") || comp.geom.is_none() {
            continue;
        }
        let connected = project.connections.iter().any(|c| c.a.comp == comp.id || c.b.comp == comp.id);
        if !connected {
            continue;
        }
        let p = P { comp, project, case: 0 };
        if matches!(p.get_opt("reduce"), Some(Value::Bool(true))) {
            continue;
        }
        if matches!(p.get_opt("contact"), Some(Value::Choice(ref s)) if s != "None" && !s.is_empty()) {
            continue;
        }
        let Some(Value::Choice(elem_label)) = p.get_opt("element") else {
            continue;
        };
        let Some(info) = fe::elem_info(&elem_label) else {
            continue;
        };
        if !matches!(info.code, 0..=3 | 20) {
            continue;
        }
        if comp.kind == "fe_line" {
            if matches!(p.get_opt("plastic"), Some(Value::Bool(true))) {
                continue;
            }
            if matches!(p.get_opt("vel"), Some(Value::Vec3(v)) if v != [0.0; 3]) {
                continue;
            }
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_chrono_threads_respects_small_model_scm_fe_tire_and_budget() {
        let pcores = crate::exec::performance_cores().max(1);
        let budget = 64usize;
        let expected_heavy = budget.min(pcores);

        // Small rigid mechanism stays at 1 thread even with a large sweep budget (B8).
        let mut small = Project::default();
        small.study.threads = 0;
        small.add("body", [0.0, 0.0]);
        assert_eq!(auto_chrono_threads(&small, false, 4), 1);
        assert_eq!(auto_chrono_threads(&small, false, budget), 1);

        // Explicit study.threads > 0 is respected and clamped by active budget.
        small.study.threads = 6;
        assert_eq!(auto_chrono_threads(&small, false, 4), 4);
        assert_eq!(auto_chrono_threads(&small, false, 8), 6);

        // Rigid-ground wheeled vehicle with TMeasy tires remains capped at 2 threads.
        let mut rigid_veh = Project::default();
        rigid_veh.study.threads = 0;
        let v = rigid_veh.add("vehicle_wheeled", [0.0, 0.0]);
        rigid_veh.set(v, "tire", Value::Choice("TMeasy".into()));
        let t = rigid_veh.add("vehicle_terrain", [100.0, 0.0]);
        rigid_veh.set(t, "type", Value::Choice("Flat rigid".into()));
        assert_eq!(auto_chrono_threads(&rigid_veh, false, budget), expected_heavy.min(2));

        // SCM deformable soil scales to FE-class thread budget capped by performance_cores (B10).
        let mut scm_veh = Project::default();
        scm_veh.study.threads = 0;
        scm_veh.add("vehicle_wheeled", [0.0, 0.0]);
        let st = scm_veh.add("vehicle_terrain", [100.0, 0.0]);
        scm_veh.set(st, "type", Value::Choice("SCM deformable soil".into()));
        assert_eq!(auto_chrono_threads(&scm_veh, false, budget), expected_heavy);
        assert_eq!(auto_chrono_threads(&scm_veh, false, 3), 3.min(pcores));

        // FE tires (ANCF, Reissner) scale to FE-class thread budget (B10).
        for tire in ["ANCF shell", "Reissner shell"] {
            let mut fe_veh = Project::default();
            fe_veh.study.threads = 0;
            let vid = fe_veh.add("vehicle_wheeled", [0.0, 0.0]);
            fe_veh.set(vid, "tire", Value::Choice(tire.into()));
            assert_eq!(
                auto_chrono_threads(&fe_veh, false, budget),
                expected_heavy,
                "tire={tire} should scale to performance_cores().min(budget)"
            );
        }

        // Assembled vehicle `veh_tire` and JSON vehicle `vehicle_json` with ANCF JSON also scale.
        let mut custom_veh = Project::default();
        custom_veh.study.threads = 0;
        custom_veh.add("vehicle_custom", [0.0, 0.0]);
        let tid = custom_veh.add("veh_tire", [100.0, 0.0]);
        custom_veh.set(tid, "file", Value::Text("hmmwv/tire/HMMWV_ANCFTire.json".into()));
        assert_eq!(auto_chrono_threads(&custom_veh, false, budget), expected_heavy);
    }
}

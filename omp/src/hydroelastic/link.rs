//! Runtime of `hydroelastic_contact` components: builds analytical or voxelized `HydroSdf`
//! representations and surface quadrature meshes at assembly, attaches shared local-frame
//! 6-DOF Chrono `body_load` accumulators, evaluates surface-patch pressure quadrature before
//! every Chrono substep, and publishes result channels via [`Probe::Vt`].

use super::contact::{
    BodyKin, HydroContactEval, HydroContactParams, eval_hydroelastic_pair_ex,
};
use super::sdf::{
    HydroSdf, SparseVoxelSdf, SurfaceQuadMesh, add3, norm3, qconj, qrot, sub3, unit3,
};
use super::{CHANNELS, HYDROELASTIC, is_ground_name};
use crate::assemble::{Anchor, Ctx, P, Probe, Target, Visual};
use crate::chrono::Sim;
use crate::model::Project;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{PI, TAU};
use std::sync::{Arc, Mutex};

/// One assembled `hydroelastic_contact` pair.
struct PairItem {
    #[allow(dead_code)]
    name: String,
    body_a: i32,
    body_b: i32,
    /// Dense body index into `HydroelasticRt::body_ids` / `kins` / `accum` (`None` for ground).
    idx_a: Option<usize>,
    idx_b: Option<usize>,
    sdf_a: HydroSdf,
    sdf_b: HydroSdf,
    mesh_a: Option<SurfaceQuadMesh>,
    mesh_b: Option<SurfaceQuadMesh>,
    params: HydroContactParams,
    samples: usize,
    /// First index of this pair's 11 channels in `HydroelasticRt::out`.
    base: usize,
}

/// Pure-Rust runtime for all `hydroelastic_contact` pairs in a model.
pub struct HydroelasticRt {
    pairs: Vec<PairItem>,
    /// Latest per-pair hydroelastic contact evaluation (updated on every `pre_step` / `post_step`).
    last_evals: Vec<HydroContactEval>,
    /// Explicit-coupling stability step limit [s] derived from contact stiffness and body inertia.
    max_stable_dt: Option<f64>,
    /// All distinct non-ground Chrono body ids queried each substep (sorted).
    body_ids: Vec<i32>,
    /// Shared local-frame 6-DOF `body_load` constant function ids `[Fx, Fy, Fz, Tx, Ty, Tz]` aligned with `body_ids`.
    body_loads_dense: Vec<[i32; 6]>,
    /// Persistent body kinematics scratch aligned with `body_ids`.
    kins: Vec<BodyKin>,
    scratch_kins: Vec<BodyKin>,
    /// Persistent world wrench accumulators `(F_world, T_ref_world)` aligned with `body_ids`.
    accum: Vec<([f64; 3], [f64; 3])>,
    /// Pose/time cache so consecutive `post_step` -> `pre_step` at identical state avoids re-evaluation.
    cache_valid: bool,
    cache_time: f64,
    cache_loads_pushed: bool,
    /// Held channel values across all contact pairs.
    out: Vec<f64>,
    /// Shared output buffer read by [`Probe::Vt`] result channels.
    pub buf: Arc<Mutex<Vec<f64>>>,
}

/// Resolves a component name to its Chrono body handle (`-1` for `"ground"`).
fn resolve_body_name(
    cx: &Ctx,
    project: &Project,
    targets: &HashMap<(u32, String), Target>,
    name: &str,
) -> Result<i32, String> {
    if is_ground_name(name) {
        return Ok(-1);
    }
    let trimmed = name.trim();
    if let Some(comp) = project.components.iter().find(|o| o.name == trimmed) {
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "frame".to_string())) {
            return Ok(*id);
        }
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "chassis".to_string())) {
            return Ok(*id);
        }
        for ((cid, _), t) in targets {
            if *cid == comp.id
                && let Target::Body(id) = t
            {
                return Ok(*id);
            }
        }
        for v in &cx.visuals {
            if let Visual::Body { id, comp: vcomp, .. } = v
                && *vcomp == comp.id
            {
                return Ok(*id);
            }
        }
        return Err(format!("body '{trimmed}' is not a rigid body with a Chrono body handle"));
    }
    for v in &cx.visuals {
        if let Visual::Body { id, name: vname, .. } = v
            && vname == trimmed
        {
            return Ok(*id);
        }
    }
    Err(format!("body '{trimmed}' was not found in the model"))
}

/// Registers a shared local-frame 6-DOF `body_load` set on Chrono body `bid` if not already registered.
fn ensure_body_loads(
    cx: &mut Ctx,
    body_loads: &mut HashMap<i32, [i32; 6]>,
    bid: i32,
) -> Result<(), String> {
    if bid < 0 || body_loads.contains_key(&bid) {
        return Ok(());
    }
    let mut fns = [-1i32; 6];
    for (k, slot) in fns.iter_mut().enumerate() {
        let fid = cx.sim.function(0, &[0.0])?;
        let mut e = [0.0; 3];
        e[k % 3] = 1.0;
        // local = true, point = [0, 0, 0] applies wrench at body reference origin in body ref frame
        cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid)?;
        *slot = fid;
    }
    body_loads.insert(bid, fns);
    Ok(())
}

/// Generates a closed UV ellipsoid surface mesh for `FromGeom` ellipsoid bodies.
fn tessellate_ellipsoid(semi: [f64; 3], n_theta: usize, n_lat: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let nt = n_theta.max(12);
    let nl = n_lat.max(8);
    let mut verts = Vec::with_capacity(2 + (nl - 1) * nt);
    let mut tris = Vec::with_capacity(2 * nl * nt);
    verts.push([0.0, 0.0, -semi[2]]);
    for il in 1..nl {
        let phi = -0.5 * PI + PI * (il as f64) / (nl as f64);
        let (sp, cp) = phi.sin_cos();
        for it in 0..nt {
            let th = TAU * (it as f64) / (nt as f64);
            let (st, ct) = th.sin_cos();
            verts.push([semi[0] * cp * ct, semi[1] * cp * st, semi[2] * sp]);
        }
    }
    let north = verts.len() as u32;
    verts.push([0.0, 0.0, semi[2]]);

    let stride = nt as u32;
    for it in 0..stride {
        let it_n = (it + 1) % stride;
        tris.push([0, 1 + it_n, 1 + it]);
    }
    for il in 0..(nl as u32 - 2) {
        let r0 = 1 + il * stride;
        let r1 = r0 + stride;
        for it in 0..stride {
            let it_n = (it + 1) % stride;
            tris.push([r0 + it, r0 + it_n, r1 + it_n]);
            tris.push([r0 + it, r1 + it_n, r1 + it]);
        }
    }
    let last_ring = 1 + ((nl as u32) - 2) * stride;
    for it in 0..stride {
        let it_n = (it + 1) % stride;
        tris.push([north, last_ring + it, last_ring + it_n]);
    }
    (verts, tris)
}

/// Builds a `HydroSdf` from the Chrono `Visual` geometry attached to `body_id`.
fn sdf_from_geom(
    cx: &mut Ctx,
    project: &Project,
    body_name: &str,
    body_id: i32,
    samples: usize,
) -> Result<HydroSdf, String> {
    if body_id < 0 {
        return Ok(HydroSdf::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        });
    }

    for v in &cx.visuals {
        if let Visual::Body {
            id,
            shape,
            dims,
            offset,
            surf,
            ..
        } = v
            && *id == body_id
        {
            let base_sdf = match *shape {
                0 => HydroSdf::Box {
                    half: [
                        (0.5 * dims[0].abs()).max(1e-6),
                        (0.5 * dims[1].abs()).max(1e-6),
                        (0.5 * dims[2].abs()).max(1e-6),
                    ],
                },
                1 => HydroSdf::Sphere {
                    r: dims[0].abs().max(1e-6),
                },
                2 => {
                    let cyl = HydroSdf::Cylinder {
                        r: dims[0].abs().max(1e-6),
                        half_h: (0.5 * dims[1].abs()).max(1e-6),
                    };
                    let ax = dims[2].round() as i32;
                    if ax == 0 {
                        // Rotate local Z onto X (+90 deg about Y)
                        let s = std::f64::consts::FRAC_1_SQRT_2;
                        HydroSdf::Transformed {
                            inner: Arc::new(cyl),
                            pos: [0.0; 3],
                            quat: [s, 0.0, s, 0.0],
                        }
                    } else if ax == 1 {
                        // Rotate local Z onto Y (-90 deg about X)
                        let s = std::f64::consts::FRAC_1_SQRT_2;
                        HydroSdf::Transformed {
                            inner: Arc::new(cyl),
                            pos: [0.0; 3],
                            quat: [s, -s, 0.0, 0.0],
                        }
                    } else {
                        cyl
                    }
                }
                3 => {
                    let semi = [
                        dims[0].abs().max(1e-6),
                        dims[1].abs().max(1e-6),
                        dims[2].abs().max(1e-6),
                    ];
                    let (ev, et) = tessellate_ellipsoid(semi, samples.max(16), (samples / 2).max(10));
                    let res = (samples * 2).clamp(20, 48);
                    let vg = SparseVoxelSdf::from_tri_mesh(&ev, &et, res, None)?;
                    HydroSdf::VoxelGrid(Arc::new(vg))
                }
                4 | 9 => {
                    let ts = surf.as_ref().ok_or_else(|| {
                        format!(
                            "body '{}' has shape={} (TriSurf) with no surface mesh",
                            body_name.trim(),
                            shape
                        )
                    })?;
                    let res = (samples * 2).clamp(20, 48);
                    let vg = SparseVoxelSdf::from_tri_surf(ts, res, None)?;
                    HydroSdf::VoxelGrid(Arc::new(vg))
                }
                _ => {
                    return Err(format!(
                        "body '{}' has no volumetric geometry for 'FromGeom' (point mass)",
                        body_name.trim()
                    ));
                }
            };

            if norm3(*offset) > 1e-12 {
                return Ok(HydroSdf::Transformed {
                    inner: Arc::new(base_sdf),
                    pos: *offset,
                    quat: [1.0, 0.0, 0.0, 0.0],
                });
            }
            return Ok(base_sdf);
        }
    }

    // Fallback for `floor` components (which emit Visual::Floor instead of Visual::Body when box-shaped)
    if let Some(comp) = project.components.iter().find(|o| o.name == body_name.trim())
        && comp.kind == "floor"
    {
        let s = cx.sim.body_get(body_id);
        let floor_h = cx
            .visuals
            .iter()
            .find_map(|v| match v {
                Visual::Floor { height, .. } => Some(*height),
                _ => None,
            })
            .unwrap_or(0.0);
        return Ok(HydroSdf::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: floor_h - s[2],
        });
    }

    Err(format!(
        "could not infer geometry for '{}' with shape='FromGeom'; select an explicit shape",
        body_name.trim()
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_shape(
    cx: &mut Ctx,
    project: &Project,
    body_name: &str,
    body_id: i32,
    shape: &str,
    dims: [f64; 3],
    plane_offset: f64,
    pitch: f64,
    samples: usize,
) -> Result<HydroSdf, String> {
    match shape {
        "Box" => {
            if dims[0] <= 0.0 || dims[1] <= 0.0 || dims[2] <= 0.0 {
                return Err("Box half-extents dims must all be > 0 m".into());
            }
            Ok(HydroSdf::Box { half: dims })
        }
        "Sphere" => {
            if dims[0] <= 0.0 {
                return Err("Sphere radius dims[0] must be > 0 m".into());
            }
            Ok(HydroSdf::Sphere { r: dims[0] })
        }
        "Cylinder" => {
            if dims[0] <= 0.0 || dims[1] <= 0.0 {
                return Err("Cylinder radius dims[0] and half-height dims[1] must be > 0 m".into());
            }
            Ok(HydroSdf::Cylinder {
                r: dims[0],
                half_h: dims[1],
            })
        }
        "Capsule" => {
            if dims[0] <= 0.0 || dims[1] < 0.0 {
                return Err("Capsule radius dims[0] must be > 0 m and half-height dims[1] >= 0 m".into());
            }
            Ok(HydroSdf::Capsule {
                r: dims[0],
                half_h: dims[1],
            })
        }
        "Plane" => {
            let n = if norm3(dims) > 1e-12 {
                unit3(dims)
            } else {
                [0.0, 0.0, 1.0]
            };
            Ok(HydroSdf::Plane {
                normal: n,
                offset: plane_offset,
            })
        }
        "ThreadedBolt" | "ThreadedNut" => {
            let major_r = dims[0];
            let minor_r = dims[1];
            let length = dims[2];
            if major_r <= 0.0 || minor_r <= 0.0 || major_r <= minor_r {
                return Err(
                    "Threaded screw dims=[major_r, minor_r, length] requires major_r > minor_r > 0 m"
                        .into(),
                );
            }
            if length <= 0.0 || pitch <= 0.0 {
                return Err("Threaded screw length dims[2] and pitch must be > 0 m".into());
            }
            Ok(HydroSdf::ThreadedScrew {
                major_r,
                minor_r,
                pitch,
                length,
                is_internal: shape == "ThreadedNut",
            })
        }
        "FromGeom" => sdf_from_geom(cx, project, body_name, body_id, samples),
        other => Err(format!("unknown hydroelastic shape '{other}'")),
    }
}

/// Reduced inertia $(1/m_a + 1/m_b)^{-1}$ for two series bodies (handles `f64::INFINITY` cleanly).
fn reduced_inertia(a: f64, b: f64) -> f64 {
    let inv = (if a.is_finite() && a > 0.0 { 1.0 / a } else { 0.0 })
        + (if b.is_finite() && b > 0.0 { 1.0 / b } else { 0.0 });
    if inv > 0.0 { 1.0 / inv } else { f64::INFINITY }
}

/// Estimates `(mass [kg], [Ixx, Iyy, Izz] [kg·m²])` of Chrono body `bid` (`(inf, [inf; 3])` for ground or fixed bodies).
fn body_mass_props(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
    bid: i32,
) -> (f64, [f64; 3]) {
    if bid < 0 {
        return (f64::INFINITY, [f64::INFINITY; 3]);
    }
    let comp = project.components.iter().find(|c| {
        targets
            .iter()
            .any(|((cid, _), t)| *cid == c.id && matches!(t, Target::Body(id) if *id == bid))
            || cx
                .visuals
                .iter()
                .any(|v| matches!(v, Visual::Body { id, comp: vcomp, .. } if *id == bid && *vcomp == c.id))
    });
    if let Some(c) = comp
        && (P { comp: c, project, case }).boolean("fixed")
    {
        return (f64::INFINITY, [f64::INFINITY; 3]);
    }
    let mass = cx.sim.body_get_ext(bid)[10];
    if !(mass > 0.0 && mass.is_finite()) {
        return (f64::INFINITY, [f64::INFINITY; 3]);
    }

    if let Some(c) = comp {
        let p = P { comp: c, project, case };
        let mode = p.choice("mass_mode");
        if matches!(mode.as_str(), "Given mass and inertia" | "Given mass, COM and inertia")
            && let Ok(ixx) = p.vec3("inertia")
            && ixx.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return (mass, ixx);
        }
        if mode == "Point mass" {
            return (mass, [1e-3, 1e-3, 1e-3]);
        }
        let shape_choice = p.choice("shape");
        if matches!(shape_choice.as_str(), "Capsule" | "Cone")
            && let (Ok(r), Ok(h)) = (p.num("radius"), p.num("height"))
            && r > 0.0
            && h >= 0.0
        {
            let (i_ax, i_tr) = if shape_choice == "Capsule" {
                (0.45 * mass * r * r, mass * (0.25 * r * r + (h + r) * (h + r) / 12.0))
            } else {
                (0.3 * mass * r * r, mass * (0.15 * r * r + 0.0375 * h * h))
            };
            let diag = match p.choice("axis").as_str() {
                "X" => [i_ax, i_tr, i_tr],
                "Y" => [i_tr, i_ax, i_tr],
                _ => [i_tr, i_tr, i_ax],
            };
            return (mass, diag.map(|v| v.max(1e-6 * mass)));
        }
    }

    for v in &cx.visuals {
        if let Visual::Body { id, shape, dims, surf, .. } = v
            && *id == bid
        {
            let diag = match *shape {
                0 => [
                    (mass / 12.0) * (dims[1] * dims[1] + dims[2] * dims[2]),
                    (mass / 12.0) * (dims[0] * dims[0] + dims[2] * dims[2]),
                    (mass / 12.0) * (dims[0] * dims[0] + dims[1] * dims[1]),
                ],
                1 => [0.4 * mass * dims[0] * dims[0]; 3],
                2 => {
                    let r = dims[0].abs();
                    let l = dims[1].abs();
                    let i_ax = 0.5 * mass * r * r;
                    let i_tr = mass * (0.25 * r * r + l * l / 12.0);
                    match dims[2].round() as i32 {
                        0 => [i_ax, i_tr, i_tr],
                        1 => [i_tr, i_ax, i_tr],
                        _ => [i_tr, i_tr, i_ax],
                    }
                }
                3 => [
                    0.2 * mass * (dims[1] * dims[1] + dims[2] * dims[2]),
                    0.2 * mass * (dims[0] * dims[0] + dims[2] * dims[2]),
                    0.2 * mass * (dims[0] * dims[0] + dims[1] * dims[1]),
                ],
                4 | 9 => {
                    if let Some(ts) = surf.as_ref()
                        && !ts.verts.is_empty()
                    {
                        let mut lo = [f64::INFINITY; 3];
                        let mut hi = [f64::NEG_INFINITY; 3];
                        for q in &ts.verts {
                            for k in 0..3 {
                                lo[k] = lo[k].min(q[k] as f64);
                                hi[k] = hi[k].max(q[k] as f64);
                            }
                        }
                        let e = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
                        [
                            (mass / 12.0) * (e[1] * e[1] + e[2] * e[2]),
                            (mass / 12.0) * (e[0] * e[0] + e[2] * e[2]),
                            (mass / 12.0) * (e[0] * e[0] + e[1] * e[1]),
                        ]
                    } else {
                        [0.4 * mass * dims[0] * dims[0]; 3]
                    }
                }
                _ => [0.01 * mass; 3],
            };
            return (mass, diag.map(|val| val.max(1e-6 * mass)));
        }
    }

    (mass, [0.01 * mass; 3])
}

fn sdf_effective_body_mass(sdf: &HydroSdf, mass: f64, inertia: [f64; 3]) -> f64 {
    if !mass.is_finite() || mass <= 0.0 {
        return f64::INFINITY;
    }
    let mut m_eff = mass;
    if let HydroSdf::Sphere { .. } = sdf {
        return m_eff;
    }
    if let Some((lo, hi)) = sdf.bounds() {
        let hx = lo[0].abs().max(hi[0].abs());
        let hy = lo[1].abs().max(hi[1].abs());
        let hz = lo[2].abs().max(hi[2].abs());
        let rx = hy.max(hz);
        let ry = hx.max(hz);
        let rz = hx.max(hy);
        for (i_k, r_k) in [(inertia[0], rx), (inertia[1], ry), (inertia[2], rz)] {
            if r_k > 1e-6 && i_k.is_finite() && i_k > 0.0 {
                m_eff = m_eff.min(i_k / (r_k * r_k));
            }
        }
    }
    m_eff
}

fn peel_transform(mut sdf: &HydroSdf) -> &HydroSdf {
    while let HydroSdf::Transformed { inner, .. } = sdf {
        sdf = inner.as_ref();
    }
    sdf
}

fn shape_char_area(sdf: &HydroSdf) -> f64 {
    match peel_transform(sdf) {
        HydroSdf::Box { half } => {
            4.0 * (half[0] * half[1]).max(half[1] * half[2]).max(half[2] * half[0])
        }
        HydroSdf::Sphere { r } => 0.25 * PI * r * r,
        HydroSdf::Cylinder { r, half_h } => (PI * r * r).max(2.0 * r * half_h),
        HydroSdf::Capsule { r, half_h } => 0.5 * (PI * r * r).max(2.0 * r * half_h),
        HydroSdf::Plane { .. } => f64::INFINITY,
        HydroSdf::ThreadedScrew { major_r, .. } => PI * major_r * major_r,
        HydroSdf::VoxelGrid(g) => {
            let e = sub3(g.hi, g.lo);
            0.5 * (e[0] * e[1]).max(e[1] * e[2]).max(e[2] * e[0])
        }
        HydroSdf::Transformed { .. } => unreachable!(),
    }
}

fn pair_char_area(sdf_a: &HydroSdf, sdf_b: &HydroSdf) -> f64 {
    if let (
        HydroSdf::ThreadedScrew {
            major_r: ma,
            minor_r: na,
            pitch: pa,
            length: la,
            is_internal: ia,
        },
        HydroSdf::ThreadedScrew {
            major_r: mb,
            minor_r: nb,
            pitch: pb,
            length: lb,
            is_internal: ib,
        },
    ) = (peel_transform(sdf_a), peel_transform(sdf_b))
        && *ia != *ib
    {
        let r_maj = ma.min(*mb);
        let r_min = na.max(*nb);
        if r_maj > r_min {
            let n_turns = (la.min(*lb) / pa.min(*pb)).max(1.0);
            let cos30 = 30.0f64.to_radians().cos();
            return PI * (r_maj * r_maj - r_min * r_min) * n_turns * cos30;
        }
    }
    shape_char_area(sdf_a).min(shape_char_area(sdf_b))
}

/// Builds the hydroelastic contact runtime; returns `Ok(None)` when no `hydroelastic_contact` exists.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
) -> Result<Option<HydroelasticRt>, String> {
    let comps: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| c.kind == HYDROELASTIC)
        .collect();
    if comps.is_empty() {
        return Ok(None);
    }

    let mut pair_specs = Vec::with_capacity(comps.len());
    let mut body_set = BTreeSet::new();
    let mut body_loads = HashMap::new();
    let mut out = Vec::with_capacity(comps.len() * CHANNELS.len());
    let mut reg_channels = Vec::with_capacity(comps.len());
    let mut dt_lim = f64::INFINITY;

    for c in &comps {
        let p = P {
            comp: c,
            project,
            case,
        };
        let ctx = |e: String| {
            if e.starts_with(&c.name) {
                e
            } else {
                format!("{}: {e}", c.name)
            }
        };

        let name_a = p.text("body_a");
        let name_b = p.text("body_b");
        let body_a = resolve_body_name(cx, project, targets, &name_a)
            .map_err(|e| ctx(format!("body_a: {e}")))?;
        let body_b = resolve_body_name(cx, project, targets, &name_b)
            .map_err(|e| ctx(format!("body_b: {e}")))?;

        if body_a == body_b && body_a >= 0 {
            return Err(ctx("body_a and body_b cannot be the same rigid body".into()));
        }

        if body_a >= 0 {
            body_set.insert(body_a);
            ensure_body_loads(cx, &mut body_loads, body_a).map_err(ctx)?;
        }
        if body_b >= 0 {
            body_set.insert(body_b);
            ensure_body_loads(cx, &mut body_loads, body_b).map_err(ctx)?;
        }

        let shape_a = p.choice("shape_a");
        let shape_b = p.choice("shape_b");
        let dims_a = p.vec3("dims_a").map_err(ctx)?;
        let dims_b = p.vec3("dims_b").map_err(ctx)?;
        let plane_off_a = p.num("plane_offset_a").unwrap_or(0.0);
        let plane_off_b = p.num("plane_offset_b").unwrap_or(0.0);
        let pitch = p.num("pitch").map_err(ctx)?;
        let samples = p.int("samples").map_err(ctx)?.clamp(4, 128) as usize;

        let sdf_a = resolve_shape(
            cx,
            project,
            &name_a,
            body_a,
            &shape_a,
            dims_a,
            plane_off_a,
            pitch,
            samples,
        )
        .map_err(|e| ctx(format!("shape_a: {e}")))?;
        let sdf_b = resolve_shape(
            cx,
            project,
            &name_b,
            body_b,
            &shape_b,
            dims_b,
            plane_off_b,
            pitch,
            samples,
        )
        .map_err(|e| ctx(format!("shape_b: {e}")))?;

        let mesh_a = sdf_a.build_surface_mesh(samples);
        let mesh_b = sdf_b.build_surface_mesh(samples);

        let hydro_modulus = p.num("hydro_modulus").map_err(ctx)?;
        if !hydro_modulus.is_finite() || hydro_modulus <= 0.0 {
            return Err(ctx("hydro_modulus must be > 0 Pa".into()));
        }
        let d_ref = p.num("d_ref").unwrap_or(0.0);
        let dissipation = p.num("dissipation").map_err(ctx)?;
        if !dissipation.is_finite() || dissipation < 0.0 {
            return Err(ctx("dissipation must be >= 0 s/m".into()));
        }
        let friction = p.num("friction").map_err(ctx)?;
        if !friction.is_finite() || friction < 0.0 {
            return Err(ctx("friction must be >= 0".into()));
        }
        let v_eps = p.num("v_eps").map_err(ctx)?;
        if !v_eps.is_finite() || v_eps <= 0.0 {
            return Err(ctx("v_eps must be > 0 m/s".into()));
        }

        // Estimate explicit-coupling stability step limit from effective contact stiffness/damping & inertia.
        let inf_a = sdf_a.is_infinite();
        let inf_b = sdf_b.is_infinite();
        if !(inf_a && inf_b) {
            let d_eff = if d_ref > 0.0 {
                d_ref
            } else if inf_a {
                sdf_b.default_d_ref()
            } else if inf_b {
                sdf_a.default_d_ref()
            } else {
                sdf_a.default_d_ref().min(sdf_b.default_d_ref())
            };
            let (ma, ia) = body_mass_props(cx, project, case, targets, body_a);
            let (mb, ib) = body_mass_props(cx, project, case, targets, body_b);
            let meff_a = sdf_effective_body_mass(&sdf_a, ma, ia);
            let meff_b = sdf_effective_body_mass(&sdf_b, mb, ib);
            let m_eff = reduced_inertia(meff_a, meff_b);
            let area_char = pair_char_area(&sdf_a, &sdf_b);
            if m_eff.is_finite() && m_eff > 0.0 && area_char.is_finite() && area_char > 0.0 && d_eff > 0.0 {
                let k_eff = (hydro_modulus / d_eff) * area_char;
                let c_eff = 0.05 * dissipation * hydro_modulus * area_char;
                if k_eff > 0.0 {
                    dt_lim = dt_lim.min(0.45 * (m_eff / k_eff).sqrt());
                }
                if c_eff > 0.0 {
                    dt_lim = dt_lim.min(0.5 * m_eff / c_eff);
                }
            }
        }

        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, CHANNELS.len()));
        reg_channels.push((c.name.clone(), base));

        cx.visuals.push(Visual::Marker {
            at: Anchor { body: body_a, local: [0.0; 3] },
            comp: c.id,
            name: c.name.clone(),
            kind: 'c',
        });

        pair_specs.push((
            c.name.clone(),
            body_a,
            body_b,
            sdf_a,
            sdf_b,
            mesh_a,
            mesh_b,
            HydroContactParams {
                hydro_modulus,
                d_ref,
                dissipation,
                friction,
                v_eps,
                max_adapt: 2,
            },
            samples,
            base,
        ));
    }

    let body_ids: Vec<i32> = body_set.into_iter().collect();
    let idx_map: HashMap<i32, usize> = body_ids.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let body_loads_dense: Vec<[i32; 6]> = body_ids
        .iter()
        .map(|bid| body_loads.get(bid).copied().unwrap_or([-1; 6]))
        .collect();
    let pairs: Vec<PairItem> = pair_specs
        .into_iter()
        .map(
            |(name, body_a, body_b, sdf_a, sdf_b, mesh_a, mesh_b, params, samples, base)| PairItem {
                name,
                body_a,
                body_b,
                idx_a: if body_a >= 0 { idx_map.get(&body_a).copied() } else { None },
                idx_b: if body_b >= 0 { idx_map.get(&body_b).copied() } else { None },
                sdf_a,
                sdf_b,
                mesh_a,
                mesh_b,
                params,
                samples,
                base,
            },
        )
        .collect();

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, base) in reg_channels {
        for (i, (cname, unit)) in CHANNELS.iter().enumerate() {
            cx.ch(&name, cname, unit, Probe::Vt(buf.clone(), base + i));
        }
    }

    cx.log.push(format!(
        "hydroelastic: {} contact pair(s), {} coupled body(ies)",
        pairs.len(),
        body_loads_dense.len()
    ));

    let n_bodies = body_ids.len();
    let last_evals = vec![HydroContactEval::default(); pairs.len()];
    let max_stable_dt = (dt_lim.is_finite() && dt_lim > 0.0).then_some(dt_lim);

    Ok(Some(HydroelasticRt {
        pairs,
        last_evals,
        max_stable_dt,
        body_ids,
        body_loads_dense,
        kins: vec![BodyKin::default(); n_bodies],
        scratch_kins: vec![BodyKin::default(); n_bodies],
        accum: vec![([0.0; 3], [0.0; 3]); n_bodies],
        cache_valid: false,
        cache_time: f64::NAN,
        cache_loads_pushed: false,
        out,
        buf,
    }))
}

impl HydroelasticRt {
    /// Explicit-coupling stability step limit [s] derived from effective contact stiffness,
    /// Hunt–Crossley dissipation, and coupled rigid-body inertia.
    pub fn max_stable_dt(&self) -> Option<f64> {
        self.max_stable_dt
    }

    /// Resets transient runtime state and evaluation caches for `CoSim::reset_in_place`.
    pub fn reset_state(&mut self) {
        self.cache_valid = false;
        self.cache_time = f64::NAN;
        self.cache_loads_pushed = false;
        self.last_evals.fill(HydroContactEval::default());
        self.out.fill(0.0);
        if let Ok(mut b) = self.buf.lock() {
            if b.len() == self.out.len() {
                b.copy_from_slice(&self.out);
            } else {
                *b = self.out.clone();
            }
        }
    }

    /// Returns `[x, y, z, fx, fy, fz]` contact vectors at the pressure-weighted contact centroid
    /// for every active hydroelastic pair (`fn_sum > 1e-6` N), ready to append to `Snapshot::contacts`.
    pub fn contact_dots(&self) -> Vec<[f32; 6]> {
        let mut dots = Vec::new();
        for ev in &self.last_evals {
            if ev.fn_sum > 1e-6 {
                let cp = ev.pressure_centroid;
                let fa = ev.force_a;
                if cp.iter().all(|v| v.is_finite()) && fa.iter().all(|v| v.is_finite()) {
                    dots.push([
                        cp[0] as f32,
                        cp[1] as f32,
                        cp[2] as f32,
                        fa[0] as f32,
                        fa[1] as f32,
                        fa[2] as f32,
                    ]);
                }
            }
        }
        dots
    }

    /// Evaluates all hydroelastic contact pairs at the current Chrono state, pushing updated
    /// body forces and torques to Chrono before a substep.
    pub fn pre_step(&mut self, sim: &mut Sim, _dt: f64) -> Result<(), String> {
        self.evaluate(sim, true)
    }

    /// Refreshes contact result channels at the end of a Chrono step.
    pub fn post_step(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.evaluate(sim, false)
    }

    fn evaluate(&mut self, sim: &mut Sim, push_loads: bool) -> Result<(), String> {
        let t = sim.time();
        for (slot, &bid) in self.scratch_kins.iter_mut().zip(&self.body_ids) {
            let s = sim.body_get(bid);
            *slot = BodyKin {
                pos: [s[0], s[1], s[2]],
                quat: [s[3], s[4], s[5], s[6]],
                vel: [s[7], s[8], s[9]],
                angvel: [s[10], s[11], s[12]],
            };
        }

        let cache_hit = self.cache_valid
            && t == self.cache_time
            && self.scratch_kins.len() == self.kins.len()
            && self.scratch_kins.iter().zip(&self.kins).all(|(a, b)| {
                a.pos == b.pos && a.quat == b.quat && a.vel == b.vel && a.angvel == b.angvel
            });

        if cache_hit {
            if !push_loads || self.cache_loads_pushed {
                return Ok(());
            }
        } else {
            std::mem::swap(&mut self.kins, &mut self.scratch_kins);
            let kins = &self.kins;
            let eval_one = |pair: &PairItem, parallel_tris: bool| {
                let ka = pair.idx_a.map_or_else(BodyKin::default, |i| kins[i]);
                let kb = pair.idx_b.map_or_else(BodyKin::default, |i| kins[i]);
                eval_hydroelastic_pair_ex(
                    &pair.sdf_a,
                    pair.mesh_a.as_ref(),
                    &ka,
                    &pair.sdf_b,
                    pair.mesh_b.as_ref(),
                    &kb,
                    &pair.params,
                    pair.samples,
                    parallel_tris,
                )
            };

            if self.pairs.len() > 1 {
                let parallel_tris = self.pairs.len() < rayon::current_num_threads();
                self.pairs
                    .par_iter()
                    .zip(self.last_evals.par_iter_mut())
                    .for_each(|(pair, out_ev)| {
                        *out_ev = eval_one(pair, parallel_tris);
                    });
            } else if let Some((pair, out_ev)) = self.pairs.first().zip(self.last_evals.first_mut()) {
                *out_ev = eval_one(pair, true);
            }

            for (pair, ev) in self.pairs.iter().zip(&self.last_evals) {
                let o = &mut self.out[pair.base..pair.base + CHANNELS.len()];
                o[0] = ev.fn_sum;
                o[1] = ev.ft_sum;
                o[2] = ev.force_a[0];
                o[3] = ev.force_a[1];
                o[4] = ev.force_a[2];
                o[5] = ev.torque_a[0];
                o[6] = ev.torque_a[1];
                o[7] = ev.torque_a[2];
                o[8] = ev.patch_area;
                o[9] = ev.peak_pressure;
                o[10] = ev.max_penetration;
            }

            if let Ok(mut b) = self.buf.lock() {
                if b.len() == self.out.len() {
                    b.copy_from_slice(&self.out);
                } else {
                    *b = self.out.clone();
                }
            }
            self.cache_valid = true;
            self.cache_time = t;
            self.cache_loads_pushed = false;
        }

        if push_loads {
            self.accum.fill(([0.0; 3], [0.0; 3]));
            for (pair, ev) in self.pairs.iter().zip(&self.last_evals) {
                if let Some(ia) = pair.idx_a {
                    self.accum[ia].0 = add3(self.accum[ia].0, ev.force_a);
                    self.accum[ia].1 = add3(self.accum[ia].1, ev.torque_a);
                }
                if let Some(ib) = pair.idx_b {
                    self.accum[ib].0 = add3(self.accum[ib].0, ev.force_b);
                    self.accum[ib].1 = add3(self.accum[ib].1, ev.torque_b);
                }
            }

            for (i, fns) in self.body_loads_dense.iter().enumerate() {
                let (f_w, t_w) = self.accum[i];
                let q_inv = qconj(self.kins[i].quat);
                let f_loc = qrot(q_inv, f_w);
                let t_loc = qrot(q_inv, t_w);
                for k in 0..3 {
                    sim.function_set_const(fns[k], if f_loc[k].is_finite() { f_loc[k] } else { 0.0 });
                    sim.function_set_const(
                        fns[3 + k],
                        if t_loc[k].is_finite() { t_loc[k] } else { 0.0 },
                    );
                }
            }
            self.cache_loads_pushed = true;
        }

        Ok(())
    }
}

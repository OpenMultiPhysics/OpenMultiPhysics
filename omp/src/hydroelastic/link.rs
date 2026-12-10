//! Runtime of `hydroelastic_contact` components: builds analytical or voxelized `HydroSdf`
//! representations and surface quadrature meshes at assembly, attaches shared local-frame
//! 6-DOF Chrono `body_load` accumulators, evaluates surface-patch pressure quadrature before
//! every Chrono substep, and publishes result channels via [`Probe::Vt`].

use super::contact::{BodyKin, HydroContactParams, eval_hydroelastic_pair};
use super::sdf::{
    HydroSdf, SparseVoxelSdf, SurfaceQuadMesh, add3, norm3, qconj, qrot, unit3,
};
use super::{CHANNELS, HYDROELASTIC, is_ground_name};
use crate::assemble::{Ctx, P, Probe, Target, Visual};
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
    /// All distinct non-ground Chrono body ids queried each substep.
    body_ids: Vec<i32>,
    /// Shared local-frame 6-DOF `body_load` constant function ids `[Fx, Fy, Fz, Tx, Ty, Tz]` per body.
    body_loads: HashMap<i32, [i32; 6]>,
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
                4 => {
                    let ts = surf.as_ref().ok_or_else(|| {
                        format!("body '{}' has shape=4 (TriSurf) with no surface mesh", body_name.trim())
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

    let mut pairs = Vec::with_capacity(comps.len());
    let mut body_set = BTreeSet::new();
    let mut body_loads = HashMap::new();
    let mut out = Vec::with_capacity(comps.len() * CHANNELS.len());
    let mut reg_channels = Vec::with_capacity(comps.len());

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

        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, CHANNELS.len()));
        reg_channels.push((c.name.clone(), base));

        pairs.push(PairItem {
            name: c.name.clone(),
            body_a,
            body_b,
            sdf_a,
            sdf_b,
            mesh_a,
            mesh_b,
            params: HydroContactParams {
                hydro_modulus,
                d_ref,
                dissipation,
                friction,
                v_eps,
                max_adapt: 2,
            },
            samples,
            base,
        });
    }

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, base) in reg_channels {
        for (i, (cname, unit)) in CHANNELS.iter().enumerate() {
            cx.ch(&name, cname, unit, Probe::Vt(buf.clone(), base + i));
        }
    }

    cx.log.push(format!(
        "hydroelastic: {} contact pair(s), {} coupled body(ies)",
        pairs.len(),
        body_loads.len()
    ));

    Ok(Some(HydroelasticRt {
        pairs,
        body_ids: body_set.into_iter().collect(),
        body_loads,
        out,
        buf,
    }))
}

impl HydroelasticRt {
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
        let mut kins: HashMap<i32, BodyKin> = HashMap::with_capacity(self.body_ids.len());
        for &bid in &self.body_ids {
            let s = sim.body_get(bid);
            kins.insert(
                bid,
                BodyKin {
                    pos: [s[0], s[1], s[2]],
                    quat: [s[3], s[4], s[5], s[6]],
                    vel: [s[7], s[8], s[9]],
                    angvel: [s[10], s[11], s[12]],
                },
            );
        }
        let get_kin = |bid: i32| -> BodyKin {
            if bid < 0 {
                BodyKin::default()
            } else {
                kins.get(&bid).copied().unwrap_or_default()
            }
        };

        let eval_pair = |pair: &PairItem| {
            let ka = get_kin(pair.body_a);
            let kb = get_kin(pair.body_b);
            eval_hydroelastic_pair(
                &pair.sdf_a,
                pair.mesh_a.as_ref(),
                &ka,
                &pair.sdf_b,
                pair.mesh_b.as_ref(),
                &kb,
                &pair.params,
                pair.samples,
            )
        };

        let evals: Vec<_> = if self.pairs.len() > 1 {
            self.pairs.par_iter().map(eval_pair).collect()
        } else {
            self.pairs.iter().map(eval_pair).collect()
        };

        let mut accum: HashMap<i32, ([f64; 3], [f64; 3])> =
            HashMap::with_capacity(self.body_loads.len());
        for &bid in self.body_loads.keys() {
            accum.insert(bid, ([0.0; 3], [0.0; 3]));
        }

        for (pair, ev) in self.pairs.iter().zip(&evals) {
            if push_loads {
                if pair.body_a >= 0
                    && let Some(entry) = accum.get_mut(&pair.body_a)
                {
                    entry.0 = add3(entry.0, ev.force_a);
                    entry.1 = add3(entry.1, ev.torque_a);
                }
                if pair.body_b >= 0
                    && let Some(entry) = accum.get_mut(&pair.body_b)
                {
                    entry.0 = add3(entry.0, ev.force_b);
                    entry.1 = add3(entry.1, ev.torque_b);
                }
            }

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

        if push_loads {
            for (&bid, fns) in &self.body_loads {
                let bk = get_kin(bid);
                let (f_w, t_w) = accum.get(&bid).copied().unwrap_or(([0.0; 3], [0.0; 3]));
                let q_inv = qconj(bk.quat);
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
        }

        if let Ok(mut b) = self.buf.lock() {
            *b = self.out.clone();
        }
        Ok(())
    }
}

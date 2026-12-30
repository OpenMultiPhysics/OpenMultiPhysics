//! Main assembly pipeline: pass 1 (owners), connection network resolution, pass 2 (connectors),
//! co-simulation domain builders, and final `Built` construction.

use super::connectors::{attach, connector};
use super::detect::{
    auto_chrono_threads, curved_contacts, filter_centers_by_geom, geom_fill_bounds, granular_centers, needs_chrono,
    outcome_bbox, particle_cloud_centers, recommended_rt_fe_solver, resolve_geom_iface_anchor, selector_bbox_local,
    transform_aabb, use_multicore,
};
use super::fe::fe_part;
use super::live::register_domain_live_controls;
use super::{
    AssemblyOptions, Built, Ctx, MultiRateState, NodeSet, P, PERI_MATERIALS, Probe, Ref, Target, TriSurf, Visual,
    euler_quat, palette, qmul, qrot,
};
use crate::chrono::{BodySpec, FrameRef, Sim};
use crate::fe;
use crate::library::{self, Domain};
use crate::math::{v3_add as add, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use crate::model::Project;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) fn assemble_impl(
    project: &Project,
    case: usize,
    interactive: bool,
    cancel: Option<&AtomicBool>,
    opts: AssemblyOptions,
) -> Result<Built, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let use_chrono = needs_chrono(project);
    // One Chrono assembly at a time (see run::assembly_lock): Chrono keeps the default collision envelope and margin as
    // process-wide values that every system constructor resets and every new collision shape reads, so two models
    // assembled at the same time (cases or tests running in parallel threads) could take each other's settings.
    let _one_at_a_time = use_chrono.then(crate::run::assembly_lock::enter);
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let mut init_log: Option<String> = None;
    let sim = if use_chrono {
        let nsc = project.study.contact_method == crate::model::ContactMethod::Nsc;
        let multicore = use_multicore(project);
        let budget = crate::run::thread_budget();
        let threads = auto_chrono_threads(project, multicore, budget);
        let mut sim = Sim::new_ex(nsc, multicore, threads)?;
        // Store collision envelope and margin per-Sim (not in Chrono's global defaults) so concurrent assemblies
        // cannot overwrite each other's settings.
        sim.set_collision_envelope(project.study.collision_envelope, project.study.collision_margin);
        sim.set_collision_split(curved_contacts(project, case));
        if project.study.newmark_gamma.is_some() || project.study.newmark_beta.is_some() {
            let g = project.study.newmark_gamma.unwrap_or(0.6);
            let b = project
                .study
                .newmark_beta
                .unwrap_or_else(|| if project.study.newmark_gamma.is_some() { 0.25 * (g + 0.5).powi(2) } else { 0.32 });
            sim.set_newmark_params(g, b);
        }
        if multicore {
            // SMC: no envelope; NSC: a small one so contacts are found before they penetrate
            let env = if project.study.collision_envelope > 0.0 {
                project.study.collision_envelope
            } else if nsc {
                0.005
            } else {
                0.0
            };
            sim.set_multicore_envelope(env);
        }
        sim.set_gravity(project.study.gravity);
        let solver = if opts.rt_auto_accel_solver {
            recommended_rt_fe_solver(project)
        } else {
            project.study.effective_solver()
        };
        sim.set_solver(solver.code());
        init_log = Some(if multicore {
            format!(
                "Chrono::Multicore system ({}), {threads} OpenMP threads",
                if nsc { "ChSystemMulticoreNSC" } else { "ChSystemMulticoreSMC" }
            )
        } else {
            format!("Chrono system {} with {threads} OpenMP threads", if nsc { "ChSystemNSC" } else { "ChSystemSMC" })
        });
        sim
    } else {
        Sim::inert()
    };
    let mut cx = Ctx {
        sim,
        channels: vec![],
        visuals: vec![],
        fe_volumes: vec![],
        arrows: vec![],
        clouds: vec![],
        terrains: vec![],
        vehicle_viz: vec![],
        log: vec![],
        fn_cache: HashMap::new(),
        driven: HashMap::new(),
        ground_shaft: None,
        frame_interfaces: HashMap::new(),
        fe_face_interfaces: HashMap::new(),
        thermal_fe_parts: vec![],
        pressure_links: vec![],
        bearing_clearance_handles: HashMap::new(),
        gear_backlash_handles: HashMap::new(),
        gear_preview_drives: Vec::new(),
        gear_preview_cursor_z: 0.0,
        mech_heat: vec![],
        reaction_shafts: HashMap::new(),
        reaction_shafts_trans: HashMap::new(),
        max_body: -1,
        mp_solids: vec![],
        stress_parts: vec![],
        modal_node_ranges: vec![],
        plastic_parts: vec![],
        beam_parts: vec![],
        has_field: false,
        electro: vec![],
        electro_posts: vec![],
        pts: vec![],
        body_half: HashMap::new(),
        body_shape: HashMap::new(),
        body_iface_anchors: HashMap::new(),
        connector_anchors: HashMap::new(),
        aux: HashMap::new(),
        resolved: vec![],
        analyses: vec![],
        vehicles: vec![],
        interactive,
        live_vehicles: vec![],
        live_controls: vec![],
        shared_fe_meshes: HashMap::new(),
        has_real_mech_items: false,
        opts,
    };
    let mut targets: HashMap<(u32, String), Target> = HashMap::new();
    if let Some(msg) = init_log {
        cx.log.push(msg);
    }

    // ------------------------------------------------------------------ pass 1: owners
    for comp in &project.components {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        let Some(def) = library::def(&comp.kind) else {
            return Err(format!("{}: unknown component type '{}'", comp.name, comp.kind));
        };
        let p = P { comp, project, case };
        let name = comp.name.as_str();
        let mut out: Vec<(String, Target)> = vec![];
        match def.kind {
            "shaft" => {
                let id = cx.sim.shaft_add(p.num("inertia")?, p.num("angle0")?, p.num("speed0")?, false)?;
                cx.has_real_mech_items = true;
                out.push(("shaft".into(), Target::Shaft(id)));
                cx.ch(name, "angle", "rad", Probe::Shaft(id, 0));
                cx.ch(name, "speed", "rad/s", Probe::Shaft(id, 1));
                cx.ch(name, "speed (rpm)", "rpm", Probe::Shaft(id, 3));
                cx.ch(name, "acceleration", "rad/s²", Probe::Shaft(id, 2));
            }
            "shaft_ground" => {
                out.push(("shaft".into(), Target::ShaftGround));
                // torque the ground shaft exerts on the drive train (reaction of the couplings wired to it)
                let g = cx.ground_shaft()?;
                let mon = cx.sim.monitor_add(3, g, &[])?;
                cx.ch(name, "reaction torque", "N·m", Probe::Monitor(mon, 0));
            }
            "ground" => out.push(("frame".into(), Target::Ground)),
            "floor" => {
                let (friction, restitution, young, rolling_friction, spinning_friction) = (
                    p.num("friction")?,
                    p.num("restitution")?,
                    p.num("young")?,
                    p.num("rolling_friction")?,
                    p.num("spinning_friction")?,
                );
                let mut spec = BodySpec {
                    fixed: true,
                    collide: true,
                    friction,
                    restitution,
                    young,
                    rolling_friction,
                    spinning_friction,
                    ..Default::default()
                };
                let mut floor_vis: Option<Visual> = None;
                let mut mesh_vis: Option<(Arc<TriSurf>, [f64; 3])> = None;
                let mut extra_ifaces: Vec<(String, ([f64; 3], Option<[f64; 3]>))> = Vec::new();
                let mut asset_iface_names: Vec<String> = Vec::new();

                if let Some(gr) = &comp.geom {
                    let asset = p
                        .project
                        .geometry(gr.asset_id)
                        .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                    let mut fast_box = None;
                    if asset.dim == crate::geom::GeomDim::D3
                        && let Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg }) =
                            asset.single_primitive(&env)?
                        && norm(rot_deg) < 1e-12
                    {
                        fast_box = Some((center, size));
                    }
                    let mut preview_opt = None;
                    if let Some((ctr, sz)) = fast_box {
                        spec.shape = 0;
                        spec.dims = sz;
                        spec.pos = ctr;
                        floor_vis = Some(Visual::Floor { height: ctr[2] + 0.5 * sz[2], size: 0.5 * sz[0].max(sz[1]) });
                    } else {
                        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                        let prev = &outcome.preview;
                        let mut lo = [f64::INFINITY; 3];
                        let mut hi = [f64::NEG_INFINITY; 3];
                        for v in &prev.verts {
                            for k in 0..3 {
                                lo[k] = lo[k].min(v[k]);
                                hi[k] = hi[k].max(v[k]);
                            }
                        }
                        if asset.dim == crate::geom::GeomDim::D2 || prev.tris.is_empty() {
                            if !lo[0].is_finite() {
                                lo = [-5.0, -5.0, -0.2];
                                hi = [5.0, 5.0, 0.0];
                            }
                            let wx = (hi[0] - lo[0]).max(0.1);
                            let wy = (hi[1] - lo[1]).max(0.1);
                            spec.shape = 0;
                            spec.dims = [wx, wy, 0.2];
                            spec.pos = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2] - 0.1];
                            floor_vis = Some(Visual::Floor { height: hi[2], size: 0.5 * wx.max(wy) });
                        } else {
                            let obj_path = match outcome.brep_obj_path.clone() {
                                Some(path) => path,
                                None => crate::geom::eval::write_cached_obj(&prev.verts, &prev.tris, &prev.face_ids)?,
                            };
                            spec.shape = 5;
                            spec.path = obj_path;
                            spec.dims = [1.0, 0.0, 0.0];
                            spec.pos = [0.0; 3];
                            let ext = prev.verts.iter().flat_map(|q| q.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
                            let surf = Arc::new(TriSurf {
                                verts: prev.verts.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
                                tris: prev.tris.clone(),
                            });
                            mesh_vis = Some((surf, [ext * 0.6, 0.0, 0.0]));
                        }
                        preview_opt = Some(outcome.preview.clone());
                    }
                    for iface in &asset.interfaces {
                        asset_iface_names.push(iface.name.clone());
                        if iface.name != "frame" {
                            if preview_opt.is_none()
                                && iface.selectors.iter().any(|s| {
                                    matches!(
                                        s,
                                        crate::geom::GeomSelector::CadFace { .. }
                                            | crate::geom::GeomSelector::CadEdge { .. }
                                            | crate::geom::GeomSelector::CadVertex { .. }
                                            | crate::geom::GeomSelector::Plane { .. }
                                            | crate::geom::GeomSelector::All
                                    )
                                })
                            {
                                preview_opt =
                                    crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries)).ok();
                            }
                            if let Some(anc) = resolve_geom_iface_anchor(iface, preview_opt.as_ref()) {
                                let local_anc = sub(anc.0, spec.pos);
                                extra_ifaces.push((iface.name.clone(), (local_anc, anc.1)));
                            }
                        }
                    }
                } else {
                    spec.shape = 0;
                    spec.dims = [10.0, 10.0, 0.2];
                    spec.pos = [0.0, 0.0, -0.1];
                    floor_vis = Some(Visual::Floor { height: 0.0, size: 5.0 });
                }

                let id = cx.sim.body_add(&spec)?;
                cx.note_body(id);
                out.push(("frame".into(), Target::Body(id)));
                for iname in asset_iface_names {
                    if iname != "frame" {
                        out.push((iname, Target::Body(id)));
                    }
                }
                for (iname, anc) in extra_ifaces {
                    cx.body_iface_anchors.insert((comp.id, iname), anc);
                }
                if let Some(fv) = floor_vis {
                    cx.visuals.push(fv);
                } else if let Some((surf, vdims)) = mesh_vis {
                    cx.visuals.push(Visual::Body {
                        id,
                        comp: comp.id,
                        shape: 4,
                        dims: vdims,
                        offset: [0.0; 3],
                        color: [190, 194, 200],
                        name: name.into(),
                        surf: Some(surf),
                    });
                }
                // contact force the bodies resting on the floor exert on it
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(id, 3 + k));
                }
                cx.ch(name, "contact force |F|", "N", Probe::BodyExt(id, 20));
            }
            "heightfield" => {
                let preset = p.choice("preset");
                let lx = p.num("lx")?;
                let ly = p.num("ly")?;
                let amp = p.num("amplitude")?;
                let wl = p.num("wavelength")?;
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let fixed = p.boolean("fixed");
                let mass = p.num("mass")?;
                let swept_radius = p.num("swept_radius")?;
                let (friction, restitution, young, rolling_friction, spinning_friction) = (
                    p.num("friction")?,
                    p.num("restitution")?,
                    p.num("young")?,
                    p.num("rolling_friction")?,
                    p.num("spinning_friction")?,
                );
                let (nx, ny, heights) = if preset == "CSV Grid" {
                    let path = p.text("csv_file");
                    let raw = std::fs::read_to_string(&path)
                        .map_err(|e| format!("{name}: cannot read heightfield CSV '{path}': {e}"))?;
                    let mut rows: Vec<Vec<f64>> = Vec::new();
                    for line in raw.lines() {
                        let t = line.trim();
                        if t.is_empty() || t.starts_with('#') {
                            continue;
                        }
                        let vals: Result<Vec<f64>, _> = t
                            .split(|c: char| c == ',' || c.is_whitespace())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.parse::<f64>())
                            .collect();
                        let row = vals.map_err(|e| format!("{name}: invalid number in heightfield CSV: {e}"))?;
                        if !row.is_empty() {
                            rows.push(row);
                        }
                    }
                    let ny = rows.len();
                    let nx = rows.first().map(|r| r.len()).unwrap_or(0);
                    if nx < 2 || ny < 2 || rows.iter().any(|r| r.len() != nx) {
                        return Err(format!(
                            "{name}: CSV grid must be a rectangular matrix with at least 2x2 elevations"
                        ));
                    }
                    (nx, ny, rows.into_iter().flatten().collect::<Vec<f64>>())
                } else {
                    let nx = (p.int("nx")?.max(2)) as usize;
                    let ny = (p.int("ny")?.max(2)) as usize;
                    let mut h = Vec::with_capacity(nx * ny);
                    let k = std::f64::consts::TAU / wl.max(1e-9);
                    for iy in 0..ny {
                        let y = -0.5 * ly + ly * (iy as f64) / ((ny - 1) as f64);
                        for ix in 0..nx {
                            let x = -0.5 * lx + lx * (ix as f64) / ((nx - 1) as f64);
                            let z = match preset.as_str() {
                                "Flat" => 0.0,
                                "Sinusoidal" => amp * (k * x).sin() * (k * y).cos(),
                                "Ridged" => amp * (1.0 - (k * x).sin().abs()) * (1.0 - (k * y).sin().abs()),
                                "Bowl" => {
                                    let rx = (2.0 * x / lx).clamp(-1.0, 1.0);
                                    let ry = (2.0 * y / ly).clamp(-1.0, 1.0);
                                    amp * (rx * rx + ry * ry)
                                }
                                "Ramp" => amp * (x / lx + 0.5),
                                _ => 0.0,
                            };
                            h.push(z);
                        }
                    }
                    (nx, ny, h)
                };
                let id = cx
                    .sim
                    .body_add_heightfield(&crate::chrono::HeightfieldSpec {
                        nx,
                        ny,
                        lx,
                        ly,
                        heights: heights.clone(),
                        pos,
                        quat,
                        fixed,
                        mass,
                        swept_radius,
                        friction,
                        restitution,
                        young,
                        rolling_friction,
                        spinning_friction,
                    })
                    .map_err(|e| format!("{name}: {e}"))?;
                cx.note_body(id);
                out.push(("frame".into(), Target::Body(id)));
                let mut verts = Vec::with_capacity(nx * ny);
                for iy in 0..ny {
                    let y = -0.5 * ly + ly * (iy as f64) / ((ny - 1) as f64);
                    for ix in 0..nx {
                        let x = -0.5 * lx + lx * (ix as f64) / ((nx - 1) as f64);
                        verts.push([x as f32, y as f32, heights[iy * nx + ix] as f32]);
                    }
                }
                let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
                for iy in 0..(ny - 1) {
                    for ix in 0..(nx - 1) {
                        let v00 = (iy * nx + ix) as u32;
                        let v10 = v00 + 1;
                        let v01 = v00 + nx as u32;
                        let v11 = v01 + 1;
                        tris.push([v00, v10, v11]);
                        tris.push([v00, v11, v01]);
                    }
                }
                let surf = Arc::new(TriSurf { verts, tris });
                let ext = lx.max(ly);
                cx.visuals.push(Visual::Body {
                    id,
                    comp: comp.id,
                    shape: 4,
                    dims: [ext * 0.6, 0.0, 0.0],
                    offset: [0.0; 3],
                    color: [164, 174, 156],
                    name: name.into(),
                    surf: Some(surf),
                });
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(id, 3 + k));
                }
                cx.ch(name, "contact force |F|", "N", Probe::BodyExt(id, 20));
                if !fixed {
                    cx.body_channels(name, id);
                }
            }
            "peri_solid" => {
                cx.has_real_mech_items = true;
                let mat = PERI_MATERIALS.iter().position(|m| *m == p.choice("material")).unwrap_or(0) as i32;
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let mp = [
                    p.num("E")?,
                    p.num("damping")?,
                    p.num("max_stretch")?,
                    p.num("nu")?,
                    p.num("k")?,
                    p.num("r")?,
                    p.num("viscosity")?,
                    p.num("pstiff")?,
                ];
                let spacing = p.num("spacing")?;

                let (shape, size, world_pos, world_quat, fix) = if let Some(gr) = &comp.geom {
                    let asset = p
                        .project
                        .geometry(gr.asset_id)
                        .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                    let mut outcome_opt: Option<Arc<crate::geom::eval::EvalOutcome>> = None;
                    let (sh, sz, local_c, local_q) = match asset.single_primitive(&env)? {
                        Some(crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius }) => {
                            (1, [radius, 0.0, 0.0], center, [1.0, 0.0, 0.0, 0.0])
                        }
                        Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg }) => {
                            (0, size, center, euler_quat(rot_deg))
                        }
                        _ => {
                            let outcome =
                                crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                            let (lo, hi) = outcome_bbox(&outcome, [-1.5, -0.75, -1.5], [1.5, 0.75, 1.5]);
                            outcome_opt = Some(outcome);
                            cx.log.push(format!("{name}: Chrono::Peridynamics currently seeds box/sphere domains; using Geometry Asset bounding box"));
                            (
                                0,
                                [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
                                scale(add(lo, hi), 0.5),
                                [1.0, 0.0, 0.0, 0.0],
                            )
                        }
                    };

                    // Resolve any Fixed Support wired to a Geometry Interface on `peri_solid`
                    let fixed_ifaces: Vec<String> = project
                        .connections
                        .iter()
                        .filter_map(|c| {
                            let (iname, other) = if c.a.comp == comp.id {
                                (c.a.interface.clone(), c.b.comp)
                            } else if c.b.comp == comp.id {
                                (c.b.interface.clone(), c.a.comp)
                            } else {
                                return None;
                            };
                            project.comp(other).filter(|o| o.kind == "fixed_support").map(|_| iname)
                        })
                        .collect();
                    let mut fix_box: Option<([f64; 3], [f64; 3])> = None;
                    for iname in fixed_ifaces {
                        if let Some(iface) = asset.interfaces.iter().find(|i| i.name == iname) {
                            for sel in &iface.selectors {
                                if outcome_opt.is_none() {
                                    outcome_opt = Some(crate::geom::eval::eval_asset_cached(
                                        asset,
                                        &env,
                                        Some(&p.project.geometries),
                                    )?);
                                }
                                if let Some((slo, shi)) =
                                    selector_bbox_local(sel, asset, outcome_opt.as_ref().unwrap(), spacing)
                                {
                                    let (wlo, whi) = transform_aabb(slo, shi, pos, quat);
                                    fix_box = Some(match fix_box {
                                        None => (wlo, whi),
                                        Some((alo, ahi)) => (
                                            [alo[0].min(wlo[0]), alo[1].min(wlo[1]), alo[2].min(wlo[2])],
                                            [ahi[0].max(whi[0]), ahi[1].max(whi[1]), ahi[2].max(whi[2])],
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    (sh, sz, add(pos, qrot(quat, local_c)), qmul(quat, local_q), fix_box)
                } else {
                    (0, [3.0, 1.5, 3.0], pos, quat, None)
                };

                let id = cx.sim.peri_add(
                    mat,
                    &mp,
                    shape,
                    size,
                    world_pos,
                    world_quat,
                    spacing,
                    p.num("density")?,
                    p.num("horizon")?,
                    p.num("collision")?,
                    fix,
                    p.vec3("vel")?,
                    p.num("friction")?,
                    p.num("young")?,
                    p.boolean("gravity"),
                )?;
                let n = cx.sim.peri_nodes(id).len();
                cx.log.push(format!("{name}: {n} peridynamic nodes (spacing {spacing} m)"));
                cx.clouds.push((-(id + 1), n));
                let ext = if shape == 1 { [size[0]; 3] } else { [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0] };
                cx.pts.push([world_pos[0] - ext[0], world_pos[1] - ext[1], world_pos[2] - ext[2]]);
                cx.pts.push([world_pos[0] + ext[0], world_pos[1] + ext[1], world_pos[2] + ext[2]]);
                cx.visuals.push(Visual::Particles {
                    comp: comp.id,
                    cloud: cx.clouds.len() - 1,
                    radius: spacing * 0.45,
                    color: palette(comp.id as usize),
                    name: name.into(),
                });
                for (k, (l, u)) in [
                    ("nodes", "-"),
                    ("bonds", "-"),
                    ("broken bonds", "-"),
                    ("mean node speed", "m/s"),
                    ("max. node speed", "m/s"),
                    ("broken bond fraction", "-"),
                ]
                .iter()
                .enumerate()
                {
                    cx.ch(name, l, u, Probe::Peri(id, k));
                }
            }
            "particle_cloud" => {
                let n = p.int("n")?.clamp(1, 100_000) as usize;
                let r = p.num("radius")?;
                if r <= 0.0 {
                    return Err(format!("{name}: the particle radius must be positive"));
                }
                let (lo, hi, outcome) = geom_fill_bounds(project, comp, case, [-0.2, -0.2, 0.3], [0.2, 0.2, 0.8])?;
                let regions = outcome.as_ref().map(|o| o.regions_3d.as_slice()).unwrap_or(&[]);
                let centers = particle_cloud_centers(lo, hi, regions, r, n, p.int("seed")? as u64);
                if centers.is_empty() {
                    return Err(format!(
                        "{name}: the fill volume is smaller than one particle (diameter {:.4} m)",
                        2.0 * r
                    ));
                }
                if centers.len() < n {
                    cx.log.push(format!("{name}: placed {} of {n} requested particles (volume fits at most {} non-overlapping spheres of radius {r} m)", centers.len(), centers.len()));
                }
                let cloud = cx.sim.particles_add_positions(
                    &centers,
                    r,
                    p.num("density")?,
                    p.num("friction")?,
                    p.num("young")?,
                    p.num("rolling_friction")?,
                    p.num("spinning_friction")?,
                )?;
                cx.clouds.push((cloud, centers.len()));
                cx.pts.push(lo);
                cx.pts.push(hi);
                cx.visuals.push(Visual::Particles {
                    comp: comp.id,
                    cloud: cx.clouds.len() - 1,
                    radius: r,
                    color: palette(comp.id as usize),
                    name: name.into(),
                });
            }
            "granular" => {
                let r = p.num("radius")?;
                if r <= 0.0 {
                    return Err(format!("{name}: the sphere radius must be positive"));
                }
                let (lo, hi, outcome) = geom_fill_bounds(project, comp, case, [-0.2, -0.2, 0.0], [0.2, 0.2, 0.4])?;
                let (friction, restitution, young) = (p.num("friction")?, p.num("restitution")?, p.num("young")?);
                let (rolling_friction, spinning_friction) = (p.num("rolling_friction")?, p.num("spinning_friction")?);
                let mut centers = granular_centers(lo, hi, r, p.int("layers")?.max(0) as usize, p.int("seed")? as u64);
                if let Some(ref o) = outcome {
                    filter_centers_by_geom(&mut centers, &o.regions_3d);
                }
                if centers.is_empty() {
                    return Err(format!("{name}: the fill volume is smaller than one sphere"));
                }
                if p.boolean("bin") {
                    // floor below the fill box and four walls around it (fixed, contact enabled)
                    let (t, hgt) = (2.0 * r, p.num("bin_height")?.max(hi[2] - lo[2]));
                    let (cx_, cy_) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
                    let (wx, wy) = (hi[0] - lo[0], hi[1] - lo[1]);
                    let walls = [
                        ([cx_, cy_, lo[2] - 0.5 * t], [wx + 2.0 * t, wy + 2.0 * t, t]),
                        ([lo[0] - 0.5 * t, cy_, lo[2] + 0.5 * hgt], [t, wy + 2.0 * t, hgt]),
                        ([hi[0] + 0.5 * t, cy_, lo[2] + 0.5 * hgt], [t, wy + 2.0 * t, hgt]),
                        ([cx_, lo[1] - 0.5 * t, lo[2] + 0.5 * hgt], [wx, t, hgt]),
                        ([cx_, hi[1] + 0.5 * t, lo[2] + 0.5 * hgt], [wx, t, hgt]),
                    ];
                    for (k, (c, d)) in walls.iter().enumerate() {
                        let id = cx.sim.body_add(&BodySpec {
                            shape: 0,
                            dims: *d,
                            pos: *c,
                            fixed: true,
                            collide: true,
                            friction,
                            restitution,
                            young,
                            rolling_friction,
                            spinning_friction,
                            ..Default::default()
                        })?;
                        cx.note_body(id);
                        // the floor is drawn; the walls stay transparent so the bed is visible
                        if k == 0 {
                            cx.visuals.push(Visual::Body {
                                id,
                                comp: comp.id,
                                shape: 0,
                                dims: *d,
                                offset: [0.0; 3],
                                color: [120, 120, 130],
                                name: format!("{name} bin"),
                                surf: None,
                            });
                        }
                    }
                }
                let mut ids = Vec::with_capacity(centers.len());
                for c in &centers {
                    let id = cx.sim.body_add(&BodySpec {
                        shape: 1,
                        dims: [r, 0.0, 0.0],
                        pos: *c,
                        density: p.num("density")?,
                        collide: true,
                        friction,
                        restitution,
                        young,
                        rolling_friction,
                        spinning_friction,
                        ..Default::default()
                    })?;
                    cx.note_body(id);
                    cx.visuals.push(Visual::Body {
                        id,
                        comp: comp.id,
                        shape: 1,
                        dims: [r, 0.0, 0.0],
                        offset: [0.0; 3],
                        color: palette(comp.id as usize),
                        name: name.into(),
                        surf: None,
                    });
                    ids.push(id);
                }
                cx.pts.push(lo);
                cx.pts.push(hi);
                cx.log.push(format!("{name}: {} spheres", ids.len()));
                let set = Arc::new(ids);
                for (k, (l, u)) in [
                    ("bed mean height", "m"),
                    ("bed max. height", "m"),
                    ("max. speed", "m/s"),
                    ("kinetic energy", "J"),
                    ("mean speed", "m/s"),
                ]
                .iter()
                .enumerate()
                {
                    cx.ch(name, l, u, Probe::Bodies(set.clone(), k));
                }
            }
            "conveyor" => {
                cx.has_real_mech_items = true;
                let pos = p.vec3("pos")?;
                let q = euler_quat(p.vec3("rot")?);
                let (lo, hi, _) = geom_fill_bounds(project, comp, case, [-1.0, -0.025, -0.25], [1.0, 0.025, 0.25])?;
                let (lx, ly, lz) = ((hi[0] - lo[0]).max(1e-6), (hi[1] - lo[1]).max(1e-6), (hi[2] - lo[2]).max(1e-6));
                let local_c = scale(add(lo, hi), 0.5);
                let world_pos = add(pos, qrot(q, local_c));
                cx.sim.conveyor_add(world_pos, q, lx, ly, lz, p.num("speed")?, p.num("friction")?)?;
                cx.ch(name, "belt speed", "m/s", Probe::Value(p.num("speed")?));
                // the belt itself is fixed: wiring to it is like wiring to ground
                out.push(("frame".into(), Target::Ground));
                if let Some(gr) = &comp.geom
                    && let Some(asset) = p.project.geometry(gr.asset_id)
                {
                    for iface in &asset.interfaces {
                        if iface.name != "frame" {
                            out.push((iface.name.clone(), Target::Ground));
                        }
                    }
                }
                let id = cx.sim.body_add(&BodySpec {
                    shape: 0,
                    dims: [lx, ly, lz],
                    pos: world_pos,
                    quat: q,
                    fixed: true,
                    ..Default::default()
                })?;
                cx.note_body(id);
                cx.visuals.push(Visual::Body {
                    id,
                    comp: comp.id,
                    shape: 0,
                    dims: [lx, ly, lz],
                    offset: [0.0; 3],
                    color: [90, 90, 100],
                    name: name.into(),
                    surf: None,
                });
            }
            "body" => {
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let mass_mode_str = p.choice("mass_mode");
                let mut spec = BodySpec {
                    pos,
                    quat,
                    vel: p.vec3("vel")?,
                    angvel: p.vec3("angvel")?,
                    collide: p.boolean("collide"),
                    friction: p.num("friction")?,
                    restitution: p.num("restitution")?,
                    young: p.num("young")?,
                    rolling_friction: p.num("rolling_friction")?,
                    spinning_friction: p.num("spinning_friction")?,
                    fixed: p.boolean("fixed"),
                    ..Default::default()
                };
                let (mut vshape, mut vdims, mut half): (u8, [f64; 3], [f64; 3]);
                let mut surf = None;
                let mut set_com: Option<[f64; 3]> = None;
                let mut extra_ifaces: Vec<(String, ([f64; 3], Option<[f64; 3]>))> = Vec::new();
                let mut asset_iface_names: Vec<String> = Vec::new();

                let shape_choice = p.choice("shape");
                if matches!(shape_choice.as_str(), "Capsule" | "Cone") && mass_mode_str != "Point mass" {
                    let r = p.num("radius")?;
                    let h = p.num("height")?;
                    let ax = match p.choice("axis").as_str() {
                        "X" => 0.0,
                        "Y" => 1.0,
                        _ => 2.0,
                    };
                    spec.shape = if shape_choice == "Capsule" { 7 } else { 8 };
                    spec.dims = [r, h, ax];
                    spec.mass_mode = match mass_mode_str.as_str() {
                        "Given mass (scaled inertia)" => 1,
                        "Given mass and inertia" | "Given mass, COM and inertia" => 2,
                        _ => 0,
                    };
                    spec.density = p.num("density")?;
                    spec.mass = p.num("mass")?;
                    let i1 = p.vec3("inertia")?;
                    let i2 = p.vec3("inertia_xy")?;
                    spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                    let half_len = if spec.shape == 7 { 0.5 * h + r } else { 0.5 * h };
                    half = [r; 3];
                    half[ax as usize] = half_len;
                    surf = Some(Arc::new(tessellate_capsule_or_cone(spec.shape == 7, r, h, ax as usize)));
                    (vshape, vdims) = (4, [r.max(half_len), 0.0, 0.0]);
                } else {
                    match comp.geom.as_ref().filter(|_| mass_mode_str != "Point mass") {
                        None => {
                            if comp.geom.is_none()
                                && matches!(mass_mode_str.as_str(), "From density" | "Given mass (scaled inertia)")
                            {
                                return Err(format!(
                                    "{name}: mass mode '{mass_mode_str}' requires a bound 3D Geometry Asset"
                                ));
                            }
                            spec.shape = 6;
                            spec.mass_mode = 2;
                            spec.mass = p.num("mass")?;
                            if mass_mode_str == "Point mass" {
                                spec.inertia = [1e-3, 1e-3, 1e-3, 0.0, 0.0, 0.0];
                            } else {
                                let i1 = p.vec3("inertia")?;
                                let i2 = p.vec3("inertia_xy")?;
                                spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                            }
                            (vshape, vdims, half) = (5, [0.02, 0.0, 0.0], [0.0; 3]);
                            if let Some(gr) = &comp.geom
                                && let Some(asset) = p.project.geometry(gr.asset_id)
                            {
                                for iface in &asset.interfaces {
                                    asset_iface_names.push(iface.name.clone());
                                }
                            }
                        }
                        Some(gr) => {
                            let asset = p
                                .project
                                .geometry(gr.asset_id)
                                .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                            if asset.dim != crate::geom::GeomDim::D3 {
                                return Err(format!("{name}: Geometry Asset '{}' must be 3D", asset.name));
                            }
                            let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                            if !asset.features.iter().any(|f| f.enabled) {
                                return Err(format!("{name}: Geometry Asset '{}' has no enabled features", asset.name));
                            }

                            let custom_com = if mass_mode_str == "Given mass, COM and inertia" {
                                Some(p.vec3("com")?)
                            } else {
                                None
                            };
                            let allow_primitive = custom_com.is_none_or(|c| norm(c) < 1e-12);
                            let mut matched_primitive = false;
                            let mut preview_opt: Option<crate::geom::PreviewMesh> = None;
                            (vshape, vdims, half) = (0, [0.0; 3], [0.0; 3]);

                            if allow_primitive && let Some(prim) = asset.single_primitive(&env)? {
                                match prim {
                                    crate::geom::eval::EvaluatedPrimitive::PointsCsv { path } => {
                                        let pts = fe::io::read_points(&path)?;
                                        let mut h = [0.0f64; 3];
                                        for q in &pts {
                                            for k in 0..3 {
                                                h[k] = h[k].max(q[k].abs());
                                            }
                                        }
                                        let ext = h[0].max(h[1]).max(h[2]);
                                        spec.shape = 4;
                                        spec.pts = pts.into_iter().flat_map(|q| q).collect();
                                        (vshape, vdims, half) = (1, [ext * 0.6, 0.0, 0.0], h);
                                        matched_primitive = true;
                                    }
                                    crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg } => {
                                        if norm(center) < 1e-12 && norm(rot_deg) < 1e-12 {
                                            spec.shape = 0;
                                            spec.dims = size;
                                            (vshape, vdims, half) = (0, size, scale(size, 0.5));
                                            matched_primitive = true;
                                        }
                                    }
                                    crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius } => {
                                        if norm(center) < 1e-12 {
                                            spec.shape = 1;
                                            spec.dims = [radius, 0.0, 0.0];
                                            (vshape, vdims, half) = (1, [radius, 0.0, 0.0], [radius; 3]);
                                            matched_primitive = true;
                                        }
                                    }
                                    crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                                        let mid = scale(add(a, b), 0.5);
                                        let d = sub(b, a);
                                        let len = norm(d);
                                        if norm(mid) < 1e-12 && len > 1e-12 {
                                            let ax = if (d[0].abs() / len) > 1.0 - 1e-9 {
                                                Some(0.0)
                                            } else if (d[1].abs() / len) > 1.0 - 1e-9 {
                                                Some(1.0)
                                            } else if (d[2].abs() / len) > 1.0 - 1e-9 {
                                                Some(2.0)
                                            } else {
                                                None
                                            };
                                            if let Some(ax) = ax {
                                                spec.shape = 2;
                                                spec.dims = [radius, len, ax];
                                                let mut h = [radius; 3];
                                                h[ax as usize] = 0.5 * len;
                                                (vshape, vdims, half) = (2, [radius, len, ax], h);
                                                matched_primitive = true;
                                            }
                                        }
                                    }
                                    crate::geom::eval::EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg } => {
                                        if norm(center) < 1e-12 && norm(rot_deg) < 1e-12 {
                                            spec.shape = 3;
                                            spec.dims = semi;
                                            (vshape, vdims, half) = (3, semi, semi);
                                            matched_primitive = true;
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            if matched_primitive {
                                spec.mass_mode = match mass_mode_str.as_str() {
                                    "Given mass (scaled inertia)" => 1,
                                    "Given mass and inertia" | "Given mass, COM and inertia" => 2,
                                    _ => 0,
                                };
                                spec.density = p.num("density")?;
                                spec.mass = p.num("mass")?;
                                let i1 = p.vec3("inertia")?;
                                let i2 = p.vec3("inertia_xy")?;
                                spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                            } else {
                                let outcome =
                                    crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                                let prev = &outcome.preview;
                                if prev.verts.is_empty() || prev.tris.is_empty() {
                                    return Err(format!(
                                        "{name}: Geometry Asset '{}' produced an empty surface mesh",
                                        asset.name
                                    ));
                                }
                                let derived_unit_mp = if !spec.collide && mass_mode_str == "Given mass (scaled inertia)"
                                {
                                    crate::geom::sync::derive_mass_props(prev, 1.0)
                                } else {
                                    None
                                };
                                let needs_chrono_obj = spec.collide
                                    || (!spec.fixed
                                        && match mass_mode_str.as_str() {
                                            "Given mass and inertia" | "Given mass, COM and inertia" => false,
                                            "Given mass (scaled inertia)" => derived_unit_mp.is_none(),
                                            _ => true,
                                        });
                                let obj_path = if needs_chrono_obj {
                                    match outcome.brep_obj_path.clone() {
                                        Some(path) => path,
                                        None => crate::geom::eval::write_cached_obj(
                                            &prev.verts,
                                            &prev.tris,
                                            &prev.face_ids,
                                        )?,
                                    }
                                } else {
                                    String::new()
                                };
                                spec.shape = 5;
                                spec.path = obj_path;
                                let swept_radius = p.num("swept_radius").unwrap_or(0.0);
                                let eff_swept = if swept_radius == 0.0 {
                                    if let Some(mn) = asset.gear_min_module_m(&env) {
                                        (0.005 * mn).clamp(1e-5, 5e-5)
                                    } else {
                                        0.0
                                    }
                                } else {
                                    swept_radius
                                };
                                spec.dims = [1.0, eff_swept, 0.0];
                                let mut h = [0.0f64; 3];
                                for q in &prev.verts {
                                    for k in 0..3 {
                                        h[k] = h[k].max(q[k].abs());
                                    }
                                }
                                let ext = h[0].max(h[1]).max(h[2]);
                                surf = Some(Arc::new(TriSurf {
                                    verts: prev.verts.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
                                    tris: prev.tris.clone(),
                                }));
                                (vshape, vdims, half) = (4, [ext * 0.6, 0.0, 0.0], h);

                                spec.density = p.num("density")?;
                                spec.mass = p.num("mass")?;
                                let i1 = p.vec3("inertia")?;
                                let i2 = p.vec3("inertia_xy")?;
                                spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                                match mass_mode_str.as_str() {
                                    "Given mass (scaled inertia)" => {
                                        if let Some(mp) = crate::geom::sync::derive_mass_props(prev, 1.0) {
                                            let sc = spec.mass / mp.volume;
                                            spec.mass_mode = 2;
                                            spec.inertia = mp.inertia.map(|v| v * sc);
                                            set_com = Some(mp.centroid);
                                        } else {
                                            spec.mass_mode = 1;
                                        }
                                    }
                                    "Given mass and inertia" => {
                                        spec.mass_mode = 2;
                                        // center of mass at the centroid of the asset, inertia axes parallel to the reference
                                        // frame (not the principal axes the mesh body computes)
                                        set_com = Some(
                                            crate::geom::sync::derive_mass_props(prev, 1.0)
                                                .map(|mp| mp.centroid)
                                                .unwrap_or([0.0; 3]),
                                        );
                                    }
                                    "Given mass, COM and inertia" => {
                                        spec.mass_mode = 3;
                                        set_com = custom_com;
                                    }
                                    _ => {
                                        if let Some(mp) = crate::geom::sync::derive_mass_props(prev, spec.density) {
                                            spec.mass_mode = 2;
                                            spec.mass = mp.mass;
                                            spec.inertia = mp.inertia;
                                            set_com = Some(mp.centroid);
                                        } else {
                                            spec.mass_mode = 0;
                                        }
                                    }
                                }
                                preview_opt = Some(outcome.preview.clone());
                            }

                            for iface in &asset.interfaces {
                                asset_iface_names.push(iface.name.clone());
                                if iface.name != "frame" {
                                    if preview_opt.is_none()
                                        && iface.selectors.iter().any(|s| {
                                            matches!(
                                                s,
                                                crate::geom::GeomSelector::CadFace { .. }
                                                    | crate::geom::GeomSelector::CadEdge { .. }
                                                    | crate::geom::GeomSelector::CadVertex { .. }
                                                    | crate::geom::GeomSelector::Plane { .. }
                                                    | crate::geom::GeomSelector::All
                                            )
                                        })
                                    {
                                        preview_opt =
                                            crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries))
                                                .ok();
                                    }
                                    if let Some(anc) = resolve_geom_iface_anchor(iface, preview_opt.as_ref()) {
                                        extra_ifaces.push((iface.name.clone(), anc));
                                    }
                                }
                            }
                        }
                    }
                }

                let id = cx.sim.body_add(&spec).map_err(|e| format!("{name}: {e}"))?;
                if let Some(com) = set_com
                    && spec.shape == 5
                {
                    cx.sim.body_set_com(id, com).map_err(|e| format!("{name}: {e}"))?;
                }
                cx.note_body(id);
                cx.pts.push(pos);
                cx.body_half.insert(id, half);
                cx.body_shape.insert(id, (vshape, vdims));
                out.push(("frame".into(), Target::Body(id)));
                for iname in asset_iface_names {
                    if iname != "frame" {
                        out.push((iname, Target::Body(id)));
                    }
                }
                for (iname, anc) in extra_ifaces {
                    cx.body_iface_anchors.insert((comp.id, iname), anc);
                }
                let color = comp
                    .material
                    .as_deref()
                    .and_then(|mid| crate::materials::find_material(&p.project.materials, mid))
                    .map(|m| [m.color[0], m.color[1], m.color[2]])
                    .unwrap_or_else(|| palette(comp.id as usize));
                cx.visuals.push(Visual::Body {
                    id,
                    comp: comp.id,
                    shape: vshape,
                    dims: vdims,
                    offset: [0.0; 3],
                    color,
                    name: name.into(),
                    surf,
                });
                cx.body_channels(name, id);
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                // Hybrid AM/welding models (e.g. FabKit rigid fixtures + standalone weld_process/am_lpbf/am_quench):
                // skip Chrono FE assembly for workpieces solved by the dedicated standalone AM solver,
                // while assembling FE parts wired to a live Chrono-FE-coupled `weld_process`.
                if crate::validate::analysis_map::is_wired_to_am_analysis(project, comp.id)
                    && !crate::am::is_fe_wired_to_live_weld(project, comp.id)
                {
                    continue;
                }
                out = fe_part(&mut cx, comp, &p, cancel)
                    .map_err(|e| if e == crate::run::STOPPED { e } else { format!("{name}: {e}") })?;
            }
            k if crate::vehicle::is_vehicle(k) => {
                out = crate::vehicle::build_vehicle(&mut cx, comp, &p).map_err(|e| format!("{name}: {e}"))?;
            }
            _ => {}
        }
        for (interface, t) in out {
            targets.insert((comp.id, interface), t);
        }
    }

    // ------------------------------------------------------------------ resolve network
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let mut nets = project.interface_nets();
    let plabel =
        |k: &(u32, String, Domain)| project.comp(k.0).map(|c| format!("{}:{}", c.name, k.1)).unwrap_or_default();
    for con in &project.connections {
        let (Some(&ia), Some(&ib)) = (
            nets.index.get(&(con.a.comp, con.a.interface.clone())),
            nets.index.get(&(con.b.comp, con.b.interface.clone())),
        ) else {
            cx.log.push(format!(
                "ignored a connection to a missing interface ({} / {})",
                con.a.interface, con.b.interface
            ));
            continue;
        };
        if nets.interfaces[ia].2 != nets.interfaces[ib].2 {
            // heat interfaces wired to painted FE surfaces are coupled by the thermal network
            if nets.interfaces[ia].2 == Domain::Heat || nets.interfaces[ib].2 == Domain::Heat {
                continue;
            }
            return Err(format!(
                "connection {} ↔ {} joins incompatible domains",
                plabel(&nets.interfaces[ia]),
                plabel(&nets.interfaces[ib])
            ));
        }
        nets.union(ia, ib);
    }
    let group_list = nets.groups();
    let all_interfaces = nets.interfaces;
    let mut refs: HashMap<(u32, String), Ref> = HashMap::new();
    let key = |i: usize| (all_interfaces[i].0, all_interfaces[i].1.clone());
    for g in group_list {
        let dom = all_interfaces[g[0]].2;
        let owners: Vec<(usize, Target)> =
            g.iter().filter_map(|i| targets.get(&key(*i)).cloned().map(|t| (*i, t))).collect();
        let connectors: Vec<usize> = g.iter().copied().filter(|i| !targets.contains_key(&key(*i))).collect();
        let label = |i: usize| plabel(&all_interfaces[i]);
        match dom {
            // acoustic models are not Chrono items: they are read by the WBM analysis
            Domain::Acoustic
            | Domain::Electric
            | Domain::Magnetic
            | Domain::Signal
            | Domain::Heat
            | Domain::Gas
            | Domain::Fluid
            | Domain::Refrigerant
            | Domain::Valvetrain
            | Domain::Liquid
            | Domain::Duct => {}
            Domain::Mech => {
                let primary = owners
                    .iter()
                    .find(|(_, t)| matches!(t, Target::Body(_) | Target::Ground))
                    .or_else(|| owners.iter().find(|(_, t)| matches!(t, Target::Node(_, true))))
                    .or_else(|| owners.iter().find(|(_, t)| matches!(t, Target::Node(_, false))))
                    .cloned();
                let any_set = owners.iter().any(|(_, t)| matches!(t, Target::Set(_)));
                let r: Ref = match &primary {
                    Some((pi, Target::Body(b))) => {
                        for (i, t) in &owners {
                            if i != pi {
                                attach(&mut cx, FrameRef::Body(*b), t).map_err(|e| format!("{}: {e}", label(*i)))?;
                            }
                        }
                        Ref::Frame(FrameRef::Body(*b))
                    }
                    Some((pi, Target::Ground)) => {
                        for (i, t) in &owners {
                            if i != pi {
                                attach(&mut cx, FrameRef::Ground, t).map_err(|e| format!("{}: {e}", label(*i)))?;
                            }
                        }
                        Ref::Frame(FrameRef::Ground)
                    }
                    Some((pi, Target::Node(n, rot))) if !any_set => {
                        for (i, t) in &owners {
                            if i != pi
                                && let Target::Node(m, _) = t
                            {
                                cx.sim.node_weld(*n, *m).map_err(|e| format!("{}: {e}", label(*i)))?;
                            }
                        }
                        if *rot { Ref::Frame(FrameRef::Node(*n)) } else { Ref::NodeXyz(*n) }
                    }
                    _ if owners.len() == 1 => match &owners[0].1 {
                        Target::Set(s) => Ref::Set(s.clone()),
                        _ => Ref::Frame(FrameRef::Ground),
                    },
                    _ if owners.len() > 1 => {
                        // several distributed owners: tie them to a rigid spider at their centroid
                        let mut c = [0.0; 3];
                        let mut n = 0.0;
                        for (_, t) in &owners {
                            match t {
                                Target::Set(s) => {
                                    c = add(c, scale(s.center, s.nodes.len() as f64));
                                    n += s.nodes.len() as f64;
                                }
                                Target::Node(id, _) => {
                                    let q = cx.sim.node_get(*id);
                                    c = add(c, [q[0], q[1], q[2]]);
                                    n += 1.0;
                                }
                                _ => {}
                            }
                        }
                        let b = cx.aux_body(scale(c, 1.0 / n.max(1.0)))?;
                        for (i, t) in &owners {
                            attach(&mut cx, FrameRef::Body(b), t).map_err(|e| format!("{}: {e}", label(*i)))?;
                        }
                        cx.log.push(format!(
                            "{}: tied together through a rigid connector frame",
                            owners.iter().map(|(i, _)| label(*i)).collect::<Vec<_>>().join(", ")
                        ));
                        Ref::Frame(FrameRef::Body(b))
                    }
                    _ => Ref::Frame(FrameRef::Ground),
                };
                for i in connectors {
                    refs.insert(key(i), r.clone());
                }
                if let Some((_, Target::Body(b))) = &primary {
                    let mut owner_world_anchor: Option<([f64; 3], Option<[f64; 3]>)> = None;
                    for (oi, _) in &owners {
                        let ok = key(*oi);
                        if let Some((lpos, lax)) = cx.body_iface_anchors.get(&ok).copied() {
                            let s = cx.sim.body_get(*b);
                            let bpos = [s[0], s[1], s[2]];
                            let bquat = [s[3], s[4], s[5], s[6]];
                            owner_world_anchor = Some((add(bpos, qrot(bquat, lpos)), lax.map(|ax| qrot(bquat, ax))));
                            break;
                        }
                    }
                    if let Some(anc) = owner_world_anchor {
                        for i in &g {
                            if !targets.contains_key(&key(*i)) {
                                cx.connector_anchors.insert(key(*i), anc);
                            }
                        }
                    }
                }
            }
            Domain::Shaft => {
                let primary =
                    owners.iter().find(|(_, t)| matches!(t, Target::Shaft(_))).or_else(|| owners.first()).cloned();
                let sid = match &primary {
                    Some((_, Target::Shaft(s))) => *s,
                    Some(_) => cx.ground_shaft()?,
                    None => {
                        if connectors.len() > 1 {
                            cx.log.push(format!(
                                "{}: connected without an inertia — added a light implicit shaft (1e-3 kg·m²)",
                                connectors.iter().map(|i| label(*i)).collect::<Vec<_>>().join(", ")
                            ));
                            cx.has_real_mech_items = true;
                            cx.sim.shaft_add(1e-3, 0.0, 0.0, false)?
                        } else {
                            cx.ground_shaft()?
                        }
                    }
                };
                for (i, t) in &owners {
                    if Some(*i) == primary.as_ref().map(|p| p.0) {
                        continue;
                    }
                    let other = match t {
                        Target::Shaft(s) => *s,
                        _ => cx.ground_shaft()?,
                    };
                    if other != sid {
                        cx.sim.shaft_couple_add(1, sid, other, -1, &[1.0], -1, -1)?;
                    }
                }
                for i in connectors {
                    refs.insert(key(i), Ref::Shaft(sid));
                }
            }
            Domain::Vehicle => {
                if let Some((_, Target::Vehicle(v))) = owners.first() {
                    for i in connectors {
                        refs.insert(key(i), Ref::Vehicle(*v));
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ pass 2: connectors
    let mut vehicles_with_terrain: Vec<i32> = vec![];
    for comp in &project.components {
        let def =
            library::def(&comp.kind).ok_or_else(|| format!("{}: unknown component kind '{}'", comp.name, comp.kind))?;
        let p = P { comp, project, case };
        let name = comp.name.as_str();
        let rf = |interface: &str| -> Option<Ref> { refs.get(&(comp.id, interface.to_string())).cloned() };
        let r = connector(&mut cx, comp, def, &p, &rf, &mut vehicles_with_terrain)
            .map_err(|e| if e.starts_with(name) { e } else { format!("{name}: {e}") });
        r?;
    }
    crate::vehicle::finish(&mut cx, &vehicles_with_terrain)?;
    crate::vehicle::attach_external_shafts(&mut cx, project, case, &refs, &targets)?;
    // electrostatics parts: materials, electrodes, charges, initial field and result channels, once all their components are known
    for eb in std::mem::take(&mut cx.electro) {
        let fin = eb.finish(&mut cx.sim, &project.study)?;
        cx.log.extend(fin.log);
        for c in fin.channels {
            cx.ch(&c.comp, &c.name, c.unit, Probe::Electro(fin.post.clone(), c.q));
        }
        cx.electro_posts.push(fin.post);
    }
    // electrical circuit (el_* components), coupled to the shafts of the power-train
    let shaft_interfaces: HashMap<(u32, String), i32> =
        refs.iter().filter_map(|(k, r)| if let Ref::Shaft(s) = r { Some((k.clone(), *s)) } else { None }).collect();
    cx.frame_interfaces =
        refs.iter().filter_map(|(k, r)| if let Ref::Frame(f) = r { Some((k.clone(), *f)) } else { None }).collect();
    cx.fe_face_interfaces = refs
        .iter()
        .filter_map(|(k, r)| if let Ref::Set(s) = r { Some((k.clone(), s.nodes.clone())) } else { None })
        .collect();
    // Snapshot whether any real mechanical Chrono entity exists before 0D domain builders run
    // (pure-0D circuit/thermal/gas builders may add a legacy dummy clock shaft if they think
    // Chrono must keep time, which we bypass below for pure-0D transient studies).
    let has_chrono_mech = cx.max_body >= 0
        || cx.has_real_mech_items
        || cx.sim.node_count() > 0
        || !cx.mp_solids.is_empty()
        || !cx.clouds.is_empty()
        || !cx.vehicles.is_empty()
        || cx.ground_shaft.is_some()
        || !cx.reaction_shafts.is_empty()
        || !cx.reaction_shafts_trans.is_empty()
        || !shaft_interfaces.is_empty();
    // All Chrono bodies, joints, FEA meshes, vehicles, and collision shapes have now been created;
    // subsequent domain builders (circuit, thermal, gas, valvetrain, CFD, SPH, MPM, refrigerant,
    // hydraulics, ROM, magnetics, hydro, sensors, tendons, hydroelastic, VBD, control) do not
    // touch Chrono's global collision envelope/margin defaults and can assemble concurrently
    // across parallel sweep / optimization workers.
    drop(_one_at_a_time);
    let mut circuit = crate::circuit::link::build(&mut cx, project, case, &shaft_interfaces)?;
    // If a hybrid AM/welding model wires lumped thermal or magnetic items exclusively to an AM
    // analysis component, strip those AM-owned items before building live Chrono thermal/mag networks.
    let am_stripped: Option<Project> = if crate::am::has_standalone_am(project)
        && project.components.iter().any(|c| {
            crate::validate::analysis_map::is_wired_to_am_analysis(project, c.id)
                && (crate::thermal_net::is_thermal(&c.kind) || crate::mag::is_magnetic(&c.kind))
        }) {
        let mut stripped = project.clone();
        let drop_ids: std::collections::HashSet<u32> = project
            .components
            .iter()
            .filter(|c| {
                crate::validate::analysis_map::is_am_analysis_comp(&c.kind)
                    || crate::validate::analysis_map::is_wired_to_am_analysis(project, c.id)
            })
            .map(|c| c.id)
            .collect();
        stripped.components.retain(|c| !drop_ids.contains(&c.id));
        stripped.connections.retain(|con| !drop_ids.contains(&con.a.comp) && !drop_ids.contains(&con.b.comp));
        Some(stripped)
    } else {
        None
    };
    let net_project = am_stripped.as_ref().unwrap_or(project);
    // lumped heat transfer network, coupled to the circuit losses and to painted FE surfaces
    let mut thermal = crate::thermal_net::build(&mut cx, net_project, case, &targets, &mut circuit, &shaft_interfaces)?;
    if let Some(th) = thermal.as_mut() {
        super::mech_heat_attach(&mut cx.mech_heat, th)?;
        if let Some(crt) = circuit.as_mut() {
            crt.attach_echem_thermal(th)?;
        }
    }
    for i in 0..cx.electro_posts.len() {
        let ep = cx.electro_posts[i].clone();
        if let Some(th) = thermal.as_mut()
            && let Some(ei) = th.ext_attach(ep.comp_id, "heat")?
        {
            ep.set_heat_ext(ei);
        }
        for th_fe in &cx.thermal_fe_parts {
            if th_fe.comp_id != ep.comp_id && ep.attach_colocated_thermal_fe(&mut cx.sim, th_fe)? {
                cx.log.push(format!(
                    "{}: coupled volumetric Joule heating to co-located thermal FE part '{}'",
                    ep.name, th_fe.name
                ));
            }
        }
        if ep.has_thermal_coupling() {
            ep.pull_temperature(&mut cx.sim, thermal.as_ref())?;
            ep.push_joule_heat(&mut cx.sim, thermal.as_mut());
        }
    }
    // gas dynamics network, coupled to the shafts and the bodies of its mechanical interfaces
    let mech_interfaces: HashMap<(u32, String), FrameRef> =
        refs.iter().filter_map(|(k, r)| if let Ref::Frame(f) = r { Some((k.clone(), *f)) } else { None }).collect();
    let mut gas = crate::gas::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &mut thermal)?;
    if let (Some(crt), Some(g)) = (circuit.as_mut(), gas.as_mut())
        && g.has_fuel_cell_links()
    {
        let states = g.fuel_cell_states();
        crt.set_echem_fc_gas_states(&states);
        let _ = crt.circuit.dc_op();
        crt.circuit.collect();
        let flows = crt.take_echem_fc_gas_flows();
        g.set_fuel_cell_flows(&flows);
        if let Some(th) = thermal.as_mut()
            && crt.has_echem_thermal()
        {
            crt.push_echem_heat(th);
        }
    }
    let weld_fe = crate::am::attach_live_weld_fe(&mut cx, project, case)?;
    // valvetrains (cams, followers, springs, valves), coupled to the camshaft shafts and the valves of the engine cylinders
    let mut valvetrain = crate::valvetrain::link::build(&mut cx, project, case, &shaft_interfaces)?;
    if let (Some(v), Some(g)) = (valvetrain.as_mut(), gas.as_mut()) {
        v.link_gas(g, project)?;
    }
    // CFD domains (omp-lbm), coupled to the bodies and shafts of their interfaces and to the thermal network
    let set_interfaces: HashMap<(u32, String), Arc<NodeSet>> = refs
        .iter()
        .filter_map(|(k, r)| if let Ref::Set(s) = r { Some((k.clone(), s.clone())) } else { None })
        .collect();
    for ep in &cx.electro_posts {
        if !ep.has_mech_coupling() {
            continue;
        }
        for el in &ep.electrodes {
            let frame = mech_interfaces.get(&(el.comp, "mech".into())).copied();
            let set = set_interfaces.get(&(el.comp, "mech".into())).cloned();
            ep.attach_mech(&mut cx.sim, el.comp, frame, set)?;
        }
        ep.init_mech(&mut cx.sim)?;
    }
    let cfd = crate::cfd::link::build(
        &mut cx,
        project,
        case,
        &shaft_interfaces,
        &mech_interfaces,
        &set_interfaces,
        &mut thermal,
    )?;
    // Lagrangian SPH fluid domains (pure-Rust DFSPH / δ-WCSPH), coupled to Chrono bodies and the thermal network
    let sph = crate::sph::link::SphRt::build(&mut cx, project, case, &mech_interfaces, &mut thermal)?;
    // MLS-MPM continuum domains (omp-mpm CubeCL GPU / Rayon CPU fallback), coupled two-way to Chrono bodies and optionally thermal
    let mpm = crate::mpm::link::build(&mut cx, project, case, &mech_interfaces, &targets, &mut thermal)?;
    if let Some(ref m) = mpm {
        let mpm_cloud_base = cx.clouds.len();
        cx.visuals.extend(m.visuals(mpm_cloud_base));
    }
    // refrigerant loops, coupled to the thermal network (heat exchanger and sensor interfaces) and the compressor shafts
    let refrig = crate::refrig::link::build(&mut cx, project, case, &shaft_interfaces, &mut thermal)?;
    // liquid hydraulic and coolant networks, coupled to the thermal network, the pump / motor shafts and the cylinder bodies
    let hyd = crate::hyd::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &mut thermal)?;
    // reduced-order models on heat interfaces (implicit in the thermal network) and on Chrono shafts
    let rom = crate::rom::couple::build(&mut cx, project, case, &shaft_interfaces, &mut thermal)?;
    // magnetics solver (0D reluctance + 2D/axi/3D FEA), coupled to circuits, Chrono shafts/bodies/FEA, and thermal
    let mut mag = crate::mag::link::build(
        &mut cx,
        net_project,
        case,
        &shaft_interfaces,
        &mech_interfaces,
        &set_interfaces,
        &mut thermal,
        &circuit,
        circuit.as_ref().map(|r| r.mag_ports.as_slice()).unwrap_or(&[]),
    )?;
    if let Some(m) = mag.as_mut() {
        m.push_forces_to_chrono(&mut cx.sim)?;
    }
    // wave hydrodynamics (TDPF) of floating bodies, lumped aerodynamic rotors, and body sensors
    let hydro = crate::hydro::link::build(&mut cx, project, case, &mech_interfaces)?;
    let aero = crate::aero::wind_rotor::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces)?;
    let mut sensors = crate::sensors::link::build(&mut cx, project, case, &mech_interfaces, &targets)?;
    if let Some(ref mut s_rt) = sensors {
        let extra = crate::am::thermal_overlay_surfaces(project, case);
        if !extra.is_empty() {
            s_rt.set_extra_fe_surfaces(extra);
        }
    }
    let mut tendon = crate::tendon::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &targets)?;
    if let Some(td) = tendon.as_mut() {
        td.pre_step(&mut cx.sim, 0.0)?;
    }
    let mut hydroelastic = crate::hydroelastic::link::build(&mut cx, project, case, &targets)?;
    if let Some(he) = hydroelastic.as_mut() {
        he.pre_step(&mut cx.sim, 0.0)?;
    }
    let mut vbd = crate::vbd::link::build(&mut cx, project, case, &targets, &mut thermal)?;
    let mut mp_next = cx.mp_solids.len();
    if let Some(vb) = vbd.as_mut() {
        vb.pre_step(&mut cx.sim, 0.0)?;
        vb.set_mp_base(mp_next);
        cx.visuals.extend(vb.visuals(mp_next));
        mp_next += vb.mesh_count();
    }
    if let Some(td) = tendon.as_mut() {
        td.set_mp_base(mp_next);
        cx.visuals.extend(td.visuals(mp_next));
    }
    // control blocks (PID) across the solvers
    let control = crate::control::build(&mut cx, project, case)?;
    if cx.interactive {
        register_domain_live_controls(
            &mut cx,
            project,
            case,
            circuit.as_ref(),
            control.as_ref(),
            gas.as_ref(),
            thermal.as_ref(),
            refrig.as_ref(),
            valvetrain.as_ref(),
            cfd.as_ref(),
            sph.as_ref(),
        );
    }
    let has_non_0d_domain = cfd.is_some()
        || sph.is_some()
        || mpm.is_some()
        || valvetrain.is_some()
        || mag.is_some()
        || hydro.is_some()
        || aero.is_some()
        || sensors.is_some()
        || tendon.is_some()
        || hydroelastic.is_some()
        || vbd.is_some();
    let has_0d_domain = circuit.is_some()
        || thermal.is_some()
        || gas.is_some()
        || refrig.is_some()
        || hyd.is_some()
        || control.is_some()
        || rom.is_some();
    let pure_0d_clock = cx.sim.is_inert()
        || (project.study.kind == crate::model::StudyKind::Transient
            && !has_chrono_mech
            && !has_non_0d_domain
            && has_0d_domain);
    if pure_0d_clock {
        // Pure non-Chrono / 0D study with zero real mechanical DOFs: advance time with the pure-Rust
        // clock and bypass dummy Chrono shaft creation and per-step `DoStepDynamics`.
        cx.sim.set_pure_clock(true);
    } else if (has_non_0d_domain || refrig.is_some() || hyd.is_some() || control.is_some()) && cx.max_body < 0 {
        // keeps the Chrono clock running for a model without bodies
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }

    // characteristic size
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for a in &cx.pts {
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
    }
    let mut size: f64 = if lo[0].is_finite() { norm(sub(hi, lo)) } else { 0.0 };
    for v in &cx.visuals {
        if let Visual::Body { dims, shape, .. } = v {
            let d = if *shape == 0 || *shape == 3 { dims[0].max(dims[1]).max(dims[2]) } else { dims[0].max(dims[1]) };
            size = size.max(d * 2.0);
        }
    }
    if !project.study.substeps.is_default() {
        let s = &project.study.substeps;
        let parts: Vec<String> = [
            ("mech", s.mech_dt),
            ("cfd", s.cfd_dt),
            ("thermal", s.thermal_dt),
            ("gas", s.gas_dt),
            ("hyd", s.hyd_dt),
            ("refrig", s.refrig_dt),
            ("mag", s.mag_dt),
            ("control", s.control_dt),
        ]
        .into_iter()
        .filter(|(_, v)| *v > 0.0)
        .map(|(k, v)| format!("{k} = {} s", crate::model::fmt_num(v)))
        .collect();
        if !parts.is_empty() {
            cx.log.push(format!("multi-rate time steps: {}", parts.join(", ")));
        }
    }
    if !pure_0d_clock {
        // Enable modified-Newton JacobianUpdate::AUTOMATIC by default for constant-dt HHT, Newmark,
        // and EulerImplicit even in SteppingMode::Fixed (dt stays fixed; Chrono auto-refactors if
        // Newton convergence degrades).
        cx.sim.set_auto_jacobian(true);
    }
    // Always expose relevant solver convergence indicators as plottable channels under "Solver".
    {
        let solver_comp = "Solver";
        if !pure_0d_clock {
            cx.ch(solver_comp, "Newton iterations", "-", Probe::Conv(0));
            cx.ch(solver_comp, "linear solver iterations", "-", Probe::Conv(1));
            cx.ch(solver_comp, "linear solver residual", "-", Probe::Conv(2));
            cx.ch(solver_comp, "max. constraint violation", "m", Probe::Conv(3));
            cx.ch(solver_comp, "Newton non-converged steps", "-", Probe::Conv(4));
            cx.ch(solver_comp, "wall time per step", "s", Probe::Conv(5));
            cx.ch(solver_comp, "real-time factor", "-", Probe::Conv(6));
            cx.ch(solver_comp, "real-time factor (Chrono mechanics only)", "-", Probe::Vt(cx.sim.diag_buf(), 0));
            cx.ch(solver_comp, "mechanics step size", "s", Probe::Conv(7));
        } else {
            cx.ch(solver_comp, "wall time per step", "s", Probe::Conv(5));
            cx.ch(solver_comp, "real-time factor", "-", Probe::Conv(6));
        }
        if (!pure_0d_clock && (cfd.is_some() || thermal.is_some() || circuit.is_some()))
            || project.study.substeps.use_power_bond()
        {
            cx.ch(solver_comp, "power-bond energy residual", "-", Probe::Conv(8));
        }
        if thermal.is_some() {
            cx.ch(solver_comp, "thermal step size", "s", Probe::Conv(9));
        }
        if circuit.is_some() {
            cx.ch(solver_comp, "circuit Newton iterations / step", "-", Probe::Conv(10));
            cx.ch(solver_comp, "circuit rejected steps", "-", Probe::Conv(11));
            cx.ch(solver_comp, "circuit unconverged steps", "-", Probe::Conv(12));
        }
        if let Some(ref cfd_rt) = cfd {
            cx.ch(solver_comp, "CFD max. lattice velocity", "-", Probe::Conv(13));
            if cfd_rt.has_strong_coupling() {
                cx.ch(solver_comp, "CFD coupling iterations", "-", Probe::Conv(14));
                cx.ch(solver_comp, "CFD coupling residual", "-", Probe::Conv(15));
            }
        }
    }
    let mut domains = crate::domain_runtime::DomainStore::new();
    domains.insert_opt(control);
    domains.insert_opt(circuit);
    domains.insert_opt(mag);
    domains.insert_opt(valvetrain);
    domains.insert_opt(gas);
    domains.insert_opt(cfd);
    domains.insert_opt(sph);
    domains.insert_opt(mpm);
    domains.insert_opt(refrig);
    domains.insert_opt(hyd);
    domains.insert_opt(rom);
    domains.insert_opt(thermal);
    domains.insert_opt(hydro);
    domains.insert_opt(aero);
    domains.insert_opt(sensors);
    domains.insert_opt(tendon);
    domains.insert_opt(hydroelastic);
    domains.insert_opt(vbd);
    let base_body_id = (cx.max_body + 1).max(0);
    if !cx.gear_preview_drives.is_empty() {
        for v in &mut cx.visuals {
            if let Visual::GearMesh { body, .. } = v
                && *body <= -2
            {
                *body = base_body_id + (-*body - 2);
            }
        }
    }
    Ok(Built {
        n_bodies: base_body_id as usize,
        sim: cx.sim,
        channels: cx.channels,
        visuals: cx.visuals,
        fe_volumes: cx.fe_volumes,
        mp_solids: cx.mp_solids,
        stress_parts: cx.stress_parts,
        plastic_parts: cx.plastic_parts,
        has_field: cx.has_field,
        electro: cx.electro_posts,
        log: cx.log,
        size: if size > 0.0 { size } else { 1.0 },
        resolved: cx.resolved,
        analyses: cx.analyses,
        arrows: cx.arrows,
        clouds: cx.clouds,
        terrains: cx.terrains,
        soil: vec![],
        vehicle_viz: cx.vehicle_viz,
        domains,
        pressure_links: cx.pressure_links,
        bearing_clearance_handles: cx.bearing_clearance_handles,
        gear_backlash_handles: cx.gear_backlash_handles,
        gear_preview_drives: cx.gear_preview_drives,
        mech_heat: cx.mech_heat,
        weld_fe,
        live_vehicles: cx.live_vehicles,
        live_controls: cx.live_controls,
        substeps: project.study.substeps.clone(),
        mr: MultiRateState::default(),
        cosim_energy: crate::cosim_energy::InterfaceEnergyLedger::default(),
        study_dt: project.study.dt.max(crate::scope::min_dt_for(project)),
        initial_gravity: project.study.gravity,
        interactive,
        initial_state: None,
        initial_checkpoint_attempted: false,
    })
}

fn tessellate_capsule_or_cone(is_capsule: bool, r: f64, h: f64, ax: usize) -> TriSurf {
    let orient = |p: [f64; 3]| -> [f32; 3] {
        match ax {
            0 => [p[2] as f32, p[1] as f32, -p[0] as f32],
            1 => [p[0] as f32, p[2] as f32, -p[1] as f32],
            _ => [p[0] as f32, p[1] as f32, p[2] as f32],
        }
    };
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let hh = 0.5 * h;
    if is_capsule {
        let (nu, nh) = (24usize, 6usize);
        let nrings = 2 * nh + 1;
        for j in 0..=nrings {
            let (ph, zoff) = if j <= nh {
                (std::f64::consts::FRAC_PI_2 * j as f64 / nh as f64, hh)
            } else {
                (std::f64::consts::FRAC_PI_2 * (1.0 + (j - nh - 1) as f64 / nh as f64), -hh)
            };
            let (sr, cz) = (r * ph.sin(), zoff + r * ph.cos());
            for i in 0..=nu {
                let th = std::f64::consts::TAU * i as f64 / nu as f64;
                verts.push(orient([sr * th.cos(), sr * th.sin(), cz]));
            }
        }
        for j in 0..nrings {
            for i in 0..nu {
                let a = (j * (nu + 1) + i) as u32;
                let b = a + (nu + 1) as u32;
                tris.push([a, b, b + 1]);
                tris.push([a, b + 1, a + 1]);
            }
        }
    } else {
        let n = 32usize;
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            verts.push(orient([r * a.cos(), r * a.sin(), -hh]));
        }
        let apex = n as u32;
        let bctr = (n + 1) as u32;
        verts.push(orient([0.0, 0.0, hh]));
        verts.push(orient([0.0, 0.0, -hh]));
        for i in 0..n {
            let a0 = i as u32;
            let b0 = ((i + 1) % n) as u32;
            tris.push([a0, b0, apex]);
            tris.push([bctr, b0, a0]);
        }
    }
    TriSurf { verts, tris }
}

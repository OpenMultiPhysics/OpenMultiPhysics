//! Boundary conditions and loads on rigid bodies, FEA nodes, and node sets
//! (supports, prescribed motion, forces, pressures, thermal BCs, electrostatic BCs).

use super::{Anchor, Ctx, P, Probe, Ref, SetRef, Visual, dot3};
use crate::chrono::FrameRef;
use crate::math::{v3_add as add, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use crate::model::FnSpec;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) mod params {
    use crate::comp_def::TIME_STUDIES;
    use crate::model::FnSpec;

    crate::define_params! {
        pub struct FixedSupportParams {
            cx: boolean("Fix X", "DOFs", true),
            cy: boolean("Fix Y", "DOFs", true),
            cz: boolean("Fix Z", "DOFs", true),
            crx: boolean("Fix rotation X", "DOFs", true)
                .help("bodies and beam/shell nodes"),
            cry: boolean("Fix rotation Y", "DOFs", true),
            crz: boolean("Fix rotation Z", "DOFs", true),
        }
    }

    crate::define_params! {
        pub struct PrescribedMotionParams {
            x: func("Displacement X", "Motion", "t [s]", "m", FnSpec::Const { v: 0.0 }),
            y: func("Displacement Y", "Motion", "t [s]", "m", FnSpec::Const { v: 0.0 }),
            z: func("Displacement Z", "Motion", "t [s]", "m", FnSpec::Sine { amp: 0.01, freq: 1.0, phase: 0.0, offset: 0.0 }),
            axis: vec3("Rotation axis", "Motion", "-", [0.0, 0.0, 1.0]),
            angle: func("Rotation angle", "Motion", "t [s]", "rad", FnSpec::Const { v: 0.0 }),
        }
    }

    crate::define_params! {
        pub struct ForceParams {
            force_type("type"): choice("Type", "Main", &["Force", "Moment"], "Force"),
            mode: choice("Definition", "Main", &["Direction × f(t)", "Components fx(t), fy(t), fz(t)"], "Direction × f(t)")
                .when("@study", TIME_STUDIES),
            dir: vec3("Direction × magnitude", "Main", "N | N·m", [0.0, 0.0, 1.0])
                .when("mode", &["Direction × f(t)"])
                .help("force (or moment) vector; in a frequency-domain study its amplitude vector"),
            fn_spec("fn"): func("Time history", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
                .when("mode", &["Direction × f(t)"])
                .when("@study", TIME_STUDIES),
            fx: func("X component", "Main", "t [s]", "N | N·m", FnSpec::Const { v: 0.0 })
                .when("mode", &["Components fx(t), fy(t), fz(t)"])
                .when("@study", TIME_STUDIES),
            fy: func("Y component", "Main", "t [s]", "N | N·m", FnSpec::Const { v: 0.0 })
                .when("mode", &["Components fx(t), fy(t), fz(t)"])
                .when("@study", TIME_STUDIES),
            fz: func("Z component", "Main", "t [s]", "N | N·m", FnSpec::Const { v: 1.0 })
                .when("mode", &["Components fx(t), fy(t), fz(t)"])
                .when("@study", TIME_STUDIES),
            point: vec3("Application point (bodies)", "Main", "m", [0.0; 3])
                .help("world coordinates at t = 0 of the material point on the body (moves with the body while keeping the force's global direction); with Body-fixed vectors or Body-fixed application point, coordinates in the body's reference frame"),
            local: boolean("Body-fixed (local) vectors", "Main", false),
            point_local: boolean("Body-fixed application point (local coords)", "Main", false)
                .when("type", &["Force"])
                .when("local", &["false"])
                .help("Interpret 'point' directly in the body's reference frame while the force vector keeps its global direction."),
            point_space_fixed: boolean("Space-fixed application point (world-pinned)", "Main", false)
                .when("type", &["Force"])
                .when("local", &["false"])
                .when("point_local", &["false"])
                .help("Keep the application point frozen in world coordinates as the body translates (adds Eulerian torque (point − x_body) × F)."),
            distribute: choice("On node sets", "Main", &["Total (split equally)", "Per node"], "Total (split equally)"),
        }
    }

    crate::define_params! {
        pub struct PressureParams {
            p: num("Pressure", "Main", "Pa", 1000.0)
                .help("pressure (amplitude in a frequency-domain study)"),
            fn_spec("fn"): func("Time history", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
                .when("@study", TIME_STUDIES),
            flip: boolean("Reverse direction", "Main", false),
            follower: boolean("Follower load (deformed area)", "Main", false)
                .help("Update pressure direction and area with the deformed surface triangles and assemble the exact analytical load-stiffness Jacobian for nonlinear 3D FE solids (not supported on multiphysics parts)."),
            source_channel: text("Pressure channel (optional)", "Main", "")
                .help("Optional result channel ('Component | channel', e.g. 'Enclosure | pressure' [Pa]) driving the live pressure load Δp(t) = p_channel(t) − p_ref in Transient studies; leave empty to use 'p · fn(t)'."),
            p_ref: num("Reference pressure p_ref", "Main", "Pa", 0.0)
                .help("Reference/ambient pressure p_ref [Pa] subtracted from 'source_channel' to form the net gauge pressure load Δp = p_channel − p_ref."),
        }
    }

    crate::define_params! {
        pub struct TemperatureBcParams {
            temp("T"): func("Temperature", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 }),
        }
    }

    crate::define_params! {
        pub struct HeatFluxBcParams {
            q: func("Heat flux", "Main", "t [s]", "W/m²", FnSpec::Const { v: 1e4 }),
        }
    }

    crate::define_params! {
        pub struct ConvectionBcParams {
            h: num("Heat transfer coefficient h", "Main", "W/(m²·K)", 25.0),
            t_inf("Tinf"): func("Fluid temperature", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 }),
        }
    }

    crate::define_params! {
        pub struct RadiationBcParams {
            t_env("Tenv"): func("Environment temperature", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 }),
            emissivity: num("Emissivity", "Main", "-", 1.0),
        }
    }

    crate::define_params! {
        pub struct HeatSourceParams {
            q: func("Heat generation", "Main", "t [s]", "W/m³", FnSpec::Const { v: 1e5 }),
        }
    }

    crate::define_params! {
        pub struct VoltageBcParams {
            v("V"): func("Potential", "Main", "t [s]", "V", FnSpec::Const { v: 100.0 })
                .help("ignored when the pin is wired to a circuit"),
        }
    }

    crate::define_params! {
        pub struct SpaceChargeParams {
            rho: func("Charge density", "Main", "t [s]", "C/m³", FnSpec::Const { v: 1e-6 }),
        }
    }

    crate::define_params! {
        pub struct SurfaceChargeParams {
            sigma_s: func("Surface charge density", "Main", "t [s]", "C/m²", FnSpec::Const { v: 1e-6 }),
        }
    }

    crate::define_params! {
        pub struct DielectricRegionParams {
            eps: num("Permittivity", "Main", "F/m", 8.854e-12),
            sigma: num("Conductivity", "Main", "S/m", 0.0),
        }
    }
}

/// Runtime link driving a `pressure` load from another component's result channel
/// (`source_channel`, e.g. `"Enclosure | pressure"` [Pa]): sets the Chrono load function `fid`
/// to the gauge pressure $\Delta p(t) = p_{\text{channel}}(t) - p_{\text{ref}}$ [Pa] each step.
#[derive(Clone, Debug)]
pub struct PressureChannelLink {
    pub comp: String,
    pub channel_spec: String,
    pub p_ref: f64,
    pub fid: i32,
    pub ch_idx: Option<usize>,
}

/// Evaluates all channel-driven pressure loads (`pressure` with `source_channel` set) and pushes
/// the live gauge pressure $\Delta p = p_{\text{channel}} - p_{\text{ref}}$ [Pa] into each
/// load's Chrono function handle before Chrono steps.
pub(crate) fn update_pressure_links(b: &mut super::Built) -> Result<(), String> {
    if b.pressure_links.is_empty() {
        return Ok(());
    }
    for link in &mut b.pressure_links {
        if link.ch_idx.is_none() {
            let (c, n) = link
                .channel_spec
                .split_once('|')
                .map(|(a, b)| (a.trim(), b.trim()))
                .ok_or_else(|| {
                    format!(
                        "{}: source_channel '{}' must be formatted as 'Component | channel'",
                        link.comp, link.channel_spec
                    )
                })?;
            let found = b
                .channels
                .iter()
                .position(|ch| ch.comp == c && ch.name == n)
                .or_else(|| {
                    let cands: Vec<usize> = b
                        .channels
                        .iter()
                        .enumerate()
                        .filter(|(_, ch)| ch.comp == c && ch.name.contains(n))
                        .map(|(i, _)| i)
                        .collect();
                    if cands.len() == 1 { Some(cands[0]) } else { None }
                })
                .ok_or_else(|| {
                    format!("{}: source_channel '{}' not found among model channels", link.comp, link.channel_spec)
                })?;
            link.ch_idx = Some(found);
        }
    }
    let mut updates: Vec<(i32, f64)> = Vec::with_capacity(b.pressure_links.len());
    {
        let super::Built { sim, channels, domains, pressure_links, .. } = b;
        let mut cache = domains.eval_cache(Default::default());
        for link in pressure_links.iter() {
            if let Some(ci) = link.ch_idx {
                let p_val = super::eval_probe(sim, &mut cache, &channels[ci].probe);
                if p_val.is_finite() {
                    updates.push((link.fid, p_val - link.p_ref));
                }
            }
        }
    }
    for (fid, dp) in updates {
        b.sim.function_set_const(fid, dp);
    }
    Ok(())
}

pub(super) fn boundary_condition(
    cx: &mut Ctx,
    comp: &crate::model::Component,
    kind: &str,
    p: &P,
    r: &Ref,
) -> Result<(), String> {
    let name = comp.name.as_str();
    let marker_at = |cx: &mut Ctx, r: &Ref| -> Anchor {
        match r {
            Ref::Frame(FrameRef::Body(b)) => Anchor { body: *b, local: [0.0; 3] },
            Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) => {
                let q = cx.sim.node_get(*n);
                Anchor { body: -1, local: [q[0], q[1], q[2]] }
            }
            Ref::Set(s) => Anchor { body: -1, local: s.center },
            _ => Anchor { body: -1, local: [0.0; 3] },
        }
    };
    let glyph = match kind {
        "fixed_support" => '⊓',
        "prescribed_motion" => '⇝',
        "force" => 'F',
        "pressure" => 'P',
        "temperature_bc" => 'T',
        "heat_flux_bc" => 'q',
        "convection_bc" => 'h',
        "radiation_bc" => '☀',
        "heat_source" | "heat_source_moving" => '♨',
        _ => 'V',
    };
    let at = marker_at(cx, r);
    cx.visuals.push(Visual::Marker { at, comp: comp.id, name: name.into(), kind: glyph });
    let thermal_only = |what: &str| {
        format!(
            "{what} needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction); it is connected to {}",
            describe(r)
        )
    };
    match kind {
        "fixed_support" => {
            let fs = params::FixedSupportParams::try_read(p)?;
            let mask: [f64; 6] = [fs.cx, fs.cy, fs.cz, fs.crx, fs.cry, fs.crz].map(|b| b as i32 as f64);
            let all = mask.iter().all(|m| *m > 0.5);
            match r {
                Ref::Frame(FrameRef::Ground) => {
                    cx.log.push(format!("{name}: connected to ground only — nothing to support"))
                }
                // a boundary node of a modally reduced part keeps the constraint: the reduction needs its DOFs
                Ref::Frame(FrameRef::Node(n))
                    if all && !cx.modal_node_ranges.iter().any(|&(f, c)| (f..f + c).contains(n)) =>
                {
                    // fully fixed single node (rotational FE node, e.g. a beam end): exact, like the node-set path, instead
                    // of a penalty / Lagrange constraint (which is stiffness-limited with diagonal lumping and explicit steps)
                    cx.sim.node_fix(*n, true);
                    cx.support_channels(name, &[], &[*n], None, true)?;
                }
                Ref::Frame(f @ (FrameRef::Body(_) | FrameRef::Node(_))) => {
                    let id = cx.sim.support_add(*f, mask)?;
                    cx.reaction_channels(name, id, false);
                }
                Ref::NodeXyz(n) => {
                    let (mut items, mut fixed) = (vec![], vec![]);
                    let reduced = cx.modal_node_ranges.iter().any(|&(f, c)| (f..f + c).contains(n));
                    let rot_mask = [mask[3], mask[4], mask[5]];
                    let any_trans = mask[..3].iter().any(|m| *m > 0.5);
                    let any_rot = rot_mask.iter().any(|m| *m > 0.5);
                    if all && !reduced {
                        cx.sim.node_fix(*n, true);
                        fixed.push(*n);
                    } else {
                        if reduced && any_trans {
                            items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                        } else if mask[..3].iter().all(|m| *m > 0.5) {
                            if let Some(id) = cx.sim.node_fix_pos(*n)? {
                                items.push(id);
                            } else {
                                fixed.push(*n);
                            }
                        } else if any_trans {
                            items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                        }
                        if any_rot {
                            cx.sim.node_slope_support_add(*n, rot_mask)?;
                        }
                    }
                    cx.support_channels(name, &items, &fixed, None, false)?;
                }
                Ref::Set(s) => {
                    if s.scalar {
                        return Err("scalar-field parts have no displacements to support".into());
                    }
                    if let Some(m) = s.mp {
                        // solid nodes carry translations only (the rotation flags do not apply): all three fixed is
                        // the exact fixed-node path, a partial set of axes (symmetry plane, roller) is a per-axis
                        // constraint u_axis = 0 (bit mask x = 1, y = 2, z = 4)
                        let axes = (mask[0] > 0.5) as i32 | ((mask[1] > 0.5) as i32) << 1 | ((mask[2] > 0.5) as i32) << 2;
                        match axes {
                            0 => cx.log.push(format!("{name}: no translation is fixed; the support does nothing")),
                            7 => cx.sim.mp_nodes_bc(m, &s.nodes, 0, 0.0, -1)?,
                            _ => cx.sim.mp_nodes_bc_mask(m, &s.nodes, axes)?,
                        }
                        if axes != 0 {
                            cx.support_channels(name, &[], &s.nodes, Some(m), false)?;
                        }
                    } else {
                        let (mut items, mut fixed) = (vec![], vec![]);
                        // boundary nodes of a modally reduced part keep a constraint link (as in the single-node case above): nodes
                        // fixed in the full state drop out of the degrees of freedom the reduction works on, and the reduced part
                        // then moves as a free body
                        let reduced = s
                            .nodes
                            .first()
                            .is_some_and(|n| cx.modal_node_ranges.iter().any(|&(f, c)| (f..f + c).contains(n)));
                        let rot_mask = [mask[3], mask[4], mask[5]];
                        let any_trans = mask[..3].iter().any(|m| *m > 0.5);
                        let any_rot = rot_mask.iter().any(|m| *m > 0.5);
                        for n in &s.nodes {
                            if all && !reduced {
                                cx.sim.node_fix(*n, true);
                                fixed.push(*n);
                            } else if s.rot {
                                items.push(cx.sim.support_add(FrameRef::Node(*n), mask)?);
                            } else {
                                if reduced && any_trans {
                                    items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                                } else if mask[..3].iter().all(|m| *m > 0.5) {
                                    if let Some(id) = cx.sim.node_fix_pos(*n)? {
                                        items.push(id);
                                    } else {
                                        fixed.push(*n);
                                    }
                                } else if any_trans {
                                    items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                                }
                                if any_rot {
                                    cx.sim.node_slope_support_add(*n, rot_mask)?;
                                }
                            }
                        }
                        // BST shells have no rotational node coordinates: fixed rotations clamp the boundary edges
                        if !s.rot && s.part_dim == 2 && mask[3..].iter().all(|m| *m > 0.5) {
                            let k = cx.sim.bst_clamp_edges(&s.nodes)?;
                            if k > 0 {
                                cx.log.push(format!("{name}: {k} boundary edges of BST shells clamped"));
                            }
                        }
                        cx.support_channels(name, &items, &fixed, None, s.rot)?;
                    }
                }
                _ => return Err(format!("cannot support {}", describe(r))),
            }
        }
        "prescribed_motion" => {
            let pm = params::PrescribedMotionParams::try_read(p)?;
            let all_zero = pm.x == (FnSpec::Const { v: 0.0 })
                && pm.y == (FnSpec::Const { v: 0.0 })
                && pm.z == (FnSpec::Const { v: 0.0 })
                && pm.angle == (FnSpec::Const { v: 0.0 });
            let mut motion_fn =
                |key: &str, lbl: &str, unit: &str, dmin: f64, dmax: f64, spec: &FnSpec| -> Result<i32, String> {
                    if !cx.interactive {
                        return cx.func_or(spec, 0.0);
                    }
                    if all_zero || *spec != (FnSpec::Const { v: 0.0 }) {
                        cx.func_live(p.project, comp.id, name, kind, key, lbl, unit, dmin, dmax, true, spec)
                    } else {
                        Ok(-1)
                    }
                };
            let fx = motion_fn("x", "Displacement X", "m", -1.0, 1.0, &pm.x)?;
            let fy = motion_fn("y", "Displacement Y", "m", -1.0, 1.0, &pm.y)?;
            let fz = motion_fn("z", "Displacement Z", "m", -1.0, 1.0, &pm.z)?;
            let fa =
                motion_fn("angle", "Rotation angle", "rad", -std::f64::consts::PI, std::f64::consts::PI, &pm.angle)?;
            let b = match r {
                Ref::Frame(FrameRef::Body(b)) => *b,
                Ref::Frame(FrameRef::Ground) => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                other => match other {
                    Ref::Set(s) if s.mp.is_some() => {
                        let b = cx.aux_body(s.center)?;
                        cx.sim.mp_nodes_bc(s.mp.unwrap(), &s.nodes, 2, b as f64, -1)?;
                        b
                    }
                    _ => match cx.frame_of(other)? {
                        FrameRef::Body(b) => b,
                        FrameRef::Node(n) => {
                            let q = cx.sim.node_get(n);
                            let b = cx.aux_body([q[0], q[1], q[2]])?;
                            cx.sim.node_attach(n, b)?;
                            b
                        }
                        FrameRef::Ground => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                    },
                },
            };
            let id = cx.sim.motion_add(b, fx, fy, fz, pm.axis, fa)?;
            // imposed displacement / rotation and their rates, then the reaction of the imposed motion
            for (l, spec, fid) in [("x", &pm.x, fx), ("y", &pm.y, fy), ("z", &pm.z, fz)] {
                let f = if fid >= 0 { fid } else { cx.func(spec)? };
                cx.ch(name, &format!("imposed displacement {l}"), "m", Probe::Func(f, 1.0));
                cx.ch(name, &format!("imposed velocity {l}"), "m/s", Probe::FuncDer(f, 1.0));
            }
            let fa_ch = if fa >= 0 { fa } else { cx.func(&pm.angle)? };
            cx.ch(name, "imposed rotation angle", "rad", Probe::Func(fa_ch, 1.0));
            cx.ch(name, "imposed angular velocity", "rad/s", Probe::FuncDer(fa_ch, 1.0));
            cx.reaction_channels(name, id, false);
        }
        "force" => {
            let fp = params::ForceParams::try_read(p)?;
            let torque = fp.force_type == "Moment";
            let comp_mode = fp.mode.starts_with("Components");
            let comps: Vec<([f64; 3], FnSpec, &str)> = if comp_mode {
                vec![
                    ([1.0, 0.0, 0.0], fp.fx.clone(), "fx"),
                    ([0.0, 1.0, 0.0], fp.fy.clone(), "fy"),
                    ([0.0, 0.0, 1.0], fp.fz.clone(), "fz"),
                ]
            } else {
                vec![(fp.dir, fp.fn_spec.clone(), "fn")]
            };
            let unit = if torque { "N·m" } else { "N" };
            let (dmin, dmax) = if torque { (-50.0, 50.0) } else { (-100.0, 100.0) };
            for (k, (d, f, key)) in comps.iter().enumerate() {
                if *f == (FnSpec::Const { v: 0.0 }) && comps.len() > 1 {
                    continue;
                }
                let ctrl_lbl = if comps.len() > 1 {
                    format!("{} {}", if torque { "Moment" } else { "Force" }, ["X", "Y", "Z"][k])
                } else {
                    if torque { "Moment" } else { "Force" }.to_string()
                };
                let fid = cx.func_live(p.project, comp.id, name, kind, key, &ctrl_lbl, unit, dmin, dmax, false, f)?;
                let mag = norm(*d);
                let lbl = if comps.len() > 1 {
                    format!("applied {} {}", if torque { "moment" } else { "force" }, ["x", "y", "z"][k])
                } else {
                    format!("applied {}", if torque { "moment" } else { "force" })
                };
                cx.ch(name, &lbl, unit, Probe::Func(fid, mag));
                if comps.len() == 1 && d.iter().filter(|c| c.abs() > 1e-12).count() > 1 {
                    // direction × f(t): the components of the vector as well
                    for (j, ax) in ["x", "y", "z"].iter().enumerate() {
                        cx.ch(
                            name,
                            &format!("{lbl} {ax}{}", if fp.local { " (body frame)" } else { "" }),
                            unit,
                            Probe::Func(fid, d[j]),
                        );
                    }
                }
                match r {
                    Ref::Frame(FrameRef::Body(b)) => {
                        let pt_in = fp.point;
                        let (pt, mode) = if fp.local {
                            (pt_in, 1)
                        } else if torque {
                            (pt_in, 0)
                        } else if fp.point_local {
                            (pt_in, 2)
                        } else if fp.point_space_fixed {
                            (pt_in, 0)
                        } else {
                            // Default: `point` is given in world coordinates at t = 0 and attached
                            // to that material point on the body (mode 2) so translating bodies do
                            // not accumulate a spurious (-Δx) × F torque while the force keeps its
                            // global direction.
                            let st = cx.sim.body_get(*b);
                            let p_ref0 = [st[0], st[1], st[2]];
                            let q_ref0 = [st[3], st[4], st[5], st[6]];
                            (quat_rotate_back(q_ref0, sub(pt_in, p_ref0)), 2)
                        };
                        cx.sim.body_load_ex(*b, torque, pt, *d, mode, fid)?;
                    }
                    Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) if !torque => {
                        cx.sim.node_load(*n, *d, fid)?;
                    }
                    Ref::Set(s) if !torque => {
                        if s.scalar {
                            return Err("forces cannot act on a scalar-field part".into());
                        }
                        let per_node = fp.distribute.starts_with("Per");
                        // total force on a surface: shared like a uniform traction (consistent nodal
                        // loads over the faces); otherwise, or per node, equal shares
                        let mut shares: Vec<(i32, f64)> = vec![];
                        if !per_node && !s.facets.is_empty() {
                            let pos_map: HashMap<i32, [f64; 3]> = s.nodes.iter().copied().zip(s.pos.iter().copied()).collect();
                            let mut acc: HashMap<i32, f64> = HashMap::new();
                            let mut area = 0.0;
                            for (nodes, a) in &s.facets {
                                let fa = norm(*a);
                                area += fa;
                                if (nodes.len() == 6 || nodes.len() == 8) && fa > 0.0 && nodes.iter().all(|n| pos_map.contains_key(n)) {
                                    let pts: Vec<[f64; 3]> = nodes.iter().map(|n| pos_map[n]).collect();
                                    let mut na = crate::fe::curved_facet_nodal_areas(&pts);
                                    let na_sum = na.iter().fold([0.0; 3], |s0, v| add(s0, *v));
                                    if dot3(na_sum, *a) < 0.0 {
                                        for v in &mut na {
                                            *v = scale(*v, -1.0);
                                        }
                                    }
                                    let n_hat = scale(*a, 1.0 / fa);
                                    for (n, av) in nodes.iter().zip(&na) {
                                        *acc.entry(*n).or_insert(0.0) += dot3(*av, n_hat);
                                    }
                                } else {
                                    for (n, w) in nodes.iter().zip(facet_weights(nodes.len())) {
                                        *acc.entry(*n).or_insert(0.0) += w * fa;
                                    }
                                }
                            }
                            if area > 0.0 {
                                let mut v: Vec<(i32, f64)> = acc.into_iter().map(|(n, w)| (n, w / area)).collect();
                                v.sort_by_key(|x| x.0);
                                shares = v;
                            }
                        }
                        if shares.is_empty() {
                            let per = if per_node { 1.0 } else { 1.0 / s.nodes.len().max(1) as f64 };
                            shares = s.nodes.iter().map(|n| (*n, per)).collect();
                        }
                        for (n, w) in shares {
                            match s.mp {
                                Some(m) => cx.sim.mp_node_load(m, n, scale(*d, w), fid)?,
                                None => {
                                    cx.sim.node_load(n, scale(*d, w), fid)?;
                                }
                            }
                        }
                    }
                    Ref::Frame(FrameRef::Ground) => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                    other => {
                        // moments on nodes / node sets act through a rigid spider frame (a rotational
                        // node gets a small auxiliary body welded to it)
                        let b = match other {
                            Ref::Frame(FrameRef::Node(n)) => {
                                let key = 1_000_000_000 + *n as usize;
                                match cx.aux.get(&key) {
                                    Some(b) => *b,
                                    None => {
                                        let q = cx.sim.node_get(*n);
                                        let b = cx.aux_body([q[0], q[1], q[2]])?;
                                        cx.sim.node_attach(*n, b)?;
                                        cx.aux.insert(key, b);
                                        b
                                    }
                                }
                            }
                            _ => cx.frame_of(other)?.body_id().unwrap_or(-1),
                        };
                        cx.sim.body_load(b, torque, [0.0; 3], *d, false, fid)?;
                    }
                }
            }
        }
        "pressure" => {
            let Ref::Set(s) = r else {
                return Err(format!(
                    "needs a surface (shell part, plate surface or solid connection area), not {}",
                    describe(r)
                ));
            };
            if s.facets.is_empty() {
                return Err(format!("{} has no boundary faces / shell elements to load", s.label));
            }
            let pp = params::PressureParams::try_read(p)?;
            let src_ch = pp.source_channel.trim().to_string();
            let (fid, pr) = if !src_ch.is_empty() {
                // Channel-driven pressure: unit consistent nodal forces scaled by live gauge
                // pressure Δp(t) = p_channel(t) − p_ref [Pa] pushed into `fid` every step.
                let fid = cx.sim.function(0, &[0.0])?;
                cx.pressure_links.push(PressureChannelLink {
                    comp: name.to_string(),
                    channel_spec: src_ch,
                    p_ref: pp.p_ref,
                    fid,
                    ch_idx: None,
                });
                (fid, if pp.flip { -1.0 } else { 1.0 })
            } else {
                let fid = cx.func_live(
                    p.project,
                    comp.id,
                    name,
                    kind,
                    "fn",
                    "Pressure scale",
                    "-",
                    0.0,
                    2.0,
                    false,
                    &pp.fn_spec,
                )?;
                (fid, pp.p * if pp.flip { -1.0 } else { 1.0 })
            };
            let pos_map: HashMap<i32, [f64; 3]> = s.nodes.iter().copied().zip(s.pos.iter().copied()).collect();
            let mut total = [0.0; 3];
            let mut acc: HashMap<i32, [f64; 3]> = HashMap::new();
            let mut follower_tris: Vec<i32> = Vec::new();
            for (nodes, a) in &s.facets {
                // Consistent nodal loads of a uniform pressure:
                //   f_a = -\int_{\Gamma_e} p N_a(\xi,\eta) (x_{,\xi} \times x_{,\eta}) d\xi d\eta
                // Evaluated directly via surface Gauss quadrature on curved quadratic Tri6/Quad8
                // (and warped Quad4) facets; falls back to linear facet_weights when node coords
                // are unavailable.
                if pp.follower {
                    let tris: Vec<[i32; 3]> = match nodes.as_slice() {
                        [n0, n1, n2] => vec![[*n0, *n1, *n2]],
                        [n0, n1, n2, n3] => vec![[*n0, *n1, *n2], [*n0, *n2, *n3]],
                        [n0, n1, n2, n3, n4, n5] => {
                            vec![[*n0, *n3, *n5], [*n3, *n1, *n4], [*n5, *n4, *n2], [*n3, *n4, *n5]]
                        }
                        [n0, n1, n2, n3, m01, m12, m23, m30] => vec![
                            [*n0, *m01, *m30],
                            [*m01, *n1, *m12],
                            [*m12, *n2, *m23],
                            [*m23, *n3, *m30],
                            [*m01, *m12, *m30],
                            [*m12, *m23, *m30],
                        ],
                        _ => vec![],
                    };
                    for mut tri in tris {
                        if let (Some(&p0), Some(&p1), Some(&p2)) =
                            (pos_map.get(&tri[0]), pos_map.get(&tri[1]), pos_map.get(&tri[2]))
                        {
                            let e1 = sub(p1, p0);
                            let e2 = sub(p2, p0);
                            let n_tri = [
                                e1[1] * e2[2] - e1[2] * e2[1],
                                e1[2] * e2[0] - e1[0] * e2[2],
                                e1[0] * e2[1] - e1[1] * e2[0],
                            ];
                            if dot3(n_tri, *a) < 0.0 {
                                tri.swap(1, 2);
                                total = add(total, scale(n_tri, pr / 2.0));
                            } else {
                                total = add(total, scale(n_tri, -pr / 2.0));
                            }
                            follower_tris.extend_from_slice(&tri);
                        }
                    }
                    continue;
                }
                if matches!(nodes.len(), 4 | 6 | 8) && nodes.iter().all(|n| pos_map.contains_key(n)) {
                    let pts: Vec<[f64; 3]> = nodes.iter().map(|n| pos_map[n]).collect();
                    let mut na = crate::fe::curved_facet_nodal_areas(&pts);
                    let na_sum = na.iter().fold([0.0; 3], |s0, v| add(s0, *v));
                    if dot3(na_sum, *a) < 0.0 {
                        for v in &mut na {
                            *v = scale(*v, -1.0);
                        }
                    }
                    for (n, av) in nodes.iter().zip(&na) {
                        let f = scale(*av, -pr);
                        let e = acc.entry(*n).or_insert([0.0; 3]);
                        *e = add(*e, f);
                        total = add(total, f);
                    }
                } else {
                    for (n, w) in nodes.iter().zip(facet_weights(nodes.len())) {
                        let f = scale(*a, -pr * w);
                        let e = acc.entry(*n).or_insert([0.0; 3]);
                        *e = add(*e, f);
                    }
                    total = add(total, scale(*a, -pr));
                }
            }
            if pp.follower {
                if follower_tris.is_empty() {
                    return Err(format!("{name}: no triangularizable boundary facets for follower pressure"));
                }
                match s.mp {
                    Some(m) => cx.sim.mp_pressure_follower_add(m, &follower_tris, -pr, fid)?,
                    None => cx.sim.fea_pressure_follower_add(&follower_tris, -pr, fid)?,
                };
            } else {
                for (n, f) in acc {
                    match s.mp {
                        Some(m) => cx.sim.mp_node_load(m, n, f, fid)?,
                        None => {
                            cx.sim.node_load(n, f, fid)?;
                        }
                    }
                }
            }
            cx.ch(name, "applied pressure", "Pa", Probe::Func(fid, pr));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("resultant force {l}"), "N", Probe::Func(fid, total[k]));
            }
            cx.ch(name, "resultant force |F|", "N", Probe::Func(fid, norm(total)));
        }
        "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source" | "heat_source_moving"
        | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
            let Ref::Set(s) = r else { return Err(thermal_only("this boundary condition")) };
            if matches!(kind, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region") {
                // electrostatics: collected on the part's builder, set up in Chrono once the part is complete
                if !s.scalar || s.thermal {
                    return Err("needs an electrostatics part (Scalar field: electrostatics)".into());
                }
                let Some(eb) = cx.electro.iter_mut().find(|e| s.nodes.first().map(|n| e.owns(*n)).unwrap_or(false))
                else {
                    return Err("is not on an electrostatics part".into());
                };
                match kind {
                    "voltage_bc" => {
                        let vp = params::VoltageBcParams::try_read(p)?;
                        let wired = p.project.connections.iter().any(|c| {
                            (c.a.comp == comp.id && c.a.interface == "pin")
                                || (c.b.comp == comp.id && c.b.interface == "pin")
                        });
                        eb.add_electrode(comp.id, name, &s.nodes, vp.v, wired)?;
                    }
                    "space_charge" => {
                        let sp = params::SpaceChargeParams::try_read(p)?;
                        eb.add_volume_charge(name, &s.elems, sp.rho)?;
                    }
                    "surface_charge" => {
                        let sp = params::SurfaceChargeParams::try_read(p)?;
                        eb.add_surface_charge(name, &s.facets, sp.sigma_s)?;
                    }
                    _ => {
                        let dp = params::DielectricRegionParams::try_read(p)?;
                        let vol = eb.set_region(name, &s.elems, dp.eps, dp.sigma)?;
                        cx.ch(name, "region volume", "m³", Probe::Value(vol));
                    }
                }
                return Ok(());
            }
            if !s.thermal {
                return Err(thermal_only("this thermal boundary condition"));
            }
            match (kind, s.mp, s.scalar) {
                ("temperature_bc", Some(m), _) => {
                    let tp = params::TemperatureBcParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "T",
                        "Temperature",
                        "K",
                        200.0,
                        500.0,
                        false,
                        &tp.temp,
                    )?;
                    cx.sim.mp_nodes_bc(m, &s.nodes, 1, 1.0, f)?;
                    // imposed temperature, resulting surface temperature and the heat flow the boundary feeds into the part
                    cx.ch(name, "imposed temperature", "K", Probe::Func(f, 1.0));
                    let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone(), weights: vec![] });
                    cx.ch(name, "surface temperature (mean)", "K", Probe::SetTemp(sr, 2));
                    let mon = cx.sim.monitor_add(0, m, &s.nodes)?;
                    cx.ch(name, "heat flow into part", "W", Probe::Monitor(mon, 0));
                }
                ("temperature_bc", None, true) => {
                    let tp = params::TemperatureBcParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "T",
                        "Temperature",
                        "K",
                        200.0,
                        500.0,
                        false,
                        &tp.temp,
                    )?;
                    for n in &s.nodes {
                        cx.sim.node_scalar_bc(*n, true, 1.0, f)?;
                    }
                    cx.ch(name, "imposed temperature", "K", Probe::Func(f, 1.0));
                    cx.ch(name, "surface temperature (mean)", "K", Probe::Field(Arc::new(s.nodes.clone()), 2));
                }
                ("heat_flux_bc" | "convection_bc" | "radiation_bc", Some(m), _) => {
                    let (ty, key, lbl, unit, dmin, dmax, par, spec, coef_per_area) = match kind {
                        "heat_flux_bc" => {
                            let hp = params::HeatFluxBcParams::try_read(p)?;
                            (2, "q", "Heat flux", "W/m²", -10_000.0, 10_000.0, vec![], hp.q, 0.0)
                        }
                        "convection_bc" => {
                            let cp = params::ConvectionBcParams::try_read(p)?;
                            (3, "Tinf", "Fluid temperature", "K", 200.0, 500.0, vec![cp.h], cp.t_inf, cp.h)
                        }
                        _ => {
                            let rp = params::RadiationBcParams::try_read(p)?;
                            (
                                5,
                                "Tenv",
                                "Environment temp",
                                "K",
                                200.0,
                                500.0,
                                vec![rp.emissivity],
                                rp.t_env,
                                rp.emissivity * 5.670374419e-8,
                            )
                        }
                    };
                    let f = cx.func_live(p.project, comp.id, name, kind, key, lbl, unit, dmin, dmax, false, &spec)?;
                    if s.facet_elems.is_empty() {
                        return Err(format!("{} has no boundary faces", s.label));
                    }
                    let nc = s.facet_elems[0].1.len();
                    let elems: Vec<i32> = s.facet_elems.iter().map(|x| x.0).collect();
                    let corners: Vec<i32> = s.facet_elems.iter().flat_map(|x| x.1.clone()).collect();
                    cx.sim.mp_faces_bc(m, &elems, &corners, nc, ty, &par, f)?;
                    // applied flux / fluid or environment temperature, surface temperature and the heat flow into the part
                    let area: f64 = s.facets.iter().map(|(_, a)| norm(*a)).sum();
                    cx.ch(name, "loaded area", "m²", Probe::Value(area));
                    let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone(), weights: vec![] });
                    match kind {
                        "heat_flux_bc" => {
                            cx.ch(name, "applied heat flux", "W/m²", Probe::Func(f, 1.0));
                            cx.ch(name, "heat flow into part", "W", Probe::Func(f, area));
                        }
                        _ => {
                            let rad = kind == "radiation_bc";
                            let coef = coef_per_area * area;
                            cx.ch(
                                name,
                                if rad { "environment temperature" } else { "fluid temperature" },
                                "K",
                                Probe::SurfHeat { set: sr.clone(), fid: f, coef, rad, what: 1 },
                            );
                            cx.ch(name, "surface temperature (mean)", "K", Probe::SetTemp(sr.clone(), 2));
                            cx.ch(
                                name,
                                "heat flow into part",
                                "W",
                                Probe::SurfHeat { set: sr, fid: f, coef, rad, what: 0 },
                            );
                        }
                    }
                }
                ("heat_flux_bc", None, true) => {
                    // lumped nodal heat input q·A/n
                    let hp = params::HeatFluxBcParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "q",
                        "Heat flux",
                        "W/m²",
                        -10_000.0,
                        10_000.0,
                        false,
                        &hp.q,
                    )?;
                    let mut acc: HashMap<i32, f64> = HashMap::new();
                    for (nodes, a) in &s.facets {
                        for n in nodes {
                            *acc.entry(*n).or_insert(0.0) += norm(*a) / nodes.len() as f64;
                        }
                    }
                    let area: f64 = acc.values().sum();
                    for (n, w) in acc {
                        cx.sim.node_scalar_bc(n, false, w, f)?;
                    }
                    cx.ch(name, "applied heat flux", "W/m²", Probe::Func(f, 1.0));
                    cx.ch(name, "heat flow into part", "W", Probe::Func(f, area));
                    cx.ch(name, "surface temperature (mean)", "K", Probe::Field(Arc::new(s.nodes.clone()), 2));
                }
                ("heat_source", Some(m), _) => {
                    let hs = params::HeatSourceParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "q",
                        "Heat generation",
                        "W/m³",
                        0.0,
                        1e6,
                        false,
                        &hs.q,
                    )?;
                    cx.sim.mp_volume_bc(m, &s.elems, f)?;
                    let vol = cx.sim.mp_volume(m, &s.elems);
                    cx.ch(name, "applied heat generation", "W/m³", Probe::Func(f, 1.0));
                    cx.ch(name, "heat power", "W", Probe::Func(f, vol));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source", None, true) => {
                    let hs = params::HeatSourceParams::try_read(p)?;
                    let f = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "q",
                        "Heat generation",
                        "W/m³",
                        0.0,
                        1e6,
                        false,
                        &hs.q,
                    )?;
                    for (n, v) in s.nodes.iter().zip(&s.node_vol) {
                        cx.sim.node_scalar_bc(*n, false, *v, f)?;
                    }
                    let vol: f64 = s.node_vol.iter().sum();
                    cx.ch(name, "applied heat generation", "W/m³", Probe::Func(f, 1.0));
                    cx.ch(name, "heat power", "W", Probe::Func(f, vol));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source_moving", Some(m), _) => {
                    let src = crate::am::heat_source_from_component(&p, p.project.study.t_end)?;
                    let (src_kind, params) = crate::am::moving_source_loader_params(&src, &s.pos);
                    let mut wps = Vec::with_capacity(src.waypoints.len() * 8);
                    for w in &src.waypoints {
                        wps.extend_from_slice(&[
                            w.t_s, w.pos_m[0], w.pos_m[1], w.pos_m[2], w.up[0], w.up[1], w.up[2], w.power_w,
                        ]);
                    }
                    cx.sim.mp_moving_heat_source_add(m, &s.elems, src_kind, &params, &wps, 3)?;
                    let vol = cx.sim.mp_volume(m, &s.elems);
                    let p_pts: Vec<[f64; 2]> =
                        src.waypoints.iter().map(|w| [w.t_s, w.power_w * src.efficiency]).collect();
                    let f_p = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "power",
                        "Effective heat power",
                        "W",
                        0.0,
                        1e6,
                        false,
                        &FnSpec::Table { pts: p_pts },
                    )?;
                    cx.ch(name, "heat power", "W", Probe::Func(f_p, 1.0));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source_moving", None, true) => {
                    let src = crate::am::heat_source_from_component(&p, p.project.study.t_end)?;
                    let t_end = src
                        .waypoints
                        .last()
                        .map(|w| w.t_s)
                        .unwrap_or(p.project.study.t_end)
                        .max(p.project.study.t_end)
                        .max(1e-3);
                    let n_samp = 81usize;
                    let vol: f64 = s.node_vol.iter().sum();
                    let mut step_p = vec![0.0; n_samp];
                    for ((&node_id, &node_v), &pos) in s.nodes.iter().zip(&s.node_vol).zip(&s.pos) {
                        let mut npts = Vec::with_capacity(n_samp);
                        for k in 0..n_samp {
                            let t = t_end * k as f64 / (n_samp - 1) as f64;
                            let st = src.evaluate_at(t);
                            let qv = match src.kind {
                                crate::am::WeldHeatSourceKind::GoldakDoubleEllipsoid { .. } => {
                                    src.goldak_density(&st, pos)
                                }
                                crate::am::WeldHeatSourceKind::GaussianSurface { radius_m } => {
                                    src.gaussian_surface_flux(&st, pos, st.e_up) / radius_m.max(1e-5)
                                }
                            };
                            step_p[k] += qv * node_v;
                            npts.push([t, qv]);
                        }
                        let fn_id = cx.func(&FnSpec::Table { pts: npts })?;
                        cx.sim.node_scalar_bc(node_id, false, node_v, fn_id)?;
                    }
                    let p_tot_pts: Vec<[f64; 2]> =
                        (0..n_samp).map(|k| [t_end * k as f64 / (n_samp - 1) as f64, step_p[k]]).collect();
                    let f_tot = cx.func_live(
                        p.project,
                        comp.id,
                        name,
                        kind,
                        "power",
                        "Heat power",
                        "W",
                        0.0,
                        1e5,
                        false,
                        &FnSpec::Table { pts: p_tot_pts },
                    )?;
                    cx.ch(name, "heat power", "W", Probe::Func(f_tot, 1.0));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                _ => {
                    return Err(format!(
                        "{kind} is not available for scalar heat-conduction parts; use a multiphysics thermal part"
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn quat_rotate_back(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], -q[1], -q[2], -q[3]);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
}

/// Shares of a uniform surface load taken by the nodes of a facet (corners first, then mid-edge
/// nodes), i.e. the integrals of the shape functions over the face divided by its area: 3- and
/// 4-node faces equal shares, 6-node triangles 0 at the corners and 1/3 at the mid nodes, 8-node
/// (serendipity) quadrilaterals −1/12 at the corners and 1/3 at the mid nodes.
fn facet_weights(n: usize) -> Vec<f64> {
    match n {
        6 => vec![0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        8 => vec![-1.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        _ => vec![1.0 / n.max(1) as f64; n],
    }
}

fn describe(r: &Ref) -> String {
    match r {
        Ref::Frame(FrameRef::Ground) => "ground".into(),
        Ref::Frame(FrameRef::Body(_)) => "a rigid body".into(),
        Ref::Frame(FrameRef::Node(_)) | Ref::NodeXyz(_) => "a single FEA node".into(),
        Ref::Set(s) => format!("node set {}", s.label),
        Ref::Shaft(_) => "a shaft".into(),
        Ref::Vehicle(_) => "a vehicle".into(),
    }
}

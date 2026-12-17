//! Runtime of `spatial_tendon` and `mimic_joint` components: resolves routing waypoints and
//! coupled joints at assembly, attaches shared local-frame 6-DOF Chrono body-load accumulators
//! and optional winch shaft torque couplings, steps them before every Chrono substep, and
//! publishes result channels via [`Probe::Vt`].

use super::mimic::{JointDef, JointKind, MimicParams, MimicState, eval_mimic, resolve_joint};
use super::{
    BodyKin, MIMIC, MIMIC_CHANNELS, MimicJointParams, RoutedGeometry, SpatialTendonParams, TENDON, TENDON_CHANNELS,
    TendonParams, TendonScratch, WaypointDef, WaypointKind, add3, cross3, dot3, eval_tendon_polyline,
    eval_tendon_polyline_from_geom, eval_tendon_with_scratch, is_ground_name, norm3, parse_path_json, qconj, qrot,
    solve_tendon_routing_into, sub3, tendon_polyline_len, unit3,
};
use crate::assemble::{Anchor, Ctx, LinkStyle, NodeSrc, P, Probe, Target, Visual};
use crate::chrono::{FrameRef, Sim};
use crate::model::{FnSpec, Project};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::TAU;
use std::sync::{Arc, Mutex};

/// Optional winch shaft coupling on a `spatial_tendon`.
#[derive(Clone, Copy, Debug)]
struct WinchShaft {
    /// Chrono shaft handle.
    sid: i32,
    /// Chrono external-torque shaft coupling item (`shaft_couple_add` type 12).
    item: i32,
    /// Initial shaft angle at assembly $\theta_0$ [rad].
    theta0: f64,
}

/// Runtime state of one `spatial_tendon` component.
#[derive(Clone, Debug)]
struct TendonItem {
    comp_id: u32,
    name: String,
    waypoints: Vec<WaypointDef>,
    /// Dense indices into `TendonRt::kins` / `TendonRt::accum` per waypoint (`None` for ground).
    wp_body_idx: Vec<Option<usize>>,
    /// Assembled ($t = 0$) world-frame roller axes for `Visual::Joint`.
    initial_axes: Vec<[f64; 3]>,
    params: TendonParams,
    initial_rest_length: f64,
    auto_rest_length: bool,
    rest_initialized: bool,
    winch: Option<WinchShaft>,
    payout_fn: FnSpec,
    /// Optional control-block override (`ctl_actuator` / `ctl_pid` targeting `Tendon | payout`).
    ctrl_payout: Option<f64>,
    ctrl_updated: bool,
    ctrl_prev: Option<(f64, f64)>,
    ctrl_rate: f64,
    roller_senses: Vec<f64>,
    roller_thetas: Vec<f64>,
    has_roller_thetas: bool,
    /// Pre-allocated evaluation buffers and latest converged [`RoutedGeometry`].
    scratch: TendonScratch,
    /// Minimum effective translational inertia [kg] among movable coupled bodies (`inf` if all fixed).
    m_eff: f64,
    /// First index of this tendon's channels (`TENDON_CHANNELS.len() + n_seg`) in `TendonRt::out`.
    base: usize,
    /// Number of straight segments (`waypoints.len().saturating_sub(1)`) exposed as per-segment tension channels.
    n_seg: usize,
}

/// Runtime state of one `mimic_joint` component.
#[derive(Clone, Debug)]
struct MimicItem {
    #[allow(dead_code)]
    name: String,
    master: JointDef,
    slave: JointDef,
    master_idx_a: Option<usize>,
    master_idx_b: Option<usize>,
    slave_idx_a: Option<usize>,
    slave_idx_b: Option<usize>,
    params: MimicParams,
    state: MimicState,
    /// Effective inertia along the mimic error coordinate $e = q_2 - k q_1$ (`inf` if kinematically fixed).
    m_eff: f64,
    /// First index of this coupler's 6 channels in `TendonRt::out`.
    base: usize,
}

/// Unified pure-Rust runtime for all `spatial_tendon` and `mimic_joint` components in a model.
pub struct TendonRt {
    tendons: Vec<TendonItem>,
    mimics: Vec<MimicItem>,
    /// Base index in `Snapshot::mp` where routed tendon polylines begin.
    mp_base: usize,
    /// Explicit-coupling stability step ceiling [s] (`None` when all coupled bodies are fixed or massless-load).
    max_stable_dt: Option<f64>,
    /// All distinct non-ground Chrono body ids queried each substep (sorted).
    body_ids: Vec<i32>,
    /// Shared local-frame 6-DOF `body_load` constant function ids `[Fx, Fy, Fz, Tx, Ty, Tz]` aligned with `body_ids`.
    body_load_fns: Vec<Option<[i32; 6]>>,
    /// Persistent body kinematics scratch aligned with `body_ids`.
    kins: Vec<BodyKin>,
    /// Persistent world wrench accumulators `(F_world, T_ref_world)` aligned with `body_ids`.
    accum: Vec<([f64; 3], [f64; 3])>,
    /// Pose/time stamp of cached `RoutedGeometry` inside each `TendonItem::scratch`.
    cache_valid: bool,
    cache_time: f64,
    /// Held channel values across all tendons and mimic couplers.
    out: Vec<f64>,
    /// Shared output buffer read by [`Probe::Vt`] result channels.
    pub buf: Arc<Mutex<Vec<f64>>>,
}

/// Resolves a waypoint body name to its Chrono body handle (`-1` for ground).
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
fn ensure_body_loads(cx: &mut Ctx, body_loads: &mut HashMap<i32, [i32; 6]>, bid: i32) -> Result<(), String> {
    if bid < 0 || body_loads.contains_key(&bid) {
        return Ok(());
    }
    let mut fns = [-1i32; 6];
    for (k, slot) in fns.iter_mut().enumerate() {
        let fid = cx.sim.function(0, &[0.0])?;
        let mut e = [0.0; 3];
        e[k % 3] = 1.0;
        // local = true, point = [0, 0, 0] applies force at the body reference origin in body ref frame
        cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid)?;
        *slot = fid;
    }
    body_loads.insert(bid, fns);
    Ok(())
}

/// Reduced inertia $(1/m_a + 1/m_b)^{-1}$ for two series bodies (handles `f64::INFINITY` cleanly).
fn reduced_inertia(a: f64, b: f64) -> f64 {
    let inv =
        (if a.is_finite() && a > 0.0 { 1.0 / a } else { 0.0 }) + (if b.is_finite() && b > 0.0 { 1.0 / b } else { 0.0 });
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
        targets.iter().any(|((cid, _), t)| *cid == c.id && matches!(t, Target::Body(id) if *id == bid))
            || cx
                .visuals
                .iter()
                .any(|v| matches!(v, Visual::Body { id, comp: vcomp, .. } if *id == bid && *vcomp == c.id))
    });
    if let Some(c) = comp {
        let p = P { comp: c, project, case };
        if p.boolean("fixed") {
            return (f64::INFINITY, [f64::INFINITY; 3]);
        }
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

/// Returns `true` when the named joint component is a kinematically prescribed motion actuator
/// (`motor_lin` in Position/Speed mode or `motor_rot` in Angle/Speed mode).
fn joint_is_prescribed(project: &Project, case: usize, joint_name: &str) -> bool {
    let trimmed = joint_name.trim();
    let Some(comp) = project.components.iter().find(|c| c.name == trimmed) else {
        return false;
    };
    let mode = P { comp, project, case }.choice("mode");
    match comp.kind.as_str() {
        "motor_lin" => matches!(mode.as_str(), "Position" | "Speed"),
        "motor_rot" => matches!(mode.as_str(), "Angle" | "Speed"),
        _ => false,
    }
}

/// Evaluates `FnSpec` value and exact analytical time derivative.
fn eval_fn_with_deriv(f: &FnSpec, t: f64) -> (f64, f64) {
    match f {
        FnSpec::Const { v } => (*v, 0.0),
        FnSpec::Ramp { y0, slope } => (*y0 + *slope * t, *slope),
        FnSpec::Sine { amp, freq, phase, offset } => {
            let w = TAU * *freq;
            let (s, c) = (w * t + *phase).sin_cos();
            (*offset + *amp * s, *amp * w * c)
        }
        FnSpec::Step { t0, y0, t1, y1 } => {
            if t <= *t0 {
                (*y0, 0.0)
            } else if t >= *t1 {
                (*y1, 0.0)
            } else {
                let span = t1 - t0;
                if span.abs() <= 1e-18 {
                    (*y1, 0.0)
                } else {
                    let s = (t - t0) / span;
                    let (sin_2pi, cos_2pi) = (TAU * s).sin_cos();
                    let val = y0 + (y1 - y0) * (s - sin_2pi / TAU);
                    let deriv = ((y1 - y0) / span) * (1.0 - cos_2pi);
                    (val, deriv)
                }
            }
        }
        FnSpec::Pulse { t_on, t_off, value } => {
            if t >= *t_on && t < *t_off {
                (*value, 0.0)
            } else {
                (0.0, 0.0)
            }
        }
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
            if pts.is_empty() {
                return (0.0, 0.0);
            }
            if t <= pts[0][0] {
                return (pts[0][1], 0.0);
            }
            let n = pts.len();
            if t >= pts[n - 1][0] {
                return (pts[n - 1][1], 0.0);
            }
            let idx = pts.partition_point(|p| p[0] < t).clamp(1, n - 1);
            let p0 = pts[idx - 1];
            let p1 = pts[idx];
            let dx = p1[0] - p0[0];
            if dx > 0.0 {
                let slope = (p1[1] - p0[1]) / dx;
                (p0[1] + slope * (t - p0[0]), slope)
            } else {
                (p1[1], 0.0)
            }
        }
        FnSpec::Poly { c } => {
            let mut val = 0.0;
            let mut deriv = 0.0;
            for &ci in c.iter().rev() {
                deriv = deriv * t + val;
                val = val * t + ci;
            }
            (val, deriv)
        }
    }
}

/// Builds the tendon & mimic-joint runtime; returns `Ok(None)` when the model has neither component.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    targets: &HashMap<(u32, String), Target>,
) -> Result<Option<TendonRt>, String> {
    let tendon_comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == TENDON).collect();
    let mimic_comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == MIMIC).collect();
    if tendon_comps.is_empty() && mimic_comps.is_empty() {
        return Ok(None);
    }

    let mut tendons = Vec::with_capacity(tendon_comps.len());
    let mut mimics = Vec::with_capacity(mimic_comps.len());
    let mut body_set: BTreeSet<i32> = BTreeSet::new();
    let mut body_loads: HashMap<i32, [i32; 6]> = HashMap::new();
    let mut out: Vec<f64> = Vec::new();
    let mut reg_channels: Vec<(String, Vec<(String, &'static str, usize)>)> = Vec::new();

    // 1. Assemble spatial_tendon components
    for c in &tendon_comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };
        let tp = SpatialTendonParams::try_read(&p).map_err(ctx)?;

        let specs = parse_path_json(&tp.path_json).map_err(ctx)?;
        let mut waypoints = Vec::with_capacity(specs.len());
        let mut initial_axes = Vec::with_capacity(specs.len());
        for (i, w) in specs.iter().enumerate() {
            let body =
                resolve_body_name(cx, project, targets, &w.body).map_err(|e| ctx(format!("waypoint {i}: {e}")))?;
            if body >= 0 {
                body_set.insert(body);
                ensure_body_loads(cx, &mut body_loads, body).map_err(ctx)?;
            }
            let local_axis = unit3(w.axis);
            let world_axis = if w.kind == WaypointKind::Roller && body >= 0 {
                let s = cx.sim.body_get(body);
                unit3(qrot([s[3], s[4], s[5], s[6]], local_axis))
            } else {
                local_axis
            };
            initial_axes.push(world_axis);
            waypoints.push(WaypointDef {
                kind: w.kind,
                body,
                local_pos: w.pos,
                local_axis,
                radius: w.radius,
                mu: w.mu,
                side: w.side,
                turns: w.turns,
                capstan: w.capstan,
            });
        }

        let stiffness = tp.stiffness.max(0.0);
        let damping = tp.damping.max(0.0);
        let rest_raw = tp.rest_length;
        let auto_rest_length = rest_raw <= 0.0;
        let v_eps = tp.v_eps;
        if v_eps <= 0.0 {
            return Err(ctx("v_eps must be > 0 m/s".into()));
        }
        let winch_radius = tp.winch_radius.max(0.0);

        let winch = if let Some(&sid) = shaft_interfaces.get(&(c.id, "shaft".to_string())) {
            if winch_radius <= 0.0 {
                return Err(ctx("winch_radius must be > 0 m when 'shaft' is wired".into()));
            }
            let gs = cx.ground_shaft().map_err(ctx)?;
            let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1).map_err(ctx)?;
            let theta0 = cx.sim.shaft_get(sid)[0];
            Some(WinchShaft { sid, item, theta0 })
        } else {
            None
        };

        let payout_fn = tp.payout;

        let base = out.len();
        let n_seg = waypoints.len().saturating_sub(1);
        out.extend(std::iter::repeat_n(0.0, TENDON_CHANNELS.len() + n_seg));
        let mut ch_list: Vec<(String, &'static str, usize)> = TENDON_CHANNELS
            .iter()
            .enumerate()
            .map(|(i, &(cname, unit))| (cname.to_string(), unit, base + i))
            .collect();
        for k in 0..n_seg {
            ch_list.push((format!("segment {k} tension"), "N", base + TENDON_CHANNELS.len() + k));
        }
        reg_channels.push((c.name.clone(), ch_list));

        let mut m_eff_bodies = f64::INFINITY;
        let mut body_props_map: HashMap<i32, (f64, [f64; 3])> = HashMap::new();
        for w in &waypoints {
            if w.body >= 0 && !body_props_map.contains_key(&w.body) {
                let props = body_mass_props(cx, project, case, targets, w.body);
                m_eff_bodies = m_eff_bodies.min(props.0);
                body_props_map.insert(w.body, props);
            }
        }

        // Compute assembled t = 0 routing to measure exact perpendicular lever arms ||r x t_hat||
        let mut geom0 = RoutedGeometry::default();
        let mut read_bk = |bid: i32| -> BodyKin {
            if bid < 0 {
                BodyKin::default()
            } else {
                let s = cx.sim.body_get(bid);
                BodyKin {
                    pos: [s[0], s[1], s[2]],
                    quat: [s[3], s[4], s[5], s[6]],
                    vel: [s[7], s[8], s[9]],
                    angvel: [s[10], s[11], s[12]],
                }
            }
        };
        solve_tendon_routing_into(&waypoints, |_, bid| read_bk(bid), &vec![0.0; waypoints.len()], None, &mut geom0);
        let active0: Vec<usize> =
            (0..waypoints.len()).filter(|&i| i == 0 || i == waypoints.len() - 1 || geom0.active[i]).collect();
        for e in 0..active0.len().saturating_sub(1) {
            let ia = active0[e];
            let ib = active0[e + 1];
            let diff = sub3(geom0.p_in[ib], geom0.p_out[ia]);
            let le = norm3(diff);
            let t_hat = if le > 1e-12 { Some(diff.map(|v| v / le)) } else { None };
            for (idx, pt_w) in [(ia, geom0.p_out[ia]), (ib, geom0.p_in[ib])] {
                let bid = waypoints[idx].body;
                if bid < 0 {
                    continue;
                }
                let (_, i_diag) = body_props_map[&bid];
                let bk = geom0.kins[idx];
                if let Some(th) = t_hat {
                    let r_perp_w = cross3(sub3(pt_w, bk.pos), th);
                    let l_loc = qrot(qconj(bk.quat), r_perp_w);
                    let inv_m_rot = (l_loc[0] * l_loc[0]) / i_diag[0]
                        + (l_loc[1] * l_loc[1]) / i_diag[1]
                        + (l_loc[2] * l_loc[2]) / i_diag[2];
                    if inv_m_rot > 1e-18 && inv_m_rot.is_finite() {
                        m_eff_bodies = m_eff_bodies.min(1.0 / inv_m_rot);
                    }
                } else {
                    let r_mag = norm3(waypoints[idx].local_pos).max(waypoints[idx].radius.max(0.0));
                    let i_min = i_diag[0].min(i_diag[1]).min(i_diag[2]);
                    if r_mag > 1e-6 && i_min.is_finite() && i_min > 0.0 {
                        m_eff_bodies = m_eff_bodies.min(i_min / (r_mag * r_mag));
                    }
                }
            }
        }
        for w in &waypoints {
            if w.body >= 0 && w.kind == WaypointKind::Roller && w.radius > 1e-6 {
                let (_, i_diag) = body_props_map[&w.body];
                let ax = w.local_axis;
                let inv_i_ax = (ax[0] * ax[0]) / i_diag[0] + (ax[1] * ax[1]) / i_diag[1] + (ax[2] * ax[2]) / i_diag[2];
                if inv_i_ax > 1e-18 && inv_i_ax.is_finite() {
                    m_eff_bodies = m_eff_bodies.min(1.0 / (w.radius * w.radius * inv_i_ax));
                }
            }
        }

        // Account for coupled winch ChShaft inertia J_shaft / r_winch^2
        let m_shaft = if let Some(w) = winch {
            let gs = cx.ground_shaft().map_err(ctx)?;
            if w.sid == gs || winch_radius <= 0.0 {
                f64::INFINITY
            } else {
                let mut j_shaft = None;
                for ((cid, _), t) in targets {
                    if let Target::Shaft(id) = t
                        && *id == w.sid
                        && let Some(sc) = project.components.iter().find(|o| o.id == *cid)
                        && let Ok(j) = (P { comp: sc, project, case }).num("inertia")
                    {
                        j_shaft = Some(j);
                        break;
                    }
                }
                let j = j_shaft.unwrap_or(1e-3);
                if j > 0.0 && j.is_finite() { j / (winch_radius * winch_radius) } else { f64::INFINITY }
            }
        } else {
            f64::INFINITY
        };
        let m_eff = reduced_inertia(m_eff_bodies, m_shaft);

        let n_wp = waypoints.len();
        let rest_length = if auto_rest_length { 0.0 } else { rest_raw };
        tendons.push(TendonItem {
            comp_id: c.id,
            name: c.name.clone(),
            waypoints,
            wp_body_idx: vec![None; n_wp],
            initial_axes,
            params: TendonParams { stiffness, damping, rest_length, v_eps, winch_radius },
            initial_rest_length: rest_length,
            auto_rest_length,
            rest_initialized: !auto_rest_length,
            winch,
            payout_fn,
            ctrl_payout: None,
            ctrl_updated: false,
            ctrl_prev: None,
            ctrl_rate: 0.0,
            roller_senses: vec![0.0; n_wp],
            roller_thetas: vec![0.0; n_wp],
            has_roller_thetas: false,
            scratch: TendonScratch::default(),
            m_eff,
            base,
            n_seg,
        });
    }

    // 2. Assemble mimic_joint components
    for c in &mimic_comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };
        let mp = MimicJointParams::try_read(&p).map_err(ctx)?;

        let master_name = mp.master;
        let slave_name = mp.slave;
        let master =
            resolve_joint(cx, project, case, mech_interfaces, &master_name).map_err(|e| ctx(format!("master: {e}")))?;
        let slave =
            resolve_joint(cx, project, case, mech_interfaces, &slave_name).map_err(|e| ctx(format!("slave: {e}")))?;

        let bilateral = mp.bilateral;
        for b in [master.body_a, master.body_b, slave.body_a, slave.body_b] {
            if b >= 0 {
                body_set.insert(b);
            }
        }
        // Only bodies receiving forces need body_load accumulators
        ensure_body_loads(cx, &mut body_loads, slave.body_a).map_err(ctx)?;
        ensure_body_loads(cx, &mut body_loads, slave.body_b).map_err(ctx)?;
        if bilateral {
            ensure_body_loads(cx, &mut body_loads, master.body_a).map_err(ctx)?;
            ensure_body_loads(cx, &mut body_loads, master.body_b).map_err(ctx)?;
        }

        let ratio = mp.ratio;
        let offset = mp.offset;
        let kp = mp.kp.max(0.0);
        let kd = mp.kd.max(0.0);
        let max_effort = mp.max_effort.max(0.0);

        let joint_inertia = |cx: &mut Ctx, j: &JointDef, jname: &str| -> f64 {
            if joint_is_prescribed(project, case, jname) {
                return f64::INFINITY;
            }
            let (ma, ia_diag) = body_mass_props(cx, project, case, targets, j.body_a);
            let (mb, ib_diag) = body_mass_props(cx, project, case, targets, j.body_b);
            match j.kind {
                JointKind::Prismatic => reduced_inertia(ma, mb),
                JointKind::Revolute => {
                    let eff_rot = |m: f64, i_diag: [f64; 3], lpos: [f64; 3], lquat: [f64; 4]| -> f64 {
                        if !m.is_finite() || m <= 0.0 {
                            return f64::INFINITY;
                        }
                        let ax = unit3(qrot(lquat, [0.0, 0.0, 1.0]));
                        let i_ax =
                            (ax[0] * ax[0]) * i_diag[0] + (ax[1] * ax[1]) * i_diag[1] + (ax[2] * ax[2]) * i_diag[2];
                        let r_perp = cross3(lpos, ax);
                        i_ax + m * dot3(r_perp, r_perp)
                    };
                    reduced_inertia(
                        eff_rot(ma, ia_diag, j.local_pos_a, j.local_quat_a),
                        eff_rot(mb, ib_diag, j.local_pos_b, j.local_quat_b),
                    )
                }
            }
        };
        let m_s = joint_inertia(cx, &slave, &slave_name);
        let m_m = if bilateral { joint_inertia(cx, &master, &master_name) } else { f64::INFINITY };
        // Effective inertia in error coordinate e = q_2 - k*q_1:
        // ddot(e) = (1/m_s + k^2/m_m) * Q  =>  m_eff = (1/m_s + k^2/m_m)^(-1).
        let inv_m_eff = (if m_s.is_finite() && m_s > 0.0 { 1.0 / m_s } else { 0.0 })
            + (if m_m.is_finite() && m_m > 0.0 { (ratio * ratio) / m_m } else { 0.0 });
        let m_eff = if inv_m_eff > 0.0 { 1.0 / inv_m_eff } else { f64::INFINITY };

        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, MIMIC_CHANNELS.len()));
        let (m_pos_u, m_eff_u, m_typed) = match master.kind {
            JointKind::Prismatic => ("m", "N", "master_displacement"),
            JointKind::Revolute => ("rad", "N·m", "master_angle"),
        };
        let (s_pos_u, s_rate_u, s_eff_u, s_typed, e_typed) = match slave.kind {
            JointKind::Prismatic => ("m", "m/s", "N", "slave_displacement", "position_error"),
            JointKind::Revolute => ("rad", "rad/s", "N·m", "slave_angle", "angle_error"),
        };
        let ch_list: Vec<(String, &'static str, usize)> = vec![
            ("master_coord".to_string(), m_pos_u, base),
            ("slave_coord".to_string(), s_pos_u, base + 1),
            ("error".to_string(), s_pos_u, base + 2),
            ("error_rate".to_string(), s_rate_u, base + 3),
            ("effort".to_string(), s_eff_u, base + 4),
            ("master_reaction".to_string(), m_eff_u, base + 5),
            (m_typed.to_string(), m_pos_u, base),
            (s_typed.to_string(), s_pos_u, base + 1),
            (e_typed.to_string(), s_pos_u, base + 2),
        ];
        reg_channels.push((c.name.clone(), ch_list));

        // Visual kinematic coupling link between the resolved master and slave joint anchors
        cx.visuals.push(Visual::Link {
            a: master.visual_anchor(),
            b: slave.visual_anchor(),
            style: LinkStyle::Actuator,
            comp: c.id,
            l0: 0.0,
            r: 0.0,
        });

        mimics.push(MimicItem {
            name: c.name.clone(),
            master,
            slave,
            master_idx_a: None,
            master_idx_b: None,
            slave_idx_a: None,
            slave_idx_b: None,
            params: MimicParams { ratio, offset, kp, kd, max_effort, bilateral },
            state: MimicState::default(),
            m_eff,
            base,
        });
    }

    // Compute explicit-coupling stability step limit across all tendons and mimic couplers:
    //   damping stability:   c * dt / m_eff <= 0.5  (strictly below explicit limit 2.0)
    //   stiffness stability: sqrt(k / m_eff) * dt <= 0.25
    let mut dt_lim = f64::INFINITY;
    for td in &tendons {
        if td.m_eff.is_finite() && td.m_eff > 0.0 {
            if td.params.damping > 0.0 {
                dt_lim = dt_lim.min(0.5 * td.m_eff / td.params.damping);
            }
            if td.params.stiffness > 0.0 {
                dt_lim = dt_lim.min(0.25 * (td.m_eff / td.params.stiffness).sqrt());
            }
        }
    }
    for mc in &mimics {
        if mc.m_eff.is_finite() && mc.m_eff > 0.0 {
            if mc.params.kd > 0.0 {
                dt_lim = dt_lim.min(0.5 * mc.m_eff / mc.params.kd);
            }
            if mc.params.kp > 0.0 {
                dt_lim = dt_lim.min(0.25 * (mc.m_eff / mc.params.kp).sqrt());
            }
        }
    }
    let max_stable_dt = (dt_lim.is_finite() && dt_lim > 0.0).then_some(dt_lim);

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, chans) in reg_channels {
        for (cname, unit, slot) in chans {
            cx.ch(&name, &cname, unit, Probe::Vt(buf.clone(), slot));
        }
    }

    cx.log.push(format!(
        "tendon/mimic: {} spatial tendon(s), {} mimic joint(s), {} coupled body(ies)",
        tendons.len(),
        mimics.len(),
        body_loads.len()
    ));

    let body_ids: Vec<i32> = body_set.into_iter().collect();
    let idx_map: HashMap<i32, usize> = body_ids.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let body_load_fns: Vec<Option<[i32; 6]>> = body_ids.iter().map(|bid| body_loads.get(bid).copied()).collect();
    for td in &mut tendons {
        for (slot, w) in td.wp_body_idx.iter_mut().zip(&td.waypoints) {
            *slot = if w.body >= 0 { idx_map.get(&w.body).copied() } else { None };
        }
    }
    for mc in &mut mimics {
        mc.master_idx_a = if mc.master.body_a >= 0 { idx_map.get(&mc.master.body_a).copied() } else { None };
        mc.master_idx_b = if mc.master.body_b >= 0 { idx_map.get(&mc.master.body_b).copied() } else { None };
        mc.slave_idx_a = if mc.slave.body_a >= 0 { idx_map.get(&mc.slave.body_a).copied() } else { None };
        mc.slave_idx_b = if mc.slave.body_b >= 0 { idx_map.get(&mc.slave.body_b).copied() } else { None };
    }

    let n_bodies = body_ids.len();
    Ok(Some(TendonRt {
        tendons,
        mimics,
        mp_base: 0,
        max_stable_dt,
        body_ids,
        body_load_fns,
        kins: vec![BodyKin::default(); n_bodies],
        accum: vec![([0.0; 3], [0.0; 3]); n_bodies],
        cache_valid: false,
        cache_time: f64::NAN,
        out,
        buf,
    }))
}

impl TendonRt {
    /// Resets transient runtime state, unwrapping history, and evaluation caches for `CoSim::reset_in_place`.
    pub fn reset_state(&mut self) {
        self.cache_valid = false;
        self.cache_time = f64::NAN;
        for td in &mut self.tendons {
            td.params.rest_length = td.initial_rest_length;
            td.rest_initialized = !td.auto_rest_length;
            td.ctrl_payout = None;
            td.ctrl_updated = false;
            td.ctrl_prev = None;
            td.ctrl_rate = 0.0;
            td.roller_senses.fill(0.0);
            td.roller_thetas.fill(0.0);
            td.has_roller_thetas = false;
            td.scratch.segment_tensions.clear();
            td.scratch.forces.clear();
            td.scratch.force_wp.clear();
        }
        for mc in &mut self.mimics {
            mc.state = MimicState::default();
        }
        self.out.fill(0.0);
        if let Ok(mut b) = self.buf.lock() {
            if b.len() == self.out.len() {
                b.copy_from_slice(&self.out);
            } else {
                *b = self.out.clone();
            }
        }
    }
    /// Stores the base index in `Snapshot::mp` where routed tendon polylines begin.
    pub fn set_mp_base(&mut self, base: usize) {
        self.mp_base = base;
    }

    /// Returns the base index in `Snapshot::mp` where routed tendon polylines begin.
    pub fn mp_base(&self) -> usize {
        self.mp_base
    }

    /// Number of routed `spatial_tendon` polyline meshes managed by this runtime.
    pub fn mesh_count(&self) -> usize {
        self.tendons.len()
    }

    /// Emits live 3D `Visual::Mesh` polylines (`NodeSrc::Mp(mp_base + i)`) for every
    /// `spatial_tendon` (with scalar tension coloring and 4 mm tube radius), plus a
    /// `Visual::Joint` hub/axis at each roller waypoint and a `Visual::Marker` (`'p'`)
    /// at each pinhole waypoint.
    pub fn visuals(&self, mp_base: usize) -> Vec<Visual> {
        let mut out = Vec::new();
        for (i, td) in self.tendons.iter().enumerate() {
            let n_pts = tendon_polyline_len(&td.waypoints);
            let nodes = Arc::new((0..n_pts as i32).collect());
            let lines = Arc::new((0..n_pts.saturating_sub(1)).map(|k| [k as u32, (k + 1) as u32]).collect());
            out.push(Visual::Mesh {
                comp: td.comp_id,
                src: NodeSrc::Mp(mp_base + i),
                nodes,
                tris: Arc::new(vec![]),
                tri_elem: Arc::new(vec![]),
                lines,
                color: [230, 175, 55],
                name: td.name.clone(),
                stress: None,
                scalar: true,
                efield: None,
                line_radius: 0.004,
            });
            for (wi, w) in td.waypoints.iter().enumerate() {
                match w.kind {
                    WaypointKind::Roller => {
                        out.push(Visual::Joint {
                            at: Anchor { body: w.body, local: w.local_pos },
                            axis: td.initial_axes[wi],
                            comp: td.comp_id,
                            name: format!("{} roller {}", td.name, wi),
                        });
                    }
                    WaypointKind::Pinhole => {
                        out.push(Visual::Marker {
                            at: Anchor { body: w.body, local: w.local_pos },
                            comp: td.comp_id,
                            name: format!("{} pinhole {}", td.name, wi),
                            kind: 'p',
                        });
                    }
                    WaypointKind::Anchor => {}
                }
            }
        }
        out
    }

    /// Computes live routed 3D polylines `[[x, y, z, tension_N], ...]` for every `spatial_tendon`
    /// at the current Chrono `Sim` pose, matching `Visual::Mesh { src: NodeSrc::Mp(mp_base + i) }`.
    /// Reuses the cached converged `RoutedGeometry` when `sim` matches the last evaluated state.
    pub fn mesh_snapshots(&self, sim: &mut Sim) -> Vec<Vec<[f32; 4]>> {
        if self.tendons.is_empty() {
            return Vec::new();
        }
        let t = sim.time();
        let cache_hit = self.cache_valid
            && t == self.cache_time
            && self.body_ids.iter().zip(&self.kins).all(|(&bid, k)| {
                let s = sim.body_get(bid);
                [s[0], s[1], s[2]] == k.pos && [s[3], s[4], s[5], s[6]] == k.quat
            });
        if cache_hit {
            return self
                .tendons
                .iter()
                .map(|td| {
                    eval_tendon_polyline_from_geom(
                        &td.waypoints,
                        &td.scratch.geom,
                        &td.scratch.active_idx,
                        &td.scratch.segment_tensions,
                    )
                })
                .collect();
        }

        let mut kins_tmp = Vec::with_capacity(self.body_ids.len());
        for &bid in &self.body_ids {
            let s = sim.body_get(bid);
            kins_tmp.push(BodyKin {
                pos: [s[0], s[1], s[2]],
                quat: [s[3], s[4], s[5], s[6]],
                vel: [s[7], s[8], s[9]],
                angvel: [s[10], s[11], s[12]],
            });
        }
        let get_kin = |bid: i32| -> BodyKin {
            if bid < 0 {
                BodyKin::default()
            } else if let Ok(i) = self.body_ids.binary_search(&bid) {
                kins_tmp[i]
            } else {
                BodyKin::default()
            }
        };
        self.tendons
            .iter()
            .map(|td| eval_tendon_polyline(&td.waypoints, get_kin, &td.roller_senses, &td.scratch.segment_tensions))
            .collect()
    }

    /// Explicit-coupling stability step limit [s] derived from coupled body inertias and
    /// tendon/mimic stiffness & damping parameters.
    pub fn max_stable_dt(&self) -> Option<f64> {
        self.max_stable_dt
    }

    /// Drives a control-block input on a `spatial_tendon` (currently `"payout"` [m]).
    pub fn set_input(&mut self, comp: &str, key: &str, val: f64) -> bool {
        if key != "payout" {
            return false;
        }
        let v = if val.is_finite() { val } else { 0.0 };
        let mut matched = false;
        for td in &mut self.tendons {
            if td.name == comp {
                td.ctrl_payout = Some(v);
                td.ctrl_updated = true;
                matched = true;
            }
        }
        matched
    }

    /// Evaluates all tendons and mimic couplers at the current Chrono state, pushing updated
    /// body forces/torques and winch shaft torques to Chrono before a substep.
    pub fn pre_step(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        self.evaluate(sim, true, Some(dt))
    }

    /// Refreshes kinematic tracking state and result channels at the end of a Chrono step.
    pub fn post_step(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.evaluate(sim, false, None)
    }

    fn evaluate(&mut self, sim: &mut Sim, push_loads: bool, step_dt: Option<f64>) -> Result<(), String> {
        let t = sim.time();

        // Snapshot all touched bodies into persistent dense array (zero allocations)
        for (slot, &bid) in self.kins.iter_mut().zip(&self.body_ids) {
            let s = sim.body_get(bid);
            *slot = BodyKin {
                pos: [s[0], s[1], s[2]],
                quat: [s[3], s[4], s[5], s[6]],
                vel: [s[7], s[8], s[9]],
                angvel: [s[10], s[11], s[12]],
            };
        }
        self.accum.fill(([0.0; 3], [0.0; 3]));

        // 1. Evaluate spatial tendons
        for td in &mut self.tendons {
            let (shaft_payout, shaft_rate) = match td.winch {
                Some(w) => {
                    let sh = sim.shaft_get(w.sid);
                    (td.params.winch_radius * (sh[0] - w.theta0), td.params.winch_radius * sh[1])
                }
                None => (0.0, 0.0),
            };
            let (cmd_payout, cmd_rate) = match td.ctrl_payout {
                Some(u) => {
                    if td.ctrl_updated {
                        td.ctrl_updated = false;
                        match td.ctrl_prev {
                            Some((t_p, u_p)) if t > t_p + 1e-12 => {
                                td.ctrl_rate = (u - u_p) / (t - t_p);
                                td.ctrl_prev = Some((t, u));
                            }
                            Some((_, _)) => {
                                td.ctrl_prev = Some((t, u));
                            }
                            None => {
                                td.ctrl_rate = 0.0;
                                td.ctrl_prev = Some((t, u));
                            }
                        }
                    }
                    (u, td.ctrl_rate)
                }
                None => eval_fn_with_deriv(&td.payout_fn, t),
            };
            let total_payout = shaft_payout + cmd_payout;
            let total_payout_rate = shaft_rate + cmd_rate;

            let kins = &self.kins;
            let wp_body_idx = &td.wp_body_idx;
            let by_wp =
                |wi: usize, _bid: i32| -> BodyKin { wp_body_idx[wi].map_or_else(BodyKin::default, |idx| kins[idx]) };

            if td.auto_rest_length && !td.rest_initialized {
                let ev0 = eval_tendon_with_scratch(
                    &td.waypoints,
                    td.params,
                    by_wp,
                    0.0,
                    0.0,
                    &td.roller_senses,
                    None,
                    &mut td.scratch,
                );
                td.params.rest_length = ev0.length;
                td.roller_senses.copy_from_slice(&td.scratch.geom.senses);
                td.roller_thetas.copy_from_slice(&td.scratch.geom.theta_wp);
                td.has_roller_thetas = true;
                td.rest_initialized = true;
            }

            let mut eval_params = td.params;
            if let Some(dt) = step_dt
                && dt > 0.0
            {
                // First-order midpoint predictor k*(x + 0.75*dt*v) cancels explicit ZOH force-lag
                // anti-damping under HHT/Newmark/Euler without altering static equilibrium (v = 0).
                eval_params.damping += 0.75 * eval_params.stiffness * dt;
                if td.m_eff.is_finite() && eval_params.damping * dt > 0.8 * td.m_eff {
                    // Passive explicit-damping stability ceiling (leaves stiffness exact).
                    eval_params.damping = 0.8 * td.m_eff / dt;
                }
            }

            let prev_thetas = if td.has_roller_thetas { Some(td.roller_thetas.as_slice()) } else { None };
            let ev = eval_tendon_with_scratch(
                &td.waypoints,
                eval_params,
                by_wp,
                total_payout,
                total_payout_rate,
                &td.roller_senses,
                prev_thetas,
                &mut td.scratch,
            );
            td.roller_senses.copy_from_slice(&td.scratch.geom.senses);
            td.roller_thetas.copy_from_slice(&td.scratch.geom.theta_wp);
            td.has_roller_thetas = true;

            if push_loads {
                for (pf, &wp_i) in td.scratch.forces.iter().zip(&td.scratch.force_wp) {
                    if let Some(b_idx) = td.wp_body_idx[wp_i] {
                        let bk = self.kins[b_idx];
                        let r_arm = sub3(pf.point, bk.pos);
                        self.accum[b_idx].0 = add3(self.accum[b_idx].0, pf.force);
                        self.accum[b_idx].1 = add3(self.accum[b_idx].1, cross3(r_arm, pf.force));
                    }
                }
                if let Some(w) = td.winch {
                    // Reaction torque opposing positive reel-in rotation: tau_on_shaft = -r_winch * T_0
                    let tau = if ev.winch_torque.is_finite() { -ev.winch_torque } else { 0.0 };
                    sim.shaft_torque_set(w.item, tau);
                }
            }

            let o = &mut self.out[td.base..td.base + TENDON_CHANNELS.len() + td.n_seg];
            o[0] = ev.length;
            o[1] = ev.length_rate;
            o[2] = ev.tension_start;
            o[3] = ev.tension_end;
            o[4] = ev.capstan_ratio;
            o[5] = ev.wrap_angle;
            o[6] = ev.winch_torque;
            for k in 0..td.n_seg {
                o[TENDON_CHANNELS.len() + k] = td.scratch.segment_tensions.get(k).copied().unwrap_or(0.0);
            }
        }

        // 2. Evaluate mimic joint couplers
        let body_ids = &self.body_ids;
        let kins = &self.kins;
        for mc in &mut self.mimics {
            let mut eval_params = mc.params;
            if let Some(dt) = step_dt
                && dt > 0.0
            {
                // First-order midpoint predictor kp*(e + 0.75*dt*edot) cancels explicit ZOH force-lag
                // anti-damping under HHT/Newmark/Euler without altering static equilibrium (edot = 0).
                eval_params.kd += 0.75 * eval_params.kp * dt;
                if mc.m_eff.is_finite() && eval_params.kd * dt > 0.8 * mc.m_eff {
                    // Passive explicit-damping stability ceiling (leaves kp exact).
                    eval_params.kd = 0.8 * mc.m_eff / dt;
                }
            }
            let get_mimic_bk = |bid: i32| -> BodyKin {
                if bid == mc.master.body_a {
                    mc.master_idx_a.map_or_else(BodyKin::default, |i| kins[i])
                } else if bid == mc.master.body_b {
                    mc.master_idx_b.map_or_else(BodyKin::default, |i| kins[i])
                } else if bid == mc.slave.body_a {
                    mc.slave_idx_a.map_or_else(BodyKin::default, |i| kins[i])
                } else if bid == mc.slave.body_b {
                    mc.slave_idx_b.map_or_else(BodyKin::default, |i| kins[i])
                } else if bid >= 0
                    && let Ok(i) = body_ids.binary_search(&bid)
                {
                    kins[i]
                } else {
                    BodyKin::default()
                }
            };
            let ev = eval_mimic(&mc.master, &mc.slave, eval_params, mc.state, get_mimic_bk);
            mc.state = ev.next_state;

            if push_loads {
                for w in ev.active_wrenches() {
                    let b_idx = if w.body == mc.slave.body_a {
                        mc.slave_idx_a
                    } else if w.body == mc.slave.body_b {
                        mc.slave_idx_b
                    } else if w.body == mc.master.body_a {
                        mc.master_idx_a
                    } else if w.body == mc.master.body_b {
                        mc.master_idx_b
                    } else {
                        None
                    };
                    if let Some(idx) = b_idx {
                        let bk = self.kins[idx];
                        let r_arm = sub3(w.point, bk.pos);
                        self.accum[idx].0 = add3(self.accum[idx].0, w.force);
                        self.accum[idx].1 = add3(self.accum[idx].1, add3(w.torque, cross3(r_arm, w.force)));
                    }
                }
            }

            let o = &mut self.out[mc.base..mc.base + MIMIC_CHANNELS.len()];
            o[0] = ev.master_coord;
            o[1] = ev.slave_coord;
            o[2] = ev.error;
            o[3] = ev.error_rate;
            o[4] = ev.effort;
            o[5] = ev.master_reaction;
        }

        // 3. Push accumulated wrenches in each body's local reference frame
        if push_loads {
            for (i, fns_opt) in self.body_load_fns.iter().enumerate() {
                if let Some(fns) = fns_opt {
                    let (f_w, t_w) = self.accum[i];
                    let q_inv = qconj(self.kins[i].quat);
                    let f_loc = qrot(q_inv, f_w);
                    let t_loc = qrot(q_inv, t_w);
                    for k in 0..3 {
                        sim.function_set_const(fns[k], if f_loc[k].is_finite() { f_loc[k] } else { 0.0 });
                        sim.function_set_const(fns[3 + k], if t_loc[k].is_finite() { t_loc[k] } else { 0.0 });
                    }
                }
            }
        }

        self.cache_valid = true;
        self.cache_time = t;

        // 4. Publish channel buffer for Probe::Vt without heap reallocation
        if let Ok(mut b) = self.buf.lock() {
            if b.len() == self.out.len() {
                b.copy_from_slice(&self.out);
            } else {
                *b = self.out.clone();
            }
        }
        Ok(())
    }
}

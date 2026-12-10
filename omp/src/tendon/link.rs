//! Runtime of `spatial_tendon` and `mimic_joint` components: resolves routing waypoints and
//! coupled joints at assembly, attaches shared local-frame 6-DOF Chrono body-load accumulators
//! and optional winch shaft torque couplings, steps them before every Chrono substep, and
//! publishes result channels via [`Probe::Vt`].

use super::mimic::{JointDef, JointKind, MimicParams, MimicState, eval_mimic, resolve_joint};
use super::{
    BodyKin, MIMIC, MIMIC_CHANNELS, TENDON, TENDON_CHANNELS, TendonParams, WaypointDef, add3,
    cross3, eval_tendon, is_ground_name, parse_path_json, qconj, qrot, sub3, unit3,
};
use crate::assemble::{Anchor, Ctx, LinkStyle, P, Probe, Target, Visual};
use crate::chrono::{FrameRef, Sim};
use crate::model::{FnSpec, Project};
use std::collections::{BTreeSet, HashMap};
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
    name: String,
    waypoints: Vec<WaypointDef>,
    params: TendonParams,
    auto_rest_length: bool,
    rest_initialized: bool,
    winch: Option<WinchShaft>,
    payout_fn: FnSpec,
    /// Optional control-block override (`ctl_actuator` / `ctl_pid` targeting `Tendon | payout`).
    ctrl_payout: Option<f64>,
    roller_senses: Vec<f64>,
    /// Minimum effective translational inertia [kg] among movable coupled bodies (`inf` if all fixed).
    m_eff: f64,
    /// First index of this tendon's 7 channels in `TendonRt::out`.
    base: usize,
}

/// Runtime state of one `mimic_joint` component.
#[derive(Clone, Debug)]
struct MimicItem {
    #[allow(dead_code)]
    name: String,
    master: JointDef,
    slave: JointDef,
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
    /// Explicit-coupling stability step ceiling [s] (`None` when all coupled bodies are fixed or massless-load).
    max_stable_dt: Option<f64>,
    /// All distinct non-ground Chrono body ids queried each substep.
    body_ids: Vec<i32>,
    /// Shared local-frame 6-DOF `body_load` constant function ids `[Fx, Fy, Fz, Tx, Ty, Tz]` per Chrono body.
    body_loads: HashMap<i32, [i32; 6]>,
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
        // local = true, point = [0, 0, 0] applies force at the body reference origin in body ref frame
        cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid)?;
        *slot = fid;
    }
    body_loads.insert(bid, fns);
    Ok(())
}

/// Reduced inertia $(1/m_a + 1/m_b)^{-1}$ for two series bodies (handles `f64::INFINITY` cleanly).
fn reduced_inertia(a: f64, b: f64) -> f64 {
    let inv = (if a.is_finite() && a > 0.0 { 1.0 / a } else { 0.0 })
        + (if b.is_finite() && b > 0.0 { 1.0 / b } else { 0.0 });
    if inv > 0.0 { 1.0 / inv } else { f64::INFINITY }
}

/// Estimates `(mass [kg], min_rotational_inertia [kg·m²])` of Chrono body `bid` (`(inf, inf)` for ground or fixed bodies).
fn body_mass_props(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
    bid: i32,
) -> (f64, f64) {
    if bid < 0 {
        return (f64::INFINITY, f64::INFINITY);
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
    if let Some(c) = comp {
        let p = P { comp: c, project, case };
        if p.boolean("fixed") {
            return (f64::INFINITY, f64::INFINITY);
        }
    }
    let mass = cx.sim.body_get_ext(bid)[10];
    if !(mass > 0.0 && mass.is_finite()) {
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut i_min = 0.01 * mass;
    if let Some(c) = comp {
        let p = P { comp: c, project, case };
        let mode = p.choice("mass_mode");
        if matches!(mode.as_str(), "Given mass and inertia" | "Given mass, COM and inertia")
            && let Ok(ixx) = p.vec3("inertia")
        {
            let m_i = ixx.into_iter().filter(|v| v.is_finite() && *v > 0.0).fold(f64::INFINITY, f64::min);
            if m_i.is_finite() {
                i_min = m_i;
            }
        } else if let Ok(r) = p.num("radius")
            && r > 0.0
            && r.is_finite()
        {
            i_min = (0.4 * mass * r * r).max(1e-6 * mass);
        }
    }
    (mass, i_min)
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

/// Evaluates `FnSpec` value and smooth time derivative via central finite difference.
fn eval_fn_with_deriv(f: &FnSpec, t: f64) -> (f64, f64) {
    if let FnSpec::Const { v } = f {
        return (*v, 0.0);
    }
    let val = f.eval(t);
    let h = 1e-6_f64;
    let deriv = if t >= h {
        (f.eval(t + h) - f.eval(t - h)) / (2.0 * h)
    } else {
        (f.eval(t + h) - val) / h
    };
    (val, if deriv.is_finite() { deriv } else { 0.0 })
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
    let mut reg_channels: Vec<(String, &'static [(&'static str, &'static str)], usize)> = Vec::new();

    // 1. Assemble spatial_tendon components
    for c in &tendon_comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };

        let specs = parse_path_json(&p.text("path_json")).map_err(ctx)?;
        let mut waypoints = Vec::with_capacity(specs.len());
        for (i, w) in specs.iter().enumerate() {
            let body = resolve_body_name(cx, project, targets, &w.body)
                .map_err(|e| ctx(format!("waypoint {i}: {e}")))?;
            if body >= 0 {
                body_set.insert(body);
                ensure_body_loads(cx, &mut body_loads, body).map_err(ctx)?;
            }
            waypoints.push(WaypointDef {
                kind: w.kind,
                body,
                local_pos: w.pos,
                local_axis: unit3(w.axis),
                radius: w.radius,
                mu: w.mu,
                side: w.side,
                turns: w.turns,
                capstan: w.capstan,
            });
        }

        let stiffness = p.num("stiffness").map_err(ctx)?.max(0.0);
        let damping = p.num("damping").map_err(ctx)?.max(0.0);
        let rest_raw = p.num("rest_length").map_err(ctx)?;
        let auto_rest_length = rest_raw <= 0.0;
        let v_eps = p.num("v_eps").map_err(ctx)?;
        if v_eps <= 0.0 {
            return Err(ctx("v_eps must be > 0 m/s".into()));
        }
        let winch_radius = p.num("winch_radius").map_err(ctx)?.max(0.0);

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

        let payout_fn = p.func("payout");

        // Emit visual rod links between consecutive waypoint centers for 3D rendering
        for pair in waypoints.windows(2) {
            cx.visuals.push(Visual::Link {
                a: Anchor { body: pair[0].body, local: pair[0].local_pos },
                b: Anchor { body: pair[1].body, local: pair[1].local_pos },
                style: LinkStyle::Rod,
                comp: c.id,
                l0: 0.0,
                r: 0.0,
            });
        }

        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, TENDON_CHANNELS.len()));
        reg_channels.push((c.name.clone(), TENDON_CHANNELS, base));

        let mut m_eff = f64::INFINITY;
        for w in &waypoints {
            if w.body >= 0 {
                let (m_b, i_b) = body_mass_props(cx, project, case, targets, w.body);
                m_eff = m_eff.min(m_b);
                // Account for rotational effective mass I / r^2 at tendon lever arms and pulley radii
                let r2 = w.local_pos[0] * w.local_pos[0]
                    + w.local_pos[1] * w.local_pos[1]
                    + w.local_pos[2] * w.local_pos[2];
                let r_eff = r2.sqrt().max(w.radius.max(0.0));
                if r_eff > 1e-6 && i_b.is_finite() && i_b > 0.0 {
                    m_eff = m_eff.min(i_b / (r_eff * r_eff));
                }
            }
        }

        let n_wp = waypoints.len();
        tendons.push(TendonItem {
            name: c.name.clone(),
            waypoints,
            params: TendonParams {
                stiffness,
                damping,
                rest_length: if auto_rest_length { 0.0 } else { rest_raw },
                v_eps,
                winch_radius,
            },
            auto_rest_length,
            rest_initialized: !auto_rest_length,
            winch,
            payout_fn,
            ctrl_payout: None,
            roller_senses: vec![0.0; n_wp],
            m_eff,
            base,
        });
    }

    // 2. Assemble mimic_joint components
    for c in &mimic_comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };

        let master_name = p.text("master");
        let slave_name = p.text("slave");
        let master = resolve_joint(cx, project, case, mech_interfaces, &master_name)
            .map_err(|e| ctx(format!("master: {e}")))?;
        let slave = resolve_joint(cx, project, case, mech_interfaces, &slave_name)
            .map_err(|e| ctx(format!("slave: {e}")))?;

        let bilateral = p.boolean("bilateral");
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

        let ratio = p.num("ratio").map_err(ctx)?;
        let offset = p.num("offset").map_err(ctx)?;
        let kp = p.num("kp").map_err(ctx)?.max(0.0);
        let kd = p.num("kd").map_err(ctx)?.max(0.0);
        let max_effort = p.num("max_effort").map_err(ctx)?.max(0.0);

        let joint_inertia = |cx: &mut Ctx, j: &JointDef, jname: &str| -> f64 {
            if joint_is_prescribed(project, case, jname) {
                return f64::INFINITY;
            }
            let (ma, ia) = body_mass_props(cx, project, case, targets, j.body_a);
            let (mb, ib) = body_mass_props(cx, project, case, targets, j.body_b);
            match j.kind {
                JointKind::Prismatic => reduced_inertia(ma, mb),
                JointKind::Revolute => reduced_inertia(ia, ib),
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
        reg_channels.push((c.name.clone(), MIMIC_CHANNELS, base));

        mimics.push(MimicItem {
            name: c.name.clone(),
            master,
            slave,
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
    for (name, chans, base) in reg_channels {
        for (i, (cname, unit)) in chans.iter().enumerate() {
            cx.ch(&name, cname, unit, Probe::Vt(buf.clone(), base + i));
        }
    }

    cx.log.push(format!(
        "tendon/mimic: {} spatial tendon(s), {} mimic joint(s), {} coupled body(ies)",
        tendons.len(),
        mimics.len(),
        body_loads.len()
    ));

    Ok(Some(TendonRt {
        tendons,
        mimics,
        max_stable_dt,
        body_ids: body_set.into_iter().collect(),
        body_loads,
        out,
        buf,
    }))
}

impl TendonRt {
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
        let mut matched = false;
        for td in &mut self.tendons {
            if td.name == comp {
                td.ctrl_payout = Some(if val.is_finite() { val } else { 0.0 });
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

        // Snapshot all touched bodies once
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

        // Per-body world wrench accumulators: (F_world, T_ref_world about body ref origin)
        let mut accum: HashMap<i32, ([f64; 3], [f64; 3])> = HashMap::with_capacity(self.body_loads.len());
        for &bid in self.body_loads.keys() {
            accum.insert(bid, ([0.0; 3], [0.0; 3]));
        }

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
                Some(u) => (u, 0.0),
                None => eval_fn_with_deriv(&td.payout_fn, t),
            };
            let total_payout = shaft_payout + cmd_payout;
            let total_payout_rate = shaft_rate + cmd_rate;

            if td.auto_rest_length && !td.rest_initialized {
                let ev0 = eval_tendon(&td.waypoints, td.params, get_kin, 0.0, 0.0, &td.roller_senses);
                td.params.rest_length = ev0.length;
                td.roller_senses = ev0.roller_senses;
                td.rest_initialized = true;
            }

            let mut eval_params = td.params;
            if let Some(dt) = step_dt && dt > 0.0 {
                // First-order midpoint predictor k*(x + 0.75*dt*v) cancels explicit ZOH force-lag
                // anti-damping under HHT/Newmark/Euler without altering static equilibrium (v = 0).
                eval_params.damping += 0.75 * eval_params.stiffness * dt;
                if td.m_eff.is_finite() && eval_params.damping * dt > 0.8 * td.m_eff {
                    // Passive explicit-damping stability ceiling (leaves stiffness exact).
                    eval_params.damping = 0.8 * td.m_eff / dt;
                }
            }

            let ev = eval_tendon(
                &td.waypoints,
                eval_params,
                get_kin,
                total_payout,
                total_payout_rate,
                &td.roller_senses,
            );
            td.roller_senses = ev.roller_senses;

            if push_loads {
                for pf in &ev.forces {
                    if pf.body >= 0
                        && let Some(entry) = accum.get_mut(&pf.body)
                    {
                        let bk = get_kin(pf.body);
                        let r_arm = sub3(pf.point, bk.pos);
                        entry.0 = add3(entry.0, pf.force);
                        entry.1 = add3(entry.1, cross3(r_arm, pf.force));
                    }
                }
                if let Some(w) = td.winch {
                    // Reaction torque opposing positive reel-in rotation: tau_on_shaft = -r_winch * T_0
                    let tau = if ev.winch_torque.is_finite() { -ev.winch_torque } else { 0.0 };
                    sim.shaft_torque_set(w.item, tau);
                }
            }

            let o = &mut self.out[td.base..td.base + TENDON_CHANNELS.len()];
            o[0] = ev.length;
            o[1] = ev.length_rate;
            o[2] = ev.tension_start;
            o[3] = ev.tension_end;
            o[4] = ev.capstan_ratio;
            o[5] = ev.wrap_angle;
            o[6] = ev.winch_torque;
        }

        // 2. Evaluate mimic joint couplers
        for mc in &mut self.mimics {
            let mut eval_params = mc.params;
            if let Some(dt) = step_dt && dt > 0.0 {
                // First-order midpoint predictor kp*(e + 0.75*dt*edot) cancels explicit ZOH force-lag
                // anti-damping under HHT/Newmark/Euler without altering static equilibrium (edot = 0).
                eval_params.kd += 0.75 * eval_params.kp * dt;
                if mc.m_eff.is_finite() && eval_params.kd * dt > 0.8 * mc.m_eff {
                    // Passive explicit-damping stability ceiling (leaves kp exact).
                    eval_params.kd = 0.8 * mc.m_eff / dt;
                }
            }
            let ev = eval_mimic(&mc.master, &mc.slave, eval_params, mc.state, get_kin);
            mc.state = ev.next_state;

            if push_loads {
                for w in &ev.wrenches {
                    if w.body >= 0
                        && let Some(entry) = accum.get_mut(&w.body)
                    {
                        let bk = get_kin(w.body);
                        let r_arm = sub3(w.point, bk.pos);
                        entry.0 = add3(entry.0, w.force);
                        entry.1 = add3(entry.1, add3(w.torque, cross3(r_arm, w.force)));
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
            for (&bid, fns) in &self.body_loads {
                let bk = get_kin(bid);
                let (f_w, t_w) = accum.get(&bid).copied().unwrap_or(([0.0; 3], [0.0; 3]));
                let q_inv = qconj(bk.quat);
                let f_loc = qrot(q_inv, f_w);
                let t_loc = qrot(q_inv, t_w);
                for k in 0..3 {
                    sim.function_set_const(fns[k], if f_loc[k].is_finite() { f_loc[k] } else { 0.0 });
                    sim.function_set_const(fns[3 + k], if t_loc[k].is_finite() { t_loc[k] } else { 0.0 });
                }
            }
        }

        // 4. Publish channel buffer for Probe::Vt
        if let Ok(mut b) = self.buf.lock() {
            *b = self.out.clone();
        }
        Ok(())
    }
}

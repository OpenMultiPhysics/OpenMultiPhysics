//! Pure-Rust bilateral PD mimic joint coupler (`mimic_joint`).
//!
//! # Governing equations (SI units)
//!
//! Couples two 1-DOF joints — a **master** joint (coordinate $q_1$, velocity $\dot{q}_1$) and a
//! **slave** joint (coordinate $q_2$, velocity $\dot{q}_2$) — across any combination of revolute
//! (`revolute`, `motor_rot`) and prismatic (`prismatic`, `motor_lin`) joints without adding
//! redundant kinematic constraints:
//!
//! $$e = q_2 - (k\,q_1 + b), \qquad \dot{e} = \dot{q}_2 - k\,\dot{q}_1,$$
//! $$Q_{\mathrm{raw}} = -(k_p\,e + k_d\,\dot{e}), \qquad
//!   Q = \begin{cases} \operatorname{clamp}(Q_{\mathrm{raw}}, -Q_{\max}, +Q_{\max}) & Q_{\max} > 0, \\ Q_{\mathrm{raw}} & Q_{\max} = 0. \end{cases}$$
//!
//! ## Exact 3D joint kinematics
//!
//! Each joint attaches an initial world frame $(\mathbf{p}_0, \mathbf{Q}_0)$ (with local $z$-axis
//! along the joint axis $\hat{\mathbf{u}}_0$) rigidly to body A (`local_pos_a`, `local_quat_a`)
//! and body B (`local_pos_b`, `local_quat_b`) at assembly ($t = 0$). At time $t$, with world joint
//! frames $(\mathbf{P}_A, \mathbf{Q}_A)$ and $(\mathbf{P}_B, \mathbf{Q}_B)$ and current world
//! joint axis $\hat{\mathbf{u}} = \mathbf{Q}_B \cdot \hat{\mathbf{e}}_z$:
//!
//! * **Prismatic** [m, m/s]:
//!   $$q = (\mathbf{P}_A - \mathbf{P}_B)\cdot\hat{\mathbf{u}}, \qquad
//!     \dot{q} = \big(\mathbf{V}_A - \mathbf{V}_B - \boldsymbol{\omega}_B \times (\mathbf{P}_A - \mathbf{P}_B)\big)\cdot\hat{\mathbf{u}}.$$
//! * **Revolute** [rad, rad/s]:
//!   $$\mathbf{q}_{\mathrm{rel}} = \mathbf{Q}_B^{-1} \otimes \mathbf{Q}_A, \qquad
//!     \theta_{\mathrm{wrap}} = 2\operatorname{atan2}(q_{\mathrm{rel},z},\,q_{\mathrm{rel},w}), \qquad
//!     \dot{q} = (\boldsymbol{\omega}_A - \boldsymbol{\omega}_B)\cdot\hat{\mathbf{u}},$$
//!   unwrapped continuously across $\pm\pi$ from $q(0) = 0$.
//!
//! ## Action–reaction and power conservation
//!
//! * Slave joint receives generalized effort $+Q$ on body A and $-Q$ on body B along $\hat{\mathbf{u}}_2$
//!   (point forces $\pm Q\hat{\mathbf{u}}_2$ both applied on the common line of action $\mathbf{P}_{A,2}$
//!   for prismatic joints; pure torques $\pm Q\hat{\mathbf{u}}_2$ for revolute joints).
//! * When `bilateral = true`, the master joint receives the exact virtual-work reaction
//!   $Q_1 = -k\,Q$ on body A and $+k\,Q$ on body B along $\hat{\mathbf{u}}_1$.
//! * Total mechanical power injected into the four bodies is:
//!   $$\mathcal{P} = Q\,\dot{q}_2 + (-k\,Q)\,\dot{q}_1 = Q\,\dot{e}
//!                 = -\frac{d}{dt}\!\left(\frac{1}{2}k_p e^2\right) - k_d \dot{e}^2 \le 0$$
//!   (strictly passive for $k_p \ge 0, k_d \ge 0$), while linear and angular momentum are conserved
//!   identically across every body pair ($\sum\mathbf{F} = \mathbf{0}$, $\sum\mathbf{M}_O = \mathbf{0}$).

use super::{BodyKin, add3, cross3, dot3, qconj, qmul, qrot, quat_from_z, scale3, sub3, unit3, wrap_pi};
use crate::assemble::{Anchor, Ctx, P, Visual};
use crate::chrono::FrameRef;
use crate::model::Project;
use std::collections::HashMap;

/// Kinematic degree-of-freedom type of a coupled joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    Revolute,
    Prismatic,
}

/// Resolved 1-DOF joint geometry anchored in the local frames of its two host bodies.
#[derive(Clone, Debug)]
pub struct JointDef {
    pub kind: JointKind,
    /// Moving / primary body handle (`-1` = ground).
    pub body_a: i32,
    /// Reference / housing body handle (`-1` = ground).
    pub body_b: i32,
    /// Joint origin in body A's local reference frame [m].
    pub local_pos_a: [f64; 3],
    /// Joint frame orientation (local +Z = joint axis) in body A's local frame.
    pub local_quat_a: [f64; 4],
    /// Joint origin in body B's local reference frame [m].
    pub local_pos_b: [f64; 3],
    /// Joint frame orientation (local +Z = joint axis) in body B's local frame.
    pub local_quat_b: [f64; 4],
}

impl JointDef {
    /// Constructs a `JointDef` from the initial assembled world joint position, world axis, and body poses.
    pub fn from_initial_world(
        kind: JointKind,
        body_a: i32,
        kin_a: BodyKin,
        body_b: i32,
        kin_b: BodyKin,
        world_pos: [f64; 3],
        world_axis: [f64; 3],
    ) -> Self {
        let q0 = quat_from_z(world_axis);
        let local_pos_a = qrot(qconj(kin_a.quat), sub3(world_pos, kin_a.pos));
        let local_quat_a = qmul(qconj(kin_a.quat), q0);
        let local_pos_b = qrot(qconj(kin_b.quat), sub3(world_pos, kin_b.pos));
        let local_quat_b = qmul(qconj(kin_b.quat), q0);
        Self { kind, body_a, body_b, local_pos_a, local_quat_a, local_pos_b, local_quat_b }
    }

    /// Returns a 3D visual [`Anchor`] fixed at this joint's origin on its primary body
    /// (falling back to the reference body or world ground if `body_a < 0`).
    pub fn visual_anchor(&self) -> Anchor {
        if self.body_a >= 0 {
            Anchor { body: self.body_a, local: self.local_pos_a }
        } else {
            Anchor { body: self.body_b, local: self.local_pos_b }
        }
    }

    /// Evaluates current joint coordinate `q`, velocity `qdot`, world axis `axis`, and application point `pt_a`.
    ///
    /// For revolute joints, `unwrap_state` tracks `(prev_wrapped, unwrapped)` to accumulate continuous multi-turn angles.
    pub fn state(
        &self,
        kin_a: BodyKin,
        kin_b: BodyKin,
        unwrap_state: Option<(f64, f64)>,
    ) -> (f64, f64, [f64; 3], [f64; 3], (f64, f64)) {
        let pa = kin_a.world_point(self.local_pos_a);
        let pb = kin_b.world_point(self.local_pos_b);
        let qa = qmul(kin_a.quat, self.local_quat_a);
        let qb = qmul(kin_b.quat, self.local_quat_b);
        let axis = unit3(qrot(qb, [0.0, 0.0, 1.0]));

        match self.kind {
            JointKind::Prismatic => {
                let dp = sub3(pa, pb);
                let va = kin_a.point_vel(pa);
                let vb = kin_b.point_vel(pb);
                let q = dot3(dp, axis);
                let rel_v = sub3(sub3(va, vb), cross3(kin_b.angvel, dp));
                let qdot = dot3(rel_v, axis);
                (q, qdot, axis, pa, (0.0, q))
            }
            JointKind::Revolute => {
                let q_rel = qmul(qconj(qb), qa);
                // 2 * atan2(qz, qw) wrapped into (-pi, pi] is invariant under q <-> -q
                let wrapped = wrap_pi(2.0 * q_rel[3].atan2(q_rel[0]));
                let unwrapped = match unwrap_state {
                    Some((prev_w, prev_u)) => prev_u + wrap_pi(wrapped - prev_w),
                    None => wrapped,
                };
                let qdot = dot3(sub3(kin_a.angvel, kin_b.angvel), axis);
                (unwrapped, qdot, axis, pa, (wrapped, unwrapped))
            }
        }
    }
}

/// Parameters of one `mimic_joint` coupler.
#[derive(Clone, Copy, Debug)]
pub struct MimicParams {
    pub ratio: f64,
    pub offset: f64,
    pub kp: f64,
    pub kd: f64,
    pub max_effort: f64,
    pub bilateral: bool,
}

/// Persistent unwrapping state of one `mimic_joint`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MimicState {
    pub master_unwrap: Option<(f64, f64)>,
    pub slave_unwrap: Option<(f64, f64)>,
}

/// Generalized wrench contribution on one rigid body (world frame, force applied at `point`, plus pure torque).
#[derive(Clone, Copy, Debug)]
pub struct BodyWrench {
    pub body: i32,
    pub point: [f64; 3],
    pub force: [f64; 3],
    pub torque: [f64; 3],
}

impl Default for BodyWrench {
    fn default() -> Self {
        Self { body: -1, point: [0.0; 3], force: [0.0; 3], torque: [0.0; 3] }
    }
}

/// Evaluation result of one `mimic_joint` at a given instant (stack-allocated, zero heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct MimicEval {
    pub master_coord: f64,
    pub slave_coord: f64,
    pub error: f64,
    pub error_rate: f64,
    pub effort: f64,
    pub master_reaction: f64,
    pub wrenches: ([BodyWrench; 4], usize),
    pub next_state: MimicState,
}

impl MimicEval {
    /// Active wrench slice `&wrenches.0[..wrenches.1]`.
    #[inline]
    pub fn active_wrenches(&self) -> &[BodyWrench] {
        &self.wrenches.0[..self.wrenches.1]
    }
}

/// Appends the equal-and-opposite world wrenches for generalized effort `effort` acting on `joint`.
#[inline]
fn push_joint_wrenches(
    out: &mut [BodyWrench; 4],
    count: &mut usize,
    joint: &JointDef,
    axis: [f64; 3],
    pt: [f64; 3],
    effort: f64,
) {
    if effort.abs() <= 0.0 {
        return;
    }
    match joint.kind {
        JointKind::Prismatic => {
            let f = scale3(axis, effort);
            out[*count] = BodyWrench { body: joint.body_a, point: pt, force: f, torque: [0.0; 3] };
            out[*count + 1] = BodyWrench { body: joint.body_b, point: pt, force: scale3(f, -1.0), torque: [0.0; 3] };
            *count += 2;
        }
        JointKind::Revolute => {
            let tq = scale3(axis, effort);
            out[*count] = BodyWrench { body: joint.body_a, point: pt, force: [0.0; 3], torque: tq };
            out[*count + 1] = BodyWrench { body: joint.body_b, point: pt, force: [0.0; 3], torque: scale3(tq, -1.0) };
            *count += 2;
        }
    }
}

/// Evaluates one `mimic_joint` coupler from current rigid-body kinematics.
pub fn eval_mimic(
    master: &JointDef,
    slave: &JointDef,
    params: MimicParams,
    state: MimicState,
    bodies: impl Fn(i32) -> BodyKin,
) -> MimicEval {
    let (q1, q1d, ax1, pt1, u1) = master.state(bodies(master.body_a), bodies(master.body_b), state.master_unwrap);
    let (q2, q2d, ax2, pt2, u2) = slave.state(bodies(slave.body_a), bodies(slave.body_b), state.slave_unwrap);

    let error = q2 - (params.ratio * q1 + params.offset);
    let error_rate = q2d - params.ratio * q1d;
    let raw_q = -(params.kp * error + params.kd * error_rate);
    let effort = if params.max_effort > 0.0 { raw_q.clamp(-params.max_effort, params.max_effort) } else { raw_q };
    let master_reaction = if params.bilateral { -params.ratio * effort } else { 0.0 };

    let mut wrenches = [BodyWrench::default(); 4];
    let mut n_wrenches = 0usize;
    push_joint_wrenches(&mut wrenches, &mut n_wrenches, slave, ax2, pt2, effort);
    if params.bilateral {
        push_joint_wrenches(&mut wrenches, &mut n_wrenches, master, ax1, pt1, master_reaction);
    }

    MimicEval {
        master_coord: q1,
        slave_coord: q2,
        error,
        error_rate,
        effort,
        master_reaction,
        wrenches: (wrenches, n_wrenches),
        next_state: MimicState { master_unwrap: Some(u1), slave_unwrap: Some(u2) },
    }
}

/// Resolves an existing `revolute`, `prismatic`, `motor_rot`, or `motor_lin` component in `project`
/// into a [`JointDef`] using the assembled Chrono poses and `cx.visuals`.
pub(crate) fn resolve_joint(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    joint_name: &str,
) -> Result<JointDef, String> {
    let jname = joint_name.trim();
    let comp = project
        .components
        .iter()
        .find(|c| c.name == jname)
        .ok_or_else(|| format!("joint '{jname}' was not found in the model"))?;

    let (kind, iface_a, iface_b) = match comp.kind.as_str() {
        "revolute" => (JointKind::Revolute, "A", "B"),
        "prismatic" => (JointKind::Prismatic, "A", "B"),
        "motor_rot" => (JointKind::Revolute, "rotor", "stator"),
        "motor_lin" => (JointKind::Prismatic, "slider", "guide"),
        other => {
            return Err(format!(
                "joint '{jname}' has kind '{other}' (mimic_joint supports revolute, prismatic, motor_rot, and motor_lin)"
            ));
        }
    };

    let body_of = |iface: &str| -> Result<i32, String> {
        match mech_interfaces.get(&(comp.id, iface.to_string())).copied() {
            None | Some(FrameRef::Ground) => Ok(-1),
            Some(FrameRef::Body(b)) => Ok(b),
            Some(FrameRef::Node(_)) => Err(format!(
                "joint '{jname}' interface '{iface}' is attached to an FEA node; mimic_joint requires rigid-body or ground joints"
            )),
        }
    };
    let body_a = body_of(iface_a)?;
    let body_b = body_of(iface_b)?;

    let body_kin = |sim: &mut crate::chrono::Sim, b: i32| -> BodyKin {
        if b < 0 {
            BodyKin::default()
        } else {
            let s = sim.body_get(b);
            BodyKin {
                pos: [s[0], s[1], s[2]],
                quat: [s[3], s[4], s[5], s[6]],
                vel: [s[7], s[8], s[9]],
                angvel: [s[10], s[11], s[12]],
            }
        }
    };
    let kin_a = body_kin(&mut cx.sim, body_a);
    let kin_b = body_kin(&mut cx.sim, body_b);

    // Prefer the exact resolved world position and axis already recorded in cx.visuals during pass 2
    let mut resolved_geom: Option<([f64; 3], [f64; 3])> = None;
    for v in &cx.visuals {
        match v {
            Visual::Glyph { at, glyph, comp: vcomp, .. } if *vcomp == comp.id => {
                let bk_at = body_kin(&mut cx.sim, at.body);
                let pos = bk_at.world_point(at.local);
                resolved_geom = Some((pos, unit3(glyph.axis)));
                break;
            }
            Visual::Joint { at, axis, comp: vcomp, .. } if *vcomp == comp.id => {
                let bk_at = body_kin(&mut cx.sim, at.body);
                let pos = bk_at.world_point(at.local);
                resolved_geom = Some((pos, unit3(*axis)));
                break;
            }
            _ => {}
        }
    }

    let (world_pos, world_axis) = match resolved_geom {
        Some(g) => g,
        None => {
            let p = P { comp, project, case };
            let pos = p.vec3("pos").unwrap_or_else(|_| add3(scale3(kin_a.pos, 0.5), scale3(kin_b.pos, 0.5)));
            let raw_ax = p.vec3("axis").unwrap_or([0.0, 0.0, 1.0]);
            let ax = match p.choice("axis_mode").as_str() {
                "In A frame" => qrot(kin_a.quat, raw_ax),
                "In B frame" => qrot(kin_b.quat, raw_ax),
                _ => raw_ax,
            };
            (pos, unit3(ax))
        }
    };

    Ok(JointDef::from_initial_world(kind, body_a, kin_a, body_b, kin_b, world_pos, world_axis))
}

// ------------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tendon::norm3;
    use std::f64::consts::PI;

    fn rot_z(angle: f64) -> [f64; 4] {
        let h = 0.5 * angle;
        [h.cos(), 0.0, 0.0, h.sin()]
    }

    #[test]
    fn parallel_jaw_prismatic_mimic_neg_one_ratio_and_energy_balance() {
        // Two jaws sliding along +X relative to a moving/rotating gripper base (body 0)
        // Left jaw = body 1, Right jaw = body 2, ratio = -1 (symmetric parallel-jaw gripper)
        let base0 = BodyKin::default();
        let jaw1_0 = BodyKin { pos: [-0.05, 0.0, 0.0], ..Default::default() };
        let jaw2_0 = BodyKin { pos: [0.05, 0.0, 0.0], ..Default::default() };

        let master =
            JointDef::from_initial_world(JointKind::Prismatic, 1, jaw1_0, 0, base0, [-0.05, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let slave =
            JointDef::from_initial_world(JointKind::Prismatic, 2, jaw2_0, 0, base0, [0.05, 0.0, 0.0], [1.0, 0.0, 0.0]);

        // Rotate entire gripper by 90 deg about Z and spin it at omega_z = 2 rad/s,
        // while master jaw moves +0.02 m along rotated +X (world +Y) and slave lags at -0.015 m (error = +0.005 m)
        let q_base = rot_z(0.5 * PI);
        let omega_b = [0.0, 0.0, 2.0];
        let v_base = [0.3, -0.2, 0.1];
        let base = BodyKin { pos: [1.0, 2.0, 0.0], quat: q_base, vel: v_base, angvel: omega_b };

        let q1_true = 0.02;
        let q1d_true = 0.1;
        let q2_true = -0.015;
        let q2d_true = -0.04;

        let ax = qrot(q_base, [1.0, 0.0, 0.0]); // world +Y
        let p1 = add3(base.pos, qrot(q_base, [-0.05 + q1_true, 0.0, 0.0]));
        let p2 = add3(base.pos, qrot(q_base, [0.05 + q2_true, 0.0, 0.0]));
        let v1 = add3(add3(v_base, cross3(omega_b, sub3(p1, base.pos))), scale3(ax, q1d_true));
        let v2 = add3(add3(v_base, cross3(omega_b, sub3(p2, base.pos))), scale3(ax, q2d_true));

        let jaw1 = BodyKin { pos: p1, quat: q_base, vel: v1, angvel: omega_b };
        let jaw2 = BodyKin { pos: p2, quat: q_base, vel: v2, angvel: omega_b };

        let params = MimicParams { ratio: -1.0, offset: 0.0, kp: 5000.0, kd: 100.0, max_effort: 0.0, bilateral: true };
        let bodies = |id: i32| match id {
            0 => base,
            1 => jaw1,
            2 => jaw2,
            _ => BodyKin::default(),
        };

        let ev = eval_mimic(&master, &slave, params, MimicState::default(), bodies);
        assert!((ev.master_coord - q1_true).abs() < 1e-12);
        assert!((ev.slave_coord - q2_true).abs() < 1e-12);
        let expected_e = q2_true - (-1.0 * q1_true);
        let expected_ed = q2d_true - (-1.0 * q1d_true);
        assert!((ev.error - expected_e).abs() < 1e-12);
        assert!((ev.error_rate - expected_ed).abs() < 1e-12);
        let expected_q = -(params.kp * expected_e + params.kd * expected_ed);
        assert!((ev.effort - expected_q).abs() < 1e-10);
        assert!((ev.master_reaction - (-params.ratio * expected_q)).abs() < 1e-10);

        // Exact momentum and power balance across all bodies
        let mut f_sum = [0.0; 3];
        let mut m_sum = [0.0; 3];
        let mut power = 0.0;
        for w in ev.active_wrenches() {
            f_sum = add3(f_sum, w.force);
            m_sum = add3(m_sum, add3(w.torque, cross3(w.point, w.force)));
            let bk = bodies(w.body);
            power += dot3(w.force, bk.point_vel(w.point)) + dot3(w.torque, bk.angvel);
        }
        assert!(norm3(f_sum) < 1e-12, "force residual = {:?}", f_sum);
        assert!(norm3(m_sum) < 1e-11, "moment residual = {:?}", m_sum);
        let expected_power = ev.effort * ev.error_rate;
        assert!((power - expected_power).abs() < 1e-10, "power={} expected={}", power, expected_power);
    }

    #[test]
    fn revolute_mimic_unwraps_past_pi_and_preserves_ratio() {
        let master = JointDef::from_initial_world(
            JointKind::Revolute,
            1,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [0.0; 3],
            [0.0, 0.0, 1.0],
        );
        let slave = JointDef::from_initial_world(
            JointKind::Revolute,
            2,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let params = MimicParams { ratio: 2.0, offset: 0.1, kp: 100.0, kd: 5.0, max_effort: 0.0, bilateral: true };

        let mut st = MimicState::default();
        // Step master from 0 to 1.5*pi in 12 increments, slave tracking 2*q1 + 0.1 (reaching 3*pi + 0.1)
        for step in 0..=12 {
            let a1 = 1.5 * PI * (step as f64) / 12.0;
            let a2 = 2.0 * a1 + 0.1;
            let ev = eval_mimic(&master, &slave, params, st, |id| match id {
                1 => BodyKin { quat: rot_z(a1), ..Default::default() },
                2 => BodyKin { quat: rot_z(a2), ..Default::default() },
                _ => BodyKin::default(),
            });
            st = ev.next_state;
            assert!((ev.master_coord - a1).abs() < 1e-12, "step {step}: q1={} vs {}", ev.master_coord, a1);
            assert!((ev.slave_coord - a2).abs() < 1e-12, "step {step}: q2={} vs {}", ev.slave_coord, a2);
            assert!(ev.error.abs() < 1e-12);
            assert!(ev.effort.abs() < 1e-12);
        }
    }

    #[test]
    fn revolute_to_prismatic_cross_domain_mimic_and_effort_saturation() {
        // Revolute master (rad) drives prismatic slave (m) with ratio = 0.05 m/rad, clamped to max_effort = 20 N
        let master = JointDef::from_initial_world(
            JointKind::Revolute,
            1,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [0.0; 3],
            [0.0, 0.0, 1.0],
        );
        let slave = JointDef::from_initial_world(
            JointKind::Prismatic,
            2,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [0.0; 3],
            [1.0, 0.0, 0.0],
        );
        let params = MimicParams { ratio: 0.05, offset: 0.0, kp: 10_000.0, kd: 0.0, max_effort: 20.0, bilateral: true };
        let ev = eval_mimic(&master, &slave, params, MimicState::default(), |id| match id {
            1 => BodyKin { quat: rot_z(1.0), ..Default::default() },
            2 => BodyKin { pos: [0.0, 0.0, 0.0], ..Default::default() }, // error = -0.05 m -> raw +500 N -> clamped +20 N
            _ => BodyKin::default(),
        });
        assert!((ev.effort - 20.0).abs() < 1e-12);
        // Master reaction torque = -0.05 * 20 = -1.0 N*m
        assert!((ev.master_reaction - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn unilateral_mimic_exerts_zero_master_reaction() {
        let master = JointDef::from_initial_world(
            JointKind::Prismatic,
            1,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [0.0; 3],
            [1.0, 0.0, 0.0],
        );
        let slave = JointDef::from_initial_world(
            JointKind::Prismatic,
            2,
            BodyKin::default(),
            -1,
            BodyKin::default(),
            [0.0; 3],
            [1.0, 0.0, 0.0],
        );
        let params = MimicParams { ratio: 1.0, offset: 0.0, kp: 100.0, kd: 0.0, max_effort: 0.0, bilateral: false };
        let ev = eval_mimic(&master, &slave, params, MimicState::default(), |id| match id {
            1 => BodyKin { pos: [0.1, 0.0, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        });
        assert!((ev.effort - 10.0).abs() < 1e-12);
        assert_eq!(ev.master_reaction, 0.0);
        assert!(ev.active_wrenches().iter().all(|w| w.body != 1));
    }
}

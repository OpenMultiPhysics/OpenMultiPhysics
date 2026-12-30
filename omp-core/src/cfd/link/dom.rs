use super::coupling_math::{
    DomainAsyncEligibility, FlowStatsAccum, actuator_annulus_loads, compute_vort_and_nu_2d, compute_vort_and_nu_3d,
    correlation_heat_injection, effective_batch_max_for, enclosed_fluid_rigid_wrench, gas_inlet_boundary_state,
    gas_inlet_flow_and_enthalpy, heat_pending_after_thermal_step, ibm_marker_force_si, ibm_marker_pressure_pa,
    impulse_scale_factor, inlet_sensible_state, inlet_step_injection, lattice_load_scales, remap_gas_species,
    resolved_heat_robin_bc, resolved_wall_ramp, rotor_load_split, scale_lattice_wrench, stabilize_follow_wall_wrench,
};
use super::helpers::{
    approach_samples, fmt, nusselt, nusselt_natural, perp, ring_dirs, shape_centre_world, startup_ramp, yaw,
};
use super::{
    ActuatorGeomCache, Dom, DomSaved, HeatMode, LATTICE_SOUND_SPEED, ObjSaved, Src, T_CMD, T_STEP, VolVelGrid,
    compute_and_apply_cloud_drag, rigid_body_local_wrench,
};
use crate::cfd::fsi::Anchor;
use crate::cfd::geom::{V3, add, cross, dot, norm, qaxis, qmul, qrot, scale, sub, unit};
use crate::cfd::helper::{self, Reply};
use crate::cfd::viz::{ExtraPlane, FieldFrame, PartFrame, QField, SurfFrame, VolFrame};
use crate::cfd::{acoustic, coupling};
use crate::chrono::Sim;
use crate::model::FnSpec;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Duration;

impl Dom {
    #[inline]
    pub(super) fn n_scalars_sp(&self) -> usize {
        self.sp.as_ref().map_or(0, |s| s.names.len()) + usize::from(self.age_idx.is_some())
    }

    pub(super) fn to_lat(&self, p: V3) -> V3 {
        let c = scale(sub(p, self.lo), 1.0 / self.dx);
        if self.dim3 { c } else { [c[0], c[1], 0.5] }
    }

    /// Moves the box with a followed body and places all objects at the poses of time `t`
    /// (`initial`: before START).
    /// Keeps the lattice (helper `SAVE`) and the domain's own call state at the start of a strongly coupled step.
    pub(super) fn save(&mut self) -> Result<(), String> {
        self.helper
            .call("SAVE", None, T_STEP)
            .map_err(|e| format!("{}: strong fluid–structure coupling: the lattice cannot be saved ({e}); set 'Coupling iterations' to 1", self.comp))?;
        self.saved = Some(DomSaved {
            steps: self.steps,
            frames: self.viz.frames.len(),
            p_mean: self.probes.iter().map(|p| p.p_mean).collect(),
            last_ff: self.last_ff,
            last_gf: self.last_gf,
            objs: self
                .objs
                .iter()
                .map(|o| ObjSaved {
                    f_app: o.f_app,
                    tq_app: o.tq_app,
                    f_sent: o.f_sent,
                    flex_loads: o.flex.as_ref().map(|fx| (fx.f_nodes.clone(), fx.t_nodes.clone())),
                    ibm_state: o.ibm.as_ref().map(|ib| (ib.enc_prev, ib.prev, ib.f_enc, ib.t_enc)),
                    heat_pending: o.heat_pending,
                    cpl_q: o.cpl_q,
                    cpl_g: o.cpl_g,
                    cpl_tf: o.cpl_tf,
                    cpl_dt: o.cpl_dt,
                    t_prev: o.t_prev,
                    t_wall: o.t_wall,
                    tw_ramp: o.tw_ramp,
                    q_heat: o.q_heat,
                    q_fluid: o.q_fluid,
                    h: o.h,
                    stiff_warned: o.stiff_warned,
                    rest: o.rest,
                    pose_sent: o.pose_sent,
                    rotor: o.rotor.as_ref().map(|r| (r.angle, r.omega)),
                })
                .collect(),
            fs_metrics: (self.fs_mass, self.fs_vol, self.fs_iface, self.fs_iface_area),
            t_fluid_range: (self.t_fluid_min, self.t_fluid_max),
            total_mass: self.total_mass,
            part_sets: self.part_sets.clone(),
            frozen_active: self.frozen_active,
            auto_frozen: self.auto_frozen,
            auto_freeze_streak: self.auto_freeze_streak,
            auto_freeze_prev: self.auto_freeze_prev.clone(),
            follow_wall_app: (self.follow_has_app, self.follow_f_app, self.follow_tq_app),
            comp_extrema: (self.ma_max, self.rho_min, self.rho_max),
        });
        Ok(())
    }

    /// Returns the lattice and the domain's call state to the last `save`.
    pub(super) fn restore(&mut self) -> Result<(), String> {
        self.helper.call("RESTORE", None, T_STEP).map_err(|e| {
            format!("{}: strong fluid–structure coupling: the lattice cannot be restored ({e})", self.comp)
        })?;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;
        self.last_rotor_omega.clear();
        if let Some(ml) = &mut self.mhd_live {
            ml.sent_once = false;
        }
        for dl in &mut self.dep_lives {
            dl.last_sig = None;
        }
        if let Some(s) = self.saved.as_ref() {
            self.steps = s.steps;
            self.viz.frames.truncate(s.frames);
            self.last_ff = s.last_ff;
            self.last_gf = s.last_gf;
            (self.fs_mass, self.fs_vol, self.fs_iface, self.fs_iface_area) = s.fs_metrics;
            (self.t_fluid_min, self.t_fluid_max) = s.t_fluid_range;
            self.total_mass = s.total_mass;
            self.part_sets.clone_from(&s.part_sets);
            self.frozen_active = s.frozen_active;
            self.auto_frozen = s.auto_frozen;
            self.auto_freeze_streak = s.auto_freeze_streak;
            self.auto_freeze_prev.clone_from(&s.auto_freeze_prev);
            (self.follow_has_app, self.follow_f_app, self.follow_tq_app) = s.follow_wall_app;
            (self.ma_max, self.rho_min, self.rho_max) = s.comp_extrema;
            for (p, m) in self.probes.iter_mut().zip(&s.p_mean) {
                p.p_mean = *m;
            }
            for (o, os) in self.objs.iter_mut().zip(&s.objs) {
                o.f_app = os.f_app;
                o.tq_app = os.tq_app;
                o.f_sent = os.f_sent;
                if let (Some(fx), Some((fnodes, tnodes))) = (o.flex.as_mut(), &os.flex_loads) {
                    fx.f_nodes.clone_from(fnodes);
                    fx.t_nodes.clone_from(tnodes);
                }
                if let (Some(ib), Some((enc_prev, prev, f_enc, t_enc))) = (o.ibm.as_mut(), os.ibm_state) {
                    ib.enc_prev = enc_prev;
                    ib.prev = prev;
                    ib.f_enc = f_enc;
                    ib.t_enc = t_enc;
                }
                o.heat_pending = os.heat_pending;
                o.cpl_q = os.cpl_q;
                o.cpl_g = os.cpl_g;
                o.cpl_tf = os.cpl_tf;
                o.cpl_dt = os.cpl_dt;
                o.t_prev = os.t_prev;
                o.t_wall = os.t_wall;
                o.tw_ramp = os.tw_ramp;
                o.q_heat = os.q_heat;
                o.q_fluid = os.q_fluid;
                o.h = os.h;
                o.stiff_warned = os.stiff_warned;
                o.rest = os.rest;
                o.pose_sent = os.pose_sent;
                if let (Some(r), Some((angle, omega))) = (o.rotor.as_mut(), os.rotor) {
                    r.angle = angle;
                    r.omega = omega;
                    if let Some(a) = r.act.as_mut() {
                        a.last_vforce = None;
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes dynamic re-voxelization stride for moving voxelized bodies:
    /// - Single-phase: `clamp(floor(0.25 * dx / (v_max * dt_lbm)), 1, 16)`
    /// - Free-surface VOF: `clamp(floor(0.15 * dx / (v_max * dt_lbm)), 1, 8)` so moving bodies
    ///   (e.g. floating buoys) avoid redundant per-LBM-step CPU halo readbacks while conserving
    ///   pumped liquid mass and momentum accurately whenever cells switch.
    pub(super) fn effective_revox(&self) -> usize {
        let base = self.revox.max(1) as usize;
        let mut any_moving = false;
        let mut v_max = 0.0_f64;
        for o in &self.objs {
            if o.ibm.is_some() || o.rotor.as_ref().is_some_and(|r| r.act.is_some()) {
                continue;
            }
            if o.rest.is_some() {
                continue;
            }
            let mut vb = sub(o.v, self.v_frame);
            let mut wb = o.w;
            if !self.dim3 {
                vb[2] = 0.0;
                wb = [0.0, 0.0, wb[2]];
            }
            let v_surf = norm(vb) + norm(wb) * o.reach;
            if v_surf > 0.0 {
                any_moving = true;
                v_max = v_max.max(v_surf);
            }
        }
        if !any_moving {
            return if self.free_surface { 1 } else { base };
        }
        let disp_per_step = v_max * self.dt;
        let (frac, cap) = if self.free_surface { (0.15, 8.0) } else { (0.25, 16.0) };
        if disp_per_step >= frac * self.dx {
            return 1;
        }
        let dyn_revox = ((frac * self.dx) / disp_per_step.max(1e-12)).floor().clamp(1.0, cap) as usize;
        if !self.free_surface && base > 1 { dyn_revox.max(base) } else { dyn_revox }
    }

    /// Whether this domain is eligible for automatic `FROZEN_FLOW 1` steady-flow acceleration.
    /// Allows strictly 1-way coupled Lagrangian particle sets (`!p.coupled`) and 1-way clouds
    /// (`!c.two_way`) so steady carrier flows can freeze momentum LBM while advancing thermal,
    /// scalar, reaction, and passive-particle fields.
    pub(super) fn auto_freeze_eligible(&self) -> bool {
        self.can_freeze
            && !self.free_surface
            && !self.buoyancy_active
            && self.frozen_flow_after == 0.0
            && (self.thermal
                || self.passive
                || self.sp.is_some()
                || self.age_idx.is_some()
                || self.react.is_some()
                || !self.part_sets.is_empty())
            && self.follow.is_none()
            && !self.part_sets.iter().any(|p| p.coupled)
            && !self.clouds.iter().any(|c| c.two_way)
            && self.mhd_live.is_none()
            && self.dep_lives.is_empty()
    }

    /// Whether any coupled object in this domain is currently moving (or flexible / spinning).
    pub(super) fn has_moving_body(&self) -> bool {
        self.objs.iter().any(|o| {
            if o.flex.is_some() {
                return true;
            }
            if let Some(r) = &o.rotor
                && r.omega.abs() > 1e-9
            {
                return true;
            }
            let mut vb = sub(o.v, self.v_frame);
            let mut wb = o.w;
            if !self.dim3 {
                vb[2] = 0.0;
                wb = [0.0, 0.0, wb[2]];
            }
            norm(vb) + norm(wb) * o.reach > 1e-7
        })
    }

    /// Curved-wall links of the helper's current link set and the share of them that fell back to the staircase
    /// (`IBB STATS`; not while a reply of the pipelined steps is outstanding).
    pub(super) fn refresh_wall_stats(&mut self) -> Result<(), String> {
        let r = self.helper.call("IBB STATS", None, T_CMD)?;
        if let Some(f) = r.first("IBB") {
            self.ibb_links = f.first().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            self.ibb_fallbacks = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        }
        Ok(())
    }

    /// Refinement levels the helper runs and their fine cells (`LEVEL STATS`, once after `START`: the helper reads the
    /// density and flag fields back for it).
    pub(super) fn refresh_level_stats(&mut self) -> Result<(), String> {
        let r = self.helper.call("LEVEL STATS", None, T_CMD)?;
        self.ref_levels = r.first("LEVELS").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
        self.ref_cells = r
            .all("LEVEL")
            .iter()
            .map(|f| f.get(7).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0))
            .sum();
        // a level that follows an object: the whole-cell shifts of its box so far
        if let Some(f) = r.first("LEVELFOLLOW") {
            self.ref_follow_shifts = f.get(3).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        }
        Ok(())
    }

    /// Name of the object with the helper id `id`.
    pub(super) fn object_name(&self, id: u8) -> Option<&str> {
        self.objs.iter().find(|o| o.id == id).map(|o| o.comp.as_str())
    }

    /// Notes in the run log that the helper switched its refinement off while running (an object came within 3 cells of
    /// a face of its level, or another feature the helper refuses), once, with the time `t` and the object. The helper
    /// says so on its console, which the host reads without a round trip; the last lines are looked at once per
    /// exchange while the levels run.
    pub(super) fn note_refinement_off(&mut self, t: f64) {
        if !self.ref_on || self.ref_levels <= 0.0 {
            return;
        }
        // a following box that stops following (it would leave the lattice, come within 3 cells of another object or
        // break another rule of the helper): the box stays where it is, once in the run log
        if let Some(oid) = self.ref_follow
            && !self.ref_follow_stopped
            && let Some(line) = self
                .helper
                .console_tail(6)
                .into_iter()
                .rev()
                .find(|l| l.contains("level stopped following object"))
        {
            self.ref_follow_stopped = true;
            let reason = line.split("level stopped following object").nth(1).and_then(|r| r.split_once(':')).map(|(_, r)| r.trim());
            let object = self.object_name(oid).unwrap_or("the object").to_string();
            self.warnings.push(format!(
                "{}: warning: the refinement box stopped following {object} at t = {} s: {}; it stays where it is, and the refinement turns off when the object comes within 3 cells of its face",
                self.comp,
                fmt(t),
                reason.unwrap_or("the helper gives no reason")
            ));
        }
        let Some(line) = self.helper.console_tail(6).into_iter().rev().find(|l| l.contains("refinement off")) else {
            return;
        };
        self.ref_levels = 0.0;
        self.ref_cells = 0.0;
        self.ref_off_noted = true;
        let reason = line.split("refinement off:").nth(1).map(str::trim).unwrap_or("");
        let object = reason
            .strip_prefix("object ")
            .and_then(|r| r.split_whitespace().next())
            .and_then(|id| id.parse::<u8>().ok())
            .and_then(|id| self.objs.iter().find(|o| o.id == id))
            .map(|o| o.comp.as_str());
        let followed = self.ref_follow.is_some();
        self.warnings.push(match object {
            Some(o) if reason.contains("came closer than 3 cells") && followed => format!(
                "{}: warning: refinement turned off at t = {} s: {o} came within 3 cells of a face of its refinement box. A box that follows an object cannot cross a periodic face, come within the face margin of the lattice (4 cells from a closed face) or within 3 cells of another object; its path leads there. Keep the object away from them, or give it a 'Refinement travel' (a fixed box that holds the path).",
                self.comp,
                fmt(t)
            ),
            Some(o) if reason.contains("came closer than 3 cells") => format!(
                "{}: warning: refinement turned off at t = {} s: {o} came within 3 cells of a face of its refinement box. Increase 'Refinement travel' of the object (the box does not follow it).",
                self.comp,
                fmt(t)
            ),
            _ => format!("{}: warning: refinement turned off at t = {} s: {reason}", self.comp, fmt(t)),
        });
    }

    /// Fallback links in percent of all curved-wall links (0 without links).
    pub(super) fn wall_fallback_percent(&self) -> f64 {
        if self.ibb_links > 0.0 { 100.0 * self.ibb_fallbacks / self.ibb_links } else { 0.0 }
    }

    pub(super) fn apply_pipelined_replies(&mut self, replies: &[Reply]) {
        for r in replies {
            // the size of a thermal shell (the coupling conductance of its wall layer)
            for tag in ["TWALL", "TWALL_FIELD"] {
                if let Some(f) = r.first(tag) {
                    let id = f.first().and_then(|x| x.parse::<u8>().ok());
                    let nc = f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                    if let Some(o) = self.objs.iter_mut().find(|o| Some(o.id) == id) {
                        o.shell_cells = nc;
                    }
                }
            }
        }
    }

    pub(super) fn queue_cmd(&mut self, line: &str, payload: Option<&[f32]>, timeout: Duration) -> Result<(), String> {
        let drained = self.helper.send_pipelined(line, payload, timeout)?;
        self.apply_pipelined_replies(&drained);
        Ok(())
    }

    pub(super) fn drain_pipelined_replies(&mut self, timeout: Duration) -> Result<(), String> {
        let drained = self.helper.drain_pipelined(timeout)?;
        self.apply_pipelined_replies(&drained);
        Ok(())
    }

    pub(super) fn place(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t: f64,
    ) -> Result<(), String> {
        let _ = self.place_inner(sim, thermal, t, None, false)?;
        self.drain_pipelined_replies(T_CMD)?;
        Ok(())
    }

    /// Places objects, updates probes / volume forces, and records power-bond port history.
    ///
    /// When `predict_dt = Some(dt_pred)` (pipelined async overlap), predicts rigid-body motion over
    /// `[t, t + dt_pred]` using clamped 2nd-order kinematic Taylor expansion
    /// `x_pred = x + v·dt + 0.5·a·dt²` (sent to LBM as starting pose `x` with secant velocity
    /// `v_avg = (x_pred − x)/dt`) and predicts cloud particle probe coordinates at `t + dt_pred`.
    /// Returns per-object `(v_sent, w_sent)` used by `omp-lbm`.
    pub(super) fn place_inner(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t: f64,
        predict_dt: Option<f64>,
        want_vol: bool,
    ) -> Result<Vec<(V3, V3)>, String> {
        let half = scale([self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx], 0.5);
        let (dx, dt) = (self.dx, self.dt);
        let clamp_taylor_vel = |v0: V3, a_raw: V3, dt_p: f64| -> V3 {
            let a_ok = a_raw.iter().all(|x| x.is_finite());
            let mut disp_acc = if a_ok { scale(a_raw, 0.5 * dt_p * dt_p) } else { [0.0; 3] };
            let max_acc_disp = (0.5 * norm(v0) * dt_p + 0.5 * dx).min(2.0 * dx);
            let d_acc_mag = norm(disp_acc);
            if d_acc_mag > max_acc_disp && d_acc_mag > 1e-30 {
                disp_acc = scale(disp_acc, max_acc_disp / d_acc_mag);
            }
            let mut v_avg = if dt_p > 1e-12 { add(v0, scale(disp_acc, 1.0 / dt_p)) } else { v0 };
            let v_cap = 0.4 * dx / dt;
            let v_mag = norm(v_avg);
            if v_mag > v_cap && v_mag > 1e-30 {
                v_avg = scale(v_avg, v_cap / v_mag);
            }
            v_avg
        };
        if let Some((b, off)) = self.follow {
            let s = sim.body_get(b);
            self.center = add([s[0], s[1], s[2]], off);
            self.v_frame = match predict_dt {
                Some(dt_p) => clamp_taylor_vel([s[7], s[8], s[9]], [s[13], s[14], s[15]], dt_p),
                None => [s[7], s[8], s[9]],
            };
            if !self.dim3 {
                self.v_frame[2] = 0.0;
            }
        }
        self.lo = sub(self.center, half);
        let mut lines = vec![];
        // wall temperatures sent (highest, lowest of the ramp, object) for the range check of the lattice temperature
        let mut t_sent: Vec<(f64, f64, String)> = vec![];
        let mut vforces: Vec<(u8, usize, Vec<f32>)> = vec![];
        let mut samples: Vec<V3> = vec![];
        let fs = self.rho * dx.powi(4) / (dt * dt);
        let (n_lat, lo_box) = (self.n, self.lo);
        // the lattice is at a whole number of LBM steps, up to half a step off `t`
        let lag_steps = (self.steps as f64 * dt - t) / dt;
        let (vf, dim3) = (self.v_frame, self.dim3);
        let ramp_t = self.ramp_t;
        let mut ibm_cmds: Vec<(String, Vec<f32>)> = vec![];
        let mut twall_field_cmds: Vec<(String, Vec<f32>)> = vec![];
        let mut pred_vel: Vec<(V3, V3)> = Vec::with_capacity(self.objs.len());
        for o in self.objs.iter_mut() {
            // Save start-of-step power-bond history before updating `o.v`/`o.w`
            o.bond_f_ext = o.f_app;
            o.bond_tq_ext = o.tq_app;
            let (pb, qb, vb, wb, vb_cur, wb_cur) = match (&mut o.flex, o.src) {
                (Some(fx), _) => {
                    // FE part: its nodes now, the best-fit rigid motion is the pose of the object (strong coupling: the
                    // nodal velocities of the sub-iteration's guess)
                    let mut st = sim.nodes_state(&fx.nodes);
                    if let Some(g) = o.guess.as_ref() {
                        let n_nd = st.len();
                        for (k, s) in st.iter_mut().enumerate() {
                            if let Some(v) = g.get(k) {
                                s[3..6].copy_from_slice(v);
                            }
                            if fx.rot
                                && let Some(w) = g.get(n_nd + k)
                            {
                                s[10..13].copy_from_slice(w);
                            }
                        }
                    }
                    fx.update(&st);
                    (fx.c, fx.q, fx.v, fx.w, fx.v, fx.w)
                }
                (None, Src::Body(b)) => {
                    let s = sim.body_get(b);
                    let v_cur = [s[7], s[8], s[9]];
                    let w_cur = [s[10], s[11], s[12]];
                    let (vb, wb) = match (o.guess.as_deref(), predict_dt) {
                        (Some([v, w, ..]), _) => (*v, *w),
                        (_, Some(dt_p)) => (clamp_taylor_vel(v_cur, [s[13], s[14], s[15]], dt_p), w_cur),
                        (_, None) => (v_cur, w_cur),
                    };
                    ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], vb, wb, v_cur, w_cur)
                }
                (None, Src::Fixed) => ([0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]),
            };
            let prev_v_sync = o.v;
            let prev_w_sync = o.w;
            o.body_pos = pb;
            o.body_q = qb;
            let c = add(pb, qrot(qb, o.off));
            let mut q = qmul(qb, o.q_off);
            let v = add(vb, cross(wb, sub(c, pb)));
            let v_actual_t0 = add(vb_cur, cross(wb_cur, sub(c, pb)));
            let mut w = wb;
            let mut w_actual_t0 = wb_cur;
            if let Some(r) = o.rotor.as_mut() {
                match r.shaft {
                    Some((sid, _)) => {
                        let s = sim.shaft_get(sid);
                        r.angle = s[0];
                        r.omega = match predict_dt {
                            Some(dt_p) if s[2].is_finite() => {
                                s[1] + (0.5 * s[2] * dt_p).clamp(-0.5 * s[1].abs().max(1.0), 0.5 * s[1].abs().max(1.0))
                            }
                            _ => s[1],
                        };
                    }
                    // prescribed speed: the angle is integrated by `step`
                    None => {
                        let t_eval = match predict_dt {
                            Some(dt_p) => t + 0.5 * dt_p,
                            None => t,
                        };
                        r.omega = r.rpm.eval(t_eval) * PI / 30.0 * startup_ramp(t_eval, ramp_t);
                    }
                }
                let axis = qrot(q, [0.0, 0.0, 1.0]);
                q = qmul(q, qaxis([0.0, 0.0, 1.0], r.sense * r.angle));
                // a Chrono shaft turns in the inertial frame (its speed already holds the mount's rotation about the
                // axis); a prescribed speed is relative to the mount
                let has_shaft = r.shaft.is_some();
                w = rotor_world_omega(w, axis, r.sense, r.omega, has_shaft);
                w_actual_t0 = rotor_world_omega(w_actual_t0, axis, r.sense, r.omega, has_shaft);
            }
            if !c.iter().chain(&q).chain(&v).chain(&w).all(|x| x.is_finite()) {
                return Err(format!(
                    "{}: its pose or velocity is not finite at t = {} s (the body or structure diverged): use the strong coupling ('Coupling iterations' 4–8 on the domain; a light body in a dense fluid: see the added-mass note of the run log), a smaller Run Setup step or a lower flow speed",
                    o.comp,
                    fmt(t)
                ));
            }
            if predict_dt.is_some() {
                o.bond_v_prev = v_actual_t0;
                o.bond_w_prev = w_actual_t0;
            } else {
                o.bond_v_prev = prev_v_sync;
                o.bond_w_prev = prev_w_sync;
            }
            o.bond_v_lbm = v;
            o.bond_w_lbm = w;
            // added-mass partitioning: what the structure got from the fluid over the last exchange is the applied load
            // plus m̃·(a_n − a_{n+1}) (explicit correction minus the added mass's inertia force), with a_{n+1} from the
            // velocity of the center of mass now
            if o.amp_m > 0.0
                && let (Src::Body(b), Some((v0, t_prev))) = (o.src, o.amp_v)
                && t - t_prev > 1e-12
            {
                let s = sim.body_get(b);
                let a_new = scale(sub([s[7], s[8], s[9]], v0), 1.0 / (t - t_prev));
                if a_new.iter().all(|x| x.is_finite()) {
                    o.bond_f_ext = add(o.bond_f_ext, scale(sub(o.amp_a, a_new), o.amp_m));
                }
            }
            pred_vel.push((v, w));
            o.c = c;
            o.q = q;
            o.v = v;
            o.w = w;
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut()
            {
                // actuator disk: ring samples of the inflow and the volume forces of the last loads
                let axis = qrot(qmul(qb, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                a.s0 = samples.len();
                for ri in &a.r {
                    for k in 0..a.n_az {
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        samples.push(add(c, add(scale(e1, ri * th.cos()), scale(e2, ri * th.sin()))));
                    }
                }
                let nb = a.r.len();
                let cl = scale(sub(c, lo_box), 1.0 / dx);
                let geom_hit = a.cached_geom.as_ref().is_some_and(|cg| {
                    norm(sub(cl, cg.cl)) < 1e-5 && dot(axis, cg.axis) > 1.0 - 1e-9 && (r.sense - cg.sense).abs() < 1e-12
                });
                if !geom_hit {
                    let (rh, rt) = (a.r[0] - 0.5 * a.dr[0], a.r[nb - 1] + 0.5 * a.dr[nb - 1]);
                    let reach = rt / dx + 2.0;
                    let rng = |k: usize| {
                        (
                            (cl[k] - reach).floor().max(0.0) as usize,
                            ((cl[k] + reach).ceil().max(0.0) as usize).min(n_lat[k].saturating_sub(1)),
                        )
                    };
                    let ((x0, x1), (y0, y1), (z0, z1)) = (rng(0), rng(1), rng(2));
                    let mut cells: Vec<([f32; 3], usize, V3)> = vec![];
                    let mut count = vec![0usize; nb];
                    for z in z0..=z1 {
                        for y in y0..=y1 {
                            for x in x0..=x1 {
                                let p = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
                                let rel = sub(p, cl);
                                let ax = dot(rel, axis);
                                // a disk two cells thick
                                if ax.abs() > 1.0 {
                                    continue;
                                }
                                let rad = sub(rel, scale(axis, ax));
                                let rr = norm(rad) * dx;
                                if rr < rh || rr >= rt {
                                    continue;
                                }
                                let bin = (((rr - rh) / (rt - rh) * nb as f64) as usize).min(nb - 1);
                                count[bin] += 1;
                                cells.push(([p[0] as f32, p[1] as f32, p[2] as f32], bin, unit(cross(spin, rad))));
                            }
                        }
                    }
                    let pay = Vec::with_capacity(6 * cells.len());
                    a.cached_geom = Some(ActuatorGeomCache { cl, axis, sense: r.sense, cells, count, pay });
                    a.last_vforce = None;
                }
                let loads_same = geom_hit
                    && a.last_vforce.as_ref().is_some_and(|(lt, lf)| {
                        lt.len() == nb
                            && lf.len() == nb
                            && lt
                                .iter()
                                .zip(&a.thrust)
                                .all(|(x, y)| (x - y).abs() <= 1e-12 + 1e-9 * x.abs().max(y.abs()))
                            && lf.iter().zip(&a.ftan).all(|(x, y)| (x - y).abs() <= 1e-12 + 1e-9 * x.abs().max(y.abs()))
                    });
                if !loads_same {
                    let cg = a.cached_geom.as_mut().expect("actuator geom cached");
                    cg.pay.clear();
                    cg.pay.reserve(6 * cg.cells.len());
                    for &(p, bin, eth) in &cg.cells {
                        let k = 1.0 / (cg.count[bin].max(1) as f64 * fs);
                        let f = scale(add(scale(axis, a.thrust[bin]), scale(eth, a.ftan[bin])), -k);
                        cg.pay.extend_from_slice(&[p[0], p[1], p[2], f[0] as f32, f[1] as f32, f[2] as f32]);
                    }
                    vforces.push((o.id, cg.cells.len(), cg.pay.clone()));
                    a.last_vforce = Some((a.thrust.clone(), a.ftan.clone()));
                }
                continue;
            }
            let mut cl = scale(sub(c, lo_box), 1.0 / dx);
            let mut vl = scale(sub(v, vf), dt / dx);
            let mut wl = scale(w, dt);
            let mut ql = q;
            if !dim3 {
                cl[2] = 0.5;
                vl[2] = 0.0;
                wl = [0.0, 0.0, wl[2]];
                ql = qaxis([0.0, 0.0, 1.0], yaw(q));
            }
            // at rest (fixed, or wired to a body that holds still up to the solver's round-off: below 10⁻⁷ cells per LBM
            // step): zero velocities and the same pose as before while it stays within 0.05 cells, so the lattice
            // voxelizes it once and sums its force over every step (a moving pose is re-voxelized every 'revox' steps)
            if o.ibm.is_none() && o.rotor.is_none() {
                let reach_l = (o.reach / dx).max(1.0);
                if norm(vl) < 1e-7 && norm(wl) * reach_l < 1e-7 {
                    vl = [0.0; 3];
                    wl = [0.0; 3];
                    match o.rest {
                        Some((c_r, q_r))
                            if norm(sub(cl, c_r)) < 0.05
                                && 2.0
                                    * (q_r[0] * ql[0] + q_r[1] * ql[1] + q_r[2] * ql[2] + q_r[3] * ql[3])
                                        .abs()
                                        .min(1.0)
                                        .acos()
                                    * reach_l
                                    < 0.05 =>
                        {
                            cl = c_r;
                            ql = q_r;
                        }
                        _ => o.rest = Some((cl, ql)),
                    }
                } else {
                    o.rest = None;
                }
            }
            if o.ibm.is_none() && lag_steps != 0.0 {
                // the pose at the lattice's time: the helper advances a moving object from its last pose by whole LBM
                // steps, so a pose of time `t` would move a body in uniform motion back and forth by a fraction of its
                // step between two placements (cells covered and released again at every exchange)
                cl = add(cl, scale(vl, lag_steps));
                let wn = norm(wl);
                if wn > 0.0 {
                    ql = qmul(qaxis(wl, wn * lag_steps), ql);
                }
            }
            if let Some(ib) = o.ibm.as_mut() {
                // detailed coupling: every marker where the structure is now, with its velocity (lattice units)
                let n = ib.m.len();
                let mut pay: Vec<f32> = Vec::with_capacity(10 * n);
                let a_s = if dim3 { 1.0 / (dx * dx) } else { 1.0 / dx };
                for k in 0..n {
                    let (x, u, nr) = match (ib.m.at[k], &o.flex) {
                        (Anchor::Rigid(p), _) => {
                            let r = qrot(q, p);
                            (add(c, r), add(v, cross(w, r)), qrot(q, ib.m.normal[k]))
                        }
                        (a, Some(fx)) => {
                            let (x, u) = fx.marker_state(&a);
                            (x, u, fx.marker_normal(&a, ib.m.normal[k], dim3))
                        }
                        _ => (c, v, [0.0; 3]),
                    };
                    let xl = scale(sub(x, lo_box), 1.0 / dx);
                    let ul = scale(sub(u, vf), dt / dx);
                    let nr = if dim3 { nr } else { [nr[0], nr[1], 0.0] };
                    pay.extend_from_slice(&[
                        xl[0] as f32,
                        xl[1] as f32,
                        if dim3 { xl[2] as f32 } else { 0.5 },
                        ul[0] as f32,
                        ul[1] as f32,
                        if dim3 { ul[2] as f32 } else { 0.0 },
                        (ib.m.area[k] * a_s) as f32,
                        nr[0] as f32,
                        nr[1] as f32,
                        nr[2] as f32,
                    ]);
                }
                if pay.iter().any(|x| !x.is_finite()) {
                    return Err(format!(
                        "{}: a marker of the immersed boundary has a non-finite position or velocity at t = {} s (the structure diverged; the payload is not sent to the lattice): use the strong coupling ('Coupling iterations' 4–8 on the domain), a smaller Run Setup step, a stiffer or heavier structure or a lower flow speed",
                        o.comp,
                        fmt(t)
                    ));
                }
                ibm_cmds.push((
                    format!(
                        "IBM {} {n} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {}",
                        o.id, cl[0], cl[1], cl[2], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2], ib.mode
                    ),
                    pay,
                ));
                ib.up = (cl, vl);
            } else {
                // a helper that moves objects on a refinement level counts every object that receives a `POSE` after
                // `START` as moving: an object that stays at its pose is not posed again
                let still = vl == [0.0; 3] && wl == [0.0; 3] && o.pose_sent == Some((cl, ql));
                if !(self.ref_on && still) {
                    lines.push(format!(
                        "POSE {} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e}",
                        o.id, cl[0], cl[1], cl[2], ql[0], ql[1], ql[2], ql[3], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2]
                    ));
                    o.pose_sent = Some((cl, ql));
                }
            }
            if o.heat == HeatMode::Resolved && o.ibm.is_none() {
                if let Some(ref cht) = o.cht_field {
                    // Spatially-resolved 3D FE ↔ LBM wall temperature field (`TWALL_FIELD`).
                    let mut node_temps = vec![self.t0; cht.node_ids.len()];
                    let got_mp = cht
                        .mp_id
                        .is_some_and(|mp_id| sim.mp_nodes_temp_subset(mp_id, &cht.node_ids, &mut node_temps));
                    if !got_mp {
                        let fallback_t = match (o.heat_ext, thermal) {
                            (Some(i), Some(th)) => th.ext_temp(i),
                            _ => o.t_wall_fn.eval(t),
                        };
                        node_temps.fill(fallback_t);
                    }
                    let (tlo, thi) = node_temps
                        .iter()
                        .copied()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
                    let mean_t = node_temps.iter().sum::<f64>() / (node_temps.len().max(1) as f64);
                    o.t_prev = mean_t;
                    o.t_wall = mean_t;
                    o.tw_ramp = (mean_t, mean_t);
                    if tlo.is_finite() && thi.is_finite() {
                        t_sent.push((thi, tlo, o.comp.clone()));
                    }
                    twall_field_cmds.push(cht.build_twall_field_cmd(&node_temps, self.t0, self.t_span));
                } else {
                    // the lattice wall ramps over the coming call from the present temperature to the one predicted for its end
                    // (linear in time over the call): the function of an unwired body, else the last change of the node
                    // damped by 1/(1 + g·Δt/C), so that a node that relaxes within a step against the fluid is not
                    // over-extrapolated
                    let (tw0, tw1) = match (o.heat_ext, thermal) {
                        (Some(i), Some(th)) => {
                            let tw = th.ext_temp(i);
                            resolved_wall_ramp(
                                tw,
                                o.t_prev,
                                o.cpl_g,
                                o.cap,
                                self.step_dt,
                                o.cpl_dt,
                                predict_dt.is_some(),
                            )
                        }
                        (Some(_), None) => {
                            let tw = if o.t_wall.is_finite() && o.t_wall > 0.0 { o.t_wall } else { self.t0 };
                            (tw, tw)
                        }
                        (None, _) => (o.t_wall_fn.eval(t), o.t_wall_fn.eval(t + self.step_dt)),
                    };
                    o.t_prev = tw0;
                    o.t_wall = tw0;
                    o.tw_ramp = (tw0, tw1);
                    t_sent.push((tw0.max(tw1), tw0.min(tw1), o.comp.clone()));
                    lines.push(format!(
                        "TWALL {} {:e} {:e}",
                        o.id,
                        1.0 + (tw0 - self.t0) / self.t_span,
                        1.0 + (tw1 - self.t0) / self.t_span
                    ));
                }
            }
            // approach-flow samples (the correlation, and the coupling conductance of resolved walls)
            if o.heat != HeatMode::None {
                // approach-flow samples: a ring around the object (local flow direction), then two points upstream
                // along the flow direction of the last step, one characteristic length and two cells off the object
                // (around the centre of the shape and the radius about it, not the object's origin, which can be far from it);
                // far upstream: a cross of points over the object's frontal extent (the mean speed of the flow it meets, also
                // the flow that passes it at the sides)
                let first = samples.len();
                let ctr = shape_centre_world(c, q, o.shape_c, self.dim3);
                samples.extend(approach_samples(self.dim3, ctr, o.reach_c, o.l_char, o.flow_dir, dx));
                o.samples = (first, samples.len() - first);
            }
        }
        for p in self.probes.iter_mut() {
            p.idx = samples.len();
            samples.push(add(self.center, p.rel));
        }
        // wall-pressure probes of FE solids, the FW-H panels and the droplet parcels
        for o in self.objs.iter_mut() {
            if let (Some(v), Some(fx)) = (o.vof.as_mut(), o.flex.as_ref()) {
                v.first = samples.len();
                samples.extend(v.points(fx));
            }
        }
        for f in self.fwh.iter_mut() {
            f.first = samples.len();
            samples.extend(f.positions());
        }
        for sp in self.sprays.iter_mut() {
            sp.first = samples.len();
            samples.extend(sp.positions());
        }
        // the fluid in front of every inlet opening (back-pressure and temperature for the gas network)
        for i in self.inlets.iter_mut() {
            i.sample = samples.len();
            samples.push(add(self.lo, scale(i.probe, dx)));
        }
        // CFD-DEM coupled Chrono particle clouds: sample fluid velocity (and 3-axis finite-difference
        // gradient probes when coarse VOLUME is absent and n <= 512) at in-domain particles, and
        // deposit equal-and-opposite drag reaction onto the lattice via VFORCE when two-way is enabled
        if !self.clouds.is_empty() {
            let box_hi = add(lo_box, [n_lat[0] as f64 * dx, n_lat[1] as f64 * dx, n_lat[2] as f64 * dx]);
            let margin = 0.25 * dx;
            let u_init = scale(self.dir, self.u_inf.eval(t) * startup_ramp(t, ramp_t));
            let first_step = self.steps == 0;
            let have_vol_grid = self.last_vol_vel.is_some() || want_vol;
            for cl in self.clouds.iter_mut() {
                let pos = sim.particles_get_f64(cl.cloud_id, cl.n);
                let vel_p = if predict_dt.is_some() { sim.particles_get_vel(cl.cloud_id, cl.n) } else { Vec::new() };
                cl.s0 = samples.len();
                cl.s_idx.clear();
                cl.grad_signs.clear();
                let use_offset_probes = !have_vol_grid && cl.n <= 512;
                cl.grad_probes = use_offset_probes;
                cl.grad_h = dx;
                let mut cell_f: std::collections::BTreeMap<(usize, usize, usize), V3> =
                    std::collections::BTreeMap::new();
                let mut in_now = vec![false; cl.n];
                for (i, &p) in pos.iter().enumerate() {
                    if !p.iter().all(|x| x.is_finite()) {
                        continue;
                    }
                    let inside = p[0] >= lo_box[0] + margin
                        && p[0] <= box_hi[0] - margin
                        && p[1] >= lo_box[1] + margin
                        && p[1] <= box_hi[1] - margin
                        && p[2] >= lo_box[2] + margin
                        && p[2] <= box_hi[2] - margin;
                    if inside {
                        in_now[i] = true;
                        // In pipelined async mode, probe at predicted end-of-step particle location
                        // (clamped within the box) so probes evaluated at t1 align with Chrono at t1.
                        let p_probe = if let Some(dt_p) = predict_dt
                            && i < vel_p.len()
                            && vel_p[i].iter().all(|x| x.is_finite())
                        {
                            let mut pp = add(p, scale(vel_p[i], dt_p));
                            for a in 0..3 {
                                pp[a] = pp[a].clamp(lo_box[a] + margin, box_hi[a] - margin);
                            }
                            pp
                        } else {
                            p
                        };
                        cl.x_sample[i] = p_probe;
                        samples.push(p_probe);
                        if use_offset_probes {
                            let mut sgns = [0.0; 3];
                            for j in 0..3 {
                                let mut pj = p_probe;
                                if p_probe[j] + dx <= box_hi[j] - margin {
                                    pj[j] += dx;
                                    sgns[j] = 1.0;
                                } else if p_probe[j] - dx >= lo_box[j] + margin {
                                    pj[j] -= dx;
                                    sgns[j] = -1.0;
                                }
                                samples.push(pj);
                            }
                            cl.grad_signs.push(sgns);
                        }
                        cl.s_idx.push(i);
                        if cl.two_way && i < cl.last_drag.len() {
                            let f_reac = scale(cl.last_drag[i], -1.0 / fs);
                            if f_reac.iter().all(|x| x.is_finite()) && norm(f_reac) > 0.0 {
                                let pl = scale(sub(p, lo_box), 1.0 / dx);
                                let ix =
                                    (pl[0].floor() as isize).clamp(0, n_lat[0].saturating_sub(1) as isize) as usize;
                                let iy =
                                    (pl[1].floor() as isize).clamp(0, n_lat[1].saturating_sub(1) as isize) as usize;
                                let iz =
                                    (pl[2].floor() as isize).clamp(0, n_lat[2].saturating_sub(1) as isize) as usize;
                                let e = cell_f.entry((ix, iy, iz)).or_insert([0.0; 3]);
                                e[0] += f_reac[0];
                                e[1] += f_reac[1];
                                e[2] += f_reac[2];
                            }
                        }
                    }
                }
                if first_step {
                    cl.u_fluid.fill(None);
                    cl.u_grad.fill([[0.0; 3]; 3]);
                    cl.has_grad = false;
                    for &pi in &cl.s_idx {
                        cl.u_fluid[pi] = Some(u_init);
                        cl.rho_fluid[pi] = self.rho;
                    }
                } else {
                    for (i, &inside) in in_now.iter().enumerate() {
                        if !inside {
                            cl.u_fluid[i] = None;
                            cl.u_grad[i] = [[0.0; 3]; 3];
                        }
                    }
                }
                if cl.two_way {
                    // Clamp per-cell lattice force magnitude to <= 0.05 for LBM stability
                    const MAX_CELL_FORCE_LAT: f64 = 0.05;
                    let mut pay: Vec<f32> = Vec::with_capacity(6 * cell_f.len());
                    for ((ix, iy, iz), mut f) in cell_f {
                        let fm = norm(f);
                        if fm > MAX_CELL_FORCE_LAT {
                            f = scale(f, MAX_CELL_FORCE_LAT / fm);
                        }
                        pay.extend_from_slice(&[
                            ix as f32 + 0.5,
                            iy as f32 + 0.5,
                            iz as f32 + 0.5,
                            f[0] as f32,
                            f[1] as f32,
                            f[2] as f32,
                        ]);
                    }
                    vforces.push((cl.vforce_id, pay.len() / 6, pay));
                }
            }
        }
        for l in lines {
            self.queue_cmd(&l, None, T_CMD)?;
        }
        for (hi, lo, what) in t_sent {
            self.t_guard(hi, &format!("the wall temperature of {what}"))?;
            self.t_guard(lo, &format!("the wall temperature of {what}"))?;
        }
        for (l, pay) in ibm_cmds {
            self.queue_cmd(&l, Some(&pay), T_CMD)?;
        }
        for (l, pay) in twall_field_cmds {
            self.queue_cmd(&l, Some(&pay), T_CMD)?;
        }
        for (id, n, pay) in vforces {
            self.queue_cmd(&format!("VFORCE {id} {n}"), Some(&pay), T_CMD)?;
        }
        if !samples.is_empty() {
            let flat: Vec<f32> = samples
                .iter()
                .flat_map(|p| {
                    let l = self.to_lat(*p);
                    [l[0] as f32, l[1] as f32, l[2] as f32]
                })
                .collect();
            self.queue_cmd(&format!("PROBES {}", samples.len()), Some(&flat), T_CMD)?;
        }
        self.samples = samples;
        Ok(pred_vel)
    }

    /// Lattice units of mass [kg] and of heat (temperature × cell volume) [J] (a 2D lattice stands for the span of the box).
    pub(super) fn units(&self) -> (f64, f64) {
        let depth = if self.dim3 { 1.0 } else { self.span / self.dx };
        let m = self.rho * self.dx.powi(3) * depth;
        (m, m * self.cp * self.t_span)
    }

    /// Sanity / divergence guard for temperatures [K] exchanged with or read from the thermal lattice (`omp-lbm`
    /// stores thermal DDFs in FP32, so there is no FP16 dynamic-range overflow; this catches non-finite values,
    /// unphysical negative Kelvin temperatures, or runaway numerical blow-up).
    pub(super) fn t_guard(&mut self, t: f64, what: &str) -> Result<(), String> {
        if self.compressible {
            if !t.is_finite() {
                return Err(format!(
                    "{what} became non-finite: the compressible solver of {} diverged",
                    self.comp
                ));
            }
            if t <= 0.0 {
                return Err(format!(
                    "{what} became non-positive ({} K): the compressible ideal-gas solver of {} diverged",
                    fmt(t),
                    self.comp
                ));
            }
            let max_t = 100.0 * self.t0.max(300.0) * self.theta_stag.max(1.0);
            if t > max_t {
                return Err(format!(
                    "{what} reached {} K (limit {} K): the compressible solver of {} diverged",
                    fmt(t),
                    fmt(max_t),
                    self.comp
                ));
            }
            return Ok(());
        }
        if !self.thermal {
            return Ok(());
        }
        if !t.is_finite() {
            return Err(format!("{what} became non-finite: the thermal lattice of {} diverged", self.comp));
        }
        if self.t0 > 0.0 && t < 0.0 {
            return Err(format!(
                "{what} fell below absolute zero ({} K): the thermal lattice of {} became numerically unstable; check the reference speed and lattice resolution",
                fmt(t),
                self.comp
            ));
        }
        let max_dev = 1e4 * self.t_span.max(50.0);
        if (t - self.t0).abs() > max_dev {
            return Err(format!(
                "{what} reached {} K ({} K from T0): the thermal lattice of {} diverged; check the reference speed, heat sources and lattice resolution",
                fmt(t),
                fmt((t - self.t0).abs()),
                self.comp
            ));
        }
        Ok(())
    }

    /// Whether the fluid carries a temperature (thermal lattice, passive temperature, or compressible ideal gas).
    pub(super) fn has_t(&self) -> bool {
        self.thermal || self.passive || self.compressible
    }

    /// The sources of the coming `nsteps` LBM steps (sent before STEP): the gas of every inlet (what the gas network
    /// delivered into its reservoir over this study step, or its own flow), and the correlation heat that left the thermal
    /// node of every body in the last thermal step into the fluid cells next to it. Amounts of a step without LBM steps
    /// wait for the next one, so the lattice gets exactly what the networks give.
    /// Pushes local opening back-pressure (`p_amb + p_gauge`) to every wired `cfd_inlet.liquid` boundary node.
    pub(super) fn push_liquid_inlet_back_pressures(&self, hyd: &mut crate::hyd::link::HydRt) {
        for inl in self.inlets.iter().filter(|i| i.liquid) {
            if let Some(s) = self.sampled.get(inl.sample) {
                let p_abs = (inl.p_amb + s[0]).max(1.0);
                hyd.set_liquid_inlet_back_pressure(inl.comp_id, p_abs);
            }
        }
    }

    pub(super) fn sources(
        &mut self,
        thermal: Option<&crate::thermal_net::Runtime>,
        mut gas: Option<&mut crate::gas::link::GasRt>,
        mut hyd: Option<&mut crate::hyd::link::HydRt>,
        t0: f64,
        dt: f64,
        dt_study: f64,
        nsteps: u64,
    ) -> Result<(), String> {
        let (m_unit, e_unit) = self.units();
        let (dx, t0d, cp) = (self.dx, self.t0, self.cp);
        let carry_t = self.thermal || self.passive;
        let ramp_t = self.ramp_t;
        let mut cmds: Vec<(String, Vec<f32>)> = vec![];
        // equivalent temperatures of the inlet gas [K] (range check of the lattice temperature)
        let mut t_in: Vec<(f64, String)> = vec![];
        for inl in self.inlets.iter_mut() {
            if inl.liquid {
                let Some(h) = hyd.as_deref() else {
                    return Err(format!("{}: liquid hydraulic network runtime missing for liquid-coupled inlet", inl.comp));
                };
                let (mdot_raw, _q_vol, t_flow, _rho_hyd, cp_hyd) = h
                    .liquid_inlet_flow(inl.comp_id)
                    .ok_or_else(|| format!("{}: its boundary node is not in the liquid network", inl.comp))?;
                if mdot_raw < -1e-12 && !self.backflow_warned {
                    self.backflow_warned = true;
                    self.warnings.push(format!(
                        "{}: Warning: at t = {} s the hydraulic network drew {} kg/s back out through {} (backflow clipped to zero on the lattice)",
                        self.comp,
                        fmt(t0),
                        fmt(-mdot_raw),
                        inl.comp
                    ));
                }
                let mdot = mdot_raw.max(0.0);
                let cp_use = if cp_hyd > 0.0 { cp_hyd } else { cp };
                let q_sens = if carry_t { mdot * cp_use * (t_flow - t0d) } else { 0.0 };
                let t_eq = if carry_t && cp > 0.0 { t0d + q_sens / (mdot.max(1e-30) * cp) } else { t_flow };
                let u_jet = mdot / (self.rho * inl.area.max(1e-12));
                inl.mdot = mdot;
                inl.q_sens = q_sens;
                inl.t_gas = t_flow;
                inl.t_eq = if mdot > 0.0 { t_eq } else { t0d };
                inl.u_jet = u_jet;
                let npts = inl.points.len() / 3;
                let inj = inlet_step_injection(
                    inl.pending,
                    mdot,
                    q_sens,
                    dt,
                    self.dt,
                    nsteps,
                    m_unit,
                    cp,
                    t0d,
                    self.t_span,
                    carry_t,
                    inl.per_layer,
                    npts,
                    inl.momentum,
                );
                inl.pending = inj.pending_after;
                if nsteps == 0 {
                    continue;
                }
                if let Some(t_k) = inj.t_inj_k {
                    t_in.push((t_k, inl.comp.clone()));
                }
                let mut line = format!("SOURCE {} {npts} {:e} 0 {:e}", inl.src, inj.m_lat, inj.t_lat);
                if let Some(sp) = self.sp.as_ref() {
                    let y = if inl.y_own.is_empty() { sp.y_amb.clone() } else { inl.y_own.clone() };
                    for v in &sp.pick(&y) {
                        line += &format!(" {v:e}");
                    }
                    inl.y_now = y;
                }
                cmds.push((line, inl.points.clone()));
                let f = inj.f_jet_per_cell;
                let mut pay: Vec<f32> = Vec::with_capacity(6 * npts);
                for p in inl.points.chunks_exact(3) {
                    pay.extend_from_slice(&[
                        p[0],
                        p[1],
                        p[2],
                        (f * inl.normal[0]) as f32,
                        (f * inl.normal[1]) as f32,
                        (f * inl.normal[2]) as f32,
                    ]);
                }
                cmds.push((format!("VFORCE {} {npts}", 1000 + inl.src), pay));
                continue;
            }
            // what enters over this step: mass flow, total enthalpy per kg (absolute, with formation), composition
            let (mdot, h0, y): (f64, f64, Vec<f64>) = match (inl.gas, gas.as_deref_mut(), self.sp.as_ref()) {
                (true, Some(g), Some(sp)) => {
                    let vi = match inl.vi {
                        Some(v) => v,
                        None => {
                            let v = g
                                .net
                                .vols
                                .iter()
                                .position(|v| v.comp == inl.comp && v.fixed.is_some())
                                .ok_or_else(|| format!("{}: its reservoir is not in the gas network", inl.comp))?;
                            inl.vi = Some(v);
                            v
                        }
                    };
                    let v = &g.net.vols[vi];
                    let p_cfd = v.p;
                    let mdot_mean = v.mdot_mean;
                    let hdot_mean = v.hdot_mean;
                    // Reverse flow out of a CFD Gas Inlet is closed in the gas network (one-way check
                    // boundary) because the LBM `SOURCE` operator only adds mass (m >= 0); clipping
                    // remains as defense-in-depth so mass and enthalpy never appear from nothing.
                    let (md, h, bf) =
                        gas_inlet_flow_and_enthalpy(mdot_mean, hdot_mean, || sp.mech.mix(&inl.y_own).h(t0d), dt);
                    inl.backflow += bf;
                    if mdot_mean < -1e-12 && !self.backflow_warned {
                        self.backflow_warned = true;
                        self.warnings.push(format!(
                            "{}: Warning: at t = {} s the gas network drew {} kg/s out of the box through {} (backflow): reverse flow is set to zero on the lattice",
                            self.comp,
                            fmt(t0),
                            fmt(-mdot_mean),
                            inl.comp
                        ));
                    } else if md <= 1e-15 && !self.backflow_warned {
                        let me = crate::gas::net::NodeRef::Vol(vi);
                        let mut p_low: Option<f64> = None;
                        for fl in &g.net.flows {
                            let peer = if fl.b == Some(me) {
                                Some(fl.a)
                            } else if fl.a == me {
                                fl.b
                            } else {
                                None
                            };
                            if let Some(nr) = peer {
                                let p_peer = match nr {
                                    crate::gas::net::NodeRef::Vol(vj) => g.net.vols[vj].p,
                                    crate::gas::net::NodeRef::End(pi, e) => {
                                        let pp = &g.net.pipes[pi];
                                        pp.prim[if e == 0 { 0 } else { pp.n - 1 }].p
                                    }
                                };
                                if p_peer < p_cfd - 1.0 {
                                    p_low = Some(p_low.map_or(p_peer, |x| x.min(p_peer)));
                                }
                            }
                        }
                        if let Some(p_net) = p_low {
                            self.backflow_warned = true;
                            self.warnings.push(format!(
                                "{}: Warning: at t = {} s gas-network pressure ({} Pa) fell below the CFD opening pressure ({} Pa) at {}: reverse flow is blocked (opening closed to backflow so mass and enthalpy stay conserved)",
                                self.comp,
                                fmt(t0),
                                fmt(p_net),
                                fmt(p_cfd),
                                inl.comp
                            ));
                        }
                    }
                    let y = if md > 0.0 {
                        let y_gas = g.net.inflow_y(vi);
                        if Arc::ptr_eq(&g.net.mech, &sp.mech) {
                            y_gas
                        } else {
                            if inl.gas_sp_map.as_ref().map_or(true, |m| m.len() != g.net.mech.n()) {
                                inl.gas_sp_map =
                                    Some(g.net.mech.species.iter().map(|s| sp.mech.index(&s.name)).collect());
                            }
                            let map = inl.gas_sp_map.as_ref().unwrap();
                            remap_gas_species(&y_gas, map, sp.mech.n())
                        }
                    } else {
                        inl.y_own.clone()
                    };
                    (md, h, y)
                }
                (true, None, _) => {
                    return Err(format!("{}: gas network runtime missing for gas-coupled inlet", inl.comp));
                }
                (false, _, Some(sp)) => {
                    let tm = t0 + 0.5 * dt;
                    let t_in = inl.t_fn.eval(tm);
                    // own flow: the startup ramp of the domain, like the far field (an injected mass that starts at once
                    // sends a pressure wave of its own)
                    let s_ramp = if inl.ramp { startup_ramp(tm, ramp_t) } else { 1.0 };
                    (inl.flow.eval(tm).max(0.0) * s_ramp, sp.mech.mix(&inl.y_own).h(t_in), inl.y_own.clone())
                }
                _ => (0.0, 0.0, vec![]),
            };
            let Some(sp) = self.sp.as_ref() else { continue };
            // sensible enthalpy above the fluid temperature T0 at the gas's composition; the rest (formation) stays with the species
            let mix = sp.mech.mix(&y);
            let (q, q_sens, t_eq, u_jet) =
                inlet_sensible_state(mdot, h0, mix.h(t0d), t0d, cp, self.rho, inl.area, carry_t);
            inl.mdot = mdot;
            inl.q_sens = q_sens;
            inl.t_gas = if mdot > 0.0 { mix.t_from_h(h0, inl.t_gas.max(200.0)) } else { t0d };
            inl.t_eq = t_eq;
            inl.u_jet = u_jet;
            inl.y_now = y.clone();
            let npts = inl.points.len() / 3;
            let inj = inlet_step_injection(
                inl.pending,
                mdot,
                q,
                dt,
                self.dt,
                nsteps,
                m_unit,
                cp,
                t0d,
                self.t_span,
                carry_t,
                inl.per_layer,
                npts,
                inl.momentum,
            );
            inl.pending = inj.pending_after;
            if nsteps == 0 {
                continue;
            }
            if let Some(t_k) = inj.t_inj_k {
                t_in.push((t_k, inl.comp.clone()));
            }
            let ys = sp.pick(&y);
            let mut line = format!("SOURCE {} {npts} {:e} 0 {:e}", inl.src, inj.m_lat, inj.t_lat);
            for v in &ys {
                line += &format!(" {v:e}");
            }
            if self.age_idx.is_some() {
                line += " 0";
            }
            cmds.push((line, inl.points.clone()));
            let f = inj.f_jet_per_cell;
            let mut pay: Vec<f32> = Vec::with_capacity(6 * npts);
            for p in inl.points.chunks_exact(3) {
                pay.extend_from_slice(&[
                    p[0],
                    p[1],
                    p[2],
                    (f * inl.normal[0]) as f32,
                    (f * inl.normal[1]) as f32,
                    (f * inl.normal[2]) as f32,
                ]);
            }
            cmds.push((format!("VFORCE {} {npts}", 1000 + inl.src), pay));
        }
        // a fuel-rich inlet gas that burns in the lattice: the constant-density lattice does not expand it
        if let (Some(rc), Some(sp)) = (self.react.as_mut(), self.sp.as_ref())
            && !rc.warned
        {
            for inl in self.inlets.iter().filter(|i| i.mdot > 0.0) {
                let dta = rc.tab.dt_ad(&sp.pick(&inl.y_now));
                if dta > 0.3 * inl.t_eq.max(t0d) {
                    rc.warned = true;
                    self.warnings.push(format!(
                        "{}: Warning: the gas of {} can release heat for a temperature rise of {} K in the lattice (from {} K): the constant-density lattice does not expand the burning gas (velocities too low by up to the density ratio {}); the reactions are meant for low heat release (dilute fuel, afterburning) or volumetric reaction zones",
                        self.comp,
                        inl.comp,
                        fmt(dta),
                        fmt(inl.t_eq.max(t0d)),
                        fmt(1.0 + dta / inl.t_eq.max(t0d))
                    ));
                }
            }
        }
        // back-pressure and temperature of the fluid at the openings for the next gas/hydraulic step
        if let Some(g) = gas.as_deref_mut() {
            for inl in self.inlets.iter().filter(|i| i.gas) {
                let (Some(vi), Some(s)) = (inl.vi, self.sampled.get(inl.sample)) else { continue };
                let (p_abs, tf) = gas_inlet_boundary_state(inl.p_amb, s[0], s[4], t0d, carry_t);
                g.net.vols[vi].fixed = Some((FnSpec::Const { v: p_abs }, FnSpec::Const { v: tf }));
            }
        }
        if let Some(h) = hyd.as_deref_mut() {
            self.push_liquid_inlet_back_pressures(h);
        }
        for (t, what) in t_in {
            self.t_guard(t, &format!("the gas of {what}"))?;
        }
        // correlation heat into the fluid cells next to the bodies (needs a temperature field): the node's heat over this step predicted with the conductance and fluid temperature
        // of the last step and the node temperature now, plus what the node gave beyond the earlier predictions
        // (`heat_pending`, booked at the start of the step); unwired bodies: their wall temperature at mid-step
        if carry_t {
            let n_scalars_sp = self.n_scalars_sp();
            for o in self.objs.iter_mut().filter(|o| o.heat == HeatMode::Corr) {
                o.q_fluid = 0.0;
                if nsteps == 0 {
                    // nothing given: what the node gives waits in `heat_pending`
                    continue;
                }
                let (has_ext, t_wall) = match (o.heat_ext, thermal) {
                    (Some(i), Some(th)) => (true, th.ext_temp(i)),
                    (Some(_), None) => (true, if o.t_wall.is_finite() && o.t_wall > 0.0 { o.t_wall } else { self.t0 }),
                    (None, _) => (false, o.t_wall_fn.eval(t0 + 0.5 * dt)),
                };
                let (e, pending_after) =
                    correlation_heat_injection(has_ext, o.cpl_g, o.cpl_tf, t_wall, dt_study, dt, o.heat_pending);
                o.heat_pending = pending_after;
                o.q_fluid = e / dt.max(1e-300);
                let h_lat = e / (nsteps as f64 * e_unit);
                if o.ibm.is_some() {
                    // no voxelized wall: the cells at the markers, one cell out along their normals
                    let ib = o.ibm.as_ref().unwrap();
                    let mut pts: Vec<f32> = Vec::with_capacity(3 * ib.m.len());
                    for k in 0..ib.m.len() {
                        let (x, nr) = match (ib.m.at[k], &o.flex) {
                            (Anchor::Rigid(p), _) => (add(o.c, qrot(o.q, p)), qrot(o.q, ib.m.normal[k])),
                            (a, Some(fx)) => (fx.marker_state(&a).0, fx.marker_normal(&a, ib.m.normal[k], self.dim3)),
                            _ => (o.c, [0.0; 3]),
                        };
                        let l = scale(add(sub(x, self.lo), scale(nr, 1.5 * dx)), 1.0 / dx);
                        pts.extend([l[0] as f32, l[1] as f32, if self.dim3 { l[2] as f32 } else { 0.5 }]);
                    }
                    let npts = pts.len() / 3;
                    let mut line = format!("SOURCE {} {npts} 0 {:e} 1", 30000 + o.id as u32, h_lat);
                    for _ in 0..n_scalars_sp {
                        line += " 0";
                    }
                    cmds.push((line, pts));
                } else {
                    cmds.push((format!("QWALL {} {:e}", o.id, h_lat), vec![]));
                }
            }
        }
        // Two-way spray droplets: inject evaporated mass, latent/convective cooling heat (`SOURCE`),
        // and drag/vapor momentum reaction (`VFORCE`) into occupied fluid cells when `nsteps > 0`.
        if nsteps > 0 && !self.sprays.is_empty() {
            let n_step_f = nsteps as f64;
            let t_step = n_step_f * self.dt;
            let fs_force = m_unit * dx / (self.dt * self.dt);
            let dim3 = self.dim3;
            let y_suffix = if let Some(sp_set) = self.sp.as_ref() {
                let mut yv = if let Some(k) = sp_set
                    .names
                    .iter()
                    .position(|s| s.eq_ignore_ascii_case("H2O") || s.eq_ignore_ascii_case("H2O(g)"))
                {
                    let mut v = vec![0.0_f64; sp_set.names.len()];
                    v[k] = 1.0;
                    v
                } else {
                    sp_set.pick(&sp_set.y_amb)
                };
                if yv.iter().sum::<f64>() > 1.0 {
                    yv.fill(0.0);
                }
                let mut s = String::new();
                for v in &yv {
                    s.push_str(&format!(" {v:e}"));
                }
                if self.age_idx.is_some() {
                    s.push_str(" 0");
                }
                s
            } else if self.age_idx.is_some() {
                " 0".to_string()
            } else {
                String::new()
            };
            let y_zero = " 0".repeat(self.n_scalars_sp());
            for sp in self.sprays.iter_mut() {
                if !sp.two_way {
                    continue;
                }
                let buckets = sp.drain_pending_sources();
                // VFORCE momentum reaction into gas
                let mut vf_pay: Vec<f32> = Vec::with_capacity(6 * buckets.len());
                const MAX_CELL_FORCE_LAT: f64 = 0.05;
                for &((ix, iy, iz), ref b) in &buckets {
                    let mut f_lat = scale(b.impulse_to_gas, 1.0 / (t_step * fs_force));
                    if !dim3 {
                        f_lat[2] = 0.0;
                    }
                    let fm = norm(f_lat);
                    if fm > 0.0 {
                        if fm > MAX_CELL_FORCE_LAT {
                            f_lat = scale(f_lat, MAX_CELL_FORCE_LAT / fm);
                        }
                        vf_pay.extend_from_slice(&[
                            ix as f32 + 0.5,
                            iy as f32 + 0.5,
                            if dim3 { iz as f32 + 0.5 } else { 0.5 },
                            f_lat[0] as f32,
                            f_lat[1] as f32,
                            f_lat[2] as f32,
                        ]);
                    }
                }
                let vf_n = vf_pay.len() / 6;
                cmds.push((format!("VFORCE {} {vf_n}", sp.vforce_id), vf_pay));

                // Evaporated mass & heat SOURCE slots (per occupied cell; zero-clear stale slots)
                const MAX_SPRAY_SLOTS: usize = 512;
                let active: Vec<((usize, usize, usize), crate::cfd::post::SpraySourceBucket)> = buckets
                    .into_iter()
                    .filter(|(_, b)| b.evap_mass > 0.0 || (carry_t && b.heat_to_gas != 0.0))
                    .collect();
                let mut merged: Vec<(V3, f64, f64, f64)> = Vec::new();
                if active.len() <= MAX_SPRAY_SLOTS {
                    for ((ix, iy, iz), b) in active {
                        let pt = [ix as f32 + 0.5, iy as f32 + 0.5, if dim3 { iz as f32 + 0.5 } else { 0.5 }];
                        let _ = pt;
                        merged.push((
                            [ix as f64 + 0.5, iy as f64 + 0.5, if dim3 { iz as f64 + 0.5 } else { 0.5 }],
                            b.evap_mass,
                            b.evap_t_mass,
                            b.heat_to_gas,
                        ));
                    }
                } else {
                    // Fold excess cells deterministically while conserving total mass & heat
                    let mut acc: std::collections::BTreeMap<(usize, usize, usize), crate::cfd::post::SpraySourceBucket> =
                        std::collections::BTreeMap::new();
                    for (idx, (_, b)) in active.into_iter().enumerate() {
                        let bin = (idx % 8, (idx / 8) % 8, (idx / 64) % 8);
                        let e = acc.entry(bin).or_default();
                        e.evap_mass += b.evap_mass;
                        e.evap_t_mass += b.evap_t_mass;
                        e.heat_to_gas += b.heat_to_gas;
                    }
                    let sx = (self.n[0] as f64) / 8.0;
                    let sy = (self.n[1] as f64) / 8.0;
                    let sz = if dim3 { (self.n[2] as f64) / 8.0 } else { 1.0 };
                    for ((bx, by, bz), b) in acc {
                        merged.push((
                            [(bx as f64 + 0.5) * sx, (by as f64 + 0.5) * sy, if dim3 { (bz as f64 + 0.5) * sz } else { 0.5 }],
                            b.evap_mass,
                            b.evap_t_mass,
                            b.heat_to_gas,
                        ));
                    }
                }
                let new_slots = merged.len();
                for (slot, (pt, m_kg, t_m, q_j)) in merged.into_iter().enumerate() {
                    let id = sp.src_base + slot as i64;
                    let m_lat = (m_kg / (n_step_f * m_unit)).max(0.0);
                    let t_vap = if m_kg > 0.0 { t_m / m_kg } else { t0d };
                    let t_lat = if m_kg > 0.0 && carry_t { 1.0 + (t_vap - t0d) / self.t_span } else { 1.0 };
                    let h_lat = if carry_t { q_j / (n_step_f * e_unit) } else { 0.0 };
                    let line = format!("SOURCE {id} 1 {m_lat:e} {h_lat:e} {t_lat:e}{y_suffix}");
                    cmds.push((line, vec![pt[0] as f32, pt[1] as f32, pt[2] as f32]));
                }
                for slot in new_slots..sp.prev_src_slots {
                    let id = sp.src_base + slot as i64;
                    cmds.push((format!("SOURCE {id} 0 0 0 1{y_zero}"), vec![]));
                }
                sp.prev_src_slots = new_slots;
            }
        }
        for (l, pay) in cmds {
            let pay_opt = if pay.is_empty() && !l.starts_with("SOURCE") && !l.starts_with("VFORCE") {
                None
            } else {
                Some(pay.as_slice())
            };
            self.queue_cmd(&l, pay_opt, T_CMD)?;
        }
        Ok(())
    }

    /// Optional environment override for automatic sub-rate CFD exchange batch size
    /// (`OMP_CFD_BATCH_MAX`, `1` disables sub-rate batching; `None` uses the mode default:
    /// `6` in Regular/Opt/MC/V&V, `12` in RT fast mode when `fsi_iter <= 1`).
    pub(super) fn env_batch_max() -> Option<u64> {
        static VAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        *VAL.get_or_init(|| {
            std::env::var("OMP_CFD_BATCH_MAX").ok().and_then(|s| s.trim().parse::<u64>().ok()).map(|v| v.max(1))
        })
    }

    #[inline]
    pub(super) fn effective_batch_max(&self) -> u64 {
        effective_batch_max_for(Self::env_batch_max(), self.rt_fast_mode, self.fsi_iter)
    }

    /// Evaluates whether the current study step `(t0, dt)` should be deferred into a batched
    /// multi-step CFD IPC exchange to avoid per-step IPC/GPU sync overhead when study `dt` is
    /// much smaller than the aerodynamic timescale (e.g., 100 us PMSM/FOC steps with actuator-disk
    /// rotors). Returns `false` whenever accuracy-critical coupling, rapid rotor RPM transients,
    /// moving-body displacement `> 0.15 dx`, or visualization frames require immediate exchange.
    pub(super) fn should_defer_batch(&self, sim: &mut Sim, t0: f64, dt: f64, nsteps: u64, field: bool) -> bool {
        let batch_max = self.effective_batch_max();
        if batch_max <= 1
            || field
            || self.steps == 0
            || nsteps == 0
            || nsteps >= batch_max
            || (self.t_end > 0.0 && t0 + dt >= self.t_end - 1e-12 * self.t_end.abs().max(1.0))
            || self.fsi_iter > 1
            || self.free_surface
            || self.wall_force
            || self.mhd_live.is_some()
            || !self.dep_lives.is_empty()
            || !self.inlets.is_empty()
            || !self.fwh.is_empty()
            || !self.sprays.is_empty()
            || !self.clouds.is_empty()
            || !self.part_sets.is_empty()
            || !(self.dt > 0.0 && dt > 0.0)
        {
            return false;
        }
        // Keep flexible FE parts, resolved thermal shells, added-mass-sensitive bodies, and
        // geometry-resolved (non-actuator) spinning rotors at full exchange rate.
        if self.objs.iter().any(|o| {
            o.flex.is_some()
                || o.heat == HeatMode::Resolved
                || o.r0 >= 0.3
                || o.rotor.as_ref().is_some_and(|r| r.act.is_none())
        }) {
            return false;
        }

        let dt_next = self.batch_dt_acc + dt;
        // Aerodynamic half-cell convective transit time cap (hard cap 1 ms).
        let u_char = self.umax.max(self.viz.u_ref).max(1.0);
        let mut max_dt = (0.5 * self.dx / u_char).min(0.001);
        if self.ramp_t > 0.0 && t0 < self.ramp_t {
            max_dt = max_dt.min(0.05 * self.ramp_t);
        }

        let v_frame_cur = if let Some((b, _)) = self.follow {
            let s = sim.body_get(b);
            let mut vf = [s[7], s[8], s[9]];
            if !self.dim3 {
                vf[2] = 0.0;
            }
            vf
        } else {
            self.v_frame
        };

        let mut act_idx = 0usize;
        for o in &self.objs {
            if let Some(r) = &o.rotor {
                // Flush immediately if rotor angular speed changed by > 2% since last exchange.
                let om_now = match r.shaft {
                    Some((sid, _)) => sim.shaft_get(sid)[1],
                    None => r.rpm.eval(t0 + dt) * PI / 30.0 * startup_ramp(t0 + dt, self.ramp_t),
                };
                if let Some(&om_prev) = self.last_rotor_omega.get(act_idx) {
                    let denom = om_now.abs().max(om_prev.abs()).max(50.0);
                    if (om_now - om_prev).abs() > 0.02 * denom {
                        return false;
                    }
                } else {
                    return false;
                }
                act_idx += 1;
                // Keep >= 8 samples per blade-passing period when acoustic harmonics are active.
                if r.harmonics > 0 && om_now.abs() > 1.0 && r.blades > 0 {
                    let bpf1 = (r.blades as f64) * om_now.abs() / (2.0 * PI);
                    max_dt = max_dt.min(1.0 / (8.0 * bpf1));
                }
                continue;
            }
            if let Src::Body(b) = o.src {
                let s = sim.body_get(b);
                let mut vb = sub([s[7], s[8], s[9]], v_frame_cur);
                let mut wb = [s[10], s[11], s[12]];
                if !self.dim3 {
                    vb[2] = 0.0;
                    wb = [0.0, 0.0, wb[2]];
                }
                let v_surf = norm(vb) + norm(wb) * o.reach;
                if v_surf > 1e-9 {
                    max_dt = max_dt.min(0.15 * self.dx / v_surf);
                }
            }
        }

        let target_steps = (max_dt / self.dt).floor().clamp(1.0, batch_max as f64) as u64;
        nsteps < target_steps && dt_next <= max_dt
    }

    pub(super) fn record_rotor_omegas(&mut self) {
        self.last_rotor_omega.clear();
        for o in &self.objs {
            if let Some(r) = &o.rotor
                && r.act.is_some()
            {
                self.last_rotor_omega.push(r.omega);
            }
        }
    }

    /// Prepares all pre-`STEP` commands (pipelined without per-command roundtrips) and dispatches
    /// a non-blocking `STEP` command. Returns `Ok(None)` when `nsteps == 0 && !field` (or when
    /// sub-rate batching defers the exchange), or `Ok(Some((nsteps, u_world, t0_exch, dt_exch, dt_study)))`
    /// when a `STEP` reply is in flight for [`Dom::finish_sync_step`].
    pub(super) fn begin_sync_step(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        hyd: Option<&mut crate::hyd::link::HydRt>,
        mag: Option<&crate::mag::link::MagRuntime>,
        electro: &[Arc<crate::fe::electro::Post>],
        t0: f64,
        dt: f64,
        field: bool,
        external_permit: bool,
    ) -> Result<Option<(u64, V3, f64, f64, f64)>, String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        // rotor angles of prescribed-speed rotors: integrate over the previous step
        let ramp_t = self.ramp_t;
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && r.shaft.is_none()
            {
                let om1 = r.rpm.eval(t0) * PI / 30.0 * startup_ramp(t0, ramp_t);
                r.angle += 0.5 * (r.omega + om1) * dt;
            }
        }
        // heat coupling, what the thermal node gave in the last step (Robin condition of the node against the lattice wall): Resolved
        // walls keep the running total of the lattice heat the node has not paid yet, correlation bodies what the node gave
        // and the fluid has not got yet
        if let Some(th) = thermal.as_deref() {
            let carry_t = self.thermal || self.passive;
            for o in self.objs.iter_mut() {
                let Some(i) = o.heat_ext else { continue };
                o.heat_pending =
                    heat_pending_after_thermal_step(o.heat, carry_t, o.heat_pending, o.cpl_q, th.ext_heat(i), o.cpl_dt);
            }
        }
        let target = ((t0 + dt) / self.dt).round().max(0.0) as u64;
        let nsteps = target.saturating_sub(self.steps);
        if self.should_defer_batch(sim, t0, dt, nsteps, field) {
            self.batch_dt_acc += dt;
            self.batch_steps_skipped += 1;
            let rho = self.rho;
            for o in self.objs.iter_mut() {
                if let Some(r) = o.rotor.as_mut() {
                    if let Some((sid, _)) = r.shaft {
                        let s = sim.shaft_get(sid);
                        r.angle = s[0];
                        r.omega = s[1];
                    }
                } else if norm(o.g) > 0.0 {
                    o.apply_loads(sim, rho).map_err(ctx)?;
                }
                if o.heat != HeatMode::None {
                    o.cpl_dt = dt;
                }
            }
            return Ok(None);
        }
        let dt_exch = self.batch_dt_acc + dt;
        let t0_exch = t0 - self.batch_dt_acc;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;

        self.step_dt = dt_exch;
        let _ = self.place_inner(sim, thermal.as_deref(), t0, None, self.vol.is_some() && field).map_err(ctx)?;
        self.record_rotor_omegas();
        // a box that follows an accelerating body is not an inertial frame: the fluid gets baseline gravity plus −ρ·a
        if self.gforce
            && let Some((b, _)) = self.follow
        {
            let s = sim.body_get(b);
            let mut gf = add(self.f_vol_base, scale([s[13], s[14], s[15]], -self.dt * self.dt / self.dx));
            if !self.dim3 {
                gf[2] = 0.0;
            }
            if gf.iter().all(|x| x.is_finite()) && norm(sub(gf, self.last_gf)) > 1e-9 {
                self.queue_cmd(&format!("GFORCE {:e} {:e} {:e}", gf[0], gf[1], gf[2]), None, T_CMD).map_err(ctx)?;
                self.last_gf = gf;
            }
        }
        // far field seen in the box frame
        let u_world = scale(self.dir, self.u_inf.eval(t0 + dt));
        let mut ff = scale(sub(u_world, self.v_frame), self.dt / self.dx);
        if !self.dim3 {
            ff[2] = 0.0;
        }
        let mut ff_changed = false;
        if self.has_ff && norm(sub(ff, self.last_ff)) > 1e-7 {
            let cmd = if self.compressible {
                format!("FARFIELD {:e} {:e} {:e} 1 1", ff[0], ff[1], ff[2])
            } else {
                format!("FARFIELD {:e} {:e} {:e}", ff[0], ff[1], ff[2])
            };
            self.queue_cmd(&cmd, None, T_CMD).map_err(ctx)?;
            if self.moving_floor {
                let floor_face = if self.dim3 { "z0" } else { "y0" };
                self.queue_cmd(&format!("WALL_VEL {floor_face} {:e} {:e} {:e}", ff[0], ff[1], ff[2]), None, T_CMD)
                    .map_err(ctx)?;
            }
            self.last_ff = ff;
            ff_changed = true;
        }
        if self.frozen_flow_after > 0.0 && !self.frozen_active && t0 + 1e-12 >= self.frozen_flow_after {
            self.queue_cmd("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
            self.frozen_active = true;
            self.warnings.push(format!(
                "{}: froze momentum LBM at t = {} s (FROZEN_FLOW 1); advancing thermal, scalar, and reaction fields on steady velocity field",
                self.comp,
                fmt(t0),
            ));
        }
        self.sources(thermal.as_deref(), gas, hyd, t0_exch, dt_exch, dt, nsteps).map_err(ctx)?;
        let mhd_cmd = if let (Some(ml), Some(mag_rt)) = (&mut self.mhd_live, mag) {
            let mut b_sum = [0.0; 3];
            let mut cnt = 0usize;
            for &pt in &ml.sample_pts {
                if let Some(b) = mag_rt.sample_b_at(ml.mag_comp_id, pt) {
                    b_sum = add(b_sum, b);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let b_avg = scale(b_sum, 1.0 / cnt as f64);
                if !ml.sent_once || norm(sub(b_avg, ml.last_b)) > 1e-7 {
                    let bz = b_avg[2];
                    ml.last_b = b_avg;
                    ml.sent_once = true;
                    Some(format!(
                        "MHD {:e} {:e} {:e} {:e} Ex={:e} Ey={:e} Ez={:e} wc={:e}",
                        b_avg[0], b_avg[1], bz, ml.sigma_lat, ml.e_lat[0], ml.e_lat[1], ml.e_lat[2], ml.wall_c
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(cmd) = mhd_cmd {
            self.queue_cmd(&cmd, None, T_CMD).map_err(ctx)?;
        }
        let mut dep_cmds: Vec<(String, Vec<f32>)> = Vec::new();
        for dl in &mut self.dep_lives {
            if let Some(post) = electro.iter().find(|p| p.comp_id == dl.electro_comp_id)
                && let Some((sig, grid_soa)) = post.sample_dep_grad_e2_grid_if_changed(
                    sim,
                    dl.lo,
                    dl.size,
                    dl.dims,
                    dl.dim3,
                    dl.last_sig,
                )
            {
                dep_cmds.push((
                    format!(
                        "DEP_FIELD {} {:e} grid {} {} {}",
                        dl.part_id, dl.alpha_lat, dl.dims[0], dl.dims[1], dl.dims[2]
                    ),
                    grid_soa,
                ));
                dl.last_sig = Some(sig);
            }
        }
        for (cmd, grid_soa) in dep_cmds {
            self.queue_cmd(&cmd, Some(&grid_soa), T_CMD).map_err(ctx)?;
        }
        // Auto-unfreeze: if an inlet/boundary changed or a body started moving while
        // auto-frozen, immediately issue `FROZEN_FLOW 0` to resume full momentum LBM.
        let inlet_changed = self.auto_freeze_prev.as_ref().is_some_and(|(_, _, _, prev_mdot)| {
            self.inlets.iter().enumerate().any(|(i, inl)| {
                inl.momentum
                    && prev_mdot
                        .get(i)
                        .is_some_and(|&pm| (inl.mdot - pm).abs() > 1e-4 * inl.mdot.abs().max(pm.abs()).max(1e-12))
            })
        });
        let moving_now = self.has_moving_body();
        if self.auto_frozen && (ff_changed || inlet_changed || moving_now) {
            self.queue_cmd("FROZEN_FLOW 0", None, T_CMD).map_err(ctx)?;
            self.frozen_active = false;
            self.auto_frozen = false;
            self.auto_freeze_streak = 0;
            self.auto_freeze_prev = None;
            self.warnings.push(format!(
                "{}: resumed momentum LBM at t = {} s (FROZEN_FLOW 0) after boundary/inlet or moving-body change",
                self.comp,
                fmt(t0),
            ));
        } else if ff_changed || inlet_changed || moving_now {
            self.auto_freeze_streak = 0;
        }
        if nsteps == 0 && !field {
            self.drain_pipelined_replies(T_CMD).map_err(ctx)?;
            // buoyancy acts from the start, also before the first lattice step
            let rho = self.rho;
            for o in self.objs.iter_mut().filter(|o| o.rotor.is_none() && norm(o.g) > 0.0) {
                o.apply_loads(sim, rho).map_err(ctx)?;
            }
            let (nu, g_dom, dx) = (self.nu, self.g_dom, self.dx);
            for cl in self.clouds.iter_mut() {
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx, dt);
            }
            // no lattice heat in this step: a resolved wall's node pays only its debt, a correlation body keeps its
            // coupling (what it gives waits for the next call)
            for o in self.objs.iter_mut().filter(|o| o.heat != HeatMode::None) {
                if o.heat == HeatMode::Resolved {
                    if let (Some(i), Some(th)) = (o.heat_ext, thermal.as_deref_mut()) {
                        th.ext_set(i, 0.0, o.t_wall, o.heat_pending / dt);
                    }
                    o.cpl_q = 0.0;
                }
                o.cpl_dt = dt;
            }
            return Ok(None);
        }
        let revox_eff = self.effective_revox();
        let part_stats_only =
            !field && self.has_pstats && !self.part_sets.is_empty() && self.v_frame == [0.0; 3];
        let step_cmd = if part_stats_only {
            format!("STEP {nsteps} {revox_eff} 0 part=stats")
        } else {
            format!("STEP {nsteps} {revox_eff} {}", field as i32)
        };
        if external_permit {
            self.helper.send_async_with_external_permit(&step_cmd).map_err(ctx)?;
        } else {
            self.helper.send_async(&step_cmd).map_err(ctx)?;
        }
        Ok(Some((nsteps, u_world, t0_exch, dt_exch, dt)))
    }

    /// Monitors steady-flow convergence on eligible thermal/species/reaction/1-way-particle domains
    /// and issues `FROZEN_FLOW 1` once velocity and forces remain stationary within `1e-4` for 5
    /// exchanges where `umax` was freshly evaluated (or objects/probes were updated).
    pub(super) fn update_auto_freeze(&mut self, t0: f64, dt: f64, nsteps: u64, umax_fresh: bool) -> Result<(), String> {
        if nsteps > 0 && !self.frozen_active && self.auto_freeze_eligible() && !self.has_moving_body() {
            if !umax_fresh && self.objs.is_empty() && self.probes.is_empty() {
                return Ok(());
            }
            let name = self.comp.clone();
            let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
            let driven =
                (self.has_ff && norm(self.u_rel) > 1e-9) || self.inlets.iter().any(|i| i.momentum && i.mdot > 1e-12);
            let cur_obj_f: Vec<V3> = self.objs.iter().map(|o| o.f).collect();
            let cur_probe_u: Vec<V3> = self.probes.iter().map(|p| [p.vals[0], p.vals[1], p.vals[2]]).collect();
            let cur_inlet_m: Vec<f64> = self.inlets.iter().map(|i| i.mdot).collect();
            let min_steps = if self.compressible {
                let n_long = self.n[0].max(self.n[1]).max(self.n[2]) as f64;
                let u_lat = (self.viz.u_ref * self.dt / self.dx).max(1e-3);
                ((2.0 * n_long / u_lat).ceil() as u64).max(10)
            } else {
                10
            };
            let flow_ready = !driven || (self.steps >= min_steps && self.umax >= 1e-6 * self.viz.u_ref.max(1e-3));
            let past_ramp = t0 + 1e-12 >= self.ramp_t;
            if flow_ready
                && past_ramp
                && let Some((prev_umax, prev_f, prev_u, _)) = self.auto_freeze_prev.as_ref()
                && prev_f.len() == cur_obj_f.len()
                && prev_u.len() == cur_probe_u.len()
            {
                let u_ref_scale = self.viz.u_ref.max(1e-3);
                let mut rel_diff = (self.umax - *prev_umax).abs() / self.umax.max(*prev_umax).max(1e-6 * u_ref_scale);
                for (o, pf) in self.objs.iter().zip(prev_f) {
                    let f_floor = 1e-9 * self.rho * u_ref_scale * u_ref_scale * o.a_ref.max(self.dx * self.dx);
                    let f_den = norm(o.f).max(norm(*pf)).max(f_floor).max(1e-15);
                    rel_diff = rel_diff.max(norm(sub(o.f, *pf)) / f_den);
                }
                for (p, pu) in self.probes.iter().zip(prev_u) {
                    let u_now = [p.vals[0], p.vals[1], p.vals[2]];
                    let p_den = norm(u_now).max(norm(*pu)).max(1e-6 * u_ref_scale);
                    rel_diff = rel_diff.max(norm(sub(u_now, *pu)) / p_den);
                }
                if rel_diff.is_finite() && rel_diff < 1e-4 {
                    self.auto_freeze_streak += 1;
                } else {
                    self.auto_freeze_streak = 0;
                }
                if self.auto_freeze_streak >= 5 {
                    self.helper.call("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
                    self.frozen_active = true;
                    self.auto_frozen = true;
                    if !self.auto_freeze_logged {
                        self.auto_freeze_logged = true;
                        self.warnings.push(format!(
                            "{}: auto-froze momentum LBM at t = {} s (FROZEN_FLOW 1, steady flow residual < 1e-4 for 5 exchanges); advancing thermal/scalar/reaction/particle fields on steady velocity field",
                            self.comp,
                            fmt(t0 + dt),
                        ));
                    }
                }
            } else {
                self.auto_freeze_streak = 0;
            }
            self.auto_freeze_prev = Some((self.umax, cur_obj_f, cur_probe_u, cur_inlet_m));
        }
        Ok(())
    }

    /// Collects pipelined pre-`STEP` replies and the in-flight `STEP` reply, updates loads/fields,
    /// and updates the steady-flow auto-freeze monitor.
    pub(super) fn finish_sync_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0_exch: f64,
        dt_exch: f64,
        dt_study: f64,
        nsteps: u64,
        field: bool,
        u_world: V3,
        g: V3,
    ) -> Result<(), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let (pre, r) = self.helper.recv_async_draining(T_STEP).map_err(ctx)?;
        self.apply_pipelined_replies(&pre);
        let umax_fresh = !self.frozen_active && (field || self.step_calls < 4 || (self.step_calls % 8 == 0));
        self.process_step_reply(sim, thermal, r, t0_exch, dt_exch, dt_study, nsteps, field, u_world, g, false, None)?;
        self.update_auto_freeze(t0_exch, dt_exch, nsteps, umax_fresh)?;
        // moving solids change the link set: refresh the wall statistics with the result frames
        if field && self.ibb_on && self.has_moving_body() {
            self.refresh_wall_stats().map_err(ctx)?;
        }
        Ok(())
    }

    /// One study step from `t0` over `dt`: poses at t0, the lattice over the step, loads and heat flows.
    pub(super) fn step(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        mut hyd: Option<&mut crate::hyd::link::HydRt>,
        mag: Option<&crate::mag::link::MagRuntime>,
        electro: &[Arc<crate::fe::electro::Post>],
        t0: f64,
        dt: f64,
        field: bool,
        g: V3,
    ) -> Result<(), String> {
        if let Some((nsteps, u_world, t0_exch, dt_exch, dt_study)) = self.begin_sync_step(
            sim,
            thermal.as_deref_mut(),
            gas,
            hyd.as_deref_mut(),
            mag,
            electro,
            t0,
            dt,
            field,
            false,
        )? {
            self.finish_sync_step(sim, thermal, t0_exch, dt_exch, dt_study, nsteps, field, u_world, g)?;
            if let Some(h) = hyd {
                self.push_liquid_inlet_back_pressures(h);
            }
        }
        Ok(())
    }

    /// Snapshot of domain flags determining staggered async CPU-Chrono / GPU-LBM eligibility.
    pub(super) fn async_eligibility(&self) -> DomainAsyncEligibility {
        let max_applied_r0 = self.objs.iter().filter(|o| o.apply).map(|o| o.r0).fold(0.0_f64, f64::max);
        DomainAsyncEligibility {
            free_surface: self.free_surface,
            thermal: self.thermal,
            passive: self.passive,
            has_species: self.sp.is_some() || self.age_idx.is_some(),
            has_reactions: self.react.is_some(),
            has_inlets: !self.inlets.is_empty(),
            has_gas_inlets: self.inlets.iter().any(|i| i.gas),
            has_live_coupling: self.inlets.iter().any(|i| i.liquid)
                || self.mhd_live.is_some()
                || !self.dep_lives.is_empty()
                || self.wall_force
                || self.sprays.iter().any(|s| s.two_way),
            has_two_way_particles: self.clouds.iter().any(|c| c.two_way),
            has_flex: self.objs.iter().any(|o| o.flex.is_some()),
            has_ext_thermal: self.objs.iter().any(|o| o.heat_ext.is_some()),
            max_applied_r0,
        }
    }

    /// Prepares predicted poses, boundary updates, thermal/heat sources, frozen-flow transitions,
    /// and probes for an asynchronous `STEP` command (CPU-Chrono / GPU-LBM pipelining), returning
    /// `(nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch)`.
    ///
    /// When `thermal` is supplied (RT fast mode with explicit 1-step thermal wall-temperature hold),
    /// reconciles `heat_pending` flux debt from the prior step and holds `ext_temp(i)` constant
    /// over the overlapped macro step so total energy across the fluid-thermal port is conserved.
    pub(super) fn prepare_async_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
        field: bool,
    ) -> Result<(u64, usize, V3, Vec<(V3, V3)>, f64, f64), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let ramp_t = self.ramp_t;
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && r.shaft.is_none()
            {
                let om1 = r.rpm.eval(t0) * PI / 30.0 * startup_ramp(t0, ramp_t);
                r.angle += 0.5 * (r.omega + om1) * dt;
            }
        }
        if let Some(th) = thermal {
            let carry_t = self.thermal || self.passive;
            for o in self.objs.iter_mut() {
                let Some(i) = o.heat_ext else { continue };
                o.heat_pending =
                    heat_pending_after_thermal_step(o.heat, carry_t, o.heat_pending, o.cpl_q, th.ext_heat(i), o.cpl_dt);
            }
        }
        let dt_exch = self.batch_dt_acc + dt;
        let t0_exch = t0 - self.batch_dt_acc;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;

        self.step_dt = dt_exch;
        let pred_vel = self.place_inner(sim, thermal, t0, Some(dt_exch), self.vol.is_some() && field).map_err(ctx)?;
        self.record_rotor_omegas();
        if self.gforce
            && let Some((b, _)) = self.follow
        {
            let s = sim.body_get(b);
            let mut gf = add(self.f_vol_base, scale([s[13], s[14], s[15]], -self.dt * self.dt / self.dx));
            if !self.dim3 {
                gf[2] = 0.0;
            }
            if gf.iter().all(|x| x.is_finite()) && norm(sub(gf, self.last_gf)) > 1e-9 {
                self.queue_cmd(&format!("GFORCE {:e} {:e} {:e}", gf[0], gf[1], gf[2]), None, T_CMD).map_err(ctx)?;
                self.last_gf = gf;
            }
        }
        let u_world = scale(self.dir, self.u_inf.eval(t0 + dt));
        let mut ff = scale(sub(u_world, self.v_frame), self.dt / self.dx);
        if !self.dim3 {
            ff[2] = 0.0;
        }
        let mut ff_changed = false;
        if self.has_ff && norm(sub(ff, self.last_ff)) > 1e-7 {
            let cmd = if self.compressible {
                format!("FARFIELD {:e} {:e} {:e} 1 1", ff[0], ff[1], ff[2])
            } else {
                format!("FARFIELD {:e} {:e} {:e}", ff[0], ff[1], ff[2])
            };
            self.queue_cmd(&cmd, None, T_CMD).map_err(ctx)?;
            if self.moving_floor {
                let floor_face = if self.dim3 { "z0" } else { "y0" };
                self.queue_cmd(&format!("WALL_VEL {floor_face} {:e} {:e} {:e}", ff[0], ff[1], ff[2]), None, T_CMD)
                    .map_err(ctx)?;
            }
            self.last_ff = ff;
            ff_changed = true;
        }
        let target = ((t0 + dt) / self.dt).round().max(0.0) as u64;
        let nsteps = target.saturating_sub(self.steps);
        if self.frozen_flow_after > 0.0 && !self.frozen_active && t0 + 1e-12 >= self.frozen_flow_after {
            self.queue_cmd("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
            self.frozen_active = true;
            self.warnings.push(format!(
                "{}: froze momentum LBM at t = {} s (FROZEN_FLOW 1); advancing thermal, scalar, and reaction fields on steady velocity field",
                self.comp,
                fmt(t0),
            ));
        }
        // Deposit prescribed-inlet and correlation heat (`QWALL` / `SOURCE`) for unwired bodies
        // (and 1-step ZOH external-thermal correlation bodies when `thermal` is supplied in RT mode).
        self.sources(thermal, None, None, t0_exch, dt_exch, dt, nsteps).map_err(ctx)?;
        let inlet_changed = self.auto_freeze_prev.as_ref().is_some_and(|(_, _, _, prev_mdot)| {
            self.inlets.iter().enumerate().any(|(i, inl)| {
                inl.momentum
                    && prev_mdot
                        .get(i)
                        .is_some_and(|&pm| (inl.mdot - pm).abs() > 1e-4 * inl.mdot.abs().max(pm.abs()).max(1e-12))
            })
        });
        let moving_now = self.has_moving_body();
        if self.auto_frozen && (ff_changed || inlet_changed || moving_now) {
            self.queue_cmd("FROZEN_FLOW 0", None, T_CMD).map_err(ctx)?;
            self.frozen_active = false;
            self.auto_frozen = false;
            self.auto_freeze_streak = 0;
            self.auto_freeze_prev = None;
            self.warnings.push(format!(
                "{}: resumed momentum LBM at t = {} s (FROZEN_FLOW 0) after boundary/inlet or moving-body change",
                self.comp,
                fmt(t0),
            ));
        } else if ff_changed || inlet_changed || moving_now {
            self.auto_freeze_streak = 0;
        }
        let revox_eff = self.effective_revox();
        Ok((nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch))
    }

    /// Processes a completed `STEP` reply block for both synchronous `step` and asynchronous
    /// `finish_async_step`: validates finiteness, updates forces/torques, Robin drag impedance,
    /// Chrono loads, probes, particle clouds (with spatial-gradient Taylor tensors), and fields.
    pub(super) fn process_step_reply(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        r: Reply,
        t0: f64,
        dt: f64,
        dt_study: f64,
        nsteps: u64,
        field: bool,
        u_world: V3,
        g: V3,
        is_async: bool,
        pred_vel: Option<&[(V3, V3)]>,
    ) -> Result<(), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let had_prev_steps = self.steps > 0;
        self.steps += nsteps;
        self.step_calls += 1;
        self.note_refinement_off(t0 + dt);
        if let Some(f) = r.first("STEP") {
            let ul = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            if !ul.is_finite() {
                return Err(ctx(format!(
                    "the lattice diverged at t = {} s (non-finite flow velocity): use more cells, a smaller lattice velocity or a larger 'Reference speed' (the flow was faster than expected), or a smaller Run Setup step for moving bodies",
                    fmt(t0 + dt)
                )));
            }
            if self.compressible {
                if ul > 0.90 {
                    return Err(ctx(format!(
                        "the compressible lattice diverged at t = {} s (flow speed {} m/s = {} lattice units > 0.90): refine the lattice or reduce the time step",
                        fmt(t0 + dt),
                        fmt(ul * self.dx / self.dt),
                        fmt(ul)
                    )));
                }
            } else {
                // beyond the lattice speed of sound the distribution functions are garbage and its loads would blow up the
                // coupled structures a few steps later (non-finite poses): stop at the cause
                if ul > LATTICE_SOUND_SPEED {
                    return Err(ctx(format!(
                        "the lattice diverged at t = {} s (flow speed {} m/s = {} lattice units, above the lattice speed of sound 0.577): the flow is much faster than the 'Reference speed' of {} m/s (a time-varying free stream, a body that left the box or folded onto a solid), or the relaxation time is too close to 1/2: use more cells, a larger 'Reference speed', a smaller lattice velocity or a smaller Run Setup step",
                        fmt(t0 + dt),
                        fmt(ul * self.dx / self.dt),
                        fmt(ul),
                        fmt(self.viz.u_ref)
                    )));
                }
                if ul > 0.3 && !self.fast_warned {
                    self.fast_warned = true;
                    self.warnings.push(format!(
                        "{}: Warning: the flow reached {} m/s at t = {} s, lattice velocity {} (> 0.3, Mach {} on the lattice): compressibility errors grow and the lattice may diverge; raise 'Reference speed' to at least {} m/s",
                        self.comp,
                        fmt(ul * self.dx / self.dt),
                        fmt(t0 + dt),
                        fmt(ul),
                        fmt(ul * 3f64.sqrt()),
                        fmt(ul * self.dx / self.dt)
                    ));
                }
            }
            self.umax = ul * self.dx / self.dt;
            self.mlups = f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            if self.mlups > 0.0 && nsteps > 0 {
                let cells = (self.n[0] as f64) * (self.n[1] as f64) * (self.n[2] as f64);
                self.gpu_busy_secs += (cells * (nsteps as f64)) / (self.mlups * 1e6);
            }
        }
        // nothing non-finite may reach Chrono or the thermal network
        let bad = |tag: &str| {
            r.all(tag)
                .iter()
                .any(|f| f.iter().skip(1).any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)))
        };
        let bad_trange =
            r.all("TRANGE").iter().any(|f| f.iter().any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        let bad_fs =
            r.all("FS").iter().any(|f| f.iter().any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        if bad("F") || bad("FWALL") || bad("IBMT") || bad("IBMP") || bad("P") || bad_trange || bad_fs {
            return Err(ctx(format!(
                "the lattice diverged at t = {} s (non-finite loads or probe values): use more cells, a smaller lattice velocity, a smaller Run Setup step or the strong coupling ('Coupling iterations' > 1 on the domain) for light bodies",
                fmt(t0 + dt)
            )));
        }
        // scales
        let (dx, dtl, rho) = (self.dx, self.dt, self.rho);
        let depth = if self.dim3 { 1.0 } else { self.span / dx };
        let (fs, ts) = lattice_load_scales(rho, dx, dtl, self.span, self.dim3);
        // heat: the energy the fixed-temperature cells give the fluid per LBM step (temperature × cell volume; the helper's
        // mean over every LBM step of the call), as a power over the lattice time of the call. The thermal node gets the
        // energy of the call over the study step instead (× nsteps·Δt_LBM/Δt, the heat block below): the lattice time of a
        // call differs from the study step by the rounding of the step count, and the energy is what must match.
        // Note: `HeatMode::Resolved` is blocked in compressible `comp=1` mode (in `build.rs`); enabling it in the
        // future requires using the compressible energy power scale `rho0 * dx^5 / dtl^3 * depth` rather than `cp * t_span`.
        debug_assert!(!(self.compressible && self.objs.iter().any(|o| o.heat == HeatMode::Resolved)));
        let qs = self.units().1 / dtl;
        // heat content of the fluid relative to T0 (thermal lattice, field frames)
        if let Some(v) = r.first("HEAT").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())) {
            self.heat_fluid = Some(v * self.units().1);
        }
        if self.free_surface
            && let Some(f) = r.first("FS")
        {
            let vol_lat = f.first().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let mass_lat = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let area_lat = f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let m_unit = self.units().0;
            self.fs_vol = vol_lat * (m_unit / self.rho);
            self.fs_mass = mass_lat * m_unit;
            self.fs_iface = area_lat;
            self.fs_iface_area = area_lat * if self.dim3 { dx * dx } else { dx * self.span };
            self.total_mass = self.fs_mass;
        }
        let us = dx / dtl;
        let ps = rho * us * us / 3.0;
        let ps_comp = rho * self.theta0 * us * us;
        let p_scale = if self.compressible { ps_comp } else { ps };
        // samples
        let mut sampled = vec![[rho, 0.0, 0.0, 0.0, self.t0]; self.samples.len()];
        let n_sp = self.n_scalars_sp();
        let mut sampled_y = vec![vec![0.0; n_sp]; self.samples.len()];
        for f in r.all("P") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
            if v.len() >= 6 && (v[0] as usize) < sampled.len() {
                let u = add(scale([v[2], v[3], v[4]], us), self.v_frame);
                let (p_gauge, t_k) = if self.compressible {
                    (ps_comp * (v[1] * v[5] - 1.0), v[5] * self.t0)
                } else {
                    (ps * (v[1] - 1.0), self.t0 + (v[5] - 1.0) * self.t_span)
                };
                sampled[v[0] as usize] = [p_gauge, u[0], u[1], u[2], t_k];
                // species mass fractions follow (with transported species)
                if v.len() >= 6 + n_sp {
                    sampled_y[v[0] as usize] = v[6..6 + n_sp].to_vec();
                }
            }
        }
        self.sampled = sampled;
        self.sampled_y = sampled_y;
        // what the transported scalars gave through the far-field faces over the call: species [kg/s], heat [W]
        if let Some(f) = r.first("SCAL") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            let (m_unit, e_unit) = self.units();
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            self.sc_sub = v.first().copied().unwrap_or(0.0);
            self.sc_out = v
                .iter()
                .skip(1)
                .enumerate()
                .map(|(k, x)| x * if k < n_sp { m_unit } else { e_unit } / span_t)
                .collect();
        }
        if let Some(f) = r.first("SCALIN") {
            let (m_unit, e_unit) = self.units();
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            self.sc_in = f
                .iter()
                .map(|x| x.parse::<f64>().unwrap_or(0.0))
                .enumerate()
                .map(|(k, x)| x * if k < n_sp { m_unit } else { e_unit } / span_t)
                .collect();
        }
        // what the reactions burned over the call: fuel [kg/s] and the heat of reaction [W]; the fuel fed through the
        // far-field faces and the inlets
        if let (Some(rc), Some(f)) = (self.react.as_mut(), r.first("CHEM")) {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            let m_unit = self.rho * dx.powi(3) * depth;
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            rc.sub = v.first().copied().unwrap_or(0.0);
            rc.q = 0.0;
            for (q, st) in rc.tab.steps.iter().enumerate() {
                let b = v.get(1 + q).copied().unwrap_or(0.0) * m_unit / span_t;
                rc.burned[q] = b;
                rc.q += st.q * b;
                let inlets: f64 = self
                    .inlets
                    .iter()
                    .map(|i| i.mdot * self.sp.as_ref().and_then(|s| i.y_now.get(s.idx[st.i_f]).copied()).unwrap_or(0.0))
                    .sum();
                rc.fed[q] = self.sc_in.get(st.i_f).copied().unwrap_or(0.0) + inlets;
            }
        }
        // forces
        if self.wall_force
            && let Some(wf) = r.first("FWALL")
        {
            let v: Vec<f64> = wf.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 6 {
                let (fw, tw) = scale_lattice_wrench([v[0], v[1], v[2], v[3], v[4], v[5]], fs, ts, 1.0, self.dim3);
                let m_fluid = if self.free_surface { self.fs_mass } else { self.total_mass };
                let (f_stab, t_stab) = stabilize_follow_wall_wrench(
                    fw,
                    tw,
                    &mut self.follow_has_app,
                    &mut self.follow_f_app,
                    &mut self.follow_tq_app,
                    m_fluid,
                    self.follow_mass,
                );
                self.follow_f = f_stab;
                self.follow_tq = t_stab;
                if let (Some((b, _)), Some(fns)) = (self.follow, self.follow_loads) {
                    let sb = sim.body_get(b);
                    let pb = [sb[0], sb[1], sb[2]];
                    let qb = [sb[3], sb[4], sb[5], sb[6]];
                    let (fl, tl) = rigid_body_local_wrench(f_stab, t_stab, self.center, [0.0; 3], [0.0; 3], pb, qb);
                    for k in 0..3 {
                        sim.function_set_const(fns[k], fl[k]);
                        sim.function_set_const(fns[3 + k], tl[k]);
                    }
                }
            }
        }
        let mut fmap: HashMap<u8, [f64; 7]> = HashMap::new();
        for f in r.all("F") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 8 {
                fmap.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
            }
        }
        if !r.qfield.is_empty() {
            let depth_qf = if self.dim3 { 1.0 } else { self.span / dx };
            for (fields, raw_bytes) in &r.qfield {
                let Some(oid) = fields.first().and_then(|x| x.parse::<u8>().ok()) else { continue };
                if let Some(o) = self.objs.iter_mut().find(|o| o.id == oid)
                    && let Some(cht) = o.cht_field.as_mut()
                {
                    let _ = cht.unpack_qfield(raw_bytes, rho, self.cp, self.t_span, dx, depth_qf, dtl);
                }
            }
        }
        // a voxelized object without a cell of its own inside the box (a slab in a wall layer, or thinner than a cell) has
        // exactly no force. An object in fluid that is still at rest around it has none either (no flow, uniform
        // temperature: e.g. a body heated by the correlation, whose heat reaches the fluid one step later, while the plume
        // of another body already moves the fluid): the check waits until the fluid has moved for as many LBM steps as a
        // disturbance at the lattice velocity takes to cross the box, and warns about the objects that never had a force
        if nsteps > 0 && !self.zero_checked {
            for (id, v) in fmap.iter() {
                if v[..6].iter().any(|x| *x != 0.0) && !self.zero_seen.contains(id) {
                    self.zero_seen.push(*id);
                }
            }
            if self.zero_from.is_none() && self.umax > 0.01 * self.viz.u_ref {
                self.zero_from = Some(self.steps);
            }
        }
        let n_cross =
            (self.n[0].max(self.n[1]).max(self.n[2]) as f64 / (self.viz.u_ref * self.dt / self.dx).max(1e-3)) as u64;
        if nsteps > 0 && !self.zero_checked && self.zero_from.is_some_and(|s0| self.steps >= s0 + n_cross) {
            self.zero_checked = true;
            for o in self.objs.iter().filter(|o| o.ibm.is_none() && o.rotor.as_ref().is_none_or(|r| r.act.is_none())) {
                if fmap.contains_key(&o.id) && !self.zero_seen.contains(&o.id) {
                    self.warnings.push(format!(
                        "{}: Warning: {} has no lattice cell of its own inside the box (it lies within a face layer of the box, or is thinner than a cell): the fluid exerts no force on it; move it into the box or refine the lattice",
                        self.comp, o.comp
                    ));
                }
            }
        }
        // immersed boundary marker sets: totals (force, torque about the moving reference point) and marker forces
        let mut ibmt: HashMap<u8, [f64; 6]> = HashMap::new();
        for f in r.all("IBMT") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 7 {
                ibmt.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6]]);
            }
        }
        // enclosed fluid of closed marker sets: volume, momentum and angular momentum at the start and the end of the call
        let mut ibmp: HashMap<u8, [f64; 13]> = HashMap::new();
        for f in r.all("IBMP") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
            if v.len() >= 14 && v.iter().all(|x| x.is_finite()) {
                ibmp.insert(v[0] as u8, std::array::from_fn(|k| v[k + 1]));
            }
        }
        let ibmf: HashMap<u8, Vec<f32>> =
            r.ibm.iter().filter_map(|(f, b)| Some((f.first()?.parse::<u8>().ok()?, helper::f32s(b)))).collect();
        if ibmf.values().any(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(ctx(format!(
                "the lattice diverged at t = {} s (non-finite immersed boundary loads): use the strong coupling ('Coupling iterations' 4–8 on the domain), a smaller Run Setup step or more cells",
                fmt(t0 + dt)
            )));
        }
        // the target far field: the lattice reaches it at the end of the startup ramp (coefficients stay normalized by
        // the free stream asked for, so they rise smoothly from zero during the ramp)
        let u_rel = sub(u_world, self.v_frame);
        self.u_rel = u_rel;
        let u_mag = norm(u_rel);
        let flow_dir = if u_mag > 1e-9 { scale(u_rel, 1.0 / u_mag) } else { self.dir };
        let up = if norm(g) > 0.0 { unit(scale(g, -1.0)) } else { [0.0, 0.0, 1.0] };
        let lift_dir = if self.dim3 {
            unit(sub(up, scale(flow_dir, dot(up, flow_dir))))
        } else {
            [-flow_dir[1], flow_dir[0], 0.0]
        };
        let pr = self.nu * self.rho * self.cp / self.k;
        let alpha = self.k / (self.rho * self.cp);
        // bounding spheres of the objects (approach-flow samples inside them may be solid)
        // (actuator disks are not solid)
        let dim3_now = self.dim3;
        let others: Vec<(u8, V3, f64)> = self
            .objs
            .iter()
            .map(|o| {
                let ctr = shape_centre_world(o.c, o.q, o.shape_c, dim3_now);
                (o.id, ctr, if o.rotor.as_ref().is_some_and(|r| r.act.is_some()) { 0.0 } else { o.reach_c })
            })
            .collect();
        // the helper reports the mean force over the LBM steps of the call, which span nsteps·Δt_LBM, not the study step:
        // a re-voxelized moving object gets impulses at its re-placements, so its mean force differs strongly between calls
        // of 4 and 5 steps, and holding it over the study step would bias the momentum it receives (by +6 % for a cylinder
        // re-voxelized every 4 steps at 4.8 LBM steps per study step). Its load is the lattice impulse of the call spread
        // over the study step instead. The markers of the immersed boundary objects take the same form, so that the
        // structure gets exactly the momentum the lattice lost (momentum telescopes across calls). (Steps shorter than an
        // LBM step keep the held mean.)
        let k_mom = impulse_scale_factor(nsteps, dtl, dt);
        let vf = self.v_frame;
        // reference temperature and thermal flag, read before the objects are borrowed (`t0` stays the step start time)
        let (has_t, temp_ref) = (self.has_t(), self.t0);
        // the temperatures the fluid can reach: between T0, the walls of the heated objects and the inlet gas. The approach
        // temperature of a body is clamped to them: the one-cell layer that takes the correlation heat of a body on a coarse
        // lattice can be hotter than its wall (and a cooling body's layer colder than the fluid), which a body downstream
        // must not take as its approach flow
        let (t_lo, t_hi) = self
            .objs
            .iter()
            .filter(|o| o.heat != HeatMode::None)
            .map(|o| o.t_wall)
            .chain(self.inlets.iter().filter(|i| i.mdot > 0.0).map(|i| i.t_eq))
            .fold((self.t0, self.t0), |(lo, hi), t| (lo.min(t), hi.max(t)));
        let u_ff_world = add(self.u_rel, self.v_frame);
        let dim3 = self.dim3;
        for (oi, o) in self.objs.iter_mut().enumerate() {
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut()
            {
                // blade element theory with the inflow the lattice has at the disk
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                let nb = a.r.len();
                let rt = a.r[nb - 1] + 0.5 * a.dr[nb - 1];
                let (mut t_sum, mut tau, mut vin, mut a_sum) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..nb {
                    let ri = a.r[i];
                    let (mut ua, mut ut, mut cnt) = (0.0, 0.0, 0.0);
                    for k in 0..a.n_az {
                        let Some(sm) = self.sampled.get(a.s0 + i * a.n_az + k) else { continue };
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        let eth = cross(spin, add(scale(e1, th.cos()), scale(e2, th.sin())));
                        let u = sub([sm[1], sm[2], sm[3]], o.v);
                        ua += dot(u, axis);
                        ut += dot(u, eth);
                        cnt += 1.0;
                    }
                    if cnt > 0.0 {
                        ua /= cnt;
                        ut /= cnt;
                    }
                    // inflow through the disk (against the thrust) and the blade speed relative to the swirl
                    let v_a = -ua;
                    let (thr, ft) = actuator_annulus_loads(
                        ri, a.dr[i], rt, a.chord[i], a.beta[i], r.blades, self.rho, r.omega, ua, ut,
                    );
                    // under-relaxed: the lattice answers the loads one exchange later
                    a.thrust[i] = 0.5 * (a.thrust[i] + thr);
                    a.ftan[i] = 0.5 * (a.ftan[i] + ft);
                    t_sum += a.thrust[i];
                    tau += a.ftan[i] * ri;
                    // area-weighted mean inflow
                    vin += v_a * ri * a.dr[i];
                    a_sum += ri * a.dr[i];
                }
                a.v_in = vin / a_sum.max(1e-30);
                o.f = scale(axis, t_sum);
                o.tq = scale(spin, tau);
            }
            if let Some(v) = fmap.get(&o.id) {
                let km = if o.ibm.is_none() && (norm(sub(o.v, vf)) > 0.0 || norm(o.w) > 0.0) { k_mom } else { 1.0 };
                (o.f, o.tq) = scale_lattice_wrench([v[0], v[1], v[2], v[3], v[4], v[5]], fs, ts, km, self.dim3);
                o.q_heat = v[6] * qs;
            }
            let mut ib_corr = ([0.0; 3], [0.0; 3]);
            if let Some(ib) = o.ibm.as_mut() {
                // impulse form as for re-voxelized objects (k_mom): the structure gets exactly the momentum the markers
                // gave the lattice in the call, which a mean force held over the study step does not when the calls
                // alternate between n and n + 1 LBM steps
                if let Some(v) = ibmt.get(&o.id) {
                    (o.f, o.tq) = scale_lattice_wrench(*v, fs, ts, k_mom, self.dim3);
                }
                if let Some(mf) = ibmf.get(&o.id) {
                    let stride = if !ib.m.is_empty() && mf.len() == 7 * ib.m.len() {
                        7
                    } else if mf.len() == 5 * ib.m.len() {
                        5
                    } else {
                        0
                    };
                    if stride > 0 {
                        // marker forces come in the frame of the upload (material directions): turned on by half the
                        // study step, the mean orientation of the structure during the coming Chrono step
                        let nu_lat = self.nu * dtl / (dx * dx);
                        let tau_scale = rho * us * us;
                        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                        let (mut yp_lo, mut yp_hi) = (f64::INFINITY, f64::NEG_INFINITY);
                        let (mut tau_area_sum, mut area_sum) = (0.0_f64, 0.0_f64);
                        let mut f_fric_sum = [0.0_f64; 3];
                        for k in 0..ib.m.len() {
                            let b = stride * k;
                            ib.force[k] = ibm_marker_force_si(
                                [mf[b] as f64, mf[b + 1] as f64, mf[b + 2] as f64],
                                fs,
                                k_mom,
                                o.w,
                                dt,
                                self.dim3,
                            );
                            // surface pressure from the probes off the surface (shells: + side minus − side)
                            ib.press_m[k] = ibm_marker_pressure_pa(
                                mf[b + 3] as f64,
                                mf[b + 4] as f64,
                                ib.m.normal[k],
                                ib.mode & 2 != 0,
                                p_scale,
                            );
                            if ib.press_m[k].is_finite() {
                                lo = lo.min(ib.press_m[k]);
                                hi = hi.max(ib.press_m[k]);
                            }
                            let n_local = ib.m.normal[k];
                            if norm(n_local) > 0.5 {
                                let n_up = match (&ib.m.at[k], &o.flex) {
                                    (a, Some(fx)) => fx.marker_normal(a, n_local, self.dim3),
                                    _ => qrot(o.q, n_local),
                                };
                                let mut n_mid = super::rotv(scale(o.w, 0.5 * dt), n_up);
                                if !self.dim3 {
                                    n_mid[2] = 0.0;
                                }
                                let n_hat = unit(n_mid);
                                let fk = ib.force[k];
                                let fn_mag = dot(fk, n_hat);
                                let ft = sub(fk, scale(n_hat, fn_mag));
                                f_fric_sum = add(f_fric_sum, ft);
                                if stride >= 7 {
                                    let u_tau_lat = mf[b + 5] as f64;
                                    let tau_w_lat = mf[b + 6] as f64;
                                    if u_tau_lat.is_finite() && tau_w_lat.is_finite() {
                                        let yp = if nu_lat > 1e-30 { 0.5 * u_tau_lat / nu_lat } else { 0.0 };
                                        yp_lo = yp_lo.min(yp);
                                        yp_hi = yp_hi.max(yp);
                                        let ak = ib.m.area[k];
                                        if ak > 0.0 {
                                            tau_area_sum += tau_w_lat * tau_scale * ak;
                                            area_sum += ak;
                                        }
                                    }
                                }
                            }
                        }
                        ib.p_range = if lo <= hi { (lo, hi) } else { (0.0, 0.0) };
                        ib.y_plus_min = if yp_lo <= yp_hi { yp_lo } else { 0.0 };
                        ib.y_plus_max = if yp_lo <= yp_hi { yp_hi } else { 0.0 };
                        ib.mean_wall_shear = if area_sum > 1e-30 { tau_area_sum / area_sum } else { 0.0 };
                        ib.friction_drag = dot(f_fric_sum, flow_dir);
                    }
                }
                // the markers also accelerate the fluid enclosed by a closed surface with the body: its momentum change
                // belongs to the load of the structure (Kempe & Fröhlich 2012). The change since the end of the
                // previous call (coupling::enclosed_impulse), so that the momentum of the structure and the outer fluid
                // holds exactly, spread over the study step (Δt ≥ Δt_LBM, as k_mom) or over the LBM steps of the call
                // (held mean). Strong coupling: RESTORE returns the previous values
                if ib.mode & 4 != 0 {
                    if nsteps == 0 {
                        // no lattice step (field output of a study step shorter than an LBM step): the held load stays
                        // (f_enc, t_enc), the enclosed fluid of the new pose is taken at the next call with steps
                    } else if let Some(e) = ibmp.get(&o.id) {
                        let n = nsteps as f64;
                        let (jp, jl) = coupling::enclosed_impulse(&mut ib.enc_prev, e, ib.up.0, ib.up.1, n);
                        // lattice impulse → load over the study step [N, N·m]
                        let k_imp = if dt >= dtl { dtl / dt } else { 1.0 / n };
                        ib.f_enc = scale(jp, fs * k_imp);
                        ib.t_enc = scale(jl, ts * k_imp);
                        if !self.dim3 {
                            ib.f_enc[2] = 0.0;
                            ib.t_enc = [0.0, 0.0, ib.t_enc[2]];
                        }
                    } else {
                        // not measured in this call: the next measurement takes the whole change since enc_prev
                        (ib.f_enc, ib.t_enc) = ([0.0; 3], [0.0; 3]);
                    }
                    let (fc, tc) = (ib.f_enc, ib.t_enc);
                    o.f = add(o.f, fc);
                    o.tq = add(o.tq, tc);
                    ib_corr = (fc, tc);
                } else {
                    ib.f_enc = [0.0; 3];
                    // older helper: the momentum rate ρ_f·d/dt ∫u dV from the rigid motion of the reference point
                    let (a, al) = match ib.prev {
                        Some((v0, w0)) if dt > 0.0 => (scale(sub(o.v, v0), 1.0 / dt), scale(sub(o.w, w0), 1.0 / dt)),
                        _ => ([0.0; 3], [0.0; 3]),
                    };
                    ib.prev = Some((o.v, o.w));
                    if let Some((vv, cl, jl)) = ib.vol {
                        let (fc, tc) = enclosed_fluid_rigid_wrench(vv, cl, jl, o.q, a, al, o.w, rho, self.dim3);
                        o.f = add(o.f, fc);
                        o.tq = add(o.tq, tc);
                        ib_corr = (fc, tc);
                        ib.f_enc = fc;
                    }
                }
            }
            // nodal loads of an FE part: the marker forces (detailed) or the resultant spread over the nodes
            if let Some(fx) = o.flex.as_mut() {
                let (target, torque) = match &o.ibm {
                    Some(ib) => {
                        let mut f = fx.gather(&ib.m, &ib.force);
                        for (a, b) in f.iter_mut().zip(fx.distribute(ib_corr.0, ib_corr.1)) {
                            *a = add(*a, b);
                        }
                        (f, fx.gather_torque(&ib.m, &ib.force))
                    }
                    None => match o.vof.as_mut() {
                        // wall pressure of the liquid at the faces of the FE solid, mapped to its nodes
                        Some(v) => (v.loads(fx, &self.sampled).map_err(ctx)?, vec![[0.0; 3]; fx.nodes.len()]),
                        None => (fx.distribute(o.f, o.tq), vec![[0.0; 3]; fx.nodes.len()]),
                    },
                };
                for (a, b) in fx.f_nodes.iter_mut().zip(&target) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                for (a, b) in fx.t_nodes.iter_mut().zip(&torque) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                if let Some(ib) = o.ibm.as_mut() {
                    ib.press = fx.node_pressure(&ib.m, &ib.press_m);
                }
            }
            o.drag = dot(o.f, flow_dir);
            o.lift = dot(o.f, lift_dir);
            if let Some(ib) = o.ibm.as_mut() {
                // Exact decomposition: pressure_drag + friction_drag == o.drag
                ib.pressure_drag = o.drag - ib.friction_drag;
            }
            // loads on Chrono
            if let Some(r) = o.rotor.as_mut() {
                let mut refreshed_body = false;
                let mut refreshed_shaft = false;
                if is_async && let Src::Body(b) = o.src {
                    let s = sim.body_get(b);
                    o.body_pos = [s[0], s[1], s[2]];
                    o.body_q = [s[3], s[4], s[5], s[6]];
                    let vb = [s[7], s[8], s[9]];
                    let wb = [s[10], s[11], s[12]];
                    o.c = add(o.body_pos, qrot(o.body_q, o.off));
                    o.v = add(vb, cross(wb, sub(o.c, o.body_pos)));
                    o.w = wb;
                    refreshed_body = true;
                }
                if is_async && let Some((sid, _)) = r.shaft {
                    let s = sim.shaft_get(sid);
                    r.angle = s[0];
                    r.omega = s[1];
                    refreshed_shaft = true;
                }
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                if refreshed_body || refreshed_shaft {
                    o.w = rotor_world_omega(o.w, axis, r.sense, r.omega, r.shaft.is_some());
                }
                let split = rotor_load_split(o.f, o.tq, o.c, o.body_pos, o.body_q, o.q_off, r.sense, r.shaft.is_some());
                r.thrust = split.thrust;
                r.torque = split.drive_torque;
                r.side = split.side_force;
                o.f_app = o.f;
                o.tq_app = o.tq;
                o.f_sent = o.f;
                if let Some((_, item)) = r.shaft {
                    sim.shaft_torque_set(item, split.shaft_torque);
                }
                if let Some(fns) = o.loads {
                    // with a shaft the torque about the axis goes to the shaft (its drive reacts on its own housing);
                    // with a prescribed speed the (implicit) drive sits on the mount, which takes the whole torque:
                    // the yaw reaction of the rotor
                    for k in 0..3 {
                        sim.function_set_const(fns[k], split.mount_force_local[k]);
                        sim.function_set_const(fns[3 + k], split.mount_torque_local[k]);
                    }
                }
                // tonal noise at the microphone: steady loading and thickness noise of compact rotating blade elements
                // (FW-H, Farassat 1A) at the blade passing harmonics; the microphone lies in the plane of the thrust
                // axis and the horizontal normal to it, at mic_dist from the hub and mic_theta from the axis
                let rot_q = qmul(o.body_q, o.q_off);
                let side = {
                    let s = cross([0.0, 0.0, 1.0], axis);
                    if norm(s) > 1e-6 { unit(s) } else { qrot(rot_q, [1.0, 0.0, 0.0]) }
                };
                let mic = add(
                    o.c,
                    add(scale(axis, r.mic_dist * r.mic_theta.cos()), scale(side, r.mic_dist * r.mic_theta.sin())),
                );
                // the loads are forces on the blades with the tangential one along the positive shaft direction (the
                // blades' sense); the compact source counts it along the actual motion, which a reversed rotor turns
                // against: its drag torque is then −r.torque (the thrust stays a force along the axis)
                let dir = if r.omega < 0.0 { -1.0 } else { 1.0 };
                let elems: Vec<acoustic::Element> = match &r.act {
                    Some(a) => (0..a.r.len())
                        .map(|i| acoustic::Element {
                            r: a.r[i],
                            thrust: a.thrust[i],
                            ftan: dir * a.ftan[i],
                            volume: acoustic::blade_volume(a.chord[i], r.tc, a.dr[i]),
                        })
                        .collect(),
                    None => vec![acoustic::Element {
                        r: 0.8 * r.radius,
                        thrust: r.thrust,
                        ftan: -dir * r.torque / (0.8 * r.radius),
                        volume: r.blade_vol,
                    }],
                };
                let rsrc = acoustic::RotorSource {
                    blades: r.blades,
                    hub: o.c,
                    axis,
                    ref_dir: qrot(rot_q, [1.0, 0.0, 0.0]),
                    phase: r.sense * r.angle,
                    spin: if r.sense * r.omega < 0.0 { -1.0 } else { 1.0 },
                    elems,
                    c0: r.c0,
                    rho0: self.rho,
                };
                let p = rsrc.harmonics(r.omega, mic, r.harmonics, r.floor.as_ref());
                // t = 0 of the harmonics is the present blade position: the present pressure is the sum of their real parts
                r.p_sig = acoustic::signal(&p, 0.0);
                r.noise = acoustic::rms(&p);
                r.gutin1 = acoustic::gutin(
                    r.blades,
                    r.omega,
                    r.radius,
                    r.thrust,
                    dir * r.torque,
                    r.mic_dist,
                    r.mic_theta,
                    r.c0,
                    1,
                )[0];
                r.tonal.record(acoustic::ToneState {
                    t: t0,
                    src: rsrc,
                    omega: r.omega,
                    p,
                    mic,
                    floor: r.floor,
                    p_common: vec![],
                });
            } else {
                let v_lbm = pred_vel.and_then(|pv| pv.get(oi)).map(|x| x.0).unwrap_or(o.v);
                if is_async
                    && o.flex.is_none()
                    && let Src::Body(b) = o.src
                {
                    let s = sim.body_get(b);
                    o.body_pos = [s[0], s[1], s[2]];
                    o.body_q = [s[3], s[4], s[5], s[6]];
                    let vb = [s[7], s[8], s[9]];
                    let wb = [s[10], s[11], s[12]];
                    o.c = add(o.body_pos, qrot(o.body_q, o.off));
                    o.q = qmul(o.body_q, o.q_off);
                    o.v = add(vb, cross(wb, sub(o.c, o.body_pos)));
                    o.w = wb;
                }
                if o.loads.is_some() {
                    o.f_app = add(scale(o.f, o.relax), scale(o.f_app, 1.0 - o.relax));
                    o.tq_app = add(scale(o.tq, o.relax), scale(o.tq_app, 1.0 - o.relax));
                }
                // added-mass partitioning: the body's acceleration over the last exchange, from the velocity of its
                // center of mass now (time t0) and at the last exchange (the added mass acts at the center of mass)
                if o.amp_m > 0.0
                    && let Src::Body(b) = o.src
                {
                    let s = sim.body_get(b);
                    let vb = [s[7], s[8], s[9]];
                    o.amp_a = match o.amp_v {
                        Some((v0, t_prev)) if t0 - t_prev > 1e-12 && vb.iter().all(|x| x.is_finite()) => {
                            scale(sub(vb, v0), 1.0 / (t0 - t_prev))
                        }
                        _ => [0.0; 3],
                    };
                    if !dim3 {
                        o.amp_a[2] = 0.0;
                    }
                    o.amp_v = Some((vb, t0));
                }
                // Robin / impedance splitting for light rigid bodies under stiff drag (not in a free-surface tank: the
                // lattice force holds the hydrostatic buoyancy there, which `drag_impedance` would read as drag on a
                // body moving down)
                if o.flex.is_none() && o.loads.is_some() && o.apply && !self.free_surface {
                    o.v_pred = v_lbm;
                    o.d_imp = coupling::drag_impedance(o.f_app, sub(v_lbm, u_ff_world), o.m_s, dt);
                } else {
                    o.d_imp = 0.0;
                }
                if o.d_imp > 0.0 {
                    o.refresh_robin_load(sim, self.rho, dt, dim3);
                } else {
                    o.apply_loads(sim, self.rho).map_err(ctx)?;
                }
            }
            if nsteps > 0 && (is_async || had_prev_steps) && o.loads.is_some() {
                o.bond_valid = true;
            }
            // heat
            if o.heat != HeatMode::None {
                let th = thermal.as_deref_mut();
                let tw = match (o.heat_ext, th.as_deref()) {
                    (Some(i), Some(t)) => t.ext_temp(i),
                    (Some(_), None) => {
                        if o.t_wall.is_finite() && o.t_wall > 0.0 {
                            o.t_wall
                        } else {
                            self.t0
                        }
                    }
                    (None, _) => o.t_wall_fn.eval(t0 + dt),
                };
                // the approach flow (correlation, and the coupling conductance of resolved walls)
                // samples in the fluid: inside the box (a cell from its faces) and two cells off the other objects (outside
                // their staircase walls and the cell layer their correlation heat goes into)
                let (a, n) = o.samples;
                let hi =
                    add(self.lo, [self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx]);
                let id = o.id;
                let ok = |p: V3| -> bool {
                    let dims = if self.dim3 { 3 } else { 2 };
                    (0..dims).all(|k| p[k] > self.lo[k] + self.dx && p[k] < hi[k] - self.dx)
                        && others.iter().all(|(oid, oc, orr)| {
                            let mut d = sub(p, *oc);
                            if !self.dim3 {
                                d[2] = 0.0;
                            }
                            // never the object's own zone; another object's zone ends 2 cells off its sphere, and a sample
                            // exactly on that boundary counts (a tolerance of 1e-9 cells keeps the choice off the rounding)
                            *oid == id || norm(d) >= *orr + if *orr > 0.0 { 2.0 * self.dx } else { 0.0 } - 1e-9 * self.dx
                        })
                };
                let pick: Vec<(V3, [f64; 5])> = (a..(a + n).min(self.sampled.len()).min(self.samples.len()))
                    .filter(|k| ok(self.samples[*k]))
                    .map(|k| (self.samples[k], self.sampled[k]))
                    .collect();
                let ring = ring_dirs(self.dim3).len().min(n);
                let far = n.saturating_sub(ring + 1);
                let rel_u = |s: &[f64; 5]| sub([s[1], s[2], s[3]], o.v);
                // local flow direction: vector mean of the ring (next step's upstream points)
                let mut um = [0.0; 3];
                for k in a..(a + ring).min(self.sampled.len()) {
                    if ok(self.samples[k]) {
                        um = add(um, rel_u(&self.sampled[k]));
                    }
                }
                if !self.dim3 {
                    um[2] = 0.0;
                }
                if norm(um) > 1e-9 {
                    o.flow_dir = unit(um);
                }
                // approach flow: the mean over the far upstream points (one characteristic length off), else the
                // upstream point two cells off, else the mean of the ring
                let valid = |k: usize| k < self.sampled.len() && k < self.samples.len() && ok(self.samples[k]);
                let far_pts: Vec<[f64; 5]> =
                    (a + ring..a + ring + far).filter(|k| valid(*k)).map(|k| self.sampled[k]).collect();
                let near = a + ring + far;
                let cnt = pick.len().max(1) as f64;
                let (u_app, t_app) = if !far_pts.is_empty() {
                    let nf = far_pts.len() as f64;
                    // the component along the flow (a fan jet's swirl does not reach the surface)
                    (
                        far_pts.iter().map(|s| dot(rel_u(s), o.flow_dir).max(0.0)).sum::<f64>() / nf,
                        far_pts.iter().map(|s| s[4]).sum::<f64>() / nf,
                    )
                } else if valid(near) {
                    let s = self.sampled[near];
                    (norm(rel_u(&s)), s[4])
                } else {
                    (
                        pick.iter().map(|(_, s)| norm(rel_u(s))).sum::<f64>() / cnt,
                        if pick.is_empty() { self.t0 } else { pick.iter().map(|(_, s)| s[4]).sum::<f64>() / cnt },
                    )
                };
                o.u_app = u_app;
                o.t_app = if self.compressible {
                    t_app.max(1.0)
                } else if has_t {
                    t_app.max(t_lo.min(tw)).min(t_hi.max(tw))
                } else {
                    temp_ref
                };
                let t_f = o.t_app;
                let l = o.l_char.max(1e-6);
                let re = o.u_app * l / self.nu;
                let ra = norm(o.g) * self.beta * (tw - t_f).abs() * l.powi(3) / (self.nu * alpha);
                let h_corr = self.k / l * nusselt(o.corr, re, pr).max(nusselt_natural(o.corr, ra, pr));
                match o.heat {
                    HeatMode::Corr => {
                        o.t_wall = tw;
                        o.h = h_corr;
                        let g_ha = o.h * o.area;
                        o.q_heat = g_ha * (tw - t_f);
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, g_ha, t_f, 0.0);
                        }
                        (o.cpl_g, o.cpl_tf, o.cpl_q, o.cpl_dt) = (g_ha, t_f, 0.0, dt_study);
                    }
                    HeatMode::Resolved => {
                        // the lattice saw the wall ramp; its heat over the call goes to the node over the study step
                        let rc = resolved_heat_robin_bc(
                            o.q_heat,
                            nsteps,
                            dtl,
                            dt,
                            o.tw_ramp,
                            t_f,
                            self.t_span,
                            h_corr,
                            o.area,
                            o.shell_cells,
                            dx,
                            depth,
                            rho,
                            self.cp,
                            alpha,
                            o.heat_pending,
                        );
                        o.t_wall = rc.twm;
                        o.h = rc.h_eff;
                        // Robin with the running debt (eq. 2): heat leaving the node = Q + g·(T − T̄w) + debt/Δt
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, rc.g_c, rc.t_ref, rc.q_debt);
                            let a = rc.g_c * dt / o.cap.max(1e-300);
                            if a > 1.0 && o.cap.is_finite() && !o.stiff_warned {
                                o.stiff_warned = true;
                                self.warnings.push(format!(
                                    "{}: Warning: the thermal node of {} relaxes within one study step against the fluid (coupling conductance {} W/K, heat capacity {} J/K, g·Δt/C = {}): the run stays stable and conserves the heat, but the node lags the fluid; a study step of at most {} s follows it",
                                    self.comp,
                                    o.comp,
                                    fmt(rc.g_c),
                                    fmt(o.cap),
                                    fmt(a),
                                    fmt(o.cap / rc.g_c)
                                ));
                            }
                        }
                        if rc.g_c > 0.0 {
                            o.cpl_g = rc.g_c;
                        }
                        (o.cpl_tf, o.cpl_q, o.cpl_dt) = (rc.twm, rc.q_study, dt);
                        // the channel: the heat flow over the lattice time of the call
                    }
                    HeatMode::None => {}
                }
            }
        }
        // probes
        for p in self.probes.iter_mut() {
            let Some(s) = self.sampled.get(p.idx).copied() else { continue };
            let mean = p.p_mean.get_or_insert(s[0]);
            let a = dt / (p.tau + dt);
            *mean += a * (s[0] - *mean);
            let sp = (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
            p.vals = [s[1], s[2], s[3], sp, s[0], s[0] - *mean, s[4]];
        }
        // sanity / divergence check on global temperature range (TRANGE) and probe temperatures
        if self.thermal || self.compressible {
            if let Some(f) = r.first("TRANGE")
                && let (Some(tlo), Some(thi)) =
                    (f.first().and_then(|x| x.parse::<f64>().ok()), f.get(1).and_then(|x| x.parse::<f64>().ok()))
            {
                let (t_min, t_max) = if self.compressible {
                    (tlo * self.t0, thi * self.t0)
                } else {
                    (self.t0 + (tlo - 1.0) * self.t_span, self.t0 + (thi - 1.0) * self.t_span)
                };
                self.t_fluid_min = t_min;
                self.t_fluid_max = t_max;
                self.t_guard(t_max, "the peak fluid temperature").map_err(ctx)?;
                self.t_guard(t_min, "the minimum fluid temperature").map_err(ctx)?;
            }
            let t_probe: Vec<(f64, String)> = self.probes.iter().map(|p| (p.vals[6], p.comp.clone())).collect();
            for (t, c) in t_probe {
                self.t_guard(t, &format!("the fluid temperature at {c}")).map_err(ctx)?;
            }
        }
        let mut has_comp_diag = false;
        if self.compressible
            && let Some(f) = r.first("COMP")
            && let (Some(rlo), Some(rhi), Some(mahi)) = (
                f.first().and_then(|x| x.parse::<f64>().ok()),
                f.get(1).and_then(|x| x.parse::<f64>().ok()),
                f.get(2).and_then(|x| x.parse::<f64>().ok()),
            )
        {
            if !rlo.is_finite() || !rhi.is_finite() || !mahi.is_finite() {
                return Err(ctx(format!(
                    "the compressible solver diverged at t = {} s (non-finite COMP diagnostics: ρ_lat=[{}, {}], Ma_max={})",
                    fmt(t0 + dt),
                    fmt(rlo),
                    fmt(rhi),
                    fmt(mahi)
                )));
            }
            if rlo < 0.0 || rhi < 0.0 || mahi < 0.0 {
                return Err(ctx(format!(
                    "the compressible solver diverged at t = {} s (negative COMP diagnostics: ρ_lat=[{}, {}], Ma_max={})",
                    fmt(t0 + dt),
                    fmt(rlo),
                    fmt(rhi),
                    fmt(mahi)
                )));
            }
            if rlo > 0.0 && rlo <= rhi {
                self.rho_min = rlo * self.rho;
                self.rho_max = rhi * self.rho;
                self.ma_max = mahi;
                has_comp_diag = true;
            }
        }
        if self.compressible && !has_comp_diag && r.payload.is_none() && !self.probes.is_empty() && self.ma_max == 0.0 {
            let (mut ma_p, mut r_lo, mut r_hi) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
            for p in &self.probes {
                let t_k = p.vals[6];
                if t_k.is_finite() && t_k > 0.0 && self.c0_phys > 0.0 && self.t0 > 0.0 {
                    let c_loc = self.c0_phys * (t_k / self.t0).sqrt();
                    let ma = p.vals[3] / c_loc;
                    if ma.is_finite() {
                        ma_p = ma_p.max(ma);
                    }
                    if ps_comp > 0.0 {
                        let r_phys = self.rho * ((p.vals[4] + ps_comp) / ps_comp) * (self.t0 / t_k);
                        if r_phys.is_finite() && r_phys > 0.0 {
                            r_lo = r_lo.min(r_phys);
                            r_hi = r_hi.max(r_phys);
                        }
                    }
                }
            }
            self.ma_max = ma_p;
            if r_lo <= r_hi {
                self.rho_min = r_lo;
                self.rho_max = r_hi;
            }
        }
        for i in 0..self.probes.len() {
            if let Some(j) = self.probes[i].reference {
                let (a, b) = (self.probes[i].vals, self.probes[j].vals);
                self.probes[i].diff = [a[4] - b[4] + self.probes[i].dp_hydro, a[6] - b[6]];
            }
        }
        // FW-H surfaces take their samples and propagate them to the observers, droplet parcels move with the gas the
        // lattice has at them
        let has_t = self.has_t();
        for f in self.fwh.iter_mut() {
            f.update(&self.sampled, t0 + dt).map_err(ctx)?;
        }
        for sp in self.sprays.iter_mut() {
            sp.update(&self.sampled, has_t, dx, self.n, dt).map_err(ctx)?;
        }
        // If a coarse 3D VOLUME payload arrived in this reply and particle clouds are attached,
        // cache its world-frame velocity grid before updating clouds so spatial velocity gradients
        // are computed with zero extra IPC.
        if !self.clouds.is_empty()
            && let Some(vn) = self.vol
            && let Some(dims) = r.first("VOLUME")
            && let Some(b_vol) = r.more.first()
        {
            let got: Vec<usize> = dims.iter().take(3).filter_map(|x| x.parse().ok()).collect();
            let nv = vn[0] * vn[1] * vn[2];
            if got == vn && nv > 0 {
                let vv = helper::f32s(b_vol);
                if vv.len() >= 3 * nv {
                    let usf = us as f32;
                    let vf_g = self.v_frame;
                    let ch = |k: usize| &vv[k * nv..(k + 1) * nv];
                    let bs = [
                        (self.n[0] as f64 * dx) / vn[0] as f64,
                        (self.n[1] as f64 * dx) / vn[1] as f64,
                        (self.n[2] as f64 * dx) / vn[2] as f64,
                    ];
                    self.last_vol_vel = Some(VolVelGrid {
                        n: vn,
                        lo: self.lo,
                        bs,
                        ux: ch(0).iter().map(|x| x * usf + vf_g[0] as f32).collect(),
                        uy: ch(1).iter().map(|x| x * usf + vf_g[1] as f32).collect(),
                        uz: ch(2).iter().map(|x| x * usf + vf_g[2] as f32).collect(),
                    });
                }
            }
        }
        // CFD-DEM coupled Chrono particle clouds: update cached fluid velocities + spatial velocity
        // gradient tensors and apply Schiller–Naumann drag + buoyancy
        if !self.clouds.is_empty() {
            let (nu, rho, g_dom, dx_dom) = (self.nu, self.rho, self.g_dom, self.dx);
            let vol_vel = self.last_vol_vel.as_ref();
            for cl in self.clouds.iter_mut() {
                cl.u_fluid.fill(None);
                cl.u_grad.fill([[0.0; 3]; 3]);
                cl.has_grad = false;
                let stride = if cl.grad_probes { 4 } else { 1 };
                for (k, &pi) in cl.s_idx.iter().enumerate() {
                    let base = cl.s0 + stride * k;
                    if let Some(&samp) = self.sampled.get(base) {
                        // Under VOF free-surface (`free_surface`), probes in dry `FS_GAS` cells encode
                        // `tc = 0.0` (`samp[4] = t0 - t_span`): zero liquid drag, buoyancy, and VFORCE there.
                        if self.free_surface && samp[4] < self.t0 - 0.5 * self.t_span {
                            continue;
                        }
                        let u0 = [samp[1], samp[2], samp[3]];
                        cl.u_fluid[pi] = Some(u0);
                        cl.rho_fluid[pi] = rho;
                        let mut grad = [[0.0; 3]; 3];
                        if cl.grad_probes {
                            if let Some(&sgns) = cl.grad_signs.get(k) {
                                let inv_h = if cl.grad_h > 1e-12 { 1.0 / cl.grad_h } else { 0.0 };
                                for j in 0..3 {
                                    if sgns[j] != 0.0
                                        && let Some(&sj) = self.sampled.get(base + 1 + j)
                                    {
                                        for i in 0..3 {
                                            grad[i][j] = sgns[j] * (sj[1 + i] - u0[i]) * inv_h;
                                        }
                                    }
                                }
                            }
                        } else if let Some(vg) = vol_vel {
                            grad = vg.gradient(cl.x_sample[pi]);
                        }
                        if grad.iter().flatten().all(|x| x.is_finite()) {
                            if grad.iter().flatten().any(|x| *x != 0.0) {
                                cl.has_grad = true;
                            }
                            cl.u_grad[pi] = grad;
                        }
                    }
                }
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx_dom, dt);
            }
        }
        // particles: convert lattice coords -> world [m] and lattice velocity -> [m/s]
        let mut part_frames: Vec<PartFrame> = Vec::new();
        if !self.part_sets.is_empty() {
            // Exact GPU-reduced scalar metrics across all `0..np` particles (independent of frame stride).
            let mut pstats_map: HashMap<u16, (u64, [f64; 3], [f64; 3], f64, f64, f64)> = HashMap::new();
            for fields in r.all("PSTATS") {
                if fields.len() < 12 {
                    continue;
                }
                let Ok(id) = fields[0].parse::<u16>() else { continue };
                let Ok(cnt) = fields[1].parse::<u64>() else { continue };
                let parse_f = |k: usize| fields[k].parse::<f64>().unwrap_or(f64::NAN);
                let sp = [parse_f(2), parse_f(3), parse_f(4)];
                let sv = [parse_f(5), parse_f(6), parse_f(7)];
                let s_spd = parse_f(8);
                let m_spd = parse_f(9);
                let s_v2 = parse_f(10);
                let nf = fields[11].parse::<u8>().unwrap_or(1);
                if nf != 0
                    || !sp.iter().all(|v| v.is_finite())
                    || !sv.iter().all(|v| v.is_finite())
                    || !s_spd.is_finite()
                    || !m_spd.is_finite()
                    || !s_v2.is_finite()
                {
                    return Err(ctx(format!(
                        "the particles diverged at t = {} s (non-finite position or velocity)",
                        fmt(t0 + dt)
                    )));
                }
                pstats_map.insert(id, (cnt, sp, sv, s_spd, m_spd, s_v2));
            }

            let mut pmap: HashMap<u16, (usize, usize, Vec<f32>)> = HashMap::new();
            for (fields, bytes) in &r.part {
                let Some(id) = fields.first().and_then(|s| s.parse::<u16>().ok()) else { continue };
                let n_out = fields.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                let stride = fields.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
                let vals = helper::f32s(bytes);
                if vals.iter().any(|x| !x.is_finite()) {
                    return Err(ctx(format!(
                        "the particles diverged at t = {} s (non-finite position or velocity)",
                        fmt(t0 + dt)
                    )));
                }
                pmap.insert(id, (n_out, stride, vals));
            }
            let moving_frame = self.v_frame != [0.0; 3];
            for ps_set in self.part_sets.iter_mut() {
                let pstats = pstats_map.get(&ps_set.id);
                let pdata = pmap.get(&ps_set.id);
                if let Some(&(cnt_u64, sp_lat, sv_lat, sum_spd_lat, max_spd_lat, sum_v2_lat)) = pstats {
                    let cnt = cnt_u64 as f64;
                    ps_set.active_count = cnt;
                    if cnt_u64 == 0 {
                        ps_set.mean_pos = [0.0; 3];
                        ps_set.mean_vel = [0.0; 3];
                        ps_set.mean_speed = 0.0;
                        ps_set.max_speed = 0.0;
                        ps_set.kinetic_energy = 0.0;
                        if field {
                            part_frames.push(PartFrame {
                                set_id: ps_set.id,
                                pos: vec![],
                                vel: vec![],
                                ..Default::default()
                            });
                        }
                    } else {
                        let inv = 1.0 / cnt;
                        let vf = self.v_frame;
                        ps_set.mean_pos = [
                            self.lo[0] + sp_lat[0] * inv * dx,
                            self.lo[1] + sp_lat[1] * inv * dx,
                            self.lo[2] + sp_lat[2] * inv * dx,
                        ];
                        ps_set.mean_vel = [
                            sv_lat[0] * inv * us + vf[0],
                            sv_lat[1] * inv * us + vf[1],
                            sv_lat[2] * inv * us + vf[2],
                        ];
                        let sum_v2_w = us * us * sum_v2_lat
                            + 2.0 * us * (vf[0] * sv_lat[0] + vf[1] * sv_lat[1] + vf[2] * sv_lat[2])
                            + cnt * (vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2]);
                        ps_set.kinetic_energy = 0.5 * ps_set.m_p * sum_v2_w.max(0.0);
                        if !moving_frame {
                            ps_set.mean_speed = sum_spd_lat * inv * us;
                            ps_set.max_speed = max_spd_lat * us;
                        }
                        if field || moving_frame {
                            if let Some((n_out, _stride, vals)) = pdata {
                                let count_in = (*n_out).min(vals.len() / 6);
                                let mut f_pos = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                                let mut f_vel = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                                let (mut sum_spd, mut max_spd) = (0.0, 0.0_f64);
                                for k in 0..count_in {
                                    let b = 6 * k;
                                    let pw = [
                                        self.lo[0] + vals[b] as f64 * dx,
                                        self.lo[1] + vals[b + 1] as f64 * dx,
                                        self.lo[2] + vals[b + 2] as f64 * dx,
                                    ];
                                    let vw = [
                                        vals[b + 3] as f64 * us + vf[0],
                                        vals[b + 4] as f64 * us + vf[1],
                                        vals[b + 5] as f64 * us + vf[2],
                                    ];
                                    if moving_frame {
                                        let spd = (vw[0] * vw[0] + vw[1] * vw[1] + vw[2] * vw[2]).sqrt();
                                        sum_spd += spd;
                                        max_spd = max_spd.max(spd);
                                    }
                                    if field {
                                        f_pos.push([pw[0] as f32, pw[1] as f32, pw[2] as f32]);
                                        f_vel.push([vw[0] as f32, vw[1] as f32, vw[2] as f32]);
                                    }
                                }
                                if moving_frame && count_in > 0 {
                                    ps_set.mean_speed = sum_spd / (count_in as f64);
                                    ps_set.max_speed = max_spd;
                                }
                                if field {
                                    part_frames.push(PartFrame {
                                        set_id: ps_set.id,
                                        pos: f_pos,
                                        vel: f_vel,
                                        ..Default::default()
                                    });
                                }
                            }
                        }
                    }
                } else if let Some((n_out, stride, vals)) = pdata {
                    let count_in = (*n_out).min(vals.len() / 6);
                    ps_set.active_count = (count_in * *stride) as f64;
                    if count_in == 0 {
                        ps_set.mean_pos = [0.0; 3];
                        ps_set.mean_vel = [0.0; 3];
                        ps_set.mean_speed = 0.0;
                        ps_set.max_speed = 0.0;
                        ps_set.kinetic_energy = 0.0;
                        if field {
                            part_frames.push(PartFrame {
                                set_id: ps_set.id,
                                pos: vec![],
                                vel: vec![],
                                ..Default::default()
                            });
                        }
                    } else {
                        let (mut sp_pos, mut sp_vel) = ([0.0; 3], [0.0; 3]);
                        let (mut sum_spd, mut max_spd, mut sum_v2) = (0.0, 0.0f64, 0.0);
                        let mut f_pos = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                        let mut f_vel = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                        for k in 0..count_in {
                            let b = 6 * k;
                            let pw = [
                                self.lo[0] + vals[b] as f64 * dx,
                                self.lo[1] + vals[b + 1] as f64 * dx,
                                self.lo[2] + vals[b + 2] as f64 * dx,
                            ];
                            let vw = [
                                vals[b + 3] as f64 * us + self.v_frame[0],
                                vals[b + 4] as f64 * us + self.v_frame[1],
                                vals[b + 5] as f64 * us + self.v_frame[2],
                            ];
                            for a in 0..3 {
                                sp_pos[a] += pw[a];
                                sp_vel[a] += vw[a];
                            }
                            let v2 = vw[0] * vw[0] + vw[1] * vw[1] + vw[2] * vw[2];
                            let spd = v2.sqrt();
                            sum_spd += spd;
                            max_spd = max_spd.max(spd);
                            sum_v2 += v2;
                            if field {
                                f_pos.push([pw[0] as f32, pw[1] as f32, pw[2] as f32]);
                                f_vel.push([vw[0] as f32, vw[1] as f32, vw[2] as f32]);
                            }
                        }
                        let inv = 1.0 / count_in as f64;
                        ps_set.mean_pos = scale(sp_pos, inv);
                        ps_set.mean_vel = scale(sp_vel, inv);
                        ps_set.mean_speed = sum_spd * inv;
                        ps_set.max_speed = max_spd;
                        ps_set.kinetic_energy = 0.5 * ps_set.m_p * sum_v2 * (*stride as f64);
                        if field {
                            part_frames.push(PartFrame {
                                set_id: ps_set.id,
                                pos: f_pos,
                                vel: f_vel,
                                ..Default::default()
                            });
                        }
                    }
                }
            }
        }
        // field frame
        if let Some(b) = r.payload.as_ref() {
            let v = helper::f32s(b);
            let dims = r
                .first("FIELD")
                .map(|f| {
                    (
                        f.first().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0),
                        f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (w, h) = dims;
            let np = w * h;
            if np > 0 && v.len() >= 6 * np {
                let (n_, ha, va) = self.plane;
                let vf = self.v_frame;
                let usf = us as f32;
                let plane = |k: usize| &v[k * np..(k + 1) * np];
                let mut frame_extra: Vec<ExtraPlane> =
                    match self.sp.as_ref().filter(|s| !s.names.is_empty() && v.len() >= (6 + s.names.len()) * np) {
                        Some(s) => {
                            let ys: Vec<&[f32]> = (0..s.names.len()).map(|k| plane(6 + k)).collect();
                            s.extras(&ys, np).into_iter().map(|v| ExtraPlane { v }).collect()
                        }
                        None => vec![],
                    };
                if let Some(a_idx) = self.age_idx
                    && v.len() >= (7 + a_idx) * np
                {
                    frame_extra.push(ExtraPlane { v: plane(6 + a_idx).to_vec() });
                }
                if self.free_surface && v.len() >= 7 * np {
                    frame_extra.push(ExtraPlane { v: plane(6).to_vec() });
                }
                let ua_vec: Vec<f32> = plane(0).iter().map(|x| x * usf + vf[ha] as f32).collect();
                let ub_vec: Vec<f32> = plane(1).iter().map(|x| x * usf + vf[va] as f32).collect();
                let un_vec: Vec<f32> =
                    if self.dim3 { plane(2).iter().map(|x| x * usf + vf[n_] as f32).collect() } else { vec![] };
                let temp_vec: Vec<f32> = if self.compressible {
                    plane(4).iter().map(|x| (*x as f64 * self.t0) as f32).collect()
                } else if self.has_t() {
                    plane(4).iter().map(|x| (self.t0 + (*x as f64 - 1.0) * self.t_span) as f32).collect()
                } else {
                    vec![]
                };
                let solid_vec: Vec<u8> = plane(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                if self.passive && !temp_vec.is_empty() {
                    let (mut tlo, mut thi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for (&tv, &sv) in temp_vec.iter().zip(solid_vec.iter()) {
                        if sv <= 127 && tv.is_finite() {
                            tlo = tlo.min(tv as f64);
                            thi = thi.max(tv as f64);
                        }
                    }
                    if tlo <= thi {
                        self.t_fluid_min = tlo;
                        self.t_fluid_max = thi;
                    }
                }
                if !self.free_surface && !self.dim3 {
                    let dv = (self.n[0] as f64 * dx) * (self.n[1] as f64 * dx) * self.span / (np as f64);
                    let mut m_sum = 0.0_f64;
                    for (&rho_lat, &sol_f) in plane(3).iter().zip(plane(5).iter()) {
                        let fluid_frac = (1.0 - sol_f.clamp(0.0, 1.0)) as f64;
                        if rho_lat.is_finite() && fluid_frac > 0.0 {
                            m_sum += fluid_frac * (rho_lat as f64) * self.rho * dv;
                        }
                    }
                    self.total_mass = m_sum;
                }
                if self.record_stats || self.record_vorticity {
                    let da = (self.n[ha] as f64 * dx) / (w as f64).max(1.0);
                    let db = (self.n[va] as f64 * dx) / (h as f64).max(1.0);
                    let les_delta = if self.dim3 { dx } else { 0.0 };
                    let (vort_2d, nu_2d, max_v2d, max_nu2d) = compute_vort_and_nu_2d(
                        &ua_vec,
                        &ub_vec,
                        &solid_vec,
                        w,
                        h,
                        da,
                        db,
                        self.nu,
                        les_delta,
                        self.rheo_cy,
                        self.rheo_params,
                    );
                    if self.record_stats {
                        let acc = self.stats_plane.get_or_insert_with(FlowStatsAccum::default);
                        let (u_mean_2d, u_rms_2d, mean_rms_2d) = acc.update(&ua_vec, &ub_vec, &un_vec, &solid_vec);
                        self.mean_u_rms = mean_rms_2d;
                        self.max_nu_eff = max_nu2d;
                        frame_extra.push(ExtraPlane { v: u_mean_2d });
                        frame_extra.push(ExtraPlane { v: u_rms_2d });
                        frame_extra.push(ExtraPlane { v: nu_2d });
                    }
                    if self.record_vorticity {
                        self.max_vort = max_v2d;
                        frame_extra.push(ExtraPlane { v: vort_2d });
                    }
                }
                let mut plane_comp_update: Option<(f64, f64, f64)> = None;
                if self.compressible {
                    let c0 = self.c0_phys;
                    let mut mach_2d = Vec::with_capacity(np);
                    let mut rho_2d = Vec::with_capacity(np);
                    let (mut ma_hi, mut r_lo, mut r_hi) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
                    let r_pl = plane(3);
                    let t_pl = plane(4);
                    for i in 0..np {
                        let sol = solid_vec[i] > 127;
                        let u2 = (ua_vec[i] as f64).powi(2)
                            + (ub_vec[i] as f64).powi(2)
                            + un_vec.get(i).map_or(0.0, |&z| (z as f64).powi(2));
                        let t_tilde = (t_pl[i] as f64).max(1e-4);
                        let c_loc = (c0 * t_tilde.sqrt()).max(1e-12);
                        let ma = if sol { 0.0 } else { u2.sqrt() / c_loc };
                        let r_phys = if sol { self.rho } else { self.rho * r_pl[i] as f64 };
                        mach_2d.push(ma as f32);
                        rho_2d.push(r_phys as f32);
                        if !sol && ma.is_finite() && r_phys.is_finite() && r_phys > 0.0 {
                            ma_hi = ma_hi.max(ma);
                            r_lo = r_lo.min(r_phys);
                            r_hi = r_hi.max(r_phys);
                        }
                    }
                    frame_extra.push(ExtraPlane { v: mach_2d });
                    frame_extra.push(ExtraPlane { v: rho_2d });
                    if r_lo <= r_hi {
                        plane_comp_update = Some((ma_hi, r_lo, r_hi));
                    }
                }
                let has_t_dom = self.has_t();
                let mut vol_mass_update: Option<f64> = None;
                let mut vol_stats_update: Option<(f64, f64)> = None;
                let mut vol_vort_update: Option<f64> = None;
                let mut vol_comp_update: Option<(f64, f64, f64)> = None;
                let vol_opt = self.vol.and_then(|vn| {
                    let dims = r.first("VOLUME")?;
                    let got: Vec<usize> = dims.iter().take(3).filter_map(|x| x.parse().ok()).collect();
                    let nv = vn[0] * vn[1] * vn[2];
                    let b = r.more.first()?;
                    let v = helper::f32s(b);
                    if got != vn || v.len() < 6 * nv {
                        return None;
                    }
                    let ch = |k: usize| &v[k * nv..(k + 1) * nv];
                    let bs = [
                        (self.n[0] as f64 * dx) / vn[0] as f64,
                        (self.n[1] as f64 * dx) / vn[1] as f64,
                        (self.n[2] as f64 * dx) / vn[2] as f64,
                    ];
                    if !self.free_surface {
                        let dv = bs[0] * bs[1] * bs[2];
                        let mut m_sum = 0.0_f64;
                        for (&rho_lat, &sol_f) in ch(3).iter().zip(ch(5).iter()) {
                            let fluid_frac = (1.0 - sol_f.clamp(0.0, 1.0)) as f64;
                            if rho_lat.is_finite() && fluid_frac > 0.0 {
                                m_sum += fluid_frac * (rho_lat as f64) * self.rho * dv;
                            }
                        }
                        vol_mass_update = Some(m_sum);
                    }
                    let qfield_map = |src: &[f32], f: &dyn Fn(f32) -> f32| -> QField {
                        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                        for &raw in src {
                            let x = f(raw);
                            if x.is_finite() {
                                lo = lo.min(x);
                                hi = hi.max(x);
                            }
                        }
                        if !lo.is_finite() {
                            (lo, hi) = (0.0, 0.0);
                        }
                        let span = hi - lo;
                        let mut q = Vec::with_capacity(src.len());
                        for &raw in src {
                            let x = f(raw);
                            let vq = if span > 0.0 && x.is_finite() {
                                (((x - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16
                            } else {
                                0
                            };
                            q.push(vq);
                        }
                        QField { lo, hi, q }
                    };
                    let vel = |k: usize| {
                        let vfk = vf[k] as f32;
                        qfield_map(ch(k), &|x| x * usf + vfk)
                    };
                    let solid_vol: Vec<u8> = ch(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                    let mut vol_extra: Vec<QField> = match self
                        .sp
                        .as_ref()
                        .filter(|s| !s.names.is_empty() && v.len() >= (6 + s.names.len()) * nv)
                    {
                        Some(s) => {
                            let ys: Vec<&[f32]> = (0..s.names.len()).map(|k| ch(6 + k)).collect();
                            s.extras(&ys, nv).iter().map(|e| QField::new(e)).collect()
                        }
                        None => vec![],
                    };
                    if let Some(a_idx) = self.age_idx
                        && v.len() >= (7 + a_idx) * nv
                    {
                        vol_extra.push(QField::new(ch(6 + a_idx)));
                    }
                    if self.free_surface && v.len() >= 7 * nv {
                        vol_extra.push(QField::new(ch(6)));
                    }
                    if self.record_stats || self.record_vorticity {
                        let ux_v: Vec<f32> = ch(0).iter().map(|x| x * usf + vf[0] as f32).collect();
                        let uy_v: Vec<f32> = ch(1).iter().map(|x| x * usf + vf[1] as f32).collect();
                        let uz_v: Vec<f32> = ch(2).iter().map(|x| x * usf + vf[2] as f32).collect();
                        let (vort_3d, nu_3d, max_v3d, max_nu3d) = compute_vort_and_nu_3d(
                            &ux_v,
                            &uy_v,
                            &uz_v,
                            &solid_vol,
                            vn,
                            bs,
                            self.nu,
                            dx,
                            self.rheo_cy,
                            self.rheo_params,
                        );
                        if self.record_stats {
                            let acc = self.stats_vol.get_or_insert_with(FlowStatsAccum::default);
                            let (u_mean_3d, u_rms_3d, mean_rms_3d) = acc.update(&ux_v, &uy_v, &uz_v, &solid_vol);
                            vol_stats_update = Some((mean_rms_3d, max_nu3d));
                            vol_extra.push(QField::new(&u_mean_3d));
                            vol_extra.push(QField::new(&u_rms_3d));
                            vol_extra.push(QField::new(&nu_3d));
                        }
                        if self.record_vorticity {
                            vol_vort_update = Some(max_v3d);
                            vol_extra.push(QField::new(&vort_3d));
                        }
                    }
                    if self.compressible {
                        let c0 = self.c0_phys;
                        let ux_ch = ch(0);
                        let uy_ch = ch(1);
                        let uz_ch = ch(2);
                        let r_ch = ch(3);
                        let t_ch = ch(4);
                        let mut mach_3d = Vec::with_capacity(nv);
                        let mut rho_3d = Vec::with_capacity(nv);
                        let (mut ma_hi, mut r_lo, mut r_hi) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
                        for i in 0..nv {
                            let sol = solid_vol[i] > 127;
                            let vx = ux_ch[i] as f64 * us + vf[0];
                            let vy = uy_ch[i] as f64 * us + vf[1];
                            let vz = uz_ch[i] as f64 * us + vf[2];
                            let t_tilde = (t_ch[i] as f64).max(1e-4);
                            let c_loc = (c0 * t_tilde.sqrt()).max(1e-12);
                            let ma = if sol { 0.0 } else { (vx * vx + vy * vy + vz * vz).sqrt() / c_loc };
                            let r_phys = if sol { self.rho } else { self.rho * r_ch[i] as f64 };
                            mach_3d.push(ma as f32);
                            rho_3d.push(r_phys as f32);
                            if !sol && ma.is_finite() && r_phys.is_finite() && r_phys > 0.0 {
                                ma_hi = ma_hi.max(ma);
                                r_lo = r_lo.min(r_phys);
                                r_hi = r_hi.max(r_phys);
                            }
                        }
                        vol_extra.push(QField::new(&mach_3d));
                        vol_extra.push(QField::new(&rho_3d));
                        if r_lo <= r_hi {
                            vol_comp_update = Some((ma_hi, r_lo, r_hi));
                        }
                    }
                    Some(Box::new(VolFrame {
                        n: vn,
                        ux: vel(0),
                        uy: vel(1),
                        uz: vel(2),
                        p: if self.compressible {
                            let r_ch = ch(3);
                            let t_ch = ch(4);
                            let p_vals: Vec<f32> = (0..nv)
                                .map(|i| (((r_ch[i] as f64) * (t_ch[i] as f64) - 1.0) * ps_comp) as f32)
                                .collect();
                            QField::new(&p_vals)
                        } else {
                            qfield_map(ch(3), &|x| ((x as f64 - 1.0) * ps) as f32)
                        },
                        temp: if self.compressible {
                            let t0_s = self.t0;
                            qfield_map(ch(4), &|x| (x as f64 * t0_s) as f32)
                        } else if has_t_dom {
                            let t0_s = self.t0;
                            let t_span = self.t_span;
                            qfield_map(ch(4), &|x| (t0_s + (x as f64 - 1.0) * t_span) as f32)
                        } else {
                            QField::default()
                        },
                        solid: solid_vol,
                        // species, VOF fill-fraction, statistics/vorticity, and compressible Mach/density volumes follow
                        extra: vol_extra,
                    }))
                });
                if !has_comp_diag
                    && let Some((ma_hi, r_lo, r_hi)) = vol_comp_update.or(plane_comp_update)
                {
                    self.ma_max = ma_hi;
                    self.rho_min = r_lo;
                    self.rho_max = r_hi;
                }
                if let Some(m_vol) = vol_mass_update {
                    self.total_mass = m_vol;
                }
                if let Some((rms_v, nu_v)) = vol_stats_update {
                    self.mean_u_rms = rms_v;
                    self.max_nu_eff = nu_v;
                }
                if let Some(vort_v) = vol_vort_update {
                    self.max_vort = vort_v;
                }
                let frame = FieldFrame {
                    t: t0 + dt,
                    w,
                    h,
                    origin: [self.lo[ha], self.lo[va]],
                    ua: ua_vec,
                    ub: ub_vec,
                    un: un_vec,
                    p: if self.compressible {
                        plane(3)
                            .iter()
                            .zip(plane(4).iter())
                            .map(|(r, t)| (((*r as f64) * (*t as f64) - 1.0) * ps_comp) as f32)
                            .collect()
                    } else {
                        plane(3).iter().map(|x| ((*x as f64 - 1.0) * ps) as f32).collect()
                    },
                    temp: temp_vec,
                    solid: solid_vec,
                    lo_n: self.lo[n_],
                    vol: vol_opt,
                    extra: frame_extra,
                    particles: part_frames,
                    surf_p: self
                        .objs
                        .iter()
                        .filter_map(|o| o.ibm.as_ref().filter(|ib| ib.viz.is_some()))
                        .map(|ib| SurfFrame {
                            p: ib.press.iter().map(|x| if x.is_finite() { *x as f32 } else { 0.0 }).collect(),
                        })
                        .collect(),
                    poses: self
                        .objs
                        .iter()
                        .map(|o| {
                            // a 2D lattice: the object in the plane, turned about z only (as the lattice sees it)
                            let (c, q) = if self.dim3 {
                                (o.c, o.q)
                            } else {
                                ([o.c[0], o.c[1], self.lo[2] + 0.5 * self.dx], qaxis([0.0, 0.0, 1.0], yaw(o.q)))
                            };
                            [c[0] as f32, c[1] as f32, c[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
                        })
                        .collect(),
                };
                self.viz.frames.push(frame);
            }
        }
        self.helper.recycle_reply(r);
        Ok(())
    }
}

/// Combines a mount's world angular velocity `wb` with a rotor's spin speed `omega` about `axis`.
///
/// A Chrono shaft turns in the inertial frame (its speed already includes the mount's rotation
/// about the shaft axis), so the mount component along `axis` is subtracted before adding
/// `sense * omega`. A prescribed speed is relative to the mount frame.
#[inline]
fn rotor_world_omega(wb: V3, axis: V3, sense: f64, omega: f64, has_shaft: bool) -> V3 {
    let w = if has_shaft { sub(wb, scale(axis, dot(wb, axis))) } else { wb };
    add(w, scale(axis, sense * omega))
}

impl super::CfdRt {
    /// Returns signed `(e_struct, e_fluid, e_scale, e_lag)` [J] across all fluid-structure
    /// force/velocity coupling ports over the last exchange step `dt` [s] (Sadjina et al. 2017,
    /// *Engineering with Computers* 33:607):
    ///
    /// - `P_struct = F_ext · v_mid + T_ext · w_mid` (mechanical power delivered to Chrono)
    /// - `P_fluid  = F_now · v_lbm + T_now · w_lbm` (mechanical power extracted from LBM)
    /// - `e_struct = Σ P_struct · dt`, `e_fluid = Σ P_fluid · dt`
    /// - `e_scale  = Σ 0.5 · (|P_struct| + |P_fluid|) · dt`
    /// - `e_lag    = Σ |P_struct − P_fluid| · dt`
    pub fn power_bond_energies(&self, dt: f64) -> (f64, f64, f64, f64) {
        if !(dt > 0.0 && dt.is_finite()) {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let mut e_struct = 0.0_f64;
        let mut e_fluid = 0.0_f64;
        let mut e_scale = 0.0_f64;
        let mut e_lag = 0.0_f64;
        for d in &self.domains {
            for o in &d.objs {
                if !o.apply || !o.bond_valid {
                    continue;
                }
                let v_mid = scale(add(o.bond_v_prev, o.v), 0.5);
                let w_mid = scale(add(o.bond_w_prev, o.w), 0.5);
                let p_struct = dot(o.bond_f_ext, v_mid) + dot(o.bond_tq_ext, w_mid);
                let p_fluid = dot(o.f, o.bond_v_lbm) + dot(o.tq, o.bond_w_lbm);
                if p_struct.is_finite() && p_fluid.is_finite() {
                    let de_s = p_struct * dt;
                    let de_f = p_fluid * dt;
                    e_struct += de_s;
                    e_fluid += de_f;
                    e_scale += 0.5 * (de_s.abs() + de_f.abs());
                    e_lag += (de_s - de_f).abs();
                }
            }
        }
        (e_struct, e_fluid, e_scale, e_lag)
    }
}

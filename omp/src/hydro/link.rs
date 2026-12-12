//! Runtime of the `hydro_body` components: builds the Chrono::FSI-TDPF system from the attributes, steps it in place of the
//! plain Chrono step, and samples the result channels.
//!
//! All hydrodynamic bodies of a model share one data file, one sea state and one radiation method (they are the
//! settings of the single TDPF fluid system); the bodies are added to it in component order. The system is created at
//! assembly with the step size of the study and initialized at the first step (after the Chrono system is initialized).

use super::{KIND, RADIATION, WAVES, resolve_h5};
use crate::assemble::{Built, Ctx, P, Probe};
use crate::chrono::{FrameRef, Sim};
use crate::model::Project;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Values per body in the shared output buffer.
const N_OUT: usize = 13;
// 0 surge, 1 sway, 2 heave [m] (displacement from the start), 3-5 force [N], 6-8 torque [N·m], 9 wave elevation [m],
// 10-12 water particle velocity of the wave at the body [m/s]

struct HBody {
    /// Chrono body id and index of the body in the TDPF system
    body: i32,
    idx: i32,
    pos0: [f64; 3],
}

/// The TDPF system of a model.
pub struct HydroRt {
    dt: f64,
    initialized: bool,
    bodies: Vec<HBody>,
    /// Water depth $h$ [m] from the component attribute or HDF5 file (`None` = deep / infinite water).
    water_depth: Option<f64>,
    /// Characteristic deep-water wavenumber $k = \omega^2 / g$ [1/m] (`0.0` for still water).
    k_char: f64,
    /// True for spectral irregular sea states (JONSWAP / Pierson–Moskowitz).
    irregular: bool,
    /// output buffer read by the result channels (`Probe::Vt`)
    pub buf: Arc<Mutex<Vec<f64>>>,
}

/// Reads `/simulation_parameters/water_depth` [m] from a HydroChrono / BEMIO `.h5` file when
/// finite and positive; returns `None` for `"infinite"` or unreadable files.
fn read_h5_water_depth(path: &std::path::Path) -> Option<f64> {
    let bytes = std::fs::read(path).ok()?;
    let reader = crate::hdf5::Hdf5Reader::open(&bytes).ok()?;
    let vals = reader.read_f64_vec("/simulation_parameters/water_depth").ok()?;
    let d = *vals.first()?;
    (d.is_finite() && d > 0.0 && d < 1.0e6).then_some(d)
}

/// Builds the TDPF system; None without `hydro_body` components.
pub(crate) fn build(cx: &mut Ctx, project: &Project, case: usize, mech_interfaces: &HashMap<(u32, String), FrameRef>) -> Result<Option<HydroRt>, String> {
    let comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == KIND).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    if !crate::chrono::tdpf_available() {
        return Err(format!("{}: {}", comps[0].name, super::UNAVAILABLE));
    }
    let macro_dt = project.study.dt;
    let mech_dt = project.study.substeps.mech_dt;
    let dt = if mech_dt > 0.0 && mech_dt < macro_dt * (1.0 - 1e-9) {
        let n = (macro_dt / mech_dt).ceil().clamp(1.0, 10_000.0);
        macro_dt / n
    } else {
        macro_dt
    };
    if !(dt > 0.0) {
        return Err(format!("{}: the study step must be > 0", comps[0].name));
    }
    // file, sea state and radiation method of the first component (validate rejects differing ones)
    let p0 = P { comp: comps[0], project, case };
    let path = resolve_h5(&p0.text("h5")).map_err(|e| format!("{}: {e}", comps[0].name))?;
    cx.sim.tdpf_create(&path.to_string_lossy(), dt).map_err(|e| format!("{}: {e}", comps[0].name))?;
    let mut bodies = vec![];
    for c in &comps {
        let p = P { comp: c, project, case };
        let body = match mech_interfaces.get(&(c.id, "body".to_string())) {
            Some(FrameRef::Body(b)) if *b >= 0 => *b,
            _ => return Err(format!("{}: wire 'body' to a rigid body", c.name)),
        };
        let q = cx.sim.body_get(body);
        let rp = if p.boolean("custom_ref") { Some(p.vec3("ref_point")?) } else { None };
        let idx = cx.sim.tdpf_add_body(body, p.text("hydro_name").trim(), rp).map_err(|e| format!("{}: {e}", c.name))?;
        bodies.push(HBody { body, idx, pos0: [q[0], q[1], q[2]] });
    }
    // sea state
    let wave = p0.choice("wave");
    let kind = WAVES.iter().position(|w| *w == wave).ok_or_else(|| format!("{}: unknown wave type '{wave}'", comps[0].name))? as i32;
    let (h, period) = (p0.num("height")?, p0.num("period")?);
    let depth_param = p0.num("depth")?;
    // regular: amplitude H/2; irregular: significant height Hs
    let amp_or_hs = if kind == 1 { 0.5 * h } else { h };
    cx.sim
        .tdpf_set_waves(kind, amp_or_hs, period, p0.num("direction")?, p0.num("gamma")?, depth_param, p0.num("ramp")?, p0.int("n_omega")?, p0.int("seed")?)
        .map_err(|e| format!("{}: {e}", comps[0].name))?;
    let water_depth = if depth_param > 0.0 && depth_param.is_finite() {
        Some(depth_param)
    } else {
        read_h5_water_depth(&path)
    };
    let g_mag = project.study.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
    let g = if g_mag > 1e-6 && g_mag.is_finite() { g_mag } else { 9.81 };
    let k_char = if kind != 0 && period > 0.0 && period.is_finite() {
        let omega = std::f64::consts::TAU / period;
        omega * omega / g
    } else {
        0.0
    };
    let irregular = kind == 2 || kind == 3;
    let method = RADIATION.iter().position(|r| *r == p0.choice("radiation")).unwrap_or(0) as i32;
    cx.sim.tdpf_set_radiation(method, p0.num("rad_trunc")?).map_err(|e| format!("{}: {e}", comps[0].name))?;
    cx.log.push(format!("hydrodynamics: {} body(ies), file {}, {} waves, step {} s", bodies.len(), path.display(), wave.to_lowercase(), crate::model::fmt_num(dt)));

    let buf = Arc::new(Mutex::new(vec![0.0; N_OUT * bodies.len()]));
    for (k, (c, hb)) in comps.iter().zip(&bodies).enumerate() {
        let name = c.name.as_str();
        let base = k * N_OUT;
        let v = |i: usize| Probe::Vt(buf.clone(), base + i);
        cx.ch(name, "surge", "m", v(0));
        cx.ch(name, "sway", "m", v(1));
        cx.ch(name, "heave", "m", v(2));
        // Euler angles of the body (roll, pitch, yaw)
        cx.ch(name, "roll", "deg", Probe::Body(hb.body, 101));
        cx.ch(name, "pitch", "deg", Probe::Body(hb.body, 102));
        cx.ch(name, "yaw", "deg", Probe::Body(hb.body, 103));
        for (i, a) in ["x", "y", "z"].iter().enumerate() {
            cx.ch(name, &format!("hydro force {a}"), "N", v(3 + i));
        }
        for (i, a) in ["x", "y", "z"].iter().enumerate() {
            cx.ch(name, &format!("hydro torque {a}"), "N·m", v(6 + i));
        }
        cx.ch(name, "wave elevation", "m", v(9));
        for (i, a) in ["x", "y", "z"].iter().enumerate() {
            cx.ch(name, &format!("wave velocity {a}"), "m/s", v(10 + i));
        }
    }
    Ok(Some(HydroRt { dt, initialized: false, bodies, water_depth, k_char, irregular, buf }))
}

impl HydroRt {
    /// One step of the multibody system with the water forces of the TDPF system.
    pub fn step(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        if (dt - self.dt).abs() > 1e-9 * self.dt {
            return Err(format!(
                "hydrodynamics: the step {} s differs from the study step {} s of the assembly (the TDPF system has a fixed step; do not use a smaller minimum step)",
                crate::model::fmt_num(dt),
                crate::model::fmt_num(self.dt)
            ));
        }
        if !self.initialized {
            sim.tdpf_initialize()?;
            self.initialized = true;
        }
        sim.tdpf_step(dt)?;
        self.sample(sim)
    }

    /// Stores the state of the bodies and the water forces of the last step in the output buffer.
    fn sample(&mut self, sim: &mut Sim) -> Result<(), String> {
        let mut out = vec![0.0; N_OUT * self.bodies.len()];
        for (k, hb) in self.bodies.iter().enumerate() {
            let q = sim.body_get(hb.body);
            let f = sim.tdpf_body_force(hb.idx)?;
            let o = &mut out[k * N_OUT..(k + 1) * N_OUT];
            for a in 0..3 {
                o[a] = q[a] - hb.pos0[a];
            }
            o[3..9].copy_from_slice(&f);
            let eta_raw = sim.tdpf_wave_elevation(q[0], q[1]);
            let eta = if eta_raw.is_finite() { eta_raw } else { 0.0 };
            o[9] = eta;
            // Clamp evaluation depth to the physical fluid domain [-h, z_hi]: linear Airy
            // kinematics cosh(k(z + h)) / sinh(kh) reflects evenly below the impermeable seabed
            // z = -h and grows exponentially both for z < -h and far above the free surface z >> eta.
            let z_lo = match self.water_depth {
                Some(h) => -h,
                None => f64::NEG_INFINITY,
            };
            let z_hi = if self.k_char > 0.0 {
                eta + (if self.irregular { 0.4 } else { 10.0 }) / self.k_char
            } else {
                f64::INFINITY
            };
            let z_eval = if q[2].is_finite() { q[2].clamp(z_lo, z_hi) } else { 0.0 };
            let mut vel = sim.tdpf_wave_velocity(q[0], q[1], z_eval)?;
            // Fallback guard when HDF5 water_depth could not be read (e.g. HDF5 v2) and a
            // submerged body drops below the seabed, or if wave kinematics return non-finite values.
            let v_mag = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
            if !v_mag.is_finite() || (self.water_depth.is_none() && z_eval < eta && v_mag > 1.0e6) {
                vel = [0.0; 3];
            }
            o[10..13].copy_from_slice(&vel);
        }
        if let Ok(mut b) = self.buf.lock() {
            *b = out;
        }
        Ok(())
    }
}

/// Discrete geometric step ladder [s] for adaptive Chrono mechanics stepping.
/// Quantizing adaptive steps onto fixed rungs lets Chrono's modified-Newton
/// `JacobianUpdate::AUTOMATIC` reuse sparse LU factorizations across consecutive steps
/// without triggering the 2% step-size change refresh guard.
const MECH_STEP_LADDER: [f64; 6] = [5e-4, 1e-3, 2e-3, 5e-3, 10e-3, 20e-3];

/// Largest rung in `{dt_fine} U (MECH_STEP_LADDER ∩ (dt_fine, dt_coarse)) U {dt_coarse}`
/// not exceeding `h`.
fn snap_ladder_floor(h: f64, dt_fine: f64, dt_coarse: f64) -> f64 {
    let dt_fine = dt_fine.min(dt_coarse);
    if !h.is_finite() || !dt_fine.is_finite() || !dt_coarse.is_finite() {
        return dt_fine;
    }
    let h_lim = h.clamp(dt_fine, dt_coarse) * (1.0 + 1e-9);
    let mut best = dt_fine;
    for &r in &MECH_STEP_LADDER {
        if r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) && r <= h_lim {
            best = r;
        }
    }
    if dt_coarse <= h_lim {
        best = dt_coarse;
    }
    best
}

/// Promotes `cur` by `1.5x` (or one rung when `1.5 * cur` falls below the next discrete rung)
/// on the quantized step ladder, bounded above by `dt_coarse`.
fn next_ladder_up(cur: f64, dt_fine: f64, dt_coarse: f64) -> f64 {
    let dt_fine = dt_fine.min(dt_coarse);
    let target = (cur * 1.5).min(dt_coarse);
    let floored = snap_ladder_floor(target, dt_fine, dt_coarse);
    if floored > cur * (1.0 + 1e-9) {
        return floored;
    }
    for &r in &MECH_STEP_LADDER {
        if r > cur * (1.0 + 1e-9) && r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) {
            return r;
        }
    }
    dt_coarse
}

impl Built {
    /// One step of the Chrono system: with water forces when the model has hydrodynamic bodies, then the Chrono::Sensor
    /// sensors are updated at the new time.
    ///
    /// - **Fixed / TDPF mode** (`!self.substeps.use_adaptive_mech()` or `self.hydro.is_some()`):
    ///   Preserves the exact fixed-cadence substepping schedule (`n = ceil(dt / mech_dt)`, `dt_sub = dt / n`).
    ///   HydroChrono TDPF radiation convolution requires an exact constant `dt_sub == HydroRt::dt` and therefore
    ///   never adapts or hibernates.
    /// - **Adaptive mechanics mode** (`self.substeps.use_adaptive_mech()` and `self.hydro.is_none()`):
    ///   Uses activity-aware gating (new-contact onset, active normal closing speed `v_n > v_imp`, conservative
    ///   broadphase time-to-impact `t_TOI < 2 * dt_cur`, and J2 plastic strain increment `d_peeq > 1e-6`),
    ///   hysteretic 3-step quiet dwell coarsening onto [`MECH_STEP_LADDER`], modified-Newton frozen-Jacobian reuse,
    ///   and FEA/contact quiescence hibernation with exact analytical coasting (`pos += v*dt`,
    ///   `q = exp(0.5*w*dt)*q`) when provably safe.
    pub(crate) fn chrono_step_with<F>(&mut self, dt: f64, mut on_substep: F) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        // Fixed-cadence path: bit-identical for SteppingMode::Fixed and mandatory for TDPF hydrodynamics.
        if !self.substeps.use_adaptive_mech() || self.hydro.is_some() {
            let mut mech_dt = self.substeps.mech_dt;
            // When explicitly-coupled tendons / mimic joints / hydroelastic contacts require a
            // smaller stability step (e.g. low inertia or high stiffness) and TDPF does not lock
            // the step size, substep automatically up to 64 substeps per macro step.
            if self.hydro.is_none() {
                let mut explicit_dt = self.tendon.as_ref().and_then(|td| td.max_stable_dt());
                if let Some(he_dt) = self.hydroelastic.as_ref().and_then(|he| he.max_stable_dt()) {
                    explicit_dt = Some(explicit_dt.map_or(he_dt, |d| d.min(he_dt)));
                }
                if let Some(ex_dt) = explicit_dt {
                    let ex_dt_capped = ex_dt.max(dt / 64.0);
                    mech_dt = if mech_dt > 0.0 { mech_dt.min(ex_dt_capped) } else { ex_dt_capped };
                }
            }
            if mech_dt > 0.0 && mech_dt < dt * (1.0 - 1e-9) {
                let n = (dt / mech_dt).ceil().clamp(1.0, 10_000.0) as usize;
                let dt_sub = dt / n as f64;
                for k in 0..n {
                    if k > 0
                        && let Some(cfd) = self.cfd.as_mut()
                    {
                        cfd.refresh_cloud_drag(&mut self.sim, dt_sub);
                    }
                    if let Some(td) = self.tendon.as_mut() {
                        td.pre_step(&mut self.sim, dt_sub)?;
                    }
                    if let Some(he) = self.hydroelastic.as_mut() {
                        he.pre_step(&mut self.sim, dt_sub)?;
                    }
                    if let Some(vb) = self.vbd.as_mut() {
                        vb.pre_step(&mut self.sim, dt_sub)?;
                    }
                    match self.hydro.as_mut() {
                        Some(h) => h.step(&mut self.sim, dt_sub)?,
                        None => self.sim.step(dt_sub)?,
                    }
                    self.mr.mech_steps_taken += 1;
                    self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt_sub);
                    self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt_sub);
                    if k + 1 < n {
                        let t_sub = self.sim.time();
                        on_substep(self, t_sub);
                    }
                }
            } else {
                if let Some(td) = self.tendon.as_mut() {
                    td.pre_step(&mut self.sim, dt)?;
                }
                if let Some(he) = self.hydroelastic.as_mut() {
                    he.pre_step(&mut self.sim, dt)?;
                }
                if let Some(vb) = self.vbd.as_mut() {
                    vb.pre_step(&mut self.sim, dt)?;
                }
                match self.hydro.as_mut() {
                    Some(h) => h.step(&mut self.sim, dt)?,
                    None => self.sim.step(dt)?,
                }
                self.mr.mech_steps_taken += 1;
                self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt);
                self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt);
            }
            if let Some(s) = self.sensors.as_mut() {
                s.update(&mut self.sim)?;
            }
            if let Some(td) = self.tendon.as_mut() {
                td.post_step(&mut self.sim)?;
            }
            if let Some(he) = self.hydroelastic.as_mut() {
                he.post_step(&mut self.sim)?;
            }
            if let Some(vb) = self.vbd.as_mut() {
                vb.post_step(&mut self.sim)?;
            }
            return Ok(());
        }

        // Event-driven & activity-aware adaptive mechanics stepping (non-TDPF).
        if !(dt > 0.0 && dt.is_finite()) {
            return Ok(());
        }
        let mut dt_coarse = dt;
        if let Some(td_dt) = self.tendon.as_ref().and_then(|td| td.max_stable_dt()) {
            dt_coarse = dt_coarse.min(td_dt.max(dt / 64.0));
        }
        if let Some(he_dt) = self.hydroelastic.as_ref().and_then(|he| he.max_stable_dt()) {
            dt_coarse = dt_coarse.min(he_dt.max(dt / 64.0));
        }
        let dt_floor = 5e-4_f64.min(dt_coarse);
        let dt_fine = if self.substeps.mech_dt > 0.0 {
            self.substeps.mech_dt.clamp(1e-12_f64.min(dt_coarse), dt_coarse)
        } else {
            (dt_coarse * 0.2).clamp(dt_floor, dt_coarse)
        };
        let (_dt_tol_k, v_imp, _eps_e) = self.substeps.accuracy_tols();

        if !self.mr.mech_dt_cur.is_finite() || self.mr.mech_dt_cur <= 0.0 {
            self.sim.set_auto_jacobian(true);
            self.sim.set_step_control(true);
            self.sim.set_sleeping(true, 1e-3, 1e-3, 0.25);
            self.mr.mech_dt_cur = snap_ladder_floor(dt_fine, dt_fine, dt_coarse);
        } else {
            self.mr.mech_dt_cur = snap_ladder_floor(self.mr.mech_dt_cur.clamp(dt_fine, dt_coarse), dt_fine, dt_coarse);
        }

        let can_hib = self.sim.can_hibernate_mech();
        let has_active_external_load =
            self.cfd.is_some() || self.mpm.is_some() || self.tendon.is_some() || self.hydroelastic.is_some() || self.vbd.is_some() || !self.live_controls.is_empty() || !self.live_vehicles.is_empty();

        let mut dt_rem = dt;
        let mut sub_iter: usize = 0;

        while dt_rem > 1e-12 {
            let act = self.sim.activity_probe();

            // 1. FEA + contact quiescence hibernation & analytical coasting.
            // Require >= 3 consecutive quiet steps before entering hibernation so an elastic
            // oscillation turnaround (v = 0 momentarily) never triggers false dormancy.
            let quiescent = act.n_contacts == 0
                && act.broadphase_min_toi > 2.0 * dt_rem
                && act.ke_fe < 1e-7
                && act.max_plastic_inc == 0.0
                && act.fe_has_thermal == 0;
            if can_hib
                && !has_active_external_load
                && quiescent
                && (self.mr.mech_hibernating || self.mr.mech_quiet_steps >= 3)
            {
                self.sim.coast_step(dt_rem)?;
                self.mr.mech_hibernating = true;
                self.mr.mech_hibernated_time += dt_rem;
                self.mr.last_contacts = 0;
                break;
            }
            self.mr.mech_hibernating = false;

            // 2. Contact-proximity (TOI), normal closing speed, and J2 plasticity gating.
            let contact_onset = act.n_contacts > self.mr.last_contacts;
            let active_impact = contact_onset
                || act.max_v_contact_normal > v_imp
                || act.broadphase_min_toi < 2.0 * self.mr.mech_dt_cur
                || act.max_plastic_inc > 1e-6;

            if active_impact {
                self.mr.mech_dt_cur = snap_ladder_floor(dt_fine, dt_fine, dt_coarse);
                self.mr.mech_quiet_steps = 0;
            } else if act.max_v_contact_normal <= 0.5 * v_imp {
                self.mr.mech_quiet_steps = self.mr.mech_quiet_steps.saturating_add(1);
                if self.mr.mech_quiet_steps >= 3 && self.mr.mech_quiet_steps.is_multiple_of(3) {
                    let next_h = next_ladder_up(self.mr.mech_dt_cur, dt_fine, dt_coarse);
                    if next_h > self.mr.mech_dt_cur * (1.0 + 1e-9) && act.broadphase_min_toi > 2.0 * next_h {
                        self.mr.mech_dt_cur = next_h;
                    }
                }
            } else {
                self.mr.mech_quiet_steps = 0;
            }

            // 3. Choose substep size with anti-sliver split to avoid tiny trailing fragments.
            let mut h = self.mr.mech_dt_cur.min(dt_rem);
            if dt_rem - h > 1e-12 && dt_rem - h < 0.25 * h {
                h = 0.5 * dt_rem;
            }
            sub_iter += 1;
            if sub_iter >= 10_000 {
                h = dt_rem;
            }

            if sub_iter > 1
                && let Some(cfd) = self.cfd.as_mut()
            {
                cfd.refresh_cloud_drag(&mut self.sim, h);
            }

            if let Some(td) = self.tendon.as_mut() {
                td.pre_step(&mut self.sim, h)?;
            }
            if let Some(he) = self.hydroelastic.as_mut() {
                he.pre_step(&mut self.sim, h)?;
            }
            if let Some(vb) = self.vbd.as_mut() {
                vb.pre_step(&mut self.sim, h)?;
            }
            let term_before = self.sim.newton_terminated();
            self.sim.step(h)?;
            let term_after = self.sim.newton_terminated();

            self.mr.mech_steps_taken += 1;
            self.mr.mech_dt_min = self.mr.mech_dt_min.min(h);
            self.mr.mech_dt_max = self.mr.mech_dt_max.max(h);

            let post_act = self.sim.activity_probe();
            self.mr.last_contacts = post_act.n_contacts;
            let (tot_steps, tot_facts) = self.sim.lu_stats();
            self.mr.lu_fact_saved = tot_steps.saturating_sub(tot_facts);

            if term_after > term_before && h > dt_fine * 1.01 {
                self.mr.mech_dt_cur = snap_ladder_floor((0.5 * h).max(dt_fine), dt_fine, dt_coarse);
                self.mr.mech_quiet_steps = 0;
            }

            dt_rem -= h;
            if dt_rem > 1e-12 {
                let t_sub = self.sim.time();
                on_substep(self, t_sub);
            }
        }

        if let Some(s) = self.sensors.as_mut() {
            s.update(&mut self.sim)?;
        }
        if let Some(td) = self.tendon.as_mut() {
            td.post_step(&mut self.sim)?;
        }
        if let Some(he) = self.hydroelastic.as_mut() {
            he.post_step(&mut self.sim)?;
        }
        if let Some(vb) = self.vbd.as_mut() {
            vb.post_step(&mut self.sim)?;
        }
        Ok(())
    }
}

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
    /// output buffer read by the result channels (`Probe::Vt`)
    pub buf: Arc<Mutex<Vec<f64>>>,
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
    let dt = project.study.dt;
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
    // regular: amplitude H/2; irregular: significant height Hs
    let amp_or_hs = if kind == 1 { 0.5 * h } else { h };
    cx.sim
        .tdpf_set_waves(kind, amp_or_hs, period, p0.num("direction")?, p0.num("gamma")?, p0.num("depth")?, p0.num("ramp")?, p0.int("n_omega")?, p0.int("seed")?)
        .map_err(|e| format!("{}: {e}", comps[0].name))?;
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
    Ok(Some(HydroRt { dt, initialized: false, bodies, buf }))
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
            o[9] = sim.tdpf_wave_elevation(q[0], q[1]);
            o[10..13].copy_from_slice(&sim.tdpf_wave_velocity(q[0], q[1], q[2])?);
        }
        if let Ok(mut b) = self.buf.lock() {
            *b = out;
        }
        Ok(())
    }
}

impl Built {
    /// One step of the Chrono system: with water forces when the model has hydrodynamic bodies, then the Chrono::Sensor
    /// sensors are updated at the new time.
    pub(crate) fn chrono_step(&mut self, dt: f64) -> Result<(), String> {
        match self.hydro.as_mut() {
            Some(h) => h.step(&mut self.sim, dt)?,
            None => self.sim.step(dt)?,
        }
        if let Some(s) = self.sensors.as_mut() {
            s.update(&mut self.sim)?;
        }
        Ok(())
    }
}

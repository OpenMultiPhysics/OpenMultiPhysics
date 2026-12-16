//! Runtime of the `hydro_body` components: builds the Chrono::FSI-TDPF system from the attributes, steps it in place of the
//! plain Chrono step, and samples the result channels.
//!
//! All hydrodynamic bodies of a model share one data file, one sea state and one radiation method (they are the
//! settings of the single TDPF fluid system); the bodies are added to it in component order. The system is created at
//! assembly with the step size of the study and initialized at the first step (after the Chrono system is initialized).

use super::{HydroBodyParams, KIND, RADIATION, WAVES, resolve_h5};
use crate::assemble::{Ctx, Probe};
use crate::chrono::{FrameRef, Sim};
use crate::model::Project;
use crate::params::P;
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
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
) -> Result<Option<HydroRt>, String> {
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
    let hp0 = HydroBodyParams::try_read(&p0)?;
    let path = resolve_h5(&hp0.h5).map_err(|e| format!("{}: {e}", comps[0].name))?;
    cx.sim.tdpf_create(&path.to_string_lossy(), dt).map_err(|e| format!("{}: {e}", comps[0].name))?;
    let mut bodies = vec![];
    for c in &comps {
        let p = P { comp: c, project, case };
        let hp = HydroBodyParams::try_read(&p)?;
        let body = match mech_interfaces.get(&(c.id, "body".to_string())) {
            Some(FrameRef::Body(b)) if *b >= 0 => *b,
            _ => return Err(format!("{}: wire 'body' to a rigid body", c.name)),
        };
        let q = cx.sim.body_get(body);
        let rp = if hp.custom_ref { Some(hp.ref_point) } else { None };
        let idx = cx.sim.tdpf_add_body(body, hp.hydro_name.trim(), rp).map_err(|e| format!("{}: {e}", c.name))?;
        bodies.push(HBody { body, idx, pos0: [q[0], q[1], q[2]] });
    }
    // sea state
    let wave = hp0.wave;
    let kind =
        WAVES.iter().position(|w| *w == wave).ok_or_else(|| format!("{}: unknown wave type '{wave}'", comps[0].name))?
            as i32;
    let (h, period) = (hp0.height, hp0.period);
    let depth_param = hp0.depth;
    // regular: amplitude H/2; irregular: significant height Hs
    let amp_or_hs = if kind == 1 { 0.5 * h } else { h };
    cx.sim
        .tdpf_set_waves(
            kind,
            amp_or_hs,
            period,
            hp0.direction,
            hp0.gamma,
            depth_param,
            hp0.ramp,
            hp0.n_omega as i32,
            hp0.seed as i32,
        )
        .map_err(|e| format!("{}: {e}", comps[0].name))?;
    let water_depth =
        if depth_param > 0.0 && depth_param.is_finite() { Some(depth_param) } else { read_h5_water_depth(&path) };
    let g_mag = project.study.gravity.iter().map(|v| v * v).sum::<f64>().sqrt();
    let g = if g_mag > 1e-6 && g_mag.is_finite() { g_mag } else { 9.81 };
    let k_char = if kind != 0 && period > 0.0 && period.is_finite() {
        let omega = std::f64::consts::TAU / period;
        omega * omega / g
    } else {
        0.0
    };
    let irregular = kind == 2 || kind == 3;
    let method = RADIATION.iter().position(|r| *r == hp0.radiation).unwrap_or(0) as i32;
    cx.sim.tdpf_set_radiation(method, hp0.rad_trunc).map_err(|e| format!("{}: {e}", comps[0].name))?;
    cx.log.push(format!(
        "hydrodynamics: {} body(ies), file {}, {} waves, step {} s",
        bodies.len(),
        path.display(),
        wave.to_lowercase(),
        crate::model::fmt_num(dt)
    ));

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

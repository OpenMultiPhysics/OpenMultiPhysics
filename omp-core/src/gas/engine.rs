//! Engine control of the gas network: throttle bodies, fuel injectors (port with wall film, or
//! direct), spark plugs (spark-ignition combustion with ignition delay, mixture- and speed-dependent
//! burn duration, misfire and knock), and the engine control unit (drive-by-wire throttle with idle
//! speed control, speed-density fueling with closed-loop λ, rev limiter, deceleration fuel cut-off,
//! spark advance tables).

use super::net::{Comb, FlowKind, NodeRef, Runtime};
use super::rotary::RotaryRotor;
use crate::model::FnSpec;
use std::f64::consts::PI;

/// Engine element targeted by a fuel injector or spark plug.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineTarget {
    Cyl(usize),
    Rotor(usize),
}

/// Throttle body state.
#[derive(Clone, Debug)]
pub struct Throttle {
    pub d: f64,
    pub theta0: f64,
    pub bypass: f64,
    /// position over time [%] (None: the ECU command)
    pub pos: Option<FnSpec>,
    pub tau: f64,
    /// commanded and actual position (0..1)
    pub cmd: f64,
    pub frac: f64,
}

impl Throttle {
    /// Plate angle [deg] from the closed position θ₀ (0 → θ₀, 1 → 90°).
    pub fn angle(&self) -> f64 {
        self.theta0 + self.frac.clamp(0.0, 1.0) * (90.0 - self.theta0)
    }
    /// Geometric flow area of the tilted plate and the bypass.
    pub fn area(&self) -> f64 {
        let a0 = 0.25 * PI * self.d * self.d;
        let (th, th0) = (self.angle().to_radians(), self.theta0.to_radians());
        a0 * (1.0 - th.cos() / th0.cos()).clamp(0.0, 1.0) + self.bypass
    }
}

/// Fuel injector state.
#[derive(Clone, Debug)]
pub struct Injector {
    pub target: EngineTarget,
    pub y: Vec<f64>,
    pub h: f64,
    /// static flow [kg/s]
    pub rate: f64,
    /// fuel mass per cycle [kg] and end of injection [cycle deg] (set by the ECU when wired)
    pub mass: f64,
    pub eoi: f64,
    pub direct: bool,
    pub film_x: f64,
    pub film_tau: f64,
    /// fuel on the port wall [kg]
    pub film: f64,
    /// fuel injected in the step (mean rate) and delivered to the gas (spray + film evaporation)
    pub inj_rate: f64,
    pub delivered: f64,
    /// latched pulse of the current cycle: (start, end) cycle angle and mass
    pub pulse: Option<(f64, f64, f64)>,
    /// ready to open in the next injection window
    pub armed: bool,
    /// fuel mass injected for the coming intake stroke
    pub latched: f64,
    pub cut: bool,
    pub ecu: Option<usize>,
    /// mass flow set by a coupled liquid injector (hyd_injector) [kg/s]; overrides the pulse schedule
    pub ext: Option<f64>,
}

/// Spark plug and spark-ignition combustion state of a cylinder.
#[derive(Clone, Debug)]
pub struct Spark {
    /// advance before firing TDC [deg] (from the ECU when wired)
    pub advance: f64,
    pub delay_ms: f64,
    pub cut: bool,
    /// combustion of the current cycle: start and duration [cycle deg]
    pub soc: Option<f64>,
    pub dur: f64,
    /// cycle degrees since the last spark (flash in the Flow view)
    pub since: f64,
    pub misfires: usize,
    /// knock: Livengood–Wu integral of the current cycle, its value at the end of the last
    /// combustion, the angle where it reached 1 in the last cycle
    pub knock: f64,
    pub knock_last: f64,
    pub knock_onset: Option<f64>,
    pub knock_onset_last: Option<f64>,
    pub octane: f64,
    pub ecu: Option<usize>,
    pub phi_charge: f64,
}

/// Time constant [s] of the speed filter whose derivative is the engine acceleration used by the idle
/// control and the fuel cut-off (the cylinders' speed pulsates within a cycle).
const RATE_TAU: f64 = 0.08;
/// Lead time [s] of the idle proportional action (about the intake manifold filling time constant).
const IDLE_LEAD: f64 = 0.3;
/// Delay [s] from the return of the fuel to the first torque (injection, wall film, intake stroke,
/// power stroke): the fuel cut ends this long before the speed reaches its re-entry level.
const FUEL_LEAD: f64 = 0.3;
/// Closed-loop λ trim after a fuel cut: always frozen for `CL_HOLD` s, then up to `CL_FLUSH` s more
/// while the sensor still reads the air flushed through the exhaust (λ above `CL_LEAN`).
const CL_HOLD: f64 = 0.4;
const CL_FLUSH: f64 = 1.6;
const CL_LEAN: f64 = 1.1;

/// Engine control unit.
#[derive(Clone, Debug)]
pub struct Ecu {
    pub comp: String,
    pub map: Option<NodeRef>,
    pub lambda: Option<NodeRef>,
    pub pedal: FnSpec,
    pub idle_rpm: f64,
    pub idle_base: f64,
    pub accel_enrich: f64,
    /// rate of the averaged MAP [Pa/s]
    pub map_rate: f64,
    /// timer of the closed-loop hold: set to `CL_HOLD + CL_FLUSH` [s] during a fuel cut and counted down
    /// after it; the loop resumes below `CL_FLUSH` once the sensor no longer reads the flushed air
    pub cl_hold: f64,
    pub map_slow: f64,
    pub idle_kp: f64,
    pub idle_ki: f64,
    pub thr_min: f64,
    pub rev_limit: f64,
    pub phi_target: f64,
    pub ve: FnSpec,
    pub ve_load: f64,
    pub eoi: f64,
    pub closed_loop: bool,
    pub cl_gain: f64,
    pub cl_start: f64,
    pub dfco: bool,
    /// inverse wall-film model of the port injectors (transient fueling)
    pub film_comp: bool,
    /// constant advance, or the speed table with the load correction
    pub adv_const: Option<f64>,
    pub adv_table: FnSpec,
    pub adv_load: f64,
    pub adv_offset: f64,
    pub p_amb: f64,
    /// stoichiometric fuel / air mass ratio of the injected fuel
    pub fa_stoich: f64,
    /// displacement per cylinder [m³]
    pub vd: f64,
    pub throttles: Vec<usize>,
    pub injectors: Vec<usize>,
    pub cyls: Vec<usize>,
    pub rotors: Vec<usize>,
    // state
    pub idle_i: f64,
    /// speed filtered with `RATE_TAU` [rpm] (0: not started)
    pub rpm_lp: f64,
    pub trim: f64,
    pub rev_cut: bool,
    pub decel_cut: bool,
    // reported
    pub rpm: f64,
    pub map_p: f64,
    pub map_t: f64,
    pub lambda_meas: f64,
    pub throttle_cmd: f64,
    pub advance: f64,
    pub fuel_mass: f64,
    pub pulse_ms: f64,
    pub pedal_now: f64,
}

/// Laminar flame speed relative to its peak (methane / propane / gasoline-like shape).
pub fn flame_factor(phi: f64) -> f64 {
    (1.0 - 2.1 * (phi - 1.08).powi(2)).max(0.08)
}

impl Runtime {
    /// ECU sampling and actuator dynamics at the start of a study step of length `dt`.
    pub(super) fn engine_control(&mut self, t: f64, dt: f64) {
        for ei in 0..self.ecus.len() {
            // engine speed from the cylinders and rotary rotors (zero heap allocation)
            let (mut w_sum, mut w_cnt) = (0.0, 0usize);
            for &c in &self.ecus[ei].cyls {
                if let Some(cy) = self.cyls.get(c) {
                    w_sum += cy.omega.abs();
                    w_cnt += 1;
                }
            }
            for &r in &self.ecus[ei].rotors {
                if let Some(rr) = self.rotors.get(r) {
                    w_sum += rr.omega.abs();
                    w_cnt += 1;
                }
            }
            let rpm = if w_cnt == 0 { 0.0 } else { w_sum / w_cnt as f64 * 30.0 / PI };
            let (map_raw, map_t, r_gas) = match self.ecus[ei].map {
                Some(n) => {
                    let u = self.up(n);
                    (u.p, u.p / (u.rho * u.r).max(1e-12), u.r)
                }
                None => (self.ecus[ei].p_amb, 300.0, 287.0),
            };
            // MAP averaged over about half an engine firing cycle (120/rpm for 4-stroke piston, 60/rpm for rotary)
            let is_rotary = !self.ecus[ei].rotors.is_empty() && self.ecus[ei].cyls.is_empty();
            let cyc = if rpm > 50.0 { if is_rotary { 60.0 / rpm } else { 120.0 / rpm } } else { 0.0 };
            let lp = |prev: f64, tau: f64| {
                if tau > 0.0 && prev > 0.0 { prev + (1.0 - (-dt / tau).exp()) * (map_raw - prev) } else { map_raw }
            };
            let map_p = lp(self.ecus[ei].map_p, 0.5 * cyc);
            // a cycle-averaged MAP detects load transients (the intake pulsates within a cycle)
            let map_slow = lp(self.ecus[ei].map_slow, cyc);
            let lambda_meas = self.ecus[ei].lambda.map(|n| {
                let phi = self.phi_of(self.y_of(n));
                if phi > 1e-6 { 1.0 / phi } else { f64::INFINITY }
            });
            let pedal = self.ecus[ei].pedal.eval(t).clamp(0.0, 100.0);
            let (throttle_cmd, cut, fuel_mass, eoi, film_comp, advance, n_thr, n_inj, n_cyl, n_rot) = {
                let e = &mut self.ecus[ei];
                // ---- throttle: drive-by-wire with idle speed control
                let idle = pedal < 1.0;
                let lp0 = if e.rpm_lp > 0.0 { e.rpm_lp } else { rpm };
                let accel = (rpm - lp0) / RATE_TAU;
                e.rpm_lp = lp0 + (1.0 - (-dt / RATE_TAU).exp()) * (rpm - lp0);
                let err = e.idle_rpm - rpm;
                let (lo, hi) = (e.thr_min.min(30.0), 30.0);
                let idle_cmd = if idle {
                    let u = e.idle_base + e.idle_kp * (err - IDLE_LEAD * accel) + e.idle_i;
                    let saturated = (u >= hi && err > 0.0) || (u <= lo && err < 0.0);
                    if !saturated && !e.decel_cut && !e.rev_cut {
                        e.idle_i =
                            (e.idle_i + e.idle_ki * err * dt).clamp(-e.idle_base.max(0.0), hi - e.idle_base.min(hi));
                    }
                    (e.idle_base + e.idle_kp * (err - IDLE_LEAD * accel) + e.idle_i).clamp(lo, hi)
                } else {
                    0.0
                };
                e.throttle_cmd = (pedal + idle_cmd).clamp(e.thr_min, 100.0);
                // ---- fuel cuts
                if rpm > e.rev_limit {
                    e.rev_cut = true;
                } else if rpm < e.rev_limit - 200.0 {
                    e.rev_cut = false;
                }
                let decel = (-accel).max(0.0);
                let resume = (e.idle_rpm + 200.0 + FUEL_LEAD * decel).min(e.idle_rpm + 1000.0);
                if e.dfco && idle && rpm > e.idle_rpm + 1200.0 {
                    e.decel_cut = true;
                } else if !idle || rpm < resume {
                    e.decel_cut = false;
                }
                // ---- speed-density fueling with closed-loop λ trim
                e.map_rate = if dt > 0.0 && e.map_slow > 0.0 { (map_slow - e.map_slow) / dt } else { 0.0 };
                e.map_slow = map_slow;
                if e.rev_cut || e.decel_cut {
                    e.cl_hold = CL_HOLD + CL_FLUSH;
                } else {
                    e.cl_hold = (e.cl_hold - dt).max(0.0);
                }
                let burned = lambda_meas.is_none_or(|l| l < CL_LEAN);
                let flush = e.cl_hold > CL_FLUSH || (e.cl_hold > 0.0 && !burned);
                let steady = e.map_rate.abs() < 0.5e5 && !flush;
                if let (true, Some(lm)) =
                    (e.closed_loop && t >= e.cl_start && !e.rev_cut && !e.decel_cut && steady, lambda_meas)
                    && lm.is_finite()
                {
                    let phi_meas = 1.0 / lm;
                    e.trim = (e.trim + e.cl_gain * dt * (e.phi_target - phi_meas) / e.phi_target.max(1e-3))
                        .clamp(-0.25, 0.25);
                }
                let ve = e.ve.eval(rpm).clamp(0.0, 1.5)
                    * (1.0 - e.ve_load * (1.0 - map_p / e.p_amb).clamp(0.0, 1.0)).max(0.05);
                let m_air = ve * map_p * e.vd / (r_gas * map_t).max(1e-6);
                let enrich = 1.0 + (e.accel_enrich * e.map_rate.max(0.0) / 1e5).min(0.6);
                e.fuel_mass = if e.rev_cut || e.decel_cut {
                    0.0
                } else {
                    m_air * e.fa_stoich * e.phi_target * (1.0 + e.trim) * enrich
                };
                // ---- ignition
                let load = (map_p / e.p_amb).clamp(0.0, 1.2);
                e.advance = e.adv_offset
                    + match e.adv_const {
                        Some(a) => a,
                        None => e.adv_table.eval(rpm) + e.adv_load * (1.0 - load).max(0.0),
                    };
                e.rpm = rpm;
                e.map_p = map_p;
                e.map_t = map_t;
                e.lambda_meas = lambda_meas.unwrap_or(f64::NAN);
                e.pedal_now = pedal;
                (
                    e.throttle_cmd,
                    e.rev_cut || e.decel_cut,
                    e.fuel_mass,
                    e.eoi,
                    e.film_comp,
                    e.advance,
                    e.throttles.len(),
                    e.injectors.len(),
                    e.cyls.len(),
                    e.rotors.len(),
                )
            };
            // ---- commands to the actuators (indexed in place without cloning Vecs or Ecu)
            for ti in 0..n_thr {
                let fi = self.ecus[ei].throttles[ti];
                if let FlowKind::Throttle(th) = &mut self.flows[fi].kind {
                    th.cmd = throttle_cmd / 100.0;
                }
            }
            let mut rate = 0.0;
            for ii in 0..n_inj {
                let fi = self.ecus[ei].injectors[ii];
                let (w, period) = {
                    let FlowKind::FuelInj(inj) = &self.flows[fi].kind else { continue };
                    match inj.target {
                        EngineTarget::Cyl(ci) => {
                            let c = &self.cyls[ci];
                            (c.omega.abs().max(1e-3), c.period.to_radians())
                        }
                        EngineTarget::Rotor(ri) => {
                            let r = &self.rotors[ri];
                            (r.omega.abs().max(1e-3), 2.0 * PI)
                        }
                    }
                };
                if let FlowKind::FuelInj(inj) = &mut self.flows[fi].kind {
                    let mass = if film_comp && !inj.direct && inj.film_tau > 0.0 && !cut {
                        let t_cyc = period / w;
                        let x = inj.film_x.clamp(0.0, 0.9);
                        ((fuel_mass - inj.film / inj.film_tau * t_cyc) / (1.0 - x)).max(0.0)
                    } else {
                        fuel_mass
                    };
                    inj.mass = mass;
                    inj.eoi = eoi;
                    inj.cut = cut || mass <= 0.0;
                    rate = inj.rate;
                }
            }
            self.ecus[ei].pulse_ms = if rate > 0.0 { fuel_mass / rate * 1e3 } else { 0.0 };
            for k in 0..n_cyl {
                let ci = self.ecus[ei].cyls[k];
                if let Some(sp) = self.cyls[ci].spark.as_mut().filter(|s| s.ecu == Some(ei)) {
                    sp.advance = advance;
                    sp.cut = cut;
                }
            }
            for k in 0..n_rot {
                let ri = self.ecus[ei].rotors[k];
                if let Some(sp) = self.rotors[ri].spark.as_mut().filter(|s| s.ecu == Some(ei)) {
                    sp.advance = advance;
                    sp.cut = cut;
                }
            }
        }
        // throttle actuators (first order) and position schedules
        for f in self.flows.iter_mut() {
            if let FlowKind::Throttle(th) = &mut f.kind {
                if let Some(p) = &th.pos {
                    th.cmd = (p.eval(t) / 100.0).clamp(0.0, 1.0);
                }
                let a = if th.tau > 0.0 { 1.0 - (-dt / th.tau).exp() } else { 1.0 };
                th.frac += a * (th.cmd - th.frac);
            }
        }
    }

    /// Injection of fuel injector `fi` at time `t` (rate evaluation).
    pub(super) fn injector_rate(&mut self, fi: usize, _t: f64) {
        let FlowKind::FuelInj(inj) = &self.flows[fi].kind else { return };
        let (phi, period, vol_direct) = match inj.target {
            EngineTarget::Cyl(ci) => {
                let c = &self.cyls[ci];
                (c.cycle_deg(c.theta), c.period, c.vol)
            }
            EngineTarget::Rotor(ri) => {
                let r = &self.rotors[ri];
                let phi = RotaryRotor::cycle_deg_360(r.theta + r.phase);
                let j_comp = (0..3)
                    .find(|&j| {
                        let aj = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                        (-180.0..180.0).contains(&aj)
                    })
                    .unwrap_or(0);
                (phi, 360.0, r.vols[j_comp])
            }
        };
        // pulse: start = eoi − pulse width (in crank degrees)
        let open = match inj.pulse {
            Some((s, e, _)) => {
                let dur = (e - s).rem_euclid(period);
                (phi - s).rem_euclid(period) < dur
            }
            None => false,
        };
        let spray = match inj.ext {
            Some(r) => r.max(0.0),
            None => {
                if open {
                    inj.rate
                } else {
                    0.0
                }
            }
        };
        let film_evap = if inj.direct || inj.film_tau <= 0.0 { 0.0 } else { inj.film / inj.film_tau };
        let x = if inj.direct { 0.0 } else { inj.film_x.clamp(0.0, 1.0) };
        let to_gas = (1.0 - x) * spray + film_evap;
        let (h, direct) = (inj.h, inj.direct);
        let node = if direct { NodeRef::Vol(vol_direct) } else { self.flows[fi].a };
        let ns = self.ns;
        if to_gas > 0.0 {
            if self.fy_buf.len() != ns {
                self.fy_buf.resize(ns, 0.0);
            }
            if let FlowKind::FuelInj(inj) = &self.flows[fi].kind {
                self.fy_buf.copy_from_slice(&inj.y);
            }
            Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, node, to_gas, h, &self.fy_buf);
        }
        self.flows[fi].mdot = to_gas;
        if let FlowKind::FuelInj(inj) = &mut self.flows[fi].kind {
            inj.inj_rate = spray;
            inj.delivered = to_gas;
        }
    }

    /// End of a study step: injector pulses and wall films, spark events and knock.
    pub(super) fn engine_end_step(&mut self, dt: f64) {
        for fi in 0..self.flows.len() {
            let FlowKind::FuelInj(inj) = &self.flows[fi].kind else { continue };
            let (phi, w, period, ivc) = match inj.target {
                EngineTarget::Cyl(ci) => {
                    let c = &self.cyls[ci];
                    (c.cycle_deg(c.theta), c.omega.abs().max(1e-6).to_degrees(), c.period, c.valves[0].close)
                }
                EngineTarget::Rotor(ri) => {
                    let r = &self.rotors[ri];
                    let ivc = (r.ports[0].close + 180.0).rem_euclid(360.0) - 180.0;
                    (RotaryRotor::cycle_deg_360(r.theta + r.phase), r.omega.abs().max(1e-6).to_degrees(), 360.0, ivc)
                }
            };
            let FlowKind::FuelInj(inj) = &mut self.flows[fi].kind else { continue };
            // wall film: X of the spray lands, the film evaporates with τ
            if !inj.direct && inj.film_tau > 0.0 {
                let x = inj.film_x.clamp(0.0, 1.0);
                inj.film = (inj.film + dt * (x * inj.inj_rate - inj.film / inj.film_tau)).max(0.0);
            }
            // latch the next pulse once its start angle is passed (mass and timing of this cycle)
            let mass = if inj.cut { 0.0 } else { inj.mass.max(0.0) };
            let dur = (mass / inj.rate.max(1e-12) * w).min(0.95 * period);
            let start = inj.eoi - dur;
            // the latched pulse ends at its end angle
            if let Some((s, e, _)) = inj.pulse
                && (phi - s).rem_euclid(period) >= (e - s).rem_euclid(period)
            {
                inj.pulse = None;
            }
            // the window [start, eoi) moves with the commanded mass: re-arm outside of it, open on
            // the first step inside (a crossing test would miss cycles when the start jumps back)
            if inj.pulse.is_none() {
                let in_window = dur > 0.0 && (phi - start).rem_euclid(period) < (inj.eoi - start).rem_euclid(period);
                if !in_window {
                    inj.armed = true;
                } else if inj.armed && mass > 0.0 {
                    inj.pulse = Some((start, inj.eoi, mass));
                    inj.armed = false;
                    inj.latched = mass;
                }
            }
            // asynchronous tip-in pulse (port injection): the command rose after this cycle's
            // pulse, before the intake valve closes: inject the difference now
            if inj.pulse.is_none() && !inj.direct && !inj.cut && inj.latched > 0.0 && mass > 1.15 * inj.latched {
                let in_intake = (phi - inj.eoi).rem_euclid(period) < (ivc - 20.0 - inj.eoi).rem_euclid(period);
                if in_intake {
                    let extra = mass - inj.latched;
                    let d = (extra / inj.rate.max(1e-12) * w).min(0.5 * period);
                    inj.pulse = Some((phi, phi + d, extra));
                    inj.latched = mass;
                }
            }
        }
        // spark plugs: degrees since the spark, knock integral of the unburned gas
        for ci in 0..self.cyls.len() {
            let Some(sp) = &self.cyls[ci].spark else { continue };
            let _ = sp;
            let c = &self.cyls[ci];
            let w = c.omega.abs().to_degrees();
            let v = &self.vols[c.vol];
            let (p, burning, xb, ivc) = (v.p, c.burning, c.xb, c.ivc);
            let phi_now = c.cycle_deg(c.theta);
            let gamma = v.mix.map(|m| m.gamma(v.t)).unwrap_or(1.33).clamp(1.2, 1.4);
            let sp = self.cyls[ci].spark.as_mut().unwrap();
            sp.since += w * dt;
            if burning
                && xb < 0.98
                && let Some((p1, _, t1)) = ivc
            {
                // unburned gas compressed isentropically from IVC; Douaud–Eyzat delay [s]
                let tu = t1 * (p / p1.max(1.0)).powf((gamma - 1.0) / gamma);
                let tau = 17.68e-3
                    * (sp.octane / 100.0).powf(3.402)
                    * (p / 101325.0).max(1e-3).powf(-1.7)
                    * (3800.0 / tu).exp();
                sp.knock += dt / tau.max(1e-12);
                if sp.knock >= 1.0 && sp.knock_onset.is_none() {
                    sp.knock_onset = Some(phi_now);
                }
            }
        }
        // rotary rotors: degrees since spark, knock integral of the currently burning chamber
        for ri in 0..self.rotors.len() {
            if self.rotors[ri].spark.is_none() {
                continue;
            }
            let r = &self.rotors[ri];
            let w = r.omega.abs().to_degrees();
            let mut active_k: Option<(f64, f64, f64, f64, f64, f64)> = None;
            for j in 0..3 {
                let ch = &r.ch[j];
                if ch.burning
                    && ch.xb < 0.98
                    && let Some((p1, _, t1)) = ch.ivc
                {
                    let v = &self.vols[ch.vol];
                    let gamma = v.mix.map(|m| m.gamma(v.t)).unwrap_or(1.33).clamp(1.2, 1.4);
                    let alpha_now = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                    active_k = Some((v.p, p1, t1, gamma, alpha_now, 0.0));
                    break;
                }
            }
            let sp = self.rotors[ri].spark.as_mut().unwrap();
            sp.since += w * dt;
            if let Some((p, p1, t1, gamma, alpha_now, _)) = active_k {
                let tu = t1 * (p / p1.max(1.0)).powf((gamma - 1.0) / gamma);
                let tau = 17.68e-3
                    * (sp.octane / 100.0).powf(3.402)
                    * (p / 101325.0).max(1e-3).powf(-1.7)
                    * (3800.0 / tu).exp();
                sp.knock += dt / tau.max(1e-12);
                if sp.knock >= 1.0 && sp.knock_onset.is_none() {
                    sp.knock_onset = Some(alpha_now);
                }
            }
        }
    }

    /// Spark events of spark-ignition cylinders and rotary rotors (called before the Wiebe burn of
    /// the step): latches the start and the duration of combustion of the cycle, or a misfire.
    pub(super) fn spark_events(&mut self) {
        for ci in 0..self.cyls.len() {
            if self.cyls[ci].spark.is_none() {
                continue;
            }
            let c = &self.cyls[ci];
            let (phi0, phi1, period) = (c.phi_prev, c.cycle_deg(c.theta), c.period);
            let sp = c.spark.as_ref().unwrap();
            let at = -sp.advance;
            if !super::net::crossed(phi0, phi1, at, period) {
                continue;
            }
            let v = &self.vols[c.vol];
            let phi_mix = self.phi_of(&v.y);
            let fuel: f64 = self.chem.fuel_species().iter().map(|k| v.y[*k]).sum();
            let rpm = c.omega.abs() * 30.0 / PI;
            let (dur0, delay_ms) = (
                match c.comb {
                    super::net::Comb::Spark { dur0, .. } => dur0,
                    _ => 45.0,
                },
                sp.delay_ms,
            );
            let w_deg = c.omega.abs().to_degrees();
            let sp = self.cyls[ci].spark.as_mut().unwrap();
            sp.since = 0.0;
            sp.phi_charge = phi_mix;
            // a new cycle of the knock integral
            sp.knock_last = sp.knock;
            sp.knock_onset_last = sp.knock_onset;
            sp.knock = 0.0;
            sp.knock_onset = None;
            if sp.cut || fuel < 1e-6 || !(0.5..=1.7).contains(&phi_mix) {
                sp.soc = None;
                if !sp.cut && fuel >= 1e-6 {
                    sp.misfires += 1;
                }
                continue;
            }
            let s = flame_factor(phi_mix);
            let delay = delay_ms * 1e-3 * w_deg / s.sqrt();
            sp.soc = Some(at + delay);
            sp.dur = dur0 / s.powf(0.6) * (rpm.max(300.0) / 3000.0).powf(0.25);
        }
        for ri in 0..self.rotors.len() {
            if self.rotors[ri].spark.is_none() {
                continue;
            }
            for j in 0..3 {
                let r = &self.rotors[ri];
                let alpha0 = r.ch[j].alpha_prev;
                let alpha1 = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                let sp = r.spark.as_ref().unwrap();
                let at = -sp.advance;
                if !super::net::crossed(alpha0, alpha1, at, 1080.0) {
                    continue;
                }
                let v = &self.vols[r.ch[j].vol];
                let phi_mix = self.phi_of(&v.y);
                let fuel: f64 = self.chem.fuel_species().iter().map(|k| v.y[*k]).sum();
                let rpm = r.omega.abs() * 30.0 / PI;
                let (dur0, delay_ms, split) = (
                    match r.comb {
                        Comb::Spark { dur0, .. } => dur0,
                        _ => 68.0,
                    },
                    sp.delay_ms,
                    r.spark_split_deg,
                );
                let w_deg = r.omega.abs().to_degrees();
                let r_mut = &mut self.rotors[ri];
                let sp = r_mut.spark.as_mut().unwrap();
                sp.since = 0.0;
                sp.phi_charge = phi_mix;
                sp.knock_last = sp.knock;
                sp.knock_onset_last = sp.knock_onset;
                sp.knock = 0.0;
                sp.knock_onset = None;
                if sp.cut || fuel < 1e-6 || !(0.5..=1.7).contains(&phi_mix) {
                    sp.soc = None;
                    r_mut.ch[j].soc_l = None;
                    r_mut.ch[j].soc_t = None;
                    if !sp.cut && fuel >= 1e-6 {
                        sp.misfires += 1;
                    }
                    continue;
                }
                let s = flame_factor(phi_mix);
                let delay = delay_ms * 1e-3 * w_deg / s.sqrt();
                let dur = dur0 / s.powf(0.6) * (rpm.max(300.0) / 3000.0).powf(0.25);
                let soc_l = at + delay;
                sp.soc = Some(soc_l);
                sp.dur = dur;
                r_mut.ch[j].soc_l = Some(soc_l);
                r_mut.ch[j].soc_t = Some(soc_l + split);
                r_mut.ch[j].dur_burn = dur;
            }
        }
    }
}

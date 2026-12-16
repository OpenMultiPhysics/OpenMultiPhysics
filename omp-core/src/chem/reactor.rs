//! Reactor Time History (`chem_reactor`): a closed zero-dimensional reactor with the detailed kinetics of a Cantera
//! mechanism, adiabatic or with a wall.
//!
//! Governing equations of the gas (mass `m = ρ·V` is fixed, `Q` is the heat flow through the wall into the gas):
//!   constant volume:    m·du/dt = Q,   dρ/dt = 0
//!   constant pressure:  m·dh/dt = Q,   dp/dt = 0
//!   species:            dY_k/dt = ω_k·W_k / ρ
//! with the wall heat flow `Q = h·A·(T_wall − T)` [W] (`h·A` in W/K). Chemistry does not add to `u` or `h` (the heat
//! it releases is the drop of the chemical enthalpy at constant `h`), so the wall is the only energy source and
//! the mean wall heat flow of a step follows exactly from the change of the specific energy of the gas,
//! `Q̄ = m·Δe/Δt`. That is what the thermal network receives: heat that leaves the gas is the heat that enters the node.
//!
//! Three runs:
//! * adiabatic: Cantera integrates the reactor over the output times (the original reactor time history);
//! * a fixed wall temperature: the same, stepped from output time to output time with `T_wall` constant over
//!   every step (exact for a constant wall temperature);
//! * the `heat` interface wired to a node of the lumped thermal network (Transient study): the reactor is stepped with
//!   the study step before every step of the network; the node temperature is the wall temperature of the step, the
//!   mean wall heat flow of the step enters the node implicitly in the node temperature, and the energy the linearized
//!   exchange left over is carried to the next step (the same coupling as the heat interface of `gas_volume`, see
//!   `gas/link.rs`), so the exchanged energy is conserved.
//! Units: SI in the model, pressure in Pa, heat release rate per unit volume [W/m³].
//!
//! Reaction paths: at a few instants of the run (the ignition, the peak of the heat release, the end) the net flux of
//! each element between species is computed from the net rates of the reactions by Cantera's ReactionPathDiagram
//! and stored as [`PathGraph`]s for the Pathways panel of the chemistry view.

use super::study::{Ctx, Mixture, grid, metric, mixture, species};
use super::*;
use crate::assemble::{self, Built};
use crate::gas::cantera::Gas;
use crate::model::StudyKind;
use crate::params::P;
use crate::result::ChannelMeta;
use crate::run::CaseResult;
use std::collections::HashMap;

/// Largest number of edges kept per reaction-path graph.
const PATH_EDGES: usize = 150;
/// Edges below this fraction of the largest flux of a graph are dropped.
const PATH_MIN_REL: f64 = 1e-4;
/// Elements drawn (in this order) when the mixture has them.
const PATH_ELEMENTS: [&str; 4] = ["C", "H", "O", "N"];

/// Whether the 'heat' interface of component `id` is wired.
pub(super) fn heat_wired(project: &Project, id: u32) -> bool {
    project
        .connections
        .iter()
        .any(|k| (k.a.comp == id && k.a.interface == "heat") || (k.b.comp == id && k.b.interface == "heat"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReactorKind {
    ConstantVolume,
    ConstantPressure,
    PsrSteady,
    ShockTube,
}

pub(super) struct Reactor {
    name: String,
    pub(super) m: Mixture,
    pub(super) mode: ReactorKind,
    t_end: f64,
    pub(super) n: usize,
    sp: Vec<(String, usize)>,
    /// volume at the start [m³]
    pub(super) volume: f64,
    /// steady PSR residence time [s]
    tau_res: f64,
    /// steady PSR heat loss leaving gas [W]
    q_loss: f64,
    /// wall conductance h·A [W/K] when the wall exchanges heat with a fixed temperature (0: adiabatic)
    ua_fixed: f64,
    /// wall conductance h·A [W/K] when the heat interface is wired (the wall then always exchanges heat)
    pub(super) ua_wired: f64,
    /// wall temperature with the heat interface open [K]
    t_wall: f64,
    /// evaluate reaction rates of progress (ROP)
    compute_rop: bool,
    /// evaluate CVODES normalized sensitivities
    compute_sensitivity: bool,
    /// optional target species for sensitivity ranking
    sens_species: Option<(String, usize)>,
}

/// Time history of a reactor: the state at every output time, and the wall.
struct History {
    time: Vec<f64>,
    t: Vec<f64>,
    p: Vec<f64>,
    rho: Vec<f64>,
    y: Vec<Vec<f64>>,
    /// mass of the contents [kg] (needed to turn the wall heat flow into one per volume); 0: no wall
    mass: f64,
    /// mean wall heat flow into the gas over the interval that ends at each output [W]; the first entry repeats the
    /// second. Empty: adiabatic
    q: Vec<f64>,
    /// wall temperature at each output [K]; empty: adiabatic
    t_wall: Vec<f64>,
}

impl History {
    fn new(mass: f64) -> History {
        History { time: vec![], t: vec![], p: vec![], rho: vec![], y: vec![], mass, q: vec![], t_wall: vec![] }
    }

    fn push(&mut self, time: f64, r: &WallReactor, q: f64, t_wall: f64) {
        self.time.push(time);
        self.t.push(r.t);
        self.p.push(r.p);
        self.rho.push(r.rho);
        self.y.push(r.y.clone());
        self.q.push(q);
        self.t_wall.push(t_wall);
    }

    /// The first interval has no heat flow yet: repeat the one of the second output.
    fn close(&mut self) {
        if self.q.len() >= 2 {
            self.q[0] = self.q[1];
        } else if let Some(q) = self.q.first_mut() {
            *q = 0.0;
        }
    }

    fn has_wall(&self) -> bool {
        !self.q.is_empty()
    }

    /// Wall heat flow at output `i`: the mean of the intervals before and after it.
    fn q_at(&self, i: usize) -> f64 {
        let n = self.q.len();
        if n < 2 {
            return self.q.first().copied().unwrap_or(0.0);
        }
        if i == 0 {
            self.q[1]
        } else if i + 1 >= n {
            self.q[n - 1]
        } else {
            0.5 * (self.q[i] + self.q[i + 1])
        }
    }
}

/// A closed reactor of fixed mass stepped in time with a wall of conductance `ua` [W/K] to a wall at a temperature
/// given at every step. The wall conductance is passed to Cantera per m³ of the gas at the start of the step.
struct WallReactor<'a> {
    gas: &'a mut Gas,
    constant_p: bool,
    t: f64,
    p: f64,
    rho: f64,
    y: Vec<f64>,
    /// mass of the contents [kg]
    mass: f64,
    /// wall conductance h·A [W/K]
    ua: f64,
    rtol: f64,
    atol: f64,
}

impl<'a> WallReactor<'a> {
    fn new(
        gas: &'a mut Gas,
        constant_p: bool,
        t: f64,
        p: f64,
        y: Vec<f64>,
        volume: f64,
        ua: f64,
        rtol: f64,
        atol: f64,
    ) -> Result<Self, String> {
        let rho = gas.props(t, p, &y)?.rho;
        Ok(WallReactor { gas, constant_p, t, p, rho, y, mass: rho * volume, ua, rtol, atol })
    }

    /// Advances the reactor by `dt` with the wall at `t_wall`; returns the mean heat flow into the gas over the step [W].
    fn step(&mut self, dt: f64, t_wall: f64) -> Result<f64, String> {
        // Cantera's reactor is 1 m³ at the start of the step: h·A per m³ of the gas now (V = m / ρ)
        let ua_per_volume = self.ua * self.rho / self.mass;
        let second = if self.constant_p { self.p } else { self.rho };
        let o = self.gas.reactor_step(
            self.constant_p,
            self.t,
            second,
            &mut self.y,
            dt,
            ua_per_volume,
            t_wall,
            self.rtol,
            self.atol,
        )?;
        self.t = o.t;
        self.p = o.p;
        self.rho = o.rho;
        Ok(self.mass * o.de / dt)
    }
}

impl Reactor {
    pub(super) fn is_closed(&self) -> bool {
        matches!(self.mode, ReactorKind::ConstantVolume | ReactorKind::ConstantPressure)
    }

    pub(super) fn parse(p: &P) -> Result<Self, String> {
        let name = p.comp.name.clone();
        let m = mixture(p)?;
        let mode = match p.choice("reactor").as_str() {
            R_CV => ReactorKind::ConstantVolume,
            R_PSR => ReactorKind::PsrSteady,
            R_SHOCK => ReactorKind::ShockTube,
            _ => ReactorKind::ConstantPressure,
        };
        let t_end = p.num("t_end")?;
        let n = p.int("n_out")?;
        if mode != ReactorKind::PsrSteady && (!(t_end > 0.0) || !(2..=100000).contains(&n)) {
            return Err(format!("{name}: the end time must be positive and the output points between 2 and 100000"));
        }
        let tau_res = p.num("tau_res")?;
        let q_loss = p.num("q_loss")?;
        if mode == ReactorKind::PsrSteady && !(tau_res > 0.0) {
            return Err(format!("{name}: the PSR residence time τ must be positive"));
        }
        let sp = species(&m.mech, &p.text("species"), &name)?;
        let volume = p.num("v")?;
        let (h, a, t_wall) = (p.num("h_wall")?, p.num("a_wall")?, p.num("T_wall")?);
        if !(volume > 0.0) {
            return Err(format!("{name}: the volume must be positive"));
        }
        if !(h >= 0.0) || !(a >= 0.0) {
            return Err(format!("{name}: the heat transfer coefficient and the wall area must not be negative"));
        }
        if !(t_wall > 0.0) {
            return Err(format!("{name}: the wall temperature must be positive"));
        }
        let compute_rop = p.boolean("compute_rop");
        let compute_sensitivity = p.boolean("compute_sensitivity") && mode != ReactorKind::PsrSteady;
        let sens_raw = p.text("sens_species");
        let sens_species = if compute_sensitivity && !sens_raw.trim().is_empty() {
            let tok = sens_raw.trim();
            let k = m
                .mech
                .index(tok)
                .ok_or_else(|| format!("{name}: sensitivity target species '{tok}' is not in the mechanism"))?;
            Some((m.mech.species[k].name.clone(), k))
        } else {
            None
        };
        let ua_wired = h * a;
        let ua_fixed = if matches!(mode, ReactorKind::ConstantVolume | ReactorKind::ConstantPressure)
            && p.choice("wall") == WALLS[1]
        {
            ua_wired
        } else {
            0.0
        };
        Ok(Reactor {
            name,
            mode,
            m,
            t_end,
            n: n.max(2) as usize,
            sp,
            volume,
            tau_res,
            q_loss,
            ua_fixed,
            ua_wired,
            t_wall,
            compute_rop,
            compute_sensitivity,
            sens_species,
        })
    }

    /// Stand-alone run: adiabatic, fixed wall temperature, steady PSR, or reflected-shock tube.
    pub(super) fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let name = self.name.clone();
        match self.mode {
            ReactorKind::PsrSteady => return self.run_psr(cx, res),
            ReactorKind::ShockTube => return self.run_shock_tube(cx, res),
            ReactorKind::ConstantVolume | ReactorKind::ConstantPressure => {}
        }
        let constant_p = self.mode == ReactorKind::ConstantPressure;
        let mut g = self.m.gas()?;
        self.m.cantera_species(&g)?;
        let y0 = self.m.y(self.m.phi)?;
        let times = grid(0.0, self.t_end, self.n, false);
        let h = if self.ua_fixed > 0.0 {
            cx.say(format!(
                "{name}: integrating the {} reactor with a wall at {} K (h·A = {} W/K) to {} s ({} output points) …",
                self.kind(),
                self.t_wall,
                self.ua_fixed,
                self.t_end,
                self.n
            ));
            self.fixed_wall_history(&mut g, &y0, &times, cx)?
        } else {
            cx.say(format!(
                "{name}: integrating {} reactor to {} s ({} output points) …",
                self.kind(),
                self.t_end,
                self.n
            ));
            let second = if constant_p { self.m.p } else { g.props(self.m.t, self.m.p, &y0)?.rho };
            let r = g
                .reactor(constant_p, self.m.t, second, &y0, &times, cx.set.rtol, cx.set.atol)
                .map_err(|e| format!("{name}: {e}"))?;
            History { time: times, t: r.t, p: r.p, rho: r.rho, y: r.y, mass: 0.0, q: vec![], t_wall: vec![] }
        };
        (cx.prog)(0.85);
        res.time = h.time.clone();
        let hrr = self.emit(res, &g, &h)?;
        cx.say(self.summary(&h));
        self.emit_diagnostics(&y0, &h, &hrr, None, cx, res)?;
        res.pathways.extend(self.pathways(&g, &y0, &h, &hrr, cx));
        (cx.prog)(1.0);
        Ok(())
    }

    /// Steady-state Perfectly Stirred Reactor (PSR) run.
    fn run_psr(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let name = self.name.clone();
        let kg = KineticsGas::new(&self.m.file, &self.m.phase).map_err(|e| format!("{name}: {e}"))?;
        self.m.cantera_kinetics_species(&kg)?;
        let y0 = self.m.y(self.m.phi)?;
        cx.say(format!(
            "{name}: solving steady PSR (τ = {:.3e} s, V = {:.3e} m³, Q_loss = {:.1} W) …",
            self.tau_res, self.volume, self.q_loss
        ));
        let psr = kg
            .psr_steady(self.m.t, self.m.p, &y0, self.tau_res, self.volume, self.q_loss)
            .map_err(|e| format!("{name}: {e}"))?;
        res.time = vec![0.0, self.tau_res];
        let add = |res: &mut CaseResult, n: &str, unit: &str, v: f64| {
            res.channels.push(ChannelMeta { comp: name.clone(), name: n.into(), unit: unit.into() });
            res.data.push(vec![v, v]);
        };
        add(res, "T", "K", psr.t_out);
        add(res, "p", "Pa", self.m.p);
        add(res, "rho", "kg/m³", psr.rho_out);
        let x_out = self.m.mech.y_to_x(&psr.y_out);
        for (s, k) in &self.sp {
            add(res, &format!("X_{s}"), "-", x_out[*k]);
        }
        for (s, k) in &self.sp {
            add(res, &format!("Y_{s}"), "-", psr.y_out[*k]);
        }
        add(res, "heat release rate", "W/m³", psr.hrr);
        metric(res, &name, "T_psr", psr.t_out, "K");
        metric(res, &name, "HRR_psr", psr.hrr, "W/m³");
        metric(res, &name, "m_dot", psr.mdot, "kg/s");
        metric(res, &name, "tau_res", psr.tau_res, "s");
        cx.say(format!(
            "{name}: steady PSR T = {:.1} K, HRR = {:.3e} W/m³, m_dot = {:.4e} kg/s",
            psr.t_out, psr.hrr, psr.mdot
        ));
        if self.compute_rop {
            let rop = kg.rop(psr.t_out, self.m.p, &psr.y_out).map_err(|e| format!("{name}: ROP failed: {e}"))?;
            emit_rop_metrics(&name, &rop, 5, cx, res);
        }
        (cx.prog)(1.0);
        Ok(())
    }

    /// Reflected-shock constant-volume shock-tube simulation run.
    fn run_shock_tube(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let name = self.name.clone();
        let kg = KineticsGas::new(&self.m.file, &self.m.phase).map_err(|e| format!("{name}: {e}"))?;
        self.m.cantera_kinetics_species(&kg)?;
        let g = self.m.gas()?;
        self.m.cantera_species(&g)?;
        let y0 = self.m.y(self.m.phi)?;
        let times = grid(0.0, self.t_end, self.n, false);
        cx.say(format!(
            "{name}: integrating reflected-shock tube (T5 = {:.1} K, p5 = {:.0} Pa) to {} s ({} output points) …",
            self.m.t, self.m.p, self.t_end, self.n
        ));
        let st = kg.shock_tube(self.m.t, self.m.p, &y0, self.t_end, &times).map_err(|e| format!("{name}: {e}"))?;
        let rho0 = g.props(self.m.t, self.m.p, &y0)?.rho;
        let h = History {
            time: st.t.clone(),
            t: st.temp.clone(),
            p: st.p.clone(),
            rho: vec![rho0; st.t.len()],
            y: st.y.clone(),
            mass: 0.0,
            q: vec![],
            t_wall: vec![],
        };
        (cx.prog)(0.85);
        res.time = h.time.clone();
        let hrr = self.emit(res, &g, &h)?;
        if let Some(tau) = st.tau_ign {
            metric(res, &name, "tau_ign (shock tube)", tau, "s");
            cx.say(format!("{name}: reflected-shock ignition delay τ_ign = {tau:.4e} s"));
        }
        cx.say(self.summary(&h));
        self.emit_diagnostics(&y0, &h, &hrr, st.tau_ign, cx, res)?;
        res.pathways.extend(self.pathways(&g, &y0, &h, &hrr, cx));
        (cx.prog)(1.0);
        Ok(())
    }

    fn kind(&self) -> &'static str {
        match self.mode {
            ReactorKind::ConstantPressure => "constant-pressure",
            ReactorKind::ConstantVolume => "constant-volume",
            ReactorKind::PsrSteady => "steady PSR",
            ReactorKind::ShockTube => "shock-tube",
        }
    }

    /// Optional ROP and CVODES kinetic sensitivity diagnostics appended to log and metrics.
    fn emit_diagnostics(
        &self,
        y0: &[f64],
        h: &History,
        hrr: &[f64],
        tau_override: Option<f64>,
        cx: &mut Ctx,
        res: &mut CaseResult,
    ) -> Result<(), String> {
        if !self.compute_rop && !self.compute_sensitivity {
            return Ok(());
        }
        let kg = KineticsGas::new(&self.m.file, &self.m.phase).map_err(|e| format!("{}: {e}", self.name))?;
        if self.compute_rop && !h.t.is_empty() {
            let idx = hrr
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, q)| q.is_finite() && *q > 0.0)
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(h.t.len() - 1);
            let rop = kg.rop(h.t[idx], h.p[idx], &h.y[idx]).map_err(|e| format!("{}: ROP failed: {e}", self.name))?;
            emit_rop_metrics(&self.name, &rop, 5, cx, res);
        }
        if self.compute_sensitivity && self.mode != ReactorKind::PsrSteady {
            let rmode = if self.mode == ReactorKind::ConstantPressure {
                ReactorMode::ConstantPressure
            } else {
                ReactorMode::ConstantVolume
            };
            let p_or_rho =
                if rmode == ReactorMode::ConstantPressure { self.m.p } else { kg.props(self.m.t, self.m.p, y0)?.rho };
            let t_eval = tau_override.filter(|t| *t > 0.0 && *t <= self.t_end).unwrap_or_else(|| {
                let (ti, rise) = ignition_time(&h.time, &h.t, self.m.t);
                if rise > 200.0 && ti.is_finite() && ti > 0.0 { ti } else { self.t_end }
            });
            let sens = kg
                .sensitivity(rmode, self.m.t, p_or_rho, y0, t_eval, self.sens_species.as_ref().map(|s| s.1))
                .map_err(|e| format!("{}: sensitivity failed: {e}", self.name))?;
            emit_sensitivity_metrics(&self.name, &sens, 5, cx, res);
        }
        Ok(())
    }

    /// Reactor with a wall at a fixed temperature, stepped from output time to output time.
    fn fixed_wall_history(&self, g: &mut Gas, y0: &[f64], times: &[f64], cx: &mut Ctx) -> Result<History, String> {
        let name = &self.name;
        let constant_p = self.mode == ReactorKind::ConstantPressure;
        let mut wr = WallReactor::new(
            g,
            constant_p,
            self.m.t,
            self.m.p,
            y0.to_vec(),
            self.volume,
            self.ua_fixed,
            cx.set.rtol,
            cx.set.atol,
        )
        .map_err(|e| format!("{name}: {e}"))?;
        let mut h = History::new(wr.mass);
        h.push(times[0], &wr, 0.0, self.t_wall);
        for i in 1..times.len() {
            cx.stop()?;
            let q = wr.step(times[i] - times[i - 1], self.t_wall).map_err(|e| format!("{name}: {e}"))?;
            h.push(times[i], &wr, q, self.t_wall);
            if i % 25 == 0 {
                (cx.prog)(0.9 * i as f32 / times.len() as f32);
            }
        }
        h.close();
        Ok(h)
    }

    /// Run with the 'heat' interface wired to a node of the lumped thermal network (Transient study): the reactor
    /// and the network are stepped together with the study step; see the module description for the coupling.
    pub(super) fn run_coupled(
        self,
        project: &Project,
        case: usize,
        id: u32,
        cx: &mut Ctx,
        res: &mut CaseResult,
    ) -> Result<(), String> {
        let name = self.name.clone();
        if !self.is_closed() {
            return Err(format!(
                "{name}: the 'heat' interface only couples closed constant-volume or constant-pressure reactors to a thermal network"
            ));
        }
        let constant_p = self.mode == ReactorKind::ConstantPressure;
        let st = &project.study;
        if st.kind != StudyKind::Transient {
            return Err(format!(
                "{name}: a reactor whose 'heat' interface is wired runs in the Transient study (the reactor is stepped together with the thermal network)"
            ));
        }
        let mut g = self.m.gas()?;
        self.m.cantera_species(&g)?;
        let y0 = self.m.y(self.m.phi)?;
        cx.say(format!(
            "{name}: coupling the {} reactor to the thermal network through its 'heat' interface (h·A = {} W/K) …",
            self.kind(),
            self.ua_wired
        ));
        let mut b = assemble::assemble(project, case)?;
        for l in std::mem::take(&mut b.log) {
            cx.say(l);
        }
        let ext = match b.thermal_mut() {
            Some(th) => th.ext_attach(id, "heat").map_err(|e| format!("{name}: {e}"))?,
            None => None,
        };
        let Some(ext) = ext else {
            return Err(format!("{name}: the 'heat' interface is not wired to a node of the thermal network"));
        };
        crate::control::label_units(&mut b, project);
        b.sim.set_solver(st.effective_solver().code());
        b.sim.set_integrator(st.integrator.code(), st.max_iters, st.integrator.newton_abs_tol(st.tol));
        b.sim.set_contact(st.stiff_contact, st.contact_model.code());
        // SAFETY: `cx.cancel` strictly outlives the local `b: Built`; `clear_cancel()` is called
        // on all exit paths below and `Sim::drop` also nulls the C++ cancel pointer.
        unsafe { b.sim.set_cancel_raw(Some(cx.cancel)) };
        let run_res = (|| -> Result<(), String> {
            // the network has no Chrono parts: a shaft keeps the Chrono clock running
            b.sim.shaft_add(1.0, 0.0, 0.0, false)?;
            b.sim.initialize()?;
            let metas: Vec<ChannelMeta> = b
                .channels
                .iter()
                .map(|c| ChannelMeta { comp: c.comp.clone(), name: c.name.clone(), unit: c.unit.clone() })
                .collect();
            let mut th_data: Vec<Vec<f64>> = vec![vec![]; metas.len()];

            let dt = st.dt.max(1e-9);
            let nsteps = (st.t_end / dt).ceil().max(1.0) as usize;
            let every = ((st.out_dt / dt).round() as usize).max(1);
            cx.say(format!(
                "{name}: time stepping dt = {} s, {nsteps} steps, a result every {every} step(s)",
                crate::model::fmt_num(dt)
            ));
            let mut wr = WallReactor::new(
                &mut g,
                constant_p,
                self.m.t,
                self.m.p,
                y0.clone(),
                self.volume,
                self.ua_wired,
                cx.set.rtol,
                cx.set.atol,
            )
            .map_err(|e| format!("{name}: {e}"))?;
            let mut h = History::new(wr.mass);
            let ext_temp = |b: &Built| b.thermal().map(|t| t.ext_temp(ext)).unwrap_or(293.15);
            sample(&mut b, &mut th_data);
            h.push(0.0, &wr, 0.0, ext_temp(&b));
            // what the node still owes the gas [J], the heat the gas received in the last step [W] and its length [s]
            let (mut debt, mut q_gas, mut dt_gas) = (0.0, 0.0, 0.0);
            let (mut q_acc, mut t_last) = (0.0, 0.0);
            for k in 1..=nsteps {
                cx.stop()?;
                // what the network took from the node in the step it just finished against what the gas received
                let tw = {
                    let th = b.thermal().ok_or("the thermal network is gone")?;
                    debt += (q_gas - th.ext_heat(ext)) * dt_gas;
                    th.ext_temp(ext)
                };
                let q = wr.step(dt, tw).map_err(|e| format!("{name}: {e}"))?;
                {
                    // heat leaving the node = ua·(T_node − (T_wall − q/ua)) + the energy still owed: implicit in the node
                    // temperature, exactly q when the node is at the wall temperature the gas saw. Keep `debt` intact
                    // across the step: the next iteration adds (q_gas - ext_heat)*dt, which cancels what the node paid
                    // and leaves only the new step's implicit lag (cumulative energy balance D_k = E_gas - E_node).
                    let th = b.thermal_mut().ok_or("the thermal network is gone")?;
                    let extra = debt / dt;
                    if wr.ua > 1e-12 {
                        th.ext_set(ext, wr.ua, tw - q / wr.ua, extra);
                    } else {
                        th.ext_set(ext, 0.0, tw, q + extra);
                    }
                }
                q_gas = q;
                dt_gas = dt;
                b.step(dt)?;
                q_acc += q * dt;
                if k % every == 0 || k == nsteps {
                    let t = k as f64 * dt;
                    sample(&mut b, &mut th_data);
                    h.push(t, &wr, q_acc / (t - t_last).max(1e-300), ext_temp(&b));
                    q_acc = 0.0;
                    t_last = t;
                    (cx.prog)(0.9 * k as f32 / nsteps as f32);
                }
            }
            h.close();
            res.time = h.time.clone();
            res.channels = metas;
            res.data = th_data;
            res.size = b.size;
            let hrr = self.emit(res, &g, &h)?;
            cx.say(self.summary(&h));
            if let Some(th) = b.thermal() {
                th.metrics(&mut res.metrics);
                cx.say(th.summary());
            }
            res.therm = crate::thermviz::build(project, res);
            self.emit_diagnostics(&y0, &h, &hrr, None, cx, res)?;
            res.pathways.extend(self.pathways(&g, &y0, &h, &hrr, cx));
            Ok(())
        })();
        b.sim.clear_cancel();
        run_res
    }

    /// Appends the reactor channels and metrics; returns the heat release rate [W/m³] at the output times (empty with
    /// fewer than two).
    fn emit(&self, res: &mut CaseResult, g: &Gas, h: &History) -> Result<Vec<f64>, String> {
        let (name, m, constant_p) = (&self.name, &self.m, self.mode == ReactorKind::ConstantPressure);
        let add = |res: &mut CaseResult, n: &str, unit: &str, d: Vec<f64>| {
            res.channels.push(ChannelMeta { comp: name.clone(), name: n.into(), unit: unit.into() });
            res.data.push(d);
        };
        add(res, "T", "K", h.t.clone());
        add(res, "p", "Pa", h.p.clone());
        add(res, "rho", "kg/m³", h.rho.clone());
        let xs: Vec<Vec<f64>> = h.y.iter().map(|y| m.mech.y_to_x(y)).collect();
        for (s, k) in &self.sp {
            add(res, &format!("X_{s}"), "-", xs.iter().map(|x| x[*k]).collect());
        }
        // mass fractions of the same species (the results viewer switches between the two bases)
        for (s, k) in &self.sp {
            add(res, &format!("Y_{s}"), "-", h.y.iter().map(|y| y[*k]).collect());
        }
        // heat release rate per volume [W/m³] = ρ·c·dT/dt − (wall heat per volume) with c = cp (constant pressure) or cv
        // (constant volume): in a closed reactor the sensible heating is the heat the reactions release plus what the
        // wall brings (central differences of the output grid, one-sided at its ends)
        let np = h.t.len();
        let mut hrr = vec![];
        if np >= 2 {
            for i in 0..np {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(np - 1));
                let dt_dt = (h.t[b] - h.t[a]) / (h.time[b] - h.time[a]).max(1e-300);
                let pr = g.props(h.t[i], h.p[i], &h.y[i])?;
                let mut q = pr.rho * if constant_p { pr.cp } else { pr.cv } * dt_dt;
                if h.has_wall() && h.mass > 0.0 {
                    q -= h.q_at(i) * pr.rho / h.mass;
                }
                hrr.push(q);
            }
            add(res, "heat release rate", "W/m³", hrr.clone());
        }
        if h.has_wall() {
            add(res, "wall heat flow", "W", (0..np).map(|i| h.q_at(i)).collect());
            add(res, "wall temperature", "K", h.t_wall.clone());
            let e: f64 = (1..np).map(|i| h.q[i] * (h.time[i] - h.time[i - 1])).sum();
            metric(res, name, "wall heat into the gas", e, "J");
        }
        // ignition: steepest temperature rise
        let (t_ign, rise) = ignition_time(&h.time, &h.t, m.t);
        if rise > 200.0 {
            metric(res, name, "t_ign (steepest T rise)", t_ign, "s");
        }
        metric(res, name, "T_final", h.t.last().copied().unwrap_or(f64::NAN), "K");
        metric(res, name, "p_final", h.p.last().copied().unwrap_or(f64::NAN), "Pa");
        Ok(hrr)
    }

    /// One line for the log: the final state and the ignition time.
    fn summary(&self, h: &History) -> String {
        let (t, p) = (h.t.last().copied().unwrap_or(f64::NAN), h.p.last().copied().unwrap_or(f64::NAN));
        let (t_ign, rise) = ignition_time(&h.time, &h.t, self.m.t);
        format!(
            "{}: final T = {:.1} K, p = {:.0} Pa{}",
            self.name,
            t,
            p,
            if rise > 200.0 { format!(", ignition at {t_ign:.3e} s") } else { String::new() }
        )
    }

    /// Reaction-path graphs of the elements at the ignition, the peak of the heat release and the end of the run (and
    /// the middle of a run that does not ignite). A failing Cantera call ends the list with a note in the log.
    fn pathways(&self, g: &Gas, y0: &[f64], h: &History, hrr: &[f64], cx: &mut Ctx) -> Vec<PathGraph> {
        let mut out = vec![];
        let np = h.t.len();
        if np < 2 {
            return out;
        }
        let have = self.m.mech.elements(y0);
        let elements: Vec<&str> =
            PATH_ELEMENTS.iter().copied().filter(|e| have.get(*e).is_some_and(|v| *v > 0.0)).collect();
        let picks = snapshot_indices(&h.time, &h.t, hrr, self.m.t);
        for (idx, label) in picks {
            let (t, p, y) = (h.t[idx], h.p[idx], &h.y[idx]);
            let x = self.m.mech.y_to_x(y);
            for el in &elements {
                let edges = match g.rxn_path(t, p, y, el, PATH_EDGES) {
                    Ok(e) => e,
                    Err(e) => {
                        cx.say(format!("{}: reaction-path diagram skipped: {e}", self.name));
                        return out;
                    }
                };
                let fmax = edges.flux.first().copied().unwrap_or(0.0);
                if !(fmax > 0.0) {
                    continue;
                }
                let mut index: HashMap<usize, u32> = HashMap::new();
                let mut nodes: Vec<PathNode> = vec![];
                let mut node = |k: usize, nodes: &mut Vec<PathNode>| -> u32 {
                    *index.entry(k).or_insert_with(|| {
                        let s = &self.m.mech.species[k];
                        nodes.push(PathNode { name: s.name.clone(), x: x[k], atoms: s.atoms(el) });
                        (nodes.len() - 1) as u32
                    })
                };
                let mut list = vec![];
                for i in 0..edges.flux.len() {
                    if edges.flux[i] < PATH_MIN_REL * fmax {
                        break;
                    }
                    let (a, b) = (node(edges.from[i], &mut nodes), node(edges.to[i], &mut nodes));
                    list.push(PathEdge { from: a, to: b, flux: edges.flux[i] });
                }
                out.push(PathGraph {
                    comp: self.name.clone(),
                    element: el.to_string(),
                    label: label.clone(),
                    time: h.time[idx],
                    temperature: t,
                    pressure: p,
                    nodes,
                    edges: list,
                    n_edges_total: edges.total,
                });
            }
        }
        out
    }
}

/// Time of the steepest temperature rise (midpoint of its output interval; NaN without a rise) and the total rise
/// from `t0` to the end of the run.
fn ignition_time(time: &[f64], temp: &[f64], t0: f64) -> (f64, f64) {
    let (mut best, mut t_ign) = (0.0, f64::NAN);
    for i in 1..time.len().min(temp.len()) {
        let r = (temp[i] - temp[i - 1]) / (time[i] - time[i - 1]);
        if r > best {
            best = r;
            t_ign = 0.5 * (time[i] + time[i - 1]);
        }
    }
    (t_ign, temp.last().copied().unwrap_or(t0) - t0)
}

/// Records the channels of the assembled model (the thermal network) at the current state.
fn sample(b: &mut Built, data: &mut [Vec<f64>]) {
    let Built { sim, channels, domains, .. } = b;
    let mut cache = domains.eval_cache(Default::default());
    for (i, ch) in channels.iter().enumerate() {
        data[i].push(assemble::eval_probe(sim, &mut cache, &ch.probe));
    }
}

/// Output indices (with their labels) of the instants whose reaction paths are stored: the ignition (steepest
/// temperature rise, when the temperature rises by more than 200 K above `t0`), the peak of the heat release rate, the
/// middle of a run that does not ignite, and the end. Several reasons for one index are joined in its label; sorted by
/// time.
fn snapshot_indices(time: &[f64], temp: &[f64], hrr: &[f64], t0: f64) -> Vec<(usize, String)> {
    let n = temp.len().min(time.len());
    let mut picks: Vec<(usize, String)> = vec![];
    if n < 2 {
        return picks;
    }
    let mut add = |i: usize, label: &str| match picks.iter_mut().find(|p| p.0 == i) {
        Some(p) => {
            p.1.push_str(" / ");
            p.1.push_str(label);
        }
        None => picks.push((i, label.to_string())),
    };
    let rise = temp[n - 1] - t0;
    if rise > 200.0 {
        let (mut best, mut at) = (0.0, None);
        for i in 1..n {
            let r = (temp[i] - temp[i - 1]) / (time[i] - time[i - 1]).max(1e-300);
            if r > best {
                best = r;
                at = Some(i);
            }
        }
        if let Some(i) = at {
            add(i, "ignition");
        }
    }
    if let Some((i, v)) = hrr
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    {
        if v > 0.0 {
            add(i, "peak heat release");
        }
    }
    if rise <= 200.0 {
        add(n / 2, "middle of the run");
    }
    add(n - 1, "end");
    picks.sort_by_key(|p| p.0);
    picks
}

fn emit_rop_metrics(comp: &str, rop: &RopResult, top_k: usize, cx: &mut Ctx, res: &mut CaseResult) {
    let top = rop.top_reactions(top_k);
    if top.is_empty() {
        return;
    }
    cx.say(format!("{comp}: top {} reactions by |net ROP| [kmol/(m³·s)]:", top.len()));
    for (rank, r) in top.iter().enumerate() {
        cx.say(format!("  #{}: [R{}] {} = {:+.4e}", rank + 1, r.index, r.equation, r.value));
        metric(res, comp, &format!("ROP #{} ({})", rank + 1, r.equation), r.value, "kmol/(m³·s)");
    }
}

fn emit_sensitivity_metrics(comp: &str, sens: &SensitivityResult, top_k: usize, cx: &mut Ctx, res: &mut CaseResult) {
    let top_t = sens.top_temp_sensitivities(top_k);
    if !top_t.is_empty() {
        cx.say(format!("{comp}: top {} temperature sensitivities S_T:", top_t.len()));
        for (rank, r) in top_t.iter().enumerate() {
            cx.say(format!("  #{}: [R{}] {} = {:+.4e}", rank + 1, r.index, r.equation, r.value));
            metric(res, comp, &format!("S_T #{} ({})", rank + 1, r.equation), r.value, "-");
        }
    }
    if let Some(sp_name) = &sens.target_species_name {
        let top_y = sens.top_species_sensitivities(top_k);
        if !top_y.is_empty() {
            cx.say(format!("{comp}: top {} species ({sp_name}) sensitivities S_Y:", top_y.len()));
            for (rank, r) in top_y.iter().enumerate() {
                cx.say(format!("  #{}: [R{}] {} = {:+.4e}", rank + 1, r.index, r.equation, r.value));
                metric(res, comp, &format!("S_{sp_name} #{} ({})", rank + 1, r.equation), r.value, "-");
            }
        }
    }
}

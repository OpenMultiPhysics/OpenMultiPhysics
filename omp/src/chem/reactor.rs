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

use super::study::{grid, metric, mixture, species, Ctx, Mixture};
use super::*;
use crate::assemble::{self, Built, EvalCache, P};
use crate::gas::cantera::Gas;
use crate::model::StudyKind;
use crate::run::{CaseResult, ChannelMeta};
use std::collections::HashMap;

/// Largest number of edges kept per reaction-path graph.
const PATH_EDGES: usize = 150;
/// Edges below this fraction of the largest flux of a graph are dropped.
const PATH_MIN_REL: f64 = 1e-4;
/// Elements drawn (in this order) when the mixture has them.
const PATH_ELEMENTS: [&str; 4] = ["C", "H", "O", "N"];

/// Whether the 'heat' interface of component `id` is wired.
pub(super) fn heat_wired(project: &Project, id: u32) -> bool {
    project.connections.iter().any(|k| (k.a.comp == id && k.a.interface == "heat") || (k.b.comp == id && k.b.interface == "heat"))
}

pub(super) struct Reactor {
    name: String,
    pub(super) m: Mixture,
    constant_p: bool,
    t_end: f64,
    pub(super) n: usize,
    sp: Vec<(String, usize)>,
    /// volume at the start [m³]
    pub(super) volume: f64,
    /// wall conductance h·A [W/K] when the wall exchanges heat with a fixed temperature (0: adiabatic)
    ua_fixed: f64,
    /// wall conductance h·A [W/K] when the heat interface is wired (the wall then always exchanges heat)
    pub(super) ua_wired: f64,
    /// wall temperature with the heat interface open [K]
    t_wall: f64,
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
    #[allow(clippy::too_many_arguments)]
    fn new(gas: &'a mut Gas, constant_p: bool, t: f64, p: f64, y: Vec<f64>, volume: f64, ua: f64, rtol: f64, atol: f64) -> Result<Self, String> {
        let rho = gas.props(t, p, &y)?.rho;
        Ok(WallReactor { gas, constant_p, t, p, rho, y, mass: rho * volume, ua, rtol, atol })
    }

    /// Advances the reactor by `dt` with the wall at `t_wall`; returns the mean heat flow into the gas over the step [W].
    fn step(&mut self, dt: f64, t_wall: f64) -> Result<f64, String> {
        // Cantera's reactor is 1 m³ at the start of the step: h·A per m³ of the gas now (V = m / ρ)
        let ua_per_volume = self.ua * self.rho / self.mass;
        let second = if self.constant_p { self.p } else { self.rho };
        let o = self.gas.reactor_step(self.constant_p, self.t, second, &mut self.y, dt, ua_per_volume, t_wall, self.rtol, self.atol)?;
        self.t = o.t;
        self.p = o.p;
        self.rho = o.rho;
        Ok(self.mass * o.de / dt)
    }
}

impl Reactor {
    pub(super) fn parse(p: &P) -> Result<Self, String> {
        let name = p.comp.name.clone();
        let m = mixture(p)?;
        let t_end = p.num("t_end")?;
        let n = p.int("n_out")?;
        if !(t_end > 0.0) || !(2..=100000).contains(&n) {
            return Err(format!("{name}: the end time must be positive and the output points between 2 and 100000"));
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
        let ua_wired = h * a;
        let ua_fixed = if p.choice("wall") == WALLS[1] { ua_wired } else { 0.0 };
        Ok(Reactor { name, constant_p: p.choice("reactor") == R_CP, m, t_end, n: n as usize, sp, volume, ua_fixed, ua_wired, t_wall })
    }

    /// Stand-alone run: adiabatic, or with a wall at a fixed temperature.
    pub(super) fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let name = self.name.clone();
        let mut g = self.m.gas()?;
        self.m.cantera_species(&g)?;
        let y0 = self.m.y(self.m.phi)?;
        let times = grid(0.0, self.t_end, self.n, false);
        let h = if self.ua_fixed > 0.0 {
            cx.say(format!("{name}: integrating the {} reactor with a wall at {} K (h·A = {} W/K) to {} s ({} output points) …", self.kind(), self.t_wall, self.ua_fixed, self.t_end, self.n));
            self.fixed_wall_history(&mut g, &y0, &times, cx)?
        } else {
            cx.say(format!("{name}: integrating {} reactor to {} s ({} output points) …", self.kind(), self.t_end, self.n));
            let second = if self.constant_p { self.m.p } else { g.props(self.m.t, self.m.p, &y0)?.rho };
            let r = g.reactor(self.constant_p, self.m.t, second, &y0, &times, cx.set.rtol, cx.set.atol).map_err(|e| format!("{name}: {e}"))?;
            History { time: times, t: r.t, p: r.p, rho: r.rho, y: r.y, mass: 0.0, q: vec![], t_wall: vec![] }
        };
        (cx.prog)(0.9);
        res.time = h.time.clone();
        let hrr = self.emit(res, &g, &h)?;
        cx.say(self.summary(&h));
        res.pathways.extend(self.pathways(&g, &y0, &h, &hrr, cx));
        Ok(())
    }

    fn kind(&self) -> &'static str {
        if self.constant_p { "constant-pressure" } else { "constant-volume" }
    }

    /// Reactor with a wall at a fixed temperature, stepped from output time to output time.
    fn fixed_wall_history(&self, g: &mut Gas, y0: &[f64], times: &[f64], cx: &mut Ctx) -> Result<History, String> {
        let name = &self.name;
        let mut wr = WallReactor::new(g, self.constant_p, self.m.t, self.m.p, y0.to_vec(), self.volume, self.ua_fixed, cx.set.rtol, cx.set.atol).map_err(|e| format!("{name}: {e}"))?;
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
    pub(super) fn run_coupled(self, project: &Project, case: usize, id: u32, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let name = self.name.clone();
        let st = &project.study;
        if st.kind != StudyKind::Transient {
            return Err(format!("{name}: a reactor whose 'heat' interface is wired runs in the Transient study (the reactor is stepped together with the thermal network)"));
        }
        let mut g = self.m.gas()?;
        self.m.cantera_species(&g)?;
        let y0 = self.m.y(self.m.phi)?;
        cx.say(format!("{name}: coupling the {} reactor to the thermal network through its 'heat' interface (h·A = {} W/K) …", self.kind(), self.ua_wired));
        let mut b = assemble::assemble(project, case)?;
        for l in std::mem::take(&mut b.log) {
            cx.say(l);
        }
        let ext = match b.thermal.as_mut() {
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
        // cx.cancel outlives the system (dropped at the end of this function)
        b.sim.set_cancel(Some(cx.cancel));
        // the network has no Chrono parts: a shaft keeps the Chrono clock running
        b.sim.shaft_add(1.0, 0.0, 0.0, false)?;
        b.sim.initialize()?;
        let metas: Vec<ChannelMeta> = b.channels.iter().map(|c| ChannelMeta { comp: c.comp.clone(), name: c.name.clone(), unit: c.unit.clone() }).collect();
        let mut th_data: Vec<Vec<f64>> = vec![vec![]; metas.len()];

        let dt = st.dt.max(1e-9);
        let nsteps = (st.t_end / dt).ceil().max(1.0) as usize;
        let every = ((st.out_dt / dt).round() as usize).max(1);
        cx.say(format!("{name}: time stepping dt = {} s, {nsteps} steps, a result every {every} step(s)", crate::model::fmt_num(dt)));
        let mut wr = WallReactor::new(&mut g, self.constant_p, self.m.t, self.m.p, y0.clone(), self.volume, self.ua_wired, cx.set.rtol, cx.set.atol).map_err(|e| format!("{name}: {e}"))?;
        let mut h = History::new(wr.mass);
        let ext_temp = |b: &Built| b.thermal.as_ref().map(|t| t.ext_temp(ext)).unwrap_or(293.15);
        sample(&mut b, &mut th_data);
        h.push(0.0, &wr, 0.0, ext_temp(&b));
        // what the node still owes the gas [J], the heat the gas received in the last step [W] and its length [s]
        let (mut debt, mut q_gas, mut dt_gas) = (0.0, 0.0, 0.0);
        let (mut q_acc, mut t_last) = (0.0, 0.0);
        for k in 1..=nsteps {
            cx.stop()?;
            // what the network took from the node in the step it just finished against what the gas received
            let tw = {
                let th = b.thermal.as_ref().ok_or("the thermal network is gone")?;
                debt += (q_gas - th.ext_heat(ext)) * dt_gas;
                th.ext_temp(ext)
            };
            let q = wr.step(dt, tw).map_err(|e| format!("{name}: {e}"))?;
            {
                // heat leaving the node = ua·(T_node − (T_wall − q/ua)) + the energy still owed: implicit in the node
                // temperature, exactly q when the node is at the wall temperature the gas saw
                let th = b.thermal.as_mut().ok_or("the thermal network is gone")?;
                let extra = debt / dt;
                debt = 0.0;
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
        if let Some(th) = &b.thermal {
            th.metrics(&mut res.metrics);
            cx.say(th.summary());
        }
        res.therm = crate::thermviz::build(project, res);
        res.pathways.extend(self.pathways(&g, &y0, &h, &hrr, cx));
        Ok(())
    }

    /// Appends the reactor channels and metrics; returns the heat release rate [W/m³] at the output times (empty with
    /// fewer than two).
    fn emit(&self, res: &mut CaseResult, g: &Gas, h: &History) -> Result<Vec<f64>, String> {
        let (name, m, constant_p) = (&self.name, &self.m, self.constant_p);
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
        format!("{}: final T = {:.1} K, p = {:.0} Pa{}", self.name, t, p, if rise > 200.0 { format!(", ignition at {t_ign:.3e} s") } else { String::new() })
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
        let elements: Vec<&str> = PATH_ELEMENTS.iter().copied().filter(|e| have.get(*e).is_some_and(|v| *v > 0.0)).collect();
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
                out.push(PathGraph { comp: self.name.clone(), element: el.to_string(), label: label.clone(), time: h.time[idx], temperature: t, pressure: p, nodes, edges: list, n_edges_total: edges.total });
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
    let mut cache = EvalCache::default();
    if let Some(t) = &b.thermal {
        cache.thermal = t.out.clone();
    }
    for (i, ch) in b.channels.iter().enumerate() {
        data[i].push(assemble::eval_probe(&mut b.sim, &mut cache, &ch.probe));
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
    if let Some((i, v)) = hrr.iter().copied().enumerate().filter(|(_, v)| v.is_finite()).max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)) {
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

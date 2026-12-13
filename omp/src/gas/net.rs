//! Time-domain solver of the gas dynamics network.
//!
//! * **Volumes** (plenums, combustors, engine cylinders, junctions, ambient reservoirs) are 0D
//!   control volumes with species masses and internal energy as states (filling and emptying,
//!   −p·dV/dt work of moving pistons, wall heat transfer, fuel injection).
//! * **Pipes** are quasi-1D finite-volume ducts (variable area: tapered, conical, horn or tabulated
//!   tubes) for the compressible Euler equations with species transport: HLLC Riemann fluxes,
//!   MUSCL reconstruction (minmod), area, friction and wall heat sources. They carry pressure
//!   waves (gas-exchange dynamics, exhaust acoustics), shocks and detonations. A pipe end is closed
//!   (wall), open into a volume (Riemann problem against the gas at rest), joined to another pipe
//!   end (also periodic: an annulus) or fed by flow elements.
//! * **Flow elements** are quasi-steady: orifices, throttles and valves (isentropic compressible
//!   orifice flow with choking), nozzles (with thrust), turbines (orifice flow plus a blade-speed
//!   efficiency), compressors (Moore–Greitzer characteristic with duct inertia: surge), injectors,
//!   acoustic volume-velocity sources, and the intake / exhaust valves of the cylinders.
//! * The whole network advances with a second-order SSP Runge–Kutta scheme in sub-steps limited
//!   by the acoustic CFL condition and the throughput of the volumes, over each step of the
//!   Chrono study. Chemistry (Cantera kinetics or equilibrium, global one-step, Wiebe burn rates)
//!   is operator-split once per study step. Shaft speeds and piston motions are read from Chrono
//!   at the start of the step; the mean gas torques and forces of the step act on Chrono during it.

use super::chem::{Chem, ChemKind};
use super::thermo::{Mech, Mix};
use crate::model::FnSpec;
use std::f64::consts::PI;
use std::sync::Arc;

/// A place a flow element or an injector attaches to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRef {
    Vol(usize),
    /// pipe index, end (0 = a, 1 = b)
    End(usize, usize),
}

/// What a pipe end is connected to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Wall,
    Vol(usize),
    /// joined to another pipe end (pipe, end)
    Pipe(usize, usize),
    /// flow elements attach to the end cell
    Flow,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Friction {
    None,
    Blasius,
    Darcy(f64),
}

/// A rotating shaft seen by the gas network: angle, speed and acceleration at the start of the
/// study step, the torque integral of the step.
#[derive(Clone, Debug, Default)]
pub struct Shaft {
    pub th0: f64,
    pub w0: f64,
    pub a0: f64,
    pub t_int: f64,
    /// (Chrono shaft, torque item); None: prescribed speed `w0`
    pub chrono: Option<(i32, i32)>,
}

impl Shaft {
    fn at(&self, tau: f64) -> (f64, f64) {
        (self.th0 + self.w0 * tau + 0.5 * self.a0 * tau * tau, self.w0 + self.a0 * tau)
    }
}

/// Primitive state of a pipe cell.
#[derive(Clone, Copy, Debug)]
pub struct Prim {
    pub rho: f64,
    pub u: f64,
    pub p: f64,
    pub t: f64,
    pub c: f64,
    pub gamma: f64,
    pub h: f64,
    pub cp: f64,
}

impl Default for Prim {
    fn default() -> Self {
        Prim { rho: 1.2, u: 0.0, p: 101325.0, t: 293.15, c: 343.0, gamma: 1.4, h: 0.0, cp: 1005.0 }
    }
}

pub struct Vol {
    pub comp: String,
    /// channel name prefix ("" for the component's own volume)
    pub tag: String,
    /// fixed state (ambient): p(t), T(t), composition
    pub fixed: Option<(FnSpec, FnSpec)>,
    pub v: f64,
    pub dvdt: f64,
    /// state offset: [U, m_k...]
    pub off: usize,
    pub p: f64,
    pub t: f64,
    pub rho: f64,
    pub m: f64,
    pub h: f64,
    pub y: Vec<f64>,
    pub mix: Option<Mix>,
    /// wall: h·A [W/K] and wall temperature
    pub wall: Option<(f64, f64)>,
    pub chem: ChemKind,
    /// chemistry active from this time (combustor ignition)
    pub chem_t0: f64,
    pub q_wall: f64,
    /// wall conductance h·A [W/K] of the last rate evaluation (wall and cylinder heat transfer), the step
    /// integrals of it and of the wall heat, and their step means (heat interface to the thermal network)
    pub ha_now: f64,
    q_int: f64,
    ha_int: f64,
    pub q_mean: f64,
    pub ha_mean: f64,
    pub hrr: f64,
    pub junction: bool,
    /// cylinder index
    pub cyl: Option<usize>,
    /// Σ|ṁ| of the last rate evaluation (time-step control)
    thru: f64,
    /// net mass flow [kg/s] and total enthalpy flow [W] INTO the volume in the last rate evaluation, their integrals over
    /// the study step and the step means (the flows through the boundary of a reservoir)
    mdot_acc: f64,
    hdot_acc: f64,
    mdot_int: f64,
    hdot_int: f64,
    pub mdot_mean: f64,
    pub hdot_mean: f64,
    pub report: bool,
}

pub struct Side {
    pub feed: Option<NodeRef>,
    pub exit: Option<NodeRef>,
    /// injection / exit area per unit length [m²/m] times discharge coefficient
    pub inj: f64,
    pub out: f64,
}

pub struct Pipe {
    pub comp: String,
    pub n: usize,
    pub dx: f64,
    pub len: f64,
    /// face areas (n + 1) and cell areas, hydraulic diameters
    pub af: Vec<f64>,
    pub ac: Vec<f64>,
    pub dh: Vec<f64>,
    pub off: usize,
    pub prim: Vec<Prim>,
    pub mixes: Vec<Mix>,
    /// mass fractions of the cells (n × ns)
    pub y: Vec<f64>,
    pub ends: [End; 2],
    pub friction: Friction,
    /// minor-loss coefficient per unit length
    pub k_len: f64,
    pub t_wall: Option<f64>,
    pub chem: ChemKind,
    pub side: Option<Side>,
    /// probe positions: (x, cell)
    pub probes: Vec<(f64, usize)>,
    /// mass flux through the end faces (+x) of the current rate evaluation, and its step integral
    pub mdot_end: [f64; 2],
    pub mdot_int: [f64; 2],
    /// mean end mass flows of the last study step
    pub mdot_mean: [f64; 2],
    pub report: bool,
    /// rotating-wave tracker (periodic ducts): previous peak position, travelled distance, history
    pub track: Option<Track>,
    pub injected: f64,
    /// viscothermal losses in the frequency-domain analysis
    pub losses: bool,
    /// pressure of every cell at its last refill by the side injectors (fresh-layer model)
    pub fill: Vec<f64>,
    /// wall heat into the gas [W] and wall conductance [W/K] of the last rate evaluation, step integrals
    /// and step means (heat interface)
    pub q_now: f64,
    pub ha_now: f64,
    q_int: f64,
    ha_int: f64,
    pub q_mean: f64,
    pub ha_mean: f64,
    /// Pre-allocated MUSCL limited-slope scratch (`n` entries of `[d_rho, d_u, d_p]`).
    sl: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, Default)]
pub struct Track {
    pub x_prev: f64,
    pub dist: f64,
    pub hist: Vec<(f64, f64)>,
}

pub enum FlowKind {
    Orifice { area: f64, open: FnSpec },
    Valve { area: f64, f: FnSpec, cam: Option<(usize, f64)>, check: bool },
    Nozzle { at: f64, ae: f64, thrust: f64, t_int: f64, body: Option<(i32, i32)>, ue: f64, me: f64 },
    Compressor { r_tip: f64, area: f64, len: f64, psi0: f64, hh: f64, w: f64, eta_max: f64, phi_opt: f64, phi_w: f64, shaft: usize, off: usize, eta: f64, pr: f64, power: f64, phi: f64 },
    Turbine { area: f64, r_tip: f64, eta_max: f64, bsr_opt: f64, shaft: usize, eta: f64, pr: f64, power: f64 },
    Injector { flow: FnSpec, y: Vec<f64>, h: f64, total: f64 },
    Source { q: FnSpec },
    /// intake (0) or exhaust (1) valve of a cylinder
    CylValve { cyl: usize, which: usize },
    /// butterfly throttle body
    Throttle(super::engine::Throttle),
    /// timed fuel injector (port or direct)
    FuelInj(super::engine::Injector),
}

pub struct Flow {
    pub comp: String,
    pub a: NodeRef,
    pub b: Option<NodeRef>,
    pub cd: f64,
    pub kind: FlowKind,
    /// mass flow a → b of the current evaluation and the conductance dṁ/dΔp (time step)
    pub mdot: f64,
    g: f64,
    pub mdot_int: f64,
    pub mdot_mean: f64,
    pub report: bool,
    /// signed mass flow a → b imposed on a `Source`, kg/s; replaces ρ·q
    pub mdot_set: Option<f64>,
}

#[derive(Clone, Debug)]
pub enum Comb {
    Motored,
    Wiebe { soc: f64, dur: f64, a: f64, m: f64, eta: f64 },
    /// spark ignition: start and duration of the Wiebe burn from the spark plug each cycle
    Spark { dur0: f64, a: f64, m: f64, eta: f64 },
    Kinetics(ChemKind),
}

#[derive(Clone, Debug)]
pub struct CylValveDef {
    pub open: f64,
    pub close: f64,
    pub lift: f64,
    pub d: f64,
    pub n: f64,
}

#[derive(Clone, Debug)]
pub enum Kin {
    /// crank angle from a shaft (index into Runtime::shafts)
    Crank(usize),
    /// 3D piston body: axis (unit, toward the head, absolute initial frame), TDC coordinate,
    /// state of the step start (coordinate, rate, acceleration), force integral, load functions
    Piston { body: i32, block: Option<i32>, axis: [f64; 3], s_tdc: f64, s0: f64, v0: f64, a0: f64, f_int: f64, fns: (i32, i32), shaft: Option<usize>, th_prev: f64, w_est: f64 },
}

pub struct Cyl {
    pub comp: String,
    pub vol: usize,
    pub bore: f64,
    pub stroke: f64,
    pub rod: f64,
    pub area: f64,
    pub vc: f64,
    /// cycle length [deg]: 720 four-stroke, 360 two-stroke
    pub period: f64,
    /// crank angle offset of this cylinder [rad]
    pub phase: f64,
    pub kin: Kin,
    pub p_cc: f64,
    pub valves: [CylValveDef; 2],
    pub comb: Comb,
    /// direct injection: composition, mass per cycle, start [deg], duration [deg], enthalpy
    pub di: Option<(Vec<f64>, f64, f64, f64, f64)>,
    /// heat transfer: 0 none, 1 Woschni, 2 Hohenberg; wall temperature; multiplier
    pub ht: (u8, f64, f64),
    // ----- state
    pub theta: f64,
    pub omega: f64,
    pub torque: f64,
    pub force: f64,
    pub x: f64,
    pub phi_prev: f64,
    /// burn of the current cycle: fuel masses at the start of combustion, burned fraction
    pub burn: Vec<(usize, f64)>,
    pub xb: f64,
    pub burning: bool,
    /// combustion has started in the current closed cycle (Woschni combustion term until the next IVC)
    pub comb_seen: bool,
    /// fuel energy [J] supplied to the combustion of the current cycle (fuel present at the start of
    /// combustion, or at IVC for kinetics), before the combustion efficiency
    pub cyc_supplied: f64,
    pub ivc: Option<(f64, f64, f64)>,
    pub q_rate: f64,
    pub h_coef: f64,
    pub q_wall: f64,
    // ----- cycle statistics: current / last complete cycle
    pub cyc_work: f64,
    pub cyc_fuel: f64,
    pub cyc_pmax: (f64, f64),
    pub cyc_q: f64,
    pub cyc_ca50: Option<f64>,
    pub last: Option<CycleStats>,
    pub cycles: usize,
    pub lift: [f64; 2],
    /// lift track of an external valve model (index into `Runtime::lifts`) per valve: intake, exhaust
    pub ext: [Option<usize>; 2],
    /// spark plug (spark-ignition combustion)
    pub spark: Option<super::engine::Spark>,
    /// Chen–Flynn friction multiplier (None: no friction) and the friction torque
    pub friction: Option<f64>,
    pub t_fric: f64,
}

/// Valve lift over a study step handed in by another solver (valvetrain dynamics): the lift at the step start and at
/// equally spaced instants after it.
#[derive(Clone, Debug)]
pub struct LiftTrack {
    pub t0: f64,
    pub dt: f64,
    /// lift [m] at t0 + k/(n − 1)·dt, k = 0 … n − 1
    pub x: Vec<f64>,
}

impl LiftTrack {
    pub fn at(&self, t: f64) -> f64 {
        let n = self.x.len();
        if n < 2 || self.dt <= 0.0 {
            return self.x.first().copied().unwrap_or(0.0);
        }
        let u = ((t - self.t0) / self.dt).clamp(0.0, 1.0) * (n - 1) as f64;
        let i = (u.floor() as usize).min(n - 2);
        self.x[i] + (self.x[i + 1] - self.x[i]) * (u - i as f64)
    }
}

#[derive(Clone, Debug)]
pub struct CycleStats {
    pub imep: f64,
    pub work: f64,
    pub fuel_energy: f64,
    /// fuel energy supplied to the combustion (LHV of the fuel at its start, before the combustion efficiency)
    pub fuel_supplied: f64,
    pub pmax: f64,
    pub pmax_deg: f64,
    pub ca50: f64,
    pub period_s: f64,
}

/// Far-field microphone at an open end: monopole radiation of the volume velocity leaving the
/// pipe ends of its node.
pub struct MicRt {
    pub comp: String,
    pub ends: Vec<(usize, usize)>,
    pub r: f64,
    pub half: bool,
    pub rho0: f64,
    pub c0: f64,
    pub t_start: f64,
    pub hist: Vec<(f64, f64)>,
    pub p: f64,
    pub q: f64,
    pub p_hist: Vec<(f64, f64)>,
}

pub struct Runtime {
    pub mech: Arc<Mech>,
    pub chem: Chem,
    pub ns: usize,
    pub cfl: f64,
    pub chem_tmin: f64,
    /// fuel stream (mass fractions) of the engine's injectors: φ of burned gas of an oxygenated fuel needs it
    pub fuel_y: Option<Vec<f64>>,
    pub vols: Vec<Vol>,
    pub pipes: Vec<Pipe>,
    pub flows: Vec<Flow>,
    pub cyls: Vec<Cyl>,
    /// valve lifts of an external valve model, see [`Cyl::ext`]
    pub lifts: Vec<LiftTrack>,
    pub shafts: Vec<Shaft>,
    pub mics: Vec<MicRt>,
    pub ecus: Vec<super::engine::Ecu>,
    pub x: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub t: f64,
    pub substeps: usize,
    pub out: Vec<f64>,
    pub labels: Vec<(String, String, String)>,
    /// species reported as mole fractions
    pub report_species: Vec<usize>,
    pub pure: bool,
    pub log: Vec<String>,
    pending_torque: Vec<(usize, f64)>,
    last_dt: f64,
    saved_live: std::collections::HashMap<(String, String), FnSpec>,
    live_locked: std::collections::HashSet<(String, String)>,
    /// Pre-allocated RK2 substep scratch buffers reused across acoustic CFL substeps.
    x0: Vec<f64>,
    r0: Vec<f64>,
    fy_buf: Vec<f64>,
    hrr_sum: Vec<f64>,
}

// ------------------------------------------------------------------------------------------ physics helpers

/// Isentropic orifice flow function ψ(pr) (choked below the critical ratio, linearized near
/// pr = 1 for a finite conductance).
fn orifice_psi(pr: f64, g: f64) -> (f64, f64) {
    let f = |r: f64| (2.0 * g / (g - 1.0) * (r.powf(2.0 / g) - r.powf((g + 1.0) / g))).max(0.0).sqrt();
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    const LIN: f64 = 0.98;
    let slope = f(LIN) / (1.0 - LIN);
    let pr = pr.clamp(0.0, 1.0);
    let psi = if pr <= crit { f(crit) } else if pr > LIN { slope * (1.0 - pr) } else { f(pr) };
    (psi, slope)
}

/// Flow function of a converging–diverging nozzle referred to the throat area, ψ(pr) with
/// ṁ = A_t · p0 / sqrt(R·T0) · ψ, for an exit-to-throat area ratio `ar`. The flow is isentropic and subsonic
/// down to the first critical back pressure p_sub (the exit-plane flow function ar·ψ_open of the static
/// pressure ratio, linearized near pr = 1 like [`orifice_psi`]); below it the throat is choked and the flow
/// does not depend on the back pressure (supersonic flow, or a normal shock in the diverging section).
/// Returns (ψ, conductance slope referred to the throat area).
fn nozzle_psi(pr: f64, g: f64, ar: f64) -> (f64, f64) {
    let f = |r: f64| (2.0 * g / (g - 1.0) * (r.powf(2.0 / g) - r.powf((g + 1.0) / g))).max(0.0).sqrt();
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let psi_c = f(crit);
    let ar = ar.max(1.0);
    // Lower bound on (1 - p_sub / p0): since f(1 - d) <= sqrt(2*d), ar * f(p_sub / p0) = psi_c
    // implies 1 - p_sub / p0 >= 0.5 * (psi_c / ar)^2. Scaling the regularization width to 10 %
    // of this margin ensures the linear chord near pr = 1 never masks p_sub / p0 for any ar >= 1.
    let dr_sub_lb = 0.5 * (psi_c / ar).powi(2);
    let lin = (1.0 - (0.1 * dr_sub_lb).min(0.02)).clamp(crit, 1.0 - 1e-12);
    let slope = f(lin) / (1.0 - lin);
    let pr = pr.clamp(crit, 1.0);
    let open = if pr > lin { slope * (1.0 - pr) } else { f(pr) };
    if ar * open >= psi_c {
        (psi_c, 0.0)
    } else {
        (ar * open, ar * slope)
    }
}

/// Area–Mach relation A/A* of isentropic flow.
fn area_ratio(m: f64, g: f64) -> f64 {
    (1.0 / m) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m)).powf((g + 1.0) / (2.0 * (g - 1.0)))
}

/// Subsonic and supersonic Mach numbers of the isentropic flow at the area ratio `ar` ≥ 1 (bisection on
/// the two monotonic branches of the area–Mach relation).
fn nozzle_mach(ar: f64, g: f64) -> (f64, f64) {
    let ar = ar.max(1.0);
    let (mut lo, mut hi) = (1e-6, 1.0);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if area_ratio(m, g) > ar { lo = m } else { hi = m }
    }
    let msub = 0.5 * (lo + hi);
    let (mut lo, mut hi) = (1.0, 2.0);
    while area_ratio(hi, g) < ar && hi < 1e3 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if area_ratio(m, g) < ar { lo = m } else { hi = m }
    }
    (msub, 0.5 * (lo + hi))
}

/// Upstream state of a node: stagnation pressure / temperature, total enthalpy, γ, R.
#[derive(Clone, Copy, Debug)]
pub struct Up {
    pub p: f64,
    pub p0: f64,
    pub t0: f64,
    pub h0: f64,
    pub rho: f64,
    pub gamma: f64,
    pub r: f64,
    pub m: f64,
}

fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 { 0.0 } else if a.abs() < b.abs() { a } else { b }
}

/// HLLC flux [mass, momentum, energy] between states (ρ, u, p, c, ρE).
fn hllc(l: (f64, f64, f64, f64, f64), r: (f64, f64, f64, f64, f64)) -> [f64; 3] {
    let (rl, ul, pl, cl, el) = l;
    let (rr, ur, pr, cr, er) = r;
    let sl = (ul - cl).min(ur - cr);
    let sr = (ul + cl).max(ur + cr);
    let fl = [rl * ul, rl * ul * ul + pl, (el + pl) * ul];
    let fr = [rr * ur, rr * ur * ur + pr, (er + pr) * ur];
    if sl >= 0.0 {
        return fl;
    }
    if sr <= 0.0 {
        return fr;
    }
    let den = rl * (sl - ul) - rr * (sr - ur);
    let ss = if den.abs() > 1e-300 { (pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur)) / den } else { 0.5 * (ul + ur) };
    let star = |rk: f64, uk: f64, pk: f64, ek: f64, sk: f64, fk: [f64; 3]| -> [f64; 3] {
        let f = rk * (sk - uk) / (sk - ss);
        let us = [f, f * ss, f * (ek / rk + (ss - uk) * (ss + pk / (rk * (sk - uk))))];
        [fk[0] + sk * (us[0] - rk), fk[1] + sk * (us[1] - rk * uk), fk[2] + sk * (us[2] - ek)]
    };
    if ss >= 0.0 { star(rl, ul, pl, el, sl, fl) } else { star(rr, ur, pr, er, sr, fr) }
}

/// Flux per unit area (mass, momentum, total energy; positive leaving the pipe) of a pipe end open
/// into a volume of pressure `pv`, temperature `tv` and enthalpy `hv`: the outgoing characteristic
/// u* = u + (p − p*)/(ρc) of the end cell with p* = pv for outflow (pressure release), or with the
/// isentropic acceleration from the volume's stagnation state for inflow; sonic limits on both.
fn open_end(q: &Prim, mix: &Mix, u_out: f64, pv: f64, tv: f64, hv: f64, vm: &Mix) -> (f64, f64, f64) {
    // supersonic outflow: every characteristic leaves the pipe and the face carries the cell state, unless
    // the volume pressure exceeds the pressure behind a normal shock standing at the face; then the end
    // continues from the post-shock (subsonic) state, which pushes the shock into the pipe
    let (mut q, mut u_out) = (*q, u_out);
    if u_out >= q.c {
        let g = q.gamma;
        let m2 = (u_out / q.c).powi(2);
        let p2 = q.p * (1.0 + 2.0 * g / (g + 1.0) * (m2 - 1.0));
        if pv <= p2 {
            let m = q.rho * u_out;
            return (m, m * u_out + q.p, m * (q.h + 0.5 * u_out * u_out));
        }
        let r2 = q.rho * (g + 1.0) * m2 / ((g - 1.0) * m2 + 2.0);
        u_out *= q.rho / r2;
        let t2 = p2 / (r2 * mix.r);
        q = Prim { rho: r2, u: u_out.copysign(q.u), p: p2, t: t2, c: (g * p2 / r2).sqrt(), gamma: g, h: mix.h(t2), cp: mix.cp(t2) };
    }
    let z = q.rho * q.c;
    let u_star = u_out + (q.p - pv) / z;
    if u_star >= 0.0 {
        // outflow: face at the volume pressure, isentropic from the cell
        let g = q.gamma;
        let mut ps = pv;
        let mut us = u_star;
        let mut rs = q.rho * (ps / q.p).powf(1.0 / g);
        let mut ts = ps / (rs * mix.r);
        let cs = (g * mix.r * ts).sqrt();
        if us > cs {
            // choked outflow: sonic face on the characteristic
            let mut lo = pv;
            let mut hi = q.p.max(pv) * 2.0 + 1.0;
            for _ in 0..50 {
                let m = 0.5 * (lo + hi);
                let u = u_out + (q.p - m) / z;
                let r = q.rho * (m / q.p).powf(1.0 / g);
                let c = (g * m / r).sqrt();
                if u > c { lo = m } else { hi = m }
            }
            ps = 0.5 * (lo + hi);
            us = u_out + (q.p - ps) / z;
            rs = q.rho * (ps / q.p).powf(1.0 / g);
            ts = ps / (rs * mix.r);
        }
        let h = mix.h(ts);
        let m = rs * us;
        return (m, m * us + ps, m * (h + 0.5 * us * us));
    }
    // inflow: p* where the stagnation acceleration meets the characteristic
    let g = vm.gamma(tv);
    let cp = vm.cp(tv);
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let u_stag = |p: f64| (2.0 * cp * tv * (1.0 - (p / pv).powf((g - 1.0) / g)).max(0.0)).sqrt();
    let u_char = |p: f64| -(u_out + (q.p - p) / z);
    let (mut lo, mut hi) = (pv * crit, pv);
    for _ in 0..50 {
        let m = 0.5 * (lo + hi);
        if u_stag(m) > u_char(m) { lo = m } else { hi = m }
    }
    let ps = 0.5 * (lo + hi);
    let ui = u_stag(ps);
    let ts = tv * (ps / pv).powf((g - 1.0) / g);
    let rs = ps / (vm.r * ts);
    let m = -rs * ui;
    (m, rs * ui * ui + ps, m * hv)
}

fn lift_of(phi: f64, v: &CylValveDef, period: f64) -> f64 {
    let dur = (v.close - v.open).rem_euclid(period);
    let pos = (phi - v.open).rem_euclid(period);
    if dur <= 0.0 || pos >= dur {
        return 0.0;
    }
    v.lift * (PI * pos / dur).sin().powi(2)
}

impl Cyl {
    /// Piston displacement from TDC and dx/dθ.
    pub fn kinematics(&self, th: f64) -> (f64, f64) {
        let r = 0.5 * self.stroke;
        let l = self.rod;
        let s = th.sin();
        let c = th.cos();
        let q = (l * l - r * r * s * s).max(1e-12).sqrt();
        (r * (1.0 - c) + l - q, r * s * (1.0 + r * c / q))
    }
    /// Cycle angle [deg] in [−period/2, period/2): 0 = firing TDC.
    pub fn cycle_deg(&self, th: f64) -> f64 {
        (th.to_degrees() + 0.5 * self.period).rem_euclid(self.period) - 0.5 * self.period
    }
    pub fn vd(&self) -> f64 {
        self.area * self.stroke
    }
}

impl Runtime {
    pub fn new(mech: Arc<Mech>, chem: Chem) -> Runtime {
        let ns = mech.n();
        Runtime { mech, chem, ns, cfl: 0.8, chem_tmin: 700.0, fuel_y: None, vols: vec![], pipes: vec![], flows: vec![], cyls: vec![], lifts: vec![], shafts: vec![], mics: vec![], ecus: vec![], x: vec![], r: vec![], t: 0.0, substeps: 0, out: vec![], labels: vec![], report_species: vec![], pure: false, log: vec![], pending_torque: vec![], last_dt: 1.0, saved_live: std::collections::HashMap::new(), live_locked: std::collections::HashSet::new(), x0: vec![], r0: vec![], fy_buf: vec![0.0; ns], hrr_sum: vec![] }
    }

    /// Sets the opening of flow element `comp` from outside (control blocks): the fraction `open` of an orifice, the
    /// fraction `f` of a valve opened by a time function, the position `pos` [%] of a throttle that follows a time
    /// function. The value replaces the time function. False when no such element takes the value.
    pub fn set_input(&mut self, comp: &str, key: &str, v: f64) -> bool {
        if self.live_locked.contains(&(comp.to_string(), key.to_string())) {
            return true;
        }
        let mut ok = false;
        for f in self.flows.iter_mut().filter(|f| f.comp == comp) {
            match (&mut f.kind, key) {
                (FlowKind::Orifice { open, .. }, "open") => {
                    *open = FnSpec::Const { v };
                    ok = true;
                }
                (FlowKind::Valve { f: fr, cam: None, .. }, "f") => {
                    *fr = FnSpec::Const { v };
                    ok = true;
                }
                (FlowKind::Throttle(th), "pos") if th.pos.is_some() => {
                    th.pos = Some(FnSpec::Const { v });
                    ok = true;
                }
                _ => {}
            }
        }
        ok
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a gas network element (`gas_ecu` `"pedal"`,
    /// `gas_throttle` `"pos"`, `gas_valve` `"f"`, `gas_orifice` `"open"`, `gas_injector` `"flow"`, `gas_source` `"q"`).
    pub fn set_live(&mut self, comp: &str, key: &str, val: Option<f64>) {
        let lk = (comp.to_string(), key.to_string());
        if key == "pedal" {
            for e in self.ecus.iter_mut().filter(|e| e.comp == comp) {
                match val {
                    Some(v) => {
                        self.saved_live.entry(lk.clone()).or_insert_with(|| e.pedal.clone());
                        e.pedal = FnSpec::Const { v: v.clamp(0.0, 100.0) };
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            e.pedal = orig;
                        }
                    }
                }
            }
            return;
        }
        for f in self.flows.iter_mut().filter(|f| f.comp == comp) {
            match (&mut f.kind, key) {
                (FlowKind::Orifice { open, .. }, "open") => match val {
                    Some(v) => {
                        self.saved_live.entry(lk.clone()).or_insert_with(|| open.clone());
                        *open = FnSpec::Const { v: v.clamp(0.0, 1.0) };
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            *open = orig;
                        }
                    }
                },
                (FlowKind::Valve { f: fr, cam: None, .. }, "f") => match val {
                    Some(v) => {
                        self.saved_live.entry(lk.clone()).or_insert_with(|| fr.clone());
                        *fr = FnSpec::Const { v: v.clamp(0.0, 1.0) };
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            *fr = orig;
                        }
                    }
                },
                (FlowKind::Throttle(th), "pos") if th.pos.is_some() => match val {
                    Some(v) => {
                        if let Some(orig) = th.pos.clone() {
                            self.saved_live.entry(lk.clone()).or_insert(orig);
                        }
                        th.pos = Some(FnSpec::Const { v: v.clamp(0.0, 100.0) });
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            th.pos = Some(orig);
                        }
                    }
                },
                (FlowKind::Injector { flow, .. }, "flow") => match val {
                    Some(v) => {
                        self.saved_live.entry(lk.clone()).or_insert_with(|| flow.clone());
                        *flow = FnSpec::Const { v: v.max(0.0) };
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            *flow = orig;
                        }
                    }
                },
                (FlowKind::Source { q }, "q") => match val {
                    Some(v) => {
                        self.saved_live.entry(lk.clone()).or_insert_with(|| q.clone());
                        *q = FnSpec::Const { v };
                        self.live_locked.insert(lk.clone());
                    }
                    None => {
                        self.live_locked.remove(&lk);
                        if let Some(orig) = self.saved_live.remove(&lk) {
                            *q = orig;
                        }
                    }
                },
                _ => {}
            }
        }
    }

    // --------------------------------------------------------------------------------- set-up

    /// Adds a volume with initial state (p, T, Y); returns its index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_vol(&mut self, comp: &str, tag: &str, v: f64, p: f64, t: f64, y: Vec<f64>, fixed: Option<(FnSpec, FnSpec)>) -> usize {
        let off = if fixed.is_some() { usize::MAX } else { self.x.len() };
        let mix = self.mech.mix(&y);
        let rho = p / (mix.r * t);
        let m = rho * v.max(1e-12);
        if fixed.is_none() {
            self.x.push(m * mix.e(t));
            self.x.extend(y.iter().map(|yk| yk * m));
        }
        self.vols.push(Vol { comp: comp.into(), tag: tag.into(), fixed, v, dvdt: 0.0, off, p, t, rho, m, h: mix.h(t), y, mix: Some(mix), wall: None, chem: ChemKind::None, chem_t0: 0.0, q_wall: 0.0, ha_now: 0.0, q_int: 0.0, ha_int: 0.0, q_mean: 0.0, ha_mean: 0.0, hrr: 0.0, junction: false, cyl: None, thru: 0.0, mdot_acc: 0.0, hdot_acc: 0.0, mdot_int: 0.0, hdot_int: 0.0, mdot_mean: 0.0, hdot_mean: 0.0, report: true });
        self.vols.len() - 1
    }

    /// Adds a pipe from its face areas (n + 1) and length; initial uniform state.
    #[allow(clippy::too_many_arguments)]
    pub fn add_pipe(&mut self, comp: &str, len: f64, af: Vec<f64>, p: f64, t: f64, u: f64, y: &[f64]) -> usize {
        let n = af.len() - 1;
        let dx = len / n as f64;
        let ac: Vec<f64> = (0..n).map(|i| 0.5 * (af[i] + af[i + 1])).collect();
        let dh = ac.iter().map(|a| (4.0 * a / PI).sqrt()).collect();
        let off = self.x.len();
        let mix = self.mech.mix(y);
        let rho = p / (mix.r * t);
        for _ in 0..n {
            self.x.push(rho * u);
            self.x.push(rho * (mix.e(t) + 0.5 * u * u));
            self.x.extend(y.iter().map(|yk| yk * rho));
        }
        let ns = self.ns;
        self.pipes.push(Pipe {
            comp: comp.into(),
            n,
            dx,
            len,
            af,
            ac,
            dh,
            off,
            prim: vec![Prim { rho, u, p, t, c: mix.sound(t), gamma: mix.gamma(t), h: mix.h(t), cp: mix.cp(t) }; n],
            mixes: vec![mix; n],
            y: (0..n).flat_map(|_| y.iter().copied()).collect(),
            ends: [End::Wall, End::Wall],
            friction: Friction::None,
            k_len: 0.0,
            t_wall: None,
            chem: ChemKind::None,
            side: None,
            probes: vec![],
            mdot_end: [0.0; 2],
            mdot_int: [0.0; 2],
            mdot_mean: [0.0; 2],
            report: true,
            track: None,
            injected: 0.0,
            losses: true,
            fill: vec![p; n],
            q_now: 0.0,
            ha_now: 0.0,
            q_int: 0.0,
            ha_int: 0.0,
            q_mean: 0.0,
            ha_mean: 0.0,
            sl: vec![[0.0; 3]; n],
        });
        let _ = ns;
        self.pipes.len() - 1
    }

    /// Overwrites the state of pipe cells [x0, x1] with (p, T, u, Y).
    pub fn set_cells(&mut self, pipe: usize, x0: f64, x1: f64, p: f64, t: f64, u: f64, y: &[f64]) {
        let ns = self.ns;
        let pp = &self.pipes[pipe];
        let (n, dx, off) = (pp.n, pp.dx, pp.off);
        let mix = self.mech.mix(y);
        let rho = p / (mix.r * t);
        for i in 0..n {
            let xc = (i as f64 + 0.5) * dx;
            if xc < x0 || xc > x1 {
                continue;
            }
            let o = off + i * (2 + ns);
            self.x[o] = rho * u;
            self.x[o + 1] = rho * (mix.e(t) + 0.5 * u * u);
            for k in 0..ns {
                self.x[o + 2 + k] = rho * y[k];
            }
        }
    }

    pub fn add_flow(&mut self, comp: &str, a: NodeRef, b: Option<NodeRef>, cd: f64, kind: FlowKind) -> usize {
        let kind = match kind {
            FlowKind::Compressor { r_tip, area, len, psi0, hh, w, eta_max, phi_opt, phi_w, shaft, .. } => {
                let off = self.x.len();
                self.x.push(0.0);
                FlowKind::Compressor { r_tip, area, len, psi0, hh, w, eta_max, phi_opt, phi_w, shaft, off, eta: 0.0, pr: 1.0, power: 0.0, phi: 0.0 }
            }
            k => k,
        };
        self.flows.push(Flow { comp: comp.into(), a, b, cd, kind, mdot: 0.0, g: 0.0, mdot_int: 0.0, mdot_mean: 0.0, report: true, mdot_set: None });
        self.flows.len() - 1
    }

    // --------------------------------------------------------------------------------- state access

    fn derive(&mut self, t: f64) -> Result<(), String> {
        let ns = self.ns;
        let tau = t - self.t;
        // cylinder volumes from the kinematics
        for ci in 0..self.cyls.len() {
            let (v, dv, th, w, x) = self.cyl_volume(ci, tau);
            let c = &mut self.cyls[ci];
            c.theta = th;
            c.omega = w;
            c.x = x;
            let vi = c.vol;
            self.vols[vi].v = v;
            self.vols[vi].dvdt = dv;
        }
        for v in self.vols.iter_mut() {
            if let Some((fp, ft)) = &v.fixed {
                v.p = fp.eval(t);
                v.t = ft.eval(t);
                let mix = v.mix.unwrap();
                v.rho = v.p / (mix.r * v.t);
                v.h = mix.h(v.t);
                v.m = f64::INFINITY;
                continue;
            }
            let o = v.off;
            let mut m = 0.0;
            for k in 0..ns {
                m += self.x[o + 1 + k].max(0.0);
            }
            if !(m > 0.0) || !m.is_finite() {
                return Err(format!("{}{}: the gas volume emptied (mass {m:e} kg): reduce the time step or check the flow areas", v.comp, if v.tag.is_empty() { String::new() } else { format!(" {}", v.tag) }));
            }
            for k in 0..ns {
                v.y[k] = self.x[o + 1 + k].max(0.0) / m;
            }
            let mix = self.mech.mix(&v.y);
            let e = self.x[o] / m;
            v.t = mix.t_from_e(e, v.t);
            v.m = m;
            v.rho = m / v.v.max(1e-15);
            v.p = v.rho * mix.r * v.t;
            v.h = mix.h(v.t);
            v.mix = Some(mix);
            if !v.p.is_finite() || v.t > 8500.0 || v.t < 61.0 {
                return Err(format!("{}: gas state out of range (T = {:.0} K, p = {:.3e} Pa)", v.comp, v.t, v.p));
            }
        }
        for p in self.pipes.iter_mut() {
            for i in 0..p.n {
                let o = p.off + i * (2 + ns);
                let mut rho = 0.0;
                for k in 0..ns {
                    rho += self.x[o + 2 + k].max(0.0);
                }
                if !(rho > 1e-9) || !rho.is_finite() {
                    return Err(format!("{}: vacuum or divergence in cell {} of {} (density {rho:e})", p.comp, i + 1, p.n));
                }
                let yy = &mut p.y[i * ns..(i + 1) * ns];
                for k in 0..ns {
                    yy[k] = self.x[o + 2 + k].max(0.0) / rho;
                }
                let mix = self.mech.mix(yy);
                let u = self.x[o] / rho;
                let e = self.x[o + 1] / rho - 0.5 * u * u;
                let tt = mix.t_from_e(e, p.prim[i].t);
                let gamma = mix.gamma(tt);
                let pr = rho * mix.r * tt;
                if !pr.is_finite() || tt > 8500.0 || tt < 61.0 {
                    return Err(format!("{}: gas state out of range in cell {} (T = {tt:.0} K, u = {u:.0} m/s)", p.comp, i + 1));
                }
                p.prim[i] = Prim { rho, u, p: pr, t: tt, c: (gamma * pr / rho).sqrt(), gamma, h: mix.h(tt), cp: mix.cp(tt) };
                p.mixes[i] = mix;
            }
        }
        Ok(())
    }

    /// Volume, dV/dt, crank angle, speed and piston displacement of a cylinder at τ into the step.
    fn cyl_volume(&self, ci: usize, tau: f64) -> (f64, f64, f64, f64, f64) {
        let c = &self.cyls[ci];
        match &c.kin {
            Kin::Crank(si) => {
                let (th, w) = self.shafts[*si].at(tau);
                let th = th + c.phase;
                let (x, dxdth) = c.kinematics(th);
                (c.vc + c.area * x, c.area * dxdth * w, th, w, x)
            }
            Kin::Piston { s_tdc, s0, v0, a0, shaft, th_prev, w_est, .. } => {
                let s = s0 + v0 * tau + 0.5 * a0 * tau * tau;
                let v = v0 + a0 * tau;
                let x = (s_tdc - s).max(0.0);
                let (th, w) = match shaft {
                    Some(si) => {
                        let (th, w) = self.shafts[*si].at(tau);
                        (th + c.phase, w)
                    }
                    None => (th_prev + w_est * tau, *w_est),
                };
                (c.vc + c.area * x, -c.area * v, th, w, x)
            }
        }
    }

    pub(super) fn up(&self, n: NodeRef) -> Up {
        match n {
            NodeRef::Vol(i) => {
                let v = &self.vols[i];
                let mix = v.mix.unwrap();
                Up { p: v.p, p0: v.p, t0: v.t, h0: v.h, rho: v.rho, gamma: mix.gamma(v.t), r: mix.r, m: v.m }
            }
            NodeRef::End(pi, e) => {
                let p = &self.pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                let q = &p.prim[c];
                let s = if e == 0 { -1.0 } else { 1.0 };
                let uo = (s * q.u).max(0.0);
                let m2 = (uo / q.c).powi(2);
                let g = q.gamma;
                Up { p: q.p, p0: q.p * (1.0 + 0.5 * (g - 1.0) * m2).powf(g / (g - 1.0)), t0: q.t + uo * uo / (2.0 * q.cp), h0: q.h + 0.5 * q.u * q.u, rho: q.rho, gamma: g, r: p.mixes[c].r, m: q.rho * p.ac[c] * p.dx }
            }
        }
    }

    fn y_of_parts<'a>(vols: &'a [Vol], pipes: &'a [Pipe], ns: usize, n: NodeRef) -> &'a [f64] {
        match n {
            NodeRef::Vol(i) => &vols[i].y,
            NodeRef::End(pi, e) => {
                let p = &pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                &p.y[c * ns..(c + 1) * ns]
            }
        }
    }

    pub(super) fn y_of(&self, n: NodeRef) -> &[f64] {
        Self::y_of_parts(&self.vols, &self.pipes, self.ns, n)
    }

    /// Adds `dm` [kg/s] (signed, into the node) carrying total enthalpy `h0` and composition `y`.
    pub(super) fn add_to(r: &mut [f64], vols: &mut [Vol], pipes: &[Pipe], ns: usize, n: NodeRef, dm: f64, h0: f64, y: &[f64]) {
        match n {
            NodeRef::Vol(i) => {
                let v = &mut vols[i];
                v.thru += dm.abs();
                v.mdot_acc += dm;
                v.hdot_acc += dm * h0;
                if v.fixed.is_some() {
                    return;
                }
                r[v.off] += dm * h0;
                for k in 0..ns {
                    r[v.off + 1 + k] += dm * y[k];
                }
            }
            NodeRef::End(pi, e) => {
                let p = &pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                let vol = p.ac[c] * p.dx;
                let s = if e == 0 { -1.0 } else { 1.0 };
                let o = p.off + c * (2 + ns);
                let q = &p.prim[c];
                let a = p.af[if e == 0 { 0 } else { p.n }];
                r[o] += -s * dm * dm / (q.rho * a) / vol;
                r[o + 1] += dm * h0 / vol;
                for k in 0..ns {
                    r[o + 2 + k] += dm * y[k] / vol;
                }
            }
        }
    }

    /// Moves `mdot` ≥ 0 from node `from` to `to` (None: leaves the network) with the total enthalpy
    /// `h_to` delivered at `to` (defaults to the source total enthalpy).
    fn transfer(&mut self, from: NodeRef, to: Option<NodeRef>, mdot: f64, h_from: f64, h_to: f64) {
        if mdot == 0.0 {
            return;
        }
        let ns = self.ns;
        if self.fy_buf.len() != ns {
            self.fy_buf.resize(ns, 0.0);
        }
        self.fy_buf.copy_from_slice(Self::y_of_parts(&self.vols, &self.pipes, ns, from));
        Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, from, -mdot, h_from, &self.fy_buf);
        if let Some(to) = to {
            Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, to, mdot, h_to, &self.fy_buf);
        }
    }

    // --------------------------------------------------------------------------------- rates

    fn rates(&mut self, t: f64) -> Result<(), String> {
        self.derive(t)?;
        let ns = self.ns;
        self.r.clear();
        self.r.resize(self.x.len(), 0.0);
        for v in self.vols.iter_mut() {
            v.thru = 0.0;
            v.q_wall = 0.0;
            v.ha_now = 0.0;
            v.mdot_acc = 0.0;
            v.hdot_acc = 0.0;
        }
        self.pipe_rates();
        self.pipe_ends();
        self.side_rates();
        for fi in 0..self.flows.len() {
            self.flow_rate(fi, t)?;
        }
        for ci in 0..self.cyls.len() {
            self.cyl_rates(ci, t);
        }
        // volume work and wall heat
        for v in self.vols.iter_mut() {
            if v.fixed.is_some() {
                continue;
            }
            self.r[v.off] -= v.p * v.dvdt;
            if let Some((ha, tw)) = v.wall {
                let q = ha * (tw - v.t);
                v.q_wall += q;
                v.ha_now += ha;
                self.r[v.off] += q;
            }
        }
        let _ = ns;
        Ok(())
    }

    fn pipe_rates(&mut self) {
        let ns = self.ns;
        let r = &mut self.r;
        for p in &mut self.pipes {
            let n = p.n;
            if p.sl.len() != n {
                p.sl.resize(n, [0.0; 3]);
            }
            // limited slopes of ρ, u, p (reusing per-pipe scratch buffer)
            if n > 0 {
                p.sl[0] = [0.0; 3];
                p.sl[n - 1] = [0.0; 3];
                for i in 1..n.saturating_sub(1) {
                    let (a, b, c) = (&p.prim[i - 1], &p.prim[i], &p.prim[i + 1]);
                    p.sl[i] = [
                        minmod(b.rho - a.rho, c.rho - b.rho),
                        minmod(b.u - a.u, c.u - b.u),
                        minmod(b.p - a.p, c.p - b.p),
                    ];
                }
            }
            let mix = &p.mixes;
            let prim = &p.prim;
            let sl = &p.sl;
            let face = |i: usize, side: f64| -> (f64, f64, f64, f64, f64) {
                let q = &prim[i];
                let s = sl[i];
                let rho = (q.rho + 0.5 * side * s[0]).max(1e-6 * q.rho);
                let u = q.u + 0.5 * side * s[1];
                let pr = (q.p + 0.5 * side * s[2]).max(1e-6 * q.p);
                let tt = pr / (rho * mix[i].r);
                let e = mix[i].e(tt);
                (rho, u, pr, (q.gamma * pr / rho).sqrt(), rho * (e + 0.5 * u * u))
            };
            for f in 1..n {
                let fl = hllc(face(f - 1, 1.0), face(f, -1.0));
                let up = if fl[0] >= 0.0 { f - 1 } else { f };
                let fy = &p.y[up * ns..(up + 1) * ns];
                let a = p.af[f];
                let (ol, or) = (p.off + (f - 1) * (2 + ns), p.off + f * (2 + ns));
                let (vl, vr) = (p.ac[f - 1] * p.dx, p.ac[f] * p.dx);
                r[ol] -= a * fl[1] / vl;
                r[ol + 1] -= a * fl[2] / vl;
                r[or] += a * fl[1] / vr;
                r[or + 1] += a * fl[2] / vr;
                for k in 0..ns {
                    let m = a * fl[0] * fy[k];
                    r[ol + 2 + k] -= m / vl;
                    r[or + 2 + k] += m / vr;
                }
            }
            // sources: area change, friction, wall heat
            let (mut q_sum, mut ha_sum) = (0.0, 0.0);
            for i in 0..n {
                let q = &p.prim[i];
                let o = p.off + i * (2 + ns);
                let vol = p.ac[i] * p.dx;
                r[o] += q.p * (p.af[i + 1] - p.af[i]) / vol;
                let d = p.dh[i];
                let mu = super::thermo::viscosity(q.t);
                let re = q.rho * q.u.abs() * d / mu;
                let fd = match p.friction {
                    Friction::None => 0.0,
                    Friction::Darcy(f) => f,
                    Friction::Blasius => {
                        // laminar 64/Re below Re = 2300 (capped at Re = 1 to keep drag continuous at low Re),
                        // Blasius above 4000, linear blend in between (transition)
                        let re_eff = re.max(1.0);
                        let w = ((re - 2300.0) / 1700.0).clamp(0.0, 1.0);
                        (1.0 - w) * 64.0 / re_eff + w * 0.316 * re_eff.powf(-0.25)
                    }
                };
                let kk = fd / d + p.k_len;
                if kk > 0.0 {
                    r[o] -= 0.5 * kk * q.rho * q.u * q.u.abs();
                }
                if let Some(tw) = p.t_wall {
                    let pr_n: f64 = 0.7;
                    // fully developed laminar Nu = 3.66 below Re = 2300, Dittus–Boelter above 4000, linear blend in between
                    let w = ((re - 2300.0) / 1700.0).clamp(0.0, 1.0);
                    let nu = (1.0 - w) * 3.66 + w * 0.023 * re.max(1.0).powf(0.8) * pr_n.powf(0.4);
                    let k = mu * q.cp / pr_n;
                    // h·(perimeter/area) per unit volume
                    let hv = nu * k / d * 4.0 / d;
                    r[o + 1] += hv * (tw - q.t);
                    q_sum += hv * vol * (tw - q.t);
                    ha_sum += hv * vol;
                }
            }
            p.q_now = q_sum;
            p.ha_now = ha_sum;
        }
    }

    fn pipe_ends(&mut self) {
        let ns = self.ns;
        let np = self.pipes.len();
        if self.fy_buf.len() != ns {
            self.fy_buf.resize(ns, 0.0);
        }
        let w_of = |q: &Prim, mix: &Mix, u: f64| (q.rho, u, q.p, q.c, q.rho * (mix.e(q.t) + 0.5 * u * u));
        for pi in 0..np {
            for e in 0..2 {
                let p = &self.pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                let s = if e == 0 { -1.0 } else { 1.0 };
                let a_end = p.af[if e == 0 { 0 } else { p.n }];
                let vol = p.ac[c] * p.dx;
                let o = p.off + c * (2 + ns);
                let q = p.prim[c];
                let mix = p.mixes[c];
                match p.ends[e] {
                    End::Wall | End::Flow => {
                        // reflecting wall: the pressure acts on the end face
                        self.r[o] += -s * q.p * a_end / vol;
                        self.pipes[pi].mdot_end[e] = 0.0;
                    }
                    End::Vol(vi) => {
                        // characteristic open-end boundary: outflow at the volume pressure,
                        // inflow isentropic from the volume's stagnation state (choked when sonic)
                        let v = &self.vols[vi];
                        let vm = v.mix.unwrap();
                        let (mo, fmom, fen) = open_end(&q, &mix, s * q.u, v.p, v.t, v.h, &vm);
                        if mo >= 0.0 {
                            self.fy_buf.copy_from_slice(&p.y[c * ns..(c + 1) * ns]);
                        } else {
                            self.fy_buf.copy_from_slice(&v.y);
                        }
                        self.r[o] += -s * fmom * a_end / vol;
                        self.r[o + 1] -= fen * a_end / vol;
                        let mo = mo * a_end;
                        for k in 0..ns {
                            self.r[o + 2 + k] -= mo * self.fy_buf[k] / vol;
                        }
                        self.pipes[pi].mdot_end[e] = s * mo;
                        let vv = &mut self.vols[vi];
                        vv.thru += mo.abs();
                        vv.mdot_acc += mo;
                        vv.hdot_acc += fen * a_end;
                        if vv.fixed.is_none() {
                            self.r[vv.off] += fen * a_end;
                            for k in 0..ns {
                                self.r[vv.off + 1 + k] += mo * self.fy_buf[k];
                            }
                        }
                    }
                    End::Pipe(pj, ej) => {
                        if (pj, ej) < (pi, e) {
                            continue;
                        }
                        let p2 = &self.pipes[pj];
                        let c2 = if ej == 0 { 0 } else { p2.n - 1 };
                        let s2 = if ej == 0 { -1.0 } else { 1.0 };
                        let a2 = p2.af[if ej == 0 { 0 } else { p2.n }];
                        let vol2 = p2.ac[c2] * p2.dx;
                        let o2 = p2.off + c2 * (2 + ns);
                        let q2 = p2.prim[c2];
                        let f = hllc(w_of(&q, &mix, s * q.u), w_of(&q2, &p2.mixes[c2], -s2 * q2.u));
                        let amin = a_end.min(a2);
                        let mo = f[0] * amin;
                        if mo >= 0.0 {
                            self.fy_buf.copy_from_slice(&p.y[c * ns..(c + 1) * ns]);
                        } else {
                            self.fy_buf.copy_from_slice(&p2.y[c2 * ns..(c2 + 1) * ns]);
                        }
                        // pipe 1 (flux leaving), the larger end carries the pressure on its annular wall
                        self.r[o] += -s * (f[1] * amin + q.p * (a_end - amin)) / vol;
                        self.r[o + 1] -= f[2] * amin / vol;
                        self.r[o2] += -s2 * (f[1] * amin + q2.p * (a2 - amin)) / vol2;
                        self.r[o2 + 1] += f[2] * amin / vol2;
                        for k in 0..ns {
                            self.r[o + 2 + k] -= mo * self.fy_buf[k] / vol;
                            self.r[o2 + 2 + k] += mo * self.fy_buf[k] / vol2;
                        }
                        self.pipes[pi].mdot_end[e] = s * mo;
                        self.pipes[pj].mdot_end[ej] = -s2 * mo;
                    }
                }
            }
        }
    }

    /// Distributed injection from a feed node and distributed exit of reactive ducts.
    fn side_rates(&mut self) {
        let ns = self.ns;
        for pi in 0..self.pipes.len() {
            let Some(side) = &self.pipes[pi].side else { continue };
            let (feed, exit, inj, out) = (side.feed, side.exit, side.inj, side.out);
            let n = self.pipes[pi].n;
            let dx = self.pipes[pi].dx;
            let fup = feed.map(|f| (self.up(f), self.y_of(f).to_vec()));
            let pex = exit.map(|x| self.up(x).p);
            let mut m_in = 0.0;
            let mut m_out = 0.0;
            let mut refilled: Vec<(usize, f64)> = vec![];
            for i in 0..n {
                let p = &self.pipes[pi];
                let q = p.prim[i];
                let vol = p.ac[i] * p.dx;
                let o = p.off + i * (2 + ns);
                if let Some((u, y)) = &fup
                    && u.p0 > q.p && inj > 0.0 {
                        let (psi, _) = orifice_psi(q.p / u.p0, u.gamma);
                        let md = inj * dx * u.p0 / (u.r * u.t0).sqrt() * psi;
                        self.r[o + 1] += md * u.h0 / vol;
                        for k in 0..ns {
                            self.r[o + 2 + k] += md * y[k] / vol;
                        }
                        m_in += md;
                        refilled.push((i, q.p));
                    }
                if let Some(pe) = pex
                    && q.p > pe && out > 0.0 {
                        let (psi, _) = orifice_psi(pe / q.p, q.gamma);
                        let md = out * dx * q.p / (p.mixes[i].r * q.t).sqrt() * psi;
                        let h0 = q.h + 0.5 * q.u * q.u;
                        self.r[o] -= md * q.u / vol;
                        self.r[o + 1] -= md * h0 / vol;
                        for k in 0..ns {
                            self.r[o + 2 + k] -= md * p.y[i * ns + k] / vol;
                        }
                        if let Some(NodeRef::Vol(vi)) = exit {
                            let vv = &mut self.vols[vi];
                            vv.thru += md;
                            vv.mdot_acc += md;
                            vv.hdot_acc += md * h0;
                            if vv.fixed.is_none() {
                                self.r[vv.off] += md * h0;
                                for k in 0..ns {
                                    self.r[vv.off + 1 + k] += md * p.y[i * ns + k];
                                }
                            }
                        }
                        m_out += md;
                    }
            }
            if let (Some(f), Some((u, y))) = (feed, fup) {
                Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, f, -m_in, u.h0, &y);
            }
            self.pipes[pi].injected = m_in;
            for (i, pf) in refilled {
                self.pipes[pi].fill[i] = pf;
            }
            let _ = m_out;
        }
    }

    fn orifice(&mut self, fi: usize, cda: f64, check: bool) {
        let (a, b) = (self.flows[fi].a, self.flows[fi].b);
        let Some(b) = b else { return };
        if cda <= 0.0 {
            self.flows[fi].mdot = 0.0;
            self.flows[fi].g = 0.0;
            return;
        }
        let (ua, ub) = (self.up(a), self.up(b));
        let (from, to, up, pd, sign) = if ua.p0 >= ub.p0 { (a, b, ua, ub.p, 1.0) } else { (b, a, ub, ua.p, -1.0) };
        if check && sign < 0.0 {
            self.flows[fi].mdot = 0.0;
            self.flows[fi].g = 0.0;
            return;
        }
        let (psi, slope) = orifice_psi(pd / up.p0, up.gamma);
        let k = cda * up.p0 / (up.r * up.t0).sqrt();
        let md = k * psi;
        self.flows[fi].mdot = sign * md;
        self.flows[fi].g = k * slope / up.p0;
        self.transfer(from, Some(to), md, up.h0, up.h0);
    }

    /// Mass flow of a nozzle (throat flow area `cda`, exit-to-throat area ratio `ar`) between its two nodes:
    /// like [`Self::orifice`] but with the flow function of [`nozzle_psi`], so the throat stays choked while
    /// the back pressure is below the first critical pressure. No reverse flow.
    fn nozzle_flow(&mut self, fi: usize, cda: f64, ar: f64) {
        let (a, b) = (self.flows[fi].a, self.flows[fi].b);
        let Some(b) = b else { return };
        self.flows[fi].mdot = 0.0;
        self.flows[fi].g = 0.0;
        if cda <= 0.0 {
            return;
        }
        let (ua, ub) = (self.up(a), self.up(b));
        if ua.p0 < ub.p0 {
            return;
        }
        let (psi, slope) = nozzle_psi(ub.p / ua.p0, ua.gamma, ar);
        let k = cda * ua.p0 / (ua.r * ua.t0).sqrt();
        let md = k * psi;
        self.flows[fi].mdot = md;
        self.flows[fi].g = k * slope / ua.p0;
        self.transfer(a, Some(b), md, ua.h0, ua.h0);
    }

    fn flow_rate(&mut self, fi: usize, t: f64) -> Result<(), String> {
        let tau = t - self.t;
        let cd = self.flows[fi].cd;
        match &self.flows[fi].kind {
            FlowKind::Orifice { area, open } => {
                let cda = cd * area * open.eval(t).clamp(0.0, 1.0);
                self.orifice(fi, cda, false);
            }
            FlowKind::Valve { area, f, cam, check } => {
                let frac = match cam {
                    Some((si, period)) => {
                        let (th, _) = self.shafts[*si].at(tau);
                        f.eval((th.to_degrees() + 0.5 * period).rem_euclid(*period) - 0.5 * period)
                    }
                    None => f.eval(t),
                };
                let (cda, check) = (cd * area * frac.clamp(0.0, 1.0), *check);
                self.orifice(fi, cda, check);
            }
            FlowKind::CylValve { cyl, which } => {
                let (cyl, which) = (*cyl, *which);
                let c = &self.cyls[cyl];
                let vd = &c.valves[which];
                let lift = match c.ext[which] {
                    Some(k) => self.lifts[k].at(t),
                    None => lift_of(c.cycle_deg(c.theta), vd, c.period),
                };
                let area = (PI * vd.d * lift).min(0.25 * PI * vd.d * vd.d) * vd.n;
                self.cyls[cyl].lift[which] = lift;
                self.orifice(fi, cd * area, false);
            }
            FlowKind::Nozzle { at, ae, .. } => {
                let (at, ae) = (*at, *ae);
                // exit area of the diverging section (a nozzle without one ends at its throat)
                let diverging = ae > at * 1.0001;
                let ar = if diverging { ae / at } else { 1.0 };
                self.nozzle_flow(fi, cd * at, ar);
                let f = &self.flows[fi];
                let (up, pb) = (self.up(f.a), f.b.map(|b| self.up(b).p).unwrap_or(101325.0));
                let md = f.mdot.max(0.0);
                let g = up.gamma;
                let a_h = 0.5 * (g - 1.0);
                let pr = pb / up.p0;
                let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
                let p_of = |m: f64| up.p0 * (1.0 + a_h * m * m).powf(-g / (g - 1.0));
                // exit Mach number and static pressure of the regimes of the back pressure pb:
                //  pb >= p_sub (first critical): subsonic isentropic flow, exit pressure = pb
                //  p_s2e < pb < p_sub: choked throat, normal shock in the diverging section, subsonic exit at pb
                //  pb <= p_s2e (shock at the exit plane): supersonic exit at the isentropic pressure p_s
                let (me, pe, a_exit) = if !diverging {
                    if pr < crit { (1.0, p_of(1.0), ae) } else { (((2.0 / (g - 1.0)) * (pr.powf(-(g - 1.0) / g) - 1.0)).max(0.0).sqrt(), pb, ae.max(at)) }
                } else {
                    let (m_sub, m_sup) = nozzle_mach(ar, g);
                    let p_sub = p_of(m_sub);
                    let p_s = p_of(m_sup);
                    let p_s2e = p_s * (1.0 + 2.0 * g / (g + 1.0) * (m_sup * m_sup - 1.0));
                    if pb >= p_sub {
                        (((2.0 / (g - 1.0)) * (pr.powf(-(g - 1.0) / g) - 1.0)).max(0.0).sqrt(), pb, ae)
                    } else if pb > p_s2e {
                        // adiabatic flow behind the shock keeps T0; mass conservation at the exit plane,
                        // ṁ sqrt(R T0) / (A_e pb sqrt γ) = M (1 + (γ−1)/2 M²)^½, is a quadratic in M²
                        let psi_c = (2.0 * g / (g - 1.0) * (crit.powf(2.0 / g) - crit.powf((g + 1.0) / g))).max(0.0).sqrt();
                        let phi = cd * at * psi_c * up.p0 / (ae * pb * g.sqrt());
                        let m2 = ((1.0 + 4.0 * a_h * phi * phi).sqrt() - 1.0) / (2.0 * a_h);
                        (m2.max(0.0).sqrt(), pb, ae)
                    } else {
                        (m_sup, p_s, ae)
                    }
                };
                let te = up.t0 / (1.0 + a_h * me * me);
                let ue = me * (g * up.r * te).sqrt();
                let thrust = md * ue + (pe - pb).max(-pb) * a_exit * if md > 0.0 { 1.0 } else { 0.0 };
                if let FlowKind::Nozzle { thrust: th, ue: u, me: mm, .. } = &mut self.flows[fi].kind {
                    *th = thrust;
                    *u = ue;
                    *mm = me;
                }
            }
            FlowKind::Turbine { area, r_tip, eta_max, bsr_opt, shaft, .. } => {
                let (area, r_tip, eta_max, bsr_opt, shaft) = (*area, *r_tip, *eta_max, *bsr_opt, *shaft);
                let (a, b) = (self.flows[fi].a, self.flows[fi].b.unwrap());
                let (ua, ub) = (self.up(a), self.up(b));
                let (_, w) = self.shafts[shaft].at(tau);
                if ua.p0 >= ub.p0 {
                    let (psi, slope) = orifice_psi(ub.p / ua.p0, ua.gamma);
                    let k = cd * area * ua.p0 / (ua.r * ua.t0).sqrt();
                    let md = k * psi;
                    let mix = match a {
                        NodeRef::Vol(i) => self.vols[i].mix.unwrap(),
                        NodeRef::End(pi, e) => self.pipes[pi].mixes[if e == 0 { 0 } else { self.pipes[pi].n - 1 }],
                    };
                    let tis = mix.t_isentropic(ua.t0, ua.p0, ub.p);
                    let dh_is = (mix.h(ua.t0) - mix.h(tis)).max(0.0);
                    let c_is = (2.0 * dh_is).sqrt().max(1e-6);
                    let bsr = w.abs() * r_tip / c_is;
                    let eta_cap = eta_max.clamp(1e-3, 1.0);
                    let eta = (eta_cap * (1.0 - ((bsr - bsr_opt) / bsr_opt).powi(2))).clamp(0.0, eta_cap);
                    // torque bounded near standstill; the gas gives exactly the shaft power torque·ω
                    let w_eff = w.abs().max(0.05 * c_is / r_tip);
                    let wsp_ideal = eta * dh_is;
                    let wsp = wsp_ideal * w.abs() / w_eff;
                    let power = md * wsp;
                    let sgn = if w < 0.0 { -1.0 } else { 1.0 };
                    if let FlowKind::Turbine { eta: e, pr, power: pw, .. } = &mut self.flows[fi].kind {
                        *e = eta;
                        *pr = ua.p0 / ub.p;
                        *pw = power;
                    }
                    self.flows[fi].mdot = md;
                    self.flows[fi].g = k * slope / ua.p0;
                    self.transfer(a, Some(b), md, ua.h0, ua.h0 - wsp);
                    self.shaft_torque(shaft, sgn * md * wsp_ideal / w_eff);
                } else {
                    // reverse flow: a plain restriction
                    let (psi, slope) = orifice_psi(ua.p / ub.p0, ub.gamma);
                    let k = cd * area * ub.p0 / (ub.r * ub.t0).sqrt();
                    let md = k * psi;
                    self.flows[fi].mdot = -md;
                    self.flows[fi].g = k * slope / ub.p0;
                    self.transfer(b, Some(a), md, ub.h0, ub.h0);
                }
            }
            FlowKind::Compressor { r_tip, area, len, psi0, hh, w: ww, eta_max, phi_opt, phi_w, shaft, off, .. } => {
                let (r_tip, area, len, psi0, hh, ww, eta_max, phi_opt, phi_w, shaft, off) = (*r_tip, *area, *len, *psi0, *hh, *ww, *eta_max, *phi_opt, *phi_w, *shaft, *off);
                let (a, b) = (self.flows[fi].a, self.flows[fi].b.unwrap());
                let (ua, ub) = (self.up(a), self.up(b));
                let (_, w) = self.shafts[shaft].at(tau);
                let md = self.x[off];
                let u = w.abs() * r_tip;
                let rho = ua.rho;
                // Moore–Greitzer cubic in s = Φ/W − 1, linear beyond its range (finite at standstill)
                let (s_lo, s_hi) = (-2.0, 2.2);
                let f = |s: f64| 1.0 + 1.5 * s - 0.5 * s * s * s;
                let df = |s: f64| 1.5 - 1.5 * s * s;
                let phi = if u > 1e-9 { md / (rho * area * u) } else { f64::INFINITY * md.signum() };
                let s = phi / ww - 1.0;
                let dp_c = if s.is_finite() && (s_lo..=s_hi).contains(&s) {
                    rho * u * u * (psi0 + hh * f(s))
                } else {
                    let sm = if md >= 0.0 { s_hi } else { s_lo };
                    let phim = (sm + 1.0) * ww;
                    rho * u * u * (psi0 + hh * f(sm)) + hh * df(sm) / ww * (u * md / area - rho * u * u * phim)
                };
                let vel = md / (rho * area);
                let dp = dp_c - 0.25 * rho * vel * vel.abs();
                self.r[off] += area / len * (dp - (ub.p - ua.p0));
                let mix = match a {
                    NodeRef::Vol(i) => self.vols[i].mix.unwrap(),
                    NodeRef::End(pi, e) => self.pipes[pi].mixes[if e == 0 { 0 } else { self.pipes[pi].n - 1 }],
                };
                let pr_c = ((ua.p0 + dp.max(0.0)) / ua.p0).max(1.0);
                let eta_cap = eta_max.clamp(1e-3, 1.0);
                let eta_floor = 0.3_f64.min(eta_cap);
                let eta = if s.is_finite() { (eta_cap * (1.0 - ((phi - phi_opt) / phi_w).powi(2))).clamp(eta_floor, eta_cap) } else { eta_floor };
                let tis = mix.t_isentropic(ua.t0, ua.p0, ua.p0 * pr_c);
                let dh_req = (mix.h(tis) - mix.h(ua.t0)).max(0.0) / eta;
                // load torque against the rotation; near standstill the torque is bounded and the gas
                // receives exactly the shaft power torque·ω (energy conserved at every speed)
                let w_eff = w.abs().max(10.0);
                let dh = dh_req * w.abs() / w_eff;
                let (power, g) = if md >= 0.0 {
                    self.transfer(a, Some(b), md, ua.h0, ua.h0 + dh);
                    (md * dh, 0.0)
                } else {
                    self.transfer(b, Some(a), -md, ub.h0, ub.h0);
                    (0.0, 0.0)
                };
                let sgn = if w < 0.0 { -1.0 } else { 1.0 };
                self.shaft_torque(shaft, -sgn * md.max(0.0) * dh_req / w_eff);
                self.flows[fi].mdot = md;
                self.flows[fi].g = g;
                if let FlowKind::Compressor { eta: e, pr, power: pw, phi: ph, .. } = &mut self.flows[fi].kind {
                    *e = eta;
                    *pr = ub.p / ua.p0;
                    *pw = power;
                    *ph = if phi.is_finite() { phi } else { 0.0 };
                }
                // inertia of the duct column: ω_duct² = (A/L)·(γ p / m) bounds the step
                let _ = len;
            }
            FlowKind::Injector { flow, y, h, .. } => {
                let md = flow.eval(t).max(0.0);
                let (y, h) = (y.clone(), *h);
                let a = self.flows[fi].a;
                let ns = self.ns;
                Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, a, md, h, &y);
                self.flows[fi].mdot = md;
            }
            FlowKind::Throttle(th) => {
                let cda = cd * th.area();
                self.orifice(fi, cda, false);
            }
            FlowKind::FuelInj(_) => self.injector_rate(fi, t),
            FlowKind::Source { q } => {
                let qq = q.eval(t);
                let a = self.flows[fi].a;
                let up = self.up(a);
                let md = self.flows[fi].mdot_set.unwrap_or(up.rho * qq);
                let y = self.y_of(a).to_vec();
                let ns = self.ns;
                Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, a, md, up.h0, &y);
                self.flows[fi].mdot = md;
            }
        }
        Ok(())
    }

    /// Torque of the current rate evaluation on a shaft (integrated in `accumulate`).
    fn shaft_torque(&mut self, shaft: usize, torque: f64) {
        self.pending_torque.push((shaft, torque));
    }

    fn cyl_rates(&mut self, ci: usize, t: f64) {
        let c = &self.cyls[ci];
        let v = &self.vols[c.vol];
        let (p, tt) = (v.p, v.t);
        let gauge = p - c.p_cc;
        // indicated torque / piston force
        let (_, dxdth) = c.kinematics(c.theta);
        let mut torque = gauge * c.area * dxdth;
        // engine friction (Chen–Flynn FMEP) against the rotation
        let t_fric = match (c.friction, &c.kin) {
            (Some(mult), Kin::Crank(_)) => {
                let sp_m = 2.0 * c.stroke * c.omega.abs() / (2.0 * PI);
                let pmax = c.last.as_ref().map(|s| s.pmax * 1e-5).unwrap_or(40.0);
                let fmep = mult * (0.4 + 0.005 * pmax + 0.09 * sp_m + 0.0009 * sp_m * sp_m) * 1e5;
                // per cycle: FMEP·V_d = T_f·(cycle angle in rad)
                -fmep * c.vd() / c.period.to_radians() * (c.omega / 2.0).tanh()
            }
            _ => 0.0,
        };
        torque += t_fric;
        let force = gauge * c.area;
        // wall heat transfer
        let (model, tw, mult) = c.ht;
        let sp = c.stroke * c.omega.abs() / PI;
        let phi = c.cycle_deg(c.theta);
        let open = (0..2).any(|w| if c.ext[w].is_some() { c.lift[w] > 1e-5 } else { lift_of(phi, &c.valves[w], c.period) > 0.0 });
        let h = match model {
            1 => {
                let mut w = if open { 6.18 } else { 2.28 } * sp;
                // combustion term of the closed cycle: from the start of combustion (any model, also
                // auto-ignition) through the expansion until the exhaust valve opens
                if let (Some((p1, v1, t1)), false, true) = (c.ivc, open, c.comb_seen) {
                    let pm = p1 * (v1 / v.v).powf(1.32);
                    w += 3.24e-3 * c.vd() * t1 / (p1 * v1) * (p - pm).max(0.0);
                }
                3.26 * c.bore.powf(-0.2) * (p / 1000.0).powf(0.8) * tt.powf(-0.55) * w.max(0.1).powf(0.8)
            }
            2 => 130.0 * v.v.powf(-0.06) * (p / 1e5).powf(0.8) * tt.powf(-0.4) * (sp + 1.4).powf(0.8),
            _ => 0.0,
        };
        // cylinder head and piston crown, and the liner over the whole gas height (clearance included): 4·V/B
        let area = 0.5 * PI * c.bore * c.bore + 4.0 * v.v / c.bore;
        let q = mult * h * area * (tw - tt);
        let off = v.off;
        let vi = c.vol;
        self.r[off] += q;
        self.vols[vi].q_wall += q;
        self.vols[vi].ha_now += mult * h * area;
        // direct injection
        if let Some((y, mass, soi, dur, hf)) = &c.di {
            let pos = (phi - soi).rem_euclid(c.period);
            if pos < *dur && *dur > 0.0 {
                let md = mass / (dur.to_radians() / c.omega.abs().max(1e-6));
                let ns = self.ns;
                let (y, hf) = (y.clone(), *hf);
                Self::add_to(&mut self.r, &mut self.vols, &self.pipes, ns, NodeRef::Vol(vi), md, hf, &y);
            }
        }
        let c = &mut self.cyls[ci];
        c.torque = torque;
        c.t_fric = t_fric;
        c.force = force;
        c.h_coef = h;
        c.q_wall = q;
        let _ = t;
    }

    // --------------------------------------------------------------------------------- stepping

    /// Equivalence ratio of gas `y` (with the engine's fuel stream when known, see [`Mech::phi_stream`]).
    pub(super) fn phi_of(&self, y: &[f64]) -> f64 {
        match &self.fuel_y {
            Some(f) => self.mech.phi_stream(y, f),
            None => self.mech.phi(y),
        }
    }

    fn max_step(&self, left: f64) -> f64 {
        let mut h = left;
        for p in &self.pipes {
            for q in &p.prim {
                h = h.min(self.cfl * p.dx / (q.u.abs() + q.c));
            }
        }
        for v in &self.vols {
            if v.fixed.is_none() && v.thru > 0.0 {
                h = h.min(0.2 * v.m / v.thru);
            }
        }
        for f in &self.flows {
            if f.g <= 0.0 {
                continue;
            }
            let stiff = |n: NodeRef| -> f64 {
                let u = self.up(n);
                if u.m.is_finite() { u.gamma * u.p / u.m } else { 0.0 }
            };
            let k = stiff(f.a) + f.b.map(stiff).unwrap_or(0.0);
            if k > 0.0 {
                h = h.min(0.8 / (f.g * k));
            }
        }
        // compressor duct columns
        for f in &self.flows {
            if let FlowKind::Compressor { area, len, .. } = &f.kind {
                let k = |n: NodeRef| -> f64 {
                    let u = self.up(n);
                    if u.m.is_finite() { u.gamma * u.p / u.m } else { 0.0 }
                };
                let w2 = area / len * (k(f.a) + f.b.map(k).unwrap_or(0.0));
                if w2 > 0.0 {
                    h = h.min(0.5 / w2.sqrt());
                }
            }
        }
        h
    }

    fn accumulate(&mut self, w: f64) {
        for v in self.vols.iter_mut() {
            v.mdot_int += w * v.mdot_acc;
            v.hdot_int += w * v.hdot_acc;
            v.q_int += w * v.q_wall;
            v.ha_int += w * v.ha_now;
        }
        for p in self.pipes.iter_mut() {
            for e in 0..2 {
                p.mdot_int[e] += w * p.mdot_end[e];
            }
            p.q_int += w * p.q_now;
            p.ha_int += w * p.ha_now;
        }
        for f in self.flows.iter_mut() {
            f.mdot_int += w * f.mdot;
            match &mut f.kind {
                FlowKind::Nozzle { thrust, t_int, .. } => *t_int += w * *thrust,
                FlowKind::Injector { total, .. } => *total += w * f.mdot,
                _ => {}
            }
        }
        for c in self.cyls.iter_mut() {
            // indicated work ∮p·dV with the weights of the Runge–Kutta stages (second order in time)
            let v = &self.vols[c.vol];
            c.cyc_work += w * v.p * v.dvdt;
            match &mut c.kin {
                Kin::Crank(si) => self.shafts[*si].t_int += w * c.torque,
                Kin::Piston { f_int, .. } => *f_int += w * c.force,
            }
        }
        for (s, tq) in std::mem::take(&mut self.pending_torque) {
            self.shafts[s].t_int += w * tq;
        }
    }

    /// Chemistry calls per study step. The flow (and wall heat) of a volume is integrated continuously while its
    /// chemistry is operator-split, which is first order in dt / τ for a volume whose gas is renewed within a few
    /// steps (τ = residence time): a stirred reactor then runs too hot and leaks unburned fuel. A reactive volume
    /// with through-flow gets sub-steps of at most 2 % of its residence time (at most 20 per step). Models with
    /// cylinders (crank-angle events inside the chemistry) keep one call per step, as do closed volumes. A
    /// reactive pipe gets a chemistry call at least once per transit time of a cell at its fastest flow speed
    /// (at most 20 per step), so that the gas does not cross many cells between two calls.
    fn chem_substeps(&self, dt: f64) -> usize {
        if !self.cyls.is_empty() {
            return 1;
        }
        let mut k = 1.0f64;
        for p in self.pipes.iter().filter(|p| p.chem != ChemKind::None) {
            let u = p.prim.iter().map(|q| q.u.abs()).fold(0.0, f64::max);
            if u.is_finite() && p.dx > 0.0 {
                k = k.max(dt * u / p.dx);
            }
        }
        for v in &self.vols {
            if v.fixed.is_none() && v.chem != ChemKind::None && v.thru > 0.0 && v.m.is_finite() && v.m > 0.0 {
                // thru counts the mass flowing in plus the mass flowing out: m / thru is half the residence time
                k = k.max(dt * v.thru / (0.04 * v.m));
            }
        }
        (k.ceil() as usize).clamp(1, 20)
    }

    /// Advances the network from `self.t` by `dt` (one study step).
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        self.last_dt = dt;
        self.engine_control(self.t, dt);
        self.begin_step(dt);
        let t0 = self.t;
        let end = t0 + dt;
        let mut guard = 0usize;
        // chemistry sub-steps: the flow is integrated continuously but the chemistry is operator-split, so a volume
        // that renews its gas within a few steps (stirred reactor) gets the chemistry several times per study step
        let n_sub = self.chem_substeps(dt);
        let h_sub = dt / n_sub as f64;
        let nx = self.x.len();
        if self.x0.len() != nx {
            self.x0.resize(nx, 0.0);
        }
        if self.r0.len() != nx {
            self.r0.resize(nx, 0.0);
        }
        if n_sub > 1 {
            self.hrr_sum.clear();
            self.hrr_sum.resize(self.vols.len(), 0.0);
        }
        for s in 0..n_sub {
            let t_a = t0 + s as f64 * h_sub;
            let end_s = if s + 1 == n_sub { end } else { t_a + h_sub };
            let mut tt = t_a;
            while tt < end_s - 1e-15 * dt.max(1.0) {
                guard += 1;
                if guard > 5_000_000 {
                    return Err("gas dynamics: too many sub-steps".into());
                }
                self.pending_torque.clear();
                self.rates(tt)?;
                let left = end_s - tt;
                let h = self.max_step(left).min(left);
                // no floor on the step: the acoustic CFL and the stability limits of the flows are binding. A step
                // that collapses (a stiff or unstable state) stops the run instead of crawling for ever
                if h < 1e-12 && h < left {
                    return Err(format!("gas dynamics: the stable time step collapsed to {h:.2e} s at t = {tt:.6} s (stiff or unstable state)"));
                }
                self.x0.copy_from_slice(&self.x);
                self.r0.copy_from_slice(&self.r);
                self.accumulate(0.5 * h);
                for i in 0..self.x.len() {
                    self.x[i] = self.x0[i] + h * self.r0[i];
                }
                self.pending_torque.clear();
                self.rates(tt + h)?;
                self.accumulate(0.5 * h);
                for i in 0..self.x.len() {
                    self.x[i] = 0.5 * (self.x0[i] + self.x[i] + h * self.r[i]);
                }
                tt += h;
                self.substeps += 1;
            }
            self.t = end_s;
            self.derive(end_s)?;
            self.chemistry(t_a, end_s - t_a)?;
            self.derive(end_s)?;
            if n_sub > 1 {
                for (i, v) in self.vols.iter().enumerate() {
                    self.hrr_sum[i] += v.hrr * (end_s - t_a);
                }
            }
        }
        if n_sub > 1 {
            // heat release rate reported as the mean over the study step
            for (v, s) in self.vols.iter_mut().zip(&self.hrr_sum) {
                v.hrr = s / dt;
            }
        }
        self.end_step(dt);
        self.outputs();
        Ok(())
    }

    fn begin_step(&mut self, dt: f64) {
        for v in self.vols.iter_mut() {
            v.mdot_int = 0.0;
            v.hdot_int = 0.0;
            v.q_int = 0.0;
            v.ha_int = 0.0;
        }
        for p in self.pipes.iter_mut() {
            p.mdot_int = [0.0; 2];
            p.q_int = 0.0;
            p.ha_int = 0.0;
        }
        for f in self.flows.iter_mut() {
            f.mdot_int = 0.0;
            if let FlowKind::Nozzle { t_int, .. } = &mut f.kind {
                *t_int = 0.0;
            }
        }
        for s in self.shafts.iter_mut() {
            s.t_int = 0.0;
        }
        for c in self.cyls.iter_mut() {
            if let Kin::Piston { f_int, s_tdc, s0, v0, shaft: None, th_prev, w_est, .. } = &mut c.kin {
                *f_int = 0.0;
                // crank angle from the piston motion (unwrapped): cos θ from the crank triangle
                let r = 0.5 * c.stroke;
                let l = c.rod;
                let x = (*s_tdc - *s0).clamp(0.0, 2.0 * r);
                let d = r + l - x;
                let cth = ((r * r + d * d - l * l) / (2.0 * r * d)).clamp(-1.0, 1.0);
                let mut base = cth.acos();
                if *v0 > 0.0 {
                    base = 2.0 * PI - base; // moving toward the head: second half turn
                }
                let prev = *th_prev - c.phase;
                let cur = prev.rem_euclid(2.0 * PI);
                let mut d_th = base - cur;
                while d_th > PI {
                    d_th -= 2.0 * PI;
                }
                while d_th < -PI {
                    d_th += 2.0 * PI;
                }
                let new = *th_prev + d_th;
                if dt > 0.0 {
                    *w_est = 0.7 * *w_est + 0.3 * (d_th / dt);
                }
                *th_prev = new;
            } else if let Kin::Piston { f_int, .. } = &mut c.kin {
                *f_int = 0.0;
            }
        }
    }

    fn end_step(&mut self, dt: f64) {
        let t = self.t;
        for v in self.vols.iter_mut() {
            v.mdot_mean = v.mdot_int / dt;
            v.hdot_mean = v.hdot_int / dt;
            v.q_mean = v.q_int / dt;
            v.ha_mean = v.ha_int / dt;
        }
        for p in self.pipes.iter_mut() {
            for e in 0..2 {
                p.mdot_mean[e] = p.mdot_int[e] / dt;
            }
            p.q_mean = p.q_int / dt;
            p.ha_mean = p.ha_int / dt;
            if let Some(tr) = &mut p.track {
                let (i, pmax) = p.prim.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, q)| if q.p > a.1 { (i, q.p) } else { a });
                let mean = p.prim.iter().map(|q| q.p).sum::<f64>() / p.n as f64;
                if pmax < 1.5 * mean {
                    // no travelling pressure peak: nothing to track
                    tr.x_prev = (i as f64 + 0.5) * p.dx;
                    continue;
                }
                let x = (i as f64 + 0.5) * p.dx;
                let mut d = x - tr.x_prev;
                if d > 0.5 * p.len {
                    d -= p.len;
                } else if d < -0.5 * p.len {
                    d += p.len;
                }
                tr.dist += d;
                tr.x_prev = x;
                tr.hist.push((t, tr.dist));
            }
        }
        for f in self.flows.iter_mut() {
            f.mdot_mean = f.mdot_int / dt;
        }
        // fixed-speed shafts advance on their own
        for s in self.shafts.iter_mut() {
            if s.chrono.is_none() {
                s.th0 += s.w0 * dt;
            }
        }
        // microphones: volume velocity leaving the radiating ends, monopole far field (retarded time)
        for m in self.mics.iter_mut() {
            let mut q = 0.0;
            for (pi, e) in &m.ends {
                let p = &self.pipes[*pi];
                let c = if *e == 0 { 0 } else { p.n - 1 };
                let s = if *e == 0 { -1.0 } else { 1.0 };
                q += s * p.mdot_mean[*e] / p.prim[c].rho;
            }
            m.q = q;
            m.hist.push((t, q));
            let tr = t - m.r / m.c0;
            let n = m.hist.len();
            let dqdt = if n >= 3 && tr > m.hist[1].0 {
                let k = m.hist.partition_point(|h| h.0 < tr).clamp(1, n - 1);
                let (a, b) = (m.hist[k - 1], m.hist[k]);
                let k0 = k.saturating_sub(1).max(1);
                let (a0, b0) = (m.hist[k0 - 1], m.hist[k0]);
                let d1 = (b.1 - a.1) / (b.0 - a.0).max(1e-15);
                let d0 = (b0.1 - a0.1) / (b0.0 - a0.0).max(1e-15);
                let w = ((tr - a.0) / (b.0 - a.0).max(1e-15)).clamp(0.0, 1.0);
                d0 * (1.0 - w) + d1 * w
            } else {
                0.0
            };
            m.p = m.rho0 * dqdt / (4.0 * PI * m.r) * if m.half { 2.0 } else { 1.0 };
            m.p_hist.push((t, m.p));
            if m.hist.len() > 200_000 {
                m.hist.drain(..100_000);
            }
        }
        // injector pulses, wall films, spark timing and knock (before the cycle angles advance)
        self.engine_end_step(dt);
        // cylinder cycle bookkeeping
        let mech = self.mech.as_ref();
        for ci in 0..self.cyls.len() {
            let vi = self.cyls[ci].vol;
            let (p, vv) = (self.vols[vi].p, self.vols[vi].v);
            let kinetics = matches!(self.cyls[ci].comb, Comb::Kinetics(_));
            let fe_ivc = if kinetics { mech.fuel_energy(&self.vols[vi].y) * self.vols[vi].m } else { 0.0 };
            // Direct-injected fuel energy delivered to this cylinder over the step (for kinetics
            // cylinders, IVC resets cyc_supplied to the trapped charge, so post-IVC DI adds on top).
            let mut fe_di_step = 0.0;
            if kinetics {
                for f in &self.flows {
                    if let FlowKind::FuelInj(inj) = &f.kind
                        && inj.direct
                        && inj.cyl == ci
                        && f.mdot_mean > 0.0
                    {
                        fe_di_step += f.mdot_mean * dt * mech.fuel_energy(&inj.y);
                    }
                }
                if let Some((y, mass, soi, dur, _)) = &self.cyls[ci].di {
                    let phi_now = self.cyls[ci].cycle_deg(self.cyls[ci].theta);
                    let pos = (phi_now - soi).rem_euclid(self.cyls[ci].period);
                    if pos < *dur && *dur > 0.0 {
                        let md = mass / (dur.to_radians() / self.cyls[ci].omega.abs().max(1e-6));
                        fe_di_step += md * dt * mech.fuel_energy(y);
                    }
                }
            }
            let c = &mut self.cyls[ci];
            let phi = c.cycle_deg(c.theta);
            if p > c.cyc_pmax.0 {
                c.cyc_pmax = (p, phi);
            }
            // IVC reference state (Woschni motored pressure); a new closed cycle without combustion yet
            let ivc = c.valves[0].close;
            let crossed_ivc = crossed(c.phi_prev, phi, ivc, c.period);
            if crossed_ivc {
                c.ivc = Some((p, vv, self.vols[vi].t));
                c.comb_seen = false;
                if kinetics {
                    // fuel energy of the trapped charge (auto-ignition models)
                    c.cyc_supplied = fe_ivc;
                }
            } else if fe_di_step > 0.0 {
                c.cyc_supplied += fe_di_step;
            }
            // cycle end at −period/2 (gas-exchange TDC)
            if phi < c.phi_prev - 0.5 * c.period {
                c.cycles += 1;
                if c.cycles >= 2 {
                    let period_s = c.period.to_radians() / c.omega.abs().max(1e-9);
                    c.last = Some(CycleStats { imep: c.cyc_work / c.vd(), work: c.cyc_work, fuel_energy: c.cyc_fuel, fuel_supplied: c.cyc_supplied, pmax: c.cyc_pmax.0, pmax_deg: c.cyc_pmax.1, ca50: c.cyc_ca50.unwrap_or(f64::NAN), period_s });
                }
                c.cyc_work = 0.0;
                c.cyc_fuel = 0.0;
                c.cyc_supplied = 0.0;
                c.cyc_pmax = (0.0, 0.0);
                c.cyc_q = 0.0;
                c.cyc_ca50 = None;
            }
            c.phi_prev = phi;
        }
    }

    /// Operator-split chemistry over the study step.
    fn chemistry(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        let ns = self.ns;
        let tmin = self.chem_tmin;
        let t1 = t0 + dt;
        // Wiebe burn rates of the cylinders
        self.spark_events();
        for ci in 0..self.cyls.len() {
            let (soc, dur, a, m, eta) = match (&self.cyls[ci].comb, &self.cyls[ci].spark) {
                (Comb::Wiebe { soc, dur, a, m, eta }, _) => (*soc, *dur, *a, *m, *eta),
                (Comb::Spark { a, m, eta, .. }, Some(sp)) => match sp.soc {
                    Some(soc) => (soc, sp.dur, *a, *m, *eta),
                    None => continue,
                },
                _ => continue,
            };
            let vi = self.cyls[ci].vol;
            let c = &self.cyls[ci];
            let phi1 = c.cycle_deg(c.theta);
            let phi0 = c.phi_prev;
            if crossed(phi0, phi1, soc, c.period) {
                // start of combustion: fuel present now (premixed) or the injected mass (DI)
                let v = &self.vols[vi];
                let fuels = self.chem.fuel_species();
                let burn: Vec<(usize, f64)> = match &c.di {
                    Some((y, mass, ..)) => fuels.iter().map(|k| (*k, y[*k] * mass)).filter(|x| x.1 > 0.0).collect(),
                    None => fuels.iter().map(|k| (*k, v.y[*k] * v.m)).filter(|x| x.1 > 0.0).collect(),
                };
                let supplied: f64 = burn.iter().map(|(k, m)| m * self.mech.lhv(*k)).sum();
                let c = &mut self.cyls[ci];
                c.burn = burn;
                c.xb = 0.0;
                c.burning = true;
                c.comb_seen = true;
                c.cyc_supplied += supplied;
            }
            let c = &self.cyls[ci];
            if !c.burning {
                continue;
            }
            let pos = (phi1 - soc).rem_euclid(c.period);
            let xb1 = if pos > 0.5 * c.period { 1.0 } else { 1.0 - (-a * (pos / dur).powf(m + 1.0)).exp() };
            let dxb = (xb1 - c.xb).max(0.0);
            if dxb <= 0.0 {
                continue;
            }
            let burn = c.burn.clone();
            let o = self.vols[vi].off;
            let mut ms: Vec<f64> = (0..ns).map(|k| self.x[o + 1 + k]).collect();
            let mut q = 0.0;
            for (k, m0) in burn {
                let done = self.chem.burn(&mut ms, k, dxb * m0 * eta);
                q += done * self.mech.lhv(k);
            }
            for k in 0..ns {
                self.x[o + 1 + k] = ms[k];
            }
            let c = &mut self.cyls[ci];
            c.xb = xb1;
            c.q_rate = q / dt;
            c.cyc_fuel += q;
            if c.cyc_ca50.is_none() && xb1 >= 0.5 {
                c.cyc_ca50 = Some(phi1);
            }
            if xb1 >= 0.999 {
                c.burning = false;
            }
        }
        // volumes (and cylinders with kinetics)
        for vi in 0..self.vols.len() {
            let v = &self.vols[vi];
            if v.fixed.is_some() || v.chem == ChemKind::None {
                continue;
            }
            if t1 < v.chem_t0 || (v.chem != ChemKind::Equilibrium && v.t < tmin) {
                self.vols[vi].hrr = 0.0;
                if let Some(ci) = self.vols[vi].cyl {
                    self.cyls[ci].q_rate = 0.0;
                }
                continue;
            }
            let (t, rho, m) = (v.t, v.rho, v.m);
            let e = self.x[v.off] / m;
            let mut y = v.y.clone();
            let kind = v.chem;
            let fe0 = self.mech.fuel_energy(&y);
            self.chem.react_at((0, vi, 0), kind, t, rho, e, &mut y, dt)?;
            let fe1 = self.mech.fuel_energy(&y);
            let o = self.vols[vi].off;
            for k in 0..ns {
                self.x[o + 1 + k] = y[k] * m;
            }
            let hrr = (fe0 - fe1) * m / dt;
            self.vols[vi].hrr = hrr;
            if let Some(ci) = self.vols[vi].cyl {
                let c = &mut self.cyls[ci];
                c.q_rate = hrr;
                c.cyc_fuel += hrr.max(0.0) * dt;
                c.cyc_q += hrr.max(0.0) * dt;
                // auto-ignition: combustion has started once 2 % of the charge's fuel energy is released
                if c.cyc_q > 0.02 * c.cyc_supplied.max(1e-9) {
                    c.comb_seen = true;
                }
            }
        }
        // reactive pipe cells
        for pi in 0..self.pipes.len() {
            let kind = self.pipes[pi].chem;
            if kind == ChemKind::None {
                continue;
            }
            // fed ducts (RDE): the injected reactants form a stratified fresh layer that is not
            // ignited by mixing with the products left in the cell, only by a shock: a cell
            // compressed to more than 2.5× its refill pressure reacts at its own (shock-heated)
            // temperature, otherwise its fuel stays at the injector temperature
            let feed = self.pipes[pi].side.as_ref().and_then(|s| s.feed).map(|f| self.up(f));
            for i in 0..self.pipes[pi].n {
                let p = &self.pipes[pi];
                let q = p.prim[i];
                let t_rate = match (feed, kind) {
                    (Some(u), ChemKind::OneStep { .. }) => {
                        if q.p > 2.5 * p.fill[i] { q.t } else { q.t.min(u.t0) }
                    }
                    _ => q.t,
                };
                // equilibrium chemistry has no kinetic freeze: cold fuel–air must be able to burn to its equilibrium
                if t_rate < tmin && kind != ChemKind::Equilibrium {
                    continue;
                }
                let mut y: Vec<f64> = p.y[i * ns..(i + 1) * ns].to_vec();
                let e = q.h - q.p / q.rho;
                let o = p.off + i * (2 + ns);
                match kind {
                    ChemKind::OneStep { scale, ea } if feed.is_some() => {
                        self.chem.one_step_off(q.t, t_rate - q.t, q.rho, e, &mut y, dt, scale, ea)?;
                    }
                    _ => {
                        self.chem.react_at((1, pi, i), kind, q.t, q.rho, e, &mut y, dt)?;
                    }
                }
                for k in 0..ns {
                    self.x[o + 2 + k] = y[k] * q.rho;
                }
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------------------------- results

    pub fn x_frac(&self, y: &[f64], k: usize) -> f64 {
        let w = self.mech.mean_w(y);
        y[k] * w / self.mech.species[k].w
    }

    /// Channel labels (component, name, unit), in the order of `outputs`.
    pub fn make_labels(&mut self) {
        let mut v: Vec<(String, String, String)> = vec![];
        let sp: Vec<String> = self.report_species.iter().map(|k| self.mech.species[*k].name.clone()).collect();
        let lab = |v: &mut Vec<(String, String, String)>, c: &str, tag: &str, n: &str, u: &str| v.push((c.to_string(), if tag.is_empty() { n.to_string() } else { format!("{tag} {n}") }, u.to_string()));
        for vol in &self.vols {
            if vol.report && vol.fixed.is_some() {
                // boundary reservoir (Ambient / Open End): its state and what flows out of it into the network
                let (c, tg) = (vol.comp.as_str(), vol.tag.as_str());
                lab(&mut v, c, tg, "boundary pressure", "Pa");
                lab(&mut v, c, tg, "boundary temperature", "K");
                lab(&mut v, c, tg, "mass flow into network", "kg/s");
                lab(&mut v, c, tg, "enthalpy flow into network", "W");
                lab(&mut v, c, tg, "outflow temperature", "K");
                continue;
            }
            if !vol.report || vol.fixed.is_some() {
                continue;
            }
            let (c, tg) = (vol.comp.as_str(), vol.tag.as_str());
            lab(&mut v, c, tg, "pressure", "Pa");
            lab(&mut v, c, tg, "pressure (bar)", "bar");
            lab(&mut v, c, tg, "temperature", "K");
            lab(&mut v, c, tg, "mass", "kg");
            lab(&mut v, c, tg, "equivalence ratio", "-");
            if vol.chem != ChemKind::None {
                lab(&mut v, c, tg, "heat release rate", "W");
            }
            if vol.wall.is_some() {
                lab(&mut v, c, tg, "wall heat flow", "W");
            }
            for s in &sp {
                lab(&mut v, c, tg, &format!("X {s}"), "-");
            }
            // mass fractions of the same species for the reactors (kinetics or an engine cylinder): the chemistry view
            // switches between the two bases
            if vol.chem != ChemKind::None || vol.cyl.is_some() {
                for s in &sp {
                    lab(&mut v, c, tg, &format!("Y {s}"), "-");
                }
            }
        }
        for p in &self.pipes {
            if !p.report {
                continue;
            }
            let c = p.comp.as_str();
            for (e, n) in [("a", "a"), ("b", "b")] {
                lab(&mut v, c, "", &format!("pressure {n}"), "Pa");
                lab(&mut v, c, "", &format!("temperature {n}"), "K");
                lab(&mut v, c, "", &format!("velocity {n}"), "m/s");
                lab(&mut v, c, "", &format!("mass flow {e}"), "kg/s");
            }
            lab(&mut v, c, "", "pressure mid", "Pa");
            for (x, _) in &p.probes {
                lab(&mut v, c, "", &format!("pressure @ {} m", crate::model::fmt_num(*x)), "Pa");
            }
            if p.track.is_some() {
                lab(&mut v, c, "", "peak pressure", "Pa");
                lab(&mut v, c, "", "peak position travelled", "m");
            }
            if p.side.is_some() {
                lab(&mut v, c, "", "injected mass flow", "kg/s");
            }
        }
        for f in &self.flows {
            if !f.report {
                continue;
            }
            let c = f.comp.as_str();
            match &f.kind {
                FlowKind::CylValve { which, .. } => {
                    let n = if *which == 0 { "intake" } else { "exhaust" };
                    lab(&mut v, c, "", &format!("{n} mass flow (into cylinder)"), "kg/s");
                    lab(&mut v, c, "", &format!("{n} valve lift"), "m");
                }
                FlowKind::Nozzle { .. } => {
                    lab(&mut v, c, "", "mass flow", "kg/s");
                    lab(&mut v, c, "", "thrust", "N");
                    lab(&mut v, c, "", "exit velocity", "m/s");
                    lab(&mut v, c, "", "exit Mach number", "-");
                }
                FlowKind::Compressor { .. } => {
                    for (n, u) in [("mass flow", "kg/s"), ("pressure ratio", "-"), ("efficiency", "-"), ("power", "W"), ("flow coefficient", "-")] {
                        lab(&mut v, c, "", n, u);
                    }
                }
                FlowKind::Turbine { .. } => {
                    for (n, u) in [("mass flow", "kg/s"), ("pressure ratio", "-"), ("efficiency", "-"), ("power", "W")] {
                        lab(&mut v, c, "", n, u);
                    }
                }
                FlowKind::Injector { .. } => {
                    lab(&mut v, c, "", "mass flow", "kg/s");
                    lab(&mut v, c, "", "injected mass", "kg");
                }
                FlowKind::Throttle(_) => {
                    lab(&mut v, c, "", "mass flow", "kg/s");
                    lab(&mut v, c, "", "throttle position", "%");
                    lab(&mut v, c, "", "plate angle", "deg");
                    lab(&mut v, c, "", "flow area", "m²");
                }
                FlowKind::FuelInj(_) => {
                    lab(&mut v, c, "", "fuel to the gas", "kg/s");
                    lab(&mut v, c, "", "injector flow", "kg/s");
                    lab(&mut v, c, "", "wall film", "mg");
                    lab(&mut v, c, "", "fuel per cycle", "mg");
                }
                _ => lab(&mut v, c, "", "mass flow", "kg/s"),
            }
        }
        for cy in &self.cyls {
            let c = cy.comp.as_str();
            for (n, u) in [
                ("crank angle (cycle)", "deg"),
                ("volume", "m³"),
                ("burned fraction", "-"),
                ("heat release rate", "W"),
                ("wall heat transfer coefficient", "W/(m²·K)"),
                ("indicated torque", "N·m"),
                ("gas force on piston", "N"),
                ("IMEP (last cycle)", "bar"),
                ("wall heat loss (step mean)", "W"),
            ] {
                lab(&mut v, c, "", n, u);
            }
            if cy.spark.is_some() {
                for (n, u) in [("spark advance", "deg BTDC"), ("charge equivalence ratio", "-"), ("knock integral", "-")] {
                    lab(&mut v, c, "", n, u);
                }
            }
            if cy.friction.is_some() {
                lab(&mut v, c, "", "friction torque", "N·m");
            }
        }
        for e in &self.ecus {
            for (n, u) in [
                ("engine speed (rpm)", "rpm"),
                ("pedal", "%"),
                ("throttle command", "%"),
                ("manifold pressure", "bar"),
                ("manifold temperature", "K"),
                ("spark advance", "deg BTDC"),
                ("fuel per cycle", "mg"),
                ("injector pulse width", "ms"),
                ("lambda (exhaust)", "-"),
                ("fuel trim", "%"),
                ("fuel cut", "-"),
            ] {
                lab(&mut v, &e.comp, "", n, u);
            }
        }
        for s in &self.shafts {
            let _ = s;
        }
        for m in &self.mics {
            lab(&mut v, &m.comp, "", "sound pressure", "Pa");
            lab(&mut v, &m.comp, "", "volume velocity", "m³/s");
        }
        self.labels = v;
    }

    /// Temperature [K] of the gas that leaves the network into the boundary reservoir `vi`: the stagnation
    /// temperature of the node upstream of the flow element with the largest mean mass flow into the boundary
    /// (not the reservoir's own, fixed temperature). The reservoir temperature when nothing flows into it.
    fn outflow_t(&self, vi: usize) -> f64 {
        let me = NodeRef::Vol(vi);
        let mut best: Option<(f64, f64)> = None;
        for f in &self.flows {
            let Some(b) = f.b else { continue };
            let (from, into) = if f.a == me {
                (b, -f.mdot_mean)
            } else if b == me {
                (f.a, f.mdot_mean)
            } else {
                continue;
            };
            if into > best.map_or(0.0, |x| x.0) {
                best = Some((into, self.up(from).t0));
            }
        }
        // pipe ends opening into the volume: stagnation temperature of the end cell
        for p in &self.pipes {
            for e in 0..2 {
                if !matches!(p.ends[e], End::Vol(v) if v == vi) {
                    continue;
                }
                let s = if e == 0 { -1.0 } else { 1.0 };
                let into = s * p.mdot_mean[e];
                if into > best.map_or(0.0, |x| x.0) {
                    let q = p.prim[if e == 0 { 0 } else { p.n - 1 }];
                    best = Some((into, q.t + 0.5 * q.u * q.u / q.cp.max(1.0)));
                }
            }
        }
        best.map_or(self.vols[vi].t, |x| x.1)
    }

    /// Composition (mass fractions) of the gas that flowed into reservoir `vi` over the last study step: the
    /// compositions of the nodes it came from (flow elements, pipe ends), weighted by their mean inflows; the
    /// reservoir's own composition without inflow (a hot-gas inlet of a CFD domain).
    pub fn inflow_y(&self, vi: usize) -> Vec<f64> {
        let me = NodeRef::Vol(vi);
        let mut acc = vec![0.0; self.ns];
        let mut total = 0.0;
        for f in &self.flows {
            let Some(b) = f.b else { continue };
            let (from, into) = if f.a == me {
                (b, -f.mdot_mean)
            } else if b == me {
                (f.a, f.mdot_mean)
            } else {
                continue;
            };
            if into > 0.0 {
                for (a, y) in acc.iter_mut().zip(self.y_of(from)) {
                    *a += into * y;
                }
                total += into;
            }
        }
        for (pi, p) in self.pipes.iter().enumerate() {
            for e in 0..2 {
                if !matches!(p.ends[e], End::Vol(v) if v == vi) {
                    continue;
                }
                let s = if e == 0 { -1.0 } else { 1.0 };
                let into = s * p.mdot_mean[e];
                if into > 0.0 {
                    for (a, y) in acc.iter_mut().zip(self.y_of(NodeRef::End(pi, e))) {
                        *a += into * y;
                    }
                    total += into;
                }
            }
        }
        if total > 0.0 { acc.iter().map(|a| a / total).collect() } else { self.vols[vi].y.clone() }
    }

    /// Evaluates instantaneous `t = 0` rates and seeds step-mean output fields without advancing
    /// time or calling `accumulate` / `engine_control`.
    pub fn init_outputs(&mut self) -> Result<(), String> {
        self.rates(0.0)?;
        self.pending_torque.clear();
        self.r.fill(0.0);
        for f in self.flows.iter_mut() {
            f.mdot_mean = f.mdot;
        }
        for v in self.vols.iter_mut() {
            v.mdot_mean = v.mdot_acc;
            v.hdot_mean = v.hdot_acc;
            v.q_mean = v.q_wall;
        }
        for p in self.pipes.iter_mut() {
            p.mdot_mean = p.mdot_end;
            p.q_mean = p.q_now;
        }
        Ok(())
    }

    pub fn outputs(&mut self) {
        let mut o = std::mem::take(&mut self.out);
        o.clear();
        if o.capacity() < self.labels.len() {
            o.reserve(self.labels.len());
        }
        let ns = self.ns;
        for (vi, vol) in self.vols.iter().enumerate() {
            if vol.report && vol.fixed.is_some() {
                o.extend([vol.p, vol.t, -vol.mdot_mean, -vol.hdot_mean, self.outflow_t(vi)]);
                continue;
            }
            if !vol.report || vol.fixed.is_some() {
                continue;
            }
            o.push(vol.p);
            o.push(vol.p * 1e-5);
            o.push(vol.t);
            o.push(vol.m);
            o.push(self.phi_of(&vol.y).min(99.0));
            if vol.chem != ChemKind::None {
                o.push(vol.hrr);
            }
            if vol.wall.is_some() {
                // mean over the step (what the thermal node exchanged), not the last rate evaluation: that one is
                // taken at the predictor state before the operator-split chemistry and misses the step's heat
                o.push(vol.q_mean);
            }
            for k in &self.report_species {
                o.push(self.x_frac(&vol.y, *k));
            }
            if vol.chem != ChemKind::None || vol.cyl.is_some() {
                for k in &self.report_species {
                    o.push(vol.y[*k]);
                }
            }
        }
        for p in &self.pipes {
            if !p.report {
                continue;
            }
            for e in 0..2 {
                let c = if e == 0 { 0 } else { p.n - 1 };
                let q = &p.prim[c];
                o.push(q.p);
                o.push(q.t);
                o.push(q.u);
                o.push(p.mdot_mean[e]);
            }
            let mid = p.n / 2;
            o.push(if p.n % 2 == 0 && mid > 0 { 0.5 * (p.prim[mid - 1].p + p.prim[mid].p) } else { p.prim[mid].p });
            for (_, c) in &p.probes {
                o.push(p.prim[*c].p);
            }
            if let Some(tr) = &p.track {
                o.push(p.prim.iter().map(|q| q.p).fold(0.0, f64::max));
                o.push(tr.dist);
            }
            if p.side.is_some() {
                o.push(p.injected);
            }
        }
        let _ = ns;
        for f in &self.flows {
            if !f.report {
                continue;
            }
            match &f.kind {
                FlowKind::CylValve { cyl, which } => {
                    o.push(-f.mdot_mean);
                    o.push(self.cyls[*cyl].lift[*which]);
                }
                FlowKind::Nozzle { t_int, ue, me, .. } => {
                    o.push(f.mdot_mean);
                    o.push(*t_int / (self.last_dt.max(1e-300)));
                    o.push(*ue);
                    o.push(*me);
                }
                FlowKind::Compressor { pr, eta, power, phi, .. } => {
                    o.extend([f.mdot_mean, *pr, *eta, *power, *phi]);
                }
                FlowKind::Turbine { pr, eta, power, .. } => {
                    o.extend([f.mdot_mean, *pr, *eta, *power]);
                }
                FlowKind::Injector { total, .. } => {
                    o.push(f.mdot_mean);
                    o.push(*total);
                }
                FlowKind::Throttle(th) => o.extend([f.mdot_mean, th.frac * 100.0, th.angle(), th.area()]),
                FlowKind::FuelInj(inj) => o.extend([f.mdot_mean, inj.inj_rate, inj.film * 1e6, if inj.cut { 0.0 } else { inj.mass * 1e6 }]),
                _ => o.push(f.mdot_mean),
            }
        }
        for c in &self.cyls {
            let v = &self.vols[c.vol];
            o.push(c.cycle_deg(c.theta));
            o.push(v.v);
            o.push(c.xb);
            o.push(c.q_rate);
            o.push(c.h_coef);
            o.push(c.torque);
            o.push(c.force);
            o.push(c.last.as_ref().map(|s| s.imep * 1e-5).unwrap_or(0.0));
            // heat from the gas to the walls, mean over the study step
            o.push(-v.q_mean);
            if let Some(sp) = &c.spark {
                o.extend([sp.advance, sp.phi_charge, sp.knock]);
            }
            if c.friction.is_some() {
                o.push(c.t_fric);
            }
        }
        for e in &self.ecus {
            o.extend([e.rpm, e.pedal_now, e.throttle_cmd, e.map_p * 1e-5, e.map_t, e.advance, e.fuel_mass * 1e6, e.pulse_ms, if e.lambda_meas.is_finite() { e.lambda_meas } else { 0.0 }, e.trim * 100.0, if e.rev_cut || e.decel_cut { 1.0 } else { 0.0 }]);
        }
        for m in &self.mics {
            o.push(m.p);
            o.push(m.q);
        }
        self.out = o;
    }

    /// Scalar results.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        for c in &self.cyls {
            if let Some(sp) = &c.spark {
                out.push((c.comp.clone(), "spark advance (final)".into(), sp.advance, "deg BTDC".into()));
                out.push((c.comp.clone(), "knock integral (last combustion)".into(), sp.knock_last.max(sp.knock), "-".into()));
                if let Some(a) = sp.knock_onset_last.or(sp.knock_onset) {
                    out.push((c.comp.clone(), "knock onset (integral = 1)".into(), a, "deg".into()));
                }
                out.push((c.comp.clone(), "misfires".into(), sp.misfires as f64, "-".into()));
            }
        }
        for c in &self.cyls {
            if let Some(s) = &c.last {
                let n = c.comp.clone();
                out.push((n.clone(), "IMEP (net, last cycle)".into(), s.imep * 1e-5, "bar".into()));
                out.push((n.clone(), "indicated work per cycle".into(), s.work, "J".into()));
                out.push((n.clone(), "indicated power".into(), s.work / s.period_s, "W".into()));
                out.push((n.clone(), "peak pressure".into(), s.pmax * 1e-5, "bar".into()));
                out.push((n.clone(), "angle of peak pressure".into(), s.pmax_deg, "deg".into()));
                if s.ca50.is_finite() {
                    out.push((n.clone(), "CA50".into(), s.ca50, "deg".into()));
                }
                // Indicated thermal efficiency is only defined for a firing cycle that produces
                // net positive work from non-negligible combustion heat release. On motored or
                // misfired cycles (s.work <= 0, or trace pre-ignition heat << supplied fuel / work),
                // omit efficiency metrics rather than emitting unphysical ratios.
                let fired = s.work > 0.0 && s.fuel_energy > 1e-3 && s.fuel_energy >= 0.02 * s.fuel_supplied;
                if s.fuel_energy > 0.0 {
                    out.push((n.clone(), "fuel energy released per cycle".into(), s.fuel_energy, "J".into()));
                    if fired && s.work <= s.fuel_energy {
                        out.push((n.clone(), "indicated efficiency (per energy released)".into(), s.work / s.fuel_energy, "-".into()));
                    }
                }
                if s.fuel_supplied > 0.0 {
                    // fuel conversion efficiency: work over the lower heating value of the fuel in the charge
                    out.push((n.clone(), "fuel energy supplied per cycle".into(), s.fuel_supplied, "J".into()));
                    if fired && s.work <= s.fuel_supplied {
                        out.push((n, "indicated efficiency".into(), s.work / s.fuel_supplied, "-".into()));
                    }
                }
            }
        }
        for f in &self.flows {
            if let FlowKind::Nozzle { .. } = &f.kind {
                let i = self.labels.iter().position(|l| l.0 == f.comp && l.1 == "thrust");
                let _ = i;
                out.push((f.comp.clone(), "final thrust".into(), self.out_of(&f.comp, "thrust").unwrap_or(0.0), "N".into()));
            }
        }
        for p in &self.pipes {
            if let Some(tr) = &p.track
                && tr.hist.len() > 4 {
                    // mean speed over the second half of the run
                    let (a, b) = (tr.hist[tr.hist.len() / 2], tr.hist[tr.hist.len() - 1]);
                    if b.0 > a.0 {
                        out.push((p.comp.clone(), "rotating wave speed".into(), ((b.1 - a.1) / (b.0 - a.0)).abs(), "m/s".into()));
                    }
                }
        }
        for m in &self.mics {
            let v: Vec<f64> = m.p_hist.iter().filter(|x| x.0 >= m.t_start).map(|x| x.1).collect();
            if v.len() > 4 {
                let rms = (v.iter().map(|p| p * p).sum::<f64>() / v.len() as f64).sqrt();
                out.push((m.comp.clone(), "overall sound pressure level".into(), 20.0 * (rms.max(1e-12) / 2e-5).log10(), "dB".into()));
            }
        }
    }

    fn out_of(&self, comp: &str, name: &str) -> Option<f64> {
        self.labels.iter().position(|l| l.0 == comp && l.1 == name).and_then(|i| self.out.get(i).copied())
    }

    pub fn summary(&self) -> String {
        let cells: usize = self.pipes.iter().map(|p| p.n).sum();
        format!(
            "gas dynamics: {} species ({}), {} volume(s), {} pipe(s) with {cells} cells, {} flow element(s), {} cylinder(s), {} sub-steps{}",
            self.ns,
            self.mech.file,
            self.vols.iter().filter(|v| v.fixed.is_none()).count(),
            self.pipes.len(),
            self.flows.len(),
            self.cyls.len(),
            self.substeps,
            if self.chem.has_cantera() { ", Cantera kinetics / equilibrium" } else { "" }
        )
    }
}

/// Whether the cycle angle passed `at` going from `a` to `b` (forward, with wrap-around).
pub(super) fn crossed(a: f64, b: f64, at: f64, period: f64) -> bool {
    let d = (b - a).rem_euclid(period);
    if d > 0.5 * period {
        return false;
    }
    let pos = (at - a).rem_euclid(period);
    pos > 0.0 && pos <= d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_reuses_scratch_buffers_and_conserves_mass_and_energy() {
        let mech = super::super::thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
        let chem = Chem::new(mech.clone(), false).expect("chem init");
        let y_o2 = mech.y_of_x("O2:1").expect("O2 mass fraction");

        let mut rt = Runtime::new(mech, chem);
        let v_hi = rt.add_vol("hi", "", 1.0e-3, 1.8e5, 340.0, y_o2.clone(), None);
        let v_lo = rt.add_vol("lo", "", 1.0e-3, 1.0e5, 300.0, y_o2.clone(), None);
        let n_cells = 12usize;
        let area = 4.0e-4;
        let pi = rt.add_pipe("duct", 0.3, vec![area; n_cells + 1], 1.4e5, 320.0, 0.0, &y_o2);
        rt.pipes[pi].ends = [End::Vol(v_hi), End::Vol(v_lo)];

        let totals = |rt: &Runtime| -> (f64, f64) {
            let p = &rt.pipes[pi];
            let ns = rt.ns;
            let mut m = rt.vols[v_hi].m + rt.vols[v_lo].m;
            let mut e = rt.x[rt.vols[v_hi].off] + rt.x[rt.vols[v_lo].off];
            for i in 0..p.n {
                let vol = p.ac[i] * p.dx;
                let o = p.off + i * (2 + ns);
                m += p.prim[i].rho * vol;
                e += rt.x[o + 1] * vol;
            }
            (m, e)
        };

        let (m0, e0) = totals(&rt);
        let dt = 2.0e-4;
        rt.advance(dt).expect("first advance");
        let x0_ptr = rt.x0.as_ptr();
        let r0_ptr = rt.r0.as_ptr();
        let sl_ptr = rt.pipes[pi].sl.as_ptr();

        for _ in 0..9 {
            rt.advance(dt).expect("subsequent advance");
        }

        // Scratch buffers remain stably allocated across repeated CFL substeps.
        assert_eq!(rt.x0.as_ptr(), x0_ptr);
        assert_eq!(rt.r0.as_ptr(), r0_ptr);
        assert_eq!(rt.pipes[pi].sl.as_ptr(), sl_ptr);
        assert!(rt.substeps >= 10, "expected multiple CFL substeps, got {}", rt.substeps);

        // Pressures move toward equalization while total mass and energy stay conserved.
        assert!(rt.vols[v_hi].p.is_finite() && rt.vols[v_lo].p.is_finite());
        assert!(rt.vols[v_hi].p < 1.8e5 && rt.vols[v_lo].p > 1.0e5);
        let (m1, e1) = totals(&rt);
        let m_rel = (m1 - m0).abs() / m0;
        let e_rel = (e1 - e0).abs() / e0.abs().max(1.0);
        assert!(m_rel < 1e-10, "mass conservation drift {m_rel:.3e}");
        assert!(e_rel < 1e-10, "energy conservation drift {e_rel:.3e}");
    }
}

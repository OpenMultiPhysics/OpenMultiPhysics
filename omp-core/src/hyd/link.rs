//! Liquid hydraulic networks of a model: built from the `hyd_*` components, advanced at every study step in
//! (multi-rate) substeps, coupled to the thermal network through the wall heat flows of pipes and cold plates
//! (implicit conductance, with the energy debt settled like the refrigerant loops), to Chrono shafts through the
//! pumps and to Chrono bodies through the hydraulic cylinders.
//!
//! # Coupling conventions
//!
//! * Heat: the wall of a pipe or cold plate is a thermal node (`heat` interface). Over a step the fluid cells see the wall
//!   temperature `T_w` of the start of the step; the sensitivity of the cell temperatures to `T_w` (see [`Cell::g_eff`])
//!   gives the thermal network the heat flow `Q = G·(T_w − T_f)` that leaves the node, with `G = Σ g_eff`. What the fluid
//!   received in the step and what the node gave differ slightly; the difference is a debt that the node settles in the
//!   next step, so the exchange conserves energy.
//! * Shaft: a pump on a shaft loads it with the torque `P_shaft/ω` against the rotation.
//! * Body: a cylinder wired to a body (`rod`, `housing`) takes the piston position and speed along its axis from Chrono at the
//!   start of the study step and applies the force `(p_A − p_atm)·A_A − (p_B − p_atm)·A_B` to the rod body and the reaction to
//!   the housing body (explicit exchange: the study step must resolve the hydraulic stiffness of the chambers).
//! * Time: the hydraulic network advances in `n` equal substeps of the study step so that every wave pipe has
//!   `Δt = Δx/a`, poppets and cylinders are resolved, and `Hydraulic Settings | Largest hydraulic step` is respected. The
//!   energy equation is solved once per study step with the flows of its last substep.
//! * Piezo stacks (`el_piezo` wired to an injector's `act`): the circuit steps first; the injector takes the stack
//!   stroke at the end of the circuit step and, after its own step, sets the needle load on the stack for the next
//!   circuit step (staggered, explicit force exchange; the study step must resolve the stack resonance).
//! * Gas cylinders (an injector's `cyl` wired to a `gas_cylinder` `inj`): the gas network steps first; the injector
//!   sprays against the cylinder pressure of the end of that step, and the mean injected mass flow of its step
//!   enters the cylinder in the next gas step (one-step stagger, mass conserved between the two networks).

use super::bubble::Bubble;
use super::defs::{
    self, AIR_MODELS, CAM_PROFILES, HEAT_MODES, HydAmbientParams, HydColdPlateParams, HydCylinderParams, HydHxParams,
    HydInjectorParams, HydJunctionParams, HydOrificeParams, HydPipeParams, HydPlungerParams, HydPumpParams,
    HydSetupParams, HydTankParams, HydTurbineParams, INJ_DRIVES, MAX_SUB, PIPE_MODES, PLUNGER_DRIVES, PUMP_CURVES,
    PUMP_DRIVES, TURBINE_DRIVES, TURBINE_TYPES, UNSTEADY, USER_HTC, WALL_MODELS,
};
use super::fluid::{self, Fluid, P_ATM, henry_bulk, mixture_bulk, wave_speed};
use super::friction::{self, Corr, ErrSlot, USER_FRICTION, UserFriction, UserHtc};
use super::net::*;
use super::wave::{GasParams, Moc, Unsteady};
use super::{Topo, topology};
use crate::assemble::{Ctx, Probe};
use crate::chrono::{FrameRef, Sim};
use crate::math::qrot;
use crate::model::{Component, FnSpec, Project, StudyKind};
use crate::params::P;
use std::collections::HashMap;
use std::f64::consts::PI;

const LPM: f64 = 60_000.0;

/// Energy bookkeeping of one wall coupling against its thermal node (see the module documentation).
#[derive(Clone, Copy, Debug, Default)]
struct Settle {
    /// heat into the liquid [W] handed to the thermal node in the last published step, and that step's length [s] (0: none)
    q: f64,
    dt: f64,
    /// energy the node still owes the liquid [J]
    debt: f64,
    /// cumulative thermal energy [J] and elapsed thermal time [s] at the previous settlement
    th_e_prev: f64,
    th_t_prev: f64,
    /// multi-rate macro-step accumulators when hydraulic substeps run before thermal advances:
    /// time-weighted integrals of wall heat [J], conductance [J/K], g·T_f [J], and duration [s]
    acc_e: f64,
    acc_g: f64,
    acc_gt: f64,
    acc_dt: f64,
}

/// A coupling of cells of a branch to the heat interface of a thermal node.
struct ExtRt {
    ext: usize,
    br: usize,
    cells: Vec<usize>,
    st: Settle,
}

/// Numerical settings (`hyd_setup`).
#[derive(Clone, Copy, Debug)]
struct Setup {
    max_step: f64,
    cavitation: bool,
    air: f64,
    gamma: f64,
    gravity: bool,
    /// 0 free air (Wylie), 1 Henry equilibrium, 2 bubbly mixture in the wave pipes (Henry equilibrium elsewhere)
    air_model: u8,
    bunsen: f64,
    /// saturation pressure of the dissolved gas [Pa]
    p_sat: f64,
    n_nuc: f64,
    r_nuc: f64,
    sigma: f64,
    tau_rel: f64,
    tau_abs: f64,
}

impl Setup {
    /// Effective bulk modulus [Pa] of the liquid of bulk modulus `b_l` with its air at the absolute pressure `p`.
    fn bulk(&self, b_l: f64, p: f64) -> f64 {
        match self.air_model {
            0 => mixture_bulk(b_l, p, self.air, P_ATM, self.gamma),
            _ => henry_bulk(b_l, p, self.air, self.bunsen, self.p_sat, P_ATM, self.gamma),
        }
    }
}

/// Cam lift law of a plunger.
enum Cam {
    /// h = h_max·(1 − cos(n·θ))/2
    Harmonic { h_max: f64, lobes: f64 },
    /// lift [m] over the cam angle [deg] in one revolution
    Table { th: Vec<f64>, h: Vec<f64> },
}

impl Cam {
    /// Lift [m] at the cam angle `th` [rad].
    fn lift(&self, th: f64) -> f64 {
        match self {
            Cam::Harmonic { h_max, lobes } => 0.5 * h_max * (1.0 - (lobes * th).cos()),
            Cam::Table { th: x, h } => pl_eval(x, h, th.to_degrees().rem_euclid(360.0)).max(0.0),
        }
    }
    /// dh/dθ [m/rad].
    fn slope(&self, th: f64) -> f64 {
        match self {
            Cam::Harmonic { h_max, lobes } => 0.5 * h_max * lobes * (lobes * th).sin(),
            Cam::Table { .. } => {
                let e = 1e-4;
                (self.lift(th + e) - self.lift(th - e)) / (2.0 * e)
            }
        }
    }
    /// Largest lift [m].
    fn top(&self) -> f64 {
        match self {
            Cam::Harmonic { h_max, .. } => *h_max,
            Cam::Table { h, .. } => h.iter().cloned().fold(0.0, f64::max),
        }
    }
    /// Strokes per revolution.
    fn per_rev(&self) -> f64 {
        match self {
            Cam::Harmonic { lobes, .. } => *lobes,
            Cam::Table { .. } => 1.0,
        }
    }
}

/// Area [m²] of the segment of height `s` of a circle of diameter `d` (uncovered part of a port).
fn segment_area(d: f64, s: f64) -> f64 {
    let r = 0.5 * d;
    let s = s.clamp(0.0, d);
    if s <= 0.0 {
        return 0.0;
    }
    r * r * ((r - s) / r).clamp(-1.0, 1.0).acos() - (r - s) * (2.0 * r * s - s * s).max(0.0).sqrt()
}

/// Effective area C_d·A [m²] (10⁻⁶ mm²) of a closed orifice, see [`orifice_law`].
const CDA_CLOSED: f64 = 1e-12;

/// Flow law of an orifice of effective area `cda` [m²] (C_d·A): Δp = ρ·Q|Q|/(2·(C_d·A)²) + k₁·Q, with a linear
/// regularization k₁ = 10⁻⁵·c that acts below ≈ 10⁻⁸ m³/s (small against the flows of injection equipment, mm³/ms).
/// A closed orifice keeps [`CDA_CLOSED`]: a seepage of ≈ 0.02 mm³/s at 1000 bar (set by k₁), which keeps the Newton
/// matrix conditioned and is negligible against an injection (a 30 mg shot leaks ≈ 10⁻⁵ mg in 0.5 ms).
fn orifice_law(cda: f64) -> Law {
    let a = cda.max(CDA_CLOSED);
    let c = 1.0 / (2.0 * a * a);
    Law::Turb { c, k1: 1e-5 * c }
}

/// The component wired to the interface `iface` of component `id`, when it is of kind `kind` at its interface `their`.
fn peer_of<'a>(project: &'a Project, id: u32, iface: &str, kind: &str, their: &str) -> Option<&'a Component> {
    project.connections.iter().find_map(|x| {
        let other = if x.a.comp == id && x.a.interface == iface {
            &x.b
        } else if x.b.comp == id && x.b.interface == iface {
            &x.a
        } else {
            return None;
        };
        project.comp(other.comp).filter(|c| c.kind == kind && other.interface == their)
    })
}

/// Flow laws of the plunger ports and the injector nozzles for a substep `h` ending at the time `t` (port area at
/// the cam angle of the end of the substep, needle lift at `t`). `frac` is the position of `t` in the study step
/// (0 … 1): the back pressure of a nozzle spraying into a gas cylinder and the stroke of a piezo stack are
/// interpolated linearly between their values at the start and the end of the step.
fn device_laws(net: &mut Net, comps: &mut [CompRt], t: f64, h: f64, frac: f64) {
    for c in comps.iter_mut() {
        match &mut c.kind {
            K::Plunger(pl) => {
                pl.port_area = pl.port(pl.theta + pl.omega * h);
                net.branches[pl.br_port].law = orifice_law(pl.cd_port * pl.port_area);
            }
            K::Injector(inj) => {
                if inj.gas.is_some() && inj.synced {
                    let p = inj.p_back0 + (inj.p_back - inj.p_back0) * frac;
                    net.nodes[inj.back].fixed = Some(p);
                    net.nodes[inj.back].p = p;
                }
                inj.x_stack = inj.x_stack0 + (inj.x_stack1 - inj.x_stack0) * frac;
                inj.x = match &inj.drive {
                    NDrive::Lift(f) => (f.eval(t) * 1e-6).clamp(0.0, inj.x_max),
                    NDrive::Piezo(_) => {
                        let dp = net.nodes[net.branches[inj.br].a].p - net.nodes[inj.back].p;
                        inj.needle(dp).0
                    }
                };
                net.branches[inj.br].law = orifice_law(inj.cda());
            }
            K::LiquidInlet(li) => {
                if li.synced {
                    let p = (li.p_back0 + (li.p_back - li.p_back0) * frac).max(1.0);
                    net.nodes[li.node].fixed = Some(p);
                    net.nodes[li.node].p = p;
                }
            }
            _ => {}
        }
    }
}

enum PDrive {
    /// constant cam speed [rad/s]
    Speed(f64),
    /// (Chrono shaft, torque item, angle of the shaft at t = 0)
    Shaft(i32, i32, f64),
}

/// Plunger pump element (`hyd_plunger`).
struct PlungerRt {
    ch: usize,
    br_port: usize,
    br_out: usize,
    br_leak: usize,
    area: f64,
    v_dead: f64,
    cam: Cam,
    phase: f64,
    h_close: f64,
    h_spill_fn: FnSpec,
    h_spill: f64,
    d_port: f64,
    n_port: f64,
    cd_port: f64,
    drive: PDrive,
    theta: f64,
    omega: f64,
    /// torque on the cam shaft of the last substep [N·m] and its mean over the study step
    torque: f64,
    last_step_torque: f64,
    torque_acc: f64,
    t_acc: f64,
    port_area: f64,
    /// delivered volume of the running stroke and of the last complete stroke [m³], stroke counter
    delivered: f64,
    last_stroke: f64,
    stroke: i64,
}

impl PlungerRt {
    fn volume(&self, th: f64) -> f64 {
        self.v_dead + self.area * (self.cam.top() - self.cam.lift(th))
    }
    /// Index of the stroke (cam lobe passage, from bottom dead centre to bottom dead centre) at the cam angle `th`.
    fn stroke_index(&self, th: f64) -> i64 {
        (th * self.cam.per_rev() / (2.0 * PI)).floor() as i64
    }
    /// Uncovered port area [m²] at the cam angle `th`: fill port below the closing lift, spill port above the spill lift.
    fn port(&self, th: f64) -> f64 {
        let h = self.cam.lift(th);
        let fill = segment_area(self.d_port, self.h_close - h);
        let spill = segment_area(self.d_port, h - self.h_spill);
        self.n_port * fill.max(spill)
    }
}

enum NDrive {
    Lift(FnSpec),
    /// piezo stack (circuit component name)
    Piezo(String),
}

/// Injector nozzle (`hyd_injector`).
struct InjRt {
    br: usize,
    back: usize,
    drive: NDrive,
    ratio: f64,
    lash: f64,
    x_max: f64,
    /// stiffness of the stack–needle contact (lever, coupler, needle) [N/m]
    k_c: f64,
    k_spring: f64,
    f_pre: f64,
    a_hyd: f64,
    /// C_d·π·d_seat·sin α [m], C_d·n·π·d_h²/4 [m²]
    seat: f64,
    holes: f64,
    /// back pressure at the end of the study step and at its start [Pa] (cylinder pressure of the gas steps)
    p_back: f64,
    p_back0: f64,
    /// the cylinder pressure has been read once (p_back0 is valid)
    synced: bool,
    /// gas cylinder the nozzle sprays into (component name)
    gas: Option<String>,
    /// minimum number of substeps per study step (coupling sub-steps)
    n_couple: usize,
    x: f64,
    /// stack stroke of the current substep, at the start and at the end of the study step [m]
    x_stack: f64,
    x_stack0: f64,
    x_stack1: f64,
    force: f64,
    mdot_acc: f64,
    t_acc: f64,
    /// mean mass flow of the last study step [kg/s], cumulative injected mass [kg]
    mdot: f64,
    mass: f64,
}

impl InjRt {
    /// Needle lift [m] and the force between the stack side and the needle [N] (on the needle side of the stroke
    /// ratio) for the stack stroke `x_stack` and the pressure difference `dp` across the nozzle. The contact closes
    /// after the lash s = i·x_stack − lash; while the contact force k_c·s stays below the opening force
    /// F₀ = F_pre + Δp·A_hyd the needle stays seated, then it lifts by x = (s − F₀/k_c)/(1 + k/k_c) and the force is
    /// F₀ + k·x (continuous in the stroke, so that the explicit exchange with the stack does not chatter).
    fn needle(&self, dp: f64) -> (f64, f64) {
        let s = self.ratio * self.x_stack - self.lash;
        if s <= 0.0 {
            return (0.0, 0.0);
        }
        let f0 = self.f_pre + dp * self.a_hyd;
        let kc = self.k_c.max(1.0);
        let x = ((s - f0 / kc) / (1.0 + self.k_spring / kc)).clamp(0.0, self.x_max);
        let f = if x <= 0.0 { kc * s } else { f0 + self.k_spring * x };
        (x, f)
    }

    fn cda(&self) -> f64 {
        let a_s = (self.seat * self.x).max(CDA_CLOSED);
        1.0 / (1.0 / (a_s * a_s) + 1.0 / (self.holes * self.holes)).sqrt()
    }
}

enum Drive {
    Speed(FnSpec),
    /// (Chrono shaft, torque item)
    Shaft(i32, i32),
}

struct PumpRt {
    br: usize,
    drive: Drive,
    energy: f64,
}

struct TurbineRt {
    br: usize,
    drive: Drive,
    gate: FnSpec,
    /// mechanical energy delivered to the shaft [J]
    energy: f64,
}

struct ValveRt {
    brs: Vec<usize>,
    pos: FnSpec,
    wax: bool,
}

struct PipeRt {
    br: usize,
    moc: Option<usize>,
    len: f64,
    d: f64,
    h_mult: f64,
    wall: bool,
    /// thermal wall condition of the laminar Nusselt number and whether its thermal entry region is modelled
    wall_bc: friction::WallBc,
    entry_length: bool,
    /// user-code film coefficient (None: Nusselt number of the flow)
    htc: Option<UserHtc>,
}

struct ColdRt {
    br: usize,
    geometry: bool,
    dh: f64,
    area: f64,
    n_ch: f64,
    ua: f64,
    expn: f64,
    m_rated: f64,
    wall: bool,
}

struct HxRt {
    br1: usize,
    br2: Option<usize>,
    t_air: FnSpec,
    air_flow: FnSpec,
    cp_air: f64,
    energy: f64,
}

struct AmbRt {
    node: usize,
    flow: bool,
    p: FnSpec,
    q: FnSpec,
    t: FnSpec,
}

struct RpRt {
    node: usize,
    /// the bubble at the start of the substep and the iterate of the coupling
    bubble: Bubble,
    count: f64,
    /// volume of one bubble at the start of the substep [m³]
    v_prev: f64,
    /// pressure the coupling iteration last evaluated the bubbles at [Pa]
    p_guess: f64,
    /// volume source [m³/s] and compliance [m³/Pa] last added to the node by the coupling iteration
    last_piston: f64,
    last_cap: f64,
}

struct BodyRt {
    rod: i32,
    block: Option<i32>,
    /// axis in the housing frame (the world frame without a housing body)
    axis: [f64; 3],
    s_ref: f64,
    fp: i32,
    fb: i32,
}

struct CylRt {
    na: usize,
    nb: usize,
    area_a: f64,
    area_b: f64,
    stroke: f64,
    x: f64,
    v: f64,
    m: f64,
    c: f64,
    f_coul: f64,
    f_ext: f64,
    k_load: f64,
    x_init: f64,
    v_dead: f64,
    body: Option<BodyRt>,
    f_hyd: f64,
    power: f64,
}

enum K {
    Pipe(PipeRt),
    Junction(usize, Option<RpRt>),
    /// node and the cross-section [m²] of an open surge shaft (0: none)
    Tank(usize, f64),
    Ambient(AmbRt),
    Pump(PumpRt),
    Turbine(TurbineRt),
    Valve2(ValveRt),
    Valve3(ValveRt),
    Valve4(ValveRt),
    Thermostat(ValveRt),
    Cold(ColdRt),
    Hx(HxRt),
    Orifice(usize),
    Poppet(usize),
    Cyl(CylRt),
    Plunger(PlungerRt),
    Injector(InjRt),
    LiquidInlet(LiquidInletRt),
    Setup,
}

/// CFD or SPH liquid inlet coupled to a fixed-pressure hydraulic boundary node.
struct LiquidInletRt {
    comp_id: u32,
    node: usize,
    p_back: f64,
    p_back0: f64,
    synced: bool,
    mdot_acc: f64,
    q_acc: f64,
    t_acc: f64,
    mdot: f64,
    q_vol: f64,
    mass: f64,
    t_flow: f64,
    rho: f64,
    cp: f64,
}

struct CompRt {
    name: String,
    kind: K,
}

/// Wave pipe waiting for the substep length.
struct WaveSpec {
    br: usize,
    name: String,
    len: f64,
    d: f64,
    rough: f64,
    corr: Corr,
    user: Option<UserFriction>,
    dz: f64,
    nseg: f64,
    unsteady: Unsteady,
    re_ref: f64,
    e_wall: f64,
    t_wall: f64,
    c1: f64,
    f_mult: f64,
    k_minor: f64,
    /// hose: inner area compliance per length dA/dp [m²/Pa] (None: elastic wall)
    hose: Option<f64>,
    /// Kelvin–Voigt creep: (fraction of the instantaneous wall compliance, retardation time [s])
    creep: Vec<(f64, f64)>,
}

/// The liquid networks of a model.
pub struct HydRt {
    pub net: Net,
    comps: Vec<CompRt>,
    exts: Vec<ExtRt>,
    setup: Setup,
    /// output values of the last step (the channels of `Probe::Hyd`)
    pub out: Vec<f64>,
    /// models without Chrono parts (liquid, thermal, circuit and control components only)
    pub pure: bool,
    h_target: f64,
    dt_build: f64,
    over: HashMap<(usize, &'static str), f64>,
    warnings: Vec<String>,
    n_warn: usize,
    substeps: usize,
    steps: usize,
    max_resid: f64,
    cav_peak: Vec<f64>,
    /// error slots of the user-code correlations of the pipes (component name, slot)
    user_errs: Vec<(String, ErrSlot)>,
    /// true when no thermal wall couplings, heat exchangers, or wax thermostats exist
    energy_skip_eligible: bool,
    /// per-branch flag for local-loss sink branches (e.g., injector into dead-end back node)
    /// whose downstream cell/node temperature is neither coupled nor emitted
    sink_only_br: Vec<bool>,
    /// `true` when hydraulic state has advanced since `out` was last populated.
    outputs_dirty: bool,
}

fn ctxe(name: &str) -> impl Fn(String) -> String + '_ {
    move |e| if e.starts_with(name) { e } else { format!("{name}: {e}") }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn inv_q(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let l = dot(v, v).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Valve with the given roles and state.
fn make_valve(
    kvs: f64,
    ch: Char,
    leak: f64,
    role: Role,
    master: Option<usize>,
    pos: f64,
    tau: f64,
    lo: f64,
    hi: f64,
) -> Valve {
    Valve {
        kvs,
        ch,
        leak,
        role,
        master,
        pos,
        cmd: pos,
        vel: 0.0,
        tau,
        fn_hz: 0.0,
        zeta: 0.7,
        lo,
        hi,
        wax: None,
        kv: kvs,
    }
}

/// Points of a table attribute, sorted by the abscissa.
fn table_pts(f: &FnSpec) -> Option<Vec<[f64; 2]>> {
    let mut pts = match f {
        FnSpec::Table { pts } => pts.clone(),
        FnSpec::File { pts, .. } => pts.clone(),
        _ => return None,
    };
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Some(pts)
}

/// Bench law Δp = k₁·Q + k₂·Q|Q| of a rated point (`dp` [Pa] at `q` [m³/s], quadratic share `lam`).
fn bench_law(fl: &Fluid, t: f64, q: f64, dp: f64, lam: f64) -> Law {
    let lam = lam.clamp(0.0, 1.0);
    let q = q.max(1e-9);
    Law::Bench { k1: (1.0 - lam) * dp / q, k2: lam * dp / (q * q), rho_ref: fl.rho(t, P_ATM), mu_ref: fl.mu(t) }
}

/// Builds the networks; None when the model has no liquid components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<HydRt>, String> {
    if !project
        .components
        .iter()
        .any(|c| super::is_hyd(&c.kind) || super::is_liquid_domain_inlet(project, c))
    {
        return Ok(None);
    }
    let transient = project.study.kind == StudyKind::Transient;
    let gs = cx.ground_shaft_id();
    let topo: Topo = topology(project);

    // ---- settings
    let mut setup = Setup {
        max_step: 0.0,
        cavitation: false,
        air: 0.0,
        gamma: 1.2,
        gravity: true,
        air_model: 0,
        bunsen: 0.0,
        p_sat: P_ATM,
        n_nuc: 1e10,
        r_nuc: 5e-6,
        sigma: 0.072,
        tau_rel: 0.1,
        tau_abs: 10.0,
    };
    if let Some(c) = project.components.iter().find(|c| c.kind == "hyd_setup") {
        let p = P { comp: c, project, case };
        let e = ctxe(&c.name);
        let sp = HydSetupParams::try_read(&p).map_err(&e)?;
        let air_model: u8 = if sp.air_model == AIR_MODELS[2] {
            2
        } else if sp.air_model == AIR_MODELS[1] {
            1
        } else {
            0
        };
        setup = Setup {
            max_step: sp.max_step * 1e-3,
            cavitation: sp.cavitation,
            air: sp.air.max(0.0),
            gamma: sp.gamma.max(1.0),
            gravity: sp.gravity,
            air_model,
            bunsen: sp.bunsen.max(0.0),
            p_sat: sp.p_sat.max(0.0) * 1e5,
            n_nuc: sp.n_nuc.max(1.0),
            r_nuc: (sp.r_nuc * 1e-6).max(1e-8),
            sigma: sp.sigma.max(0.0),
            tau_rel: sp.tau_rel.max(0.0),
            tau_abs: sp.tau_abs.max(0.0),
        };
    }

    // ---- liquid lines: nodes joined by branches share one liquid, reference pressure and start temperature
    let nn = topo.members.len();
    let mut parent: Vec<usize> = (0..nn).collect();
    fn find(parent: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while parent[r] != r {
            r = parent[r];
        }
        r
    }
    for c in project.components.iter().filter(|c| super::is_hyd(&c.kind)) {
        for (a, b) in super::branch_ends(c) {
            if let (Some(na), Some(nb)) = (topo.node(c.id, a), topo.node(c.id, b)) {
                let (ra, rb) = (find(&mut parent, na), find(&mut parent, nb));
                parent[ra] = rb;
            }
        }
    }
    #[derive(Clone)]
    struct Line {
        fluid: String,
        t0: f64,
        p0: f64,
    }
    let mut lines: HashMap<usize, Line> = HashMap::new();
    for c in project.components.iter().filter(|c| matches!(c.kind.as_str(), "hyd_tank" | "hyd_ambient")) {
        let Some(n) = topo.node(c.id, "node") else { continue };
        let g = find(&mut parent, n);
        let p = P { comp: c, project, case };
        let e = ctxe(&c.name);
        let (t0, p0) = if c.kind == "hyd_tank" {
            (p.num("T0").map_err(&e)?, p.num("p").map_err(&e)? * 1e5)
        } else {
            (
                p.func("T").eval(0.0),
                if p.choice("mode") == defs::AMBIENT_MODES[0] { p.func("p").eval(0.0) * 1e5 } else { P_ATM },
            )
        };
        lines.entry(g).or_insert(Line { fluid: p.choice("fluid"), t0, p0 });
    }
    let mut fluid_names: Vec<String> = vec![];
    let mut fluids: Vec<Fluid> = vec![];
    let mut node_fluid = vec![0usize; nn];
    let mut node_line: Vec<Line> = vec![];
    for (n, nf) in node_fluid.iter_mut().enumerate() {
        let g = find(&mut parent, n);
        let l = lines.get(&g).cloned().unwrap_or(Line { fluid: "Water".into(), t0: 293.15, p0: P_ATM });
        let fi = match fluid_names.iter().position(|x| *x == l.fluid) {
            Some(i) => i,
            None => {
                fluids.push(fluid::fluid(&l.fluid)?);
                fluid_names.push(l.fluid.clone());
                fluids.len() - 1
            }
        };
        *nf = fi;
        node_line.push(l);
    }
    if fluids.is_empty() {
        fluids.push(fluid::fluid("Water")?);
    }
    let mut net = Net::new(fluids);
    for n in 0..nn {
        let (c0, i0) = topo.members[n][0].clone();
        let cname = project.comp(c0).map(|c| c.name.clone()).unwrap_or_default();
        net.nodes.push(Node::new(&format!("{cname}.{i0}"), node_fluid[n], node_line[n].p0, node_line[n].t0));
    }

    // ---- components
    let mut comps: Vec<CompRt> = vec![];
    let mut exts: Vec<ExtRt> = vec![];
    let mut waves: Vec<WaveSpec> = vec![];
    let mut user_errs: Vec<(String, ErrSlot)> = vec![];
    let mut rp_specs: Vec<(usize, f64, f64, f64)> = vec![];
    for c in &project.components {
        let is_inlet = super::is_liquid_domain_inlet(project, c);
        if !super::is_hyd(&c.kind) && !is_inlet {
            continue;
        }
        let p = P { comp: c, project, case };
        let e = ctxe(&c.name);
        let node = |i: &str| -> Result<usize, String> {
            topo.node(c.id, i).ok_or_else(|| e(format!("liquid interface '{i}' is missing")))
        };
        let add_branch =
            |net: &mut Net, name: String, a: usize, b: usize, law: Law, dz: f64, cells: Vec<Cell>| -> usize {
                let fi = net.nodes[a].fluid;
                net.branches.push(Branch::new(&name, a, b, law, dz, fi, cells));
                net.branches.len() - 1
            };
        let kind = match c.kind.as_str() {
            "hyd_setup" => K::Setup,
            "hyd_pipe" => {
                let (a, b) = (node("in")?, node("out")?);
                let pp = HydPipeParams::try_read(&p).map_err(&e)?;
                let wave = pp.mode == PIPE_MODES[1];
                let len = pp.len;
                let d = pp.d * 1e-3;
                let rough = pp.rough * 1e-6;
                if len <= 0.0 || d <= 0.0 {
                    return Err(e("length and diameter must be positive".into()));
                }
                let dz = if setup.gravity { pp.dz } else { 0.0 };
                let corr = Corr::from_name(&pp.corr);
                let nsub = if wave { 1 } else { pp.nsub.clamp(1, MAX_SUB) as usize };
                let area = PI * d * d / 4.0;
                let t_init = if pp.t0 > 0.0 { pp.t0 } else { net.nodes[a].t };
                let cells: Vec<Cell> = (0..nsub).map(|_| Cell::new(t_init, area * len / nsub as f64)).collect();
                let k_minor =
                    pp.k_minor.max(0.0) + friction::bend_k(pp.bend_deg, pp.bend_rd, rough / d, pp.bend_ld, pp.bend_re);
                let f_mult = pp.f_mult.max(0.0);
                // user-code correlations: probed here, so that a module that cannot serve the pipe stops the build
                let err_slot = ErrSlot::default();
                let user = (pp.corr == USER_FRICTION)
                    .then(|| {
                        UserFriction::new(&pp.friction_module, &pp.friction_params, rough / d, err_slot.clone())
                            .map_err(|m| e(format!("friction factor: {m}")))
                    })
                    .transpose()?;
                let htc = (pp.htc_model == USER_HTC)
                    .then(|| {
                        UserHtc::new(&pp.htc_module, &pp.htc_params, d, len / d, err_slot.clone())
                            .map_err(|m| e(format!("heat transfer coefficient: {m}")))
                    })
                    .transpose()?;
                if user.is_some() || htc.is_some() {
                    user_errs.push((c.name.clone(), err_slot));
                }
                let law = Law::Pipe { len, d, rough, k_minor, corr, user: user.clone(), f_mult };
                let br = add_branch(&mut net, c.name.clone(), a, b, law, dz, cells);
                // wall heat exchange through the heat interface(s)
                let per = pp.heat_mode == HEAT_MODES[1] && nsub > 1;
                let mut wall = false;
                if let Some(th) = thermal.as_mut() {
                    if per {
                        for j in 0..nsub {
                            if let Some(x) = th.ext_attach(c.id, &format!("heat_{}", j + 1)).map_err(&e)? {
                                net.branches[br].cells[j].ext = Some(x);
                                exts.push(ExtRt { ext: x, br, cells: vec![j], st: Settle::default() });
                                wall = true;
                            }
                        }
                    } else if let Some(x) = th.ext_attach(c.id, "heat").map_err(&e)? {
                        for cell in net.branches[br].cells.iter_mut() {
                            cell.ext = Some(x);
                        }
                        exts.push(ExtRt { ext: x, br, cells: (0..nsub).collect(), st: Settle::default() });
                        wall = true;
                    }
                }
                if wave {
                    let anchored_both = pp.anchoring == defs::ANCHORING[0];
                    let nu = pp.poisson;
                    let model = match pp.unsteady.as_str() {
                        s if s == UNSTEADY[1] => Unsteady::Zielke,
                        s if s == UNSTEADY[2] => Unsteady::VardyBrown,
                        s if s == UNSTEADY[3] => Unsteady::Trikha,
                        _ => Unsteady::Off,
                    };
                    let hose = (pp.wall == WALL_MODELS[1]).then_some((pp.vol_exp * 1e-6 / 1e5).max(0.0));
                    let mut creep: Vec<(f64, f64)> = vec![];
                    if pp.visco {
                        for (r, t_ms) in [(pp.creep1, pp.tau1), (pp.creep2, pp.tau2)] {
                            let t = t_ms * 1e-3;
                            if r > 0.0 && t > 0.0 {
                                creep.push((r, t));
                            }
                        }
                    }
                    waves.push(WaveSpec {
                        br,
                        name: c.name.clone(),
                        len,
                        d,
                        rough,
                        corr,
                        user,
                        dz,
                        nseg: pp.nseg.max(1) as f64,
                        unsteady: model,
                        re_ref: pp.re_ref,
                        e_wall: pp.e_wall * 1e9,
                        t_wall: pp.t_wall * 1e-3,
                        c1: if anchored_both { 1.0 - nu * nu } else { 1.0 - 0.5 * nu },
                        f_mult,
                        k_minor,
                        hose,
                        creep,
                    });
                }
                K::Pipe(PipeRt {
                    br,
                    moc: None,
                    len,
                    d,
                    h_mult: pp.h_mult.max(0.0),
                    wall,
                    wall_bc: friction::WallBc::from_name(&pp.wall_bc),
                    entry_length: pp.entry_length,
                    htc,
                })
            }
            "hyd_junction" => {
                let n = node("node")?;
                let jp = HydJunctionParams::try_read(&p).map_err(&e)?;
                let vol = jp.vol * 1e-3;
                if net.nodes[n].vol <= V_MIN * 1.0001 {
                    net.nodes[n].vol = vol.max(V_MIN);
                } else {
                    net.nodes[n].vol += vol.max(0.0);
                }
                if jp.t0 > 0.0 {
                    net.nodes[n].t = jp.t0;
                }
                if jp.rp {
                    rp_specs.push((comps.len(), jp.r_nuc * 1e-6, jp.n_nuc, jp.sigma));
                }
                K::Junction(n, None)
            }
            "hyd_tank" => {
                let n = node("node")?;
                let tp = HydTankParams::try_read(&p).map_err(&e)?;
                let (pr, v_tank, fill) = (tp.p * 1e5, tp.v_tank * 1e-3, tp.fill.clamp(0.01, 0.99));
                let mut surge = 0.0;
                if tp.vented {
                    net.nodes[n].fixed = Some(pr);
                } else if tp.surge {
                    surge = tp.area.max(1e-6);
                } else {
                    net.nodes[n].gas =
                        Some(Gas { p0: pr, v0: (1.0 - fill) * v_tank, n: tp.n_poly.max(1.0), v_tot: v_tank });
                }
                net.nodes[n].p = pr;
                net.nodes[n].vol = (fill * v_tank).max(V_MIN);
                K::Tank(n, surge)
            }
            "hyd_ambient" => {
                let n = node("node")?;
                let ap = HydAmbientParams::try_read(&p).map_err(&e)?;
                let flow = ap.mode != defs::AMBIENT_MODES[0];
                let rt = AmbRt { node: n, flow, p: ap.p, q: ap.q, t: ap.t };
                net.nodes[n].t_fix = Some(rt.t.eval(0.0));
                net.nodes[n].t = rt.t.eval(0.0);
                if !flow {
                    net.nodes[n].fixed = Some(rt.p.eval(0.0) * 1e5);
                    net.nodes[n].p = rt.p.eval(0.0) * 1e5;
                }
                K::Ambient(rt)
            }
            "hyd_pump" => {
                let (a, b) = (node("in")?, node("out")?);
                let pp = HydPumpParams::try_read(&p).map_err(&e)?;
                let n_rated = pp.n_rated.max(1.0);
                let fl = net.fluids[net.nodes[a].fluid].clone();
                let rho = fl.rho(net.nodes[a].t, P_ATM);
                let q_bep = (pp.q_bep / LPM).max(1e-9);
                let no_rev = pp.no_reverse;
                let law = if pp.curve == PUMP_CURVES[1] {
                    let pts = table_pts(&pp.table)
                        .filter(|v| v.len() >= 2)
                        .ok_or_else(|| e("the head table needs at least two points".into()))?;
                    let q: Vec<f64> = pts.iter().map(|x| x[0] / LPM).collect();
                    let h: Vec<f64> = pts.iter().map(|x| x[1]).collect();
                    let q_last = q[q.len() - 1].max(1e-9);
                    let h_max = h.iter().cloned().fold(0.0, f64::max);
                    let k_ext = h[h.len() - 1].max(0.25 * h_max) / (q_last * q_last);
                    Law::PumpTable {
                        q,
                        h: h.clone(),
                        k_ext,
                        s: 1.0,
                        rev: if no_rev { 10.0 * rho * G * h_max / q_bep } else { 0.0 },
                    }
                } else {
                    let h0 = pp.h0;
                    let q_max = (pp.q_max / LPM).max(1e-9);
                    Law::PumpQuad {
                        h0,
                        k: h0 / (q_max * q_max),
                        s: 1.0,
                        rev: if no_rev { 10.0 * rho * G * h0 / q_bep } else { 0.0 },
                    }
                };
                let drive = if pp.drive == PUMP_DRIVES[1] {
                    match shaft_interfaces.get(&(c.id, "shaft".to_string())) {
                        Some(&sid) if Some(sid) != gs => {
                            let g = cx.reaction_shaft(c.id, "housing", pp.housing_axis).map_err(&e)?;
                            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                            Drive::Shaft(sid, item)
                        }
                        _ => return Err(e("the shaft drive needs a shaft wired to the 'shaft' interface".into())),
                    }
                } else {
                    Drive::Speed(pp.speed)
                };
                let n0 = match &drive {
                    Drive::Speed(f) => f.eval(0.0).max(0.0),
                    Drive::Shaft(..) => n_rated,
                };
                let t_init = net.nodes[a].t;
                let mut br =
                    Branch::new(&c.name, a, b, law, 0.0, net.nodes[a].fluid, vec![Cell::new(t_init, pp.vol * 1e-6)]);
                br.dev = Dev::Pump(PumpDev {
                    n_rated,
                    n: n0,
                    eta_peak: pp.eta_peak.clamp(0.05, 1.0),
                    q_bep,
                    eta_motor: pp.eta_motor.clamp(0.05, 1.0),
                    heat_frac: pp.heat_frac.clamp(0.0, 1.0),
                    head: 0.0,
                    p_hyd: 0.0,
                    p_shaft: 0.0,
                    eta: 0.0,
                    torque: 0.0,
                });
                net.branches.push(br);
                K::Pump(PumpRt { br: net.branches.len() - 1, drive, energy: 0.0 })
            }
            "hyd_turbine" => {
                let (a, b) = (node("in")?, node("out")?);
                let tp = HydTurbineParams::try_read(&p).map_err(&e)?;
                let kind = if tp.kind == TURBINE_TYPES[2] {
                    TurbineKind::Pelton
                } else if tp.kind == TURBINE_TYPES[1] {
                    TurbineKind::Kaplan
                } else {
                    TurbineKind::Francis
                };
                let drive = if tp.drive == TURBINE_DRIVES[1] {
                    match shaft_interfaces.get(&(c.id, "shaft".to_string())) {
                        Some(&sid) if Some(sid) != gs => {
                            let g = cx.reaction_shaft(c.id, "housing", tp.housing_axis).map_err(&e)?;
                            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                            Drive::Shaft(sid, item)
                        }
                        _ => return Err(e("the shaft drive needs a shaft wired to the 'shaft' interface".into())),
                    }
                } else {
                    Drive::Speed(tp.speed)
                };
                let n_rated = tp.n_rated.max(1.0);
                let y0 = tp.gate.eval(0.0).clamp(0.0, 1.0);
                let mut td = TurbineDev::new(
                    kind,
                    (tp.h_r, tp.q_r, n_rated, tp.eta_max, tp.y_rated),
                    (tp.k_flow, tp.q_nl, tp.n_run, tp.a_gate),
                    (tp.x_best, tp.x_run, tp.d_runner),
                    (tp.tau, tp.t_open, tp.t_close),
                    y0,
                );
                td.n = match &drive {
                    Drive::Speed(f) => f.eval(0.0).max(0.0),
                    Drive::Shaft(..) => n_rated,
                };
                let t_init = net.nodes[a].t;
                let law = td.law();
                let mut br =
                    Branch::new(&c.name, a, b, law, 0.0, net.nodes[a].fluid, vec![Cell::new(t_init, tp.vol * 1e-3)]);
                br.dev = Dev::Turbine(td);
                net.branches.push(br);
                K::Turbine(TurbineRt { br: net.branches.len() - 1, drive, gate: tp.gate, energy: 0.0 })
            }
            "hyd_valve_2way" | "hyd_valve_3way" | "hyd_valve_4way" | "hyd_thermostat" => {
                let ch = Char::from_name(&p.choice("characteristic"));
                let kvs = p.num("kvs").map_err(&e)?.max(1e-6);
                let leak = p.num("leak").map_err(&e)?.max(1e-6);
                let tau = if c.kind == "hyd_thermostat" { 0.0 } else { p.num("tau").map_err(&e)?.max(0.0) };
                let cell = |net: &Net, a: usize| Cell::new(net.nodes[a].t, 1e-6);
                let add = |net: &mut Net, tag: &str, a: usize, b: usize, v: Valve| -> usize {
                    let cl = cell(&*net, a);
                    let mut br = Branch::new(
                        &format!("{}{tag}", c.name),
                        a,
                        b,
                        Law::Turb { c: 1.0, k1: 0.0 },
                        0.0,
                        net.nodes[a].fluid,
                        vec![cl],
                    );
                    br.dev = Dev::Valve(v);
                    net.branches.push(br);
                    net.branches.len() - 1
                };
                match c.kind.as_str() {
                    "hyd_valve_2way" => {
                        let pos = p.func("position");
                        let x0 = pos.eval(0.0).clamp(0.0, 1.0);
                        let br = add(
                            &mut net,
                            "",
                            node("in")?,
                            node("out")?,
                            make_valve(kvs, ch, leak, Role::Direct, None, x0, tau, 0.0, 1.0),
                        );
                        K::Valve2(ValveRt { brs: vec![br], pos, wax: false })
                    }
                    "hyd_valve_3way" => {
                        let pos = p.func("position");
                        let x0 = pos.eval(0.0).clamp(0.0, 1.0);
                        let com = node("common")?;
                        let ba = add(
                            &mut net,
                            " common-a",
                            com,
                            node("a")?,
                            make_valve(kvs, ch, leak, Role::Inverse, None, x0, tau, 0.0, 1.0),
                        );
                        let bb = add(
                            &mut net,
                            " common-b",
                            com,
                            node("b")?,
                            make_valve(kvs, ch, leak, Role::Direct, Some(ba), x0, tau, 0.0, 1.0),
                        );
                        K::Valve3(ValveRt { brs: vec![ba, bb], pos, wax: false })
                    }
                    "hyd_valve_4way" => {
                        let pos = p.func("position");
                        let x0 = pos.eval(0.0).clamp(-1.0, 1.0);
                        let (np, nt, na, nb) = (node("p")?, node("t")?, node("a")?, node("b")?);
                        let mut v0 = make_valve(kvs, ch, leak, Role::Pos, None, x0, tau, -1.0, 1.0);
                        v0.fn_hz = p.num("fn_hz").map_err(&e)?.max(0.0);
                        v0.zeta = p.num("zeta").map_err(&e)?.max(0.0);
                        let b0 = add(&mut net, " P-A", np, na, v0);
                        let b1 = add(
                            &mut net,
                            " B-T",
                            nb,
                            nt,
                            make_valve(kvs, ch, leak, Role::Pos, Some(b0), x0, tau, -1.0, 1.0),
                        );
                        let b2 = add(
                            &mut net,
                            " P-B",
                            np,
                            nb,
                            make_valve(kvs, ch, leak, Role::Neg, Some(b0), x0, tau, -1.0, 1.0),
                        );
                        let b3 = add(
                            &mut net,
                            " A-T",
                            na,
                            nt,
                            make_valve(kvs, ch, leak, Role::Neg, Some(b0), x0, tau, -1.0, 1.0),
                        );
                        K::Valve4(ValveRt { brs: vec![b0, b1, b2, b3], pos, wax: false })
                    }
                    _ => {
                        let com = node("common")?;
                        let t_s = net.nodes[com].t;
                        let (t_open, dt_full, hyst) = (
                            p.num("T_open").map_err(&e)?,
                            p.num("dT_full").map_err(&e)?.max(1e-6),
                            p.num("hyst").map_err(&e)?.max(0.0),
                        );
                        let x0 = ((t_s - t_open) / dt_full).clamp(0.0, 1.0);
                        let mut v = make_valve(kvs, ch, leak, Role::Direct, None, x0, 0.0, 0.0, 1.0);
                        v.wax = Some(Wax {
                            t_open,
                            dt_full,
                            hyst,
                            tau: p.num("tau_wax").map_err(&e)?.max(0.0),
                            ts: t_s,
                            x: x0,
                            sense: com,
                        });
                        let br = add(&mut net, " rad", com, node("rad")?, v);
                        let bb = add(
                            &mut net,
                            " byp",
                            com,
                            node("byp")?,
                            make_valve(kvs, ch, leak, Role::Inverse, Some(br), x0, 0.0, 0.0, 1.0),
                        );
                        K::Thermostat(ValveRt { brs: vec![br, bb], pos: FnSpec::Const { v: x0 }, wax: true })
                    }
                }
            }
            "hyd_cold_plate" => {
                let (a, b) = (node("in")?, node("out")?);
                let cp = HydColdPlateParams::try_read(&p).map_err(&e)?;
                let fl = net.fluids[net.nodes[a].fluid].clone();
                let t_init = if cp.t0 > 0.0 { cp.t0 } else { net.nodes[a].t };
                let q_rated = (cp.q_rated / LPM).max(1e-9);
                let law = bench_law(&fl, t_init, q_rated, cp.dp_rated * 1e3, cp.lam);
                let nseg = cp.nseg.clamp(1, 50) as usize;
                let vol = cp.vol * 1e-6;
                let cells: Vec<Cell> = (0..nseg).map(|_| Cell::new(t_init, vol / nseg as f64)).collect();
                let br = add_branch(&mut net, c.name.clone(), a, b, law, 0.0, cells);
                let mut wall = false;
                if let Some(th) = thermal.as_mut()
                    && let Some(x) = th.ext_attach(c.id, "heat").map_err(&e)?
                {
                    for cell in net.branches[br].cells.iter_mut() {
                        cell.ext = Some(x);
                    }
                    exts.push(ExtRt { ext: x, br, cells: (0..nseg).collect(), st: Settle::default() });
                    wall = true;
                }
                K::Cold(ColdRt {
                    br,
                    geometry: cp.mode == defs::COLD_PLATE_MODES[0],
                    dh: cp.dh * 1e-3,
                    area: cp.area,
                    n_ch: cp.n_ch.max(1) as f64,
                    ua: cp.ua.max(0.0),
                    expn: cp.expn,
                    m_rated: fl.rho(t_init, P_ATM) * q_rated,
                    wall,
                })
            }
            "hyd_hx" => {
                let (a, b) = (node("in")?, node("out")?);
                let hp = HydHxParams::try_read(&p).map_err(&e)?;
                let liquid2 = hp.secondary == defs::HX_SECONDARY[0];
                let fl = net.fluids[net.nodes[a].fluid].clone();
                let t1 = if hp.t0 > 0.0 { hp.t0 } else { net.nodes[a].t };
                let q1 = (hp.q_rated / LPM).max(1e-9);
                let law1 = bench_law(&fl, t1, q1, hp.dp_rated * 1e3, hp.lam);
                let br1 = add_branch(
                    &mut net,
                    format!("{} side 1", c.name),
                    a,
                    b,
                    law1,
                    0.0,
                    vec![Cell::new(t1, hp.vol * 1e-6)],
                );
                let m1_0 = fl.rho(t1, P_ATM) * q1;
                let t_air = hp.t_air;
                let air_flow = hp.air_flow;
                let cp_air = hp.cp_air.max(1.0);
                let (br2, m2_0, air) = if liquid2 {
                    let (a2, b2) = (node("in2")?, node("out2")?);
                    let fl2 = net.fluids[net.nodes[a2].fluid].clone();
                    let t2 = net.nodes[a2].t;
                    let q2 = (hp.q_rated2 / LPM).max(1e-9);
                    let law2 = bench_law(&fl2, t2, q2, hp.dp_rated2 * 1e3, hp.lam2);
                    let i2 = add_branch(
                        &mut net,
                        format!("{} side 2", c.name),
                        a2,
                        b2,
                        law2,
                        0.0,
                        vec![Cell::new(t2, hp.vol2 * 1e-6)],
                    );
                    net.branches[i2].hx = Some(HxRole::Secondary(br1));
                    (Some(i2), fl2.rho(t2, P_ATM) * q2, None)
                } else {
                    let air = Air { t_in: t_air.eval(0.0), mdot: air_flow.eval(0.0).max(0.0), cp: cp_air };
                    (None, hp.air_rated.max(1e-9), Some(air))
                };
                net.branches[br1].hx = Some(HxRole::Primary(Hx {
                    partner: br2,
                    air,
                    ua0: hp.ua.max(1e-9),
                    share: hp.share.clamp(0.01, 0.99),
                    expn: hp.expn,
                    m1_0,
                    m2_0,
                    arr: Arr::from_name(&hp.arrangement),
                    ua: 0.0,
                    ntu: 0.0,
                    eff: 0.0,
                    q: 0.0,
                    k: 0.0,
                }));
                K::Hx(HxRt { br1, br2, t_air, air_flow, cp_air, energy: 0.0 })
            }
            "hyd_orifice" => {
                let (a, b) = (node("in")?, node("out")?);
                let op = HydOrificeParams::try_read(&p).map_err(&e)?;
                let area = PI * (op.d * 1e-3).powi(2) / 4.0;
                let cda = op.cd.clamp(0.05, 1.5) * area;
                let cc = 1.0 / (2.0 * cda * cda);
                let t_init = net.nodes[a].t;
                K::Orifice(add_branch(
                    &mut net,
                    c.name.clone(),
                    a,
                    b,
                    Law::Turb { c: cc, k1: turb_k1(cc) },
                    0.0,
                    vec![Cell::new(t_init, 1e-6)],
                ))
            }
            "hyd_check_valve" | "hyd_relief_valve" => {
                let (a, b) = (node("in")?, node("out")?);
                let d_seat = p.num("d_seat").map_err(&e)? * 1e-3;
                let a_p = PI * d_seat * d_seat / 4.0;
                let (dp_c, x_max) =
                    (p.num("p_crack").map_err(&e)? * 1e5, (p.num("x_max").map_err(&e)? * 1e-3).max(1e-6));
                let dp_f = (p.num("p_full").map_err(&e)? * 1e5).max(dp_c * 1.05 + 1e3);
                let k = (dp_f - dp_c) * a_p / x_max;
                let m = (p.num("m").map_err(&e)? * 1e-3).max(1e-6);
                let pp = Poppet {
                    m,
                    k,
                    c: 2.0 * p.num("zeta").map_err(&e)?.max(0.0) * (k * m).sqrt(),
                    x: 0.0,
                    v: 0.0,
                    x_max,
                    x_pre: dp_c * a_p / k,
                    a_p,
                    d_seat,
                    cd: p.num("cd").map_err(&e)?.clamp(0.05, 1.0),
                    a_leak: (p.num("a_leak").map_err(&e)? * 1e-6).max(1e-12),
                };
                let t_init = net.nodes[a].t;
                let mut br = Branch::new(
                    &c.name,
                    a,
                    b,
                    Law::Turb { c: 1.0, k1: 0.0 },
                    0.0,
                    net.nodes[a].fluid,
                    vec![Cell::new(t_init, 1e-6)],
                );
                br.dev = Dev::Poppet(pp);
                net.branches.push(br);
                K::Poppet(net.branches.len() - 1)
            }
            "hyd_cylinder" => {
                let (na, nb) = (node("a")?, node("b")?);
                let cp = HydCylinderParams::try_read(&p).map_err(&e)?;
                let (bore, rod_d) = (cp.bore * 1e-3, cp.rod_d * 1e-3);
                if rod_d >= bore || bore <= 0.0 {
                    return Err(e("the rod diameter must be smaller than the bore".into()));
                }
                let stroke = (cp.stroke * 1e-3).max(1e-6);
                let (area_a, area_b) = (PI * bore * bore / 4.0, PI * (bore * bore - rod_d * rod_d) / 4.0);
                let x_init = (cp.x0 * 1e-3).clamp(0.0, stroke);
                let rod = mech_interfaces.get(&(c.id, "rod".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
                let body = match rod {
                    None => None,
                    Some(rb) => {
                        let block = mech_interfaces
                            .get(&(c.id, "housing".to_string()))
                            .and_then(|f| f.body_id())
                            .filter(|b| *b >= 0);
                        let ax = unit(cp.axis);
                        let bp = cx.sim.body_get(rb);
                        let (bpos, bq) = ([bp[0], bp[1], bp[2]], [bp[3], bp[4], bp[5], bp[6]]);
                        let (gpos, gq) = match block {
                            Some(bk) => {
                                let s = cx.sim.body_get(bk);
                                ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
                            }
                            None => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
                        };
                        let rel = [bpos[0] - gpos[0], bpos[1] - gpos[1], bpos[2] - gpos[2]];
                        let axis_blk = qrot(inv_q(gq), ax);
                        let fp = cx.sim.function(0, &[0.0])?;
                        cx.sim.body_load(rb, false, [0.0; 3], qrot(inv_q(bq), ax), true, fp)?;
                        let fb = match block {
                            Some(bk) => {
                                let f = cx.sim.function(0, &[0.0])?;
                                // the reaction acts on the line of the bore (through the rod body, along the axis)
                                let bore_pt = qrot(inv_q(gq), rel);
                                cx.sim.body_load(bk, false, bore_pt, axis_blk.map(|x| -x), true, f)?;
                                f
                            }
                            None => -1,
                        };
                        Some(BodyRt { rod: rb, block, axis: axis_blk, s_ref: dot(rel, ax), fp, fb })
                    }
                };
                let m = cp.m_piston.max(1e-6);
                K::Cyl(CylRt {
                    na,
                    nb,
                    area_a,
                    area_b,
                    stroke,
                    x: x_init,
                    v: 0.0,
                    m,
                    c: cp.c_visc.max(0.0),
                    f_coul: cp.f_coul.max(0.0),
                    f_ext: cp.f_ext,
                    k_load: cp.k_load,
                    x_init,
                    v_dead: (cp.v_dead * 1e-6).max(1e-9),
                    body,
                    f_hyd: 0.0,
                    power: 0.0,
                })
            }
            "hyd_plunger" => {
                let (a, b) = (node("in")?, node("out")?);
                let pp = HydPlungerParams::try_read(&p).map_err(&e)?;
                let d_p = pp.d_p * 1e-3;
                if d_p <= 0.0 {
                    return Err(e("the plunger diameter must be positive".into()));
                }
                let area = PI * d_p * d_p / 4.0;
                let cam = if pp.profile == CAM_PROFILES[1] {
                    let pts = table_pts(&pp.lift_tab)
                        .filter(|v| v.len() >= 2)
                        .ok_or_else(|| e("the lift table needs at least two points".into()))?;
                    Cam::Table { th: pts.iter().map(|x| x[0]).collect(), h: pts.iter().map(|x| x[1] * 1e-3).collect() }
                } else {
                    Cam::Harmonic { h_max: (pp.h_max * 1e-3).max(0.0), lobes: pp.lobes.max(1) as f64 }
                };
                let phase = pp.phase.to_radians();
                let fi = net.nodes[a].fluid;
                let t_init = if pp.t0 > 0.0 { pp.t0 } else { net.nodes[a].t };
                let fl = net.fluids[fi].clone();
                let v_dead = (pp.v_dead * 1e-9).max(1e-12);
                let chamber = Node::new(&format!("{}.chamber", c.name), fi, net.nodes[a].p, t_init);
                net.nodes.push(chamber);
                let ch = net.nodes.len() - 1;
                let (d_out, cd_out) = (pp.d_out * 1e-3, pp.cd_out);
                let br_port = add_branch(
                    &mut net,
                    format!("{} port", c.name),
                    a,
                    ch,
                    orifice_law(0.0),
                    0.0,
                    vec![Cell::new(t_init, 1e-9)],
                );
                let br_out = add_branch(
                    &mut net,
                    format!("{} delivery", c.name),
                    ch,
                    b,
                    orifice_law(cd_out * PI * d_out * d_out / 4.0),
                    0.0,
                    vec![Cell::new(t_init, 1e-9)],
                );
                // eccentric annular gap (Merritt 1967): Q = π·d·c³·Δp·(1 + 1.5·ε²)/(12·μ·L)
                let (gap, l_gap, ecc) = (pp.gap * 1e-6, pp.l_gap * 1e-3, pp.ecc.clamp(0.0, 0.99));
                let mu = fl.mu(t_init);
                let k_leak = if gap > 0.0 {
                    12.0 * mu * l_gap.max(1e-6) / (PI * d_p * gap.powi(3) * (1.0 + 1.5 * ecc * ecc))
                } else {
                    1e20
                };
                let br_leak = add_branch(
                    &mut net,
                    format!("{} leakage", c.name),
                    ch,
                    a,
                    Law::Bench { k1: k_leak, k2: 0.0, rho_ref: fl.rho(t_init, P_ATM), mu_ref: mu },
                    0.0,
                    vec![Cell::new(t_init, 1e-9)],
                );
                let drive = if pp.drive == PLUNGER_DRIVES[1] {
                    match shaft_interfaces.get(&(c.id, "shaft".to_string())) {
                        Some(&sid) if Some(sid) != gs => {
                            let g = cx.reaction_shaft(c.id, "housing", pp.housing_axis).map_err(&e)?;
                            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                            let a0 = cx.sim.shaft_get(sid)[0];
                            PDrive::Shaft(sid, item, a0)
                        }
                        _ => return Err(e("the shaft drive needs a shaft wired to the 'shaft' interface".into())),
                    }
                } else {
                    PDrive::Speed(pp.rpm * PI / 30.0)
                };
                let omega = match drive {
                    PDrive::Speed(w) => w,
                    PDrive::Shaft(sid, _, _) => cx.sim.shaft_get(sid)[1],
                };
                let h_spill_fn = pp.h_spill;
                let mut pl = PlungerRt {
                    ch,
                    br_port,
                    br_out,
                    br_leak,
                    area,
                    v_dead,
                    cam,
                    phase,
                    h_close: pp.h_close * 1e-3,
                    h_spill: h_spill_fn.eval(0.0) * 1e-3,
                    h_spill_fn,
                    d_port: (pp.d_port * 1e-3).max(0.0),
                    n_port: pp.n_port.max(1) as f64,
                    cd_port: pp.cd_port.max(0.0),
                    drive,
                    theta: phase,
                    omega,
                    torque: 0.0,
                    last_step_torque: 0.0,
                    torque_acc: 0.0,
                    t_acc: 0.0,
                    port_area: 0.0,
                    delivered: 0.0,
                    last_stroke: 0.0,
                    stroke: 0,
                };
                pl.stroke = pl.stroke_index(phase);
                pl.port_area = pl.port(phase);
                // liquid volume of the chamber node for the energy balance: the mean chamber volume
                net.nodes[ch].vol = v_dead + 0.5 * area * pl.cam.top();
                K::Plunger(pl)
            }
            "hyd_injector" => {
                let a = node("in")?;
                let ip = HydInjectorParams::try_read(&p).map_err(&e)?;
                let fi = net.nodes[a].fluid;
                let t_init = net.nodes[a].t;
                let p_back = ip.p_back * 1e5;
                let mut back_node = Node::new(&format!("{}.back", c.name), fi, p_back, t_init);
                back_node.fixed = Some(p_back);
                net.nodes.push(back_node);
                let back = net.nodes.len() - 1;
                let drive = if ip.drive == INJ_DRIVES[1] {
                    let pz = peer_of(project, c.id, "act", "el_piezo", "act").ok_or_else(|| {
                        e("the piezo drive needs 'act' wired to the 'act' interface of a Piezo Stack Actuator".into())
                    })?;
                    NDrive::Piezo(pz.name.clone())
                } else {
                    NDrive::Lift(ip.lift)
                };
                let gas = peer_of(project, c.id, "cyl", "gas_cylinder", "inj").map(|g| g.name.clone());
                let alpha = ip.seat_angle.to_radians();
                let seat = ip.cd_seat.max(0.0) * PI * ip.d_seat * 1e-3 * alpha.sin().abs();
                let d_h = ip.d_hole * 1e-6;
                let holes = ip.cd_hole.max(0.0) * (ip.n_holes.max(1) as f64) * PI * d_h * d_h / 4.0;
                if seat <= 0.0 || holes <= 0.0 {
                    return Err(e("the seat and the holes need positive diameters and discharge coefficients".into()));
                }
                let mut inj = InjRt {
                    br: 0,
                    back,
                    drive,
                    ratio: ip.ratio,
                    lash: ip.lash * 1e-6,
                    x_max: (ip.x_max * 1e-6).max(0.0),
                    k_c: ip.k_c,
                    k_spring: ip.k_spring,
                    f_pre: ip.f_pre,
                    a_hyd: ip.a_hyd * 1e-6,
                    seat,
                    holes,
                    p_back,
                    p_back0: p_back,
                    synced: false,
                    gas,
                    n_couple: ip.n_couple.clamp(1, 1000) as usize,
                    x: 0.0,
                    x_stack: 0.0,
                    x_stack0: 0.0,
                    x_stack1: 0.0,
                    force: 0.0,
                    mdot_acc: 0.0,
                    t_acc: 0.0,
                    mdot: 0.0,
                    mass: 0.0,
                };
                if let NDrive::Lift(f) = &inj.drive {
                    inj.x = (f.eval(0.0) * 1e-6).clamp(0.0, inj.x_max);
                }
                inj.br = add_branch(
                    &mut net,
                    c.name.clone(),
                    a,
                    back,
                    orifice_law(inj.cda()),
                    0.0,
                    vec![Cell::new(t_init, 1e-9)],
                );
                K::Injector(inj)
            }
            "cfd_inlet" | "sph_inlet" => {
                let n = node("liquid")?;
                let p_amb = p.num("p_amb").unwrap_or(P_ATM).max(1.0);
                net.nodes[n].fixed = Some(p_amb);
                net.nodes[n].p = p_amb;
                let t_init = net.nodes[n].t;
                let fl = &net.fluids[net.nodes[n].fluid];
                let rho = fl.rho(t_init, p_amb);
                let cp = fl.cp(t_init);
                K::LiquidInlet(LiquidInletRt {
                    comp_id: c.id,
                    node: n,
                    p_back: p_amb,
                    p_back0: p_amb,
                    synced: false,
                    mdot_acc: 0.0,
                    q_acc: 0.0,
                    t_acc: 0.0,
                    mdot: 0.0,
                    q_vol: 0.0,
                    mass: 0.0,
                    t_flow: t_init,
                    rho,
                    cp,
                })
            }
            other => return Err(e(format!("unknown liquid component kind '{other}'"))),
        };
        comps.push(CompRt { name: c.name.clone(), kind });
    }

    // ---- vapour cavities at the free nodes
    if setup.cavitation {
        for n in net.nodes.iter_mut() {
            if n.fixed.is_none() && n.gas.is_none() {
                n.cav = Some(Cav { p_vap: 0.0, vol: 0.0, pinned: false });
            }
        }
        let fl = net.fluids.clone();
        for n in net.nodes.iter_mut() {
            let pv = fl[n.fluid].p_vap(n.t);
            if let Some(c) = n.cav.as_mut() {
                c.p_vap = pv;
            }
        }
    }

    // ---- the time step: wave pipes fix it
    let dt_study = project.study.dt;
    let mut h_target = if setup.max_step > 0.0 { setup.max_step } else { f64::INFINITY };
    if transient && dt_study > 0.0 {
        h_target = h_target.min(dt_study);
        // coupling sub-steps of the injector nozzles
        for c in &comps {
            if let K::Injector(inj) = &c.kind
                && inj.n_couple > 1
            {
                h_target = h_target.min(dt_study / inj.n_couple as f64);
            }
        }
    }
    let mut a_noms: Vec<f64> = vec![];
    for w in &waves {
        let (ni, p_ref) = (net.branches[w.br].a, net.nodes[net.branches[w.br].a].p.max(P_ATM));
        let fl = net.fluids[net.nodes[ni].fluid].clone();
        let t = net.nodes[ni].t;
        // the bubbly model carries the free gas in its bubbles: the grid runs at the wave speed of the pure liquid
        let b_l = fl.bulk(t, p_ref);
        let b_eff = if setup.air_model == 2 { b_l } else { setup.bulk(b_l, p_ref) };
        let rho = fl.rho(t, p_ref);
        let a_nom = match w.hose {
            // hose: 1/a² = ρ·(1/B + (1/A)·dA/dp) with the volumetric expansion dA/dp of the hose
            Some(cp) => 1.0 / (rho * (1.0 / b_eff + cp / (PI * w.d * w.d / 4.0))).sqrt(),
            None => wave_speed(b_eff, rho, w.d, w.e_wall, w.t_wall, w.c1),
        };
        a_noms.push(a_nom);
        h_target = h_target.min(w.len / (a_nom * w.nseg));
    }
    // cylinders: the hydraulic natural frequency of the piston on its two chambers
    let mut cyl_limit = f64::INFINITY;
    for c in &comps {
        if let K::Cyl(cy) = &c.kind {
            let fl = &net.fluids[net.nodes[cy.na].fluid];
            let b =
                setup.bulk(fl.bulk(net.nodes[cy.na].t, net.nodes[cy.na].p.max(P_ATM)), net.nodes[cy.na].p.max(P_ATM));
            let (va, vb) = (
                cy.v_dead + cy.area_a * cy.x.min(cy.stroke * 0.5),
                cy.v_dead + cy.area_b * (cy.stroke - cy.x).min(cy.stroke * 0.5),
            );
            let w = (b * (cy.area_a * cy.area_a / va + cy.area_b * cy.area_b / vb) / cy.m).sqrt();
            cyl_limit = cyl_limit.min(0.2 / w.max(1e-9));
            if cy.body.is_some() && transient && dt_study * w > 0.5 {
                cx.log.push(format!(
                    "warning: {}: the study step {} s is long against the hydraulic stiffness of the cylinder (natural frequency {:.0} Hz): the explicit exchange with the body may be unstable; use a step below {:.2e} s",
                    c.name,
                    crate::model::fmt_num(dt_study),
                    w / (2.0 * PI),
                    0.5 / w
                ));
            }
        }
    }
    h_target = h_target.min(cyl_limit).min(net.h_limit());
    if !h_target.is_finite() {
        h_target = if dt_study > 0.0 { dt_study } else { 1e-3 };
    }
    let n_sub =
        if transient && dt_study > 0.0 { ((dt_study / h_target) * (1.0 - 1e-9)).ceil().max(1.0) as usize } else { 1 };
    let h = if transient && dt_study > 0.0 { dt_study / n_sub as f64 } else { h_target };

    // ---- wave pipes
    for (w, a_nom) in waves.iter().zip(&a_noms) {
        let (ni, no) = (net.branches[w.br].a, net.branches[w.br].b);
        let fl = net.fluids[net.nodes[ni].fluid].clone();
        let t = net.nodes[ni].t;
        let (rho, mu, pv) = (fl.rho(t, P_ATM), fl.mu(t), fl.p_vap(t));
        let mut m = Moc::new(&w.name, [ni, no], w.len, w.d, w.rough, w.corr, w.dz, rho, mu, pv, *a_nom, h);
        m.user = w.user.clone();
        m.cavitation = setup.cavitation;
        m.f_mult = w.f_mult;
        m.k_minor = w.k_minor;
        if w.unsteady != Unsteady::Off {
            m.set_unsteady(w.unsteady, w.re_ref, 20);
        }
        if !w.creep.is_empty() {
            // creep compliances as fractions of the instantaneous wall compliance χ_w = (1/A)·dA/dp = 2·dε/dp
            let area = PI * w.d * w.d / 4.0;
            let chi = match w.hose {
                Some(cp) => cp / area,
                None if w.e_wall.is_finite() && w.e_wall > 0.0 && w.t_wall > 0.0 => w.c1 * w.d / (w.e_wall * w.t_wall),
                None => 0.0,
            };
            let elems: Vec<(f64, f64)> = w.creep.iter().map(|(r, tau)| (r * chi / 2.0, *tau)).collect();
            m.set_viscoelastic(&elems);
        }
        if setup.air_model == 2 {
            m.set_bubbly(GasParams {
                n_nuc: setup.n_nuc,
                r_min: setup.r_nuc,
                sigma: setup.sigma,
                kappa: setup.gamma,
                theta0: setup.air,
                theta_tot: setup.air + setup.bunsen * setup.p_sat / P_ATM,
                bunsen: setup.bunsen,
                tau_rel: setup.tau_rel,
                tau_abs: setup.tau_abs,
                p_ref: P_ATM,
            });
        }
        net.branches[w.br].moc = Some(net.moc.len());
        for cp in comps.iter_mut() {
            if let K::Pipe(pr) = &mut cp.kind
                && pr.br == w.br
            {
                pr.moc = Some(net.moc.len());
            }
        }
        cx.log.push(format!(
            "{}: wave pipe, {} reaches, wave speed {:.1} m/s (nominal {:.1} m/s), step {:.3e} s{}{}",
            w.name,
            m.n,
            m.a,
            m.a_nominal,
            h,
            if m.has_viscoelastic() { ", viscoelastic wall" } else { "" },
            if m.bubbly.is_some() { ", bubbly liquid" } else { "" }
        ));
        net.moc.push(m);
    }

    // ---- initial state: the steady flow at t = 0
    net.apply_devices();
    device_laws(&mut net, &mut comps, 0.0, 0.0, 1.0);
    net.refresh_props();
    net.solve_hydraulics(None);
    let has_liquid_inlet = comps.iter().any(|c| matches!(c.kind, K::LiquidInlet(_)));
    if has_liquid_inlet {
        let _ = net.advance_energy(None);
        for c in comps.iter_mut() {
            if let K::LiquidInlet(li) = &mut c.kind {
                let nd = &net.nodes[li.node];
                let fl = &net.fluids[nd.fluid];
                let rho = fl.rho(nd.t, nd.p.max(P_ATM)).max(1.0);
                let cp = fl.cp(nd.t);
                let mdot = net.last_r.get(li.node).copied().unwrap_or(0.0);
                li.mdot = mdot;
                li.q_vol = mdot / rho;
                li.t_flow = nd.t;
                li.rho = rho;
                li.cp = cp;
            }
        }
    }
    for i in 0..net.moc.len() {
        let br = net.branches.iter().find(|b| b.moc == Some(i)).map(|b| (b.q, b.a, b.b));
        if let Some((q, a, b)) = br {
            let (pa, pb) = (net.nodes[a].p, net.nodes[b].p);
            net.moc[i].init_steady(pa, pb, q);
        }
    }
    net.moc_live = !net.moc.is_empty() && transient;
    // Rayleigh–Plesset nuclei at the junctions
    for (ci, r0, n_nuc, sigma) in rp_specs {
        if let K::Junction(n, slot) = &mut comps[ci].kind {
            let nd = &net.nodes[*n];
            let fl = &net.fluids[nd.fluid];
            let bubble =
                Bubble::equilibrium(r0.max(1e-7), nd.p, fl.p_vap(nd.t), sigma, fl.rho(nd.t, nd.p), fl.mu(nd.t), 1.4);
            let count = n_nuc * nd.vol;
            let v_prev = bubble.volume();
            *slot = Some(RpRt { node: *n, bubble, count, v_prev, p_guess: nd.p, last_piston: 0.0, last_cap: 0.0 });
        }
    }
    let pure = project.components.iter().all(|c| {
        super::is_hyd(&c.kind)
            || crate::thermal_net::is_thermal(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::control::is_control(&c.kind)
            || crate::refrig::is_refrig(&c.kind)
    });
    let ncav = net.moc.len();
    let energy_skip_eligible = !has_liquid_inlet
        && exts.is_empty()
        && !net.branches.iter().any(|b| b.hx.is_some())
        && !net.branches.iter().any(|b| matches!(&b.dev, Dev::Valve(v) if v.wax.is_some()));
    let mut node_deg = vec![0usize; net.nodes.len()];
    for b in &net.branches {
        node_deg[b.a] += 1;
        node_deg[b.b] += 1;
    }
    for m in &net.moc {
        node_deg[m.node[0]] += 1;
        node_deg[m.node[1]] += 1;
    }
    let mut sink_only_br = vec![false; net.branches.len()];
    for c in &comps {
        if let K::Injector(inj) = &c.kind {
            let br = &net.branches[inj.br];
            if br.b == inj.back && node_deg[inj.back] == 1 && br.hx.is_none() && matches!(br.law, Law::Turb { .. }) {
                sink_only_br[inj.br] = true;
            }
        }
    }
    let mut rt = HydRt {
        net,
        comps,
        exts,
        setup,
        out: vec![],
        pure,
        h_target: h,
        dt_build: if transient { dt_study } else { 0.0 },
        over: HashMap::new(),
        warnings: vec![],
        n_warn: 0,
        substeps: 0,
        steps: 0,
        max_resid: 0.0,
        cav_peak: vec![0.0; ncav],
        user_errs,
        energy_skip_eligible,
        sink_only_br,
        outputs_dirty: false,
    };
    rt.check_user_code()?;
    let n_cyl = rt.comps.iter().filter(|c| matches!(c.kind, K::Cyl(_))).count();
    rt.net.dissipation();
    rt.outputs();
    let mut labels: Vec<(String, String, String)> = vec![];
    rt.emit(&mut |c, n, u, _| labels.push((c.to_string(), n.to_string(), u.to_string())));
    for (i, (c, n, u)) in labels.into_iter().enumerate() {
        cx.ch(&c, &n, &u, Probe::Hyd(i));
    }
    cx.log.push(format!(
        "liquid network: {} node(s), {} branch(es), {} liquid(s) ({}), {} hydraulic substep(s) of {:.3e} s per study step{}{}",
        rt.net.nodes.len(),
        rt.net.branches.len(),
        rt.net.fluids.len(),
        fluid_names.join(", "),
        n_sub,
        h,
        if n_cyl > 0 { format!(", {n_cyl} cylinder(s)") } else { String::new() },
        if setup.cavitation { ", vapour cavities on" } else { "" }
    ));
    Ok(Some(rt))
}

impl HydRt {
    fn ov(&self, ci: usize, key: &'static str, default: f64) -> f64 {
        self.over.get(&(ci, key)).copied().unwrap_or(default)
    }

    /// Imposes an input of a component (control blocks): the speed [rpm] of a pump ('Speed over time' drive), the
    /// position of a valve, the air mass flow [kg/s] of a heat exchanger, the pressure [bar] or temperature [K] of
    /// an ambient, the spill lift [mm] of a plunger (rack). False when the component or the input does not exist.
    pub fn set_input(&mut self, comp: &str, key: &str, v: f64) -> bool {
        let Some(ci) = self.comps.iter().position(|c| c.name == comp) else { return false };
        let k: &'static str = match (&self.comps[ci].kind, key) {
            (K::Pump(pr), "speed") if matches!(pr.drive, Drive::Speed(_)) => "speed",
            (K::Turbine(_), "gate") => "gate",
            (K::Valve2(_) | K::Valve3(_) | K::Valve4(_), "position") => "position",
            (K::Hx(h), "air_flow") if h.br2.is_none() => "air_flow",
            (K::Ambient(_), "p") => "p",
            (K::Ambient(_), "T") => "T",
            (K::Plunger(_), "h_spill") => "h_spill",
            _ => return false,
        };
        self.over.insert((ci, k), v);
        true
    }

    /// Recomputes hydraulic channel outputs if deferred on non-output steps.
    pub fn flush_outputs(&mut self) {
        if !self.outputs_dirty {
            return;
        }
        self.outputs();
        self.outputs_dirty = false;
    }

    /// Gathers Chrono kinematics and thermal wall temperatures/debt before an off-thread Wave-A solve.
    pub(crate) fn prepare_wave_a(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        if self.dt_build > 0.0 && (dt - self.dt_build).abs() > 1e-6 * self.dt_build && !self.net.moc.is_empty() {
            return Err(format!(
                "the wave pipes were built for the study step {} s: the step must stay constant",
                crate::model::fmt_num(self.dt_build)
            ));
        }
        let t = t0 + dt;
        if let Some(th) = thermal {
            for e in self.exts.iter_mut() {
                let (e_cum, t_cum, dt_last_macro) = th.ext_energy(e.ext);
                let dt_th = t_cum - e.st.th_t_prev;
                if e.st.dt > 0.0 && dt_th > 1e-15 {
                    if (dt_th - e.st.dt).abs() <= 1e-9 * e.st.dt && (dt_th - dt_last_macro).abs() <= 1e-9 * e.st.dt {
                        e.st.debt += (e.st.q - th.ext_heat(e.ext)) * e.st.dt;
                    } else {
                        e.st.debt += e.st.q * e.st.dt - (e_cum - e.st.th_e_prev);
                    }
                    e.st.dt = 0.0;
                    e.st.th_e_prev = e_cum;
                    e.st.th_t_prev = t_cum;
                } else if e.st.dt == 0.0 {
                    e.st.th_e_prev = e_cum;
                    e.st.th_t_prev = t_cum;
                }
            }
        }
        self.inputs(sim, t, false);
        self.walls(thermal);
        Ok(())
    }

    /// Advances the hydraulic substeps, energy equation, and per-step accumulators off-thread
    /// (without touching Chrono or thermal). Formats channel outputs only when `need_outputs` is true.
    pub(crate) fn solve_wave_a(&mut self, t0: f64, dt: f64, need_outputs: bool) -> Result<(), String> {
        self.hydraulics(dt)?;
        self.check_user_code()?;
        self.net.dissipation();
        if !self.can_skip_energy() {
            self.net.advance_energy(Some(dt))?;
        }
        self.net.t = t0 + dt;
        for c in self.comps.iter_mut() {
            match &mut c.kind {
                K::Pump(pr) => {
                    if let Dev::Pump(pd) = &self.net.branches[pr.br].dev {
                        pr.energy += pd.p_shaft / pd.eta_motor.max(1e-3) * dt;
                    }
                }
                K::Turbine(tr) => {
                    if let Dev::Turbine(td) = &self.net.branches[tr.br].dev {
                        tr.energy += td.p_shaft * dt;
                    }
                }
                K::Hx(hx) => {
                    if let Some(HxRole::Primary(x)) = &self.net.branches[hx.br1].hx {
                        hx.energy += x.q * dt;
                    }
                }
                K::Plunger(pl) => {
                    let tq = if pl.t_acc > 0.0 { pl.torque_acc / pl.t_acc } else { 0.0 };
                    pl.last_step_torque = tq;
                    if pl.t_acc > 0.0 {
                        pl.torque = tq;
                    }
                    pl.torque_acc = 0.0;
                    pl.t_acc = 0.0;
                }
                K::Injector(inj) => {
                    inj.mdot = if inj.t_acc > 0.0 { inj.mdot_acc / inj.t_acc } else { 0.0 };
                    inj.mdot_acc = 0.0;
                    inj.t_acc = 0.0;
                    // needle force on the stack for the next step (through the stroke ratio: work balance)
                    inj.force = if matches!(inj.drive, NDrive::Piezo(_)) {
                        let dp = self.net.nodes[self.net.branches[inj.br].a].p - self.net.nodes[inj.back].p;
                        inj.ratio * inj.needle(dp).1
                    } else {
                        0.0
                    };
                }
                K::LiquidInlet(li) => {
                    if li.t_acc > 0.0 {
                        li.mdot = li.mdot_acc / li.t_acc;
                        li.q_vol = li.q_acc / li.t_acc;
                    }
                    li.mdot_acc = 0.0;
                    li.q_acc = 0.0;
                    li.t_acc = 0.0;
                    let nd = &self.net.nodes[li.node];
                    let fl = &self.net.fluids[nd.fluid];
                    li.t_flow = nd.t;
                    li.rho = fl.rho(nd.t, nd.p.max(P_ATM)).max(1.0);
                    li.cp = fl.cp(nd.t);
                }
                _ => {}
            }
        }
        for (i, m) in self.net.moc.iter().enumerate() {
            self.cav_peak[i] = self.cav_peak[i].max(m.cavity_volume());
        }
        self.steps += 1;
        if need_outputs {
            self.outputs();
            self.outputs_dirty = false;
        } else {
            self.outputs_dirty = true;
        }
        Ok(())
    }

    /// Scatters wall heat exchanges to thermal nodes and shaft torques / cylinder forces to Chrono
    /// after [`Self::solve_wave_a`].
    pub(crate) fn scatter_wave_a(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        dt: f64,
        publish: bool,
    ) {
        if let Some(th) = thermal {
            for e in self.exts.iter_mut() {
                let br = &self.net.branches[e.br];
                let (mut g, mut gt, mut q) = (0.0, 0.0, 0.0);
                for &j in &e.cells {
                    let c = &br.cells[j];
                    g += c.g_eff;
                    gt += c.g_eff * c.t_f;
                    q += c.q_wall;
                }
                if publish && e.st.acc_dt == 0.0 {
                    // Single-step fast path (Fixed mode): bit-identical to single-rate settlement.
                    let extra = if dt > 0.0 { e.st.debt / dt } else { 0.0 };
                    if g > 1e-12 {
                        th.ext_set(e.ext, g, gt / g, extra);
                    } else {
                        th.ext_set(e.ext, 0.0, th.ext_temp(e.ext), extra);
                    }
                    e.st.q = q;
                    e.st.dt = dt;
                } else {
                    e.st.acc_e += q * dt;
                    e.st.acc_g += g * dt;
                    e.st.acc_gt += gt * dt;
                    e.st.acc_dt += dt;
                    if publish && e.st.acc_dt > 0.0 {
                        let dt_tot = e.st.acc_dt;
                        let g_bar = e.st.acc_g / dt_tot;
                        let q_bar = e.st.acc_e / dt_tot;
                        let extra = e.st.debt / dt_tot;
                        if g_bar > 1e-12 {
                            th.ext_set(e.ext, g_bar, e.st.acc_gt / e.st.acc_g, extra);
                        } else {
                            th.ext_set(e.ext, 0.0, th.ext_temp(e.ext), extra);
                        }
                        e.st.q = q_bar;
                        e.st.dt = dt_tot;
                        e.st.acc_e = 0.0;
                        e.st.acc_g = 0.0;
                        e.st.acc_gt = 0.0;
                        e.st.acc_dt = 0.0;
                    }
                }
            }
        }
        // shaft torques and body forces
        for c in &self.comps {
            match &c.kind {
                K::Pump(pr) => {
                    if let Drive::Shaft(sid, item) = pr.drive {
                        let torque = if let Dev::Pump(pd) = &self.net.branches[pr.br].dev { pd.torque } else { 0.0 };
                        let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
                        sim.shaft_torque_set(item, -sgn * torque);
                    }
                }
                K::Turbine(tr) => {
                    if let Drive::Shaft(sid, item) = tr.drive {
                        let torque = if let Dev::Turbine(td) = &self.net.branches[tr.br].dev { td.torque } else { 0.0 };
                        let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
                        sim.shaft_torque_set(item, sgn * torque);
                    }
                }
                K::Plunger(pl) => {
                    if let PDrive::Shaft(_, item, _) = pl.drive {
                        sim.shaft_torque_set(item, -pl.last_step_torque);
                    }
                }
                K::Cyl(cy) => {
                    if let Some(b) = &cy.body {
                        sim.function_set_const(b.fp, cy.f_hyd);
                        if b.fb >= 0 {
                            sim.function_set_const(b.fb, cy.f_hyd);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Advances the liquid networks over a study step from `t0` (before the thermal network and Chrono).
    pub fn step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        self.step_publish_ex(sim, thermal, t0, dt, true, true)
    }

    /// Advances the liquid networks over a substep `dt` from `t0`. When `publish` is false (intermediate
    /// multi-rate substep before the thermal network runs), wall heat exchanges are accumulated in time
    /// and published to the thermal network once on the final substep (`publish == true`), with debt
    /// settlement divided by the full macro-step duration rather than `dt`.
    pub fn step_publish(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
        publish: bool,
    ) -> Result<(), String> {
        self.step_publish_ex(sim, thermal, t0, dt, publish, true)
    }

    /// Like [`Self::step_publish`], deferring channel output formatting when `need_outputs == false`.
    pub fn step_publish_ex(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
        publish: bool,
        need_outputs: bool,
    ) -> Result<(), String> {
        self.prepare_wave_a(sim, thermal.as_deref(), t0, dt)?;
        self.solve_wave_a(t0, dt, need_outputs)?;
        self.scatter_wave_a(sim, thermal, dt, publish);
        Ok(())
    }

    /// Static study: the steady hydraulics and temperatures together with the steady state of the thermal network
    /// (fixed-point iteration over the wall temperatures).
    pub fn steady(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
    ) -> Result<(), String> {
        let mut last: Vec<f64> = vec![];
        let (mut converged, mut dev) = (true, 0.0);
        for _ in 0..200 {
            self.advance(sim, thermal.as_deref_mut(), 0.0, None, true)?;
            let Some(th) = thermal.as_deref_mut() else { break };
            if self.exts.is_empty() {
                break;
            }
            th.steady()?;
            let now: Vec<f64> = self.exts.iter().map(|e| th.ext_temp(e.ext)).collect();
            dev = now
                .iter()
                .zip(&last)
                .map(|(a, b)| (a - b).abs())
                .fold(if last.is_empty() { f64::INFINITY } else { 0.0 }, f64::max);
            last = now;
            converged = dev < 1e-5;
            if converged {
                break;
            }
        }
        if !converged {
            self.n_warn += 1;
            self.warnings.push(format!("the liquid lines and the thermal network did not reach a steady state within 200 iterations (largest change of a wall temperature {dev:.2e} K); the Static result is not converged"));
        }
        self.advance(sim, thermal, 0.0, None, true)?;
        self.outputs();
        self.outputs_dirty = false;
        Ok(())
    }

    /// Stops the run with the error of a user-code correlation (friction factor, film coefficient) that failed since
    /// the last check. The solver kept the built-in value for the failed call, so the state stays finite until here.
    fn check_user_code(&self) -> Result<(), String> {
        for (name, slot) in &self.user_errs {
            if let Some(m) = friction::take_error(slot) {
                return Err(format!("{name}: {m}"));
            }
        }
        Ok(())
    }

    /// Inputs at time `t`, hydraulic substeps and energy step over `dt` (None: steady state), coupling to the thermal
    /// network, the shafts and the bodies.
    fn advance(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t: f64,
        dt: Option<f64>,
        publish: bool,
    ) -> Result<(), String> {
        // What the thermal network took from each node since the last settlement, against what the liquid received.
        // Guarded on `dt_th > 0` so intermediate hydraulic substeps before thermal runs never re-settle against stale heat.
        if let (Some(th), Some(_)) = (thermal.as_deref(), dt) {
            for e in self.exts.iter_mut() {
                let (e_cum, t_cum, dt_last_macro) = th.ext_energy(e.ext);
                let dt_th = t_cum - e.st.th_t_prev;
                if e.st.dt > 0.0 && dt_th > 1e-15 {
                    if (dt_th - e.st.dt).abs() <= 1e-9 * e.st.dt && (dt_th - dt_last_macro).abs() <= 1e-9 * e.st.dt {
                        e.st.debt += (e.st.q - th.ext_heat(e.ext)) * e.st.dt;
                    } else {
                        e.st.debt += e.st.q * e.st.dt - (e_cum - e.st.th_e_prev);
                    }
                    e.st.dt = 0.0;
                    e.st.th_e_prev = e_cum;
                    e.st.th_t_prev = t_cum;
                } else if e.st.dt == 0.0 {
                    e.st.th_e_prev = e_cum;
                    e.st.th_t_prev = t_cum;
                }
            }
        }
        self.inputs(sim, t, dt.is_none());
        self.walls(thermal.as_deref());
        match dt {
            Some(dt) => self.hydraulics(dt)?,
            None => self.hydraulics_steady(),
        }
        self.check_user_code()?;
        self.net.dissipation();
        if !self.can_skip_energy() {
            self.net.advance_energy(dt)?;
        }
        self.net.t = t;
        // heat to the thermal nodes: heat leaving a node = G·(T_w − T_f) + settlement of the debt
        if let Some(th) = thermal.as_deref_mut() {
            for e in self.exts.iter_mut() {
                let br = &self.net.branches[e.br];
                let (mut g, mut gt, mut q) = (0.0, 0.0, 0.0);
                for &j in &e.cells {
                    let c = &br.cells[j];
                    g += c.g_eff;
                    gt += c.g_eff * c.t_f;
                    q += c.q_wall;
                }
                if let Some(h) = dt {
                    if publish && e.st.acc_dt == 0.0 {
                        // Single-step fast path (Fixed mode): bit-identical to single-rate settlement.
                        let extra = if h > 0.0 { e.st.debt / h } else { 0.0 };
                        if g > 1e-12 {
                            th.ext_set(e.ext, g, gt / g, extra);
                        } else {
                            th.ext_set(e.ext, 0.0, th.ext_temp(e.ext), extra);
                        }
                        e.st.q = q;
                        e.st.dt = h;
                    } else {
                        e.st.acc_e += q * h;
                        e.st.acc_g += g * h;
                        e.st.acc_gt += gt * h;
                        e.st.acc_dt += h;
                        if publish && e.st.acc_dt > 0.0 {
                            let dt_tot = e.st.acc_dt;
                            let g_bar = e.st.acc_g / dt_tot;
                            let q_bar = e.st.acc_e / dt_tot;
                            let extra = e.st.debt / dt_tot;
                            if g_bar > 1e-12 {
                                th.ext_set(e.ext, g_bar, e.st.acc_gt / e.st.acc_g, extra);
                            } else {
                                th.ext_set(e.ext, 0.0, th.ext_temp(e.ext), extra);
                            }
                            e.st.q = q_bar;
                            e.st.dt = dt_tot;
                            e.st.acc_e = 0.0;
                            e.st.acc_g = 0.0;
                            e.st.acc_gt = 0.0;
                            e.st.acc_dt = 0.0;
                        }
                    }
                } else {
                    if g > 1e-12 {
                        th.ext_set(e.ext, g, gt / g, 0.0);
                    } else {
                        th.ext_set(e.ext, 0.0, th.ext_temp(e.ext), 0.0);
                    }
                    e.st.q = q;
                    e.st.dt = 0.0;
                }
            }
        }
        // shaft torques and body forces
        for c in &self.comps {
            match &c.kind {
                K::Pump(pr) => {
                    if let Drive::Shaft(sid, item) = pr.drive {
                        let torque = if let Dev::Pump(pd) = &self.net.branches[pr.br].dev { pd.torque } else { 0.0 };
                        let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
                        sim.shaft_torque_set(item, if dt.is_some() { -sgn * torque } else { 0.0 });
                    }
                }
                K::Turbine(tr) => {
                    if let Drive::Shaft(sid, item) = tr.drive {
                        let torque = if let Dev::Turbine(td) = &self.net.branches[tr.br].dev { td.torque } else { 0.0 };
                        let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
                        sim.shaft_torque_set(item, if dt.is_some() { sgn * torque } else { 0.0 });
                    }
                }
                K::Plunger(pl) => {
                    if let PDrive::Shaft(_, item, _) = pl.drive {
                        // the mean cam torque of the step loads the shaft
                        let tq = if pl.t_acc > 0.0 { pl.torque_acc / pl.t_acc } else { 0.0 };
                        sim.shaft_torque_set(item, if dt.is_some() { -tq } else { 0.0 });
                    }
                }
                K::Cyl(cy) => {
                    if let Some(b) = &cy.body {
                        sim.function_set_const(b.fp, cy.f_hyd);
                        if b.fb >= 0 {
                            sim.function_set_const(b.fb, cy.f_hyd);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(h) = dt {
            for c in self.comps.iter_mut() {
                match &mut c.kind {
                    K::Pump(pr) => {
                        if let Dev::Pump(pd) = &self.net.branches[pr.br].dev {
                            pr.energy += pd.p_shaft / pd.eta_motor.max(1e-3) * h;
                        }
                    }
                    K::Turbine(tr) => {
                        if let Dev::Turbine(td) = &self.net.branches[tr.br].dev {
                            tr.energy += td.p_shaft * h;
                        }
                    }
                    K::Hx(hx) => {
                        if let Some(HxRole::Primary(x)) = &self.net.branches[hx.br1].hx {
                            hx.energy += x.q * h;
                        }
                    }
                    K::Plunger(pl) => {
                        if pl.t_acc > 0.0 {
                            pl.torque = pl.torque_acc / pl.t_acc;
                        }
                        pl.torque_acc = 0.0;
                        pl.t_acc = 0.0;
                    }
                    K::Injector(inj) => {
                        inj.mdot = if inj.t_acc > 0.0 { inj.mdot_acc / inj.t_acc } else { 0.0 };
                        inj.mdot_acc = 0.0;
                        inj.t_acc = 0.0;
                        // needle force on the stack for the next step (through the stroke ratio: work balance)
                        inj.force = if matches!(inj.drive, NDrive::Piezo(_)) {
                            let dp = self.net.nodes[self.net.branches[inj.br].a].p - self.net.nodes[inj.back].p;
                            inj.ratio * inj.needle(dp).1
                        } else {
                            0.0
                        };
                    }
                    K::LiquidInlet(li) => {
                        if li.t_acc > 0.0 {
                            li.mdot = li.mdot_acc / li.t_acc;
                            li.q_vol = li.q_acc / li.t_acc;
                        }
                        li.mdot_acc = 0.0;
                        li.q_acc = 0.0;
                        li.t_acc = 0.0;
                        let nd = &self.net.nodes[li.node];
                        let fl = &self.net.fluids[nd.fluid];
                        li.t_flow = nd.t;
                        li.rho = fl.rho(nd.t, nd.p.max(P_ATM)).max(1.0);
                        li.cp = fl.cp(nd.t);
                    }
                    _ => {}
                }
            }
            for (i, m) in self.net.moc.iter().enumerate() {
                self.cav_peak[i] = self.cav_peak[i].max(m.cavity_volume());
            }
            self.steps += 1;
        }
        Ok(())
    }

    /// Boundary values, pump speeds, valve commands and air streams at time `t`; piston states from Chrono.
    fn inputs(&mut self, sim: &mut Sim, t: f64, steady: bool) {
        for ci in 0..self.comps.len() {
            match &self.comps[ci].kind {
                K::Ambient(a) => {
                    let (node, flow, pe, te, qe) = (a.node, a.flow, a.p.eval(t), a.t.eval(t), a.q.eval(t) / LPM);
                    let pr = self.ov(ci, "p", pe);
                    let tt = self.ov(ci, "T", te);
                    let nd = &mut self.net.nodes[node];
                    nd.t_fix = Some(tt);
                    if flow {
                        let rho = self.net.fluids[nd.fluid].rho(tt, nd.p.max(P_ATM));
                        nd.src = rho * qe;
                    } else {
                        nd.fixed = Some(pr * 1e5);
                    }
                }
                K::Pump(pr) => {
                    let br = pr.br;
                    let n = match &pr.drive {
                        Drive::Speed(f) => {
                            let v = f.eval(t);
                            self.ov(ci, "speed", v)
                        }
                        Drive::Shaft(sid, _) => {
                            if steady {
                                if let Dev::Pump(pd) = &self.net.branches[br].dev { pd.n_rated } else { 0.0 }
                            } else {
                                sim.shaft_get(*sid)[1].abs() * 30.0 / PI
                            }
                        }
                    };
                    if let Dev::Pump(pd) = &mut self.net.branches[br].dev {
                        pd.n = n.max(0.0);
                    }
                }
                K::Turbine(tr) => {
                    let br = tr.br;
                    let n = match &tr.drive {
                        Drive::Speed(f) => f.eval(t),
                        Drive::Shaft(sid, _) => {
                            if steady {
                                if let Dev::Turbine(td) = &self.net.branches[br].dev { td.n_rated } else { 0.0 }
                            } else {
                                sim.shaft_get(*sid)[1].abs() * 30.0 / PI
                            }
                        }
                    };
                    let cmd = self.ov(ci, "gate", tr.gate.eval(t));
                    if let Dev::Turbine(td) = &mut self.net.branches[br].dev {
                        td.n = n.max(0.0);
                        td.cmd = cmd.clamp(0.0, 1.0);
                        if steady {
                            td.y = td.cmd;
                        }
                    }
                }
                K::Valve2(v) | K::Valve3(v) | K::Valve4(v) => {
                    let br0 = v.brs[0];
                    let cmd = self.ov(ci, "position", v.pos.eval(t));
                    if let Dev::Valve(vv) = &mut self.net.branches[br0].dev {
                        vv.cmd = cmd.clamp(vv.lo, vv.hi);
                        if steady {
                            vv.pos = vv.cmd;
                        }
                    }
                }
                K::Hx(hx) => {
                    let (br1, cp) = (hx.br1, hx.cp_air);
                    let (ta, af) = (hx.t_air.eval(t), hx.air_flow.eval(t));
                    let af = self.ov(ci, "air_flow", af);
                    if let Some(HxRole::Primary(x)) = &mut self.net.branches[br1].hx
                        && x.partner.is_none()
                    {
                        x.air = Some(Air { t_in: ta, mdot: af.max(0.0), cp });
                    }
                }
                _ => {}
            }
        }
        // plungers: spill lift (rack) and the cam angle and speed of a driving shaft at the start of the step
        for ci in 0..self.comps.len() {
            let hs = match &self.comps[ci].kind {
                K::Plunger(pl) => pl.h_spill_fn.eval(t),
                _ => continue,
            };
            let hs = self.ov(ci, "h_spill", hs) * 1e-3;
            if let K::Plunger(pl) = &mut self.comps[ci].kind {
                pl.h_spill = hs;
                if let PDrive::Shaft(sid, _, a0) = pl.drive
                    && !steady
                {
                    let s = sim.shaft_get(sid);
                    pl.theta = pl.phase + (s[0] - a0);
                    pl.omega = s[1];
                }
            }
        }
        // pistons attached to Chrono bodies
        for c in self.comps.iter_mut() {
            if let K::Cyl(cy) = &mut c.kind
                && let Some(b) = &cy.body
            {
                let rb = sim.body_get(b.rod);
                let (mut pos, mut vel) = ([rb[0], rb[1], rb[2]], [rb[7], rb[8], rb[9]]);
                let mut ax = b.axis;
                if let Some(bk) = b.block {
                    let g = sim.body_get(bk);
                    ax = qrot([g[3], g[4], g[5], g[6]], b.axis);
                    let w = [g[10], g[11], g[12]];
                    for k in 0..3 {
                        pos[k] -= g[k];
                        vel[k] -= g[7 + k];
                    }
                    let wxr =
                        [w[1] * pos[2] - w[2] * pos[1], w[2] * pos[0] - w[0] * pos[2], w[0] * pos[1] - w[1] * pos[0]];
                    for k in 0..3 {
                        vel[k] -= wxr[k];
                    }
                }
                cy.x = (cy.x_init + dot(pos, ax) - b.s_ref).clamp(-0.5 * cy.stroke, 1.5 * cy.stroke);
                cy.v = dot(vel, ax);
            }
        }
    }

    /// True when the energy solve is an exact no-op (no thermal network, heat exchangers, or wax
    /// thermostats; uniform isothermal state; no observable dissipation).
    fn can_skip_energy(&self) -> bool {
        if !self.energy_skip_eligible || self.net.nodes.is_empty() {
            return false;
        }
        let t_ref = self.net.nodes[0].t;
        for nd in &self.net.nodes {
            if (nd.t - t_ref).abs() > 1e-12 {
                return false;
            }
            if let Some(tf) = nd.t_fix
                && (tf - t_ref).abs() > 1e-12
            {
                return false;
            }
        }
        let live_moc = self.net.moc_live;
        for (bi, br) in self.net.branches.iter().enumerate() {
            if (live_moc && br.moc.is_some()) || br.cells.is_empty() {
                continue;
            }
            if self.sink_only_br[bi] && br.mdot >= 0.0 {
                continue;
            }
            if br.p_diss > 0.0 {
                return false;
            }
            for c in &br.cells {
                if c.g != 0.0 || (c.t - t_ref).abs() > 1e-12 {
                    return false;
                }
            }
        }
        true
    }

    /// Wall temperatures of the cells from the thermal nodes, and the wall conductances of pipes and cold plates from the flow.
    fn walls(&mut self, thermal: Option<&crate::thermal_net::Runtime>) {
        if self.exts.is_empty() {
            return;
        }
        for e in &self.exts {
            let tw = thermal.map(|t| t.ext_temp(e.ext)).unwrap_or(293.15);
            for &j in &e.cells {
                self.net.branches[e.br].cells[j].tw = tw;
            }
        }
        enum W {
            Pipe { br: usize, d: f64, len: f64, hm: f64, bc: friction::WallBc, entry: bool, htc: Option<UserHtc> },
            Cold { br: usize, dh: f64, area: f64, n_ch: f64, ua: f64, expn: f64, m_rated: f64, geometry: bool },
        }
        let mut walls: Vec<W> = vec![];
        for c in &self.comps {
            match &c.kind {
                K::Pipe(pr) if pr.wall => walls.push(W::Pipe {
                    br: pr.br,
                    d: pr.d,
                    len: pr.len,
                    hm: pr.h_mult,
                    bc: pr.wall_bc,
                    entry: pr.entry_length,
                    htc: pr.htc.clone(),
                }),
                K::Cold(cr) if cr.wall => walls.push(W::Cold {
                    br: cr.br,
                    dh: cr.dh,
                    area: cr.area,
                    n_ch: cr.n_ch,
                    ua: cr.ua,
                    expn: cr.expn,
                    m_rated: cr.m_rated,
                    geometry: cr.geometry,
                }),
                _ => {}
            }
        }
        for w in walls {
            let br = match w {
                W::Pipe { br, .. } | W::Cold { br, .. } => br,
            };
            let f = self.net.fluids[self.net.branches[br].fluid].clone();
            let mdot = self.net.branches[br].mdot.abs();
            let nc = self.net.branches[br].cells.len().max(1) as f64;
            for cell in self.net.branches[br].cells.iter_mut() {
                if cell.ext.is_none() {
                    cell.g = 0.0;
                    continue;
                }
                let pr = f.props(cell.t, P_ATM);
                let g = match &w {
                    // film coefficient h = Nu·k/D (or the user-code correlation) over the wall area π·D·L
                    W::Pipe { d, len, hm, bc, entry, htc, .. } => {
                        let re = 4.0 * mdot / (PI * d * pr.mu);
                        let h = match htc {
                            Some(u) => u.h(re, pr.pr, pr.k, *d, len / d, pr.mu / f.mu(cell.tw).max(1e-12)),
                            None => friction::nusselt_pipe(re, pr.pr, *bc, entry.then_some(len / d)) * pr.k / d,
                        };
                        hm * h * PI * d * len
                    }
                    W::Cold { dh, area, n_ch, ua, expn, m_rated, geometry, .. } => {
                        if *geometry {
                            friction::nusselt(4.0 * mdot / n_ch / (PI * dh * pr.mu), pr.pr) * pr.k / dh * area
                        } else {
                            ua * (mdot / m_rated).max(0.02).powf(*expn)
                        }
                    }
                };
                cell.g = g / nc;
            }
        }
    }

    /// Steady hydraulics: poppets at their equilibrium lift (fixed point).
    fn hydraulics_steady(&mut self) {
        let has_poppet = self.net.branches.iter().any(|b| matches!(b.dev, Dev::Poppet(_)));
        let t_now = self.net.t;
        for _ in 0..if has_poppet { 60 } else { 1 } {
            self.net.apply_devices();
            device_laws(&mut self.net, &mut self.comps, t_now, 0.0, 1.0);
            self.net.solve_hydraulics(None);
            if !has_poppet {
                break;
            }
            let mut change: f64 = 0.0;
            for bi in 0..self.net.branches.len() {
                let (a, b) = (self.net.branches[bi].a, self.net.branches[bi].b);
                let dp = self.net.nodes[a].p - self.net.nodes[b].p;
                if let Dev::Poppet(pp) = &mut self.net.branches[bi].dev {
                    let target = ((pp.a_p * dp - pp.k * pp.x_pre) / pp.k).clamp(0.0, pp.x_max);
                    let new = 0.5 * (pp.x + target);
                    change = change.max((new - pp.x).abs() / pp.x_max);
                    pp.x = new;
                }
            }
            if change < 1e-6 {
                self.net.apply_devices();
                device_laws(&mut self.net, &mut self.comps, t_now, 0.0, 1.0);
                self.net.solve_hydraulics(None);
                break;
            }
        }
        self.max_resid = self.max_resid.max(self.net.resid);
        // the pistons stand still: the hydraulic force of the chambers
        self.cylinder_forces();
    }

    fn cylinder_forces(&mut self) {
        for c in self.comps.iter_mut() {
            if let K::Cyl(cy) = &mut c.kind {
                let (pa, pb) = (self.net.nodes[cy.na].p, self.net.nodes[cy.nb].p);
                cy.f_hyd = (pa - P_ATM) * cy.area_a - (pb - P_ATM) * cy.area_b;
                cy.power = cy.f_hyd * cy.v;
            }
        }
    }

    /// The substeps of a study step.
    fn hydraulics(&mut self, dt: f64) -> Result<(), String> {
        let n_sub = ((dt / self.h_target) * (1.0 - 1e-9)).ceil().max(1.0) as usize;
        let h = dt / n_sub as f64;
        if let Some(m) = self.net.moc.first()
            && (m.dt - h).abs() > 1e-9 * m.dt
        {
            return Err(format!(
                "the wave pipes were built for the substep {:.6e} s, this step needs {:.6e} s: keep the study step constant",
                m.dt, h
            ));
        }
        let t_start = self.net.t;
        for k in 0..n_sub {
            self.net.apply_devices();
            device_laws(&mut self.net, &mut self.comps, t_start + (k + 1) as f64 * h, h, (k + 1) as f64 / n_sub as f64);
            self.pre_solve(h);
            let has_rp = self.comps.iter().any(|c| matches!(c.kind, K::Junction(_, Some(_))));
            if has_rp {
                self.rp_sources(h, false);
            }
            let nc = self.net.nonconv;
            self.net.solve_hydraulics(Some(h));
            if has_rp {
                // coupling iteration of the bubble clouds: volume sources linearized at the last pressure
                let mut converged = false;
                for _ in 0..40 {
                    if self.rp_sources(h, true) < 1e-6 {
                        converged = true;
                        break;
                    }
                    self.net.resolve_hydraulics();
                }
                if !converged {
                    self.n_warn += 1;
                    if self.warnings.len() < 5 {
                        self.warnings.push(format!(
                            "the bubble clouds did not converge with the node pressures at t = {:.6} s",
                            self.net.t
                        ));
                    }
                }
                self.rp_commit(h);
            }
            if self.net.moc_live {
                self.net.finish_moc();
            }
            if self.net.nonconv > nc {
                self.n_warn += 1;
                if self.warnings.len() < 5 {
                    self.warnings.push(format!(
                        "the network solver did not converge at t = {:.6} s (residual {:.2e} kg/s)",
                        self.net.t, self.net.resid
                    ));
                }
            }
            self.max_resid = self.max_resid.max(self.net.resid);
            self.post_solve(h);
            self.substeps += 1;
        }
        Ok(())
    }

    /// Volume sources of cylinder chambers and bubble clouds, and the compliance of the chambers, for the substep `h`.
    fn pre_solve(&mut self, h: f64) {
        for n in self.net.nodes.iter_mut() {
            n.piston = 0.0;
            n.cap = 0.0;
        }
        let air = self.setup;
        for c in self.comps.iter_mut() {
            match &mut c.kind {
                K::Cyl(cy) => {
                    let (va, vb) =
                        (cy.v_dead + cy.area_a * cy.x.max(0.0), cy.v_dead + cy.area_b * (cy.stroke - cy.x).max(0.0));
                    for (n, vol, rate) in [(cy.na, va, cy.area_a * cy.v), (cy.nb, vb, -cy.area_b * cy.v)] {
                        let nd = &self.net.nodes[n];
                        let fl = &self.net.fluids[nd.fluid];
                        let pp = nd.p.max(P_ATM);
                        let b = air.bulk(fl.bulk(nd.t, pp), pp);
                        let nd = &mut self.net.nodes[n];
                        nd.cap += vol / b;
                        nd.piston += rate;
                    }
                }
                K::Tank(n, a) if *a > 0.0 => {
                    // open surge shaft: dV/dp = A/(ρ·g)
                    let nd = &mut self.net.nodes[*n];
                    nd.cap += *a / (nd.rho.max(1.0) * G);
                }
                K::Plunger(pl) => {
                    // chamber V(θ) over the substep: growth rate (V₁ − V₀)/h and compliance V₁/B_eff
                    let (v0, v1) = (pl.volume(pl.theta), pl.volume(pl.theta + pl.omega * h));
                    let nd = &self.net.nodes[pl.ch];
                    let fl = &self.net.fluids[nd.fluid];
                    let pp = nd.p.max(P_ATM);
                    let b = air.bulk(fl.bulk(nd.t, pp), pp);
                    let nd = &mut self.net.nodes[pl.ch];
                    nd.cap += v1 / b;
                    nd.piston += (v1 - v0) / h;
                }
                _ => {}
            }
        }
    }

    /// Volume sources and compliance of the Rayleigh–Plesset clouds for the substep `h`, linearized at the current node
    /// pressure: V(p) ≈ V(p_g) + V'(p_g)·(p − p_g), written about the pressure of the start of the step, p₀: a volume source
    /// −[V(p_g) + V'·(p₀ − p_g) − V_start]/h and a compliance −V' (≥ 0). With `again`, the node compliance and source of
    /// the last call are replaced. Returns the largest relative change of the pressure the bubbles were evaluated at.
    fn rp_sources(&mut self, h: f64, again: bool) -> f64 {
        let mut change: f64 = 0.0;
        for c in self.comps.iter_mut() {
            let K::Junction(_, Some(rp)) = &mut c.kind else { continue };
            let nd = &self.net.nodes[rp.node];
            // the first call comes before the solve, which sets p_old to the pressure of the start of the step
            let p0 = if again { nd.p_old } else { nd.p };
            let p_g = nd.p;
            change = change.max((p_g - rp.p_guess).abs() / p_g.abs().max(1e4));
            rp.p_guess = p_g;
            let cap_vol = 0.5 * nd.vol.max(V_MIN) / rp.count.max(1.0);
            let eval = |b: &Bubble, p: f64| -> f64 {
                let mut x = b.clone();
                x.advance(p.max(1.0), h);
                // the nuclei cannot take up more than half of the node volume
                if x.volume() > cap_vol {
                    x.r = (cap_vol * 3.0 / (4.0 * PI)).cbrt();
                }
                x.volume()
            };
            let dpp = 1e-3 * p_g.abs() + 100.0;
            let v0 = eval(&rp.bubble, p_g);
            let slope = (eval(&rp.bubble, p_g + dpp) - v0) / dpp;
            let nd = &mut self.net.nodes[rp.node];
            // undo the sources of the previous iterate (none at the first call of a substep)
            if !again {
                rp.last_piston = 0.0;
                rp.last_cap = 0.0;
            }
            nd.piston -= rp.last_piston;
            nd.cap -= rp.last_cap;
            let piston = -rp.count * (v0 + slope * (p0 - p_g) - rp.v_prev) / h;
            let cap = (-rp.count * slope).max(0.0);
            nd.piston += piston;
            nd.cap += cap;
            rp.last_piston = piston;
            rp.last_cap = cap;
        }
        change
    }

    /// Advances the bubbles over the substep with the pressure the coupling converged to.
    fn rp_commit(&mut self, h: f64) {
        for c in self.comps.iter_mut() {
            let K::Junction(_, Some(rp)) = &mut c.kind else { continue };
            let nd = &self.net.nodes[rp.node];
            let cap_vol = 0.5 * nd.vol.max(V_MIN) / rp.count.max(1.0);
            rp.bubble.advance(nd.p.max(1.0), h);
            if rp.bubble.volume() > cap_vol {
                rp.bubble.r = (cap_vol * 3.0 / (4.0 * PI)).cbrt();
                rp.bubble.rd = rp.bubble.rd.min(0.0);
            }
            rp.v_prev = rp.bubble.volume();
            rp.p_guess = nd.p;
        }
    }

    /// Piston dynamics, poppets and valve stems over the substep `h` with the pressures just solved.
    fn post_solve(&mut self, h: f64) {
        self.cylinder_forces();
        for c in self.comps.iter_mut() {
            if let K::Cyl(cy) = &mut c.kind {
                if cy.body.is_some() {
                    continue;
                }
                let f = cy.f_hyd - cy.f_ext - cy.k_load * (cy.x - cy.x_init);
                let mut v = cy.v + h * f / cy.m;
                // Coulomb friction: sticks while the net force stays below it
                let df = h * cy.f_coul / cy.m;
                v = if v.abs() <= df { 0.0 } else { v - df * v.signum() };
                v /= 1.0 + h * cy.c / cy.m;
                let mut x = cy.x + h * v;
                if x <= 0.0 {
                    x = 0.0;
                    v = v.max(0.0);
                } else if x >= cy.stroke {
                    x = cy.stroke;
                    v = v.min(0.0);
                }
                cy.x = x;
                cy.v = v;
                cy.power = cy.f_hyd * v;
            }
        }
        for c in self.comps.iter_mut() {
            match &mut c.kind {
                K::Plunger(pl) => {
                    pl.theta += pl.omega * h;
                    pl.delivered += self.net.branches[pl.br_out].q * h;
                    let s = pl.stroke_index(pl.theta);
                    if s != pl.stroke {
                        pl.last_stroke = pl.delivered;
                        pl.delivered = 0.0;
                        pl.stroke = s;
                    }
                    // the cam carries the plunger force F = (p − p_atm)·A_p: torque F·dh/dθ
                    let f = (self.net.nodes[pl.ch].p - P_ATM) * pl.area;
                    pl.torque_acc += f * pl.cam.slope(pl.theta) * h;
                    pl.t_acc += h;
                }
                K::Injector(inj) => {
                    let mdot = self.net.branches[inj.br].mdot;
                    inj.mass += mdot * h;
                    inj.mdot_acc += mdot * h;
                    inj.t_acc += h;
                }
                K::LiquidInlet(li) => {
                    let nd = &self.net.nodes[li.node];
                    let rho = nd.rho.max(1.0);
                    let mdot = self.net.last_r.get(li.node).copied().unwrap_or(0.0);
                    li.mass += mdot * h;
                    li.mdot_acc += mdot * h;
                    li.q_acc += (mdot / rho) * h;
                    li.t_acc += h;
                }
                _ => {}
            }
        }
        self.net.update_poppets(h);
        self.net.update_valves(h);
        self.net.update_turbines(h);
    }

    // ------------------------------------------------------------------------------------------ results

    /// Calls `f(component, channel, unit, value)` for every result channel in a fixed order.
    fn emit(&self, f: &mut dyn FnMut(&str, &str, &str, f64)) {
        let net = &self.net;
        let node_p = |n: usize| net.nodes[n].p;
        // Temperature of the liquid exiting a branch at its downstream port: the last thermal cell in
        // the flow direction, so components wired directly to a fixed-temperature reservoir (or a
        // mixing junction) still report their own exiting fluid temperature in both Static and
        // Transient studies. Live wave/MOC pipes do not advect cells and fall back to the end node.
        let branch_outlet_t = |br: &Branch| -> f64 {
            if !(net.moc_live && br.moc.is_some()) && !br.cells.is_empty() {
                let cell = if br.mdot >= 0.0 { br.cells.last() } else { br.cells.first() };
                if let Some(c) = cell {
                    return c.t;
                }
            }
            net.nodes[if br.mdot >= 0.0 { br.b } else { br.a }].t
        };
        for c in &self.comps {
            let nm = c.name.as_str();
            match &c.kind {
                K::Setup => {}
                K::Pipe(pr) => {
                    let br = &net.branches[pr.br];
                    let (pa, pb) = (node_p(br.a), node_p(br.b));
                    let area = PI * pr.d * pr.d / 4.0;
                    let (qin, qout, pmin, pmax) = match pr.moc.filter(|_| net.moc_live) {
                        Some(mi) => {
                            let m = &net.moc[mi];
                            let (qi, qo) = m.end_flows();
                            let (lo, hi) = m.pressure_range();
                            (qi, qo, lo, hi)
                        }
                        None => (br.q, br.q, pa.min(pb), pa.max(pb)),
                    };
                    let q = 0.5 * (qin + qout);
                    f(nm, "flow", "L/min", q * LPM);
                    f(nm, "pressure drop", "Pa", pa - pb);
                    f(nm, "inlet pressure", "Pa", pa);
                    f(nm, "outlet pressure", "Pa", pb);
                    f(nm, "inlet temperature", "K", net.nodes[br.a].t);
                    f(nm, "outlet temperature", "K", branch_outlet_t(br));
                    f(nm, "temperature", "K", br.cells.iter().map(|x| x.t).sum::<f64>() / br.cells.len().max(1) as f64);
                    f(nm, "velocity", "m/s", q / area);
                    let mu = net.fluids[br.fluid].mu(br.cells.first().map(|x| x.t).unwrap_or(293.15));
                    f(nm, "Reynolds number", "-", 4.0 * br.fs.rho * q.abs() / (PI * pr.d * mu));
                    f(nm, "heat from wall", "W", br.cells.iter().map(|x| x.q_wall).sum());
                    f(nm, "dissipation", "W", br.p_diss);
                    if let Some(mi) = pr.moc {
                        let m = &net.moc[mi];
                        f(nm, "flow at inlet", "L/min", qin * LPM);
                        f(nm, "flow at outlet", "L/min", qout * LPM);
                        f(nm, "minimum pressure", "Pa", pmin);
                        f(nm, "maximum pressure", "Pa", pmax);
                        f(nm, "cavity volume", "mm³", m.cavity_volume() * 1e9);
                        f(nm, "wave speed", "m/s", m.a);
                        if m.bubbly.is_some() {
                            f(nm, "gas volume", "mm³", m.gas_volume() * 1e9);
                            f(nm, "largest void fraction", "-", m.max_void());
                            f(nm, "free gas content", "-", m.free_gas());
                        }
                        if m.has_viscoelastic() {
                            f(nm, "creep volume", "mm³", m.creep_volume() * 1e9);
                        }
                    }
                }
                K::Junction(n, rp) => {
                    f(nm, "pressure", "Pa", node_p(*n));
                    f(nm, "temperature", "K", net.nodes[*n].t);
                    if let Some(r) = rp {
                        f(nm, "bubble radius", "µm", r.bubble.r * 1e6);
                        f(
                            nm,
                            "bubble volume fraction",
                            "-",
                            r.count * r.bubble.volume() / net.nodes[*n].vol.max(V_MIN),
                        );
                    }
                    if let Some(cv) = &net.nodes[*n].cav {
                        f(nm, "vapour volume", "mm³", cv.vol * 1e9);
                    }
                }
                K::Tank(n, surge) => {
                    let nd = &net.nodes[*n];
                    f(nm, "pressure", "Pa", nd.p);
                    if *surge > 0.0 {
                        f(nm, "level", "m", (nd.p - P_ATM) / (nd.rho.max(1.0) * G));
                    }
                    f(nm, "temperature", "K", nd.t);
                    if nd.fixed.is_some() {
                        f(
                            nm,
                            "net inflow",
                            "L/min",
                            net.last_r.get(*n).copied().unwrap_or(0.0) / nd.rho.max(1.0) * LPM,
                        );
                    }
                    if let Some(g) = &nd.gas {
                        f(nm, "gas volume", "L", g.volume(nd.p) * 1e3);
                    }
                }
                K::Ambient(a) => {
                    let nd = &net.nodes[a.node];
                    f(nm, "pressure", "Pa", nd.p);
                    f(nm, "temperature", "K", nd.t);
                    // Liquid leaving the boundary into the network:
                    // - Flow source (a.flow == true): node is free and the boundary imposes mass source
                    //   nd.src [kg/s] directly; any nonzero net.last_r[a.node] belongs to a vapour cavity
                    //   or vapour-pressure floor clamp rather than the source itself.
                    // - Pressure reservoir (a.flow == false): node pressure is fixed and the reservoir
                    //   supplies the reaction mass flow -net.last_r[a.node].
                    let q_in = if a.flow {
                        nd.src / nd.rho.max(1.0) * LPM
                    } else {
                        -net.last_r.get(a.node).copied().unwrap_or(0.0) / nd.rho.max(1.0) * LPM
                    };
                    f(nm, "flow into the network", "L/min", q_in);
                }
                K::Pump(pr) => {
                    let br = &net.branches[pr.br];
                    if let Dev::Pump(pd) = &br.dev {
                        f(nm, "flow", "L/min", br.q * LPM);
                        f(nm, "head", "m", pd.head);
                        f(nm, "pressure rise", "Pa", pd.head * br.fs.rho * G);
                        f(nm, "speed", "rpm", pd.n);
                        f(nm, "hydraulic power", "W", pd.p_hyd);
                        f(nm, "shaft power", "W", pd.p_shaft);
                        f(nm, "electrical power", "W", pd.p_shaft / pd.eta_motor.max(1e-3));
                        f(nm, "efficiency", "-", if pd.p_hyd > 0.0 { pd.eta } else { 0.0 });
                        f(nm, "torque", "N·m", pd.torque);
                        f(nm, "outlet temperature", "K", branch_outlet_t(br));
                        f(nm, "electrical energy", "J", pr.energy);
                    }
                }
                K::Turbine(tr) => {
                    let br = &net.branches[tr.br];
                    if let Dev::Turbine(td) = &br.dev {
                        let pelton = td.kind == TurbineKind::Pelton;
                        f(nm, "flow", "L/min", br.q * LPM);
                        f(nm, "flow (m³/s)", "m³/s", br.q);
                        f(nm, "head", "m", td.head);
                        f(nm, "pressure drop", "Pa", td.head * br.fs.rho * G);
                        f(nm, "inlet pressure", "Pa", node_p(br.a));
                        f(nm, "outlet pressure", "Pa", node_p(br.b));
                        f(nm, "gate opening", "-", td.y);
                        f(nm, "gate command", "-", td.cmd);
                        f(nm, "speed", "rpm", td.n);
                        f(nm, "speed (per unit)", "-", td.n / td.n_rated.max(1e-9));
                        f(nm, "hydraulic power", "W", td.p_hyd);
                        f(nm, "mechanical power", "W", td.p_shaft);
                        f(nm, "efficiency", "-", td.eta);
                        f(nm, "torque", "N·m", td.torque);
                        f(nm, "unit speed ratio", "-", td.nu);
                        if pelton {
                            f(nm, "bucket-speed ratio u/c1", "-", td.unit_speed());
                        } else {
                            f(nm, "unit speed n11", "rpm·m/√m", td.unit_speed());
                        }
                        f(nm, "outlet temperature", "K", branch_outlet_t(br));
                        f(nm, "mechanical energy", "J", tr.energy);
                    }
                }
                K::Valve2(v) => {
                    let br = &net.branches[v.brs[0]];
                    if let Dev::Valve(vv) = &br.dev {
                        f(nm, "opening", "-", vv.pos);
                        f(nm, "flow", "L/min", br.q * LPM);
                        f(nm, "pressure drop", "Pa", node_p(br.a) - node_p(br.b));
                        f(nm, "Kv", "m³/h", vv.kv);
                    }
                }
                K::Valve3(v) | K::Thermostat(v) => {
                    let (b0, b1) = (&net.branches[v.brs[0]], &net.branches[v.brs[1]]);
                    if let Dev::Valve(vv) = &b0.dev {
                        let (n0, n1) = if v.wax {
                            ("flow to radiator", "flow bypass")
                        } else {
                            ("flow common-a", "flow common-b")
                        };
                        f(nm, if v.wax { "opening" } else { "stem position" }, "-", vv.pos);
                        f(nm, n0, "L/min", b0.q * LPM);
                        f(nm, n1, "L/min", b1.q * LPM);
                        f(nm, "common temperature", "K", net.nodes[b0.a].t);
                        if let Some(w) = &vv.wax {
                            f(nm, "sensed temperature", "K", w.ts);
                        }
                    }
                }
                K::Valve4(v) => {
                    let (b0, b1, b2, b3) = (
                        &net.branches[v.brs[0]],
                        &net.branches[v.brs[1]],
                        &net.branches[v.brs[2]],
                        &net.branches[v.brs[3]],
                    );
                    if let Dev::Valve(vv) = &b0.dev {
                        f(nm, "spool position", "-", vv.pos);
                        f(nm, "flow to port A", "L/min", (b0.q - b3.q) * LPM);
                        f(nm, "flow to port B", "L/min", (b2.q - b1.q) * LPM);
                        f(nm, "flow from P", "L/min", (b0.q + b2.q) * LPM);
                        f(nm, "pressure P", "Pa", node_p(b0.a));
                        f(nm, "pressure A", "Pa", node_p(b0.b));
                        f(nm, "pressure B", "Pa", node_p(b2.b));
                    }
                }
                K::Cold(cr) => {
                    let br = &net.branches[cr.br];
                    f(nm, "flow", "L/min", br.q * LPM);
                    f(nm, "pressure drop", "Pa", node_p(br.a) - node_p(br.b));
                    f(nm, "inlet temperature", "K", net.nodes[br.a].t);
                    f(nm, "outlet temperature", "K", branch_outlet_t(br));
                    f(nm, "heat to the liquid", "W", br.cells.iter().map(|x| x.q_wall).sum());
                    f(nm, "wall conductance", "W/K", br.cells.iter().map(|x| x.g).sum());
                    f(nm, "wall temperature", "K", br.cells.first().map(|x| x.tw).unwrap_or(0.0));
                }
                K::Hx(hx) => {
                    let b1 = &net.branches[hx.br1];
                    if let Some(HxRole::Primary(x)) = &b1.hx {
                        f(nm, "heat from side 1 to side 2", "W", x.q);
                        f(nm, "effectiveness", "-", x.eff);
                        f(nm, "NTU", "-", x.ntu);
                        f(nm, "UA", "W/K", x.ua);
                        f(nm, "flow side 1", "L/min", b1.q * LPM);
                        f(nm, "pressure drop side 1", "Pa", node_p(b1.a) - node_p(b1.b));
                        f(nm, "inlet temperature side 1", "K", net.nodes[b1.a].t);
                        f(nm, "outlet temperature side 1", "K", branch_outlet_t(b1));
                        match (hx.br2, &x.air) {
                            (Some(b2i), _) => {
                                let b2 = &net.branches[b2i];
                                f(nm, "flow side 2", "L/min", b2.q * LPM);
                                f(nm, "pressure drop side 2", "Pa", node_p(b2.a) - node_p(b2.b));
                                f(nm, "inlet temperature side 2", "K", net.nodes[b2.a].t);
                                f(nm, "outlet temperature side 2", "K", branch_outlet_t(b2));
                            }
                            (None, Some(a)) => {
                                f(nm, "air flow", "kg/s", a.mdot);
                                f(nm, "air inlet temperature", "K", a.t_in);
                                f(
                                    nm,
                                    "air outlet temperature",
                                    "K",
                                    if a.mdot * a.cp > 1e-12 { a.t_in + x.q / (a.mdot * a.cp) } else { a.t_in },
                                );
                            }
                            _ => {}
                        }
                        f(nm, "heat transferred", "J", hx.energy);
                    }
                }
                K::Orifice(bi) => {
                    let br = &net.branches[*bi];
                    f(nm, "flow", "L/min", br.q * LPM);
                    f(nm, "pressure drop", "Pa", node_p(br.a) - node_p(br.b));
                }
                K::Poppet(bi) => {
                    let br = &net.branches[*bi];
                    if let Dev::Poppet(pp) = &br.dev {
                        f(nm, "lift", "mm", pp.x * 1e3);
                        f(nm, "flow", "L/min", br.q * LPM);
                        f(nm, "pressure drop", "Pa", node_p(br.a) - node_p(br.b));
                        f(nm, "open", "-", f64::from(pp.x > 1e-6));
                    }
                }
                K::Plunger(pl) => {
                    let pc = node_p(pl.ch);
                    let speed = pl.cam.slope(pl.theta) * pl.omega;
                    f(nm, "cam angle", "deg", pl.theta.to_degrees().rem_euclid(360.0));
                    f(nm, "lift", "mm", pl.cam.lift(pl.theta) * 1e3);
                    f(nm, "plunger speed", "m/s", speed);
                    f(nm, "chamber pressure", "Pa", pc);
                    f(nm, "chamber volume", "mm³", pl.volume(pl.theta) * 1e9);
                    f(nm, "port area", "mm²", pl.port_area * 1e6);
                    f(nm, "port flow", "L/min", net.branches[pl.br_port].q * LPM);
                    f(nm, "delivery flow", "L/min", net.branches[pl.br_out].q * LPM);
                    f(nm, "leakage", "L/min", net.branches[pl.br_leak].q * LPM);
                    f(nm, "delivery per stroke", "mm³", pl.last_stroke * 1e9);
                    f(nm, "torque", "N·m", pl.torque);
                    f(nm, "hydraulic power", "W", (pc - P_ATM) * pl.area * speed);
                }
                K::Injector(inj) => {
                    let br = &net.branches[inj.br];
                    f(nm, "needle lift", "µm", inj.x * 1e6);
                    f(nm, "injection rate", "mg/ms", br.mdot * 1e3);
                    f(nm, "injected mass", "mg", inj.mass * 1e6);
                    f(nm, "inlet pressure", "Pa", node_p(br.a));
                    f(nm, "back pressure", "Pa", inj.p_back);
                    f(nm, "effective flow area", "mm²", inj.cda() * 1e6);
                    f(nm, "stack stroke", "µm", inj.x_stack * 1e6);
                    f(nm, "needle force on the stack", "N", inj.force);
                }
                K::Cyl(cy) => {
                    f(nm, "position", "mm", cy.x * 1e3);
                    f(nm, "speed", "m/s", cy.v);
                    f(nm, "pressure A", "Pa", node_p(cy.na));
                    f(nm, "pressure B", "Pa", node_p(cy.nb));
                    f(nm, "hydraulic force", "N", cy.f_hyd);
                    f(nm, "hydraulic power", "W", cy.power);
                }
                K::LiquidInlet(li) => {
                    let nd = &net.nodes[li.node];
                    f(nm, "hydraulic back-pressure", "Pa", li.p_back);
                    f(nm, "hydraulic inlet temperature", "K", nd.t);
                    f(nm, "hydraulic volumetric flow", "L/min", li.q_vol * LPM);
                    f(nm, "hydraulic mass flow", "kg/s", li.mdot);
                    f(nm, "hydraulic delivered mass", "kg", li.mass);
                }
            }
        }
    }

    fn outputs(&mut self) {
        let mut o = std::mem::take(&mut self.out);
        o.clear();
        self.emit(&mut |_, _, _, v| o.push(v));
        self.out = o;
    }

    /// Run metrics: pump energy, heat exchanger duty, pressure extremes of wave pipes.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        for c in &self.comps {
            let mut m = |n: &str, v: f64, u: &str| out.push((c.name.clone(), n.to_string(), v, u.to_string()));
            match &c.kind {
                K::Pump(pr) => m("electrical energy", pr.energy / 3.6e6, "kWh"),
                K::Turbine(tr) => m("mechanical energy", tr.energy / 3.6e6, "kWh"),
                K::Hx(hx) => m("heat transferred", hx.energy / 3.6e6, "kWh"),
                K::Pipe(pr) => {
                    if let Some(mi) = pr.moc {
                        let mc = &self.net.moc[mi];
                        m("peak pressure", mc.p_max / 1e5, "bar");
                        m("lowest pressure", mc.p_min / 1e5, "bar");
                        m("largest cavity volume", self.cav_peak[mi] * 1e9, "mm³");
                    }
                }
                K::Plunger(pl) => m("delivery per stroke", pl.last_stroke * 1e9, "mm³"),
                K::Injector(inj) => m("injected mass", inj.mass * 1e6, "mg"),
                _ => {}
            }
        }
        out.push(("liquid network".into(), "largest mass residual".into(), self.max_resid, "kg/s".into()));
    }

    pub fn summary(&self) -> String {
        let mut s = format!(
            "liquid network: {} node(s), {} branch(es), {} step(s), {} hydraulic substep(s), largest mass residual {:.2e} kg/s",
            self.net.nodes.len(),
            self.net.branches.len(),
            self.steps,
            self.substeps,
            self.max_resid
        );
        for c in &self.comps {
            match &c.kind {
                K::Pipe(pr) => {
                    if let Some(mi) = pr.moc {
                        let m = &self.net.moc[mi];
                        s += &format!(
                            "\n  {}: wave pipe, pressure from {:.3} to {:.3} bar, wave speed {:.0} m/s",
                            c.name,
                            m.p_min / 1e5,
                            m.p_max / 1e5,
                            m.a
                        );
                    }
                }
                K::Pump(pr) => {
                    if let Dev::Pump(pd) = &self.net.branches[pr.br].dev {
                        s += &format!(
                            "\n  {}: {:.0} rpm, {:.2} m head, {:.1} W hydraulic, {:.1} W shaft",
                            c.name, pd.n, pd.head, pd.p_hyd, pd.p_shaft
                        );
                    }
                }
                K::Turbine(tr) => {
                    if let Dev::Turbine(td) = &self.net.branches[tr.br].dev {
                        s += &format!(
                            "\n  {}: {:.0} rpm, gate {:.3}, {:.2} m head, {:.1} kW shaft, efficiency {:.3}",
                            c.name,
                            td.n,
                            td.y,
                            td.head,
                            td.p_shaft / 1e3,
                            td.eta
                        );
                    }
                }
                _ => {}
            }
        }
        for w in &self.warnings {
            s += &format!("\n  warning: {w}");
        }
        if self.n_warn > self.warnings.len() {
            s += &format!("\n  … {} unconverged network solves in total", self.n_warn);
        }
        s
    }
}

impl HydRt {
    /// Piezo-driven injectors: the stack strokes at the end of the circuit step (the circuit steps first).
    /// Whether any hydraulic injector is coupled to a circuit piezo stack.
    pub(crate) fn has_circuit_coupling(&self) -> bool {
        self.comps.iter().any(|c| matches!(&c.kind, K::Injector(inj) if matches!(inj.drive, NDrive::Piezo(_))))
    }

    /// Whether any hydraulic injector sprays into a gas cylinder.
    pub(crate) fn has_gas_coupling(&self) -> bool {
        self.comps.iter().any(|c| matches!(&c.kind, K::Injector(inj) if inj.gas.is_some()))
    }

    /// Whether any CFD or SPH fluid-domain inlet is coupled to the liquid network.
    pub(crate) fn has_fluid_domain_coupling(&self) -> bool {
        self.comps.iter().any(|c| matches!(c.kind, K::LiquidInlet(_)))
    }

    /// Latest `(mdot [kg/s], q_vol [m³/s], T_flow [K], rho [kg/m³], cp [J/(kg·K)])` delivered into
    /// fluid-domain inlet component `comp_id`.
    pub(crate) fn liquid_inlet_flow(&self, comp_id: u32) -> Option<(f64, f64, f64, f64, f64)> {
        self.comps.iter().find_map(|c| match &c.kind {
            K::LiquidInlet(li) if li.comp_id == comp_id => Some((li.mdot, li.q_vol, li.t_flow, li.rho, li.cp)),
            _ => None,
        })
    }

    /// Updates the domain-side back pressure [Pa abs] applied at the hydraulic boundary node of `comp_id`.
    pub(crate) fn set_liquid_inlet_back_pressure(&mut self, comp_id: u32, p_abs: f64) {
        let p_clamped = if p_abs.is_finite() { p_abs.max(1.0) } else { P_ATM };
        for c in self.comps.iter_mut() {
            if let K::LiquidInlet(li) = &mut c.kind
                && li.comp_id == comp_id
            {
                li.p_back0 = if li.synced { li.p_back } else { p_clamped };
                li.synced = true;
                li.p_back = p_clamped;
                self.net.nodes[li.node].fixed = Some(p_clamped);
                self.net.nodes[li.node].p = p_clamped;
            }
        }
    }

    fn take_strokes(&mut self, elems: &[crate::circuit::engine::Elem]) {
        for c in self.comps.iter_mut() {
            if let K::Injector(inj) = &mut c.kind
                && let NDrive::Piezo(stack) = &inj.drive
                && let Some((x, _)) = crate::circuit::piezo::stroke(elems, stack)
            {
                // the substeps interpolate between the stroke of the last step and this one
                inj.x_stack0 = inj.x_stack1;
                inj.x_stack1 = x;
            }
        }
    }

    /// Piezo-driven injectors: the needle force on the stack for the next circuit step.
    fn put_loads(&self, elems: &mut [crate::circuit::engine::Elem]) {
        for c in &self.comps {
            if let K::Injector(inj) = &c.kind
                && let NDrive::Piezo(stack) = &inj.drive
            {
                crate::circuit::piezo::set_load(elems, stack, inj.force);
            }
        }
    }

    /// Injectors spraying into a gas cylinder: the back pressure is the cylinder pressure at the end of the gas step
    /// (the gas networks step first).
    fn take_back_pressures(&mut self, gas: &crate::gas::net::Runtime) {
        for c in self.comps.iter_mut() {
            if let K::Injector(inj) = &mut c.kind
                && let Some(cyl) = &inj.gas
                && let Some(cy) = gas.cyls.iter().find(|x| x.comp == *cyl)
            {
                let p = gas.vols[cy.vol].p;
                // the substeps interpolate between the cylinder pressure at the start of the gas step (the end of
                // the last one) and at its end
                inj.p_back0 = if inj.synced { inj.p_back } else { p };
                inj.synced = true;
                inj.p_back = p;
                self.net.nodes[inj.back].fixed = Some(p);
                self.net.nodes[inj.back].p = p;
            }
        }
    }

    /// Injectors spraying into a gas cylinder: the mean injected mass flow of the step enters the cylinder in the
    /// next gas step (the injector's fuel flow of the gas network, which this sets).
    fn put_sprays(&self, gas: &mut crate::gas::net::Runtime) {
        for c in &self.comps {
            let K::Injector(inj) = &c.kind else { continue };
            if inj.gas.is_none() {
                continue;
            }
            for fl in gas.flows.iter_mut().filter(|f| f.comp == c.name) {
                if let crate::gas::net::FlowKind::FuelInj(gi) = &mut fl.kind {
                    gi.ext = Some(inj.mdot.max(0.0));
                }
            }
        }
    }
}

impl crate::assemble::Built {
    /// Advances the liquid networks over a study step (after the circuit, the gas networks and the refrigerant loops,
    /// before the thermal network and Chrono), with the exchanges of piezo-driven injectors (stack stroke in, needle
    /// force out) and of injectors spraying into gas cylinders (cylinder pressure in, injected mass flow out).
    /// Defers hydraulic channel output formatting when `need_outputs == false`.
    pub(crate) fn hyd_step_publish_ex(
        &mut self,
        t0: f64,
        dt: f64,
        publish: bool,
        need_outputs: bool,
    ) -> Result<(), String> {
        let Some(mut h) = self.domains.take_typed::<HydRt>() else { return Ok(()) };
        let res = (|| -> Result<(), String> {
            if let Some(cr) = self.domains.get_typed::<crate::circuit::link::Runtime>() {
                h.take_strokes(&cr.circuit.elems);
            }
            if let Some(g) = self.domains.get_typed::<crate::gas::link::GasRt>() {
                h.take_back_pressures(&g.net);
            }
            h.step_publish_ex(
                &mut self.sim,
                self.domains.get_mut_typed::<crate::thermal_net::Runtime>(),
                t0,
                dt,
                publish,
                need_outputs,
            )?;
            if let Some(cr) = self.domains.get_mut_typed::<crate::circuit::link::Runtime>() {
                h.put_loads(&mut cr.circuit.elems);
            }
            if let Some(g) = self.domains.get_mut_typed::<crate::gas::link::GasRt>() {
                h.put_sprays(&mut g.net);
            }
            Ok(())
        })();
        self.domains.put_typed(h);
        res
    }
}

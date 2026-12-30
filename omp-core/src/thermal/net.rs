//! Lumped heat transfer network (`th_*` components) and its coupling to circuits and thermal FE parts.
//!
//! * Heat interfaces wired together form a thermal node. Thermal Masses give a node its heat capacity,
//!   a Fixed Temperature holds it, Heat Flow Sources feed it; Conduction, Convection and Radiation
//!   carry heat between two nodes (or to a fluid / environment temperature when their second interface
//!   is left open); a Coolant Flow carries the enthalpy of a moving fluid from its `in` node to its
//!   `out` node (upwind, one-way, with optional pump losses). Nodes without heat capacity are
//!   algebraic (steady heat balance).
//! * Circuit components with a heat interface (resistors, inductors, power semiconductors, motors) put
//!   their losses into the node they are wired to and take its temperature (the case temperature
//!   of a power device); with the self-heating model on, their heat capacity is added to the node.
//! * A heat interface may also be wired to a painted surface (connection area) of a multiphysics thermal
//!   or thermo-elastic FE part. That surface is then a node whose temperature is the area-weighted
//!   mean of the FE surface: conduction / convection / radiation to it become Chrono face loads
//!   (ChLoaderHeatConvection with h = G/A, ChLoaderHeatRadiation) whose fluid / environment
//!   temperature is the other end, heat sources and circuit losses become a heat flux P/A
//!   (ChLoaderHeatFlux), and a Fixed Temperature fixes the surface nodes.
//! * Time stepping (staggered co-simulation, one exchange per Run Setup step): the FE face loads take the
//!   network temperatures at the start of the step as the fluid / environment temperature of their
//!   Robin conditions (integrated implicitly by Chrono), Chrono advances the FE parts, then the network is
//!   advanced with backward Euler over the step using the new FE surface temperatures and the circuit
//!   losses of the step (radiation, reactions and the heat pipe limit by damped Newton iteration), and the
//!   circuit components get their new temperatures. The energy the FE surface gained beyond what the network
//!   gave up in a step is settled by the node in the next step (energy debt), so the exchange conserves energy.
//!   Static study: steady state of the network (without FE coupling).
//! * Phase-change material: a PCM Mass (`th_pcm`) is a node with latent heat storage by the enthalpy method (see
//!   [`crate::pcm`]), a PCM Slab (`th_pcm_slab`) a one-dimensional row of such cells with conduction between them
//!   (k blended with the liquid fraction). Their stored energy m·(h(T, φ) − h(T_old, φ_old)) enters the heat balance
//!   of the step with its tangent (apparent heat capacity) in the Newton iteration, so the plateau of the melting range
//!   and the latent heat are resolved for any step length (energy conserving). A Moist-Air Coil (`th_moist_coil`) sits
//!   on the node of a refrigerant evaporator and adds the air-side humidity, condensation, frost growth and defrost to
//!   it (handled by [`crate::refrig::frost`]).
//!
//! Temperatures of the network are in kelvin (like the FE parts); circuit components keep °C.

use super::params::{
    ThConductionParams, ThConvectionParams, ThFlowParams, ThHeatPipeParams, ThHeatSourceParams, ThMassParams,
    ThMoistCoilParams, ThPcmParams, ThPcmSlabParams, ThPumpParams, ThRadiationParams, ThReactionParams,
    ThTemperatureParams,
};
use crate::assemble::{Ctx, NodeSet, Probe, Target};
use crate::circuit::engine::{self as eng, Circuit};
use crate::circuit::linalg::CircuitMatrix;
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, interface};
use crate::issue::Issue;
use crate::model::{FnSpec, Project, StudyKind, Value};
use crate::nets::{Edge, NetSpec, Nets};
use crate::params::P;
use std::collections::HashMap;
use std::sync::Arc;

/// Stefan–Boltzmann constant [W/(m²·K⁴)].
pub const SIGMA: f64 = 5.670_374_419e-8;
/// 0 °C in kelvin.
pub const K0: f64 = 273.15;
/// Heat capacity given to every node [J/K]: keeps nodes without a thermal mass solvable.
const C_MIN: f64 = 1e-9;
/// Iteration limit of the Newton iteration of a step, and the range [K] the iterates must stay in.
const NEWTON_MAX: usize = 50;
const T_FLOOR: f64 = 1.0;
const T_CEIL: f64 = 1.0e5;
/// Node count at or above which the thermal network switches from dense O(N³) LU to sparse `faer` CSC LU.
const THERMAL_SPARSE_THRESHOLD: usize = 32;

/// 2-norm of the residual A·t − rhs of an assembled step using a reusable scratch buffer `ax`.
fn residual_with_buf(a: &CircuitMatrix, rhs: &[f64], t: &[f64], ax: &mut [f64]) -> f64 {
    a.mul_vec_into(t, ax);
    ax.iter()
        .zip(rhs)
        .map(|(&y, &b)| {
            let d = y - b;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Reusable linear-algebra and Newton/Armijo scratch buffers persisted on [`Runtime`] to avoid
/// per-step / per-iteration heap allocations.
#[derive(Clone, Default)]
struct SolveScratch {
    /// Override for sparse threshold (0 uses [`THERMAL_SPARSE_THRESHOLD`]; tests may set `usize::MAX`).
    sparse_threshold: usize,
    a_cur: Option<CircuitMatrix>,
    a_trial: Option<CircuitMatrix>,
    a_best: Option<CircuitMatrix>,
    rhs_cur: Vec<f64>,
    rhs_trial: Vec<f64>,
    rhs_best: Vec<f64>,
    q_in: Vec<f64>,
    k0: Vec<f64>,
    old: Vec<f64>,
    tt: Vec<f64>,
    trial: Vec<f64>,
    best_trial: Vec<f64>,
    ax: Vec<f64>,
    neg_f: Vec<f64>,
    x: Vec<f64>,
    delta: Vec<f64>,
    off_sums: Vec<f64>,
    diag_saved: Vec<f64>,
    ext_out: Vec<f64>,
    flows: Vec<f64>,
}

impl SolveScratch {
    fn ensure_size(&mut self, n: usize, n_sources: usize, n_ext: usize, n_links: usize) {
        let thresh = if self.sparse_threshold == 0 { THERMAL_SPARSE_THRESHOLD } else { self.sparse_threshold };
        let need_new = self.a_cur.as_ref().is_none_or(|m| m.dim() != n || m.sparse_threshold() != thresh);
        if need_new {
            self.a_cur = Some(CircuitMatrix::with_threshold(n, thresh));
            self.a_trial = Some(CircuitMatrix::with_threshold(n, thresh));
            self.a_best = Some(CircuitMatrix::with_threshold(n, thresh));
        }
        self.rhs_cur.resize(n, 0.0);
        self.rhs_trial.resize(n, 0.0);
        self.rhs_best.resize(n, 0.0);
        self.q_in.resize(n, 0.0);
        self.k0.resize(n_sources, 0.0);
        self.old.resize(n, 0.0);
        self.tt.resize(n, 0.0);
        self.trial.resize(n, 0.0);
        self.best_trial.resize(n, 0.0);
        self.ax.resize(n, 0.0);
        self.neg_f.resize(n, 0.0);
        self.x.resize(n, 0.0);
        self.delta.resize(n, 0.0);
        self.off_sums.resize(n, 0.0);
        self.diag_saved.resize(n, 0.0);
        self.ext_out.resize(n_ext, 0.0);
        self.flows.resize(n_links, 0.0);
    }
}

/// Data of one network step shared by the assemblies of its Newton iteration.
struct Step<'a> {
    t1: f64,
    /// step length (None: steady state)
    dt: Option<f64>,
    /// node temperatures at the start of the step
    old: &'a [f64],
    /// heat input per node that does not depend on the temperatures of the step [W]
    q_in: &'a [f64],
    /// rate constants of the reactions at the start of the step (per source)
    k0: &'a [f64],
}

pub const COND_MODES: &[&str] = &["Thermal resistance", "Geometry (k·A / L)", "Thermal conductance"];
pub const MASS_MODES: &[&str] = &["Heat capacity", "Mass × specific heat"];
/// Defrost strategies of a moist-air coil.
pub const DEFROST: &[&str] = &["Off", "Timed (interval)", "On air flow loss"];

/// Whether `kind` is a lumped heat transfer component.
pub fn is_thermal(kind: &str) -> bool {
    kind.starts_with("th_") && kind != "th_point_kinetics"
}

fn hp(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Heat, false, side)
}

/// Primary object of the built-in lumped thermal network that computes the component.
fn network_object(kind: &str) -> &'static str {
    match kind {
        "th_mass" => "Thermal network: thermal node with lumped heat capacity (C·dT/dt = ΣQ)",
        "th_temperature" => "Thermal network: fixed-temperature node (Dirichlet boundary of the network)",
        "th_heat_source" => "Thermal network: heat flow source (nodal heat input)",
        "th_reaction" => {
            "Thermal network: exothermic reaction (Arrhenius kinetics of the node temperature, heat release Q·dX/dt)"
        }
        "th_conduction" => "Thermal network: conductance between two nodes (Q = G·ΔT)",
        "th_convection" => "Thermal network: convective conductance h·A between a surface and a fluid node",
        "th_radiation" => {
            "Thermal network: radiative conductance ε·F·σ·A·(T⁴ − T_env⁴) between a surface and its environment"
        }
        "th_flow" => "Thermal network: advective coolant-flow link (ṁ·c_p, upwind between two nodes)",
        "th_pump" => {
            "Thermal network: shaft-driven pump or fan (affinity laws, advective coolant link, load torque on the Chrono shaft)"
        }
        "th_heat_pipe" => {
            "Thermal network: heat pipe (high conductance in its operating range, capillary heat flow limit)"
        }
        "th_delphi" => "Thermal network: JEDEC 2-Resistor / 7-port DELPHI compact thermal model",
        "th_s2s_enclosure" => {
            "Thermal network: gray-diffuse surface-to-surface radiosity enclosure (exchange-area radiation links)"
        }
        "th_pcm" => {
            "Thermal network: phase-change mass (enthalpy method with melting range, latent heat and supercooling)"
        }
        "th_pcm_slab" => {
            "Thermal network: one-dimensional phase-change slab (enthalpy method cells with conduction between them)"
        }
        "th_moist_coil" => {
            "Thermal network: moist-air side of an evaporator coil (humidity, condensation, frost growth and defrost)"
        }
        _ => "Thermal network: node or conductance of the lumped thermal network",
    }
}

fn ct(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    description: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D0,
        cat: Cat::Thermal,
        also: &[Dim::D3],
        icon,
        chrono: network_object(kind),
        description,
        interfaces,
        params,
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![
        ct(
            "th_mass",
            "Thermal Mass",
            "▣",
            "Heat capacity of a lumped body (heat sink, housing, coolant volume, …): C·dT/dt equals the net heat flow into its node. Wire its interface to the other heat interfaces of the node.",
            vec![hp("node", Side::Top)],
            ThMassParams::param_defs(),
        ),
        ct(
            "th_temperature",
            "Fixed Temperature",
            "T",
            "Holds its node at a temperature T(t) (ambient air, cold plate, coolant supply); on a painted FE surface it fixes the surface nodes. Channel 'heat flow out' is the heat it absorbs from the network.",
            vec![hp("node", Side::Top)],
            ThTemperatureParams::param_defs(),
        ),
        ct(
            "th_heat_source",
            "Heat Flow Source",
            "Q",
            "Heat flow P(t) into its node (a dissipating component without a circuit model); on a painted FE surface it becomes a uniform heat flux P/A.",
            vec![hp("node", Side::Top)],
            ThHeatSourceParams::param_defs(),
        ),
        ct(
            "th_reaction",
            "Exothermic Reaction",
            "ΔH",
            "Heat released by a chemical reaction at the temperature of its node: conversion X from 0 to 1 at the rate dX/dt = A·exp(−E_a/(R·T))·(1 − X)ⁿ, heat flow Q_total·dX/dt into the node (a catalyst pellet, a reactive particle, the decomposition reactions of a battery cell, curing resin). Wired to a Thermal Mass that is cooled (convection, a CFD body), it shows ignition and extinction: thermal runaway when the heat release grows faster with temperature than the cooling (Semenov). Wire the optional 'gas' interface to a Gas Volume with 'vent_gas_yield' > 0 to vent decomposition gas (ṁ_vent = Y_vent·dX/dt at node temperature) into an enclosure.",
            vec![hp("node", Side::Top), interface("gas", Domain::Gas, false, Side::Right)],
            ThReactionParams::param_defs(),
        ),
        ct(
            "th_conduction",
            "Conduction",
            "▭",
            "Conductive heat path between a and b: Q = (T_a − T_b)/R, with R given directly, from the geometry R = L/(k·A) (bar, pad, wall) or as a conductance G = 1/R (thermal interface material, contact). Either end may be a lumped node or a painted surface of a thermal FE part.",
            vec![hp("a", Side::Left), hp("b", Side::Right)],
            ThConductionParams::param_defs(),
        ),
        ct(
            "th_convection",
            "Convection (heat network)",
            "≋",
            "Convective heat transfer from a surface to a fluid: Q = h·A·(T_surface − T_fluid). The fluid is the node wired to 'fluid', or, with 'fluid' open, a fluid temperature T_f(t). On a painted FE surface it acts as a convective heat load on those faces.",
            vec![hp("surface", Side::Left), hp("fluid", Side::Right)],
            ThConvectionParams::param_defs(),
        ),
        ct(
            "th_radiation",
            "Radiation (heat network)",
            "☀",
            "Thermal radiation from a surface to its surroundings: Q = ε·F·σ·A·(T_surface⁴ − T_env⁴). The environment is the node wired to 'env', or, with 'env' open, a temperature T_env(t). On a painted FE surface it acts as a radiative heat load on those faces.",
            vec![hp("surface", Side::Left), hp("env", Side::Right)],
            ThRadiationParams::param_defs(),
        ),
        CompDef {
            kind: "th_pump",
            name: "Coolant Pump / Fan (shaft)",
            dim: Dim::D0,
            cat: Cat::Thermal,
            also: &[Dim::D3],
            icon: "⊛",
            chrono: network_object("th_pump"),
            description: "Shaft-driven pump (or fan) of a coolant stream between 'in' and 'out', following the affinity laws: the signed flow rate is proportional to the shaft speed, Q = Q_rated·n/n_rated (reversing when the shaft turns backwards, moving fluid from 'out' to 'in'), the shaft power to |n/n_rated|³, P = P_rated·|n/n_rated|³, and the pump loads its shaft with the torque −sign(ω)·P/|ω| against the rotation (an electric motor, an engine belt or a turbine drives it through a Shaft). Like a Coolant Flow it carries the enthalpy ṁ·c_p·T of the upstream node downstream; a fraction of the shaft power ends up as heat in the fluid leaving the stream. Coolant Flows of the same loop follow its signed flow with 'Same flow as' = this pump. Channels: enthalpy flow, temperatures, flow rate, speed, shaft power, load torque.",
            interfaces: vec![
                hp("in", Side::Left),
                hp("out", Side::Right),
                interface("shaft", Domain::Shaft, false, Side::Bottom),
            ],
            params: ThPumpParams::param_defs(),
        },
        ct(
            "th_heat_pipe",
            "Heat Pipe / Vapor Chamber",
            "═",
            "Heat pipe (or vapor chamber, thermosyphon) carrying heat from its evaporator end to its condenser end by evaporation and condensation of a working fluid: Q = G·(T_evap − T_cond) with a high effective conductance G while the mean temperature is inside the operating range of the fluid (frozen or dried-out outside: only the wall conductance G_off), limited to the capillary (wick) limit Q_max: when G·ΔT would exceed it the pipe carries Q_max and the evaporator end heats up. Typical 6 mm copper–water pipe, 150 mm: G ≈ 2–10 W/K, Q_max ≈ 20–40 W (lower against gravity); operating range ≈ 278–523 K for water. The state follows the end temperatures of the start of each step. Channels: heat flow, end temperatures, heat transferred.",
            vec![hp("evap", Side::Left), hp("cond", Side::Right)],
            ThHeatPipeParams::param_defs(),
        ),
        ct(
            "th_pcm",
            "PCM Mass (latent heat storage)",
            "❄",
            "Lumped phase-change material (paraffin, salt hydrate, ice) on a node, solved by the enthalpy method: it stores sensible heat with c_s / c_l and the latent heat L while it melts over the range T_m ± ΔT/2 (smooth liquid fraction φ, the apparent heat capacity peaks at L·π/(2·ΔT)), so the node temperature rests on a plateau near T_m while it charges or discharges and the energy stored over the plateau is m·L. Optional supercooling: freezing begins ΔT_sc below the melting range, with scanning curves for partial cycles. Give the properties directly or name a phase-change Material of the project or the built-in library (e.g. paraffin_rt42). Wire the interface to the node the PCM exchanges heat with (a Conduction / Convection to a heat-transfer fluid). Channels: temperature, liquid fraction, stored energy (sensible and latent, relative to the start) and latent energy stored.",
            vec![hp("node", Side::Top)],
            ThPcmParams::param_defs(),
        ),
        ct(
            "th_pcm_slab",
            "PCM Slab (1D latent heat storage)",
            "▤",
            "Plate of phase-change material between the faces a and b (a storage plate, a wall layer, a melting / freezing front): n cells of the enthalpy method in a row, conduction between the cells with the conductivity blended by the liquid fraction, k = (1 − φ)·k_s + φ·k_l. A Stefan problem (the melting front of a slab heated on one face, Neumann solution) is resolved by the cells; energy is conserved exactly. Wire a and b to heat nodes (a Convection / Conduction to the heat-transfer fluid, a Fixed Temperature, a room); an open face is adiabatic. Channels: temperatures of the cells next to each face and the mean, heat flows into the slab through each face, mean liquid fraction (the molten thickness is φ·thickness), stored and latent energy.",
            vec![hp("a", Side::Left), hp("b", Side::Right)],
            ThPcmSlabParams::param_defs(),
        ),
        ct(
            "th_moist_coil",
            "Moist-Air Coil (condensation, frost, defrost)",
            "❅",
            "Air side of a refrigerant evaporator with the humidity of the air: wire 'air' to the heat node of the evaporator (the node whose temperature is the dry-bulb temperature of the air entering the coil, the same node as the evaporator's 'heat' interface). The coil then removes sensible and latent heat. The refrigerant sees the total, the node only the sensible part (the latent part comes with the moisture of the incoming air, at its humidity ratio from the relative humidity set here). Wet-coil model (Lewis number 1, enthalpy potential): per segment Q = k·[(T_air − T_ref) + (h_lat/c_p)·(W_in − W_s(T_surface))⁺], the surface temperature T_surface follows from the heat flux through the refrigerant-side resistance and the frost layer. Moisture condenses above 0 °C and deposits as frost below it (water drains off). Frost: the mass grows with the latent heat, its density follows the surface temperature (Hayashi), the thickness is mass/density, its conductivity (Lee) adds a conductive resistance to the coil (UA falls) and the thickness blocks the fin gap (the air flow falls along the fan curve). Defrost (electric heater, compressor and fan off) starts on a timer or when the air flow has fallen to a set fraction and ends when the frost has melted. Channels: frost mass and thickness, air flow and UA ratios, latent / sensible heat, humidity, condensate, defrost state and energy.",
            vec![hp("air", Side::Top)],
            ThMoistCoilParams::param_defs(),
        ),
        ct(
            "th_flow",
            "Coolant Flow",
            "⇉",
            "Directed coolant stream between 'in' and 'out' (a pump, or a hose / pipe section of the loop). Positive flow moves fluid from 'in' to 'out'; negative flow (negative flow rate or negative speed fraction, including following a backwards-turning Pump) reverses the upwind donor and moves fluid from 'out' to 'in'. The fluid carries the enthalpy flow ṁ·c_p·T of the upstream node into the downstream node. Wire the lumped coolant volumes (Thermal Masses) into a ring with one Coolant Flow per section. Optionally, it adds the pump losses to the fluid leaving it.",
            vec![hp("in", Side::Left), hp("out", Side::Right)],
            ThFlowParams::param_defs(),
        ),
    ]
}

/// Usage notes of a heat transfer component kind (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_thermal(kind) {
        return "";
    }
    "Heat interfaces wired together form a thermal node (kelvin).\n\nA heat interface wired to a painted surface (connection area) of a multiphysics thermal or thermo-elastic FE part couples the network to that surface. The surface temperature is its area-weighted mean, and conduction, convection, radiation, heat sources and circuit losses act on the FE faces. The network exchanges data with the finite element parts once per Run Setup step: the FE loads use the network temperatures of the start of the step.\n\nCircuit components with a heat interface (resistor, inductor, diode, MOSFET, IGBT, motors) feed their losses into the node they are wired to.\n\nA Coolant Flow carries heat with a moving fluid between two lumped nodes (upwind: the downstream node receives ṁ·c_p·T of the upstream node). For a liquid cooling loop, wire Thermal Masses (coolant volumes) and Coolant Flows into a ring. A flow named in 'Same flow as' follows the pump."
}

// ------------------------------------------------------------------------------------------ model

/// One end of a heat path or the place a source acts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum End {
    Node(usize),
    Surf(usize),
    /// open interface: the fluid / environment temperature function of the component
    Free,
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    t: f64,
    c: f64,
    pub(crate) fixed: Option<FnSpec>,
}

/// A painted surface of a thermal FE part.
#[derive(Clone, Debug)]
pub(crate) struct Surf {
    mp: i32,
    /// deduplicated sorted local node indices on this painted surface for subset FFI queries
    uniq_nodes: Vec<i32>,
    /// face corner slots (indices into `uniq_nodes`) and face areas
    face_slots: Vec<(Vec<usize>, f64)>,
    /// reusable buffer receiving scalar temperatures for `uniq_nodes`
    temps_buf: Vec<f64>,
    area: f64,
    /// area-weighted mean temperature and mean of T⁴
    t: f64,
    t4: f64,
    /// substep-averaged surface T and T⁴ over Chrono substeps inside a macro step (for exact Robin energy debt)
    t_gain_acc: f64,
    t4_gain_acc: f64,
    gain_dt_acc: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Path {
    /// conductance [W/K] (conduction and convection)
    Lin(f64),
    /// ε·F·σ·A [W/K⁴]
    Rad(f64),
    /// coolant stream a → b: ṁ·c_p [W/K] at full speed (the stream carries G·T_a, upwind)
    Adv(f64),
}

#[derive(Clone, Debug)]
pub(crate) struct Link {
    pub(crate) comp: String,
    kind: &'static str,
    pub(crate) path: Path,
    pub(crate) a: End,
    pub(crate) b: End,
    /// temperature of an open end
    pub(crate) free: FnSpec,
    /// settable fluid / environment temperature of the FE face loads on end a / b (-1: none)
    fn_a: i32,
    fn_b: i32,
    /// settable Neumann heat-flux face loads on end a / b (-1: none) used when both ends are FE
    /// surfaces (`End::Surf` ↔ `End::Surf`) to repay the opposite surface's staggered energy debt
    /// `-debt[1 - k] / (A_k * dt)` on the next step
    fn_debt: [i32; 2],
    /// heat flow a → b [W] and its integral [J]
    pub(crate) q: f64,
    pub(crate) e: f64,
    rad: bool,
    /// coolant stream: speed fraction of time, flow rate at full speed [L/min] and heat added to
    /// the fluid [W]
    pub(crate) speed: FnSpec,
    lpm: f64,
    heat: f64,
    /// coolant stream: the pump (Coolant Flow) whose flow this section follows ('Same flow as'), else empty
    leader: String,
    /// FE face loads on end a / b: fluid / environment temperature [K] given to the load for the step, and the
    /// energy [J] the FE surface received beyond what the network gave up (settled by the node in the next step)
    env: [f64; 2],
    debt: [f64; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct Source {
    pub(crate) comp: String,
    pub(crate) at: End,
    pub(crate) p: FnSpec,
    /// settable heat flux of the FE face load (-1: lumped)
    fn_q: i32,
    q: f64,
    /// Arrhenius kinetics of an exothermic reaction (else the heat flow is p(t))
    pub(crate) rx: Option<Rx>,
}

/// Exothermic reaction of a source: dX/dt = k(T)·(1 − X)ⁿ with k = a·exp(−ea/(R·T)), heat q_total·dX/dt.
///
/// When `vent_gas_yield` > 0 [kg] (total gas mass released as X: 0 → 1), the reaction simultaneously
/// generates decomposition vent gas at mass flow rate
/// $\dot{m}_{\text{vent}} = Y_{\text{vent}} \frac{\Delta X}{\Delta t}$ [kg/s] at temperature
/// $T_{\text{vent}} = \max(T_{\text{node}} + \Delta T_{\text{vent}}, 200\text{ K})$, conserving
/// cumulative vented mass $\int \dot{m}_{\text{vent}}\,dt = Y_{\text{vent}} (X(t) - X(0))$.
///
/// Time integration over a step of length h: with Y = 1 − X the equation dY/dt = −k·Yⁿ has the closed form
/// Y^m(h) = Y^m(0) − m·k̄·h (m = 1 − n, exponential for m = 0) for a constant rate constant, so the conversion is
/// advanced exactly (and stays in [0, 1] for any step) with the trapezoidal mean k̄ = ½·(k(T_start) + k(T_end)).
/// The end temperature is an unknown of the network Newton iteration (lumped nodes, implicit) or an
/// extrapolation of the FE surface temperature (FE surfaces).
#[derive(Clone, Debug)]
pub(crate) struct Rx {
    comp_id: u32,
    q_total: f64,
    a: f64,
    /// activation temperature E_a/R [K]
    ta: f64,
    order: f64,
    x: f64,
    x_init: f64,
    /// rate of the last step [1/s]
    rate: f64,
    /// temperature [K] and length [s] of the previous step (extrapolation on FE surfaces; NaN: none)
    t_prev: f64,
    dt_prev: f64,
    /// Total gas mass yield Y_vent [kg] per unit conversion (0 = venting disabled)
    vent_gas_yield: f64,
    /// Vent gas temperature offset ΔT_vent [K]
    vent_temp_offset: f64,
    /// Last step vent mass flow rate [kg/s]
    vent_mdot: f64,
    /// Reaction conversion `x` already handed off to the coupled gas network (telescoping mass conservation)
    vent_x_handed: f64,
    /// Last vent gas temperature [K]
    vent_temp: f64,
}

impl Rx {
    /// Rate constant k(T) [1/s].
    fn k_at(&self, t: f64) -> f64 {
        if t > 0.0 { self.a * (-self.ta / t).exp() } else { 0.0 }
    }

    fn rate_at(&self, t: f64) -> f64 {
        if self.x >= 1.0 {
            return 0.0;
        }
        self.k_at(t) * (1.0 - self.x).max(0.0).powf(self.order)
    }

    /// Conversion after `dt` at the constant rate constant `kbar` (exact).
    fn x_after(&self, kbar: f64, dt: f64) -> f64 {
        let y0 = (1.0 - self.x).clamp(0.0, 1.0);
        if y0 <= 0.0 || kbar <= 0.0 {
            return self.x;
        }
        let m = 1.0 - self.order;
        let y1 = if m.abs() < 1e-9 {
            y0 * (-kbar * dt).exp()
        } else {
            let z1 = y0.powf(m) - m * kbar * dt;
            if z1 <= 0.0 { 0.0 } else { z1.powf(1.0 / m) }
        };
        (1.0 - y1).clamp(self.x, 1.0)
    }

    /// Mean heat flow of the step [W] when the step ends at the temperature `t`, and its derivative with respect
    /// to `t`; `k0` is the rate constant at the start of the step. Static (`dt` None): the heat flow at the
    /// present conversion.
    fn heat_slope(&self, t: f64, k0: f64, dt: Option<f64>) -> (f64, f64) {
        if self.x >= 1.0 {
            return (0.0, 0.0);
        }
        let t = t.max(1.0);
        let k = self.k_at(t);
        let dk = k * self.ta / (t * t);
        match dt {
            Some(h) => {
                let x1 = self.x_after(0.5 * (k0 + k), h);
                let y1 = (1.0 - x1).max(0.0);
                (self.q_total * (x1 - self.x) / h.max(1e-300), self.q_total * y1.powf(self.order) * 0.5 * dk)
            }
            None => {
                let y = (1.0 - self.x).max(0.0).powf(self.order);
                (self.q_total * k * y, self.q_total * y * dk)
            }
        }
    }

    /// Advances the conversion over a step ending at the temperature `t` (static: nothing) and returns the mean
    /// heat flow of the step [W].
    fn commit(&mut self, t: f64, k0: f64, dt: Option<f64>) -> f64 {
        let q = match dt {
            Some(h) => {
                let x0 = self.x;
                self.x = self.x_after(0.5 * (k0 + self.k_at(t)), h);
                let dx = (self.x - x0).max(0.0);
                if self.vent_gas_yield > 0.0 {
                    let dm = self.vent_gas_yield * dx;
                    self.vent_mdot = dm / h.max(1e-300);
                    self.vent_temp = (t + self.vent_temp_offset).max(200.0);
                } else {
                    self.vent_mdot = 0.0;
                }
                self.q_total * dx / h.max(1e-300)
            }
            None => {
                self.vent_mdot = self.vent_gas_yield * self.rate_at(t);
                self.vent_temp = (t + self.vent_temp_offset).max(200.0);
                self.q_total * self.rate_at(t)
            }
        };
        self.rate = self.rate_at(t);
        q
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Fixed {
    pub(crate) comp: String,
    pub(crate) at: End,
    q: f64,
    /// Chrono boundary monitor id (kind 0: heat flow into the FE part [W]) when `at` is `End::Surf`, else -1.
    mon: i32,
    /// Post-Chrono heat flow into the FE part through this fixed surface [W].
    surf_q: f64,
}

/// A circuit component on the network.
#[derive(Clone, Debug)]
pub(crate) struct Attach {
    elem: usize,
    at: End,
    fn_q: i32,
    /// loss of the last step [W]
    p: f64,
    /// interface: 0 the heat interface of a lossy device, 1 / 2 the hot / cold side of a thermoelectric module
    side: u8,
}

/// The thermal network of a model.
/// Diagnostics and energy tracking for one lumped thermal mass / monitored thermal node.
#[derive(Clone, Debug)]
pub(crate) struct MassRec {
    pub(crate) comp: String,
    pub(crate) node: usize,
    /// Lumped heat capacity C [J/K] used for stored thermal energy E = C·(T − T0) and net heat input C·dT/dt.
    pub(crate) cap: f64,
    /// Reference initial temperature T0 [K] at t = 0.
    pub(crate) t0: f64,
    /// Net heat input into this mass [W] over the last step.
    pub(crate) q_net: f64,
    /// Minimum temperature observed [K].
    pub(crate) t_min: f64,
    /// Peak temperature observed [K].
    pub(crate) t_max: f64,
    /// Time-integral ∫ T dt [K·s] for mean temperature metric.
    pub(crate) t_int: f64,
    /// Total elapsed transient time [s].
    pub(crate) t_elapsed: f64,
    /// Whether `t_min`/`t_max` have been initialized from at least one solved state.
    pub(crate) seen: bool,
}

impl MassRec {
    fn new(comp: String, node: usize, cap: f64) -> Self {
        Self {
            comp,
            node,
            cap: cap.max(0.0),
            t0: f64::NAN,
            q_net: 0.0,
            t_min: f64::INFINITY,
            t_max: f64::NEG_INFINITY,
            t_int: 0.0,
            t_elapsed: 0.0,
            seen: false,
        }
    }
}

#[derive(Clone)]
pub struct Runtime {
    pub(crate) nodes: Vec<Node>,
    pub(crate) surfs: Vec<Surf>,
    pub(crate) links: Vec<Link>,
    pub(crate) sources: Vec<Source>,
    pub(crate) fixed: Vec<Fixed>,
    pub(crate) attach: Vec<Attach>,
    /// Lumped thermal masses & monitored nodes: channels, stored energy, net heat input, and temperature metrics.
    pub(crate) masses: Vec<MassRec>,
    pub out: Vec<f64>,
    pub t: f64,
    iterations: usize,
    /// steps whose Newton iteration stopped at the iteration limit with a small remaining change
    nonconv: usize,
    /// Static study: true if the heat-pipe operating-state fixed-point loop did not settle within 30 iterations
    hp_unsettled: bool,
    /// no Chrono parts (circuit and heat transfer components only)
    pub pure: bool,
    /// node / surface of every heat interface of the model (external couplings attach through it)
    ends: HashMap<(u32, String), End>,
    /// heat exchanged with other solvers (CFD bodies): heat leaving the node = g·(T − t_f) + q
    pub(crate) ext: Vec<Ext>,
    /// heat pipes: their link and operating data
    pub(crate) hp: Vec<HeatPipe>,
    /// O(1) lookup from link index `li` to index into `hp` (built once at setup).
    hp_for_link: Vec<Option<usize>>,
    /// shaft-driven pumps / fans of coolant streams
    pub(crate) pumps: Vec<Pump>,
    /// phase-change masses on nodes (PCM masses and the cells of PCM slabs), their groups (one per component) and the
    /// conduction between the cells of a slab and to its faces
    pub(crate) pcms: Vec<PcmNode>,
    pub(crate) pcm_groups: Vec<PcmGroup>,
    pub(crate) pcm_links: Vec<PcmLink>,
    /// convections between lumped ends that an external input may drive: (component, link, area [m²])
    conv: Vec<(String, usize, f64)>,
    saved_fn: HashMap<(String, String), FnSpec>,
    saved_h: HashMap<String, f64>,
    live_locked: std::collections::HashSet<(String, String)>,
    /// Söderlind H211b adaptive thermal step controller history: previous step [s] and error [K].
    h_prev: f64,
    err_prev: f64,
    /// Sadjina (2017) power-bond mismatch [J] and transferred energy scale [J] of the last step.
    last_bond_err: f64,
    last_bond_scale: f64,
    /// Previous macro-step lumped node temperatures [K] and step length [s] for the clamped linear
    /// midpoint predictor applied to Robin FE surface loads in [`Runtime::before`].
    node_t_prev: Vec<f64>,
    node_dt_prev: f64,
    /// Reusable Newton / Armijo / sparse-LU scratch buffers.
    scratch: SolveScratch,
    /// `true` when thermal state advanced since the last [`Runtime::outputs`] refresh.
    outputs_dirty: bool,
    /// Chrono simulation time [s] of the last [`Runtime::read_surfs`] sync (`NaN` = not yet read),
    /// allowing `prepare_wave_b` to skip a duplicate surface read when `scatter_wave_b` already
    /// fetched post-Chrono temperatures at the same timestamp.
    surfs_sim_time: f64,
}

/// A shaft-driven pump or fan (affinity laws): flow ∝ n, shaft power ∝ n³, load torque P/ω on its shaft.
#[derive(Clone, Debug)]
pub(crate) struct Pump {
    link: usize,
    comp: String,
    shaft: i32,
    item: i32,
    /// rated speed [rad/s], shaft power at the rated speed [W], fraction of it heating the fluid
    w_r: f64,
    p_r: f64,
    frac: f64,
    omega: f64,
    power: f64,
    torque: f64,
}

/// Phase-change mass on a node: the enthalpy method of [`crate::pcm`] (a PCM Mass, or one cell of a PCM Slab).
#[derive(Clone, Debug)]
pub(crate) struct PcmNode {
    node: usize,
    /// mass [kg]
    m: f64,
    p: crate::pcm::Pcm,
    /// liquid fraction and specific enthalpy [J/kg] now, and at the start of the run
    phi: f64,
    h: f64,
    phi0: f64,
    h0: f64,
}

impl PcmNode {
    /// Enthalpy change of the step to temperature `t` [J], and its tangent m·∂h/∂T [J/K], from the temperature
    /// `t_old` at the start of the step.
    fn storage(&self, t: f64, t_old: f64) -> (f64, f64) {
        let (dh, c_eff, _) = self.p.step(t, t_old, self.phi);
        (self.m * (dh + self.p.enthalpy(t_old, self.phi) - self.h), self.m * c_eff)
    }

    /// Advances the state over a step from `t_old` to `t`.
    fn commit(&mut self, t_old: f64, t: f64) {
        let (phi, _) = self.p.branch(t, t_old, self.phi);
        self.phi = phi;
        self.h = self.p.enthalpy(t, phi);
    }
}

/// The phase-change masses of one component.
#[derive(Clone, Debug)]
pub(crate) struct PcmGroup {
    comp: String,
    /// indices into `Runtime::pcms`
    cells: Vec<usize>,
    /// slab: the heat nodes at the faces a and b (None: open, adiabatic), the face area [m²] and the cell thickness [m]
    slab: bool,
    #[allow(dead_code)]
    ends: [Option<usize>; 2],
    area: f64,
    dx: f64,
}

/// Conduction inside a PCM slab: between cells `j` and `j + 1` (`kind` 0), or between a face node and the end cell
/// (`kind` 1: face a → first cell, 2: last cell → face b). The conductance follows the liquid fraction of the cells
/// at the start of the step.
#[derive(Clone, Debug)]
pub(crate) struct PcmLink {
    /// node indices of the two ends (heat flows a → b)
    a: usize,
    b: usize,
    g: f64,
    group: usize,
    kind: u8,
    j: usize,
}

/// A heat pipe: conductance `g` while the mean temperature lies in [t_min, t_max] (else `g_off`, the
/// wall), the transported heat limited to `q_max` (capillary / wick limit).
///
/// The heat flow is q(ΔT) = sign(ΔT)·max(min(g_op·|ΔT|, q_max), g_off·|ΔT|), `g_op` the conductance of the
/// operating state; inside the Newton iteration of a step it enters via its exact tangent linearization
/// q(ΔT) = g_tan·ΔT + q_off (0 tangent and explicit ±q_max RHS on the capillary plateau, wall conductance
/// g_off·ΔT when wall conduction exceeds q_max), preserving quadratic Newton convergence while enforcing
/// |q| ≤ q_max on the plateau. The operating state (inside the temperature range or not) is taken from the
/// temperatures at the start of the step (Static: iterated to a fixed point).
#[derive(Clone, Debug)]
pub(crate) struct HeatPipe {
    pub(crate) link: usize,
    pub(crate) g: f64,
    g_off: f64,
    pub(crate) q_max: f64,
    pub(crate) t_min: f64,
    pub(crate) t_max: f64,
    limited: bool,
    /// conductance of the operating state of the present step
    g_op: f64,
}

impl HeatPipe {
    /// Conductance of the operating state at the end temperatures `ta`, `tb`.
    fn state(&self, ta: f64, tb: f64) -> f64 {
        let tm = 0.5 * (ta + tb);
        if tm >= self.t_min && tm <= self.t_max { self.g } else { self.g_off }
    }

    /// Secant conductance q(ΔT)/ΔT and whether the capillary limit acts (for post-processing and FE face loads).
    fn g_eff(&self, ta: f64, tb: f64) -> (f64, bool) {
        let d = (ta - tb).abs();
        if self.g_op * d >= self.q_max && self.g_op > self.g_off {
            ((self.q_max / d.max(1e-12)).max(self.g_off), true)
        } else {
            (self.g_op, false)
        }
    }

    /// Exact tangent linearization `q(ΔT) = g_tan·(T_a − T_b) + q_off` at `(ta, tb)`, and whether the
    /// capillary limit acts. On the saturated plateau (`g_op·|ΔT| >= q_max > g_off·|ΔT|`), `g_tan = 0`
    /// and `q_off = sign(ΔT)·q_max`.
    fn tangent(&self, ta: f64, tb: f64) -> (f64, f64, bool) {
        let dt = ta - tb;
        let d = dt.abs();
        if self.g_op * d >= self.q_max && self.g_op > self.g_off {
            if self.g_off * d < self.q_max { (0.0, dt.signum() * self.q_max, true) } else { (self.g_off, 0.0, true) }
        } else {
            (self.g_op, 0.0, false)
        }
    }

    /// Tangent conductance ∂q/∂(ΔT) of the heat pipe at the end temperatures `ta`, `tb`.
    fn dg_eff(&self, ta: f64, tb: f64) -> f64 {
        self.tangent(ta, tb).0
    }
}

/// Exact discrete adjoint sensitivities `dJ / dp` of a thermal network solution.
#[derive(Clone, Debug, Default)]
pub struct ThermalGrads {
    /// Sensitivity with respect to linear conductance `G` [W/K] for each link in `links` (0 for non-linear links or saturated heat pipes).
    pub link_g: Vec<f64>,
    /// Sensitivity with respect to radiative factor `K = ε·F·σ·A` [W/K⁴] for each link in `links`.
    pub link_rad: Vec<f64>,
    /// Sensitivity with respect to full-speed advective capacity rate `ṁ·c_p` [W/K] for each link in `links`.
    pub link_adv: Vec<f64>,
    /// Sensitivity with respect to constant heat flow `P` [W] for each source in `sources`.
    pub source_p: Vec<f64>,
    /// Sensitivity with respect to constant temperature `T` [K] for each fixed temperature in `fixed`.
    pub fixed_t: Vec<f64>,
}

/// Heat exchange of a node with an external solver (a CFD body): the heat flow leaving the node
/// is `g·(T − t_f) + q` (conductance to a fluid temperature, solved implicitly, plus an explicit flow).
#[derive(Clone, Debug)]
pub(crate) struct Ext {
    at: End,
    g: f64,
    t_f: f64,
    q: f64,
    /// heat flow of the last step [W]
    out: f64,
    /// implicit coupling to the nodes of other external exchanges: heat leaving this node += Σ g·T_j [W/K]
    cross: Vec<(usize, f64)>,
    /// macro-step energy removed from the node [J], elapsed duration [s], and substep count
    /// (reset at the start of each thermal macro step so `ext_heat` returns the macro-step mean power)
    e_out_acc: f64,
    e_dt_acc: f64,
    e_steps: u32,
    /// monotonic cumulative energy removed from the node [J] and elapsed thermal time [s]
    e_cum: f64,
    t_cum: f64,
}

/// Groups of heat interfaces (thermal nets): the nets of the heat interfaces, and the FE areas among them.
/// Dereferences to the nets (`members`, `net`).
pub(crate) struct HeatNets {
    nets: Nets,
    /// FE areas wired to each net: (part component, area name)
    pub(crate) fe: Vec<Vec<(u32, String)>>,
}

impl std::ops::Deref for HeatNets {
    type Target = Nets;
    fn deref(&self) -> &Nets {
        &self.nets
    }
}

/// Whether a connection between interfaces `a` (of a `ka` component) and `b` (of a `kb` component)
/// links a heat interface to a painted surface (connection area) of an FE solid part.
pub fn heat_fe_pair(ka: &str, a: &InterfaceDef, kb: &str, b: &InterfaceDef) -> bool {
    let fe = |k: &str, p: &InterfaceDef| k == "fe_solid" && p.owner && p.domain == Domain::Mech;
    (a.domain == Domain::Heat && fe(kb, b)) || (b.domain == Domain::Heat && fe(ka, a))
}

impl HeatNets {
    pub(crate) fn new(project: &Project) -> HeatNets {
        // an interface wired to an FE solid part (a painted surface of it) is a dangling end of a heat net
        let mut fe_of: Vec<(usize, (u32, String))> = vec![];
        let nets = Nets::build_with(project, &NetSpec::new(Domain::Heat), &mut |e| {
            if let Edge::Dangling { key, other } = e
                && project.comp(other.comp).map(|c| c.kind == "fe_solid").unwrap_or(false)
            {
                fe_of.push((key, (other.comp, other.interface.clone())));
            }
        });
        let mut fe: Vec<Vec<(u32, String)>> = vec![vec![]; nets.len()];
        for (i, area) in fe_of {
            let n = nets.net_of[&nets.keys[i]];
            if !fe[n].contains(&area) {
                fe[n].push(area);
            }
        }
        HeatNets { nets, fe }
    }

    /// Whether a heat interface is wired to anything (another heat interface or an FE surface).
    pub(crate) fn wired(&self, comp: u32, interface: &str) -> bool {
        self.net(comp, interface).map(|n| self.members[n].len() > 1 || !self.fe[n].is_empty()).unwrap_or(false)
    }
}

/// Whether a model has a lumped network or heat interfaces in use.
fn uses_network(project: &Project) -> bool {
    project.components.iter().any(|c| is_thermal(&c.kind))
        || project.connections.iter().any(|x| {
            let heat = |id: u32, interface: &str| {
                project
                    .comp(id)
                    .and_then(|c| crate::library::interfaces_of(c).into_iter().find(|p| p.name == interface))
                    .map(|p| p.domain == Domain::Heat)
                    .unwrap_or(false)
            };
            heat(x.a.comp, &x.a.interface) || heat(x.b.comp, &x.b.interface)
        })
}

/// Builds the network; None when the model has no heat transfer components or wired heat interfaces.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
    circuit: &mut Option<crate::circuit::link::Runtime>,
    shaft_interfaces: &HashMap<(u32, String), i32>,
) -> Result<Option<Runtime>, String> {
    if !uses_network(project) {
        return Ok(None);
    }
    let nets = HeatNets::new(project);
    let transient = project.study.kind == StudyKind::Transient;
    // surfaces and lumped nodes of the nets
    let mut surfs: Vec<Surf> = vec![];
    let mut nodes: Vec<Node> = vec![];
    let mut end_of_net: Vec<End> = vec![];
    for areas in nets.fe.iter() {
        if areas.len() > 1 {
            return Err(format!(
                "a heat node is wired to {} FE surfaces: connect FE surfaces through a Conduction (or Convection / Radiation) component",
                areas.len()
            ));
        }
        if let Some((pid, area)) = areas.first() {
            let pname = project.comp(*pid).map(|c| c.name.clone()).unwrap_or_default();
            let set: Arc<NodeSet> = match targets.get(&(*pid, area.clone())) {
                Some(Target::Set(s)) => s.clone(),
                _ => return Err(format!("{pname}:{area} is not a surface of an FE part")),
            };
            let (Some(mp), true) = (set.mp, set.thermal) else {
                return Err(format!(
                    "{pname}:{area}: heat interfaces need a multiphysics thermal or thermo-elastic part (Physics attribute)"
                ));
            };
            if !transient {
                return Err(format!(
                    "{pname}:{area}: the thermal network is coupled to FE parts in the Transient study only"
                ));
            }
            let faces: Vec<(Vec<i32>, f64)> = set
                .facets
                .iter()
                .map(|(ns, a)| (ns.clone(), (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()))
                .collect();
            let area_sum: f64 = faces.iter().map(|f| f.1).sum();
            if faces.is_empty() || area_sum <= 0.0 {
                return Err(format!("{pname}:{area} has no boundary faces (paint the area on the part's surface)"));
            }
            surfs.push(Surf::new(mp, faces, area_sum));
            end_of_net.push(End::Surf(surfs.len() - 1));
        } else {
            nodes.push(Node { t: f64::NAN, c: 0.0, fixed: None });
            end_of_net.push(End::Node(nodes.len() - 1));
        }
    }
    let end = |comp: u32, interface: &str| -> End {
        if !nets.wired(comp, interface) {
            return End::Free;
        }
        nets.net(comp, interface).map(|n| end_of_net[n]).unwrap_or(End::Free)
    };
    let mut ends = HashMap::new();
    for m in &nets.members {
        for k in m {
            ends.insert(k.clone(), end(k.0, &k.1));
        }
    }
    let mut rt = Runtime {
        nodes,
        surfs,
        links: vec![],
        sources: vec![],
        fixed: vec![],
        attach: vec![],
        masses: vec![],
        out: vec![],
        t: 0.0,
        iterations: 0,
        nonconv: 0,
        hp_unsettled: false,
        pure: project.components.iter().all(|c| {
            is_thermal(&c.kind)
                || crate::circuit::is_circuit(&c.kind)
                || crate::mag::is_magnetic(&c.kind)
                || crate::refrig::is_refrig(&c.kind)
                || crate::hyd::is_hyd(&c.kind)
                || crate::control::is_control(&c.kind)
                || crate::rom::couple::is_rom_thermal(&c.kind)
        }),
        ends,
        ext: vec![],
        hp: vec![],
        hp_for_link: vec![],
        pumps: vec![],
        pcms: vec![],
        pcm_groups: vec![],
        pcm_links: vec![],
        conv: vec![],
        saved_fn: HashMap::new(),
        saved_h: HashMap::new(),
        live_locked: std::collections::HashSet::new(),
        h_prev: 0.0,
        err_prev: 0.0,
        last_bond_err: 0.0,
        last_bond_scale: 0.0,
        node_t_prev: vec![],
        node_dt_prev: 0.0,
        scratch: SolveScratch::default(),
        outputs_dirty: false,
        surfs_sim_time: f64::NAN,
    };
    for s in rt.surfs.iter_mut() {
        s.refresh(&mut cx.sim);
    }
    // settable constant function (fresh, not shared through the function cache)
    let settable = |cx: &mut Ctx, v: f64| cx.sim.function(0, &[v]);
    let mut fe_sets: HashMap<usize, Arc<NodeSet>> = HashMap::new();
    for (n, areas) in nets.fe.iter().enumerate() {
        if let (Some((pid, area)), End::Surf(si)) = (areas.first(), end_of_net[n])
            && let Some(Target::Set(s)) = targets.get(&(*pid, area.clone()))
        {
            fe_sets.insert(si, s.clone());
        }
    }
    let face_load = |cx: &mut Ctx, si: usize, ty: i32, par: f64, fun: i32| -> Result<(), String> {
        let s = &fe_sets[&si];
        let nc = s.facet_elems.first().map(|x| x.1.len()).unwrap_or(0);
        let elems: Vec<i32> = s.facet_elems.iter().map(|x| x.0).collect();
        let corners: Vec<i32> = s.facet_elems.iter().flat_map(|x| x.1.clone()).collect();
        cx.sim.mp_faces_bc(s.mp.unwrap_or(0), &elems, &corners, nc, ty, &[par], fun)
    };

    for c in project.components.iter().filter(|c| is_thermal(&c.kind)) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| format!("{name}: {e}");
        match c.kind.as_str() {
            "th_mass" => {
                let mp = ThMassParams::try_read(&p).map_err(ctx)?;
                let cap = if mp.mode == "Mass × specific heat" { mp.m * mp.cp } else { mp.c };
                match end(c.id, "node") {
                    End::Surf(_) => return Err(ctx("a Thermal Mass cannot sit on an FE surface (the part has its own heat capacity): wire it through a Conduction component".into())),
                    End::Node(i) => {
                        rt.nodes[i].c += cap.max(0.0);
                        if rt.nodes[i].t.is_nan() {
                            rt.nodes[i].t = mp.t0;
                        }
                        rt.masses.push(MassRec::new(name.clone(), i, cap));
                    }
                    End::Free => {
                        // an isolated mass: its own node
                        rt.nodes.push(Node { t: mp.t0, c: cap.max(0.0), fixed: None });
                        let i = rt.nodes.len() - 1;
                        rt.masses.push(MassRec::new(name.clone(), i, cap));
                    }
                }
            }
            "th_temperature" => {
                let f = ThTemperatureParams::try_read(&p).map_err(ctx)?.t;
                let at = end(c.id, "node");
                let mut mon = -1;
                match at {
                    End::Node(i) => {
                        if rt.nodes[i].fixed.is_some() {
                            return Err(ctx("two Fixed Temperatures on the same node".into()));
                        }
                        rt.nodes[i].fixed = Some(f.clone());
                        rt.nodes[i].t = f.eval(0.0);
                    }
                    End::Surf(si) => {
                        let s = &fe_sets[&si];
                        let fid = cx.func(&f)?;
                        let mp = s.mp.unwrap_or(0);
                        cx.sim.mp_nodes_bc(mp, &s.nodes, 1, 1.0, fid)?;
                        mon = cx.sim.monitor_add(0, mp, &s.nodes)?;
                    }
                    End::Free => {}
                }
                rt.fixed.push(Fixed { comp: name.clone(), at, q: 0.0, mon, surf_q: 0.0 });
            }
            "th_heat_source" => {
                let f = ThHeatSourceParams::try_read(&p).map_err(ctx)?.p;
                let at = end(c.id, "node");
                let mut fn_q = -1;
                if let End::Surf(si) = at {
                    fn_q = settable(cx, f.eval(0.0) / rt.surfs[si].area)?;
                    face_load(cx, si, 2, 0.0, fn_q)?;
                }
                rt.sources.push(Source { comp: name.clone(), at, p: f, fn_q, q: 0.0, rx: None });
            }
            "th_reaction" => {
                let rp = ThReactionParams::try_read(&p)?;
                let at = end(c.id, "node");
                let mut fn_q = -1;
                if let End::Surf(si) = at {
                    fn_q = settable(cx, 0.0)?;
                    face_load(cx, si, 2, 0.0, fn_q)?;
                }
                let x0 = rp.x0.clamp(0.0, 1.0);
                let rx = Rx {
                    comp_id: c.id,
                    q_total: rp.q_total.max(0.0),
                    a: rp.a.max(0.0),
                    ta: rp.ea * 1000.0 / 8.314462618,
                    order: rp.order.max(0.0),
                    x: x0,
                    x_init: x0,
                    rate: 0.0,
                    t_prev: f64::NAN,
                    dt_prev: 0.0,
                    vent_gas_yield: rp.vent_gas_yield.max(0.0),
                    vent_temp_offset: rp.vent_temp_offset,
                    vent_mdot: 0.0,
                    vent_x_handed: x0,
                    vent_temp: 293.15,
                };
                rt.sources.push(Source {
                    comp: name.clone(),
                    at,
                    p: FnSpec::Const { v: 0.0 },
                    fn_q,
                    q: 0.0,
                    rx: Some(rx),
                });
            }
            "th_conduction" | "th_convection" | "th_radiation" => {
                let (pa, pb) = match c.kind.as_str() {
                    "th_conduction" => ("a", "b"),
                    "th_convection" => ("surface", "fluid"),
                    _ => ("surface", "env"),
                };
                let (a, b) = (end(c.id, pa), end(c.id, pb));
                if a == End::Free {
                    return Err(ctx(format!("interface '{pa}' is not connected")));
                }
                if c.kind == "th_conduction" && b == End::Free {
                    return Err(ctx("interface 'b' is not connected: conduction needs both ends".into()));
                }
                // exchange area: the painted FE surface, else the attribute
                let fe_area =
                    [a, b].iter().find_map(|e| if let End::Surf(s) = e { Some(rt.surfs[*s].area) } else { None });
                let mut conv_area = 0.0;
                let (path, free, rad) = match c.kind.as_str() {
                    "th_conduction" => {
                        let cp = ThConductionParams::try_read(&p).map_err(ctx)?;
                        let g = match cp.mode.as_str() {
                            "Geometry (k·A / L)" => cp.k * cp.area / cp.length.max(1e-12),
                            "Thermal conductance" => cp.g,
                            _ => 1.0 / cp.r.max(1e-12),
                        };
                        (Path::Lin(g.max(0.0)), FnSpec::Const { v: 293.15 }, false)
                    }
                    "th_convection" => {
                        let cp = ThConvectionParams::try_read(&p).map_err(ctx)?;
                        conv_area = fe_area.unwrap_or(cp.area);
                        (Path::Lin((cp.h * conv_area).max(0.0)), cp.tf, false)
                    }
                    _ => {
                        let rp = ThRadiationParams::try_read(&p).map_err(ctx)?;
                        let area = fe_area.unwrap_or(rp.area);
                        let k = rp.emissivity * rp.view * SIGMA * area;
                        (Path::Rad(k.max(0.0)), rp.tenv, true)
                    }
                };
                // FE face loads on surface ends: convection with h = G/A or radiation with ε_eff = K/(σ·A),
                // plus Neumann debt-repayment flux loaders when both ends are FE surfaces (`End::Surf` ↔ `End::Surf`).
                let mut fns = [-1, -1];
                let mut fn_debt = [-1, -1];
                let both_surf = matches!((a, b), (End::Surf(_), End::Surf(_)));
                for (k, e) in [a, b].iter().enumerate() {
                    if let End::Surf(si) = *e {
                        let area = rt.surfs[si].area;
                        let fid = settable(cx, 293.15)?;
                        match path {
                            Path::Lin(g) => face_load(cx, si, 3, g / area, fid)?,
                            Path::Rad(kr) => face_load(cx, si, 5, kr / (SIGMA * area), fid)?,
                            Path::Adv(_) => {}
                        }
                        fns[k] = fid;
                        if both_surf {
                            let fd = settable(cx, 0.0)?;
                            face_load(cx, si, 2, 0.0, fd)?;
                            fn_debt[k] = fd;
                        }
                    }
                }
                if c.kind == "th_convection" && fns == [-1, -1] {
                    rt.conv.push((name.clone(), rt.links.len(), conv_area));
                }
                let kind: &'static str = match c.kind.as_str() {
                    "th_conduction" => "th_conduction",
                    "th_convection" => "th_convection",
                    _ => "th_radiation",
                };
                rt.links.push(Link {
                    comp: name.clone(),
                    kind,
                    path,
                    a,
                    b,
                    free,
                    fn_a: fns[0],
                    fn_b: fns[1],
                    fn_debt,
                    q: 0.0,
                    e: 0.0,
                    rad,
                    speed: FnSpec::Const { v: 1.0 },
                    lpm: 0.0,
                    heat: 0.0,
                    leader: String::new(),
                    env: [0.0; 2],
                    debt: [0.0; 2],
                });
            }
            "th_heat_pipe" => {
                let (a, b) = (end(c.id, "evap"), end(c.id, "cond"));
                if a == End::Free || b == End::Free {
                    return Err(ctx("both ends (evaporator and condenser) must be wired".into()));
                }
                let hp = ThHeatPipeParams::try_read(&p).map_err(ctx)?;
                let (g, g_off, q_max) = (hp.g, hp.g_off, hp.q_max);
                let (t_min, t_max) = (hp.t_min, hp.t_max);
                if g <= 0.0 || g_off < 0.0 || q_max <= 0.0 || t_max <= t_min {
                    return Err(ctx("the conductance and the maximum heat flow must be positive, the wall conductance not negative and the operating range not empty".into()));
                }
                rt.hp.push(HeatPipe { link: rt.links.len(), g, g_off, q_max, t_min, t_max, limited: false, g_op: g });
                rt.links.push(Link {
                    comp: name.clone(),
                    kind: "th_heat_pipe",
                    path: Path::Lin(g),
                    a,
                    b,
                    free: FnSpec::Const { v: 293.15 },
                    fn_a: -1,
                    fn_b: -1,
                    fn_debt: [-1, -1],
                    q: 0.0,
                    e: 0.0,
                    rad: false,
                    speed: FnSpec::Const { v: 1.0 },
                    lpm: 0.0,
                    heat: 0.0,
                    leader: String::new(),
                    env: [0.0; 2],
                    debt: [0.0; 2],
                });
            }
            "th_pump" => {
                let (a, b) = (end(c.id, "in"), end(c.id, "out"));
                if !matches!((a, b), (End::Node(_), End::Node(_))) {
                    return Err(ctx("interfaces 'in' and 'out' must both be wired to lumped heat nodes".into()));
                }
                let Some(&sid) = shaft_interfaces.get(&(c.id, "shaft".to_string())) else {
                    return Err(ctx("wire the 'shaft' interface to a Shaft (motor, engine or turbine drive)".into()));
                };
                let pp = ThPumpParams::try_read(&p).map_err(ctx)?;
                let (lpm, n_r, p_r) = (pp.q.max(0.0), pp.n_rated, pp.p_rated.max(0.0));
                if n_r <= 0.0 {
                    return Err(ctx("the rated speed must be positive".into()));
                }
                let k = lpm / 60000.0 * pp.rho * pp.cp;
                let g = cx.ground_shaft()?;
                let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                rt.pumps.push(Pump {
                    link: rt.links.len(),
                    comp: name.clone(),
                    shaft: sid,
                    item,
                    w_r: n_r * std::f64::consts::PI / 30.0,
                    p_r,
                    frac: pp.heat_frac.clamp(0.0, 1.0),
                    omega: 0.0,
                    power: 0.0,
                    torque: 0.0,
                });
                rt.links.push(Link {
                    comp: name.clone(),
                    kind: "th_pump",
                    path: Path::Adv(k.max(0.0)),
                    a,
                    b,
                    free: FnSpec::Const { v: 293.15 },
                    fn_a: -1,
                    fn_b: -1,
                    fn_debt: [-1, -1],
                    q: 0.0,
                    e: 0.0,
                    rad: false,
                    speed: FnSpec::Const { v: 0.0 },
                    lpm,
                    heat: 0.0,
                    leader: String::new(),
                    env: [0.0; 2],
                    debt: [0.0; 2],
                });
            }
            "th_flow" => {
                let (a, b) = (end(c.id, "in"), end(c.id, "out"));
                if !matches!((a, b), (End::Node(_), End::Node(_))) {
                    return Err(ctx("interfaces 'in' and 'out' must both be wired to lumped heat nodes (a coolant stream cannot end on an FE surface or an open interface)".into()));
                }
                // flow data: this component's own, or those of the pump named in 'same_as'
                let fp = ThFlowParams::try_read(&p).map_err(ctx)?;
                let leader = fp.same_as.trim().to_string();
                let (lpm, speed, rho, cp) = if leader.is_empty() {
                    (fp.q, fp.speed, fp.rho, fp.cp)
                } else {
                    let lc = project
                        .components
                        .iter()
                        .find(|x| matches!(x.kind.as_str(), "th_flow" | "th_pump") && x.name == leader)
                        .ok_or_else(|| ctx(format!("'{leader}' is not a Coolant Flow or Pump component")))?;
                    let lp = P { comp: lc, project, case };
                    if lc.kind == "th_pump" {
                        let pp = ThPumpParams::try_read(&lp).map_err(ctx)?;
                        (pp.q, FnSpec::Const { v: 0.0 }, pp.rho, pp.cp)
                    } else {
                        let lfp = ThFlowParams::try_read(&lp).map_err(ctx)?;
                        (lfp.q, lfp.speed, lfp.rho, lfp.cp)
                    }
                };
                let k = lpm / 60000.0 * rho * cp;
                let heat = fp.p_heat.max(0.0);
                rt.links.push(Link {
                    comp: name.clone(),
                    kind: "th_flow",
                    path: Path::Adv(k),
                    a,
                    b,
                    free: FnSpec::Const { v: 293.15 },
                    fn_a: -1,
                    fn_b: -1,
                    fn_debt: [-1, -1],
                    q: 0.0,
                    e: 0.0,
                    rad: false,
                    speed,
                    lpm,
                    heat,
                    leader,
                    env: [0.0; 2],
                    debt: [0.0; 2],
                });
            }
            "th_pcm" | "th_pcm_slab" => {
                let slab = c.kind == "th_pcm_slab";
                let (mat_id, hyst, t_melt, dt_mushy, latent, cp_s, cp_l, k_s, k_l, t0, x0_raw, m_lump, slab_geom) =
                    if slab {
                        let sp = ThPcmSlabParams::try_read(&p).map_err(ctx)?;
                        (
                            sp.material,
                            sp.t_hyst.max(0.0),
                            sp.t_melt,
                            sp.dt_mushy,
                            sp.latent,
                            sp.cp_s,
                            sp.cp_l,
                            sp.k_s,
                            sp.k_l,
                            sp.t0,
                            sp.x0,
                            0.0,
                            Some((sp.area, sp.thickness, sp.n, sp.rho)),
                        )
                    } else {
                        let mp = ThPcmParams::try_read(&p).map_err(ctx)?;
                        (
                            mp.material,
                            mp.t_hyst.max(0.0),
                            mp.t_melt,
                            mp.dt_mushy,
                            mp.latent,
                            mp.cp_s,
                            mp.cp_l,
                            0.0,
                            0.0,
                            mp.t0,
                            mp.x0,
                            mp.m,
                            None,
                        )
                    };
                let mut rho_mat = None;
                let pcm = if mat_id.trim().is_empty() {
                    crate::pcm::Pcm { t_melt, dt_mushy, latent: latent.max(0.0), cp_s, cp_l, k_s, k_l, t_hyst: hyst }
                } else {
                    let m = project.material(mat_id.trim()).ok_or_else(|| {
                        ctx(format!(
                            "material '{}' not found (project materials, then the built-in library)",
                            mat_id.trim()
                        ))
                    })?;
                    let pm = crate::pcm::from_material(&m, &project.tables, 300.0, hyst).ok_or_else(|| {
                        ctx(format!(
                            "material '{}' has no phase-change data (latent heat, melting range)",
                            mat_id.trim()
                        ))
                    })?;
                    rho_mat = Some(m.rho.eval(&crate::materials::MaterialState::at_temp_k(300.0), &project.tables));
                    pm
                };
                if pcm.dt_mushy <= 0.0 || pcm.cp_s <= 0.0 || pcm.cp_l <= 0.0 {
                    return Err(ctx("the melting range and the specific heats must be positive".into()));
                }
                let x0 = if x0_raw >= 0.0 { Some(x0_raw.min(1.0)) } else { None };
                let gi = rt.pcm_groups.len();
                if let Some((area, thick, n_raw, rho_param)) = slab_geom {
                    let n = n_raw.clamp(2, 400) as usize;
                    let rho = rho_mat.unwrap_or(rho_param);
                    if area <= 0.0 || thick <= 0.0 || rho <= 0.0 {
                        return Err(ctx("the area, thickness and density must be positive".into()));
                    }
                    let face = |e: End| -> Result<Option<usize>, String> {
                        match e {
                            End::Node(i) => Ok(Some(i)),
                            End::Free => Ok(None),
                            End::Surf(_) => Err(ctx("a PCM Slab cannot touch an FE surface directly: wire the face to a Thermal Mass or Fixed Temperature and connect that through a Conduction component".into())),
                        }
                    };
                    let (fa, fb) = (face(end(c.id, "a"))?, face(end(c.id, "b"))?);
                    let dx = thick / n as f64;
                    let phi = pcm.initial_phi(t0, x0);
                    let h = pcm.enthalpy(t0, phi);
                    let mut cells = vec![];
                    let mut cell_nodes = vec![];
                    for _ in 0..n {
                        rt.nodes.push(Node { t: t0, c: 0.0, fixed: None });
                        cell_nodes.push(rt.nodes.len() - 1);
                        rt.pcms.push(PcmNode {
                            node: rt.nodes.len() - 1,
                            m: rho * area * dx,
                            p: pcm,
                            phi,
                            h,
                            phi0: phi,
                            h0: h,
                        });
                        cells.push(rt.pcms.len() - 1);
                    }
                    for j in 0..n - 1 {
                        rt.pcm_links.push(PcmLink {
                            a: cell_nodes[j],
                            b: cell_nodes[j + 1],
                            g: 0.0,
                            group: gi,
                            kind: 0,
                            j,
                        });
                    }
                    if let Some(i) = fa {
                        rt.pcm_links.push(PcmLink { a: i, b: cell_nodes[0], g: 0.0, group: gi, kind: 1, j: 0 });
                    }
                    if let Some(i) = fb {
                        rt.pcm_links.push(PcmLink { a: cell_nodes[n - 1], b: i, g: 0.0, group: gi, kind: 2, j: n - 1 });
                    }
                    rt.pcm_groups.push(PcmGroup { comp: name.clone(), cells, slab: true, ends: [fa, fb], area, dx });
                } else {
                    let mass = m_lump.max(0.0);
                    let ni = match end(c.id, "node") {
                        End::Surf(_) => {
                            return Err(ctx(
                                "a PCM Mass cannot sit on an FE surface: wire it through a Conduction component".into(),
                            ));
                        }
                        End::Node(i) => i,
                        End::Free => {
                            rt.nodes.push(Node { t: t0, c: 0.0, fixed: None });
                            rt.nodes.len() - 1
                        }
                    };
                    if rt.nodes[ni].t.is_nan() {
                        rt.nodes[ni].t = t0;
                    }
                    let t_start = rt.nodes[ni].t;
                    let phi = pcm.initial_phi(t_start, x0);
                    let h = pcm.enthalpy(t_start, phi);
                    rt.pcms.push(PcmNode { node: ni, m: mass, p: pcm, phi, h, phi0: phi, h0: h });
                    rt.pcm_groups.push(PcmGroup {
                        comp: name.clone(),
                        cells: vec![rt.pcms.len() - 1],
                        slab: false,
                        ends: [None, None],
                        area: 0.0,
                        dx: 0.0,
                    });
                    let pcm_cap = rt.nodes[ni].c;
                    rt.masses.push(MassRec::new(name.clone(), ni, pcm_cap));
                }
            }
            "th_delphi" => {
                let comp_id = c.id;
                let mut delphi_masses: Vec<(String, usize)> = Vec::new();
                let _ = crate::delphi_dc::stamp_delphi_into_thermal_net(
                    &p,
                    |port, add_cap, t0| match end(comp_id, port) {
                        End::Node(i) => {
                            rt.nodes[i].c += add_cap.max(0.0);
                            if rt.nodes[i].t.is_nan() {
                                rt.nodes[i].t = t0;
                            }
                            Ok(End::Node(i))
                        }
                        End::Surf(si) => {
                            if add_cap > 0.0 && port == "junction" {
                                return Err(ctx("junction port cannot attach directly to an FE surface".into()));
                            }
                            Ok(End::Surf(si))
                        }
                        End::Free => {
                            rt.nodes.push(Node { t: t0, c: add_cap.max(0.0), fixed: None });
                            Ok(End::Node(rt.nodes.len() - 1))
                        }
                    },
                    |label, a, b, g| {
                        let mut fns = [-1, -1];
                        let mut fn_debt = [-1, -1];
                        let both_surf = matches!((a, b), (End::Surf(_), End::Surf(_)));
                        for (k, e) in [a, b].iter().enumerate() {
                            if let End::Surf(si) = *e {
                                let area = rt.surfs[si].area;
                                let fid = settable(cx, 293.15)?;
                                face_load(cx, si, 3, g / area, fid)?;
                                fns[k] = fid;
                                if both_surf {
                                    let fd = settable(cx, 0.0)?;
                                    face_load(cx, si, 2, 0.0, fd)?;
                                    fn_debt[k] = fd;
                                }
                            }
                        }
                        rt.links.push(Link {
                            comp: label,
                            kind: "th_conduction",
                            path: Path::Lin(g),
                            a,
                            b,
                            free: FnSpec::Const { v: 293.15 },
                            fn_a: fns[0],
                            fn_b: fns[1],
                            fn_debt,
                            q: 0.0,
                            e: 0.0,
                            rad: false,
                            speed: FnSpec::Const { v: 1.0 },
                            lpm: 0.0,
                            heat: 0.0,
                            leader: String::new(),
                            env: [0.0; 2],
                            debt: [0.0; 2],
                        });
                        Ok(())
                    },
                    |comp_name, j_end, p_diss| {
                        if let End::Node(ji) = j_end {
                            delphi_masses.push((comp_name.clone(), ji));
                        }
                        rt.sources.push(Source { comp: comp_name, at: j_end, p: p_diss, fn_q: -1, q: 0.0, rx: None });
                        Ok(())
                    },
                )?;
                for (comp_name, ji) in delphi_masses {
                    let jcap = rt.nodes[ji].c;
                    rt.masses.push(MassRec::new(comp_name, ji, jcap));
                }
            }
            "th_s2s_enclosure" => {
                let comp_id = c.id;
                let _ = crate::radiation::stamp_s2s_into_thermal_net(
                    &p,
                    |port, label, cap, t0| match end(comp_id, port) {
                        End::Node(i) => {
                            rt.nodes[i].c += cap.max(0.0);
                            if rt.nodes[i].t.is_nan() {
                                rt.nodes[i].t = t0;
                            }
                            rt.masses.push(MassRec::new(label.to_string(), i, cap));
                            Ok(End::Node(i))
                        }
                        End::Surf(si) => Ok(End::Surf(si)),
                        End::Free => {
                            rt.nodes.push(Node { t: t0, c: cap.max(0.0), fixed: None });
                            let i = rt.nodes.len() - 1;
                            rt.masses.push(MassRec::new(label.to_string(), i, cap));
                            Ok(End::Node(i))
                        }
                    },
                    |label, a, b, k, t_env| {
                        // Q = k (T_a^4 - T_b^4) [W], k = K_ij sigma [W/K^4]; b = None: the black surroundings at t_env
                        let b_end = b.unwrap_or(End::Free);
                        let mut fns = [-1, -1];
                        let mut fn_debt = [-1, -1];
                        let both_surf = matches!((a, b_end), (End::Surf(_), End::Surf(_)));
                        for (j, e) in [a, b_end].iter().enumerate() {
                            if let End::Surf(si) = *e {
                                let area = rt.surfs[si].area;
                                let fid = settable(cx, t_env)?;
                                face_load(cx, si, 5, k / (SIGMA * area), fid)?;
                                fns[j] = fid;
                                if both_surf {
                                    let fd = settable(cx, 0.0)?;
                                    face_load(cx, si, 2, 0.0, fd)?;
                                    fn_debt[j] = fd;
                                }
                            }
                        }
                        rt.links.push(Link {
                            comp: label,
                            kind: "th_radiation",
                            path: Path::Rad(k),
                            a,
                            b: b_end,
                            free: FnSpec::Const { v: t_env },
                            fn_a: fns[0],
                            fn_b: fns[1],
                            fn_debt,
                            q: 0.0,
                            e: 0.0,
                            rad: true,
                            speed: FnSpec::Const { v: 1.0 },
                            lpm: 0.0,
                            heat: 0.0,
                            leader: String::new(),
                            env: [0.0; 2],
                            debt: [0.0; 2],
                        });
                        Ok(())
                    },
                    |label, at, p_solar| {
                        if let End::Surf(_) = at {
                            return Err(ctx("the solar load of an S2S enclosure cannot act on an FE surface: switch 'solar' off or wire the surface to a lumped Thermal Mass".into()));
                        }
                        rt.sources.push(Source { comp: label, at, p: p_solar, fn_q: -1, q: 0.0, rx: None });
                        Ok(())
                    },
                )?;
            }
            _ => {}
        }
    }
    // circuit components with a wired heat interface
    if let Some(crt) = circuit.as_mut() {
        let t_amb = crt.circuit.opts.t_amb;
        for c in project.components.iter().filter(|c| crate::circuit::is_circuit(&c.kind) && nets.wired(c.id, "heat")) {
            let at = end(c.id, "heat");
            let idx: Vec<usize> = crt
                .circuit
                .elems
                .iter()
                .enumerate()
                .filter(|(_, e)| e.comp == c.name && e.tag.is_empty())
                .map(|(i, _)| i)
                .collect();
            let Some(&elem) = idx.iter().find(|i| {
                eng::heat_of(&crt.circuit.elems[**i].kind).is_some()
                    || matches!(&crt.circuit.elems[**i].kind, eng::Kind::Sw(s) if s.ext_case)
            }) else {
                cx.log.push(format!(
                    "{}: the heat interface is wired, but this device model has no losses (ignored)",
                    c.name
                ));
                continue;
            };
            let (cap, t0) = match eng::heat_of(&crt.circuit.elems[elem].kind) {
                Some(h) => (h.c, h.t + K0),
                None => (0.0, t_amb + K0),
            };
            let mut fn_q = -1;
            match at {
                End::Node(i) => {
                    rt.nodes[i].c += cap;
                    if rt.nodes[i].t.is_nan() {
                        rt.nodes[i].t = t0;
                    }
                }
                End::Surf(si) => {
                    fn_q = settable(cx, 0.0)?;
                    face_load(cx, si, 2, 0.0, fn_q)?;
                }
                End::Free => continue,
            }
            rt.attach.push(Attach { elem, at, fn_q, p: 0.0, side: 0 });
        }
        // thermoelectric modules: Peltier and Joule heat into the hot and cold side nodes, the conduction
        // between the sides as a heat path
        for c in project.components.iter().filter(|c| c.kind == "el_peltier") {
            let Some(elem) =
                crt.circuit.elems.iter().position(|e| e.comp == c.name && matches!(e.kind, eng::Kind::Tec(_)))
            else {
                continue;
            };
            let eng::Kind::Tec(m) = &crt.circuit.elems[elem].kind else { continue };
            let k = m.k;
            let (h, cl) = (end(c.id, "hot"), end(c.id, "cold"));
            for (side, at) in [(1u8, h), (2u8, cl)] {
                let mut fn_q = -1;
                match at {
                    End::Node(i) => {
                        if rt.nodes[i].t.is_nan() {
                            rt.nodes[i].t = t_amb + K0;
                        }
                    }
                    End::Surf(si) => {
                        fn_q = settable(cx, 0.0)?;
                        face_load(cx, si, 2, 0.0, fn_q)?;
                    }
                    End::Free => continue,
                }
                rt.attach.push(Attach { elem, at, fn_q, p: 0.0, side });
            }
            // the conduction K·(T_h − T_c) of the module is not part of the heat it exchanges with the sides
            // (Tec::commit); a heat path carries it. An open side sits at the ambient temperature of the circuit
            // setup, so with one side open the path leads from the wired side to that ambient.
            if k > 0.0 && !(h == End::Free && cl == End::Free) {
                if h != End::Free && cl != End::Free && (matches!(h, End::Surf(_)) || matches!(cl, End::Surf(_))) {
                    return Err(format!(
                        "{}: wire the sides of a thermoelectric module to lumped nodes (Thermal Masses, or through a Conduction component to an FE surface)",
                        c.name
                    ));
                }
                // wired FE surface and open other side: convection-type face load with the ambient as fluid
                let mut fns = [-1, -1];
                for (j, e) in [h, cl].iter().enumerate() {
                    if let End::Surf(si) = *e {
                        let fid = settable(cx, t_amb + K0)?;
                        face_load(cx, si, 3, k / rt.surfs[si].area, fid)?;
                        fns[j] = fid;
                    }
                }
                rt.links.push(Link {
                    comp: c.name.clone(),
                    kind: "el_peltier",
                    path: Path::Lin(k),
                    a: h,
                    b: cl,
                    free: FnSpec::Const { v: t_amb + K0 },
                    fn_a: fns[0],
                    fn_b: fns[1],
                    fn_debt: [-1, -1],
                    q: 0.0,
                    e: 0.0,
                    rad: false,
                    speed: FnSpec::Const { v: 1.0 },
                    lpm: 0.0,
                    heat: 0.0,
                    leader: String::new(),
                    env: [0.0; 2],
                    debt: [0.0; 2],
                });
            }
        }
        for a in &rt.attach {
            let t = rt.temp(a.at, 0.0);
            let kind = &mut crt.circuit.elems[a.elem].kind;
            match a.side {
                0 => {
                    // placing the device on its node is not a switching operation of a thermostat
                    let ops = eng::heat_mut(kind).and_then(|h| h.hyst.as_ref().map(|y| y.ops));
                    eng::set_heat_temp(kind, t - K0);
                    if let Some(ops) = ops
                        && let Some(y) = eng::heat_mut(kind).and_then(|h| h.hyst.as_mut())
                    {
                        y.ops = ops;
                    }
                }
                s => eng::set_side_temp(kind, s == 1, t),
            }
        }
        // the circuit computed its first outputs (and its DC operating point) before the network's initial temperatures
        // were placed on the elements: refresh them, so that the first sample shows the node temperature
        if !rt.attach.is_empty() {
            if crt.circuit.opts.dc_init {
                crt.circuit.dc_op()?;
            } else {
                crt.circuit.collect();
            }
        }
    }
    // remaining nodes without an initial temperature: room temperature
    for n in rt.nodes.iter_mut() {
        if n.t.is_nan() {
            n.t = 293.15;
        }
    }
    for m in rt.masses.iter_mut() {
        let t_init = rt.nodes[m.node].t;
        m.t0 = t_init;
        m.t_min = t_init;
        m.t_max = t_init;
        m.seen = true;
    }
    // Build O(1) link -> heat pipe index lookup table once at setup.
    rt.rebuild_hp_index();
    // keep the Chrono clock running for a model without Chrono parts
    if circuit.is_none() && rt.pure {
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }
    rt.outputs();
    for (i, (c, n, u)) in rt.labels().into_iter().enumerate() {
        cx.ch(&c, &n, &u, Probe::Thermal(i));
    }
    cx.log.push(format!(
        "thermal network: {} node(s), {} FE surface(s), {} heat path(s), {} circuit component(s) on heat interfaces",
        rt.nodes.len(),
        rt.surfs.len(),
        rt.links.len(),
        rt.attach.len()
    ));
    Ok(Some(rt))
}

impl Surf {
    fn new(mp: i32, faces: Vec<(Vec<i32>, f64)>, area: f64) -> Self {
        let mut uniq_nodes: Vec<i32> = faces.iter().flat_map(|(ns, _)| ns.iter().copied()).collect();
        uniq_nodes.sort_unstable();
        uniq_nodes.dedup();
        let face_slots: Vec<(Vec<usize>, f64)> = faces
            .into_iter()
            .map(|(ns, a)| {
                let slots = ns.into_iter().map(|n| uniq_nodes.binary_search(&n).unwrap()).collect();
                (slots, a)
            })
            .collect();
        let temps_buf = vec![0.0; uniq_nodes.len()];
        Self {
            mp,
            uniq_nodes,
            face_slots,
            temps_buf,
            area,
            t: 293.15,
            t4: 293.15f64.powi(4),
            t_gain_acc: 0.0,
            t4_gain_acc: 0.0,
            gain_dt_acc: 0.0,
        }
    }

    #[inline]
    fn gain_t(&self) -> f64 {
        if self.gain_dt_acc > 0.0 { self.t_gain_acc / self.gain_dt_acc } else { self.t }
    }

    #[inline]
    fn gain_t4(&self) -> f64 {
        if self.gain_dt_acc > 0.0 { self.t4_gain_acc / self.gain_dt_acc } else { self.t4 }
    }

    /// Area-weighted mean temperature (and mean T⁴) of the painted faces from the FE part,
    /// reading only the deduplicated surface node temperatures via `mp_nodes_temp_subset`.
    fn refresh(&mut self, sim: &mut crate::chrono::Sim) {
        if self.uniq_nodes.is_empty() {
            return;
        }
        if sim.mp_nodes_temp_subset(self.mp, &self.uniq_nodes, &mut self.temps_buf) {
            self.read_subset();
        }
    }

    fn read_subset(&mut self) {
        let (mut st, mut st4, mut sa) = (0.0, 0.0, 0.0);
        for (slots, a) in &self.face_slots {
            let (mut m, mut m4, mut k) = (0.0, 0.0, 0.0);
            for &slot in slots {
                let t = self.temps_buf[slot];
                if t > 0.0 {
                    m += t;
                    m4 += t.powi(4);
                    k += 1.0;
                }
            }
            if k > 0.0 {
                st += a * m / k;
                st4 += a * m4 / k;
                sa += a;
            }
        }
        if sa > 0.0 {
            self.t = st / sa;
            self.t4 = st4 / sa;
        }
    }
}

impl Runtime {
    /// Attaches an external heat exchange (a CFD body) to the node of heat interface `interface` of component `comp`.
    /// None when the interface is not wired to the network.
    pub(crate) fn ext_attach(&mut self, comp: u32, interface: &str) -> Result<Option<usize>, String> {
        match self.ends.get(&(comp, interface.to_string())).copied() {
            None | Some(End::Free) => Ok(None),
            Some(End::Surf(_)) => Err("an external heat interface (CFD body, ROM) cannot be wired to a painted FE surface directly: connect it through a Conduction component or a Thermal Mass".into()),
            Some(e) => {
                self.ext.push(Ext {
                    at: e,
                    g: 0.0,
                    t_f: 293.15,
                    q: 0.0,
                    out: 0.0,
                    cross: vec![],
                    e_out_acc: 0.0,
                    e_dt_acc: 0.0,
                    e_steps: 0,
                    e_cum: 0.0,
                    t_cum: 0.0,
                });
                Ok(Some(self.ext.len() - 1))
            }
        }
    }

    /// Drains newly converted decomposition vent gas mass from every `th_reaction` with
    /// `vent_gas_yield > 0` over a macro step `dt` [s], returning `(comp_id, mdot [kg/s], t_vent [K])`.
    /// Computing `Δm = Y_vent · (x − vent_x_handed)` and advancing `vent_x_handed = x` guarantees
    /// exact telescoping mass conservation $\sum \Delta m = Y_{\text{vent}} (X(t) - X(0))$ even
    /// across adaptive thermal substep rejections and retries.
    pub fn take_reaction_vents(&mut self, dt: f64) -> Vec<(u32, f64, f64)> {
        let mut out = Vec::new();
        let inv_dt = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        for s in &mut self.sources {
            if let Some(rx) = s.rx.as_mut()
                && rx.vent_gas_yield > 0.0
            {
                let dx = (rx.x - rx.vent_x_handed).max(0.0);
                rx.vent_x_handed = rx.x;
                let dm = rx.vent_gas_yield * dx;
                out.push((rx.comp_id, dm * inv_dt, rx.vent_temp));
            }
        }
        out
    }

    /// True if any `th_reaction` in the network vents decomposition gas (`vent_gas_yield > 0`).
    pub fn has_reaction_vents(&self) -> bool {
        self.sources.iter().any(|s| s.rx.as_ref().is_some_and(|rx| rx.vent_gas_yield > 0.0))
    }

    /// Sets the heat exchange of an external coupling for the next step: heat leaving the node = g·(T − t_f) + q.
    pub fn ext_set(&mut self, i: usize, g: f64, t_f: f64, q: f64) {
        if let Some(e) = self.ext.get_mut(i) {
            e.g = g.max(0.0);
            e.t_f = t_f;
            e.q = q;
        }
    }

    /// Implicit cross-coupling of external exchange `i` for the next step: the heat leaving its node gains
    /// Σ g·T_j over the nodes of the exchanges `j` (a reduced model's admittance matrix; g may be negative).
    pub fn ext_set_cross(&mut self, i: usize, cross: &[(usize, f64)]) {
        if let Some(e) = self.ext.get_mut(i) {
            e.cross.clear();
            e.cross.extend_from_slice(cross);
        }
    }

    /// Imposes an input of a component of the network (control blocks): the heat flow 'P' of a Heat Flow
    /// Source, the speed fraction 'speed' of a Coolant Flow (and the sections following it), the temperature
    /// 'T' of a Fixed Temperature, the film coefficient 'h' of a Convection between two lumped nodes (the
    /// conductance h·A). False when the component is not part of the network (or the convection acts on an
    /// FE surface, whose face load is fixed).
    pub fn set_input(&mut self, comp: &str, key: &str, v: f64) -> bool {
        if self.live_locked.contains(&(comp.to_string(), key.to_string())) {
            return true;
        }
        let f = FnSpec::Const { v };
        match key {
            "P" => self.sources.iter_mut().filter(|s| s.comp == comp && s.rx.is_none()).fold(false, |_, s| {
                s.p = f.clone();
                true
            }),
            "speed" => {
                let mut ok = false;
                for l in self.links.iter_mut().filter(|l| l.kind == "th_flow" && (l.comp == comp || l.leader == comp)) {
                    l.speed = f.clone();
                    ok = true;
                }
                ok
            }
            "h" => {
                // film coefficient of a convection between lumped ends: the conductance follows h·A
                let mut ok = false;
                for (_, li, area) in self.conv.iter().filter(|c| c.0 == comp) {
                    self.links[*li].path = Path::Lin((v * area).max(0.0));
                    ok = true;
                }
                ok
            }
            "T" => {
                let Some(at) = self.fixed.iter().find(|x| x.comp == comp).map(|x| x.at) else { return false };
                if let End::Node(i) = at {
                    self.nodes[i].fixed = Some(f);
                }
                true
            }
            _ => false,
        }
    }

    /// Whether a component has a controllable input of `key` in the assembled thermal network.
    pub(crate) fn has_live_input(&self, comp: &str, key: &str) -> bool {
        match key {
            "P" => self.sources.iter().any(|s| s.comp == comp && s.rx.is_none()),
            "speed" => {
                self.links
                    .iter()
                    .any(|l| l.kind == "th_flow" && l.comp == comp && (l.leader.is_empty() || l.leader == comp))
                    && !self.pumps.iter().any(|p| p.comp == comp)
            }
            "T" => self.fixed.iter().any(|x| x.comp == comp && matches!(x.at, End::Node(_))),
            "h" => self.conv.iter().any(|c| c.0 == comp),
            _ => false,
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a lumped thermal network element.
    pub fn set_live(&mut self, comp: &str, key: &str, val: Option<f64>) {
        let lk = (comp.to_string(), key.to_string());
        match key {
            "P" => {
                for s in self.sources.iter_mut().filter(|s| s.comp == comp && s.rx.is_none()) {
                    match val {
                        Some(v) => {
                            self.saved_fn.entry(lk.clone()).or_insert_with(|| s.p.clone());
                            s.p = FnSpec::Const { v };
                            self.live_locked.insert(lk.clone());
                        }
                        None => {
                            self.live_locked.remove(&lk);
                            if let Some(orig) = self.saved_fn.remove(&lk) {
                                s.p = orig;
                            }
                        }
                    }
                }
            }
            "speed" => {
                let mut saved_now = false;
                for l in self.links.iter_mut().filter(|l| l.kind == "th_flow" && (l.comp == comp || l.leader == comp)) {
                    match val {
                        Some(v) => {
                            if !saved_now {
                                self.saved_fn.entry(lk.clone()).or_insert_with(|| l.speed.clone());
                                saved_now = true;
                            }
                            l.speed = FnSpec::Const { v: v.clamp(-1.0, 1.0) };
                            self.live_locked.insert(lk.clone());
                        }
                        None => {
                            self.live_locked.remove(&lk);
                            if let Some(orig) = self.saved_fn.get(&lk).cloned() {
                                l.speed = orig;
                            }
                        }
                    }
                }
                if val.is_none() {
                    self.saved_fn.remove(&lk);
                }
            }
            "T" => {
                let Some(at) = self.fixed.iter().find(|x| x.comp == comp).map(|x| x.at) else { return };
                if let End::Node(i) = at {
                    match val {
                        Some(v) => {
                            if let Some(orig) = self.nodes[i].fixed.clone() {
                                self.saved_fn.entry(lk.clone()).or_insert(orig);
                            }
                            self.nodes[i].fixed = Some(FnSpec::Const { v: v.max(1.0) });
                            self.live_locked.insert(lk);
                        }
                        None => {
                            self.live_locked.remove(&lk);
                            if let Some(orig) = self.saved_fn.remove(&lk) {
                                self.nodes[i].fixed = Some(orig);
                            }
                        }
                    }
                }
            }
            "h" => {
                for (_, li, area) in self.conv.iter().filter(|c| c.0 == comp) {
                    match val {
                        Some(v) => {
                            if let Path::Lin(g) = self.links[*li].path {
                                self.saved_h
                                    .entry(comp.to_string())
                                    .or_insert_with(|| if *area > 0.0 { g / area } else { 0.0 });
                            }
                            self.links[*li].path = Path::Lin((v * area).max(0.0));
                            self.live_locked.insert(lk.clone());
                        }
                        None => {
                            self.live_locked.remove(&lk);
                            if let Some(&h0) = self.saved_h.get(comp) {
                                self.links[*li].path = Path::Lin((h0 * area).max(0.0));
                            }
                        }
                    }
                }
                if val.is_none() {
                    self.saved_h.remove(comp);
                }
            }
            _ => {}
        }
    }

    /// Temperature [K] of the node of an external coupling.
    pub fn ext_temp(&self, i: usize) -> f64 {
        self.ext.get(i).map(|e| self.temp(e.at, self.t)).unwrap_or(293.15)
    }

    /// Heat capacity [J/K] of the node of an external coupling (infinite for a node at a fixed temperature, 0 without a
    /// node).
    pub fn ext_capacity(&self, i: usize) -> f64 {
        match self.ext.get(i).map(|e| e.at) {
            Some(End::Node(n)) if self.nodes[n].fixed.is_none() => {
                self.nodes[n].c + self.pcms.iter().filter(|p| p.node == n).map(|p| p.m * p.p.cp_s).sum::<f64>() + C_MIN
            }
            Some(End::Node(_)) => f64::INFINITY,
            _ => 0.0,
        }
    }

    /// Time-averaged heat flow [W] that left the node of an external coupling over the last thermal macro step
    /// (identical to the single-step value when the thermal network took one step).
    pub fn ext_heat(&self, i: usize) -> f64 {
        self.ext
            .get(i)
            .map(|e| if e.e_steps > 1 && e.e_dt_acc > 0.0 { e.e_out_acc / e.e_dt_acc } else { e.out })
            .unwrap_or(0.0)
    }

    /// Cumulative energy [J] removed from the node of external coupling `i`, total elapsed thermal time [s],
    /// and duration [s] of the most recent thermal macro step.
    pub fn ext_energy(&self, i: usize) -> (f64, f64, f64) {
        self.ext.get(i).map(|e| (e.e_cum, e.t_cum, e.e_dt_acc)).unwrap_or((0.0, 0.0, 0.0))
    }

    /// Temperature [K] at an end (open ends: the function of the given link, room temperature here).
    pub(crate) fn temp(&self, e: End, _t: f64) -> f64 {
        match e {
            End::Node(i) => self.nodes[i].t,
            End::Surf(s) => self.surfs[s].t,
            End::Free => 293.15,
        }
    }

    fn end_temp(&self, l: &Link, e: End, t: f64) -> f64 {
        match e {
            End::Free => l.free.eval(t),
            _ => self.temp(e, t),
        }
    }

    /// T⁴ seen at an end (FE surfaces: the mean of T⁴ over the faces).
    fn end_t4(&self, l: &Link, e: End, t: f64) -> f64 {
        match e {
            End::Surf(s) => self.surfs[s].t4,
            _ => self.end_temp(l, e, t).powi(4),
        }
    }

    /// Before the Chrono step from `t`: circuit losses of the step just computed, FE face loads.
    ///
    /// Coupling with the FE parts (staggered, one exchange per step): the Chrono face loads on a painted surface
    /// are Robin conditions q = h·(T_surf − T_env) with h = G/A (ChLoaderHeatConvection; ChLoaderHeatRadiation
    /// for a radiation path), integrated implicitly with the FE temperature (the loads provide their Jacobian),
    /// so the FE step is stable for any step length. The fluid / environment temperature T_env is that of the
    /// other end of the path at the start of the step; the energy the FE surface then gains beyond what the
    /// network gives up (the network end moves during the step) is a debt that the node settles in the next
    /// step (see [`Runtime::after`]). Heat sources and circuit losses are prescribed fluxes P/A over the step;
    /// an exothermic reaction on a surface is advanced here, over this step, not in the network step.
    pub fn before(&mut self, sim: &mut crate::chrono::Sim, circuit: Option<&mut Circuit>, t: f64, dt: f64) {
        // Reset per-macro-step FE surface substep accumulators and external-coupling energy accumulators.
        for s in self.surfs.iter_mut() {
            s.t_gain_acc = 0.0;
            s.t4_gain_acc = 0.0;
            s.gain_dt_acc = 0.0;
        }
        for e in self.ext.iter_mut() {
            e.e_out_acc = 0.0;
            e.e_dt_acc = 0.0;
            e.e_steps = 0;
        }
        // shaft-driven pumps: signed flow from the shaft speed (negative reverses 'out' -> 'in'),
        // load torque opposes the rotation and shaft power follows |omega / w_r|^3 (held over the step)
        for k in 0..self.pumps.len() {
            let pm = &mut self.pumps[k];
            let w = sim.shaft_get(pm.shaft)[1];
            let s_signed = w / pm.w_r;
            let s = s_signed.abs();
            pm.omega = w;
            pm.power = pm.p_r * s * s * s;
            pm.torque = -w.signum() * pm.p_r * s * s / pm.w_r;
            sim.shaft_torque_set(pm.item, pm.torque);
            let (li, name, heat) = (pm.link, pm.comp.clone(), pm.frac * pm.power);
            self.links[li].speed = FnSpec::Const { v: s_signed };
            self.links[li].heat = heat;
            for l in self.links.iter_mut().filter(|l| l.leader == name) {
                l.speed = FnSpec::Const { v: s_signed };
            }
        }
        if let Some(c) = circuit {
            for a in self.attach.iter_mut() {
                let e = match a.side {
                    0 => eng::take_heat(&mut c.elems[a.elem].kind),
                    s => eng::take_heat_side(&mut c.elems[a.elem].kind, s == 1),
                };
                a.p = e / dt.max(1e-300);
            }
        }
        for a in &self.attach {
            if let End::Surf(s) = a.at {
                sim.function_set_const(a.fn_q, a.p / self.surfs[s].area);
            }
        }
        for si in 0..self.sources.len() {
            let End::Surf(k) = self.sources[si].at else { continue };
            let q = if let Some(rx) = self.sources[si].rx.as_mut() {
                // temperature of the surface at the end of the step: linear extrapolation of the last two steps
                let t0 = self.surfs[k].t;
                let tp = if rx.t_prev.is_finite() && rx.dt_prev > 0.0 {
                    (t0 + (t0 - rx.t_prev) * dt / rx.dt_prev).clamp(0.5 * t0, 2.0 * t0)
                } else {
                    t0
                };
                let k0 = rx.k_at(t0);
                let q = rx.commit(tp, k0, Some(dt));
                rx.t_prev = t0;
                rx.dt_prev = dt;
                q
            } else {
                self.sources[si].p.eval(t + dt)
            };
            self.sources[si].q = q;
            sim.function_set_const(self.sources[si].fn_q, q / self.surfs[k].area);
        }
        for li in 0..self.links.len() {
            for k in 0..2 {
                let (fid, other) = if k == 0 {
                    (self.links[li].fn_a, self.links[li].b)
                } else {
                    (self.links[li].fn_b, self.links[li].a)
                };
                if fid < 0 {
                    continue;
                }
                let l = &self.links[li];
                // When a lumped node feeds a Chrono FE surface, use a clamped linear midpoint
                // predictor T_node(t0) + 0.5 * (T_node(t0) - T_node_prev) * (dt / dt_prev) to
                // cut O(dt) staggered lag; fall back to T_node(t0) on startup or missing history.
                // `l.env[k]` records the exact value sent to Chrono so `step_debt = (gain - into) * dt`
                // stays strictly energy-conservative.
                let v = match other {
                    End::Node(j) => {
                        if let Some(ref f) = self.nodes[j].fixed {
                            let tv = f.eval(t + 0.5 * dt);
                            if l.rad { tv.max(0.0) } else { tv }
                        } else {
                            let t0 = self.nodes[j].t;
                            let t_prev = self.node_t_prev.get(j).copied().unwrap_or(f64::NAN);
                            let g_eff = match l.path {
                                Path::Lin(g) | Path::Adv(g) => g.abs(),
                                Path::Rad(k) => (4.0 * k * t0.max(1.0).powi(3)).abs(),
                            };
                            let stable = dt > 0.0 && self.nodes[j].c > 4.0 * g_eff * dt;
                            if stable && self.node_dt_prev > 0.0 && t_prev.is_finite() && t0.is_finite() {
                                let ratio = (dt / self.node_dt_prev).clamp(0.0, 2.0);
                                let raw_delta = 0.5 * (t0 - t_prev) * ratio;
                                let max_step = (0.1 * t0.abs()).max(1.0);
                                (t0 + raw_delta.clamp(-max_step, max_step)).max(1.0)
                            } else {
                                t0
                            }
                        }
                    }
                    _ if l.rad => self.end_t4(l, other, t).max(0.0).powf(0.25),
                    _ => self.end_temp(l, other, t),
                };
                sim.function_set_const(fid, v);
                self.links[li].env[k] = v;
            }
            // Repay previous step's FE-to-FE staggered energy debts onto the opposite FE surface
            // as a uniform Neumann heat flux q_debt = -debt[1 - k] / (A_k * dt).
            // Telescoping energy balance: sum(E_a + E_b) = debt_a[N-1] + debt_b[N-1] for both
            // conduction and T^4 radiation links.
            for k in 0..2 {
                let fd = self.links[li].fn_debt[k];
                if fd < 0 {
                    continue;
                }
                let end_k = if k == 0 { self.links[li].a } else { self.links[li].b };
                if let End::Surf(si) = end_k {
                    let area = self.surfs[si].area;
                    let q_flux = if dt > 0.0 && area > 0.0 { -self.links[li].debt[1 - k] / (area * dt) } else { 0.0 };
                    sim.function_set_const(fd, q_flux);
                    self.links[li].debt[1 - k] = 0.0;
                }
            }
        }
        if self.node_t_prev.len() != self.nodes.len() {
            self.node_t_prev.resize(self.nodes.len(), f64::NAN);
        }
        for (prev, nd) in self.node_t_prev.iter_mut().zip(&self.nodes) {
            *prev = nd.t;
        }
        self.node_dt_prev = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    }

    /// Reads area-weighted mean temperatures `T` and `T⁴` of all painted FE surfaces from Chrono
    /// (querying only the coupled surface node subset via `mp_nodes_temp_subset`), plus heat-flow
    /// monitors for fixed-temperature boundaries wired directly to FE surfaces.
    /// Records FE surface temperatures after each Chrono substep of length `h` so Robin-load
    /// energy debt uses the exact substep-integrated surface temperature across multi-substep
    /// (adaptive or multi-rate) Chrono advances.
    pub fn record_fe_substep(&mut self, sim: &mut crate::chrono::Sim, h: f64) {
        if self.surfs.is_empty() || !(h > 0.0) {
            return;
        }
        for s in self.surfs.iter_mut() {
            s.refresh(sim);
            s.t_gain_acc += s.t * h;
            s.t4_gain_acc += s.t4 * h;
            s.gain_dt_acc += h;
        }
    }

    fn read_surfs(&mut self, sim: &mut crate::chrono::Sim) {
        if self.surfs.is_empty() {
            return;
        }
        for s in self.surfs.iter_mut() {
            s.refresh(sim);
        }
        for f in self.fixed.iter_mut() {
            if f.mon >= 0 {
                f.surf_q = sim.monitor_get(f.mon).first().copied().unwrap_or(0.0);
            }
        }
        self.surfs_sim_time = sim.time();
    }

    /// Updates heat flow absorbed (`f.q`, "heat flow out") for Fixed Temperatures wired directly
    /// to an FE surface (`End::Surf`), combining the Chrono internal conduction monitor (`-f.surf_q`,
    /// heat leaving the FE part into the boundary) with any links, sources, attached circuit losses,
    /// or external exchanges sharing that surface net.
    fn update_surf_fixed_flows(&mut self) {
        for f in self.fixed.iter_mut() {
            let End::Surf(si) = f.at else { continue };
            let mut q = -f.surf_q;
            for l in &self.links {
                if l.b == End::Surf(si) {
                    q += l.q;
                }
                if l.a == End::Surf(si) {
                    q -= l.q;
                }
            }
            for s in &self.sources {
                if s.at == End::Surf(si) {
                    q += s.q;
                }
            }
            for a in &self.attach {
                if a.at == End::Surf(si) {
                    q += a.p;
                }
            }
            for e in &self.ext {
                if e.at == End::Surf(si) {
                    q -= e.out;
                }
            }
            f.q = q;
        }
    }

    /// Wave B phase 1 (pre-Chrono gather): snapshots shaft-pump speeds, circuit device energy losses
    /// (`attach`), FE surface fluxes/Robin loads, and (when FE surfaces exist) pre-step FE surface
    /// temperatures (`surfs`) into the thermal runtime so [`Runtime::solve_isolated`] needs zero
    /// Chrono or Circuit borrows.
    pub fn prepare_wave_b(&mut self, sim: &mut crate::chrono::Sim, circuit: Option<&mut Circuit>, t0: f64, dt: f64) {
        self.before(sim, circuit, t0, dt);
        if !self.surfs.is_empty() && self.surfs_sim_time != sim.time() {
            self.read_surfs(sim);
        }
    }

    /// Wave B phase 2 (isolated pure-Rust solve): advances the lumped thermal network over `dt` to
    /// `t1` with zero Chrono or Circuit borrows, suitable for parallel Wave B execution alongside
    /// `chrono_step_with`.
    ///
    /// * `adaptive = None`: fixed Backward Euler step with automatic binary-halved substep fallback
    ///   on stiff nonlinear folds (`returns (1, dt, dt)`).
    /// * `adaptive = Some((dt_tol, h_cur))`: Söderlind H211b adaptive substepping over `dt`
    ///   (`returns (substeps, min_h, max_h)`).
    pub fn solve_isolated(
        &mut self,
        t1: f64,
        dt: f64,
        adaptive: Option<(f64, &mut f64)>,
        collect_outputs: bool,
    ) -> Result<(u64, f64, f64), String> {
        let stats = if let Some((dt_tol, h_cur)) = adaptive {
            // Align starting clock with t1 - dt so time-dependent sources evaluate on [t1 - dt, t1].
            self.t = t1 - dt;
            let (mut hp, mut ep) = (self.h_prev, self.err_prev);
            let (substeps, min_h, max_h, new_debts) =
                self.step_adaptive_core(dt, dt_tol, h_cur, &mut hp, &mut ep, true)?;
            self.h_prev = hp;
            self.err_prev = ep;
            self.t = t1;
            let mut bond_err = 0.0;
            let mut bond_scale = 0.0;
            for (l, (d, s)) in self.links.iter_mut().zip(new_debts) {
                l.debt = d;
                l.e += -d[0] + d[1];
                bond_err += d[0].abs() + d[1].abs();
                bond_scale += s[0] + s[1];
            }
            for a in &self.attach {
                bond_scale += a.p.abs() * dt;
            }
            for e in &self.ext {
                bond_scale += if e.e_steps > 0 { e.e_out_acc.abs() } else { e.out.abs() * dt };
            }
            self.last_bond_err = bond_err;
            self.last_bond_scale = bond_scale;
            (substeps, min_h, max_h)
        } else {
            let saved_debt: Vec<[f64; 2]> =
                if !self.surfs.is_empty() { self.links.iter().map(|l| l.debt).collect() } else { Vec::new() };
            match self.solve(t1, Some(dt)) {
                Ok(()) => {
                    self.t = t1;
                    for e in self.ext.iter_mut() {
                        let de = e.out * dt;
                        e.e_out_acc += de;
                        e.e_dt_acc += dt;
                        e.e_steps += 1;
                        e.e_cum += de;
                        e.t_cum += dt;
                    }
                    let mut bond_err = 0.0;
                    let mut bond_scale = 0.0;
                    for l in self.links.iter_mut() {
                        let mut step_debt = [0.0; 2];
                        for k in 0..2 {
                            let (fid, e) = if k == 0 { (l.fn_a, l.a) } else { (l.fn_b, l.b) };
                            let End::Surf(si) = e else { continue };
                            if fid < 0 {
                                continue;
                            }
                            let gain = match l.path {
                                Path::Lin(g) => g * (l.env[k] - self.surfs[si].gain_t()),
                                Path::Rad(kr) => kr * (l.env[k].powi(4) - self.surfs[si].gain_t4()),
                                Path::Adv(_) => 0.0,
                            };
                            let into = if k == 0 { -l.q } else { l.q };
                            let de = (gain - into) * dt;
                            step_debt[k] = de;
                            bond_err += de.abs();
                            bond_scale += 0.5 * (gain.abs() + into.abs()) * dt;
                        }
                        l.debt = step_debt;
                        // Include staggered FE Robin-load energy debt so `l.e` ("heat transferred")
                        // closes the exact energy exchanged between both ends of the link.
                        l.e += l.q * dt - step_debt[0] + step_debt[1];
                    }
                    for a in &self.attach {
                        bond_scale += a.p.abs() * dt;
                    }
                    for e in &self.ext {
                        bond_scale += e.out.abs() * dt;
                    }
                    self.last_bond_err = bond_err;
                    self.last_bond_scale = bond_scale;
                }
                Err(err) if dt > 1e-6 && !err.contains("reaches ") => {
                    // Non-convergence on a stiff nonlinear step (e.g. Arrhenius runaway S-curve fold):
                    // restore pre-step FE debts and advance [t1 - dt, t1] via internal binary-halved substeps.
                    self.after_substep_fallback(t1, dt, &saved_debt)?;
                }
                Err(err) => return Err(err),
            }
            (1, dt, dt)
        };
        if collect_outputs {
            self.outputs();
        } else {
            self.outputs_dirty = true;
        }
        Ok(stats)
    }

    /// Wave B phase 3 (post-join deterministic scatter): writes updated node temperatures back to
    /// attached circuit devices (`attach`), and when FE thermal surfaces (`surfs`) ran concurrently
    /// with Chrono, reads post-Chrono surface temperatures and reconciles exact Robin energy debt.
    pub fn scatter_wave_b(
        &mut self,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&mut Circuit>,
        dt: f64,
        collect_outputs: bool,
    ) {
        if !self.surfs.is_empty() {
            self.read_surfs(sim);
            let mut bond_err = 0.0;
            let mut bond_scale = 0.0;
            for li in 0..self.links.len() {
                let old_q = self.links[li].q;
                let old_debt = self.links[li].debt;
                if matches!((self.links[li].a, self.links[li].b), (End::Surf(_), End::Surf(_))) {
                    let t = self.t;
                    let new_q = {
                        let l = &self.links[li];
                        match l.path {
                            Path::Lin(g) => g * (self.end_temp(l, l.a, t) - self.end_temp(l, l.b, t)),
                            Path::Rad(kr) => kr * (self.end_t4(l, l.a, t) - self.end_t4(l, l.b, t)),
                            Path::Adv(_) => l.q,
                        }
                    };
                    self.links[li].q = new_q;
                }
                let l = &mut self.links[li];
                let mut new_debt = [0.0; 2];
                for k in 0..2 {
                    let (fid, e) = if k == 0 { (l.fn_a, l.a) } else { (l.fn_b, l.b) };
                    let End::Surf(si) = e else { continue };
                    if fid < 0 {
                        continue;
                    }
                    let gain = match l.path {
                        Path::Lin(g) => g * (l.env[k] - self.surfs[si].gain_t()),
                        Path::Rad(kr) => kr * (l.env[k].powi(4) - self.surfs[si].gain_t4()),
                        Path::Adv(_) => 0.0,
                    };
                    let into = if k == 0 { -l.q } else { l.q };
                    let de = (gain - into) * dt;
                    new_debt[k] = de;
                    bond_err += de.abs();
                    bond_scale += 0.5 * (gain.abs() + into.abs()) * dt;
                }
                l.debt = new_debt;
                l.e += (l.q - old_q) * dt - (new_debt[0] - old_debt[0]) + (new_debt[1] - old_debt[1]);
            }
            self.update_surf_fixed_flows();
            for a in &self.attach {
                bond_scale += a.p.abs() * dt;
            }
            for e in &self.ext {
                bond_scale += if e.e_steps > 0 { e.e_out_acc.abs() } else { e.out.abs() * dt };
            }
            self.last_bond_err = bond_err;
            self.last_bond_scale = bond_scale;
            if collect_outputs {
                self.outputs();
            } else {
                self.outputs_dirty = true;
            }
        }
        if let Some(c) = circuit {
            self.push_temps(c);
        }
    }

    /// After the Chrono step to `t1`: FE surface temperatures, network step, circuit temperatures.
    ///
    /// The network is advanced with the FE surface temperatures at the end of the step (implicit). The energy
    /// the FE surface gained through its Robin load, h·A·(T_env − T_surf(t1)), differs from what the path
    /// carries out of the node, G·(T_node(t1) − T_surf(t1)), by G·(T_env − T_node(t1)): that difference is
    /// kept as a debt per path end and taken from the node (as an extra heat flow) in the next step, so the
    /// energy of the network and the FE parts is conserved up to the debt still open (one step's worth, which
    /// does not accumulate).
    pub fn after(
        &mut self,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&mut Circuit>,
        t1: f64,
        dt: f64,
    ) -> Result<(), String> {
        self.after_ex(sim, circuit, t1, dt, true)
    }

    /// Like [`Runtime::after`], optionally deferring [`Runtime::outputs`] when `collect_outputs`
    /// is `false` (preserving all physics updates, FE surface debts, and circuit temperature pushes
    /// identically; call [`Runtime::flush_outputs`] before reading [`Runtime::out`]).
    pub fn after_ex(
        &mut self,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&mut Circuit>,
        t1: f64,
        dt: f64,
        collect_outputs: bool,
    ) -> Result<(), String> {
        self.read_surfs(sim);
        self.solve_isolated(t1, dt, None, collect_outputs)?;
        if let Some(c) = circuit {
            self.push_temps(c);
        }
        Ok(())
    }

    /// Internal binary-halved substepping fallback for `after` when a single nonlinear Backward Euler
    /// step fails to converge (e.g. crossing a stiff Arrhenius ignition fold). Preserves exact energy
    /// conservation across links, FE surface Robin debts, and external coupling accumulators.
    fn after_substep_fallback(&mut self, t1: f64, dt: f64, saved_debt: &[[f64; 2]]) -> Result<(), String> {
        let has_fe = !saved_debt.is_empty();
        let mut accum_debt = vec![([0.0f64; 2], [0.0f64; 2]); self.links.len()];
        let t_start = t1 - dt;
        let mut t_cur = t_start;
        let mut h = 0.5 * dt;
        let h_min = (dt / 1024.0).max(1e-9);
        let mut substeps = 0usize;
        while t_cur < t1 - 1e-12 * dt && substeps < 4096 {
            let rem = (t1 - t_cur).max(0.0);
            if rem <= 1e-15 {
                break;
            }
            let mut h_try = h.min(rem);
            if rem - h_try > 1e-15 && rem - h_try < 0.25 * h_try {
                h_try = 0.5 * rem;
            }
            loop {
                if has_fe {
                    let frac = h_try / dt;
                    for (l, cd) in self.links.iter_mut().zip(saved_debt) {
                        l.debt = [cd[0] * frac, cd[1] * frac];
                    }
                } else {
                    for l in self.links.iter_mut() {
                        l.debt = [0.0; 2];
                    }
                }
                let t_next = (t_cur + h_try).min(t1);
                match self.solve(t_next, Some(h_try)) {
                    Ok(()) => {
                        t_cur = t_next;
                        self.t = t_cur;
                        for l in self.links.iter_mut() {
                            l.e += l.q * h_try;
                        }
                        for e in self.ext.iter_mut() {
                            let de = e.out * h_try;
                            e.e_out_acc += de;
                            e.e_dt_acc += h_try;
                            e.e_steps += 1;
                            e.e_cum += de;
                            e.t_cum += h_try;
                        }
                        if has_fe {
                            for (li, l) in self.links.iter().enumerate() {
                                for k in 0..2 {
                                    let (fid, e) = if k == 0 { (l.fn_a, l.a) } else { (l.fn_b, l.b) };
                                    let End::Surf(si) = e else { continue };
                                    if fid < 0 {
                                        continue;
                                    }
                                    let gain = match l.path {
                                        Path::Lin(g) => g * (l.env[k] - self.surfs[si].gain_t()),
                                        Path::Rad(kr) => kr * (l.env[k].powi(4) - self.surfs[si].gain_t4()),
                                        Path::Adv(_) => 0.0,
                                    };
                                    let into = if k == 0 { -l.q } else { l.q };
                                    accum_debt[li].0[k] += (gain - into) * h_try;
                                    accum_debt[li].1[k] += 0.5 * (gain.abs() + into.abs()) * h_try;
                                }
                            }
                        }
                        substeps += 1;
                        h = (h_try * 1.5).min(dt);
                        break;
                    }
                    Err(e) if !e.contains("reaches ") && h_try > h_min * (1.0 + 1e-9) => {
                        h_try = (0.5 * h_try).max(h_min);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        if t_cur < t1 - 1e-9 * dt {
            return Err(format!(
                "the thermal network internal substepping did not reach t = {t1:.4} s within {substeps} substeps"
            ));
        }
        self.t = t1;
        let mut bond_err = 0.0;
        let mut bond_scale = 0.0;
        if has_fe {
            for (l, (d, s)) in self.links.iter_mut().zip(accum_debt) {
                l.debt = d;
                l.e += -d[0] + d[1];
                bond_err += d[0].abs() + d[1].abs();
                bond_scale += s[0] + s[1];
            }
        }
        for a in &self.attach {
            bond_scale += a.p.abs() * dt;
        }
        for e in &self.ext {
            bond_scale += if e.e_steps > 0 { e.e_out_acc.abs() } else { e.out.abs() * dt };
        }
        self.last_bond_err = bond_err;
        self.last_bond_scale = bond_scale;
        Ok(())
    }

    /// Power-bond interface energy discrepancy `(|ΔE_bond| [J], E_transfer [J])` of the most
    /// recent thermal step (Sadjina et al. 2017): measures the one-step Robin-load energy mismatch
    /// across painted FE surfaces relative to total thermal coupling energy exchanged.
    pub fn coupling_power_bond(&self) -> (f64, f64) {
        (self.last_bond_err, self.last_bond_scale)
    }

    /// Signed open unrepaid FE surface energy debt `Σ (debt[0] + debt[1])` [J] at the end of the
    /// most recent thermal step (positive when FE surfaces absorbed more energy than the lumped
    /// network gave up; repaid on the following step).
    pub fn open_fe_debt(&self) -> f64 {
        self.links.iter().map(|l| l.debt[0] + l.debt[1]).sum()
    }

    /// Advances the lumped thermal network over `dt_total` [s] with error-controlled adaptive
    /// substepping (Söderlind 2003 H211b digital filter + Arrhenius `|dT/dt|` and PCM mushy-zone
    /// guards).
    ///
    /// Governing step-size controller (Backward Euler, order `p = 1`, `beta1 = beta2 = 1/8`,
    /// `alpha2 = 1/4`):
    ///   `h_{n+1} = h_n * (dt_tol / e_n)^(1/8) * (dt_tol / e_{n-1})^(1/8) * (h_n / h_{n-1})^(-1/4)`
    /// where `e_n = max_i |T_new[i] - T_old[i]|` [K] and `dt_tol` [K] is the per-step temperature
    /// target. When any PCM cell sits in its mushy zone (`phi in (0.01, 0.99)`), the next step is
    /// additionally capped by `0.25 * dT_mushy / max(|dT/dt|, 1e-6)` [s]. If `e_n > 3 * dt_tol`
    /// (or Newton fails) and `h > h_floor`, the pre-substep state snapshot is restored and `h` is
    /// halved. Step sizes are clamped to `[min(1e-4, dt_total), dt_total]`.
    ///
    /// Returns `(substeps_taken, min_h [s], max_h [s])`.
    pub fn step_adaptive(
        &mut self,
        dt_total: f64,
        dt_tol: f64,
        h_cur: &mut f64,
        h_prev: &mut f64,
        err_prev: &mut f64,
    ) -> Result<(u64, f64, f64), String> {
        let (substeps, min_h, max_h, _) = self.step_adaptive_core(dt_total, dt_tol, h_cur, h_prev, err_prev, false)?;
        self.outputs();
        Ok((substeps, min_h, max_h))
    }

    /// Coupled adaptive thermal step after Chrono advances to `t1`: reads FE surface temperatures,
    /// runs [`Runtime::step_adaptive`] over `dt_total` while spreading any carried-over FE surface
    /// energy debt smoothly across the substeps (preserving exact energy conservation), updates FE
    /// surface debt and power-bond diagnostics, pushes node temperatures to the circuit, and
    /// refreshes output channels.
    pub fn after_adaptive(
        &mut self,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&mut Circuit>,
        t1: f64,
        dt_total: f64,
        dt_tol: f64,
        h_cur: &mut f64,
    ) -> Result<(u64, f64, f64), String> {
        self.after_adaptive_ex(sim, circuit, t1, dt_total, dt_tol, h_cur, true)
    }

    /// Like [`Runtime::after_adaptive`], optionally deferring [`Runtime::outputs`] when
    /// `collect_outputs` is `false` until [`Runtime::flush_outputs`] is called.
    pub fn after_adaptive_ex(
        &mut self,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&mut Circuit>,
        t1: f64,
        dt_total: f64,
        dt_tol: f64,
        h_cur: &mut f64,
        collect_outputs: bool,
    ) -> Result<(u64, f64, f64), String> {
        self.read_surfs(sim);
        let stats = self.solve_isolated(t1, dt_total, Some((dt_tol, h_cur)), collect_outputs)?;
        if let Some(c) = circuit {
            self.push_temps(c);
        }
        Ok(stats)
    }

    fn step_adaptive_core(
        &mut self,
        dt_total: f64,
        dt_tol: f64,
        h_cur: &mut f64,
        h_prev: &mut f64,
        err_prev: &mut f64,
        track_fe_debt: bool,
    ) -> Result<(u64, f64, f64, Vec<([f64; 2], [f64; 2])>), String> {
        if !(dt_total > 0.0 && dt_total.is_finite()) {
            return Ok((0, 0.0, 0.0, vec![([0.0; 2], [0.0; 2]); self.links.len()]));
        }
        for e in self.ext.iter_mut() {
            e.e_out_acc = 0.0;
            e.e_dt_acc = 0.0;
            e.e_steps = 0;
        }
        let tol = dt_tol.max(1e-3);
        let h_floor = 1e-4_f64.min(dt_total);
        if !(*h_cur > 0.0 && h_cur.is_finite()) {
            *h_cur = dt_total;
        }
        *h_cur = h_cur.clamp(h_floor, dt_total);
        if !(*h_prev > 0.0 && h_prev.is_finite()) {
            *h_prev = *h_cur;
        }
        if !(*err_prev > 0.0 && err_prev.is_finite()) {
            *err_prev = tol;
        }

        // Spread carried-over FE surface debts uniformly over dt_total so substepping does not
        // concentrate an entire macro-step debt into a short trial substep.
        let carried_debt: Vec<[f64; 2]> = if track_fe_debt {
            self.links
                .iter_mut()
                .map(|l| {
                    let d = l.debt;
                    l.debt = [0.0; 2];
                    d
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut accum_debt = vec![([0.0f64; 2], [0.0f64; 2]); self.links.len()];

        let t_start = self.t;
        let t_end = t_start + dt_total;
        let mut t_cur = t_start;
        let mut substeps: u64 = 0;
        let mut min_h = f64::INFINITY;
        let mut max_h = 0.0_f64;
        const MAX_SUBSTEPS: u64 = 100_000;
        const MAX_HALVINGS: u32 = 24;

        while t_cur < t_end - 1e-12 * dt_total && substeps < MAX_SUBSTEPS {
            let rem = (t_end - t_cur).max(0.0);
            if rem <= 1e-15 {
                break;
            }
            let h_wanted = (*h_cur).clamp(h_floor, dt_total);
            let mut h = if rem <= h_wanted * (1.0 + 1e-9) {
                rem
            } else if rem < 1.6 * h_wanted {
                (0.5 * rem).max(h_floor.min(rem))
            } else {
                h_wanted
            };
            let clipped_end = h < 0.999 * h_wanted;

            // Lightweight snapshot for exact rollback on step rejection.
            let snap_t: Vec<f64> = self.nodes.iter().map(|nd| nd.t).collect();
            let snap_pcms: Vec<(f64, f64)> = self.pcms.iter().map(|pc| (pc.phi, pc.h)).collect();
            let snap_rxs: Vec<Option<(f64, f64, f64, f64)>> = self
                .sources
                .iter()
                .map(|s| s.rx.as_ref().map(|rx| (rx.x, rx.rate, rx.vent_mdot, rx.vent_temp)))
                .collect();
            let snap_hps: Vec<(bool, f64)> = self.hp.iter().map(|hp| (hp.limited, hp.g_op)).collect();
            let snap_links: Vec<(Path, [f64; 2], f64, f64)> =
                self.links.iter().map(|l| (l.path, l.debt, l.q, l.e)).collect();
            let snap_masses: Vec<(f64, f64, f64, f64, f64, bool)> =
                self.masses.iter().map(|m| (m.t_min, m.t_max, m.t_int, m.t_elapsed, m.q_net, m.seen)).collect();

            let mut halvings = 0u32;
            let max_dt_step = loop {
                if track_fe_debt {
                    let frac = h / dt_total;
                    for (l, cd) in self.links.iter_mut().zip(&carried_debt) {
                        l.debt = [cd[0] * frac, cd[1] * frac];
                    }
                }
                let t_next = (t_cur + h).min(t_end);
                let solve_res = self.solve(t_next, Some(h));
                let mut reject = solve_res.is_err();
                let mut max_dt = 0.0_f64;
                if !reject {
                    for (nd, &t_old) in self.nodes.iter().zip(&snap_t) {
                        if nd.fixed.is_none() {
                            max_dt = max_dt.max((nd.t - t_old).abs());
                        }
                    }
                    if max_dt > 3.0 * tol {
                        reject = true;
                    }
                    // Guard against jumping across a narrow PCM mushy zone in one step.
                    if !reject {
                        for (pc, &(phi_old, _)) in self.pcms.iter().zip(&snap_pcms) {
                            let dt_pc = (self.nodes[pc.node].t - snap_t[pc.node]).abs();
                            let in_or_crossed = (pc.phi > 0.01 && pc.phi < 0.99)
                                || (phi_old > 0.01 && phi_old < 0.99)
                                || (phi_old <= 0.01 && pc.phi >= 0.99)
                                || (phi_old >= 0.99 && pc.phi <= 0.01);
                            if in_or_crossed && dt_pc > 0.75 * pc.p.dt_mushy.max(1e-6) {
                                reject = true;
                                break;
                            }
                        }
                    }
                }
                if reject && h > h_floor * (1.0 + 1e-9) && halvings < MAX_HALVINGS {
                    // Restore exact pre-substep state and halve step size.
                    for (nd, &t_old) in self.nodes.iter_mut().zip(&snap_t) {
                        nd.t = t_old;
                    }
                    for (pc, &(phi, h_val)) in self.pcms.iter_mut().zip(&snap_pcms) {
                        pc.phi = phi;
                        pc.h = h_val;
                    }
                    for (s, r_old) in self.sources.iter_mut().zip(&snap_rxs) {
                        if let (Some(rx), Some((x, rate, v_mdot, v_temp))) = (s.rx.as_mut(), *r_old) {
                            rx.x = x;
                            rx.rate = rate;
                            rx.vent_mdot = v_mdot;
                            rx.vent_temp = v_temp;
                        }
                    }
                    for (hp, &(lim, gop)) in self.hp.iter_mut().zip(&snap_hps) {
                        hp.limited = lim;
                        hp.g_op = gop;
                    }
                    for (l, &(path, debt, q, e)) in self.links.iter_mut().zip(&snap_links) {
                        l.path = path;
                        l.debt = debt;
                        l.q = q;
                        l.e = e;
                    }
                    for (m, &(t_min, t_max, t_int, t_elapsed, q_net, seen)) in
                        self.masses.iter_mut().zip(&snap_masses)
                    {
                        m.t_min = t_min;
                        m.t_max = t_max;
                        m.t_int = t_int;
                        m.t_elapsed = t_elapsed;
                        m.q_net = q_net;
                        m.seen = seen;
                    }
                    h = (0.5 * h).max(h_floor);
                    halvings += 1;
                    continue;
                }
                solve_res?;
                break max_dt;
            };

            // Commit accepted substep.
            t_cur = (t_cur + h).min(t_end);
            self.t = t_cur;
            for l in self.links.iter_mut() {
                l.e += l.q * h;
            }
            for e in self.ext.iter_mut() {
                let de = e.out * h;
                e.e_out_acc += de;
                e.e_dt_acc += h;
                e.e_steps += 1;
                e.e_cum += de;
                e.t_cum += h;
            }
            if track_fe_debt {
                for (li, l) in self.links.iter().enumerate() {
                    for k in 0..2 {
                        let (fid, e) = if k == 0 { (l.fn_a, l.a) } else { (l.fn_b, l.b) };
                        let End::Surf(si) = e else { continue };
                        if fid < 0 {
                            continue;
                        }
                        let gain = match l.path {
                            Path::Lin(g) => g * (l.env[k] - self.surfs[si].gain_t()),
                            Path::Rad(kr) => kr * (l.env[k].powi(4) - self.surfs[si].gain_t4()),
                            Path::Adv(_) => 0.0,
                        };
                        let into = if k == 0 { -l.q } else { l.q };
                        accum_debt[li].0[k] += (gain - into) * h;
                        accum_debt[li].1[k] += 0.5 * (gain.abs() + into.abs()) * h;
                    }
                }
            }
            substeps += 1;
            min_h = min_h.min(h);
            max_h = max_h.max(h);

            // Söderlind (2003) H211b step-size filter: beta1 = beta2 = 1/8, alpha2 = 1/4.
            let e_n = max_dt_step.max(1e-6 * tol);
            let e_prev = (*err_prev).max(1e-6 * tol);
            let r_n = (tol / e_n).clamp(1e-3, 1e3);
            let r_prev = (tol / e_prev).clamp(1e-3, 1e3);
            let h_ratio = (h / (*h_prev).max(1e-12)).clamp(0.1, 10.0);
            let fac = (r_n.powf(0.125) * r_prev.powf(0.125) * h_ratio.powf(-0.25)).clamp(0.25, 2.5);
            let mut h_next = h * fac;

            // PCM mushy-zone step cap: 0.25 * dT_mushy / max(|dT/dt|, 1e-6).
            for pc in &self.pcms {
                if pc.phi > 0.01 && pc.phi < 0.99 {
                    let rate = (self.nodes[pc.node].t - snap_t[pc.node]).abs() / h.max(1e-15);
                    let h_mushy = 0.25 * pc.p.dt_mushy.max(1e-6) / rate.max(1e-6);
                    h_next = h_next.min(h_mushy);
                }
            }
            h_next = h_next.clamp(h_floor, dt_total);

            if !clipped_end || h_next < *h_cur {
                *h_prev = h;
                *err_prev = e_n;
                *h_cur = h_next;
            }
        }
        if substeps == 0 {
            min_h = 0.0;
        }
        Ok((substeps, min_h, max_h, accum_debt))
    }

    /// Gives the circuit components on the network the temperatures of their nodes (°C for devices with a case /
    /// node temperature, K for the sides of a thermoelectric module). Idempotent.
    fn push_temps(&self, c: &mut Circuit) {
        for a in &self.attach {
            let t = self.temp(a.at, self.t);
            match a.side {
                0 => eng::set_heat_temp(&mut c.elems[a.elem].kind, t - K0),
                s => eng::set_side_temp(&mut c.elems[a.elem].kind, s == 1, t),
            }
        }
    }

    /// Builds the O(1) `hp_for_link` lookup table mapping link index `li` -> `Option<hp_idx>`.
    fn rebuild_hp_index(&mut self) {
        self.hp_for_link.clear();
        self.hp_for_link.resize(self.links.len(), None);
        for (hi, h) in self.hp.iter().enumerate() {
            if h.link < self.hp_for_link.len() {
                self.hp_for_link[h.link] = Some(hi);
            }
        }
    }

    #[inline]
    fn hp_of(&self, li: usize) -> Option<&HeatPipe> {
        if self.hp_for_link.len() == self.links.len() {
            self.hp_for_link[li].map(|hi| &self.hp[hi])
        } else {
            self.hp.iter().find(|h| h.link == li)
        }
    }

    /// Exact Jacobian `J_T = ∂F/∂T` of the step residual `F(T) = 0` evaluated at node temperatures `tt`.
    /// Differs from `assemble` in two respects required for exact adjoints:
    /// 1) columns corresponding to `fixed` Dirichlet nodes are stamped into unknown heat-balance rows so
    ///    `J_T^T lambda = ∇_T J` recovers exact fixed-temperature sensitivities `dJ/dT_fixed`, and
    /// 2) capillary-limited heat pipes use the tangent conductance `dg_eff` (0 on the flat `q_max` plateau).
    fn assemble_jacobian(&self, st: &Step, tt: &[f64]) -> (CircuitMatrix, Vec<f64>) {
        let n = self.nodes.len();
        let t1 = st.t1;
        let unknown = |i: usize| self.nodes[i].fixed.is_none();
        let thresh =
            if self.scratch.sparse_threshold == 0 { THERMAL_SPARSE_THRESHOLD } else { self.scratch.sparse_threshold };
        let mut a = CircuitMatrix::with_threshold(n, thresh);
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            if !unknown(i) {
                a.add(i, i, 1.0);
                rhs[i] = tt[i];
                continue;
            }
            let c = self.nodes[i].c + C_MIN;
            match st.dt {
                Some(h) => {
                    a.add(i, i, c / h);
                    rhs[i] += c / h * st.old[i];
                }
                None => {
                    a.add(i, i, 1e-9);
                    rhs[i] += 1e-9 * st.old[i];
                }
            }
            rhs[i] += st.q_in[i];
        }
        for (k, s) in self.sources.iter().enumerate() {
            if let (Some(rx), End::Node(i)) = (&s.rx, s.at)
                && unknown(i)
            {
                let (q, dq) = rx.heat_slope(tt[i], st.k0[k], st.dt);
                a.add(i, i, -dq);
                rhs[i] += q - dq * tt[i];
            }
        }
        for e in &self.ext {
            if let End::Node(i) = e.at
                && unknown(i)
            {
                a.add(i, i, e.g);
                rhs[i] += e.g * e.t_f - e.q;
            }
        }
        for e in &self.ext {
            let End::Node(i) = e.at else { continue };
            if !unknown(i) {
                continue;
            }
            for &(j, g) in &e.cross {
                match self.ext.get(j).map(|x| x.at) {
                    Some(End::Node(k)) if unknown(k) => a.add(i, k, g),
                    Some(End::Node(k)) => rhs[i] -= g * tt[k],
                    Some(End::Surf(s)) => rhs[i] -= g * self.surfs[s].t,
                    _ => {}
                }
            }
        }
        let tv = |e: End| -> f64 {
            match e {
                End::Node(i) => tt[i],
                End::Surf(s) => self.surfs[s].t,
                End::Free => 293.15,
            }
        };
        for (li, l) in self.links.iter().enumerate() {
            if let Path::Adv(k) = l.path {
                let g_signed = k * l.speed.eval(t1);
                let g = g_signed.abs();
                let (up, dn) = if g_signed >= 0.0 { (l.a, l.b) } else { (l.b, l.a) };
                if let (End::Node(iu), End::Node(id)) = (up, dn) {
                    if unknown(iu) {
                        a.add(iu, iu, g);
                    }
                    if unknown(id) {
                        a.add(id, iu, -g);
                    }
                }
                continue;
            }
            let path = match self.hp_of(li) {
                Some(h) => Path::Lin(h.dg_eff(tv(l.a), tv(l.b))),
                None => l.path,
            };
            let (g, lin) = match path {
                Path::Lin(g) => (g, true),
                Path::Rad(k) => (k, false),
                Path::Adv(_) => continue,
            };
            let phi = |e: End| -> (Option<usize>, bool, f64, f64) {
                match e {
                    End::Node(i) => {
                        if lin {
                            (Some(i), unknown(i), 1.0, 0.0)
                        } else {
                            let t0 = tt[i].max(1.0);
                            (Some(i), unknown(i), 4.0 * t0.powi(3), -3.0 * t0.powi(4))
                        }
                    }
                    _ => (None, false, 0.0, if lin { self.end_temp(l, e, t1) } else { self.end_t4(l, e, t1) }),
                }
            };
            let (ia, ua, aa, ba) = phi(l.a);
            let (ib, ub, ab, bb) = phi(l.b);
            if let Some(i) = ia
                && ua
            {
                a.add(i, i, g * aa);
                if let Some(j) = ib {
                    a.add(i, j, -g * ab);
                }
                rhs[i] -= g * (ba - bb);
            }
            if let Some(j) = ib
                && ub
            {
                a.add(j, j, g * ab);
                if let Some(i) = ia {
                    a.add(j, i, -g * aa);
                }
                rhs[j] -= g * (bb - ba);
            }
        }
        (a, rhs)
    }

    fn accumulate_step_grads(&self, lam: &[f64], tt: &[f64], t1: f64, grads: &mut ThermalGrads) {
        let unknown = |i: usize| self.nodes[i].fixed.is_none();
        let lam_u = |e: End| -> f64 {
            match e {
                End::Node(i) if unknown(i) => lam[i],
                _ => 0.0,
            }
        };
        let end_t = |l: &Link, e: End| -> f64 {
            match e {
                End::Node(i) => tt[i],
                End::Surf(s) => self.surfs[s].t,
                End::Free => l.free.eval(t1),
            }
        };
        let end_t4 = |l: &Link, e: End| -> f64 {
            match e {
                End::Node(i) => tt[i].powi(4),
                End::Surf(s) => self.surfs[s].t4,
                End::Free => l.free.eval(t1).powi(4),
            }
        };
        for (li, l) in self.links.iter().enumerate() {
            if let Some(h) = self.hp_of(li) {
                let ta = end_t(l, l.a);
                let tb = end_t(l, l.b);
                if (h.dg_eff(ta, tb) - h.g).abs() == 0.0 {
                    grads.link_g[li] += (tb - ta) * (lam_u(l.a) - lam_u(l.b));
                }
                continue;
            }
            match l.path {
                Path::Lin(_) => {
                    let ta = end_t(l, l.a);
                    let tb = end_t(l, l.b);
                    grads.link_g[li] += (tb - ta) * (lam_u(l.a) - lam_u(l.b));
                }
                Path::Rad(_) => {
                    let t4a = end_t4(l, l.a);
                    let t4b = end_t4(l, l.b);
                    grads.link_rad[li] += (t4b - t4a) * (lam_u(l.a) - lam_u(l.b));
                }
                Path::Adv(k) => {
                    let s = l.speed.eval(t1);
                    if k * s >= 0.0 {
                        let ta = end_t(l, l.a);
                        grads.link_adv[li] += s * ta * (lam_u(l.b) - lam_u(l.a));
                    } else {
                        let tb = end_t(l, l.b);
                        grads.link_adv[li] += (-s) * tb * (lam_u(l.a) - lam_u(l.b));
                    }
                }
            }
        }
        for (si, s) in self.sources.iter().enumerate() {
            if s.rx.is_none()
                && matches!(s.p, FnSpec::Const { .. })
                && let End::Node(i) = s.at
                && unknown(i)
            {
                grads.source_p[si] += lam[i];
            }
        }
        for (fi, f) in self.fixed.iter().enumerate() {
            if let End::Node(i) = f.at
                && matches!(self.nodes[i].fixed, Some(FnSpec::Const { .. }))
            {
                grads.fixed_t[fi] += lam[i];
            }
        }
    }

    /// Solves the steady-state adjoint system `J_T^T lambda = dj_dt` at the current converged `nodes[..].t`.
    pub fn steady_adjoint(&mut self, dj_dt: &[f64]) -> Result<Vec<f64>, String> {
        if !self.pcms.is_empty() {
            return Err("adjoint sensitivities do not support phase-change (PCM) nodes".into());
        }
        let n = self.nodes.len();
        if dj_dt.len() != n {
            return Err(format!("steady_adjoint: dj_dt length {} != n_nodes {n}", dj_dt.len()));
        }
        if n == 0 {
            return Ok(vec![]);
        }
        let tt: Vec<f64> = self.nodes.iter().map(|nd| nd.t).collect();
        let q_in = vec![0.0; n];
        let k0: Vec<f64> =
            self.sources.iter().map(|s| s.rx.as_ref().map_or(0.0, |rx| rx.k_at(self.temp(s.at, 0.0)))).collect();
        let st = Step { t1: 0.0, dt: None, old: &tt, q_in: &q_in, k0: &k0 };
        let (mut a, _) = self.assemble_jacobian(&st, &tt);
        if a.factor().is_err() {
            return Err("the thermal network equations are singular".into());
        }
        a.solve_transpose(dj_dt).map_err(|_| "the thermal network equations are singular".into())
    }

    /// Exact steady-state parameter sensitivities `dJ / dp` at the converged `steady()` solution.
    pub fn steady_param_grads(&mut self, dj_dt: &[f64]) -> Result<ThermalGrads, String> {
        let lam = self.steady_adjoint(dj_dt)?;
        let tt: Vec<f64> = self.nodes.iter().map(|nd| nd.t).collect();
        let mut grads = ThermalGrads {
            link_g: vec![0.0; self.links.len()],
            link_rad: vec![0.0; self.links.len()],
            link_adv: vec![0.0; self.links.len()],
            source_p: vec![0.0; self.sources.len()],
            fixed_t: vec![0.0; self.fixed.len()],
        };
        self.accumulate_step_grads(&lam, &tt, 0.0, &mut grads);
        Ok(grads)
    }

    /// Exact discrete-in-time backward Euler adjoint sensitivities `dJ(T_final) / dp` over `nsteps` steps of
    /// length `dt` from `t0` on a cloned pure-thermal [`Runtime`].
    pub fn transient_param_grads(
        &self,
        t0: f64,
        dt: f64,
        nsteps: usize,
        dj_dt_final: &[f64],
    ) -> Result<ThermalGrads, String> {
        let n = self.nodes.len();
        if dj_dt_final.len() != n {
            return Err(format!("transient_param_grads: dj_dt_final length {} != n_nodes {n}", dj_dt_final.len()));
        }
        if !(dt > 0.0 && dt.is_finite()) {
            return Err("transient_param_grads: dt must be positive and finite".into());
        }
        let mut grads = ThermalGrads {
            link_g: vec![0.0; self.links.len()],
            link_rad: vec![0.0; self.links.len()],
            link_adv: vec![0.0; self.links.len()],
            source_p: vec![0.0; self.sources.len()],
            fixed_t: vec![0.0; self.fixed.len()],
        };
        if n == 0 {
            return Ok(grads);
        }
        if nsteps == 0 {
            for (fi, f) in self.fixed.iter().enumerate() {
                if let End::Node(i) = f.at
                    && matches!(self.nodes[i].fixed, Some(FnSpec::Const { .. }))
                {
                    grads.fixed_t[fi] = dj_dt_final[i];
                }
            }
            return Ok(grads);
        }

        if self.sources.iter().any(|s| s.rx.is_some()) {
            return Err("transient_param_grads does not support exothermic reaction (Rx) sources across steps".into());
        }
        if !self.pcms.is_empty() {
            return Err("transient_param_grads does not support phase-change (PCM) nodes".into());
        }
        let mut rt = self.clone();
        let mut temps: Vec<Vec<f64>> = Vec::with_capacity(nsteps + 1);
        temps.push(rt.nodes.iter().map(|nd| nd.t).collect());
        let mut step_hp_g_op: Vec<Vec<f64>> = Vec::with_capacity(nsteps);
        let mut step_rx: Vec<Vec<(f64, f64)>> = Vec::with_capacity(nsteps);
        for k in 1..=nsteps {
            let t1 = t0 + (k as f64) * dt;
            // Match Runtime::solve: update fixed-node boundary temperatures to t1 before evaluating HeatPipe state
            for nd in &mut rt.nodes {
                if let Some(f) = &nd.fixed {
                    nd.t = f.eval(t1);
                }
            }
            let gops: Vec<f64> = rt
                .hp
                .iter()
                .map(|h| h.state(rt.temp(rt.links[h.link].a, t1), rt.temp(rt.links[h.link].b, t1)))
                .collect();
            step_hp_g_op.push(gops);
            step_rx.push(vec![(0.0, 0.0); rt.sources.len()]);
            rt.solve(t1, Some(dt))?;
            rt.t = t1;
            temps.push(rt.nodes.iter().map(|nd| nd.t).collect());
        }

        let mut rhs_adj = dj_dt_final.to_vec();
        let q_in = vec![0.0; n];
        for k in (1..=nsteps).rev() {
            let t1 = t0 + (k as f64) * dt;
            for (h, &g_op) in rt.hp.iter_mut().zip(&step_hp_g_op[k - 1]) {
                h.g_op = g_op;
            }
            for (s, &(x_val, _)) in rt.sources.iter_mut().zip(&step_rx[k - 1]) {
                if let Some(rx) = s.rx.as_mut() {
                    rx.x = x_val;
                }
            }
            let k0: Vec<f64> = step_rx[k - 1].iter().map(|x| x.1).collect();
            let st = Step { t1, dt: Some(dt), old: &temps[k - 1], q_in: &q_in, k0: &k0 };
            let (mut a_k, _) = rt.assemble_jacobian(&st, &temps[k]);
            if a_k.factor().is_err() {
                return Err("the thermal network equations are singular".into());
            }
            let lam =
                a_k.solve_transpose(&rhs_adj).map_err(|_| "the thermal network equations are singular".to_string())?;
            rt.accumulate_step_grads(&lam, &temps[k], t1, &mut grads);
            if k > 1 {
                for i in 0..n {
                    rhs_adj[i] =
                        if rt.nodes[i].fixed.is_some() { 0.0 } else { ((rt.nodes[i].c + C_MIN) / dt) * lam[i] };
                }
            }
        }
        Ok(grads)
    }

    /// Steady state of the network (Static study).
    ///
    /// Contract (the method may be called any number of times, e.g. in a fixed-point iteration with a circuit
    /// or refrigerant solver): it solves the heat balance of all nodes with the heat inputs held at the time of
    /// the call, namely the heat flow sources at t = 0, the circuit losses last given (the last `before` step,
    /// or [`Runtime::steady_coupled`]), the external exchanges last given by `ext_set` and the conversion of the
    /// reactions as it is (not advanced); the node temperatures of the previous call are the starting point
    /// (warm start) and the result does not depend on how often the call is repeated. Circuit
    /// temperatures are not touched (see `steady_coupled`).
    pub fn steady(&mut self) -> Result<(), String> {
        // heat pipes: the operating state follows the solution (fixed point)
        let mut settled = true;
        for _ in 0..if self.hp.is_empty() { 1 } else { 30 } {
            self.solve(0.0, None)?;
            settled = (0..self.hp.len()).all(|k| {
                let (ta, tb) =
                    (self.temp(self.links[self.hp[k].link].a, 0.0), self.temp(self.links[self.hp[k].link].b, 0.0));
                self.hp[k].state(ta, tb) == self.hp[k].g_op
            });
            if settled {
                break;
            }
        }
        self.hp_unsettled = !settled;
        self.outputs();
        Ok(())
    }

    /// Steady state with the losses of the circuit at its present DC operating point: `dc_heat` returns the
    /// dissipated power [W] of a circuit element that has a heat interface (the thermoelectric modules are
    /// handled here: Peltier and Joule heat of the sides from their current and temperatures). The solved
    /// temperatures are given back to the circuit elements. Returns the largest change of a node
    /// temperature [K] against the state before the call, for the convergence test of the circuit <-> network
    /// fixed-point iteration (dc_op, steady_coupled, dc_op, …).
    pub fn steady_coupled(
        &mut self,
        circuit: &mut Circuit,
        dc_heat: &dyn Fn(&eng::Kind) -> f64,
    ) -> Result<f64, String> {
        for a in self.attach.iter_mut() {
            a.p = match (&circuit.elems[a.elem].kind, a.side) {
                (eng::Kind::Tec(m), 1) => m.alpha * m.i * m.t_h + 0.5 * m.i * m.i * m.r,
                (eng::Kind::Tec(m), 2) => -(m.alpha * m.i * m.t_c - 0.5 * m.i * m.i * m.r),
                (k, _) => dc_heat(k),
            };
        }
        let before: Vec<f64> = self.nodes.iter().map(|n| n.t).collect();
        self.steady()?;
        self.push_temps(circuit);
        Ok(self.nodes.iter().zip(&before).map(|(n, b)| (n.t - b).abs()).fold(0.0, f64::max))
    }

    /// Assembles the linear system of the step linearized at the node temperatures `tt` (backward Euler, or the
    /// steady balance): A·x = rhs, with A·tt − rhs the residual of the nonlinear balance at `tt` (radiation
    /// T⁴, reactions and capillary-limited heat pipes are linearized with their exact tangents at `tt`),
    /// reusing the pre-allocated matrix `a` (dense below `n = 32`, `faer` CSC sparse with cached `SymbolicLu`
    /// above) and `rhs` buffer.
    fn assemble_into(&self, st: &Step, tt: &[f64], a: &mut CircuitMatrix, rhs: &mut [f64]) {
        let n = self.nodes.len();
        let t1 = st.t1;
        let unknown = |i: usize| self.nodes[i].fixed.is_none();
        a.clear();
        rhs.fill(0.0);
        for i in 0..n {
            if !unknown(i) {
                a.add(i, i, 1.0);
                rhs[i] = self.nodes[i].t;
                continue;
            }
            let c = self.nodes[i].c + C_MIN;
            match st.dt {
                Some(h) => {
                    a.add(i, i, c / h);
                    rhs[i] += c / h * st.old[i];
                }
                None => {
                    a.add(i, i, 1e-9);
                    rhs[i] += 1e-9 * st.old[i];
                }
            }
            rhs[i] += st.q_in[i];
        }
        // phase-change masses: enthalpy change of the step at the iterate with its tangent (apparent heat capacity)
        if let Some(h) = st.dt {
            for pc in &self.pcms {
                let i = pc.node;
                if !unknown(i) {
                    continue;
                }
                let (e, ce) = pc.storage(tt[i], st.old[i]);
                a.add(i, i, ce / h);
                rhs[i] += ce / h * tt[i] - e / h;
            }
        }
        // conduction inside the PCM slabs and to their faces
        for l in &self.pcm_links {
            let (ua, ub) = (unknown(l.a), unknown(l.b));
            if ua {
                a.add(l.a, l.a, l.g);
                if ub {
                    a.add(l.a, l.b, -l.g);
                } else {
                    rhs[l.a] += l.g * self.nodes[l.b].t;
                }
            }
            if ub {
                a.add(l.b, l.b, l.g);
                if ua {
                    a.add(l.b, l.a, -l.g);
                } else {
                    rhs[l.b] += l.g * self.nodes[l.a].t;
                }
            }
        }
        // reactions on lumped nodes: heat of the step at the iterate, linearized
        for (k, s) in self.sources.iter().enumerate() {
            if let (Some(rx), End::Node(i)) = (&s.rx, s.at)
                && unknown(i)
            {
                let (q, dq) = rx.heat_slope(tt[i], st.k0[k], st.dt);
                a.add(i, i, -dq);
                rhs[i] += q - dq * tt[i];
            }
        }
        for e in &self.ext {
            if let End::Node(i) = e.at
                && unknown(i)
            {
                a.add(i, i, e.g);
                rhs[i] += e.g * e.t_f - e.q;
            }
        }
        for e in &self.ext {
            let End::Node(i) = e.at else { continue };
            if !unknown(i) {
                continue;
            }
            for &(j, g) in &e.cross {
                match self.ext.get(j).map(|x| x.at) {
                    Some(End::Node(k)) if unknown(k) => a.add(i, k, g),
                    Some(End::Node(k)) => rhs[i] -= g * tt[k],
                    Some(End::Surf(s)) => rhs[i] -= g * self.surfs[s].t,
                    _ => {}
                }
            }
        }
        let tv = |e: End| -> f64 {
            match e {
                End::Node(i) => tt[i],
                End::Surf(s) => self.surfs[s].t,
                End::Free => 293.15,
            }
        };
        for (li, l) in self.links.iter().enumerate() {
            if let Path::Adv(k) = l.path {
                // signed upwind stream: positive g_signed flows a → b, negative reverses b → a
                let g_signed = k * l.speed.eval(t1);
                let g = g_signed.abs();
                let (up, dn) = if g_signed >= 0.0 { (l.a, l.b) } else { (l.b, l.a) };
                if let (End::Node(iu), End::Node(id)) = (up, dn) {
                    if unknown(iu) {
                        a.add(iu, iu, g);
                        if unknown(id) {
                            a.add(id, iu, -g);
                        }
                    } else if unknown(id) {
                        rhs[id] += g * self.nodes[iu].t;
                    }
                }
                continue;
            }
            // heat pipe: exact tangent linearization q(ΔT) = g·(T_a − T_b) + q_off
            // (zero tangent in A and explicit ±q_max in rhs when saturated on the capillary plateau)
            if let Some(h) = self.hp_of(li) {
                let (g, q_off, _) = h.tangent(tv(l.a), tv(l.b));
                let ta_known = match l.a {
                    End::Node(i) if unknown(i) => None,
                    _ => Some(self.end_temp(l, l.a, t1)),
                };
                let tb_known = match l.b {
                    End::Node(i) if unknown(i) => None,
                    _ => Some(self.end_temp(l, l.b, t1)),
                };
                if let End::Node(i) = l.a
                    && unknown(i)
                {
                    if g != 0.0 {
                        a.add(i, i, g);
                        if let End::Node(j) = l.b
                            && unknown(j)
                        {
                            a.add(i, j, -g);
                        } else if let Some(tb) = tb_known {
                            rhs[i] += g * tb;
                        }
                    }
                    rhs[i] -= q_off;
                }
                if let End::Node(j) = l.b
                    && unknown(j)
                {
                    if g != 0.0 {
                        a.add(j, j, g);
                        if let End::Node(i) = l.a
                            && unknown(i)
                        {
                            a.add(j, i, -g);
                        } else if let Some(ta) = ta_known {
                            rhs[j] += g * ta;
                        }
                    }
                    rhs[j] += q_off;
                }
                continue;
            }
            // heat flow a → b = G·(φa − φb), φ = α·T + β (T unknown) or the known value
            let (g, lin) = match l.path {
                Path::Lin(g) => (g, true),
                Path::Rad(k) => (k, false),
                Path::Adv(_) => continue,
            };
            let phi = |e: End| -> (Option<usize>, f64, f64) {
                match e {
                    End::Node(i) if unknown(i) => {
                        if lin {
                            (Some(i), 1.0, 0.0)
                        } else {
                            let t0 = tt[i].max(1.0);
                            (Some(i), 4.0 * t0.powi(3), -3.0 * t0.powi(4))
                        }
                    }
                    _ => (None, 0.0, if lin { self.end_temp(l, e, t1) } else { self.end_t4(l, e, t1) }),
                }
            };
            let (ia, aa, ba) = phi(l.a);
            let (ib, ab, bb) = phi(l.b);
            if let Some(i) = ia {
                a.add(i, i, g * aa);
                if let Some(j) = ib {
                    a.add(i, j, -g * ab);
                }
                rhs[i] -= g * (ba - bb);
            }
            if let Some(j) = ib {
                a.add(j, j, g * ab);
                if let Some(i) = ia {
                    a.add(j, i, -g * aa);
                }
                rhs[j] -= g * (bb - ba);
            }
        }
        let _ = a.ensure_csc();
    }

    /// Backward Euler step of length `dt` to `t1` (None: steady state). The nonlinear terms (radiation T⁴,
    /// reactions, the capillary limit of heat pipes) are solved by Newton iteration with backtracking line
    /// search on the residual of the heat balance; a step that does not converge is an error.
    pub(crate) fn solve(&mut self, t1: f64, dt: Option<f64>) -> Result<(), String> {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.solve_with_scratch(t1, dt, &mut sc);
        self.scratch = sc;
        res
    }

    fn solve_with_scratch(&mut self, t1: f64, dt: Option<f64>, sc: &mut SolveScratch) -> Result<(), String> {
        let n = self.nodes.len();
        sc.ensure_size(n, self.sources.len(), self.ext.len(), self.links.len());
        for nd in self.nodes.iter_mut() {
            if let Some(f) = &nd.fixed {
                nd.t = f.eval(t1);
            }
        }
        self.pcm_refresh();
        // heat pipes: operating state at the present temperatures
        for k in 0..self.hp.len() {
            let li = self.hp[k].link;
            let (ta, tb) = (self.temp(self.links[li].a, t1), self.temp(self.links[li].b, t1));
            self.hp[k].g_op = self.hp[k].state(ta, tb);
        }
        // heat input of sources and circuit components per node (reactions on lumped nodes follow in the iteration;
        // those on FE surfaces were advanced in `before`)
        sc.q_in.fill(0.0);
        for s in self.sources.iter_mut() {
            if s.rx.is_none() {
                s.q = s.p.eval(t1);
                if let End::Node(i) = s.at {
                    sc.q_in[i] += s.q;
                }
            }
        }
        for (dst, s) in sc.k0.iter_mut().zip(&self.sources) {
            *dst = s.rx.as_ref().map_or(0.0, |rx| rx.k_at(self.temp(s.at, t1)));
        }
        for a in &self.attach {
            if let End::Node(i) = a.at {
                sc.q_in[i] += a.p;
            }
        }
        // pump losses heat the fluid leaving the stream (downstream end follows flow sign)
        for l in &self.links {
            if let Path::Adv(k) = l.path {
                let downstream = if k * l.speed.eval(t1) >= 0.0 { l.b } else { l.a };
                if let End::Node(i) = downstream {
                    sc.q_in[i] += l.heat;
                }
            }
        }
        // energy debts of the FE surfaces of the last step: the node gives up what the surface gained beyond it
        if let Some(h) = dt {
            for l in self.links.iter_mut() {
                for k in 0..2 {
                    let other = if k == 0 { l.b } else { l.a };
                    if let End::Node(j) = other {
                        sc.q_in[j] -= l.debt[k] / h;
                    }
                    l.debt[k] = 0.0;
                }
            }
        }
        for (dst, nd) in sc.old.iter_mut().zip(&self.nodes) {
            *dst = nd.t;
        }
        sc.tt.copy_from_slice(&sc.old);
        let nonlinear = self.links.iter().any(|l| l.rad)
            || !self.hp.is_empty()
            || !self.pcms.is_empty()
            || self.sources.iter().any(|s| s.rx.is_some() && matches!(s.at, End::Node(_)));
        let st = Step { t1, dt, old: &sc.old, q_in: &sc.q_in, k0: &sc.k0 };
        let a_cur = sc.a_cur.as_mut().unwrap();
        let a_trial = sc.a_trial.as_mut().unwrap();
        let a_best = sc.a_best.as_mut().unwrap();
        self.assemble_into(&st, &sc.tt, a_cur, &mut sc.rhs_cur);
        if nonlinear && a_cur.is_sparse() {
            // Share the freshly built CSC pattern and Arc-backed SymbolicLu with Armijo scratch matrices.
            if !a_trial.has_pattern() {
                a_trial.copy_pattern_from(a_cur);
            }
            if !a_best.has_pattern() {
                a_best.copy_pattern_from(a_cur);
            }
        }
        let mut dev = 0.0;
        let mut converged = false;
        let mut stall_count: usize = 0;
        let mut ptc_alpha: f64 = 0.0;
        let mut last_used_ptc = false;
        let mut last_r = f64::INFINITY;
        for _ in 0..NEWTON_MAX {
            self.iterations += 1;
            if !nonlinear {
                if a_cur.factor().is_err() {
                    return Err("the thermal network equations are singular".into());
                }
                if a_cur.solve_into(&sc.rhs_cur, &mut sc.x).is_err() || sc.x.iter().any(|v| !v.is_finite()) {
                    return Err(
                        "the thermal network solution is not finite (check the heat inputs and conductances)".into()
                    );
                }
                sc.tt.copy_from_slice(&sc.x);
                converged = true;
                break;
            }
            a_cur.mul_vec_into(&sc.tt, &mut sc.ax);
            let mut r0_sq = 0.0;
            for i in 0..n {
                let d = sc.rhs_cur[i] - sc.ax[i];
                sc.neg_f[i] = d;
                r0_sq += d * d;
            }
            let r0 = r0_sq.sqrt();
            let has_neg_diag = (0..n).any(|i| self.nodes[i].fixed.is_none() && a_cur.diag(i) <= 0.0);
            let exact_ok = if !has_neg_diag && stall_count < 2 && a_cur.factor().is_ok() {
                a_cur.solve_into(&sc.rhs_cur, &mut sc.x).is_ok()
            } else {
                false
            };
            let used_ptc = if exact_ok {
                for i in 0..n {
                    sc.delta[i] = sc.x[i] - sc.tt[i];
                }
                false
            } else {
                // Pseudo-transient continuation (PTC) / M-matrix diagonal regularization:
                // on the unstable negative-slope branch of an Arrhenius S-curve (A_ii <= 0),
                // near a singular fold (F' = 0), or during a Newton limit cycle (stall_count >= 2),
                // restoring positive diagonal dominance keeps delta aligned with the physical
                // heat-balance direction -F(T) so the iterate smoothly crosses the fold.
                a_cur.save_diag(&mut sc.diag_saved);
                a_cur.row_off_diag_abs_sums(&mut sc.off_sums);
                for i in 0..n {
                    if self.nodes[i].fixed.is_some() {
                        continue;
                    }
                    let d_cur = sc.diag_saved[i];
                    let d_base = match st.dt {
                        Some(h) => (self.nodes[i].c + C_MIN) / h,
                        None => d_cur.abs().max(1.0),
                    };
                    let d_min = sc.off_sums[i] + 0.25 * d_base;
                    if d_cur < d_min {
                        a_cur.set(i, i, d_min + ptc_alpha * d_base);
                    } else if stall_count >= 2 {
                        a_cur.set(i, i, d_cur + ptc_alpha.max(0.5) * d_base);
                    }
                }
                if a_cur.factor().is_err() {
                    a_cur.restore_diag(&sc.diag_saved);
                    return Err("the thermal network equations are singular".into());
                }
                let solve_res = a_cur.solve_into(&sc.neg_f, &mut sc.delta);
                a_cur.restore_diag(&sc.diag_saved);
                if solve_res.is_err() {
                    return Err(
                        "the thermal network solution is not finite (check the heat inputs and conductances)".into()
                    );
                }
                for i in 0..n {
                    sc.x[i] = sc.tt[i] + sc.delta[i];
                }
                true
            };
            if sc.x.iter().any(|v| !v.is_finite()) || sc.delta.iter().any(|v| !v.is_finite()) {
                return Err(
                    "the thermal network solution is not finite (check the heat inputs and conductances)".into()
                );
            }
            dev = sc.delta.iter().fold(0.0, |m: f64, d| m.max(d.abs()));
            last_used_ptc = used_ptc;
            last_r = r0;
            if dev < 1e-7 && (!used_ptc || r0 <= 1e-10) {
                sc.tt.copy_from_slice(&sc.x);
                converged = true;
                break;
            }
            // Feasible initial step length keeping all trial temperatures inside [T_FLOOR, T_CEIL].
            // Prevents steep T^4 radiation tangents (e.g. T_0 = 300 K -> T_eq = 20,000 K, raw step ~1.5e9 K)
            // from exhausting the backtracking budget above T_CEIL while still rejecting unreachable T > T_CEIL.
            let mut lam0 = 1.0_f64;
            for (i, (&t, &d)) in sc.tt.iter().zip(&sc.delta).enumerate() {
                if d > 0.0 && t + lam0 * d > T_CEIL {
                    if t >= T_CEIL * (1.0 - 1e-6) && d > 1.0 {
                        return Err(format!(
                            "a thermal node reaches {:.3e} K at t = {t1:.4} s (node {i}): the heat input has no way out (add a heat sink or a heat capacity)",
                            t + d
                        ));
                    }
                    lam0 = lam0.min(0.5 * (T_CEIL - t).max(0.0) / d);
                } else if d < 0.0 && t + lam0 * d < T_FLOOR {
                    let room = (t - T_FLOOR).max(0.0);
                    if room > 1e-9 {
                        lam0 = lam0.min(0.5 * room / (-d));
                    }
                }
            }
            // Backtracking Armijo line search on the residual of the balance starting from lam0.
            let mut lam = lam0;
            let mut accepted = false;
            let mut have_best = false;
            let mut best_r = f64::INFINITY;
            for _ in 0..16 {
                let mut valid = true;
                for i in 0..n {
                    let t = sc.tt[i];
                    let d = sc.delta[i];
                    let v = t + lam * d;
                    let tv = if t <= T_FLOOR + 1e-9 && d < 0.0 { v.max(T_FLOOR) } else { v };
                    sc.trial[i] = tv;
                    if !(tv.is_finite() && tv >= T_FLOOR && tv <= T_CEIL) {
                        valid = false;
                    }
                }
                if valid {
                    self.assemble_into(&st, &sc.trial, a_trial, &mut sc.rhs_trial);
                    let r = residual_with_buf(a_trial, &sc.rhs_trial, &sc.trial, &mut sc.ax);
                    if r.is_finite() {
                        if r <= (1.0 - 1e-4 * lam) * r0 {
                            accepted = true;
                            break;
                        }
                        if !have_best || r < best_r {
                            best_r = r;
                            have_best = true;
                            std::mem::swap(&mut sc.trial, &mut sc.best_trial);
                            std::mem::swap(a_trial, a_best);
                            std::mem::swap(&mut sc.rhs_trial, &mut sc.rhs_best);
                        }
                    }
                }
                lam *= 0.5;
            }
            if accepted {
                stall_count = 0;
                ptc_alpha *= 0.5;
                if ptc_alpha < 1e-3 {
                    ptc_alpha = 0.0;
                }
                std::mem::swap(&mut sc.tt, &mut sc.trial);
                std::mem::swap(a_cur, a_trial);
                std::mem::swap(&mut sc.rhs_cur, &mut sc.rhs_trial);
            } else if used_ptc && has_neg_diag {
                // Crossing the negative-slope branch of an Arrhenius S-curve temporarily increases ||F||
                // before reaching the upper burnout root; advance along the feasible PTC step.
                for i in 0..n {
                    sc.trial[i] = (sc.tt[i] + lam0 * sc.delta[i]).max(T_FLOOR);
                }
                if let Some(i) = sc.trial.iter().position(|v| !v.is_finite() || *v > T_CEIL) {
                    return Err(format!(
                        "a thermal node reaches {:.3e} K at t = {t1:.4} s (node {i}): the heat input has no way out (add a heat sink or a heat capacity)",
                        sc.trial[i]
                    ));
                }
                self.assemble_into(&st, &sc.trial, a_trial, &mut sc.rhs_trial);
                std::mem::swap(&mut sc.tt, &mut sc.trial);
                std::mem::swap(a_cur, a_trial);
                std::mem::swap(&mut sc.rhs_cur, &mut sc.rhs_trial);
            } else {
                stall_count += 1;
                if stall_count >= 2 {
                    ptc_alpha = if ptc_alpha == 0.0 { 0.5 } else { (ptc_alpha * 2.0).min(1e4) };
                }
                if stall_count == 1 && !used_ptc && sc.x.iter().all(|v| v.is_finite() && *v >= T_FLOOR && *v <= T_CEIL)
                {
                    self.assemble_into(&st, &sc.x, a_trial, &mut sc.rhs_trial);
                    sc.tt.copy_from_slice(&sc.x);
                    std::mem::swap(a_cur, a_trial);
                    std::mem::swap(&mut sc.rhs_cur, &mut sc.rhs_trial);
                } else if have_best {
                    std::mem::swap(&mut sc.tt, &mut sc.best_trial);
                    std::mem::swap(a_cur, a_best);
                    std::mem::swap(&mut sc.rhs_cur, &mut sc.rhs_best);
                } else {
                    for i in 0..n {
                        sc.trial[i] = sc.tt[i] + lam0 * sc.delta[i];
                    }
                    if let Some(i) = sc.trial.iter().position(|v| !v.is_finite() || *v > T_CEIL) {
                        return Err(format!(
                            "a thermal node reaches {:.3e} K at t = {t1:.4} s (node {i}): the heat input has no way out (add a heat sink or a heat capacity)",
                            sc.trial[i]
                        ));
                    }
                    for v in sc.trial.iter_mut() {
                        *v = v.max(T_FLOOR);
                    }
                    self.assemble_into(&st, &sc.trial, a_trial, &mut sc.rhs_trial);
                    std::mem::swap(&mut sc.tt, &mut sc.trial);
                    std::mem::swap(a_cur, a_trial);
                    std::mem::swap(&mut sc.rhs_cur, &mut sc.rhs_trial);
                }
            }
        }
        if !converged {
            if dev > 1e-3 || (last_used_ptc && last_r > 1e-6) {
                return Err(format!(
                    "the thermal network iteration did not converge in {NEWTON_MAX} iterations at t = {t1:.4} s (last temperature change {dev:.3e} K): use a shorter step or check the radiation, reaction and heat pipe data"
                ));
            }
            self.nonconv += 1;
        }
        if let Some(i) = sc.tt.iter().position(|v| !v.is_finite() || *v > T_CEIL) {
            return Err(format!(
                "a thermal node reaches {:.3e} K at t = {t1:.4} s (node {i}): the heat input has no way out (add a heat sink or a heat capacity)",
                sc.tt[i]
            ));
        }
        for (nd, t) in self.nodes.iter_mut().zip(&sc.tt) {
            nd.t = *t;
        }
        // phase-change masses: liquid fraction and enthalpy at the end of the step
        for pc in self.pcms.iter_mut() {
            pc.commit(sc.old[pc.node], sc.tt[pc.node]);
        }
        // reactions on lumped nodes: conversion advanced to the end of the step
        for (k, s) in self.sources.iter_mut().enumerate() {
            if let (Some(rx), End::Node(i)) = (s.rx.as_mut(), s.at) {
                s.q = rx.commit(sc.tt[i], sc.k0[k], dt);
                sc.q_in[i] += s.q;
            }
        }
        // heat pipes: state of the converged solution
        for k in 0..self.hp.len() {
            let li = self.hp[k].link;
            let (ta, tb) = (self.temp(self.links[li].a, t1), self.temp(self.links[li].b, t1));
            let (g, limited) = self.hp[k].g_eff(ta, tb);
            self.hp[k].limited = limited;
            self.links[li].path = Path::Lin(g);
        }
        for (dst, e) in sc.ext_out.iter_mut().zip(&self.ext) {
            *dst = e.g * (self.temp(e.at, t1) - e.t_f)
                + e.q
                + e.cross.iter().map(|&(j, g)| self.ext.get(j).map_or(0.0, |x| g * self.temp(x.at, t1))).sum::<f64>();
        }
        for (e, &q) in self.ext.iter_mut().zip(&sc.ext_out) {
            e.out = q;
        }
        // heat flows of the paths at the new temperatures, reactions of fixed temperatures
        for (dst, l) in sc.flows.iter_mut().zip(&self.links) {
            *dst = match l.path {
                Path::Lin(g) => g * (self.end_temp(l, l.a, t1) - self.end_temp(l, l.b, t1)),
                Path::Rad(k) => k * (self.end_t4(l, l.a, t1) - self.end_t4(l, l.b, t1)),
                // signed enthalpy flow of the stream relative to 0 °C (positive a → b, negative b → a):
                // g_signed >= 0: g_signed·(T_a − K0); g_signed < 0: g_signed·(T_b − K0)
                Path::Adv(k) => {
                    let g_signed = k * l.speed.eval(t1);
                    let donor = if g_signed >= 0.0 { l.a } else { l.b };
                    g_signed * (self.end_temp(l, donor, t1) - K0)
                }
            };
        }
        for (l, &q) in self.links.iter_mut().zip(&sc.flows) {
            l.q = q;
        }
        for f in self.fixed.iter_mut() {
            // heat absorbed by the fixed temperature: what the paths carry into its node minus what sources put in
            f.q = 0.0;
            if let End::Node(i) = f.at {
                for l in &self.links {
                    if l.b == End::Node(i) {
                        f.q += l.q;
                    }
                    if l.a == End::Node(i) {
                        f.q -= l.q;
                    }
                }
                for pl in &self.pcm_links {
                    let q = pl.g * (self.nodes[pl.a].t - self.nodes[pl.b].t);
                    if pl.b == i {
                        f.q += q;
                    }
                    if pl.a == i {
                        f.q -= q;
                    }
                }
                f.q += sc.q_in[i];
                for e in &self.ext {
                    if e.at == End::Node(i) {
                        f.q -= e.out;
                    }
                }
            }
        }
        self.update_surf_fixed_flows();
        for m in self.masses.iter_mut() {
            let t_new = self.nodes[m.node].t;
            let t_old = sc.old[m.node];
            if !m.seen {
                m.t_min = t_new;
                m.t_max = t_new;
                m.seen = true;
            } else {
                m.t_min = m.t_min.min(t_new);
                m.t_max = m.t_max.max(t_new);
            }
            if let Some(h) = dt
                && h > 0.0
            {
                m.q_net = m.cap * (t_new - t_old) / h;
                m.t_int += 0.5 * (t_old + t_new) * h;
                m.t_elapsed += h;
            } else {
                m.q_net = 0.0;
            }
        }
        Ok(())
    }

    /// Conductances of the conduction inside the PCM slabs and to their faces, at the liquid fractions of the cells.
    fn pcm_refresh(&mut self) {
        let g: Vec<f64> = self
            .pcm_links
            .iter()
            .map(|l| {
                let grp = &self.pcm_groups[l.group];
                let k = |ci: usize| -> f64 {
                    let c = &self.pcms[ci];
                    c.p.k_eff(c.phi).max(1e-9)
                };
                let half = 0.5 * grp.dx;
                match l.kind {
                    0 => grp.area / (half / k(grp.cells[l.j]) + half / k(grp.cells[l.j + 1])),
                    1 => grp.area * k(grp.cells[0]) / half,
                    _ => grp.area * k(grp.cells[l.j]) / half,
                }
            })
            .collect();
        for (l, g) in self.pcm_links.iter_mut().zip(g) {
            l.g = g;
        }
    }

    pub(crate) fn labels(&self) -> Vec<(String, String, String)> {
        let mut v = vec![];
        let lab = |v: &mut Vec<(String, String, String)>, c: &str, n: &str, u: &str| {
            v.push((c.to_string(), n.to_string(), u.to_string()))
        };
        for m in &self.masses {
            lab(&mut v, &m.comp, "temperature", "K");
            lab(&mut v, &m.comp, "temperature (°C)", "°C");
            lab(&mut v, &m.comp, "stored thermal energy", "J");
            lab(&mut v, &m.comp, "net heat input", "W");
        }
        for f in &self.fixed {
            lab(&mut v, &f.comp, "heat flow out", "W");
            lab(&mut v, &f.comp, "temperature", "K");
            lab(&mut v, &f.comp, "heat flow in", "W");
        }
        for s in &self.sources {
            lab(&mut v, &s.comp, "temperature", "K");
            lab(&mut v, &s.comp, "heat flow", "W");
            if let Some(rx) = &s.rx {
                lab(&mut v, &s.comp, "conversion", "-");
                lab(&mut v, &s.comp, "reaction rate", "1/s");
                lab(&mut v, &s.comp, "heat released", "J");
                if rx.vent_gas_yield > 0.0 {
                    lab(&mut v, &s.comp, "vent mass flow", "kg/s");
                    lab(&mut v, &s.comp, "vented gas mass", "kg");
                }
            }
        }
        for l in &self.links {
            let (a, b) = match l.kind {
                "th_radiation" => ("surface temperature", "environment temperature"),
                "th_convection" => ("surface temperature", "fluid temperature"),
                "th_flow" => ("temperature in", "temperature out"),
                "th_heat_pipe" => ("evaporator temperature", "condenser temperature"),
                _ => ("temperature a", "temperature b"),
            };
            let (a, b) =
                if l.kind == "el_peltier" { ("hot node temperature", "cold node temperature") } else { (a, b) };
            let adv = matches!(l.path, Path::Adv(_));
            let (a, b) = if adv { ("temperature in", "temperature out") } else { (a, b) };
            lab(
                &mut v,
                &l.comp,
                if adv {
                    "enthalpy flow (rel. 0 °C)"
                } else if l.kind == "el_peltier" {
                    "back-conduction heat flow"
                } else {
                    "heat flow"
                },
                "W",
            );
            lab(&mut v, &l.comp, a, "K");
            lab(&mut v, &l.comp, b, "K");
            lab(&mut v, &l.comp, "heat transferred", "J");
            if adv {
                lab(&mut v, &l.comp, "flow rate", "L/min");
            }
        }
        for pm in &self.pumps {
            lab(&mut v, &pm.comp, "speed", "rpm");
            lab(&mut v, &pm.comp, "shaft power", "W");
            lab(&mut v, &pm.comp, "load torque", "N·m");
        }
        for g in &self.pcm_groups {
            if g.slab {
                lab(&mut v, &g.comp, "temperature (mean)", "K");
                lab(&mut v, &g.comp, "temperature a-side", "K");
                lab(&mut v, &g.comp, "temperature b-side", "K");
                lab(&mut v, &g.comp, "heat flow a", "W");
                lab(&mut v, &g.comp, "heat flow b", "W");
            } else {
                lab(&mut v, &g.comp, "temperature", "K");
                lab(&mut v, &g.comp, "temperature (°C)", "°C");
            }
            lab(&mut v, &g.comp, "liquid fraction", "-");
            lab(&mut v, &g.comp, "stored energy", "J");
            lab(&mut v, &g.comp, "latent energy stored", "J");
        }
        v
    }

    /// Marks [`Runtime::out`] stale so the next [`Runtime::flush_outputs`] refreshes it.
    #[inline]
    pub fn mark_outputs_dirty(&mut self) {
        self.outputs_dirty = true;
    }

    /// Refreshes [`Runtime::out`] if a previous step deferred [`Runtime::outputs`].
    #[inline]
    pub fn flush_outputs(&mut self) {
        if self.outputs_dirty {
            self.outputs();
        }
    }

    pub(crate) fn outputs(&mut self) {
        let t = self.t;
        let mut o = std::mem::take(&mut self.out);
        o.clear();
        for m in &self.masses {
            let temp = self.nodes[m.node].t;
            o.push(temp);
            o.push(temp - K0);
            o.push(m.cap * (temp - m.t0));
            o.push(m.q_net);
        }
        for f in &self.fixed {
            o.push(f.q);
            o.push(self.temp(f.at, t));
            o.push(-f.q);
        }
        for s in &self.sources {
            o.push(self.temp(s.at, t));
            match &s.rx {
                Some(rx) => {
                    o.push(s.q);
                    o.push(rx.x);
                    o.push(rx.rate);
                    o.push(rx.x * rx.q_total);
                    if rx.vent_gas_yield > 0.0 {
                        o.push(rx.vent_mdot);
                        o.push(rx.vent_gas_yield * (rx.x - rx.x_init).max(0.0));
                    }
                }
                None => o.push(s.p.eval(t)),
            }
        }
        for l in &self.links {
            o.push(l.q);
            o.push(if l.rad { self.end_t4(l, l.a, t).max(0.0).powf(0.25) } else { self.end_temp(l, l.a, t) });
            o.push(if l.rad { self.end_t4(l, l.b, t).max(0.0).powf(0.25) } else { self.end_temp(l, l.b, t) });
            o.push(l.e);
            if matches!(l.path, Path::Adv(_)) {
                o.push(l.lpm * l.speed.eval(t));
            }
        }
        for pm in &self.pumps {
            o.push(pm.omega * 30.0 / std::f64::consts::PI);
            o.push(pm.power);
            o.push(pm.torque);
        }
        for (gi, g) in self.pcm_groups.iter().enumerate() {
            let cells: Vec<&PcmNode> = g.cells.iter().map(|&c| &self.pcms[c]).collect();
            let m_tot: f64 = cells.iter().map(|c| c.m).sum::<f64>().max(1e-300);
            if g.slab {
                let temp = |c: &PcmNode| self.nodes[c.node].t;
                o.push(cells.iter().map(|c| c.m * temp(*c)).sum::<f64>() / m_tot);
                o.push(cells.first().map(|c| temp(*c)).unwrap_or(0.0));
                o.push(cells.last().map(|c| temp(*c)).unwrap_or(0.0));
                // heat into the slab through each face
                let face = |kind: u8| -> f64 {
                    self.pcm_links
                        .iter()
                        .filter(|l| l.group == gi && l.kind == kind)
                        .map(|l| l.g * (self.nodes[l.a].t - self.nodes[l.b].t))
                        .sum()
                };
                o.push(face(1));
                o.push(-face(2));
            } else if let Some(c) = cells.first() {
                o.push(self.nodes[c.node].t);
                o.push(self.nodes[c.node].t - 273.15);
            }
            o.push(cells.iter().map(|c| c.m * c.phi).sum::<f64>() / m_tot);
            o.push(cells.iter().map(|c| c.m * (c.h - c.h0)).sum::<f64>());
            o.push(cells.iter().map(|c| c.m * c.p.latent * (c.phi - c.phi0)).sum::<f64>());
        }
        self.out = o;
        self.outputs_dirty = false;
    }

    /// Scalar results: temperature statistics of the masses, mean heat flows of the paths.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let t = self.t.max(1e-12);
        for m in &self.masses {
            let t_final = self.nodes[m.node].t;
            let t_mean = if m.t_elapsed > 0.0 { m.t_int / m.t_elapsed } else { t_final };
            let t_min = if m.t_min.is_finite() { m.t_min } else { t_final };
            let t_max = if m.t_max.is_finite() { m.t_max } else { t_final };
            out.push((m.comp.clone(), "peak temperature".into(), t_max, "K".into()));
            out.push((m.comp.clone(), "min temperature".into(), t_min, "K".into()));
            out.push((m.comp.clone(), "mean temperature".into(), t_mean, "K".into()));
            out.push((m.comp.clone(), "final temperature".into(), t_final, "K".into()));
        }
        for l in &self.links {
            if self.t > 0.0 {
                out.push((l.comp.clone(), "average heat flow".into(), l.e / t, "W".into()));
            } else {
                out.push((l.comp.clone(), "heat flow".into(), l.q, "W".into()));
            }
        }
    }

    pub fn summary(&self) -> String {
        let nc = if self.nonconv > 0 {
            format!(", {} step(s) stopped at the iteration limit with a small remaining change", self.nonconv)
        } else {
            String::new()
        };
        let hp = if self.hp_unsettled {
            "; warning: steady-state heat pipe operating state did not settle within 30 iterations (mean temperature oscillates across t_min/t_max)"
        } else {
            ""
        };
        format!(
            "thermal network: {} node(s), {} FE surface(s), {} heat path(s), {} solver iterations{nc}{hp}",
            self.nodes.len(),
            self.surfs.len(),
            self.links.len(),
            self.iterations
        )
    }
}

/// Guard of the static fixed-point iteration (DC operating point ↔ thermal steady state) against thermostats.
///
/// An element with hysteresis (a bimetal switch) that sits between its switching temperatures has two consistent
/// states, and one that sits outside them in the wrong state flips back and forth in the iteration: the
/// iteration then cycles between two states and has no fixed point, which is not a thermal runaway. The guard
/// counts the iterations in which a hysteresis flipped; after [`HystGuard::MAX_FLIP_ITERS`] in a row it holds
/// every contact in its present state (the switching temperatures are moved out of reach, so the iteration
/// continues with the contacts frozen and can converge). [`HystGuard::finish`] restores the thresholds and
/// returns the message for the log.
#[derive(Default)]
pub struct HystGuard {
    /// total number of switching operations at the last observation
    ops: Option<u64>,
    /// iterations in a row in which a contact switched
    flips: usize,
    /// (element, t_lo, t_hi) of the frozen contacts
    frozen: Vec<(usize, f64, f64)>,
}

impl HystGuard {
    pub const MAX_FLIP_ITERS: usize = 4;

    /// Call once per iteration after the temperatures were set; true once the contacts are held.
    pub fn observe(&mut self, circuit: &mut Circuit) -> bool {
        let total: u64 = circuit
            .elems
            .iter_mut()
            .filter_map(|e| eng::heat_mut(&mut e.kind))
            .filter_map(|h| h.hyst.as_ref().map(|y| y.ops))
            .sum();
        let flipped = self.ops.is_some_and(|o| total > o);
        self.ops = Some(total);
        self.flips = if flipped { self.flips + 1 } else { 0 };
        if self.frozen.is_empty() && self.flips >= Self::MAX_FLIP_ITERS {
            for (i, e) in circuit.elems.iter_mut().enumerate() {
                if let Some(y) = eng::heat_mut(&mut e.kind).and_then(|h| h.hyst.as_mut()) {
                    self.frozen.push((i, y.t_lo, y.t_hi));
                    y.t_lo = -1e300;
                    y.t_hi = 1e300;
                }
            }
        }
        !self.frozen.is_empty()
    }

    /// Restores the switching temperatures; the message for the log when the contacts had to be held.
    pub fn finish(&mut self, circuit: &mut Circuit) -> Option<String> {
        if self.frozen.is_empty() {
            return None;
        }
        let mut names = vec![];
        for (i, lo, hi) in self.frozen.drain(..) {
            if let Some(y) = eng::heat_mut(&mut circuit.elems[i].kind).and_then(|h| h.hyst.as_mut()) {
                y.t_lo = lo;
                y.t_hi = hi;
            }
            let n = circuit.elems[i].comp.clone();
            if !names.contains(&n) {
                names.push(n);
            }
        }
        Some(format!(
            "static electro-thermal iteration: a thermostat cycles between its two states ({}): a Static study has no steady state for it, the contacts are held in the state of the last iterate (use a Transient study to see the switching)",
            names.join(", ")
        ))
    }
}

// ------------------------------------------------------------------------------------------ checks

/// Checks of the groups of thermal nodes linked by heat paths: a heated group needs a heat sink
/// (a Fixed Temperature or an open Convection / Radiation interface) in a Static study and some heat capacity
/// or sink in a Transient one; coolant streams must leave every node they enter (mass balance).
fn group_checks(p: &Project, nets: &HeatNets, out: &mut Vec<Issue>) {
    let kind = |id: u32| p.comp(id).map(|c| c.kind.as_str()).unwrap_or("");
    let n = nets.members.len();
    let wired_net = |k: usize| nets.members[k].len() > 1 || !nets.fe[k].is_empty();
    let mut branches: Vec<(usize, usize)> = vec![];
    for c in p.components.iter().filter(|c| {
        matches!(
            c.kind.as_str(),
            "th_conduction" | "th_convection" | "th_radiation" | "th_flow" | "el_peltier" | "th_heat_pipe" | "th_pump"
        )
    }) {
        let (pa, pb) = match c.kind.as_str() {
            "th_heat_pipe" => ("evap", "cond"),
            "th_conduction" => ("a", "b"),
            "el_peltier" => ("hot", "cold"),
            "th_convection" => ("surface", "fluid"),
            "th_radiation" => ("surface", "env"),
            _ => ("in", "out"),
        };
        if let (Some(a), Some(b)) =
            (nets.net(c.id, pa).filter(|_| nets.wired(c.id, pa)), nets.net(c.id, pb).filter(|_| nets.wired(c.id, pb)))
        {
            branches.push((a, b));
        }
    }
    // a group is named by its representative net (the root of the unions), which also fixes the report order below
    let groups_of = nets.join(branches);
    let transient = p.study.kind == StudyKind::Transient;
    let groups: usize = n;
    let (mut heated, mut sink, mut cap, mut fe, mut first) =
        (vec![false; groups], vec![false; groups], vec![false; groups], vec![false; groups], vec![None; groups]);
    for k in 0..n {
        if !wired_net(k) {
            continue;
        }
        let g = groups_of.root(k);
        fe[g] |= !nets.fe[k].is_empty();
        for (id, interface) in &nets.members[k] {
            first[g] = first[g].or(Some(*id));
            match kind(*id) {
                "th_heat_source" | "th_reaction" => heated[g] = true,
                "th_temperature" => sink[g] = true,
                "th_mass" | "th_pcm" | "th_pcm_slab" => cap[g] = true,
                "th_s2s_enclosure" => {
                    sink[g] = true;
                    cap[g] = true;
                }
                // an open fluid / environment interface is a fixed temperature
                "th_convection" if interface == "surface" && !nets.wired(*id, "fluid") => sink[g] = true,
                "th_radiation" if interface == "surface" && !nets.wired(*id, "env") => sink[g] = true,
                // CFD bodies exchange heat in Transient studies, or in Static studies when driven by topopt_fluid_cht
                "cfd_body" => sink[g] |= transient || crate::topopt::map_extract::is_wired_to_topopt(p, *id),
                // a thermoelectric module with one open side conducts to the ambient of the circuit setup
                "el_peltier"
                    if (interface == "hot" && !nets.wired(*id, "cold"))
                        || (interface == "cold" && !nets.wired(*id, "hot")) =>
                {
                    heated[g] = true;
                    sink[g] = true;
                }
                k if crate::circuit::is_circuit(k) => {
                    heated[g] = true;
                    if p.comp(*id).map(|c| matches!(c.params.get("thermal"), Some(Value::Bool(true)))).unwrap_or(false)
                    {
                        cap[g] = true;
                    }
                }
                // heat interfaces of other solvers (refrigerant lines, gas volumes, …) exchange heat with the node
                k if !is_thermal(k) => sink[g] = true,
                _ => {}
            }
        }
    }
    for g in 0..groups {
        if !heated[g] || sink[g] || fe[g] {
            continue;
        }
        if p.study.kind == StudyKind::Static {
            out.push(Issue { error: true, comp: first[g], conn: None, msg: "Static study: this heated group of thermal nodes has no heat sink. Add a Fixed Temperature, or leave the fluid / environment interface of a Convection / Radiation open (thermal masses store heat and CFD bodies exchange heat only in the Transient study), otherwise there is no steady state".into() });
        } else if transient && !cap[g] {
            out.push(Issue { error: false, comp: first[g], conn: None, msg: "this heated group of thermal nodes has neither a heat sink nor any heat capacity: its temperature is not defined (add a Thermal Mass, a Fixed Temperature or an open Convection interface)".into() });
        }
    }
    // coolant streams: every stream that enters a lumped node must leave it with the same flow (same pump)
    let leader = |c: &crate::model::Component| match c.params.get("same_as") {
        Some(Value::Text(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => c.name.clone(),
    };
    let mut ins: HashMap<usize, Vec<(String, u32)>> = HashMap::new();
    let mut outs: HashMap<usize, Vec<(String, u32)>> = HashMap::new();
    for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "th_flow" | "th_pump")) {
        if let Some(a) = nets.net(c.id, "in").filter(|_| nets.wired(c.id, "in")) {
            outs.entry(a).or_default().push((leader(c), c.id));
        }
        if let Some(b) = nets.net(c.id, "out").filter(|_| nets.wired(c.id, "out")) {
            ins.entry(b).or_default().push((leader(c), c.id));
        }
    }
    let mut keys: Vec<usize> = ins.keys().chain(outs.keys()).copied().collect();
    keys.sort_unstable();
    keys.dedup();
    for k in keys {
        if nets.members[k].iter().any(|(id, _)| kind(*id) == "th_temperature") {
            continue;
        }
        let mut a: Vec<String> = ins.get(&k).map(|v| v.iter().map(|x| x.0.clone()).collect()).unwrap_or_default();
        let mut b: Vec<String> = outs.get(&k).map(|v| v.iter().map(|x| x.0.clone()).collect()).unwrap_or_default();
        a.sort();
        b.sort();
        let id = ins.get(&k).and_then(|v| v.first()).or_else(|| outs.get(&k).and_then(|v| v.first())).map(|x| x.1);
        if a.len() != b.len() {
            out.push(Issue { error: true, comp: id, conn: None, msg: format!("coolant mass balance: {} stream(s) enter this node and {} leave it. The fluid must leave every lumped volume it enters (close the loop with Coolant Flows, or end it on a Fixed Temperature)", a.len(), b.len()) });
        } else if a != b {
            out.push(Issue { error: false, comp: id, conn: None, msg: "coolant mass balance: the streams entering and leaving this node follow different pumps; unless their flow rates are equal at every instant, heat is created or lost (use 'Same flow as' with the pump's name)".into() });
        }
    }
}

/// Model checks of the heat transfer components and heat interfaces.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    if !uses_network(p) {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    let nets = HeatNets::new(p);
    let fe_physics = |pid: u32| {
        p.comp(pid).map(|c| match c.params.get("physics") {
            Some(Value::Choice(s)) => s.clone(),
            _ => crate::library::def("fe_solid")
                .and_then(|d| d.param("physics"))
                .map(|d| d.default.display())
                .unwrap_or_default(),
        })
    };
    let mut any_fe = false;
    for (n, areas) in nets.fe.iter().enumerate() {
        if areas.is_empty() {
            continue;
        }
        any_fe = true;
        let first = nets.members[n].first().map(|m| m.0);
        if areas.len() > 1 {
            err(out, first, "this heat node is wired to several FE surfaces: connect FE surfaces through a Conduction (or Convection / Radiation) component".into());
        }
        for (pid, _) in areas {
            let ph = fe_physics(*pid).unwrap_or_default();
            if ph != "Thermal (multiphysics)" && ph != "Thermo-elastic (multiphysics)" {
                err(
                    out,
                    first,
                    format!(
                        "heat interfaces need a multiphysics thermal or thermo-elastic FE part ({} is '{ph}')",
                        p.comp(*pid).map(|c| c.name.as_str()).unwrap_or("")
                    ),
                );
            }
        }
        for (cid, _) in &nets.members[n] {
            if p.comp(*cid).map(|c| c.kind == "th_mass").unwrap_or(false) {
                err(out, Some(*cid), "a Thermal Mass cannot sit on an FE surface (the part has its own heat capacity): wire it through a Conduction component".into());
            }
        }
    }
    if any_fe && p.study.kind != StudyKind::Transient {
        err(out, None, "the thermal network is coupled to FE parts in the Transient study only".into());
    }
    let pure = p.components.iter().all(|c| {
        is_thermal(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::refrig::is_refrig(&c.kind)
            || crate::hyd::is_hyd(&c.kind)
            || crate::control::is_control(&c.kind)
    });
    let has_circuit = p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind));
    if matches!(p.study.kind, StudyKind::Modal | StudyKind::Frequency) {
        if pure && !has_circuit {
            err(
                out,
                None,
                "a heat transfer network alone needs a Transient or Static study: switch the study type in Run Setup"
                    .into(),
            );
        } else {
            warn(out, None, "heat transfer components take no part in modal and frequency-domain studies: switch to a Static or Transient study to solve heat transfer, or remove the heat components for structural/electrical modal or frequency analysis".into());
        }
    }
    // nodes that receive heat but can neither store nor pass it on
    for (n, mem) in nets.members.iter().enumerate() {
        if !nets.fe[n].is_empty() || mem.len() < 2 {
            continue;
        }
        let kind = |id: u32| p.comp(id).map(|c| c.kind.as_str()).unwrap_or("");
        let heated = mem.iter().any(|(id, _)| {
            matches!(kind(*id), "th_heat_source" | "th_reaction") || crate::circuit::is_circuit(kind(*id))
        });
        let outlet = mem.iter().any(|(id, _)| {
            matches!(kind(*id), "th_mass" | "th_pcm" | "th_pcm_slab" | "th_temperature")
                || matches!(
                    kind(*id),
                    "th_conduction"
                        | "th_convection"
                        | "th_radiation"
                        | "th_flow"
                        | "cfd_body"
                        | "fvm_flow_2d"
                        | "fvm_twofluid_2d"
                )
        });
        if heated && !outlet {
            warn(
                out,
                mem.first().map(|m| m.0),
                "a heated node has no thermal mass and no heat path: its temperature grows without bound".into(),
            );
        }
    }
    group_checks(p, &nets, out);
    let mut fixed_on: HashMap<usize, u32> = HashMap::new();
    let mut coil_on: HashMap<usize, u32> = HashMap::new();
    for c in p.components.iter().filter(|c| is_thermal(&c.kind)) {
        let id = Some(c.id);
        let num = |k: &str| match c.params.get(k) {
            Some(Value::Num(v)) => Some(*v),
            None => crate::library::def(&c.kind)
                .and_then(|d| d.param(k))
                .and_then(|d| if let Value::Num(v) = d.default { Some(v) } else { None }),
            _ => None,
        };
        let neg = |k: &str| num(k).map(|v| v < 0.0).unwrap_or(false);
        let nonpos = |k: &str| num(k).map(|v| v <= 0.0).unwrap_or(false);
        match c.kind.as_str() {
            "th_mass" | "th_temperature" | "th_heat_source" | "th_reaction" => {
                if c.kind == "th_reaction" && (neg("q_total") || neg("a") || neg("order") || neg("vent_gas_yield")) {
                    err(
                        out,
                        id,
                        "the heat of reaction, pre-exponential factor, order, and vent gas yield must not be negative"
                            .into(),
                    );
                }
                if c.kind == "th_reaction" && p.study.kind == StudyKind::Static {
                    warn(out, id, "Static study: the reaction is not advanced (it releases heat at the rate of its initial conversion, without consuming reactant); use a Transient study for reaction kinetics".into());
                }
                if !nets.wired(c.id, "node") {
                    warn(out, id, "the interface is not connected: it acts on a node of its own".into());
                }
                if c.kind == "th_mass" {
                    let is_mass_cp =
                        matches!(c.params.get("mode"), Some(Value::Choice(s)) if s == "Mass × specific heat");
                    if is_mass_cp {
                        if nonpos("m") || nonpos("cp") {
                            err(out, id, "mass and specific heat must be positive".into());
                        }
                    } else if nonpos("c") {
                        err(out, id, "the heat capacity must be positive".into());
                    }
                }
                if c.kind == "th_temperature"
                    && let Some(n) = nets.net(c.id, "node").filter(|_| nets.wired(c.id, "node"))
                    && let Some(other) = fixed_on.insert(n, c.id)
                {
                    let _ = other;
                    err(out, id, "two Fixed Temperatures on the same node".into());
                }
            }
            "th_conduction" => {
                if !nets.wired(c.id, "a") || !nets.wired(c.id, "b") {
                    err(out, id, "conduction needs both interfaces a and b connected".into());
                }
                let mode = match c.params.get("mode") {
                    Some(Value::Choice(s)) => s.clone(),
                    _ => COND_MODES[0].into(),
                };
                let bad = match mode.as_str() {
                    "Geometry (k·A / L)" => nonpos("k") || nonpos("area") || nonpos("length"),
                    "Thermal conductance" => neg("g"),
                    _ => nonpos("r"),
                };
                if bad {
                    err(out, id, "the thermal resistance / conductance data must be positive".into());
                }
            }
            "th_pump" => {
                if !p.connections.iter().any(|x| {
                    (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")
                }) {
                    err(out, id, "wire the 'shaft' interface to a Shaft that drives the pump".into());
                }
                if !(nets.wired(c.id, "in") && nets.wired(c.id, "out")) {
                    err(out, id, "a pump needs both interfaces in and out wired to heat nodes".into());
                }
                if nonpos("n_rated") || neg("q") || neg("p_rated") || nonpos("rho") || nonpos("cp") {
                    err(
                        out,
                        id,
                        "the rated speed, density and specific heat must be positive, flow and power not negative"
                            .into(),
                    );
                }
            }
            "th_heat_pipe" => {
                if !(nets.wired(c.id, "evap") && nets.wired(c.id, "cond")) {
                    err(out, id, "wire both ends (evaporator and condenser) of the heat pipe".into());
                }
                if nonpos("g") || nonpos("q_max") || neg("g_off") {
                    err(out, id, "the conductance and the maximum heat flow must be positive".into());
                }
            }
            "th_flow" => {
                if !nets.wired(c.id, "in") || !nets.wired(c.id, "out") {
                    err(out, id, "a coolant flow needs both interfaces in and out wired to heat nodes".into());
                }
                if ["in", "out"].iter().any(|pt| nets.net(c.id, pt).map(|n| !nets.fe[n].is_empty()).unwrap_or(false)) {
                    err(out, id, "a coolant stream cannot end on an FE surface: wire it to a Thermal Mass and connect that to the surface through a Conduction or Convection".into());
                }
                let lead = match c.params.get("same_as") {
                    Some(Value::Text(s)) => s.trim().to_string(),
                    _ => String::new(),
                };
                if !lead.is_empty() {
                    match p
                        .components
                        .iter()
                        .find(|x| matches!(x.kind.as_str(), "th_flow" | "th_pump") && x.name == lead)
                    {
                        None => err(out, id, format!("'{lead}' is not a Coolant Flow or Pump component")),
                        Some(l) if l.id == c.id => err(out, id, "a Coolant Flow cannot follow itself".into()),
                        Some(l) if matches!(l.params.get("same_as"), Some(Value::Text(s)) if !s.trim().is_empty()) => {
                            err(
                                out,
                                id,
                                format!("'{lead}' itself follows another Coolant Flow: name the pump directly"),
                            )
                        }
                        _ => {}
                    }
                }
                if nonpos("rho") || nonpos("cp") || neg("p_heat") {
                    err(out, id, "pump heat must not be negative; density and specific heat must be positive".into());
                }
            }
            "th_pcm" | "th_pcm_slab" => {
                let slab = c.kind == "th_pcm_slab";
                if slab {
                    if !nets.wired(c.id, "a") && !nets.wired(c.id, "b") {
                        warn(out, id, "neither face is connected: the slab is adiabatic".into());
                    }
                } else if !nets.wired(c.id, "node") {
                    warn(out, id, "the interface is not connected: it acts on a node of its own".into());
                }
                let mat = match c.params.get("material") {
                    Some(Value::Text(s)) => s.trim().to_string(),
                    _ => String::new(),
                };
                if !mat.is_empty() {
                    match p.material(&mat) {
                        None => err(
                            out,
                            id,
                            format!("material '{mat}' not found (project materials, then the built-in library)"),
                        ),
                        Some(m) if m.pcm.is_none() => err(
                            out,
                            id,
                            format!("material '{mat}' has no phase-change data (latent heat, melting range)"),
                        ),
                        _ => {}
                    }
                } else if nonpos("dt_mushy") || nonpos("cp_s") || nonpos("cp_l") || neg("latent") || neg("t_hyst") {
                    err(out, id, "the melting range and the specific heats must be positive, the latent heat and the supercooling not negative".into());
                }
                if neg("m") {
                    err(out, id, "the mass must not be negative".into());
                }
                if slab && (nonpos("area") || nonpos("thickness") || nonpos("rho") || nonpos("k_s") || nonpos("k_l")) {
                    err(out, id, "the area, thickness, density and conductivities of the slab must be positive".into());
                }
            }
            "th_moist_coil" => {
                let Some(net) = nets.net(c.id, "air").filter(|_| nets.wired(c.id, "air")) else {
                    err(out, id, "wire the 'air' interface to the heat node of the evaporator (the node of its 'heat' interface)".into());
                    continue;
                };
                let evs: Vec<&crate::model::Component> = nets.members[net]
                    .iter()
                    .filter(|(_, i)| i == "heat")
                    .filter_map(|(cid, _)| p.comp(*cid))
                    .filter(|x| x.kind == "ref_evaporator")
                    .collect();
                match evs.len() {
                    0 => err(out, id, "no refrigerant evaporator on this node: wire the coil's 'air' interface to the same heat node as the 'heat' interface of a Refrigerant Evaporator".into()),
                    1 => {
                        if matches!(evs[0].params.get("secondary"), Some(Value::Choice(s)) if s.as_str() == crate::refrig::SECONDARY[1]) {
                            err(out, id, "the evaporator of a moist-air coil needs the 'Air / liquid stream' secondary side".into());
                        }
                    }
                    _ => err(out, id, "several evaporators on this node: one Moist-Air Coil serves one evaporator".into()),
                }
                if coil_on.insert(net, c.id).is_some() {
                    err(out, id, "two Moist-Air Coils on the same node".into());
                }
                if nonpos("area")
                    || nonpos("gap")
                    || nonpos("p_atm")
                    || nonpos("exp_block")
                    || neg("dp_share")
                    || nonpos("theta_min")
                {
                    err(out, id, "the surface area, fin gap, pressure and blockage exponent must be positive".into());
                }
                if num("dp_share").map(|v| v >= 1.0).unwrap_or(false)
                    || num("air_frac").map(|v| !(0.0..=1.0).contains(&v)).unwrap_or(false)
                {
                    err(
                        out,
                        id,
                        "the coil's pressure share must lie below 1 and the air-side resistance share in [0, 1]".into(),
                    );
                }
            }
            "th_convection" | "th_radiation" => {
                if !nets.wired(c.id, "surface") {
                    err(out, id, "the 'surface' interface is not connected".into());
                }
                let other_port = if c.kind == "th_convection" { "fluid" } else { "env" };
                if let (Some(na), Some(nb)) = (nets.net(c.id, "surface"), nets.net(c.id, other_port))
                    && !nets.fe[na].is_empty()
                    && !nets.fe[nb].is_empty()
                {
                    warn(
                        out,
                        id,
                        format!(
                            "both 'surface' and '{other_port}' are wired to FE surfaces: the area of the 'surface' end sets the total conductance ({}·A)",
                            if c.kind == "th_convection" { "h" } else { "ε·F·σ" }
                        ),
                    );
                }
                if nonpos("area") {
                    err(out, id, "the area must be positive".into());
                }
                if c.kind == "th_convection" && neg("h") {
                    err(out, id, "the film coefficient must not be negative".into());
                }
                if c.kind == "th_radiation"
                    && (num("emissivity").map(|e| !(0.0..=1.0).contains(&e)).unwrap_or(false)
                        || num("view").map(|e| !(0.0..=1.0).contains(&e)).unwrap_or(false))
                {
                    err(out, id, "emissivity and view factor must be in [0, 1]".into());
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_grid_runtime(nx: usize, ny: usize) -> Runtime {
        let n = nx * ny;
        let mut nodes = Vec::with_capacity(n);
        for i in 0..n {
            let fixed = if i == 0 {
                Some(FnSpec::Const { v: 300.0 })
            } else if i == n - 1 {
                Some(FnSpec::Const { v: 350.0 })
            } else {
                None
            };
            nodes.push(Node {
                t: if i == 0 {
                    300.0
                } else if i == n - 1 {
                    350.0
                } else {
                    315.0
                },
                c: 50.0 + (i % 7) as f64 * 10.0,
                fixed,
            });
        }
        let make_link = |a: End, b: End, path: Path, rad: bool| Link {
            comp: String::new(),
            kind: if rad { "th_radiation" } else { "th_conduction" },
            path,
            a,
            b,
            free: FnSpec::Const { v: 295.0 },
            fn_a: -1,
            fn_b: -1,
            fn_debt: [-1, -1],
            q: 0.0,
            e: 0.0,
            rad,
            speed: FnSpec::Const { v: 1.0 },
            lpm: 0.0,
            heat: 0.0,
            leader: String::new(),
            env: [0.0; 2],
            debt: [0.0; 2],
        };
        let mut links = Vec::new();
        let mut hp = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                if x + 1 < nx {
                    let j = i + 1;
                    links.push(make_link(End::Node(i), End::Node(j), Path::Lin(2.5 + 0.1 * (i % 5) as f64), false));
                }
                if y + 1 < ny {
                    let j = i + nx;
                    if i == nx + 2 {
                        let li = links.len();
                        hp.push(HeatPipe {
                            link: li,
                            g: 40.0,
                            g_off: 0.5,
                            q_max: 25.0,
                            t_min: 280.0,
                            t_max: 600.0,
                            limited: false,
                            g_op: 40.0,
                        });
                        links.push(make_link(End::Node(i), End::Node(j), Path::Lin(40.0), false));
                    } else {
                        links.push(make_link(End::Node(i), End::Node(j), Path::Lin(1.8), false));
                    }
                }
                if (x + y) % 4 == 0 && i > 0 && i + 1 < n {
                    links.push(make_link(End::Node(i), End::Free, Path::Rad(0.8 * SIGMA * 0.05), true));
                }
            }
        }
        let mut sources = Vec::new();
        for idx in [5usize, 18, 31, 40] {
            if idx < n {
                sources.push(Source {
                    comp: format!("src_{idx}"),
                    at: End::Node(idx),
                    p: FnSpec::Const { v: 12.0 + (idx as f64) * 0.5 },
                    fn_q: -1,
                    q: 0.0,
                    rx: None,
                });
            }
        }
        let mut rt = Runtime {
            nodes,
            surfs: vec![],
            links,
            sources,
            fixed: vec![],
            attach: vec![],
            masses: vec![],
            out: vec![],
            t: 0.0,
            iterations: 0,
            nonconv: 0,
            hp_unsettled: false,
            pure: true,
            ends: HashMap::new(),
            ext: vec![],
            hp,
            hp_for_link: vec![],
            pumps: vec![],
            pcms: vec![],
            pcm_groups: vec![],
            pcm_links: vec![],
            conv: vec![],
            saved_fn: HashMap::new(),
            saved_h: HashMap::new(),
            live_locked: std::collections::HashSet::new(),
            h_prev: 0.0,
            err_prev: 0.0,
            last_bond_err: 0.0,
            last_bond_scale: 0.0,
            node_t_prev: vec![],
            node_dt_prev: 0.0,
            scratch: SolveScratch::default(),
            outputs_dirty: false,
            surfs_sim_time: f64::NAN,
        };
        rt.rebuild_hp_index();
        rt
    }

    #[test]
    fn heat_source_input_follows_control_each_step() {
        // A control block (or PLC output) imposes P through `set_input` between steps: the heat of the
        // next step is the imposed value, and a higher P heats the node more (C dT/dt = P - losses).
        let mut rt = build_grid_runtime(8, 6);
        assert!(rt.has_live_input("src_5", "P"));
        assert!(!rt.has_live_input("no_such_source", "P"));
        assert!(!rt.set_input("no_such_source", "P", 1.0));
        rt.solve(2.0, Some(2.0)).unwrap();
        let p0 = 12.0 + 5.0 * 0.5;
        assert!((rt.sources[0].q - p0).abs() < 1e-12, "initial source {} W vs {p0} W", rt.sources[0].q);

        let mut hot = rt.clone();
        assert!(hot.set_input("src_5", "P", 400.0));
        assert!(rt.set_input("src_5", "P", 0.0));
        hot.solve(4.0, Some(2.0)).unwrap();
        rt.solve(4.0, Some(2.0)).unwrap();
        assert!((hot.sources[0].q - 400.0).abs() < 1e-12, "imposed source {} W vs 400 W", hot.sources[0].q);
        assert!(rt.sources[0].q.abs() < 1e-12, "switched-off source {} W", rt.sources[0].q);
        assert!(
            hot.nodes[5].t > rt.nodes[5].t + 1.0,
            "node 5: {} K with 400 W vs {} K with 0 W",
            hot.nodes[5].t,
            rt.nodes[5].t
        );
    }

    #[test]
    fn sparse_thermal_net_matches_dense_reference() {
        // 8x6 = 48-node nonlinear network (>= THERMAL_SPARSE_THRESHOLD = 32) with conduction,
        // T^4 radiation, capillary-limited heat pipe, and fixed-T boundaries.
        let mut rt_sparse = build_grid_runtime(8, 6);
        let mut rt_dense = rt_sparse.clone();
        rt_dense.scratch.sparse_threshold = usize::MAX;

        // 1. Transient steps
        for step in 1..=5 {
            let t1 = step as f64 * 2.0;
            rt_sparse.solve(t1, Some(2.0)).unwrap();
            rt_dense.solve(t1, Some(2.0)).unwrap();
            let max_diff =
                rt_sparse.nodes.iter().zip(&rt_dense.nodes).map(|(a, b)| (a.t - b.t).abs()).fold(0.0f64, f64::max);
            assert!(max_diff < 1e-11, "transient step {step} sparse vs dense diff {max_diff:e}");
        }
        assert!(rt_sparse.scratch.a_cur.as_ref().unwrap().is_sparse());
        assert!(!rt_dense.scratch.a_cur.as_ref().unwrap().is_sparse());
        // Symbolic factorization should be built once and reused across steps/Newton iters
        let total_sym = rt_sparse.scratch.a_cur.as_ref().unwrap().symbolic_builds()
            + rt_sparse.scratch.a_trial.as_ref().unwrap().symbolic_builds()
            + rt_sparse.scratch.a_best.as_ref().unwrap().symbolic_builds();
        assert_eq!(total_sym, 1);

        // 2. Steady-state solve
        rt_sparse.steady().unwrap();
        rt_dense.steady().unwrap();
        let max_ss_diff =
            rt_sparse.nodes.iter().zip(&rt_dense.nodes).map(|(a, b)| (a.t - b.t).abs()).fold(0.0f64, f64::max);
        assert!(max_ss_diff < 1e-11, "steady sparse vs dense diff {max_ss_diff:e}");
    }

    /// Former heat net builder (own union-find, FE areas by connection), verbatim.
    #[allow(clippy::type_complexity)]
    fn legacy_heat_nets(
        project: &Project,
    ) -> (HashMap<(u32, String), usize>, Vec<Vec<(u32, String)>>, Vec<Vec<(u32, String)>>) {
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                r = p[r];
            }
            p[i] = r;
            r
        }
        let mut keys: Vec<(u32, String)> = vec![];
        for c in &project.components {
            for pt in crate::library::interfaces_of(c) {
                if pt.domain == Domain::Heat {
                    keys.push((c.id, pt.name.clone()));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        let mut fe_of: Vec<(usize, (u32, String))> = vec![];
        for con in &project.connections {
            let ka = (con.a.comp, con.a.interface.clone());
            let kb = (con.b.comp, con.b.interface.clone());
            match (idx.get(&ka), idx.get(&kb)) {
                (Some(&i), Some(&j)) => {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    parent[ri] = rj;
                }
                (Some(&i), None) if project.comp(kb.0).map(|c| c.kind == "fe_solid").unwrap_or(false) => {
                    fe_of.push((i, kb))
                }
                (None, Some(&j)) if project.comp(ka.0).map(|c| c.kind == "fe_solid").unwrap_or(false) => {
                    fe_of.push((j, ka))
                }
                _ => {}
            }
        }
        let mut root_net: HashMap<usize, usize> = HashMap::new();
        let mut net_of = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        let mut fe: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let n = *root_net.entry(r).or_insert_with(|| {
                members.push(vec![]);
                fe.push(vec![]);
                members.len() - 1
            });
            members[n].push(k.clone());
            net_of.insert(k.clone(), n);
        }
        for (i, area) in fe_of {
            let n = net_of[&keys[i]];
            if !fe[n].contains(&area) {
                fe[n].push(area);
            }
        }
        (net_of, members, fe)
    }

    /// Thermal and gas parts, an FE part and random wires between all interfaces, with duplicate, reversed and
    /// self connections, isolated parts and wires to interfaces that are not heat interfaces.
    fn random_heat_project(seed: u64) -> Project {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n
        };
        let mut p = Project::default();
        let mut ends: Vec<(u32, String)> = vec![];
        for i in 0..2 + next(9) {
            let kind = ["th_mass", "th_conduction", "th_convection", "gas_volume", "th_mass"][next(5)];
            let id = p.add(kind, [100.0 * i as f32, 0.0]);
            for pt in crate::library::interfaces_of(p.comp(id).unwrap()) {
                ends.push((id, pt.name.clone()));
            }
        }
        let fe = p.add("th_mass", [0.0, 200.0]);
        p.components.last_mut().unwrap().kind = "fe_solid".into();
        ends.push((fe, "area_1".into()));
        ends.push((fe, "area_2".into()));
        for _ in 0..next(18) {
            let (a, b) = (ends[next(ends.len())].clone(), ends[next(ends.len())].clone());
            let con = crate::model::Connection {
                a: crate::model::InterfaceRef { comp: a.0, interface: a.1 },
                b: crate::model::InterfaceRef { comp: b.0, interface: b.1 },
                pts: vec![],
                ends: None,
                auto_sides: false,
                free_segs: vec![],
            };
            if next(4) == 0 {
                p.connections.push(con.clone());
            }
            p.connections.push(con);
        }
        p
    }

    #[test]
    fn heat_nets_match_the_former_builder_on_generated_graphs() {
        for seed in 0..400u64 {
            let p = random_heat_project(seed);
            let (net_of, members, fe) = legacy_heat_nets(&p);
            let nets = HeatNets::new(&p);
            assert_eq!(nets.net_of, net_of, "seed {seed}");
            assert_eq!(nets.members, members, "seed {seed}");
            assert_eq!(nets.fe, fe, "seed {seed}");
            for (k, &n) in &net_of {
                assert_eq!(nets.net(k.0, &k.1), Some(n));
                assert_eq!(nets.wired(k.0, &k.1), members[n].len() > 1 || !fe[n].is_empty(), "seed {seed}");
            }
        }
    }
}

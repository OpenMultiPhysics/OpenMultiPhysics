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

use super::chem::{Chem, ChemKind, cached_eq_table};
use super::equil::Warm;
use super::nozzle_fv::eqtab::EqTable;
use super::rotary::{RotaryRotor, RotaryStats};
use super::thermo::{Mech, Mix};
use crate::model::FnSpec;
use rayon::prelude::*;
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

/// A rotating shaft seen by the gas network: angle, speed and acceleration (relative to the wired
/// housing body, if any) at the start of the study step, and the torque integral of the step.
#[derive(Clone, Debug, Default)]
pub struct Shaft {
    pub th0: f64,
    pub w0: f64,
    pub a0: f64,
    pub t_int: f64,
    /// (Chrono shaft, torque item); None: prescribed speed `w0`
    pub chrono: Option<(i32, i32)>,
    /// Chrono reaction shaft of the wired housing body (None when reacting on ground).
    /// Subtracted from the rotor shaft kinematics so gas machines see relative angular velocity
    /// `ω_rel = ω_shaft − ω_housing` and shaft-plus-casing mechanical power `τ·ω_rel` closes the
    /// first law with the gas enthalpy change.
    pub housing: Option<i32>,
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
    pub(super) q_int: f64,
    pub(super) ha_int: f64,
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
    /// precomputed 1 / (ac[i] * dx)
    inv_vol: Vec<f64>,
    /// conserved cell states (SoA): momentum ρu [n], total energy ρE [n], species ρY [n × ns]
    pub(super) u_ru: Vec<f64>,
    pub(super) u_re: Vec<f64>,
    pub(super) u_ry: Vec<f64>,
    /// RK2 stage-0 snapshots (reused)
    u0_ru: Vec<f64>,
    u0_re: Vec<f64>,
    u0_ry: Vec<f64>,
    /// interior stage residuals (SoA)
    r_ru: Vec<f64>,
    r_re: Vec<f64>,
    r_ry: Vec<f64>,
    /// end-boundary rates (written by pipe_ends / flow_rate / add_to, kept separate for LTS)
    bnd_ru: [f64; 2],
    bnd_re: [f64; 2],
    bnd_ry: [Vec<f64>; 2],
    /// conservative LTS boundary flux integrals over the coarse pipe step
    acc_ru: [f64; 2],
    acc_re: [f64; 2],
    acc_ry: [Vec<f64>; 2],
    /// true when end `e` is coupled by a Benson characteristic valve BC (skip reflecting wall)
    char_valve: [bool; 2],
    /// LTS state: true while this pipe is frozen during intermediate fine substeps
    lts_coarse: bool,
    lts_stride: usize,
    lts_elapsed: f64,
    pub prim: Vec<Prim>,
    pub mixes: Vec<Mix>,
    /// mass fractions at which `mixes[i]` was last evaluated (n × ns), to skip redundant `mix_into`
    mix_y: Vec<f64>,
    /// mass fractions of the cells (n × ns)
    pub y: Vec<f64>,
    /// cached shifting-equilibrium table for `ChemKind::Equilibrium` pipes
    eq_tab: Option<Arc<EqTable>>,
    eq_tab_builds: usize,
    eq_tab_cooldown: usize,
    /// per-cell warm-start potentials for `Equil::uv` fallback (disjoint per cell)
    eq_warm: Vec<Warm>,
    pub ends: [End; 2],
    pub friction: Friction,
    /// minor-loss coefficient per unit length
    pub k_len: f64,
    pub t_wall: Option<f64>,
    /// Optional Bartz (1957) rocket-nozzle convective wall heat-transfer geometry.
    pub bartz: Option<std::sync::Arc<super::nozzle::BartzSpec>>,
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
    pub(super) q_int: f64,
    pub(super) ha_int: f64,
    pub q_mean: f64,
    pub ha_mean: f64,
    /// Pre-allocated MUSCL limited-slope scratch (SoA).
    sl_rho: Vec<f64>,
    sl_u: Vec<f64>,
    sl_p: Vec<f64>,
    /// Peak pressure [Pa], instant [s], and axial cell-pressure snapshot [Pa] recorded over the run.
    pub peak_p_max: f64,
    pub peak_p_time: f64,
    pub peak_p_profile: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct Track {
    pub x_prev: f64,
    pub dist: f64,
    pub hist: Vec<(f64, f64)>,
}

/// Reference state of corrected turbomachine parameters (ISA sea level).
pub const TURBO_T_REF: f64 = 288.15;
pub const TURBO_P_REF: f64 = 101_325.0;

/// Post-processing state of a compressor or turbine: inlet stagnation state, speed and the history that the
/// corrected-parameter channels and the compressor map are computed from. Corrected mass flow
/// ṁ·√(T01/T_ref)/(p01/p_ref) and corrected speed N/√(T01/T_ref) follow Saravanamuttoo et al., *Gas Turbine Theory*.
#[derive(Clone, Debug, Default)]
pub struct TurboDiag {
    /// inlet stagnation temperature [K] and pressure [Pa] at the last evaluation
    pub t01: f64,
    pub p01: f64,
    /// gas constant of the inlet mixture [J/(kg K)]
    pub r_gas: f64,
    /// shaft speed magnitude [rad/s]
    pub w: f64,
    /// blade-speed ratio U/c_s (turbine) [-]
    pub bsr: f64,
    /// mechanical loss (bearing, windage) [W] (turbine)
    pub loss: f64,
    /// largest corrected speed seen at the output samples [rpm]
    pub n_corr_max: f64,
    /// operating trajectory samples (corrected mass flow [kg/s], pressure ratio [-], corrected speed [rpm])
    pub hist: Vec<[f64; 3]>,
    stride: usize,
    count: usize,
}

impl TurboDiag {
    fn theta(&self) -> f64 {
        if self.t01 > 0.0 { self.t01 / TURBO_T_REF } else { 1.0 }
    }
    fn delta(&self) -> f64 {
        if self.p01 > 0.0 { self.p01 / TURBO_P_REF } else { 1.0 }
    }
    /// Corrected mass flow ṁ·√θ/δ [kg/s].
    pub fn corr_flow(&self, mdot: f64) -> f64 {
        mdot * self.theta().sqrt() / self.delta()
    }
    /// Corrected speed N/√θ [rpm].
    pub fn corr_rpm(&self) -> f64 {
        self.w * 30.0 / std::f64::consts::PI / self.theta().sqrt()
    }
    /// Records one output sample (the history is thinned to at most 2000 points).
    fn sample(&mut self, mdot: f64, pr: f64) {
        let n = self.corr_rpm();
        if n > self.n_corr_max {
            self.n_corr_max = n;
        }
        if self.stride == 0 {
            self.stride = 1;
        }
        self.count += 1;
        if self.count % self.stride == 0 {
            self.hist.push([self.corr_flow(mdot), pr, n]);
            if self.hist.len() >= 2000 {
                let kept: Vec<[f64; 3]> = self.hist.iter().step_by(2).copied().collect();
                self.hist = kept;
                self.stride *= 2;
            }
        }
    }
    fn set_inlet(&mut self, t01: f64, p01: f64, r: f64, w: f64) {
        self.t01 = t01;
        self.p01 = p01;
        self.r_gas = r;
        self.w = w;
    }
}

pub enum FlowKind {
    Orifice {
        area: f64,
        open: FnSpec,
    },
    Valve {
        area: f64,
        f: FnSpec,
        cam: Option<(usize, f64)>,
        check: bool,
    },
    Nozzle {
        at: f64,
        ae: f64,
        thrust: f64,
        t_int: f64,
        body: Option<(i32, i32)>,
        ue: f64,
        me: f64,
    },
    Compressor {
        r_tip: f64,
        area: f64,
        len: f64,
        psi0: f64,
        hh: f64,
        w: f64,
        eta_max: f64,
        phi_opt: f64,
        phi_w: f64,
        shaft: usize,
        off: usize,
        eta: f64,
        pr: f64,
        power: f64,
        power_int: f64,
        power_mean: f64,
        phi: f64,
        diag: TurboDiag,
    },
    Turbine {
        area: f64,
        r_tip: f64,
        eta_max: f64,
        bsr_opt: f64,
        shaft: usize,
        /// mechanical efficiency (shaft power = η_m · gas power) and speed-squared drag coefficient [N·m·s²]
        eta_mech: f64,
        c_drag: f64,
        eta: f64,
        pr: f64,
        power: f64,
        power_int: f64,
        power_mean: f64,
        diag: TurboDiag,
    },
    Injector {
        flow: FnSpec,
        y: Vec<f64>,
        h: f64,
        total: f64,
    },
    Source {
        q: FnSpec,
    },
    /// intake (0) or exhaust (1) valve of a cylinder
    CylValve {
        cyl: usize,
        which: usize,
    },
    /// intake (0) or exhaust (1) port of a Wankel rotary rotor (couples 3 chambers to one port node)
    RotaryPort {
        rotor: usize,
        which: usize,
        g_ch: [f64; 3],
    },
    /// butterfly throttle body
    Throttle(super::engine::Throttle),
    /// timed fuel injector (port or direct)
    FuelInj(super::engine::Injector),
    /// live 1D exhaust catalyst monolith (DOC / NH3-SCR + optional wall-flow DPF)
    Catalyst(Box<LiveCatalyst>),
    /// live Faraday reactant/product gas sink/source for a coupled `echem_fuel_cell`
    FuelCellGas(LiveFuelCellGas),
}

/// Live transient exhaust catalyst monolith + optional wall-flow DPF element (`echem_catalyst_brick`)
/// wired between an upstream gas node `a` (`gas`) and downstream node `b` (`gas_out`), optionally
/// exchanging wall heat with a lumped thermal network node (`thermal`).
#[derive(Clone, Debug)]
pub struct LiveCatalyst {
    pub doc: Option<crate::electrochem::aftertreatment::CatalystBrick>,
    pub scr: Option<crate::electrochem::aftertreatment::CatalystBrick>,
    pub dpf: Option<crate::electrochem::aftertreatment::WallFlowDpf>,
    pub i_co: Option<usize>,
    pub i_co2: Option<usize>,
    pub i_o2: Option<usize>,
    pub i_no: Option<usize>,
    pub i_no2: Option<usize>,
    pub i_nh3: Option<usize>,
    pub i_h2o: Option<usize>,
    pub i_n2: Option<usize>,
    pub default_y_co: f64,
    pub default_y_no: f64,
    pub default_y_no2: f64,
    pub default_y_nh3: f64,
    /// Open cross-sectional flow area [m²] for minor inertial loss term.
    pub a_open: f64,
    /// Cached converted outlet mass fractions and specific total enthalpy [J/kg].
    pub y_out: Vec<f64>,
    pub h_out: f64,
    pub t_out: f64,
    pub t_solid: f64,
    pub dp_pa: f64,
    pub conv_co: f64,
    pub conv_nox: f64,
    pub y_co_out_ppm: f64,
    pub exotherm_w: f64,
    /// Wall heat entering the monolith solid from its thermal node [W] and conductance [W/K]
    /// (sign convention matching `Vol`/`Pipe`: positive = heat entering monolith FROM thermal node).
    pub q_mean: f64,
    pub ha_mean: f64,
    pub q_int: f64,
    pub ha_int: f64,
    /// Cumulative balance integrals for verification.
    pub m_tot_kg: f64,
    pub exotherm_j: f64,
    pub wall_heat_in_j: f64,
}

impl LiveCatalyst {
    pub fn set_wall_temp_k(&mut self, tw: f64) {
        if let Some(d) = self.doc.as_mut() {
            d.set_wall_temp_k(tw);
        }
        if let Some(s) = self.scr.as_mut() {
            s.set_wall_temp_k(tw);
        }
        if let Some(f) = self.dpf.as_mut() {
            f.cfg.t_ambient_k = tw.clamp(150.0, 2500.0);
        }
    }

    pub fn hydraulic_resistance(&self, rho_g: f64, mu_g: f64) -> f64 {
        let mut r = 0.0;
        if let Some(d) = self.doc.as_ref() {
            r += d.hydraulic_resistance_pa_s_kg(rho_g, mu_g);
        }
        if let Some(s) = self.scr.as_ref() {
            r += s.hydraulic_resistance_pa_s_kg(rho_g, mu_g);
        }
        if let Some(f) = self.dpf.as_ref() {
            r += f.hydraulic_resistance_pa_s_kg(rho_g, mu_g);
        }
        r.max(1e2)
    }

    pub fn mean_solid_temp(&self) -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0.0;
        if let Some(d) = self.doc.as_ref() {
            sum += d.mean_solid_temp_k();
            cnt += 1.0;
        }
        if let Some(s) = self.scr.as_ref() {
            sum += s.mean_solid_temp_k();
            cnt += 1.0;
        }
        if cnt > 0.0 {
            sum / cnt
        } else if let Some(f) = self.dpf.as_ref() {
            f.temp_k
        } else {
            self.t_solid
        }
    }

    pub fn total_wall_conductance(&self) -> f64 {
        let mut g = 0.0;
        if let Some(d) = self.doc.as_ref() {
            g += d.total_wall_conductance_w_k();
        }
        if let Some(s) = self.scr.as_ref() {
            g += s.total_wall_conductance_w_k();
        }
        if let Some(f) = self.dpf.as_ref() {
            g += f.cfg.ua_loss_w_k;
        }
        g
    }
}

/// Live Faraday species sink/source port coupling an `echem_fuel_cell` to a gas network volume.
#[derive(Clone, Debug)]
pub struct LiveFuelCellGas {
    pub comp_id: u32,
    /// `true` = anode (H2 consumer for PEMFC/SOFC, O2 producer for PEMWE);
    /// `false` = cathode (O2 consumer + H2O producer for PEMFC, H2 producer for PEMWE).
    pub is_anode: bool,
    pub is_electrolyzer: bool,
    pub mdot_h2: f64,
    pub mdot_o2: f64,
    pub mdot_h2o: f64,
    pub t_stack: f64,
    pub i_h2: Option<usize>,
    pub i_o2: Option<usize>,
    pub i_h2o: Option<usize>,
    pub total_h2: f64,
}

pub struct Flow {
    pub comp: String,
    pub a: NodeRef,
    pub b: Option<NodeRef>,
    pub cd: f64,
    pub kind: FlowKind,
    /// mass flow a → b of the current evaluation and per-node conductances |∂ṁ/∂p_a|, |∂ṁ/∂p_b| (time step)
    pub mdot: f64,
    g_a: f64,
    g_b: f64,
    /// Benson characteristic valve BC metadata: (pipe, end, vol, pipe_is_a)
    char_bc: Option<(usize, usize, usize, bool)>,
    pub mdot_int: f64,
    pub mdot_mean: f64,
    pub report: bool,
    /// signed mass flow a → b imposed on a `Source`, kg/s; replaces ρ·q
    pub mdot_set: Option<f64>,
}

#[derive(Clone, Debug)]
pub enum Comb {
    Motored,
    Wiebe {
        soc: f64,
        dur: f64,
        a: f64,
        m: f64,
        eta: f64,
    },
    /// spark ignition: start and duration of the Wiebe burn from the spark plug each cycle
    Spark {
        dur0: f64,
        a: f64,
        m: f64,
        eta: f64,
    },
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
    Piston {
        body: i32,
        block: Option<i32>,
        axis: [f64; 3],
        s_tdc: f64,
        s0: f64,
        v0: f64,
        a0: f64,
        f_int: f64,
        fns: (i32, i32),
        shaft: Option<usize>,
        th_prev: f64,
        w_est: f64,
    },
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
    /// High-pressure (compression + expansion) indicated work [J]
    pub cyc_work_gross: f64,
    /// Gas-exchange (pumping) indicated work [J] (0 for 2-stroke)
    pub cyc_work_pump: f64,
    pub cyc_fuel: f64,
    pub cyc_pmax: (f64, f64),
    pub cyc_q: f64,
    pub cyc_ca10: Option<f64>,
    pub cyc_ca50: Option<f64>,
    pub cyc_ca90: Option<f64>,
    /// Cumulative heat release trace `(phi_deg, Q_cum [J])` within current cycle (for CA10/CA50/CA90)
    pub cyc_q_trace: Vec<(f64, f64)>,
    /// Peak pressure rise rate `max(dp/dtheta)` [bar/deg] within current cycle
    pub cyc_dp_dtheta_max: f64,
    /// Previous `(phi_deg, p [Pa])` sample for finite-difference `dp/dtheta`
    pub cyc_p_prev: Option<(f64, f64)>,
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
    /// Gross (high-pressure compression + expansion loop) IMEP [Pa]
    pub imep_gross: f64,
    /// Pumping (gas-exchange loop) IMEP [Pa]
    pub imep_pump: f64,
    pub work: f64,
    pub fuel_energy: f64,
    /// fuel energy supplied to the combustion (LHV of the fuel at its start, before the combustion efficiency)
    pub fuel_supplied: f64,
    pub pmax: f64,
    pub pmax_deg: f64,
    pub ca10: f64,
    pub ca50: f64,
    pub ca90: f64,
    /// Burn duration `CA90 - CA10` [deg]
    pub burn_dur: f64,
    /// Peak pressure rise rate `max(dp/dtheta)` [bar/deg]
    pub dp_dtheta_max: f64,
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
    pub rotors: Vec<RotaryRotor>,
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
    /// Pre-allocated RK2 substep scratch buffers for volumes & compressors.
    x0: Vec<f64>,
    pub(super) fy_buf: Vec<f64>,
    hrr_sum: Vec<f64>,
    lts_strides: Vec<usize>,
    /// True once Benson characteristic valve BC topology has been classified.
    topo_ready: bool,
    /// True when pipe & volume primitives already match the current conserved state at `derived_t`.
    derived_pipes: bool,
    total_pipe_cells: usize,
    /// Lazily allocated per-worker private `Chem` instances (each owning its own Cantera phase)
    /// for multi-cylinder / multi-volume parallel Detailed kinetics without sharing Cantera state.
    chem_workers: Vec<Chem>,
    /// Per-volume warm-start cache for parallel pure-Rust element-potential equilibrium solves.
    vol_eq_warm: Vec<Warm>,
    /// Reusable scratch buffers for parallel multi-cylinder / multi-rotor rate evaluation.
    cyl_rate_buf: Vec<CylRateScratch>,
    rotary_rate_buf: Vec<RotaryRateScratch>,
    /// Macro-step integral accumulators for multi-rate gas sub-stepping (`gas_dt < macro_dt`).
    macro_acc: MacroAccum,
}

/// Accumulators for multi-substep gas integration (`gas_dt < macro_dt`) within one outer
/// co-simulation macro step.
///
/// Conservation laws across `n` sub-steps of durations `dt_k` (`sum dt_k = dt_macro`):
/// * Shaft angular impulse: `I_tau = sum_k ∫_{t_k}^{t_{k+1}} tau(t) dt` [N·m·s],
///   applied to Chrono as mean torque `tau_bar = I_tau / dt_macro` [N·m].
/// * Piston force impulse: `I_F = sum_k ∫_{t_k}^{t_{k+1}} F(t) dt` [N·s],
///   applied to Chrono as mean force `F_bar = I_F / dt_macro` [N].
/// * Nozzle thrust impulse: `I_T = sum_k ∫_{t_k}^{t_{k+1}} T(t) dt` [N·s],
///   applied to Chrono as mean thrust `T_bar = I_T / dt_macro` [N].
/// * Wall heat energy & conductance: `Q = sum_k ∫_{t_k}^{t_{k+1}} q_wall(t) dt` [J],
///   `H = sum_k ∫_{t_k}^{t_{k+1}} h·A(t) dt` [J/K], published to thermal as
///   `q_mean = Q / dt_macro` [W] and `ha_mean = H / dt_macro` [W/K].
/// * Chrono-coupled shaft and 3D piston kinematics continue smoothly across sub-steps
///   along the macro-step quadratic extrapolation `x(t0 + t_rel) = x0 + v0*t_rel + 0.5*a0*t_rel^2`.
///
/// Unused (`active == false`) on the `n_substeps == 1` fast path so equal-step runs stay bit-identical.
#[derive(Default)]
struct MacroAccum {
    active: bool,
    dt_sum: f64,
    shaft_kin0: Vec<(f64, f64, f64)>,
    piston_kin0: Vec<(f64, f64, f64)>,
    shaft_t_int: Vec<f64>,
    piston_f_int: Vec<f64>,
    nozzle_t_int: Vec<f64>,
    vol_q_int: Vec<f64>,
    vol_ha_int: Vec<f64>,
    vol_mdot_int: Vec<f64>,
    vol_hdot_int: Vec<f64>,
    vol_hrr_int: Vec<f64>,
    cyl_q_rate_int: Vec<f64>,
    pipe_q_int: Vec<f64>,
    pipe_ha_int: Vec<f64>,
    pipe_mdot_int: Vec<[f64; 2]>,
    flow_mdot_int: Vec<f64>,
    flow_power_int: Vec<f64>,
}

/// Pure read-only output of one cylinder's rate evaluation (scattered deterministically by `ci`).
#[derive(Clone, Copy, Default)]
struct CylRateScratch {
    torque: f64,
    t_fric: f64,
    force: f64,
    h_coef: f64,
    q_wall: f64,
    ha: f64,
    di_md: f64,
    di_hf: f64,
}

/// Pure read-only output of one rotary rotor's rate evaluation (scattered deterministically by `ri`).
#[derive(Clone, Copy, Default)]
struct RotaryRateScratch {
    t_ind: f64,
    t_fric: f64,
    t_net: f64,
    q_tot: f64,
    ha_tot: f64,
    ch_h: [f64; 3],
    ch_q: [f64; 3],
    ch_ha: [f64; 3],
    blowby_flow: f64,
    g_blowby: [f64; 3],
    /// Up to 3 apex-seal transfers `(up_vol, dn_vol, mdot, h_up)` in fixed `(0-1), (1-2), (2-0)` order.
    transfers: [(usize, usize, f64, f64); 3],
    n_transfers: usize,
}

// ------------------------------------------------------------------------------------------ physics helpers

/// Isentropic orifice flow function ψ(pr) (choked below the critical ratio, linearized near
/// pr = 1 for a finite conductance). Returns `(psi, slope_up, slope_dn)` where `slope_up` is
/// `∂(p0·ψ)/∂p0` and `slope_dn` is `|∂ψ/∂pr|` (zero when choked).
#[inline]
fn orifice_psi(pr: f64, g: f64) -> (f64, f64, f64) {
    let inv_g = 1.0 / g;
    let coeff = 2.0 * g / (g - 1.0);
    let eval_f = |r: f64| -> (f64, f64) {
        let r_ig = r.powf(inv_g);
        let psi = (coeff * (r_ig * r_ig - r * r_ig)).max(0.0).sqrt();
        (psi, r_ig)
    };
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    const LIN: f64 = 0.98;
    let pr = pr.clamp(0.0, 1.0);
    if pr <= crit {
        let (psi_c, _) = eval_f(crit);
        (psi_c, psi_c, 0.0)
    } else if pr > LIN {
        let (psi_lin, _) = eval_f(LIN);
        let slope = psi_lin / (1.0 - LIN);
        (slope * (1.0 - pr), slope, slope)
    } else {
        let (psi, r_ig) = eval_f(pr);
        let dpsi =
            if psi > 1e-12 { (((g + 1.0) * r_ig - 2.0 * r_ig * r_ig / pr) / ((g - 1.0) * psi)).max(0.0) } else { 0.0 };
        (psi, psi + pr * dpsi, dpsi)
    }
}

/// Flow function of a converging–diverging nozzle referred to the throat area, ψ(pr) with
/// ṁ = A_t · p0 / sqrt(R·T0) · ψ, for an exit-to-throat area ratio `ar`. The flow is isentropic and subsonic
/// down to the first critical back pressure p_sub (the exit-plane flow function ar·ψ_open of the static
/// pressure ratio, linearized near pr = 1 like [`orifice_psi`]); below it the throat is choked and the flow
/// does not depend on the back pressure (supersonic flow, or a normal shock in the diverging section).
/// Returns (ψ, conductance slope referred to the throat area).
fn nozzle_psi(pr: f64, g: f64, ar: f64) -> (f64, f64) {
    let inv_g = 1.0 / g;
    let coeff = 2.0 * g / (g - 1.0);
    let f = |r: f64| -> f64 {
        let r_ig = r.powf(inv_g);
        (coeff * (r_ig * r_ig - r * r_ig)).max(0.0).sqrt()
    };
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
    if ar * open >= psi_c { (psi_c, 0.0) } else { (ar * open, ar * slope) }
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
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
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
    let ss =
        if den.abs() > 1e-300 { (pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur)) / den } else { 0.5 * (ul + ur) };
    let star = |rk: f64, uk: f64, pk: f64, ek: f64, sk: f64, fk: [f64; 3]| -> [f64; 3] {
        let f = rk * (sk - uk) / (sk - ss);
        let us = [f, f * ss, f * (ek / rk + (ss - uk) * (ss + pk / (rk * (sk - uk))))];
        [fk[0] + sk * (us[0] - rk), fk[1] + sk * (us[1] - rk * uk), fk[2] + sk * (us[2] - ek)]
    };
    if ss >= 0.0 { star(rl, ul, pl, el, sl, fl) } else { star(rr, ur, pr, er, sr, fr) }
}

/// Sonic outflow pressure along the outgoing characteristic `u* = u_out + (q.p - p)/z = c(p)`
/// via safeguarded Newton (3–5 iterations instead of 50-iteration bisection).
#[inline]
fn sonic_outflow_p(q: &Prim, u_out: f64, z: f64, pv: f64) -> f64 {
    let g = q.gamma;
    let exp_c = (g - 1.0) / (2.0 * g);
    let inv_qp = 1.0 / q.p;
    let inv_z = 1.0 / z;
    let mut lo = pv;
    let mut hi = (q.p + z * u_out).max(pv * 1.01 + 1.0);
    // Ensure bracket covers the root
    let eval = |p: f64| -> (f64, f64) {
        let c = q.c * (p * inv_qp).max(1e-12).powf(exp_c);
        let u = u_out + (q.p - p) * inv_z;
        (u - c, -inv_z - exp_c * c / p.max(1e-12))
    };
    while eval(hi).0 > 0.0 && hi < 1e12 {
        hi *= 2.0;
    }
    let mut p = 0.5 * (lo + hi);
    for _ in 0..24 {
        let (f, df) = eval(p);
        if f > 0.0 {
            lo = p
        } else {
            hi = p
        }
        if (hi - lo) <= 1e-12 * p.max(1.0) || f.abs() <= 1e-11 * q.c {
            break;
        }
        let pn = p - f / df;
        p = if pn > lo && pn < hi { pn } else { 0.5 * (lo + hi) };
    }
    p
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
        q = Prim {
            rho: r2,
            u: u_out.copysign(q.u),
            p: p2,
            t: t2,
            c: (g * p2 / r2).sqrt(),
            gamma: g,
            h: mix.h(t2),
            cp: mix.cp(t2),
        };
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
            ps = sonic_outflow_p(&q, u_out, z, pv);
            us = u_out + (q.p - ps) / z;
            rs = q.rho * (ps / q.p).powf(1.0 / g);
            ts = ps / (rs * mix.r);
        }
        let h = mix.h(ts);
        let m = rs * us;
        return (m, m * us + ps, m * (h + 0.5 * us * us));
    }
    // inflow: p* where the stagnation acceleration meets the characteristic (safeguarded Newton)
    let cp = vm.cp(tv);
    let g = cp / (cp - vm.r);
    let alpha = (g - 1.0) / g;
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let inv_pv = 1.0 / pv;
    let inv_z = 1.0 / z;
    let c2 = 2.0 * cp * tv;
    let mut lo = pv * crit;
    let mut hi = pv;
    // Check choked limit at lo first
    let eval_in = |p: f64| -> (f64, f64, f64, f64) {
        let pr_a = (p * inv_pv).powf(alpha);
        let us = (c2 * (1.0 - pr_a).max(0.0)).sqrt();
        let uc = -(u_out + (q.p - p) * inv_z);
        let d_us = if us > 1e-12 { -0.5 * c2 * alpha * pr_a / (p * us) } else { -1e12 };
        (us - uc, d_us - inv_z, us, pr_a)
    };
    let (f_lo, _, us_lo, pra_lo) = eval_in(lo);
    let (ps, ui, pr_a) = if f_lo <= 0.0 {
        (lo, us_lo, pra_lo)
    } else {
        // Initial guess from quadratic linearization near pv: c2 * alpha * (1 - p/pv) ~ (uc)^2
        let mut p = (pv - (-u_star) * z * 0.5).clamp(lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo));
        let mut last_us = 0.0;
        let mut last_pra = 1.0;
        for _ in 0..24 {
            let (f, df, us, pra) = eval_in(p);
            last_us = us;
            last_pra = pra;
            if f > 0.0 {
                lo = p
            } else {
                hi = p
            }
            if (hi - lo) <= 1e-12 * pv || f.abs() <= 1e-11 * (us + 1.0) {
                break;
            }
            let pn = p - f / df;
            p = if pn > lo && pn < hi { pn } else { 0.5 * (lo + hi) };
        }
        (p, last_us, last_pra)
    };
    let ts = tv * pr_a;
    let rs = ps / (vm.r * ts);
    let m = -rs * ui;
    (m, rs * ui * ui + ps, m * hv)
}

/// Benson (1982) characteristic boundary condition for a partially-open valve/orifice/throttle of
/// effective area `cda` connecting a pipe end (`q`, `mix`, outward velocity `u_out`, face area
/// `a_end`) directly to a volume (`pv`, `tv`, `hv`, `vm`). Eliminates the O(1/dx) 0D end-cell
/// cavity stiffness so the pipe advances at its true acoustic CFL.
///
/// Returns `(mo_kg_s, fmom_N, fen_W, g_vol)` where `mo_kg_s > 0` leaves the pipe into the volume
/// and `g_vol = |∂ṁ/∂p_vol|` bounds only the volume's stability step (pipe end contributes 0).
fn orifice_char_vol(
    q: &Prim,
    mix: &Mix,
    u_out: f64,
    a_end: f64,
    pv: f64,
    tv: f64,
    hv: f64,
    vm: &Mix,
    cda: f64,
    check_block_out: bool,
    check_block_in: bool,
) -> (f64, f64, f64, f64) {
    let z = q.rho * q.c;
    let p_wall = (q.p + z * u_out).max(1e-6 * q.p);
    if cda <= 0.0 {
        return (0.0, p_wall * a_end, 0.0, 0.0);
    }
    // Supersonic pipe outflow with wide-open valve reduces directly to open_end.
    if u_out >= q.c && cda >= a_end && !check_block_out {
        let (mf, fm, fe) = open_end(q, mix, u_out, pv, tv, hv, vm);
        return (mf * a_end, fm * a_end, fe * a_end, 0.0);
    }
    if p_wall >= pv {
        // Outflow: pipe → volume
        if check_block_out || (p_wall - pv) <= 1e-12 * p_wall {
            return (0.0, p_wall * a_end, 0.0, 0.0);
        }
        let g = q.gamma;
        let inv_g = 1.0 / g;
        let g_exp = g / (g - 1.0);
        let inv_qp = 1.0 / q.p;
        let inv_z = 1.0 / z;
        // Minimum face pressure on the characteristic (pressure release or sonic outflow)
        let u_at_pv = (p_wall - pv) * inv_z;
        let r_at_pv = q.rho * (pv * inv_qp).max(1e-12).powf(inv_g);
        let c_at_pv = (g * pv / r_at_pv).sqrt();
        let p_min = if u_at_pv > c_at_pv { sonic_outflow_p(q, u_out, z, pv) } else { pv };

        let eval_out = |ps: f64| -> (f64, f64, f64, f64, f64, f64) {
            let us = ((p_wall - ps) * inv_z).max(0.0);
            let rs = q.rho * (ps * inv_qp).max(1e-12).powf(inv_g);
            let ts = ps / (rs * mix.r);
            let t0 = ts + 0.5 * us * us / q.cp;
            let p0 = ps * (t0 / ts).powf(g_exp);
            let (psi, _, slope_dn) = orifice_psi(pv / p0, g);
            let k = cda * p0 / (mix.r * t0).sqrt();
            let m_pipe = a_end * rs * us;
            let m_valve = k * psi;
            (m_pipe - m_valve, m_pipe, us, rs, ts, k * slope_dn / p0)
        };

        let (f_lo, m_lo, u_lo, r_lo, t_lo, g_lo) = eval_out(p_min);
        let (ps, mo, us, rs, ts, g_vol) = if f_lo <= 0.0 {
            // Valve wider than pipe capacity at p_min → open-end limit
            (p_min, m_lo, u_lo, r_lo, t_lo, g_lo)
        } else {
            // Root in (p_min, p_wall): F(p_min) > 0, F(p_wall) < 0
            let (mut lo, mut hi) = (p_min, p_wall);
            let (mut fl, mut fh) = (f_lo, eval_out(hi).0);
            let mut ps_best = 0.5 * (lo + hi);
            let mut out_best = eval_out(ps_best);
            for _ in 0..28 {
                let (fm, mp, um, rm, tm, gm) = out_best;
                if fm > 0.0 {
                    lo = ps_best;
                    fl = fm;
                } else {
                    hi = ps_best;
                    fh = fm;
                }
                if (hi - lo) <= 1e-11 * p_wall || fm.abs() <= 1e-10 * (mp + 1e-9) {
                    return (mp, (rm * um * um + ps_best) * a_end, mp * (mix.h(tm) + 0.5 * um * um), gm);
                }
                // Safeguarded secant / bisection
                let denom = fh - fl;
                let p_sec = if denom.abs() > 1e-30 { lo - fl * (hi - lo) / denom } else { 0.5 * (lo + hi) };
                let margin = 0.05 * (hi - lo);
                ps_best = if p_sec > lo + margin && p_sec < hi - margin { p_sec } else { 0.5 * (lo + hi) };
                out_best = eval_out(ps_best);
            }
            (ps_best, out_best.1, out_best.2, out_best.3, out_best.4, out_best.5)
        };
        let h = mix.h(ts);
        (mo, (rs * us * us + ps) * a_end, mo * (h + 0.5 * us * us), g_vol)
    } else {
        // Inflow: volume → pipe
        if check_block_in || (pv - p_wall) <= 1e-12 * pv {
            return (0.0, p_wall * a_end, 0.0, 0.0);
        }
        let cp = vm.cp(tv);
        let rv = vm.r;
        let g = cp / (cp - rv);
        let inv_z = 1.0 / z;
        // Effective flow area at pipe entrance cannot exceed pipe cross-section (2nd law)
        let a_eff = cda.min(a_end);
        let k_base = a_eff * pv / (rv * tv).sqrt();
        let inv_pv = 1.0 / pv;

        let eval_in = |ps: f64| -> (f64, f64, f64, f64, f64) {
            let u_in = ((ps - p_wall) * inv_z).max(0.0);
            // Constant-total-enthalpy entry into pipe face, capped at sonic inflow speed
            let t_sonic = 2.0 * tv / (g + 1.0);
            let c_sonic = (g * rv * t_sonic).sqrt();
            let u_eff = u_in.min(c_sonic);
            let ts = (tv - 0.5 * u_eff * u_eff / cp).max(t_sonic);
            let rs = ps / (rv * ts);
            let m_pipe = a_end * rs * u_eff;
            let (psi, slope_up, _) = orifice_psi(ps * inv_pv, g);
            let m_valve = k_base * psi;
            (m_pipe - m_valve, m_pipe, u_eff, rs, k_base * slope_up * inv_pv)
        };

        let mut lo = p_wall.max(1e-6 * pv);
        let mut hi = pv;
        let (mut fl, mut fh) = (eval_in(lo).0, eval_in(hi).0);
        let mut ps = if (fh - fl).abs() > 1e-30 {
            let s = lo - fl * (hi - lo) / (fh - fl);
            if s > lo && s < hi { s } else { 0.5 * (lo + hi) }
        } else {
            0.5 * (lo + hi)
        };
        let mut res = eval_in(ps);
        for _ in 0..28 {
            let (fm, mp, ue, rs, gv) = res;
            if fm < 0.0 {
                lo = ps;
                fl = fm;
            } else {
                hi = ps;
                fh = fm;
            }
            if (hi - lo) <= 1e-11 * pv || fm.abs() <= 1e-10 * (mp + 1e-9) {
                let mo = -mp;
                return (mo, (rs * ue * ue + ps) * a_end, mo * hv, gv);
            }
            let denom = fh - fl;
            let p_sec = if denom.abs() > 1e-30 { lo - fl * (hi - lo) / denom } else { 0.5 * (lo + hi) };
            let margin = 0.05 * (hi - lo);
            ps = if p_sec > lo + margin && p_sec < hi - margin { p_sec } else { 0.5 * (lo + hi) };
            res = eval_in(ps);
        }
        let (_, mp, ue, rs, gv) = res;
        let mo = -mp;
        (mo, (rs * ue * ue + ps) * a_end, mo * hv, gv)
    }
}

/// Prandtl^0.4 for Pr = 0.7 (Dittus–Boelter pipe wall heat transfer).
const PR_04: f64 = 0.8670397848058511;

impl Pipe {
    #[inline]
    fn clear_bnd(&mut self) {
        self.bnd_ru = [0.0; 2];
        self.bnd_re = [0.0; 2];
        self.bnd_ry[0].fill(0.0);
        self.bnd_ry[1].fill(0.0);
    }

    #[inline]
    fn clear_acc(&mut self) {
        self.acc_ru = [0.0; 2];
        self.acc_re = [0.0; 2];
        self.acc_ry[0].fill(0.0);
        self.acc_ry[1].fill(0.0);
    }

    #[inline]
    fn accumulate_bnd(&mut self, w: f64) {
        for e in 0..2 {
            self.acc_ru[e] += w * self.bnd_ru[e];
            self.acc_re[e] += w * self.bnd_re[e];
            let acc = &mut self.acc_ry[e];
            let bnd = &self.bnd_ry[e];
            for (a, &b) in acc.iter_mut().zip(bnd.iter()) {
                *a += w * b;
            }
        }
    }

    #[inline]
    fn apply_bnd_to_r(&mut self, ns: usize) {
        if self.n == 0 {
            return;
        }
        for e in 0..2 {
            let c = if e == 0 { 0 } else { self.n - 1 };
            self.r_ru[c] += self.bnd_ru[e];
            self.r_re[c] += self.bnd_re[e];
            let dst = &mut self.r_ry[c * ns..(c + 1) * ns];
            let src = &self.bnd_ry[e];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        }
    }

    #[inline]
    fn apply_acc_avg_to_r(&mut self, inv_h: f64, ns: usize) {
        if self.n == 0 {
            return;
        }
        for e in 0..2 {
            let c = if e == 0 { 0 } else { self.n - 1 };
            self.r_ru[c] += self.acc_ru[e] * inv_h;
            self.r_re[c] += self.acc_re[e] * inv_h;
            let dst = &mut self.r_ry[c * ns..(c + 1) * ns];
            let src = &self.acc_ry[e];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * inv_h;
            }
        }
    }

    #[inline]
    fn cfl_step(&self, cfl: f64) -> f64 {
        let mut max_spd = 1e-12_f64;
        for q in &self.prim {
            let s = q.u.abs() + q.c;
            if s > max_spd {
                max_spd = s;
            }
        }
        cfl * self.dx / max_spd
    }

    #[inline]
    fn derive_cell(
        comp: &str,
        n: usize,
        i: usize,
        ns: usize,
        mech: &Mech,
        u_ru: f64,
        u_re: f64,
        u_ry_i: &[f64],
        y_i: &mut [f64],
        mix_y_i: &mut [f64],
        mix_i: &mut Mix,
        prim_i: &mut Prim,
    ) -> Result<(), String> {
        let mut rho = 0.0;
        for &v in &u_ry_i[..ns] {
            rho += v.max(0.0);
        }
        if !(rho > 1e-9) || !rho.is_finite() {
            return Err(format!("{comp}: vacuum or divergence in cell {} of {n} (density {rho:e})", i + 1));
        }
        let inv_rho = 1.0 / rho;
        let mut y_changed = false;
        for k in 0..ns {
            let yk = u_ry_i[k].max(0.0) * inv_rho;
            y_i[k] = yk;
            if (yk - mix_y_i[k]).abs() > 1e-12 {
                y_changed = true;
            }
        }
        if y_changed {
            mix_y_i.copy_from_slice(y_i);
            mech.mix_into(y_i, mix_i);
        }
        let u = u_ru * inv_rho;
        let e = u_re * inv_rho - 0.5 * u * u;
        let (tt, h, cp, gamma) = mix_i.state_from_e(e, prim_i.t);
        let pr = rho * mix_i.r * tt;
        if !pr.is_finite() || tt > 8500.0 || tt < 61.0 {
            return Err(format!("{comp}: gas state out of range in cell {} (T = {tt:.0} K, u = {u:.0} m/s)", i + 1));
        }
        *prim_i = Prim { rho, u, p: pr, t: tt, c: (gamma * pr * inv_rho).sqrt(), gamma, h, cp };
        Ok(())
    }

    fn derive_cells(&mut self, mech: &Mech, ns: usize, allow_par: bool) -> Result<(), String> {
        let n = self.n;
        let comp = self.comp.as_str();
        let budget = if allow_par && n >= 256 && n * ns >= 4096 { crate::run::thread_budget() } else { 1 };
        if budget >= 2 {
            let chunk = (n / budget).max(64);
            let u_ru = &self.u_ru;
            let u_re = &self.u_re;
            let u_ry = &self.u_ry;
            self.prim
                .par_chunks_mut(chunk)
                .zip(self.mixes.par_chunks_mut(chunk))
                .zip(self.y.par_chunks_mut(chunk * ns))
                .zip(self.mix_y.par_chunks_mut(chunk * ns))
                .enumerate()
                .try_for_each(|(ci, (((prim_c, mix_c), y_c), mix_y_c))| {
                    let i0 = ci * chunk;
                    for j in 0..prim_c.len() {
                        let i = i0 + j;
                        let b = j * ns;
                        let ub = i * ns;
                        Self::derive_cell(
                            comp,
                            n,
                            i,
                            ns,
                            mech,
                            u_ru[i],
                            u_re[i],
                            &u_ry[ub..ub + ns],
                            &mut y_c[b..b + ns],
                            &mut mix_y_c[b..b + ns],
                            &mut mix_c[j],
                            &mut prim_c[j],
                        )?;
                    }
                    Ok(())
                })
        } else {
            for i in 0..n {
                let base = i * ns;
                Self::derive_cell(
                    comp,
                    n,
                    i,
                    ns,
                    mech,
                    self.u_ru[i],
                    self.u_re[i],
                    &self.u_ry[base..base + ns],
                    &mut self.y[base..base + ns],
                    &mut self.mix_y[base..base + ns],
                    &mut self.mixes[i],
                    &mut self.prim[i],
                )?;
            }
            Ok(())
        }
    }

    fn interior_rates(&mut self, ns: usize, allow_par: bool) {
        let n = self.n;
        self.r_ru.fill(0.0);
        self.r_re.fill(0.0);
        self.r_ry.fill(0.0);
        if n == 0 {
            self.q_now = 0.0;
            self.ha_now = 0.0;
            return;
        }
        self.sl_rho[0] = 0.0;
        self.sl_u[0] = 0.0;
        self.sl_p[0] = 0.0;
        self.sl_rho[n - 1] = 0.0;
        self.sl_u[n - 1] = 0.0;
        self.sl_p[n - 1] = 0.0;
        for i in 1..n.saturating_sub(1) {
            let (a, b, c) = (&self.prim[i - 1], &self.prim[i], &self.prim[i + 1]);
            self.sl_rho[i] = minmod(b.rho - a.rho, c.rho - b.rho);
            self.sl_u[i] = minmod(b.u - a.u, c.u - b.u);
            self.sl_p[i] = minmod(b.p - a.p, c.p - b.p);
        }
        let mix = &self.mixes;
        let prim = &self.prim;
        let sl_rho = &self.sl_rho;
        let sl_u = &self.sl_u;
        let sl_p = &self.sl_p;
        let af = &self.af;
        let ac = &self.ac;
        let dh = &self.dh;
        let inv_vol = &self.inv_vol;
        let y_all = &self.y;
        let dx = self.dx;
        let need_visc = !matches!(self.friction, Friction::None | Friction::Darcy(_)) || self.t_wall.is_some();
        let friction = self.friction;
        let k_len = self.k_len;
        let t_wall = self.t_wall;
        let bartz = self.bartz.as_deref();
        let bartz_st = if bartz.is_some() && t_wall.is_some() {
            let q0 = &prim[0];
            let t0_st = q0.t + 0.5 * q0.u * q0.u / q0.cp.max(1.0);
            let g0 = q0.gamma.max(1.05);
            let p0_st = q0.p * (t0_st / q0.t.max(1.0)).powf(g0 / (g0 - 1.0).max(0.05));
            let r_gas = q0.cp * (g0 - 1.0) / g0;
            let cs_st = (g0 * r_gas * t0_st.max(1.0)).sqrt()
                / (g0 * (2.0 / (g0 + 1.0)).powf(0.5 * (g0 + 1.0) / (g0 - 1.0)));
            let mu0 = super::thermo::viscosity(t0_st);
            Some((p0_st, t0_st, cs_st, mu0, q0.cp, g0))
        } else {
            None
        };

        #[inline(always)]
        fn face_state(
            prim: &[Prim],
            mix: &[Mix],
            sl_rho: &[f64],
            sl_u: &[f64],
            sl_p: &[f64],
            i: usize,
            side: f64,
        ) -> (f64, f64, f64, f64, f64) {
            let q = &prim[i];
            let hs = 0.5 * side;
            let rho = (q.rho + hs * sl_rho[i]).max(1e-6 * q.rho);
            let u = q.u + hs * sl_u[i];
            let pr = (q.p + hs * sl_p[i]).max(1e-6 * q.p);
            let inv_rho = 1.0 / rho;
            let p_over_rho = pr * inv_rho;
            let tt = p_over_rho / mix[i].r;
            let dt_f = tt - q.t;
            // Linearized e(T) = e(T_c) + c_v(T_c)*(T - T_c) = h(T_c) + c_p(T_c)*(T - T_c) - p/rho
            // avoids touching the 656-byte Mix polynomial for smooth gradients (|dT| < 50 K).
            let e = if dt_f.abs() < 50.0 { q.h + q.cp * dt_f - p_over_rho } else { mix[i].e(tt) };
            (rho, u, pr, (q.gamma * p_over_rho).sqrt(), rho * (e + 0.5 * u * u))
        }

        #[inline(always)]
        fn cell_sources(
            i: usize,
            q: &Prim,
            iv: f64,
            af: &[f64],
            ac: &[f64],
            dh: &[f64],
            dx: f64,
            need_visc: bool,
            friction: Friction,
            k_len: f64,
            t_wall: Option<f64>,
            bartz: Option<&super::nozzle::BartzSpec>,
            bartz_st: Option<(f64, f64, f64, f64, f64, f64)>,
            r_ru_i: &mut f64,
            r_re_i: &mut f64,
            q_sum: &mut f64,
            ha_sum: &mut f64,
        ) {
            let da = af[i + 1] - af[i];
            if da != 0.0 {
                *r_ru_i += q.p * da * iv;
            }
            let d = dh[i];
            let (mu, re) = if need_visc {
                let mu = super::thermo::viscosity(q.t);
                (mu, q.rho * q.u.abs() * d / mu)
            } else {
                (0.0, 0.0)
            };
            let fd = match friction {
                Friction::None => 0.0,
                Friction::Darcy(f) => f,
                Friction::Blasius => {
                    let re_eff = re.max(1.0);
                    if re <= 2300.0 {
                        64.0 / re_eff
                    } else if re >= 4000.0 {
                        0.316 / re_eff.sqrt().sqrt()
                    } else {
                        let w = (re - 2300.0) * (1.0 / 1700.0);
                        (1.0 - w) * (64.0 / re_eff) + w * (0.316 / re_eff.sqrt().sqrt())
                    }
                }
            };
            let kk = fd / d + k_len;
            if kk > 0.0 {
                *r_ru_i -= 0.5 * kk * q.rho * q.u * q.u.abs();
            }
            if let Some(tw) = t_wall {
                if let (Some(bz), Some((p0_st, t0_st, cs_st, mu0, cp0, g0))) = (bartz, bartz_st) {
                    let mach = q.u.abs() / q.c.max(1.0);
                    let (hg, taw) = bz.eval_cell(i, p0_st, t0_st, cs_st, mu0, cp0, g0, q.t, mach, tw);
                    let da_w = bz.da_wall.get(i).copied().unwrap_or(PI * d * dx);
                    let ha_i = hg * da_w;
                    let q_i = ha_i * (tw - taw);
                    *r_re_i += q_i * iv;
                    *q_sum += q_i;
                    *ha_sum += ha_i;
                } else {
                    let pr_n: f64 = 0.7;
                    let nu = if re <= 2300.0 {
                        3.66
                    } else if re >= 4000.0 {
                        0.023 * re.powf(0.8) * PR_04
                    } else {
                        let w = (re - 2300.0) * (1.0 / 1700.0);
                        (1.0 - w) * 3.66 + w * 0.023 * re.powf(0.8) * PR_04
                    };
                    let k = mu * q.cp / pr_n;
                    let hv = nu * k * 4.0 / (d * d);
                    let dt_w = tw - q.t;
                    *r_re_i += hv * dt_w;
                    let vol = ac[i] * dx;
                    *q_sum += hv * vol * dt_w;
                    *ha_sum += hv * vol;
                }
            }
        }

        let budget = if allow_par && n >= 256 && n * ns >= 4096 { crate::run::thread_budget() } else { 1 };
        if budget >= 2 {
            let chunk = (n / budget).max(64);
            let (q_sum, ha_sum) = self
                .r_ru
                .par_chunks_mut(chunk)
                .zip(self.r_re.par_chunks_mut(chunk))
                .zip(self.r_ry.par_chunks_mut(chunk * ns))
                .enumerate()
                .map(|(ci, ((ru_c, re_c), ry_c))| {
                    let c0 = ci * chunk;
                    let len = ru_c.len();
                    let c1 = c0 + len;
                    // Left boundary face of this chunk (contributes +flux to cell c0)
                    if c0 > 0 {
                        let f = c0;
                        let fl = hllc(
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f - 1, 1.0),
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f, -1.0),
                        );
                        let up = if fl[0] >= 0.0 { f - 1 } else { f };
                        let fy = &y_all[up * ns..(up + 1) * ns];
                        let a = af[f];
                        let ivr = inv_vol[f];
                        ru_c[0] += a * fl[1] * ivr;
                        re_c[0] += a * fl[2] * ivr;
                        let a_mr = a * fl[0] * ivr;
                        for k in 0..ns {
                            ry_c[k] += a_mr * fy[k];
                        }
                    }
                    // Interior faces strictly inside this chunk
                    for f in (c0 + 1)..c1 {
                        let fl = hllc(
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f - 1, 1.0),
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f, -1.0),
                        );
                        let up = if fl[0] >= 0.0 { f - 1 } else { f };
                        let fy = &y_all[up * ns..(up + 1) * ns];
                        let a = af[f];
                        let ivl = inv_vol[f - 1];
                        let ivr = inv_vol[f];
                        let am = a * fl[1];
                        let ae = a * fl[2];
                        let jl = f - 1 - c0;
                        let jr = f - c0;
                        ru_c[jl] -= am * ivl;
                        re_c[jl] -= ae * ivl;
                        ru_c[jr] += am * ivr;
                        re_c[jr] += ae * ivr;
                        let a_m = a * fl[0];
                        let a_ml = a_m * ivl;
                        let a_mr = a_m * ivr;
                        let ol = jl * ns;
                        let or = jr * ns;
                        for k in 0..ns {
                            let yk = fy[k];
                            ry_c[ol + k] -= a_ml * yk;
                            ry_c[or + k] += a_mr * yk;
                        }
                    }
                    // Right boundary face of this chunk (contributes -flux to cell c1 - 1)
                    if c1 < n {
                        let f = c1;
                        let fl = hllc(
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f - 1, 1.0),
                            face_state(prim, mix, sl_rho, sl_u, sl_p, f, -1.0),
                        );
                        let up = if fl[0] >= 0.0 { f - 1 } else { f };
                        let fy = &y_all[up * ns..(up + 1) * ns];
                        let a = af[f];
                        let ivl = inv_vol[f - 1];
                        let jl = len - 1;
                        ru_c[jl] -= a * fl[1] * ivl;
                        re_c[jl] -= a * fl[2] * ivl;
                        let a_ml = a * fl[0] * ivl;
                        let ol = jl * ns;
                        for k in 0..ns {
                            ry_c[ol + k] -= a_ml * fy[k];
                        }
                    }
                    let (mut qs, mut has) = (0.0, 0.0);
                    for j in 0..len {
                        let i = c0 + j;
                        cell_sources(
                            i,
                            &prim[i],
                            inv_vol[i],
                            af,
                            ac,
                            dh,
                            dx,
                            need_visc,
                            friction,
                            k_len,
                            t_wall,
                            bartz,
                            bartz_st,
                            &mut ru_c[j],
                            &mut re_c[j],
                            &mut qs,
                            &mut has,
                        );
                    }
                    (qs, has)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            self.q_now = q_sum;
            self.ha_now = ha_sum;
            return;
        }

        for f in 1..n {
            let fl = hllc(
                face_state(prim, mix, sl_rho, sl_u, sl_p, f - 1, 1.0),
                face_state(prim, mix, sl_rho, sl_u, sl_p, f, -1.0),
            );
            let up = if fl[0] >= 0.0 { f - 1 } else { f };
            let fy = &y_all[up * ns..(up + 1) * ns];
            let a = af[f];
            let ivl = inv_vol[f - 1];
            let ivr = inv_vol[f];
            let am = a * fl[1];
            let ae = a * fl[2];
            self.r_ru[f - 1] -= am * ivl;
            self.r_re[f - 1] -= ae * ivl;
            self.r_ru[f] += am * ivr;
            self.r_re[f] += ae * ivr;
            let a_m = a * fl[0];
            let a_ml = a_m * ivl;
            let a_mr = a_m * ivr;
            let ol = (f - 1) * ns;
            let or = f * ns;
            for k in 0..ns {
                let yk = fy[k];
                self.r_ry[ol + k] -= a_ml * yk;
                self.r_ry[or + k] += a_mr * yk;
            }
        }
        // Sources: area change, friction, wall heat
        let (mut q_sum, mut ha_sum) = (0.0, 0.0);
        for i in 0..n {
            cell_sources(
                i,
                &prim[i],
                inv_vol[i],
                af,
                ac,
                dh,
                dx,
                need_visc,
                friction,
                k_len,
                t_wall,
                bartz,
                bartz_st,
                &mut self.r_ru[i],
                &mut self.r_re[i],
                &mut q_sum,
                &mut ha_sum,
            );
        }
        self.q_now = q_sum;
        self.ha_now = ha_sum;
    }

    #[inline]
    fn rk2_save_u0(&mut self) {
        self.u0_ru.copy_from_slice(&self.u_ru);
        self.u0_re.copy_from_slice(&self.u_re);
        self.u0_ry.copy_from_slice(&self.u_ry);
    }

    #[inline]
    fn rk2_stage1(&mut self, h: f64, ns: usize) {
        self.apply_bnd_to_r(ns);
        self.rk2_save_u0();
        for ((u, &u0), &r) in self.u_ru.iter_mut().zip(&self.u0_ru).zip(&self.r_ru) {
            *u = u0 + h * r;
        }
        for ((u, &u0), &r) in self.u_re.iter_mut().zip(&self.u0_re).zip(&self.r_re) {
            *u = u0 + h * r;
        }
        for ((u, &u0), &r) in self.u_ry.iter_mut().zip(&self.u0_ry).zip(&self.r_ry) {
            *u = u0 + h * r;
        }
    }

    #[inline]
    fn rk2_stage2(&mut self, h: f64, ns: usize) {
        self.apply_bnd_to_r(ns);
        for ((u, &u0), &r) in self.u_ru.iter_mut().zip(&self.u0_ru).zip(&self.r_ru) {
            *u = 0.5 * (u0 + *u + h * r);
        }
        for ((u, &u0), &r) in self.u_re.iter_mut().zip(&self.u0_re).zip(&self.r_re) {
            *u = 0.5 * (u0 + *u + h * r);
        }
        for ((u, &u0), &r) in self.u_ry.iter_mut().zip(&self.u0_ry).zip(&self.r_ry) {
            *u = 0.5 * (u0 + *u + h * r);
        }
    }

    /// Completes a conservative LTS SSP-RK2 macro-step of duration `h_coarse` for a coarse pipe
    /// whose stage-0 interior rate is already in `self.r_*` and whose time-integrated boundary
    /// fluxes over `h_coarse` are in `self.acc_*`.
    fn rk2_finish_coarse(&mut self, h_coarse: f64, mech: &Mech, ns: usize, allow_par: bool) -> Result<(), String> {
        let inv_h = 1.0 / h_coarse;
        // Stage 1: u1 = u0 + H * (r_int_0 + acc / H)
        self.apply_acc_avg_to_r(inv_h, ns);
        for ((u, &u0), &r) in self.u_ru.iter_mut().zip(&self.u0_ru).zip(&self.r_ru) {
            *u = u0 + h_coarse * r;
        }
        for ((u, &u0), &r) in self.u_re.iter_mut().zip(&self.u0_re).zip(&self.r_re) {
            *u = u0 + h_coarse * r;
        }
        for ((u, &u0), &r) in self.u_ry.iter_mut().zip(&self.u0_ry).zip(&self.r_ry) {
            *u = u0 + h_coarse * r;
        }
        self.derive_cells(mech, ns, allow_par)?;
        // Stage 2: interior rate at u1 + exact same time-averaged boundary flux acc / H
        self.interior_rates(ns, allow_par);
        self.apply_acc_avg_to_r(inv_h, ns);
        for ((u, &u0), &r) in self.u_ru.iter_mut().zip(&self.u0_ru).zip(&self.r_ru) {
            *u = 0.5 * (u0 + *u + h_coarse * r);
        }
        for ((u, &u0), &r) in self.u_re.iter_mut().zip(&self.u0_re).zip(&self.r_re) {
            *u = 0.5 * (u0 + *u + h_coarse * r);
        }
        for ((u, &u0), &r) in self.u_ry.iter_mut().zip(&self.u0_ry).zip(&self.r_ry) {
            *u = 0.5 * (u0 + *u + h_coarse * r);
        }
        self.derive_cells(mech, ns, allow_par)?;
        self.clear_acc();
        self.lts_coarse = false;
        self.lts_elapsed = 0.0;
        Ok(())
    }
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
        Runtime {
            mech,
            chem,
            ns,
            cfl: 0.8,
            chem_tmin: 700.0,
            fuel_y: None,
            vols: vec![],
            pipes: vec![],
            flows: vec![],
            cyls: vec![],
            rotors: vec![],
            lifts: vec![],
            shafts: vec![],
            mics: vec![],
            ecus: vec![],
            x: vec![],
            r: vec![],
            t: 0.0,
            substeps: 0,
            out: vec![],
            labels: vec![],
            report_species: vec![],
            pure: false,
            log: vec![],
            pending_torque: vec![],
            last_dt: 1.0,
            saved_live: std::collections::HashMap::new(),
            live_locked: std::collections::HashSet::new(),
            x0: vec![],
            fy_buf: vec![0.0; ns],
            hrr_sum: vec![],
            lts_strides: vec![],
            topo_ready: false,
            derived_pipes: false,
            total_pipe_cells: 0,
            chem_workers: vec![],
            vol_eq_warm: vec![],
            cyl_rate_buf: vec![],
            rotary_rate_buf: vec![],
            macro_acc: MacroAccum::default(),
        }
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
    pub fn add_vol(
        &mut self,
        comp: &str,
        tag: &str,
        v: f64,
        p: f64,
        t: f64,
        y: Vec<f64>,
        fixed: Option<(FnSpec, FnSpec)>,
    ) -> usize {
        let off = if fixed.is_some() { usize::MAX } else { self.x.len() };
        let mix = self.mech.mix(&y);
        let rho = p / (mix.r * t);
        let m = rho * v.max(1e-12);
        if fixed.is_none() {
            self.x.push(m * mix.e(t));
            self.x.extend(y.iter().map(|yk| yk * m));
        }
        self.vols.push(Vol {
            comp: comp.into(),
            tag: tag.into(),
            fixed,
            v,
            dvdt: 0.0,
            off,
            p,
            t,
            rho,
            m,
            h: mix.h(t),
            y,
            mix: Some(mix),
            wall: None,
            chem: ChemKind::None,
            chem_t0: 0.0,
            q_wall: 0.0,
            ha_now: 0.0,
            q_int: 0.0,
            ha_int: 0.0,
            q_mean: 0.0,
            ha_mean: 0.0,
            hrr: 0.0,
            junction: false,
            cyl: None,
            thru: 0.0,
            mdot_acc: 0.0,
            hdot_acc: 0.0,
            mdot_int: 0.0,
            hdot_int: 0.0,
            mdot_mean: 0.0,
            hdot_mean: 0.0,
            report: true,
        });
        self.vols.len() - 1
    }

    /// Adds a pipe from its face areas (n + 1) and length; initial uniform state.
    pub fn add_pipe(&mut self, comp: &str, len: f64, af: Vec<f64>, p: f64, t: f64, u: f64, y: &[f64]) -> usize {
        let n = af.len() - 1;
        let dx = len / n as f64;
        let ac: Vec<f64> = (0..n).map(|i| 0.5 * (af[i] + af[i + 1])).collect();
        let dh: Vec<f64> = ac.iter().map(|a| (4.0 * a / PI).sqrt()).collect();
        let inv_vol: Vec<f64> = ac.iter().map(|a| 1.0 / (a * dx)).collect();
        let mix = self.mech.mix(y);
        let rho = p / (mix.r * t);
        let ru0 = rho * u;
        let re0 = rho * (mix.e(t) + 0.5 * u * u);
        let ns = self.ns;
        let u_ry: Vec<f64> = (0..n).flat_map(|_| y.iter().map(move |yk| yk * rho)).collect();
        self.total_pipe_cells += n;
        self.topo_ready = false;
        self.derived_pipes = false;
        self.pipes.push(Pipe {
            comp: comp.into(),
            n,
            dx,
            len,
            af,
            ac,
            dh,
            inv_vol,
            u_ru: vec![ru0; n],
            u_re: vec![re0; n],
            u_ry,
            u0_ru: vec![0.0; n],
            u0_re: vec![0.0; n],
            u0_ry: vec![0.0; n * ns],
            r_ru: vec![0.0; n],
            r_re: vec![0.0; n],
            r_ry: vec![0.0; n * ns],
            bnd_ru: [0.0; 2],
            bnd_re: [0.0; 2],
            bnd_ry: [vec![0.0; ns], vec![0.0; ns]],
            acc_ru: [0.0; 2],
            acc_re: [0.0; 2],
            acc_ry: [vec![0.0; ns], vec![0.0; ns]],
            char_valve: [false; 2],
            lts_coarse: false,
            lts_stride: 1,
            lts_elapsed: 0.0,
            prim: vec![Prim { rho, u, p, t, c: mix.sound(t), gamma: mix.gamma(t), h: mix.h(t), cp: mix.cp(t) }; n],
            mixes: vec![mix; n],
            mix_y: (0..n).flat_map(|_| y.iter().copied()).collect(),
            y: (0..n).flat_map(|_| y.iter().copied()).collect(),
            eq_tab: None,
            eq_tab_builds: 0,
            eq_tab_cooldown: 0,
            eq_warm: vec![],
            ends: [End::Wall, End::Wall],
            friction: Friction::None,
            k_len: 0.0,
            t_wall: None,
            bartz: None,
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
            sl_rho: vec![0.0; n],
            sl_u: vec![0.0; n],
            sl_p: vec![0.0; n],
            peak_p_max: p,
            peak_p_time: 0.0,
            peak_p_profile: vec![p; n],
        });
        self.pipes.len() - 1
    }

    /// Overwrites the state of pipe cells [x0, x1] with (p, T, u, Y).
    pub fn set_cells(&mut self, pipe: usize, x0: f64, x1: f64, p: f64, t: f64, u: f64, y: &[f64]) {
        let ns = self.ns;
        let mix = self.mech.mix(y);
        let rho = p / (mix.r * t);
        let ru = rho * u;
        let re = rho * (mix.e(t) + 0.5 * u * u);
        let pp = &mut self.pipes[pipe];
        let (n, dx) = (pp.n, pp.dx);
        for i in 0..n {
            let xc = (i as f64 + 0.5) * dx;
            if xc < x0 || xc > x1 {
                continue;
            }
            pp.u_ru[i] = ru;
            pp.u_re[i] = re;
            let base = i * ns;
            for k in 0..ns {
                pp.u_ry[base + k] = rho * y[k];
            }
        }
        self.derived_pipes = false;
    }

    pub fn add_flow(&mut self, comp: &str, a: NodeRef, b: Option<NodeRef>, cd: f64, kind: FlowKind) -> usize {
        let kind = match kind {
            FlowKind::Compressor { r_tip, area, len, psi0, hh, w, eta_max, phi_opt, phi_w, shaft, .. } => {
                let off = self.x.len();
                self.x.push(0.0);
                FlowKind::Compressor {
                    r_tip,
                    area,
                    len,
                    psi0,
                    hh,
                    w,
                    eta_max,
                    phi_opt,
                    phi_w,
                    shaft,
                    off,
                    eta: 0.0,
                    pr: 1.0,
                    power: 0.0,
                    power_int: 0.0,
                    power_mean: 0.0,
                    phi: 0.0,
                    diag: TurboDiag::default(),
                }
            }
            k => k,
        };
        self.topo_ready = false;
        self.flows.push(Flow {
            comp: comp.into(),
            a,
            b,
            cd,
            kind,
            mdot: 0.0,
            g_a: 0.0,
            g_b: 0.0,
            char_bc: None,
            mdot_int: 0.0,
            mdot_mean: 0.0,
            report: true,
            mdot_set: None,
        });
        self.flows.len() - 1
    }

    /// Identifies pipe ends coupled to a single pressure-driven valve/orifice/throttle↔volume pair
    /// so they use the Benson (1982) characteristic valve boundary condition instead of an explicit
    /// 0D end-cell cavity source.
    fn ensure_topology(&mut self) {
        if self.topo_ready {
            return;
        }
        for p in self.pipes.iter_mut() {
            p.char_valve = [false; 2];
        }
        for f in self.flows.iter_mut() {
            f.char_bc = None;
        }
        // Count how many pressure-driven flows touch each pipe end (injectors/sources do not compete
        // with the characteristic boundary flux — they still inject into the end cell via add_to).
        let mut counts = vec![[0usize; 2]; self.pipes.len()];
        let is_pressure_flow = |k: &FlowKind| {
            matches!(
                k,
                FlowKind::Orifice { .. }
                    | FlowKind::Valve { .. }
                    | FlowKind::CylValve { .. }
                    | FlowKind::RotaryPort { .. }
                    | FlowKind::Throttle(_)
                    | FlowKind::Nozzle { .. }
                    | FlowKind::Turbine { .. }
                    | FlowKind::Compressor { .. }
                    | FlowKind::Catalyst(_)
            )
        };
        for f in &self.flows {
            if !is_pressure_flow(&f.kind) {
                continue;
            }
            if let NodeRef::End(pi, e) = f.a {
                counts[pi][e] += 1;
            }
            if let Some(NodeRef::End(pi, e)) = f.b {
                counts[pi][e] += 1;
            }
        }
        for f in self.flows.iter_mut() {
            let eligible_kind = matches!(
                f.kind,
                FlowKind::Orifice { .. }
                    | FlowKind::Valve { .. }
                    | FlowKind::CylValve { .. }
                    | FlowKind::RotaryPort { .. }
                    | FlowKind::Throttle(_)
            );
            if !eligible_kind {
                continue;
            }
            let pair = match (f.a, f.b) {
                (NodeRef::End(pi, e), Some(NodeRef::Vol(vi))) => Some((pi, e, vi, true)),
                (NodeRef::Vol(vi), Some(NodeRef::End(pi, e))) => Some((pi, e, vi, false)),
                _ => None,
            };
            if let Some((pi, e, vi, pipe_is_a)) = pair
                && self.pipes[pi].ends[e] == End::Flow
                && counts[pi][e] == 1
            {
                self.pipes[pi].char_valve[e] = true;
                f.char_bc = Some((pi, e, vi, pipe_is_a));
            }
        }
        self.topo_ready = true;
    }

    #[inline]
    fn pipe_par_threads(&self) -> usize {
        if self.pipes.len() < 4 {
            return 1;
        }
        crate::exec::threads_for(self.total_pipe_cells, 1024).min(self.pipes.len())
    }

    #[inline]
    fn use_parallel_pipes(&self) -> bool {
        self.pipe_par_threads() >= 2
    }

    #[inline]
    fn pipe_par_min_len(&self) -> usize {
        if self.pipes.len() >= 24 { 2 } else { 1 }
    }

    /// True when any fuel injector flow may receive hydraulic spray rates from `hyd`.
    #[inline]
    pub(crate) fn has_hyd_coupling(&self) -> bool {
        !self.cyls.is_empty() && self.flows.iter().any(|f| matches!(f.kind, FlowKind::FuelInj(_)))
    }

    /// Gather phase for Wave-A parallel gas stepping: snapshots Chrono shaft angles/speeds and
    /// 3D piston body kinematics at `t0` into `self` without mutating `sim`.
    pub(crate) fn gather_sim_kinematics(&mut self, sim: &mut crate::chrono::Sim) {
        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let qrot = |q: [f64; 4], v: [f64; 3]| {
            let [w, x, y, z] = q;
            let tx = 2.0 * (y * v[2] - z * v[1]);
            let ty = 2.0 * (z * v[0] - x * v[2]);
            let tz = 2.0 * (x * v[1] - y * v[0]);
            [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
        };
        for s in self.shafts.iter_mut() {
            if let Some((sid, _)) = s.chrono {
                let mut v = sim.shaft_get(sid);
                if let Some(h) = s.housing {
                    let vh = sim.shaft_get(h);
                    for k in 0..3 {
                        v[k] -= vh[k];
                    }
                }
                s.th0 = v[0];
                s.w0 = v[1];
                s.a0 = v[2];
            }
        }
        for c in self.cyls.iter_mut() {
            if let Kin::Piston { body, block, axis, s0, v0, a0, .. } = &mut c.kin {
                let b = sim.body_get(*body);
                let (mut pos, mut vel, mut acc) = ([b[0], b[1], b[2]], [b[7], b[8], b[9]], [b[13], b[14], b[15]]);
                let mut ax = *axis;
                if let Some(bk) = block {
                    let g = sim.body_get(*bk);
                    ax = qrot([g[3], g[4], g[5], g[6]], *axis);
                    let w = [g[10], g[11], g[12]];
                    for k in 0..3 {
                        pos[k] -= g[k];
                        vel[k] -= g[7 + k];
                        acc[k] -= g[13 + k];
                    }
                    let wxr =
                        [w[1] * pos[2] - w[2] * pos[1], w[2] * pos[0] - w[0] * pos[2], w[0] * pos[1] - w[1] * pos[0]];
                    for k in 0..3 {
                        vel[k] -= wxr[k];
                    }
                }
                *s0 = dot3(pos, ax);
                *v0 = dot3(vel, ax);
                *a0 = dot3(acc, ax);
            }
        }
    }

    /// Scatter phase for Wave-A parallel gas stepping: pushes step-averaged shaft torques,
    /// piston gas forces, and nozzle thrust loads back to Chrono deterministically after join.
    pub(crate) fn scatter_sim_loads(&self, sim: &mut crate::chrono::Sim, dt: f64) {
        for s in &self.shafts {
            if let Some((_, item)) = s.chrono {
                sim.shaft_torque_set(item, s.t_int / dt);
            }
        }
        for c in &self.cyls {
            if let Kin::Piston { f_int, fns, .. } = &c.kin {
                sim.function_set_const(fns.0, f_int / dt);
                if fns.1 >= 0 {
                    sim.function_set_const(fns.1, f_int / dt);
                }
            }
        }
        for f in &self.flows {
            if let FlowKind::Nozzle { t_int, body: Some((_, fid)), .. } = &f.kind {
                sim.function_set_const(*fid, t_int / dt);
            }
        }
    }

    // --------------------------------------------------------------------------------- state access

    fn derive_vol(&mut self, vi: usize) -> Result<(), String> {
        let ns = self.ns;
        let v = &mut self.vols[vi];
        if v.fixed.is_some() {
            return Ok(());
        }
        let o = v.off;
        let mut m = 0.0;
        for k in 0..ns {
            m += self.x[o + 1 + k].max(0.0);
        }
        if !(m > 0.0) || !m.is_finite() {
            return Err(format!(
                "{}{}: the gas volume emptied (mass {m:e} kg): reduce the time step or check the flow areas",
                v.comp,
                if v.tag.is_empty() { String::new() } else { format!(" {}", v.tag) }
            ));
        }
        let inv_m = 1.0 / m;
        for k in 0..ns {
            v.y[k] = self.x[o + 1 + k].max(0.0) * inv_m;
        }
        let mix = v.mix.get_or_insert_with(|| self.mech.mix(&v.y));
        self.mech.mix_into(&v.y, mix);
        let e = self.x[o] * inv_m;
        let (tt, h, _cp, _gamma) = mix.state_from_e(e, v.t);
        v.t = tt;
        v.m = m;
        v.rho = m / v.v.max(1e-15);
        v.p = v.rho * mix.r * v.t;
        v.h = h;
        if !v.p.is_finite() || v.t > 8500.0 || v.t < 61.0 {
            return Err(format!("{}: gas state out of range (T = {:.0} K, p = {:.3e} Pa)", v.comp, v.t, v.p));
        }
        Ok(())
    }

    fn derive_vols(&mut self, t: f64) -> Result<(), String> {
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
        // rotary rotor chamber volumes from exact Yamamoto kinematics
        for ri in 0..self.rotors.len() {
            let (th, w) = self.shafts[self.rotors[ri].shaft].at(tau);
            let r = &mut self.rotors[ri];
            r.theta = th;
            r.omega = w;
            for j in 0..3 {
                let alpha_deg = RotaryRotor::cycle_deg_1080(th + r.phase + (j as f64) * 2.0 * PI);
                let (v, dv_dth) = r.geom.vol_dv(alpha_deg.to_radians());
                let vi = r.vols[j];
                self.vols[vi].v = v;
                self.vols[vi].dvdt = dv_dth * w;
            }
        }
        for vi in 0..self.vols.len() {
            if let Some((fp, ft)) = &self.vols[vi].fixed {
                let p = fp.eval(t);
                let tt = ft.eval(t);
                let v = &mut self.vols[vi];
                v.p = p;
                v.t = tt;
                let mix = v.mix.unwrap();
                v.rho = v.p / (mix.r * v.t);
                v.h = mix.h(v.t);
                v.m = f64::INFINITY;
            } else {
                self.derive_vol(vi)?;
            }
        }
        Ok(())
    }

    fn derive_pipes(&mut self, include_coarse: bool) -> Result<(), String> {
        let ns = self.ns;
        let mech = &self.mech;
        let n_threads = self.pipe_par_threads();
        if n_threads >= 2 {
            let min_len = self.pipe_par_min_len();
            crate::exec::run_with_threads(n_threads, || {
                self.pipes.par_iter_mut().with_min_len(min_len).try_for_each(|p| {
                    if include_coarse || !p.lts_coarse { p.derive_cells(mech, ns, false) } else { Ok(()) }
                })
            })?;
        } else {
            for p in self.pipes.iter_mut() {
                if include_coarse || !p.lts_coarse {
                    p.derive_cells(mech, ns, true)?;
                }
            }
        }
        if include_coarse {
            self.derived_pipes = true;
        }
        Ok(())
    }

    fn derive(&mut self, t: f64) -> Result<(), String> {
        self.derive_vols(t)?;
        if !self.derived_pipes {
            self.derive_pipes(true)?;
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
                Up {
                    p: q.p,
                    p0: q.p * (1.0 + 0.5 * (g - 1.0) * m2).powf(g / (g - 1.0)),
                    t0: q.t + uo * uo / (2.0 * q.cp),
                    h0: q.h + 0.5 * q.u * q.u,
                    rho: q.rho,
                    gamma: g,
                    r: p.mixes[c].r,
                    m: q.rho * p.ac[c] * p.dx,
                }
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
    pub(super) fn add_to(
        r: &mut [f64],
        vols: &mut [Vol],
        pipes: &mut [Pipe],
        ns: usize,
        n: NodeRef,
        dm: f64,
        h0: f64,
        y: &[f64],
    ) {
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
                let p = &mut pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                let iv = p.inv_vol[c];
                let s = if e == 0 { -1.0 } else { 1.0 };
                let q = &p.prim[c];
                let a = p.af[if e == 0 { 0 } else { p.n }];
                p.bnd_ru[e] += -s * dm * dm / (q.rho * a) * iv;
                p.bnd_re[e] += dm * h0 * iv;
                let dm_iv = dm * iv;
                let dst = &mut p.bnd_ry[e];
                for k in 0..ns {
                    dst[k] += dm_iv * y[k];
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
        Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, from, -mdot, h_from, &self.fy_buf);
        if let Some(to) = to {
            Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, to, mdot, h_to, &self.fy_buf);
        }
    }

    // --------------------------------------------------------------------------------- rates

    fn rates(&mut self, t: f64) -> Result<(), String> {
        self.ensure_topology();
        self.derive(t)?;
        self.rates_body(t, true)
    }

    /// Evaluates rates assuming volumes & active pipes are already derived (`run_interior` controls
    /// whether `pipe_rates()` runs now or was already fused into the preceding parallel RK2 pass).
    fn rates_body(&mut self, t: f64, run_interior: bool) -> Result<(), String> {
        self.r.clear();
        self.r.resize(self.x.len(), 0.0);
        for v in self.vols.iter_mut() {
            v.thru = 0.0;
            v.q_wall = 0.0;
            v.ha_now = 0.0;
            v.mdot_acc = 0.0;
            v.hdot_acc = 0.0;
        }
        for p in self.pipes.iter_mut() {
            p.clear_bnd();
        }
        if run_interior {
            self.pipe_rates();
        }
        self.pipe_ends();
        self.side_rates();
        for fi in 0..self.flows.len() {
            self.flow_rate(fi, t)?;
        }
        if self.cyls.len() >= 16 && crate::run::thread_budget() >= 2 {
            self.cyl_rates_parallel();
        } else {
            for ci in 0..self.cyls.len() {
                self.cyl_rates(ci, t);
            }
        }
        if self.rotors.len() >= 16 && crate::run::thread_budget() >= 2 {
            self.rotary_rates_parallel();
        } else {
            for ri in 0..self.rotors.len() {
                self.rotary_rates(ri, t);
            }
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
        Ok(())
    }

    fn pipe_rates(&mut self) {
        let ns = self.ns;
        let n_threads = self.pipe_par_threads();
        if n_threads >= 2 {
            let min_len = self.pipe_par_min_len();
            crate::exec::run_with_threads(n_threads, || {
                self.pipes.par_iter_mut().with_min_len(min_len).for_each(|p| {
                    if !p.lts_coarse {
                        p.interior_rates(ns, false);
                    }
                });
            });
        } else {
            for p in self.pipes.iter_mut() {
                if !p.lts_coarse {
                    p.interior_rates(ns, true);
                }
            }
        }
    }

    fn pipe_ends(&mut self) {
        let ns = self.ns;
        let np = self.pipes.len();
        if self.fy_buf.len() != ns {
            self.fy_buf.resize(ns, 0.0);
        }
        let w_of = |q: &Prim, u: f64| (q.rho, u, q.p, q.c, q.rho * (q.h - q.p / q.rho + 0.5 * u * u));
        for pi in 0..np {
            for e in 0..2 {
                let p = &self.pipes[pi];
                let c = if e == 0 { 0 } else { p.n - 1 };
                let s = if e == 0 { -1.0 } else { 1.0 };
                let a_end = p.af[if e == 0 { 0 } else { p.n }];
                let iv = p.inv_vol[c];
                let q = p.prim[c];
                let mix = p.mixes[c];
                match p.ends[e] {
                    End::Wall => {
                        // reflecting wall: the pressure acts on the end face
                        self.pipes[pi].bnd_ru[e] += -s * q.p * a_end * iv;
                        self.pipes[pi].mdot_end[e] = 0.0;
                    }
                    End::Flow => {
                        // Benson characteristic valve BC handles its own face flux in orifice();
                        // non-characteristic flow ends keep the reflecting end wall.
                        if !p.char_valve[e] {
                            self.pipes[pi].bnd_ru[e] += -s * q.p * a_end * iv;
                            self.pipes[pi].mdot_end[e] = 0.0;
                        }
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
                        let mo = mo * a_end;
                        let fen_a = fen * a_end;
                        let pp = &mut self.pipes[pi];
                        pp.bnd_ru[e] += -s * fmom * a_end * iv;
                        pp.bnd_re[e] -= fen_a * iv;
                        let mo_iv = mo * iv;
                        for k in 0..ns {
                            pp.bnd_ry[e][k] -= mo_iv * self.fy_buf[k];
                        }
                        pp.mdot_end[e] = s * mo;
                        let vv = &mut self.vols[vi];
                        vv.thru += mo.abs();
                        vv.mdot_acc += mo;
                        vv.hdot_acc += fen_a;
                        if vv.fixed.is_none() {
                            self.r[vv.off] += fen_a;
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
                        let iv2 = p2.inv_vol[c2];
                        let q2 = p2.prim[c2];
                        let f = hllc(w_of(&q, s * q.u), w_of(&q2, -s2 * q2.u));
                        let amin = a_end.min(a2);
                        let mo = f[0] * amin;
                        if mo >= 0.0 {
                            self.fy_buf.copy_from_slice(&p.y[c * ns..(c + 1) * ns]);
                        } else {
                            self.fy_buf.copy_from_slice(&p2.y[c2 * ns..(c2 + 1) * ns]);
                        }
                        let p1_ru = -s * (f[1] * amin + q.p * (a_end - amin)) * iv;
                        let p1_re = -f[2] * amin * iv;
                        let p2_ru = -s2 * (f[1] * amin + q2.p * (a2 - amin)) * iv2;
                        let p2_re = f[2] * amin * iv2;
                        let mo_iv1 = mo * iv;
                        let mo_iv2 = mo * iv2;
                        {
                            let p1 = &mut self.pipes[pi];
                            p1.bnd_ru[e] += p1_ru;
                            p1.bnd_re[e] += p1_re;
                            for k in 0..ns {
                                p1.bnd_ry[e][k] -= mo_iv1 * self.fy_buf[k];
                            }
                            p1.mdot_end[e] = s * mo;
                        }
                        {
                            let p2 = &mut self.pipes[pj];
                            p2.bnd_ru[ej] += p2_ru;
                            p2.bnd_re[ej] += p2_re;
                            for k in 0..ns {
                                p2.bnd_ry[ej][k] += mo_iv2 * self.fy_buf[k];
                            }
                            p2.mdot_end[ej] = -s2 * mo;
                        }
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
                let q = self.pipes[pi].prim[i];
                let iv = self.pipes[pi].inv_vol[i];
                let mix_r = self.pipes[pi].mixes[i].r;
                if let Some((u, y)) = &fup
                    && u.p0 > q.p
                    && inj > 0.0
                {
                    let (psi, _, _) = orifice_psi(q.p / u.p0, u.gamma);
                    let md = inj * dx * u.p0 / (u.r * u.t0).sqrt() * psi;
                    let p = &mut self.pipes[pi];
                    p.r_re[i] += md * u.h0 * iv;
                    let md_iv = md * iv;
                    let base = i * ns;
                    for k in 0..ns {
                        p.r_ry[base + k] += md_iv * y[k];
                    }
                    m_in += md;
                    refilled.push((i, q.p));
                }
                if let Some(pe) = pex
                    && q.p > pe
                    && out > 0.0
                {
                    let (psi, _, _) = orifice_psi(pe / q.p, q.gamma);
                    let md = out * dx * q.p / (mix_r * q.t).sqrt() * psi;
                    let h0 = q.h + 0.5 * q.u * q.u;
                    let md_iv = md * iv;
                    let base = i * ns;
                    {
                        let p = &mut self.pipes[pi];
                        p.r_ru[i] -= md_iv * q.u;
                        p.r_re[i] -= md_iv * h0;
                        for k in 0..ns {
                            p.r_ry[base + k] -= md_iv * p.y[base + k];
                        }
                    }
                    if let Some(NodeRef::Vol(vi)) = exit {
                        let vv = &mut self.vols[vi];
                        vv.thru += md;
                        vv.mdot_acc += md;
                        vv.hdot_acc += md * h0;
                        if vv.fixed.is_none() {
                            self.r[vv.off] += md * h0;
                            let py = &self.pipes[pi].y[base..base + ns];
                            for k in 0..ns {
                                self.r[vv.off + 1 + k] += md * py[k];
                            }
                        }
                    }
                    m_out += md;
                }
            }
            if let (Some(f), Some((u, y))) = (feed, fup) {
                Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, f, -m_in, u.h0, &y);
            }
            self.pipes[pi].injected = m_in;
            for (i, pf) in refilled {
                self.pipes[pi].fill[i] = pf;
            }
            let _ = m_out;
        }
    }

    fn orifice(&mut self, fi: usize, cda: f64, check: bool) {
        if let Some((pi, e, vi, pipe_is_a)) = self.flows[fi].char_bc {
            // Benson characteristic valve boundary condition directly between pipe end and volume
            let ns = self.ns;
            if self.fy_buf.len() != ns {
                self.fy_buf.resize(ns, 0.0);
            }
            let p = &self.pipes[pi];
            let c = if e == 0 { 0 } else { p.n - 1 };
            let s = if e == 0 { -1.0 } else { 1.0 };
            let a_end = p.af[if e == 0 { 0 } else { p.n }];
            let iv = p.inv_vol[c];
            let q = p.prim[c];
            let mix = p.mixes[c];
            let v = &self.vols[vi];
            let vm = v.mix.unwrap();
            // check valve allows flow a → b only: if pipe_is_a, outflow (pipe→vol) is allowed and inflow blocked;
            // if !pipe_is_a (vol→pipe is a→b), inflow is allowed and outflow blocked.
            let check_block_out = check && !pipe_is_a;
            let check_block_in = check && pipe_is_a;
            let (mo, fmom, fen, g_vol) =
                orifice_char_vol(&q, &mix, s * q.u, a_end, v.p, v.t, v.h, &vm, cda, check_block_out, check_block_in);
            if mo >= 0.0 {
                self.fy_buf.copy_from_slice(&p.y[c * ns..(c + 1) * ns]);
            } else {
                self.fy_buf.copy_from_slice(&v.y);
            }
            {
                let pp = &mut self.pipes[pi];
                pp.bnd_ru[e] += -s * fmom * iv;
                pp.bnd_re[e] -= fen * iv;
                let mo_iv = mo * iv;
                for k in 0..ns {
                    pp.bnd_ry[e][k] -= mo_iv * self.fy_buf[k];
                }
                pp.mdot_end[e] = s * mo;
            }
            {
                let vv = &mut self.vols[vi];
                vv.thru += mo.abs();
                vv.mdot_acc += mo;
                vv.hdot_acc += fen;
                if vv.fixed.is_none() {
                    self.r[vv.off] += fen;
                    for k in 0..ns {
                        self.r[vv.off + 1 + k] += mo * self.fy_buf[k];
                    }
                }
            }
            let fl = &mut self.flows[fi];
            fl.mdot = if pipe_is_a { mo } else { -mo };
            // Pipe end is resolved by the characteristic (0 stiffness); volume retains its local g_vol.
            if pipe_is_a {
                fl.g_a = 0.0;
                fl.g_b = g_vol;
            } else {
                fl.g_a = g_vol;
                fl.g_b = 0.0;
            }
            return;
        }
        let (a, b) = (self.flows[fi].a, self.flows[fi].b);
        let Some(b) = b else { return };
        if cda <= 0.0 {
            self.flows[fi].mdot = 0.0;
            self.flows[fi].g_a = 0.0;
            self.flows[fi].g_b = 0.0;
            return;
        }
        let (ua, ub) = (self.up(a), self.up(b));
        let (from, to, up, pd, sign) = if ua.p0 >= ub.p0 { (a, b, ua, ub.p, 1.0) } else { (b, a, ub, ua.p, -1.0) };
        if check && sign < 0.0 {
            self.flows[fi].mdot = 0.0;
            self.flows[fi].g_a = 0.0;
            self.flows[fi].g_b = 0.0;
            return;
        }
        let (psi, slope_up, slope_dn) = orifice_psi(pd / up.p0, up.gamma);
        let k = cda * up.p0 / (up.r * up.t0).sqrt();
        let md = k * psi;
        self.flows[fi].mdot = sign * md;
        let g_up = k * slope_up / up.p0;
        let g_dn = k * slope_dn / up.p0;
        if sign > 0.0 {
            self.flows[fi].g_a = g_up;
            self.flows[fi].g_b = g_dn;
        } else {
            self.flows[fi].g_a = g_dn;
            self.flows[fi].g_b = g_up;
        }
        self.transfer(from, Some(to), md, up.h0, up.h0);
    }

    /// Mass flow of a nozzle (throat flow area `cda`, exit-to-throat area ratio `ar`) between its two nodes:
    /// like [`Self::orifice`] but with the flow function of [`nozzle_psi`], so the throat stays choked while
    /// the back pressure is below the first critical pressure. No reverse flow.
    fn nozzle_flow(&mut self, fi: usize, cda: f64, ar: f64) {
        let (a, b) = (self.flows[fi].a, self.flows[fi].b);
        let Some(b) = b else { return };
        self.flows[fi].mdot = 0.0;
        self.flows[fi].g_a = 0.0;
        self.flows[fi].g_b = 0.0;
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
        let g = k * slope / ua.p0;
        self.flows[fi].g_a = g;
        self.flows[fi].g_b = g;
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
            FlowKind::RotaryPort { rotor, which, .. } => {
                let (ri, wh) = (*rotor, *which);
                self.rotary_port_flow(fi, ri, wh);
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
                    if pr < crit {
                        (1.0, p_of(1.0), ae)
                    } else {
                        (((2.0 / (g - 1.0)) * (pr.powf(-(g - 1.0) / g) - 1.0)).max(0.0).sqrt(), pb, ae.max(at))
                    }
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
                        let psi_c =
                            (2.0 * g / (g - 1.0) * (crit.powf(2.0 / g) - crit.powf((g + 1.0) / g))).max(0.0).sqrt();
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
            FlowKind::Turbine { area, r_tip, eta_max, bsr_opt, shaft, eta_mech, c_drag, .. } => {
                let (area, r_tip, eta_max, bsr_opt, shaft) = (*area, *r_tip, *eta_max, *bsr_opt, *shaft);
                let (eta_mech, c_drag) = (*eta_mech, *c_drag);
                let (a, b) = (self.flows[fi].a, self.flows[fi].b.unwrap());
                let (ua, ub) = (self.up(a), self.up(b));
                let (_, w) = self.shafts[shaft].at(tau);
                if ua.p0 >= ub.p0 {
                    let (psi, slope_up, slope_dn) = orifice_psi(ub.p / ua.p0, ua.gamma);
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
                    // bearing / windage loss: (1 − η_m)·P_gas plus the speed-squared drag c·ω²
                    let drag = c_drag * w * w.abs();
                    let loss = (1.0 - eta_mech) * power + c_drag * w.abs().powi(3);
                    if let FlowKind::Turbine { eta: e, pr, power: pw, diag, .. } = &mut self.flows[fi].kind {
                        *e = eta;
                        *pr = ua.p0 / ub.p;
                        *pw = power;
                        diag.set_inlet(ua.t0, ua.p0, ua.r, w.abs());
                        diag.bsr = bsr;
                        diag.loss = loss;
                    }
                    self.flows[fi].mdot = md;
                    self.flows[fi].g_a = k * slope_up / ua.p0;
                    self.flows[fi].g_b = k * slope_dn / ua.p0;
                    self.transfer(a, Some(b), md, ua.h0, ua.h0 - wsp);
                    self.shaft_torque(shaft, sgn * eta_mech * md * wsp_ideal / w_eff - drag);
                } else {
                    // reverse flow: a plain restriction
                    let (psi, slope_up, slope_dn) = orifice_psi(ua.p / ub.p0, ub.gamma);
                    let k = cd * area * ub.p0 / (ub.r * ub.t0).sqrt();
                    let md = k * psi;
                    let drag = c_drag * w * w.abs();
                    if let FlowKind::Turbine { eta: e, pr, power: pw, diag, .. } = &mut self.flows[fi].kind {
                        *e = 0.0;
                        *pr = ua.p / ub.p0.max(1.0);
                        *pw = 0.0;
                        diag.set_inlet(ub.t0, ub.p0, ub.r, w.abs());
                        diag.bsr = 0.0;
                        diag.loss = c_drag * w.abs().powi(3);
                    }
                    if drag != 0.0 {
                        self.shaft_torque(shaft, -drag);
                    }
                    self.flows[fi].mdot = -md;
                    self.flows[fi].g_a = k * slope_dn / ub.p0;
                    self.flows[fi].g_b = k * slope_up / ub.p0;
                    self.transfer(b, Some(a), md, ub.h0, ub.h0);
                }
            }
            FlowKind::Compressor { r_tip, area, len, psi0, hh, w: ww, eta_max, phi_opt, phi_w, shaft, off, .. } => {
                let (r_tip, area, len, psi0, hh, ww, eta_max, phi_opt, phi_w, shaft, off) =
                    (*r_tip, *area, *len, *psi0, *hh, *ww, *eta_max, *phi_opt, *phi_w, *shaft, *off);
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
                let eta = if s.is_finite() {
                    (eta_cap * (1.0 - ((phi - phi_opt) / phi_w).powi(2))).clamp(eta_floor, eta_cap)
                } else {
                    eta_floor
                };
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
                self.flows[fi].g_a = g;
                self.flows[fi].g_b = g;
                if let FlowKind::Compressor { eta: e, pr, power: pw, phi: ph, diag, .. } = &mut self.flows[fi].kind {
                    *e = eta;
                    *pr = ub.p / ua.p0;
                    *pw = power;
                    *ph = if phi.is_finite() { phi } else { 0.0 };
                    diag.set_inlet(ua.t0, ua.p0, ua.r, w.abs());
                }
                // inertia of the duct column: ω_duct² = (A/L)·(γ p / m) bounds the step
                let _ = len;
            }
            FlowKind::Injector { flow, y, h, .. } => {
                let md = flow.eval(t).max(0.0);
                let h = *h;
                let a = self.flows[fi].a;
                let ns = self.ns;
                if md > 0.0 {
                    if self.fy_buf.len() != ns {
                        self.fy_buf.resize(ns, 0.0);
                    }
                    self.fy_buf.copy_from_slice(y);
                    Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, a, md, h, &self.fy_buf);
                }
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
                let ns = self.ns;
                if md != 0.0 {
                    if self.fy_buf.len() != ns {
                        self.fy_buf.resize(ns, 0.0);
                    }
                    self.fy_buf.copy_from_slice(Self::y_of_parts(&self.vols, &self.pipes, ns, a));
                    Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, a, md, up.h0, &self.fy_buf);
                }
                self.flows[fi].mdot = md;
            }
            FlowKind::Catalyst(_) => {
                let a = self.flows[fi].a;
                let Some(b) = self.flows[fi].b else {
                    self.flows[fi].mdot = 0.0;
                    return Ok(());
                };
                let ua = self.up(a);
                let ub = self.up(b);
                let dp = ua.p - ub.p;
                let (rho_use, t_use) = if dp >= 0.0 { (ua.rho, ua.t0) } else { (ub.rho, ub.t0) };
                let mu = super::thermo::viscosity(t_use);
                let (r_lin, a_open, has_out, h_out_cached) = match &self.flows[fi].kind {
                    FlowKind::Catalyst(cat) => (
                        cat.hydraulic_resistance(rho_use, mu),
                        cat.a_open.max(1e-6),
                        cat.y_out.len() == self.ns,
                        cat.h_out,
                    ),
                    _ => unreachable!(),
                };
                let r_quad = 0.5 / (rho_use.max(0.05) * a_open * a_open);
                let disc = (r_lin * r_lin + 4.0 * r_quad * dp.abs()).sqrt();
                let mdot_abs = if r_quad > 1e-18 {
                    (-r_lin + disc) / (2.0 * r_quad)
                } else {
                    dp.abs() / r_lin
                };
                let mdot = if dp >= 0.0 { mdot_abs } else { -mdot_abs };
                let g = (1.0 / disc.max(1e-12)).min(1e2);
                self.flows[fi].mdot = mdot;
                self.flows[fi].g_a = g;
                self.flows[fi].g_b = g;
                let ns = self.ns;
                if self.fy_buf.len() != ns {
                    self.fy_buf.resize(ns, 0.0);
                }
                if mdot > 0.0 {
                    // Remove upstream gas from `a` at upstream composition & enthalpy
                    self.fy_buf.copy_from_slice(Self::y_of_parts(&self.vols, &self.pipes, ns, a));
                    Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, a, -mdot, ua.h0, &self.fy_buf);
                    // Deliver catalytically converted gas & exotherm-updated enthalpy into `b`
                    if has_out {
                        if let FlowKind::Catalyst(cat) = &self.flows[fi].kind {
                            self.fy_buf.copy_from_slice(&cat.y_out);
                        }
                        Self::add_to(
                            &mut self.r,
                            &mut self.vols,
                            &mut self.pipes,
                            ns,
                            b,
                            mdot,
                            h_out_cached,
                            &self.fy_buf,
                        );
                    } else {
                        Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, b, mdot, ua.h0, &self.fy_buf);
                    }
                } else if mdot < 0.0 {
                    self.fy_buf.copy_from_slice(Self::y_of_parts(&self.vols, &self.pipes, ns, b));
                    Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, b, mdot, ub.h0, &self.fy_buf);
                    Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, a, -mdot, ub.h0, &self.fy_buf);
                }
            }
            FlowKind::FuelCellGas(fc) => {
                let (is_anode, is_we, m_h2, m_o2, m_h2o, t_st, i_h2, i_o2, i_h2o) = (
                    fc.is_anode,
                    fc.is_electrolyzer,
                    fc.mdot_h2,
                    fc.mdot_o2,
                    fc.mdot_h2o,
                    fc.t_stack.max(200.0),
                    fc.i_h2,
                    fc.i_o2,
                    fc.i_h2o,
                );
                let a = self.flows[fi].a;
                let ua = self.up(a);
                let ns = self.ns;
                if self.fy_buf.len() != ns {
                    self.fy_buf.resize(ns, 0.0);
                }
                let vol_mass = match a {
                    NodeRef::Vol(vi) => {
                        let v = &self.vols[vi];
                        if v.fixed.is_some() { f64::INFINITY } else { v.m }
                    }
                    NodeRef::End(_, _) => f64::INFINITY,
                };
                let mut net_mdot = 0.0;
                if !is_we {
                    if is_anode {
                        // Consume H2 from anode gas node
                        if m_h2 > 0.0 {
                            let y_node = Self::y_of_parts(&self.vols, &self.pipes, ns, a);
                            let (use_sp, avail) = match i_h2 {
                                Some(k) if y_node[k] > 1e-6 => (Some(k), vol_mass * y_node[k]),
                                _ => (None, vol_mass),
                            };
                            let scale = if avail.is_finite() { (avail / 1e-6).clamp(0.0, 1.0) } else { 1.0 };
                            let dm = m_h2 * scale;
                            if dm > 0.0 {
                                let h_rem = if let Some(k) = use_sp {
                                    self.fy_buf.fill(0.0);
                                    self.fy_buf[k] = 1.0;
                                    self.mech.mix(&self.fy_buf).h(ua.t0)
                                } else {
                                    self.fy_buf.copy_from_slice(y_node);
                                    ua.h0
                                };
                                Self::add_to(
                                    &mut self.r,
                                    &mut self.vols,
                                    &mut self.pipes,
                                    ns,
                                    a,
                                    -dm,
                                    h_rem,
                                    &self.fy_buf,
                                );
                                net_mdot -= dm;
                            }
                        }
                    } else {
                        // Cathode: consume O2 and produce H2O vapor at stack temperature
                        if m_o2 > 0.0 {
                            let y_node = Self::y_of_parts(&self.vols, &self.pipes, ns, a);
                            let (use_sp, avail) = match i_o2 {
                                Some(k) if y_node[k] > 1e-6 => (Some(k), vol_mass * y_node[k]),
                                _ => (None, vol_mass),
                            };
                            let scale = if avail.is_finite() { (avail / 1e-6).clamp(0.0, 1.0) } else { 1.0 };
                            let dm = m_o2 * scale;
                            if dm > 0.0 {
                                let h_rem = if let Some(k) = use_sp {
                                    self.fy_buf.fill(0.0);
                                    self.fy_buf[k] = 1.0;
                                    self.mech.mix(&self.fy_buf).h(ua.t0)
                                } else {
                                    self.fy_buf.copy_from_slice(y_node);
                                    ua.h0
                                };
                                Self::add_to(
                                    &mut self.r,
                                    &mut self.vols,
                                    &mut self.pipes,
                                    ns,
                                    a,
                                    -dm,
                                    h_rem,
                                    &self.fy_buf,
                                );
                                net_mdot -= dm;
                            }
                        }
                        if m_h2o > 0.0
                            && let Some(k) = i_h2o
                        {
                            self.fy_buf.fill(0.0);
                            self.fy_buf[k] = 1.0;
                            let h_add = self.mech.mix(&self.fy_buf).h(t_st);
                            Self::add_to(
                                &mut self.r,
                                &mut self.vols,
                                &mut self.pipes,
                                ns,
                                a,
                                m_h2o,
                                h_add,
                                &self.fy_buf,
                            );
                            net_mdot += m_h2o;
                        }
                    }
                } else {
                    // PEMWE electrolyzer: produces H2 (cathode / default gas) and O2 (anode)
                    let (dm, sp_opt) = if is_anode { (m_h2, i_h2) } else { (m_o2, i_o2) };
                    if dm > 0.0 {
                        let h_add = if let Some(k) = sp_opt {
                            self.fy_buf.fill(0.0);
                            self.fy_buf[k] = 1.0;
                            self.mech.mix(&self.fy_buf).h(t_st)
                        } else {
                            self.fy_buf.copy_from_slice(Self::y_of_parts(&self.vols, &self.pipes, ns, a));
                            self.mech.mix(&self.fy_buf).h(t_st)
                        };
                        Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, a, dm, h_add, &self.fy_buf);
                        net_mdot += dm;
                    }
                }
                self.flows[fi].mdot = net_mdot;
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
        let open = (0..2)
            .any(|w| if c.ext[w].is_some() { c.lift[w] > 1e-5 } else { lift_of(phi, &c.valves[w], c.period) > 0.0 });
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
                let hf = *hf;
                if self.fy_buf.len() != ns {
                    self.fy_buf.resize(ns, 0.0);
                }
                self.fy_buf.copy_from_slice(y);
                Self::add_to(&mut self.r, &mut self.vols, &mut self.pipes, ns, NodeRef::Vol(vi), md, hf, &self.fy_buf);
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

    fn cyl_rates_parallel(&mut self) {
        let mut buf = std::mem::take(&mut self.cyl_rate_buf);
        buf.resize(self.cyls.len(), CylRateScratch::default());
        {
            let cyls = &self.cyls;
            let vols = &self.vols;
            buf.par_iter_mut().enumerate().for_each(|(ci, out)| {
                let c = &cyls[ci];
                let v = &vols[c.vol];
                let (p, tt) = (v.p, v.t);
                let gauge = p - c.p_cc;
                let (_, dxdth) = c.kinematics(c.theta);
                let mut torque = gauge * c.area * dxdth;
                let t_fric = match (c.friction, &c.kin) {
                    (Some(mult), Kin::Crank(_)) => {
                        let sp_m = 2.0 * c.stroke * c.omega.abs() / (2.0 * PI);
                        let pmax = c.last.as_ref().map(|s| s.pmax * 1e-5).unwrap_or(40.0);
                        let fmep = mult * (0.4 + 0.005 * pmax + 0.09 * sp_m + 0.0009 * sp_m * sp_m) * 1e5;
                        -fmep * c.vd() / c.period.to_radians() * (c.omega / 2.0).tanh()
                    }
                    _ => 0.0,
                };
                torque += t_fric;
                let force = gauge * c.area;
                let (model, tw, mult) = c.ht;
                let sp = c.stroke * c.omega.abs() / PI;
                let phi = c.cycle_deg(c.theta);
                let open = (0..2).any(|w| {
                    if c.ext[w].is_some() { c.lift[w] > 1e-5 } else { lift_of(phi, &c.valves[w], c.period) > 0.0 }
                });
                let h = match model {
                    1 => {
                        let mut w = if open { 6.18 } else { 2.28 } * sp;
                        if let (Some((p1, v1, t1)), false, true) = (c.ivc, open, c.comb_seen) {
                            let pm = p1 * (v1 / v.v).powf(1.32);
                            w += 3.24e-3 * c.vd() * t1 / (p1 * v1) * (p - pm).max(0.0);
                        }
                        3.26 * c.bore.powf(-0.2) * (p / 1000.0).powf(0.8) * tt.powf(-0.55) * w.max(0.1).powf(0.8)
                    }
                    2 => 130.0 * v.v.powf(-0.06) * (p / 1e5).powf(0.8) * tt.powf(-0.4) * (sp + 1.4).powf(0.8),
                    _ => 0.0,
                };
                let area = 0.5 * PI * c.bore * c.bore + 4.0 * v.v / c.bore;
                let ha = mult * h * area;
                let q = ha * (tw - tt);
                let mut di_md = 0.0;
                let mut di_hf = 0.0;
                if let Some((_, mass, soi, dur, hf)) = &c.di {
                    let pos = (phi - soi).rem_euclid(c.period);
                    if pos < *dur && *dur > 0.0 {
                        di_md = mass / (dur.to_radians() / c.omega.abs().max(1e-6));
                        di_hf = *hf;
                    }
                }
                *out = CylRateScratch { torque, t_fric, force, h_coef: h, q_wall: q, ha, di_md, di_hf };
            });
        }
        let ns = self.ns;
        for (ci, out) in buf.iter().enumerate() {
            let vi = self.cyls[ci].vol;
            let off = self.vols[vi].off;
            self.r[off] += out.q_wall;
            self.vols[vi].q_wall += out.q_wall;
            self.vols[vi].ha_now += out.ha;
            if out.di_md > 0.0
                && let Some((y, ..)) = &self.cyls[ci].di
            {
                if self.fy_buf.len() != ns {
                    self.fy_buf.resize(ns, 0.0);
                }
                self.fy_buf.copy_from_slice(y);
                Self::add_to(
                    &mut self.r,
                    &mut self.vols,
                    &mut self.pipes,
                    ns,
                    NodeRef::Vol(vi),
                    out.di_md,
                    out.di_hf,
                    &self.fy_buf,
                );
            }
            let c = &mut self.cyls[ci];
            c.torque = out.torque;
            c.t_fric = out.t_fric;
            c.force = out.force;
            c.h_coef = out.h_coef;
            c.q_wall = out.q_wall;
        }
        self.cyl_rate_buf = buf;
    }

    /// Flow across a rotary rotor intake (`which = 0`) or exhaust (`which = 1`) port between its
    /// three chambers and the connected port node (multi-chamber Benson characteristic BC on a
    /// dedicated pipe end, or 0D orifice sum when wired to a volume / shared node).
    fn rotary_port_flow(&mut self, fi: usize, ri: usize, which: usize) {
        let mut cdas = [0.0f64; 3];
        let mut vols = [0usize; 3];
        {
            let r = &self.rotors[ri];
            for j in 0..3 {
                let alpha = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                cdas[j] = r.ports[which].eff_area(alpha);
                vols[j] = r.vols[j];
            }
        }
        if let Some((pi, e, _, _)) = self.flows[fi].char_bc {
            let ns = self.ns;
            if self.fy_buf.len() != ns {
                self.fy_buf.resize(ns, 0.0);
            }
            let p = &self.pipes[pi];
            let c = if e == 0 { 0 } else { p.n - 1 };
            let s = if e == 0 { -1.0 } else { 1.0 };
            let a_end = p.af[if e == 0 { 0 } else { p.n }];
            let iv = p.inv_vol[c];
            let q = p.prim[c];
            let mix = p.mixes[c];
            let z = q.rho * q.c;
            let p_wall = (q.p + z * s * q.u).max(1e-6 * q.p);

            let mut act_j = [0usize; 3];
            let mut act_n = 0usize;
            for j in 0..3 {
                if cdas[j] > 0.0 {
                    act_j[act_n] = j;
                    act_n += 1;
                }
            }
            if act_n == 0 {
                let pp = &mut self.pipes[pi];
                pp.bnd_ru[e] += -s * p_wall * a_end * iv;
                pp.mdot_end[e] = 0.0;
                self.flows[fi].mdot = 0.0;
                self.flows[fi].g_b = 0.0;
                if let FlowKind::RotaryPort { g_ch, .. } = &mut self.flows[fi].kind {
                    *g_ch = [0.0; 3];
                }
                return;
            }
            if act_n == 1 {
                let j0 = act_j[0];
                let vi = vols[j0];
                let v = &self.vols[vi];
                let vm = v.mix.unwrap();
                let (mo, fmom, fen, g_vol) =
                    orifice_char_vol(&q, &mix, s * q.u, a_end, v.p, v.t, v.h, &vm, cdas[j0], false, false);
                if mo >= 0.0 {
                    self.fy_buf.copy_from_slice(&p.y[c * ns..(c + 1) * ns]);
                } else {
                    self.fy_buf.copy_from_slice(&v.y);
                }
                {
                    let pp = &mut self.pipes[pi];
                    pp.bnd_ru[e] += -s * fmom * iv;
                    pp.bnd_re[e] -= fen * iv;
                    let mo_iv = mo * iv;
                    for k in 0..ns {
                        pp.bnd_ry[e][k] -= mo_iv * self.fy_buf[k];
                    }
                    pp.mdot_end[e] = s * mo;
                }
                {
                    let vv = &mut self.vols[vi];
                    vv.thru += mo.abs();
                    vv.mdot_acc += mo;
                    vv.hdot_acc += fen;
                    if vv.fixed.is_none() {
                        self.r[vv.off] += fen;
                        for k in 0..ns {
                            self.r[vv.off + 1 + k] += mo * self.fy_buf[k];
                        }
                    }
                }
                self.flows[fi].mdot = -mo;
                self.flows[fi].g_b = 0.0;
                if let FlowKind::RotaryPort { g_ch, .. } = &mut self.flows[fi].kind {
                    *g_ch = [0.0; 3];
                    g_ch[j0] = g_vol;
                }
                return;
            }

            // Multi-chamber Benson characteristic BC (2+ chambers simultaneously open during apex sweep)
            let mut ch_st = [(0usize, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); 3]; // (vi, p, t, h, r, gamma, cda)
            let mut pv_min = f64::INFINITY;
            let mut pv_max = 0.0f64;
            let mut cda_sum = 0.0f64;
            for idx in 0..act_n {
                let j = act_j[idx];
                let vi = vols[j];
                let v = &self.vols[vi];
                let vm = v.mix.unwrap();
                let g = vm.gamma(v.t);
                ch_st[idx] = (vi, v.p, v.t, v.h, vm.r, g, cdas[j]);
                pv_min = pv_min.min(v.p);
                pv_max = pv_max.max(v.p);
                cda_sum += cdas[j];
            }
            let u_out = s * q.u;
            let gq = q.gamma;
            let inv_gq = 1.0 / gq;
            let g_exp = gq / (gq - 1.0);
            let inv_qp = 1.0 / q.p;
            let inv_z = 1.0 / z;
            let t_wall_pipe = q.t * (p_wall * inv_qp).max(1e-12).powf((gq - 1.0) / gq);
            let p_lo = if pv_min < p_wall {
                let u_pv = (p_wall - pv_min) * inv_z;
                let r_pv = q.rho * (pv_min * inv_qp).max(1e-12).powf(inv_gq);
                let c_pv = (gq * pv_min / r_pv).sqrt();
                if u_pv > c_pv { sonic_outflow_p(&q, u_out, z, pv_min) } else { pv_min }
            } else {
                p_wall
            };
            let p_hi = p_wall.max(pv_max);

            let eval_port = |ps: f64| -> (f64, f64, f64, f64, f64, [f64; 3], [f64; 3]) {
                let (m_pipe_in, m_pipe_out, u_signed, rs, ts, p0p, t0p) = if ps >= p_wall {
                    let u_in = (ps - p_wall) * inv_z;
                    let mut sw = 0.0;
                    let mut stv = 0.0;
                    let mut srg = 0.0;
                    for item in ch_st.iter().take(act_n) {
                        let (_, pv, tv, _, rv, _, cda) = *item;
                        if pv > ps {
                            let w = cda * pv;
                            sw += w;
                            stv += w * tv;
                            srg += w * rv;
                        }
                    }
                    let (tv_rep, r_rep) = if sw > 0.0 { (stv / sw, srg / sw) } else { (t_wall_pipe, mix.r) };
                    let t_son = 2.0 * tv_rep / (gq + 1.0);
                    let c_son = (gq * r_rep * t_son).sqrt();
                    let u_eff = u_in.min(c_son);
                    let cp_rep = gq * r_rep / (gq - 1.0);
                    let ts = (tv_rep - 0.5 * u_eff * u_eff / cp_rep).max(t_son);
                    let rs = ps / (r_rep * ts);
                    let mp = a_end * rs * u_eff;
                    (mp, 0.0, -u_eff, rs, ts, ps, tv_rep)
                } else {
                    let us = ((p_wall - ps) * inv_z).max(0.0);
                    let rs = q.rho * (ps * inv_qp).max(1e-12).powf(inv_gq);
                    let ts = ps / (rs * mix.r);
                    let t0 = ts + 0.5 * us * us / q.cp;
                    let p0 = ps * (t0 / ts).powf(g_exp);
                    let mp = a_end * rs * us;
                    (-mp, mp, us, rs, ts, p0, t0)
                };

                let scale_in = if ps >= p_wall { (a_end / cda_sum.max(1e-30)).min(1.0) } else { 1.0 };
                let mut m_src = m_pipe_out;
                let mut t_src = m_pipe_out * t0p;
                let mut r_src = m_pipe_out * mix.r;
                let mut m_ch = [0.0f64; 3];
                let mut g_loc = [0.0f64; 3];
                let mut m_pos = 0.0;
                for idx in 0..act_n {
                    let (_, pv, tv, _, rv, gv, cda) = ch_st[idx];
                    if pv >= ps {
                        let (psi, _, slope_dn) = orifice_psi(ps / pv, gv);
                        let k = (cda * scale_in) * pv / (rv * tv).sqrt();
                        let mk = k * psi;
                        m_ch[idx] = mk;
                        g_loc[idx] = k * slope_dn / pv;
                        m_pos += mk;
                        m_src += mk;
                        t_src += mk * tv;
                        r_src += mk * rv;
                    }
                }
                let t_drv = if m_src > 1e-18 { t_src / m_src } else { t0p };
                let r_drv = if m_src > 1e-18 { r_src / m_src } else { mix.r };
                let p_drv = if ps < p_wall { p0p } else { ps };
                let mut m_neg = 0.0;
                for idx in 0..act_n {
                    let (_, pv, _, _, _, gv, cda) = ch_st[idx];
                    if pv < ps {
                        let (psi, _, slope_dn) = orifice_psi(pv / p_drv, gv);
                        let k = cda * p_drv / (r_drv * t_drv).sqrt();
                        let mk = k * psi;
                        m_ch[idx] = -mk;
                        g_loc[idx] = k * slope_dn / p_drv;
                        m_neg += mk;
                    }
                }
                let res = (m_pos - m_neg) - m_pipe_in;
                (res, m_pipe_in, u_signed, rs, ts, m_ch, g_loc)
            };

            let (mut lo, mut hi) = (p_lo, p_hi);
            let (mut fl, _, _, _, _, _, _) = eval_port(lo);
            let (mut fh, _, _, _, _, _, _) = eval_port(hi);
            let mut ps_best = 0.5 * (lo + hi);
            let mut out = eval_port(ps_best);
            if fl > 0.0 && fh < 0.0 {
                for _ in 0..28 {
                    let (res, mp, _, _, _, _, _) = out;
                    if res > 0.0 {
                        lo = ps_best;
                        fl = res;
                    } else {
                        hi = ps_best;
                        fh = res;
                    }
                    if (hi - lo) <= 1e-11 * p_hi.max(1.0) || res.abs() <= 1e-10 * (mp.abs() + 1e-9) {
                        break;
                    }
                    let denom = fh - fl;
                    let p_sec = if denom.abs() > 1e-30 { lo - fl * (hi - lo) / denom } else { 0.5 * (lo + hi) };
                    let margin = 0.05 * (hi - lo);
                    ps_best = if p_sec > lo + margin && p_sec < hi - margin { p_sec } else { 0.5 * (lo + hi) };
                    out = eval_port(ps_best);
                }
            } else {
                ps_best = if fl.abs() <= fh.abs() { lo } else { hi };
                out = eval_port(ps_best);
            }
            let (_, _, u_signed, rs, ts, m_ch, g_loc) = out;
            let sum_ch: f64 = m_ch[..act_n].iter().sum();
            let mo = -sum_ch; // positive leaving pipe into port

            // Build exact mixed port composition & enthalpy from all inflows to the port
            self.fy_buf.fill(0.0);
            let mut m_src = 0.0;
            let mut h_src = 0.0;
            if mo > 0.0 {
                let h_p = mix.h(ts) + 0.5 * u_signed * u_signed;
                let y_p = &self.pipes[pi].y[c * ns..(c + 1) * ns];
                for k in 0..ns {
                    self.fy_buf[k] += mo * y_p[k];
                }
                m_src += mo;
                h_src += mo * h_p;
            }
            for idx in 0..act_n {
                let mk = m_ch[idx];
                if mk > 0.0 {
                    let (vi, _, _, hv, _, _, _) = ch_st[idx];
                    let vy = &self.vols[vi].y;
                    for k in 0..ns {
                        self.fy_buf[k] += mk * vy[k];
                    }
                    m_src += mk;
                    h_src += mk * hv;
                }
            }
            let h_port = if m_src > 1e-18 {
                let inv = 1.0 / m_src;
                for v in self.fy_buf.iter_mut() {
                    *v *= inv;
                }
                h_src * inv
            } else {
                q.h
            };

            // Distribute exact conservative fluxes to each active chamber
            let mut g_ch_out = [0.0f64; 3];
            for idx in 0..act_n {
                let j = act_j[idx];
                let mk = m_ch[idx]; // > 0 leaving chamber, < 0 entering chamber
                g_ch_out[j] = g_loc[idx];
                let (vi, _, _, hv, _, _, _) = ch_st[idx];
                let dm = -mk;
                if dm.abs() <= 0.0 {
                    continue;
                }
                let vv = &mut self.vols[vi];
                vv.thru += dm.abs();
                vv.mdot_acc += dm;
                if mk > 0.0 {
                    let dh = dm * hv;
                    vv.hdot_acc += dh;
                    if vv.fixed.is_none() {
                        self.r[vv.off] += dh;
                        for k in 0..ns {
                            self.r[vv.off + 1 + k] += dm * vv.y[k];
                        }
                    }
                } else {
                    let dh = dm * h_port;
                    vv.hdot_acc += dh;
                    if vv.fixed.is_none() {
                        self.r[vv.off] += dh;
                        for k in 0..ns {
                            self.r[vv.off + 1 + k] += dm * self.fy_buf[k];
                        }
                    }
                }
            }

            // Apply exact conservative flux to pipe end (pi, e)
            let fmom = (rs * u_signed * u_signed + ps_best) * a_end;
            let fen = if mo >= 0.0 { mo * (mix.h(ts) + 0.5 * u_signed * u_signed) } else { mo * h_port };
            {
                let pp = &mut self.pipes[pi];
                pp.bnd_ru[e] += -s * fmom * iv;
                pp.bnd_re[e] -= fen * iv;
                let mo_iv = mo * iv;
                if mo >= 0.0 {
                    let base = c * ns;
                    for k in 0..ns {
                        pp.bnd_ry[e][k] -= mo_iv * pp.y[base + k];
                    }
                } else {
                    for k in 0..ns {
                        pp.bnd_ry[e][k] -= mo_iv * self.fy_buf[k];
                    }
                }
                pp.mdot_end[e] = s * mo;
            }
            self.flows[fi].mdot = sum_ch;
            self.flows[fi].g_b = 0.0;
            if let FlowKind::RotaryPort { g_ch, .. } = &mut self.flows[fi].kind {
                *g_ch = g_ch_out;
            }
            return;
        }

        // Non-characteristic port connection (wired to a Volume / Ambient or shared pipe end)
        let Some(port_node) = self.flows[fi].b else { return };
        let mut m_tot = 0.0;
        let mut g_port_tot = 0.0;
        let mut g_ch_out = [0.0f64; 3];
        for j in 0..3 {
            let cda = cdas[j];
            if cda <= 0.0 {
                continue;
            }
            let ch_node = NodeRef::Vol(vols[j]);
            let (ua, ub) = (self.up(ch_node), self.up(port_node));
            let (from, to, up, pd, sign) =
                if ua.p0 >= ub.p0 { (ch_node, port_node, ua, ub.p, 1.0) } else { (port_node, ch_node, ub, ua.p, -1.0) };
            let (psi, slope_up, slope_dn) = orifice_psi(pd / up.p0, up.gamma);
            let k = cda * up.p0 / (up.r * up.t0).sqrt();
            let md = k * psi;
            m_tot += sign * md;
            let g_up = k * slope_up / up.p0;
            let g_dn = k * slope_dn / up.p0;
            if sign > 0.0 {
                g_ch_out[j] = g_up;
                g_port_tot += g_dn;
            } else {
                g_ch_out[j] = g_dn;
                g_port_tot += g_up;
            }
            self.transfer(from, Some(to), md, up.h0, up.h0);
        }
        self.flows[fi].mdot = m_tot;
        self.flows[fi].g_b = g_port_tot;
        if let FlowKind::RotaryPort { g_ch, .. } = &mut self.flows[fi].kind {
            *g_ch = g_ch_out;
        }
    }

    fn rotary_rates(&mut self, ri: usize, _t: f64) {
        let mut p_arr = [0.0f64; 3];
        let mut t_arr = [0.0f64; 3];
        let mut h_arr = [0.0f64; 3];
        let mut r_arr = [0.0f64; 3];
        let mut g_arr = [1.4f64; 3];
        let mut dv_arr = [0.0f64; 3];
        let mut alpha_arr = [0.0f64; 3];
        let mut open_arr = [false; 3];
        let (vols, theta, phase, omega, p_cc, vd, width, d_eq, ht, apex_cda);
        {
            let r = &self.rotors[ri];
            vols = r.vols;
            theta = r.theta;
            phase = r.phase;
            omega = r.omega;
            p_cc = r.p_cc;
            vd = r.geom.vd;
            width = r.geom.width;
            d_eq = r.geom.d_eq;
            ht = r.ht;
            apex_cda = r.apex_cd * r.apex_area;
            for j in 0..3 {
                let alpha = RotaryRotor::cycle_deg_1080(theta + phase + (j as f64) * 2.0 * PI);
                alpha_arr[j] = alpha;
                dv_arr[j] = r.geom.vol_dv(alpha.to_radians()).1;
                open_arr[j] = r.ports[0].open_frac(alpha) > 0.0 || r.ports[1].open_frac(alpha) > 0.0;
                let v = &self.vols[vols[j]];
                p_arr[j] = v.p;
                t_arr[j] = v.t;
                h_arr[j] = v.h;
                let mix = v.mix.unwrap();
                r_arr[j] = mix.r;
                g_arr[j] = mix.gamma(v.t);
            }
        }
        // Exact indicated torque (p_cc cancels identically across the 3 chambers)
        let t_ind: f64 = (0..3).map(|j| (p_arr[j] - p_cc) * dv_arr[j]).sum();
        let fmep = self.rotors[ri].fmep_pa();
        let t_fric = -fmep * vd / (2.0 * PI) * (omega / 2.0).tanh();
        let t_net = t_ind + t_fric;

        // Wankel Woschni wall heat transfer per chamber
        let v_apex = (1.0 / 3.0) * self.rotors[ri].geom.r_gen * omega.abs();
        let (ht_model, tw, ht_mult) = ht;
        let mut q_tot = 0.0;
        let mut ha_tot = 0.0;
        for j in 0..3 {
            let vi = vols[j];
            let p = p_arr[j];
            let tt = t_arr[j];
            let h_coef = if ht_model == 1 {
                let mut w = if open_arr[j] { 6.18 } else { 2.28 } * v_apex;
                let ch = &self.rotors[ri].ch[j];
                if let (Some((p1, v1, t1)), false, true) = (ch.ivc, open_arr[j], ch.comb_seen) {
                    let pm = p1 * (v1 / self.vols[vi].v).powf(1.32);
                    w += 3.24e-3 * vd * t1 / (p1 * v1) * (p - pm).max(0.0);
                }
                3.26 * d_eq.powf(-0.2) * (p / 1000.0).powf(0.8) * tt.powf(-0.55) * w.max(0.1).powf(0.8)
            } else {
                0.0
            };
            let area = self.rotors[ri].geom.surface_area(alpha_arr[j].to_radians(), self.vols[vi].v);
            let ha = ht_mult * h_coef * area;
            let q = ha * (tw - tt);
            let off = self.vols[vi].off;
            self.r[off] += q;
            self.vols[vi].q_wall += q;
            self.vols[vi].ha_now += ha;
            let ch = &mut self.rotors[ri].ch[j];
            ch.h_coef = h_coef;
            ch.q_wall = q;
            q_tot += q;
            ha_tot += ha;
        }
        let _ = width;

        // Apex-seal compressible blowby leakage across (0<->1), (1<->2), (2<->0)
        let mut blowby_flow = 0.0;
        let mut g_blowby = [0.0f64; 3];
        if apex_cda > 0.0 {
            for (a, b) in [(0usize, 1usize), (1, 2), (2, 0)] {
                let (up, dn) = if p_arr[a] >= p_arr[b] { (a, b) } else { (b, a) };
                let (psi, slope_up, slope_dn) = orifice_psi(p_arr[dn] / p_arr[up], g_arr[up]);
                let k = apex_cda * p_arr[up] / (r_arr[up] * t_arr[up]).sqrt();
                let md = k * psi;
                blowby_flow += md;
                g_blowby[up] += k * slope_up / p_arr[up];
                g_blowby[dn] += k * slope_dn / p_arr[up];
                self.transfer(NodeRef::Vol(vols[up]), Some(NodeRef::Vol(vols[dn])), md, h_arr[up], h_arr[up]);
            }
        }

        let r = &mut self.rotors[ri];
        r.t_ind = t_ind;
        r.t_fric = t_fric;
        r.t_net = t_net;
        r.q_wall_total = q_tot;
        r.ha_total = ha_tot;
        r.blowby_flow = blowby_flow;
        r.g_blowby = g_blowby;
    }

    fn rotary_rates_parallel(&mut self) {
        let mut buf = std::mem::take(&mut self.rotary_rate_buf);
        buf.resize(self.rotors.len(), RotaryRateScratch::default());
        {
            let rotors = &self.rotors;
            let vols = &self.vols;
            buf.par_iter_mut().with_min_len(4).enumerate().for_each(|(ri, out)| {
                let r = &rotors[ri];
                let mut p_arr = [0.0f64; 3];
                let mut t_arr = [0.0f64; 3];
                let mut h_arr = [0.0f64; 3];
                let mut r_arr = [0.0f64; 3];
                let mut g_arr = [1.4f64; 3];
                let mut dv_arr = [0.0f64; 3];
                let mut alpha_arr = [0.0f64; 3];
                let mut open_arr = [false; 3];
                for j in 0..3 {
                    let alpha = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                    alpha_arr[j] = alpha;
                    dv_arr[j] = r.geom.vol_dv(alpha.to_radians()).1;
                    open_arr[j] = r.ports[0].open_frac(alpha) > 0.0 || r.ports[1].open_frac(alpha) > 0.0;
                    let v = &vols[r.vols[j]];
                    p_arr[j] = v.p;
                    t_arr[j] = v.t;
                    h_arr[j] = v.h;
                    let mix = v.mix.unwrap();
                    r_arr[j] = mix.r;
                    g_arr[j] = mix.gamma(v.t);
                }
                let t_ind: f64 = (0..3).map(|j| (p_arr[j] - r.p_cc) * dv_arr[j]).sum();
                let fmep = r.fmep_pa();
                let t_fric = -fmep * r.geom.vd / (2.0 * PI) * (r.omega / 2.0).tanh();
                let t_net = t_ind + t_fric;

                let v_apex = (1.0 / 3.0) * r.geom.r_gen * r.omega.abs();
                let (ht_model, tw, ht_mult) = r.ht;
                let mut q_tot = 0.0;
                let mut ha_tot = 0.0;
                let mut ch_h = [0.0f64; 3];
                let mut ch_q = [0.0f64; 3];
                let mut ch_ha = [0.0f64; 3];
                for j in 0..3 {
                    let vi = r.vols[j];
                    let p = p_arr[j];
                    let tt = t_arr[j];
                    let h_coef = if ht_model == 1 {
                        let mut w = if open_arr[j] { 6.18 } else { 2.28 } * v_apex;
                        let ch = &r.ch[j];
                        if let (Some((p1, v1, t1)), false, true) = (ch.ivc, open_arr[j], ch.comb_seen) {
                            let pm = p1 * (v1 / vols[vi].v).powf(1.32);
                            w += 3.24e-3 * r.geom.vd * t1 / (p1 * v1) * (p - pm).max(0.0);
                        }
                        3.26 * r.geom.d_eq.powf(-0.2) * (p / 1000.0).powf(0.8) * tt.powf(-0.55) * w.max(0.1).powf(0.8)
                    } else {
                        0.0
                    };
                    let area = r.geom.surface_area(alpha_arr[j].to_radians(), vols[vi].v);
                    let ha = ht_mult * h_coef * area;
                    let q = ha * (tw - tt);
                    ch_h[j] = h_coef;
                    ch_q[j] = q;
                    ch_ha[j] = ha;
                    q_tot += q;
                    ha_tot += ha;
                }

                let apex_cda = r.apex_cd * r.apex_area;
                let mut blowby_flow = 0.0;
                let mut g_blowby = [0.0f64; 3];
                let mut transfers = [(0usize, 0usize, 0.0f64, 0.0f64); 3];
                let mut n_transfers = 0usize;
                if apex_cda > 0.0 {
                    for (a, b) in [(0usize, 1usize), (1, 2), (2, 0)] {
                        let (up, dn) = if p_arr[a] >= p_arr[b] { (a, b) } else { (b, a) };
                        let (psi, slope_up, slope_dn) = orifice_psi(p_arr[dn] / p_arr[up], g_arr[up]);
                        let k = apex_cda * p_arr[up] / (r_arr[up] * t_arr[up]).sqrt();
                        let md = k * psi;
                        blowby_flow += md;
                        g_blowby[up] += k * slope_up / p_arr[up];
                        g_blowby[dn] += k * slope_dn / p_arr[up];
                        transfers[n_transfers] = (r.vols[up], r.vols[dn], md, h_arr[up]);
                        n_transfers += 1;
                    }
                }
                *out = RotaryRateScratch {
                    t_ind,
                    t_fric,
                    t_net,
                    q_tot,
                    ha_tot,
                    ch_h,
                    ch_q,
                    ch_ha,
                    blowby_flow,
                    g_blowby,
                    transfers,
                    n_transfers,
                };
            });
        }
        for (ri, out) in buf.iter().enumerate() {
            let vols_r = self.rotors[ri].vols;
            for j in 0..3 {
                let vi = vols_r[j];
                let off = self.vols[vi].off;
                self.r[off] += out.ch_q[j];
                self.vols[vi].q_wall += out.ch_q[j];
                self.vols[vi].ha_now += out.ch_ha[j];
                let ch = &mut self.rotors[ri].ch[j];
                ch.h_coef = out.ch_h[j];
                ch.q_wall = out.ch_q[j];
            }
            for k in 0..out.n_transfers {
                let (v_up, v_dn, md, h_up) = out.transfers[k];
                self.transfer(NodeRef::Vol(v_up), Some(NodeRef::Vol(v_dn)), md, h_up, h_up);
            }
            let r = &mut self.rotors[ri];
            r.t_ind = out.t_ind;
            r.t_fric = out.t_fric;
            r.t_net = out.t_net;
            r.q_wall_total = out.q_tot;
            r.ha_total = out.ha_tot;
            r.blowby_flow = out.blowby_flow;
            r.g_blowby = out.g_blowby;
        }
        self.rotary_rate_buf = buf;
    }

    // --------------------------------------------------------------------------------- stepping

    /// Equivalence ratio of gas `y` (with the engine's fuel stream when known, see [`Mech::phi_stream`]).
    pub(super) fn phi_of(&self, y: &[f64]) -> f64 {
        match &self.fuel_y {
            Some(f) => self.mech.phi_stream(y, f),
            None => self.mech.phi(y),
        }
    }

    /// Non-pipe stability step limit (volumes, orifices/valves, compressor ducts).
    fn max_step_non_pipes(&self, left: f64) -> f64 {
        let mut h = left;
        for v in &self.vols {
            if v.fixed.is_none() && v.thru > 0.0 {
                h = h.min(0.2 * v.m / v.thru);
            }
        }
        let stiff = |n: NodeRef| -> f64 {
            let u = self.up(n);
            if u.m.is_finite() { u.gamma * u.p / u.m } else { 0.0 }
        };
        for f in &self.flows {
            if let FlowKind::RotaryPort { rotor, g_ch, .. } = &f.kind {
                let mut rate = f.b.filter(|_| f.g_b > 0.0).map(|b| f.g_b * stiff(b)).unwrap_or(0.0);
                for (j, &gc) in g_ch.iter().enumerate() {
                    if gc > 0.0 {
                        rate += gc * stiff(NodeRef::Vol(self.rotors[*rotor].vols[j]));
                    }
                }
                if rate > 0.0 {
                    h = h.min(0.8 / rate);
                }
                continue;
            }
            if f.g_a <= 0.0 && f.g_b <= 0.0 {
                continue;
            }
            let rate = (if f.g_a > 0.0 { f.g_a * stiff(f.a) } else { 0.0 })
                + (if f.g_b > 0.0 { f.b.map(stiff).unwrap_or(0.0) * f.g_b } else { 0.0 });
            if rate > 0.0 {
                h = h.min(0.8 / rate);
            }
        }
        for r in &self.rotors {
            for (j, &gb) in r.g_blowby.iter().enumerate() {
                if gb > 0.0 {
                    let rate = gb * stiff(NodeRef::Vol(r.vols[j]));
                    if rate > 0.0 {
                        h = h.min(0.8 / rate);
                    }
                }
            }
        }
        // Compressor duct columns: acoustic Helmholtz stiffness plus global Lipschitz damping bound
        // for the Moore–Greitzer duct ODE (SI units: ṁ [kg/s], A [m²], L [m], U [m/s], ρ [kg/m³], p [Pa]):
        //   dṁ/dt = (A/L)·(Δp_c(ṁ) − 0.25·ρ·v|v| − (p_b − p_0a)),   v = ṁ/(ρ·A)
        //   |∂(dṁ/dt)/∂ṁ| ≤ (U·H·max_s|f'(s)|)/(W·L) + 0.5·|v|/L
        // Using the global maximum slope max_s|f'(s)| over the piecewise cubic/linear range
        // [s_lo, s_hi] = [-2.0, 2.2] (where f'(s) = 1.5·(1 − s²) vanishes at the stationary points
        // s = ±1) prevents Stage 1 of SSP-RK2 from taking an oversized step out of rest (s = −1) or
        // across the characteristic peak (s = +1) into the steep right branch (|f'(s_hi)| = 5.76).
        // Bounding h ≤ 0.8/|λ| keeps SSP-RK2 (stability limit |hλ| ≤ 2) strictly stable even when
        // both ends are fixed-pressure ambient boundaries (where acoustic stiffness vanishes).
        for f in &self.flows {
            if let FlowKind::Compressor { r_tip, area, len, hh, w: ww, shaft, off, .. } = &f.kind {
                let w2 = area / len * (stiff(f.a) + f.b.map(stiff).unwrap_or(0.0));
                if w2 > 0.0 {
                    h = h.min(0.5 / w2.sqrt());
                }
                let md = self.x[*off];
                let ua = self.up(f.a);
                let pb = f.b.map(|b| self.up(b).p).unwrap_or(ua.p0);
                let sh = &self.shafts[*shaft];
                let w_mag = sh.w0.abs().max(sh.at(self.last_dt).1.abs());
                let u = w_mag * r_tip;
                let (s_lo, s_hi) = (-2.0_f64, 2.2_f64);
                let df_max = 1.5_f64.max((1.5 - 1.5 * s_lo * s_lo).abs()).max((1.5 - 1.5 * s_hi * s_hi).abs());
                let vel = if ua.rho > 0.0 { md / (ua.rho * area) } else { 0.0 };
                let v_char = (s_hi + 1.0) * ww * u;
                let v_dp = if ua.rho > 0.0 { (4.0 * (pb - ua.p0).abs() / ua.rho).sqrt() } else { 0.0 };
                let vel_mag = vel.abs().max(v_char).max(v_dp);
                let damp_rate = (u * hh * df_max / (ww * len)) + 0.5 * vel_mag / len;
                if damp_rate > 0.0 {
                    h = h.min(0.8 / damp_rate);
                }
            }
        }
        h
    }

    /// Stability step limit over active (non-coarse) pipes, volumes, and flows.
    fn max_step_active(&self, left: f64) -> f64 {
        let mut h = self.max_step_non_pipes(left);
        for p in &self.pipes {
            if !p.lts_coarse {
                h = h.min(p.cfl_step(self.cfl));
            }
        }
        h
    }

    fn pipes_stage1_derive_rates(&mut self, h: f64) -> Result<(), String> {
        let ns = self.ns;
        let mech = &self.mech;
        let n_threads = self.pipe_par_threads();
        if n_threads >= 2 {
            let min_len = self.pipe_par_min_len();
            crate::exec::run_with_threads(n_threads, || {
                self.pipes.par_iter_mut().with_min_len(min_len).try_for_each(|p| {
                    if !p.lts_coarse {
                        p.rk2_stage1(h, ns);
                        p.derive_cells(mech, ns, false)?;
                        p.interior_rates(ns, false);
                    }
                    Ok(())
                })
            })
        } else {
            for p in self.pipes.iter_mut() {
                if !p.lts_coarse {
                    p.rk2_stage1(h, ns);
                    p.derive_cells(mech, ns, true)?;
                    p.interior_rates(ns, true);
                }
            }
            Ok(())
        }
    }

    fn pipes_stage2_derive(&mut self, h: f64) -> Result<(), String> {
        let ns = self.ns;
        let mech = &self.mech;
        let n_threads = self.pipe_par_threads();
        if n_threads >= 2 {
            let min_len = self.pipe_par_min_len();
            crate::exec::run_with_threads(n_threads, || {
                self.pipes.par_iter_mut().with_min_len(min_len).try_for_each(|p| {
                    if !p.lts_coarse {
                        p.rk2_stage2(h, ns);
                        p.derive_cells(mech, ns, false)?;
                    }
                    Ok(())
                })
            })
        } else {
            for p in self.pipes.iter_mut() {
                if !p.lts_coarse {
                    p.rk2_stage2(h, ns);
                    p.derive_cells(mech, ns, true)?;
                }
            }
            Ok(())
        }
    }

    fn finish_coarse_pipes(&mut self, step_done: usize, max_s: usize, force_all: bool) -> Result<(), String> {
        let ns = self.ns;
        let mech = &self.mech;
        let has_due = self.pipes.iter().any(|p| p.lts_coarse && (force_all || (step_done % p.lts_stride == 0)));
        if !has_due {
            return Ok(());
        }
        let rearm = !force_all && step_done < max_s;
        let n_threads = self.pipe_par_threads();
        let par_pipes = self.use_parallel_pipes();
        let allow_inner = !par_pipes;
        let run_one = |p: &mut Pipe| -> Result<(), String> {
            if !p.lts_coarse || (!force_all && (step_done % p.lts_stride != 0)) {
                return Ok(());
            }
            let h_c = p.lts_elapsed;
            if h_c > 0.0 {
                let q0 = p.q_now;
                let ha0 = p.ha_now;
                p.rk2_finish_coarse(h_c, mech, ns, allow_inner)?;
                p.q_int += 0.5 * h_c * (q0 + p.q_now);
                p.ha_int += 0.5 * h_c * (ha0 + p.ha_now);
            } else {
                p.clear_acc();
                p.lts_coarse = false;
                p.lts_elapsed = 0.0;
            }
            if rearm {
                p.interior_rates(ns, allow_inner);
                p.rk2_save_u0();
                p.clear_acc();
                p.lts_coarse = true;
                p.lts_elapsed = 0.0;
            }
            Ok(())
        };
        if par_pipes {
            let min_len = self.pipe_par_min_len();
            crate::exec::run_with_threads(n_threads, || {
                self.pipes.par_iter_mut().with_min_len(min_len).try_for_each(run_one)
            })
        } else {
            for p in self.pipes.iter_mut() {
                run_one(p)?;
            }
            Ok(())
        }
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
            if p.lts_coarse {
                p.accumulate_bnd(w);
            } else {
                p.q_int += w * p.q_now;
                p.ha_int += w * p.ha_now;
            }
        }
        for f in self.flows.iter_mut() {
            f.mdot_int += w * f.mdot;
            match &mut f.kind {
                FlowKind::Nozzle { thrust, t_int, .. } => *t_int += w * *thrust,
                FlowKind::Injector { total, .. } => *total += w * f.mdot,
                FlowKind::Compressor { power, power_int, .. } | FlowKind::Turbine { power, power_int, .. } => {
                    *power_int += w * *power
                }
                _ => {}
            }
        }
        for c in self.cyls.iter_mut() {
            // indicated work ∮p·dV with the weights of the Runge–Kutta stages (second order in time),
            // split into high-pressure gross loop ([-180°, 180°] on 4-stroke, entire cycle on 2-stroke)
            // and gas-exchange pumping loop (|phi| > 180° on 4-stroke)
            let v = &self.vols[c.vol];
            let dw = w * v.p * v.dvdt;
            c.cyc_work += dw;
            let phi = c.cycle_deg(c.theta);
            if c.period < 540.0 || (-180.0..=180.0).contains(&phi) {
                c.cyc_work_gross += dw;
            } else {
                c.cyc_work_pump += dw;
            }
            match &mut c.kin {
                Kin::Crank(si) => self.shafts[*si].t_int += w * c.torque,
                Kin::Piston { f_int, .. } => *f_int += w * c.force,
            }
        }
        for r in self.rotors.iter_mut() {
            let fric_pow = (-r.t_fric * r.omega) / 3.0;
            for j in 0..3 {
                let v = &self.vols[r.vols[j]];
                let dw = w * v.p * v.dvdt;
                r.ch[j].cyc_work += dw;
                let alpha = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                if (-270.0..=270.0).contains(&alpha) {
                    r.ch[j].cyc_work_gross += dw;
                } else {
                    r.ch[j].cyc_work_pump += dw;
                }
                r.ch[j].cyc_fric += w * fric_pow;
            }
            self.shafts[r.shaft].t_int += w * r.t_net;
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
        if !self.cyls.is_empty() || !self.rotors.is_empty() {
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

    /// Advances the network from `self.t` by `dt` (one study step) and updates channel outputs.
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        self.advance_ex(dt, true)
    }

    /// Starts macro-step load and heat accumulation for multi-rate gas sub-stepping (`gas_dt < macro_dt`).
    ///
    /// Snapshots Chrono-coupled shaft and 3D piston kinematics at the macro-step start `t0` so
    /// subsequent [`Runtime::advance_macro_substep`] calls continue smoothly along the macro-step
    /// quadratic trajectory rather than rewinding to `t0`, and resets all macro-step integral buffers.
    pub fn begin_macro_step(&mut self) {
        let acc = &mut self.macro_acc;
        acc.active = true;
        acc.dt_sum = 0.0;

        acc.shaft_kin0.clear();
        acc.shaft_kin0.extend(self.shafts.iter().map(|s| (s.th0, s.w0, s.a0)));
        acc.piston_kin0.clear();
        acc.piston_kin0.extend(self.cyls.iter().map(|c| match &c.kin {
            Kin::Piston { s0, v0, a0, .. } => (*s0, *v0, *a0),
            Kin::Crank(_) => (0.0, 0.0, 0.0),
        }));

        acc.shaft_t_int.clear();
        acc.shaft_t_int.resize(self.shafts.len(), 0.0);
        acc.piston_f_int.clear();
        acc.piston_f_int.resize(self.cyls.len(), 0.0);
        acc.nozzle_t_int.clear();
        acc.nozzle_t_int.resize(self.flows.len(), 0.0);
        acc.vol_q_int.clear();
        acc.vol_q_int.resize(self.vols.len(), 0.0);
        acc.vol_ha_int.clear();
        acc.vol_ha_int.resize(self.vols.len(), 0.0);
        acc.vol_mdot_int.clear();
        acc.vol_mdot_int.resize(self.vols.len(), 0.0);
        acc.vol_hdot_int.clear();
        acc.vol_hdot_int.resize(self.vols.len(), 0.0);
        acc.vol_hrr_int.clear();
        acc.vol_hrr_int.resize(self.vols.len(), 0.0);
        acc.cyl_q_rate_int.clear();
        acc.cyl_q_rate_int.resize(self.cyls.len(), 0.0);
        acc.pipe_q_int.clear();
        acc.pipe_q_int.resize(self.pipes.len(), 0.0);
        acc.pipe_ha_int.clear();
        acc.pipe_ha_int.resize(self.pipes.len(), 0.0);
        acc.pipe_mdot_int.clear();
        acc.pipe_mdot_int.resize(self.pipes.len(), [0.0; 2]);
        acc.flow_mdot_int.clear();
        acc.flow_mdot_int.resize(self.flows.len(), 0.0);
        acc.flow_power_int.clear();
        acc.flow_power_int.resize(self.flows.len(), 0.0);
    }

    /// Advances one gas sub-step of length `dt_sub` inside an active macro step started by
    /// [`Runtime::begin_macro_step`], accumulating all shaft torque, piston force, nozzle thrust,
    /// wall heat, conductance, and port flow integrals into the macro-step totals.
    pub fn advance_macro_substep(&mut self, dt_sub: f64) -> Result<(), String> {
        if self.macro_acc.active && self.macro_acc.dt_sum > 0.0 {
            let t_rel = self.macro_acc.dt_sum;
            for (i, s) in self.shafts.iter_mut().enumerate() {
                if s.chrono.is_some() {
                    let (th, w, a) = self.macro_acc.shaft_kin0[i];
                    s.th0 = th + w * t_rel + 0.5 * a * t_rel * t_rel;
                    s.w0 = w + a * t_rel;
                    s.a0 = a;
                }
            }
            for (i, c) in self.cyls.iter_mut().enumerate() {
                if let Kin::Piston { s0, v0, a0, .. } = &mut c.kin {
                    let (sb, vb, ab) = self.macro_acc.piston_kin0[i];
                    *s0 = sb + vb * t_rel + 0.5 * ab * t_rel * t_rel;
                    *v0 = vb + ab * t_rel;
                    *a0 = ab;
                }
            }
        }
        self.advance_ex(dt_sub, false)?;
        let acc = &mut self.macro_acc;
        if acc.active {
            acc.dt_sum += dt_sub;
            for (i, s) in self.shafts.iter().enumerate() {
                acc.shaft_t_int[i] += s.t_int;
            }
            for (i, c) in self.cyls.iter().enumerate() {
                acc.cyl_q_rate_int[i] += c.q_rate * dt_sub;
                if let Kin::Piston { f_int, .. } = &c.kin {
                    acc.piston_f_int[i] += *f_int;
                }
            }
            for (i, f) in self.flows.iter().enumerate() {
                acc.flow_mdot_int[i] += f.mdot_int;
                match &f.kind {
                    FlowKind::Nozzle { t_int, .. } => acc.nozzle_t_int[i] += *t_int,
                    FlowKind::Compressor { power_int, .. } | FlowKind::Turbine { power_int, .. } => {
                        acc.flow_power_int[i] += *power_int;
                    }
                    _ => {}
                }
            }
            for (i, v) in self.vols.iter().enumerate() {
                acc.vol_q_int[i] += v.q_int;
                acc.vol_ha_int[i] += v.ha_int;
                acc.vol_mdot_int[i] += v.mdot_int;
                acc.vol_hdot_int[i] += v.hdot_int;
                acc.vol_hrr_int[i] += v.hrr * dt_sub;
            }
            for (i, p) in self.pipes.iter().enumerate() {
                acc.pipe_q_int[i] += p.q_int;
                acc.pipe_ha_int[i] += p.ha_int;
                acc.pipe_mdot_int[i][0] += p.mdot_int[0];
                acc.pipe_mdot_int[i][1] += p.mdot_int[1];
            }
        }
        Ok(())
    }

    /// Finalizes an active macro step: writes the summed macro-step integrals (`t_int`, `f_int`,
    /// `q_int`, `ha_int`, `mdot_int`, `hdot_int`, `power_int`) and their macro-step means
    /// (`integral / sum_dt`) back onto the network elements, refreshes channel outputs when
    /// `compute_outputs` is true, and returns the total accumulated duration `sum_dt` [s].
    pub fn finish_macro_step(&mut self, compute_outputs: bool) -> f64 {
        let dt_tot = {
            let acc = &mut self.macro_acc;
            if !acc.active {
                return self.last_dt;
            }
            let dt_tot = acc.dt_sum;
            let inv_dt = if dt_tot > 0.0 { 1.0 / dt_tot } else { 0.0 };
            self.last_dt = dt_tot;
            for (i, s) in self.shafts.iter_mut().enumerate() {
                s.t_int = acc.shaft_t_int[i];
            }
            for (i, c) in self.cyls.iter_mut().enumerate() {
                c.q_rate = acc.cyl_q_rate_int[i] * inv_dt;
                if let Kin::Piston { f_int, .. } = &mut c.kin {
                    *f_int = acc.piston_f_int[i];
                }
            }
            for (i, f) in self.flows.iter_mut().enumerate() {
                f.mdot_int = acc.flow_mdot_int[i];
                f.mdot_mean = f.mdot_int * inv_dt;
                match &mut f.kind {
                    FlowKind::Nozzle { t_int, .. } => *t_int = acc.nozzle_t_int[i],
                    FlowKind::Compressor { power_int, power_mean, .. }
                    | FlowKind::Turbine { power_int, power_mean, .. } => {
                        *power_int = acc.flow_power_int[i];
                        *power_mean = *power_int * inv_dt;
                    }
                    _ => {}
                }
            }
            for (i, v) in self.vols.iter_mut().enumerate() {
                v.q_int = acc.vol_q_int[i];
                v.ha_int = acc.vol_ha_int[i];
                v.mdot_int = acc.vol_mdot_int[i];
                v.hdot_int = acc.vol_hdot_int[i];
                v.q_mean = v.q_int * inv_dt;
                v.ha_mean = v.ha_int * inv_dt;
                v.mdot_mean = v.mdot_int * inv_dt;
                v.hdot_mean = v.hdot_int * inv_dt;
                v.hrr = acc.vol_hrr_int[i] * inv_dt;
            }
            for (i, p) in self.pipes.iter_mut().enumerate() {
                p.q_int = acc.pipe_q_int[i];
                p.ha_int = acc.pipe_ha_int[i];
                p.mdot_int = acc.pipe_mdot_int[i];
                p.q_mean = p.q_int * inv_dt;
                p.ha_mean = p.ha_int * inv_dt;
                p.mdot_mean[0] = p.mdot_int[0] * inv_dt;
                p.mdot_mean[1] = p.mdot_int[1] * inv_dt;
            }
            acc.active = false;
            acc.dt_sum = 0.0;
            dt_tot
        };
        if compute_outputs {
            self.outputs();
        }
        dt_tot
    }

    /// Cancels an in-progress macro-step accumulation (used on error recovery).
    pub fn cancel_macro_step(&mut self) {
        self.macro_acc.active = false;
        self.macro_acc.dt_sum = 0.0;
    }

    /// Advances the network from `self.t` by `dt`; when `compute_outputs` is false, defers
    /// assembling `self.out` (used on non-recording co-simulation steps when no control block reads gas).
    pub fn advance_ex(&mut self, dt: f64, compute_outputs: bool) -> Result<(), String> {
        self.ensure_topology();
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
        if n_sub > 1 {
            self.hrr_sum.clear();
            self.hrr_sum.resize(self.vols.len(), 0.0);
        }
        let lts_allowed = self.pipes.len() >= 2 && self.pipes.iter().all(|p| p.side.is_none());
        if self.lts_strides.len() != self.pipes.len() {
            self.lts_strides.resize(self.pipes.len(), 1);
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
                let h_non_pipe = self.max_step_non_pipes(left);
                let mut h_pipe_min = left;
                let mut h_pipe_max = 0.0_f64;
                for p in &self.pipes {
                    let hc = p.cfl_step(self.cfl);
                    if hc < h_pipe_min {
                        h_pipe_min = hc;
                    }
                    if hc > h_pipe_max {
                        h_pipe_max = hc;
                    }
                }
                let h_min = h_non_pipe.min(h_pipe_min).min(left);
                // no floor on the step: the acoustic CFL and the stability limits of the flows are binding. A step
                // that collapses (a stiff or unstable state) stops the run instead of crawling for ever
                if h_min < 1e-12 && h_min < left {
                    return Err(format!(
                        "gas dynamics: the stable time step collapsed to {h_min:.2e} s at t = {tt:.6} s (stiff or unstable state)"
                    ));
                }

                // Decide between uniform fused SSP-RK2 and conservative power-of-2 Local Time Stepping (LTS)
                let mut max_s = 1usize;
                if lts_allowed && h_pipe_max >= 2.0 * h_min && left >= 2.0 * h_min {
                    for (pi, p) in self.pipes.iter().enumerate() {
                        let hc = 0.75 * p.cfl_step(self.cfl);
                        let mut st = if hc >= 4.0 * h_min && left >= 4.0 * h_min {
                            4
                        } else if hc >= 2.0 * h_min && left >= 2.0 * h_min {
                            2
                        } else {
                            1
                        };
                        // Keep non-characteristic End::Flow pipes on stride 1
                        if (p.ends[0] == End::Flow && !p.char_valve[0]) || (p.ends[1] == End::Flow && !p.char_valve[1])
                        {
                            st = 1;
                        }
                        self.lts_strides[pi] = st;
                    }
                    // Direct pipe-to-pipe joins conserve mass, species, momentum and energy via
                    // flux-buffered LTS (`bnd_*` -> `acc_*`): enforce 2:1 power-of-2 stride grading
                    // across `End::Pipe` interfaces for acoustic stability.
                    for _ in 0..4 {
                        let mut changed = false;
                        for (pi, p) in self.pipes.iter().enumerate() {
                            for e in 0..2 {
                                if let End::Pipe(pj, _) = p.ends[e] {
                                    let lim_i = (2 * self.lts_strides[pj]).min(4);
                                    let lim_j = (2 * self.lts_strides[pi]).min(4);
                                    if self.lts_strides[pi] > lim_i {
                                        self.lts_strides[pi] = lim_i;
                                        changed = true;
                                    }
                                    if self.lts_strides[pj] > lim_j {
                                        self.lts_strides[pj] = lim_j;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    max_s = self.lts_strides.iter().copied().max().unwrap_or(1);
                }

                if max_s <= 1 {
                    // Uniform fused SSP-RK2 step
                    let h = h_min;
                    self.x0.copy_from_slice(&self.x);
                    self.accumulate(0.5 * h);
                    for i in 0..self.x.len() {
                        self.x[i] = self.x0[i] + h * self.r[i];
                    }
                    self.pipes_stage1_derive_rates(h)?;
                    self.derive_vols(tt + h)?;
                    self.pending_torque.clear();
                    self.rates_body(tt + h, false)?;
                    self.accumulate(0.5 * h);
                    for i in 0..self.x.len() {
                        self.x[i] = 0.5 * (self.x0[i] + self.x[i] + h * self.r[i]);
                    }
                    self.pipes_stage2_derive(h)?;
                    self.derived_pipes = true;
                    tt += h;
                    self.substeps += 1;
                } else {
                    // Conservative power-of-2 LTS macro-cycle of `max_s` fine substeps
                    let h_target = (left / max_s as f64).min(h_min);
                    for (pi, p) in self.pipes.iter_mut().enumerate() {
                        let st = self.lts_strides[pi];
                        p.lts_stride = st;
                        if st > 1 {
                            p.rk2_save_u0();
                            p.clear_acc();
                            p.lts_coarse = true;
                            p.lts_elapsed = 0.0;
                        } else {
                            p.lts_coarse = false;
                            p.lts_elapsed = 0.0;
                        }
                    }
                    for m in 0..max_s {
                        let rem = end_s - tt;
                        if rem <= 1e-15 * dt.max(1.0) {
                            break;
                        }
                        let h_m = if m == 0 {
                            h_target.min(rem)
                        } else {
                            guard += 1;
                            if guard > 5_000_000 {
                                return Err("gas dynamics: too many sub-steps".into());
                            }
                            self.pending_torque.clear();
                            self.derive_vols(tt)?;
                            self.rates_body(tt, true)?;
                            let h_now = self.max_step_active(rem);
                            let hm = h_now.min(h_target).min(rem);
                            if hm < 1e-12 && hm < rem {
                                return Err(format!(
                                    "gas dynamics: the stable time step collapsed to {hm:.2e} s at t = {tt:.6} s (stiff or unstable state)"
                                ));
                            }
                            hm
                        };
                        self.x0.copy_from_slice(&self.x);
                        self.accumulate(0.5 * h_m);
                        for i in 0..self.x.len() {
                            self.x[i] = self.x0[i] + h_m * self.r[i];
                        }
                        self.pipes_stage1_derive_rates(h_m)?;
                        self.derive_vols(tt + h_m)?;
                        self.pending_torque.clear();
                        self.rates_body(tt + h_m, false)?;
                        self.accumulate(0.5 * h_m);
                        for i in 0..self.x.len() {
                            self.x[i] = 0.5 * (self.x0[i] + self.x[i] + h_m * self.r[i]);
                        }
                        self.pipes_stage2_derive(h_m)?;
                        for p in self.pipes.iter_mut() {
                            if p.lts_coarse {
                                p.lts_elapsed += h_m;
                            }
                        }
                        tt += h_m;
                        self.substeps += 1;
                        self.finish_coarse_pipes(m + 1, max_s, false)?;
                    }
                    // Flush any coarse pipes still pending if the window ended early
                    self.finish_coarse_pipes(max_s, max_s, true)?;
                    self.derived_pipes = true;
                }
            }
            self.derive_vols(end_s)?;
            if !self.derived_pipes {
                self.derive_pipes(true)?;
            }
            let (chem_vols, chem_pipes) = self.chemistry(t_a, end_s - t_a)?;
            for vi in chem_vols {
                self.derive_vol(vi)?;
            }
            if chem_pipes {
                self.derived_pipes = false;
                self.derive_pipes(true)?;
            }
            if n_sub > 1 {
                for (i, v) in self.vols.iter().enumerate() {
                    self.hrr_sum[i] += v.hrr * (end_s - t_a);
                }
            }
        }
        self.t = end;
        if n_sub > 1 {
            // heat release rate reported as the mean over the study step
            for (v, s) in self.vols.iter_mut().zip(&self.hrr_sum) {
                v.hrr = s / dt;
            }
        }
        self.end_step(dt);
        if compute_outputs {
            self.outputs();
        }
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
            match &mut f.kind {
                FlowKind::Nozzle { t_int, .. } => *t_int = 0.0,
                FlowKind::Compressor { power_int, .. } | FlowKind::Turbine { power_int, .. } => *power_int = 0.0,
                _ => {}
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

    /// Advances a live 1D `FlowKind::Catalyst` monolith (DOC / NH3-SCR + optional DPF) by `dt` [s]
    /// using the live upstream gas state and step-mean mass flow, updating the converted outlet
    /// composition (with exact stoichiometric mass conservation), outlet total enthalpy, and wall heat.
    fn advance_catalyst_flow(&mut self, fi: usize, dt: f64, mdot_mean: f64) {
        let a = self.flows[fi].a;
        let ua = self.up(a);
        let ns = self.ns;
        let y_in: Vec<f64> = Self::y_of_parts(&self.vols, &self.pipes, ns, a).to_vec();
        let x_in = self.mech.y_to_x(&y_in);

        let FlowKind::Catalyst(cat) = &mut self.flows[fi].kind else { return };
        let x_or = |idx: Option<usize>, fallback: f64| -> f64 {
            idx.and_then(|k| x_in.get(k).copied()).unwrap_or(fallback).max(0.0)
        };
        let inlet = crate::electrochem::aftertreatment::ExhaustGas {
            mass_flow_kg_s: mdot_mean.max(0.0),
            temp_k: ua.t0.clamp(150.0, 3500.0),
            pressure_pa: ua.p.max(1000.0),
            y_co: x_or(cat.i_co, cat.default_y_co),
            y_hc: 0.0,
            y_no: x_or(cat.i_no, cat.default_y_no),
            y_no2: x_or(cat.i_no2, cat.default_y_no2),
            y_nh3: x_or(cat.i_nh3, cat.default_y_nh3),
            y_o2: x_or(cat.i_o2, 0.10),
            y_h2o: x_or(cat.i_h2o, 0.0),
            y_co2: x_or(cat.i_co2, 0.0),
            soot_conc_kg_m3: 2.0e-5,
        };

        let mut stream = inlet;
        let mut dp_tot = 0.0;
        let mut exo_tot = 0.0;
        let mut wall_in_tot = 0.0;
        let mut conv_co = 0.0;
        let mut conv_nox = 0.0;

        if let Some(doc) = cat.doc.as_mut() {
            let r = doc.step(stream, dt);
            stream = r.outlet;
            dp_tot += r.pressure_drop_pa;
            exo_tot += r.exotherm_w;
            wall_in_tot += r.wall_heat_in_w;
            conv_co = r.conversion_co;
        }
        if let Some(scr) = cat.scr.as_mut() {
            let r = scr.step(stream, dt);
            stream = r.outlet;
            dp_tot += r.pressure_drop_pa;
            exo_tot += r.exotherm_w;
            wall_in_tot += r.wall_heat_in_w;
            conv_nox = r.conversion_nox;
        }
        if let Some(dpf) = cat.dpf.as_mut() {
            let r = dpf.step(stream, dt);
            wall_in_tot += dpf.cfg.ua_loss_w_k * (dpf.cfg.t_ambient_k - r.temp_substrate_k);
            stream = r.outlet;
            dp_tot += r.dp_total_pa;
            exo_tot += r.regen_exotherm_w;
        }

        // Exact stoichiometric mass-conserving outlet mass fractions
        let mut n_sp: Vec<f64> =
            (0..ns).map(|k| y_in[k] / self.mech.species[k].w.max(1e-9)).collect();
        if let (Some(ico), Some(io2), Some(ico2)) = (cat.i_co, cat.i_o2, cat.i_co2)
            && conv_co > 0.0
            && n_sp[ico] > 0.0
        {
            let dn_co = (n_sp[ico] * conv_co).min(2.0 * n_sp[io2]).max(0.0);
            n_sp[ico] -= dn_co;
            n_sp[io2] -= 0.5 * dn_co;
            n_sp[ico2] += dn_co;
        }
        if let (Some(ino), Some(inh3), Some(io2), Some(in2), Some(ih2o)) =
            (cat.i_no, cat.i_nh3, cat.i_o2, cat.i_n2, cat.i_h2o)
            && conv_nox > 0.0
            && n_sp[ino] > 0.0
        {
            let dn_no = (n_sp[ino] * conv_nox).min(n_sp[inh3]).min(4.0 * n_sp[io2]).max(0.0);
            n_sp[ino] -= dn_no;
            n_sp[inh3] -= dn_no;
            n_sp[io2] -= 0.25 * dn_no;
            n_sp[in2] += dn_no;
            n_sp[ih2o] += 1.5 * dn_no;
        }
        let mut y_out: Vec<f64> =
            (0..ns).map(|k| (n_sp[k] * self.mech.species[k].w).max(0.0)).collect();
        let sum_y: f64 = y_out.iter().sum();
        if sum_y > 1e-12 {
            for y in &mut y_out {
                *y /= sum_y;
            }
        } else {
            y_out.copy_from_slice(&y_in);
        }

        let t_out = stream.temp_k.clamp(150.0, 3500.0);
        let h_out = self.mech.mix(&y_out).h(t_out);
        let ha = cat.total_wall_conductance();
        cat.y_out = y_out;
        cat.h_out = h_out;
        cat.t_out = t_out;
        cat.t_solid = cat.mean_solid_temp();
        cat.dp_pa = dp_tot;
        cat.conv_co = conv_co;
        cat.conv_nox = conv_nox;
        cat.y_co_out_ppm = stream.y_co * 1e6;
        cat.exotherm_w = exo_tot;
        cat.q_mean = wall_in_tot;
        cat.q_int = wall_in_tot * dt;
        cat.ha_mean = ha;
        cat.ha_int = ha * dt;
        cat.m_tot_kg += mdot_mean.max(0.0) * dt;
        cat.exotherm_j += exo_tot * dt;
        cat.wall_heat_in_j += wall_in_tot * dt;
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
            if p.report && !p.prim.is_empty() {
                let pmax = p.prim.iter().map(|q| q.p).fold(0.0_f64, f64::max);
                if pmax > p.peak_p_max || p.peak_p_profile.len() != p.n {
                    p.peak_p_max = pmax;
                    p.peak_p_time = t;
                    p.peak_p_profile.clear();
                    p.peak_p_profile.extend(p.prim.iter().map(|q| q.p));
                }
            }
            if let Some(tr) = &mut p.track {
                let (i, pmax) = p
                    .prim
                    .iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |a, (i, q)| if q.p > a.1 { (i, q.p) } else { a });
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
        for fi in 0..self.flows.len() {
            let mdot_int = self.flows[fi].mdot_int;
            let mdot_mean = mdot_int / dt;
            self.flows[fi].mdot_mean = mdot_mean;
            let is_catalyst = match &mut self.flows[fi].kind {
                FlowKind::Compressor { power_int, power_mean, .. }
                | FlowKind::Turbine { power_int, power_mean, .. } => {
                    *power_mean = *power_int / dt;
                    false
                }
                FlowKind::FuelCellGas(fc) => {
                    fc.total_h2 += if fc.is_electrolyzer {
                        mdot_int.max(0.0)
                    } else if fc.is_anode {
                        (-mdot_int).max(0.0)
                    } else {
                        0.0
                    };
                    false
                }
                FlowKind::Catalyst(_) => true,
                _ => false,
            };
            if is_catalyst {
                self.advance_catalyst_flow(fi, dt, mdot_mean);
            }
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
                        && matches!(inj.target, super::engine::EngineTarget::Cyl(c) if c == ci)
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
            if let Some((phi0, p0)) = c.cyc_p_prev {
                let dth = phi - phi0;
                if dth > 1e-6 && dth <= 30.0 {
                    let dp_bar_deg = ((p - p0) * 1e-5) / dth;
                    if dp_bar_deg > c.cyc_dp_dtheta_max {
                        c.cyc_dp_dtheta_max = dp_bar_deg;
                    }
                }
            }
            c.cyc_p_prev = Some((phi, p));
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
                    let vd = c.vd();
                    let (q_ca10, q_ca50, q_ca90) = phasing_from_q_trace(&c.cyc_q_trace, c.period);
                    let ca10 = c.cyc_ca10.unwrap_or(q_ca10);
                    let ca50 = c.cyc_ca50.unwrap_or(q_ca50);
                    let ca90 = c.cyc_ca90.unwrap_or(q_ca90);
                    let burn_dur =
                        if ca10.is_finite() && ca90.is_finite() { (ca90 - ca10).rem_euclid(c.period) } else { f64::NAN };
                    c.last = Some(CycleStats {
                        imep: c.cyc_work / vd,
                        imep_gross: c.cyc_work_gross / vd,
                        imep_pump: c.cyc_work_pump / vd,
                        work: c.cyc_work,
                        fuel_energy: c.cyc_fuel,
                        fuel_supplied: c.cyc_supplied,
                        pmax: c.cyc_pmax.0,
                        pmax_deg: c.cyc_pmax.1,
                        ca10,
                        ca50,
                        ca90,
                        burn_dur,
                        dp_dtheta_max: c.cyc_dp_dtheta_max,
                        period_s,
                    });
                }
                c.cyc_work = 0.0;
                c.cyc_work_gross = 0.0;
                c.cyc_work_pump = 0.0;
                c.cyc_fuel = 0.0;
                c.cyc_supplied = 0.0;
                c.cyc_pmax = (0.0, 0.0);
                c.cyc_q = 0.0;
                c.cyc_ca10 = None;
                c.cyc_ca50 = None;
                c.cyc_ca90 = None;
                c.cyc_q_trace.clear();
                c.cyc_dp_dtheta_max = 0.0;
                c.cyc_p_prev = None;
            }
            c.phi_prev = phi;
        }
        // rotary rotor chamber cycle bookkeeping
        for ri in 0..self.rotors.len() {
            let r = &mut self.rotors[ri];
            let (theta, phase, omega, vd, in_close) = (r.theta, r.phase, r.omega, r.geom.vd, r.ports[0].close);
            for j in 0..3 {
                let vi = r.vols[j];
                let (p, vv, tt) = (self.vols[vi].p, self.vols[vi].v, self.vols[vi].t);
                let ch = &mut r.ch[j];
                let alpha = RotaryRotor::cycle_deg_1080(theta + phase + (j as f64) * 2.0 * PI);
                if p > ch.cyc_pmax.0 {
                    ch.cyc_pmax = (p, alpha);
                }
                if let Some((a0, p0)) = ch.cyc_p_prev {
                    let dth = alpha - a0;
                    if dth > 1e-6 && dth <= 45.0 {
                        let dp_bar_deg = ((p - p0) * 1e-5) / dth;
                        if dp_bar_deg > ch.cyc_dp_dtheta_max {
                            ch.cyc_dp_dtheta_max = dp_bar_deg;
                        }
                    }
                }
                ch.cyc_p_prev = Some((alpha, p));
                if crossed(ch.alpha_prev, alpha, in_close, 1080.0) {
                    ch.ivc = Some((p, vv, tt));
                    ch.comb_seen = false;
                }
                if alpha < ch.alpha_prev - 540.0 {
                    ch.cycles += 1;
                    if ch.cycles >= 2 {
                        let period_rev_s = (2.0 * PI) / omega.abs().max(1e-9);
                        let imep = ch.cyc_work / vd;
                        let fmep = ch.cyc_fric / vd;
                        let (q_ca10, q_ca50, q_ca90) = phasing_from_q_trace(&ch.cyc_q_trace, 1080.0);
                        let ca10 = ch.cyc_ca10.unwrap_or(q_ca10);
                        let ca50 = ch.cyc_ca50.unwrap_or(q_ca50);
                        let ca90 = ch.cyc_ca90.unwrap_or(q_ca90);
                        let burn_dur =
                            if ca10.is_finite() && ca90.is_finite() { (ca90 - ca10).rem_euclid(1080.0) } else { f64::NAN };
                        r.last = Some(RotaryStats {
                            imep,
                            imep_gross: ch.cyc_work_gross / vd,
                            imep_pump: ch.cyc_work_pump / vd,
                            fmep,
                            bmep: imep - fmep,
                            work: ch.cyc_work,
                            ind_power: ch.cyc_work / period_rev_s,
                            fuel_energy: ch.cyc_fuel,
                            fuel_supplied: ch.cyc_supplied,
                            pmax: ch.cyc_pmax.0,
                            pmax_deg: ch.cyc_pmax.1,
                            ca10,
                            ca50,
                            ca90,
                            burn_dur,
                            dp_dtheta_max: ch.cyc_dp_dtheta_max,
                            period_s: period_rev_s,
                        });
                    }
                    ch.cyc_work = 0.0;
                    ch.cyc_work_gross = 0.0;
                    ch.cyc_work_pump = 0.0;
                    ch.cyc_fric = 0.0;
                    ch.cyc_fuel = 0.0;
                    ch.cyc_supplied = 0.0;
                    ch.cyc_pmax = (0.0, 0.0);
                    ch.cyc_ca10 = None;
                    ch.cyc_ca50 = None;
                    ch.cyc_ca90 = None;
                    ch.cyc_q_trace.clear();
                    ch.cyc_dp_dtheta_max = 0.0;
                    ch.cyc_p_prev = None;
                }
                ch.alpha_prev = alpha;
            }
            r.phi_prev = RotaryRotor::cycle_deg_360(theta + phase);
        }
    }

    /// Operator-split chemistry over the study step. Returns `(changed_vols, changed_pipes)` so
    /// the caller only re-derives the elements whose composition actually changed.
    fn chemistry(&mut self, t0: f64, dt: f64) -> Result<(Vec<usize>, bool), String> {
        let ns = self.ns;
        let tmin = self.chem_tmin;
        let t1 = t0 + dt;
        let mut changed_vols: Vec<usize> = vec![];
        let mut changed_pipes = false;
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
            changed_vols.push(vi);
            let c = &mut self.cyls[ci];
            c.xb = xb1;
            c.q_rate = q / dt;
            c.cyc_fuel += q;
            if q > 0.0 {
                c.cyc_q_trace.push((phi1, c.cyc_fuel));
            }
            if c.cyc_ca10.is_none() && xb1 >= 0.1 {
                c.cyc_ca10 = Some(phi1);
            }
            if c.cyc_ca50.is_none() && xb1 >= 0.5 {
                c.cyc_ca50 = Some(phi1);
            }
            if c.cyc_ca90.is_none() && xb1 >= 0.9 {
                c.cyc_ca90 = Some(phi1);
            }
            if xb1 >= 0.999 {
                c.burning = false;
            }
        }
        // Dual-spark Wiebe burn rates of the rotary rotors
        for ri in 0..self.rotors.len() {
            for j in 0..3 {
                let (soc_l, soc_t, dur, a, m, eta, lead_frac, vi, alpha0, alpha1) = {
                    let r = &self.rotors[ri];
                    let ch = &r.ch[j];
                    let (soc_l, soc_t, dur, a, m, eta) = match (&r.comb, &r.spark) {
                        (Comb::Wiebe { soc, dur, a, m, eta }, _) => {
                            (*soc, *soc + r.spark_split_deg, *dur, *a, *m, *eta)
                        }
                        (Comb::Spark { a, m, eta, .. }, Some(_)) => match ch.soc_l {
                            Some(sl) => (sl, ch.soc_t.unwrap_or(sl), ch.dur_burn, *a, *m, *eta),
                            None => continue,
                        },
                        _ => continue,
                    };
                    let alpha1 = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                    (soc_l, soc_t, dur, a, m, eta, r.lead_frac, r.vols[j], ch.alpha_prev, alpha1)
                };
                let soc_start = soc_l.min(soc_t);
                if crossed(alpha0, alpha1, soc_start, 1080.0) {
                    let v = &self.vols[vi];
                    let fuels = self.chem.fuel_species();
                    let burn: Vec<(usize, f64)> =
                        fuels.iter().map(|k| (*k, v.y[*k] * v.m)).filter(|x| x.1 > 0.0).collect();
                    let supplied: f64 = burn.iter().map(|(k, m)| m * self.mech.lhv(*k)).sum();
                    let ch = &mut self.rotors[ri].ch[j];
                    ch.burn = burn;
                    ch.xb = 0.0;
                    ch.burning = true;
                    ch.comb_seen = true;
                    ch.cyc_supplied += supplied;
                }
                if !self.rotors[ri].ch[j].burning {
                    continue;
                }
                let xb1 = RotaryRotor::dual_wiebe(alpha1, soc_l, soc_t, dur, a, m, lead_frac);
                let dxb = (xb1 - self.rotors[ri].ch[j].xb).max(0.0);
                if dxb <= 0.0 {
                    continue;
                }
                let burn = self.rotors[ri].ch[j].burn.clone();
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
                changed_vols.push(vi);
                let ch = &mut self.rotors[ri].ch[j];
                ch.xb = xb1;
                ch.q_rate = q / dt;
                ch.cyc_fuel += q;
                if q > 0.0 {
                    ch.cyc_q_trace.push((alpha1, ch.cyc_fuel));
                }
                if ch.cyc_ca10.is_none() && xb1 >= 0.1 {
                    ch.cyc_ca10 = Some(alpha1);
                }
                if ch.cyc_ca50.is_none() && xb1 >= 0.5 {
                    ch.cyc_ca50 = Some(alpha1);
                }
                if ch.cyc_ca90.is_none() && xb1 >= 0.9 {
                    ch.cyc_ca90 = Some(alpha1);
                }
                if xb1 >= 0.999 {
                    ch.burning = false;
                }
            }
        }
        // volumes (and cylinders with kinetics)
        let mut active_vols: Vec<usize> = Vec::new();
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
            active_vols.push(vi);
        }

        let chem_budget = crate::run::thread_budget();
        let mut parallel_done = false;
        if active_vols.len() >= 2 && chem_budget >= 2 {
            let all_onestep = active_vols.iter().all(|&vi| {
                matches!(self.vols[vi].chem, ChemKind::OneStep { .. })
                    || (self.vols[vi].chem == ChemKind::Detailed && !self.chem.has_cantera())
            });
            let all_fast_eq =
                self.chem.has_fast_equil() && active_vols.iter().all(|&vi| self.vols[vi].chem == ChemKind::Equilibrium);
            let has_detailed_ct =
                self.chem.has_cantera() && active_vols.iter().any(|&vi| self.vols[vi].chem == ChemKind::Detailed);

            if all_onestep {
                let model = self.chem.one_step_model();
                let mech = &self.mech;
                let vols = &self.vols;
                let x = &self.x;
                let results: Vec<Result<(usize, Vec<f64>, f64, f64), String>> = active_vols
                    .par_iter()
                    .map(|&vi| {
                        let v = &vols[vi];
                        let (t, rho, m) = (v.t, v.rho, v.m);
                        let e = x[v.off] / m;
                        let mut y = v.y.clone();
                        let fe0 = mech.fuel_energy(&y);
                        let (scale, ea) = match v.chem {
                            ChemKind::OneStep { scale, ea } => (scale, ea),
                            _ => (1.0, None),
                        };
                        model.one_step_off(mech, t, 0.0, rho, e, &mut y, dt, scale, ea)?;
                        let fe1 = mech.fuel_energy(&y);
                        Ok((vi, y, fe0, fe1))
                    })
                    .collect();
                for r in results {
                    let (vi, y, fe0, fe1) = r?;
                    let m = self.vols[vi].m;
                    let o = self.vols[vi].off;
                    for k in 0..ns {
                        self.x[o + 1 + k] = y[k] * m;
                    }
                    changed_vols.push(vi);
                    let hrr = (fe0 - fe1) * m / dt;
                    self.vols[vi].hrr = hrr;
                    if let Some(ci) = self.vols[vi].cyl {
                        let c = &mut self.cyls[ci];
                        c.q_rate = hrr;
                        let dq = hrr.max(0.0) * dt;
                        c.cyc_fuel += dq;
                        c.cyc_q += dq;
                        if dq > 0.0 {
                            let phi = c.cycle_deg(c.theta);
                            c.cyc_q_trace.push((phi, c.cyc_q));
                        }
                        if c.cyc_q > 0.02 * c.cyc_supplied.max(1e-9) {
                            c.comb_seen = true;
                        }
                    }
                }
                parallel_done = true;
            } else if all_fast_eq {
                if self.vol_eq_warm.len() != self.vols.len() {
                    self.vol_eq_warm.resize_with(self.vols.len(), Warm::default);
                }
                let mech = &self.mech;
                let fast = self.chem.fast_equil().unwrap();
                let vols = &self.vols;
                let x = &self.x;
                let mut active_flag = vec![false; vols.len()];
                for &vi in &active_vols {
                    active_flag[vi] = true;
                }
                let outcomes: Vec<Option<(usize, Option<(Vec<f64>, f64, f64)>)>> = self
                    .vol_eq_warm
                    .par_iter_mut()
                    .enumerate()
                    .map(|(vi, w)| {
                        if !active_flag[vi] {
                            return None;
                        }
                        let v = &vols[vi];
                        let (t, rho, m) = (v.t, v.rho, v.m);
                        let e = x[v.off] / m;
                        let fe0 = mech.fuel_energy(&v.y);
                        let mut y_out = vec![0.0; ns];
                        if fast.uv_into(mech, rho, e, &v.y, t, w, &mut y_out).is_some() {
                            let fe1 = mech.fuel_energy(&y_out);
                            return Some((vi, Some((y_out, fe0, fe1))));
                        }
                        *w = Warm::default();
                        if let Ok(yc) = mech.complete_combustion(&v.y)
                            && fast.uv_into(mech, rho, e, &yc, t, w, &mut y_out).is_some()
                        {
                            let fe1 = mech.fuel_energy(&y_out);
                            return Some((vi, Some((y_out, fe0, fe1))));
                        }
                        Some((vi, None))
                    })
                    .collect();
                for item in outcomes.into_iter().flatten() {
                    let (vi, solved) = item;
                    let (y, fe0, fe1) = if let Some(s) = solved {
                        s
                    } else {
                        let v = &self.vols[vi];
                        let (t, rho, m) = (v.t, v.rho, v.m);
                        let e = self.x[v.off] / m;
                        let mut y = v.y.clone();
                        let fe0 = self.mech.fuel_energy(&y);
                        self.chem.react_at((0, vi, 0), v.chem, t, rho, e, &mut y, dt)?;
                        let fe1 = self.mech.fuel_energy(&y);
                        (y, fe0, fe1)
                    };
                    let m = self.vols[vi].m;
                    let o = self.vols[vi].off;
                    for k in 0..ns {
                        self.x[o + 1 + k] = y[k] * m;
                    }
                    changed_vols.push(vi);
                    let hrr = (fe0 - fe1) * m / dt;
                    self.vols[vi].hrr = hrr;
                    if let Some(ci) = self.vols[vi].cyl {
                        let c = &mut self.cyls[ci];
                        c.q_rate = hrr;
                        let dq = hrr.max(0.0) * dt;
                        c.cyc_fuel += dq;
                        c.cyc_q += dq;
                        if dq > 0.0 {
                            let phi = c.cycle_deg(c.theta);
                            c.cyc_q_trace.push((phi, c.cyc_q));
                        }
                        if c.cyc_q > 0.02 * c.cyc_supplied.max(1e-9) {
                            c.comb_seen = true;
                        }
                    }
                }
                parallel_done = true;
            } else if has_detailed_ct {
                let n_workers = active_vols.len().min(chem_budget).min(16);
                let mut workers_ok = true;
                while self.chem_workers.len() < n_workers {
                    match Chem::new(self.mech.clone(), true) {
                        Ok(mut w) => {
                            w.rtol = self.chem.rtol;
                            w.atol = self.chem.atol;
                            self.chem_workers.push(w);
                        }
                        Err(_) => {
                            workers_ok = false;
                            break;
                        }
                    }
                }
                if workers_ok && self.chem_workers.len() >= n_workers {
                    let rtol = self.chem.rtol;
                    let atol = self.chem.atol;
                    let mech = &self.mech;
                    let vols = &self.vols;
                    let x = &self.x;
                    let active_slice = &active_vols;
                    let worker_outs: Vec<Result<Vec<(usize, Vec<f64>, f64, f64)>, String>> = self.chem_workers
                        [..n_workers]
                        .par_iter_mut()
                        .enumerate()
                        .map(|(wi, chem_w)| {
                            chem_w.rtol = rtol;
                            chem_w.atol = atol;
                            let mut out = Vec::new();
                            for (idx, &vi) in active_slice.iter().enumerate() {
                                if idx % n_workers != wi {
                                    continue;
                                }
                                let v = &vols[vi];
                                let (t, rho, m) = (v.t, v.rho, v.m);
                                let e = x[v.off] / m;
                                let mut y = v.y.clone();
                                let fe0 = mech.fuel_energy(&y);
                                chem_w.react_at((0, vi, 0), v.chem, t, rho, e, &mut y, dt)?;
                                let fe1 = mech.fuel_energy(&y);
                                out.push((idx, y, fe0, fe1));
                            }
                            Ok(out)
                        })
                        .collect();
                    let mut ordered: Vec<Option<(Vec<f64>, f64, f64)>> = vec![None; active_vols.len()];
                    for res in worker_outs {
                        for (idx, y, fe0, fe1) in res? {
                            ordered[idx] = Some((y, fe0, fe1));
                        }
                    }
                    for (idx, item) in ordered.into_iter().enumerate() {
                        let Some((y, fe0, fe1)) = item else { continue };
                        let vi = active_vols[idx];
                        let m = self.vols[vi].m;
                        let o = self.vols[vi].off;
                        for k in 0..ns {
                            self.x[o + 1 + k] = y[k] * m;
                        }
                        changed_vols.push(vi);
                        let hrr = (fe0 - fe1) * m / dt;
                        self.vols[vi].hrr = hrr;
                        if let Some(ci) = self.vols[vi].cyl {
                            let c = &mut self.cyls[ci];
                            c.q_rate = hrr;
                            let dq = hrr.max(0.0) * dt;
                            c.cyc_fuel += dq;
                            c.cyc_q += dq;
                            if dq > 0.0 {
                                let phi = c.cycle_deg(c.theta);
                                c.cyc_q_trace.push((phi, c.cyc_q));
                            }
                            if c.cyc_q > 0.02 * c.cyc_supplied.max(1e-9) {
                                c.comb_seen = true;
                            }
                        }
                    }
                    parallel_done = true;
                }
            }
        }

        if !parallel_done {
            for vi in active_vols {
                let v = &self.vols[vi];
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
                changed_vols.push(vi);
                let hrr = (fe0 - fe1) * m / dt;
                self.vols[vi].hrr = hrr;
                if let Some(ci) = self.vols[vi].cyl {
                    let c = &mut self.cyls[ci];
                    c.q_rate = hrr;
                    let dq = hrr.max(0.0) * dt;
                    c.cyc_fuel += dq;
                    c.cyc_q += dq;
                    if dq > 0.0 {
                        let phi = c.cycle_deg(c.theta);
                        c.cyc_q_trace.push((phi, c.cyc_q));
                    }
                    // auto-ignition: combustion has started once 2 % of the charge's fuel energy is released
                    if c.cyc_q > 0.02 * c.cyc_supplied.max(1e-9) {
                        c.comb_seen = true;
                    }
                }
            }
        }
        // reactive pipe cells
        let mut y_scratch = vec![0.0; ns];
        for pi in 0..self.pipes.len() {
            let kind = self.pipes[pi].chem;
            if kind == ChemKind::None || self.pipes[pi].n == 0 {
                continue;
            }
            // fed ducts (RDE): the injected reactants form a stratified fresh layer that is not
            // ignited by mixing with the products left in the cell, only by a shock: a cell
            // compressed to more than 2.5× its refill pressure reacts at its own (shock-heated)
            // temperature, otherwise its fuel stays at the injector temperature
            let feed = self.pipes[pi].side.as_ref().and_then(|s| s.feed).map(|f| self.up(f));
            match kind {
                ChemKind::Equilibrium if self.chem.has_fast_equil() => {
                    // Build or refresh the shifting-equilibrium table from the hot chamber volume
                    // (or hottest reactive cell in the pipe) when its reactive element ratios change.
                    let mut ref_t = 800.0;
                    let mut ref_vol: Option<usize> = None;
                    for e in 0..2 {
                        if let End::Vol(vi) = self.pipes[pi].ends[e]
                            && self.vols[vi].t > ref_t
                        {
                            ref_t = self.vols[vi].t;
                            ref_vol = Some(vi);
                        }
                    }
                    let has_ref = if let Some(vi) = ref_vol {
                        y_scratch.copy_from_slice(&self.vols[vi].y);
                        true
                    } else {
                        let p = &self.pipes[pi];
                        let mut best_i = None;
                        for (i, q) in p.prim.iter().enumerate() {
                            if q.t > ref_t {
                                ref_t = q.t;
                                best_i = Some(i);
                            }
                        }
                        if let Some(i) = best_i {
                            y_scratch.copy_from_slice(&p.y[i * ns..(i + 1) * ns]);
                            true
                        } else {
                            false
                        }
                    };
                    if has_ref {
                        let p = &mut self.pipes[pi];
                        let need_build = match &p.eq_tab {
                            None => p.eq_tab_builds < 20,
                            Some(tab) => {
                                if tab.matches(&y_scratch) {
                                    false
                                } else if p.eq_tab_cooldown > 0 {
                                    p.eq_tab_cooldown -= 1;
                                    false
                                } else {
                                    p.eq_tab_builds < 20
                                }
                            }
                        };
                        if need_build && let Some(tab) = cached_eq_table(&self.mech, &y_scratch) {
                            p.eq_tab = Some(tab);
                            p.eq_tab_builds += 1;
                            p.eq_tab_cooldown = 10 * p.eq_tab_builds;
                        }
                    }

                    let mech = &self.mech;
                    let fast = self.chem.fast_equil().unwrap();
                    let tab_opt = self.pipes[pi].eq_tab.clone();
                    let n = self.pipes[pi].n;
                    let budget = crate::run::thread_budget();
                    let mut ct_fallback: Vec<usize> = Vec::new();

                    if let Some(tab) = tab_opt {
                        let missed: Vec<usize> = if n >= 512 && budget >= 2 {
                            let p = &mut self.pipes[pi];
                            let prim = &p.prim;
                            let y_all = &p.y;
                            let chunk = (n / budget).max(64);
                            p.u_ry
                                .par_chunks_mut(chunk * ns)
                                .enumerate()
                                .map(|(ci, ury_c)| {
                                    let i0 = ci * chunk;
                                    let len = ury_c.len() / ns;
                                    let mut y_loc = vec![0.0; ns];
                                    let mut local_miss = Vec::new();
                                    for j in 0..len {
                                        let i = i0 + j;
                                        let q = prim[i];
                                        let src = &y_all[i * ns..(i + 1) * ns];
                                        // Pure inert cells cannot react: exact no-op
                                        let yi: f64 = tab.inert.iter().map(|&k| src[k]).sum();
                                        if yi >= 1.0 - 1e-15 {
                                            continue;
                                        }
                                        y_loc.copy_from_slice(src);
                                        let e = q.h - q.p / q.rho;
                                        if tab.apply(mech, q.rho, e, &mut y_loc, q.t).is_some() {
                                            let dst = &mut ury_c[j * ns..(j + 1) * ns];
                                            for k in 0..ns {
                                                dst[k] = y_loc[k] * q.rho;
                                            }
                                        } else {
                                            local_miss.push(i);
                                        }
                                    }
                                    local_miss
                                })
                                .reduce(Vec::new, |mut a, b| {
                                    a.extend(b);
                                    a
                                })
                        } else {
                            let p = &mut self.pipes[pi];
                            let mut local_miss = Vec::new();
                            for i in 0..n {
                                let q = p.prim[i];
                                let base = i * ns;
                                let src = &p.y[base..base + ns];
                                let yi: f64 = tab.inert.iter().map(|&k| src[k]).sum();
                                if yi >= 1.0 - 1e-15 {
                                    continue;
                                }
                                y_scratch.copy_from_slice(src);
                                let e = q.h - q.p / q.rho;
                                if tab.apply(mech, q.rho, e, &mut y_scratch, q.t).is_some() {
                                    for k in 0..ns {
                                        p.u_ry[base + k] = y_scratch[k] * q.rho;
                                    }
                                } else {
                                    local_miss.push(i);
                                }
                            }
                            local_miss
                        };

                        if !missed.is_empty() {
                            let p = &mut self.pipes[pi];
                            if p.eq_warm.len() != n {
                                p.eq_warm.resize_with(n, Warm::default);
                            }
                            if missed.len() >= 16 && budget >= 2 {
                                let mut miss_mask = vec![false; n];
                                for &i in &missed {
                                    miss_mask[i] = true;
                                }
                                let prim = &p.prim;
                                let y_all = &p.y;
                                ct_fallback = p
                                    .u_ry
                                    .par_chunks_mut(ns)
                                    .zip(p.eq_warm.par_iter_mut())
                                    .enumerate()
                                    .filter_map(|(i, (ury_i, w))| {
                                        if !miss_mask[i] {
                                            return None;
                                        }
                                        let q = prim[i];
                                        let src = &y_all[i * ns..(i + 1) * ns];
                                        let e = q.h - q.p / q.rho;
                                        let mut y_out = vec![0.0; ns];
                                        if fast.uv_into(mech, q.rho, e, src, q.t, w, &mut y_out).is_some() {
                                            for k in 0..ns {
                                                ury_i[k] = y_out[k] * q.rho;
                                            }
                                            return None;
                                        }
                                        *w = Warm::default();
                                        if let Ok(yc) = mech.complete_combustion(src) {
                                            if fast.uv_into(mech, q.rho, e, &yc, q.t, w, &mut y_out).is_some() {
                                                for k in 0..ns {
                                                    ury_i[k] = y_out[k] * q.rho;
                                                }
                                                return None;
                                            }
                                            if mech.mix(&yc).t_from_e(e, q.t) < 500.0 {
                                                for k in 0..ns {
                                                    ury_i[k] = yc[k] * q.rho;
                                                }
                                                return None;
                                            }
                                        }
                                        Some(i)
                                    })
                                    .collect();
                            } else {
                                for &i in &missed {
                                    let q = p.prim[i];
                                    let base = i * ns;
                                    let src = &p.y[base..base + ns];
                                    let e = q.h - q.p / q.rho;
                                    let w = &mut p.eq_warm[i];
                                    if fast.uv_into(mech, q.rho, e, src, q.t, w, &mut y_scratch).is_some() {
                                        for k in 0..ns {
                                            p.u_ry[base + k] = y_scratch[k] * q.rho;
                                        }
                                        continue;
                                    }
                                    *w = Warm::default();
                                    if let Ok(yc) = mech.complete_combustion(src) {
                                        if fast.uv_into(mech, q.rho, e, &yc, q.t, w, &mut y_scratch).is_some() {
                                            for k in 0..ns {
                                                p.u_ry[base + k] = y_scratch[k] * q.rho;
                                            }
                                            continue;
                                        }
                                        if mech.mix(&yc).t_from_e(e, q.t) < 500.0 {
                                            for k in 0..ns {
                                                p.u_ry[base + k] = yc[k] * q.rho;
                                            }
                                            continue;
                                        }
                                    }
                                    ct_fallback.push(i);
                                }
                            }
                        }
                    } else {
                        let p = &mut self.pipes[pi];
                        if p.eq_warm.len() != n {
                            p.eq_warm.resize_with(n, Warm::default);
                        }
                        if n >= 32 && budget >= 2 {
                            let prim = &p.prim;
                            let y_all = &p.y;
                            ct_fallback = p
                                .u_ry
                                .par_chunks_mut(ns)
                                .zip(p.eq_warm.par_iter_mut())
                                .enumerate()
                                .filter_map(|(i, (ury_i, w))| {
                                    let q = prim[i];
                                    let src = &y_all[i * ns..(i + 1) * ns];
                                    let e = q.h - q.p / q.rho;
                                    let mut y_out = vec![0.0; ns];
                                    if fast.uv_into(mech, q.rho, e, src, q.t, w, &mut y_out).is_some() {
                                        for k in 0..ns {
                                            ury_i[k] = y_out[k] * q.rho;
                                        }
                                        return None;
                                    }
                                    *w = Warm::default();
                                    if let Ok(yc) = mech.complete_combustion(src)
                                        && fast.uv_into(mech, q.rho, e, &yc, q.t, w, &mut y_out).is_some()
                                    {
                                        for k in 0..ns {
                                            ury_i[k] = y_out[k] * q.rho;
                                        }
                                        return None;
                                    }
                                    Some(i)
                                })
                                .collect();
                        } else {
                            for i in 0..n {
                                let q = p.prim[i];
                                let base = i * ns;
                                let src = &p.y[base..base + ns];
                                let e = q.h - q.p / q.rho;
                                let w = &mut p.eq_warm[i];
                                if fast.uv_into(mech, q.rho, e, src, q.t, w, &mut y_scratch).is_some() {
                                    for k in 0..ns {
                                        p.u_ry[base + k] = y_scratch[k] * q.rho;
                                    }
                                    continue;
                                }
                                *w = Warm::default();
                                if let Ok(yc) = mech.complete_combustion(src)
                                    && fast.uv_into(mech, q.rho, e, &yc, q.t, w, &mut y_scratch).is_some()
                                {
                                    for k in 0..ns {
                                        p.u_ry[base + k] = y_scratch[k] * q.rho;
                                    }
                                    continue;
                                }
                                ct_fallback.push(i);
                            }
                        }
                    }

                    for i in ct_fallback {
                        let base = i * ns;
                        let q = self.pipes[pi].prim[i];
                        y_scratch.copy_from_slice(&self.pipes[pi].y[base..base + ns]);
                        let e = q.h - q.p / q.rho;
                        self.chem.react(kind, q.t, q.rho, e, &mut y_scratch, dt)?;
                        let pp = &mut self.pipes[pi];
                        for k in 0..ns {
                            pp.u_ry[base + k] = y_scratch[k] * q.rho;
                        }
                    }
                    changed_pipes = true;
                }
                ChemKind::OneStep { .. } | ChemKind::Detailed
                    if matches!(kind, ChemKind::OneStep { .. }) || !self.chem.has_cantera() =>
                {
                    let (scale, ea) = match kind {
                        ChemKind::OneStep { scale, ea } => (scale, ea),
                        _ => (1.0, None),
                    };
                    let mech = &self.mech;
                    let model = self.chem.one_step_model();
                    let p = &mut self.pipes[pi];
                    let n = p.n;
                    let t_rate_of = |q: Prim, fill_i: f64| -> f64 {
                        match (feed, kind) {
                            (Some(u), ChemKind::OneStep { .. }) => {
                                if q.p > 2.5 * fill_i {
                                    q.t
                                } else {
                                    q.t.min(u.t0)
                                }
                            }
                            _ => q.t,
                        }
                    };
                    let mut hot_count = 0usize;
                    for i in 0..n {
                        if t_rate_of(p.prim[i], p.fill[i]) >= tmin {
                            hot_count += 1;
                        }
                    }
                    if hot_count == 0 {
                        continue;
                    }
                    let budget = crate::run::thread_budget();
                    if hot_count >= 16 && budget >= 2 {
                        let prim = &p.prim;
                        let fill = &p.fill;
                        let y_all = &p.y;
                        let chunk = (n / budget).max(32);
                        p.u_ry.par_chunks_mut(chunk * ns).enumerate().try_for_each(
                            |(ci, ury_c)| -> Result<(), String> {
                                let i0 = ci * chunk;
                                let len = ury_c.len() / ns;
                                let mut y_loc = vec![0.0; ns];
                                for j in 0..len {
                                    let i = i0 + j;
                                    let q = prim[i];
                                    let t_rate = t_rate_of(q, fill[i]);
                                    if t_rate < tmin {
                                        continue;
                                    }
                                    y_loc.copy_from_slice(&y_all[i * ns..(i + 1) * ns]);
                                    let e = q.h - q.p / q.rho;
                                    let t_off = if feed.is_some() && matches!(kind, ChemKind::OneStep { .. }) {
                                        t_rate - q.t
                                    } else {
                                        0.0
                                    };
                                    model.one_step_off(mech, q.t, t_off, q.rho, e, &mut y_loc, dt, scale, ea)?;
                                    let dst = &mut ury_c[j * ns..(j + 1) * ns];
                                    for k in 0..ns {
                                        dst[k] = y_loc[k] * q.rho;
                                    }
                                }
                                Ok(())
                            },
                        )?;
                    } else {
                        for i in 0..n {
                            let q = p.prim[i];
                            let t_rate = t_rate_of(q, p.fill[i]);
                            if t_rate < tmin {
                                continue;
                            }
                            let base = i * ns;
                            y_scratch.copy_from_slice(&p.y[base..base + ns]);
                            let e = q.h - q.p / q.rho;
                            let t_off = if feed.is_some() && matches!(kind, ChemKind::OneStep { .. }) {
                                t_rate - q.t
                            } else {
                                0.0
                            };
                            model.one_step_off(mech, q.t, t_off, q.rho, e, &mut y_scratch, dt, scale, ea)?;
                            for k in 0..ns {
                                p.u_ry[base + k] = y_scratch[k] * q.rho;
                            }
                        }
                    }
                    changed_pipes = true;
                }
                _ => {
                    for i in 0..self.pipes[pi].n {
                        let q = self.pipes[pi].prim[i];
                        if q.t < tmin && kind != ChemKind::Equilibrium {
                            continue;
                        }
                        let base = i * ns;
                        y_scratch.copy_from_slice(&self.pipes[pi].y[base..base + ns]);
                        let e = q.h - q.p / q.rho;
                        self.chem.react_at((1, pi, i), kind, q.t, q.rho, e, &mut y_scratch, dt)?;
                        let pp = &mut self.pipes[pi];
                        for k in 0..ns {
                            pp.u_ry[base + k] = y_scratch[k] * q.rho;
                        }
                        changed_pipes = true;
                    }
                }
            }
        }
        Ok((changed_vols, changed_pipes))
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
        let lab = |v: &mut Vec<(String, String, String)>, c: &str, tag: &str, n: &str, u: &str| {
            v.push((c.to_string(), if tag.is_empty() { n.to_string() } else { format!("{tag} {n}") }, u.to_string()))
        };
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
                lab(&mut v, c, "", &format!("density {n}"), "kg/m³");
                lab(&mut v, c, "", &format!("velocity {n}"), "m/s");
                lab(&mut v, c, "", &format!("mass flow {e}"), "kg/s");
            }
            lab(&mut v, c, "", "pressure mid", "Pa");
            lab(&mut v, c, "", "density mid", "kg/m³");
            lab(&mut v, c, "", "inlet Mach", "-");
            lab(&mut v, c, "", "outlet Mach", "-");
            for (x, _) in &p.probes {
                let pos = crate::model::fmt_num(*x);
                lab(&mut v, c, "", &format!("pressure @ {pos} m"), "Pa");
                lab(&mut v, c, "", &format!("density @ {pos} m"), "kg/m³");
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
                FlowKind::RotaryPort { which, .. } => {
                    let n =
                        if *which == 0 { "intake mass flow (into rotor)" } else { "exhaust mass flow (out of rotor)" };
                    lab(&mut v, c, "", n, "kg/s");
                }
                FlowKind::Nozzle { .. } => {
                    lab(&mut v, c, "", "mass flow", "kg/s");
                    lab(&mut v, c, "", "thrust", "N");
                    lab(&mut v, c, "", "exit velocity", "m/s");
                    lab(&mut v, c, "", "exit Mach number", "-");
                }
                FlowKind::Compressor { .. } => {
                    for (n, u) in [
                        ("mass flow", "kg/s"),
                        ("pressure ratio", "-"),
                        ("efficiency", "-"),
                        ("power", "W"),
                        ("flow coefficient", "-"),
                        ("corrected mass flow", "kg/s"),
                        ("corrected speed", "rpm"),
                        ("tip speed", "m/s"),
                        ("surge margin", "-"),
                    ] {
                        lab(&mut v, c, "", n, u);
                    }
                }
                FlowKind::Turbine { .. } => {
                    for (n, u) in [
                        ("mass flow", "kg/s"),
                        ("pressure ratio", "-"),
                        ("efficiency", "-"),
                        ("power", "W"),
                        ("corrected mass flow", "kg/s"),
                        ("corrected speed", "rpm"),
                        ("blade-speed ratio", "-"),
                        ("mechanical loss", "W"),
                    ] {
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
                FlowKind::Catalyst(_) => {
                    for (n, u) in [
                        ("mass flow", "kg/s"),
                        ("pressure drop", "Pa"),
                        ("monolith temperature", "K"),
                        ("outlet temperature", "K"),
                        ("CO conversion", "-"),
                        ("NOx conversion", "-"),
                        ("outlet CO", "ppm"),
                        ("exotherm power", "W"),
                        ("wall heat loss", "W"),
                        ("cumulative exotherm", "J"),
                        ("cumulative mass", "kg"),
                    ] {
                        lab(&mut v, c, "", n, u);
                    }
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
                ("IMEP", "Pa"),
                ("gross IMEP", "Pa"),
                ("pumping IMEP", "Pa"),
                ("peak pressure rise rate", "bar/deg"),
            ] {
                lab(&mut v, c, "", n, u);
            }
            if cy.spark.is_some() {
                for (n, u) in
                    [("spark advance", "deg BTDC"), ("charge equivalence ratio", "-"), ("knock integral", "-")]
                {
                    lab(&mut v, c, "", n, u);
                }
            }
            if cy.friction.is_some() {
                lab(&mut v, c, "", "friction torque", "N·m");
            }
        }
        for r in &self.rotors {
            let c = r.comp.as_str();
            for (n, u) in [
                ("chamber 1 pressure", "Pa"),
                ("chamber 2 pressure", "Pa"),
                ("chamber 3 pressure", "Pa"),
                ("chamber 1 temperature", "K"),
                ("indicated torque", "N·m"),
                ("friction torque", "N·m"),
                ("net torque", "N·m"),
                ("heat loss", "W"),
                ("blowby mass flow", "kg/s"),
                ("IMEP", "Pa"),
                ("BMEP", "Pa"),
                ("indicated power", "W"),
                ("eccentric angle", "deg"),
                ("rpm", "rpm"),
                ("gross IMEP", "Pa"),
                ("pumping IMEP", "Pa"),
                ("peak pressure rise rate", "bar/deg"),
            ] {
                lab(&mut v, c, "", n, u);
            }
            if r.spark.is_some() {
                for (n, u) in
                    [("spark advance", "deg BTDC"), ("charge equivalence ratio", "-"), ("knock integral", "-")]
                {
                    lab(&mut v, c, "", n, u);
                }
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
            if let FlowKind::Compressor { power, power_mean, .. } | FlowKind::Turbine { power, power_mean, .. } =
                &mut f.kind
            {
                *power_mean = *power;
            }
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
                o.push(q.rho);
                o.push(q.u);
                o.push(p.mdot_mean[e]);
            }
            let mid = p.n / 2;
            o.push(if p.n % 2 == 0 && mid > 0 { 0.5 * (p.prim[mid - 1].p + p.prim[mid].p) } else { p.prim[mid].p });
            o.push(if p.n % 2 == 0 && mid > 0 {
                0.5 * (p.prim[mid - 1].rho + p.prim[mid].rho)
            } else {
                p.prim[mid].rho
            });
            let (m_in, m_out) = if p.n > 0 {
                let q0 = &p.prim[0];
                let q1 = &p.prim[p.n - 1];
                (q0.u.abs() / q0.c.max(1e-9), q1.u.abs() / q1.c.max(1e-9))
            } else {
                (0.0, 0.0)
            };
            o.push(m_in);
            o.push(m_out);
            for (_, c) in &p.probes {
                o.push(p.prim[*c].p);
                o.push(p.prim[*c].rho);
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
        for f in self.flows.iter_mut() {
            if let FlowKind::Compressor { pr, diag, .. } = &mut f.kind {
                diag.sample(f.mdot_mean, *pr);
            }
        }
        for f in &self.flows {
            if !f.report {
                continue;
            }
            match &f.kind {
                FlowKind::CylValve { cyl, which } => {
                    o.push(-f.mdot_mean);
                    o.push(self.cyls[*cyl].lift[*which]);
                }
                FlowKind::RotaryPort { which, .. } => {
                    o.push(if *which == 0 { -f.mdot_mean } else { f.mdot_mean });
                }
                FlowKind::Nozzle { t_int, ue, me, .. } => {
                    o.push(f.mdot_mean);
                    o.push(*t_int / (self.last_dt.max(1e-300)));
                    o.push(*ue);
                    o.push(*me);
                }
                FlowKind::Compressor { pr, eta, power_mean, phi, w: ww, r_tip, diag, .. } => {
                    let phi_surge = 2.0 * *ww;
                    o.extend([
                        f.mdot_mean,
                        *pr,
                        *eta,
                        *power_mean,
                        *phi,
                        diag.corr_flow(f.mdot_mean),
                        diag.corr_rpm(),
                        diag.w * *r_tip,
                        (*phi - phi_surge) / phi_surge,
                    ]);
                }
                FlowKind::Turbine { pr, eta, power_mean, diag, .. } => {
                    o.extend([
                        f.mdot_mean,
                        *pr,
                        *eta,
                        *power_mean,
                        diag.corr_flow(f.mdot_mean),
                        diag.corr_rpm(),
                        diag.bsr,
                        diag.loss,
                    ]);
                }
                FlowKind::Injector { total, .. } => {
                    o.push(f.mdot_mean);
                    o.push(*total);
                }
                FlowKind::Throttle(th) => o.extend([f.mdot_mean, th.frac * 100.0, th.angle(), th.area()]),
                FlowKind::FuelInj(inj) => {
                    o.extend([f.mdot_mean, inj.inj_rate, inj.film * 1e6, if inj.cut { 0.0 } else { inj.mass * 1e6 }])
                }
                FlowKind::Catalyst(cat) => {
                    o.extend([
                        f.mdot_mean,
                        cat.dp_pa,
                        cat.t_solid,
                        cat.t_out,
                        cat.conv_co,
                        cat.conv_nox,
                        cat.y_co_out_ppm,
                        cat.exotherm_w,
                        -cat.q_mean,
                        cat.exotherm_j,
                        cat.m_tot_kg,
                    ]);
                }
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
            let vd = c.vd().max(1e-18);
            let (imep_pa, imep_gross_pa, imep_pump_pa, dp_max) = match &c.last {
                Some(s) => (s.imep, s.imep_gross, s.imep_pump, s.dp_dtheta_max),
                None => (c.cyc_work / vd, c.cyc_work_gross / vd, c.cyc_work_pump / vd, c.cyc_dp_dtheta_max),
            };
            o.push(imep_pa * 1e-5);
            // heat from the gas to the walls, mean over the study step
            o.push(-v.q_mean);
            o.push(imep_pa);
            o.push(imep_gross_pa);
            o.push(imep_pump_pa);
            o.push(dp_max);
            if let Some(sp) = &c.spark {
                o.extend([sp.advance, sp.phi_charge, sp.knock]);
            }
            if c.friction.is_some() {
                o.push(c.t_fric);
            }
        }
        for r in &self.rotors {
            let v0 = &self.vols[r.vols[0]];
            let v1 = &self.vols[r.vols[1]];
            let v2 = &self.vols[r.vols[2]];
            let q_loss: f64 = r.vols.iter().map(|&vi| -self.vols[vi].q_mean).sum();
            let vd = r.geom.vd.max(1e-18);
            let (imep, imep_gross, imep_pump, bmep, ind_power, dp_max) = match &r.last {
                Some(s) => (s.imep, s.imep_gross, s.imep_pump, s.bmep, s.ind_power, s.dp_dtheta_max),
                None => {
                    let w_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work).sum();
                    let wg_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work_gross).sum();
                    let wp_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work_pump).sum();
                    let wf_sum: f64 = r.ch.iter().map(|ch| ch.cyc_fric).sum();
                    let im = w_sum / (3.0 * vd);
                    let fm = wf_sum / (3.0 * vd);
                    let period_rev_s = (2.0 * PI) / r.omega.abs().max(1e-9);
                    let dp = r.ch.iter().map(|ch| ch.cyc_dp_dtheta_max).fold(0.0_f64, f64::max);
                    (im, wg_sum / (3.0 * vd), wp_sum / (3.0 * vd), im - fm, (im * vd) / period_rev_s, dp)
                }
            };
            o.extend([
                v0.p,
                v1.p,
                v2.p,
                v0.t,
                r.t_ind,
                r.t_fric,
                r.t_net,
                q_loss,
                r.blowby_flow,
                imep,
                bmep,
                ind_power,
                RotaryRotor::cycle_deg_360(r.theta + r.phase),
                r.omega * 30.0 / PI,
                imep_gross,
                imep_pump,
                dp_max,
            ]);
            if let Some(sp) = &r.spark {
                o.extend([sp.advance, sp.phi_charge, sp.knock]);
            }
        }
        for e in &self.ecus {
            o.extend([
                e.rpm,
                e.pedal_now,
                e.throttle_cmd,
                e.map_p * 1e-5,
                e.map_t,
                e.advance,
                e.fuel_mass * 1e6,
                e.pulse_ms,
                if e.lambda_meas.is_finite() { e.lambda_meas } else { 0.0 },
                e.trim * 100.0,
                if e.rev_cut || e.decel_cut { 1.0 } else { 0.0 },
            ]);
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
                out.push((
                    c.comp.clone(),
                    "knock integral (last combustion)".into(),
                    sp.knock_last.max(sp.knock),
                    "-".into(),
                ));
                if let Some(a) = sp.knock_onset_last.or(sp.knock_onset) {
                    out.push((c.comp.clone(), "knock onset (integral = 1)".into(), a, "deg".into()));
                }
                out.push((c.comp.clone(), "misfires".into(), sp.misfires as f64, "-".into()));
            }
        }
        for r in &self.rotors {
            if let Some(sp) = &r.spark {
                out.push((r.comp.clone(), "spark advance (final)".into(), sp.advance, "deg BTDC".into()));
                out.push((
                    r.comp.clone(),
                    "knock integral (last combustion)".into(),
                    sp.knock_last.max(sp.knock),
                    "-".into(),
                ));
                if let Some(a) = sp.knock_onset_last.or(sp.knock_onset) {
                    out.push((r.comp.clone(), "knock onset (integral = 1)".into(), a, "deg".into()));
                }
                out.push((r.comp.clone(), "misfires".into(), sp.misfires as f64, "-".into()));
            }
            if let Some(s) = r.last.clone().or_else(|| rotary_running_stats(r)) {
                let n = r.comp.clone();
                out.push((n.clone(), "IMEP".into(), s.imep, "Pa".into()));
                out.push((n.clone(), "gross IMEP".into(), s.imep_gross, "Pa".into()));
                out.push((n.clone(), "pumping IMEP".into(), s.imep_pump, "Pa".into()));
                out.push((n.clone(), "IMEP (last cycle)".into(), s.imep, "Pa".into()));
                out.push((n.clone(), "BMEP (last cycle)".into(), s.bmep, "Pa".into()));
                out.push((n.clone(), "indicated work per cycle".into(), s.work, "J".into()));
                out.push((n.clone(), "indicated power".into(), s.ind_power, "W".into()));
                out.push((n.clone(), "peak pressure".into(), s.pmax, "Pa".into()));
                out.push((n.clone(), "angle of peak pressure".into(), s.pmax_deg, "deg".into()));
                out.push((n.clone(), "peak pressure rise rate".into(), s.dp_dtheta_max, "bar/deg".into()));
                if s.ca10.is_finite() {
                    out.push((n.clone(), "CA10".into(), s.ca10, "deg".into()));
                }
                if s.ca50.is_finite() {
                    out.push((n.clone(), "CA50".into(), s.ca50, "deg".into()));
                }
                if s.ca90.is_finite() {
                    out.push((n.clone(), "CA90".into(), s.ca90, "deg".into()));
                }
                if s.burn_dur.is_finite() {
                    out.push((n.clone(), "burn duration (CA10-90)".into(), s.burn_dur, "deg".into()));
                }
                let fired = s.work > 0.0 && s.fuel_energy > 1e-3 && s.fuel_energy >= 0.02 * s.fuel_supplied;
                if s.fuel_energy > 0.0 {
                    out.push((n.clone(), "fuel energy released per cycle".into(), s.fuel_energy, "J".into()));
                }
                if s.fuel_supplied > 0.0 {
                    out.push((n.clone(), "fuel energy supplied per cycle".into(), s.fuel_supplied, "J".into()));
                    if fired && s.work <= s.fuel_supplied {
                        out.push((n, "indicated efficiency".into(), s.work / s.fuel_supplied, "-".into()));
                    }
                }
            }
        }
        for c in &self.cyls {
            if let Some(s) = c.last.clone().or_else(|| cyl_running_stats(c)) {
                let n = c.comp.clone();
                out.push((n.clone(), "IMEP".into(), s.imep, "Pa".into()));
                out.push((n.clone(), "gross IMEP".into(), s.imep_gross, "Pa".into()));
                out.push((n.clone(), "pumping IMEP".into(), s.imep_pump, "Pa".into()));
                out.push((n.clone(), "IMEP (net, last cycle)".into(), s.imep * 1e-5, "bar".into()));
                out.push((n.clone(), "indicated work per cycle".into(), s.work, "J".into()));
                out.push((n.clone(), "indicated power".into(), s.work / s.period_s, "W".into()));
                out.push((n.clone(), "peak pressure".into(), s.pmax * 1e-5, "bar".into()));
                out.push((n.clone(), "angle of peak pressure".into(), s.pmax_deg, "deg".into()));
                out.push((n.clone(), "peak pressure rise rate".into(), s.dp_dtheta_max, "bar/deg".into()));
                if s.ca10.is_finite() {
                    out.push((n.clone(), "CA10".into(), s.ca10, "deg".into()));
                }
                if s.ca50.is_finite() {
                    out.push((n.clone(), "CA50".into(), s.ca50, "deg".into()));
                }
                if s.ca90.is_finite() {
                    out.push((n.clone(), "CA90".into(), s.ca90, "deg".into()));
                }
                if s.burn_dur.is_finite() {
                    out.push((n.clone(), "burn duration (CA10-90)".into(), s.burn_dur, "deg".into()));
                }
                // Indicated thermal efficiency is only defined for a firing cycle that produces
                // net positive work from non-negligible combustion heat release. On motored or
                // misfired cycles (s.work <= 0, or trace pre-ignition heat << supplied fuel / work),
                // omit efficiency metrics rather than emitting unphysical ratios.
                let fired = s.work > 0.0 && s.fuel_energy > 1e-3 && s.fuel_energy >= 0.02 * s.fuel_supplied;
                if s.fuel_energy > 0.0 {
                    out.push((n.clone(), "fuel energy released per cycle".into(), s.fuel_energy, "J".into()));
                    if fired && s.work <= s.fuel_energy {
                        out.push((
                            n.clone(),
                            "indicated efficiency (per energy released)".into(),
                            s.work / s.fuel_energy,
                            "-".into(),
                        ));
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
                out.push((
                    f.comp.clone(),
                    "final thrust".into(),
                    self.out_of(&f.comp, "thrust").unwrap_or(0.0),
                    "N".into(),
                ));
            }
        }
        for p in &self.pipes {
            if let Some(tr) = &p.track
                && tr.hist.len() > 4
            {
                // mean speed over the second half of the run
                let (a, b) = (tr.hist[tr.hist.len() / 2], tr.hist[tr.hist.len() - 1]);
                if b.0 > a.0 {
                    out.push((
                        p.comp.clone(),
                        "rotating wave speed".into(),
                        ((b.1 - a.1) / (b.0 - a.0)).abs(),
                        "m/s".into(),
                    ));
                }
            }
        }
        for m in &self.mics {
            let v: Vec<f64> = m.p_hist.iter().filter(|x| x.0 >= m.t_start).map(|x| x.1).collect();
            if v.len() > 4 {
                let rms = (v.iter().map(|p| p * p).sum::<f64>() / v.len() as f64).sqrt();
                out.push((
                    m.comp.clone(),
                    "overall sound pressure level".into(),
                    20.0 * (rms.max(1e-12) / 2e-5).log10(),
                    "dB".into(),
                ));
            }
        }
    }

    /// Emits spatial pressure-over-length [`crate::result::Curve`] profiles for each reported gas pipe
    /// at both the final instant and the instant of peak pressure.
    pub fn curves(&self, out: &mut Vec<crate::result::Curve>) {
        use crate::result::{Curve, CurveDomain};
        self.compressor_map_curves(out);
        for p in &self.pipes {
            if !p.report || p.n == 0 || p.prim.len() != p.n {
                continue;
            }
            let x: Vec<f64> = (0..p.n).map(|i| (i as f64 + 0.5) * p.dx).collect();
            let y_final: Vec<f64> = p.prim.iter().map(|q| q.p).collect();
            out.push(Curve {
                comp: p.comp.clone(),
                name: "pressure profile (final)".into(),
                x_name: "axial position".into(),
                x_unit: "m".into(),
                unit: "Pa".into(),
                x: x.clone(),
                y: y_final,
                log_x: false,
                log_y: false,
                domain: CurveDomain::Other,
            });
            if p.peak_p_profile.len() == p.n {
                out.push(Curve {
                    comp: p.comp.clone(),
                    name: "pressure profile (peak)".into(),
                    x_name: "axial position".into(),
                    x_unit: "m".into(),
                    unit: "Pa".into(),
                    x,
                    y: p.peak_p_profile.clone(),
                    log_x: false,
                    log_y: false,
                    domain: CurveDomain::Other,
                });
            }
        }
    }

    /// Compressor map of every reported `gas_compressor` that turned during the run: pressure ratio against corrected
    /// mass flow along the speed lines of its own Moore–Greitzer characteristic (50, 70, 85, 100 and 110 % of the largest
    /// corrected speed reached), the surge line (locus of Φ = 2W, the peak of the cubic) and the operating trajectory
    /// sampled at the result frames. The speed lines use the inlet reference state (288.15 K, 101325 Pa) of the
    /// corrected parameters: ṁ_c = ρ_ref·A·U·Φ and PR = 1 + (ρ_ref·U²·Ψ(Φ) − ρ_ref·v²/4)/p_ref with U = N_c·R_tip.
    fn compressor_map_curves(&self, out: &mut Vec<crate::result::Curve>) {
        use crate::result::{Curve, CurveDomain};
        for f in &self.flows {
            let FlowKind::Compressor { r_tip, area, psi0, hh, w: ww, diag, .. } = &f.kind else { continue };
            if !f.report || diag.n_corr_max <= 1.0 {
                continue;
            }
            let r_gas = if diag.r_gas > 1.0 { diag.r_gas } else { 287.05 };
            let rho_ref = TURBO_P_REF / (r_gas * TURBO_T_REF);
            let (r_tip, area, psi0, hh, ww) = (*r_tip, *area, *psi0, *hh, ww.max(1e-3));
            // total-pressure rise ratio at flow coefficient `phi` and corrected speed `n` [rpm]
            let pr_at = |phi: f64, n: f64| {
                let u = n * std::f64::consts::PI / 30.0 * r_tip;
                let s = phi / ww - 1.0;
                let psi = psi0 + hh * (1.0 + 1.5 * s - 0.5 * s * s * s);
                1.0 + (rho_ref * u * u * psi - 0.25 * rho_ref * (phi * u) * (phi * u)) / TURBO_P_REF
            };
            let flow_at = |phi: f64, n: f64| rho_ref * area * n * std::f64::consts::PI / 30.0 * r_tip * phi;
            let mk = |name: String, x_name: &str, x: Vec<f64>, y: Vec<f64>| Curve {
                comp: f.comp.clone(),
                name,
                x_name: x_name.into(),
                x_unit: "kg/s".into(),
                unit: "-".into(),
                x,
                y,
                log_x: false,
                log_y: false,
                domain: CurveDomain::Other,
            };
            for pct in [50.0, 70.0, 85.0, 100.0, 110.0] {
                let n = diag.n_corr_max * pct / 100.0;
                let (mut x, mut y) = (Vec::new(), Vec::new());
                for k in 0..=80 {
                    let phi = 4.0 * ww * k as f64 / 80.0;
                    let pr = pr_at(phi, n);
                    if k > 0 && pr < 1.0 {
                        break;
                    }
                    x.push(flow_at(phi, n));
                    y.push(pr);
                }
                out.push(mk(format!("map {pct:.0} % speed"), "corrected mass flow", x, y));
            }
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for k in 0..=24 {
                let n = diag.n_corr_max * (0.3 + 0.8 * k as f64 / 24.0);
                x.push(flow_at(2.0 * ww, n));
                y.push(pr_at(2.0 * ww, n));
            }
            out.push(mk("surge line".into(), "corrected mass flow", x, y));
            if !diag.hist.is_empty() {
                let x: Vec<f64> = diag.hist.iter().map(|h| h[0]).collect();
                let y: Vec<f64> = diag.hist.iter().map(|h| h[1]).collect();
                out.push(mk("operating trajectory".into(), "corrected mass flow", x, y));
            }
        }
    }

    fn out_of(&self, comp: &str, name: &str) -> Option<f64> {
        self.labels.iter().position(|l| l.0 == comp && l.1 == name).and_then(|i| self.out.get(i).copied())
    }

    pub fn summary(&self) -> String {
        let cells: usize = self.pipes.iter().map(|p| p.n).sum();
        let sp_desc = if self.ns < self.mech.full_n {
            format!("{} active / {} species", self.ns, self.mech.full_n)
        } else {
            format!("{} species", self.ns)
        };
        format!(
            "gas dynamics: {sp_desc} ({}), {} volume(s), {} pipe(s) with {cells} cells, {} flow element(s), {} cylinder(s), {} rotary rotor(s), {} sub-steps{}",
            self.mech.file,
            self.vols.iter().filter(|v| v.fixed.is_none()).count(),
            self.pipes.len(),
            self.flows.len(),
            self.cyls.len(),
            self.rotors.len(),
            self.substeps,
            if self.chem.has_cantera() { ", Cantera kinetics / equilibrium" } else { "" }
        )
    }
}

/// Computes combustion phasing angles `(CA10, CA50, CA90)` [deg] by linear interpolation on a
/// cumulative heat-release trace `(angle_deg, Q_cum [J])` over one cycle of length `period` [deg].
///
/// Returns `(NaN, NaN, NaN)` when total heat release is negligible (`<= 1e-6 J`) or fewer than two
/// samples are available. Handles wrap-around smoothly within `[-period/2, period/2)`.
pub fn phasing_from_q_trace(trace: &[(f64, f64)], period: f64) -> (f64, f64, f64) {
    if trace.len() < 2 || period <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let q_tot = trace.last().map(|&(_, q)| q).unwrap_or(0.0);
    if !q_tot.is_finite() || q_tot <= 1e-6 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let wrap = |a: f64| (a + 0.5 * period).rem_euclid(period) - 0.5 * period;
    let interp = |frac: f64| -> f64 {
        let target = frac * q_tot;
        if trace[0].1 >= target {
            return wrap(trace[0].0);
        }
        for w in trace.windows(2) {
            let (a0, q0) = w[0];
            let (a1, q1) = w[1];
            if q1 >= target {
                let dq = q1 - q0;
                let s = if dq > 1e-18 { ((target - q0) / dq).clamp(0.0, 1.0) } else { 0.0 };
                let mut da = (a1 - a0).rem_euclid(period);
                if da > 0.5 * period {
                    da -= period;
                }
                return wrap(a0 + s * da);
            }
        }
        f64::NAN
    };
    (interp(0.1), interp(0.5), interp(0.9))
}

/// Running partial-cycle statistics estimate for a piston cylinder before its first full cycle completes.
fn cyl_running_stats(c: &Cyl) -> Option<CycleStats> {
    if c.cyc_pmax.0 <= 0.0 && c.cyc_work.abs() <= 0.0 {
        return None;
    }
    let vd = c.vd().max(1e-18);
    let period_s = c.period.to_radians() / c.omega.abs().max(1e-9);
    let (q_ca10, q_ca50, q_ca90) = phasing_from_q_trace(&c.cyc_q_trace, c.period);
    let ca10 = c.cyc_ca10.unwrap_or(q_ca10);
    let ca50 = c.cyc_ca50.unwrap_or(q_ca50);
    let ca90 = c.cyc_ca90.unwrap_or(q_ca90);
    let burn_dur = if ca10.is_finite() && ca90.is_finite() { (ca90 - ca10).rem_euclid(c.period) } else { f64::NAN };
    Some(CycleStats {
        imep: c.cyc_work / vd,
        imep_gross: c.cyc_work_gross / vd,
        imep_pump: c.cyc_work_pump / vd,
        work: c.cyc_work,
        fuel_energy: c.cyc_fuel,
        fuel_supplied: c.cyc_supplied,
        pmax: c.cyc_pmax.0,
        pmax_deg: c.cyc_pmax.1,
        ca10,
        ca50,
        ca90,
        burn_dur,
        dp_dtheta_max: c.cyc_dp_dtheta_max,
        period_s,
    })
}

/// Running partial-cycle statistics estimate for a rotary rotor before its first full 1080° cycle completes.
fn rotary_running_stats(r: &RotaryRotor) -> Option<RotaryStats> {
    let any_active = r.ch.iter().any(|ch| ch.cyc_pmax.0 > 0.0 || ch.cyc_work.abs() > 0.0);
    if !any_active {
        return None;
    }
    let vd = r.geom.vd.max(1e-18);
    let period_rev_s = (2.0 * PI) / r.omega.abs().max(1e-9);
    let w_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work).sum();
    let wg_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work_gross).sum();
    let wp_sum: f64 = r.ch.iter().map(|ch| ch.cyc_work_pump).sum();
    let wf_sum: f64 = r.ch.iter().map(|ch| ch.cyc_fric).sum();
    let imep = w_sum / (3.0 * vd);
    let fmep = wf_sum / (3.0 * vd);
    let pmax_pair = r.ch.iter().map(|ch| ch.cyc_pmax).fold((0.0_f64, 0.0_f64), |a, b| if b.0 > a.0 { b } else { a });
    let dp_max = r.ch.iter().map(|ch| ch.cyc_dp_dtheta_max).fold(0.0_f64, f64::max);
    // Pick combustion phasing from the chamber with the largest cumulative heat release so far
    let best_ch = r.ch.iter().max_by(|a, b| a.cyc_fuel.total_cmp(&b.cyc_fuel)).unwrap();
    let (q_ca10, q_ca50, q_ca90) = phasing_from_q_trace(&best_ch.cyc_q_trace, 1080.0);
    let ca10 = best_ch.cyc_ca10.unwrap_or(q_ca10);
    let ca50 = best_ch.cyc_ca50.unwrap_or(q_ca50);
    let ca90 = best_ch.cyc_ca90.unwrap_or(q_ca90);
    let burn_dur = if ca10.is_finite() && ca90.is_finite() { (ca90 - ca10).rem_euclid(1080.0) } else { f64::NAN };
    Some(RotaryStats {
        imep,
        imep_gross: wg_sum / (3.0 * vd),
        imep_pump: wp_sum / (3.0 * vd),
        fmep,
        bmep: imep - fmep,
        work: w_sum / 3.0,
        ind_power: (imep * vd) / period_rev_s,
        fuel_energy: best_ch.cyc_fuel,
        fuel_supplied: best_ch.cyc_supplied,
        pmax: pmax_pair.0,
        pmax_deg: pmax_pair.1,
        ca10,
        ca50,
        ca90,
        burn_dur,
        dp_dtheta_max: dp_max,
        period_s: period_rev_s,
    })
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
            let mut m = rt.vols[v_hi].m + rt.vols[v_lo].m;
            let mut e = rt.x[rt.vols[v_hi].off] + rt.x[rt.vols[v_lo].off];
            for i in 0..p.n {
                let vol = p.ac[i] * p.dx;
                m += p.prim[i].rho * vol;
                e += p.u_re[i] * vol;
            }
            (m, e)
        };

        let (m0, e0) = totals(&rt);
        let dt = 2.0e-4;
        rt.advance(dt).expect("first advance");
        let x0_ptr = rt.x0.as_ptr();
        let u0_ptr = rt.pipes[pi].u0_ru.as_ptr();
        let sl_ptr = rt.pipes[pi].sl_rho.as_ptr();

        for _ in 0..9 {
            rt.advance(dt).expect("subsequent advance");
        }

        // Scratch buffers remain stably allocated across repeated CFL substeps.
        assert_eq!(rt.x0.as_ptr(), x0_ptr);
        assert_eq!(rt.pipes[pi].u0_ru.as_ptr(), u0_ptr);
        assert_eq!(rt.pipes[pi].sl_rho.as_ptr(), sl_ptr);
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

    #[test]
    fn macro_substeps_accumulate_shaft_torque_and_wall_heat() {
        use super::super::rotary::{PortDef, RotaryChamber, RotaryGeom};

        let mech = super::super::thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
        let y_o2 = mech.y_of_x("O2:1").expect("O2 mass fraction");

        let make_cyl_rt = |mech: Arc<Mech>| -> Runtime {
            let chem = Chem::new(mech.clone(), false).expect("chem init");
            let mut rt = Runtime::new(mech, chem);
            // Constant-speed shaft spinning at 3000 rpm starting at -75 deg BTDC (monotonic compression torque ramp)
            let w0 = 3000.0 * PI / 30.0;
            let th0 = (-75.0_f64).to_radians();
            rt.shafts.push(Shaft { th0, w0, a0: 0.0, t_int: 0.0, chrono: None, housing: None });

            let bore = 0.086;
            let stroke = 0.086;
            let rod = 0.143;
            let area = 0.25 * PI * bore * bore;
            let vd = area * stroke;
            let vc = vd / 9.0; // CR = 10
            let mut cyl = Cyl::geometry_only(bore, stroke, rod);
            cyl.comp = "cyl1".into();
            cyl.vc = vc;
            cyl.kin = Kin::Crank(0);
            cyl.ht = (1, 350.0, 1.0); // Woschni wall heat transfer to 350 K liner
            cyl.phi_prev = cyl.cycle_deg(th0);
            let (x0, _) = cyl.kinematics(th0);
            let v0 = vc + area * x0;
            let vi = rt.add_vol("cyl1", "", v0, 4.0e5, 650.0, y_o2.clone(), None);
            rt.vols[vi].cyl = Some(0);
            cyl.vol = vi;
            rt.cyls.push(cyl);
            // Closed acoustic duct caps internal RK2 CFL step to ~45 us in both single and sub-stepped runs
            rt.add_pipe("cfl_cap", 0.2, vec![1.0e-4; 11], 1.0e5, 300.0, 0.0, &y_o2);
            rt
        };

        let dt = 2.0e-3; // 36 deg CA at 3000 rpm
        let n_sub = 4usize;
        let dt_sub = dt / n_sub as f64;

        let mut rt_single = make_cyl_rt(mech.clone());
        let v_start = rt_single.vols[0].v;
        rt_single.advance(dt).expect("single macro step");
        let t_bar_single = rt_single.shafts[0].t_int / dt;
        let q_bar_single = rt_single.vols[0].q_mean;
        let ha_bar_single = rt_single.vols[0].ha_mean;

        let mut rt_sub = make_cyl_rt(mech.clone());
        rt_sub.begin_macro_step();
        let mut sub_t_ints = Vec::with_capacity(n_sub);
        let mut sub_q_ints = Vec::with_capacity(n_sub);
        let mut sub_ha_ints = Vec::with_capacity(n_sub);
        for _ in 0..n_sub {
            rt_sub.advance_macro_substep(dt_sub).expect("gas substep");
            sub_t_ints.push(rt_sub.shafts[0].t_int);
            sub_q_ints.push(rt_sub.vols[0].q_int);
            sub_ha_ints.push(rt_sub.vols[0].ha_int);
        }
        let dt_tot = rt_sub.finish_macro_step(true);
        assert!((dt_tot - dt).abs() <= 1e-15 * dt);

        let sum_t_int: f64 = sub_t_ints.iter().sum();
        let sum_q_int: f64 = sub_q_ints.iter().sum();
        let sum_ha_int: f64 = sub_ha_ints.iter().sum();
        let t_bar_sub = rt_sub.shafts[0].t_int / dt_tot;
        let t_bar_last_only = *sub_t_ints.last().unwrap() / dt_sub;

        // Exact impulse & heat integral sum across all 4 sub-steps
        assert!(
            (rt_sub.shafts[0].t_int - sum_t_int).abs() <= 1e-13 * sum_t_int.abs().max(1.0),
            "macro shaft t_int {} != sum {}",
            rt_sub.shafts[0].t_int,
            sum_t_int
        );
        assert!(
            (rt_sub.vols[0].q_mean * dt_tot - sum_q_int).abs() <= 1e-13 * sum_q_int.abs().max(1.0),
            "macro wall heat {} != sum {}",
            rt_sub.vols[0].q_mean * dt_tot,
            sum_q_int
        );
        assert!(
            (rt_sub.vols[0].ha_mean * dt_tot - sum_ha_int).abs() <= 1e-13 * sum_ha_int.abs().max(1.0),
            "macro conductance {} != sum {}",
            rt_sub.vols[0].ha_mean * dt_tot,
            sum_ha_int
        );

        // Macro-step mean matches single-step run and strongly disagrees with last-substep-only mean
        assert!(
            (t_bar_sub - t_bar_single).abs() / t_bar_single.abs() < 1e-3,
            "substep macro torque {t_bar_sub:.4} vs single-step {t_bar_single:.4}"
        );
        assert!(
            (t_bar_last_only - t_bar_single).abs() / t_bar_single.abs() > 0.15,
            "expected steep torque ramp so last-substep-only ({t_bar_last_only:.4}) differs from mean ({t_bar_single:.4})"
        );
        assert!(
            (rt_sub.vols[0].q_mean - q_bar_single).abs() / q_bar_single.abs() < 1e-3,
            "substep macro wall heat {:.4} vs single-step {:.4}",
            rt_sub.vols[0].q_mean,
            q_bar_single
        );
        assert!(
            (rt_sub.vols[0].ha_mean - ha_bar_single).abs() / ha_bar_single.abs() < 1e-3,
            "substep macro conductance {:.4} vs single-step {:.4}",
            rt_sub.vols[0].ha_mean,
            ha_bar_single
        );

        // Exact work balance: shaft work integral = indicated work minus crankcase p_cc * dV
        let w0 = rt_sub.shafts[0].w0;
        let v_end = rt_sub.vols[0].v;
        let shaft_work = rt_sub.shafts[0].t_int * w0;
        let expected_work = rt_sub.cyls[0].cyc_work - rt_sub.cyls[0].p_cc * (v_end - v_start);
        assert!(
            (shaft_work - expected_work).abs() <= 1e-4 * expected_work.abs().max(1.0),
            "shaft work {shaft_work:.6} != indicated - p_cc*dV {expected_work:.6}"
        );

        // Also check Kin::Piston force impulse accumulation with smooth quadratic kinematics
        let make_piston_rt = |mech: Arc<Mech>| -> Runtime {
            let chem = Chem::new(mech.clone(), false).expect("chem init");
            let mut rt = Runtime::new(mech, chem);
            let bore = 0.086;
            let stroke = 0.086;
            let rod = 0.143;
            let area = 0.25 * PI * bore * bore;
            let vd = area * stroke;
            let vc = vd / 9.0;
            let mut cyl = Cyl::geometry_only(bore, stroke, rod);
            cyl.comp = "piston_cyl".into();
            cyl.vc = vc;
            let s_tdc = 0.10;
            let s0 = 0.06;
            let v0 = 12.0; // moving toward TDC (compressing)
            let a0 = -2000.0;
            cyl.kin = Kin::Piston {
                body: -1,
                block: None,
                axis: [0.0, 1.0, 0.0],
                s_tdc,
                s0,
                v0,
                a0,
                f_int: 0.0,
                fns: (-1, -1),
                shaft: None,
                th_prev: 0.0,
                w_est: 0.0,
            };
            let v_init = vc + area * (s_tdc - s0);
            let vi = rt.add_vol("piston_cyl", "", v_init, 2.0e5, 450.0, y_o2.clone(), None);
            rt.vols[vi].cyl = Some(0);
            cyl.vol = vi;
            rt.cyls.push(cyl);
            rt.add_pipe("cfl_cap", 0.2, vec![1.0e-4; 11], 1.0e5, 300.0, 0.0, &y_o2);
            rt
        };

        let mut rp_single = make_piston_rt(mech.clone());
        rp_single.advance(dt).expect("single piston step");
        let f_bar_single = match &rp_single.cyls[0].kin {
            Kin::Piston { f_int, .. } => *f_int / dt,
            _ => unreachable!(),
        };

        let mut rp_sub = make_piston_rt(mech.clone());
        rp_sub.begin_macro_step();
        let mut sub_f_ints = Vec::with_capacity(n_sub);
        for _ in 0..n_sub {
            rp_sub.advance_macro_substep(dt_sub).expect("piston substep");
            if let Kin::Piston { f_int, .. } = &rp_sub.cyls[0].kin {
                sub_f_ints.push(*f_int);
            }
        }
        let dt_p = rp_sub.finish_macro_step(false);
        let f_int_tot = match &rp_sub.cyls[0].kin {
            Kin::Piston { f_int, .. } => *f_int,
            _ => unreachable!(),
        };
        let sum_f: f64 = sub_f_ints.iter().sum();
        let f_bar_sub = f_int_tot / dt_p;
        let f_bar_last = *sub_f_ints.last().unwrap() / dt_sub;
        assert!((f_int_tot - sum_f).abs() <= 1e-13 * sum_f.abs().max(1.0));
        assert!(
            (f_bar_sub - f_bar_single).abs() / f_bar_single.abs() < 1e-3,
            "substep macro piston force {f_bar_sub:.3} vs single-step {f_bar_single:.3}"
        );
        assert!(
            (f_bar_last - f_bar_single).abs() / f_bar_single.abs() > 0.15,
            "expected piston force ramp so last-substep-only ({f_bar_last:.3}) differs from mean ({f_bar_single:.3})"
        );

        // Verify rotary_rates_parallel matches sequential rotary_rates bit-for-bit on a 4-rotor engine
        let make_rotary_rt = |mech: Arc<Mech>| -> Runtime {
            let chem = Chem::new(mech.clone(), false).expect("chem init");
            let mut rt = Runtime::new(mech, chem);
            rt.shafts.push(Shaft {
                th0: 0.4,
                w0: 6000.0 * PI / 30.0,
                a0: 0.0,
                t_int: 0.0,
                chrono: None,
                housing: None,
            });
            let geom = RotaryGeom::new(0.015, 0.105, 0.080, 9.0);
            for ri in 0..4 {
                let phase = (ri as f64) * 0.5 * PI;
                let mut vols = [0usize; 3];
                let mut ch = [
                    RotaryChamber::new(0, 0.0),
                    RotaryChamber::new(0, 0.0),
                    RotaryChamber::new(0, 0.0),
                ];
                for j in 0..3 {
                    let alpha = RotaryRotor::cycle_deg_1080(0.4 + phase + (j as f64) * 2.0 * PI);
                    let (v0, _) = geom.vol_dv(alpha.to_radians());
                    let p0 = (1.5 + 0.4 * (ri as f64) + 0.6 * (j as f64)) * 1e5;
                    let t0 = 400.0 + 60.0 * (ri as f64) + 80.0 * (j as f64);
                    let vi = rt.add_vol(&format!("r{ri}"), &format!("ch{j}"), v0, p0, t0, y_o2.clone(), None);
                    vols[j] = vi;
                    ch[j] = RotaryChamber::new(vi, alpha);
                }
                rt.rotors.push(RotaryRotor {
                    comp: format!("r{ri}"),
                    geom: geom.clone(),
                    vols,
                    phase,
                    shaft: 0,
                    p_cc: 101325.0,
                    ports: [PortDef::side_intake(1.2e-3, 0.7), PortDef::peripheral_exhaust(1.4e-3, 0.75)],
                    apex_area: 8.0e-7,
                    apex_cd: 0.65,
                    comb: Comb::Motored,
                    spark_split_deg: 10.0,
                    lead_frac: 0.7,
                    ht: (1, 420.0, 1.0),
                    fmep_c: [0.5, 0.005, 0.08, 0.0008],
                    theta: 0.4,
                    omega: 6000.0 * PI / 30.0,
                    phi_prev: RotaryRotor::cycle_deg_360(0.4 + phase),
                    t_ind: 0.0,
                    t_fric: 0.0,
                    t_net: 0.0,
                    q_wall_total: 0.0,
                    ha_total: 0.0,
                    blowby_flow: 0.0,
                    g_blowby: [0.0; 3],
                    ch,
                    spark: None,
                    last: None,
                });
            }
            rt.derive_vols(0.0).expect("derive rotary vols");
            rt.r.resize(rt.x.len(), 0.0);
            rt
        };

        let mut rr_seq = make_rotary_rt(mech.clone());
        for ri in 0..4 {
            rr_seq.rotary_rates(ri, 0.0);
        }
        let mut rr_par = make_rotary_rt(mech);
        rr_par.rotary_rates_parallel();

        assert_eq!(rr_seq.r, rr_par.r, "rotary_rates_parallel rhs must match sequential bit-for-bit");
        for ri in 0..4 {
            assert_eq!(rr_seq.rotors[ri].t_net.to_bits(), rr_par.rotors[ri].t_net.to_bits());
            assert_eq!(rr_seq.rotors[ri].q_wall_total.to_bits(), rr_par.rotors[ri].q_wall_total.to_bits());
            assert_eq!(rr_seq.rotors[ri].blowby_flow.to_bits(), rr_par.rotors[ri].blowby_flow.to_bits());
        }
    }

    #[test]
    fn phasing_from_q_trace_and_pipe_mach_and_curves() {
        // Linear heat-release ramp from -10 deg to +30 deg (40 deg total): CA10 = -6, CA50 = +10, CA90 = +26
        let trace: Vec<(f64, f64)> = (0..=40).map(|k| (-10.0 + k as f64, (k as f64) * 25.0)).collect();
        let (ca10, ca50, ca90) = phasing_from_q_trace(&trace, 720.0);
        assert!((ca10 - (-6.0)).abs() < 1e-12, "CA10 {ca10}");
        assert!((ca50 - 10.0).abs() < 1e-12, "CA50 {ca50}");
        assert!((ca90 - 26.0).abs() < 1e-12, "CA90 {ca90}");
        assert!(((ca90 - ca10) - 32.0).abs() < 1e-12, "CA10-90 {}", ca90 - ca10);

        // Pipe inlet/outlet Mach channels + spatial pressure curves (final & peak)
        let mech = super::super::thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
        let chem = Chem::new(mech.clone(), false).expect("chem init");
        let y_o2 = mech.y_of_x("O2:1").expect("O2 mass fraction");
        let mut rt = Runtime::new(mech, chem);
        let v_hi = rt.add_vol("hi", "", 1.0e-3, 2.0e5, 340.0, y_o2.clone(), None);
        let v_lo = rt.add_vol("lo", "", 1.0e-3, 1.0e5, 300.0, y_o2.clone(), None);
        let pi = rt.add_pipe("duct", 0.4, vec![4.0e-4; 17], 1.5e5, 320.0, 0.0, &y_o2);
        rt.pipes[pi].ends = [End::Vol(v_hi), End::Vol(v_lo)];
        rt.make_labels();
        for _ in 0..5 {
            rt.advance(2.0e-4).expect("pipe advance");
        }
        rt.outputs();
        let m_in = rt.out_of("duct", "inlet Mach").expect("inlet Mach channel");
        let m_out = rt.out_of("duct", "outlet Mach").expect("outlet Mach channel");
        assert!(m_in > 0.0 && m_in < 1.0, "inlet Mach {m_in}");
        assert!(m_out > 0.0 && m_out < 1.0, "outlet Mach {m_out}");

        let mut curves = Vec::new();
        rt.curves(&mut curves);
        assert_eq!(curves.len(), 2, "expected final + peak pipe pressure curves");
        assert_eq!(curves[0].name, "pressure profile (final)");
        assert_eq!(curves[1].name, "pressure profile (peak)");
        assert_eq!(curves[0].x.len(), 16);
        assert_eq!(curves[0].y.len(), 16);
        assert_eq!(curves[1].y.len(), 16);
        assert!(curves[1].y.iter().copied().fold(0.0_f64, f64::max) >= curves[0].y.iter().copied().fold(0.0_f64, f64::max));
    }
}

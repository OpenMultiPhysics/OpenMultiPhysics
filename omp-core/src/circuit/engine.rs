//! The circuit engine: modified nodal analysis with implicit time integration.
//!
//! * Unknowns: node voltages (node 0 is ground) and branch currents of voltage-defined elements
//!   (voltage sources, inductor windings, controlled sources, transformers, meters, averaged legs).
//! * Time integration: every dynamic element (capacitor, inductor / coupled windings, DC machine
//!   armature, machine flux linkages) is replaced by a companion model built from one set of
//!   coefficients [`Coef`], dx/dt(t₁) = a₀ x₁ + a₁ x₀ + a₂ x₋₁ + b₁ ẋ₀, so that all elements use the
//!   same rule: backward Euler, trapezoidal, variable-step BDF2 (Gear-2) or TR-BDF2 (a trapezoidal
//!   stage to t₀ + γh followed by a BDF2 stage, γ = 2 − √2: second order and L-stable, no
//!   trapezoidal ringing). After a switching event or a source discontinuity the state derivatives
//!   are re-initialized for the new topology (the circuit is solved once with the dynamic states
//!   frozen) and the step is taken as a TR-BDF2 step, so the restart is second order too instead of
//!   a first-order backward-Euler step that dissipates numerical energy.
//! * Step size: fixed, or adaptive with local truncation error control of the state variables
//!   (Hosea–Shampine estimate for TR-BDF2, derivative differences for the other rules, step
//!   rejection and a standard step-size controller). Steps always end on breakpoints: the output
//!   instant, the controller sampling instants, PWM edges (found on the carrier segments by
//!   bisection), pulse edges and dead-time expiry.
//! * Switching events: PWM gate edges are scheduled, so they happen at their exact time. Natural
//!   commutations (diode currents, transistor channel currents, comparator gates) are detected as
//!   sign changes of a margin quantity during a step with frozen switch states; the step is
//!   repeated up to the linearly interpolated crossing and the state is switched there.
//!   The piecewise-linear iteration to consistency (PESLite style) remains as the fallback: a step whose
//!   crossing cannot be located (the shortening cap is reached) is repeated with the switch states
//!   iterated to consistency instead of being accepted with a wrong state. Peak values of the devices
//!   (rating checks) are taken only from stage solutions in which the states of the device and of the switch it is in
//!   series with are consistent.
//! * Nonlinear devices: ideal / piecewise-linear switches and diodes resolved by iterating the
//!   on/off states until they are consistent with the solution; Shockley diodes by Newton
//!   iteration with junction voltage limiting.
//! * DC operating point (capacitors open, inductors short) and AC small-signal analysis around it.

use super::control::{hbridge_duties, Controller, CtrlKind, Leg, Meas};
use crate::model::{CircuitMethod, FnSpec, MIN_CIRCUIT_STEP};
use super::devices::{SwitchKind, SwitchSpec};
use super::linalg::{solve_complex_auto, CircuitMatrix, ComplexCircuitMatrix, DEFAULT_SPARSE_THRESHOLD};
use super::logic::{
    AdcModel, ClockGen, ComparatorModel, DacModel, DffModel, DLatchModel, LogicGateModel, OpAmpModel, PatternGen,
    SchmittModel,
};
use super::machines::{y3, Dcm, Im, Mech, Pmsm};
use super::semi::{
    pnjlim, BjtState, EkvmosState, MnaSink, SatInductorState, ShockleyState, SolenoidEval, SolenoidState,
};
use super::thermal::Heat;
use super::waveform::{pwm_next_edge, Waveform};
use num_complex::Complex64;

pub type Node = usize;

pub const GMIN: f64 = 1e-12;
const R_MIN: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    /// never on (diode only)
    Off,
    /// gate pin node: on while V(g) − V(source) > th
    Pin { g: Node, th: f64 },
    /// set by a PWM leg (index into the gate vector: 2·leg = high side, 2·leg + 1 = low side)
    Driven(usize),
}

#[derive(Clone, Debug)]
pub struct Src {
    pub p: Node,
    pub n: Node,
    pub wave: Waveform,
    pub ac_mag: f64,
    pub ac_phase: f64,
    pub last: f64,
    /// Cumulative energy delivered by the source [J], integrated over every accepted micro-step.
    pub e_del: f64,
    /// Delivered power at the end of the previous committed stage [W] (for trapezoidal integration).
    pub p_prev: f64,
}

#[derive(Clone, Debug)]
pub struct Ind {
    pub p: [Node; 2],
    pub n: [Node; 2],
    pub nw: usize,
    pub l: [[f64; 2]; 2],
    pub r: [f64; 2],
    pub ic: [f64; 2],
    pub i0: [f64; 2],
    /// winding currents at the point before `i0` (BDF2 history)
    pub im: [f64; 2],
    pub vl0: [f64; 2],
    /// winding resistances at the reference temperature and the thermal model of the winding (single inductors)
    pub r0: [f64; 2],
    pub heat: Option<Heat>,
}

/// Power semiconductor (transistor with anti-parallel diode, or a diode) with loss and thermal models.
#[derive(Clone, Debug)]
pub struct Sw {
    pub d: Node,
    pub s: Node,
    pub gate: Gate,
    pub spec: SwitchSpec,
    // switch states
    pub gate_on: bool,
    pub tr_on: bool,
    pub d_on: bool,
    prev_gate_on: bool,
    prev_d_on: bool,
    // thermal
    pub tj: f64,
    pub tj_max: f64,
    foster: [f64; 3],
    /// case temperature imposed by a thermal network wired to the heat interface (°C); the losses of
    /// the steps since the network last read them are collected in `e_step` [J]
    pub ext_case: bool,
    pub t_case: f64,
    pub e_step: f64,
    // effective (temperature dependent) parameters
    r_on: f64,
    v_ce0: f64,
    r_ce: f64,
    vf: f64,
    rd: f64,
    // outputs / previous values
    pub v_ds: f64,
    pub i_tr: f64,
    pub i_d: f64,
    v_ds_prev: f64,
    i_tr_prev: f64,
    i_d_prev: f64,
    pub p_cond: f64,
    pub e_on: f64,
    pub e_off: f64,
    pub e_rr: f64,
    pub e_cond: f64,
    /// largest blocking voltage (drain-source for a transistor, reverse voltage for a diode) and largest device
    /// current of the run, checked against `spec.v_max` / `spec.i_nom` after the run
    pub v_peak: f64,
    pub i_peak: f64,
    /// committed stages solved with iterated (not frozen) switch states that ended with a state of this device
    /// still inconsistent with the solution (no convergence of the states): see [`Circuit::unchecked_notes`]
    pub n_unsettled: u64,
}

impl Sw {
    pub fn new(d: Node, s: Node, gate: Gate, spec: SwitchSpec, t_amb: f64) -> Sw {
        let mut sw = Sw {
            d,
            s,
            gate,
            spec,
            gate_on: false,
            tr_on: false,
            d_on: false,
            prev_gate_on: false,
            prev_d_on: false,
            tj: t_amb,
            tj_max: t_amb,
            foster: [0.0; 3],
            ext_case: false,
            t_case: t_amb,
            e_step: 0.0,
            r_on: 0.0,
            v_ce0: 0.0,
            r_ce: 0.0,
            vf: 0.0,
            rd: 0.0,
            v_ds: 0.0,
            i_tr: 0.0,
            i_d: 0.0,
            v_ds_prev: 0.0,
            i_tr_prev: 0.0,
            i_d_prev: 0.0,
            p_cond: 0.0,
            e_on: 0.0,
            e_off: 0.0,
            e_rr: 0.0,
            e_cond: 0.0,
            v_peak: 0.0,
            i_peak: 0.0,
            n_unsettled: 0,
        };
        sw.refresh_params();
        sw
    }

    /// Updates the steady-state junction temperature and temperature-dependent parameters
    /// from the present conduction loss (used in static electro-thermal coupling).
    pub fn update_static_tj(&mut self, t_amb: f64) {
        let th = self.spec.thermal;
        let tj = if self.ext_case {
            (self.t_case + self.p_cond * th.r_jc.max(0.0)).min(500.0)
        } else if th.r_jc > 0.0 || th.r_ca > 0.0 {
            (t_amb + self.p_cond * (th.r_jc.max(0.0) + th.r_ca.max(0.0))).min(500.0)
        } else {
            t_amb
        };
        self.set_tj(tj);
    }

    /// Sets the junction temperature [°C] directly and refreshes the temperature-dependent parameters.
    pub fn set_tj(&mut self, tj: f64) {
        self.tj = tj;
        self.tj_max = self.tj_max.max(tj);
        self.refresh_params();
    }

    /// Temperature dependent parameters at the present junction temperature.
    fn refresh_params(&mut self) {
        let sp = &self.spec;
        let dt = if sp.thermal.feedback { self.tj - sp.loss.t_ref } else { 0.0 };
        self.r_on = (sp.r_on * (1.0 + sp.tc_r * dt)).max(R_MIN);
        self.v_ce0 = (sp.v_ce0 + sp.tc_vce * dt).max(0.0);
        self.r_ce = (sp.r_ce * (1.0 + sp.tc_r * dt)).max(R_MIN);
        if let Some(dd) = sp.diode {
            self.vf = (dd.vf + dd.tc_vf * dt).max(0.05);
            self.rd = (dd.rd * (1.0 + dd.tc_rd * dt)).max(R_MIN);
        }
    }

    /// (transistor-branch current, anti-parallel diode current) for the drain-source voltage `v` in the present switch states.
    fn currents(&self, v: f64) -> (f64, f64) {
        let i_tr = if self.has_tr() {
            match self.spec.kind {
                SwitchKind::Igbt => {
                    if self.tr_on { (v - self.v_ce0) / self.r_ce } else { self.spec.g_off * v }
                }
                _ => {
                    if self.gate_on { v / self.r_on } else { self.spec.g_off * v }
                }
            }
        } else {
            0.0
        };
        let i_d = match self.spec.diode {
            Some(_) => {
                if self.d_on { (-v - self.vf) / self.rd } else { self.spec.g_off * (-v) }
            }
            None => 0.0,
        };
        (i_tr, i_d)
    }

    fn has_tr(&self) -> bool {
        !matches!(self.spec.kind, SwitchKind::Diode)
    }

    /// Small-signal drain-source conductance in the present switch state (channel plus anti-parallel diode) [S].
    pub fn ac_conductance(&self) -> f64 {
        let mut g = 0.0;
        if self.has_tr() {
            g += match self.spec.kind {
                SwitchKind::Igbt => if self.tr_on { 1.0 / self.r_ce } else { self.spec.g_off },
                _ => if self.gate_on { 1.0 / self.r_on } else { self.spec.g_off },
            };
        }
        if self.spec.diode.is_some() {
            g += if self.d_on { 1.0 / self.rd } else { self.spec.g_off };
        }
        g
    }
}

#[derive(Clone, Debug)]
pub struct Meter {
    pub p: Node,
    pub n: Node,
    pub acc: f64,
    pub acc2: f64,
    pub e: f64,
    pub val: f64,
    pub pw: f64,
}

#[derive(Clone, Debug)]
pub enum Kind {
    /// resistor: `r` is the value at the present temperature, `r0` at the reference temperature
    R { a: Node, b: Node, r: f64, r0: f64, heat: Option<Heat> },
    /// `v0`, `vm`: voltage at the last two points, `i0`: current at the last point (derivative history)
    C { a: Node, b: Node, c: f64, ic: f64, v0: f64, vm: f64, i0: f64, i: f64 },
    Ind(Ind),
    V(Src),
    I(Src),
    Vcvs { p: Node, n: Node, cp: Node, cn: Node, mu: f64 },
    Vccs { p: Node, n: Node, cp: Node, cn: Node, gm: f64 },
    Ccvs { p: Node, n: Node, sp: Node, sn: Node, rm: f64 },
    Cccs { p: Node, n: Node, sp: Node, sn: Node, beta: f64 },
    Xfmr { p1: Node, n1: Node, p2: Node, n2: Node, ratio: f64 },
    /// Shockley diode (Newton)
    Diode { a: Node, k: Node, is: f64, nvt: f64, vd: f64, id: f64 },
    Sw(Sw),
    /// averaged converter leg: v_out = d·v_dc+ + (1 − d)·v_dc−
    AvgLeg { dcp: Node, dcn: Node, out: Node, leg: usize, duty: f64 },
    Pmsm(Pmsm),
    Im(Im),
    Dcm(Dcm),
    Voltmeter(Meter),
    Ammeter(Meter),
    /// impedance probe (AC analysis): no circuit equations
    Zprobe { p: Node, n: Node },
    /// Sum of the losses of power devices (`idx`: indices of the bridge switches) plus a passive
    /// DC-link conductance `g_sw` across `(dcp, dcn)` that draws the analytical switching energies
    /// (`e_on + e_off + e_rr`) smoothly over one switching period `tau_sw = 1/f_sw` so DC-bus power
    /// closes physically with motor/load electrical power + conduction loss + switching loss.
    LossSum {
        idx: Vec<usize>,
        dcp: Node,
        dcn: Node,
        tau_sw: f64,
        e_sw_prev: f64,
        e_sw_pool: f64,
        g_sw: f64,
        p_sw_prev: f64,
    },
    /// battery equivalent circuit (Thevenin branch)
    Batt(super::cells::Batt),
    /// thermoelectric module (Thevenin branch with the Seebeck EMF)
    Tec(super::cells::Tec),
    /// photovoltaic cell / module (single-diode model, Newton-linearized Norton equivalent)
    Pv(super::cells::Pv),
    /// 4-terminal compact EKV v2.6 MOSFET (`el_nmos`, `el_pmos`)
    Mosfet(EkvmosState),
    /// Gummel-Poon / Ebers-Moll BJT (`el_npn`, `el_pnp`)
    Bjt(BjtState),
    /// upgraded Shockley diode with series resistance, depletion/transit cap, and temperature scaling
    Shockley(ShockleyState),
    /// behavioral single-pole slew-rate-limited op-amp (`el_opamp`)
    OpAmp(OpAmpModel),
    /// behavioral comparator with hysteresis (`el_comparator`)
    Comparator(ComparatorModel),
    /// behavioral Schmitt trigger (`el_schmitt`)
    Schmitt(SchmittModel),
    /// behavioral CMOS / tri-state logic gate (`el_gate`)
    Gate(LogicGateModel),
    /// edge-triggered D flip-flop (`el_dff`)
    Dff(DffModel),
    /// level-sensitive D latch (`el_dlatch`)
    DLatch(DLatchModel),
    /// digital clock generator (`el_clock`)
    Clock(ClockGen),
    /// multi-bit digital pattern generator (`el_pattern`)
    Pattern(PatternGen),
    /// N-bit ADC (`el_adc`)
    Adc(AdcModel),
    /// N-bit DAC (`el_dac`)
    Dac(DacModel),
    /// saturable nonlinear inductor (`el_saturable_inductor`)
    SatInd(SatInductorState),
    /// electro-mechanical solenoid actuator (`el_solenoid`)
    Solenoid(SolenoidState),
    /// Thevenin/Norton companion port for external magnetic winding (`mag_mmf` / `mag_winding`) coupling
    MagPort { p: Node, n: Node, br: usize, r_th: f64, v_th: f64, r_dc: f64, i: f64, v: f64 },
}

/// Mutable thermal node of a component, if it has one.
pub fn heat_mut(kind: &mut Kind) -> Option<&mut Heat> {
    match kind {
        Kind::R { heat, .. } => heat.as_mut(),
        Kind::Ind(l) => l.heat.as_mut(),
        Kind::Pmsm(m) => m.heat.as_mut(),
        Kind::Im(m) => m.heat.as_mut(),
        Kind::Dcm(m) => m.heat.as_mut(),
        Kind::Batt(b) => b.heat.as_mut(),
        Kind::Pv(c) => c.heat.as_mut(),
        Kind::Mosfet(m) => m.heat.as_mut(),
        Kind::Bjt(b) => b.heat.as_mut(),
        Kind::Shockley(s) => s.heat.as_mut(),
        Kind::OpAmp(o) => o.heat.as_mut(),
        Kind::Gate(g) => g.heat.as_mut(),
        Kind::Dff(d) => d.heat.as_mut(),
        Kind::DLatch(l) => l.heat.as_mut(),
        Kind::SatInd(s) => s.heat.as_mut(),
        Kind::Solenoid(s) => s.heat.as_mut(),
        _ => None,
    }
}

/// Heat [J] a component dissipated since the last call (losses read by a thermal network).
pub fn take_heat(kind: &mut Kind) -> f64 {
    if let Kind::Sw(s) = kind {
        return std::mem::take(&mut s.e_step);
    }
    heat_mut(kind).map(|h| std::mem::take(&mut h.e_step)).unwrap_or(0.0)
}

/// Imposes the temperature [°C] of a component on a thermal network (case temperature of a power
/// device) and refreshes the temperature dependent resistances.
pub fn set_heat_temp(kind: &mut Kind, t: f64) {
    match kind {
        Kind::Sw(s) => {
            s.t_case = t;
            if s.ext_case && s.spec.thermal.r_jc <= 0.0 {
                s.tj = t;
                s.tj_max = s.tj_max.max(t);
                s.refresh_params();
            }
        }
        Kind::R { r, r0, heat: Some(h), .. } => {
            h.set_temp(t);
            *r = *r0 * h.factor();
        }
        Kind::Ind(l) => {
            if let Some(h) = &mut l.heat {
                h.set_temp(t);
                l.r[0] = l.r0[0] * h.factor();
            }
        }
        Kind::Pmsm(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                m.rs = m.rs0 * h.factor();
            }
        }
        Kind::Im(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                let f = h.factor();
                m.rs = m.rs0 * f;
                m.rr = m.rr0 * f;
            }
        }
        Kind::Dcm(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                m.ra = m.ra0 * h.factor();
            }
        }
        Kind::Batt(b) => {
            if let Some(h) = &mut b.heat {
                h.set_temp(t);
                let f = h.factor();
                b.set_r_factor(f);
            }
        }
        Kind::Pv(c) => {
            if let Some(h) = &mut c.heat {
                h.set_temp(t);
            }
        }
        Kind::Mosfet(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                m.tj = h.t;
                m.tj_max = m.tj_max.max(m.tj);
            }
        }
        Kind::Bjt(b) => {
            if let Some(h) = &mut b.heat {
                h.set_temp(t);
                b.tj = h.t;
                b.tj_max = b.tj_max.max(b.tj);
            }
        }
        Kind::Shockley(s) => {
            if let Some(h) = &mut s.heat {
                h.set_temp(t);
                s.tj = h.t;
                s.tj_max = s.tj_max.max(s.tj);
            }
        }
        Kind::SatInd(s) => {
            if let Some(h) = &mut s.heat {
                h.set_temp(t);
                let ht = h.t;
                s.refresh_temp(ht);
            }
        }
        Kind::Solenoid(s) => {
            if let Some(h) = &mut s.heat {
                h.set_temp(t);
                let ht = h.t;
                s.refresh_temp(ht);
            }
        }
        Kind::OpAmp(o) => {
            if let Some(h) = &mut o.heat {
                h.set_temp(t);
            }
        }
        Kind::Gate(g) => {
            if let Some(h) = &mut g.heat {
                h.set_temp(t);
            }
        }
        Kind::Dff(d) => {
            if let Some(h) = &mut d.heat {
                h.set_temp(t);
            }
        }
        Kind::DLatch(l) => {
            if let Some(h) = &mut l.heat {
                h.set_temp(t);
            }
        }
        _ => {}
    }
}

/// Heat [J] a thermoelectric module released into its hot (`hot` = true) or absorbed from its cold side
/// since the last call (Peltier and Joule heat; negative: heat taken from the node).
pub fn take_heat_side(kind: &mut Kind, hot: bool) -> f64 {
    match kind {
        Kind::Tec(m) if hot => std::mem::take(&mut m.e_h),
        Kind::Tec(m) => -std::mem::take(&mut m.e_c),
        _ => 0.0,
    }
}

/// Imposes the temperature [K] of one side of a thermoelectric module (from the thermal network).
pub fn set_side_temp(kind: &mut Kind, hot: bool, t: f64) {
    if let Kind::Tec(m) = kind {
        if hot {
            m.t_h = t;
        } else {
            m.t_c = t;
        }
    }
}

/// Power [W] a component dissipates at the DC operating point of the last [`Circuit::dc_op`] (what a thermal
/// network wired to its heat interface receives in a static analysis): conduction loss of a power device, v²/R of a
/// resistor, winding and cell losses, the heat of a photovoltaic module.
pub fn dc_heat(kind: &Kind) -> f64 {
    match kind {
        Kind::Sw(s) => s.p_cond,
        k => heat_of(k).map(|h| h.p).unwrap_or(0.0),
    }
}

/// The thermal node of a component, if it has one.
pub fn heat_of(kind: &Kind) -> Option<&Heat> {
    match kind {
        Kind::R { heat, .. } => heat.as_ref(),
        Kind::Ind(l) => l.heat.as_ref(),
        Kind::Pmsm(m) => m.heat.as_ref(),
        Kind::Im(m) => m.heat.as_ref(),
        Kind::Dcm(m) => m.heat.as_ref(),
        Kind::Batt(b) => b.heat.as_ref(),
        Kind::Pv(c) => c.heat.as_ref(),
        Kind::Mosfet(m) => m.heat.as_ref(),
        Kind::Bjt(b) => b.heat.as_ref(),
        Kind::Shockley(s) => s.heat.as_ref(),
        Kind::OpAmp(o) => o.heat.as_ref(),
        Kind::Gate(g) => g.heat.as_ref(),
        Kind::Dff(d) => d.heat.as_ref(),
        Kind::DLatch(l) => l.heat.as_ref(),
        Kind::SatInd(s) => s.heat.as_ref(),
        Kind::Solenoid(s) => s.heat.as_ref(),
        _ => None,
    }
}

/// Compact step-rollback state for [`PmsmLutRuntime`] (saved/restored inside `Snap`).
#[derive(Clone, Copy, Debug, Default)]
struct PmsmLutSnap {
    psi_m: [f64; 2],
    p_stator_core: f64,
    p_rotor: f64,
    p_winding_ac: f64,
}

/// Nonlinear mapped-PMSM runtime state driven by a Tier-1 FEA [`crate::mag::link::MachineLut`].
///
/// Solves the rotor-frame flux-linkage ODE
/// `dψ_d/dt = v_d - R_s·i_d(ψ_d, ψ_q, θ_m) + ω_e·ψ_q`,
/// `dψ_q/dt = v_q - R_s·i_q(ψ_d, ψ_q, θ_m) - ω_e·ψ_d`
/// using the exact bilinear incremental inductance tensor `L_diff = ∂ψ/∂i` for the 3×3 Norton
/// companion stamp, followed by exact nonlinear Newton consistency at `commit`, plus component-resolved
/// stator core, rotor, and AC winding losses fed into the machine's thermal port.
#[derive(Clone, Debug)]
pub struct PmsmLutRuntime {
    pub lut: std::sync::Arc<crate::mag::link::MachineLut>,
    pub psi_m: [f64; 2],
    th1: f64,
    we: f64,
    hist_rhs: [f64; 2],
    psi1_0: [f64; 2],
    s_mat: [[f64; 2]; 2],
    pub p_stator_core: f64,
    pub p_rotor: f64,
    pub p_winding_ac: f64,
}

impl PmsmLutRuntime {
    pub fn new(lut: std::sync::Arc<crate::mag::link::MachineLut>, psi0: [f64; 2]) -> Self {
        Self {
            lut,
            psi_m: psi0,
            th1: 0.0,
            we: 0.0,
            hist_rhs: [0.0; 2],
            psi1_0: psi0,
            s_mat: [[1.0, 0.0], [0.0, 1.0]],
            p_stator_core: 0.0,
            p_rotor: 0.0,
            p_winding_ac: 0.0,
        }
    }

    fn snap(&self) -> PmsmLutSnap {
        PmsmLutSnap {
            psi_m: self.psi_m,
            p_stator_core: self.p_stator_core,
            p_rotor: self.p_rotor,
            p_winding_ac: self.p_winding_ac,
        }
    }

    fn restore(&mut self, s: PmsmLutSnap) {
        self.psi_m = s.psi_m;
        self.p_stator_core = s.p_stator_core;
        self.p_rotor = s.p_rotor;
        self.p_winding_ac = s.p_winding_ac;
    }

    /// Builds the linearized 3×3 stationary-frame Norton companion from the local incremental
    /// inductance tensor `L_diff(i_d, i_q, θ_m1)` of the FEA look-up table.
    pub fn prepare(&mut self, m: &mut Pmsm, t: f64, h: f64, cf: Coef) {
        let w_m = m.mech.predict(t, h);
        let we = m.pp * w_m;
        let th1 = m.th_e + h * we;
        let th_m1 = (th1 - m.th_e0) / m.pp;
        self.th1 = th1;
        self.we = we;

        let samp = self.lut.eval(m.idq[0], m.idq[1], th_m1);
        let [[ldd, ldq], [lqd, lqq]] = samp.l_diff;
        let det = (ldd * lqq - ldq * lqd).max(1e-24);
        let g = [[lqq / det, -ldq / det], [-lqd / det, ldd / det]];
        let i_off = [
            m.idq[0] - (g[0][0] * samp.psi[0] + g[0][1] * samp.psi[1]),
            m.idq[1] - (g[1][0] * samp.psi[0] + g[1][1] * samp.psi[1]),
        ];

        // dψ/dt = M·ψ + v_dq + c, with M = -R_s·Γ - ω_e·J, c = -R_s·i_off
        let mm = [
            [-m.rs * g[0][0], -m.rs * g[0][1] + we],
            [-m.rs * g[1][0] - we, -m.rs * g[1][1]],
        ];
        let c = [-m.rs * i_off[0], -m.rs * i_off[1]];

        // Exact nonlinear derivative at the start of the step
        let f0 = [
            m.vdq[0] - m.rs * m.idq[0] + we * m.psi[1],
            m.vdq[1] - m.rs * m.idq[1] - we * m.psi[0],
        ];
        let hist = [
            -cf.a1 * m.psi[0] - cf.a2 * self.psi_m[0] - cf.b1 * f0[0],
            -cf.a1 * m.psi[1] - cf.a2 * self.psi_m[1] - cf.b1 * f0[1],
        ];
        self.hist_rhs = hist;

        let a00 = cf.a0 - mm[0][0];
        let a01 = -mm[0][1];
        let a10 = -mm[1][0];
        let a11 = cf.a0 - mm[1][1];
        let adet = a00 * a11 - a01 * a10;
        let s = if adet.abs() > 1e-30 {
            [[a11 / adet, -a01 / adet], [-a10 / adet, a00 / adet]]
        } else {
            [[1.0, 0.0], [0.0, 1.0]]
        };
        let r0 = hist[0] + c[0];
        let r1 = hist[1] + c[1];
        let p0 = [s[0][0] * r0 + s[0][1] * r1, s[1][0] * r0 + s[1][1] * r1];
        self.psi1_0 = p0;
        self.s_mat = s;

        let i0 = [
            g[0][0] * p0[0] + g[0][1] * p0[1] + i_off[0],
            g[1][0] * p0[0] + g[1][1] * p0[1] + i_off[1],
        ];
        let ad = [
            [
                g[0][0] * s[0][0] + g[0][1] * s[1][0],
                g[0][0] * s[0][1] + g[0][1] * s[1][1],
            ],
            [
                g[1][0] * s[0][0] + g[1][1] * s[1][0],
                g[1][0] * s[0][1] + g[1][1] * s[1][1],
            ],
        ];
        let (sn, cs) = th1.sin_cos();
        let r = [[cs, -sn], [sn, cs]];
        let rt = [[cs, sn], [-sn, cs]];
        let mut y = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..2 {
                        y[i][j] += r[i][k] * ad[k][l] * rt[l][j];
                    }
                }
            }
        }
        m.y = y;
        m.ieq = [cs * i0[0] - sn * i0[1], sn * i0[0] + cs * i0[1]];
    }

    /// Commits one circuit step using the solved terminal voltages `v`, enforcing exact nonlinear
    /// flux-current consistency via damped Newton, updating FEA torque and component losses, and
    /// returning total dissipated thermal power [W] (DC copper + AC winding + stator core + rotor).
    pub fn commit(&mut self, m: &mut Pmsm, t1: f64, h: f64, v: [f64; 3], cf: Coef) -> f64 {
        let vab = super::machines::clarke(v);
        let (sn, cs) = self.th1.sin_cos();
        let vdq = [cs * vab[0] + sn * vab[1], -sn * vab[0] + cs * vab[1]];
        let th_m1 = (self.th1 - m.th_e0) / m.pp;

        let mut psi1 = [
            self.psi1_0[0] + self.s_mat[0][0] * vdq[0] + self.s_mat[0][1] * vdq[1],
            self.psi1_0[1] + self.s_mat[1][0] * vdq[0] + self.s_mat[1][1] * vdq[1],
        ];
        let mut i1 = m.idq;
        let rhs0 = vdq[0] + self.hist_rhs[0];
        let rhs1 = vdq[1] + self.hist_rhs[1];
        let scale = 1.0 + vdq[0].hypot(vdq[1]);
        for _ in 0..4 {
            let (ic, ld) = self.lut.invert_flux(psi1, th_m1, i1);
            i1 = ic;
            let f0 = cf.a0 * psi1[0] - self.we * psi1[1] + m.rs * i1[0] - rhs0;
            let f1 = self.we * psi1[0] + cf.a0 * psi1[1] + m.rs * i1[1] - rhs1;
            if f0.hypot(f1) <= 1e-10 * scale {
                break;
            }
            let [[ldd, ldq], [lqd, lqq]] = ld;
            let ldet = (ldd * lqq - ldq * lqd).max(1e-24);
            let g = [[lqq / ldet, -ldq / ldet], [-lqd / ldet, ldd / ldet]];
            let j00 = cf.a0 + m.rs * g[0][0];
            let j01 = -self.we + m.rs * g[0][1];
            let j10 = self.we + m.rs * g[1][0];
            let j11 = cf.a0 + m.rs * g[1][1];
            let jdet = j00 * j11 - j01 * j10;
            if jdet.abs() < 1e-30 {
                break;
            }
            psi1[0] -= (j11 * f0 - j01 * f1) / jdet;
            psi1[1] -= (-j10 * f0 + j00 * f1) / jdet;
        }
        let (ic, _) = self.lut.invert_flux(psi1, th_m1, i1);
        i1 = ic;
        let samp = self.lut.eval(i1[0], i1[1], th_m1);
        let te1 = samp.torque;
        let te_mean = 0.5 * (m.te + te1);

        self.psi_m = m.psi;
        m.psi = psi1;
        m.vdq = vdq;
        m.idq = i1;
        m.iabc = super::machines::clarke_inv([cs * i1[0] - sn * i1[1], sn * i1[0] + cs * i1[1]]);
        m.vabc = v;
        m.te = te1;
        m.th_e = self.th1;
        m.p_el = v[0] * m.iabc[0] + v[1] * m.iabc[1] + v[2] * m.iabc[2];
        m.p_cu = 1.5 * m.rs * (i1[0] * i1[0] + i1[1] * i1[1]);
        m.mech.advance(t1, h, te_mean, Some(th_m1));
        m.mech.te = te1;

        let losses = self.lut.eval_losses(i1[0], i1[1], m.mech.omega);
        self.p_stator_core = losses.stator_core_w;
        self.p_rotor = losses.rotor_w;
        self.p_winding_ac = losses.winding_ac_w;
        m.p_cu + self.p_winding_ac + self.p_stator_core + self.p_rotor
    }
}

#[derive(Clone, Debug)]
pub struct Elem {
    /// name of the component (channel owner) and a label prefix for components made of several devices
    pub comp: String,
    pub tag: String,
    pub kind: Kind,
    /// index of the first branch unknown
    pub br: usize,
    pub emit: bool,
    /// full channel set (otherwise only the main channels of power devices inside converters)
    pub detail: bool,
    /// Optional Tier-1 FEA look-up table runtime state attached to `Kind::Pmsm` (mapped-machine mode).
    pub pmsm_lut: Option<Box<PmsmLutRuntime>>,
}

impl Elem {
    pub fn new(comp: &str, tag: &str, kind: Kind) -> Elem {
        Elem { comp: comp.into(), tag: tag.into(), kind, br: 0, emit: true, detail: true, pmsm_lut: None }
    }
    fn n_branch(&self) -> usize {
        match &self.kind {
            Kind::Ind(l) => l.nw,
            Kind::V(_)
            | Kind::Vcvs { .. }
            | Kind::Cccs { .. }
            | Kind::Xfmr { .. }
            | Kind::AvgLeg { .. }
            | Kind::Dcm(_)
            | Kind::Ammeter(_)
            | Kind::Batt(_)
            | Kind::Tec(_)
            | Kind::OpAmp(_)
            | Kind::SatInd(_)
            | Kind::Solenoid(_)
            | Kind::MagPort { .. } => 1,
            Kind::Ccvs { .. } => 2,
            _ => 0,
        }
    }
}

/// Fraction of the step taken by the trapezoidal stage of TR-BDF2: γ = 2 − √2.
pub const GAMMA: f64 = 0.585_786_437_626_904_9;

/// Companion coefficients of the time integration rule: the derivative at the end of a stage is
/// ẋ₁ = a0·x₁ + a1·x₀ + a2·x₋₁ + b1·ẋ₀ (x₀, x₋₁: the last two points, ẋ₀: the derivative at x₀).
#[derive(Clone, Copy, Debug)]
pub struct Coef {
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
    pub b1: f64,
}

impl Coef {
    /// backward Euler over `h`
    pub fn be(h: f64) -> Coef {
        Coef { a0: 1.0 / h, a1: -1.0 / h, a2: 0.0, b1: 0.0 }
    }
    /// trapezoidal rule over `h`
    pub fn tr(h: f64) -> Coef {
        Coef { a0: 2.0 / h, a1: -2.0 / h, a2: 0.0, b1: -1.0 }
    }
    /// variable-step BDF2 over `h` after a step of length `hp` (ratio r = h / hp)
    pub fn bdf2(h: f64, hp: f64) -> Coef {
        let r = h / hp;
        Coef { a0: (1.0 + 2.0 * r) / ((1.0 + r) * h), a1: -(1.0 + r) / h, a2: r * r / ((1.0 + r) * h), b1: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub method: CircuitMethod,
    pub adaptive: bool,
    /// tolerances of the local truncation error of the state variables
    pub lte_reltol: f64,
    pub lte_abstol: f64,
    /// smallest / largest adaptive step (0: automatic)
    pub h_min: f64,
    pub h_max: f64,
    /// land steps on switching instants
    pub locate_events: bool,
    pub max_iter: usize,
    pub reltol: f64,
    pub abstol: f64,
    /// start from the DC operating point instead of zero state
    pub dc_init: bool,
    pub t_amb: f64,
    /// user step (0: automatic) and steps per switching period of the automatic choice
    pub step: f64,
    pub sw_points: f64,
    /// unknown-count threshold at or above which `faer` CSC sparse LU replaces dense LU
    pub sparse_threshold: usize,
    /// enable Gmin / source-stepping / pseudo-transient continuation fallback in `dc_op`
    pub continuation: bool,
    /// enable Newton non-convergence snapshot rollback and step-halving in transient runs
    pub step_halving: bool,
    /// default logic rail supply voltage when gates use internal rails [V]
    pub logic_vdd_default: f64,
    /// default normalized low-input threshold `V_IL / (V_DD - V_SS)`
    pub logic_vil_frac: f64,
    /// default normalized high-input threshold `V_IH / (V_DD - V_SS)`
    pub logic_vih_frac: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            method: CircuitMethod::TrBdf2,
            adaptive: false,
            lte_reltol: 1e-3,
            lte_abstol: 1e-6,
            h_min: 0.0,
            h_max: 0.0,
            locate_events: true,
            max_iter: 50,
            reltol: 1e-6,
            abstol: 1e-9,
            dc_init: false,
            t_amb: 25.0,
            step: 0.0,
            sw_points: 50.0,
            sparse_threshold: DEFAULT_SPARSE_THRESHOLD,
            continuation: true,
            step_halving: true,
            logic_vdd_default: 1.8,
            logic_vil_frac: 0.3,
            logic_vih_frac: 0.7,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Dc,
    Tran { h: f64, cf: Coef },
}

/// Matrix / right-hand side being stamped.
struct St<'a> {
    a: &'a mut CircuitMatrix,
    z: &'a mut Vec<f64>,
}

impl St<'_> {
    #[inline]
    fn row(n: Node) -> Option<usize> {
        if n == 0 { None } else { Some(n - 1) }
    }
    #[inline]
    fn m(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        if v != 0.0 && let (Some(r), Some(c)) = (r, c) {
            self.a.add(r, c, v);
        }
    }
    fn cond(&mut self, p: Node, n: Node, g: f64) {
        if g == 0.0 {
            return;
        }
        let (rp, rn) = (Self::row(p), Self::row(n));
        self.m(rp, rp, g);
        self.m(rn, rn, g);
        self.m(rp, rn, -g);
        self.m(rn, rp, -g);
    }
    /// current `i` injected into node `n`
    fn inj(&mut self, n: Node, i: f64) {
        if i != 0.0 && let Some(r) = Self::row(n) {
            self.z[r] += i;
        }
    }
    fn rhs(&mut self, row: usize, v: f64) {
        self.z[row] += v;
    }
}

impl MnaSink for St<'_> {
    #[inline]
    fn add_mat(&mut self, r_node: Node, c_node: Node, val: f64) {
        if val != 0.0 && let (Some(r), Some(c)) = (Self::row(r_node), Self::row(c_node)) {
            self.a.add(r, c, val);
        }
    }
    #[inline]
    fn add_rhs(&mut self, node: Node, val: f64) {
        if val != 0.0 && let Some(r) = Self::row(node) {
            self.z[r] += val;
        }
    }
    #[inline]
    fn add_br_mat(&mut self, br_row: usize, col_node: Node, val: f64) {
        if val != 0.0 && let Some(c) = Self::row(col_node) {
            self.a.add(br_row, c, val);
        }
    }
    #[inline]
    fn add_mat_br(&mut self, row_node: Node, br_col: usize, val: f64) {
        if val != 0.0 && let Some(r) = Self::row(row_node) {
            self.a.add(r, br_col, val);
        }
    }
    #[inline]
    fn add_br_br(&mut self, br_row: usize, br_col: usize, val: f64) {
        if val != 0.0 {
            self.a.add(br_row, br_col, val);
        }
    }
    #[inline]
    fn add_br_rhs(&mut self, br_row: usize, val: f64) {
        if val != 0.0 {
            self.z[br_row] += val;
        }
    }
}

/// Pre-resolved MNA matrix value-slot layout for an element (built once in [`Circuit::new`]).
#[derive(Clone, Copy, Debug)]
enum ElemSlots {
    /// All matrix entries are constant and already baked into `a_lin` (or element stamps RHS only).
    StaticOnly,
    /// Two-terminal conductance `(a, b)` slots `[aa, bb, ab, ba]` (`usize::MAX` for grounded node).
    Cond([usize; 4]),
    /// Single branch-diagonal slot `(b, b)` whose `+1/-1` node-branch incidence is in `a_lin`.
    BranchDiag(usize),
    /// Coupled inductor `nw × nw` branch block slots `[[usize; 2]; 2]` (`nw <= 2`; incidence in `a_lin`).
    IndBlock([[usize; 2]; 2]),
    /// Averaged converter leg 6 slots `[dcp_b, dcn_b, out_b, b_out, b_dcp, b_dcn]`.
    AvgLeg([usize; 6]),
    /// Three-terminal machine Norton `3 × 3` matrix slots.
    Mat3([[usize; 3]; 3]),
    /// Four-terminal MOSFET `4 × 4` matrix slots.
    Mat4([[usize; 4]; 4]),
    /// Three-terminal intrinsic BJT `3 × 3` slots (immutable ohmic resistors already in `a_lin`).
    Bjt3([[usize; 3]; 3]),
    /// Fallback to generic [`stamp_elem`] through [`St`].
    Generic,
}

/// Sink that records every structural `(row, col)` entry regardless of numeric value,
/// used once in [`Circuit::new`] to build the union sparsity pattern.
struct PatternSink {
    entries: Vec<(usize, usize)>,
}

impl PatternSink {
    #[inline]
    fn push_opt(&mut self, r: Option<usize>, c: Option<usize>) {
        if let (Some(r), Some(c)) = (r, c) {
            self.entries.push((r, c));
        }
    }
    #[inline]
    fn push_cond(&mut self, a: Node, b: Node) {
        let (ra, rb) = (St::row(a), St::row(b));
        self.push_opt(ra, ra);
        self.push_opt(rb, rb);
        self.push_opt(ra, rb);
        self.push_opt(rb, ra);
    }
}

impl MnaSink for PatternSink {
    #[inline]
    fn add_mat(&mut self, r_node: Node, c_node: Node, _val: f64) {
        self.push_opt(St::row(r_node), St::row(c_node));
    }
    #[inline]
    fn add_rhs(&mut self, _node: Node, _val: f64) {}
    #[inline]
    fn add_br_mat(&mut self, br_row: usize, col_node: Node, _val: f64) {
        self.push_opt(Some(br_row), St::row(col_node));
    }
    #[inline]
    fn add_mat_br(&mut self, row_node: Node, br_col: usize, _val: f64) {
        self.push_opt(St::row(row_node), Some(br_col));
    }
    #[inline]
    fn add_br_br(&mut self, br_row: usize, br_col: usize, _val: f64) {
        self.entries.push((br_row, br_col));
    }
    #[inline]
    fn add_br_rhs(&mut self, _br_row: usize, _val: f64) {}
}

/// Exact parameter sensitivities `dJ / dp_k` from a DC or AC circuit adjoint solve.
#[derive(Clone, Debug, Default)]
pub struct CircuitGrads {
    /// `(elem_idx, dJ/dR)` for resistors and inductor winding resistances.
    pub elem_r: Vec<(usize, f64)>,
    /// `(elem_idx, dJ/dC)` for capacitors (AC).
    pub elem_c: Vec<(usize, f64)>,
    /// `(elem_idx, dJ/dL)` for inductors (AC).
    pub elem_l: Vec<(usize, f64)>,
    /// `(elem_idx, dJ/dV)` for voltage sources (DC value or AC magnitude).
    pub elem_v: Vec<(usize, f64)>,
    /// `(elem_idx, dJ/dI)` for current sources (DC value or AC magnitude).
    pub elem_i: Vec<(usize, f64)>,
}

/// Circuit with its time-domain state.
pub struct Circuit {
    pub elems: Vec<Elem>,
    pub n_nodes: usize,
    /// shunt conductance of each node to ground [S] (index = node; GMIN unless a coupled part with very small
    /// admittances lowers it at its nodes)
    pub gmin: Vec<f64>,
    pub legs: Vec<Leg>,
    pub ctrls: Vec<Controller>,
    pub opts: Options,
    pub t: f64,
    n_unk: usize,
    pub x: Vec<f64>,
    mat: CircuitMatrix,
    z: Vec<f64>,
    /// Pre-stamped static linear baseline values copied into `mat` in one memcpy before dynamic stamps.
    a_lin: Vec<f64>,
    /// Pre-resolved diagonal value slots `(k - 1, k - 1)` for `gmin[k] + ptc_g`.
    diag_slots: Vec<usize>,
    /// Pre-resolved MNA value slots per element in `elems`.
    elem_slots: Vec<ElemSlots>,
    /// Whether any element uses `ElemSlots::Generic`.
    has_generic_elems: bool,
    /// Element indices of `Kind::V` / `Kind::I` carrying a one-shot `Pulse` (`period <= 0`, finite ramp).
    oneshot_pulse_elems: Vec<usize>,
    /// Per-slot absolute tolerance for `lte_norm` (charge-scaled for `Mosfet`/`Bjt`/`Shockley`).
    sl_abstol: Vec<f64>,
    /// Zero-allocation scratch buffers for Newton and chord-Newton iterations.
    xk_buf: Vec<f64>,
    xn_buf: Vec<f64>,
    ax_buf: Vec<f64>,
    dx_buf: Vec<f64>,
    dc_scale: f64,
    ptc_c: f64,
    ptc_x_prev: Vec<f64>,
    gates: Vec<bool>,
    /// the next step starts after a switching event / source jump: re-initialize the derivatives
    restart: bool,
    nonlinear: bool,
    pub labels: Vec<(String, String, String)>,
    pub out: Vec<f64>,
    pub stats: Stats,
    /// nominal (fixed, or initial adaptive) step of [`Circuit::advance`]
    pub h_sub: f64,
    /// length of the last committed stage (BDF2 history)
    h_last: f64,
    /// suggested next step of the adaptive control and its limits
    h_try: f64,
    h_lo: f64,
    h_hi: f64,
    /// state variables (value, derivative) at the last point and the derivatives at the point before
    sl_cur: Vec<(f64, f64)>,
    sl_prev: Vec<f64>,
    prev_valid: bool,
    /// the circuit has devices whose switching is decided by the solution (diodes, IGBT channels, comparator gates)
    has_nat: bool,
    /// (element, kind) of every switching margin: 0 gate pin, 1 IGBT channel, 2 diode
    marg_idx: Vec<(usize, u8)>,
    /// legs that drive switches (their PWM edges are breakpoints)
    edge_legs: Vec<usize>,
    snap: Snap,
    ev_tries: usize,
    /// the crossing of a switching margin could not be located within `EV_TRIES_MAX` shortenings (or a margin was
    /// already violated at the start of the step): the rest of this step is taken with the switch states iterated to
    /// consistency (not frozen) instead of accepting a solution computed with a wrong state
    unfrozen: bool,
    /// per element: the switches that share a series junction node with it (a node touched by exactly two switch
    /// terminals, e.g. the middle of a half bridge): their voltages add up to the voltage across the pair, so a wrong
    /// state of one puts a wrong voltage across the other
    partners: Vec<Vec<usize>>,
    /// per element: steps that fell back to `unfrozen` because of a crossing / violated state of this switch
    fallbacks: Vec<u64>,
    /// the stage being committed was solved with frozen switch states
    stage_frozen: bool,
    /// scratch of `commit`: switches with a violated margin
    sw_bad: Vec<bool>,
    /// a stage of a step that did not start with a restart changed a switch state (unlocated event): repeat the step with backward Euler
    be_retry: bool,
    /// relative pivot tolerance of the LU factorization (relaxed in the stiff initialization after events)
    lu_tol: f64,
    /// end of the step being taken (sources with edges hold their end value over the whole step when switching instants are not located)
    t_step_end: f64,
    /// the restart of the next step is due only to a new controller output of an averaged leg (not counted as a switching event)
    quiet_restart: bool,
    /// the max-hold channels are reset by the result recorder at its output instants ([`Circuit::reset_holds`])
    hold_by_reader: bool,
    /// the next committed stage starts immediately after a restart / initialization: meters integrate
    /// with the right-endpoint value instead of trapezoidal averaging against a pre-event or eps-step sample
    meter_restart: bool,
    /// `true` when state advanced or received external temperatures since the last [`Circuit::collect`],
    /// so [`Circuit::out`] must be refreshed by [`Circuit::ensure_collected`] before reading channels
    collect_dirty: bool,
}

/// Dynamic scalar state of [`Sw`] for zero-allocation step rollback (omits immutable `SwitchSpec`).
#[derive(Clone, Copy)]
struct SwDyn {
    gate_on: bool,
    tr_on: bool,
    d_on: bool,
    prev_gate_on: bool,
    prev_d_on: bool,
    tj: f64,
    tj_max: f64,
    foster: [f64; 3],
    t_case: f64,
    e_step: f64,
    r_on: f64,
    v_ce0: f64,
    r_ce: f64,
    vf: f64,
    rd: f64,
    v_ds: f64,
    i_tr: f64,
    i_d: f64,
    v_ds_prev: f64,
    i_tr_prev: f64,
    i_d_prev: f64,
    p_cond: f64,
    e_on: f64,
    e_off: f64,
    e_rr: f64,
    e_cond: f64,
    v_peak: f64,
    i_peak: f64,
    n_unsettled: u64,
}

impl SwDyn {
    #[inline]
    fn from_sw(s: &Sw) -> Self {
        Self {
            gate_on: s.gate_on,
            tr_on: s.tr_on,
            d_on: s.d_on,
            prev_gate_on: s.prev_gate_on,
            prev_d_on: s.prev_d_on,
            tj: s.tj,
            tj_max: s.tj_max,
            foster: s.foster,
            t_case: s.t_case,
            e_step: s.e_step,
            r_on: s.r_on,
            v_ce0: s.v_ce0,
            r_ce: s.r_ce,
            vf: s.vf,
            rd: s.rd,
            v_ds: s.v_ds,
            i_tr: s.i_tr,
            i_d: s.i_d,
            v_ds_prev: s.v_ds_prev,
            i_tr_prev: s.i_tr_prev,
            i_d_prev: s.i_d_prev,
            p_cond: s.p_cond,
            e_on: s.e_on,
            e_off: s.e_off,
            e_rr: s.e_rr,
            e_cond: s.e_cond,
            v_peak: s.v_peak,
            i_peak: s.i_peak,
            n_unsettled: s.n_unsettled,
        }
    }

    #[inline]
    fn restore_to(&self, s: &mut Sw) {
        s.gate_on = self.gate_on;
        s.tr_on = self.tr_on;
        s.d_on = self.d_on;
        s.prev_gate_on = self.prev_gate_on;
        s.prev_d_on = self.prev_d_on;
        s.tj = self.tj;
        s.tj_max = self.tj_max;
        s.foster = self.foster;
        s.t_case = self.t_case;
        s.e_step = self.e_step;
        s.r_on = self.r_on;
        s.v_ce0 = self.v_ce0;
        s.r_ce = self.r_ce;
        s.vf = self.vf;
        s.rd = self.rd;
        s.v_ds = self.v_ds;
        s.i_tr = self.i_tr;
        s.i_d = self.i_d;
        s.v_ds_prev = self.v_ds_prev;
        s.i_tr_prev = self.i_tr_prev;
        s.i_d_prev = self.i_d_prev;
        s.p_cond = self.p_cond;
        s.e_on = self.e_on;
        s.e_off = self.e_off;
        s.e_rr = self.e_rr;
        s.e_cond = self.e_cond;
        s.v_peak = self.v_peak;
        s.i_peak = self.i_peak;
        s.n_unsettled = self.n_unsettled;
    }
}

/// Dynamic scalar state of [`Mech`] (omits immutable `load: FnSpec`).
#[derive(Clone, Copy)]
struct MechDyn {
    omega: f64,
    theta: f64,
    alpha: f64,
    ext_w0: f64,
    ext_acc: f64,
    ext_t0: f64,
    t_int: f64,
    te: f64,
}

impl MechDyn {
    #[inline]
    fn from_mech(m: &Mech) -> Self {
        Self {
            omega: m.omega,
            theta: m.theta,
            alpha: m.alpha,
            ext_w0: m.ext_w0,
            ext_acc: m.ext_acc,
            ext_t0: m.ext_t0,
            t_int: m.t_int,
            te: m.te,
        }
    }

    #[inline]
    fn restore_to(&self, m: &mut Mech) {
        m.omega = self.omega;
        m.theta = self.theta;
        m.alpha = self.alpha;
        m.ext_w0 = self.ext_w0;
        m.ext_acc = self.ext_acc;
        m.ext_t0 = self.ext_t0;
        m.t_int = self.t_int;
        m.te = self.te;
    }
}

/// Dynamic scalar state of [`Dcm`] (omits immutable `mech.load: FnSpec` and `bl_fn`).
#[derive(Clone, Copy)]
struct DcmDyn {
    ra: f64,
    heat: Option<Heat>,
    k: f64,
    mech: MechDyn,
    i: f64,
    i_m: f64,
    vl: f64,
    te: f64,
    v: f64,
    p_el: f64,
    p_cu: f64,
    e_el: f64,
    p_el_prev: f64,
}

impl DcmDyn {
    #[inline]
    fn from_dcm(m: &Dcm) -> Self {
        Self {
            ra: m.ra,
            heat: m.heat,
            k: m.k,
            mech: MechDyn::from_mech(&m.mech),
            i: m.i,
            i_m: m.i_m,
            vl: m.vl,
            te: m.te,
            v: m.v,
            p_el: m.p_el,
            p_cu: m.p_cu,
            e_el: m.e_el,
            p_el_prev: m.p_el_prev,
        }
    }

    #[inline]
    fn restore_to(&self, m: &mut Dcm) {
        m.ra = self.ra;
        m.heat = self.heat;
        m.k = self.k;
        self.mech.restore_to(&mut m.mech);
        m.i = self.i;
        m.i_m = self.i_m;
        m.vl = self.vl;
        m.te = self.te;
        m.v = self.v;
        m.p_el = self.p_el;
        m.p_cu = self.p_cu;
        m.e_el = self.e_el;
        m.p_el_prev = self.p_el_prev;
    }
}

/// Dynamic state of [`super::cells::Batt`] (omits immutable `ocv: FnSpec` and `Rc` definitions).
struct BattDyn {
    soc: f64,
    r0: f64,
    rc_rv: Vec<(f64, f64)>,
    i: f64,
    v: f64,
    p_heat: f64,
    e_heat: f64,
    ah: f64,
    e_out: f64,
    heat: Option<Heat>,
}

impl BattDyn {
    fn from_batt(b: &super::cells::Batt) -> Self {
        Self {
            soc: b.soc,
            r0: b.r0,
            rc_rv: b.rc.iter().map(|k| (k.r, k.v)).collect(),
            i: b.i,
            v: b.v,
            p_heat: b.p_heat,
            e_heat: b.e_heat,
            ah: b.ah,
            e_out: b.e_out,
            heat: b.heat,
        }
    }

    #[inline]
    fn capture(&mut self, b: &super::cells::Batt) {
        self.soc = b.soc;
        self.r0 = b.r0;
        self.rc_rv.clear();
        self.rc_rv.extend(b.rc.iter().map(|k| (k.r, k.v)));
        self.i = b.i;
        self.v = b.v;
        self.p_heat = b.p_heat;
        self.e_heat = b.e_heat;
        self.ah = b.ah;
        self.e_out = b.e_out;
        self.heat = b.heat;
    }

    #[inline]
    fn restore_to(&self, b: &mut super::cells::Batt) {
        b.soc = self.soc;
        b.r0 = self.r0;
        for (k, &(r, v)) in b.rc.iter_mut().zip(&self.rc_rv) {
            k.r = r;
            k.v = v;
        }
        b.i = self.i;
        b.v = self.v;
        b.p_heat = self.p_heat;
        b.e_heat = self.e_heat;
        b.ah = self.ah;
        b.e_out = self.e_out;
        b.heat = self.heat;
    }
}

/// Dynamic scalar state of [`super::cells::Tec`].
#[derive(Clone, Copy)]
struct TecDyn {
    t_h: f64,
    t_c: f64,
    i: f64,
    v: f64,
    q_c: f64,
    q_h: f64,
    e_h: f64,
    e_c: f64,
    e_el: f64,
}

impl TecDyn {
    #[inline]
    fn from_tec(m: &super::cells::Tec) -> Self {
        Self { t_h: m.t_h, t_c: m.t_c, i: m.i, v: m.v, q_c: m.q_c, q_h: m.q_h, e_h: m.e_h, e_c: m.e_c, e_el: m.e_el }
    }

    #[inline]
    fn restore_to(&self, m: &mut super::cells::Tec) {
        m.t_h = self.t_h;
        m.t_c = self.t_c;
        m.i = self.i;
        m.v = self.v;
        m.q_c = self.q_c;
        m.q_h = self.q_h;
        m.e_h = self.e_h;
        m.e_c = self.e_c;
        m.e_el = self.e_el;
    }
}

/// Dynamic scalar state of [`super::cells::Pv`] (omits immutable `irr: FnSpec`).
#[derive(Clone, Copy)]
struct PvDyn {
    g: f64,
    t_cell: f64,
    heat: Option<Heat>,
    iph: f64,
    i0: f64,
    a: f64,
    v0: f64,
    i_op: f64,
    g_op: f64,
    v: f64,
    i: f64,
    e: f64,
}

impl PvDyn {
    #[inline]
    fn from_pv(c: &super::cells::Pv) -> Self {
        Self {
            g: c.g,
            t_cell: c.t_cell,
            heat: c.heat,
            iph: c.iph,
            i0: c.i0,
            a: c.a,
            v0: c.v0,
            i_op: c.i_op,
            g_op: c.g_op,
            v: c.v,
            i: c.i,
            e: c.e,
        }
    }

    #[inline]
    fn restore_to(&self, c: &mut super::cells::Pv) {
        c.g = self.g;
        c.t_cell = self.t_cell;
        c.heat = self.heat;
        c.iph = self.iph;
        c.i0 = self.i0;
        c.a = self.a;
        c.v0 = self.v0;
        c.i_op = self.i_op;
        c.g_op = self.g_op;
        c.v = self.v;
        c.i = self.i;
        c.e = self.e;
    }
}

/// Dynamic scalar state of [`SatInductorState`] (omits immutable `BhCurve`/`PchipSpline` tables).
#[derive(Clone, Copy)]
struct SatIndDyn {
    r: f64,
    heat: Option<Heat>,
    i_op: f64,
    psi_op: f64,
    ld_op: f64,
    b_op: f64,
    psi0: f64,
    psim: f64,
    vl0: f64,
    i0: f64,
    b0: f64,
    p_cu: f64,
    p_core: f64,
    e_cu: f64,
    e_core: f64,
}

impl SatIndDyn {
    #[inline]
    fn from_sat(s: &SatInductorState) -> Self {
        Self {
            r: s.r,
            heat: s.heat,
            i_op: s.i_op,
            psi_op: s.psi_op,
            ld_op: s.ld_op,
            b_op: s.b_op,
            psi0: s.psi0,
            psim: s.psim,
            vl0: s.vl0,
            i0: s.i0,
            b0: s.b0,
            p_cu: s.p_cu,
            p_core: s.p_core,
            e_cu: s.e_cu,
            e_core: s.e_core,
        }
    }

    #[inline]
    fn restore_to(&self, s: &mut SatInductorState) {
        s.r = self.r;
        s.heat = self.heat;
        s.i_op = self.i_op;
        s.psi_op = self.psi_op;
        s.ld_op = self.ld_op;
        s.b_op = self.b_op;
        s.psi0 = self.psi0;
        s.psim = self.psim;
        s.vl0 = self.vl0;
        s.i0 = self.i0;
        s.b0 = self.b0;
        s.p_cu = self.p_cu;
        s.p_core = self.p_core;
        s.e_cu = self.e_cu;
        s.e_core = self.e_core;
    }
}

/// Dynamic scalar state of [`SolenoidState`] (omits immutable `Lut2d` and `FnSpec` tables).
#[derive(Clone, Copy)]
struct SolenoidDyn {
    r: f64,
    heat: Option<Heat>,
    mech: MechDyn,
    xm: f64,
    vm: f64,
    x_stage: f64,
    i_op: f64,
    eval: SolenoidEval,
    psi0: f64,
    psim: f64,
    vl0: f64,
    i0: f64,
    f_em0: f64,
    p_cu: f64,
    e_cu: f64,
    x_out_warned: bool,
}

impl SolenoidDyn {
    #[inline]
    fn from_sol(s: &SolenoidState) -> Self {
        Self {
            r: s.r,
            heat: s.heat,
            mech: MechDyn::from_mech(&s.mech),
            xm: s.xm,
            vm: s.vm,
            x_stage: s.x_stage,
            i_op: s.i_op,
            eval: s.eval,
            psi0: s.psi0,
            psim: s.psim,
            vl0: s.vl0,
            i0: s.i0,
            f_em0: s.f_em0,
            p_cu: s.p_cu,
            e_cu: s.e_cu,
            x_out_warned: s.x_out_warned,
        }
    }

    #[inline]
    fn restore_to(&self, s: &mut SolenoidState) {
        s.r = self.r;
        s.heat = self.heat;
        self.mech.restore_to(&mut s.mech);
        s.xm = self.xm;
        s.vm = self.vm;
        s.x_stage = self.x_stage;
        s.i_op = self.i_op;
        s.eval = self.eval;
        s.psi0 = self.psi0;
        s.psim = self.psim;
        s.vl0 = self.vl0;
        s.i0 = self.i0;
        s.f_em0 = self.f_em0;
        s.p_cu = self.p_cu;
        s.e_cu = self.e_cu;
        s.x_out_warned = self.x_out_warned;
    }
}

/// Compact per-element dynamic snapshot updated in-place across circuit substeps without
/// deep-cloning immutable heap structures (`Waveform`/`FnSpec`, `BhCurve`, `Lut2d`, `LossSum`,
/// `PatternGen`, `SwitchSpec`, etc.).
enum ElemDynState {
    None,
    R { r: f64, heat: Option<Heat> },
    C { v0: f64, vm: f64, i0: f64, i: f64 },
    Ind { r: [f64; 2], i0: [f64; 2], im: [f64; 2], vl0: [f64; 2], heat: Option<Heat> },
    Src { last: f64, e_del: f64, p_prev: f64 },
    Diode { vd: f64, id: f64 },
    Sw(Box<SwDyn>),
    AvgLeg(f64),
    Pmsm(Box<Pmsm>),
    Im(Box<Im>),
    Dcm(Box<DcmDyn>),
    Meter { acc: f64, acc2: f64, e: f64, val: f64, pw: f64 },
    LossSum { e_sw_prev: f64, e_sw_pool: f64, g_sw: f64, p_sw_prev: f64 },
    Batt(Box<BattDyn>),
    Tec(Box<TecDyn>),
    Pv(Box<PvDyn>),
    Mosfet(Box<EkvmosState>),
    Bjt(Box<BjtState>),
    Shockley(Box<ShockleyState>),
    OpAmp(Box<OpAmpModel>),
    Comparator(Box<ComparatorModel>),
    Schmitt(Box<SchmittModel>),
    Gate(Box<LogicGateModel>),
    Dff(Box<DffModel>),
    DLatch(Box<DLatchModel>),
    Adc(Box<AdcModel>),
    Dac(Box<DacModel>),
    SatInd(Box<SatIndDyn>),
    Solenoid(Box<SolenoidDyn>),
    MagPort { r_th: f64, v_th: f64, i: f64, v: f64 },
}

impl ElemDynState {
    fn from_kind(kind: &mut Kind) -> Self {
        match kind {
            Kind::R { r, heat, .. } => Self::R { r: *r, heat: *heat },
            Kind::C { v0, vm, i0, i, .. } => Self::C { v0: *v0, vm: *vm, i0: *i0, i: *i },
            Kind::Ind(l) => Self::Ind { r: l.r, i0: l.i0, im: l.im, vl0: l.vl0, heat: l.heat },
            Kind::V(s) | Kind::I(s) => Self::Src { last: s.last, e_del: s.e_del, p_prev: s.p_prev },
            Kind::Vcvs { .. }
            | Kind::Vccs { .. }
            | Kind::Ccvs { .. }
            | Kind::Cccs { .. }
            | Kind::Xfmr { .. }
            | Kind::Zprobe { .. }
            | Kind::Clock(_)
            | Kind::Pattern(_) => Self::None,
            Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => Self::LossSum {
                e_sw_prev: *e_sw_prev,
                e_sw_pool: *e_sw_pool,
                g_sw: *g_sw,
                p_sw_prev: *p_sw_prev,
            },
            Kind::Diode { vd, id, .. } => Self::Diode { vd: *vd, id: *id },
            Kind::Sw(s) => Self::Sw(Box::new(SwDyn::from_sw(s))),
            Kind::AvgLeg { duty, .. } => Self::AvgLeg(*duty),
            Kind::Pmsm(m) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                let snap = Box::new(m.clone());
                m.mech.load = saved_load;
                Self::Pmsm(snap)
            }
            Kind::Im(m) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                let snap = Box::new(m.clone());
                m.mech.load = saved_load;
                Self::Im(snap)
            }
            Kind::Dcm(m) => Self::Dcm(Box::new(DcmDyn::from_dcm(m))),
            Kind::Voltmeter(m) | Kind::Ammeter(m) => {
                Self::Meter { acc: m.acc, acc2: m.acc2, e: m.e, val: m.val, pw: m.pw }
            }
            Kind::Batt(b) => Self::Batt(Box::new(BattDyn::from_batt(b))),
            Kind::Tec(t) => Self::Tec(Box::new(TecDyn::from_tec(t))),
            Kind::Pv(c) => Self::Pv(Box::new(PvDyn::from_pv(c))),
            Kind::Mosfet(m) => Self::Mosfet(Box::new(m.clone())),
            Kind::Bjt(b) => Self::Bjt(Box::new(b.clone())),
            Kind::Shockley(s) => Self::Shockley(Box::new(s.clone())),
            Kind::OpAmp(o) => Self::OpAmp(Box::new(o.clone())),
            Kind::Comparator(c) => Self::Comparator(Box::new(c.clone())),
            Kind::Schmitt(s) => Self::Schmitt(Box::new(s.clone())),
            Kind::Gate(g) => Self::Gate(Box::new(g.clone())),
            Kind::Dff(d) => Self::Dff(Box::new(d.clone())),
            Kind::DLatch(l) => Self::DLatch(Box::new(l.clone())),
            Kind::Adc(a) => Self::Adc(Box::new(a.clone())),
            Kind::Dac(d) => Self::Dac(Box::new(d.clone())),
            Kind::SatInd(s) => Self::SatInd(Box::new(SatIndDyn::from_sat(s))),
            Kind::Solenoid(s) => Self::Solenoid(Box::new(SolenoidDyn::from_sol(s))),
            Kind::MagPort { r_th, v_th, i, v, .. } => Self::MagPort { r_th: *r_th, v_th: *v_th, i: *i, v: *v },
        }
    }

    #[inline]
    fn capture(&mut self, kind: &mut Kind) {
        match (self, kind) {
            (
                Self::None,
                Kind::Vcvs { .. }
                | Kind::Vccs { .. }
                | Kind::Ccvs { .. }
                | Kind::Cccs { .. }
                | Kind::Xfmr { .. }
                | Kind::Zprobe { .. }
                | Kind::Clock(_)
                | Kind::Pattern(_),
            ) => {}
            (
                Self::LossSum { e_sw_prev: dp, e_sw_pool: dl, g_sw: dg, p_sw_prev: dpp },
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. },
            ) => {
                *dp = *e_sw_prev;
                *dl = *e_sw_pool;
                *dg = *g_sw;
                *dpp = *p_sw_prev;
            }
            (Self::R { r: dr, heat: dh }, Kind::R { r, heat, .. }) => {
                *dr = *r;
                *dh = *heat;
            }
            (Self::C { v0: dv0, vm: dvm, i0: di0, i: di }, Kind::C { v0, vm, i0, i, .. }) => {
                *dv0 = *v0;
                *dvm = *vm;
                *di0 = *i0;
                *di = *i;
            }
            (Self::Ind { r: dr, i0: di0, im: dim, vl0: dvl0, heat: dh }, Kind::Ind(l)) => {
                *dr = l.r;
                *di0 = l.i0;
                *dim = l.im;
                *dvl0 = l.vl0;
                *dh = l.heat;
            }
            (Self::Src { last, e_del, p_prev }, Kind::V(s) | Kind::I(s)) => {
                *last = s.last;
                *e_del = s.e_del;
                *p_prev = s.p_prev;
            }
            (Self::Diode { vd: dvd, id: did }, Kind::Diode { vd, id, .. }) => {
                *dvd = *vd;
                *did = *id;
            }
            (Self::Sw(dst), Kind::Sw(s)) => **dst = SwDyn::from_sw(s),
            (Self::AvgLeg(dst), Kind::AvgLeg { duty, .. }) => *dst = *duty,
            (Self::Pmsm(dst), Kind::Pmsm(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                dst.as_mut().clone_from(m);
                m.mech.load = saved_load;
            }
            (Self::Im(dst), Kind::Im(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                dst.as_mut().clone_from(m);
                m.mech.load = saved_load;
            }
            (Self::Dcm(dst), Kind::Dcm(m)) => **dst = DcmDyn::from_dcm(m),
            (Self::Meter { acc, acc2, e, val, pw }, Kind::Voltmeter(m) | Kind::Ammeter(m)) => {
                *acc = m.acc;
                *acc2 = m.acc2;
                *e = m.e;
                *val = m.val;
                *pw = m.pw;
            }
            (Self::Batt(dst), Kind::Batt(b)) => dst.capture(b),
            (Self::Tec(dst), Kind::Tec(t)) => **dst = TecDyn::from_tec(t),
            (Self::Pv(dst), Kind::Pv(c)) => **dst = PvDyn::from_pv(c),
            (Self::Mosfet(dst), Kind::Mosfet(m)) => **dst = m.clone(),
            (Self::Bjt(dst), Kind::Bjt(b)) => **dst = b.clone(),
            (Self::Shockley(dst), Kind::Shockley(s)) => **dst = s.clone(),
            (Self::OpAmp(dst), Kind::OpAmp(o)) => **dst = o.clone(),
            (Self::Comparator(dst), Kind::Comparator(c)) => **dst = c.clone(),
            (Self::Schmitt(dst), Kind::Schmitt(s)) => **dst = s.clone(),
            (Self::Gate(dst), Kind::Gate(g)) => **dst = g.clone(),
            (Self::Dff(dst), Kind::Dff(d)) => **dst = d.clone(),
            (Self::DLatch(dst), Kind::DLatch(l)) => **dst = l.clone(),
            (Self::Adc(dst), Kind::Adc(a)) => **dst = a.clone(),
            (Self::Dac(dst), Kind::Dac(d)) => **dst = d.clone(),
            (Self::SatInd(dst), Kind::SatInd(s)) => **dst = SatIndDyn::from_sat(s),
            (Self::Solenoid(dst), Kind::Solenoid(s)) => **dst = SolenoidDyn::from_sol(s),
            (Self::MagPort { r_th: dr, v_th: dv, i: di, v: dvv }, Kind::MagPort { r_th, v_th, i, v, .. }) => {
                *dr = *r_th;
                *dv = *v_th;
                *di = *i;
                *dvv = *v;
            }
            (slot, k) => *slot = Self::from_kind(k),
        }
    }

    #[inline]
    fn restore(&self, kind: &mut Kind) {
        match (self, kind) {
            (Self::None, _) => {}
            (Self::R { r: sr, heat: sh }, Kind::R { r, heat, .. }) => {
                *r = *sr;
                *heat = *sh;
            }
            (Self::C { v0: sv0, vm: svm, i0: si0, i: si }, Kind::C { v0, vm, i0, i, .. }) => {
                *v0 = *sv0;
                *vm = *svm;
                *i0 = *si0;
                *i = *si;
            }
            (Self::Ind { r: sr, i0: si0, im: sim, vl0: svl0, heat: sh }, Kind::Ind(l)) => {
                l.r = *sr;
                l.i0 = *si0;
                l.im = *sim;
                l.vl0 = *svl0;
                l.heat = *sh;
            }
            (Self::Src { last, e_del, p_prev }, Kind::V(s) | Kind::I(s)) => {
                s.last = *last;
                s.e_del = *e_del;
                s.p_prev = *p_prev;
            }
            (Self::Diode { vd: svd, id: sid }, Kind::Diode { vd, id, .. }) => {
                *vd = *svd;
                *id = *sid;
            }
            (Self::Sw(src), Kind::Sw(s)) => src.restore_to(s),
            (Self::AvgLeg(src), Kind::AvgLeg { duty, .. }) => *duty = *src,
            (Self::Pmsm(src), Kind::Pmsm(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                m.clone_from(src);
                m.mech.load = saved_load;
            }
            (Self::Im(src), Kind::Im(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                m.clone_from(src);
                m.mech.load = saved_load;
            }
            (Self::Dcm(src), Kind::Dcm(m)) => src.restore_to(m),
            (Self::Meter { acc, acc2, e, val, pw }, Kind::Voltmeter(m) | Kind::Ammeter(m)) => {
                m.acc = *acc;
                m.acc2 = *acc2;
                m.e = *e;
                m.val = *val;
                m.pw = *pw;
            }
            (
                Self::LossSum { e_sw_prev: sp, e_sw_pool: sl, g_sw: sg, p_sw_prev: spp },
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. },
            ) => {
                *e_sw_prev = *sp;
                *e_sw_pool = *sl;
                *g_sw = *sg;
                *p_sw_prev = *spp;
            }
            (Self::Batt(src), Kind::Batt(b)) => src.restore_to(b),
            (Self::Tec(src), Kind::Tec(t)) => src.restore_to(t),
            (Self::Pv(src), Kind::Pv(c)) => src.restore_to(c),
            (Self::Mosfet(src), Kind::Mosfet(m)) => *m = (**src).clone(),
            (Self::Bjt(src), Kind::Bjt(b)) => *b = (**src).clone(),
            (Self::Shockley(src), Kind::Shockley(s)) => *s = (**src).clone(),
            (Self::OpAmp(src), Kind::OpAmp(o)) => *o = (**src).clone(),
            (Self::Comparator(src), Kind::Comparator(c)) => *c = (**src).clone(),
            (Self::Schmitt(src), Kind::Schmitt(s)) => *s = (**src).clone(),
            (Self::Gate(src), Kind::Gate(g)) => *g = (**src).clone(),
            (Self::Dff(src), Kind::Dff(d)) => *d = (**src).clone(),
            (Self::DLatch(src), Kind::DLatch(l)) => *l = (**src).clone(),
            (Self::Adc(src), Kind::Adc(a)) => *a = (**src).clone(),
            (Self::Dac(src), Kind::Dac(d)) => *d = (**src).clone(),
            (Self::SatInd(src), Kind::SatInd(s)) => src.restore_to(s),
            (Self::Solenoid(src), Kind::Solenoid(s)) => src.restore_to(s),
            (Self::MagPort { r_th: sr, v_th: sv, i: si, v: svv }, Kind::MagPort { r_th, v_th, i, v, .. }) => {
                *r_th = *sr;
                *v_th = *sv;
                *i = *si;
                *v = *svv;
            }
            _ => {}
        }
    }
}

/// State saved at the start of a step so that a rejected step can be repeated.
#[derive(Default)]
struct Snap {
    t: f64,
    x: Vec<f64>,
    kinds: Vec<ElemDynState>,
    pmsm_luts: Vec<Option<PmsmLutSnap>>,
    legs: Vec<Leg>,
    gates: Vec<bool>,
    ctrls_valid: bool,
    ctrls: Vec<Controller>,
    restart: bool,
    meter_restart: bool,
    h_last: f64,
    sl_cur: Vec<(f64, f64)>,
    sl_prev: Vec<f64>,
    prev_valid: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub steps: u64,
    /// steps rejected by the error control or repeated to land on a switching instant
    pub rejected: u64,
    pub iterations: u64,
    pub unconverged: u64,
    pub events: u64,
    /// steps repeated with the switch states iterated to consistency (first-order backward Euler) because a
    /// switching crossing could not be located or a state was wrong at the start (see `Circuit::unfrozen`)
    pub fallbacks: u64,
}

impl Circuit {
    pub fn new(n_nodes: usize, mut elems: Vec<Elem>, legs: Vec<Leg>, ctrls: Vec<Controller>, opts: Options) -> Result<Circuit, String> {
        let mut nb = 0;
        for e in elems.iter_mut() {
            e.br = nb;
            nb += e.n_branch();
        }
        let n_unk = n_nodes.saturating_sub(1) + nb;
        let nonlinear = elems.iter().any(|e| {
            matches!(
                e.kind,
                Kind::Diode { .. }
                    | Kind::Pv(_)
                    | Kind::Mosfet(_)
                    | Kind::Bjt(_)
                    | Kind::Shockley(_)
                    | Kind::OpAmp(_)
                    | Kind::SatInd(_)
                    | Kind::Solenoid(_)
                    | Kind::Gate(_)
                    | Kind::Comparator(_)
                    | Kind::Schmitt(_)
            )
        });
        // heated components start at the ambient temperature plus their initial rise
        let t_amb = opts.t_amb;
        for e in elems.iter_mut() {
            match &mut e.kind {
                Kind::R { r, r0, heat: Some(h), .. } => {
                    h.init(t_amb);
                    *r = *r0 * h.factor();
                }
                Kind::Ind(l) => {
                    if let Some(h) = &mut l.heat {
                        h.init(t_amb);
                        l.r[0] = l.r0[0] * h.factor();
                    }
                }
                Kind::Pmsm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.rs = m.rs0 * h.factor();
                    }
                }
                Kind::Im(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.ra = m.ra0 * h.factor();
                    }
                }
                Kind::Batt(b) => {
                    if let Some(h) = &mut b.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        b.set_r_factor(f);
                    }
                }
                Kind::Pv(c) => {
                    if let Some(h) = &mut c.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Mosfet(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.tj = h.t;
                        m.tj_max = m.tj_max.max(m.tj);
                    }
                }
                Kind::Bjt(b) => {
                    if let Some(h) = &mut b.heat {
                        h.init(t_amb);
                        b.tj = h.t;
                        b.tj_max = b.tj_max.max(b.tj);
                    }
                }
                Kind::Shockley(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        s.tj = h.t;
                        s.tj_max = s.tj_max.max(s.tj);
                    }
                }
                Kind::SatInd(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        let ht = h.t;
                        s.refresh_temp(ht);
                    }
                }
                Kind::Solenoid(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        let ht = h.t;
                        s.refresh_temp(ht);
                    }
                }
                Kind::OpAmp(o) => {
                    if let Some(h) = &mut o.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Gate(g) => {
                    if let Some(h) = &mut g.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Dff(d) => {
                    if let Some(h) = &mut d.heat {
                        h.init(t_amb);
                    }
                }
                Kind::DLatch(l) => {
                    if let Some(h) = &mut l.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Tec(m) => {
                    if !m.ext_h {
                        m.t_h = t_amb + 273.15;
                    }
                    if !m.ext_c {
                        m.t_c = t_amb + 273.15;
                    }
                }
                _ => {}
            }
        }
        let gates = vec![false; legs.len() * 2];
        let mut marg_idx = vec![];
        for (i, e) in elems.iter().enumerate() {
            match &e.kind {
                Kind::Sw(s) => {
                    if matches!(s.gate, Gate::Pin { .. }) {
                        marg_idx.push((i, 0u8));
                    }
                    if s.spec.kind == SwitchKind::Igbt {
                        marg_idx.push((i, 1));
                    }
                    if s.spec.diode.is_some() {
                        marg_idx.push((i, 2));
                    }
                }
                Kind::Comparator(_) | Kind::Schmitt(_) => {
                    marg_idx.push((i, 0u8));
                }
                _ => {}
            }
        }
        let has_nat = !marg_idx.is_empty();
        let mut edge_legs = vec![];
        for k in 0..legs.len() {
            let drives = elems.iter().any(|e| matches!(&e.kind, Kind::Sw(s) if matches!(s.gate, Gate::Driven(g) if g / 2 == k)));
            if drives && legs[k].fsw > 0.0 {
                edge_legs.push(k);
            }
        }
        // switches on a series junction node (exactly two switch terminals, ground excluded)
        let mut touch: std::collections::HashMap<Node, Vec<usize>> = std::collections::HashMap::new();
        for (i, e) in elems.iter().enumerate() {
            if let Kind::Sw(s) = &e.kind {
                for nd in [s.d, s.s] {
                    if nd != 0 {
                        touch.entry(nd).or_default().push(i);
                    }
                }
            }
        }
        let mut partners = vec![vec![]; elems.len()];
        for v in touch.values().filter(|v| v.len() == 2 && v[0] != v[1]) {
            partners[v[0]].push(v[1]);
            partners[v[1]].push(v[0]);
        }
        let fallbacks = vec![0; elems.len()];
        let oneshot_pulse_elems: Vec<usize> = elems
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match &e.kind {
                Kind::V(s) | Kind::I(s) => match s.wave {
                    Waveform::Pulse { period, rise, fall, .. }
                        if period <= 0.0 && (rise > 0.0 || fall > 0.0) =>
                    {
                        Some(i)
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let sl_abstol = build_lte_abstol(&elems, opts.lte_abstol);
        let (mat, a_lin, diag_slots, elem_slots, has_generic_elems) =
            build_stamp_plan(&elems, n_nodes, n_unk, opts.sparse_threshold);
        let mut c = Circuit {
            elems,
            n_nodes,
            gmin: vec![GMIN; n_nodes],
            legs,
            ctrls,
            opts,
            t: 0.0,
            n_unk,
            x: vec![0.0; n_unk],
            mat,
            z: vec![0.0; n_unk],
            a_lin,
            diag_slots,
            elem_slots,
            has_generic_elems,
            oneshot_pulse_elems,
            sl_abstol,
            xk_buf: Vec::with_capacity(n_unk),
            xn_buf: Vec::with_capacity(n_unk),
            ax_buf: Vec::with_capacity(n_unk),
            dx_buf: Vec::with_capacity(n_unk),
            dc_scale: 1.0,
            ptc_c: 0.0,
            ptc_x_prev: vec![],
            gates,
            restart: true,
            nonlinear,
            labels: vec![],
            out: vec![],
            stats: Stats::default(),
            h_sub: 0.0,
            h_last: 0.0,
            h_try: 0.0,
            h_lo: 0.0,
            h_hi: f64::INFINITY,
            sl_cur: vec![],
            sl_prev: vec![],
            prev_valid: false,
            has_nat,
            marg_idx,
            edge_legs,
            snap: Snap::default(),
            ev_tries: 0,
            unfrozen: false,
            partners,
            fallbacks,
            stage_frozen: true,
            sw_bad: vec![],
            be_retry: false,
            lu_tol: 1e-18,
            t_step_end: 0.0,
            quiet_restart: false,
            hold_by_reader: false,
            meter_restart: true,
            collect_dirty: false,
        };
        // channel labels from a dummy emission
        let mut labels = vec![];
        for e in &c.elems {
            if !e.emit {
                continue;
            }
            emit(e, &c.x, c.n_nodes, 0.0, &mut |l, u, _| labels.push((e.comp.clone(), if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) }, u.to_string())));
        }
        for k in &c.ctrls {
            let names: &[(&str, &str)] = match &k.kind {
                // limitation channels are appended at the end so that the indices of the older channels stay
                CtrlKind::Foc(_) => &[
                    ("speed reference", "rad/s"),
                    ("torque reference", "N·m"),
                    ("id reference", "A"),
                    ("iq reference", "A"),
                    ("id", "A"),
                    ("iq", "A"),
                    ("vd command", "V"),
                    ("vq command", "V"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("current limited", "-"),
                    ("realizable torque", "N·m"),
                    ("id field weakening", "A"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Vhz(_) => &[("stator frequency", "Hz"), ("voltage amplitude", "V"), ("modulation index", "-"), ("voltage demand / limit", "-"), ("voltage limited", "-")],
                CtrlKind::Dc(_) => &[("speed reference", "rad/s"), ("current reference", "A"), ("voltage command", "V"), ("modulation index", "-"), ("voltage demand / limit", "-"), ("current limited", "-"), ("voltage limited", "-")],
                CtrlKind::Afe(_) => &[
                    ("DC voltage reference", "V"),
                    ("id reference", "A"),
                    ("iq reference", "A"),
                    ("id", "A"),
                    ("iq", "A"),
                    ("vd command", "V"),
                    ("vq command", "V"),
                    ("grid voltage d", "V"),
                    ("grid frequency (PLL)", "Hz"),
                    ("active power", "W"),
                    ("reactive power", "var"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("current limited", "-"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Dab(_) => &[
                    ("voltage reference", "V"),
                    ("output voltage", "V"),
                    ("primary link voltage", "V"),
                    ("output current command", "A"),
                    ("phase shift", "deg"),
                    ("phase shift demand / limit", "-"),
                    ("current limited", "-"),
                    ("phase shift limited", "-"),
                ],
            };
            for (n, u) in names {
                labels.push((k.comp.clone(), n.to_string(), u.to_string()));
            }
        }
        c.labels = labels;
        c.out = vec![0.0; c.labels.len()];
        for k in c.ctrls.iter_mut() {
            k.next_t = 0.0;
        }
        Ok(c)
    }

    fn volt(x: &[f64], n: Node) -> f64 {
        if n == 0 { 0.0 } else { x[n - 1] }
    }

    /// Whether the circuit has any switching legs or sources with a characteristic frequency.
    pub fn auto_step(&self, dt: f64) -> f64 {
        if self.opts.step > 0.0 {
            return self.opts.step.min(dt);
        }
        let mut h = dt;
        let pts = self.opts.sw_points.max(4.0);
        let has_sw = self.elems.iter().any(|e| matches!(e.kind, Kind::Sw(_)));
        for l in &self.legs {
            // When switching instants are not located, resolve dead time via the global step cap.
            // With event location enabled, `next_break` schedules exact dead-time expiries so smooth
            // conduction intervals are not globally throttled by `l.dead`.
            if !self.opts.locate_events && l.dead > 0.0 && has_sw {
                h = h.min(l.dead);
            }
            if l.fsw > 0.0 && has_sw {
                // averaged legs do not need to resolve the carrier, switching ones do
                h = h.min(1.0 / (l.fsw * pts));
            }
        }
        for e in &self.elems {
            match &e.kind {
                Kind::V(s) | Kind::I(s) => {
                    let f = s.wave.freq_hint();
                    if f > 0.0 {
                        h = h.min(1.0 / (f * 40.0));
                    }
                }
                Kind::Sw(s) => {
                    if let Gate::Pin { .. } = s.gate {
                        // gate driven by a source: handled by the source frequency
                    }
                }
                Kind::Clock(c) => {
                    if c.freq > 0.0 {
                        h = h.min(1.0 / (c.freq * 16.0));
                    }
                }
                Kind::Pattern(p) => {
                    if p.f_bit > 0.0 {
                        h = h.min(1.0 / (p.f_bit * 8.0));
                    }
                }
                Kind::Adc(a) => {
                    if a.ts > 0.0 {
                        h = h.min(a.ts);
                    }
                }
                _ => {}
            }
        }
        for k in &self.ctrls {
            h = h.min(k.ts);
        }
        h.max(MIN_CIRCUIT_STEP)
    }

    // ------------------------------------------------------------------------------ stamping

    fn stamp(&mut self, mode: Mode, t: f64, x: &[f64]) {
        let nn = self.n_nodes;
        self.z.fill(0.0);
        let ptc_g = match mode {
            Mode::Tran { cf, .. } if self.ptc_c > 0.0 => cf.a0 * self.ptc_c,
            _ => 0.0,
        };
        let dc_scale = self.dc_scale;
        let ptc = self.ptc_c > 0.0;

        let can_fast = self.a_lin.len() == self.mat.val_len() && (!self.mat.is_sparse() || self.mat.has_pattern());
        if !can_fast {
            self.mat.clear();
            let mut st = St { a: &mut self.mat, z: &mut self.z };
            for k in 1..nn {
                st.a.add(k - 1, k - 1, self.gmin[k] + ptc_g);
                if ptc_g > 0.0 && let Some(&vp) = self.ptc_x_prev.get(k - 1) {
                    st.z[k - 1] += ptc_g * vp;
                }
            }
            for e in &self.elems {
                stamp_elem(e, &mut st, mode, t, nn, x, dc_scale, ptc);
            }
            return;
        }

        // Copy pre-stamped static linear baseline A_lin in one memcpy, then stamp dynamic slots directly.
        self.mat.load_vals_from(&self.a_lin);
        if let Some(vals) = self.mat.vals_mut() {
            for k in 1..nn {
                let s = self.diag_slots[k - 1];
                if s != usize::MAX {
                    vals[s] += self.gmin[k] + ptc_g;
                }
                if ptc_g > 0.0 && let Some(&vp) = self.ptc_x_prev.get(k - 1) {
                    self.z[k - 1] += ptc_g * vp;
                }
            }
            for (e, slots) in self.elems.iter().zip(&self.elem_slots) {
                stamp_elem_fast(e, *slots, vals, &mut self.z, mode, t, nn, dc_scale, ptc);
            }
        }
        if self.has_generic_elems {
            let mut st = St { a: &mut self.mat, z: &mut self.z };
            for (e, slots) in self.elems.iter().zip(&self.elem_slots) {
                if matches!(slots, ElemSlots::Generic) {
                    stamp_elem(e, &mut st, mode, t, nn, x, dc_scale, ptc);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------ solving

    fn solve_linear_into(&mut self, out: &mut [f64]) -> Result<(), String> {
        if self.n_unk == 0 {
            return Ok(());
        }
        self.mat.factor_tol(self.lu_tol)?;
        self.mat.solve_into(&self.z, out)
    }

    /// Resolves nonlinear devices and switch states for the step at time `t`. Returns `(flipped, converged)`.
    fn solve_step_core(&mut self, mode: Mode, t: f64, frozen: bool) -> Result<(bool, bool), String> {
        let n = self.n_unk;
        let mut xk = std::mem::take(&mut self.xk_buf);
        let mut xn = std::mem::take(&mut self.xn_buf);
        let mut ax = std::mem::take(&mut self.ax_buf);
        let mut dx = std::mem::take(&mut self.dx_buf);
        xk.clear();
        xk.extend_from_slice(&self.x);
        xn.resize(n, 0.0);
        let mut converged = false;
        let mut flipped = false;
        let max = self.opts.max_iter.max(2);
        let nn = self.n_nodes;
        let is_dc = matches!(mode, Mode::Dc) || self.ptc_c > 0.0;
        let cf_opt = match mode {
            Mode::Dc => None,
            Mode::Tran { cf, .. } => Some(cf),
        };
        let bypass_rel = 0.1 * self.opts.reltol;
        let bypass_abs = 0.1 * self.opts.abstol;
        let mut prev_dx_scaled = f64::INFINITY;
        let mut prev_ratio = f64::INFINITY;
        let mut prev_switched = false;
        let mut chord_steps: usize = 0;

        let loop_res: Result<(), String> = (|| {
            for it in 0..max {
                let mut any_limited = false;
                // Newton operating points of nonlinear semiconductor and magnetic devices
                if self.nonlinear {
                    for e in self.elems.iter_mut() {
                        let b = nn - 1 + e.br;
                        match &mut e.kind {
                            Kind::Diode { a, k, is, nvt, vd, id } => {
                                let vnew = Self::volt(&xk, *a) - Self::volt(&xk, *k);
                                let vcrit = *nvt * (*nvt / (std::f64::consts::SQRT_2 * *is)).ln();
                                let vlim = pnjlim(vnew, *vd, *nvt, vcrit);
                                if (vlim - vnew).abs() > 1e-12 {
                                    any_limited = true;
                                }
                                *vd = vlim;
                                *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                            }
                            Kind::Pv(c) => {
                                c.refresh(t);
                                let v = Self::volt(&xk, c.p) - Self::volt(&xk, c.n);
                                let (i, g) = c.current(v, c.i_op);
                                c.v0 = v;
                                c.i_op = i;
                                c.g_op = g;
                            }
                            Kind::Mosfet(m) => {
                                let v = [
                                    Self::volt(&xk, m.nodes[0]),
                                    Self::volt(&xk, m.nodes[1]),
                                    Self::volt(&xk, m.nodes[2]),
                                    Self::volt(&xk, m.nodes[3]),
                                ];
                                any_limited |= m.update_newton_tol(v, bypass_rel, bypass_abs);
                            }
                            Kind::Bjt(bj) => {
                                let v = [
                                    Self::volt(&xk, bj.int_nodes[0]),
                                    Self::volt(&xk, bj.int_nodes[1]),
                                    Self::volt(&xk, bj.int_nodes[2]),
                                ];
                                bj.update_newton_intrinsic(v);
                                if (bj.v_op[0] - v[0]).abs() > 1e-12
                                    || (bj.v_op[1] - v[1]).abs() > 1e-12
                                    || (bj.v_op[2] - v[2]).abs() > 1e-12
                                {
                                    any_limited = true;
                                }
                            }
                            Kind::Shockley(s) => {
                                let v_ak = Self::volt(&xk, s.a) - Self::volt(&xk, s.k);
                                s.update_newton(v_ak, cf_opt);
                                if (s.vak_op - v_ak).abs() > 1e-12 {
                                    any_limited = true;
                                }
                            }
                            Kind::OpAmp(o) => {
                                let v_nodes = [
                                    Self::volt(&xk, o.inp),
                                    Self::volt(&xk, o.inm),
                                    Self::volt(&xk, o.out),
                                    Self::volt(&xk, o.vdd),
                                    Self::volt(&xk, o.vss),
                                ];
                                let v1 = xk.get(b).copied().unwrap_or(0.0);
                                o.update_newton(v_nodes, v1);
                            }
                            Kind::SatInd(s) => {
                                let i_tr = xk.get(b).copied().unwrap_or(0.0);
                                s.update_newton(i_tr);
                            }
                            Kind::Solenoid(s) => {
                                let i_tr = xk.get(b).copied().unwrap_or(0.0);
                                s.update_newton(i_tr, is_dc);
                            }
                            Kind::Gate(g) if is_dc => {
                                let v_in = [
                                    Self::volt(&xk, g.inputs[0]),
                                    Self::volt(&xk, g.inputs[1]),
                                    Self::volt(&xk, g.inputs[2]),
                                    Self::volt(&xk, g.inputs[3]),
                                ];
                                g.update_dc(v_in, Self::volt(&xk, g.en), Self::volt(&xk, g.vdd), Self::volt(&xk, g.vss));
                            }
                            Kind::Comparator(c) if is_dc => {
                                c.set_dc(Self::volt(&xk, c.inp), Self::volt(&xk, c.inm));
                            }
                            Kind::Schmitt(s) if is_dc => {
                                s.update_state(Self::volt(&xk, s.in_pin), Self::volt(&xk, s.vdd), Self::volt(&xk, s.vss));
                                s.prepare_step(0.0);
                            }
                            _ => {}
                        }
                    }
                }
                if is_dc {
                    // the ADCs quantize the current iterate, so that a DAC wired to their sig_out follows it
                    for e in self.elems.iter_mut() {
                        if let Kind::Adc(a) = &mut e.kind {
                            let (code, norm) = a.quantize(Self::volt(&xk, a.in_pin), Self::volt(&xk, a.vref_n));
                            a.code = code;
                            a.sig_out = norm;
                        }
                    }
                    let adc_sig = self.adc_signals();
                    for e in self.elems.iter_mut() {
                        if let Kind::Dac(d) = &mut e.kind {
                            let mut bv = [0.0; 12];
                            for k in 0..d.bits as usize {
                                bv[k] = Self::volt(&xk, d.bit_pins[k]);
                            }
                            let sig = d.sig_src.and_then(|i| adc_sig.get(i).copied().flatten()).or(d.ext_sig);
                            d.decode(sig, &bv[..d.bits as usize], Self::volt(&xk, d.vref_n));
                        }
                    }
                }
                self.stamp(mode, t, &xk);

                // Chord-Newton on fast-converging transient polish iterations for larger systems:
                // reuse the cached LU factor via residual solve `J_old * dx = z_k - J(x_k) * x_k`,
                // falling back immediately to a fresh LU factorization if convergence stalls or
                // becomes non-finite. Kept off in DC mode so operating points converge quadratically
                // to machine precision for DC adjoints and finite-difference sensitivities.
                let try_chord = !is_dc
                    && self.nonlinear
                    && n >= 24
                    && it >= 2
                    && !prev_switched
                    && !any_limited
                    && prev_ratio < 0.25
                    && chord_steps < 4
                    && self.mat.has_factor();
                let mut used_chord = false;
                if try_chord {
                    ax.resize(n, 0.0);
                    dx.resize(n, 0.0);
                    self.mat.mul_vec_into(&xk, &mut ax);
                    for i in 0..n {
                        ax[i] = self.z[i] - ax[i];
                    }
                    if self.mat.solve_into(&ax, &mut dx).is_ok() {
                        let mut finite = true;
                        let mut chord_scaled = 0.0f64;
                        for i in 0..n {
                            let v = xk[i] + dx[i];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            xn[i] = v;
                            let sc = self.opts.abstol + self.opts.reltol * v.abs().max(xk[i].abs());
                            chord_scaled = chord_scaled.max(dx[i].abs() / sc);
                        }
                        if finite && (chord_scaled <= 1.0 || chord_scaled < 0.5 * prev_dx_scaled) {
                            used_chord = true;
                            chord_steps += 1;
                        }
                    }
                }
                if !used_chord {
                    chord_steps = 0;
                    self.solve_linear_into(&mut xn)?;
                }

                self.stats.iterations += 1;
                if xn.iter().any(|v| !v.is_finite()) {
                    return Err("non-finite circuit solution".into());
                }
                let changed = !frozen && self.update_states(&xn);
                flipped |= changed;
                prev_switched = changed;
                let mut dev = 0.0f64;
                let mut dx_scaled = 0.0f64;
                if self.nonlinear {
                    for (&a, &b) in xn.iter().zip(&xk) {
                        let sc = self.opts.abstol + self.opts.reltol * a.abs().max(b.abs());
                        let d = (a - b).abs();
                        dev = dev.max(d - sc);
                        dx_scaled = dx_scaled.max(d / sc);
                    }
                    prev_ratio = if prev_dx_scaled > 0.0 && prev_dx_scaled.is_finite() {
                        dx_scaled / prev_dx_scaled
                    } else {
                        f64::INFINITY
                    };
                    prev_dx_scaled = dx_scaled;
                }
                std::mem::swap(&mut xk, &mut xn);
                if !changed && dev <= 0.0 {
                    converged = true;
                    break;
                }
            }
            Ok(())
        })();

        if let Err(e) = loop_res {
            self.xk_buf = xk;
            self.xn_buf = xn;
            self.ax_buf = ax;
            self.dx_buf = dx;
            return Err(e);
        }

        std::mem::swap(&mut self.x, &mut xk);
        self.xk_buf = xk;
        self.xn_buf = xn;
        self.ax_buf = ax;
        self.dx_buf = dx;

        // Keep nonlinear device operating points synced with the final x
        if self.nonlinear {
            for e in self.elems.iter_mut() {
                let b = nn - 1 + e.br;
                match &mut e.kind {
                    Kind::Diode { a, k, is, nvt, vd, id } => {
                        let v = Self::volt(&self.x, *a) - Self::volt(&self.x, *k);
                        *vd = v;
                        *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                    }
                    Kind::Mosfet(m) => {
                        let v = [
                            Self::volt(&self.x, m.nodes[0]),
                            Self::volt(&self.x, m.nodes[1]),
                            Self::volt(&self.x, m.nodes[2]),
                            Self::volt(&self.x, m.nodes[3]),
                        ];
                        m.sync_voltages_tol(v, bypass_rel, bypass_abs);
                    }
                    Kind::Bjt(bj) => {
                        let v = [
                            Self::volt(&self.x, bj.int_nodes[0]),
                            Self::volt(&self.x, bj.int_nodes[1]),
                            Self::volt(&self.x, bj.int_nodes[2]),
                        ];
                        bj.sync_voltages_intrinsic(v);
                    }
                    Kind::Shockley(s) => {
                        let v_ak = Self::volt(&self.x, s.a) - Self::volt(&self.x, s.k);
                        s.update_newton(v_ak, cf_opt);
                    }
                    Kind::OpAmp(o) => {
                        let v_nodes = [
                            Self::volt(&self.x, o.inp),
                            Self::volt(&self.x, o.inm),
                            Self::volt(&self.x, o.out),
                            Self::volt(&self.x, o.vdd),
                            Self::volt(&self.x, o.vss),
                        ];
                        let v1 = self.x.get(b).copied().unwrap_or(0.0);
                        o.update_newton(v_nodes, v1);
                    }
                    Kind::SatInd(s) => {
                        let i_tr = self.x.get(b).copied().unwrap_or(0.0);
                        s.update_newton(i_tr);
                    }
                    Kind::Solenoid(s) => {
                        let i_tr = self.x.get(b).copied().unwrap_or(0.0);
                        s.update_newton(i_tr, is_dc);
                    }
                    _ => {}
                }
            }
        }
        Ok((flipped, converged))
    }

    /// Resolves nonlinear devices and switch states for the step at time `t`. With `frozen` the switch
    /// states are kept: the caller watches the switching margins.
    /// Returns true if the iteration changed a switch state.
    fn solve_step(&mut self, mode: Mode, t: f64, frozen: bool) -> Result<bool, String> {
        let (flipped, converged) = self.solve_step_core(mode, t, frozen)?;
        if !converged {
            self.stats.unconverged += 1;
        }
        Ok(flipped)
    }

    /// Re-evaluates the on / off states of switches, diodes, comparators, and Schmitt triggers for the trial solution; true if any changed.
    fn update_states(&mut self, x: &[f64]) -> bool {
        let mut changed = false;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    // gate
                    let g = match s.gate {
                        Gate::Off => false,
                        Gate::Driven(_) => s.gate_on,
                        Gate::Pin { g, th } => Self::volt(x, g) - Self::volt(x, s.s) > th,
                    };
                    if g != s.gate_on {
                        s.gate_on = g;
                        changed = true;
                    }
                    // transistor branch of an IGBT: conducts while the current is positive
                    if s.spec.kind == SwitchKind::Igbt {
                        let on = if !s.gate_on {
                            false
                        } else if s.tr_on {
                            (v - s.v_ce0) / s.r_ce >= -1e-9
                        } else {
                            v > s.v_ce0 + 1e-9
                        };
                        if on != s.tr_on {
                            s.tr_on = on;
                            changed = true;
                        }
                    }
                    // diode: anode = source, cathode = drain
                    if s.spec.diode.is_some() {
                        let vd = -v;
                        let on = if s.d_on { (vd - s.vf) / s.rd >= -1e-9 } else { vd > s.vf + 1e-9 };
                        if on != s.d_on {
                            s.d_on = on;
                            changed = true;
                        }
                    }
                }
                Kind::Comparator(c) => {
                    if c.update_state(Self::volt(x, c.inp), Self::volt(x, c.inm)) {
                        changed = true;
                    }
                }
                Kind::Schmitt(s) => {
                    if s.update_state(Self::volt(x, s.in_pin), Self::volt(x, s.vdd), Self::volt(x, s.vss)) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        changed
    }

    // ------------------------------------------------------------------------------ time stepping

    /// Tolerance for comparing a time with a controller sampling instant. `next_break` and `run_controllers` must
    /// use the same one: a sampling instant that `next_break` treats as already reached (within the tolerance of
    /// the step start) has to be executed by `run_controllers` at that step, otherwise the sample is skipped by a
    /// whole step, or a step is shortened to an instant that is then not recognized.
    fn time_tol(&self) -> f64 {
        1e-6 * self.h_sub
    }

    fn run_controllers(&mut self, t: f64) {
        let tol = self.time_tol();
        for ci in 0..self.ctrls.len() {
            if t >= self.ctrls[ci].next_t - tol {
                let ctrl_dc = self.ctrls[ci].dc;
                let vdc = Self::volt(&self.x, ctrl_dc.0) - Self::volt(&self.x, ctrl_dc.1);
                let mut m = Meas { vdc, ..Default::default() };
                // grid-connected / DAB controllers: sensed AC voltages, a second DC link and the converter leg currents
                if let Some(s) = self.ctrls[ci].sense {
                    let vn = Self::volt(&self.x, s[3]);
                    m.vabc = [Self::volt(&self.x, s[0]) - vn, Self::volt(&self.x, s[1]) - vn, Self::volt(&self.x, s[2]) - vn];
                }
                let aux = self.ctrls[ci].aux;
                m.v1 = Self::volt(&self.x, aux.0) - Self::volt(&self.x, aux.1);
                if matches!(self.ctrls[ci].kind, CtrlKind::Afe(_)) {
                    for (k, le) in self.ctrls[ci].leg_elems.iter().take(3).enumerate() {
                        // current from the grid into the converter = minus the current out of the leg
                        m.iabc[k] = -self.leg_out_current(le[0], le[1]);
                    }
                }
                if let Some(mi) = self.ctrls[ci].machine {
                    match &self.elems[mi].kind {
                        Kind::Pmsm(p) => {
                            let (i, th, w) = p.meas();
                            m.iabc = i;
                            m.th_e = th;
                            m.omega_m = w;
                        }
                        Kind::Im(p) => {
                            m.iabc = p.iabc;
                            m.th_e = p.th_e;
                            m.omega_m = p.mech.omega;
                        }
                        Kind::Dcm(p) => {
                            m.i_dc = p.i;
                            m.omega_m = p.mech.omega;
                        }
                        _ => {}
                    }
                }
                let ts = self.ctrls[ci].ts;
                let modulation = self.ctrls[ci].modulation;
                let legs = self.ctrls[ci].legs.clone();
                let vdc_used = if m.vdc > 1.0 { m.vdc } else { 1.0 };
                match &mut self.ctrls[ci].kind {
                    CtrlKind::Foc(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Vhz(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Afe(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Dab(f) => {
                        let d = f.sample(t, ts, &m);
                        // the secondary bridge lags the primary one by D half periods
                        for l in legs.iter() {
                            self.legs[*l].phase_cmd = self.legs[*l].phase_off - 0.5 * d;
                        }
                    }
                    CtrlKind::Dc(f) => {
                        let u = f.sample(t, ts, &m);
                        let d = hbridge_duties(u, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                }
                let _ = vdc_used;
                let c = &mut self.ctrls[ci];
                let ts = c.ts.max(1e-12);
                c.next_t += ts;
                while c.next_t <= t + tol {
                    c.next_t += ts;
                }
            }
        }
    }

    /// Duty ratios of legs driven by a time function or mirrored from another leg.
    fn refresh_duties(&mut self, t: f64) {
        for l in self.legs.iter_mut() {
            if let Some(f) = &l.duty_fn {
                l.duty = f.eval(t);
            }
            // phase-shift operation: the carrier phase follows the shift function [deg of the switching period]
            if let Some(f) = &l.phase_fn {
                l.phase_cmd = l.phase_off - f.eval(t) / 360.0;
            }
        }
        for k in 0..self.legs.len() {
            if let Some(m) = self.legs[k].mirror {
                self.legs[k].duty = 1.0 - self.legs[m].duty;
            }
        }
    }

    /// Current flowing out of a converter leg into its output node (switching legs: high-side minus low-side device current).
    fn leg_out_current(&self, hi: usize, lo: usize) -> f64 {
        match &self.elems[hi].kind {
            Kind::Sw(h) => {
                let l = match self.elems.get(lo).map(|e| &e.kind) {
                    Some(Kind::Sw(l)) => l.i_tr - l.i_d,
                    _ => 0.0,
                };
                (h.i_tr - h.i_d) - l
            }
            Kind::AvgLeg { .. } => -self.x.get(self.n_nodes - 1 + self.elems[hi].br).copied().unwrap_or(0.0),
            _ => 0.0,
        }
    }

    /// Sets the duty of the averaged legs to its value at time `t`: open-loop duties (time function, mirror) follow `t`,
    /// a held controller output is unchanged. Used for the stages of a composite step, which end at different times.
    fn set_avg_duties(&mut self, t: f64) {
        let d: Vec<f64> = (0..self.legs.len()).map(|k| self.leg_duty(k, t)).collect();
        for e in self.elems.iter_mut() {
            if let Kind::AvgLeg { leg, duty, .. } = &mut e.kind {
                *duty = d[*leg];
            }
        }
    }

    /// Duty ratio of leg `k` at time `t` (time function, mirror of another leg, or the held controller output).
    fn leg_duty(&self, k: usize, t: f64) -> f64 {
        let l = &self.legs[k];
        if let Some(f) = &l.duty_fn {
            f.eval(t)
        } else if let Some(m) = l.mirror {
            1.0 - self.leg_duty(m, t)
        } else {
            l.duty
        }
    }

    /// Earliest breakpoint in (t0, t_lim] (or `t_lim`): controller sampling instants and, when switching
    /// instants are located, PWM edges, dead-time expiries and the edges of sources.
    fn next_break(&self, t0: f64, t_lim: f64) -> f64 {
        let mut tb = t_lim;
        let tol = self.time_tol();
        for c in &self.ctrls {
            if c.next_t > t0 + tol && c.next_t < tb {
                tb = c.next_t;
            }
        }
        if !self.opts.locate_events {
            return tb;
        }
        for &k in &self.edge_legs {
            let l = &self.legs[k];
            if let Some(te) = pwm_next_edge(l.carrier, l.fsw, l.phase, &|t| self.leg_duty(k, t), t0, tb) && te > t0 + tol && te < tb {
                tb = te;
            }
            if let Some(te) = l.dead_end(t0)
                && te > t0 + tol && te < tb {
                    tb = te;
                }
            // If a PWM command edge occurs right at t0, `pre_step` will initiate a dead-time
            // interval `[t0, t0 + l.dead]`; schedule its expiry so steps larger than `l.dead`
            // still land exactly at the dead-time turn-on instant.
            if l.dead > 0.0 {
                let tiny = (1e-9 / l.fsw).min(0.25 * l.dead);
                let t_probe = t0 + tiny;
                let cmd_now = l.cmd_at(self.leg_duty(k, t_probe), t_probe);
                if let Some(te) = l.pending_dead_end(cmd_now, t0)
                    && te > t0 + tol && te < tb
                {
                    tb = te;
                }
            }
        }
        for e in &self.elems {
            match &e.kind {
                Kind::V(s) | Kind::I(s) => {
                    if let Some(te) = s.wave.next_break(t0, tb) && te > t0 + tol && te < tb {
                        tb = te;
                    }
                }
                Kind::Clock(c) => {
                    if let Some(te) = c.next_break(t0, tb) && te > t0 + tol && te < tb {
                        tb = te;
                    }
                }
                Kind::Pattern(p) => {
                    if let Some(te) = p.next_break(t0, tb) && te > t0 + tol && te < tb {
                        tb = te;
                    }
                }
                Kind::Adc(a) => {
                    if a.ts > 0.0 && a.next_sample_t > t0 + tol && a.next_sample_t < tb {
                        tb = a.next_sample_t;
                    }
                }
                Kind::Comparator(c) => {
                    if let Some(te) = c.next_break(t0, tol, tb) {
                        tb = te;
                    }
                }
                _ => {}
            }
        }
        tb
    }

    /// Gate commands, averaged duties and source jumps of the step from `t0` to `t0 + h`. Gates are taken at
    /// the middle of the step when switching instants are located (no edge lies inside the step), else at its end.
    fn pre_step(&mut self, t0: f64, h: f64) {
        let locate = self.opts.locate_events;
        let t1 = t0 + h;
        self.refresh_duties(t1);
        let (t_eval, t_mark) = if locate { (t0 + 0.5 * h, t0) } else { (t1, t1) };
        let mut changed = false;
        for k in 0..self.legs.len() {
            let duty = self.leg_duty(k, t_eval);
            let cmd = self.legs[k].cmd_at(duty, t_eval);
            let l = &mut self.legs[k];
            if l.apply(cmd, t_mark) {
                changed = true;
            }
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        let gates = &self.gates;
        let legs = &self.legs;
        let mut jump = false;
        let mut held = false;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => {
                    // a controller output is held over its sampling period (zero-order hold): its change is a jump of
                    // the leg voltage, so the step restarts with the derivatives of the new voltage (otherwise the
                    // trapezoidal stage integrates it as a ramp from the old value and the plant receives a volt-second
                    // error of ½·γ·h·Δv per sample)
                    let l = &legs[*leg];
                    if l.duty_fn.is_none() && l.mirror.is_none() && (l.duty - *duty).abs() > 1e-12 {
                        held = true;
                    }
                    *duty = l.duty;
                }
                Kind::V(s) | Kind::I(s) => {
                    if s.wave.has_edges() {
                        let tv = if locate { t0 + 1e-6 * h } else { t1 };
                        let v = s.wave.eval(tv);
                        let span = match &s.wave {
                            Waveform::Pulse { v1, v2, .. } => (v2 - v1).abs(),
                            Waveform::Pwm { lo, hi, .. } => (hi - lo).abs(),
                            _ => v.abs().max(s.last.abs()),
                        };
                        if (v - s.last).abs() > 0.05 * span {
                            jump = true;
                        }
                    }
                }
                Kind::Comparator(c) => {
                    if c.update_open_drain(h) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if changed || jump {
            self.restart = true;
        } else if held && !self.restart {
            self.restart = true;
            self.quiet_restart = true;
        }
    }

    /// Normalized word `sig_out` of every ADC by element index (`None` for other elements), read by DACs
    /// whose `sig_in` is wired to an ADC. Empty when no DAC uses the signal path.
    fn adc_signals(&self) -> Vec<Option<f64>> {
        if !self.elems.iter().any(|e| matches!(&e.kind, Kind::Dac(d) if d.sig_src.is_some())) {
            return vec![];
        }
        self.elems.iter().map(|e| if let Kind::Adc(a) = &e.kind { Some(a.sig_out) } else { None }).collect()
    }

    /// Source values of a stage ending at `t_src` (edges: the value just before the end), machine companions,
    /// behavioral logic delays, and solenoid stroke predictions.
    fn prepare_stage(&mut self, t0: f64, h: f64, t_src: f64, cf: Coef) -> Result<(), String> {
        let edge = self.opts.locate_events;
        let adc_sig = self.adc_signals();
        let x = &self.x;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::V(s) | Kind::I(s) => {
                    let tv = if s.wave.has_edges() { if edge { t_src - 1e-6 * h } else { self.t_step_end } } else { t_src };
                    s.last = s.wave.eval(tv);
                }
                Kind::Pmsm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.prepare(m, t0, h, cf);
                    } else {
                        m.prepare(t0, h, cf);
                    }
                }
                Kind::Im(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    m.prepare(t0, h, cf);
                }
                Kind::Dcm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                }
                Kind::Solenoid(s) => {
                    if s.mech.ext && (!s.mech.ext_w0.is_finite() || !s.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    s.prepare(t0, h, cf);
                }
                Kind::Comparator(c) => c.prepare_step(h),
                Kind::Schmitt(s) => s.prepare_step(h),
                Kind::Gate(g) => {
                    let v_in = [
                        Self::volt(x, g.inputs[0]),
                        Self::volt(x, g.inputs[1]),
                        Self::volt(x, g.inputs[2]),
                        Self::volt(x, g.inputs[3]),
                    ];
                    g.prepare_step(v_in, Self::volt(x, g.en), Self::volt(x, g.vdd), Self::volt(x, g.vss), h);
                }
                Kind::Dff(d) => d.prepare_step(h),
                Kind::DLatch(l) => {
                    l.prepare_step(
                        Self::volt(x, l.d),
                        Self::volt(x, l.en),
                        Self::volt(x, l.rst),
                        Self::volt(x, l.vdd),
                        Self::volt(x, l.vss),
                        h,
                    );
                }
                Kind::Adc(a) => a.prepare_step(h),
                Kind::Dac(d) => {
                    let mut bv = [0.0; 12];
                    for k in 0..d.bits as usize {
                        bv[k] = Self::volt(x, d.bit_pins[k]);
                    }
                    let sig = d.sig_src.and_then(|i| adc_sig.get(i).copied().flatten()).or(d.ext_sig);
                    d.decode(sig, &bv[..d.bits as usize], Self::volt(x, d.vref_n));
                    d.prepare_step(h);
                }
                Kind::LossSum { dcp, dcn, tau_sw, e_sw_pool, g_sw, .. } => {
                    let v_dc = (Self::volt(x, *dcp) - Self::volt(x, *dcn)).abs();
                    if *e_sw_pool > 1e-18 && v_dc > 1.0 && h > 0.0 && *tau_sw > 0.0 {
                        let frac = 1.0 - (-h / *tau_sw).exp();
                        let p_target = (*e_sw_pool * frac) / h;
                        *g_sw = (p_target / (v_dc * v_dc)).min(1.0 / R_MIN);
                    } else {
                        *g_sw = 0.0;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// One solved and committed stage of length `h` from `t0` (sources evaluated at `t_src`).
    /// Returns `(flipped, converged)`.
    fn run_stage(&mut self, cf: Coef, h: f64, t0: f64, t_src: f64, frozen: bool) -> Result<(bool, bool), String> {
        self.t = t0;
        self.prepare_stage(t0, h, t_src, cf)?;
        let (flipped, converged) = self.solve_step_core(Mode::Tran { h, cf }, t0 + h, frozen)?;
        if !converged && self.opts.step_halving {
            return Ok((flipped, false));
        }
        self.stage_frozen = frozen;
        self.commit(h, cf);
        self.h_last = h;
        if flipped {
            self.restart = true;
        }
        if self.opts.adaptive {
            self.shift_slots();
        }
        Ok((flipped, converged))
    }

    /// Consistent initialization at the start of a step after a switching event: the circuit is solved once
    /// with the dynamic states frozen (a tiny backward-Euler step) in the new topology, which gives the state
    /// derivatives (capacitor currents, inductor voltages, machine terminal voltages) the trapezoidal stage needs.
    /// Returns `Ok(true)` if any capacitive / semiconductor charge state jumped impulsively over the `eps` step
    /// (signaling the caller to use L-stable backward Euler instead of trapezoidal `b1 = -1` ringing).
    fn refresh_derivs(&mut self, t0: f64, h: f64) -> Result<bool, String> {
        let eps = (1e-3 * h).max(1e-18);
        let cf = Coef::be(eps);
        let nn = self.n_nodes;
        let locate = self.opts.locate_events;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::V(s) | Kind::I(s) => s.last = s.wave.eval(if locate { if s.wave.has_edges() { t0 + 1e-6 * h } else { t0 } } else { t0 + h }),
                Kind::Pmsm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.prepare(m, t0, eps, cf);
                    } else {
                        m.prepare(t0, eps, cf);
                    }
                }
                Kind::Im(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    m.prepare(t0, eps, cf);
                }
                Kind::Dcm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                }
                Kind::Solenoid(s) => {
                    if s.mech.ext && (!s.mech.ext_w0.is_finite() || !s.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    s.prepare(t0, eps, cf);
                }
                _ => {}
            }
        }
        self.t = t0;
        self.lu_tol = 1e-28;
        let solved = self.solve_step(Mode::Tran { h: eps, cf }, t0 + eps, false);
        self.lu_tol = 1e-18;
        solved?;
        let x: &[f64] = &self.x;
        let mut impulsive = false;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, c, v0, i0, .. } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    if (v - *v0).abs() > 0.05 * (1.0 + v.abs().max(v0.abs())) {
                        impulsive = true;
                    }
                    *i0 = *c * cf.a0 * (v - *v0);
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let cur = x[nn - 1 + br + w];
                        let v = Self::volt(x, l.p[w]) - Self::volt(x, l.n[w]);
                        l.vl0[w] = v - l.r[w].max(R_MIN) * cur;
                    }
                }
                Kind::Dcm(m) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    m.vl = v - m.ra * cur - m.k * m.mech.predict(t0, eps);
                }
                Kind::Pmsm(m) => m.set_terminal_voltage([Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])]),
                Kind::Im(m) => m.set_terminal_voltage([Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])]),
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(x, m.nodes[0]),
                        Self::volt(x, m.nodes[1]),
                        Self::volt(x, m.nodes[2]),
                        Self::volt(x, m.nodes[3]),
                    ];
                    let q_old = m.q0;
                    m.refresh_derivs(v, cf);
                    for k in 0..4 {
                        if (m.eval.q[k] - q_old[k]).abs() > 0.05 * (1e-13 + m.eval.q[k].abs().max(q_old[k].abs())) {
                            impulsive = true;
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let v = [
                        Self::volt(x, bj.int_nodes[0]),
                        Self::volt(x, bj.int_nodes[1]),
                        Self::volt(x, bj.int_nodes[2]),
                    ];
                    let q_old = bj.q0;
                    bj.refresh_derivs(v, cf);
                    for k in 0..3 {
                        if (bj.eval.q[k] - q_old[k]).abs() > 0.05 * (1e-13 + bj.eval.q[k].abs().max(q_old[k].abs())) {
                            impulsive = true;
                        }
                    }
                }
                Kind::Shockley(s) => {
                    let q_old = s.q0;
                    s.refresh_derivs(Self::volt(x, s.a) - Self::volt(x, s.k), cf);
                    if (s.q_d - q_old).abs() > 0.05 * (1e-13 + s.q_d.abs().max(q_old.abs())) {
                        impulsive = true;
                    }
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.refresh_derivs(cur, v);
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.refresh_derivs(cur, v);
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(x, o.inp),
                        Self::volt(x, o.inm),
                        Self::volt(x, o.out),
                        Self::volt(x, o.vdd),
                        Self::volt(x, o.vss),
                    ];
                    o.refresh_derivs(v_nodes, x[nn - 1 + br], cf);
                }
                // quantities integrated by the trapezoidal rule start from their value in the new topology
                // (meters do NOT take the artificial eps = 1e-3·h impulse sample — `meter_restart` makes
                // `commit` integrate the first post-restart stage with its right-endpoint value instead)
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    let (i_tr, i_d) = s.currents(v);
                    s.p_cond = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                }
                _ => {}
            }
        }
        self.meter_restart = true;
        if self.opts.adaptive {
            let mut cur = std::mem::take(&mut self.sl_cur);
            self.slots(&mut cur);
            self.sl_cur = cur;
            self.prev_valid = false;
        }
        Ok(impulsive)
    }

    // ---- state variables for the error control

    /// (value, derivative) of the dynamic state variables: capacitor voltages, inductor and armature currents.
    fn slots(&self, out: &mut Vec<(f64, f64)>) {
        out.clear();
        for e in &self.elems {
            match &e.kind {
                Kind::C { c, v0, i0, .. } => out.push((*v0, *i0 / c.max(1e-30))),
                Kind::Ind(l) => {
                    if l.nw == 1 {
                        out.push((l.i0[0], l.vl0[0] / l.l[0][0].max(1e-30)));
                    } else {
                        let det = (l.l[0][0] * l.l[1][1] - l.l[0][1] * l.l[1][0]).max(1e-60);
                        out.push((l.i0[0], (l.l[1][1] * l.vl0[0] - l.l[0][1] * l.vl0[1]) / det));
                        out.push((l.i0[1], (l.l[0][0] * l.vl0[1] - l.l[1][0] * l.vl0[0]) / det));
                    }
                }
                Kind::Dcm(m) => out.push((m.i, m.vl / m.la.max(1e-30))),
                // PMSM: dq flux linkages, dψd/dt = −R·id + ωe ψq + vd, dψq/dt = −R·iq − ωe ψd + vq
                Kind::Pmsm(m) => {
                    let we = m.pp * m.mech.omega;
                    let [pd, pq] = m.psi;
                    if e.pmsm_lut.is_some() {
                        out.push((pd, -m.rs * m.idq[0] + we * pq + m.vdq[0]));
                        out.push((pq, -m.rs * m.idq[1] - we * pd + m.vdq[1]));
                    } else {
                        let (rd, rq) = (m.rs / m.ld.max(1e-30), m.rs / m.lq.max(1e-30));
                        out.push((pd, -rd * pd + we * pq + m.vdq[0] + rd * m.psif));
                        out.push((pq, -we * pd - rq * pq + m.vdq[1]));
                    }
                }
                // induction machine: stator and rotor flux linkages (alpha, beta), see `Im::prepare`
                Kind::Im(m) => {
                    let we = m.pp * m.mech.omega;
                    let (a, b, c) = (m.rs / m.lsgm.max(1e-30), m.rr / m.lsgm.max(1e-30), m.rr / m.lm.max(1e-30));
                    let x = m.x;
                    let d = [x[0] - x[2], x[1] - x[3]];
                    out.push((x[0], m.vab[0] - a * d[0]));
                    out.push((x[1], m.vab[1] - a * d[1]));
                    out.push((x[2], b * d[0] - c * x[2] - we * x[3]));
                    out.push((x[3], b * d[1] - c * x[3] + we * x[2]));
                }
                // battery polarization voltages: dv/dt = (R·i − v)/(R·C)
                Kind::Batt(b) => {
                    for k in &b.rc {
                        out.push((k.v, (k.r * b.i - k.v) / (k.r * k.c).max(1e-30)));
                    }
                }
                Kind::Mosfet(m) => out.extend_from_slice(&m.lte_slots()),
                Kind::Bjt(b) => out.extend_from_slice(&b.lte_slots()),
                Kind::Shockley(s) => out.push(s.lte_slot()),
                Kind::SatInd(s) => out.push(s.lte_slot()),
                Kind::Solenoid(s) => out.push(s.lte_slot()),
                Kind::OpAmp(o) => out.extend_from_slice(&o.lte_slots()),
                _ => {}
            }
        }
    }

    fn shift_slots(&mut self) {
        let mut new = Vec::with_capacity(self.sl_cur.len());
        self.slots(&mut new);
        self.sl_prev.clear();
        self.sl_prev.extend(self.sl_cur.iter().map(|s| s.1));
        self.sl_cur = new;
        self.prev_valid = true;
    }

    /// Normalized local truncation error estimate of the step of length `h` (≤ 1: accepted).
    /// `s0`: states at the start, `sg`: after the trapezoidal stage of a TR-BDF2 step, `fp`/`hp`: derivatives at
    /// the point before the start and the length of the step before.
    fn lte_norm(&self, s0: &[(f64, f64)], sg: Option<&[(f64, f64)]>, fp: &[f64], hp: f64, pv: bool, h: f64) -> f64 {
        let s1 = &self.sl_cur;
        let (rt, at) = (self.opts.lte_reltol, self.opts.lte_abstol);
        let mut worst = 0.0f64;
        for k in 0..s1.len().min(s0.len()) {
            let err = if let Some(sg) = sg {
                // Hosea–Shampine: LTE ≈ 2 C h D with D = f₀/γ − f_γ/(γ(1−γ)) + f₁/(1−γ) and C = (3γ² − 4γ + 2) / (12 (2 − γ))
                let d = s0[k].1 / GAMMA - sg[k].1 / (GAMMA * (1.0 - GAMMA)) + s1[k].1 / (1.0 - GAMMA);
                0.080_88 * h * d.abs()
            } else {
                match self.opts.method {
                    CircuitMethod::BackwardEuler => 0.5 * h * (s1[k].1 - s0[k].1).abs(),
                    m => {
                        if !pv || fp.len() != s1.len() || hp <= 0.0 {
                            return 0.0;
                        }
                        let dd2 = ((s1[k].1 - s0[k].1) / h - (s0[k].1 - fp[k]) / hp) / (h + hp);
                        // trapezoidal: h³ x‴ / 12, BDF2: 2 h³ x‴ / 9, with x‴ ≈ 2 f[t₋₁, t₀, t₁]
                        let c = if m == CircuitMethod::Trapezoidal { 1.0 / 6.0 } else { 4.0 / 9.0 };
                        c * h * h * h * dd2.abs()
                    }
                }
            };
            let slot_at = self.sl_abstol.get(k).copied().unwrap_or(at);
            let sc = slot_at + rt * s0[k].0.abs().max(s1[k].0.abs());
            worst = worst.max(err / sc);
        }
        worst
    }

    // ---- switching margins

    /// Margins of the switch states for the solution `x` (≥ 0: the state is consistent; the unit is amperes
    /// or volts depending on the quantity that decides). Layout follows `marg_idx`.
    fn margins(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for e in &self.elems {
            match &e.kind {
                Kind::Sw(s) => {
                    let (m, n) = Self::sw_margins(x, s);
                    out.extend_from_slice(&m[..n]);
                }
                Kind::Comparator(c) => out.push(c.margin(Self::volt(x, c.inp), Self::volt(x, c.inm))),
                Kind::Schmitt(s) => out.push(s.margin(Self::volt(x, s.in_pin), Self::volt(x, s.vdd), Self::volt(x, s.vss))),
                _ => {}
            }
        }
    }

    /// Margins of one switch (at most three: gate pin, IGBT channel, diode) and their number; the same
    /// criteria as [`Circuit::update_states`].
    fn sw_margins(x: &[f64], s: &Sw) -> ([f64; 3], usize) {
        let mut m = [0.0; 3];
        let mut n = 0;
        let v = Self::volt(x, s.d) - Self::volt(x, s.s);
        if let Gate::Pin { g, th } = s.gate {
            let vg = Self::volt(x, g) - Self::volt(x, s.s) - th;
            m[n] = if s.gate_on { vg } else { -vg };
            n += 1;
        }
        if s.spec.kind == SwitchKind::Igbt {
            m[n] = if !s.gate_on {
                f64::INFINITY
            } else if s.tr_on {
                (v - s.v_ce0) / s.r_ce + 1e-9
            } else {
                s.v_ce0 + 1e-9 - v
            };
            n += 1;
        }
        if s.spec.diode.is_some() {
            let vd = -v;
            m[n] = if s.d_on { (vd - s.vf) / s.rd + 1e-9 } else { s.vf + 1e-9 - vd };
            n += 1;
        }
        (m, n)
    }

    /// Switches the state behind margin `k`.
    fn flip(&mut self, k: usize) {
        let (i, what) = self.marg_idx[k];
        match &mut self.elems[i].kind {
            Kind::Sw(s) => match what {
                0 => s.gate_on = !s.gate_on,
                1 => s.tr_on = !s.tr_on,
                _ => s.d_on = !s.d_on,
            },
            Kind::Comparator(c) => c.high = !c.high,
            Kind::Schmitt(s) => s.input_high = !s.input_high,
            _ => {}
        }
    }

    // ---- stepping

    fn take_snapshot(&mut self, t0: f64) {
        let tol = self.time_tol();
        let sn = &mut self.snap;
        sn.t = self.t;
        sn.x.clone_from(&self.x);
        if sn.kinds.len() != self.elems.len() {
            sn.kinds.clear();
            sn.kinds.reserve(self.elems.len());
            for e in &mut self.elems {
                sn.kinds.push(ElemDynState::from_kind(&mut e.kind));
            }
        } else {
            for (dst, e) in sn.kinds.iter_mut().zip(&mut self.elems) {
                dst.capture(&mut e.kind);
            }
        }
        sn.pmsm_luts.clear();
        sn.pmsm_luts.extend(self.elems.iter().map(|e| e.pmsm_lut.as_deref().map(PmsmLutRuntime::snap)));
        sn.legs.clone_from(&self.legs);
        sn.gates.clone_from(&self.gates);
        sn.restart = self.restart;
        sn.meter_restart = self.meter_restart;
        sn.h_last = self.h_last;
        sn.sl_cur.clone_from(&self.sl_cur);
        sn.sl_prev.clone_from(&self.sl_prev);
        sn.prev_valid = self.prev_valid;
        let due = self.ctrls.iter().any(|c| t0 >= c.next_t - tol);
        sn.ctrls_valid = due;
        if due {
            sn.ctrls.clone_from(&self.ctrls);
        }
    }

    fn restore_snapshot(&mut self) {
        let sn = &self.snap;
        self.t = sn.t;
        self.x.clone_from(&sn.x);
        for (e, k) in self.elems.iter_mut().zip(&sn.kinds) {
            k.restore(&mut e.kind);
        }
        for (e, ls) in self.elems.iter_mut().zip(&sn.pmsm_luts) {
            if let (Some(lr), Some(s)) = (e.pmsm_lut.as_deref_mut(), *ls) {
                lr.restore(s);
            }
        }
        self.legs.clone_from(&sn.legs);
        self.gates.clone_from(&sn.gates);
        self.restart = sn.restart;
        self.meter_restart = sn.meter_restart;
        self.h_last = sn.h_last;
        self.sl_cur.clone_from(&sn.sl_cur);
        self.sl_prev.clone_from(&sn.sl_prev);
        self.prev_valid = sn.prev_valid;
        if sn.ctrls_valid {
            self.ctrls.clone_from(&sn.ctrls);
        }
    }

    /// Takes one accepted step of at most `h_want` that ends no later than `t_end`; returns its length.
    /// Steps rejected by the error control, shortened to land on a switching instant, or halved on Newton
    /// non-convergence are repeated cleanly from the step-start snapshot.
    fn step_once(&mut self, h_want: f64, t_end: f64) -> Result<f64, String> {
        let t0 = self.t;
        let rej = self.opts.adaptive || self.has_nat || (self.opts.step_halving && self.nonlinear);
        if rej {
            self.take_snapshot(t0);
        }
        let mut h_force: Option<f64> = None;
        let mut tries = 0;
        self.ev_tries = 0;
        self.unfrozen = false;
        let max_tries = if self.opts.step_halving { 32 } else { 24 };
        loop {
            match self.try_step(h_want, t_end, h_force, tries >= max_tries, tries > 0, rej)? {
                Out::Done(h) => return Ok(h),
                Out::Retry(h) => {
                    self.restore_snapshot();
                    self.stats.rejected += 1;
                    h_force = Some(h);
                    tries += 1;
                }
            }
        }
    }

    fn try_step(&mut self, h_want: f64, t_end: f64, h_force: Option<f64>, force: bool, rejected: bool, can_retry: bool) -> Result<Out, String> {
        let t0 = self.t;
        let locate = self.opts.locate_events;
        let adaptive = self.opts.adaptive;
        let method = self.opts.method;
        self.run_controllers(t0);
        self.refresh_duties(t0);
        for l in self.legs.iter_mut() {
            l.take_phase(t0);
        }
        // step length: the wanted step, locally refined inside active one-shot pulse ramps and
        // merged with the breakpoints and the end of the interval
        let rem = t_end - t0;
        let mut h = match h_force {
            Some(h) => h.min(rem),
            None => {
                let mut hw = h_want;
                if self.opts.step <= 0.0 && !self.oneshot_pulse_elems.is_empty() {
                    for &idx in &self.oneshot_pulse_elems {
                        if let Kind::V(s) | Kind::I(s) = &self.elems[idx].kind
                            && let Some(h_loc) = s.wave.local_step_hint(t0)
                        {
                            hw = hw.min(h_loc.max(MIN_CIRCUIT_STEP));
                        }
                    }
                }
                let tb = self.next_break(t0, t0 + (1.6 * hw).min(rem));
                let r = tb - t0;
                if r <= 1.0001 * hw {
                    r
                } else if r < 1.6 * hw {
                    0.5 * r
                } else {
                    hw
                }
            }
        };
        if (t_end - (t0 + h)).abs() < 1e-12 * h.max(MIN_CIRCUIT_STEP) {
            h = rem;
        }
        if h <= 0.0 || !h.is_finite() {
            return Err("the circuit time step collapsed".into());
        }
        let t1 = if h == rem { t_end } else { t0 + h };
        self.t_step_end = t1;
        self.quiet_restart = false;
        self.pre_step(t0, h);
        let restart_step = self.restart;
        let quiet = std::mem::take(&mut self.quiet_restart);
        self.restart = false;
        let can_halve = can_retry && self.opts.step_halving && !force && h > 2.0 * MIN_CIRCUIT_STEP;
        let mut be_step = std::mem::take(&mut self.be_retry);
        let mut impulsive = false;
        if restart_step {
            match self.refresh_derivs(t0, h) {
                Ok(imp) => {
                    impulsive = imp;
                    if imp {
                        be_step = true;
                    }
                }
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            }
        }
        let h_ev_min = (1e-3 * self.h_sub).max(1e-18);
        let mut frozen = locate && !force && self.has_nat && !self.unfrozen;
        let mut m_a: Vec<f64> = vec![];
        let mut m_b: Vec<f64> = vec![];
        if frozen {
            self.margins(&self.x, &mut m_a);
            // a state that is already wrong at the start of the step is a crossing at t0 that cannot be located
            // by shortening the step: iterate the states to consistency (stage solutions with the wrong state
            // would otherwise be committed, and `cross_time` ignores margins that start violated)
            if let Some(k) = m_a.iter().position(|m| *m < 0.0) {
                frozen = false;
                self.fall_back(k);
            }
        }
        let s0 = if adaptive { self.sl_cur.clone() } else { vec![] };
        let (fp, hp, pv) = if adaptive { (self.sl_prev.clone(), self.h_last, self.prev_valid) } else { (vec![], 0.0, false) };
        let comp = !be_step && match method {
            CircuitMethod::TrBdf2 => true,
            CircuitMethod::Trapezoidal | CircuitMethod::Bdf2 => restart_step || self.h_last <= 0.0,
            CircuitMethod::BackwardEuler => false,
        };
        let mut sg: Option<Vec<(f64, f64)>> = None;
        let mut t_a = t0;
        if comp {
            let h1 = GAMMA * h;
            let h2 = h - h1;
            let cf1 = Coef::tr(h1);
            let mut cf2 = Coef::bdf2(h2, h1);
            // For GAMMA = 2 - sqrt(2), TR Stage 1 and BDF2 Stage 2 have mathematically identical
            // Jacobian coefficient `a0 = 2 / (GAMMA * h)`; aligning `cf2.a0` removes 1-ULP rounding
            // drift so both stages share one cached LU factorization while keeping `a0 + a1 + a2 == 0`.
            cf2.a0 = cf1.a0;
            cf2.a1 = -(cf2.a0 + cf2.a2);
            // the averaged legs of an open-loop duty see the duty at the end of the stage
            self.set_avg_duties(t0 + h1);
            let (fl, conv) = match self.run_stage(cf1, h1, t0, t0 + h1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force {
                // a switch state changed inside the step (unlocated event): redo the step as a restart step
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
            if adaptive {
                sg = Some(self.sl_cur.clone());
            }
            if frozen {
                self.margins(&self.x, &mut m_b);
                if let Some(tc) = cross_time(&m_a, t0, &m_b, t0 + h1) {
                    match self.shorten(tc, t0, h, h_ev_min, false) {
                        Crossing::Shorten(hc) => return Ok(Out::Retry(hc)),
                        // cannot be located any finer: do not carry the wrong state into the second stage
                        Crossing::Resolve => {
                            let k = (0..m_b.len()).find(|k| m_b[*k] < 0.0).unwrap_or(0);
                            self.fall_back(k);
                            return Ok(Out::Retry(h));
                        }
                        Crossing::Keep => {}
                    }
                }
                std::mem::swap(&mut m_a, &mut m_b);
                t_a = t0 + h1;
            }
            self.set_avg_duties(t1);
            let (fl, conv) = match self.run_stage(cf2, h2, t0 + h1, t1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force {
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
        } else {
            let cf = match method {
                _ if be_step => Coef::be(h),
                CircuitMethod::BackwardEuler => Coef::be(h),
                CircuitMethod::Trapezoidal => Coef::tr(h),
                _ => Coef::bdf2(h, self.h_last),
            };
            let (fl, conv) = match self.run_stage(cf, h, t0, t1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force && !be_step && method != CircuitMethod::BackwardEuler {
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
        }
        self.t = t1;
        // switching margins at the end of the step: crossings shorten the step, small ones are switched
        let mut flips: Vec<usize> = vec![];
        if frozen {
            self.margins(&self.x, &mut m_b);
            if m_b.iter().any(|m| *m < 0.0) {
                if let Some(tc) = cross_time(&m_a, t_a, &m_b, t1) {
                    match self.shorten(tc, t0, h, h_ev_min, true) {
                        Crossing::Shorten(hc) => return Ok(Out::Retry(hc)),
                        // the end of the step is far behind the crossing: repeat with the states iterated to
                        // consistency instead of accepting the solution of the wrong state
                        Crossing::Resolve => {
                            let k = (0..m_b.len()).find(|k| m_b[*k] < 0.0).unwrap_or(0);
                            self.fall_back(k);
                            return Ok(Out::Retry(h));
                        }
                        Crossing::Keep => {}
                    }
                }
                flips = (0..m_b.len()).filter(|k| m_b[*k] < 0.0).collect();
            }
        }
        // error control
        let mut err = 0.0;
        if adaptive && !force && !impulsive {
            err = self.lte_norm(&s0, sg.as_deref(), &fp, hp, pv, h);
            if err > 1.0 && h > self.h_lo * (1.0 + 1e-9) {
                let pw = if comp || method != CircuitMethod::BackwardEuler { 3.0 } else { 2.0 };
                let fac = (0.9 * err.powf(-1.0 / pw)).clamp(0.2, 0.9);
                let h_base = if self.h_sub > 0.0 { self.h_sub } else { h_want.max(MIN_CIRCUIT_STEP) };
                let raw_hn = (h * fac).max(self.h_lo);
                self.h_try = quantize_step(raw_hn, h_base).clamp(self.h_lo, (0.9 * h).max(self.h_lo));
                return Ok(Out::Retry(self.h_try));
            }
        }
        if restart_step && !quiet {
            self.stats.events += 1;
        }
        if !flips.is_empty() {
            for k in flips {
                self.flip(k);
            }
            self.restart = true;
        }
        if adaptive {
            let pw = if comp || method != CircuitMethod::BackwardEuler { 3.0 } else { 2.0 };
            let cap = if !comp && method == CircuitMethod::Bdf2 { 2.0 } else { 4.0 };
            let mut fac = (0.9 * err.max(1e-10).powf(-1.0 / pw)).clamp(0.2, cap);
            if rejected {
                fac = fac.min(1.0);
            }
            // Hold the step size constant across smooth steps (0.8 <= fac <= 1.5) and quantize
            // changes onto a half-octave grid so `a0` reuses cached LU factorizations.
            let h_base = if self.h_sub > 0.0 { self.h_sub } else { h_want.max(MIN_CIRCUIT_STEP) };
            let mut hn = if fac > 1.5 || fac < 0.8 {
                let target = h * fac;
                if target >= self.h_hi {
                    self.h_hi
                } else {
                    quantize_step(target, h_base)
                }
            } else if rejected {
                h
            } else {
                h_want
            };
            if !rejected && h < h_want * 0.999 && fac >= 1.0 {
                hn = hn.max(h_want);
            }
            self.h_try = hn.clamp(self.h_lo, self.h_hi);
        }
        self.stats.steps += 1;
        Ok(Out::Done(h))
    }

    /// The rest of this step is taken with the switch states iterated to consistency (`unfrozen`), because the state
    /// behind margin `k` is wrong at the start or its crossing cannot be located. Counted once per step (the next
    /// step is again a frozen TR-BDF2 step) and per device for the run-log note.
    fn fall_back(&mut self, k: usize) {
        if !self.unfrozen {
            self.unfrozen = true;
            self.stats.fallbacks += 1;
            if let Some((i, _)) = self.marg_idx.get(k) {
                self.fallbacks[*i] += 1;
            }
        }
    }

    /// A crossing of a switching margin at `tc` inside a step of length `h` from `t0`: the step length to
    /// repeat the step with (landing just behind the crossing), keep the step (the crossing is at its end, or
    /// the step is already at the finest resolution) and set the switch there, or, when the shortenings
    /// (`EV_TRIES_MAX`) did not locate the crossing, repeat the step with the states iterated to consistency.
    fn shorten(&mut self, tc: f64, t0: f64, h: f64, h_ev_min: f64, at_end: bool) -> Crossing {
        let hc = ((tc - t0).max(0.0) * 1.002).max(h_ev_min);
        let near_end = at_end && (t0 + h - tc) <= 0.005 * h;
        if near_end || hc >= h * (1.0 - 1e-6) {
            Crossing::Keep
        } else if self.ev_tries >= EV_TRIES_MAX {
            Crossing::Resolve
        } else {
            self.ev_tries += 1;
            Crossing::Shorten(hc)
        }
    }

    /// One time step of length `h` (fixed step interface).
    pub fn step(&mut self, h: f64) -> Result<(), String> {
        let t_end = self.t + h;
        self.step_once(h, t_end)?;
        self.collect();
        Ok(())
    }

    /// Updates element histories from the accepted solution of the stage from `self.t` of length `h`
    /// (companion coefficients `cf`) and advances the time to the end of the stage.
    fn commit(&mut self, h: f64, cf: Coef) {
        let nn = self.n_nodes;
        let x: &[f64] = &self.x;
        let t1 = self.t + h;
        let t_amb = self.opts.t_amb;
        // Peak values only from solutions in which the states of the device and of the switches on its series junction
        // are consistent. A solution with a wrong state (a diode left off while forward biased) puts a wrong voltage
        // across the partner too (up to the link voltage on top of the physical one), while the other devices of the
        // circuit are not affected: a device that never settles does not disable the check of the rest.
        let mut bad = std::mem::take(&mut self.sw_bad);
        bad.clear();
        bad.resize(self.elems.len(), false);
        for (i, e) in self.elems.iter().enumerate() {
            if let Kind::Sw(s) = &e.kind {
                let (m, n) = Self::sw_margins(x, s);
                bad[i] = m[..n].iter().any(|v| !(*v >= 0.0));
            }
        }
        let partners = &self.partners;
        let stage_frozen = self.stage_frozen;
        let meter_restart = self.meter_restart;
        for (ei, e) in self.elems.iter_mut().enumerate() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, c, v0, vm, i0, i, .. } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    *i = *c * (cf.a0 * v + cf.a1 * *v0 + cf.a2 * *vm) + cf.b1 * *i0;
                    *vm = *v0;
                    *v0 = v;
                    *i0 = *i;
                }
                Kind::R { a, b, r, r0, heat: Some(hh) } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    let f = hh.step(v * v / r.max(R_MIN), h, t_amb);
                    *r = *r0 * f;
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let cur = x[nn - 1 + br + w];
                        let v = Self::volt(x, l.p[w]) - Self::volt(x, l.n[w]);
                        l.vl0[w] = v - l.r[w].max(R_MIN) * cur;
                        l.im[w] = l.i0[w];
                        l.i0[w] = cur;
                    }
                    if let Some(hh) = &mut l.heat {
                        let cur = x[nn - 1 + br];
                        let f = hh.step(l.r[0] * cur * cur, h, t_amb);
                        l.r[0] = l.r0[0] * f;
                    }
                }
                Kind::V(s) => {
                    // Energy delivered into the circuit: E = ∫ (-i_branch) · (v_p - v_n) dt [J].
                    // On the first stage after a restart/switching discontinuity (`meter_restart`), use the
                    // post-event right-endpoint power so pre-event topology power is never averaged into the new state.
                    let p_new = -x[nn - 1 + br] * (Self::volt(x, s.p) - Self::volt(x, s.n));
                    if meter_restart {
                        s.e_del += p_new * h;
                    } else {
                        s.e_del += 0.5 * (s.p_prev + p_new) * h;
                    }
                    s.p_prev = p_new;
                }
                Kind::I(s) => {
                    // Energy delivered into the circuit: E = ∫ i_src · (v_p - v_n) dt [J],
                    // using `s.last` (the exact current stamped for this stage).
                    let p_new = s.last * (Self::volt(x, s.p) - Self::volt(x, s.n));
                    if meter_restart {
                        s.e_del += p_new * h;
                    } else {
                        s.e_del += 0.5 * (s.p_prev + p_new) * h;
                    }
                    s.p_prev = p_new;
                }
                Kind::Diode { a, k: kk, is, nvt, vd, id } => {
                    *vd = Self::volt(x, *a) - Self::volt(x, *kk);
                    *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                }
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    let (i_tr, i_d) = s.currents(v);
                    // switching energies at the events of this step
                    let mut e_ev = 0.0;
                    let loss = s.spec.loss;
                    if s.has_tr() && s.gate_on && !s.prev_gate_on {
                        let en = loss.turn_on(i_tr, s.v_ds_prev, s.tj);
                        s.e_on += en;
                        e_ev += en;
                    }
                    if s.has_tr() && !s.gate_on && s.prev_gate_on {
                        let en = loss.turn_off(s.i_tr_prev, v, s.tj);
                        s.e_off += en;
                        e_ev += en;
                    }
                    if s.prev_d_on && !s.d_on && s.i_d_prev > 0.0 {
                        let en = loss.recovery(s.i_d_prev, v, s.tj);
                        s.e_rr += en;
                        e_ev += en;
                    }
                    let p_new = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                    // conduction loss integrated with the trapezoidal rule (the value at the start of the stage is p_cond);
                    // the same energy is handed to a thermal network wired to the heat interface
                    let e_c = 0.5 * (s.p_cond + p_new) * h;
                    s.e_cond += e_c;
                    s.p_cond = p_new;
                    s.v_ds_prev = v;
                    s.i_tr_prev = i_tr;
                    s.i_d_prev = i_d;
                    // a violated margin after a stage with iterated states is a state that did not settle (an event at the end
                    // of a frozen stage is the normal way a crossing is passed)
                    if bad[ei] && !stage_frozen {
                        s.n_unsettled += 1;
                    }
                    if !bad[ei] && !partners[ei].iter().any(|p| bad[*p]) {
                        s.v_peak = s.v_peak.max(v);
                        s.i_peak = s.i_peak.max(i_tr.abs()).max(i_d.abs());
                    }
                    s.v_ds = v;
                    s.i_tr = i_tr;
                    s.i_d = i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    // thermal network: Foster stages driven by the dissipated power
                    let th = s.spec.thermal;
                    let p_loss = s.p_cond + e_ev / h;
                    if s.ext_case {
                        // case on a thermal network: junction = case + Foster junction → case stages
                        s.e_step += e_c + e_ev;
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1)];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9)];
                        let mut sum = 0.0;
                        for j in 0..2 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p_loss * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (s.t_case + sum).min(500.0);
                    } else if th.r_jc > 0.0 || th.r_ca > 0.0 {
                        let p = p_loss;
                        // third stage: heat sink (large thermal mass, 1 s)
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1), th.r_ca];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9), 1.0];
                        let mut sum = 0.0;
                        for j in 0..3 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (t_amb + sum).min(500.0);
                    } else {
                        s.tj = t_amb;
                    }
                    s.tj_max = s.tj_max.max(s.tj);
                    s.refresh_params();
                }
                Kind::Pmsm(m) => {
                    let v = [Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])];
                    let p_loss = if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.commit(m, t1, h, v, cf)
                    } else {
                        m.commit(t1, h, v);
                        m.p_cu
                    };
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        m.rs = m.rs0 * hh.step(p_loss, h, t_amb);
                    }
                }
                Kind::Im(m) => {
                    let v = [Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])];
                    m.commit(t1, h, v);
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        let f = hh.step(m.p_cu, h, t_amb);
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    let vl = v - m.ra * cur - m.k * m.mech.predict(self.t, h);
                    m.commit(t1, h, v, cur, vl);
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        m.ra = m.ra0 * hh.step(m.p_cu, h, t_amb);
                    }
                }
                Kind::Batt(b) => {
                    let v = Self::volt(x, b.p) - Self::volt(x, b.n);
                    let q = b.commit(h, x[nn - 1 + br], v);
                    if let Some(hh) = &mut b.heat {
                        let f = hh.step(q / h.max(1e-300), h, t_amb);
                        b.set_r_factor(f);
                    }
                }
                Kind::Tec(m) => {
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    m.commit(h, x[nn - 1 + br], v);
                }
                Kind::Pv(c) => {
                    let v = Self::volt(x, c.p) - Self::volt(x, c.n);
                    c.commit(h, v, t_amb);
                }
                Kind::Voltmeter(m) => {
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    if meter_restart {
                        // right-endpoint rule on the first stage after a restart avoids mixing
                        // pre-event values or artificial refresh_derivs impulses into running RMS / mean
                        m.acc += v * h;
                        m.acc2 += v * v * h;
                    } else {
                        // trapezoidal accumulation (m.val: value at the start of the stage)
                        m.acc += 0.5 * (m.val + v) * h;
                        m.acc2 += 0.5 * (m.val * m.val + v * v) * h;
                    }
                    m.val = v;
                }
                Kind::Ammeter(m) => {
                    let cur = x[nn - 1 + br];
                    let pw = Self::volt(x, m.p) * cur;
                    if meter_restart {
                        m.acc += cur * h;
                        m.acc2 += cur * cur * h;
                        m.e += pw * h;
                    } else {
                        m.acc += 0.5 * (m.val + cur) * h;
                        m.acc2 += 0.5 * (m.val * m.val + cur * cur) * h;
                        m.e += 0.5 * (m.pw + pw) * h;
                    }
                    m.val = cur;
                    m.pw = pw;
                }
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(x, m.nodes[0]),
                        Self::volt(x, m.nodes[1]),
                        Self::volt(x, m.nodes[2]),
                        Self::volt(x, m.nodes[3]),
                    ];
                    m.commit(v, h, cf, t_amb);
                }
                Kind::Bjt(bj) => {
                    let v_int = [
                        Self::volt(x, bj.int_nodes[0]),
                        Self::volt(x, bj.int_nodes[1]),
                        Self::volt(x, bj.int_nodes[2]),
                    ];
                    let v_ext = [
                        Self::volt(x, bj.nodes[0]),
                        Self::volt(x, bj.nodes[1]),
                        Self::volt(x, bj.nodes[2]),
                    ];
                    bj.commit(v_int, v_ext, h, cf, t_amb);
                }
                Kind::Shockley(s) => {
                    s.commit(Self::volt(x, s.a) - Self::volt(x, s.k), h, cf, t_amb);
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(x, o.inp),
                        Self::volt(x, o.inm),
                        Self::volt(x, o.out),
                        Self::volt(x, o.vdd),
                        Self::volt(x, o.vss),
                    ];
                    o.commit(v_nodes, x[nn - 1 + br], h, cf, t_amb);
                }
                Kind::Comparator(c) => {
                    c.commit(
                        Self::volt(x, c.inp),
                        Self::volt(x, c.inm),
                        Self::volt(x, c.out),
                        Self::volt(x, c.vdd),
                        Self::volt(x, c.vss),
                        cf,
                    );
                }
                Kind::Schmitt(s) => {
                    s.commit(
                        Self::volt(x, s.in_pin),
                        Self::volt(x, s.out),
                        Self::volt(x, s.vdd),
                        Self::volt(x, s.vss),
                        cf,
                    );
                }
                Kind::Gate(g) => {
                    let v_in = [
                        Self::volt(x, g.inputs[0]),
                        Self::volt(x, g.inputs[1]),
                        Self::volt(x, g.inputs[2]),
                        Self::volt(x, g.inputs[3]),
                    ];
                    g.commit(
                        v_in,
                        Self::volt(x, g.en),
                        Self::volt(x, g.out),
                        Self::volt(x, g.vdd),
                        Self::volt(x, g.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::Dff(d) => {
                    d.commit(
                        t1,
                        [Self::volt(x, d.d), Self::volt(x, d.clk), Self::volt(x, d.rst), Self::volt(x, d.set)],
                        [Self::volt(x, d.q), Self::volt(x, d.qn)],
                        Self::volt(x, d.vdd),
                        Self::volt(x, d.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::DLatch(l) => {
                    l.commit(
                        [Self::volt(x, l.d), Self::volt(x, l.en), Self::volt(x, l.rst)],
                        [Self::volt(x, l.q), Self::volt(x, l.qn)],
                        Self::volt(x, l.vdd),
                        Self::volt(x, l.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::Adc(a) => {
                    a.commit(t1, Self::volt(x, a.in_pin), Self::volt(x, a.vref_n), Self::volt(x, a.clk), cf);
                }
                Kind::Dac(d) => {
                    d.commit(Self::volt(x, d.out), Self::volt(x, d.vref_n));
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    let v_pn = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.commit(cur, v_pn, h, cf, t_amb);
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    s.commit(t1, cur, h, cf, t_amb);
                }
                Kind::MagPort { p, n, i, v, .. } => {
                    *i = x[nn - 1 + br];
                    *v = Self::volt(x, *p) - Self::volt(x, *n);
                }
                _ => {}
            }
        }
        // Update converter switching-loss DC-bus sinks after all switches commit their event energies.
        for ei in 0..self.elems.len() {
            let update = if let Kind::LossSum { idx, dcp, dcn, g_sw, p_sw_prev, e_sw_prev, .. } = &self.elems[ei].kind {
                let v_dc = Self::volt(&self.x, *dcp) - Self::volt(&self.x, *dcn);
                let p_new = *g_sw * v_dc * v_dc;
                let e_drawn = if meter_restart { p_new * h } else { 0.5 * (*p_sw_prev + p_new) * h };
                let e_sw_now: f64 = idx
                    .iter()
                    .filter_map(|&k| if let Kind::Sw(s) = &self.elems[k].kind { Some(s.e_on + s.e_off + s.e_rr) } else { None })
                    .sum();
                let delta_e = (e_sw_now - *e_sw_prev).max(0.0);
                Some((p_new, e_drawn, e_sw_now, delta_e))
            } else {
                None
            };
            if let Some((p_new, e_drawn, e_sw_now, delta_e)) = update
                && let Kind::LossSum { e_sw_prev, e_sw_pool, p_sw_prev, .. } = &mut self.elems[ei].kind
            {
                *p_sw_prev = p_new;
                *e_sw_pool = (*e_sw_pool - e_drawn).max(0.0) + delta_e;
                *e_sw_prev = e_sw_now;
            }
        }
        self.sw_bad = bad;
        self.meter_restart = false;
        self.t = t1;
    }

    /// Refreshes the output vector from the element states.
    pub fn collect(&mut self) {
        let mut o = std::mem::take(&mut self.out);
        o.clear();
        let t = self.t;
        for e in &self.elems {
            if !e.emit {
                continue;
            }
            if let Kind::LossSum { idx, .. } = &e.kind {
                let tt = t.max(1e-12);
                let (mut cond, mut sw, mut tmax) = (0.0, 0.0, self.opts.t_amb);
                for i in idx {
                    if let Kind::Sw(s) = &self.elems[*i].kind {
                        cond += s.e_cond;
                        sw += s.e_on + s.e_off + s.e_rr;
                        tmax = f64::max(tmax, s.tj_max);
                    }
                }
                o.extend([cond / tt, sw / tt, (cond + sw) / tt, tmax]);
                continue;
            }
            emit(e, &self.x, self.n_nodes, t, &mut |_, _, v| o.push(v));
        }
        for c in self.ctrls.iter_mut() {
            let l = *c.kind.limits();
            match &c.kind {
                CtrlKind::Foc(f) => o.extend([f.w_ref, f.t_ref, f.idq_ref[0], f.idq_ref[1], f.idq[0], f.idq[1], f.vdq[0], f.vdq[1], l.m_idx, l.hold_v, l.hold_i, f.t_real, f.id_fw, l.hold_vf]),
                CtrlKind::Vhz(f) => o.extend([f.f, f.vpk, l.m_idx, l.hold_v, l.hold_vf]),
                CtrlKind::Dc(f) => o.extend([f.w_ref, f.i_ref, f.u, l.m_idx, l.hold_v, l.hold_i, l.hold_vf]),
                CtrlKind::Afe(f) => o.extend([f.vdc_r, f.idq_ref[0], f.idq_ref[1], f.idq[0], f.idq[1], f.vdq[0], f.vdq[1], f.edq[0], f.f_pll, f.p, f.q, l.m_idx, l.hold_v, l.hold_i, l.hold_vf]),
                CtrlKind::Dab(f) => o.extend([f.v_r, f.v2, f.v1, f.i_cmd, f.d * 180.0, l.hold_v, l.hold_i, l.hold_vf]),
            }
            // max-hold channels: a new interval starts at every refresh, unless the result recorder resets them
            // itself at its output instants (see `reset_holds`)
            if !self.hold_by_reader {
                c.kind.limits_mut().reset_hold();
            }
        }
        self.out = o;
        self.collect_dirty = false;
    }

    /// Marks [`Circuit::out`] stale so the next [`Circuit::ensure_collected`] recomputes it.
    #[inline]
    pub fn mark_outputs_dirty(&mut self) {
        self.collect_dirty = true;
    }

    /// Refreshes [`Circuit::out`] when a previous step deferred [`Circuit::collect`].
    #[inline]
    pub fn ensure_collected(&mut self) {
        if self.collect_dirty {
            self.collect();
        }
    }

    /// Returns `true` if [`Circuit::out`] is stale and needs [`Circuit::ensure_collected`].
    #[inline]
    pub fn is_collect_dirty(&self) -> bool {
        self.collect_dirty
    }

    /// Starts a new interval of the max-hold channels of the controllers ('voltage limited', 'current limited').
    /// Called by a result recorder right after it has read [`Circuit::out`] at an output instant: from then on the
    /// max-hold covers the whole output interval instead of one call of [`Circuit::advance`].
    pub fn reset_holds(&mut self) {
        self.hold_by_reader = true;
        for c in self.ctrls.iter_mut() {
            c.kind.limits_mut().reset_hold();
        }
    }

    /// Run-log notes on power devices whose blocking voltage or current exceeded the rating (`v_max`, `i_nom`) of the
    /// device: one line per device with the peak values reached in the run.
    pub fn rating_notes(&self) -> Vec<String> {
        let mut v = vec![];
        for e in &self.elems {
            if let Kind::Sw(s) = &e.kind {
                let (over_v, over_i) = (s.v_peak > s.spec.v_max, s.i_peak > s.spec.i_nom);
                if !over_v && !over_i {
                    continue;
                }
                let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
                let mut what = vec![];
                if over_v {
                    what.push(format!("blocking voltage {:.4} V exceeds the rating {:.4} V", s.v_peak, s.spec.v_max));
                }
                if over_i {
                    what.push(format!("current {:.4} A exceeds the rated current {:.4} A", s.i_peak, s.spec.i_nom));
                }
                v.push(format!("{name}: {} (peak values of the run; the device model does not fail, check the selection of the device)", what.join(", ")));
            }
        }
        v
    }

    /// Run-log notes on drives that were limited for a noticeable share of the run (more than 1 % of the time):
    /// the share limited by the voltage and by the current, and the largest unlimited voltage per limit; followed
    /// by the notes on exceeded device ratings.
    pub fn limit_notes(&self) -> Vec<String> {
        let mut v = vec![];
        for c in &self.ctrls {
            let l = c.kind.limits();
            if l.t_run <= 0.0 {
                continue;
            }
            let (sv, si) = (l.t_v / l.t_run, l.t_i / l.t_run);
            if sv <= 0.01 && si <= 0.01 {
                continue;
            }
            let what = match c.kind {
                CtrlKind::Dab(_) => "phase-shift limited",
                _ => "voltage limited",
            };
            v.push(format!(
                "{}: {what} for {:.1} % of the run (largest demand {:.2} × the limit), current limited for {:.1} %; see the channels 'voltage limited', 'voltage demand / limit' and 'current limited'",
                c.comp,
                100.0 * sv,
                l.peak_v,
                100.0 * si
            ));
        }
        v.extend(self.unchecked_notes());
        v.extend(self.rating_notes());
        v
    }

    /// Run-log notes on the cases where the switching logic left the standard path (not rating notes): steps that
    /// had to be repeated with the switch states iterated to consistency (first-order backward Euler instead of
    /// TR-BDF2) because a crossing of a switching margin could not be located, with the devices that caused them,
    /// and devices whose state did not settle in more than 1 % of the steps, whose peak values (and those of the
    /// switch in series with them) are not checked against the ratings while the state is inconsistent.
    pub fn unchecked_notes(&self) -> Vec<String> {
        let mut v = vec![];
        let name = |e: &Elem| if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
        let steps = self.stats.steps.max(1);
        if self.stats.fallbacks > 0 {
            let by: Vec<String> = self.elems.iter().zip(&self.fallbacks).filter(|(_, n)| **n > 0).map(|(e, n)| format!("{} ({n})", name(e))).collect();
            v.push(format!(
                "circuit: {} of {} steps ({:.3} %) were repeated with the switch states iterated to consistency (a first-order backward Euler step if a state changed) because a switching instant could not be located: {}",
                self.stats.fallbacks,
                steps,
                100.0 * self.stats.fallbacks as f64 / steps as f64,
                if by.is_empty() { "-".to_string() } else { by.join(", ") }
            ));
        }
        for e in &self.elems {
            if let Kind::Sw(s) = &e.kind
                && s.n_unsettled >= 5
                && s.n_unsettled as f64 > 0.01 * steps as f64
            {
                v.push(format!(
                    "{}: the switch state did not settle in {} stages of {} steps; its peak values and those of the switch in series with it are not checked against the ratings while it is inconsistent",
                    name(e),
                    s.n_unsettled,
                    steps
                ));
            }
        }
        v
    }

    /// Advances by exactly `dt`: fixed sub-steps of the automatic / configured step, or adaptive steps, that
    /// always land on the end of the interval, the controller sampling instants and (located) switching instants.
    ///
    /// When `collect_outputs` is `false`, skips [`Circuit::collect`] at the end of the interval and marks
    /// `collect_dirty = true`; call [`Circuit::ensure_collected`] before reading [`Circuit::out`].
    pub fn advance_ex(&mut self, dt: f64, collect_outputs: bool) -> Result<(), String> {
        let t_end = self.t + dt;
        let h0 = self.auto_step(dt);
        let n = ((dt / h0) - 1e-9).ceil().max(1.0);
        let h_fix = dt / n;
        self.h_sub = h_fix;
        let adaptive = self.opts.adaptive;
        // Default auto floor 1e-2 * h_fix gives 100x adaptive edge refinement while preventing
        // pathological step collapse (e.g. 1e-11 s on unresolved picofarad PCB parasitics);
        // an explicit user `h_min > 0` overrides this floor directly.
        self.h_lo = if self.opts.h_min > 0.0 { self.opts.h_min } else { 1e-2 * h_fix };
        self.h_hi = if self.opts.h_max > 0.0 { self.opts.h_max } else { 8.0 * h_fix };
        self.h_hi = self.h_hi.max(self.h_lo);
        if adaptive && self.h_try <= 0.0 {
            self.h_try = h_fix;
        }
        let eps = 1e-6 * h_fix.min(dt);
        while self.t < t_end - eps {
            let hw = if adaptive { self.h_try.clamp(self.h_lo, self.h_hi) } else { h_fix };
            self.step_once(hw, t_end).map_err(|e| format!("{e} (t = {:.6e} s)", self.t))?;
        }
        self.t = t_end;
        if collect_outputs {
            self.collect();
        } else {
            self.collect_dirty = true;
        }
        Ok(())
    }

    /// Advances by exactly `dt`: fixed sub-steps of the automatic / configured step, or adaptive steps, that
    /// always land on the end of the interval, the controller sampling instants and (located) switching instants.
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        self.advance_ex(dt, true)
    }

    /// Sets the nominal sub-step (reported step of the run summary).
    pub fn set_step(&mut self, h: f64) {
        self.h_sub = h;
    }

    /// Initial state: zero (with element initial conditions) or the DC operating point.
    pub fn init(&mut self) -> Result<(), String> {
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::C { ic, v0, vm, i0, .. } => {
                    *v0 = *ic;
                    *vm = *ic;
                    *i0 = 0.0;
                }
                Kind::Ind(l) => {
                    l.i0 = l.ic;
                    l.im = l.ic;
                    l.vl0 = [0.0; 2];
                }
                Kind::V(s) | Kind::I(s) => {
                    s.e_del = 0.0;
                    s.p_prev = 0.0;
                }
                Kind::Pmsm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::Im(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::Dcm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => {
                    *e_sw_prev = 0.0;
                    *e_sw_pool = 0.0;
                    *g_sw = 0.0;
                    *p_sw_prev = 0.0;
                }
                _ => {}
            }
        }
        // gate commands at t = 0
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            if let Kind::Sw(s) = &mut e.kind
                && let Gate::Driven(k) = s.gate {
                    s.gate_on = self.gates[k];
                    s.prev_gate_on = s.gate_on;
                }
            if let Kind::AvgLeg { leg, duty, .. } = &mut e.kind {
                *duty = self.legs[*leg].duty;
            }
        }
        if self.opts.dc_init {
            self.dc_op()?;
        }
        self.restart = true;
        self.h_last = 0.0;
        self.prev_valid = false;
        self.h_try = 0.0;
        if !self.opts.dc_init {
            // node voltages of the initial state (sources at t = 0, dynamic states held), so that the controllers sample
            // the real DC link and grid voltages at t = 0, before the first step is solved (otherwise they see 0 V and fall
            // back to a nominal value); the outputs at t = 0 are collected from this state too, so that pre-charged
            // capacitors and inductors (initial conditions) show their voltages and currents at the first output point
            let h_init = if self.opts.step > 0.0 {
                self.opts.step.min(1e-6)
            } else if self.h_sub > 0.0 {
                self.h_sub.min(1e-6)
            } else {
                1e-6
            };
            if let Ok(mut imp) = self.refresh_derivs(0.0, h_init) {
                let has_semi = self
                    .elems
                    .iter()
                    .any(|e| matches!(e.kind, Kind::Mosfet(_) | Kind::Bjt(_) | Kind::Shockley(_) | Kind::OpAmp(_)));
                let sync_semi = |elems: &mut [Elem], x: &[f64], nn: usize| {
                    for e in elems.iter_mut() {
                        let br = e.br;
                        match &mut e.kind {
                            Kind::Mosfet(m) => {
                                let v = [
                                    Self::volt(x, m.nodes[0]),
                                    Self::volt(x, m.nodes[1]),
                                    Self::volt(x, m.nodes[2]),
                                    Self::volt(x, m.nodes[3]),
                                ];
                                m.sync_voltages(v);
                                m.q0 = m.eval.q;
                                m.qm = m.eval.q;
                                m.iq0 = [0.0; 4];
                                m.i_term = m.eval.i_dc;
                            }
                            Kind::Bjt(bj) => {
                                let v = [
                                    Self::volt(x, bj.int_nodes[0]),
                                    Self::volt(x, bj.int_nodes[1]),
                                    Self::volt(x, bj.int_nodes[2]),
                                ];
                                bj.sync_voltages_intrinsic(v);
                                bj.q0 = bj.eval.q;
                                bj.qm = bj.eval.q;
                                bj.iq0 = [0.0; 3];
                                bj.i_term = bj.eval.i_dc;
                            }
                            Kind::Shockley(s) => {
                                s.update_newton(Self::volt(x, s.a) - Self::volt(x, s.k), None);
                                s.q0 = s.q_d;
                                s.qm = s.q_d;
                                s.iq0 = 0.0;
                                s.i_tot = s.id_dc;
                            }
                            Kind::OpAmp(o) => {
                                let v_nodes = [
                                    Self::volt(x, o.inp),
                                    Self::volt(x, o.inm),
                                    Self::volt(x, o.out),
                                    Self::volt(x, o.vdd),
                                    Self::volt(x, o.vss),
                                ];
                                let v1 = x[nn - 1 + br];
                                o.update_newton(v_nodes, v1);
                                o.vid0 = o.vid_op;
                                o.vidm = o.vid_op;
                                o.icin0 = 0.0;
                                o.v1_0 = v1;
                                o.v1_m = v1;
                                o.icp0 = 0.0;
                            }
                            _ => {}
                        }
                    }
                };
                let nn = self.n_nodes;
                if has_semi {
                    // Equilibrate semiconductor intrinsic charges with the held C/L initial conditions so
                    // step 1 does not see a spurious capacitive-divider mismatch between `q0` and `C.v0`.
                    sync_semi(&mut self.elems, &self.x, nn);
                    for _ in 0..8 {
                        let x_prev = self.x.clone();
                        match self.refresh_derivs(0.0, h_init) {
                            Ok(imp_next) => {
                                imp = imp_next;
                                sync_semi(&mut self.elems, &self.x, nn);
                                let max_dv = self.x.iter().zip(&x_prev).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
                                if max_dv < 1e-6 {
                                    break;
                                }
                            }
                            Err(_) => {
                                self.x = x_prev;
                                break;
                            }
                        }
                    }
                }
                let x = self.x.clone();
                for e in self.elems.iter_mut() {
                    let br = e.br;
                    match &mut e.kind {
                        Kind::Voltmeter(m) => m.val = Self::volt(&x, m.p) - Self::volt(&x, m.n),
                        Kind::Ammeter(m) if !imp => {
                            m.val = x[nn - 1 + br];
                            m.pw = Self::volt(&x, m.p) * m.val;
                        }
                        Kind::V(s) if !imp => {
                            s.p_prev = -x[nn - 1 + br] * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                        }
                        Kind::I(s) if !imp => {
                            s.p_prev = s.last * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                        }
                        Kind::C { i0, i, .. } => *i = *i0,
                        Kind::Sw(s) => {
                            let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                            let (i_tr, i_d) = s.currents(v);
                            s.v_ds = v;
                            s.v_ds_prev = v;
                            s.i_tr = i_tr;
                            s.i_d = i_d;
                            s.i_tr_prev = i_tr;
                            s.i_d_prev = i_d;
                            s.prev_gate_on = s.gate_on;
                            s.prev_d_on = s.d_on;
                            s.p_cond = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                        }
                        Kind::Pv(c) => {
                            let v = Self::volt(&x, c.p) - Self::volt(&x, c.n);
                            let (i, _) = c.current(v, c.i_op);
                            c.v = v;
                            c.i = i;
                        }
                        Kind::Dcm(m) => {
                            m.i = x[nn - 1 + br];
                            m.i_m = m.i;
                            m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                            m.te = m.k * m.i;
                            m.p_el = m.v * m.i;
                            m.p_el_prev = m.p_el;
                            m.p_cu = m.ra * m.i * m.i;
                        }
                        Kind::Batt(b) => {
                            b.i = -x[nn - 1 + br];
                            b.v = Self::volt(&x, b.p) - Self::volt(&x, b.n);
                        }
                        Kind::Tec(m) => {
                            m.i = x[nn - 1 + br];
                            m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                            let (pel_c, pel_h, joule) = (m.alpha * m.i * m.t_c, m.alpha * m.i * m.t_h, m.i * m.i * m.r);
                            let cond = m.k * (m.t_h - m.t_c);
                            m.q_c = pel_c - 0.5 * joule - cond;
                            m.q_h = pel_h + 0.5 * joule - cond;
                        }
                        Kind::Mosfet(m) => {
                            let v = [
                                Self::volt(&x, m.nodes[0]),
                                Self::volt(&x, m.nodes[1]),
                                Self::volt(&x, m.nodes[2]),
                                Self::volt(&x, m.nodes[3]),
                            ];
                            m.sync_voltages(v);
                            m.q0 = m.eval.q;
                            m.qm = m.eval.q;
                            m.iq0 = [0.0; 4];
                            m.i_term = m.eval.i_dc;
                        }
                        Kind::Bjt(bj) => {
                            let v = [
                                Self::volt(&x, bj.int_nodes[0]),
                                Self::volt(&x, bj.int_nodes[1]),
                                Self::volt(&x, bj.int_nodes[2]),
                            ];
                            bj.sync_voltages_intrinsic(v);
                            bj.q0 = bj.eval.q;
                            bj.qm = bj.eval.q;
                            bj.iq0 = [0.0; 3];
                            bj.i_term = bj.eval.i_dc;
                        }
                        Kind::Shockley(s) => {
                            s.update_newton(Self::volt(&x, s.a) - Self::volt(&x, s.k), None);
                            s.q0 = s.q_d;
                            s.qm = s.q_d;
                            s.iq0 = 0.0;
                            s.i_tot = s.id_dc;
                        }
                        Kind::SatInd(s) => {
                            let cur = x[nn - 1 + br];
                            s.update_newton(cur);
                            s.psi0 = s.psi_op;
                            s.psim = s.psi_op;
                            s.vl0 = 0.0;
                            s.i0 = cur;
                            s.b0 = s.b_op;
                        }
                        Kind::Solenoid(s) => {
                            let cur = x[nn - 1 + br];
                            s.x_stage = s.mech.theta;
                            s.update_newton(cur, true);
                            s.psi0 = s.eval.psi;
                            s.psim = s.eval.psi;
                            s.vl0 = 0.0;
                            s.i0 = cur;
                            s.f_em0 = s.eval.f_em;
                        }
                        Kind::OpAmp(o) => {
                            let v_nodes = [
                                Self::volt(&x, o.inp),
                                Self::volt(&x, o.inm),
                                Self::volt(&x, o.out),
                                Self::volt(&x, o.vdd),
                                Self::volt(&x, o.vss),
                            ];
                            let v1 = x[nn - 1 + br];
                            o.update_newton(v_nodes, v1);
                            o.vid0 = o.vid_op;
                            o.vidm = o.vid_op;
                            o.icin0 = 0.0;
                            o.v1_0 = v1;
                            o.v1_m = v1;
                            o.icp0 = 0.0;
                        }
                        Kind::MagPort { p, n, i, v, .. } => {
                            *i = x[nn - 1 + br];
                            *v = Self::volt(&x, *p) - Self::volt(&x, *n);
                        }
                        _ => {}
                    }
                }
            } else {
                self.x.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        self.collect();
        Ok(())
    }

    /// Syncs dynamic states from `self.x` at a converged DC / PTC operating point without accumulating energy.
    fn sync_dc_states(&mut self) {
        let x = self.x.clone();
        let nn = self.n_nodes;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, v0, vm, i0, i, .. } => {
                    *v0 = Self::volt(&x, *a) - Self::volt(&x, *b);
                    *vm = *v0;
                    *i0 = 0.0;
                    *i = 0.0;
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        l.i0[w] = x[nn - 1 + br + w];
                        l.im[w] = l.i0[w];
                        l.vl0[w] = 0.0;
                    }
                }
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(&x, m.nodes[0]),
                        Self::volt(&x, m.nodes[1]),
                        Self::volt(&x, m.nodes[2]),
                        Self::volt(&x, m.nodes[3]),
                    ];
                    m.sync_voltages(v);
                    m.q0 = m.eval.q;
                    m.qm = m.eval.q;
                    m.iq0 = [0.0; 4];
                    m.i_term = m.eval.i_dc;
                }
                Kind::Bjt(bj) => {
                    let v = [
                        Self::volt(&x, bj.int_nodes[0]),
                        Self::volt(&x, bj.int_nodes[1]),
                        Self::volt(&x, bj.int_nodes[2]),
                    ];
                    bj.sync_voltages_intrinsic(v);
                    bj.q0 = bj.eval.q;
                    bj.qm = bj.eval.q;
                    bj.iq0 = [0.0; 3];
                    bj.i_term = bj.eval.i_dc;
                }
                Kind::Shockley(s) => {
                    s.update_newton(Self::volt(&x, s.a) - Self::volt(&x, s.k), None);
                    s.q0 = s.q_d;
                    s.qm = s.q_d;
                    s.iq0 = 0.0;
                    s.i_tot = s.id_dc;
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    s.update_newton(cur);
                    s.psi0 = s.psi_op;
                    s.psim = s.psi_op;
                    s.vl0 = 0.0;
                    s.i0 = cur;
                    s.b0 = s.b_op;
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    s.xm = s.mech.theta;
                    s.vm = s.mech.omega;
                    s.x_stage = s.mech.theta;
                    s.update_newton(cur, true);
                    s.psi0 = s.eval.psi;
                    s.psim = s.eval.psi;
                    s.vl0 = 0.0;
                    s.i0 = cur;
                    s.f_em0 = s.eval.f_em;
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(&x, o.inp),
                        Self::volt(&x, o.inm),
                        Self::volt(&x, o.out),
                        Self::volt(&x, o.vdd),
                        Self::volt(&x, o.vss),
                    ];
                    let v1 = x[nn - 1 + br];
                    o.update_newton(v_nodes, v1);
                    o.vid0 = o.vid_op;
                    o.vidm = o.vid_op;
                    o.icin0 = 0.0;
                    o.v1_0 = v1;
                    o.v1_m = v1;
                    o.icp0 = 0.0;
                    let v_mid = 0.5 * (o.vdd_op + o.vss_op);
                    let v_clamp = super::logic::smooth_clamp(
                        v_mid + o.v1_op,
                        o.vss_op + o.params.vdrop,
                        o.vdd_op - o.params.vdrop,
                        0.02,
                    )
                    .0;
                    o.i_out = (v_clamp - o.vout_op) / o.params.rout.max(R_MIN);
                    o.p_diss = ((v_clamp - o.vout_op).powi(2) / o.params.rout.max(R_MIN)).max(0.0);
                }
                _ => {}
            }
        }
    }

    /// DC operating point at t = 0 (sources at their DC value, capacitors open, inductors short).
    /// When `opts.continuation == true`, falls back through Gmin stepping -> source stepping ->
    /// Pseudo-Transient Continuation (PTC, `C_ptc = 1e-11 F`) if direct Newton fails.
    pub fn dc_op(&mut self) -> Result<(), String> {
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = self.gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => *duty = self.legs[*leg].duty,
                _ => {}
            }
        }

        self.dc_scale = 1.0;
        self.ptc_c = 0.0;
        let direct = self.solve_step_core(Mode::Dc, 0.0, false);
        let mut converged = matches!(direct, Ok((_, true)));

        if !converged && self.opts.continuation {
            self.take_snapshot(0.0);
            let orig_gmin = self.gmin.clone();

            // 1. Gmin stepping: 1e-2 -> 1e-12 S -> 0
            let gmin_ladder = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.0];
            let mut ok = true;
            for &g in &gmin_ladder {
                for k in 1..self.n_nodes {
                    self.gmin[k] = orig_gmin[k] + g;
                }
                if !matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                    ok = false;
                    break;
                }
            }
            self.gmin = orig_gmin.clone();
            if ok {
                converged = true;
            } else {
                self.restore_snapshot();
            }

            // 2. Source stepping: 0 -> 100 % with bisection
            if !converged {
                self.x.fill(0.0);
                let mut s_cur = 0.0f64;
                let mut ds = 0.05f64;
                let mut ok_src = matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true)));
                if ok_src {
                    while s_cur < 1.0 - 1e-12 {
                        let s_next = (s_cur + ds).min(1.0);
                        self.dc_scale = s_next;
                        let saved_x = self.x.clone();
                        if matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                            s_cur = s_next;
                            ds = (ds * 1.5).min(0.25);
                        } else {
                            self.x = saved_x;
                            ds *= 0.5;
                            if ds < 1e-4 {
                                ok_src = false;
                                break;
                            }
                        }
                    }
                }
                self.dc_scale = 1.0;
                if ok_src {
                    converged = true;
                } else {
                    self.restore_snapshot();
                }
            }

            // 3. Pseudo-Transient Continuation (PTC): C_ptc = 1e-11 F Backward Euler
            if !converged {
                self.x.fill(0.0);
                self.sync_dc_states();
                self.dc_scale = 1.0;
                self.ptc_c = 1.0e-11;
                self.ptc_x_prev = self.x.clone();
                let mut h_ptc = 1.0e-11;
                let mut ok_ptc = false;
                for _ in 0..80 {
                    let cf = Coef::be(h_ptc);
                    match self.solve_step_core(Mode::Tran { h: h_ptc, cf }, 0.0, false) {
                        Ok((_, true)) => {
                            let max_dx = self
                                .x
                                .iter()
                                .zip(&self.ptc_x_prev)
                                .map(|(a, b)| (a - b).abs() / (1.0 + a.abs().max(b.abs())))
                                .fold(0.0f64, f64::max);
                            self.ptc_x_prev = self.x.clone();
                            self.sync_dc_states();
                            if max_dx <= (self.opts.abstol + self.opts.reltol) && h_ptc >= 1.0e-4 {
                                ok_ptc = true;
                                break;
                            }
                            h_ptc = (h_ptc * 2.0).min(1.0);
                        }
                        _ => {
                            self.x = self.ptc_x_prev.clone();
                            h_ptc *= 0.25;
                            if h_ptc < 1.0e-15 {
                                break;
                            }
                        }
                    }
                }
                self.ptc_c = 0.0;
                self.ptc_x_prev.clear();
                if ok_ptc && matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                    converged = true;
                }
            }
        }

        if !converged {
            // Final polish / preserve error reporting on genuine singularity
            let (_, conv) = self.solve_step_core(Mode::Dc, 0.0, false)?;
            if !conv {
                self.stats.unconverged += 1;
            }
        }
        self.sync_dc_states();
        let x = self.x.clone();
        let nn = self.n_nodes;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::Sw(s) => {
                    let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                    s.v_ds = v;
                    s.v_ds_prev = v;
                    s.i_tr = if s.has_tr() {
                        match s.spec.kind {
                            SwitchKind::Igbt => if s.tr_on { (v - s.v_ce0) / s.r_ce } else { s.spec.g_off * v },
                            _ => if s.gate_on { v / s.r_on } else { s.spec.g_off * v },
                        }
                    } else {
                        0.0
                    };
                    s.i_d = if s.spec.diode.is_some() { if s.d_on { (-v - s.vf) / s.rd } else { s.spec.g_off * (-v) } } else { 0.0 };
                    s.i_tr_prev = s.i_tr;
                    s.i_d_prev = s.i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    s.p_cond = (s.v_ds * s.i_tr).max(0.0) + (-s.v_ds * s.i_d).max(0.0);
                }
                Kind::Dcm(m) => {
                    m.i = x[nn - 1 + br];
                    m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    m.te = m.k * m.i;
                    m.p_el = m.v * m.i;
                    m.p_el_prev = m.p_el;
                    m.e_el = 0.0;
                    m.p_cu = m.ra * m.i * m.i;
                }
                Kind::Pmsm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = m.p_el;
                }
                Kind::Im(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = m.p_el;
                }
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => {
                    *e_sw_prev = 0.0;
                    *e_sw_pool = 0.0;
                    *g_sw = 0.0;
                    *p_sw_prev = 0.0;
                }
                Kind::Batt(b) => {
                    b.i = -x[nn - 1 + br];
                    b.v = Self::volt(&x, b.p) - Self::volt(&x, b.n);
                    // the polarization of a steady current
                    let i = b.i;
                    for k in b.rc.iter_mut() {
                        k.v = k.r * i;
                    }
                    let t = b.heat.as_ref().map(|h| h.t).unwrap_or(self.opts.t_amb) + 273.15;
                    b.p_heat = (b.r0 + b.rc.iter().map(|k| k.r).sum::<f64>()) * i * i - b.ns * i * t * b.dudt;
                }
                Kind::Tec(m) => {
                    m.i = x[nn - 1 + br];
                    m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    let (pel_c, pel_h, joule) = (m.alpha * m.i * m.t_c, m.alpha * m.i * m.t_h, m.i * m.i * m.r);
                    let cond = m.k * (m.t_h - m.t_c);
                    m.q_c = pel_c - 0.5 * joule - cond;
                    m.q_h = pel_h + 0.5 * joule - cond;
                }
                // photovoltaic cell: terminal voltage and current of the operating point (the energy starts at zero)
                Kind::Pv(c) => {
                    let v = Self::volt(&x, c.p) - Self::volt(&x, c.n);
                    let (i, _) = c.current(v, c.i_op);
                    c.v = v;
                    c.i = i;
                }
                Kind::Adc(a) => {
                    let (code, norm) = a.quantize(Self::volt(&x, a.in_pin), Self::volt(&x, a.vref_n));
                    a.code = code;
                    a.sig_out = norm;
                }
                Kind::Dac(d) => {
                    d.v_drive = d.v_target;
                    d.v_drive0 = d.v_target;
                    d.i_out = (d.v_drive - (Self::volt(&x, d.out) - Self::volt(&x, d.vref_n))) / d.rout.max(R_MIN);
                }
                Kind::Gate(g) => {
                    let v_out = Self::volt(&x, g.out);
                    let vdd = if g.internal_rails { g.vdd_nom } else { Self::volt(&x, g.vdd) };
                    let vss = if g.internal_rails { g.vss_nom } else { Self::volt(&x, g.vss) };
                    let dv = vdd - vss;
                    let (gp, gn) = g.output_conductances(dv);
                    let ip = gp * (vdd - v_out);
                    let in_ = gn * (v_out - vss);
                    g.i_vdd = if dv > 1e-6 { ip } else { 0.0 };
                    g.p_gate = if dv > 1e-6 { ((vdd - v_out) * ip + (v_out - vss) * in_).max(0.0) } else { 0.0 };
                }
                Kind::MagPort { p, n, i, v, .. } => {
                    *i = x[nn - 1 + br];
                    *v = Self::volt(&x, *p) - Self::volt(&x, *n);
                }
                Kind::Voltmeter(m) => m.val = Self::volt(&x, m.p) - Self::volt(&x, m.n),
                Kind::Ammeter(m) => {
                    m.val = x[nn - 1 + br];
                    m.pw = Self::volt(&x, m.p) * m.val;
                }
                Kind::V(s) => {
                    s.e_del = 0.0;
                    s.p_prev = -x[nn - 1 + br] * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                }
                Kind::I(s) => {
                    s.e_del = 0.0;
                    s.p_prev = s.wave.dc_value() * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                }
                _ => {}
            }
        }
        // dissipated power of the operating point in the thermal nodes (see `dc_heat`); rotors stand still, so the
        // three-phase machines carry no current
        for e in self.elems.iter_mut() {
            let br = e.br;
            let p = match &e.kind {
                Kind::R { a, b, r, heat: Some(_), .. } => {
                    let v = Self::volt(&x, *a) - Self::volt(&x, *b);
                    v * v / r.max(R_MIN)
                }
                Kind::Ind(l) if l.heat.is_some() => l.r[0] * x[nn - 1 + br] * x[nn - 1 + br],
                Kind::Dcm(m) if m.heat.is_some() => m.ra * m.i * m.i,
                // steady current: the polarization voltages are R_k·i, so the heat is (R0 + ΣR_k)·i², minus the reversible n_s·i·T·dU/dT
                Kind::Batt(b) if b.heat.is_some() => {
                    let t = b.heat.as_ref().map(|h| h.t).unwrap_or(self.opts.t_amb) + 273.15;
                    (b.r0 + b.rc.iter().map(|k| k.r).sum::<f64>()) * b.i * b.i - b.ns * b.i * t * b.dudt
                }
                Kind::Pv(c) if c.heat.is_some() => c.absorb * c.g * c.area - c.v * c.i,
                Kind::Mosfet(m) if m.heat.is_some() => m.eval.p_diss,
                Kind::Bjt(bj) if bj.heat.is_some() => bj.total_power(),
                Kind::Shockley(s) if s.heat.is_some() => s.p_cond,
                Kind::OpAmp(o) if o.heat.is_some() => o.p_diss,
                Kind::Gate(g) if g.heat.is_some() => g.p_gate,
                Kind::Dff(d) if d.heat.is_some() => d.p_diss,
                Kind::DLatch(l) if l.heat.is_some() => l.p_diss,
                Kind::SatInd(s) if s.heat.is_some() => s.r.max(R_MIN) * x[nn - 1 + br] * x[nn - 1 + br],
                Kind::Solenoid(s) if s.heat.is_some() => s.r.max(R_MIN) * x[nn - 1 + br] * x[nn - 1 + br],
                _ => continue,
            };
            if let Some(h) = heat_mut(&mut e.kind) {
                h.p = p;
            }
        }
        self.collect();
        Ok(())
    }

    // ------------------------------------------------------------------------------ AC analysis

    /// Complex node voltages and branch currents at frequency `f` [Hz] around the present state.
    /// `inject`: a unit test current from the second to the first node with all sources zeroed
    /// (impedance measurement) instead of the AC source excitation.
    pub fn ac_solve(&self, f: f64, inject: Option<(Node, Node)>) -> Result<Vec<Complex64>, String> {
        let (trips, z) = self.ac_assemble_triplets(f, inject);
        solve_complex_auto(self.n_unk, self.opts.sparse_threshold, &trips, &z)
    }

    fn ac_assemble_triplets(&self, f: f64, inject: Option<(Node, Node)>) -> (Vec<(usize, usize, Complex64)>, Vec<Complex64>) {
        let n = self.n_unk;
        let w = std::f64::consts::TAU * f;
        let mut trips: Vec<(usize, usize, Complex64)> = Vec::with_capacity(n * 4);
        let mut z = vec![Complex64::new(0.0, 0.0); n];
        let nn = self.n_nodes;
        let mut add = |r: Option<usize>, c: Option<usize>, v: Complex64| {
            if (v.re != 0.0 || v.im != 0.0) && let (Some(r), Some(c)) = (r, c) {
                trips.push((r, c, v));
            }
        };
        let rw = |nd: Node| if nd == 0 { None } else { Some(nd - 1) };
        let cm = |re: f64, im: f64| Complex64::new(re, im);
        let zero_src = inject.is_some();
        for k in 1..nn {
            add(Some(k - 1), Some(k - 1), cm(self.gmin[k], 0.0));
        }
        let admit = |p: Node, q: Node, y: Complex64, add: &mut dyn FnMut(Option<usize>, Option<usize>, Complex64)| {
            let (rp, rq) = (rw(p), rw(q));
            add(rp, rp, y);
            add(rq, rq, y);
            add(rp, rq, -y);
            add(rq, rp, -y);
        };
        for e in &self.elems {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a: p, b: q, r, .. } => admit(*p, *q, cm(1.0 / r.max(R_MIN), 0.0), &mut add),
                Kind::C { a: p, b: q, c, .. } => admit(*p, *q, cm(0.0, w * c), &mut add),
                Kind::Ind(l) => {
                    for k in 0..l.nw {
                        add(rw(l.p[k]), Some(b + k), cm(1.0, 0.0));
                        add(rw(l.n[k]), Some(b + k), cm(-1.0, 0.0));
                        add(Some(b + k), rw(l.p[k]), cm(1.0, 0.0));
                        add(Some(b + k), rw(l.n[k]), cm(-1.0, 0.0));
                        for j in 0..l.nw {
                            let rr = if j == k { l.r[k].max(R_MIN) } else { 0.0 };
                            add(Some(b + k), Some(b + j), cm(-rr, -w * l.l[k][j]));
                        }
                    }
                }
                Kind::V(s) if inject.is_some_and(|(p, q)| (s.p == p && s.n == q) || (s.p == q && s.n == p)) => {
                    add(Some(b), Some(b), cm(1.0, 0.0));
                }
                Kind::V(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    if !zero_src {
                        z[b] += Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                    }
                }
                Kind::I(s) => {
                    if !zero_src {
                        let c = Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                        if let Some(r) = rw(s.p) {
                            z[r] += c;
                        }
                        if let Some(r) = rw(s.n) {
                            z[r] -= c;
                        }
                    }
                }
                Kind::Vcvs { p, n: q, cp, cn, mu } => {
                    add(rw(*p), Some(b), cm(1.0, 0.0));
                    add(rw(*q), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*p), cm(1.0, 0.0));
                    add(Some(b), rw(*q), cm(-1.0, 0.0));
                    add(Some(b), rw(*cp), cm(-mu, 0.0));
                    add(Some(b), rw(*cn), cm(*mu, 0.0));
                }
                Kind::Vccs { p, n: q, cp, cn, gm } => {
                    add(rw(*p), rw(*cp), cm(-gm, 0.0));
                    add(rw(*p), rw(*cn), cm(*gm, 0.0));
                    add(rw(*q), rw(*cp), cm(*gm, 0.0));
                    add(rw(*q), rw(*cn), cm(-gm, 0.0));
                }
                Kind::Ccvs { p, n: q, sp, sn, rm } => {
                    add(rw(*sp), Some(b), cm(1.0, 0.0));
                    add(rw(*sn), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*sp), cm(1.0, 0.0));
                    add(Some(b), rw(*sn), cm(-1.0, 0.0));
                    add(rw(*p), Some(b + 1), cm(1.0, 0.0));
                    add(rw(*q), Some(b + 1), cm(-1.0, 0.0));
                    add(Some(b + 1), rw(*p), cm(1.0, 0.0));
                    add(Some(b + 1), rw(*q), cm(-1.0, 0.0));
                    add(Some(b + 1), Some(b), cm(-rm, 0.0));
                }
                Kind::Cccs { p, n: q, sp, sn, beta } => {
                    add(rw(*sp), Some(b), cm(1.0, 0.0));
                    add(rw(*sn), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*sp), cm(1.0, 0.0));
                    add(Some(b), rw(*sn), cm(-1.0, 0.0));
                    add(rw(*p), Some(b), cm(-beta, 0.0));
                    add(rw(*q), Some(b), cm(*beta, 0.0));
                }
                Kind::Xfmr { p1, n1, p2, n2, ratio } => {
                    add(rw(*p1), Some(b), cm(1.0, 0.0));
                    add(rw(*n1), Some(b), cm(-1.0, 0.0));
                    add(rw(*p2), Some(b), cm(-ratio, 0.0));
                    add(rw(*n2), Some(b), cm(*ratio, 0.0));
                    add(Some(b), rw(*p1), cm(1.0, 0.0));
                    add(Some(b), rw(*n1), cm(-1.0, 0.0));
                    add(Some(b), rw(*p2), cm(-ratio, 0.0));
                    add(Some(b), rw(*n2), cm(*ratio, 0.0));
                }
                Kind::Diode { a: p, k: q, is, nvt, vd, .. } => {
                    let g = is / nvt * (vd / nvt).min(80.0).exp();
                    admit(*p, *q, cm(g + GMIN, 0.0), &mut add);
                }
                Kind::Sw(s) => admit(s.d, s.s, cm(s.ac_conductance(), 0.0), &mut add),
                Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
                    add(rw(*dcp), Some(b), cm(-duty, 0.0));
                    add(rw(*dcn), Some(b), cm(-(1.0 - duty), 0.0));
                    add(rw(*out), Some(b), cm(1.0, 0.0));
                    add(Some(b), rw(*out), cm(1.0, 0.0));
                    add(Some(b), rw(*dcp), cm(-duty, 0.0));
                    add(Some(b), rw(*dcn), cm(-(1.0 - duty), 0.0));
                }
                Kind::Dcm(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                    let mut z = cm(m.ra.max(R_MIN), w * m.la);
                    if m.linear && w > 0.0 {
                        z += cm(m.k * m.k, 0.0) / cm(m.mech.b, w * m.mech.j - m.mech.k_s / w);
                    }
                    add(Some(b), Some(b), -z);
                }
                Kind::Batt(bt) => {
                    let mut z = cm(bt.r0.max(R_MIN), 0.0);
                    for k in &bt.rc {
                        z += cm(k.r, 0.0) / cm(1.0, w * k.r * k.c);
                    }
                    add(rw(bt.p), Some(b), cm(1.0, 0.0));
                    add(rw(bt.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(bt.p), cm(1.0, 0.0));
                    add(Some(b), rw(bt.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -z);
                }
                Kind::Pv(c) => admit(c.p, c.n, cm((-c.g_op).max(0.0), 0.0), &mut add),
                Kind::Tec(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-m.r.max(R_MIN), 0.0));
                }
                Kind::Ammeter(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                }
                Kind::Mosfet(m) => {
                    let y = m.ac_admittance(w);
                    for r in 0..4 {
                        for c in 0..4 {
                            add(rw(m.nodes[r]), rw(m.nodes[c]), y[r][c]);
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                    for k in 0..3 {
                        if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                            admit(bj.nodes[k], bj.int_nodes[k], cm(1.0 / ohms[k].max(R_MIN), 0.0), &mut add);
                        }
                    }
                    let y = bj.ac_admittance_intrinsic(w);
                    for r in 0..3 {
                        for c in 0..3 {
                            add(rw(bj.int_nodes[r]), rw(bj.int_nodes[c]), y[r][c]);
                        }
                    }
                }
                Kind::Shockley(s) => admit(s.a, s.k, s.ac_admittance(w), &mut add),
                Kind::OpAmp(o) => {
                    o.stamp_ac(b, w, |rn, rbr, cn, cbr, v| {
                        let r_idx = rbr.or_else(|| rn.and_then(rw));
                        let c_idx = cbr.or_else(|| cn.and_then(rw));
                        add(r_idx, c_idx, v);
                    });
                }
                Kind::SatInd(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -s.ac_impedance(w));
                }
                Kind::Solenoid(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -s.ac_impedance(w));
                }
                Kind::MagPort { p, n, r_dc, r_th, .. } => {
                    let r_ac = if *r_dc > 0.0 { *r_dc } else { *r_th }.max(R_MIN);
                    add(rw(*p), Some(b), cm(1.0, 0.0));
                    add(rw(*n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*p), cm(1.0, 0.0));
                    add(Some(b), rw(*n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-r_ac, 0.0));
                }
                Kind::Comparator(c) => {
                    let vdd_pin = Self::volt(&self.x, c.vdd);
                    let vss_pin = Self::volt(&self.x, c.vss);
                    let (_, _, dv) = super::logic::resolve_rails(vdd_pin, vss_pin, c.rail_powered, c.vdd_nom, c.vss_nom);
                    let v_ref = if c.rail_powered { c.vss } else { 0 };
                    admit(c.inp, c.inm, cm(1.0 / c.rin.max(R_MIN), w * c.cin), &mut add);
                    admit(c.out, v_ref, cm(0.0, w * c.cout), &mut add);
                    let g_on = 1.0 / c.rout.max(R_MIN);
                    let gp = if dv <= 1e-6 || c.open_drain { c.g_off } else { c.s * g_on + c.g_off };
                    let gn = if dv <= 1e-6 { c.g_off } else { (1.0 - c.s) * g_on + c.g_off };
                    if c.rail_powered {
                        admit(c.out, c.vdd, cm(gp, 0.0), &mut add);
                        admit(c.out, c.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(c.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Schmitt(s) => {
                    let vdd_pin = Self::volt(&self.x, s.vdd);
                    let vss_pin = Self::volt(&self.x, s.vss);
                    let (_, _, dv) = super::logic::resolve_rails(vdd_pin, vss_pin, s.rail_powered, s.vdd_nom, s.vss_nom);
                    let v_ref = if s.rail_powered { s.vss } else { 0 };
                    admit(s.in_pin, v_ref, cm(1.0 / s.rin.max(R_MIN), w * s.cin), &mut add);
                    admit(s.out, v_ref, cm(0.0, w * s.cout), &mut add);
                    let g_on = 1.0 / s.rout.max(R_MIN);
                    let gp = if dv <= 1e-6 { s.g_off } else { s.s * g_on + s.g_off };
                    let gn = if dv <= 1e-6 { s.g_off } else { (1.0 - s.s) * g_on + s.g_off };
                    if s.rail_powered {
                        admit(s.out, s.vdd, cm(gp, 0.0), &mut add);
                        admit(s.out, s.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(s.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Gate(g) => {
                    let v_ref = if g.internal_rails { 0 } else { g.vss };
                    for k in 0..g.n_in.clamp(1, 4) {
                        admit(g.inputs[k], v_ref, cm(1.0 / g.rin.max(R_MIN), w * g.cin), &mut add);
                    }
                    admit(g.out, v_ref, cm(0.0, w * g.cout), &mut add);
                    let dv = if g.internal_rails { g.vdd_nom - g.vss_nom } else { Self::volt(&self.x, g.vdd) - Self::volt(&self.x, g.vss) };
                    let (gp, gn) = g.output_conductances(dv);
                    if !g.internal_rails {
                        admit(g.out, g.vdd, cm(gp, 0.0), &mut add);
                        admit(g.out, g.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(g.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Clock(c) => admit(c.out, c.vss, cm(1.0 / c.rout.max(R_MIN), 0.0), &mut add),
                Kind::Pattern(p) => {
                    let g = 1.0 / p.rout.max(R_MIN);
                    for k in 0..p.width.min(8) {
                        if p.pins[k] != 0 {
                            admit(p.pins[k], p.vss, cm(g, 0.0), &mut add);
                        }
                    }
                }
                Kind::Adc(a) => {
                    admit(a.in_pin, a.vref_n, cm(1e-9, w * a.cin), &mut add);
                    if a.clk != 0 {
                        admit(a.clk, a.vref_n, cm(1e-9, 0.0), &mut add);
                    }
                    let g = 1.0 / a.rout.max(R_MIN);
                    for k in 0..a.bits as usize {
                        if a.bit_pins[k] != 0 {
                            admit(a.bit_pins[k], a.vref_n, cm(g, 0.0), &mut add);
                        }
                    }
                }
                Kind::Dac(d) => {
                    for k in 0..d.bits as usize {
                        if d.bit_pins[k] != 0 {
                            admit(d.bit_pins[k], d.vref_n, cm(1e-8, w * d.cin), &mut add);
                        }
                    }
                    admit(d.out, d.vref_n, cm(1.0 / d.rout.max(R_MIN), 0.0), &mut add);
                }
                Kind::Dff(d) => {
                    let v_ref = if d.internal_rails { 0 } else { d.vss };
                    for &pin in &[d.d, d.clk, d.rst, d.set] {
                        if pin != 0 {
                            admit(pin, v_ref, cm(1.0 / d.rin.max(R_MIN), w * d.cin), &mut add);
                        }
                    }
                    let dv = if d.internal_rails { d.vdd_nom - d.vss_nom } else { Self::volt(&self.x, d.vdd) - Self::volt(&self.x, d.vss) };
                    let g_on = 1.0 / d.rout.max(R_MIN);
                    for (&pin, &s) in [d.q, d.qn].iter().zip(&[d.s_q, 1.0 - d.s_q]) {
                        if pin != 0 {
                            admit(pin, v_ref, cm(0.0, w * d.cout), &mut add);
                            let (gp, gn) = if dv <= 1e-6 { (d.g_off, d.g_off) } else { (s * g_on + d.g_off, (1.0 - s) * g_on + d.g_off) };
                            if !d.internal_rails {
                                admit(pin, d.vdd, cm(gp, 0.0), &mut add);
                                admit(pin, d.vss, cm(gn, 0.0), &mut add);
                            } else {
                                admit(pin, 0, cm(gp + gn, 0.0), &mut add);
                            }
                        }
                    }
                }
                Kind::DLatch(l) => {
                    let v_ref = if l.internal_rails { 0 } else { l.vss };
                    for &pin in &[l.d, l.en, l.rst] {
                        if pin != 0 {
                            admit(pin, v_ref, cm(1.0 / l.rin.max(R_MIN), w * l.cin), &mut add);
                        }
                    }
                    let dv = if l.internal_rails { l.vdd_nom - l.vss_nom } else { Self::volt(&self.x, l.vdd) - Self::volt(&self.x, l.vss) };
                    let g_on = 1.0 / l.rout.max(R_MIN);
                    for (&pin, &s) in [l.q, l.qn].iter().zip(&[l.s_q, 1.0 - l.s_q]) {
                        if pin != 0 {
                            admit(pin, v_ref, cm(0.0, w * l.cout), &mut add);
                            let (gp, gn) = if dv <= 1e-6 { (l.g_off, l.g_off) } else { (s * g_on + l.g_off, (1.0 - s) * g_on + l.g_off) };
                            if !l.internal_rails {
                                admit(pin, l.vdd, cm(gp, 0.0), &mut add);
                                admit(pin, l.vss, cm(gn, 0.0), &mut add);
                            } else {
                                admit(pin, 0, cm(gp + gn, 0.0), &mut add);
                            }
                        }
                    }
                }
                // three-phase machines are not part of the small-signal model (open terminals)
                Kind::Pmsm(_) | Kind::Im(_) | Kind::Voltmeter(_) | Kind::Zprobe { .. } | Kind::LossSum { .. } => {}
            }
        }
        if let Some((p, q)) = inject {
            if let Some(r) = rw(p) {
                z[r] += cm(1.0, 0.0);
            }
            if let Some(r) = rw(q) {
                z[r] -= cm(1.0, 0.0);
            }
        }
        (trips, z)
    }

    /// Solves the DC adjoint system `J_MNA^T lambda = dj_dx` at the converged operating point `self.x`.
    /// For nonlinear devices (`Diode`, `Pv`, `Mosfet`, `Bjt`, `Shockley`, `OpAmp`, `SatInd`, `Solenoid`),
    /// refreshes their tangent conductance at `self.x` and ensures the `Mode::Dc` Jacobian is stamped and
    /// LU-factored before calling `CircuitMatrix::solve_transpose`.
    pub fn dc_adjoint(&mut self, dj_dx: &[f64]) -> Result<Vec<f64>, String> {
        if dj_dx.len() != self.n_unk {
            return Err(format!("dc_adjoint: dj_dx length {} != n_unk {}", dj_dx.len(), self.n_unk));
        }
        if self.n_unk == 0 {
            return Ok(vec![]);
        }
        if self.nonlinear {
            let nn = self.n_nodes;
            for e in self.elems.iter_mut() {
                let b = nn - 1 + e.br;
                match &mut e.kind {
                    Kind::Diode { a, k, is, nvt, vd, id } => {
                        let v = Self::volt(&self.x, *a) - Self::volt(&self.x, *k);
                        *vd = v;
                        *id = *is * ((v / *nvt).min(80.0).exp() - 1.0);
                    }
                    Kind::Pv(c) => {
                        let v = Self::volt(&self.x, c.p) - Self::volt(&self.x, c.n);
                        let (i, g) = c.current(v, c.i_op);
                        c.v0 = v;
                        c.i_op = i;
                        c.g_op = g;
                    }
                    Kind::Mosfet(m) => {
                        m.sync_voltages([
                            Self::volt(&self.x, m.nodes[0]),
                            Self::volt(&self.x, m.nodes[1]),
                            Self::volt(&self.x, m.nodes[2]),
                            Self::volt(&self.x, m.nodes[3]),
                        ]);
                    }
                    Kind::Bjt(bj) => {
                        let v = [
                            Self::volt(&self.x, bj.int_nodes[0]),
                            Self::volt(&self.x, bj.int_nodes[1]),
                            Self::volt(&self.x, bj.int_nodes[2]),
                        ];
                        bj.sync_voltages_intrinsic(v);
                    }
                    Kind::Shockley(s) => s.update_newton(Self::volt(&self.x, s.a) - Self::volt(&self.x, s.k), None),
                    Kind::OpAmp(o) => {
                        let vn = [
                            Self::volt(&self.x, o.inp),
                            Self::volt(&self.x, o.inm),
                            Self::volt(&self.x, o.out),
                            Self::volt(&self.x, o.vdd),
                            Self::volt(&self.x, o.vss),
                        ];
                        o.update_newton(vn, self.x.get(b).copied().unwrap_or(0.0));
                    }
                    Kind::SatInd(s) => s.update_newton(self.x.get(b).copied().unwrap_or(0.0)),
                    Kind::Solenoid(s) => s.update_newton(self.x.get(b).copied().unwrap_or(0.0), true),
                    _ => {}
                }
            }
        }
        let x_snap = self.x.clone();
        self.stamp(Mode::Dc, 0.0, &x_snap);
        self.mat.factor_tol(self.lu_tol)?;
        self.mat.solve_transpose(dj_dx)
    }

    /// Exact analytical DC parameter sensitivities `dJ / dp_k = lambda^T (dz/dp_k - dA/dp_k * x)`
    /// for resistors (`Kind::R`), inductor winding resistances (`Kind::Ind`), DC voltage sources (`Kind::V`),
    /// and DC current sources (`Kind::I`).
    pub fn dc_param_grads(&mut self, dj_dx: &[f64]) -> Result<CircuitGrads, String> {
        let lam = self.dc_adjoint(dj_dx)?;
        let nn = self.n_nodes;
        let v_at = |nd: Node| if nd == 0 { 0.0 } else { self.x[nd - 1] };
        let l_at = |nd: Node| if nd == 0 { 0.0 } else { lam[nd - 1] };
        let mut grads = CircuitGrads::default();
        for (ei, e) in self.elems.iter().enumerate() {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a, b: q, r, .. } => {
                    let g = if *r > R_MIN {
                        (l_at(*a) - l_at(*q)) * (v_at(*a) - v_at(*q)) / (*r * *r)
                    } else {
                        0.0
                    };
                    grads.elem_r.push((ei, g));
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let g = if l.r[w] > R_MIN { lam[b + w] * self.x[b + w] } else { 0.0 };
                        grads.elem_r.push((ei, g));
                    }
                }
                Kind::V(_) => grads.elem_v.push((ei, lam[b])),
                Kind::I(s) => grads.elem_i.push((ei, l_at(s.p) - l_at(s.n))),
                _ => {}
            }
        }
        Ok(grads)
    }

    /// Solves the AC small-signal system `Y x = z` and its unconjugated transpose adjoint `Y^T lambda = dj_dv^T`
    /// reusing a single [`ComplexCircuitMatrix`] factorization, returning `(x, lambda, grads)`.
    ///
    /// Convention: `dj_dv` is the Wirtinger derivative `∂J/∂x` of a real scalar objective `J(x, x*)`
    /// satisfying `δJ = 2 Re(Σ dj_dv[k] · δx[k])` (e.g., `conj(x[k]) / (2 |x[k]|)` for `J = |x[k]|`,
    /// or `0.5` for `J = Re(x[k])`). Parameter sensitivities are `dJ/dp_k = 2 Re[lambda^T (dz/dp_k - dY/dp_k · x)]`.
    pub fn ac_solve_with_adjoint(
        &self,
        f: f64,
        inject: Option<(Node, Node)>,
        dj_dv: &[Complex64],
    ) -> Result<(Vec<Complex64>, Vec<Complex64>, CircuitGrads), String> {
        if dj_dv.len() != self.n_unk {
            return Err(format!("ac_solve_with_adjoint: dj_dv length {} != n_unk {}", dj_dv.len(), self.n_unk));
        }
        if self.n_unk == 0 {
            return Ok((vec![], vec![], CircuitGrads::default()));
        }
        let (trips, z) = self.ac_assemble_triplets(f, inject);
        let mut cm = ComplexCircuitMatrix::with_threshold(self.n_unk, self.opts.sparse_threshold);
        for (r, c, v) in trips {
            cm.add(r, c, v);
        }
        cm.factor().map_err(|_| "the AC circuit equations are singular".to_string())?;
        let x = cm.solve(&z)?;
        let lam = cm.solve_transpose(dj_dv)?;

        let w = std::f64::consts::TAU * f;
        let zero = Complex64::new(0.0, 0.0);
        let nn = self.n_nodes;
        let v_at = |nd: Node| if nd == 0 { zero } else { x[nd - 1] };
        let l_at = |nd: Node| if nd == 0 { zero } else { lam[nd - 1] };
        let zero_src = inject.is_some();
        let mut grads = CircuitGrads::default();
        for (ei, e) in self.elems.iter().enumerate() {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a: p, b: q, r, .. } => {
                    let g = if *r > R_MIN {
                        2.0 * ((l_at(*p) - l_at(*q)) * (v_at(*p) - v_at(*q)) / (*r * *r)).re
                    } else {
                        0.0
                    };
                    grads.elem_r.push((ei, g));
                }
                Kind::C { a: p, b: q, .. } => {
                    let g = 2.0 * (-Complex64::new(0.0, w) * (l_at(*p) - l_at(*q)) * (v_at(*p) - v_at(*q))).re;
                    grads.elem_c.push((ei, g));
                }
                Kind::Ind(l) => {
                    for k in 0..l.nw {
                        let gr = if l.r[k] > R_MIN { 2.0 * (lam[b + k] * x[b + k]).re } else { 0.0 };
                        grads.elem_r.push((ei, gr));
                        let gl = 2.0 * (Complex64::new(0.0, w) * lam[b + k] * x[b + k]).re;
                        grads.elem_l.push((ei, gl));
                    }
                }
                Kind::V(s) => {
                    if zero_src {
                        grads.elem_v.push((ei, 0.0));
                    } else {
                        let unit = Complex64::from_polar(1.0, s.ac_phase.to_radians());
                        grads.elem_v.push((ei, 2.0 * (lam[b] * unit).re));
                    }
                }
                Kind::I(s) => {
                    if zero_src {
                        grads.elem_i.push((ei, 0.0));
                    } else {
                        let unit = Complex64::from_polar(1.0, s.ac_phase.to_radians());
                        grads.elem_i.push((ei, 2.0 * ((l_at(s.p) - l_at(s.n)) * unit).re));
                    }
                }
                _ => {}
            }
        }
        Ok((x, lam, grads))
    }

    /// Complex value of an element's channels in an AC solution: (label, unit, value).
    pub fn ac_emit(&self, e: &Elem, xs: &[Complex64], f: f64, mut out: impl FnMut(&str, &str, Complex64)) {
        let nn = self.n_nodes;
        let w = std::f64::consts::TAU * f;
        let v = |n: Node| if n == 0 { Complex64::new(0.0, 0.0) } else { xs[n - 1] };
        let br = nn - 1 + e.br;
        match &e.kind {
            Kind::R { a, b, r, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv / r.max(R_MIN));
            }
            Kind::C { a, b, c, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv * Complex64::new(0.0, w * c));
            }
            Kind::Ind(l) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(l.p[0]) - v(l.n[0]));
                if l.nw > 1 {
                    out("current 2", "A", xs[br + 1]);
                    out("voltage 2", "V", v(l.p[1]) - v(l.n[1]));
                }
            }
            Kind::V(s) => {
                out("voltage", "V", v(s.p) - v(s.n));
                out("current", "A", -xs[br]);
            }
            Kind::I(s) => {
                out("voltage", "V", v(s.p) - v(s.n));
                out("current", "A", Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians()));
            }
            Kind::Voltmeter(m) => out("voltage", "V", v(m.p) - v(m.n)),
            Kind::Ammeter(_) => out("current", "A", xs[br]),
            Kind::Vcvs { p, n, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", -xs[br]);
            }
            Kind::Ccvs { p, n, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", -xs[br + 1]);
            }
            Kind::Vccs { p, n, cp, cn, gm } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", (v(*cp) - v(*cn)) * *gm);
            }
            Kind::Cccs { p, n, beta, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", xs[br] * *beta);
            }
            Kind::Xfmr { p1, n1, p2, n2, .. } => {
                out("primary voltage", "V", v(*p1) - v(*n1));
                out("secondary voltage", "V", v(*p2) - v(*n2));
                out("primary current", "A", xs[br]);
            }
            // Shockley diode: small-signal conductance at the operating point
            Kind::Diode { a, k, is, nvt, vd, .. } => {
                let vv = v(*a) - v(*k);
                out("voltage", "V", vv);
                out("current", "A", vv * (is / nvt * (vd / nvt).min(80.0).exp() + GMIN));
            }
            Kind::Sw(s) => {
                let vds = v(s.d) - v(s.s);
                let i_ds = vds * s.ac_conductance();
                if s.spec.kind == SwitchKind::Diode {
                    // d = cathode, s = anode: anode -> cathode like the Shockley diode
                    out("voltage", "V", -vds);
                    out("current", "A", -i_ds);
                } else {
                    out("voltage Vds", "V", vds);
                    out("current", "A", i_ds);
                }
            }
            Kind::AvgLeg { dcp, dcn, out: o, duty, .. } => {
                out("duty", "-", Complex64::new(*duty, 0.0));
                out("output voltage", "V", v(*o) - v(*dcn));
                out("output current", "A", -xs[br]);
                out("DC link voltage", "V", v(*dcp) - v(*dcn));
            }
            Kind::Pv(c) => {
                // current out of the + terminal: I = −g·V for the small-signal conductance g = −dI/dV
                let vv = v(c.p) - v(c.n);
                out("voltage", "V", vv);
                out("current", "A", -vv * (-c.g_op).max(0.0));
            }
            Kind::Dcm(m) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(m.p) - v(m.n));
            }
            Kind::Batt(b) => {
                out("current", "A", -xs[br]);
                out("voltage", "V", v(b.p) - v(b.n));
            }
            Kind::Tec(m) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(m.p) - v(m.n));
            }
            Kind::Mosfet(m) => {
                let vd = v(m.nodes[0]);
                let vg = v(m.nodes[1]);
                let vs = v(m.nodes[2]);
                let vb = v(m.nodes[3]);
                let y = m.ac_admittance(w);
                let id = y[0][0] * vd + y[0][1] * vg + y[0][2] * vs + y[0][3] * vb;
                if m.params.is_pmos {
                    out("Vsd", "V", vs - vd);
                    out("Isd", "A", -id);
                } else {
                    out("Vds", "V", vd - vs);
                    out("Ids", "A", id);
                }
            }
            Kind::Bjt(bj) => {
                let y = bj.ac_admittance_intrinsic(w);
                let vc = v(bj.int_nodes[0]);
                let vb = v(bj.int_nodes[1]);
                let ve = v(bj.int_nodes[2]);
                let ic = y[0][0] * vc + y[0][1] * vb + y[0][2] * ve;
                let ib = y[1][0] * vc + y[1][1] * vb + y[1][2] * ve;
                if bj.params.is_pnp {
                    out("Vec", "V", v(bj.nodes[2]) - v(bj.nodes[0]));
                    out("Ic", "A", ic);
                    out("Ib", "A", ib);
                } else {
                    out("Vce", "V", v(bj.nodes[0]) - v(bj.nodes[2]));
                    out("Ic", "A", ic);
                    out("Ib", "A", ib);
                }
            }
            Kind::Shockley(s) => {
                let vv = v(s.a) - v(s.k);
                out("voltage", "V", vv);
                out("current", "A", vv * s.ac_admittance(w));
            }
            Kind::OpAmp(o) => {
                out("vout", "V", v(o.out));
                out("vid", "V", v(o.inp) - v(o.inm));
            }
            Kind::SatInd(s) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(s.p) - v(s.n));
            }
            Kind::Solenoid(s) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(s.p) - v(s.n));
            }
            Kind::MagPort { p, n, .. } => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(*p) - v(*n));
            }
            _ => {}
        }
    }
}

enum Out {
    Done(f64),
    Retry(f64),
}

/// How to continue after a switching margin crossed inside a step (see [`Circuit::shorten`]).
enum Crossing {
    Shorten(f64),
    Keep,
    Resolve,
}

/// Shortenings of one step to locate a crossing of a switching margin before the states are iterated to consistency.
const EV_TRIES_MAX: usize = 8;

/// Earliest time in (ta, tb] at which a margin goes from consistent to violated (linear interpolation).
fn cross_time(ma: &[f64], ta: f64, mb: &[f64], tb: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for k in 0..ma.len().min(mb.len()) {
        if mb[k] < 0.0 && ma[k] >= 0.0 && ma[k].is_finite() {
            let th = ma[k] / (ma[k] - mb[k]);
            let tc = ta + th * (tb - ta);
            if best.is_none_or(|b| tc < b) {
                best = Some(tc);
            }
        }
    }
    best
}

/// Snaps an adaptive step size down onto a half-octave geometric grid (`h_base * 2^(k/2)`) so
/// repeated step-size levels reuse cached numeric LU factorizations.
#[inline]
fn quantize_step(hn: f64, h_base: f64) -> f64 {
    if hn <= 0.0 || h_base <= 0.0 || !hn.is_finite() || !h_base.is_finite() {
        return hn;
    }
    let k = (2.0 * (hn / h_base).log2()).floor();
    h_base * (0.5 * k).exp2()
}

/// Builds per-slot absolute LTE tolerances matching `Circuit::slots` order.
/// Voltage/current/flux slots use `at` (`lte_abstol`); semiconductor charge slots (`Mosfet`,
/// `Bjt`, `Shockley`) use capacitance-scaled charge tolerances (`c_char * at`, capped at SPICE
/// `CHGTOL = 1e-14 C`) so nanoscale MOSFET charges (~fC) are not masked by a 1e-6 C floor.
fn build_lte_abstol(elems: &[Elem], at: f64) -> Vec<f64> {
    let chgtol_cap = 1e-14 * (at / 1e-6).max(1e-6);
    let charge_at = |c_char: f64| -> f64 {
        if c_char > 0.0 {
            (c_char * at).clamp(1e-20, chgtol_cap)
        } else {
            chgtol_cap
        }
    };
    let mut out = Vec::new();
    for e in elems {
        match &e.kind {
            Kind::C { .. } | Kind::Dcm(_) | Kind::SatInd(_) | Kind::Solenoid(_) => out.push(at),
            Kind::Ind(l) => {
                out.push(at);
                if l.nw > 1 {
                    out.push(at);
                }
            }
            Kind::Pmsm(_) | Kind::OpAmp(_) => {
                out.push(at);
                out.push(at);
            }
            Kind::Im(_) => out.extend_from_slice(&[at; 4]),
            Kind::Batt(b) => out.resize(out.len() + b.rc.len(), at),
            Kind::Mosfet(m) => {
                let qa = charge_at(m.params.char_cap());
                out.extend_from_slice(&[qa; 3]);
            }
            Kind::Bjt(b) => {
                let qa = charge_at(b.char_cap());
                out.extend_from_slice(&[qa; 2]);
            }
            Kind::Shockley(s) => out.push(charge_at(s.params.cj0.max(0.0))),
            _ => {}
        }
    }
    out
}

/// Builds the union sparsity pattern, pre-stamped static linear baseline `a_lin`, diagonal slots,
/// and per-element pre-resolved MNA value slots once at [`Circuit::new`].
fn build_stamp_plan(
    elems: &[Elem],
    n_nodes: usize,
    n_unk: usize,
    sparse_threshold: usize,
) -> (CircuitMatrix, Vec<f64>, Vec<usize>, Vec<ElemSlots>, bool) {
    if n_unk == 0 {
        return (
            CircuitMatrix::with_threshold(0, sparse_threshold),
            Vec::new(),
            Vec::new(),
            vec![ElemSlots::StaticOnly; elems.len()],
            false,
        );
    }
    let nn = n_nodes;
    let rw = St::row;
    let cf_pat = Coef::be(1.0);

    // 1. Collect union structural sparsity pattern (only needed for sparse CSC construction).
    let mut mat = if n_unk >= sparse_threshold {
        let mut pat = PatternSink { entries: Vec::with_capacity(n_unk * 6) };
        for k in 1..nn {
            pat.entries.push((k - 1, k - 1));
        }
        let push_inc = |pat: &mut PatternSink, p: Node, n: Node, row: usize| {
            pat.push_opt(rw(p), Some(row));
            pat.push_opt(rw(n), Some(row));
            pat.push_opt(Some(row), rw(p));
            pat.push_opt(Some(row), rw(n));
        };
        for e in elems {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a, b: q, .. } | Kind::C { a, b: q, .. } => pat.push_cond(*a, *q),
                Kind::Diode { a, k, .. } => pat.push_cond(*a, *k),
                Kind::Sw(s) => pat.push_cond(s.d, s.s),
                Kind::Pv(c) => pat.push_cond(c.p, c.n),
                Kind::Shockley(s) => pat.push_cond(s.a, s.k),
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        push_inc(&mut pat, l.p[w], l.n[w], b + w);
                        for j in 0..l.nw {
                            pat.entries.push((b + w, b + j));
                        }
                    }
                }
                Kind::V(s) => push_inc(&mut pat, s.p, s.n, b),
                Kind::Ammeter(m) => push_inc(&mut pat, m.p, m.n, b),
                Kind::Dcm(m) => {
                    push_inc(&mut pat, m.p, m.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Batt(bt) => {
                    push_inc(&mut pat, bt.p, bt.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Tec(m) => {
                    push_inc(&mut pat, m.p, m.n, b);
                    pat.entries.push((b, b));
                }
                Kind::MagPort { p, n, .. } => {
                    push_inc(&mut pat, *p, *n, b);
                    pat.entries.push((b, b));
                }
                Kind::SatInd(s) => {
                    push_inc(&mut pat, s.p, s.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Solenoid(s) => {
                    push_inc(&mut pat, s.p, s.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Vcvs { p, n, cp, cn, .. } => {
                    push_inc(&mut pat, *p, *n, b);
                    pat.push_opt(Some(b), rw(*cp));
                    pat.push_opt(Some(b), rw(*cn));
                }
                Kind::Vccs { p, n, cp, cn, .. } => {
                    pat.push_opt(rw(*p), rw(*cp));
                    pat.push_opt(rw(*p), rw(*cn));
                    pat.push_opt(rw(*n), rw(*cp));
                    pat.push_opt(rw(*n), rw(*cn));
                }
                Kind::Ccvs { p, n, sp, sn, .. } => {
                    push_inc(&mut pat, *sp, *sn, b);
                    push_inc(&mut pat, *p, *n, b + 1);
                    pat.entries.push((b + 1, b));
                }
                Kind::Cccs { p, n, sp, sn, .. } => {
                    push_inc(&mut pat, *sp, *sn, b);
                    pat.push_opt(rw(*p), Some(b));
                    pat.push_opt(rw(*n), Some(b));
                }
                Kind::Xfmr { p1, n1, p2, n2, .. } => {
                    push_inc(&mut pat, *p1, *n1, b);
                    push_inc(&mut pat, *p2, *n2, b);
                }
                Kind::AvgLeg { dcp, dcn, out, .. } => {
                    pat.push_opt(rw(*dcp), Some(b));
                    pat.push_opt(rw(*dcn), Some(b));
                    pat.push_opt(rw(*out), Some(b));
                    pat.push_opt(Some(b), rw(*out));
                    pat.push_opt(Some(b), rw(*dcp));
                    pat.push_opt(Some(b), rw(*dcn));
                }
                Kind::Pmsm(m) => {
                    for k in 0..3 {
                        for j in 0..3 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Im(m) => {
                    for k in 0..3 {
                        for j in 0..3 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Mosfet(m) => {
                    for k in 0..4 {
                        for j in 0..4 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                    for k in 0..3 {
                        if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                            pat.push_cond(bj.nodes[k], bj.int_nodes[k]);
                        }
                        for j in 0..3 {
                            pat.push_opt(rw(bj.int_nodes[k]), rw(bj.int_nodes[j]));
                        }
                    }
                }
                Kind::OpAmp(o) => o.stamp(&mut pat, b, Some(cf_pat)),
                Kind::Comparator(c) => c.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Schmitt(s) => s.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Gate(g) => g.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Dff(d) => d.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::DLatch(l) => l.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Clock(c) => c.stamp(&mut pat, 0.0, false),
                Kind::Pattern(p) => p.stamp(&mut pat, 0.0, false),
                Kind::Adc(a) => a.stamp(&mut pat, Some(cf_pat)),
                Kind::Dac(d) => d.stamp(&mut pat, false),
                Kind::LossSum { dcp, dcn, .. } => pat.push_cond(*dcp, *dcn),
                Kind::I(_) | Kind::Voltmeter(_) | Kind::Zprobe { .. } => {}
            }
        }
        match CircuitMatrix::from_pattern(n_unk, sparse_threshold, &pat.entries) {
            Ok(m) => m,
            Err(_) => {
                return (
                    CircuitMatrix::with_threshold(n_unk, sparse_threshold),
                    Vec::new(),
                    Vec::new(),
                    vec![ElemSlots::Generic; elems.len()],
                    true,
                );
            }
        }
    } else {
        CircuitMatrix::with_threshold(n_unk, sparse_threshold)
    };

    // 2. Stamp strictly static linear baseline entries into `mat` and snapshot `a_lin`.
    let add_opt = |mat: &mut CircuitMatrix, r: Option<usize>, c: Option<usize>, v: f64| {
        if v != 0.0 && let (Some(r), Some(c)) = (r, c) {
            mat.add(r, c, v);
        }
    };
    let add_inc = |mat: &mut CircuitMatrix, p: Node, n: Node, row: usize| {
        add_opt(mat, rw(p), Some(row), 1.0);
        add_opt(mat, rw(n), Some(row), -1.0);
        add_opt(mat, Some(row), rw(p), 1.0);
        add_opt(mat, Some(row), rw(n), -1.0);
    };
    for e in elems {
        let b = nn - 1 + e.br;
        match &e.kind {
            Kind::Ind(l) => {
                for w in 0..l.nw {
                    add_inc(&mut mat, l.p[w], l.n[w], b + w);
                }
            }
            Kind::V(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Ammeter(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::Dcm(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::Batt(bt) => add_inc(&mut mat, bt.p, bt.n, b),
            Kind::Tec(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::MagPort { p, n, .. } => add_inc(&mut mat, *p, *n, b),
            Kind::SatInd(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Solenoid(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Vcvs { p, n, cp, cn, mu } => {
                add_inc(&mut mat, *p, *n, b);
                add_opt(&mut mat, Some(b), rw(*cp), -mu);
                add_opt(&mut mat, Some(b), rw(*cn), *mu);
            }
            Kind::Vccs { p, n, cp, cn, gm } => {
                add_opt(&mut mat, rw(*p), rw(*cp), -gm);
                add_opt(&mut mat, rw(*p), rw(*cn), *gm);
                add_opt(&mut mat, rw(*n), rw(*cp), *gm);
                add_opt(&mut mat, rw(*n), rw(*cn), -gm);
            }
            Kind::Ccvs { p, n, sp, sn, rm } => {
                add_inc(&mut mat, *sp, *sn, b);
                add_inc(&mut mat, *p, *n, b + 1);
                add_opt(&mut mat, Some(b + 1), Some(b), -rm);
            }
            Kind::Cccs { p, n, sp, sn, beta } => {
                add_inc(&mut mat, *sp, *sn, b);
                add_opt(&mut mat, rw(*p), Some(b), -beta);
                add_opt(&mut mat, rw(*n), Some(b), *beta);
            }
            Kind::Xfmr { p1, n1, p2, n2, ratio } => {
                add_inc(&mut mat, *p1, *n1, b);
                add_opt(&mut mat, rw(*p2), Some(b), -ratio);
                add_opt(&mut mat, rw(*n2), Some(b), *ratio);
                add_opt(&mut mat, Some(b), rw(*p2), -ratio);
                add_opt(&mut mat, Some(b), rw(*n2), *ratio);
            }
            Kind::Bjt(bj) => {
                let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                for k in 0..3 {
                    if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                        let g = 1.0 / ohms[k].max(R_MIN);
                        let (ra, rb) = (rw(bj.nodes[k]), rw(bj.int_nodes[k]));
                        add_opt(&mut mat, ra, ra, g);
                        add_opt(&mut mat, rb, rb, g);
                        add_opt(&mut mat, ra, rb, -g);
                        add_opt(&mut mat, rb, ra, -g);
                    }
                }
            }
            _ => {}
        }
    }
    let mut a_lin = Vec::new();
    mat.copy_vals_into(&mut a_lin);
    mat.clear();

    // 3. Pre-resolve diagonal and per-element dynamic value slots.
    let slot_opt = |mat: &CircuitMatrix, r: Option<usize>, c: Option<usize>| -> usize {
        match (r, c) {
            (Some(r), Some(c)) => mat.find_slot(r, c).unwrap_or(usize::MAX),
            _ => usize::MAX,
        }
    };
    let cond_slots = |mat: &CircuitMatrix, a: Node, b: Node| -> [usize; 4] {
        let (ra, rb) = (rw(a), rw(b));
        [
            slot_opt(mat, ra, ra),
            slot_opt(mat, rb, rb),
            slot_opt(mat, ra, rb),
            slot_opt(mat, rb, ra),
        ]
    };
    let diag_slots: Vec<usize> = (1..nn).map(|k| mat.find_slot(k - 1, k - 1).unwrap_or(usize::MAX)).collect();
    let mut has_generic = false;
    let elem_slots: Vec<ElemSlots> = elems
        .iter()
        .map(|e| {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::V(_)
                | Kind::I(_)
                | Kind::Vcvs { .. }
                | Kind::Vccs { .. }
                | Kind::Ccvs { .. }
                | Kind::Cccs { .. }
                | Kind::Xfmr { .. }
                | Kind::Ammeter(_)
                | Kind::Voltmeter(_)
                | Kind::Zprobe { .. } => ElemSlots::StaticOnly,
                Kind::LossSum { dcp, dcn, .. } => ElemSlots::Cond(cond_slots(&mat, *dcp, *dcn)),
                Kind::R { a, b: q, .. } | Kind::C { a, b: q, .. } => ElemSlots::Cond(cond_slots(&mat, *a, *q)),
                Kind::Diode { a, k, .. } => ElemSlots::Cond(cond_slots(&mat, *a, *k)),
                Kind::Sw(s) => ElemSlots::Cond(cond_slots(&mat, s.d, s.s)),
                Kind::Pv(c) => ElemSlots::Cond(cond_slots(&mat, c.p, c.n)),
                Kind::Shockley(s) => ElemSlots::Cond(cond_slots(&mat, s.a, s.k)),
                Kind::Dcm(_)
                | Kind::Batt(_)
                | Kind::Tec(_)
                | Kind::MagPort { .. }
                | Kind::SatInd(_)
                | Kind::Solenoid(_) => ElemSlots::BranchDiag(mat.find_slot(b, b).unwrap_or(usize::MAX)),
                Kind::Ind(l) => {
                    let mut sl = [[usize::MAX; 2]; 2];
                    for w in 0..l.nw {
                        for j in 0..l.nw {
                            sl[w][j] = mat.find_slot(b + w, b + j).unwrap_or(usize::MAX);
                        }
                    }
                    ElemSlots::IndBlock(sl)
                }
                Kind::AvgLeg { dcp, dcn, out, .. } => ElemSlots::AvgLeg([
                    slot_opt(&mat, rw(*dcp), Some(b)),
                    slot_opt(&mat, rw(*dcn), Some(b)),
                    slot_opt(&mat, rw(*out), Some(b)),
                    slot_opt(&mat, Some(b), rw(*out)),
                    slot_opt(&mat, Some(b), rw(*dcp)),
                    slot_opt(&mat, Some(b), rw(*dcn)),
                ]),
                Kind::Pmsm(m) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat3(sl)
                }
                Kind::Im(m) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat3(sl)
                }
                Kind::Mosfet(m) => {
                    let mut sl = [[usize::MAX; 4]; 4];
                    for k in 0..4 {
                        for j in 0..4 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat4(sl)
                }
                Kind::Bjt(bj) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(bj.int_nodes[k]), rw(bj.int_nodes[j]));
                        }
                    }
                    ElemSlots::Bjt3(sl)
                }
                Kind::OpAmp(_)
                | Kind::Comparator(_)
                | Kind::Schmitt(_)
                | Kind::Gate(_)
                | Kind::Dff(_)
                | Kind::DLatch(_)
                | Kind::Clock(_)
                | Kind::Pattern(_)
                | Kind::Adc(_)
                | Kind::Dac(_) => {
                    has_generic = true;
                    ElemSlots::Generic
                }
            }
        })
        .collect();

    (mat, a_lin, diag_slots, elem_slots, has_generic)
}

#[inline]
fn add_cond_slots(vals: &mut [f64], sl: [usize; 4], g: f64) {
    if g == 0.0 {
        return;
    }
    if sl[0] != usize::MAX {
        vals[sl[0]] += g;
    }
    if sl[1] != usize::MAX {
        vals[sl[1]] += g;
    }
    if sl[2] != usize::MAX {
        vals[sl[2]] -= g;
    }
    if sl[3] != usize::MAX {
        vals[sl[3]] -= g;
    }
}

#[inline]
fn inj_z(z: &mut [f64], n: Node, i: f64) {
    if n != 0 {
        z[n - 1] += i;
    }
}

/// Stamps one element's dynamic matrix entries directly into pre-resolved raw value slots `vals`
/// and right-hand side `z` (static incidence entries are already copied from `a_lin`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn stamp_elem_fast(
    e: &Elem,
    slots: ElemSlots,
    vals: &mut [f64],
    z: &mut [f64],
    mode: Mode,
    t: f64,
    nn: usize,
    dc_scale: f64,
    ptc: bool,
) {
    let b = nn - 1 + e.br;
    let dc_src = matches!(mode, Mode::Dc) || ptc;
    let cf_opt = match mode {
        Mode::Dc => None,
        Mode::Tran { cf, .. } => Some(cf),
    };
    match slots {
        ElemSlots::StaticOnly => match &e.kind {
            Kind::V(s) => {
                let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
                z[b] += val;
            }
            Kind::I(s) => {
                let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
                inj_z(z, s.p, val);
                inj_z(z, s.n, -val);
            }
            _ => {}
        },
        ElemSlots::Cond(sl) => match &e.kind {
            Kind::R { r, .. } => add_cond_slots(vals, sl, 1.0 / r.max(R_MIN)),
            Kind::C { a, b: q, c, v0, vm, i0, .. } => {
                if let Mode::Tran { cf, .. } = mode {
                    add_cond_slots(vals, sl, cf.a0 * c);
                    let k = c * (cf.a1 * v0 + cf.a2 * vm) + cf.b1 * i0;
                    inj_z(z, *a, -k);
                    inj_z(z, *q, k);
                }
            }
            Kind::Diode { a, k, is, nvt, vd, id } => {
                let g = is / nvt * (vd / nvt).min(80.0).exp() + GMIN;
                let ieq = id - g * vd;
                add_cond_slots(vals, sl, g);
                inj_z(z, *a, -ieq);
                inj_z(z, *k, ieq);
            }
            Kind::Sw(s) => {
                let mut g_tot = 0.0;
                if s.has_tr() {
                    match s.spec.kind {
                        SwitchKind::Igbt => {
                            if s.tr_on {
                                let g = 1.0 / s.r_ce;
                                g_tot += g;
                                inj_z(z, s.d, g * s.v_ce0);
                                inj_z(z, s.s, -g * s.v_ce0);
                            } else {
                                g_tot += s.spec.g_off;
                            }
                        }
                        _ => g_tot += if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off },
                    }
                }
                if s.spec.diode.is_some() {
                    if s.d_on {
                        let g = 1.0 / s.rd;
                        g_tot += g;
                        inj_z(z, s.s, g * s.vf);
                        inj_z(z, s.d, -g * s.vf);
                    } else {
                        g_tot += s.spec.g_off;
                    }
                }
                add_cond_slots(vals, sl, g_tot);
            }
            Kind::Pv(c) => {
                let g = (-c.g_op).max(GMIN);
                let ieq = c.i_op - c.g_op * c.v0;
                add_cond_slots(vals, sl, g);
                inj_z(z, c.p, ieq);
                inj_z(z, c.n, -ieq);
            }
            Kind::Shockley(s) => {
                let (g, ieq) = s.companion_stamp();
                add_cond_slots(vals, sl, g);
                inj_z(z, s.a, -ieq);
                inj_z(z, s.k, ieq);
            }
            Kind::LossSum { g_sw, .. } => {
                if matches!(mode, Mode::Tran { .. }) && *g_sw > 0.0 {
                    add_cond_slots(vals, sl, *g_sw);
                }
            }
            _ => {}
        },
        ElemSlots::BranchDiag(slot) => match &e.kind {
            Kind::Dcm(m) => match mode {
                Mode::Dc => {
                    if slot != usize::MAX {
                        vals[slot] -= m.ra.max(R_MIN);
                    }
                    z[b] += m.k * m.mech.omega;
                }
                Mode::Tran { h, cf } => {
                    if slot != usize::MAX {
                        vals[slot] -= m.ra.max(R_MIN) + cf.a0 * m.la;
                    }
                    let w = m.mech.predict(t - h, h);
                    z[b] += m.k * w + m.la * (cf.a1 * m.i + cf.a2 * m.i_m) + cf.b1 * m.vl;
                }
            },
            Kind::Batt(bt) => {
                let (r, emf) = bt.thevenin(match mode {
                    Mode::Dc => None,
                    Mode::Tran { h, .. } => Some(h),
                });
                if slot != usize::MAX {
                    vals[slot] -= r.max(R_MIN);
                }
                z[b] += emf;
            }
            Kind::Tec(m) => {
                if slot != usize::MAX {
                    vals[slot] -= m.r.max(R_MIN);
                }
                z[b] += m.emf();
            }
            Kind::MagPort { r_th, v_th, r_dc, .. } => {
                let (r_eff, v_eff) = if dc_src { (r_dc.max(R_MIN), 0.0) } else { (r_th.max(R_MIN), *v_th) };
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += v_eff;
            }
            Kind::SatInd(s) => {
                let (r_eff, rhs) = s.branch_stamp(cf_opt);
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += rhs;
            }
            Kind::Solenoid(s) => {
                let (r_eff, rhs) = s.branch_stamp(cf_opt);
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += rhs;
            }
            _ => {}
        },
        ElemSlots::IndBlock(sl) => {
            if let Kind::Ind(l) = &e.kind {
                match mode {
                    Mode::Dc => {
                        for w in 0..l.nw {
                            let s = sl[w][w];
                            if s != usize::MAX {
                                vals[s] -= l.r[w].max(R_MIN);
                            }
                        }
                    }
                    Mode::Tran { cf, .. } => {
                        for w in 0..l.nw {
                            let mut rhs = cf.b1 * l.vl0[w];
                            for j in 0..l.nw {
                                let rr = if j == w { l.r[w].max(R_MIN) } else { 0.0 };
                                let s = sl[w][j];
                                if s != usize::MAX {
                                    vals[s] -= rr + cf.a0 * l.l[w][j];
                                }
                                rhs += l.l[w][j] * (cf.a1 * l.i0[j] + cf.a2 * l.im[j]);
                            }
                            z[b + w] += rhs;
                        }
                    }
                }
            }
        }
        ElemSlots::AvgLeg(sl) => {
            if let Kind::AvgLeg { duty, .. } = &e.kind {
                let d1 = 1.0 - *duty;
                if sl[0] != usize::MAX {
                    vals[sl[0]] -= *duty;
                }
                if sl[1] != usize::MAX {
                    vals[sl[1]] -= d1;
                }
                if sl[2] != usize::MAX {
                    vals[sl[2]] += 1.0;
                }
                if sl[3] != usize::MAX {
                    vals[sl[3]] += 1.0;
                }
                if sl[4] != usize::MAX {
                    vals[sl[4]] -= *duty;
                }
                if sl[5] != usize::MAX {
                    vals[sl[5]] -= d1;
                }
            }
        }
        ElemSlots::Mat3(sl) => {
            if let Mode::Tran { .. } = mode {
                let (nodes, y, ieq) = match &e.kind {
                    Kind::Pmsm(m) => (m.nodes, m.y, m.ieq),
                    Kind::Im(m) => (m.nodes, m.y, m.ieq),
                    _ => return,
                };
                let y3m = y3(y);
                let ie = super::machines::clarke_inv(ieq);
                for k in 0..3 {
                    inj_z(z, nodes[k], -ie[k]);
                    for j in 0..3 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y3m[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Mat4(sl) => {
            if let Kind::Mosfet(m) = &e.kind {
                let (y, rhs) = m.companion_stamp(cf_opt);
                for k in 0..4 {
                    inj_z(z, m.nodes[k], rhs[k]);
                    for j in 0..4 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Bjt3(sl) => {
            if let Kind::Bjt(bj) = &e.kind {
                let (y, rhs) = bj.companion_stamp_intrinsic(cf_opt);
                for k in 0..3 {
                    inj_z(z, bj.int_nodes[k], rhs[k]);
                    for j in 0..3 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Generic => {}
    }
}

// ----------------------------------------------------------------------------------- element stamps

fn stamp_elem(e: &Elem, st: &mut St, mode: Mode, t: f64, nn: usize, x: &[f64], dc_scale: f64, ptc: bool) {
    let b = nn - 1 + e.br;
    let rw = St::row;
    let dc_src = matches!(mode, Mode::Dc) || ptc;
    let cf_opt = match mode {
        Mode::Dc => None,
        Mode::Tran { cf, .. } => Some(cf),
    };
    let vol = |nd: Node| if nd == 0 { 0.0 } else { x.get(nd - 1).copied().unwrap_or(0.0) };
    match &e.kind {
        Kind::R { a, b: q, r, .. } => st.cond(*a, *q, 1.0 / r.max(R_MIN)),
        Kind::C { a, b: q, c, v0, vm, i0, .. } => {
            if let Mode::Tran { cf, .. } = mode {
                // i = c (a0 v + a1 v0 + a2 vm) + b1 i0 = g v + k: the constant part k flows out of a
                let g = cf.a0 * c;
                st.cond(*a, *q, g);
                let k = c * (cf.a1 * v0 + cf.a2 * vm) + cf.b1 * i0;
                st.inj(*a, -k);
                st.inj(*q, k);
            }
        }
        Kind::Ind(l) => {
            for w in 0..l.nw {
                let row = b + w;
                st.m(rw(l.p[w]), Some(row), 1.0);
                st.m(rw(l.n[w]), Some(row), -1.0);
                st.m(Some(row), rw(l.p[w]), 1.0);
                st.m(Some(row), rw(l.n[w]), -1.0);
                match mode {
                    Mode::Dc => st.m(Some(row), Some(row), -l.r[w].max(R_MIN)),
                    Mode::Tran { cf, .. } => {
                        // v = R i + L (a0 i + a1 i0 + a2 im) + b1 vl0
                        let mut rhs = cf.b1 * l.vl0[w];
                        for j in 0..l.nw {
                            let rr = if j == w { l.r[w].max(R_MIN) } else { 0.0 };
                            st.m(Some(row), Some(b + j), -(rr + cf.a0 * l.l[w][j]));
                            rhs += l.l[w][j] * (cf.a1 * l.i0[j] + cf.a2 * l.im[j]);
                        }
                        st.rhs(row, rhs);
                    }
                }
            }
        }
        Kind::V(s) => {
            let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
            st.m(rw(s.p), Some(b), 1.0);
            st.m(rw(s.n), Some(b), -1.0);
            st.m(Some(b), rw(s.p), 1.0);
            st.m(Some(b), rw(s.n), -1.0);
            st.rhs(b, val);
        }
        Kind::I(s) => {
            let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
            st.inj(s.p, val);
            st.inj(s.n, -val);
        }
        Kind::Vcvs { p, n, cp, cn, mu } => {
            st.m(rw(*p), Some(b), 1.0);
            st.m(rw(*n), Some(b), -1.0);
            st.m(Some(b), rw(*p), 1.0);
            st.m(Some(b), rw(*n), -1.0);
            st.m(Some(b), rw(*cp), -mu);
            st.m(Some(b), rw(*cn), *mu);
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            // current gm·(vcp − vcn) delivered out of p
            st.m(rw(*p), rw(*cp), -gm);
            st.m(rw(*p), rw(*cn), *gm);
            st.m(rw(*n), rw(*cp), *gm);
            st.m(rw(*n), rw(*cn), -gm);
        }
        Kind::Ccvs { p, n, sp, sn, rm } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b + 1), 1.0);
            st.m(rw(*n), Some(b + 1), -1.0);
            st.m(Some(b + 1), rw(*p), 1.0);
            st.m(Some(b + 1), rw(*n), -1.0);
            st.m(Some(b + 1), Some(b), -rm);
        }
        Kind::Cccs { p, n, sp, sn, beta } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b), -beta);
            st.m(rw(*n), Some(b), *beta);
        }
        Kind::Xfmr { p1, n1, p2, n2, ratio } => {
            st.m(rw(*p1), Some(b), 1.0);
            st.m(rw(*n1), Some(b), -1.0);
            st.m(rw(*p2), Some(b), -ratio);
            st.m(rw(*n2), Some(b), *ratio);
            st.m(Some(b), rw(*p1), 1.0);
            st.m(Some(b), rw(*n1), -1.0);
            st.m(Some(b), rw(*p2), -ratio);
            st.m(Some(b), rw(*n2), *ratio);
        }
        Kind::Diode { a, k, is, nvt, vd, id } => {
            let g = is / nvt * (vd / nvt).min(80.0).exp() + GMIN;
            let ieq = id - g * vd;
            st.cond(*a, *k, g);
            st.inj(*a, -ieq);
            st.inj(*k, ieq);
        }
        Kind::Sw(s) => {
            if s.has_tr() {
                match s.spec.kind {
                    SwitchKind::Igbt => {
                        if s.tr_on {
                            let g = 1.0 / s.r_ce;
                            st.cond(s.d, s.s, g);
                            st.inj(s.d, g * s.v_ce0);
                            st.inj(s.s, -g * s.v_ce0);
                        } else {
                            st.cond(s.d, s.s, s.spec.g_off);
                        }
                    }
                    _ => st.cond(s.d, s.s, if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off }),
                }
            }
            if s.spec.diode.is_some() {
                // anode = source, cathode = drain
                if s.d_on {
                    let g = 1.0 / s.rd;
                    st.cond(s.d, s.s, g);
                    st.inj(s.s, g * s.vf);
                    st.inj(s.d, -g * s.vf);
                } else {
                    st.cond(s.d, s.s, s.spec.g_off);
                }
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            st.m(rw(*dcp), Some(b), -duty);
            st.m(rw(*dcn), Some(b), -(1.0 - duty));
            st.m(rw(*out), Some(b), 1.0);
            st.m(Some(b), rw(*out), 1.0);
            st.m(Some(b), rw(*dcp), -duty);
            st.m(Some(b), rw(*dcn), -(1.0 - duty));
        }
        Kind::Dcm(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
            match mode {
                Mode::Dc => {
                    st.m(Some(b), Some(b), -m.ra.max(R_MIN));
                    st.rhs(b, m.k * m.mech.omega);
                }
                Mode::Tran { h, cf } => {
                    st.m(Some(b), Some(b), -(m.ra.max(R_MIN) + cf.a0 * m.la));
                    let w = m.mech.predict(t - h, h);
                    st.rhs(b, m.k * w + m.la * (cf.a1 * m.i + cf.a2 * m.i_m) + cf.b1 * m.vl);
                }
            }
        }
        Kind::Ammeter(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
        }
        Kind::Batt(bt) => {
            let (r, emf) = bt.thevenin(match mode {
                Mode::Dc => None,
                Mode::Tran { h, .. } => Some(h),
            });
            st.m(rw(bt.p), Some(b), 1.0);
            st.m(rw(bt.n), Some(b), -1.0);
            st.m(Some(b), rw(bt.p), 1.0);
            st.m(Some(b), rw(bt.n), -1.0);
            st.m(Some(b), Some(b), -r.max(R_MIN));
            st.rhs(b, emf);
        }
        Kind::Tec(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
            st.m(Some(b), Some(b), -m.r.max(R_MIN));
            st.rhs(b, m.emf());
        }
        Kind::Pv(c) => {
            // I(V) ≈ i_op + g_op·(V − v0) delivered into p (g_op = dI/dV < 0)
            let g = (-c.g_op).max(GMIN);
            let ieq = c.i_op - c.g_op * c.v0;
            st.cond(c.p, c.n, g);
            st.inj(c.p, ieq);
            st.inj(c.n, -ieq);
        }
        Kind::Pmsm(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Im(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Mosfet(m) => m.stamp(st, cf_opt),
        Kind::Bjt(bj) => bj.stamp(st, cf_opt),
        Kind::Shockley(s) => s.stamp(st),
        Kind::OpAmp(o) => o.stamp(st, b, cf_opt),
        Kind::Comparator(c) => c.stamp(st, vol(c.vdd), vol(c.vss), cf_opt),
        Kind::Schmitt(s) => s.stamp(st, vol(s.vdd), vol(s.vss), cf_opt),
        Kind::Gate(g) => g.stamp(st, vol(g.vdd), vol(g.vss), cf_opt),
        Kind::Dff(d) => d.stamp(st, vol(d.vdd), vol(d.vss), cf_opt),
        Kind::DLatch(l) => l.stamp(st, vol(l.vdd), vol(l.vss), cf_opt),
        Kind::Clock(c) => {
            if dc_src && dc_scale != 1.0 {
                let mut c_scaled = c.clone();
                c_scaled.v_lo *= dc_scale;
                c_scaled.v_hi *= dc_scale;
                c_scaled.stamp(st, t, true);
            } else {
                c.stamp(st, t, dc_src);
            }
        }
        Kind::Pattern(p) => {
            if dc_src && dc_scale != 1.0 {
                let mut p_scaled = p.clone();
                p_scaled.v_lo *= dc_scale;
                p_scaled.v_hi *= dc_scale;
                p_scaled.stamp(st, t, true);
            } else {
                p.stamp(st, t, dc_src);
            }
        }
        Kind::Adc(a) => a.stamp(st, cf_opt),
        Kind::Dac(d) => {
            if dc_src && dc_scale != 1.0 {
                let mut d_scaled = d.clone();
                d_scaled.v_target *= dc_scale;
                d_scaled.stamp(st, true);
            } else {
                d.stamp(st, dc_src);
            }
        }
        Kind::SatInd(s) => s.stamp(st, b, cf_opt),
        Kind::Solenoid(s) => s.stamp(st, b, cf_opt),
        Kind::MagPort { p, n, r_th, v_th, r_dc, .. } => {
            st.m(rw(*p), Some(b), 1.0);
            st.m(rw(*n), Some(b), -1.0);
            st.m(Some(b), rw(*p), 1.0);
            st.m(Some(b), rw(*n), -1.0);
            let (r_eff, v_eff) = if dc_src { (r_dc.max(R_MIN), 0.0) } else { (r_th.max(R_MIN), *v_th) };
            st.m(Some(b), Some(b), -r_eff);
            st.rhs(b, v_eff);
        }
        Kind::LossSum { dcp, dcn, g_sw, .. } => {
            if matches!(mode, Mode::Tran { .. }) && *g_sw > 0.0 {
                st.cond(*dcp, *dcn, *g_sw);
            }
        }
        Kind::Voltmeter(_) | Kind::Zprobe { .. } => {}
    }
}

/// Three-terminal Norton equivalent: current into the machine at terminal k = Σ Y3[k][j] v_j + i_eq[k].
fn stamp_norton(st: &mut St, nodes: [Node; 3], y: [[f64; 2]; 2], ieq: [f64; 2]) {
    let y3m = y3(y);
    let ie = super::machines::clarke_inv(ieq);
    for k in 0..3 {
        for j in 0..3 {
            st.m(St::row(nodes[k]), St::row(nodes[j]), y3m[k][j]);
        }
        st.inj(nodes[k], -ie[k]);
    }
}

// ----------------------------------------------------------------------------------- outputs

/// Emits (label, unit, value) of an element's channels from its committed state.
pub fn emit(e: &Elem, x: &[f64], nn: usize, t: f64, f: &mut dyn FnMut(&str, &str, f64)) {
    let vol = |n: Node| if n == 0 { 0.0 } else { x.get(n - 1).copied().unwrap_or(0.0) };
    let br = nn - 1 + e.br;
    let cur = |k: usize| x.get(br + k).copied().unwrap_or(0.0);
    match &e.kind {
        Kind::R { a, b, r, heat, .. } => {
            let v = vol(*a) - vol(*b);
            f("voltage", "V", v);
            f("current", "A", v / r.max(R_MIN));
            f("power", "W", v * v / r.max(R_MIN));
            if let Some(h) = heat {
                f("resistance", "Ω", *r);
                f("temperature", "°C", h.t);
                f("heat energy", "J", h.e);
                if let Some(hy) = &h.hyst {
                    f("contacts closed", "-", if hy.closed { 1.0 } else { 0.0 });
                    f("switching operations", "-", hy.ops as f64);
                }
            }
        }
        Kind::C { a, b, c, i, .. } => {
            let v = vol(*a) - vol(*b);
            if super::piezo::emit(&e.tag, *c, v, *i, f) {
                return;
            }
            f("voltage", "V", v);
            f("current", "A", *i);
            f("energy", "J", 0.5 * c * v * v);
        }
        Kind::Ind(l) => {
            f("current", "A", cur(0));
            f("voltage", "V", vol(l.p[0]) - vol(l.n[0]));
            if l.nw > 1 {
                f("current 2", "A", cur(1));
                f("voltage 2", "V", vol(l.p[1]) - vol(l.n[1]));
            }
            let (i1, i2) = (cur(0), if l.nw > 1 { cur(1) } else { 0.0 });
            f("energy", "J", 0.5 * (l.l[0][0] * i1 * i1 + 2.0 * l.l[0][1] * i1 * i2 + l.l[1][1] * i2 * i2));
            if let Some(h) = &l.heat {
                f("winding resistance", "Ω", l.r[0]);
                f("winding temperature", "°C", h.t);
                f("winding loss", "W", h.p);
            }
        }
        Kind::V(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", -cur(0));
            f("power delivered", "W", -cur(0) * (vol(s.p) - vol(s.n)));
            f("energy delivered", "J", s.e_del);
        }
        Kind::I(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", s.wave.eval(t));
            f("power delivered", "W", s.wave.eval(t) * (vol(s.p) - vol(s.n)));
            f("energy delivered", "J", s.e_del);
        }
        Kind::Vcvs { p, n, .. } | Kind::Ccvs { p, n, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", -cur(if matches!(e.kind, Kind::Ccvs { .. }) { 1 } else { 0 }));
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", gm * (vol(*cp) - vol(*cn)));
        }
        Kind::Cccs { p, n, beta, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", beta * cur(0));
        }
        Kind::Xfmr { p1, n1, p2, n2, .. } => {
            f("primary voltage", "V", vol(*p1) - vol(*n1));
            f("secondary voltage", "V", vol(*p2) - vol(*n2));
            f("primary current", "A", cur(0));
        }
        Kind::Diode { a, k, id, .. } => {
            f("voltage", "V", vol(*a) - vol(*k));
            f("current", "A", *id);
        }
        Kind::Sw(s) => {
            if s.spec.kind == SwitchKind::Diode {
                // a diode is wired with d = cathode, s = anode: report anode -> cathode like the Shockley diode
                f("voltage", "V", -s.v_ds);
                f("current", "A", s.i_d - s.i_tr);
            } else {
                f("voltage Vds", "V", s.v_ds);
                f("current", "A", s.i_tr - s.i_d);
            }
            if s.spec.kind != SwitchKind::Ideal {
                f("junction temperature", "°C", s.tj);
                let tt = t.max(1e-12);
                let sw = s.e_on + s.e_off + s.e_rr;
                if !e.detail {
                    f("total loss (average)", "W", (sw + s.e_cond) / tt);
                    return;
                }
                f("conduction loss", "W", s.p_cond);
                f("switching loss (average)", "W", sw / tt);
                f("total loss (average)", "W", (sw + s.e_cond) / tt);
                f("turn-on energy", "J", s.e_on);
                f("turn-off energy", "J", s.e_off);
                f("recovery energy", "J", s.e_rr);
                f("conduction energy", "J", s.e_cond);
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            f("duty", "-", *duty);
            f("output voltage", "V", vol(*out) - vol(*dcn));
            f("output current", "A", -cur(0));
            f("DC link voltage", "V", vol(*dcp) - vol(*dcn));
        }
        Kind::Pmsm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("id", "A", m.idq[0]);
            f("iq", "A", m.idq[1]);
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.idq[0].hypot(m.idq[1]));
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(lr) = e.pmsm_lut.as_deref() {
                f("flux linkage psi_d", "Wb", m.psi[0]);
                f("flux linkage psi_q", "Wb", m.psi[1]);
                f("stator core loss", "W", lr.p_stator_core);
                f("rotor loss", "W", lr.p_rotor);
                f("winding AC loss", "W", lr.p_winding_ac);
                f("total loss", "W", m.p_cu + lr.p_winding_ac + lr.p_stator_core + lr.p_rotor);
            }
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
            f("phase voltage a", "V", m.vabc[0] - (m.vabc[0] + m.vabc[1] + m.vabc[2]) / 3.0);
        }
        Kind::Im(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.iab[0].hypot(m.iab[1]));
            f("rotor flux", "Wb", m.psi_r());
            f("stator flux", "Wb", m.x[0].hypot(m.x[1]));
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
        }
        Kind::Batt(b) => {
            f("terminal voltage", "V", b.v);
            f("current (discharge +)", "A", b.i);
            f("power (discharge +)", "W", b.v * b.i);
            f("state of charge", "%", 100.0 * b.soc);
            f("open-circuit voltage", "V", b.ocv_pack());
            for (k, rc) in b.rc.iter().enumerate() {
                f(if k == 0 { "RC 1 voltage" } else { "RC 2 voltage" }, "V", rc.v);
            }
            f("heat generation", "W", b.p_heat);
            f("heat energy", "J", b.e_heat);
            f("charge delivered", "A·h", b.ah / 3600.0);
            f("energy delivered", "W·h", b.e_out / 3600.0);
            if let Some(h) = &b.heat {
                f("temperature", "°C", h.t);
                f("series resistance R0", "Ω", b.r0);
            }
        }
        Kind::Pv(c) => {
            f("voltage", "V", c.v);
            f("current", "A", c.i);
            f("power", "W", c.v * c.i);
            f("irradiance", "W/m²", c.g);
            f("energy", "W·h", c.e / 3600.0);
            f("cell temperature", "°C", c.temp());
        }
        Kind::Tec(m) => {
            f("voltage", "V", m.v);
            f("current", "A", m.i);
            f("electrical power", "W", m.v * m.i);
            f("cooling power Q_c", "W", m.q_c);
            f("heat rejected Q_h", "W", m.q_h);
            let pe = m.v * m.i;
            // COP only while the module is driven: an electrical power below 1e-3 of the heat flows is
            // the leakage of a switched-off module, where Q_c / P is meaningless (it would reach 1e8)
            let driven = pe > 1e-12 && pe > 1e-3 * (m.q_c.abs() + m.q_h.abs());
            f("COP", "-", if driven { m.q_c / pe } else { 0.0 });
            f("generated power", "W", (-pe).max(0.0));
            f("generator efficiency", "-", if pe < -1e-12 && m.q_h < 0.0 { pe / m.q_h } else { 0.0 });
            f("hot side temperature", "K", m.t_h);
            f("cold side temperature", "K", m.t_c);
            f("temperature difference", "K", m.t_h - m.t_c);
            f("Seebeck voltage", "V", m.emf());
            f("electrical energy", "J", m.e_el);
        }
        Kind::Dcm(m) if m.linear => {
            f("velocity", "m/s", m.mech.omega);
            f("displacement", "m", m.mech.theta);
            f("volume velocity", "m³/s", m.sd * m.mech.omega);
            f("force", "N", m.te);
            f("Bl", "T·m", m.k);
            f("current", "A", m.i);
            f("voltage", "V", m.v);
            f("back EMF", "V", m.k * m.mech.omega);
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("coil temperature", "°C", h.t);
                f("coil resistance", "Ω", m.ra);
            }
        }
        Kind::Dcm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("armature current", "A", m.i);
            f("armature voltage", "V", m.v);
            f("back EMF", "V", m.k * m.mech.omega);
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.ra);
            }
        }
        Kind::Voltmeter(m) => {
            f("voltage", "V", m.val);
            f("RMS (running)", "V", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "V", m.acc / t.max(1e-12));
        }
        Kind::Ammeter(m) => {
            f("current", "A", m.val);
            f("RMS (running)", "A", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "A", m.acc / t.max(1e-12));
            f("power (V·I to ground)", "W", m.pw);
            f("average power", "W", m.e / t.max(1e-12));
            f("energy", "J", m.e);
        }
        Kind::Zprobe { .. } => {}
        Kind::LossSum { .. } => {
            f("conduction loss (average)", "W", 0.0);
            f("switching loss (average)", "W", 0.0);
            f("total loss (average)", "W", 0.0);
            f("peak junction temperature", "°C", 0.0);
        }
        Kind::Mosfet(m) => {
            let (vd, vg, vs, vb) = (vol(m.nodes[0]), vol(m.nodes[1]), vol(m.nodes[2]), vol(m.nodes[3]));
            if m.params.is_pmos {
                f("Vsd", "V", vs - vd);
                f("Vsg", "V", vs - vg);
                f("Vbs", "V", vb - vs);
                f("Isd", "A", -m.eval.ids);
            } else {
                f("Vds", "V", vd - vs);
                f("Vgs", "V", vg - vs);
                f("Vbs", "V", vb - vs);
                f("Ids", "A", m.eval.ids);
            }
            f("gm", "S", m.eval.gm);
            f("gds", "S", m.eval.gds);
            f("power", "W", m.eval.p_diss);
            f("Tj", "°C", m.tj);
        }
        Kind::Bjt(bj) => {
            let (vc, vb, ve) = (vol(bj.nodes[0]), vol(bj.nodes[1]), vol(bj.nodes[2]));
            if bj.params.is_pnp {
                f("Vec", "V", ve - vc);
                f("Veb", "V", ve - vb);
            } else {
                f("Vce", "V", vc - ve);
                f("Vbe", "V", vb - ve);
            }
            f("Ic", "A", bj.i_term[0]);
            f("Ib", "A", bj.i_term[1]);
            f("Ie", "A", bj.i_term[2]);
            f("power", "W", bj.total_power());
            f("Tj", "°C", bj.tj);
        }
        Kind::Shockley(s) => {
            f("voltage", "V", vol(s.a) - vol(s.k));
            f("current", "A", s.i_tot);
            f("power", "W", s.p_cond);
            f("energy", "J", s.e_cond);
            if s.heat.is_some() {
                f("Tj", "°C", s.tj);
            }
        }
        Kind::OpAmp(o) => {
            f("vout", "V", vol(o.out));
            f("vid", "V", vol(o.inp) - vol(o.inm));
            f("iout", "A", o.i_out);
            f("power", "W", o.p_diss);
            if let Some(h) = &o.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Comparator(c) => {
            f("vout", "V", vol(c.out));
            f("vid", "V", vol(c.inp) - vol(c.inm));
            f("state", "-", if c.high { 1.0 } else { 0.0 });
            f("iout", "A", c.i_out);
        }
        Kind::Schmitt(s) => {
            f("vin", "V", vol(s.in_pin));
            f("vout", "V", vol(s.out));
            f("state", "-", if s.target_high() { 1.0 } else { 0.0 });
        }
        Kind::Gate(g) => {
            f("vout", "V", vol(g.out));
            f("logic_out", "-", if g.logic_out { 1.0 } else { 0.0 });
            f("i_vdd", "A", g.i_vdd);
            f("power", "W", g.p_gate);
            if let Some(h) = &g.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Dff(d) => {
            f("q", "V", vol(d.q));
            f("qn", "V", vol(d.qn));
            f("logic_q", "-", if d.logic_q { 1.0 } else { 0.0 });
            f("violations", "-", d.violations as f64);
            f("power", "W", d.p_diss);
            if let Some(h) = &d.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::DLatch(l) => {
            f("q", "V", vol(l.q));
            f("qn", "V", vol(l.qn));
            f("logic_q", "-", if l.logic_q { 1.0 } else { 0.0 });
            f("power", "W", l.p_diss);
            if let Some(h) = &l.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Clock(c) => {
            let v = vol(c.out) - vol(c.vss);
            f("voltage", "V", v);
            f("logic", "-", if c.logic(t) { 1.0 } else { 0.0 });
            f("current", "A", (c.eval(t) - v) / c.rout.max(R_MIN));
        }
        Kind::Pattern(p) => {
            let vs = vol(p.vss);
            for b in 0..p.width.min(8) {
                let lbl = match b {
                    0 => "b0",
                    1 => "b1",
                    2 => "b2",
                    3 => "b3",
                    4 => "b4",
                    5 => "b5",
                    6 => "b6",
                    _ => "b7",
                };
                f(lbl, "V", vol(p.pins[b]) - vs);
            }
            f("bus", "-", p.eval_bus(t) as f64);
        }
        Kind::Adc(a) => {
            let vn = vol(a.vref_n);
            f("code", "-", a.code as f64);
            f("word", "-", a.sig_out);
            f("v_in", "V", vol(a.in_pin) - vn);
            for b in 0..(a.bits as usize).min(12) {
                let lbl = match b {
                    0 => "b0",
                    1 => "b1",
                    2 => "b2",
                    3 => "b3",
                    4 => "b4",
                    5 => "b5",
                    6 => "b6",
                    7 => "b7",
                    8 => "b8",
                    9 => "b9",
                    10 => "b10",
                    _ => "b11",
                };
                f(lbl, "V", vol(a.bit_pins[b]) - vn);
            }
        }
        Kind::Dac(d) => {
            f("vout", "V", vol(d.out) - vol(d.vref_n));
            f("code", "-", d.code as f64);
            f("iout", "A", d.i_out);
        }
        Kind::SatInd(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", cur(0));
            f("flux linkage", "Wb", s.psi_op);
            f("inductance L_diff", "H", s.ld_op);
            f("core loss", "W", s.p_core);
            f("copper loss", "W", s.p_cu);
            if let Some(h) = &s.heat {
                f("temperature", "°C", h.t);
                f("winding resistance", "Ω", s.r);
            }
        }
        Kind::Solenoid(s) => {
            let v = vol(s.p) - vol(s.n);
            let i = cur(0);
            f("voltage", "V", v);
            f("current", "A", i);
            f("flux linkage", "Wb", s.eval.psi);
            f("force", "N", s.eval.f_em);
            f("position", "m", s.mech.theta);
            f("velocity", "m/s", s.mech.omega);
            f("copper loss", "W", s.p_cu);
            f("power", "W", v * i);
            if let Some(h) = &s.heat {
                f("temperature", "°C", h.t);
                f("coil resistance", "Ω", s.r);
            }
        }
        Kind::MagPort { p, n, .. } => {
            let v = vol(*p) - vol(*n);
            let i = cur(0);
            f("voltage", "V", v);
            f("current", "A", i);
            f("power", "W", v * i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5 V step into R = 1 kΩ, C = 1 µF (τ = 1 ms); nodes: 1 source, 2 capacitor.
    fn rc(opts: Options, h: f64, t_end: f64) -> (f64, Circuit) {
        let src = Src { p: 1, n: 0, wave: Waveform::Dc(5.0), ac_mag: 0.0, ac_phase: 0.0, last: 5.0, e_del: 0.0, p_prev: 0.0 };
        let elems = vec![
            Elem::new("V", "", Kind::V(src)),
            Elem::new("R", "", Kind::R { a: 1, b: 2, r: 1e3, r0: 1e3, heat: None }),
            Elem::new("C", "", Kind::C { a: 2, b: 0, c: 1e-6, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0 }),
        ];
        let mut c = Circuit::new(3, elems, vec![], vec![], opts).unwrap();
        c.init().unwrap();
        let n = (t_end / h).round() as usize;
        let mut err = 0.0f64;
        for k in 1..=n {
            c.advance(h).unwrap();
            let t = k as f64 * h;
            err = err.max((c.x[1] - 5.0 * (1.0 - (-t / 1e-3).exp())).abs());
        }
        (err, c)
    }

    /// Two diodes in series (junction node 2, 100 V across them, R to ground at the junction) and a third, independent
    /// diode on node 3 (50 V): the peak voltages are taken only from solutions in which the device and its series
    /// partner are consistent, and a wrong state of one device does not stop the others.
    #[test]
    fn peak_values_per_device_exclude_the_series_partner_of_a_wrong_state() {
        let vs = |p: usize, v: f64| Kind::V(Src { p, n: 0, wave: Waveform::Dc(v), ac_mag: 0.0, ac_phase: 0.0, last: v, e_del: 0.0, p_prev: 0.0 });
        let dio = |d: usize, s: usize| Kind::Sw(Sw::new(d, s, Gate::Off, SwitchSpec::diode(0.7, 0.01), 25.0));
        let elems = vec![
            Elem::new("V1", "", vs(1, 100.0)),
            Elem::new("V2", "", vs(3, 50.0)),
            Elem::new("D1", "", dio(1, 2)),
            Elem::new("D2", "", dio(2, 0)),
            Elem::new("D3", "", dio(3, 0)),
            Elem::new("R", "", Kind::R { a: 2, b: 0, r: 1e3, r0: 1e3, heat: None }),
        ];
        let mut c = Circuit::new(4, elems, vec![], vec![], opts(CircuitMethod::TrBdf2, 1e-4)).unwrap();
        assert_eq!(c.partners[2], vec![3], "D1 and D2 share the junction node");
        assert_eq!(c.partners[3], vec![2]);
        assert!(c.partners[4].is_empty(), "D3 touches no other switch");
        c.init().unwrap();
        c.advance(1e-4).unwrap();
        let pk = |c: &Circuit, i: usize| if let Kind::Sw(s) = &c.elems[i].kind { s.v_peak } else { f64::NAN };
        assert!(pk(&c, 4) > 49.0 && pk(&c, 2) > 0.0, "peaks recorded in the consistent state: {} {}", pk(&c, 4), pk(&c, 2));
        for i in [2, 3, 4] {
            if let Kind::Sw(s) = &mut c.elems[i].kind {
                s.v_peak = 0.0;
            }
        }
        // D2 conducts in the state but its current is zero: the state is wrong for the solution
        if let Kind::Sw(s) = &mut c.elems[3].kind {
            s.d_on = true;
        }
        c.commit(1e-4, Coef::be(1e-4));
        assert_eq!(pk(&c, 3), 0.0, "the device with the wrong state records no peak");
        assert_eq!(pk(&c, 2), 0.0, "its series partner records no peak");
        assert!(pk(&c, 4) > 49.0, "an unrelated device still records its peak: {}", pk(&c, 4));
    }

    fn opts(method: CircuitMethod, h: f64) -> Options {
        Options { method, step: h, ..Options::default() }
    }

    /// Halving the step divides the error of a second-order method by about 4, of backward Euler by 2.
    #[test]
    fn rc_step_convergence_order() {
        for (m, lo, hi) in [(CircuitMethod::BackwardEuler, 1.7, 2.4), (CircuitMethod::Trapezoidal, 3.2, 5.0), (CircuitMethod::Bdf2, 3.0, 5.5), (CircuitMethod::TrBdf2, 3.2, 5.5)] {
            let (e1, _) = rc(opts(m, 1e-4), 1e-4, 3e-3);
            let (e2, _) = rc(opts(m, 5e-5), 5e-5, 3e-3);
            let ratio = e1 / e2;
            assert!(ratio > lo && ratio < hi, "{m:?}: error ratio {ratio} (errors {e1:e}, {e2:e})");
        }
    }

    /// The adaptive step reaches the end of the interval exactly, meets the tolerance and needs few steps.
    #[test]
    fn rc_adaptive_error_control() {
        let mut o = opts(CircuitMethod::TrBdf2, 1e-5);
        o.adaptive = true;
        let src = Src { p: 1, n: 0, wave: Waveform::Dc(5.0), ac_mag: 0.0, ac_phase: 0.0, last: 5.0, e_del: 0.0, p_prev: 0.0 };
        let elems = vec![
            Elem::new("V", "", Kind::V(src)),
            Elem::new("R", "", Kind::R { a: 1, b: 2, r: 1e3, r0: 1e3, heat: None }),
            Elem::new("C", "", Kind::C { a: 2, b: 0, c: 1e-6, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0 }),
        ];
        let mut c = Circuit::new(3, elems, vec![], vec![], o).unwrap();
        c.init().unwrap();
        // one advance over the whole run: the controller chooses the steps, the end is hit exactly
        c.advance(5e-3).unwrap();
        assert!((c.t - 5e-3).abs() < 1e-15);
        let exact = 5.0 * (1.0 - (-5.0f64).exp());
        assert!((c.x[1] - exact).abs() < 2e-2, "adaptive result {} vs {exact}", c.x[1]);
        assert!(c.stats.steps < 200, "{} steps", c.stats.steps);
        // Micro-step integrated source energy must match analytic C·V²·(1 - e^{-t/τ}) with no double-counting on retries.
        let e_exact = 1e-6 * 25.0 * (1.0 - (-5.0f64).exp());
        let e_del = if let Kind::V(s) = &c.elems[0].kind { s.e_del } else { f64::NAN };
        assert!((e_del - e_exact).abs() / e_exact < 1e-2, "adaptive source energy {e_del:e} vs {e_exact:e}");
    }

    /// Snapshot capture and restore preserve all dynamic scalars bit-for-bit on elements carrying
    /// heap tables/waveforms/switches without reallocating or replacing those immutable heap buffers.
    #[test]
    fn snapshot_restore_preserves_dynamic_state_for_heap_elements() {
        use super::super::cells::{Batt, Rc as BattRc};
        use super::super::devices::preset;
        use super::super::semi::{CoreLossParams, PchipSpline, SatIndModel, SatInductorParams};

        let table_wave = Waveform::Func(FnSpec::Table {
            pts: vec![[0.0, 0.0], [1e-4, 12.0], [5e-3, 12.0]],
        });
        let src = Src { p: 1, n: 0, wave: table_wave, ac_mag: 0.0, ac_phase: 0.0, last: 0.0, e_del: 0.0, p_prev: 0.0 };

        let sw_spec = preset("Generic 100 V / 40 A Si MOSFET").expect("MOSFET preset");
        let mut sw = Sw::new(1, 2, Gate::Off, sw_spec, 25.0);
        sw.gate_on = true;

        let spline = PchipSpline::new_odd(&[[0.0, 0.0], [1.0, 1e-3], [5.0, 3e-3]], 1e-6).unwrap();
        let sat_params = SatInductorParams {
            model: SatIndModel::PsiTable(spline),
            r0: 0.2,
            tc_r: 0.00393,
            t_ref: 25.0,
            core_loss: CoreLossParams::default(),
        };
        let sat = SatInductorState::new(sat_params, 2, 3, 0.0, 25.0);

        let batt = Batt {
            p: 4,
            n: 0,
            ocv: FnSpec::Table { pts: vec![[0.0, 3.0], [1.0, 4.2]] },
            ns: 3.0,
            q: 3600.0,
            soc: 0.8,
            r0: 0.05,
            r0_ref: 0.05,
            rc: vec![BattRc { r: 0.02, r_ref: 0.02, c: 200.0, v: 0.05 }],
            dudt: 0.0,
            i: 0.0,
            v: 0.0,
            p_heat: 0.0,
            e_heat: 0.0,
            ah: 0.0,
            e_out: 0.0,
            heat: None,
        };

        let elems = vec![
            Elem::new("V_tbl", "", Kind::V(src)),
            Elem::new("M1", "", Kind::Sw(sw)),
            Elem::new("L_sat", "", Kind::SatInd(sat)),
            Elem::new("R_load", "", Kind::R { a: 3, b: 0, r: 10.0, r0: 10.0, heat: None }),
            Elem::new("B1", "", Kind::Batt(batt)),
            Elem::new("R_batt", "", Kind::R { a: 4, b: 0, r: 5.0, r0: 5.0, heat: None }),
            Elem::new(
                "Loss",
                "",
                Kind::LossSum { idx: vec![1], dcp: 0, dcn: 0, tau_sw: 1e-4, e_sw_prev: 0.0, e_sw_pool: 0.0, g_sw: 0.0, p_sw_prev: 0.0 },
            ),
        ];

        let mut c = Circuit::new(5, elems, vec![], vec![], opts(CircuitMethod::TrBdf2, 1e-4)).unwrap();
        c.init().unwrap();
        for _ in 0..3 {
            c.advance(1e-4).unwrap();
        }

        // Record immutable heap backing pointers before snapshot/restore.
        let wave_ptr = match &c.elems[0].kind {
            Kind::V(Src { wave: Waveform::Func(FnSpec::Table { pts }), .. }) => pts.as_ptr(),
            _ => unreachable!(),
        };
        let spline_ptr = match &c.elems[2].kind {
            Kind::SatInd(s) => match &s.params.model {
                SatIndModel::PsiTable(sp) => sp.x.as_ptr(),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        let loss_ptr = match &c.elems[6].kind {
            Kind::LossSum { idx, .. } => idx.as_ptr(),
            _ => unreachable!(),
        };

        let t_ref = c.t;
        c.take_snapshot(t_ref);
        let snap_kinds_ptr = c.snap.kinds.as_ptr();

        // Capture expected dynamic states at snapshot time.
        let (v_last, v_e, v_p) = match &c.elems[0].kind {
            Kind::V(s) => (s.last, s.e_del, s.p_prev),
            _ => unreachable!(),
        };
        let (sw_tj, sw_ec, sw_vp, sw_gate) = match &c.elems[1].kind {
            Kind::Sw(s) => (s.tj, s.e_cond, s.v_peak, s.gate_on),
            _ => unreachable!(),
        };
        let (sat_i0, sat_psi0, sat_ecu) = match &c.elems[2].kind {
            Kind::SatInd(s) => (s.i0, s.psi0, s.e_cu),
            _ => unreachable!(),
        };
        let (b_soc, b_rcv, b_ah) = match &c.elems[4].kind {
            Kind::Batt(b) => (b.soc, b.rc[0].v, b.ah),
            _ => unreachable!(),
        };

        // Run one real stage without overwriting `c.snap` (mutating every dynamic state via MNA solve + commit),
        // then roll back to `t_ref`.
        c.run_stage(Coef::be(1e-4), 1e-4, t_ref, t_ref + 1e-4, false).unwrap();
        assert!(c.t > t_ref);
        c.restore_snapshot();
        assert_eq!(c.t, t_ref);
        match &c.elems[0].kind {
            Kind::V(s) => {
                assert_eq!(s.last, v_last);
                assert_eq!(s.e_del, v_e);
                assert_eq!(s.p_prev, v_p);
            }
            _ => unreachable!(),
        }
        match &c.elems[1].kind {
            Kind::Sw(s) => {
                assert_eq!(s.tj, sw_tj);
                assert_eq!(s.e_cond, sw_ec);
                assert_eq!(s.v_peak, sw_vp);
                assert_eq!(s.gate_on, sw_gate);
            }
            _ => unreachable!(),
        }
        match &c.elems[2].kind {
            Kind::SatInd(s) => {
                assert_eq!(s.i0, sat_i0);
                assert_eq!(s.psi0, sat_psi0);
                assert_eq!(s.e_cu, sat_ecu);
            }
            _ => unreachable!(),
        }
        match &c.elems[4].kind {
            Kind::Batt(b) => {
                assert_eq!(b.soc, b_soc);
                assert_eq!(b.rc[0].v, b_rcv);
                assert_eq!(b.ah, b_ah);
            }
            _ => unreachable!(),
        }

        // Re-take snapshot (verifying in-place reuse of `snap.kinds`), perturb scalars, and restore again.
        c.take_snapshot(t_ref);
        assert_eq!(c.snap.kinds.as_ptr(), snap_kinds_ptr, "snap.kinds buffer reused in-place");

        if let Kind::V(s) = &mut c.elems[0].kind { s.e_del += 99.0; s.last = -123.0; }
        if let Kind::Sw(s) = &mut c.elems[1].kind { s.tj = 150.0; s.gate_on = !sw_gate; s.e_cond += 5.0; }
        if let Kind::SatInd(s) = &mut c.elems[2].kind { s.psi0 = -9.0; s.i0 = 42.0; }
        if let Kind::Batt(b) = &mut c.elems[4].kind { b.soc = 0.1; b.rc[0].v = 1.23; }

        c.restore_snapshot();
        assert_eq!(c.t, t_ref);
        match &c.elems[0].kind {
            Kind::V(s) => {
                assert_eq!(s.e_del, v_e);
                assert_eq!(s.last, v_last);
                if let Waveform::Func(FnSpec::Table { pts }) = &s.wave {
                    assert_eq!(pts.as_ptr(), wave_ptr);
                }
            }
            _ => unreachable!(),
        }
        match &c.elems[1].kind {
            Kind::Sw(s) => {
                assert_eq!(s.tj, sw_tj);
                assert_eq!(s.gate_on, sw_gate);
                assert_eq!(s.e_cond, sw_ec);
            }
            _ => unreachable!(),
        }
        match &c.elems[2].kind {
            Kind::SatInd(s) => {
                assert_eq!(s.psi0, sat_psi0);
                assert_eq!(s.i0, sat_i0);
                if let SatIndModel::PsiTable(sp) = &s.params.model {
                    assert_eq!(sp.x.as_ptr(), spline_ptr);
                }
            }
            _ => unreachable!(),
        }
        match &c.elems[4].kind {
            Kind::Batt(b) => {
                assert_eq!(b.soc, b_soc);
                assert_eq!(b.rc[0].v, b_rcv);
            }
            _ => unreachable!(),
        }
        match &c.elems[6].kind {
            Kind::LossSum { idx, .. } => {
                assert_eq!(idx.as_ptr(), loss_ptr);
                assert_eq!(idx.as_slice(), &[1]);
            }
            _ => unreachable!(),
        }
    }
}

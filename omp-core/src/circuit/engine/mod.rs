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

mod ac_dc;
mod snap;
mod solve;
mod stamp;
mod transient;

#[cfg(test)]
mod tests;

pub use snap::Stats;
pub use stamp::emit;

use super::control::{Controller, Leg};
use super::devices::{SwitchKind, SwitchSpec};
use super::linalg::{CircuitMatrix, DEFAULT_SPARSE_THRESHOLD};
use super::logic::{
    AdcModel, ClockGen, ComparatorModel, DLatchModel, DacModel, DffModel, LogicGateModel, OpAmpModel, PatternGen,
    SchmittModel,
};
use super::machines::{Dcm, Im, Pmsm};
use super::semi::{BjtState, EkvmosState, MnaSink, SatInductorState, ShockleyState, SolenoidState};
use super::thermal::Heat;
use super::waveform::Waveform;
use crate::model::CircuitMethod;
use snap::Snap;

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
    /// winding resistances at the reference temperature, optional parallel core-loss resistance across
    /// primary (p[0], n[0]) [Ω] (0 = lossless), and the thermal model of the winding / core
    pub r0: [f64; 2],
    pub r_core: f64,
    pub heat: Option<Heat>,
}

/// Converter thermal-network hub (`el_half_bridge`, `el_hbridge`, `el_inverter3`).
/// Placed with empty tag (`e.tag = ""`) so `thermal_net::Runtime` automatically attaches its `heat`
/// interface via `heat_of`/`take_heat`/`set_heat_temp`.
#[derive(Clone, Debug)]
pub struct ConvHeatState {
    pub sw_idx: Vec<usize>,
    pub avg_idx: Vec<usize>,
    pub dcp: Node,
    pub dcn: Node,
    pub fsw: f64,
    pub r_on0: f64,
    pub tc_r: f64,
    pub e_sw: f64,
    pub i_ref: f64,
    pub v_ref: f64,
    pub g_loss: f64,
    pub p_cond: f64,
    pub p_sw: f64,
    pub e_cond: f64,
    pub e_sw_acc: f64,
    pub p_cond_prev: f64,
    pub p_sw_prev: f64,
    pub heat: Heat,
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
                    if self.tr_on {
                        (v - self.v_ce0) / self.r_ce
                    } else {
                        self.spec.g_off * v
                    }
                }
                _ => {
                    if self.gate_on {
                        v / self.r_on
                    } else {
                        self.spec.g_off * v
                    }
                }
            }
        } else {
            0.0
        };
        let i_d = match self.spec.diode {
            Some(_) => {
                if self.d_on {
                    (-v - self.vf) / self.rd
                } else {
                    self.spec.g_off * (-v)
                }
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
                SwitchKind::Igbt => {
                    if self.tr_on {
                        1.0 / self.r_ce
                    } else {
                        self.spec.g_off
                    }
                }
                _ => {
                    if self.gate_on {
                        1.0 / self.r_on
                    } else {
                        self.spec.g_off
                    }
                }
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
    R {
        a: Node,
        b: Node,
        r: f64,
        r0: f64,
        heat: Option<Heat>,
    },
    /// `v0`, `vm`: internal capacitor voltage at the last two points, `i0`: current at the last point;
    /// optional series resistance `esr` [Ω] (0 = ideal) and external/lumped thermal node `heat`.
    C {
        a: Node,
        b: Node,
        c: f64,
        esr: f64,
        ic: f64,
        v0: f64,
        vm: f64,
        i0: f64,
        i: f64,
        heat: Option<Heat>,
    },
    Ind(Ind),
    V(Src),
    I(Src),
    Vcvs {
        p: Node,
        n: Node,
        cp: Node,
        cn: Node,
        mu: f64,
    },
    Vccs {
        p: Node,
        n: Node,
        cp: Node,
        cn: Node,
        gm: f64,
    },
    Ccvs {
        p: Node,
        n: Node,
        sp: Node,
        sn: Node,
        rm: f64,
    },
    Cccs {
        p: Node,
        n: Node,
        sp: Node,
        sn: Node,
        beta: f64,
    },
    Xfmr {
        p1: Node,
        n1: Node,
        p2: Node,
        n2: Node,
        ratio: f64,
    },
    /// Shockley diode (Newton)
    Diode {
        a: Node,
        k: Node,
        is: f64,
        nvt: f64,
        vd: f64,
        id: f64,
    },
    Sw(Sw),
    /// averaged converter leg: v_out = d·v_dc+ + (1 − d)·v_dc− − r_on·i_out
    AvgLeg {
        dcp: Node,
        dcn: Node,
        out: Node,
        leg: usize,
        duty: f64,
        r_on: f64,
    },
    Pmsm(Pmsm),
    Im(Im),
    Dcm(Dcm),
    Voltmeter(Meter),
    Ammeter(Meter),
    /// impedance probe (AC analysis): no circuit equations
    Zprobe {
        p: Node,
        n: Node,
    },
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
    /// live Doyle–Fuller–Newman P2D / SPMe Li-ion cell (Thevenin branch)
    P2dCell(Box<super::cells::LiveP2dCell>),
    /// live PEMFC / SOFC / PEMWE electrochemical stack (nonlinear Thevenin branch)
    FuelCell(Box<super::cells::LiveFuelCell>),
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
    MagPort {
        p: Node,
        n: Node,
        br: usize,
        r_th: f64,
        v_th: f64,
        r_dc: f64,
        i: f64,
        v: f64,
    },
    /// Converter thermal-network hub for `el_half_bridge`, `el_hbridge`, `el_inverter3`.
    ConvHeat(ConvHeatState),
    /// Two-way 3D mechanical coupling port for `el_piezo` when `mech_a`/`mech_b` is wired.
    PiezoPort(crate::circuit::piezo::MechPort),
}

/// Mutable thermal node of a component, if it has one.
pub fn heat_mut(kind: &mut Kind) -> Option<&mut Heat> {
    match kind {
        Kind::R { heat, .. } | Kind::C { heat, .. } => heat.as_mut(),
        Kind::Ind(l) => l.heat.as_mut(),
        Kind::ConvHeat(ch) => Some(&mut ch.heat),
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
        Kind::C { heat: Some(h), .. } => {
            h.set_temp(t);
        }
        Kind::Ind(l) => {
            if let Some(h) = &mut l.heat {
                h.set_temp(t);
                let f = h.factor();
                for w in 0..l.nw {
                    l.r[w] = l.r0[w] * f;
                }
            }
        }
        Kind::ConvHeat(ch) => {
            ch.heat.set_temp(t);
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
        Kind::R { heat, .. } | Kind::C { heat, .. } => heat.as_ref(),
        Kind::Ind(l) => l.heat.as_ref(),
        Kind::ConvHeat(ch) => Some(&ch.heat),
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
        let mm = [[-m.rs * g[0][0], -m.rs * g[0][1] + we], [-m.rs * g[1][0] - we, -m.rs * g[1][1]]];
        let c = [-m.rs * i_off[0], -m.rs * i_off[1]];

        // Exact nonlinear derivative at the start of the step
        let f0 = [m.vdq[0] - m.rs * m.idq[0] + we * m.psi[1], m.vdq[1] - m.rs * m.idq[1] - we * m.psi[0]];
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

        let i0 = [g[0][0] * p0[0] + g[0][1] * p0[1] + i_off[0], g[1][0] * p0[0] + g[1][1] * p0[1] + i_off[1]];
        let ad = [
            [g[0][0] * s[0][0] + g[0][1] * s[1][0], g[0][0] * s[0][1] + g[0][1] * s[1][1]],
            [g[1][0] * s[0][0] + g[1][1] * s[1][0], g[1][0] * s[0][1] + g[1][1] * s[1][1]],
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
            | Kind::P2dCell(_)
            | Kind::FuelCell(_)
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
        if v != 0.0
            && let (Some(r), Some(c)) = (r, c)
        {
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
        if i != 0.0
            && let Some(r) = Self::row(n)
        {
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
        if val != 0.0
            && let (Some(r), Some(c)) = (Self::row(r_node), Self::row(c_node))
        {
            self.a.add(r, c, val);
        }
    }
    #[inline]
    fn add_rhs(&mut self, node: Node, val: f64) {
        if val != 0.0
            && let Some(r) = Self::row(node)
        {
            self.z[r] += val;
        }
    }
    #[inline]
    fn add_br_mat(&mut self, br_row: usize, col_node: Node, val: f64) {
        if val != 0.0
            && let Some(c) = Self::row(col_node)
        {
            self.a.add(br_row, c, val);
        }
    }
    #[inline]
    fn add_mat_br(&mut self, row_node: Node, br_col: usize, val: f64) {
        if val != 0.0
            && let Some(r) = Self::row(row_node)
        {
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
    /// Averaged converter leg 7 slots `[dcp_b, dcn_b, out_b, b_out, b_dcp, b_dcn, b_b]`.
    AvgLeg([usize; 7]),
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
    /// Optional opt-in list of `(node_id, net_name)` recorded as `Net <name> | voltage [V]` channels.
    pub recorded_nets: Vec<(Node, String)>,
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

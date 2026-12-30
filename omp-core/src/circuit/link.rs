//! Glue between the model map and the circuit engine: connectivity → circuit nodes, building the
//! netlist from the `el_*` components, model checks, the electro-mechanical co-simulation with
//! Chrono shafts, the AC sweep of the Steady State study and result metrics.

use super::control::{Afe, Controller, CtrlKind, Dab, DcDrive, Foc, Leg, Modulation, Vhz};
use super::defs::SQUARE_WAVE;
use super::devices::{self, DiodeSpec, ImportedDevice, LossSpec, SwitchKind, SwitchSpec, ThermalSpec};
use super::engine::{self as eng, Circuit, Elem, Gate, Ind, Kind, Meter, Options, Src, Sw, heat_of};
use super::logic::{
    AdcModel, ClockGen, ComparatorModel, DLatchModel, DacModel, DffModel, EdgeKind, GateFunc, LogicGateModel,
    OpAmpModel, OpAmpParams, PatternGen, ResetMode, SchmittModel,
};
use super::machines::{Dcm, Im, Mech, Pmsm};
use super::params::{
    ElAfeCtrlParams, ElBatteryParams, ElCapacitorParams, ElCccsParams, ElCcvsParams, ElCoupledInductorsParams,
    ElDabCtrlParams, ElDcCtrlParams, ElFocParams, ElISourceParams, ElIdealTransformerParams, ElInductorParams,
    ElPeltierParams, ElPiezoParams, ElPvParams, ElPwmParams, ElResistorParams, ElSwitchParams, ElThermostatParams,
    ElTransformerParams, ElVSourceParams, ElVccsParams, ElVcvsParams, ElVhzParams,
};
use super::semi::{
    BhCurve as SemiBhCurve, BjtParams, BjtState, CoreLossParams, EkvmosParams, EkvmosState, Lut2d, PchipSpline,
    SatIndModel, SatInductorParams, SatInductorState, ShockleyParams, ShockleyState, SolenoidMag, SolenoidParams,
    SolenoidState,
};
use super::thermal::Heat;
use super::waveform::{Carrier, Waveform};
use crate::assemble::{Built, Ctx, Probe};
use crate::comp_def::Domain;
use crate::dsu::Dsu;
use crate::issue::Issue;
use crate::library;
use crate::model::{FnSpec, Project, Study, Value};
use crate::nets::{NetSpec, Nets as KernelNets, number_with_reference};
use crate::params::P;
use num_complex::Complex64;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

/// Standardized scalar interface signal history for multi-rate co-simulation extrapolation
/// (Busch 2016, ZAMM 96(9):1061–1081; Arnold et al. 2013).
///
/// Tracks the three most recent sample values `(u0, u_m1, u_m2)` and previous macro step `h_m1` [s].
/// Over the current macro step `s in [0, h]`:
/// - Smooth regime: First-Order Hold (FOH) `u(s) = u0 + ((u0 - u_m1) / h_m1) * s`, raising
///   coupling convergence from O(H) to O(H^2).
/// - Discontinuity / event / kink regime: drops automatically to Zero-Order Hold (ZOH) `u(s) = u0`
///   when `event_zoh == true`, fewer than two samples are recorded, `h_m1 <= 0`, or the second-difference
///   kink indicator triggers: `|u0 - 2*u_m1 + u_m2| > 0.25 * (|u0 - u_m1| + floor)`.
#[derive(Clone, Copy, Debug)]
pub struct InterfaceHistory {
    pub u0: f64,
    pub u_m1: f64,
    pub u_m2: f64,
    pub h_m1: f64,
    pub event_zoh: bool,
    pub samples: u8,
    pub floor: f64,
}

impl Default for InterfaceHistory {
    fn default() -> Self {
        Self::new(1e-6)
    }
}

impl InterfaceHistory {
    pub fn new(floor: f64) -> Self {
        Self { u0: 0.0, u_m1: 0.0, u_m2: 0.0, h_m1: 0.0, event_zoh: false, samples: 0, floor: floor.max(1e-12) }
    }

    /// Records a new sample `u` obtained after advancing by `h_prev` [s].
    pub fn push(&mut self, u: f64, h_prev: f64) {
        if !u.is_finite() {
            return;
        }
        self.u_m2 = self.u_m1;
        self.u_m1 = self.u0;
        self.u0 = u;
        self.h_m1 = if h_prev > 0.0 && h_prev.is_finite() { h_prev } else { 0.0 };
        self.samples = self.samples.saturating_add(1).min(3);
    }

    /// Arms a one-step order drop to ZOH after a detected discontinuity or event crossing.
    pub fn mark_event(&mut self) {
        self.event_zoh = true;
    }

    /// Clears the one-step ZOH order-drop flag once the safe ZOH step has been consumed.
    pub fn clear_event(&mut self) {
        self.event_zoh = false;
    }

    /// True when the second-difference kink indicator detects a slope discontinuity.
    pub fn is_kink(&self) -> bool {
        if self.samples < 3 {
            return false;
        }
        let d2 = (self.u0 - 2.0 * self.u_m1 + self.u_m2).abs();
        let d1 = (self.u0 - self.u_m1).abs();
        d2 > 0.25 * (d1 + self.floor.max(1e-12))
    }

    /// Evaluates the interface signal at offset `s in [0, h]` [s] into the current macro step `h` [s],
    /// using FOH when smooth and dropping to ZOH when `event_zoh` is armed or a kink is detected.
    pub fn extrapolate(&self, s: f64, h: f64) -> f64 {
        if self.event_zoh
            || self.samples < 2
            || self.h_m1 <= 1e-15
            || self.is_kink()
            || !s.is_finite()
            || !h.is_finite()
        {
            return self.u0;
        }
        let sc = s.clamp(0.0, h.max(0.0));
        self.u0 + ((self.u0 - self.u_m1) / self.h_m1) * sc
    }

    /// Exact step-averaged value `(1/h) * ∫_0^h u(s) ds` over a macro step of length `h` [s].
    pub fn mean_over_step(&self, h: f64) -> f64 {
        self.extrapolate(0.5 * h, h)
    }
}

/// Coupling of a machine to a Chrono shaft: the machine element, the shaft and the externally
/// driven torque item.
#[derive(Clone, Debug)]
pub struct MotorLink {
    pub elem: usize,
    pub shaft: i32,
    pub item: i32,
    /// reaction shaft turning with the body wired to the housing interface (the machine sees the speed relative to it)
    pub housing: Option<i32>,
    /// angle of the shaft relative to the housing at the start [rad]: the machine's rotor angle is counted from there
    /// (0 for a translational coil, whose position is the shaft coordinate itself)
    pub theta0: f64,
    /// linearized electromagnetic damping dT/dω of the machine [N·m·s]: implicit part of the torque, held by a damper
    /// between the shaft and its reaction shaft (0: none, the whole torque is applied explicitly)
    pub damp: f64,
}

/// One mechanical end of a mechanically coupled `el_piezo` stack (`mech_a` or `mech_b`).
#[derive(Clone, Debug)]
pub enum PiezoMechEnd {
    /// Translational shaft attached to a rigid body (via `ChShaftBodyTranslation`) or the ground shaft.
    /// `body` stores the rigid-body id (when not ground) so step 0 reads the body's true initial velocity
    /// before Chrono enforces the shaft–body constraint on the first dynamics step.
    Shaft { sid: i32, body: Option<i32> },
    /// Elastic FEA face node ids (axial displacement/velocity averaged along `axis`; force distributed equally).
    FeNodes(Vec<i32>),
}

/// Two-way 3D mechanical coupling of one `el_piezo` stack to Chrono bodies / ground / FE faces.
#[derive(Clone, Debug)]
pub struct PiezoMechLink {
    /// Index of the [`Kind::PiezoPort`] element in `circuit.elems`.
    pub elem: usize,
    /// Unit axial direction of the stack in world coordinates (positive pushes `mech_b` away from `mech_a`).
    pub axis: [f64; 3],
    pub end_a: PiezoMechEnd,
    pub end_b: PiezoMechEnd,
    /// Initial relative axial position `x_B(0) − x_A(0)` [m] subtracted so stroke starts at 0.
    pub x0: f64,
    /// Cumulative displacement `Σ v̄_k·dt` [m] already transferred into the circuit as charge `n·x_sent`,
    /// closing the discrete charge conservation law `q = C₀·V + n·x` with zero DC drift.
    pub x_sent: f64,
    /// When both ends are shafts, Chrono `ChShaftsAppliedTorque` (`type = 12`) between `end_b` and `end_a`
    /// applying `F_em = n·V_avg − k·h` (elastic `k` and damping `c` sit implicitly in `ChShaftsTorsionSpringDamper`).
    pub item: Option<i32>,
    /// Optional single-end shaft actuators used when one end is an FE face and the other is a rigid body.
    pub item_a: Option<i32>,
    pub item_b: Option<i32>,
}

/// Stamped circuit port referencing an electrostatics / conduction FE part.
pub struct ElectroCircuitPort {
    pub post: std::sync::Arc<crate::fe::electro::Post>,
    /// Circuit node index per electrode `0..ne` (`0` = ground).
    pub nodes: Vec<usize>,
    /// Stamped conductance resistor branches `(elem_idx, k, j)` (`k == j` => diagonal shunt to ground,
    /// `j > k` => branch `-G[k][j]` between `nodes[k]` and `nodes[j]`).
    pub r_branches: Vec<(usize, usize, usize)>,
}

/// The circuit of a model with its Chrono coupling.
pub struct Runtime {
    pub circuit: Circuit,
    pub links: Vec<MotorLink>,
    /// Two-way 3D mechanical couplings for `el_piezo` components with `mech_a` or `mech_b` wired.
    pub piezo_mech: Vec<PiezoMechLink>,
    /// impedance probes: (component, node p, node n)
    pub zprobes: Vec<(String, usize, usize)>,
    /// no Chrono components besides the circuit (a dummy shaft keeps the Chrono clock running)
    pub pure: bool,
    /// electrodes of electrostatics parts wired to the circuit: (Chrono function of the electrode potential,
    /// circuit node), set to the node voltage after every circuit step
    pub electrodes: Vec<(i32, usize)>,
    /// Stamped electrostatics / conduction FE circuit ports for static Picard voltage and `G(T)` refresh.
    pub electro_ports: Vec<ElectroCircuitPort>,
    /// open-loop converter leg indices by component name (converters without an attached controller)
    pub(crate) conv_legs: HashMap<String, Vec<usize>>,
    /// Thevenin companion ports for `mag_mmf` / `mag_winding` components wired to `Domain::Electric`
    pub mag_ports: Vec<crate::mag::link::MagCircuitPort>,
    /// Bouc–Wen hysteresis states of piezo stacks (`el_piezo` with hysteresis), advanced after every circuit step
    pub piezo: Vec<super::piezo::Hyst>,
    saved_waves: HashMap<String, Waveform>,
    saved_ctrl: HashMap<(String, String), Option<FnSpec>>,
    saved_legs: HashMap<(String, String), Vec<Option<FnSpec>>>,
    saved_loads: HashMap<String, FnSpec>,
    live_locked: HashSet<(String, String)>,
    /// Standardized FOH/ZOH shaft-speed histories for multi-rate motor coupling.
    pub(crate) motor_omega_hist: Vec<InterfaceHistory>,
    /// Cumulative thermostat switching count from previous macro step (event localization).
    pub(crate) last_thermostat_ops: u64,
    /// Previous and latest signed `el_thermostat` temperature margin `T - T_thresh` [K].
    pub(crate) prev_thermostat_margin: Option<f64>,
    pub(crate) last_thermostat_margin: Option<f64>,
    pub(crate) last_thermostat_dt: f64,
    /// Live electrochemistry (`echem_p2d_cell`, `echem_fuel_cell`) thermal-network attachments:
    /// `(comp_id, circuit_elem_idx, thermal_ext_idx)`.
    pub(crate) echem_thermal: Vec<(u32, usize, usize)>,
}

impl Runtime {
    /// Returns the latest circuit node voltages [V] for every electrode of `post` if it is wired
    /// to this circuit (empty slice semantics when not wired).
    pub fn electro_wired_voltages(&self, post: &crate::fe::electro::Post) -> Vec<f64> {
        let Some(port) = self
            .electro_ports
            .iter()
            .find(|p| std::ptr::eq(p.post.as_ref(), post) || p.post.name == post.name)
        else {
            return vec![];
        };
        port.nodes
            .iter()
            .map(|&nd| if nd == 0 { 0.0 } else { self.circuit.x.get(nd - 1).copied().unwrap_or(0.0) })
            .collect()
    }

    /// Updates stamped conductance resistor branches `Kind::R` for all temperature-dependent
    /// electrostatics/conduction FE ports from `Post::current_cond_matrix()`. Returns `true` if
    /// any resistance changed by more than `1e-10` relative.
    pub fn refresh_electro_conductances(&mut self) -> bool {
        let mut changed = false;
        for port in &self.electro_ports {
            if !port.post.has_sigma_tc() || port.r_branches.is_empty() {
                continue;
            }
            let Some(g_mat) = port.post.current_cond_matrix() else { continue };
            for &(elem_idx, k, j) in &port.r_branches {
                let g = if j == k { g_mat[k].iter().sum::<f64>() } else { -g_mat[k][j] };
                if g > 0.0 && g.is_finite() {
                    let r_new = 1.0 / g;
                    if let Some(Elem { kind: Kind::R { r, r0, .. }, .. }) = self.circuit.elems.get_mut(elem_idx) {
                        if (*r - r_new).abs() > 1e-10 * r.abs().max(r_new.abs()).max(1e-30) {
                            changed = true;
                        }
                        *r = r_new;
                        *r0 = r_new;
                    }
                }
            }
        }
        changed
    }

    /// Advances the circuit by `dt` [s], optionally deferring output channel collection when
    /// `collect_outputs` is `false` until [`Runtime::flush_outputs`] is called.
    #[inline]
    pub fn step_ex(&mut self, dt: f64, collect_outputs: bool) -> Result<(), String> {
        self.circuit.advance_ex(dt, collect_outputs)
    }

    /// Flushes any deferred circuit output channel collection into [`Circuit::out`].
    #[inline]
    pub fn flush_outputs(&mut self) {
        self.circuit.ensure_collected();
    }

    /// Reads 3D mechanical positions/velocities of all coupled `el_piezo` stacks from Chrono,
    /// computes the charge-conserving step-averaged extension rate `v̄ = (x_pred − x_sent) / dt`
    /// (with `x_pred = x + v·dt + ½·a·dt²`), and loads `i_em = n·v̄` into each [`Kind::PiezoPort`]
    /// before the circuit advances over `[t0, t0 + dt]`.
    pub fn prepare_piezo_mech(&mut self, sim: &mut crate::chrono::Sim, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        for pl in &mut self.piezo_mech {
            let axis = pl.axis;
            let read_end = |sim: &mut crate::chrono::Sim, end: &PiezoMechEnd| -> (f64, f64, f64) {
                match end {
                    PiezoMechEnd::Shaft { sid, body } => {
                        if let Some(bid) = *body {
                            // Read the attached rigid body's true position, velocity, and acceleration along the
                            // stack axis directly. `ChShaftBodyTranslation` is a velocity-only constraint whose
                            // auxiliary shaft starts at `speed0 = 0`, so HHT's first step leaves a permanent
                            // `-(1 − β/γ)·v₀·dt` offset in `shaft.pos` and a startup impulse in `shaft.acc`.
                            let b = sim.body_get(bid);
                            let aw = crate::assemble::qrot([b[3], b[4], b[5], b[6]], axis);
                            let p = b[0] * aw[0] + b[1] * aw[1] + b[2] * aw[2];
                            let v = b[7] * aw[0] + b[8] * aw[1] + b[9] * aw[2];
                            let a = b[13] * aw[0] + b[14] * aw[1] + b[15] * aw[2];
                            (p, v, a)
                        } else {
                            let s = sim.shaft_get(*sid);
                            (s[0], s[1], s[2])
                        }
                    }
                    PiezoMechEnd::FeNodes(nodes) => {
                        let states = sim.nodes_state(nodes);
                        if states.is_empty() {
                            return (0.0, 0.0, 0.0);
                        }
                        let inv = 1.0 / states.len() as f64;
                        let mut x = 0.0;
                        let mut v = 0.0;
                        for st in &states {
                            x += st[0] * axis[0] + st[1] * axis[1] + st[2] * axis[2];
                            v += st[3] * axis[0] + st[4] * axis[1] + st[5] * axis[2];
                        }
                        (x * inv, v * inv, 0.0)
                    }
                }
            };
            let (xa, va, aa) = read_end(sim, &pl.end_a);
            let (xb, vb, ab) = read_end(sim, &pl.end_b);
            let x = (xb - xa) - pl.x0;
            let v = vb - va;
            let a = ab - aa;
            let x_pred = x + v * dt + 0.5 * a * dt * dt;
            let v_bar = (x_pred - pl.x_sent) / dt;
            pl.x_sent = x_pred;
            if let Some(Elem { kind: Kind::PiezoPort(mp), .. }) = self.circuit.elems.get_mut(pl.elem) {
                mp.x = x;
                mp.v = v;
                mp.v_bar = v_bar;
                mp.v_int = 0.0;
            }
        }
    }

    /// Pushes step-averaged piezoelectric axial forces from all coupled `el_piezo` stacks back
    /// into Chrono rigid-body translational shafts and/or FE face nodes after the circuit advances.
    pub fn scatter_piezo_mech(&mut self, sim: &mut crate::chrono::Sim, dt: f64) {
        for pl in &self.piezo_mech {
            let Some(Elem { kind: Kind::PiezoPort(mp), .. }) = self.circuit.elems.get(pl.elem) else {
                continue;
            };
            let v_avg = if dt > 0.0 { mp.v_int / dt } else { mp.v_prev };
            if let Some(item) = pl.item {
                // Both ends are rigid-body / ground shafts: k and c are implicit in Chrono's shaft spring-damper,
                // so only the electromechanical + hysteresis force F_em = n·V_avg − k·h is applied here.
                sim.shaft_torque_set(item, mp.em_force(v_avg));
            } else {
                // At least one end is an FE face: apply total axial force F_act = n·V_avg − k·(x + h) − c·v.
                let f_tot = mp.total_force(v_avg);
                match &pl.end_a {
                    PiezoMechEnd::FeNodes(nodes) if !nodes.is_empty() => {
                        let f_each = -f_tot / nodes.len() as f64;
                        let vecs = vec![[f_each * pl.axis[0], f_each * pl.axis[1], f_each * pl.axis[2]]; nodes.len()];
                        let _ = sim.nodes_ext_force(nodes, &vecs);
                    }
                    PiezoMechEnd::Shaft { .. } => {
                        if let Some(ia) = pl.item_a {
                            sim.shaft_torque_set(ia, -f_tot);
                        }
                    }
                    _ => {}
                }
                match &pl.end_b {
                    PiezoMechEnd::FeNodes(nodes) if !nodes.is_empty() => {
                        let f_each = f_tot / nodes.len() as f64;
                        let vecs = vec![[f_each * pl.axis[0], f_each * pl.axis[1], f_each * pl.axis[2]]; nodes.len()];
                        let _ = sim.nodes_ext_force(nodes, &vecs);
                    }
                    PiezoMechEnd::Shaft { .. } => {
                        if let Some(ib) = pl.item_b {
                            sim.shaft_torque_set(ib, f_tot);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn summary(&self) -> String {
        let s = &self.circuit.stats;
        // drives that were voltage- or current-limited for a noticeable share of the run: one note line each
        let notes: String = self.circuit.limit_notes().into_iter().map(|n| format!("\n{n}")).collect();
        format!(
            "circuit: {} nodes, {} elements, {} ({}) with sub-step {} s, {} solver steps ({} repeated), {} iterations, {} switching events{}{notes}",
            self.circuit.n_nodes,
            self.circuit.elems.len(),
            self.circuit.opts.method.name(),
            if self.circuit.opts.adaptive { "adaptive" } else { "fixed step" },
            crate::model::fmt_num(self.circuit.h_sub),
            s.steps,
            s.rejected,
            s.iterations,
            s.events,
            if s.unconverged > 0 {
                format!(", {} steps without full convergence of the switch states", s.unconverged)
            } else {
                String::new()
            }
        )
    }

    /// Scalar results: losses and temperatures of power devices, meter averages.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let t = self.circuit.t.max(1e-12);
        for e in &self.circuit.elems {
            let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
            match &e.kind {
                Kind::Sw(s) if s.spec.kind != SwitchKind::Ideal => {
                    out.push((name.clone(), "average conduction loss".into(), s.e_cond / t, "W".into()));
                    out.push((
                        name.clone(),
                        "average switching loss".into(),
                        (s.e_on + s.e_off + s.e_rr) / t,
                        "W".into(),
                    ));
                    out.push((name, "peak junction temperature".into(), s.tj_max, "°C".into()));
                }
                Kind::Mosfet(m) => {
                    out.push((name.clone(), "average power".into(), m.e_diss / t, "W".into()));
                    out.push((name, "peak junction temperature".into(), m.tj_max, "°C".into()));
                }
                Kind::Bjt(q) => {
                    out.push((name.clone(), "average power".into(), q.e_diss / t, "W".into()));
                    out.push((name, "peak junction temperature".into(), q.tj_max, "°C".into()));
                }
                Kind::Shockley(d) => {
                    out.push((name.clone(), "average conduction loss".into(), d.e_cond / t, "W".into()));
                    out.push((name, "peak junction temperature".into(), d.tj_max, "°C".into()));
                }
                Kind::Dff(d) if d.violations > 0 => {
                    out.push((name, "timing violations".into(), d.violations as f64, "-".into()));
                }
                Kind::SatInd(s) => {
                    out.push((name.clone(), "average copper loss".into(), s.e_cu / t, "W".into()));
                    out.push((name, "average core loss".into(), s.e_core / t, "W".into()));
                }
                Kind::Solenoid(s) => {
                    out.push((name, "average copper loss".into(), s.e_cu / t, "W".into()));
                }
                Kind::Ammeter(m) => {
                    out.push((name.clone(), "average power".into(), m.e / t, "W".into()));
                    out.push((name, "RMS current".into(), (m.acc2 / t).sqrt(), "A".into()));
                }
                Kind::Voltmeter(m) => out.push((name, "RMS voltage".into(), (m.acc2 / t).sqrt(), "V".into())),
                _ => {}
            }
            if let Some(h) = heat_of(&e.kind) {
                let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
                out.push((name.clone(), "average heat dissipation".into(), h.e / t, "W".into()));
                out.push((name, "peak temperature".into(), h.t_max, "°C".into()));
            }
        }
        // drive controllers: share of the run spent at the voltage (DAB: phase-shift) and current limits
        for c in &self.circuit.ctrls {
            let l = c.kind.limits();
            if l.t_run > 0.0 {
                let v_name = if matches!(c.kind, CtrlKind::Dab(_)) {
                    "phase-shift-limited share of the run"
                } else {
                    "voltage-limited share of the run"
                };
                out.push((c.comp.clone(), v_name.into(), 100.0 * l.t_v / l.t_run, "%".into()));
                out.push((
                    c.comp.clone(),
                    "current-limited share of the run".into(),
                    100.0 * l.t_i / l.t_run,
                    "%".into(),
                ));
                out.push((c.comp.clone(), "largest demand per limit".into(), l.peak_v, "-".into()));
            }
        }
    }
}

impl Runtime {
    /// Makes the voltage or current source `comp` a DC source of value `v`, or drives an `el_dac`'s
    /// external normalized signal input `sig_in` (control blocks). False when the component is not
    /// such a circuit element.
    pub fn set_source(&mut self, comp: &str, v: f64) -> bool {
        if self.live_locked.contains(&(comp.to_string(), "dc".to_string())) {
            return true;
        }
        let mut ok = false;
        for e in self.circuit.elems.iter_mut().filter(|e| e.comp == comp) {
            match &mut e.kind {
                Kind::V(s) | Kind::I(s) => {
                    s.wave = super::waveform::Waveform::Dc(v);
                    ok = true;
                }
                Kind::Dac(d) => {
                    d.ext_sig = Some(v);
                    ok = true;
                }
                _ => {}
            }
        }
        ok
    }

    /// Sets the reference of the drive controller `comp` (control blocks): the speed [rpm] or torque [N·m] of a
    /// FOC Controller, the speed [rpm] of a DC Drive Controller, the stator frequency [Hz] of a V/Hz Controller.
    /// False when the component is not such a controller of the circuit.
    pub fn set_reference(&mut self, comp: &str, v: f64) -> bool {
        let mut ok = false;
        for c in self.circuit.ctrls.iter_mut().filter(|c| c.comp == comp) {
            let field = match &c.kind {
                CtrlKind::Vhz(_) => "f_ref",
                CtrlKind::Foc(_) | CtrlKind::Dc(_) => "ref",
                _ => continue,
            };
            if self.live_locked.contains(&(comp.to_string(), field.to_string())) {
                ok = true;
                continue;
            }
            let r = match &mut c.kind {
                CtrlKind::Foc(f) => &mut f.speed_ref,
                CtrlKind::Dc(d) => &mut d.speed_ref,
                CtrlKind::Vhz(f) => &mut f.f_ref,
                _ => continue,
            };
            *r = FnSpec::Const { v };
            ok = true;
        }
        ok
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a circuit drive / converter controller
    /// (`el_foc`, `el_dc_ctrl`, `el_vhz`, `el_afe_ctrl`, `el_dab_ctrl`). `field` is `"ref"`, `"f_ref"`, or `"enable"`.
    pub fn set_live_ctrl(&mut self, comp: &str, field: &str, val: Option<f64>) {
        let key = (comp.to_string(), field.to_string());
        for c in self.circuit.ctrls.iter_mut().filter(|c| c.comp == comp) {
            match (&mut c.kind, field) {
                (CtrlKind::Foc(f), "ref") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| Some(f.speed_ref.clone()));
                        f.speed_ref = FnSpec::Const { v };
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(Some(orig)) = self.saved_ctrl.remove(&key) {
                            f.speed_ref = orig;
                        }
                    }
                },
                (CtrlKind::Foc(f), "enable") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| f.enable.clone());
                        f.enable = Some(FnSpec::Const { v: v.clamp(0.0, 1.0) });
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(orig) = self.saved_ctrl.remove(&key) {
                            f.enable = orig;
                        }
                    }
                },
                (CtrlKind::Dc(d), "ref") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| Some(d.speed_ref.clone()));
                        d.speed_ref = FnSpec::Const { v };
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(Some(orig)) = self.saved_ctrl.remove(&key) {
                            d.speed_ref = orig;
                        }
                    }
                },
                (CtrlKind::Dc(d), "enable") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| d.enable.clone());
                        d.enable = Some(FnSpec::Const { v: v.clamp(0.0, 1.0) });
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(orig) = self.saved_ctrl.remove(&key) {
                            d.enable = orig;
                        }
                    }
                },
                (CtrlKind::Vhz(vhz), "f_ref") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| Some(vhz.f_ref.clone()));
                        vhz.f_ref = FnSpec::Const { v };
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(Some(orig)) = self.saved_ctrl.remove(&key) {
                            vhz.f_ref = orig;
                        }
                    }
                },
                (CtrlKind::Vhz(vhz), "enable") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| vhz.enable.clone());
                        vhz.enable = Some(FnSpec::Const { v: v.clamp(0.0, 1.0) });
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(orig) = self.saved_ctrl.remove(&key) {
                            vhz.enable = orig;
                        }
                    }
                },
                (CtrlKind::Afe(a), "ref") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| Some(a.vdc_ref.clone()));
                        a.vdc_ref = FnSpec::Const { v: v.max(0.0) };
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(Some(orig)) = self.saved_ctrl.remove(&key) {
                            a.vdc_ref = orig;
                        }
                    }
                },
                (CtrlKind::Dab(d), "ref") => match val {
                    Some(v) => {
                        self.saved_ctrl.entry(key.clone()).or_insert_with(|| Some(d.vref.clone()));
                        d.vref = FnSpec::Const { v: v.max(0.0) };
                        self.live_locked.insert(key.clone());
                    }
                    None => {
                        self.live_locked.remove(&key);
                        if let Some(Some(orig)) = self.saved_ctrl.remove(&key) {
                            d.vref = orig;
                        }
                    }
                },
                _ => {}
            }
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a voltage or current source (`el_vsource`, `el_isource`).
    pub fn set_live_source(&mut self, comp: &str, val: Option<f64>) {
        let lock = (comp.to_string(), "dc".to_string());
        for e in self.circuit.elems.iter_mut().filter(|e| e.comp == comp) {
            if let Kind::V(s) | Kind::I(s) = &mut e.kind {
                match val {
                    Some(v) => {
                        self.saved_waves.entry(comp.to_string()).or_insert_with(|| s.wave.clone());
                        s.wave = Waveform::Dc(v);
                        self.live_locked.insert(lock.clone());
                    }
                    None => {
                        self.live_locked.remove(&lock);
                        if let Some(orig) = self.saved_waves.remove(comp) {
                            s.wave = orig;
                        }
                    }
                }
            }
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on an `el_pwm` source's duty ratio.
    pub fn set_live_pwm_duty(&mut self, comp: &str, val: Option<f64>) {
        for e in self.circuit.elems.iter_mut().filter(|e| e.comp == comp) {
            if let Kind::V(s) = &mut e.kind {
                match val {
                    Some(v) => {
                        self.saved_waves.entry(comp.to_string()).or_insert_with(|| s.wave.clone());
                        if let Waveform::Pwm { duty, .. } = &mut s.wave {
                            *duty = FnSpec::Const { v: v.clamp(0.0, 1.0) };
                        }
                    }
                    None => {
                        if let Some(orig) = self.saved_waves.remove(comp) {
                            s.wave = orig;
                        }
                    }
                }
            }
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on an open-loop converter (`el_half_bridge`, `el_hbridge`, `el_inverter3`).
    pub fn set_live_conv(&mut self, comp: &str, field: &str, val: Option<f64>) {
        let Some(leg_ids) = self.conv_legs.get(comp).cloned() else { return };
        let key = (comp.to_string(), field.to_string());
        match field {
            "duty" => match val {
                Some(v) => {
                    let v = v.clamp(0.0, 1.0);
                    self.saved_legs
                        .entry(key)
                        .or_insert_with(|| leg_ids.iter().map(|&li| self.circuit.legs[li].duty_fn.clone()).collect());
                    for &li in &leg_ids {
                        if self.circuit.legs[li].mirror.is_none() {
                            self.circuit.legs[li].duty_fn = Some(FnSpec::Const { v });
                        }
                    }
                }
                None => {
                    if let Some(orig) = self.saved_legs.remove(&key) {
                        for (&li, f) in leg_ids.iter().zip(orig) {
                            self.circuit.legs[li].duty_fn = f;
                        }
                    }
                }
            },
            "shift" => match val {
                Some(v) => {
                    self.saved_legs
                        .entry(key)
                        .or_insert_with(|| leg_ids.iter().map(|&li| self.circuit.legs[li].phase_fn.clone()).collect());
                    for &li in &leg_ids {
                        if self.circuit.legs[li].phase_fn.is_some() {
                            self.circuit.legs[li].phase_fn = Some(FnSpec::Const { v });
                        }
                    }
                }
                None => {
                    if let Some(orig) = self.saved_legs.remove(&key) {
                        for (&li, f) in leg_ids.iter().zip(orig) {
                            self.circuit.legs[li].phase_fn = f;
                        }
                    }
                }
            },
            "f_out" | "m" => match val {
                Some(v) => {
                    let skey = (comp.to_string(), "inv3".to_string());
                    self.saved_legs
                        .entry(skey)
                        .or_insert_with(|| leg_ids.iter().map(|&li| self.circuit.legs[li].duty_fn.clone()).collect());
                    for &li in &leg_ids {
                        if let Some(FnSpec::Sine { amp, freq, .. }) = &mut self.circuit.legs[li].duty_fn {
                            if field == "f_out" {
                                *freq = v;
                            } else {
                                *amp = 0.5 * v.clamp(0.0, 1.15);
                            }
                        }
                    }
                }
                None => {
                    let skey = (comp.to_string(), "inv3".to_string());
                    if let Some(orig) = self.saved_legs.remove(&skey) {
                        for (&li, f) in leg_ids.iter().zip(orig) {
                            self.circuit.legs[li].duty_fn = f;
                        }
                    }
                }
            },
            _ => {}
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a standalone electric machine's
    /// mechanical load (`el_pmsm`, `el_induction`, `el_dc_motor`, `el_voice_coil`) or a PV panel's irradiance (`el_pv`).
    pub fn set_live_load(&mut self, comp: &str, val: Option<f64>) {
        for e in self.circuit.elems.iter_mut().filter(|e| e.comp == comp) {
            match &mut e.kind {
                Kind::Pmsm(m) if !m.mech.ext => match val {
                    Some(v) => {
                        self.saved_loads.entry(comp.to_string()).or_insert_with(|| m.mech.load.clone());
                        m.mech.load = FnSpec::Const { v };
                    }
                    None => {
                        if let Some(orig) = self.saved_loads.remove(comp) {
                            m.mech.load = orig;
                        }
                    }
                },
                Kind::Im(m) if !m.mech.ext => match val {
                    Some(v) => {
                        self.saved_loads.entry(comp.to_string()).or_insert_with(|| m.mech.load.clone());
                        m.mech.load = FnSpec::Const { v };
                    }
                    None => {
                        if let Some(orig) = self.saved_loads.remove(comp) {
                            m.mech.load = orig;
                        }
                    }
                },
                Kind::Dcm(m) if !m.mech.ext => match val {
                    Some(v) => {
                        self.saved_loads.entry(comp.to_string()).or_insert_with(|| m.mech.load.clone());
                        m.mech.load = FnSpec::Const { v };
                    }
                    None => {
                        if let Some(orig) = self.saved_loads.remove(comp) {
                            m.mech.load = orig;
                        }
                    }
                },
                Kind::Pv(pv) => match val {
                    Some(v) => {
                        self.saved_loads.entry(comp.to_string()).or_insert_with(|| pv.irr.clone());
                        pv.irr = FnSpec::Const { v: v.max(0.0) };
                    }
                    None => {
                        if let Some(orig) = self.saved_loads.remove(comp) {
                            pv.irr = orig;
                        }
                    }
                },
                _ => {}
            }
        }
    }
    /// Updates battery pack aging scales (`cap_scale` in `[0.1, 1.0]`, `r_scale` in `[1.0, 20.0]`)
    /// for all `el_battery` elements whose component name matches `comp` (case-insensitive).
    pub fn set_battery_aging(&mut self, comp: &str, cap_scale: f64, r_scale: f64) -> bool {
        let mut hit = false;
        for e in self.circuit.elems.iter_mut() {
            if e.comp.eq_ignore_ascii_case(comp)
                && let Kind::Batt(b) = &mut e.kind
            {
                b.set_aging(cap_scale, r_scale);
                hit = true;
            }
        }
        hit
    }

    /// Attaches live `echem_p2d_cell` and `echem_fuel_cell` components whose `'thermal'` interface
    /// is wired to the lumped thermal network, syncing initial node temperatures and DC op heat.
    pub(crate) fn attach_echem_thermal(&mut self, th: &mut crate::thermal_net::Runtime) -> Result<(), String> {
        self.echem_thermal.clear();
        for idx in 0..self.circuit.elems.len() {
            let cid_opt = match &self.circuit.elems[idx].kind {
                Kind::P2dCell(c) if c.ext_thermal => Some(c.comp_id),
                Kind::FuelCell(fc) if fc.ext_thermal => Some(fc.comp_id),
                _ => None,
            };
            let Some(cid) = cid_opt else { continue };
            let Some(ei) = th.ext_attach(cid, "thermal")? else { continue };
            let t0 = th.ext_temp(ei);
            let p_heat = match &mut self.circuit.elems[idx].kind {
                Kind::P2dCell(c) => {
                    if t0.is_finite() && t0 > 150.0 {
                        c.set_temp_k(t0);
                    }
                    c.p_heat
                }
                Kind::FuelCell(fc) => {
                    if t0.is_finite() && t0 > 150.0 {
                        fc.set_temp_k(t0);
                    }
                    fc.p_heat
                }
                _ => 0.0,
            };
            // Thermal ext_set convention: heat leaving node = g*(T - t_f) + q; negative q injects heat into node.
            th.ext_set(ei, 0.0, t0, -p_heat);
            self.echem_thermal.push((cid, idx, ei));
        }
        Ok(())
    }

    /// True when at least one live electrochemical cell/stack is coupled to the thermal network.
    #[inline]
    pub(crate) fn has_echem_thermal(&self) -> bool {
        !self.echem_thermal.is_empty()
    }

    /// Drains macro-step electrochemical heat generation [W] into wired thermal network nodes.
    pub(crate) fn push_echem_heat(&mut self, th: &mut crate::thermal_net::Runtime) {
        for &(_, idx, ei) in &self.echem_thermal {
            let p_w = match &mut self.circuit.elems[idx].kind {
                Kind::P2dCell(c) => c.take_macro_heat_w(),
                Kind::FuelCell(fc) => fc.take_macro_heat_w(),
                _ => 0.0,
            };
            let tw = th.ext_temp(ei);
            th.ext_set(ei, 0.0, tw, -p_w);
        }
    }

    /// Pulls updated thermal node temperatures [K] back into live P2D cells and fuel cell stacks.
    pub(crate) fn pull_echem_temp(&mut self, th: &crate::thermal_net::Runtime) {
        for &(_, idx, ei) in &self.echem_thermal {
            let tw = th.ext_temp(ei);
            if !tw.is_finite() || tw <= 150.0 {
                continue;
            }
            match &mut self.circuit.elems[idx].kind {
                Kind::P2dCell(c) => c.set_temp_k(tw),
                Kind::FuelCell(fc) => fc.set_temp_k(tw),
                _ => {}
            }
        }
    }

    /// True when any live `echem_fuel_cell` in the circuit is coupled to a live gas network.
    pub(crate) fn has_live_fuel_cell_gas(&self) -> bool {
        self.circuit.elems.iter().any(|e| matches!(&e.kind, Kind::FuelCell(fc) if fc.ext_gas))
    }

    /// Drains macro-step Faraday species mass flow rates from every gas-coupled `echem_fuel_cell`:
    /// `(comp_id, mdot_h2 [kg/s], mdot_o2 [kg/s], mdot_h2o [kg/s], temp_k [K], is_electrolyzer)`.
    pub(crate) fn take_echem_fc_gas_flows(&mut self) -> Vec<(u32, f64, f64, f64, f64, bool)> {
        let mut out = Vec::new();
        for e in &mut self.circuit.elems {
            if let Kind::FuelCell(fc) = &mut e.kind
                && fc.ext_gas
            {
                let (mh2, mo2, mh2o, tk, is_we) = fc.take_macro_gas_flows();
                out.push((fc.comp_id, mh2, mo2, mh2o, tk, is_we));
            }
        }
        out
    }

    /// Pushes live gas partial pressures & mole fractions from the gas network back into `echem_fuel_cell`.
    pub(crate) fn set_echem_fc_gas_states(&mut self, states: &[(u32, Option<(f64, f64)>, Option<(f64, f64)>)]) {
        for &(cid, anode, cathode) in states {
            for e in &mut self.circuit.elems {
                if let Kind::FuelCell(fc) = &mut e.kind
                    && fc.comp_id == cid
                {
                    fc.set_gas_state(anode, cathode);
                }
            }
        }
    }
}

/// Whether the heat interface of a component is wired to a thermal network or an FE part.
pub fn heat_wired(project: &Project, comp: u32) -> bool {
    project
        .connections
        .iter()
        .any(|x| (x.a.comp == comp && x.a.interface == "heat") || (x.b.comp == comp && x.b.interface == "heat"))
}

/// Thermal node of an electrically heated component from its Thermal attributes (None: model off).
/// With the heat interface wired the temperature comes from the thermal network (the losses go there): the
/// node then only collects the losses. The resistance follows the temperature of the network through α (or the
/// NTC constant B) and T_ref whether or not the self-heating model is on; the model's own heat capacity joins the
/// network node only when the model is on (the node's Thermal Masses carry the mass otherwise).
fn heat_of_params(p: &P) -> Result<Option<Heat>, String> {
    let thermal = p.boolean("thermal");
    if heat_wired(p.project, p.comp.id) {
        let mut h = if thermal {
            Heat::new(p.num("c_th")?.max(0.0), 1.0, p.num("alpha_r")?, p.num("T_ref")?, p.num("dt0")?)
        } else {
            Heat::new(0.0, 1.0, p.num("alpha_r")?, p.num("T_ref")?, 0.0)
        };
        h.beta = p.num("ntc_b").unwrap_or(0.0).max(0.0);
        h.ext = true;
        return Ok(Some(h));
    }
    if !thermal {
        return Ok(None);
    }
    let (c, rth) = (p.num("c_th")?, p.num("r_th")?);
    if c < 0.0 || rth <= 0.0 {
        return Err(format!(
            "{}: the heat capacity must not be negative and the thermal resistance must be positive",
            p.comp.name
        ));
    }
    let mut h = Heat::new(c, rth, p.num("alpha_r")?, p.num("T_ref")?, p.num("dt0")?);
    h.beta = p.num("ntc_b").unwrap_or(0.0).max(0.0);
    Ok(Some(h))
}

fn semi_heat_of_params(p: &P, is_diode: bool) -> Result<Option<Heat>, String> {
    let thermal = p.boolean("thermal");
    if heat_wired(p.project, p.comp.id) {
        let c = if thermal && !is_diode { p.num("c_th")?.max(0.0) } else { 0.0 };
        let mut h = Heat::new(c, 1.0, 0.0, 25.0, 0.0);
        h.ext = true;
        return Ok(Some(h));
    }
    if !thermal {
        return Ok(None);
    }
    let rth = (p.num("rth_jc")?.max(0.0) + p.num("r_ca")?.max(0.0)).max(1e-6);
    let c = if is_diode {
        (p.num("tau1")?.max(1e-6) / p.num("rth_jc")?.max(1e-3)).max(1e-5)
    } else {
        p.num("c_th")?.max(1e-6)
    };
    Ok(Some(Heat::new(c, rth, 0.0, 25.0, 0.0)))
}

fn lut2d_from_json(raw: &str, odd_in_i: bool) -> Result<Lut2d, String> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Vals {
        Flat(Vec<f64>),
        Nested(Vec<Vec<f64>>),
    }
    #[derive(serde::Deserialize)]
    struct LutDoc {
        i_grid: Vec<f64>,
        x_grid: Vec<f64>,
        vals: Vals,
    }
    let doc: LutDoc = serde_json::from_str(raw).map_err(|e| format!("invalid 2D LUT JSON: {e}"))?;
    let vals = match doc.vals {
        Vals::Flat(v) => v,
        Vals::Nested(rows) => rows.into_iter().flatten().collect(),
    };
    Lut2d::new(doc.i_grid, doc.x_grid, vals, odd_in_i)
}

pub(crate) fn mech_of(kind: &mut Kind) -> Option<&mut Mech> {
    match kind {
        Kind::Pmsm(m) => Some(&mut m.mech),
        Kind::Im(m) => Some(&mut m.mech),
        Kind::Dcm(m) => Some(&mut m.mech),
        Kind::Solenoid(s) => Some(&mut s.mech),
        _ => None,
    }
}

/// Re-synchronizes the machine of a link with the shaft state `s` = (angle, speed, acceleration) relative to the housing.
pub(crate) fn sync_machine(kind: &mut Kind, s: [f64; 3], t: f64) {
    match kind {
        Kind::Pmsm(m) => m.sync(s, t),
        Kind::Im(m) => m.sync(s, t),
        Kind::Dcm(m) => m.sync(s, t),
        Kind::Solenoid(m) => {
            m.mech.sync(s, t);
            m.xm = m.mech.theta;
            m.vm = m.mech.omega;
            m.x_stage = m.mech.theta;
        }
        _ => {}
    }
}

/// Temperatures [°C; a thermoelectric module: hot and cold side in K] a thermal network sets on an element.
pub(crate) fn temps_of(kind: &Kind) -> Option<[f64; 2]> {
    match kind {
        Kind::Sw(s) if s.ext_case => Some([s.t_case, s.tj]),
        Kind::Sw(s) if s.spec.thermal.r_jc > 0.0 || s.spec.thermal.r_ca > 0.0 => Some([s.tj, 0.0]),
        Kind::Tec(m) => Some([m.t_h, m.t_c]),
        k => heat_of(k).map(|h| [h.t, 0.0]),
    }
}

pub(crate) fn set_temps(kind: &mut Kind, t: [f64; 2]) {
    match kind {
        Kind::Tec(_) => {
            eng::set_side_temp(kind, true, t[0]);
            eng::set_side_temp(kind, false, t[1]);
        }
        Kind::Sw(s) => {
            if s.ext_case {
                s.t_case = t[0];
                s.set_tj(t[1]);
            } else {
                s.set_tj(t[0]);
            }
        }
        _ => eng::set_heat_temp(kind, t[0]),
    }
}

/// Lumped self-heating nodes (no heat interface wired) at the DC operating point: T = T_amb + P·R_th with the power
/// `Heat::p` of [`Circuit::dc_op`]; the resistances follow.
pub(crate) fn static_self_heat(c: &mut Circuit) {
    let t_amb = c.opts.t_amb;
    for e in c.elems.iter_mut() {
        if let Kind::Sw(s) = &mut e.kind {
            if !s.ext_case {
                s.update_static_tj(t_amb);
            }
            continue;
        }
        let Some(h) = eng::heat_mut(&mut e.kind) else { continue };
        if h.ext {
            continue;
        }
        let t = (t_amb + h.p * h.rth.max(1e-9)).min(super::thermal::T_CEIL);
        eng::set_heat_temp(&mut e.kind, t);
    }
}

/// Potentials of the electrodes wired to the circuit: the node voltages of the latest circuit state.
pub(crate) fn push_electrodes(sim: &mut crate::chrono::Sim, rt: &Runtime) {
    for (fid, node) in &rt.electrodes {
        let v = if *node == 0 { 0.0 } else { rt.circuit.x[*node - 1] };
        sim.function_set_const(*fid, v);
    }
}

// ----------------------------------------------------------------------------------- connectivity

/// Electrical nodes and signal nets of the model.
pub struct Nets {
    /// circuit node of every electrical pin (0 = ground)
    pub node: HashMap<(u32, String), usize>,
    pub n_nodes: usize,
    /// members of every signal net (by net index) and the net of every signal interface
    pub sig_of: HashMap<(u32, String), usize>,
    pub sig_members: Vec<Vec<(u32, String)>>,
    /// number of pins on each electrical node
    pub pins: HashMap<usize, usize>,
}

impl Nets {
    pub fn new(project: &Project) -> Nets {
        // electrodes (voltage_bc) have a 'pin' that wires them to a circuit node
        let in_network = |p: &Project, c: &crate::model::Component| {
            super::is_circuit(&c.kind)
                || c.kind == "voltage_bc"
                || crate::mag::is_magnetic(&c.kind)
                || crate::electrochem::comps::is_live_circuit_echem(p, c)
        };
        // a connection joins interfaces of one domain only: the two builds see their own domain's interfaces
        let elec = KernelNets::build(project, &NetSpec::new(Domain::Electric).components(&in_network));
        let sig = KernelNets::build(project, &NetSpec::new(Domain::Signal).components(&in_network));
        // every net with an electrical ground is the ground node 0; the others count 1, 2, ... by first appearance
        let is_ground =
            |n: usize| elec.members[n].iter().any(|k| project.comp(k.0).map(|c| c.kind == "el_ground").unwrap_or(false));
        let order: Vec<usize> = (0..elec.len()).collect();
        let (node_of_net, n_nodes) = number_with_reference(&order, is_ground);
        let mut node = HashMap::new();
        let mut pins: HashMap<usize, usize> = HashMap::new();
        for k in &elec.keys {
            let n = node_of_net[elec.net_of[k]];
            node.insert(k.clone(), n);
            *pins.entry(n).or_default() += 1;
        }
        Nets { node, n_nodes, sig_of: sig.net_of, sig_members: sig.members, pins }
    }

    pub fn n(&self, comp: u32, pin: &str) -> usize {
        self.node.get(&(comp, pin.to_string())).copied().unwrap_or(0)
    }

    /// Other interfaces on the signal net of an interface.
    pub fn partners(&self, comp: u32, interface: &str) -> Vec<(u32, String)> {
        match self.sig_of.get(&(comp, interface.to_string())) {
            Some(s) => self.sig_members[*s].iter().filter(|m| !(m.0 == comp && m.1 == interface)).cloned().collect(),
            None => vec![],
        }
    }

    /// Deterministic human-readable name for every electrical node `0..self.n_nodes`:
    /// node 0 is `"GND"`, and each non-ground net `k` is named `"N{k} ({comp}.{pin})"` using the
    /// lexicographically first attached component pin (or `"N{k}"` if unattached).
    pub fn node_names(&self, project: &Project) -> Vec<String> {
        let mut pins_of: Vec<Vec<(String, String)>> = vec![Vec::new(); self.n_nodes];
        for ((cid, pin), &nd) in &self.node {
            if nd > 0 && nd < self.n_nodes {
                if let Some(c) = project.comp(*cid) {
                    pins_of[nd].push((c.name.clone(), pin.clone()));
                }
            }
        }
        let mut names = Vec::with_capacity(self.n_nodes);
        for (nd, list) in pins_of.iter_mut().enumerate() {
            if nd == 0 {
                names.push("GND".to_string());
                continue;
            }
            list.sort();
            list.dedup();
            if let Some((comp, pin)) = list.first() {
                names.push(format!("N{nd} ({comp}.{pin})"));
            } else {
                names.push(format!("N{nd}"));
            }
        }
        names
    }
}

// ----------------------------------------------------------------------------------- parameters

fn pmsm_preset(name: &str) -> Option<(i64, f64, f64, f64, f64)> {
    Some(match name {
        "2.2 kW / 400 V interior-magnet (generic)" => (3, 3.6, 0.036, 0.051, 0.545),
        "0.75 kW / 48 V surface-magnet (generic)" => (4, 0.08, 3e-4, 3e-4, 0.02),
        _ => return None,
    })
}

fn im_preset(name: &str) -> Option<(i64, f64, f64, f64, f64)> {
    Some(match name {
        "2.2 kW / 400 V / 50 Hz (generic)" => (2, 3.7, 2.1, 0.021, 0.224),
        "0.37 kW / 230 V / 50 Hz (generic)" => (2, 17.0, 10.0, 0.09, 0.7),
        _ => return None,
    })
}

fn dcm_preset(name: &str) -> Option<(f64, f64, f64)> {
    Some(match name {
        "24 V / 100 W permanent magnet (generic)" => (0.5, 1.5e-3, 0.06),
        "12 V / 20 W permanent magnet (generic)" => (1.2, 1e-3, 0.03),
        _ => return None,
    })
}

fn source_waveform(
    wave: &str,
    dc: f64,
    amp: f64,
    freq: f64,
    phase_deg: f64,
    offset: f64,
    delay: f64,
    damping: f64,
    v1: f64,
    v2: f64,
    rise: f64,
    fall: f64,
    width: f64,
    period: f64,
    fn_spec: FnSpec,
) -> Waveform {
    match wave {
        "Sine" => Waveform::Sine { amp, freq, phase_deg, offset, delay, damping },
        "Pulse" => Waveform::Pulse { v1, v2, delay, rise, fall, width, period },
        "Function" => Waveform::Func(fn_spec),
        _ => Waveform::Dc(dc),
    }
}

fn table_points(f: &FnSpec) -> Vec<[f64; 2]> {
    match f {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.clone(),
        _ => vec![],
    }
}

/// Switch data of a semiconductor component (preset or datasheet-style parameters).
fn semi_spec(p: &P, kind: &str) -> Result<SwitchSpec, String> {
    let preset = p.choice("preset");
    let mut spec = if preset != "Custom" && (kind != "el_diode" || preset != "Custom") {
        devices::preset(&preset)
            .or_else(|| devices::diode_preset(&preset))
            .ok_or_else(|| format!("{}: unknown device data '{preset}'", p.comp.name))?
    } else {
        let loss = LossSpec {
            e_on: p.num("eon")? * 1e-3,
            e_off: p.num("eoff")? * 1e-3,
            e_rr: p.num("err")? * 1e-3,
            i_ref: p.num("i_ref")?,
            v_ref: p.num("v_ref")?,
            ke: p.num("ke")?,
            kv: p.num("kv")?,
            tc_e: p.num("tc_e")?,
            t_ref: 25.0,
        };
        let thermal = ThermalSpec {
            r_jc: p.num("rth_jc")?,
            tau1: p.num("tau1")?,
            tau2: p.num("tau2")?,
            frac1: 0.6,
            r_ca: 0.0,
            feedback: true,
        };
        let diode = |tc_vf: f64| DiodeSpec {
            vf: p.num("vf").unwrap_or(0.7),
            rd: p.num("rd").unwrap_or(0.01),
            tc_vf,
            tc_rd: 0.003,
        };
        match kind {
            "el_mosfet" => SwitchSpec {
                kind: SwitchKind::Mosfet,
                v_th: p.num("vth")?,
                r_on: p.num("rds_on")?,
                tc_r: p.num("tc_r")?,
                diode: Some(diode(-2e-3)),
                loss,
                thermal,
                ..SwitchSpec::ideal()
            },
            "el_igbt" => SwitchSpec {
                kind: SwitchKind::Igbt,
                v_th: p.num("vth")?,
                v_ce0: p.num("vce0")?,
                r_ce: p.num("rce")?,
                tc_vce: p.num("tc_vce")?,
                tc_r: 0.004,
                diode: Some(diode(-1.5e-3)),
                loss,
                thermal,
                ..SwitchSpec::ideal()
            },
            _ => SwitchSpec {
                kind: SwitchKind::Diode,
                diode: Some(diode(p.num("tc_vf")?)),
                loss: LossSpec { e_on: 0.0, e_off: 0.0, ..loss },
                thermal,
                ..SwitchSpec::ideal()
            },
        }
    };
    if p.boolean("use_curve") {
        let (v0, r) = devices::linearize(&table_points(&p.func("curve")));
        match spec.kind {
            SwitchKind::Mosfet => spec.r_on = r.max(1e-6),
            SwitchKind::Igbt => {
                spec.v_ce0 = v0;
                spec.r_ce = r;
            }
            SwitchKind::Diode => {
                spec.diode = Some(DiodeSpec {
                    vf: v0,
                    rd: r,
                    ..spec.diode.unwrap_or(DiodeSpec { vf: 0.7, rd: 0.01, tc_vf: 0.0, tc_rd: 0.0 })
                })
            }
            SwitchKind::Ideal => {}
        }
    }
    if !p.boolean("thermal") {
        spec.thermal = ThermalSpec::NONE;
    } else {
        spec.thermal.r_ca = p.num("r_ca")?;
    }
    Ok(spec)
}

/// Switch data of the devices of a converter component.
fn leg_spec(p: &P) -> Result<SwitchSpec, String> {
    let custom_switch = |is_igbt: bool| -> Result<SwitchSpec, String> {
        let loss = LossSpec {
            e_on: p.num("eon")? * 1e-3,
            e_off: p.num("eoff")? * 1e-3,
            e_rr: p.num("err")? * 1e-3,
            i_ref: p.num("i_ref")?,
            v_ref: p.num("v_ref")?,
            ke: p.num("ke")?,
            kv: p.num("kv")?,
            tc_e: p.num("tc_e")?,
            t_ref: 25.0,
        };
        let thermal = ThermalSpec {
            r_jc: p.num("rth_jc")?,
            tau1: p.num("tau1")?,
            tau2: p.num("tau2")?,
            frac1: 0.6,
            r_ca: 0.0,
            feedback: true,
        };
        let diode = Some(DiodeSpec {
            vf: p.num("vf")?,
            rd: p.num("rd")?,
            tc_vf: if is_igbt { -1.5e-3 } else { -2e-3 },
            tc_rd: 0.003,
        });
        let mut spec = if is_igbt {
            SwitchSpec {
                kind: SwitchKind::Igbt,
                v_th: p.num("vth")?,
                v_ce0: p.num("vce0")?,
                r_ce: p.num("rce")?,
                tc_vce: p.num("tc_vce")?,
                tc_r: 0.004,
                diode,
                loss,
                thermal,
                ..SwitchSpec::ideal()
            }
        } else {
            SwitchSpec {
                kind: SwitchKind::Mosfet,
                v_th: p.num("vth")?,
                r_on: p.num("rds_on")?,
                tc_r: p.num("tc_r")?,
                diode,
                loss,
                thermal,
                ..SwitchSpec::ideal()
            }
        };
        if p.boolean("use_curve") {
            let (v0, r) = devices::linearize(&table_points(&p.func("curve")));
            if is_igbt {
                spec.v_ce0 = v0;
                spec.r_ce = r;
            } else {
                spec.r_on = r.max(1e-6);
            }
        }
        Ok(spec)
    };

    let mut spec = match p.choice("device").as_str() {
        "IGBT" => {
            let choice = p.choice("igbt");
            if choice == "Custom" {
                custom_switch(true)?
            } else {
                devices::preset(&choice)
                    .ok_or_else(|| format!("{}: unknown IGBT data '{choice}'", p.comp.name))?
            }
        }
        "Ideal switch" => {
            let mut s = SwitchSpec::ideal();
            s.r_on = p.num("r_on")?;
            s
        }
        _ => {
            let choice = p.choice("mosfet");
            if choice == "Custom" {
                custom_switch(false)?
            } else {
                devices::preset(&choice)
                    .ok_or_else(|| format!("{}: unknown MOSFET data '{choice}'", p.comp.name))?
            }
        }
    };
    if spec.kind != SwitchKind::Ideal {
        if !p.boolean("thermal") {
            spec.thermal = ThermalSpec::NONE;
        } else {
            spec.thermal.r_ca = p.num("r_ca")?;
        }
    }
    Ok(spec)
}

/// Built-in mechanics of a machine or voice coil; `inertia` is the key of the rotor inertia ('j') or moving mass ('mms').
fn mech_of_params(p: &P, inertia: &str) -> Result<Mech, String> {
    let load_quad = match p.get_opt("load_quad") {
        Some(_) => p.num("load_quad")?,
        None => 0.0,
    };
    Ok(Mech::new(p.num(inertia)?, p.num("b")?, p.func("load"), load_quad, p.num("w0")?, 0.0))
}

/// No Chrono components besides the circuit, the heat network, refrigerant loops and control blocks (one definition for
/// the model check and the build, so that both agree on what a pure circuit model is).
fn is_pure(project: &Project) -> bool {
    project.components.iter().all(|c| {
        super::is_circuit(&c.kind)
            || crate::thermal_net::is_thermal(&c.kind)
            || crate::refrig::is_refrig(&c.kind)
            || crate::hyd::is_hyd(&c.kind)
            || crate::control::is_control(&c.kind)
            || crate::mag::is_magnetic(&c.kind)
            || crate::electrochem::comps::is_live_circuit_echem(project, c)
    })
}

struct ConvInfo {
    legs: Vec<usize>,
    dcp: usize,
    dcn: usize,
    fsw: f64,
    vdc_nom: f64,
    modulation: Modulation,
    taken: bool,
    /// (high-side, low-side) element of every leg ([`usize::MAX`] low-side: averaged leg)
    leg_elems: Vec<[usize; 2]>,
}

/// Builds the circuit of the model's `el_*` components; None without any.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
) -> Result<Option<Runtime>, String> {
    let comps: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| super::is_circuit(&c.kind) || crate::electrochem::comps::is_live_circuit_echem(project, c))
        .collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let nets = Nets::new(project);
    let pure = is_pure(project);
    let cs = &project.study.circuit;
    let opts = Options {
        method: cs.method,
        adaptive: cs.adaptive,
        lte_reltol: cs.lte_reltol.max(1e-12),
        lte_abstol: cs.lte_abstol.max(1e-18),
        h_min: cs.min_step.max(0.0),
        h_max: cs.max_step.max(0.0),
        locate_events: cs.locate_events,
        max_iter: (cs.max_iter.max(5)),
        reltol: cs.reltol,
        abstol: cs.abstol,
        dc_init: cs.dc_init,
        t_amb: cs.t_amb,
        step: cs.step.max(0.0),
        sw_points: cs.sw_points,
        sparse_threshold: cs.sparse_threshold,
        continuation: cs.continuation,
        step_halving: cs.step_halving,
        logic_vdd_default: cs.logic_vdd_default,
        logic_vil_frac: cs.logic_vil_frac,
        logic_vih_frac: cs.logic_vih_frac,
    };
    let mut elems: Vec<Elem> = vec![];
    let mut legs: Vec<Leg> = vec![];
    let mut conv: HashMap<u32, ConvInfo> = HashMap::new();
    let mut motor: HashMap<u32, usize> = HashMap::new();
    let mut links_wanted: Vec<(usize, u32)> = vec![];
    let mut piezo_mech_wanted: Vec<(usize, u32, super::piezo::Params, [f64; 3])> = vec![];
    let mut zprobes = vec![];
    let mut extra_nodes = 0usize;
    let mut piezo_hyst: Vec<super::piezo::Hyst> = vec![];
    let t_amb = opts.t_amb;

    macro_rules! push {
        ($comp:expr, $tag:expr, $kind:expr) => {{
            elems.push(Elem::new(&$comp.name, $tag, $kind));
            let i = elems.len() - 1;
            i
        }};
    }

    // ------------------------------------------------------------------ pass 1: devices, converters, machines
    for c in &comps {
        let p = P { comp: c, project, case };
        let n = |pin: &str| nets.n(c.id, pin);
        let name = c.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        (|| -> Result<(), String> {
            match c.kind.as_str() {
                "el_ground" => {}
                "el_resistor" => {
                    let rp = ElResistorParams::try_read(&p)?;
                    push!(c, "", Kind::R { a: n("p"), b: n("n"), r: rp.r, r0: rp.r, heat: heat_of_params(&p)? });
                }
                "el_battery" => {
                    let bp = ElBatteryParams::try_read(&p)?;
                    let (ns, np) = (bp.ns.round().max(1.0), bp.np.round().max(1.0));
                    if bp.capacity <= 0.0 || bp.r0 < 0.0 {
                        return Err("the capacity must be positive and the series resistance not negative".into());
                    }
                    let n_rc = match bp.n_rc.as_str() {
                        s if s.starts_with('0') => 0,
                        s if s.starts_with('1') => 1,
                        _ => 2,
                    };
                    let mut rc = vec![];
                    for (k, (r, c_val)) in [(bp.r1, bp.c1), (bp.r2, bp.c2)].into_iter().take(n_rc).enumerate() {
                        if r <= 0.0 || c_val <= 0.0 {
                            return Err(format!("RC pair {}: R and C must be positive", k + 1));
                        }
                        rc.push(super::cells::Rc { r: r * ns / np, r_ref: r * ns / np, c: c_val * np / ns, v: 0.0 });
                    }
                    let q_nom = bp.capacity * np * 3600.0;
                    let mut b = super::cells::Batt { p: n("p"), n: n("n"), ocv: bp.ocv, ns, q: q_nom, q_nom, soc: bp.soc0 / 100.0, r0: bp.r0 * ns / np, r0_ref: bp.r0 * ns / np, temp_r_factor: 1.0, aging_r_scale: 1.0, rc, dudt: bp.dudt * 1e-3, i: 0.0, v: 0.0, p_heat: 0.0, e_heat: 0.0, ah: 0.0, e_out: 0.0, heat: heat_of_params(&p)? };
                    b.v = b.ocv_pack();
                    push!(c, "", Kind::Batt(b));
                }
                crate::electrochem::comps::P2D_CELL => {
                    let (params, is_spme) = crate::electrochem::comps::build_live_p2d_params(&p)?;
                    let cell = super::cells::LiveP2dCell::new(c.id, n("elec"), n("n"), params, is_spme);
                    push!(c, "", Kind::P2dCell(Box::new(cell)));
                }
                crate::electrochem::comps::FUEL_CELL => {
                    let cfg = crate::electrochem::comps::build_live_fuel_cell_config(&p)?;
                    let ext_th = crate::electrochem::comps::iface_wired(project, c.id, "thermal");
                    let ext_gas = crate::electrochem::comps::iface_wired(project, c.id, "gas")
                        || crate::electrochem::comps::iface_wired(project, c.id, "cathode");
                    let fc = super::cells::LiveFuelCell::new(c.id, n("elec"), n("n"), cfg, ext_th, ext_gas);
                    push!(c, "", Kind::FuelCell(Box::new(fc)));
                }
                "el_peltier" => {
                    let tp = ElPeltierParams::try_read(&p)?;
                    let (alpha, r, k) = if tp.spec == super::defs::TEC_SPECS[1] {
                        if tp.t_rated <= tp.dt_max || tp.i_max <= 0.0 || tp.v_max <= 0.0 || tp.dt_max <= 0.0 {
                            return Err("datasheet maxima: I_max, V_max and ΔT_max must be positive and ΔT_max below the rated hot side temperature".into());
                        }
                        super::cells::tec_from_datasheet(tp.t_rated, tp.i_max, tp.v_max, tp.dt_max)
                    } else {
                        (tp.alpha, tp.r, tp.k)
                    };
                    if r <= 0.0 || k < 0.0 {
                        return Err("the electrical resistance must be positive and the thermal conductance not negative".into());
                    }
                    let wired = |interface: &str| project.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == interface) || (x.b.comp == c.id && x.b.interface == interface));
                    let t0 = t_amb + 273.15;
                    push!(c, "", Kind::Tec(super::cells::Tec { p: n("p"), n: n("n"), alpha, r, k, t_h: t0, t_c: t0, i: 0.0, v: 0.0, q_c: 0.0, q_h: 0.0, e_h: 0.0, e_c: 0.0, ext_h: wired("hot"), ext_c: wired("cold"), e_el: 0.0 }));
                }
                "el_pv" => {
                    let pp = ElPvParams::try_read(&p)?;
                    let (rs, ns) = (pp.rs.max(0.0), pp.ns.round().max(1.0));
                    if pp.isc <= 0.0 || pp.voc <= 0.0 || pp.rsh <= 0.0 || pp.n_id <= 0.0 {
                        return Err("I_sc, V_oc, the shunt resistance and the ideality factor must be positive".into());
                    }
                    let heat = if heat_wired(project, c.id) {
                        let mut h = super::thermal::Heat::new(0.0, 1.0, 0.0, 25.0, 0.0);
                        h.ext = true;
                        Some(h)
                    } else {
                        None
                    };
                    let mut cell = super::cells::Pv {
                        p: n("p"), n: n("n"), isc: pp.isc, voc: pp.voc, n_id: pp.n_id, ns, rs, rsh: pp.rsh, a_isc: pp.a_isc / 100.0, b_voc: pp.b_voc / 100.0,
                        irr: pp.irr, g: 0.0, area: pp.area.max(0.0), absorb: pp.absorb.clamp(0.0, 1.0), t_cell: pp.t_cell, heat, iph: 0.0, i0: 0.0, a: 0.0, v0: 0.0, i_op: 0.0, g_op: 0.0, v: 0.0, i: 0.0, e: 0.0,
                    };
                    cell.refresh(0.0);
                    push!(c, "", Kind::Pv(cell));
                }
                "el_thermostat" => {
                    let tp = ElThermostatParams::try_read(&p)?;
                    let (r_on, r_off) = (tp.r_on.max(1e-9), tp.r_off);
                    let (t_lo, t_hi) = (tp.t_lo - crate::thermal_net::K0, tp.t_hi - crate::thermal_net::K0);
                    if r_off <= r_on || t_hi <= t_lo {
                        return Err("the open resistance must exceed the closed one and the upper switching temperature must exceed the lower one".into());
                    }
                    let open_on_rise = tp.action != super::defs::TSTAT_ACTIONS[1];
                    // sensing element: the node of the heat interface, else the ambient temperature of the circuit setup
                    let mut h = super::thermal::Heat::new(0.0, 1e-6, 0.0, 25.0, 0.0);
                    h.ext = heat_wired(project, c.id);
                    h.hyst = Some(super::thermal::Hyst { t_lo, t_hi, open_on_rise, latch: tp.latch, closed: open_on_rise, f_on: 1.0, f_off: r_off / r_on, ops: 0, live: false });
                    push!(c, "", Kind::R { a: n("p"), b: n("n"), r: r_on, r0: r_on, heat: Some(h) });
                }
                "el_capacitor" => {
                    let cp = ElCapacitorParams::try_read(&p)?;
                    let esr = cp.esr.max(0.0);
                    let heat = if heat_wired(project, c.id) {
                        let mut h = Heat::new(0.0, 1.0, 0.0, 25.0, 0.0);
                        h.ext = true;
                        Some(h)
                    } else {
                        None
                    };
                    push!(c, "", Kind::C { a: n("p"), b: n("n"), c: cp.c, esr, ic: cp.ic, v0: cp.ic, vm: cp.ic, i0: 0.0, i: 0.0, heat });
                }
                "el_inductor" => {
                    let ip = ElInductorParams::try_read(&p)?;
                    push!(c, "", Kind::Ind(Ind { p: [n("p"), 0], n: [n("n"), 0], nw: 1, l: [[ip.l, 0.0], [0.0, 0.0]], r: [ip.r, 0.0], ic: [ip.ic, 0.0], i0: [ip.ic, 0.0], im: [ip.ic, 0.0], vl0: [0.0; 2], r0: [ip.r, 0.0], r_core: 0.0, heat: heat_of_params(&p)? }));
                }
                "el_coupled_inductors" => {
                    let cp = ElCoupledInductorsParams::try_read(&p)?;
                    let m = cp.k * (cp.l1 * cp.l2).sqrt();
                    let heat = if heat_wired(project, c.id) {
                        let mut h = Heat::new(0.0, 1.0, cp.alpha_r, cp.t_ref, 0.0);
                        h.ext = true;
                        Some(h)
                    } else {
                        None
                    };
                    push!(c, "", Kind::Ind(Ind { p: [n("p1"), n("p2")], n: [n("n1"), n("n2")], nw: 2, l: [[cp.l1, m], [m, cp.l2]], r: [cp.r1, cp.r2], ic: [0.0; 2], i0: [0.0; 2], im: [0.0; 2], vl0: [0.0; 2], r0: [cp.r1, cp.r2], r_core: cp.r_core.max(0.0), heat }));
                }
                "el_transformer" => {
                    let tp = ElTransformerParams::try_read(&p)?;
                    if tp.ratio == 0.0 {
                        return Err("the turns ratio must not be zero".into());
                    }
                    let l2 = tp.l1 / (tp.ratio * tp.ratio);
                    // a negative turns ratio reverses the polarity of the secondary: the mutual inductance changes sign
                    let pol = if tp.ratio < 0.0 { -1.0 } else { 1.0 };
                    let m = pol * tp.k * (tp.l1 * l2).sqrt();
                    let heat = if heat_wired(project, c.id) {
                        let mut h = Heat::new(0.0, 1.0, tp.alpha_r, tp.t_ref, 0.0);
                        h.ext = true;
                        Some(h)
                    } else {
                        None
                    };
                    push!(c, "", Kind::Ind(Ind { p: [n("p1"), n("p2")], n: [n("n1"), n("n2")], nw: 2, l: [[tp.l1, m], [m, l2]], r: [tp.r1, tp.r2], ic: [0.0; 2], i0: [0.0; 2], im: [0.0; 2], vl0: [0.0; 2], r0: [tp.r1, tp.r2], r_core: tp.r_core.max(0.0), heat }));
                }
                "el_ideal_transformer" => {
                    let tp = ElIdealTransformerParams::try_read(&p)?;
                    push!(c, "", Kind::Xfmr { p1: n("p1"), n1: n("n1"), p2: n("p2"), n2: n("n2"), ratio: tp.ratio });
                }
                "el_piezo" => {
                    let par = super::piezo::Params::read(&p).map_err(|e| format!("{name}: {e}"))?;
                    let ep = ElPiezoParams::try_read(&p)?;
                    let mech_wired = project.connections.iter().any(|x| {
                        (x.a.comp == c.id && matches!(x.a.interface.as_str(), "mech_a" | "mech_b"))
                            || (x.b.comp == c.id && matches!(x.b.interface.as_str(), "mech_a" | "mech_b"))
                    });
                    if mech_wired {
                        let els = super::piezo::mech_elements(&c.name, &par, n("p"), n("n"));
                        elems.extend(els);
                        let mp_idx = elems.len() - 1;
                        piezo_mech_wanted.push((mp_idx, c.id, par, ep.axis));
                    } else {
                        // equivalent circuit: clamped capacitance, transformer, mechanical loop on internal nodes
                        let (els, used) = super::piezo::elements(&c.name, &par, p.func("f_ext"), n("p"), n("n"), nets.n_nodes + extra_nodes);
                        elems.extend(els);
                        extra_nodes += used;
                    }
                    piezo_hyst.extend(super::piezo::Hyst::new(&c.name, &par));
                }
                "el_vsource" => {
                    let sp = ElVSourceParams::try_read(&p)?;
                    let wave = source_waveform(&sp.wave, sp.dc, sp.amp, sp.freq, sp.phase, sp.offset, sp.delay, sp.damping, sp.v1, sp.v2, sp.rise, sp.fall, sp.width, sp.period, sp.fn_spec);
                    push!(c, "", Kind::V(Src { p: n("p"), n: n("n"), last: wave.eval(0.0), wave, ac_mag: sp.ac_mag, ac_phase: sp.ac_phase, e_del: 0.0, p_prev: 0.0 }));
                }
                "el_isource" => {
                    let sp = ElISourceParams::try_read(&p)?;
                    let wave = source_waveform(&sp.wave, sp.dc, sp.amp, sp.freq, sp.phase, sp.offset, sp.delay, sp.damping, sp.v1, sp.v2, sp.rise, sp.fall, sp.width, sp.period, sp.fn_spec);
                    push!(c, "", Kind::I(Src { p: n("p"), n: n("n"), last: wave.eval(0.0), wave, ac_mag: sp.ac_mag, ac_phase: sp.ac_phase, e_del: 0.0, p_prev: 0.0 }));
                }
                "el_pwm" => {
                    let pp = ElPwmParams::try_read(&p)?;
                    let wave = Waveform::Pwm { lo: pp.lo, hi: pp.hi, fsw: pp.fsw, duty: pp.duty, carrier: Carrier::from_name(&pp.carrier), phase: pp.phase };
                    push!(c, "", Kind::V(Src { p: n("p"), n: n("n"), last: wave.eval(0.0), wave, ac_mag: pp.ac_mag, ac_phase: 0.0, e_del: 0.0, p_prev: 0.0 }));
                }
                "el_vcvs" => {
                    let gp = ElVcvsParams::try_read(&p)?;
                    push!(c, "", Kind::Vcvs { p: n("p"), n: n("n"), cp: n("cp"), cn: n("cn"), mu: gp.mu });
                }
                "el_vccs" => {
                    let gp = ElVccsParams::try_read(&p)?;
                    push!(c, "", Kind::Vccs { p: n("p"), n: n("n"), cp: n("cp"), cn: n("cn"), gm: gp.gm });
                }
                "el_ccvs" => {
                    let gp = ElCcvsParams::try_read(&p)?;
                    push!(c, "", Kind::Ccvs { p: n("p"), n: n("n"), sp: n("cp"), sn: n("cn"), rm: gp.rm });
                }
                "el_cccs" => {
                    let gp = ElCccsParams::try_read(&p)?;
                    push!(c, "", Kind::Cccs { p: n("p"), n: n("n"), sp: n("cp"), sn: n("cn"), beta: gp.beta });
                }
                "el_diode" => {
                    if p.choice("mode").starts_with("Shockley") {
                        let sp = ShockleyParams {
                            is0: p.num("is")?,
                            n: p.num("n")?,
                            rs: p.num("rs")?,
                            cj0: p.num("cj0")?,
                            vj: p.num("vj")?,
                            m: p.num("m")?,
                            fc: 0.5,
                            tt: p.num("tt")?,
                            eg: p.num("eg")?,
                            xti: p.num("xti")?,
                            t_nom: 25.0,
                        };
                        let mut st = ShockleyState::new(sp, n("p"), n("n"), t_amb);
                        st.heat = if heat_wired(project, c.id) {
                            semi_heat_of_params(&p, true)?
                        } else {
                            None
                        };
                        push!(c, "", Kind::Shockley(st));
                    } else {
                        let spec = semi_spec(&p, "el_diode")?;
                        let mut sw = Sw::new(n("n"), n("p"), Gate::Off, spec, t_amb);
                        sw.ext_case = heat_wired(project, c.id);
                        push!(c, "", Kind::Sw(sw));
                    }
                }
                "el_switch" => {
                    let sp = ElSwitchParams::try_read(&p)?;
                    let mut spec = SwitchSpec::ideal();
                    spec.r_on = sp.r_on;
                    spec.g_off = sp.g_off;
                    spec.v_th = sp.vth;
                    if sp.diode {
                        spec.diode = Some(DiodeSpec { vf: sp.vf, rd: sp.rd, tc_vf: 0.0, tc_rd: 0.0 });
                    }
                    push!(c, "", Kind::Sw(Sw::new(n("d"), n("s"), Gate::Pin { g: n("g"), th: spec.v_th }, spec, t_amb)));
                }
                "el_mosfet" | "el_igbt" => {
                    let spec = semi_spec(&p, &c.kind)?;
                    let (d, s) = if c.kind == "el_mosfet" { (n("d"), n("s")) } else { (n("c"), n("e")) };
                    let mut sw = Sw::new(d, s, Gate::Pin { g: n("g"), th: spec.v_th }, spec, t_amb);
                    sw.ext_case = heat_wired(project, c.id);
                    push!(c, "", Kind::Sw(sw));
                }
                "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
                    let averaged = p.choice("model").starts_with("Averaged");
                    let fsw = p.num("fsw")?;
                    if fsw <= 0.0 {
                        return Err("the switching frequency must be positive".into());
                    }
                    // square-wave (phase-shift) operation of a full bridge: open loop or driven by a dual-active-bridge controller
                    let dab_wired = nets.partners(c.id, "cmd").iter().any(|(id, _)| project.comp(*id).map(|x| x.kind == "el_dab_ctrl").unwrap_or(false));
                    let square = c.kind == "el_hbridge" && !averaged && (dab_wired || p.choice("ctrl") == SQUARE_WAVE);
                    let carrier = if square { Carrier::SawUp } else { Carrier::from_name(&p.choice("carrier")) };
                    let dead = if averaged { 0.0 } else { p.num("dead")? };
                    let spec = if averaged { SwitchSpec::ideal() } else { leg_spec(&p)? };
                    let (outs, tags): (Vec<usize>, Vec<&str>) = match c.kind.as_str() {
                        "el_half_bridge" => (vec![n("out")], vec!["leg"]),
                        "el_hbridge" => (vec![n("a"), n("b")], vec!["leg A", "leg B"]),
                        _ => (vec![n("a"), n("b"), n("c")], vec!["leg A", "leg B", "leg C"]),
                    };
                    let (dcp, dcn) = (n("dcp"), n("dcn"));
                    let hw = heat_wired(project, c.id);
                    let avg_loss = averaged && p.boolean("avg_loss");
                    let avg_r_on0 = if avg_loss { p.num("avg_r_on")?.max(0.0) } else { 0.0 };
                    let mut leg_ids = vec![];
                    let mut sw_idx = vec![];
                    let mut avg_idx = vec![];
                    let mut leg_elems: Vec<[usize; 2]> = vec![];
                    // open-loop duty ratios
                    let controlled = !nets.partners(c.id, "cmd").is_empty();
                    for (k, (out, tag)) in outs.iter().zip(&tags).enumerate() {
                        let mut leg = Leg::new(fsw, carrier, 0.0, dead, 0.5, None);
                        match c.kind.as_str() {
                            "el_half_bridge" => leg.duty_fn = Some(p.func("duty")),
                            "el_hbridge" if square => {
                                // 50 % duty, the legs in anti-phase: ±V_dc square wave, shifted by the phase-shift function / controller
                                leg.phase_off = 0.5 * k as f64;
                                leg.phase = leg.phase_off;
                                leg.phase_cmd = leg.phase_off;
                                if !dab_wired {
                                    leg.phase_fn = Some(p.func("shift"));
                                }
                            }
                            "el_hbridge" if !controlled => {
                                if k == 0 {
                                    leg.duty_fn = if p.choice("ctrl") == "Zero" { Some(FnSpec::Const { v: 0.5 }) } else { Some(p.func("duty")) };
                                } else {
                                    leg.mirror = Some(legs.len() - 1);
                                }
                            }
                            "el_inverter3" if !controlled => {
                                let (m, f) = (p.num("m")?, p.num("f_out")?);
                                let modulation = Modulation::from_name(&p.choice("modulation"));
                                leg.duty_fn = Some(FnSpec::Sine {
                                    amp: 0.5 * m,
                                    freq: f,
                                    phase: -(k as f64) * std::f64::consts::TAU / 3.0,
                                    offset: 0.5,
                                });
                                leg.inv3_mod = Some((modulation, k as u8));
                            }
                            _ => {}
                        }
                        legs.push(leg);
                        let li = legs.len() - 1;
                        leg_ids.push(li);
                        if averaged {
                            let ai = push!(c, tag, Kind::AvgLeg { dcp, dcn, out: *out, leg: li, duty: 0.5, r_on: avg_r_on0 });
                            avg_idx.push(ai);
                            leg_elems.push([ai, usize::MAX]);
                        } else {
                            let mut sw_hi = Sw::new(dcp, *out, Gate::Driven(2 * li), spec, t_amb);
                            let mut sw_lo = Sw::new(*out, dcn, Gate::Driven(2 * li + 1), spec, t_amb);
                            sw_hi.ext_case = hw;
                            sw_lo.ext_case = hw;
                            let hi = push!(c, &format!("{tag} high-side"), Kind::Sw(sw_hi));
                            let lo = push!(c, &format!("{tag} low-side"), Kind::Sw(sw_lo));
                            elems[hi].detail = false;
                            elems[lo].detail = false;
                            sw_idx.push(hi);
                            sw_idx.push(lo);
                            leg_elems.push([hi, lo]);
                        }
                    }
                    if !averaged && spec.kind != SwitchKind::Ideal {
                        push!(
                            c,
                            "total",
                            Kind::LossSum {
                                idx: sw_idx.clone(),
                                dcp,
                                dcn,
                                tau_sw: 1.0 / fsw,
                                e_sw_prev: 0.0,
                                e_sw_pool: 0.0,
                                g_sw: 0.0,
                                p_sw_prev: 0.0,
                            }
                        );
                    }
                    if !averaged && hw {
                        let mut h = Heat::new(0.0, 1.0, 0.0, 25.0, 0.0);
                        h.ext = true;
                        let ci = push!(
                            c,
                            "",
                            Kind::ConvHeat(eng::ConvHeatState {
                                sw_idx,
                                avg_idx: vec![],
                                dcp,
                                dcn,
                                fsw,
                                r_on0: 0.0,
                                tc_r: 0.0,
                                e_sw: 0.0,
                                i_ref: 0.0,
                                v_ref: 0.0,
                                g_loss: 0.0,
                                p_cond: 0.0,
                                p_sw: 0.0,
                                e_cond: 0.0,
                                e_sw_acc: 0.0,
                                p_cond_prev: 0.0,
                                p_sw_prev: 0.0,
                                heat: h,
                            })
                        );
                        elems[ci].emit = false;
                    } else if avg_loss {
                        let mut h = Heat::new(0.0, 1.0, 0.0, 25.0, 0.0);
                        // Keep temperature fixed at ambient unless driven by a wired thermal node
                        h.ext = true;
                        let tc_r = p.num("avg_tc_r")?;
                        let e_sw = p.num("avg_e_sw")?.max(0.0) * 1e-3;
                        let i_ref = p.num("avg_i_ref")?.max(0.0);
                        let v_ref = p.num("avg_v_ref")?.max(0.0);
                        push!(
                            c,
                            "",
                            Kind::ConvHeat(eng::ConvHeatState {
                                sw_idx: vec![],
                                avg_idx,
                                dcp,
                                dcn,
                                fsw,
                                r_on0: avg_r_on0,
                                tc_r,
                                e_sw,
                                i_ref,
                                v_ref,
                                g_loss: 0.0,
                                p_cond: 0.0,
                                p_sw: 0.0,
                                e_cond: 0.0,
                                e_sw_acc: 0.0,
                                p_cond_prev: 0.0,
                                p_sw_prev: 0.0,
                                heat: h,
                            })
                        );
                    }
                    conv.insert(c.id, ConvInfo { legs: leg_ids, dcp, dcn, fsw, vdc_nom: p.num("vdc_nom").unwrap_or(48.0), modulation: if c.kind == "el_inverter3" { Modulation::from_name(&p.choice("modulation")) } else { Modulation::Svpwm }, taken: false, leg_elems });
                }
                "el_pmsm" | "el_induction" | "el_dc_motor" | "el_voice_coil" => {
                    let mut mech = mech_of_params(&p, if c.kind == "el_voice_coil" { "mms" } else { "j" })?;
                    let mut pmsm_lut: Option<Box<eng::PmsmLutRuntime>> = None;
                    let kind = match c.kind.as_str() {
                        "el_pmsm" => {
                            let preset = p.choice("preset");
                            let (pp, rs, ld, lq, psif) = match pmsm_preset(&preset) {
                                Some(v) => v,
                                None => (p.int("pp")? as i64, p.num("rs")?, p.num("ld")?, p.num("lq")?, p.num("psif")?),
                            };
                            let lut_inline = p.text("machine_lut");
                            let lut_file = p.text("lut_file");
                            if !lut_inline.trim().is_empty() || !lut_file.trim().is_empty() {
                                let lut = crate::mag::link::MachineLut::load_spec(&lut_inline, &lut_file)
                                    .map_err(|e| format!("{}: {e}", c.name))?;
                                let (ld0, lq0, psif0) = lut.linear_equivalent();
                                let pp_lut = lut.pole_pairs.max(1) as f64;
                                let mut pm = Pmsm::new(
                                    [n("a"), n("b"), n("c")],
                                    pp_lut,
                                    rs,
                                    ld0,
                                    lq0,
                                    psif0,
                                    mech,
                                    p.num("th0")?.to_radians(),
                                );
                                let psi0 = lut.eval(0.0, 0.0, pm.mech.theta).psi;
                                pm.psi = psi0;
                                pmsm_lut = Some(Box::new(eng::PmsmLutRuntime::new(
                                    std::sync::Arc::new(lut),
                                    psi0,
                                )));
                                Kind::Pmsm(pm)
                            } else {
                                Kind::Pmsm(Pmsm::new([n("a"), n("b"), n("c")], pp as f64, rs, ld, lq, psif, mech, p.num("th0")?.to_radians()))
                            }
                        }
                        "el_induction" => {
                            let preset = p.choice("preset");
                            let (pp, rs, rr, lsgm, lm) = match im_preset(&preset) {
                                Some(v) => v,
                                None => (p.int("pp")? as i64, p.num("rs")?, p.num("rr")?, p.num("lsgm")?, p.num("lm")?),
                            };
                            Kind::Im(Im::new([n("a"), n("b"), n("c")], pp as f64, rs, rr, lsgm, lm, mech))
                        }
                        "el_voice_coil" => {
                            let (re, le) = (p.num("re")?, p.num("le")?.max(0.0));
                            if re <= 0.0 || mech.j <= 0.0 {
                                return Err("the coil resistance and the moving mass must be positive".into());
                            }
                            mech.k_s = p.num("kms")?.max(0.0);
                            mech.theta = p.num("x0")?;
                            let curve = p.boolean("bl_curve").then(|| p.func("bl_table"));
                            let bl0 = curve.as_ref().map(|f| f.eval(mech.theta)).unwrap_or(p.num("bl")?);
                            let piston_r = p.num("piston_radius").unwrap_or(0.0);
                            if piston_r < 0.0 {
                                return Err("the baffled piston radius must not be negative".into());
                            }
                            let rho_air = p.num("rho_air").unwrap_or(1.204);
                            let c_air = p.num("c_air").unwrap_or(343.0);
                            if piston_r > 0.0 && (rho_air <= 0.0 || c_air <= 0.0) {
                                return Err("the air density and sound speed must be positive when baffled piston radius > 0".into());
                            }
                            let mut d = Dcm::new(n("p"), n("n"), re, le, bl0, mech);
                            d.linear = true;
                            d.bl_fn = curve;
                            d.sd = p.num("sd")?.max(0.0);
                            d.piston_r = piston_r;
                            d.rho_air = rho_air;
                            d.c_air = c_air;
                            d.init_baffled_piston();
                            Kind::Dcm(d)
                        }
                        _ => {
                            let preset = p.choice("preset");
                            let (ra, la, k) = match dcm_preset(&preset) {
                                Some(v) => v,
                                None => (p.num("ra")?, p.num("la")?, p.num("k")?),
                            };
                            Kind::Dcm(Dcm::new(n("p"), n("n"), ra, la, k, mech))
                        }
                    };
                    let mut kind = kind;
                    let heat = heat_of_params(&p)?;
                    match &mut kind {
                        Kind::Pmsm(m) => m.heat = heat,
                        Kind::Im(m) => m.heat = heat,
                        Kind::Dcm(m) => m.heat = heat,
                        _ => {}
                    }
                    let i = push!(c, "", kind);
                    elems[i].pmsm_lut = pmsm_lut;
                    motor.insert(c.id, i);
                    let connected = project.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft"));
                    if connected {
                        links_wanted.push((i, c.id));
                    }
                }
                "el_voltmeter" => {
                    let nn = if nets.pins.get(&n("n")).copied().unwrap_or(0) <= 1 && n("n") != 0 { 0 } else { n("n") };
                    push!(c, "", Kind::Voltmeter(Meter { p: n("p"), n: nn, acc: 0.0, acc2: 0.0, e: 0.0, val: 0.0, pw: 0.0 }));
                }
                "el_ammeter" => {
                    push!(c, "", Kind::Ammeter(Meter { p: n("p"), n: n("n"), acc: 0.0, acc2: 0.0, e: 0.0, val: 0.0, pw: 0.0 }));
                }
                "el_zprobe" => {
                    let i = push!(c, "", Kind::Zprobe { p: n("p"), n: n("n") });
                    elems[i].emit = false;
                    zprobes.push((c.name.clone(), n("p"), n("n")));
                }
                "el_nmos" | "el_pmos" => {
                    let is_pmos = c.kind == "el_pmos";
                    let dj = p.text("device_json");
                    let mut ep = if !dj.trim().is_empty() {
                        match devices::import_device_json(&dj)? {
                            ImportedDevice::LogicMos { spec, .. } => {
                                let w = spec.w;
                                let l = spec.l;
                                EkvmosParams {
                                    is_pmos,
                                    w,
                                    l,
                                    vth0: if is_pmos { -spec.vth0.abs() } else { spec.vth0.abs() },
                                    tox: spec.tox,
                                    gamma: spec.gamma,
                                    phi_f: if spec.phi_f < 0.55 { 2.0 * spec.phi_f } else { spec.phi_f },
                                    mu0: spec.mu0,
                                    theta: spec.theta,
                                    vsat: spec.vsat,
                                    lambda: spec.lambda,
                                    dibl: spec.dibl,
                                    alpha_vth: if is_pmos { -spec.alpha_vth } else { spec.alpha_vth },
                                    k_mu: spec.k_mu.abs(),
                                    cj0: if spec.cj0 > 0.0 && spec.cj0 < 1e-8 {
                                        spec.cj0 / (3.0 * w * l).max(1e-18)
                                    } else if spec.cj0 >= 1e-8 {
                                        spec.cj0
                                    } else {
                                        1.0e-3
                                    },
                                    cgso: spec.cgso,
                                    cgdo: spec.cgdo,
                                    cgbo: spec.cgbo,
                                    ad: 3.0 * w * l,
                                    as_: 3.0 * w * l,
                                    ..if is_pmos { EkvmosParams::pmos_180nm() } else { EkvmosParams::nmos_180nm() }
                                }
                            }
                            _ => return Err("device_json is not a logic MOSFET specification".into()),
                        }
                    } else {
                        let preset = p.choice("preset");
                        if preset != "Custom" {
                            let mut base = EkvmosParams::preset(&preset)
                                .ok_or_else(|| format!("unknown MOSFET preset '{preset}'"))?;
                            // the preset defines the device; geometry and threshold override it only when the
                            // attribute was changed from its default (a component always carries the defaults)
                            let set = |k: &str| crate::validate::analysis_map::has_non_default_param(c, k);
                            if set("w") { base.w = p.num("w")?; }
                            if set("l") { base.l = p.num("l")?; }
                            if set("mult") { base.mult = p.num("mult")?; }
                            if set("vth0") {
                                let v = p.num("vth0")?;
                                base.vth0 = if is_pmos { -v.abs() } else { v.abs() };
                            }
                            base.is_pmos = is_pmos;
                            base.ad = 3.0 * base.w * base.l;
                            base.as_ = 3.0 * base.w * base.l;
                            base
                        } else {
                            let w = p.num("w")?;
                            let l = p.num("l")?;
                            let vth_raw = p.num("vth0")?;
                            EkvmosParams {
                                is_pmos,
                                w,
                                l,
                                mult: p.num("mult")?,
                                vth0: if is_pmos { -vth_raw.abs() } else { vth_raw.abs() },
                                tox: p.num("tox")?,
                                gamma: p.num("gamma")?,
                                phi_f: p.num("phi_f")?,
                                mu0: p.num("mu0")?,
                                theta: p.num("theta")?,
                                vsat: p.num("vsat")?,
                                lambda: p.num("lambda")?,
                                dibl: p.num("dibl")?,
                                alpha_vth: p.num("alpha_vth")?,
                                k_mu: p.num("k_mu")?.abs(),
                                cgso: p.num("cgso")?,
                                cgdo: p.num("cgdo")?,
                                cgbo: p.num("cgbo")?,
                                cj0: p.num("cj0")?,
                                ad: 3.0 * w * l,
                                as_: 3.0 * w * l,
                                ..if is_pmos { EkvmosParams::pmos_180nm() } else { EkvmosParams::nmos_180nm() }
                            }
                        }
                    };
                    if ep.w <= 0.0 || ep.l <= 0.0 || ep.mult <= 0.0 || ep.tox <= 0.0 {
                        return Err("channel width, length, multiplier and oxide thickness must be positive".into());
                    }
                    ep.is_pmos = is_pmos;
                    let mut st = EkvmosState::new(ep, [n("d"), n("g"), n("s"), n("b")], t_amb);
                    st.heat = semi_heat_of_params(&p, false)?;
                    push!(c, "", Kind::Mosfet(st));
                }
                "el_npn" | "el_pnp" => {
                    let is_pnp = c.kind == "el_pnp";
                    let dj = p.text("device_json");
                    let mut bp = if !dj.trim().is_empty() {
                        match devices::import_device_json(&dj)? {
                            ImportedDevice::Bjt { spec, .. } => BjtParams {
                                is_pnp,
                                is0: spec.is,
                                bf: spec.bf,
                                br: spec.br,
                                nf: spec.nf,
                                nr: spec.nr,
                                vaf: spec.vaf,
                                var: spec.var,
                                ikf: spec.ikf,
                                rb: spec.rb,
                                rc: spec.rc,
                                re: spec.re,
                                cje: spec.cje,
                                cjc: spec.cjc,
                                tf: spec.tf,
                                tr: spec.tr,
                                eg: spec.eg,
                                xti: spec.xti,
                                xtb: spec.xtb,
                                ..BjtParams::small_signal_npn()
                            },
                            _ => return Err("device_json is not a BJT specification".into()),
                        }
                    } else {
                        let preset = p.choice("preset");
                        if preset != "Custom" {
                            devices::bjt_preset(&preset, is_pnp)
                                .map(|spec| BjtParams {
                                    is_pnp,
                                    is0: spec.is,
                                    bf: spec.bf,
                                    br: spec.br,
                                    nf: spec.nf,
                                    nr: spec.nr,
                                    vaf: spec.vaf,
                                    var: spec.var,
                                    ikf: spec.ikf,
                                    rb: spec.rb,
                                    rc: spec.rc,
                                    re: spec.re,
                                    cje: spec.cje,
                                    cjc: spec.cjc,
                                    tf: spec.tf,
                                    tr: spec.tr,
                                    eg: spec.eg,
                                    xti: spec.xti,
                                    xtb: spec.xtb,
                                    ..BjtParams::small_signal_npn()
                                })
                                .or_else(|| BjtParams::preset(&preset))
                                .ok_or_else(|| format!("unknown BJT preset '{preset}'"))?
                        } else {
                            BjtParams {
                                is_pnp,
                                is0: p.num("is")?,
                                bf: p.num("bf")?,
                                br: p.num("br")?,
                                nf: p.num("nf")?,
                                nr: p.num("nr")?,
                                vaf: p.num("vaf")?,
                                var: p.num("var")?,
                                ikf: p.num("ikf")?,
                                rb: p.num("rb")?,
                                rc: p.num("rc")?,
                                re: p.num("re")?,
                                cje: p.num("cje")?,
                                cjc: p.num("cjc")?,
                                tf: p.num("tf")?,
                                tr: p.num("tr")?,
                                eg: p.num("eg")?,
                                xti: p.num("xti")?,
                                xtb: p.num("xtb")?,
                                ..BjtParams::small_signal_npn()
                            }
                        }
                    };
                    bp.is_pnp = is_pnp;
                    let nc = n("c");
                    let nb = n("b");
                    let ne = n("e");
                    let ci = if bp.rc > 0.0 {
                        let k = nets.n_nodes + extra_nodes;
                        extra_nodes += 1;
                        k
                    } else { nc };
                    let bi = if bp.rb > 0.0 {
                        let k = nets.n_nodes + extra_nodes;
                        extra_nodes += 1;
                        k
                    } else { nb };
                    let ei = if bp.re > 0.0 {
                        let k = nets.n_nodes + extra_nodes;
                        extra_nodes += 1;
                        k
                    } else { ne };
                    let mut st = BjtState::new(bp, [nc, nb, ne], [ci, bi, ei], t_amb);
                    st.heat = semi_heat_of_params(&p, false)?;
                    push!(c, "", Kind::Bjt(st));
                }
                "el_opamp" => {
                    let op = OpAmpParams {
                        rin: p.num("rin")?,
                        cin: p.num("cin")?,
                        a0: p.num("a0")?,
                        gbw: p.num("gbw")?,
                        sr: p.num("sr")?,
                        rout: p.num("rout")?,
                        vos: p.num("vos")?,
                        vdrop: p.num("vdrop")?,
                        rail_powered: p.boolean("rail_powered"),
                        vdd_nom: p.num("vdd_nom")?,
                        vss_nom: p.num("vss_nom")?,
                        iq: p.num("iq")?,
                        cp: 10.0e-12,
                    };
                    let mut m = OpAmpModel::new(op, n("inp"), n("inm"), n("out"), n("vdd"), n("vss"));
                    m.heat = heat_of_params(&p)?;
                    push!(c, "", Kind::OpAmp(m));
                }
                "el_comparator" => {
                    let mut m = ComparatorModel::new(
                        p.boolean("open_drain"),
                        p.num("tpd")?,
                        p.num("hyst")?,
                        p.num("vos")?,
                        p.num("rout")?,
                        p.num("cin")?,
                        n("inp"),
                        n("inm"),
                        n("out"),
                        n("vdd"),
                        n("vss"),
                    );
                    m.cout = p.num("cout")?;
                    m.rail_powered = p.boolean("rail_powered");
                    m.vdd_nom = p.num("vdd_nom")?;
                    m.vss_nom = p.num("vss_nom")?;
                    push!(c, "", Kind::Comparator(m));
                }
                "el_schmitt" => {
                    let mut m = SchmittModel::new(
                        p.boolean("inverting"),
                        p.num("vtp_frac")?,
                        p.num("vtn_frac")?,
                        p.num("tpd")?,
                        p.num("rout")?,
                        p.num("cin")?,
                        p.num("cout")?,
                        n("in"),
                        n("out"),
                        n("vdd"),
                        n("vss"),
                    );
                    m.rail_powered = p.boolean("rail_powered");
                    m.vdd_nom = p.num("vdd_nom")?;
                    m.vss_nom = p.num("vss_nom")?;
                    push!(c, "", Kind::Schmitt(m));
                }
                "el_gate" => {
                    let func = match p.choice("func").as_str() {
                        "NOT" => GateFunc::Not,
                        "BUF" => GateFunc::Buf,
                        "AND" => GateFunc::And,
                        "NAND" => GateFunc::Nand,
                        "OR" => GateFunc::Or,
                        "NOR" => GateFunc::Nor,
                        "XOR" => GateFunc::Xor,
                        "XNOR" => GateFunc::Xnor,
                        "MUX2" => GateFunc::Mux2,
                        "TRI" => GateFunc::Tri,
                        other => return Err(format!("unknown logic gate function '{other}'")),
                    };
                    let mut m = LogicGateModel::new(
                        func,
                        p.int("n_in")?.max(1) as usize,
                        [n("a"), n("b"), n("c"), n("d")],
                        n("en"),
                        n("out"),
                        n("vdd"),
                        n("vss"),
                    );
                    m.vil_frac = if c.params.contains_key("vil_frac") { p.num("vil_frac")? } else { opts.logic_vil_frac };
                    m.vih_frac = if c.params.contains_key("vih_frac") { p.num("vih_frac")? } else { opts.logic_vih_frac };
                    m.tp_lh = p.num("tp_lh")?;
                    m.tp_hl = p.num("tp_hl")?;
                    m.rout_p = p.num("rout_p")?;
                    m.rout_n = p.num("rout_n")?;
                    m.cin = p.num("cin")?;
                    m.cout = p.num("cout")?;
                    m.internal_rails = p.boolean("internal_rails");
                    m.vdd_nom = if c.params.contains_key("vdd_nom") { p.num("vdd_nom")? } else { opts.logic_vdd_default };
                    m.vss_nom = p.num("vss_nom")?;
                    m.heat = heat_of_params(&p)?;
                    push!(c, "", Kind::Gate(m));
                }
                "el_dff" => {
                    let edge = if p.choice("edge") == "Falling" { EdgeKind::Falling } else { EdgeKind::Rising };
                    let reset_mode = match p.choice("reset_mode").as_str() {
                        "Async High" => ResetMode::AsyncHigh,
                        "Async Low" => ResetMode::AsyncLow,
                        "Sync High" => ResetMode::SyncHigh,
                        _ => ResetMode::None,
                    };
                    let mut m = DffModel::new(
                        edge,
                        reset_mode,
                        p.boolean("init_q"),
                        n("d"),
                        n("clk"),
                        n("rst"),
                        n("set"),
                        n("q"),
                        n("qn"),
                        n("vdd"),
                        n("vss"),
                    );
                    m.t_setup = p.num("t_setup")?;
                    m.t_hold = p.num("t_hold")?;
                    m.tp_cq = p.num("tp_cq")?;
                    m.rout = p.num("rout")?;
                    m.cin = p.num("cin")?;
                    m.cout = p.num("cout")?;
                    m.internal_rails = p.boolean("internal_rails");
                    m.vdd_nom = if c.params.contains_key("vdd_nom") { p.num("vdd_nom")? } else { opts.logic_vdd_default };
                    m.vss_nom = p.num("vss_nom")?;
                    m.heat = heat_of_params(&p)?;
                    push!(c, "", Kind::Dff(m));
                }
                "el_dlatch" => {
                    let mut m = DLatchModel::new(
                        p.boolean("active_high"),
                        p.boolean("init_q"),
                        n("d"),
                        n("en"),
                        n("rst"),
                        n("q"),
                        n("qn"),
                        n("vdd"),
                        n("vss"),
                    );
                    m.tp_dq = p.num("tp_dq")?;
                    m.tp_enq = p.num("tp_enq")?;
                    m.rout = p.num("rout")?;
                    m.cin = p.num("cin")?;
                    m.cout = p.num("cout")?;
                    m.internal_rails = p.boolean("internal_rails");
                    m.vdd_nom = if c.params.contains_key("vdd_nom") { p.num("vdd_nom")? } else { opts.logic_vdd_default };
                    m.vss_nom = p.num("vss_nom")?;
                    m.heat = heat_of_params(&p)?;
                    push!(c, "", Kind::DLatch(m));
                }
                "el_clock" => {
                    let mut m = ClockGen::new(p.num("freq")?, n("out"), n("vss"));
                    m.duty = p.num("duty")?;
                    m.v_lo = p.num("v_lo")?;
                    m.v_hi = p.num("v_hi")?;
                    m.tr = p.num("tr")?;
                    m.tf = p.num("tf")?;
                    m.delay = p.num("delay")?;
                    m.jitter_rms = p.num("jitter_rms")?;
                    m.rout = p.num("rout")?;
                    push!(c, "", Kind::Clock(m));
                }
                "el_pattern" => {
                    let mut m = PatternGen::from_str(
                        p.int("width")?.clamp(1, 8) as usize,
                        p.num("f_bit")?,
                        &p.text("pattern"),
                        p.boolean("repeat"),
                        [n("b0"), n("b1"), n("b2"), n("b3"), n("b4"), n("b5"), n("b6"), n("b7")],
                        n("vss"),
                    )?;
                    m.v_lo = p.num("v_lo")?;
                    m.v_hi = p.num("v_hi")?;
                    m.tr = p.num("tr")?;
                    m.tf = p.num("tf")?;
                    m.rout = p.num("rout")?;
                    push!(c, "", Kind::Pattern(m));
                }
                "el_adc" => {
                    let mut m = AdcModel::new(
                        p.int("bits")?.clamp(1, 12) as u8,
                        p.num("v_fs")?,
                        n("in"),
                        n("vref_n"),
                        n("clk"),
                        [n("b0"), n("b1"), n("b2"), n("b3"), n("b4"), n("b5"), n("b6"), n("b7"), 0, 0, 0, 0],
                    );
                    m.v_ref_lo = p.num("v_ref_lo")?;
                    m.v_lo = p.num("v_lo")?;
                    m.v_hi = p.num("v_hi")?;
                    m.ts = p.num("ts")?;
                    m.rout = p.num("rout")?;
                    m.cin = p.num("cin")?;
                    m.tr = p.num("tr")?;
                    push!(c, "", Kind::Adc(m));
                }
                "el_dac" => {
                    let mut m = DacModel::new(
                        p.int("bits")?.clamp(1, 12) as u8,
                        p.num("v_fs")?,
                        [n("b0"), n("b1"), n("b2"), n("b3"), n("b4"), n("b5"), n("b6"), n("b7"), 0, 0, 0, 0],
                        n("out"),
                        n("vref_n"),
                    );
                    m.v_ref_lo = p.num("v_ref_lo")?;
                    m.v_th = p.num("v_th")?;
                    m.full_scale_max = p.boolean("full_scale_max");
                    m.rout = p.num("rout")?;
                    m.tr = p.num("tr")?;
                    m.cin = p.num("cin")?;
                    push!(c, "", Kind::Dac(m));
                }
                "el_saturable_inductor" => {
                    let (model, vol) = match p.choice("model").as_str() {
                        "Core B-H" => {
                            let bh = match p.choice("material").as_str() {
                                "MnZn power ferrite" => SemiBhCurve::mnzn_ferrite(),
                                "Custom B-H" => SemiBhCurve::from_bh_table(&table_points(&p.func("bh_table")))?,
                                _ => SemiBhCurve::silicon_steel(),
                            };
                            let (a_c, l_c) = (p.num("a_c")?, p.num("l_c")?);
                            (SatIndModel::CoreBH { bh, n_turns: p.num("n_turns")?, a_c, l_c, gap: p.num("gap")?, k_stack: p.num("k_stack")? }, a_c * l_c)
                        }
                        "Flux table psi(i)" => {
                            let pts = table_points(&p.func("psi_table"));
                            let has_neg = pts.iter().any(|x| x[0] < 0.0);
                            let sp = if has_neg { PchipSpline::new(&pts, 1e-12)? } else { PchipSpline::new_odd(&pts, 1e-12)? };
                            (SatIndModel::PsiTable(sp), 1e-5)
                        }
                        _ => (SatIndModel::SmoothL { l0: p.num("l0")?, l_inf: p.num("l_inf")?, i_sat: p.num("i_sat")?, n: p.num("sat_n")? }, 1e-5),
                    };
                    let sp = SatInductorParams {
                        model,
                        r0: p.num("r")?,
                        tc_r: p.num("alpha_r")?,
                        t_ref: p.num("T_ref")?,
                        core_loss: CoreLossParams {
                            k_steinmetz: p.num("k_steinmetz")?,
                            alpha: p.num("alpha")?,
                            beta: p.num("beta")?,
                            k_eddy: p.num("k_eddy")?,
                            volume: vol.max(1e-9),
                            delta_b_ref: 1.0,
                        },
                    };
                    let mut st = SatInductorState::new(sp, n("p"), n("n"), p.num("ic")?, t_amb);
                    st.heat = heat_of_params(&p)?;
                    push!(c, "", Kind::SatInd(st));
                }
                "el_solenoid" => {
                    let mag = if p.choice("mag_mode") == "2D LUT" {
                        let psi_raw = p.text("psi_lut");
                        let psi = lut2d_from_json(&psi_raw, true)?;
                        let f_raw = p.text("force_lut");
                        let force = if f_raw.trim().is_empty() { None } else { Some(lut2d_from_json(&f_raw, false)?) };
                        SolenoidMag::Lut { psi, force }
                    } else {
                        let bh = match p.choice("material").as_str() {
                            "MnZn power ferrite" => SemiBhCurve::mnzn_ferrite(),
                            "Custom B-H" => SemiBhCurve::from_bh_table(&table_points(&p.func("bh_table")))?,
                            _ => SemiBhCurve::silicon_steel(),
                        };
                        SolenoidMag::Analytic {
                            bh,
                            n_turns: p.num("n_turns")?,
                            a_c: p.num("a_c")?,
                            l_c: p.num("l_c")?,
                            k_stack: p.num("k_stack")?,
                            a_g: p.num("a_g")?,
                            g0: p.num("g0")?,
                            g_min: p.num("g_min")?,
                            gap_sign: p.num("gap_sign")?,
                            r_leak: p.num("r_leak")?,
                            l_leak: p.num("l_leak")?,
                        }
                    };
                    let sp = SolenoidParams {
                        mag,
                        r0: p.num("r")?,
                        tc_r: p.num("alpha_r")?,
                        t_ref: p.num("T_ref")?,
                        mass: p.num("mass")?,
                        k_spring: p.num("k_spring")?,
                        x_rest: p.num("x_rest")?,
                        damping: p.num("b")?,
                        x_min: p.num("x_min")?,
                        x_max: p.num("x_max")?,
                        k_stop: p.num("k_stop")?,
                        c_stop: p.num("c_stop")?,
                        f_ext: p.func("load"),
                    };
                    let mut st = SolenoidState::new(sp, n("p"), n("n"), p.num("x0")?, p.num("w0")?, t_amb);
                    st.heat = heat_of_params(&p)?;
                    let ei = push!(c, "", Kind::Solenoid(st));
                    links_wanted.push((ei, c.id));
                }
                "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" => {}
                other => return Err(format!("unknown circuit component '{other}'")),
            }
            Ok(())
        })()
        .map_err(ctx)?;
    }

    // DAC sig_in wired to an ADC sig_out (direct micro-step coupling) or to a ctl_* control block
    // output (macro-step SignalGraph coupling via Runtime::set_source).
    for c in comps.iter().filter(|c| c.kind == "el_dac") {
        let src = nets.partners(c.id, "sig_in").into_iter().find_map(|(id, pt)| {
            let adc = project.comp(id).filter(|x| x.kind == "el_adc" && pt == "sig_out")?;
            elems.iter().position(|e| e.comp == adc.name && matches!(e.kind, Kind::Adc(_)))
        });
        let ctl_wired = src.is_none()
            && project.connections.iter().any(|cn| {
                let other = if cn.a.comp == c.id && cn.a.interface == "sig_in" {
                    Some(cn.b.comp)
                } else if cn.b.comp == c.id && cn.b.interface == "sig_in" {
                    Some(cn.a.comp)
                } else {
                    None
                };
                other.and_then(|oid| project.comp(oid)).is_some_and(|x| crate::control_blocks::is_block_kind(&x.kind))
            });
        if (src.is_some() || ctl_wired)
            && let Some(d) = elems.iter_mut().find_map(|e| match &mut e.kind {
                Kind::Dac(d) if e.comp == c.name => Some(d),
                _ => None,
            })
        {
            d.sig_src = src;
            if ctl_wired {
                d.ext_sig = Some(0.0);
            }
        }
    }

    // ------------------------------------------------------------------ pass 2: controllers
    let mut ctrls: Vec<Controller> = vec![];
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl")) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let want_conv = if c.kind == "el_dc_ctrl" { "el_hbridge" } else { "el_inverter3" };
        let want_motor = match c.kind.as_str() {
            "el_foc" => "el_pmsm",
            "el_dc_ctrl" => "el_dc_motor",
            _ => "el_induction",
        };
        let cv_id = nets
            .partners(c.id, "cmd")
            .into_iter()
            .find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false))
            .map(|x| x.0);
        let Some(cv_id) = cv_id else {
            return Err(format!(
                "{name}: wire the cmd interface to a {} ('cmd' interface)",
                if want_conv == "el_hbridge" { "H-Bridge" } else { "Three-Phase Inverter" }
            ));
        };
        let m_id = nets
            .partners(c.id, "meas")
            .into_iter()
            .find(|(_, pt)| pt == "sense")
            .and_then(|(id, _)| project.comp(id).filter(|x| x.kind == want_motor).map(|x| x.id));
        if m_id.is_none() && c.kind != "el_vhz" {
            return Err(format!(
                "{name}: wire the meas interface to the sense interface of a {}",
                if want_motor == "el_pmsm" { "PMSM" } else { "DC Motor" }
            ));
        }
        let ci = conv.get_mut(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        if ci.taken {
            return Err(format!("{name}: the converter already has a controller"));
        }
        ci.taken = true;
        for l in &ci.legs {
            legs[*l].duty_fn = None;
            legs[*l].inv3_mod = None;
            legs[*l].mirror = None;
            legs[*l].duty = 0.5;
        }
        let mi = m_id.and_then(|id| motor.get(&id).copied());
        let rpm = std::f64::consts::PI / 30.0;
        let (kind, raw_ts) = match c.kind.as_str() {
            "el_foc" => {
                let fp = ElFocParams::try_read(&p)?;
                let Some(Kind::Pmsm(m)) = mi.map(|i| &elems[i].kind) else { return Err(format!("{name}: no PMSM")) };
                let torque_mode = fp.mode == "Torque";
                let mut f = Foc::new(
                    m.pp,
                    m.rs,
                    m.ld,
                    m.lq,
                    m.psif,
                    if fp.j_est > 0.0 { fp.j_est } else { m.mech.j },
                    std::f64::consts::TAU * fp.alpha_c,
                    std::f64::consts::TAU * fp.alpha_s,
                    fp.i_max,
                    fp.mtpa,
                    fp.fw,
                    fp.k_u,
                    torque_mode,
                    fp.ref_fn,
                    fp.id_ref,
                    ci.vdc_nom,
                );
                f.ref_scale = if torque_mode { 1.0 } else { rpm };
                if fp.enable != (FnSpec::Const { v: 1.0 }) {
                    f.enable = Some(fp.enable);
                }
                f.v_lim = ci.modulation.v_lim();
                (CtrlKind::Foc(f), fp.ts)
            }
            "el_vhz" => {
                let vp = ElVhzParams::try_read(&p)?;
                let mut v = Vhz::new(vp.v_rated, vp.f_rated, vp.v_boost, vp.f_ref, vp.ramp, ci.vdc_nom);
                v.v_lim = ci.modulation.v_lim();
                if vp.enable != (FnSpec::Const { v: 1.0 }) {
                    v.enable = Some(vp.enable);
                }
                (CtrlKind::Vhz(v), vp.ts)
            }
            _ => {
                let dp = ElDcCtrlParams::try_read(&p)?;
                let Some(Kind::Dcm(m)) = mi.map(|i| &elems[i].kind) else { return Err(format!("{name}: no DC motor")) };
                let mut d = DcDrive::new(
                    m.ra,
                    m.la,
                    m.k,
                    if dp.j_est > 0.0 { dp.j_est } else { m.mech.j },
                    std::f64::consts::TAU * dp.alpha_c,
                    std::f64::consts::TAU * dp.alpha_s,
                    dp.i_max,
                    dp.ref_fn,
                    48.0,
                );
                d.ref_scale = rpm;
                if dp.enable != (FnSpec::Const { v: 1.0 }) {
                    d.enable = Some(dp.enable);
                }
                (CtrlKind::Dc(d), dp.ts)
            }
        };
        let ts = if raw_ts > 0.0 {
            raw_ts
        } else if ci.fsw > 0.0 {
            1.0 / ci.fsw
        } else {
            1e-4
        };
        ctrls.push(Controller {
            comp: name,
            kind,
            ts,
            next_t: 0.0,
            legs: ci.legs.clone(),
            machine: mi,
            dc: (ci.dcp, ci.dcn),
            modulation: ci.modulation,
            sense: None,
            aux: (0, 0),
            leg_elems: vec![],
        });
    }

    // ------------------------------------------------------------------ pass 3: grid-converter and DAB controllers
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_afe_ctrl" | "el_dab_ctrl")) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let want_conv = if c.kind == "el_afe_ctrl" { "el_inverter3" } else { "el_hbridge" };
        let find_conv = |interface: &str| {
            nets.partners(c.id, interface)
                .into_iter()
                .find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false))
                .map(|x| x.0)
        };
        let Some(cv_id) = find_conv("cmd") else {
            return Err(format!(
                "{name}: wire the cmd interface to the cmd interface of a {}",
                if want_conv == "el_hbridge" { "H-Bridge (secondary bridge)" } else { "Three-Phase Inverter" }
            ));
        };
        let ci = conv.get_mut(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        if ci.taken {
            return Err(format!("{name}: the converter already has a controller"));
        }
        ci.taken = true;
        if ci.leg_elems.iter().any(|e| e[1] == usize::MAX) {
            return Err(format!(
                "{name}: the converter must use the switching model (the gating is derived from the carrier)"
            ));
        }
        let tau = std::f64::consts::TAU;
        let (kind, sense, aux, raw_ts) = if c.kind == "el_afe_ctrl" {
            let ap = ElAfeCtrlParams::try_read(&p)?;
            for l in &ci.legs {
                legs[*l].duty_fn = None;
                legs[*l].inv3_mod = None;
                legs[*l].mirror = None;
                legs[*l].duty = 0.5;
            }
            let afe = Afe::new(
                ap.l,
                ap.r,
                ap.c_dc,
                tau * ap.alpha_c,
                tau * ap.alpha_v,
                ap.i_max,
                ap.ref_fn,
                ap.iq_ref,
                ap.f_grid,
                ap.pll_bw,
                ap.k_u,
                ci.vdc_nom,
            );
            (
                CtrlKind::Afe(afe),
                Some([nets.n(c.id, "a"), nets.n(c.id, "b"), nets.n(c.id, "c"), nets.n(c.id, "n")]),
                (0, 0),
                ap.ts,
            )
        } else {
            let dp = ElDabCtrlParams::try_read(&p)?;
            let pri = nets
                .partners(c.id, "pri")
                .into_iter()
                .find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == "el_hbridge").unwrap_or(false))
                .map(|x| x.0);
            let Some(pri) = pri else {
                return Err(format!("{name}: wire the pri interface to the cmd interface of the primary H-Bridge"));
            };
            let pi = conv.get(&pri).ok_or_else(|| format!("{name}: the primary bridge is not part of the circuit"))?;
            let aux = (pi.dcp, pi.dcn);
            let ci = conv.get(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
            if dp.lk <= 0.0 || dp.ratio <= 0.0 {
                return Err(format!("{name}: the series inductance and the turns ratio must be positive"));
            }
            let dab = Dab::new(
                dp.lk,
                dp.ratio,
                ci.fsw,
                dp.c_out,
                tau * dp.alpha_v,
                dp.i_max,
                dp.d_max.clamp(0.01, 0.49),
                dp.ref_fn,
            );
            (CtrlKind::Dab(dab), None, aux, dp.ts)
        };
        let ci = conv.get(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        let ts = if raw_ts > 0.0 {
            raw_ts
        } else if ci.fsw > 0.0 {
            1.0 / ci.fsw
        } else {
            1e-4
        };
        ctrls.push(Controller {
            comp: name,
            kind,
            ts,
            next_t: 0.0,
            legs: ci.legs.clone(),
            machine: None,
            dc: (ci.dcp, ci.dcn),
            modulation: ci.modulation,
            sense,
            aux,
            leg_elems: ci.leg_elems.clone(),
        });
    }

    // ------------------------------------------------------------------ Chrono coupling
    let mut links = vec![];
    // Avoid adding a duplicate dummy shaft when `assemble.rs` already adds one for another
    // pure-0D domain (`refrig`, `hyd`, `mag`, `control`); keep a single inert shaft for
    // circuit-only (+ thermal) models so Chrono's clock remains valid whenever Chrono is stepped.
    let assemble_adds_dummy_shaft = project.components.iter().any(|c| {
        crate::refrig::is_refrig(&c.kind)
            || crate::hyd::is_hyd(&c.kind)
            || crate::mag::is_magnetic(&c.kind)
            || crate::control::is_control(&c.kind)
    });
    if pure && !assemble_adds_dummy_shaft {
        // keeps the Chrono clock running for a model without mechanical parts
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }
    let gs = if links_wanted.is_empty() && piezo_mech_wanted.is_empty() { 0 } else { cx.ground_shaft()? };
    // the electromagnetic damping is also given to Chrono implicitly (a damper on the shaft) in a transient run with a
    // solver that takes damper Jacobians; the iterative rigid-system solvers apply spring-damper torques explicitly
    let implicit = project.study.kind == crate::model::StudyKind::Transient
        && !(2..=4).contains(&project.study.effective_solver().code());
    for (ei, cid) in links_wanted {
        let Some(&sid) = shaft_interfaces.get(&(cid, "shaft".to_string())) else { continue };
        if sid == gs {
            cx.log.push(format!(
                "{}: the shaft interface is connected to ground only: the built-in rotor mechanics are used",
                project.comp(cid).map(|c| c.name.as_str()).unwrap_or("")
            ));
            continue;
        }
        // the reaction of the machine torque: the ground, or the body wired to the housing interface (stator)
        let linear =
            matches!(&elems[ei].kind, Kind::Dcm(d) if d.linear) || matches!(&elems[ei].kind, Kind::Solenoid(_));
        let axis = project
            .comp(cid)
            .and_then(|c| {
                let p = P { comp: c, project, case };
                p.get_opt("housing_axis").map(|_| p.vec3("housing_axis"))
            })
            .transpose()?
            .unwrap_or([0.0, 0.0, 1.0]);
        let rs = if linear {
            cx.reaction_shaft_translation(cid, "housing", axis)
        } else {
            cx.reaction_shaft(cid, "housing", axis)
        }
        .map_err(|e| format!("{}: {e}", project.comp(cid).map(|c| c.name.as_str()).unwrap_or("")))?;
        let housing = (rs != gs).then_some(rs);
        let item = cx.sim.shaft_couple_add(12, sid, rs, -1, &[], -1, -1)?;
        // shaft state relative to the housing; a rotor counts its angle from the start, a coil's position is the shaft coordinate
        let mut s = cx.sim.shaft_get(sid);
        if let Some(h) = housing {
            let sh = cx.sim.shaft_get(h);
            for k in 0..3 {
                s[k] -= sh[k];
            }
        }
        let theta0 = if linear { 0.0 } else { s[0] };
        s[0] -= theta0;
        sync_machine(&mut elems[ei].kind, s, 0.0);
        if let Some(m) = mech_of(&mut elems[ei].kind) {
            m.ext = true;
        }
        // Current-regulated drives (FOC, DC drive) cancel natural back-EMF damping; voltage-fed open-loop V/Hz keeps it.
        let current_regulated =
            ctrls.iter().any(|k| k.machine == Some(ei) && matches!(k.kind, CtrlKind::Foc(_) | CtrlKind::Dc(_)));
        let damp = match project.comp(cid) {
            Some(comp) if implicit && !current_regulated => {
                em_damping(project, &comps, &nets, case, comp, &elems[ei].kind)
            }
            _ => 0.0,
        };
        if damp > 0.0 {
            cx.sim.shaft_couple_add(0, sid, rs, -1, &[0.0, damp, 0.0], -1, -1)?;
        }
        links.push(MotorLink { elem: ei, shaft: sid, item, housing, theta0, damp });
    }
    let mut piezo_mech: Vec<PiezoMechLink> = vec![];
    for (ei, cid, par, raw_axis) in piezo_mech_wanted {
        let len = (raw_axis[0] * raw_axis[0] + raw_axis[1] * raw_axis[1] + raw_axis[2] * raw_axis[2]).sqrt();
        if len < 1e-12 {
            return Err(format!(
                "{}: the piezo mechanical axis must not be zero",
                project.comp(cid).map(|c| c.name.as_str()).unwrap_or("")
            ));
        }
        let axis = raw_axis.map(|v| v / len);
        let mut resolve_end = |iface: &str| -> Result<(PiezoMechEnd, f64), String> {
            if let Some(nodes) = cx.fe_face_interfaces.get(&(cid, iface.to_string()))
                && !nodes.is_empty()
            {
                let states = cx.sim.nodes_state(nodes);
                let inv = 1.0 / states.len().max(1) as f64;
                let x_mean: f64 =
                    states.iter().map(|st| st[0] * axis[0] + st[1] * axis[1] + st[2] * axis[2]).sum::<f64>() * inv;
                return Ok((PiezoMechEnd::FeNodes(nodes.clone()), x_mean));
            }
            let body = cx.housing_body(cid, iface);
            let sid = cx
                .reaction_shaft_translation(cid, iface, axis)
                .map_err(|e| format!("{}: {e}", project.comp(cid).map(|c| c.name.as_str()).unwrap_or("")))?;
            let x_init = if let Some(bid) = body {
                let b = cx.sim.body_get(bid);
                let aw = crate::assemble::qrot([b[3], b[4], b[5], b[6]], axis);
                b[0] * aw[0] + b[1] * aw[1] + b[2] * aw[2]
            } else {
                cx.sim.shaft_get(sid)[0]
            };
            Ok((PiezoMechEnd::Shaft { sid, body }, x_init))
        };
        let (end_a, xa0) = resolve_end("mech_a")?;
        let (end_b, xb0) = resolve_end("mech_b")?;
        let x0 = xb0 - xa0;
        let (item, item_a, item_b) = match (&end_a, &end_b) {
            (PiezoMechEnd::Shaft { sid: sa, .. }, PiezoMechEnd::Shaft { sid: sb, .. }) => {
                // Implicit stack spring k and damping c between translational shafts sb and sa.
                let shaft_x0 = cx.sim.shaft_get(*sb)[0] - cx.sim.shaft_get(*sa)[0];
                cx.sim.shaft_couple_add(0, *sb, *sa, -1, &[par.k, par.c, shaft_x0], -1, -1)?;
                // Electromechanical + hysteresis force actuator F_em = n·V_avg − k·h pushing sb along +axis, sa along −axis.
                let it = cx.sim.shaft_couple_add(12, *sb, *sa, -1, &[], -1, -1)?;
                (Some(it), None, None)
            }
            _ => {
                let ia = match &end_a {
                    PiezoMechEnd::Shaft { sid: sa, .. } if *sa != gs => {
                        Some(cx.sim.shaft_couple_add(12, *sa, gs, -1, &[], -1, -1)?)
                    }
                    _ => None,
                };
                let ib = match &end_b {
                    PiezoMechEnd::Shaft { sid: sb, .. } if *sb != gs => {
                        Some(cx.sim.shaft_couple_add(12, *sb, gs, -1, &[], -1, -1)?)
                    }
                    _ => None,
                };
                (None, ia, ib)
            }
        };
        piezo_mech.push(PiezoMechLink {
            elem: ei,
            axis,
            end_a,
            end_b,
            x0,
            x_sent: 0.0,
            item,
            item_a,
            item_b,
        });
    }

    // electrostatics parts wired to the circuit: their electrodes form a multi-port seen from the circuit. Between
    // electrodes k and j a capacitor −C_kj and a resistor 1/(−G_kj), from electrode k to ground Σ_j C_kj and Σ_j G_kj
    // (Maxwell matrices of the part: the branch currents sum to I = C dV/dt + G V). Electrodes that are not wired
    // keep their imposed potential through a voltage source on a node of their own; time-varying space charge draws
    // the induced current Q_ρ·dg/dt from the electrode node.
    let mut el_links: Vec<(i32, usize)> = vec![];
    // parts with a port and the circuit node of each of their electrodes, to start them at the circuit's state of t = 0
    let mut el_starts: Vec<(std::sync::Arc<crate::fe::electro::Post>, Vec<usize>)> = vec![];
    let mut electro_ports: Vec<ElectroCircuitPort> = vec![];
    // nodes of the ports and the largest shunt conductance each port tolerates (the circuit's GMIN is lowered there)
    let mut port_gmin: Vec<(usize, f64)> = vec![];
    for post in &cx.electro_posts {
        let Some(port) = post.port() else { continue };
        let first_extra = nets.n_nodes + extra_nodes;
        let mut node = Vec::with_capacity(port.electrodes.len());
        let mut r_branches: Vec<(usize, usize, usize)> = vec![];
        for e in &port.electrodes {
            if e.wired {
                node.push(nets.n(e.comp, "pin"));
            } else {
                let k = nets.n_nodes + extra_nodes;
                extra_nodes += 1;
                let wave = Waveform::Func(e.v.clone());
                let src =
                    Src { p: k, n: 0, last: wave.eval(0.0), wave, ac_mag: 0.0, ac_phase: 0.0, e_del: 0.0, p_prev: 0.0 };
                elems.push(Elem { emit: false, ..Elem::new(&post.name, &e.name, Kind::V(src)) });
                node.push(k);
            }
        }
        let n = node.len();
        let cmax = port.c.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        let gmax = port.g.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        // negative branches (a discrete Maxwell matrix need not be an M-matrix: obtuse tetrahedra, electrodes that
        // screen each other) cannot be stamped: the circuit engine takes capacitors and resistors as positive. They
        // are left out and reported with their size relative to the matrix / local terminal scale.
        let (mut neg_c, mut neg_g, mut neg_g_rel) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..n {
            for j in k..n {
                let (a, b, c, g) = if j == k {
                    (node[k], 0, port.c[k].iter().sum::<f64>(), port.g[k].iter().sum::<f64>())
                } else {
                    (node[k], node[j], -port.c[k][j], -port.g[k][j])
                };
                if a == b {
                    continue;
                }
                if c < -1e-12 * cmax {
                    neg_c = neg_c.max(-c);
                }
                // Compare dropped conductance against local terminal diagonal scale so weakly coupled
                // electrodes still surface warnings even when another electrode dominates global gmax.
                let g_scale = port.g[k][k].abs().min(port.g[j][j].abs());
                let g_ref = if g_scale > 0.0 { g_scale } else { gmax };
                if g < -1e-12 * g_ref {
                    neg_g = neg_g.max(-g);
                    if g_ref > 0.0 {
                        neg_g_rel = neg_g_rel.max(-g / g_ref);
                    }
                }
                if c > 1e-12 * cmax {
                    elems.push(Elem {
                        emit: false,
                        ..Elem::new(&post.name, "", Kind::C { a, b, c, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None })
                    });
                }
                if g > 1e-12 * gmax && g > 0.0 {
                    let r = 1.0 / g;
                    let elem_idx = elems.len();
                    elems.push(Elem {
                        emit: false,
                        ..Elem::new(&post.name, "", Kind::R { a, b, r, r0: r, heat: None })
                    });
                    r_branches.push((elem_idx, k, j));
                }
            }
        }
        // relaxation modes of a conductive part (Maxwell–Wagner): admittance (f fᵀ/λ) s/(s + λ) each, a series R-C
        // of C = |f|²/λ², R C = 1/λ driven by the weighted electrode voltage fᵀu/|f| and feeding back the currents
        // f_k i/|f|. Two electrodes (f = (c, −c)): the branch lies between them. More: ideal transformers of ratio
        // f_k/|f| from each electrode (referred to the last one) in series sum the weighted voltage. Modes faster
        // than a tenth of the time step are stamped as the capacitance alone.
        for m in &port.modes {
            let fs = m.f.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !(fs > 0.0) || !(m.lambda > 0.0) {
                continue;
            }
            let last = n - 1;
            let (top, bottom, scale) = if n == 2 {
                if node[0] == node[1] {
                    continue;
                }
                let c = 0.5 * (m.f[0] - m.f[1]);
                (node[0], node[1], c * c)
            } else {
                let mut x_prev = node[last];
                for (k, fk) in m.f.iter().enumerate().take(last) {
                    if fk.abs() <= 1e-12 * fs || node[k] == node[last] {
                        continue;
                    }
                    let x = nets.n_nodes + extra_nodes;
                    extra_nodes += 1;
                    elems.push(Elem {
                        emit: false,
                        ..Elem::new(
                            &post.name,
                            "",
                            Kind::Xfmr { p1: x, n1: x_prev, p2: node[k], n2: node[last], ratio: fk / fs },
                        )
                    });
                    x_prev = x;
                }
                if x_prev == node[last] {
                    continue;
                }
                (x_prev, node[last], fs * fs)
            };
            let c = scale / (m.lambda * m.lambda);
            if m.lumped {
                elems.push(Elem {
                    emit: false,
                    ..Elem::new(
                        &post.name,
                        "",
                        Kind::C { a: top, b: bottom, c, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None },
                    )
                });
            } else {
                let y = nets.n_nodes + extra_nodes;
                extra_nodes += 1;
                let r = m.lambda / scale;
                elems.push(Elem {
                    emit: false,
                    ..Elem::new(&post.name, "", Kind::R { a: top, b: y, r, r0: r, heat: None })
                });
                elems.push(Elem {
                    emit: false,
                    ..Elem::new(
                        &post.name,
                        "",
                        Kind::C { a: y, b: bottom, c, esr: 0.0, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0, heat: None },
                    )
                });
            }
        }
        for (k, f) in port.induced.iter().enumerate() {
            if let Some(f) = f
                && node[k] != 0
            {
                let wave = Waveform::Func(f.clone());
                let src = Src {
                    p: 0,
                    n: node[k],
                    last: wave.eval(0.0),
                    wave,
                    ac_mag: 0.0,
                    ac_phase: 0.0,
                    e_del: 0.0,
                    p_prev: 0.0,
                };
                elems.push(Elem { emit: false, ..Elem::new(&post.name, "", Kind::I(src)) });
            }
        }
        if neg_c > 0.0 || neg_g > 0.0 {
            cx.log.push(format!(
                "{}: circuit port: negative branches left out (largest capacitance {:.3e} F = {:.2e} of the largest matrix entry, conductance {:.3e} S = {:.2e} of the local terminal diagonal); refine the mesh between the electrodes if this is not small",
                post.name,
                neg_c,
                if cmax > 0.0 { neg_c / cmax } else { 0.0 },
                neg_g,
                neg_g_rel
            ));
        }
        for e in &port.electrodes {
            if e.wired {
                el_links.push((e.fid, nets.n(e.comp, "pin")));
            }
        }
        if port.gmin > 0.0 {
            for k in node.iter().copied().chain(first_extra..nets.n_nodes + extra_nodes) {
                port_gmin.push((k, port.gmin));
            }
        }
        el_starts.push((post.clone(), node.clone()));
        electro_ports.push(ElectroCircuitPort { post: post.clone(), nodes: node, r_branches });
        if !port.exact {
            cx.log.push(format!("{}: the elements have several relaxation times ε/σ; the circuit sees the part as C ∥ G without its relaxation modes", post.name));
        }
    }
    // Magnetic circuit ports (`mag_mmf` / `mag_winding` wired to `Domain::Electric`)
    let mut mag_ports: Vec<crate::mag::link::MagCircuitPort> = vec![];
    for c in project.components.iter().filter(|c| matches!(c.kind.as_str(), "mag_mmf" | "mag_winding")) {
        let has_elec = project.connections.iter().any(|x| {
            (x.a.comp == c.id && matches!(x.a.interface.as_str(), "p" | "n"))
                || (x.b.comp == c.id && matches!(x.b.interface.as_str(), "p" | "n"))
        });
        if !has_elec {
            continue;
        }
        let p_node = nets.n(c.id, "p");
        let n_node = nets.n(c.id, "n");
        let mid = nets.n_nodes + extra_nodes;
        extra_nodes += 1;
        let pc = P { comp: c, project, case };
        let r_init = if c.kind == "mag_mmf" {
            pc.num("r").unwrap_or(1.0).max(1e-6)
        } else {
            (pc.num("r_dc").unwrap_or(0.5) + pc.num("r_end").unwrap_or(0.0)).max(1e-6)
        };
        let r_elem = elems.len();
        elems.push(Elem {
            emit: false,
            ..Elem::new(&c.name, "R", Kind::R { a: p_node, b: mid, r: r_init, r0: r_init, heat: None })
        });
        let v_elem = elems.len();
        elems.push(Elem {
            emit: false,
            ..Elem::new(
                &c.name,
                "V",
                Kind::V(Src {
                    p: mid,
                    n: n_node,
                    last: 0.0,
                    wave: Waveform::Dc(0.0),
                    ac_mag: 0.0,
                    ac_phase: 0.0,
                    e_del: 0.0,
                    p_prev: 0.0,
                }),
            )
        });
        mag_ports.push(crate::mag::link::MagCircuitPort {
            comp_id: c.id,
            comp_name: c.name.clone(),
            r_elem,
            v_elem,
            p: p_node,
            n: n_node,
        });
    }
    let mut circuit = Circuit::new(nets.n_nodes + extra_nodes, elems, legs, ctrls, opts)?;
    let record_nets = cs.record_net_voltages
        || comps
            .iter()
            .any(|c| c.kind == "el_ground" && matches!(c.params.get("record_net_voltages"), Some(Value::Bool(true))));
    if record_nets && nets.n_nodes > 1 {
        let names = nets.node_names(project);
        let net_list: Vec<(usize, String)> =
            (1..nets.n_nodes).map(|nd| (nd, names[nd].clone())).collect();
        circuit.set_recorded_nets(net_list);
    }
    for (k, g) in port_gmin {
        if k > 0 && k < circuit.gmin.len() {
            circuit.gmin[k] = circuit.gmin[k].min(g);
        }
    }
    if project.study.dt > 0.0 {
        circuit.set_step(project.study.dt);
    }
    circuit.init()?;
    // wired electrodes start at the node voltages of the circuit's initial state (the DC operating point, or the
    // state of the initial conditions with the sources at t = 0), and their parts' initial fields follow
    for (post, node) in &el_starts {
        let v: Vec<f64> = node.iter().map(|n| if *n == 0 { 0.0 } else { circuit.x[*n - 1] }).collect();
        post.start_wired(&mut cx.sim, &v)?;
    }
    let nl = circuit.labels.len();
    for i in 0..nl {
        let (c, n, u) = circuit.labels[i].clone();
        cx.ch(&c, &n, &u, Probe::Circuit(i));
    }
    let conv_legs: HashMap<String, Vec<usize>> = conv
        .iter()
        .filter(|(_, ci)| !ci.taken)
        .filter_map(|(cid, ci)| project.comp(*cid).map(|c| (c.name.clone(), ci.legs.clone())))
        .collect();
    let n_links = links.len();
    cx.log.push(format!(
        "circuit: {} nodes, {} elements, {} output channels, {} motor(s) coupled to Chrono shafts",
        circuit.n_nodes,
        circuit.elems.len(),
        nl,
        n_links
    ));
    Ok(Some(Runtime {
        circuit,
        links,
        piezo_mech,
        zprobes,
        pure,
        electrodes: el_links,
        electro_ports,
        conv_legs,
        mag_ports,
        piezo: piezo_hyst,
        saved_waves: HashMap::new(),
        saved_ctrl: HashMap::new(),
        saved_legs: HashMap::new(),
        saved_loads: HashMap::new(),
        live_locked: HashSet::new(),
        motor_omega_hist: vec![InterfaceHistory::new(1e-3); n_links],
        last_thermostat_ops: 0,
        prev_thermostat_margin: None,
        last_thermostat_margin: None,
        last_thermostat_dt: 0.0,
        echem_thermal: Vec::new(),
    }))
}

/// Electromagnetic damping c = −dT/dω [N·m·s] of a voltage-fed machine on a shaft, from the back-EMF at constant
/// terminal voltage: k²/R_a of a DC motor, (Bl)²/R_e of a voice coil (the largest Bl of a table), 1.5·p²·ψ²/R_r of
/// an induction machine on a V/Hz drive or on sine sources (stator flux ψ from the supply).
///
/// Stability of the exchange (implicit-Euler Chrono, speed extrapolated with the last acceleration, damper c_e,
/// true damping c, J the inertia, a = c_e·Δt/J, b = (c − c_e)·Δt/J): (1 + a)·z² − (1 − 1.5·b)·z − 0.5·b = 0. By the
/// Jury criterion the roots are inside the unit circle when c·Δt/J > 0 and 2 + (3·c_e − 2·c)·Δt/J > 0: for c_e ≥ 2c/3
/// at any step, below that for c·Δt/J < 2/(2 − 3·c_e/c) (c_e = 0: Δt < J/c). An estimate above the true damping is
/// stable but adds a spurious inertia of about ½·(c_e − c)·Δt (the correction c_e·(ω̄ − ω) is a lagged acceleration
/// term), so the estimate is 0 where the machine does not damp:
/// * drive-controlled machines (the current loop removes the back-EMF damping; excluded by the caller), PMSMs;
/// * a machine with a current source, voltage-controlled current source or current-controlled current source on one of
///   its terminals (current-fed armature: the torque does not depend on the speed).
/// Not detected: an impedance in series with the supply (source resistance, a series inductor), which lowers the true
/// damping below the estimate; the spurious inertia is then bounded by ½·c_est·Δt.
fn em_damping(
    project: &Project,
    comps: &[&crate::model::Component],
    nets: &Nets,
    case: usize,
    c: &crate::model::Component,
    kind: &Kind,
) -> f64 {
    // current-fed terminals: a current source on one of the machine's (non-ground) nodes
    let terminals: Vec<usize> = match kind {
        Kind::Dcm(_) => vec![nets.n(c.id, "p"), nets.n(c.id, "n")],
        _ => vec![nets.n(c.id, "a"), nets.n(c.id, "b"), nets.n(c.id, "c")],
    };
    let current_fed = comps.iter().any(|x| {
        matches!(x.kind.as_str(), "el_isource" | "el_vccs" | "el_cccs")
            && [nets.n(x.id, "p"), nets.n(x.id, "n")].iter().any(|nd| *nd != 0 && terminals.contains(nd))
    });
    if current_fed {
        return 0.0;
    }
    match kind {
        Kind::Dcm(m) => {
            let k = match (&m.bl_fn, m.linear) {
                (Some(f), true) => table_points(f).iter().fold(m.k.abs(), |a, p| a.max(p[1].abs())),
                _ => m.k.abs(),
            };
            k * k / m.ra.max(1e-6)
        }
        Kind::Im(m) => {
            let tau = std::f64::consts::TAU;
            let psi = comps
                .iter()
                .find(|x| x.kind == "el_vhz")
                .and_then(|x| {
                    let q = P { comp: x, project, case };
                    Some(q.num("v_rated").ok()? * (2.0f64 / 3.0).sqrt() / (tau * q.num("f_rated").ok()?.max(1e-9)))
                })
                .or_else(|| {
                    let na = nets.n(c.id, "a");
                    comps
                        .iter()
                        .filter(|x| x.kind == "el_vsource" && (nets.n(x.id, "p") == na || nets.n(x.id, "n") == na))
                        .find_map(|x| {
                            let q = P { comp: x, project, case };
                            (q.choice("wave") == "Sine")
                                .then(|| Some(q.num("amp").ok()?.abs() / (tau * q.num("freq").ok()?.max(1e-9))))
                                .flatten()
                        })
                });
            match psi {
                Some(psi) if m.rr > 0.0 => 1.5 * m.pp * m.pp * psi * psi / m.rr,
                _ => 0.0,
            }
        }
        _ => 0.0,
    }
}

// ----------------------------------------------------------------------------------- AC sweep

/// AC small-signal sweep of the Steady State study around the DC operating point: spectra of
/// amplitude, phase and dB of the circuit channels (and of the impedance probes). Returns true for a
/// model without Chrono components (nothing else to analyse).
pub fn run_ac(
    b: &mut Built,
    st: &Study,
    res: &mut crate::run::CaseResult,
    say: &mut dyn FnMut(String),
) -> Result<bool, String> {
    let Some(rt) = b.circuit_mut() else { return Ok(false) };
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    rt.circuit.dc_op()?;
    say(format!(
        "AC analysis: {} frequencies {}–{} Hz around the DC operating point",
        freqs.len(),
        crate::model::fmt_num(freqs[0]),
        crate::model::fmt_num(*freqs.last().unwrap())
    ));
    let mut keys: Vec<(String, String, String)> = vec![];
    let mut series: Vec<Vec<Complex64>> = vec![];
    let mut zs: Vec<Vec<Complex64>> = vec![vec![]; rt.zprobes.len()];
    for (fi, f) in freqs.iter().enumerate() {
        let x = rt.circuit.ac_solve(*f, None)?;
        let mut k = 0;
        for e in &rt.circuit.elems {
            if !e.emit {
                continue;
            }
            rt.circuit.ac_emit(e, &x, *f, |l, u, v| {
                if fi == 0 {
                    keys.push((
                        e.comp.clone(),
                        if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) },
                        u.to_string(),
                    ));
                    series.push(vec![]);
                }
                series[k].push(v);
                k += 1;
            });
        }
        for (zi, (_, p, n)) in rt.zprobes.iter().enumerate() {
            let xz = rt.circuit.ac_solve(*f, Some((*p, *n)))?;
            let v = |nd: usize| if nd == 0 { Complex64::new(0.0, 0.0) } else { xz[nd - 1] };
            zs[zi].push(v(*p) - v(*n));
        }
    }
    let unwrap = |ph: Vec<f64>| -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(ph.len());
        let mut off = 0.0;
        for (i, p) in ph.iter().enumerate() {
            if i > 0 {
                let d = p + off - out[i - 1];
                if d > 180.0 {
                    off -= 360.0 * ((d + 180.0) / 360.0).floor();
                } else if d < -180.0 {
                    off += 360.0 * ((-d + 180.0) / 360.0).floor();
                }
            }
            out.push(p + off);
        }
        out
    };
    let mut n_spec = 0;
    let mut push = |res: &mut crate::run::CaseResult, comp: &str, name: String, unit: &str, data: Vec<f64>| {
        res.spectra.push(crate::wbm_link::Spectrum {
            comp: comp.into(),
            name,
            unit: unit.into(),
            freq: freqs.clone(),
            data,
        });
        n_spec += 1;
    };
    for ((comp, label, unit), s) in keys.iter().zip(&series) {
        let amp: Vec<f64> = s.iter().map(|v| v.norm()).collect();
        if amp.iter().all(|a| *a < 1e-30) {
            continue;
        }
        let phase = unwrap(s.iter().map(|v| v.arg().to_degrees()).collect());
        push(res, comp, format!("{label} amplitude"), unit, amp.clone());
        push(res, comp, format!("{label} phase"), "deg", phase);
        if unit == "V" || unit == "A" {
            push(
                res,
                comp,
                format!("{label} magnitude"),
                "dB",
                amp.iter().map(|a| 20.0 * a.max(1e-30).log10()).collect(),
            );
        }
    }
    for ((name, _, _), z) in rt.zprobes.iter().zip(&zs) {
        push(res, name, "|Z|".into(), "Ω", z.iter().map(|v| v.norm()).collect());
        push(res, name, "Z phase".into(), "deg", unwrap(z.iter().map(|v| v.arg().to_degrees()).collect()));
        push(res, name, "|Z| (dBΩ)".into(), "dB", z.iter().map(|v| 20.0 * v.norm().max(1e-30).log10()).collect());
    }
    if n_spec == 0 {
        return Err(
            "the AC analysis has no excitation: set the AC magnitude of a source or add an Impedance Probe".into()
        );
    }
    say(format!("AC analysis: {n_spec} spectra"));
    Ok(rt.pure)
}

// ----------------------------------------------------------------------------------- model checks

/// Rules of the circuit components: ground, floating pins, source loops, controller wiring.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p
        .components
        .iter()
        .filter(|c| super::is_circuit(&c.kind) || crate::electrochem::comps::is_live_circuit_echem(p, c))
        .collect();
    if comps.is_empty() {
        return;
    }
    let err =
        |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: true, comp: c, conn: None, msg: m });
    let warn =
        |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    let nets = Nets::new(p);
    let grounds = comps.iter().filter(|c| c.kind == "el_ground").count();
    if grounds == 0 {
        err(out, None, "the circuit has no Electrical Ground (the reference node)".into());
    }
    {
        let cs = &p.study.circuit;
        if !(cs.step == 0.0 || (cs.step.is_finite() && cs.step >= crate::model::MIN_CIRCUIT_STEP)) {
            err(
                out,
                None,
                format!(
                    "Run Setup: the circuit time step must be 0 (automatic) or at least {} s",
                    crate::model::fmt_sci(crate::model::MIN_CIRCUIT_STEP)
                ),
            );
        }
        if !(cs.sw_points.is_finite() && cs.sw_points >= 1.0) {
            err(out, None, "Run Setup: steps per switching period must be at least 1".into());
        }
        if !(cs.reltol > 0.0 && cs.abstol > 0.0) {
            err(out, None, "Run Setup: the circuit tolerances must be positive".into());
        }
    }
    let pure = is_pure(p);
    use crate::model::StudyKind;
    if pure && p.study.kind == StudyKind::Modal {
        err(out, None, "a modal analysis does not apply to a pure circuit: use Transient (time domain), Static (DC operating point) or Steady State (AC sweep)".into());
    }
    if !pure && matches!(p.study.kind, StudyKind::Modal | StudyKind::Frequency) {
        warn(out, None, "circuit components take no part in modal and frequency-domain analyses of the mechanical model (motor torques and electrical damping are left out; a Steady State study runs the circuit's own AC sweep separately)".into());
    }
    if !pure
        && p.study.kind == StudyKind::Static
        && comps.iter().any(|c| matches!(c.kind.as_str(), "el_pmsm" | "el_induction"))
    {
        warn(out, None, "Static study: the circuit gives its DC operating point; three-phase machines carry no current there and apply no torque to their shafts (only DC motors do)".into());
    }
    if p.study.kind == StudyKind::Transient {
        let cs = &p.study.circuit;
        let choice_of = |c: &crate::model::Component, key: &str| -> String {
            match c.params.get(key) {
                Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
                _ => library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.display()).unwrap_or_default(),
            }
        };
        let num_of = |c: &crate::model::Component, key: &str| -> Option<f64> {
            match c
                .params
                .get(key)
                .cloned()
                .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()))?
            {
                Value::Num(v) => Some(v),
                Value::Int(i) => Some(i as f64),
                _ => None,
            }
        };
        let has_switching = comps.iter().any(|c| {
            matches!(
                c.kind.as_str(),
                "el_mosfet"
                    | "el_igbt"
                    | "el_diode"
                    | "el_switch"
                    | "el_pwm"
                    | "el_comparator"
                    | "el_schmitt"
                    | "el_thermostat"
            ) || (matches!(c.kind.as_str(), "el_half_bridge" | "el_hbridge" | "el_inverter3")
                && choice_of(c, "model").starts_with("Switching"))
        });
        let has_inductive = comps.iter().any(|c| {
            matches!(
                c.kind.as_str(),
                "el_inductor"
                    | "el_coupled_inductors"
                    | "el_transformer"
                    | "el_saturable_inductor"
                    | "el_solenoid"
                    | "el_pmsm"
                    | "el_induction"
                    | "el_dc_motor"
                    | "el_voice_coil"
            )
        });
        let has_cap = comps.iter().any(|c| c.kind == "el_capacitor");
        let has_reactive = has_inductive || has_cap;
        let has_lc_or_ac_machine =
            (has_inductive && has_cap) || comps.iter().any(|c| matches!(c.kind.as_str(), "el_pmsm" | "el_induction"));

        if cs.method == crate::model::CircuitMethod::Trapezoidal && has_switching && has_reactive {
            warn(
                out,
                None,
                "Run Setup → Electrical circuits: Trapezoidal integration is A-stable but not L-stable: stiff fast modes after switching events can ring with alternating-sign sawtooth oscillations. Choose 'TR-BDF2' (default, second-order L-stable) or 'BDF2 (Gear-2)' for switching circuits".into(),
            );
        }
        if !cs.locate_events && has_switching {
            warn(
                out,
                None,
                "Run Setup → Electrical circuits: 'Locate switching events' is off: switching edges are quantized to the discrete step grid, causing artificial duty-ratio bias, sub-harmonic jitter and switching-loss error. Enable 'Locate switching events'".into(),
            );
        }
        if cs.method == crate::model::CircuitMethod::BackwardEuler && has_lc_or_ac_machine {
            warn(
                out,
                None,
                "Run Setup → Electrical circuits: Backward Euler is first-order and introduces strong artificial numerical damping that attenuates LC resonances and AC waveforms. Choose 'TR-BDF2' (default, second-order L-stable) or 'Trapezoidal' (smooth linear circuits)".into(),
            );
        }
        if !cs.adaptive && cs.step > 0.0 {
            for c in &comps {
                if (matches!(c.kind.as_str(), "el_half_bridge" | "el_hbridge" | "el_inverter3")
                    && choice_of(c, "model").starts_with("Switching"))
                    || c.kind == "el_pwm"
                {
                    if let Some(fsw) = num_of(c, "fsw").filter(|f| *f > 0.0) {
                        let spp = 1.0 / (fsw * cs.step);
                        if spp < 10.0 {
                            let alias_note = if spp < 2.0 {
                                " (below Nyquist — severe aliasing)"
                            } else {
                                ", risking aliasing, duty-cycle distortion and ripple error"
                            };
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "fixed circuit step {} s resolves only {:.1} steps per {} Hz switching period{alias_note}; set circuit step to 0 (automatic), ≤ {} s, or enable adaptive stepping",
                                    crate::model::fmt_sci(cs.step),
                                    spp,
                                    crate::model::fmt_num(fsw),
                                    crate::model::fmt_sci(1.0 / (20.0 * fsw))
                                ),
                            );
                        }
                    }
                } else if matches!(c.kind.as_str(), "el_vsource" | "el_isource") && choice_of(c, "wave") == "Sine" {
                    if let Some(freq) = num_of(c, "freq").filter(|f| *f > 0.0) {
                        let spp = 1.0 / (freq * cs.step);
                        if spp < 10.0 {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "fixed circuit step {} s resolves only {:.1} steps per {} Hz sine cycle, causing amplitude attenuation and phase lag; set circuit step to 0 (automatic), ≤ {} s, or enable adaptive stepping",
                                    crate::model::fmt_sci(cs.step),
                                    spp,
                                    crate::model::fmt_num(freq),
                                    crate::model::fmt_sci(1.0 / (20.0 * freq))
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
    machine_checks(p, &comps, &nets, out);
    source_loop_checks(p, &comps, &nets, out);
    param_checks(p, &comps, out);
    thermal_checks(p, &comps, out);
    cutset_checks(p, &comps, &nets, out);
    if p.study.kind == StudyKind::Frequency && pure {
        let ac = comps.iter().any(|c| match c.kind.as_str() {
            "el_vsource" | "el_isource" | "el_pwm" => {
                matches!(c.params.get("ac_mag"), Some(Value::Num(v)) if *v != 0.0)
                    || (!c.params.contains_key("ac_mag") && c.kind != "el_pwm")
            }
            "el_zprobe" => true,
            _ => false,
        });
        if !ac {
            warn(
                out,
                None,
                "AC sweep without excitation: set the AC magnitude of a source or add an Impedance Probe".into(),
            );
        }
    }
    let connected = |c: u32, interface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == c && x.a.interface == interface) || (x.b.comp == c && x.b.interface == interface))
    };
    for c in &comps {
        let id = Some(c.id);
        let def = match library::def(&c.kind) {
            Some(d) => d,
            None => continue,
        };
        for pt in def.interfaces.iter().filter(|x| x.domain == Domain::Electric) {
            if !connected(c.id, &pt.name) {
                let must = matches!(
                    (c.kind.as_str(), pt.name.as_str()),
                    ("el_ground", _)
                        | ("el_mosfet" | "el_igbt" | "el_switch", "g")
                        | ("el_half_bridge" | "el_hbridge" | "el_inverter3", "dcp" | "dcn")
                );
                if must {
                    let hint = match c.kind.as_str() {
                        "el_ground" => "wire it to the reference node (0 V) of the circuit",
                        "el_mosfet" | "el_igbt" | "el_switch" => "wire it to its gate driver or voltage source",
                        _ => "wire it to the DC link",
                    };
                    err(out, id, format!("pin '{}' is not connected: {hint}", pt.name));
                } else if !is_optional_pin(c, &pt.name) {
                    warn(
                        out,
                        id,
                        format!(
                            "pin '{}' is not connected (open): wire it to another pin, or to an Electrical Ground if it should be at 0 V",
                            pt.name
                        ),
                    );
                }
            }
        }
        // controller sampling time: 0 (automatic) or within [MIN_CIRCUIT_STEP, ∞)
        let step_ok = |c: &crate::model::Component| match c.params.get("ts") {
            Some(Value::Num(v)) => *v == 0.0 || (v.is_finite() && *v >= crate::model::MIN_CIRCUIT_STEP),
            _ => true,
        };
        let pos = |k: &str| {
            p.comp(c.id).map(|cc| matches!(cc.params.get(k), Some(Value::Num(v)) if *v <= 0.0)).unwrap_or(false)
        };
        match c.kind.as_str() {
            "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" if !step_ok(c) => err(
                out,
                id,
                format!(
                    "the sampling time must be 0 (automatic) or at least {} s",
                    crate::model::fmt_sci(crate::model::MIN_CIRCUIT_STEP)
                ),
            ),
            "el_resistor" if pos("r") => {
                warn(out, id, "the resistance is zero or negative (a tiny minimum resistance is used)".into())
            }
            "el_capacitor" => {
                if pos("c") {
                    err(out, id, "the capacitance must be positive".into());
                }
                if let Some(Value::Num(esr)) = c.params.get("esr")
                    && *esr < 0.0
                {
                    err(out, id, "the ESR must not be negative".into());
                }
            }
            "el_inductor" if pos("l") => err(out, id, "the inductance must be positive".into()),
            "el_coupled_inductors" | "el_transformer" => {
                if let Some(Value::Num(k)) = c.params.get("k")
                    && (*k >= 1.0 || *k < 0.0)
                {
                    err(out, id, "the coupling factor must be in [0, 1)".into());
                }
                if let Some(Value::Num(rc)) = c.params.get("r_core")
                    && *rc < 0.0
                {
                    err(out, id, "the core loss resistance must not be negative".into());
                }
            }
            "el_solenoid" if matches!(c.params.get("mag_mode"), Some(Value::Choice(m)) if m == "2D LUT") => {
                // beyond the stroke range of the flux table the flux linkage is held at its edge value (no force)
                if let Some(Value::Text(raw)) = c.params.get("psi_lut")
                    && let Ok(lut) = lut2d_from_json(raw, true)
                {
                    let (lo, hi) = lut.x_range();
                    let outside = ["x_min", "x_max", "x0"]
                        .iter()
                        .filter_map(|k| attr_num(c, k))
                        .any(|x| x < lo - 1e-12 || x > hi + 1e-12);
                    if outside {
                        warn(
                            out,
                            id,
                            format!(
                                "the stops or the initial stroke lie outside the stroke range [{}, {}] m of the 2D flux table: beyond the table the flux linkage is continued linearly with its edge slope and the electromagnetic force is held at its edge value; extend the table or keep x_min, x_max and the initial stroke inside it",
                                crate::model::fmt_sci(lo),
                                crate::model::fmt_sci(hi)
                            ),
                        );
                    }
                }
            }
            "el_foc" | "el_vhz" | "el_dc_ctrl" => {
                let want_conv = if c.kind == "el_dc_ctrl" { "el_hbridge" } else { "el_inverter3" };
                let want_motor = match c.kind.as_str() {
                    "el_foc" => "el_pmsm",
                    "el_dc_ctrl" => "el_dc_motor",
                    _ => "el_induction",
                };
                let cmd: Vec<_> = nets
                    .partners(c.id, "cmd")
                    .into_iter()
                    .filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false))
                    .collect();
                if cmd.is_empty() {
                    err(
                        out,
                        id,
                        format!(
                            "the cmd interface must be wired to the cmd interface of a {}",
                            if want_conv == "el_hbridge" { "H-Bridge" } else { "Three-Phase Inverter" }
                        ),
                    );
                } else if cmd.len() > 1 {
                    err(out, id, "the cmd interface is wired to several converters".into());
                }
                let meas: Vec<_> = nets.partners(c.id, "meas").into_iter().filter(|(_, pt)| pt == "sense").collect();
                let ok =
                    meas.iter().filter(|(id, _)| p.comp(*id).map(|x| x.kind == want_motor).unwrap_or(false)).count();
                if ok == 0 && c.kind != "el_vhz" {
                    err(
                        out,
                        id,
                        format!(
                            "the meas interface must be wired to the sense interface of a {}",
                            if want_motor == "el_pmsm" { "PMSM" } else { "DC Motor" }
                        ),
                    );
                } else if ok > 1 {
                    err(out, id, "the meas interface is wired to several machines".into());
                }
                if !meas.is_empty() && ok == 0 && c.kind == "el_vhz" {
                    warn(out, id, "the meas interface is only used with a machine (it has no effect here)".into());
                }
            }
            "el_afe_ctrl" | "el_dab_ctrl" => {
                let want_conv = if c.kind == "el_afe_ctrl" { "el_inverter3" } else { "el_hbridge" };
                let cmd: Vec<_> = nets
                    .partners(c.id, "cmd")
                    .into_iter()
                    .filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false))
                    .collect();
                if cmd.is_empty() {
                    err(
                        out,
                        id,
                        format!(
                            "the cmd interface must be wired to the cmd interface of a {}",
                            if want_conv == "el_hbridge" {
                                "H-Bridge (the secondary bridge)"
                            } else {
                                "Three-Phase Inverter"
                            }
                        ),
                    );
                } else if cmd.len() > 1 {
                    err(out, id, "the cmd interface is wired to several converters".into());
                }
                if c.kind == "el_dab_ctrl" {
                    let pri: Vec<_> = nets
                        .partners(c.id, "pri")
                        .into_iter()
                        .filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == "el_hbridge").unwrap_or(false))
                        .collect();
                    if pri.len() != 1 {
                        err(
                            out,
                            id,
                            "the pri interface must be wired to the cmd interface of the primary H-Bridge".into(),
                        );
                    }
                } else if !(connected(c.id, "a") && connected(c.id, "b") && connected(c.id, "c")) {
                    err(
                        out,
                        id,
                        "the grid voltage sense pins a, b, c must be connected (the phase voltages of the grid)".into(),
                    );
                }
            }
            "el_dac" => {
                let adcs = nets
                    .partners(c.id, "sig_in")
                    .iter()
                    .filter(|(pid, pt)| pt == "sig_out" && p.comp(*pid).is_some_and(|x| x.kind == "el_adc"))
                    .count();
                let ctls = p
                    .connections
                    .iter()
                    .filter_map(|cn| {
                        if cn.a.comp == c.id && cn.a.interface == "sig_in" {
                            Some(cn.b.comp)
                        } else if cn.b.comp == c.id && cn.b.interface == "sig_in" {
                            Some(cn.a.comp)
                        } else {
                            None
                        }
                    })
                    .filter(|oid| p.comp(*oid).is_some_and(|x| crate::control_blocks::is_block_kind(&x.kind)))
                    .count();
                if adcs + ctls > 1 {
                    err(out, id, "sig_in is wired to more than one signal driver (ADC or control block)".into());
                }
            }
            _ => {}
        }
    }
    // a converter with two controllers
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_inverter3" | "el_hbridge")) {
        let n = nets.partners(c.id, "cmd").iter().filter(|(id, pt)| pt != "cmd" || *id != c.id).count();
        let ctl = nets
            .partners(c.id, "cmd")
            .iter()
            .filter(|(id, _)| {
                p.comp(*id)
                    .map(|x| {
                        matches!(x.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl")
                    })
                    .unwrap_or(false)
            })
            .count();
        if ctl > 1 {
            err(out, Some(c.id), "more than one controller is wired to the cmd interface".into());
        }
        let _ = n;
    }
    // motors: sensing without a shaft is fine; a shaft connected to a node that is only ground gets the built-in mechanics
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor")) {
        if !connected(c.id, "shaft") {
            continue;
        }
        let sh = p
            .connections
            .iter()
            .filter(|x| {
                (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")
            })
            .count();
        if sh > 1 {
            warn(
                out,
                Some(c.id),
                "the shaft interface is wired more than once: the connected shafts are tied together".into(),
            );
        }
    }
    // isolated parts: groups of nodes without a path to ground through any component
    let mut cparent = Dsu::new(nets.n_nodes + 1);
    for c in &comps {
        for (a, b, _) in branches(c, &nets).unwrap_or_default() {
            cparent.union(a, b);
        }
    }
    let g = cparent.find(0);
    if grounds > 0 {
        let mut reported = std::collections::HashSet::new();
        for c in &comps {
            let Some(def) = library::def(&c.kind) else { continue };
            // meters, probes and controllers only sense: their (possibly open) pins are not circuit parts of their own
            if branches(c, &nets).is_none() {
                continue;
            }
            for pt in def.interfaces.iter().filter(|x| x.domain == Domain::Electric) {
                let n = nets.n(c.id, &pt.name);
                if is_optional_pin(c, &pt.name) && nets.pins.get(&n).copied().unwrap_or(0) <= 1 {
                    continue;
                }
                let r = cparent.find(n);
                if r != g && reported.insert(r) {
                    warn(out, Some(c.id), "part of the circuit has no connection to ground (its potential is arbitrary): wire one of its nodes to an Electrical Ground (an isolated transformer secondary needs its own ground too)".into());
                }
            }
        }
    }
}

/// How a branch between two pins ties the node voltages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tie {
    /// current-defined (current source, sense branch of a dependent source): joins the parts, fixes no voltage difference
    Current,
    /// conductive or voltage-defined only in the transient analysis (capacitor, machine windings)
    Tran,
    /// conductive or voltage-defined at DC too
    Dc,
}

/// Explicit port pairs of a component: the branches between its pins. The windings of a transformer, the gate of a
/// transistor and the control inputs of a dependent source are ports of their own and tie nothing to the main
/// branch. None: no electrical branch (ground, meters and probes, controllers: sense inputs only).
fn is_optional_pin(c: &crate::model::Component, pin: &str) -> bool {
    match c.kind.as_str() {
        "el_voltmeter" | "el_zprobe" => true,
        "el_afe_ctrl" if pin == "n" => true,
        "el_opamp" | "el_comparator" | "el_schmitt" => {
            matches!(pin, "vdd" | "vss") && !matches!(c.params.get("rail_powered"), Some(Value::Bool(true)))
        }
        "el_gate" => {
            if matches!(c.params.get("internal_rails"), Some(Value::Bool(true))) && matches!(pin, "vdd" | "vss") {
                return true;
            }
            let func = attr_choice(c, "func");
            if pin == "en" && func != "TRI" {
                return true;
            }
            let n_in = attr_num(c, "n_in").unwrap_or(2.0) as usize;
            matches!((pin, n_in), ("b", 0..=1) | ("c", 0..=2) | ("d", 0..=3))
                && !(func == "NOT" || func == "BUF" || func == "TRI")
                || (matches!(func.as_str(), "NOT" | "BUF" | "TRI") && matches!(pin, "b" | "c" | "d"))
                || (func == "MUX2" && pin == "d")
        }
        "el_dff" => {
            matches!(pin, "rst" | "set" | "qn")
                || (matches!(pin, "vdd" | "vss") && matches!(c.params.get("internal_rails"), Some(Value::Bool(true))))
        }
        "el_dlatch" => {
            matches!(pin, "rst" | "qn")
                || (matches!(pin, "vdd" | "vss") && matches!(c.params.get("internal_rails"), Some(Value::Bool(true))))
        }
        "el_pattern" => {
            let w = attr_num(c, "width").unwrap_or(4.0).clamp(1.0, 8.0) as usize;
            pin.strip_prefix('b').and_then(|s| s.parse::<usize>().ok()).is_some_and(|i| i >= w)
        }
        "el_adc" => {
            (pin == "clk" && attr_num(c, "ts").unwrap_or(0.0) > 0.0)
                || pin.strip_prefix('b').and_then(|s| s.parse::<usize>().ok()).is_some()
        }
        "el_dac" => pin.strip_prefix('b').and_then(|s| s.parse::<usize>().ok()).is_some(),
        _ => false,
    }
}

fn branches(c: &crate::model::Component, nets: &Nets) -> Option<Vec<(usize, usize, Tie)>> {
    let n = |pin: &str| nets.n(c.id, pin);
    Some(match c.kind.as_str() {
        "el_ground" | "el_voltmeter" | "el_zprobe" | "el_afe_ctrl" | "el_foc" | "el_vhz" | "el_dc_ctrl"
        | "el_dab_ctrl" => return None,
        "el_isource" | "el_vccs" => vec![(n("p"), n("n"), Tie::Current)],
        "el_cccs" => vec![(n("p"), n("n"), Tie::Current), (n("cp"), n("cn"), Tie::Dc)],
        "el_vcvs" => vec![(n("p"), n("n"), Tie::Dc)],
        "el_ccvs" => vec![(n("p"), n("n"), Tie::Dc), (n("cp"), n("cn"), Tie::Dc)],
        "el_capacitor" => vec![(n("p"), n("n"), Tie::Tran)],
        "el_piezo" => vec![(n("p"), n("n"), Tie::Tran)],
        "el_pmsm" | "el_induction" => vec![(n("a"), n("b"), Tie::Tran), (n("b"), n("c"), Tie::Tran)],
        "el_coupled_inductors" | "el_transformer" | "el_ideal_transformer" => {
            vec![(n("p1"), n("n1"), Tie::Dc), (n("p2"), n("n2"), Tie::Dc)]
        }
        "el_switch" | "el_mosfet" => vec![(n("d"), n("s"), Tie::Dc)],
        "el_igbt" => vec![(n("c"), n("e"), Tie::Dc)],
        "el_nmos" | "el_pmos" => vec![(n("d"), n("s"), Tie::Dc), (n("b"), n("s"), Tie::Dc)],
        "el_npn" | "el_pnp" => vec![(n("c"), n("e"), Tie::Dc), (n("b"), n("e"), Tie::Dc)],
        "el_opamp" | "el_comparator" => {
            vec![(n("inp"), n("inm"), Tie::Dc), (n("out"), n("vss"), Tie::Dc), (n("vdd"), n("vss"), Tie::Dc)]
        }
        "el_schmitt" => {
            vec![(n("in"), n("vss"), Tie::Dc), (n("out"), n("vss"), Tie::Dc), (n("vdd"), n("vss"), Tie::Dc)]
        }
        "el_gate" => {
            let vss = n("vss");
            let mut v = vec![(n("a"), vss, Tie::Dc), (n("out"), vss, Tie::Dc), (n("vdd"), vss, Tie::Dc)];
            for p in ["b", "c", "d", "en"] {
                let np = n(p);
                if np != 0 {
                    v.push((np, vss, Tie::Dc));
                }
            }
            v
        }
        "el_dff" => {
            let vss = n("vss");
            ["d", "clk", "rst", "set", "q", "qn", "vdd"]
                .into_iter()
                .filter_map(|p| {
                    let np = n(p);
                    if np != 0 || matches!(p, "d" | "clk" | "q") { Some((np, vss, Tie::Dc)) } else { None }
                })
                .collect()
        }
        "el_dlatch" => {
            let vss = n("vss");
            ["d", "en", "rst", "q", "qn", "vdd"]
                .into_iter()
                .filter_map(|p| {
                    let np = n(p);
                    if np != 0 || matches!(p, "d" | "en" | "q") { Some((np, vss, Tie::Dc)) } else { None }
                })
                .collect()
        }
        "el_clock" => vec![(n("out"), n("vss"), Tie::Dc)],
        "el_pattern" => {
            let vss = n("vss");
            let w = attr_num(c, "width").unwrap_or(4.0).clamp(1.0, 8.0) as usize;
            (0..w).map(|i| (n(&format!("b{i}")), vss, Tie::Dc)).collect()
        }
        "el_adc" => {
            let vr = n("vref_n");
            let mut v = vec![(n("in"), vr, Tie::Dc)];
            if n("clk") != 0 {
                v.push((n("clk"), vr, Tie::Dc));
            }
            for i in 0..8 {
                let nb = n(&format!("b{i}"));
                if nb != 0 {
                    v.push((nb, vr, Tie::Dc));
                }
            }
            v
        }
        "el_dac" => {
            let vr = n("vref_n");
            let mut v = vec![(n("out"), vr, Tie::Dc)];
            for i in 0..8 {
                let nb = n(&format!("b{i}"));
                if nb != 0 {
                    v.push((nb, vr, Tie::Dc));
                }
            }
            v
        }
        // converter legs: every output between the DC rails
        "el_half_bridge" => vec![(n("dcp"), n("out"), Tie::Dc), (n("out"), n("dcn"), Tie::Dc)],
        "el_hbridge" | "el_inverter3" => {
            let outs: &[&str] = if c.kind == "el_hbridge" { &["a", "b"] } else { &["a", "b", "c"] };
            outs.iter().flat_map(|o| [(n("dcp"), n(o), Tie::Dc), (n(o), n("dcn"), Tie::Dc)]).collect()
        }
        _ => {
            let has = |pin: &str| library::def(&c.kind).is_some_and(|d| d.interfaces.iter().any(|x| x.name == pin));
            if has("p") && has("n") { vec![(n("p"), n("n"), Tie::Dc)] } else { vec![] }
        }
    })
}

/// Voltage-defined elements: no short circuits and no loops (an over-determined set of voltage constraints makes the
/// circuit equations singular). Every voltage-defined branch is a linear constraint on the node voltages (ground
/// excluded): sources, ammeters and the sense branch of a current-controlled source v_p − v_n; a voltage-controlled
/// source v_p − v_n − μ·(v_cp − v_cn); an ideal transformer (v_p1 − v_n1) − n·(v_p2 − v_n2); an averaged converter leg
/// v_out − d·v_dcp − (1 − d)·v_dcn; a battery without any series resistance (R0 = 0 and no RC pair) an ideal source.
/// A constraint that is a linear combination of the earlier ones closes a loop (elimination of sparse rows).
fn source_loop_checks(_p: &Project, comps: &[&crate::model::Component], nets: &Nets, out: &mut Vec<Issue>) {
    use std::collections::BTreeMap;
    let mut basis: HashMap<usize, BTreeMap<usize, f64>> = HashMap::new();
    for c in comps {
        let n = |pin: &str| nets.n(c.id, pin);
        let num = |k: &str, d: f64| attr_num(c, k).unwrap_or(d);
        // (rows of the constraint matrix as (node, coefficient), whether the row is a plain branch p - n)
        let mut rows: Vec<(Vec<(usize, f64)>, bool)> = vec![];
        match c.kind.as_str() {
            "el_vsource" | "el_pwm" | "el_ammeter" => rows.push((vec![(n("p"), 1.0), (n("n"), -1.0)], true)),
            "el_vcvs" => {
                let mu = num("mu", 0.37);
                rows.push((vec![(n("p"), 1.0), (n("n"), -1.0), (n("cp"), -mu), (n("cn"), mu)], false));
            }
            "el_ccvs" => {
                rows.push((vec![(n("p"), 1.0), (n("n"), -1.0)], true));
                rows.push((vec![(n("cp"), 1.0), (n("cn"), -1.0)], true));
            }
            "el_cccs" => rows.push((vec![(n("cp"), 1.0), (n("cn"), -1.0)], true)),
            "el_ideal_transformer" => {
                let r = num("ratio", 1.7);
                rows.push((vec![(n("p1"), 1.0), (n("n1"), -1.0), (n("p2"), -r), (n("n2"), r)], false));
            }
            "el_battery" if attr_num(c, "r0") == Some(0.0) && attr_choice(c, "n_rc").starts_with('0') => {
                rows.push((vec![(n("p"), 1.0), (n("n"), -1.0)], true))
            }
            "el_half_bridge" | "el_hbridge" | "el_inverter3" if attr_choice(c, "model").starts_with("Averaged") => {
                let outs: &[&str] = match c.kind.as_str() {
                    "el_half_bridge" => &["out"],
                    "el_hbridge" => &["a", "b"],
                    _ => &["a", "b", "c"],
                };
                for o in outs {
                    rows.push((vec![(n(o), 1.0), (n("dcp"), -0.37), (n("dcn"), -0.63)], false));
                }
            }
            _ => continue,
        }
        for (terms, plain) in rows {
            let mut row: BTreeMap<usize, f64> = BTreeMap::new();
            for (node, coef) in terms {
                if node != 0 {
                    *row.entry(node).or_insert(0.0) += coef;
                }
            }
            row.retain(|_, v| v.abs() > 1e-12);
            let issue = |m: &str| Issue { error: true, comp: Some(c.id), conn: None, msg: m.into() };
            // reduce against the earlier constraints (pivot: the lowest node index of a row)
            let mut independent = false;
            while let Some((&k, &v)) = row.iter().next() {
                match basis.get(&k) {
                    Some(b) => {
                        let f = v / b[&k];
                        for (j, bv) in b {
                            *row.entry(*j).or_insert(0.0) -= f * bv;
                        }
                        row.remove(&k);
                        row.retain(|_, x| x.abs() > 1e-9);
                    }
                    None => {
                        basis.insert(k, row.clone());
                        independent = true;
                        break;
                    }
                }
            }
            if !independent {
                let ends_equal = plain && {
                    let nodes: Vec<usize> = match c.kind.as_str() {
                        "el_ccvs" | "el_cccs" => vec![n("cp"), n("cn"), n("p"), n("n")],
                        _ => vec![n("p"), n("n")],
                    };
                    nodes.chunks(2).any(|w| w[0] == w[1])
                };
                out.push(issue(if ends_equal { "both pins are on the same node: the source is short-circuited" } else { "closes a loop of voltage sources (or other voltage-defined elements: ammeters, ideal transformers, controlled voltage sources, ideal batteries, averaged legs): the circuit equations would be singular" }));
            }
        }
    }
}

/// Range checks of the attributes (the errors the circuit build would raise at the start of a run, found by the model check).
/// Attributes that are case parameters are skipped.
fn param_checks(p: &Project, comps: &[&crate::model::Component], out: &mut Vec<Issue>) {
    for c in comps {
        let num = |k: &str| attr_num(c, k);
        let mut msgs: Vec<String> = vec![];
        let nonpos = |k: &str| num(k).is_some_and(|v| !(v > 0.0));
        match c.kind.as_str() {
            "el_piezo" => {
                // case parameters (None) are checked when the circuit is built
                if let (Some(v), Some(x), Some(f), Some(cf), Some(m), Some(z), Some(kl)) =
                    (num("v_nom"), num("x_free"), num("f_block"), num("c"), num("m_eff"), num("zeta"), num("k_load"))
                    && let Err(e) = super::piezo::Params::from_data(v, x * 1e-6, f, cf * 1e-6, m * 1e-3, z, kl)
                {
                    msgs.push(e);
                }
                if matches!(c.params.get("hyst"), Some(Value::Bool(true)))
                    && let (Some(a), Some(b), Some(g)) = (num("bw_alpha"), num("bw_beta"), num("bw_gamma"))
                    && let Err(e) = super::piezo::BoucWen::new(a, b, g)
                {
                    msgs.push(e);
                }
            }
            "el_battery" => {
                if nonpos("capacity") || num("r0").is_some_and(|v| v < 0.0) {
                    msgs.push("the capacity must be positive and the series resistance not negative".into());
                }
                let n_rc = match attr_choice(c, "n_rc") {
                    s if s.starts_with('0') => 0,
                    s if s.starts_with('1') => 1,
                    _ => 2,
                };
                for k in 0..n_rc {
                    if nonpos(["r1", "r2"][k]) || nonpos(["c1", "c2"][k]) {
                        msgs.push(format!("RC pair {}: R and C must be positive", k + 1));
                    }
                }
            }
            "el_peltier" => {
                if attr_choice(c, "spec") == super::defs::TEC_SPECS[1] {
                    let (th, im, vm, dm) = (num("T_rated"), num("i_max"), num("v_max"), num("dt_max"));
                    if let (Some(th), Some(im), Some(vm), Some(dm)) = (th, im, vm, dm)
                        && (th <= dm || im <= 0.0 || vm <= 0.0 || dm <= 0.0)
                    {
                        msgs.push("datasheet maxima: I_max, V_max and ΔT_max must be positive and ΔT_max below the rated hot side temperature".into());
                    }
                } else if nonpos("r") || num("k").is_some_and(|v| v < 0.0) {
                    msgs.push(
                        "the electrical resistance must be positive and the thermal conductance not negative".into(),
                    );
                }
            }
            "el_pv" => {
                if ["isc", "voc", "rsh", "n_id"].iter().any(|k| nonpos(k)) {
                    msgs.push("I_sc, V_oc, the shunt resistance and the ideality factor must be positive".into());
                }
            }
            "el_thermostat" => {
                if let (Some(on), Some(off)) = (num("r_on"), num("r_off"))
                    && off <= on.max(1e-9)
                {
                    msgs.push("the open resistance must exceed the closed one".into());
                }
                if let (Some(lo), Some(hi)) = (num("T_lo"), num("T_hi"))
                    && hi <= lo
                {
                    msgs.push("the upper switching temperature must exceed the lower one".into());
                }
            }
            "el_transformer" | "el_ideal_transformer" => {
                if num("ratio") == Some(0.0) {
                    msgs.push("the turns ratio must not be zero".into());
                }
            }
            "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
                if nonpos("fsw") {
                    msgs.push("the switching frequency must be positive".into());
                }
            }
            "el_voice_coil" => {
                if nonpos("re") {
                    msgs.push("the coil resistance must be positive".into());
                }
                if num("piston_radius").is_some_and(|v| v < 0.0) {
                    msgs.push("the baffled piston radius must not be negative".into());
                }
                if num("piston_radius").is_some_and(|v| v > 0.0) && (nonpos("rho_air") || nonpos("c_air")) {
                    msgs.push("the air density and sound speed must be positive when baffled piston radius > 0".into());
                }
            }
            "el_dab_ctrl" => {
                if nonpos("lk") || nonpos("ratio") {
                    msgs.push("the series inductance and the turns ratio must be positive".into());
                }
            }
            _ => {}
        }
        // self-heating model of resistors, windings, cells (without the heat interface wired: R_th is used)
        if library::def(&c.kind).is_some_and(|d| d.param("c_th").is_some())
            && matches!(c.params.get("thermal"), Some(Value::Bool(true)))
            && !heat_wired(p, c.id)
            && (num("c_th").is_some_and(|v| v < 0.0) || nonpos("r_th"))
        {
            msgs.push("the heat capacity must not be negative and the thermal resistance must be positive".into());
        }
        for m in msgs {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: m });
        }
    }
}

/// Whether a Thermal Mass sits on the thermal node (heat interfaces wired together) of the heat interface of `comp`.
fn heat_node_has_mass(p: &Project, comp: u32) -> bool {
    let mut seen: std::collections::HashSet<(u32, String)> = std::collections::HashSet::new();
    let mut stack = vec![(comp, "heat".to_string())];
    seen.insert(stack[0].clone());
    while let Some((id, ifc)) = stack.pop() {
        for x in &p.connections {
            let other = if x.a.comp == id && x.a.interface == ifc {
                &x.b
            } else if x.b.comp == id && x.b.interface == ifc {
                &x.a
            } else {
                continue;
            };
            if seen.insert((other.comp, other.interface.clone())) {
                stack.push((other.comp, other.interface.clone()));
            }
        }
    }
    seen.iter().any(|(id, _)| p.comp(*id).is_some_and(|c| c.kind == "th_mass"))
}

/// Coupling of circuit components to heat networks: capacity counted twice, FE temperatures in a static study.
fn thermal_checks(p: &Project, comps: &[&crate::model::Component], out: &mut Vec<Issue>) {
    for c in comps {
        if !heat_wired(p, c.id) {
            continue;
        }
        let has_heat_model = library::def(&c.kind).is_some_and(|d| d.param("c_th").is_some());
        if has_heat_model
            && matches!(c.params.get("thermal"), Some(Value::Bool(true)))
            && attr_num(c, "c_th").is_some_and(|v| v > 0.0)
            && heat_node_has_mass(p, c.id)
        {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "the heat interface is wired to a node with a Thermal Mass and the self-heating model is on: the heat capacity of this component is added to the node on top of that mass (switch the model off when the Thermal Mass already carries it; α, T_ref and the NTC constant apply either way, R_th is not used)".into() });
        }
        if p.study.kind == crate::model::StudyKind::Static {
            let fe = p.connections.iter().any(|x| {
                let other = if x.a.comp == c.id && x.a.interface == "heat" {
                    Some(x.b.comp)
                } else if x.b.comp == c.id && x.b.interface == "heat" {
                    Some(x.a.comp)
                } else {
                    None
                };
                other
                    .and_then(|o| p.comp(o))
                    .is_some_and(|o| !crate::thermal_net::is_thermal(&o.kind) && !super::is_circuit(&o.kind))
            });
            if fe {
                out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "Static study with the heat interface on a painted surface of a thermal FE part: a static analysis cannot solve the temperatures of multiphysics thermal parts (impose the temperature on every node, or wire the interface to a lumped heat node)".into() });
            }
        }
    }
}

/// Numeric attribute of a component (its own value or the library default; None for a case parameter).
fn attr_num(c: &crate::model::Component, key: &str) -> Option<f64> {
    let v = c
        .params
        .get(key)
        .cloned()
        .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()))?;
    match v {
        Value::Num(x) => Some(x),
        Value::Int(i) => Some(i as f64),
        _ => None,
    }
}

fn attr_choice(c: &crate::model::Component, key: &str) -> String {
    match c
        .params
        .get(key)
        .cloned()
        .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()))
    {
        Some(Value::Choice(s)) => s,
        _ => String::new(),
    }
}

fn attr_text(c: &crate::model::Component, key: &str) -> String {
    match c
        .params
        .get(key)
        .cloned()
        .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()))
    {
        Some(Value::Text(s)) => s,
        _ => String::new(),
    }
}

/// Machine data checks and the stability of the explicit motor ↔ Chrono shaft coupling.
fn machine_checks(p: &Project, comps: &[&crate::model::Component], nets: &Nets, out: &mut Vec<Issue>) {
    for c in
        comps.iter().filter(|c| matches!(c.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor" | "el_voice_coil"))
    {
        let id = Some(c.id);
        let custom = attr_choice(c, "preset") == "Custom";
        let has_pmsm_lut = if c.kind == "el_pmsm" {
            let inline = attr_text(c, "machine_lut");
            let file = attr_text(c, "lut_file");
            if !inline.trim().is_empty() || !file.trim().is_empty() {
                if let Err(e) = crate::mag::link::MachineLut::load_spec(&inline, &file) {
                    out.push(Issue { error: true, comp: id, conn: None, msg: format!("invalid MachineLut: {e}") });
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let bad = |keys: &[&str], strict: bool| {
            keys.iter()
                .filter(|k| attr_num(c, k).is_some_and(|v| if strict { !(v > 0.0) } else { !(v >= 0.0) }))
                .map(|k| k.to_string())
                .collect::<Vec<_>>()
        };
        if custom {
            let (pos, nonneg): (&[&str], &[&str]) = match c.kind.as_str() {
                "el_pmsm" if has_pmsm_lut => (&[], &["rs"]),
                "el_pmsm" => (&["ld", "lq"], &["rs", "psif"]),
                "el_induction" => (&["rr", "lsgm", "lm"], &["rs"]),
                _ => (&["la", "k"], &["ra"]),
            };
            let mut b = bad(pos, true);
            b.extend(bad(nonneg, false));
            if c.kind != "el_dc_motor" && !has_pmsm_lut && attr_num(c, "pp").is_some_and(|v| v < 1.0) {
                b.push("pp".into());
            }
            if !b.is_empty() {
                out.push(Issue { error: true, comp: id, conn: None, msg: format!("machine data out of range ({}): inductances, rotor resistance and the torque constant must be positive, resistances and the magnet flux not negative, at least one pole pair", b.join(", ")) });
            }
        }
        // shaft coupling: the rotor inertia attribute is not used; the shaft line must carry the inertia
        let partners: Vec<u32> = p
            .connections
            .iter()
            .filter_map(|x| {
                if x.a.comp == c.id && x.a.interface == "shaft" {
                    Some(x.b.comp)
                } else if x.b.comp == c.id && x.b.interface == "shaft" {
                    Some(x.a.comp)
                } else {
                    None
                }
            })
            .collect();
        if partners.is_empty() {
            if attr_num(c, if c.kind == "el_voice_coil" { "mms" } else { "j" }).is_some_and(|j| j <= 0.0) {
                out.push(Issue {
                    error: true,
                    comp: id,
                    conn: None,
                    msg: (if c.kind == "el_voice_coil" {
                        "the moving mass must be positive"
                    } else {
                        "the rotor inertia must be positive"
                    })
                    .into(),
                });
            }
            continue;
        }
        // with the shaft interface wired the shaft speed drives the machine: the built-in rotor mechanics (inertia, friction,
        // load torque, initial speed) are replaced by the mechanical model; say so for every attribute that was changed
        let mech_keys: &[(&str, &str)] = if c.kind == "el_voice_coil" {
            &[
                ("mms", "moving mass"),
                ("b", "mechanical resistance"),
                ("kms", "suspension stiffness"),
                ("load", "external force"),
                ("x0", "initial position"),
                ("w0", "initial velocity"),
            ]
        } else {
            &[
                ("j", "rotor inertia"),
                ("b", "viscous friction"),
                ("load", "load torque"),
                ("load_quad", "fan load coefficient"),
                ("w0", "initial speed"),
            ]
        };
        let changed: Vec<&str> = mech_keys
            .iter()
            .filter(|(k, _)| {
                match (c.params.get(*k), library::def(&c.kind).and_then(|d| d.param(k)).map(|d| &d.default)) {
                    (Some(Value::Num(v)), Some(Value::Num(d))) => (*v - *d).abs() > 1e-12 * d.abs().max(1e-30),
                    (Some(v), Some(d)) => v != d,
                    _ => false,
                }
            })
            .map(|(_, n)| *n)
            .collect();
        if !changed.is_empty() {
            let msg = if c.kind == "el_voice_coil" {
                format!(
                    "the shaft interface is wired: the built-in mechanics ({}) take no part in the transient run (the Shaft line moves the coil; they still give the motional impedance of the AC sweep)",
                    changed.join(", ")
                )
            } else {
                format!(
                    "the shaft interface is wired: the built-in rotor mechanics ({}) are not used; the rotor inertia must be part of the Shaft components (give the Shaft wired here the rotor inertia), friction and loads are mechanical components on the shaft line",
                    changed.join(", ")
                )
            };
            out.push(Issue { error: false, comp: id, conn: None, msg });
        }
        // speed controllers that take their gains from this machine's (unused) inertia attribute
        if c.kind != "el_voice_coil" {
            for (cid, _) in nets.partners(c.id, "sense") {
                let Some(ctl) = p.comp(cid) else { continue };
                let speed_mode = match ctl.kind.as_str() {
                    "el_foc" => attr_choice(ctl, "mode") != "Torque",
                    "el_dc_ctrl" => true,
                    _ => false,
                };
                if speed_mode && attr_num(ctl, "j_est").is_some_and(|v| v <= 0.0) {
                    out.push(Issue {
                        error: false,
                        comp: Some(ctl.id),
                        conn: None,
                        msg: format!(
                            "'Total inertia estimate' is 0, so the speed gains use the rotor inertia attribute of {} ({} kg·m²), which is not part of the dynamics while its shaft interface is wired: set j_est to the total inertia of the shaft line seen by the motor (loads behind a gear count with the square of the ratio)",
                            c.name,
                            attr_num(c, "j").map(crate::model::fmt_num).unwrap_or_else(|| "?".into())
                        ),
                    });
                }
            }
        }
        // the shaft line (through gears and couplings) must carry some inertia
        let mut seen = std::collections::HashSet::from([c.id]);
        let mut stack = vec![c.id];
        let mut line_j = 0.0;
        while let Some(cid) = stack.pop() {
            let Some(cc) = p.comp(cid) else { continue };
            if cc.kind == "shaft" {
                line_j += attr_num(cc, "inertia").unwrap_or(0.0).max(0.0);
            }
            let shaft_interfaces: Vec<String> = library::interfaces_of(cc)
                .into_iter()
                .filter(|pt| pt.domain == Domain::Shaft)
                .map(|pt| pt.name.clone())
                .collect();
            for x in &p.connections {
                let other = if x.a.comp == cid && shaft_interfaces.contains(&x.a.interface) {
                    x.b.comp
                } else if x.b.comp == cid && shaft_interfaces.contains(&x.b.interface) {
                    x.a.comp
                } else {
                    continue;
                };
                if seen.insert(other) {
                    stack.push(other);
                }
            }
        }
        if line_j <= 0.0 {
            out.push(Issue { error: false, comp: id, conn: None, msg: "the shaft line of this machine has no Shaft Inertia component: the rotor inertia is not part of the model (wire the machine to a Shaft carrying the rotor inertia)".into() });
            continue;
        }
        // directly wired shaft inertia (load inertia behind gears is left out: a conservative estimate)
        let j: f64 = partners
            .iter()
            .filter_map(|pid| p.comp(*pid))
            .filter(|x| x.kind == "shaft")
            .filter_map(|x| attr_num(x, "inertia"))
            .sum();
        if j <= 0.0 {
            continue;
        }
        // explicit coupling (speed of the last step extrapolated): a voltage-fed machine damps the shaft with
        // c = dT/dω; the staggered exchange is stable for Δt < J/c (DC motor: J·R_a/k²)
        let dt = p.study.dt;
        let damping = match c.kind.as_str() {
            "el_dc_motor" => {
                let (ra, k) = if custom {
                    (attr_num(c, "ra"), attr_num(c, "k"))
                } else {
                    match dcm_preset(&attr_choice(c, "preset")) {
                        Some((ra, _, k)) => (Some(ra), Some(k)),
                        None => (None, None),
                    }
                };
                // with a drive controller the current loop removes the back-EMF damping
                let controlled = nets
                    .partners(c.id, "sense")
                    .iter()
                    .any(|(pid, _)| p.comp(*pid).is_some_and(|x| x.kind == "el_dc_ctrl"));
                match (ra, k) {
                    (Some(ra), Some(k)) if ra > 0.0 && !controlled => Some(k * k / ra),
                    _ => None,
                }
            }
            "el_voice_coil" => match (attr_num(c, "bl"), attr_num(c, "re")) {
                (Some(bl), Some(re)) if re > 0.0 => Some(bl * bl / re),
                _ => library::def(&c.kind).and_then(|d| {
                    Some(match (&d.param("bl")?.default, &d.param("re")?.default) {
                        (Value::Num(bl), Value::Num(re)) => bl * bl / re.max(1e-9),
                        _ => return None,
                    })
                }),
            },
            "el_induction" => {
                let (pp, rr) = if custom {
                    (attr_num(c, "pp"), attr_num(c, "rr"))
                } else {
                    match im_preset(&attr_choice(c, "preset")) {
                        Some((pp, _, rr, _, _)) => (Some(pp as f64), Some(rr)),
                        None => (None, None),
                    }
                };
                // stator flux of a V/Hz drive or of sine sources on the terminals (open-loop voltage feed)
                let psi = p
                    .components
                    .iter()
                    .find(|x| x.kind == "el_vhz")
                    .and_then(|x| {
                        Some(
                            attr_num(x, "v_rated")? * (2.0f64 / 3.0).sqrt()
                                / (std::f64::consts::TAU * attr_num(x, "f_rated")?.max(1e-9)),
                        )
                    })
                    .or_else(|| {
                        let na = nets.n(c.id, "a");
                        comps
                            .iter()
                            .filter(|x| {
                                x.kind == "el_vsource"
                                    && attr_choice(x, "wave") == "Sine"
                                    && (nets.n(x.id, "p") == na || nets.n(x.id, "n") == na)
                            })
                            .find_map(|x| {
                                Some(
                                    attr_num(x, "amp")?.abs()
                                        / (std::f64::consts::TAU * attr_num(x, "freq")?.max(1e-9)),
                                )
                            })
                    });
                match (pp, rr, psi) {
                    (Some(pp), Some(rr), Some(psi)) if rr > 0.0 => Some(1.5 * pp * pp * psi * psi / rr),
                    _ => None,
                }
            }
            _ => None,
        };
        // transient runs with the direct solvers also hold the damping implicitly (a damper on the shaft, see `Built::step`): stable for any step
        let implicit =
            p.study.kind == crate::model::StudyKind::Transient && !(2..=4).contains(&p.study.effective_solver().code());
        if let Some(cd) = damping
            && !implicit
            && cd > 0.0
            && dt > 0.8 * j / cd
        {
            out.push(Issue { error: false, comp: id, conn: None, msg: format!("the motor ↔ shaft coupling is explicit with this solver (one exchange per Run Setup step; the direct solvers also hold the electrical damping implicitly): with the shaft inertia {} kg·m² and the electrical damping dT/dω ≈ {} N·m·s the time constant is {} s; a step of {} s may oscillate or diverge (stable below the time constant; use a step ≤ {} s or more inertia)", crate::model::fmt_num(j), crate::model::fmt_num(cd), crate::model::fmt_num(j / cd), crate::model::fmt_num(dt), crate::model::fmt_num(0.5 * j / cd)) });
        }
    }
}

/// Node groups whose voltage is undefined: connected to the rest only through current sources (singular
/// in every analysis), or without a DC path to ground (capacitors and current sources only) in a DC operating point.
fn cutset_checks(p: &Project, comps: &[&crate::model::Component], nets: &Nets, out: &mut Vec<Issue>) {
    if !comps.iter().any(|c| c.kind == "el_ground") {
        return;
    }
    let nn = nets.n_nodes + 1;
    // (component, groups of pins joined by the element, joins in the DC analysis too)
    let mut all = Dsu::new(nn);
    let mut tran = Dsu::new(nn);
    let mut dc = Dsu::new(nn);
    let mut stamped: Vec<(usize, u32)> = vec![];
    for c in comps {
        let Some(def) = library::def(&c.kind) else { continue };
        let pins: Vec<usize> =
            def.interfaces.iter().filter(|x| x.domain == Domain::Electric).map(|x| nets.n(c.id, &x.name)).collect();
        // explicit pin pairs an element joins: conductances and voltage-defined branches tie the node voltages (in the DC
        // analysis too, unless capacitor or machine winding); current sources join the parts but fix no voltage; sense
        // inputs and gates tie nothing; the windings of a transformer and the gate of a switch are separate ports
        let Some(brs) = branches(c, nets) else { continue };
        for pin in &pins {
            stamped.push((*pin, c.id));
        }
        for (a, b, tie) in brs {
            all.union(a, b);
            if tie != Tie::Current {
                tran.union(a, b);
            }
            if tie == Tie::Dc {
                dc.union(a, b);
            }
        }
    }
    for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "mag_mmf" | "mag_winding")) {
        let has_elec = p.connections.iter().any(|x| {
            (x.a.comp == c.id && matches!(x.a.interface.as_str(), "p" | "n"))
                || (x.b.comp == c.id && matches!(x.b.interface.as_str(), "p" | "n"))
        });
        if has_elec {
            let (np, nn) = (nets.n(c.id, "p"), nets.n(c.id, "n"));
            stamped.push((np, c.id));
            stamped.push((nn, c.id));
            all.union(np, nn);
            tran.union(np, nn);
            dc.union(np, nn);
        }
    }
    let use_dc = p.study.kind == crate::model::StudyKind::Static || p.study.circuit.dc_init;
    let (ga, gt, gd) = (all.find(0), tran.find(0), dc.find(0));
    let mut seen_t = std::collections::HashSet::new();
    let mut seen_d = std::collections::HashSet::new();
    for (node, cid) in stamped {
        if node == 0 || all.find(node) != ga {
            continue; // isolated parts are reported separately
        }
        let rt = tran.find(node);
        if rt != gt {
            if seen_t.insert(rt) {
                out.push(Issue { error: true, comp: Some(cid), conn: None, msg: "a node of this component is connected to the rest of the circuit only through current sources: its voltage is undefined (e.g. two current sources in series). Add a resistor across a source or to ground".into() });
            }
            continue;
        }
        let rd = dc.find(node);
        if use_dc && rd != gd && seen_d.insert(rd) {
            out.push(Issue { error: true, comp: Some(cid), conn: None, msg: "a node of this component has no DC path to ground (only capacitors, current sources or machine windings lead to it): the DC operating point is undefined. Add a resistor to ground (e.g. 1 MΩ) or switch off 'start from the DC operating point'".into() });
        }
    }
}

/// Finite guard for visualization scalars (replaces NaN/Inf with 0.0).
#[inline]
fn fin64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Normalizes a 3D axis vector, falling back to `+Z` when degenerate.
fn unit_axis(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 && n.is_finite() { [v[0] / n, v[1] / n, v[2] / n] } else { [0.0, 0.0, 1.0] }
}

/// Samples a symmetric `[-H_max..+H_max]` reference B-H curve for `CoreBhViz` from a circuit
/// `SemiBhCurve` (`FrohlichKennelly` or `PchipBH`).
fn sample_semi_bh_curve(comp: &str, bh: &SemiBhCurve) -> crate::mag::viz::CoreBhViz {
    const N_PTS: usize = 121;
    let mut curve = Vec::with_capacity(N_PTS);
    match bh {
        SemiBhCurve::FrohlichKennelly { h0, .. } => {
            let h_lim = (50.0 * h0.max(10.0)).max(1.0e4);
            for i in 0..N_PTS {
                let s = 2.0 * (i as f64 / (N_PTS - 1) as f64) - 1.0;
                // Cluster samples near H = 0 to resolve the unsaturated knee accurately
                let h = h_lim * s * s.abs();
                let (b, _) = bh.b_of_h(h);
                if h.is_finite() && b.is_finite() {
                    curve.push([h as f32, b as f32]);
                }
            }
        }
        SemiBhCurve::PchipBH(sp) => {
            let b_lim = sp.x.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(0.5);
            for i in 0..N_PTS {
                let s = 2.0 * (i as f64 / (N_PTS - 1) as f64) - 1.0;
                let b = b_lim * s;
                let (h, _) = bh.h_of_b(b);
                if h.is_finite() && b.is_finite() {
                    curve.push([h as f32, b as f32]);
                }
            }
        }
    }
    crate::mag::viz::CoreBhViz { comp: comp.to_string(), curve, history: Vec::new() }
}

/// Walks connections from `comp_id`'s `shaft` interface (through `shaft` -> `shaft_body_trans` /
/// `shaft_body` -> `body`) or `housing` interface to locate an attached 3D rigid `body`.
/// Returns `(body_name, origin_pos, optional_link_axis)`.
fn find_linked_3d_body(project: &Project, comp_id: u32, case: usize) -> (Option<String>, [f64; 3], Option<[f64; 3]>) {
    let neighbors = |cid: u32, ifc: &str| -> Vec<u32> {
        project
            .connections
            .iter()
            .filter_map(|con| {
                if con.a.comp == cid && con.a.interface == ifc {
                    Some(con.b.comp)
                } else if con.b.comp == cid && con.b.interface == ifc {
                    Some(con.a.comp)
                } else {
                    None
                }
            })
            .collect()
    };

    // 1. Walk shaft chain (solenoid/voice_coil.shaft -> shaft -> shaft_body_trans -> body)
    let mut visited: HashSet<u32> = HashSet::from([comp_id]);
    let mut queue: std::collections::VecDeque<u32> = neighbors(comp_id, "shaft").into();
    while let Some(nid) = queue.pop_front() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(nc) = project.comp(nid) else { continue };
        if nc.kind == "body" {
            let pos = (P { comp: nc, project, case }).vec3("pos").unwrap_or([0.0; 3]);
            return (Some(nc.name.clone()), pos, None);
        }
        if matches!(nc.kind.as_str(), "shaft_body_trans" | "shaft_body") {
            let link_axis = (P { comp: nc, project, case }).vec3("axis").ok();
            for bid in neighbors(nid, "body") {
                if let Some(bc) = project.comp(bid)
                    && bc.kind == "body"
                {
                    let pos = (P { comp: bc, project, case }).vec3("pos").unwrap_or([0.0; 3]);
                    return (Some(bc.name.clone()), pos, link_axis);
                }
            }
        }
        let shaft_ifcs: Vec<String> = library::interfaces_of(nc)
            .into_iter()
            .filter(|pt| pt.domain == Domain::Shaft)
            .map(|pt| pt.name.clone())
            .collect();
        for con in &project.connections {
            let other = if con.a.comp == nid && shaft_ifcs.contains(&con.a.interface) {
                con.b.comp
            } else if con.b.comp == nid && shaft_ifcs.contains(&con.b.interface) {
                con.a.comp
            } else {
                continue;
            };
            if !visited.contains(&other) {
                queue.push_back(other);
            }
        }
    }

    // 2. Fallback: body directly attached to housing interface
    for bid in neighbors(comp_id, "housing") {
        if let Some(bc) = project.comp(bid)
            && bc.kind == "body"
        {
            let pos = (P { comp: bc, project, case }).vec3("pos").unwrap_or([0.0; 3]);
            return (Some(bc.name.clone()), pos, None);
        }
    }

    (None, [0.0, 0.0, 0.0], None)
}

/// Halves a time-series vector by keeping even indices plus the final sample until `len <= max_frames`.
fn downsample_keep_last<T: Clone>(v: &mut Vec<T>, max_frames: usize) {
    let cap = max_frames.max(2);
    while v.len() > cap {
        let last_idx = v.len() - 1;
        let last = v.last().cloned();
        let mut out: Vec<T> = v.iter().step_by(2).cloned().collect();
        if last_idx % 2 != 0
            && let Some(l) = last
        {
            out.push(l);
        }
        *v = out;
    }
}

struct TrackedMagDevice {
    elem_idx: usize,
    core_idx: Option<usize>,
    viz: crate::mag::viz::MagDeviceViz,
}

/// Records magnetic operating-point histories and core B-H trajectories for circuit-native
/// magnetic components (`el_solenoid`, `el_saturable_inductor`, `el_transformer`,
/// `el_coupled_inductors`, `el_ideal_transformer`, `el_voice_coil`, `el_inductor`, `el_pmsm`,
/// `el_induction`, `el_dc_motor`) into [`crate::mag::viz::MagViz`].
///
/// Recorded quantities (SI units):
/// * Current $i$ [A], terminal voltage $v$ [V], flux linkage $\psi$ [Wb], differential inductance
///   $L_d = \partial\psi/\partial i$ [H], magnetic flux density $B$ [T], field strength $H(B)$ [A/m].
/// * Electromagnetic force $F_{\text{em}}$ [N] (solenoid co-energy force, voice coil $Bl\cdot i$)
///   or torque $T_e$ [N·m] (rotating machines).
/// * Stored magnetic energy $W_m$ [J] ($\frac{1}{2} L i^2$, $\frac{1}{2}(L_1 i_1^2 + 2 M i_1 i_2 + L_2 i_2^2)$,
///   or $\frac{1}{2}\psi i$ for saturable devices; $\frac{3}{4}(L_d i_d^2 + L_q i_q^2)$ for PMSM;
///   $\frac{3}{4}(L_\sigma |i_s|^2 + |\psi_R|^2/L_m)$ for IM).
/// * Copper loss $P_{\text{cu}} = R i^2$ [W], core loss $P_{\text{fe}}$ [W], position $x$ [m],
///   and solenoid air gap $g = \max(g_0 + \text{sgn}\cdot x, g_{\min})$ [m].
pub struct CircuitMagRecorder {
    devices: Vec<TrackedMagDevice>,
    cores: Vec<crate::mag::viz::CoreBhViz>,
}

impl CircuitMagRecorder {
    /// Scans `rt.circuit.elems` and initializes device metadata, 3D actuator anchors, and B-H
    /// reference curves for all magnetic components in the circuit.
    pub fn new(project: &Project, rt: &Runtime, case: usize) -> Self {
        let mut devices = Vec::new();
        let mut cores = Vec::new();
        let mut seen_comps: HashSet<String> = HashSet::new();

        for (ei, e) in rt.circuit.elems.iter().enumerate() {
            if seen_comps.contains(&e.comp) {
                continue;
            }
            let comp_opt = project.components.iter().find(|c| c.name == e.comp);

            let (kind_str, dedicated, core_idx, anchor_3d) = match &e.kind {
                Kind::Solenoid(s) => {
                    let ci = if let SolenoidMag::Analytic { bh, .. } = &s.params.mag {
                        let idx = cores.len();
                        cores.push(sample_semi_bh_curve(&e.comp, bh));
                        Some(idx)
                    } else {
                        None
                    };
                    let (a_g, l_c, g0, gap_sign, n_turns) = match &s.params.mag {
                        SolenoidMag::Analytic { a_g, l_c, g0, gap_sign, n_turns, .. } => {
                            (*a_g, *l_c, *g0, *gap_sign, *n_turns)
                        }
                        SolenoidMag::Lut { .. } => (2.0e-4, 0.10, 0.5e-3, 1.0, 300.0),
                    };
                    let radius = (a_g.max(0.0) / std::f64::consts::PI).sqrt().max(0.008);
                    let length = (0.5 * l_c).clamp(0.02, 0.25);
                    let (body_comp, origin, link_axis) =
                        comp_opt.map(|c| find_linked_3d_body(project, c.id, case)).unwrap_or((None, [0.0; 3], None));
                    let axis_raw = if let Some(c) = comp_opt
                        && c.params.contains_key("housing_axis")
                    {
                        (P { comp: c, project, case }).vec3("housing_axis").unwrap_or([0.0, 0.0, 1.0])
                    } else if let Some(la) = link_axis {
                        la
                    } else if let Some(c) = comp_opt {
                        (P { comp: c, project, case }).vec3("housing_axis").unwrap_or([0.0, 0.0, 1.0])
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let meta = crate::mag::viz::MagDevice3dMeta {
                        body_comp,
                        origin,
                        axis: unit_axis(axis_raw),
                        radius,
                        length,
                        g0,
                        gap_sign,
                        n_turns,
                    };
                    ("el_solenoid".to_string(), true, ci, Some(meta))
                }
                Kind::SatInd(s) => {
                    let ci = if let SatIndModel::CoreBH { bh, .. } = &s.params.model {
                        let idx = cores.len();
                        cores.push(sample_semi_bh_curve(&e.comp, bh));
                        Some(idx)
                    } else {
                        None
                    };
                    ("el_saturable_inductor".to_string(), true, ci, None)
                }
                Kind::Xfmr { .. } => ("el_ideal_transformer".to_string(), true, None, None),
                Kind::Ind(l) => {
                    if l.nw > 1 {
                        let k = comp_opt.map(|c| c.kind.clone()).unwrap_or_else(|| "el_coupled_inductors".to_string());
                        (k, true, None, None)
                    } else {
                        let k = comp_opt.map(|c| c.kind.clone()).unwrap_or_else(|| "el_inductor".to_string());
                        (k, false, None, None)
                    }
                }
                Kind::Dcm(m) if m.linear => {
                    let anchor = comp_opt.and_then(|c| {
                        let (body_comp, origin, link_axis) = find_linked_3d_body(project, c.id, case);
                        body_comp.as_ref()?;
                        let radius =
                            if m.sd > 0.0 { (m.sd / std::f64::consts::PI).sqrt().clamp(0.01, 0.15) } else { 0.02 };
                        let axis_raw = if c.params.contains_key("housing_axis") {
                            (P { comp: c, project, case }).vec3("housing_axis").unwrap_or([0.0, 0.0, 1.0])
                        } else if let Some(la) = link_axis {
                            la
                        } else {
                            (P { comp: c, project, case }).vec3("housing_axis").unwrap_or([0.0, 0.0, 1.0])
                        };
                        Some(crate::mag::viz::MagDevice3dMeta {
                            body_comp,
                            origin,
                            axis: unit_axis(axis_raw),
                            radius,
                            length: 0.03,
                            g0: 0.0,
                            gap_sign: 1.0,
                            n_turns: 1.0,
                        })
                    });
                    ("el_voice_coil".to_string(), true, None, anchor)
                }
                Kind::Dcm(_) => ("el_dc_motor".to_string(), false, None, None),
                Kind::Pmsm(_) => ("el_pmsm".to_string(), false, None, None),
                Kind::Im(_) => ("el_induction".to_string(), false, None, None),
                _ => continue,
            };

            seen_comps.insert(e.comp.clone());
            devices.push(TrackedMagDevice {
                elem_idx: ei,
                core_idx,
                viz: crate::mag::viz::MagDeviceViz {
                    comp: e.comp.clone(),
                    kind: kind_str,
                    dedicated,
                    anchor_3d,
                    frames: Vec::new(),
                },
            });
        }

        Self { devices, cores }
    }

    pub fn has_devices(&self) -> bool {
        !self.devices.is_empty()
    }

    /// Reads the current operating point `(MagDeviceFrame, Option<(H, B)>)` for one circuit element.
    fn read_device_frame(
        rt: &Runtime,
        e: &Elem,
        t: f64,
        freq: Option<f64>,
    ) -> (crate::mag::viz::MagDeviceFrame, Option<(f64, f64)>) {
        let x = &rt.circuit.x;
        let nn = rt.circuit.n_nodes;
        let vol = |n: usize| if n == 0 { 0.0 } else { x.get(n - 1).copied().unwrap_or(0.0) };
        let br_base = nn.saturating_sub(1) + e.br;
        let cur = |k: usize| x.get(br_base + k).copied().unwrap_or(0.0);

        let mut f = crate::mag::viz::MagDeviceFrame { t, freq, ..Default::default() };
        let mut bh_sample: Option<(f64, f64)> = None;

        match &e.kind {
            Kind::Solenoid(s) => {
                let i = fin64(cur(0));
                let v = fin64(vol(s.p) - vol(s.n));
                f.current_a = i;
                f.voltage_v = v;
                f.flux_wb = fin64(s.eval.psi);
                f.inductance_h = fin64(s.eval.ld);
                f.force_n = fin64(s.eval.f_em);
                f.position_m = fin64(s.mech.theta);
                f.copper_loss_w = fin64(s.r * i * i);
                f.energy_j = fin64((0.5 * s.eval.psi * i).max(0.0));
                if let SolenoidMag::Analytic { bh, g0, g_min, gap_sign, .. } = &s.params.mag {
                    let b = fin64(s.eval.b_core);
                    let h = fin64(bh.h_of_b(b).0);
                    f.b_t = b;
                    f.h_am = h;
                    f.gap_m = fin64((g0 + gap_sign * s.mech.theta).max(g_min.max(1e-7)));
                    bh_sample = Some((h, b));
                }
            }
            Kind::SatInd(s) => {
                let i = fin64(cur(0));
                let v = fin64(vol(s.p) - vol(s.n));
                f.current_a = i;
                f.voltage_v = v;
                f.flux_wb = fin64(s.psi_op);
                f.inductance_h = fin64(s.ld_op);
                f.copper_loss_w = fin64(s.r * i * i);
                f.core_loss_w = fin64(s.p_core);
                f.energy_j = fin64((0.5 * s.psi_op * i).max(0.0));
                if let SatIndModel::CoreBH { bh, gap, .. } = &s.params.model {
                    let b = fin64(s.b_op);
                    let h = fin64(bh.h_of_b(b).0);
                    f.b_t = b;
                    f.h_am = h;
                    f.gap_m = fin64(gap.max(0.0));
                    bh_sample = Some((h, b));
                }
            }
            Kind::Ind(l) => {
                let i1 = fin64(cur(0));
                let i2 = if l.nw > 1 { fin64(cur(1)) } else { 0.0 };
                f.current_a = i1;
                f.voltage_v = fin64(vol(l.p[0]) - vol(l.n[0]));
                f.inductance_h = fin64(l.l[0][0]);
                f.flux_wb = fin64(l.l[0][0] * i1 + l.l[0][1] * i2);
                f.energy_j =
                    fin64((0.5 * (l.l[0][0] * i1 * i1 + 2.0 * l.l[0][1] * i1 * i2 + l.l[1][1] * i2 * i2)).max(0.0));
                f.copper_loss_w = fin64(l.r[0] * i1 * i1 + if l.nw > 1 { l.r[1] * i2 * i2 } else { 0.0 });
            }
            Kind::Xfmr { p1, n1, .. } => {
                f.current_a = fin64(cur(0));
                f.voltage_v = fin64(vol(*p1) - vol(*n1));
            }
            Kind::Dcm(m) => {
                let i = fin64(if br_base < x.len() { cur(0) } else { m.i });
                let v = fin64(vol(m.p) - vol(m.n));
                f.current_a = i;
                f.voltage_v = v;
                f.inductance_h = fin64(m.la);
                f.flux_wb = fin64(m.la * i);
                f.energy_j = fin64((0.5 * m.la * i * i).max(0.0));
                f.copper_loss_w = fin64(m.ra * i * i);
                if m.linear {
                    f.force_n = fin64(m.k * i);
                    f.position_m = fin64(m.mech.theta);
                } else {
                    f.torque_nm = fin64(m.k * i);
                }
            }
            Kind::Pmsm(m) => {
                f.current_a = fin64(m.idq[0].hypot(m.idq[1]));
                f.voltage_v = fin64(m.vdq[0].hypot(m.vdq[1]));
                f.flux_wb = fin64(m.psi[0].hypot(m.psi[1]));
                f.inductance_h = fin64(0.5 * (m.ld + m.lq));
                f.torque_nm = fin64(m.te);
                f.energy_j = fin64((0.75 * (m.ld * m.idq[0] * m.idq[0] + m.lq * m.idq[1] * m.idq[1])).max(0.0));
                let (p_core, p_ac) =
                    e.pmsm_lut.as_deref().map_or((0.0, 0.0), |lr| (lr.p_stator_core + lr.p_rotor, lr.p_winding_ac));
                f.copper_loss_w = fin64(m.p_cu + p_ac);
                f.core_loss_w = fin64(p_core);
            }
            Kind::Im(m) => {
                f.current_a = fin64(m.iab[0].hypot(m.iab[1]));
                f.voltage_v = fin64(m.vab[0].hypot(m.vab[1]));
                f.flux_wb = fin64(m.x[0].hypot(m.x[1]));
                f.inductance_h = fin64(m.lsgm + m.lm);
                f.torque_nm = fin64(m.te);
                let is2 = m.iab[0] * m.iab[0] + m.iab[1] * m.iab[1];
                let psir2 = m.x[2] * m.x[2] + m.x[3] * m.x[3];
                f.energy_j = fin64((0.75 * (m.lsgm * is2 + psir2 / m.lm.max(1e-12))).max(0.0));
                f.copper_loss_w = fin64(m.p_cu);
            }
            _ => {}
        }

        (f, bh_sample)
    }

    /// Appends one operating-point sample at time / sweep coordinate `t` (and optional frequency `freq`).
    pub fn sample(&mut self, rt: &Runtime, t: f64, freq: Option<f64>) {
        for dev in &mut self.devices {
            let Some(e) = rt
                .circuit
                .elems
                .get(dev.elem_idx)
                .filter(|e| e.comp == dev.viz.comp)
                .or_else(|| rt.circuit.elems.iter().find(|e| e.comp == dev.viz.comp))
            else {
                continue;
            };
            let (frame, bh_sample) = Self::read_device_frame(rt, e, t, freq);
            dev.viz.frames.push(frame);
            if let (Some(ci), Some((h, b))) = (dev.core_idx, bh_sample)
                && let Some(core) = self.cores.get_mut(ci)
            {
                core.push_sample(t, h, b);
            }
        }
    }

    /// Halves stored device frames and core B-H operating histories (keeping even indices plus the
    /// final frame) whenever their length exceeds `max_frames`.
    pub fn downsample(&mut self, max_frames: usize) {
        for dev in &mut self.devices {
            downsample_keep_last(&mut dev.viz.frames, max_frames);
        }
        for core in &mut self.cores {
            downsample_keep_last(&mut core.history, max_frames);
        }
    }

    /// Builds a lightweight single-frame [`crate::mag::viz::MagViz`] snapshot of the current state
    /// of all tracked devices (including `anchor_3d`) for live real-time 3D overlay rendering.
    pub fn snapshot_latest(&self, rt: &Runtime, t: f64) -> Option<crate::mag::viz::MagViz> {
        if self.devices.is_empty() {
            return None;
        }
        let mut devices = Vec::with_capacity(self.devices.len());
        let mut cores = Vec::new();
        for dev in &self.devices {
            let Some(e) = rt
                .circuit
                .elems
                .get(dev.elem_idx)
                .filter(|e| e.comp == dev.viz.comp)
                .or_else(|| rt.circuit.elems.iter().find(|e| e.comp == dev.viz.comp))
            else {
                continue;
            };
            let (frame, bh_sample) = Self::read_device_frame(rt, e, t, None);
            devices.push(crate::mag::viz::MagDeviceViz {
                comp: dev.viz.comp.clone(),
                kind: dev.viz.kind.clone(),
                dedicated: dev.viz.dedicated,
                anchor_3d: dev.viz.anchor_3d.clone(),
                frames: vec![frame],
            });
            if let (Some(ci), Some((h, b))) = (dev.core_idx, bh_sample)
                && let Some(core) = self.cores.get(ci)
            {
                let mut c = crate::mag::viz::CoreBhViz {
                    comp: core.comp.clone(),
                    curve: core.curve.clone(),
                    history: Vec::with_capacity(1),
                };
                c.push_sample(t, h, b);
                cores.push(c);
            }
        }
        if devices.is_empty() && cores.is_empty() {
            None
        } else {
            Some(crate::mag::viz::MagViz { cores, devices, ..Default::default() })
        }
    }

    /// Finalizes recorded device histories and core B-H trajectories into a [`crate::mag::viz::MagViz`].
    pub fn finish(self) -> Option<crate::mag::viz::MagViz> {
        let devices: Vec<crate::mag::viz::MagDeviceViz> =
            self.devices.into_iter().map(|d| d.viz).filter(|d| !d.frames.is_empty()).collect();
        let cores: Vec<crate::mag::viz::CoreBhViz> = self.cores.into_iter().filter(|c| !c.history.is_empty()).collect();
        if devices.is_empty() && cores.is_empty() {
            None
        } else {
            Some(crate::mag::viz::MagViz { cores, devices, ..Default::default() })
        }
    }
}

/// Appends single-point sweep frames from `step` into the multi-frame `MagViz` accumulator `acc`.
fn append_mag_viz_frame(acc: &mut Option<crate::mag::viz::MagViz>, step: Option<crate::mag::viz::MagViz>) {
    let Some(s) = step else { return };
    let Some(a) = acc.as_mut() else {
        *acc = Some(s);
        return;
    };
    for sd in s.domains {
        if let Some(ad) = a.domains.iter_mut().find(|d| d.comp == sd.comp) {
            ad.frames.extend(sd.frames);
        } else {
            a.domains.push(sd);
        }
    }
    for sc in s.cores {
        if let Some(ac) = a.cores.iter_mut().find(|c| c.comp == sc.comp) {
            ac.history.extend(sc.history);
        } else {
            a.cores.push(sc);
        }
    }
    for si in s.islands {
        if let Some(ai) = a.islands.iter_mut().find(|isl| isl.name == si.name) {
            ai.frames.extend(si.frames);
        } else {
            a.islands.push(si);
        }
    }
    if a.layout.is_none() {
        a.layout = s.layout;
    }
    for sdev in s.devices {
        if let Some(adev) = a.devices.iter_mut().find(|d| d.comp == sdev.comp) {
            adev.frames.extend(sdev.frames);
        } else {
            a.devices.push(sdev);
        }
    }
}

/// Appends single-point sweep frames from `step` into the multi-frame `Mag3dViz` accumulator `acc`.
fn append_mag3d_viz_frame(acc: &mut Option<crate::mag::viz::Mag3dViz>, step: Option<crate::mag::viz::Mag3dViz>) {
    let Some(s) = step else { return };
    let Some(a) = acc.as_mut() else {
        *acc = Some(s);
        return;
    };
    for sd in s.domains {
        if let Some(ad) = a.domains.iter_mut().find(|d| d.comp == sd.comp) {
            ad.frames.extend(sd.frames);
        } else {
            a.domains.push(sd);
        }
    }
}

/// Runs a DC Sweep parametric study (`StudyKind::DcSweep`), supporting single-variable DC sweeps
/// and nested 2-variable parametric family sweeps across sources or component attributes.
pub fn run_dc_sweep(
    project: &Project,
    case: usize,
    res: &mut crate::run::CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    kpi_only: bool,
    say: &mut dyn FnMut(String),
) -> Result<(), String> {
    let ds = &project.study.dc_sweep;
    if ds.primary_comp.trim().is_empty() {
        return Err("DC Sweep: primary sweep component is empty".into());
    }
    let n1 = ds.steps.max(2);
    let make_grid = |start: f64, stop: f64, n: usize, log: bool| -> Result<Vec<f64>, String> {
        if !start.is_finite() || !stop.is_finite() {
            return Err("DC Sweep: sweep bounds must be finite".into());
        }
        if log {
            if start <= 0.0 || stop <= 0.0 {
                return Err("DC Sweep: log-spaced sweep bounds must be positive".into());
            }
            let (la, lb) = (start.ln(), stop.ln());
            Ok((0..n).map(|i| (la + (lb - la) * (i as f64) / ((n - 1).max(1) as f64)).exp()).collect())
        } else {
            Ok((0..n).map(|i| start + (stop - start) * (i as f64) / ((n - 1).max(1) as f64)).collect())
        }
    };
    let x_vals = make_grid(ds.start, ds.stop, n1, ds.log)?;
    let has_outer = ds.secondary_enabled && !ds.secondary_comp.trim().is_empty() && !ds.secondary_values.is_empty();
    let y_vals: Vec<f64> = if has_outer { ds.secondary_values.clone() } else { vec![0.0] };

    let apply_val = |proj: &mut Project, comp_name: &str, attr: &str, val: f64| -> Result<(String, String), String> {
        let comp = proj
            .components
            .iter_mut()
            .find(|c| c.name == comp_name)
            .ok_or_else(|| format!("DC Sweep: component '{comp_name}' not found"))?;
        let key = if attr.trim().is_empty() {
            match comp.kind.as_str() {
                "el_vsource" | "el_isource" => {
                    comp.params.insert("wave".into(), Value::Choice("DC".into()));
                    "dc".to_string()
                }
                "mag_mmf" => {
                    comp.params.insert("mode".into(), Value::Choice("Imposed MMF".into()));
                    "mmf".to_string()
                }
                "mag_winding" => "i_src".to_string(),
                _ => {
                    return Err(format!(
                        "DC Sweep: specify parameter 'attr' for component '{comp_name}' ({})",
                        comp.kind
                    ));
                }
            }
        } else {
            let k = attr.trim();
            if matches!(comp.kind.as_str(), "el_vsource" | "el_isource") && k == "dc" {
                comp.params.insert("wave".into(), Value::Choice("DC".into()));
            } else if comp.kind == "mag_mmf" && k == "mmf" {
                comp.params.insert("mode".into(), Value::Choice("Imposed MMF".into()));
            } else if comp.kind == "mag_mmf" && k == "i_src" {
                comp.params.insert("mode".into(), Value::Choice("Electrical winding".into()));
            }
            k.to_string()
        };
        let pdef = library::def(&comp.kind).and_then(|d| d.param(&key));
        let is_func = matches!(pdef.map(|p| &p.kind), Some(library::ParamKind::Func(_, _)));
        let unit = pdef
            .map(|p| match p.kind {
                library::ParamKind::Num(u) | library::ParamKind::Vec3(u) | library::ParamKind::Func(_, u) => {
                    u.to_string()
                }
                _ => String::new(),
            })
            .unwrap_or_else(|| match comp.kind.as_str() {
                "el_vsource" => "V".into(),
                "el_isource" | "mag_winding" => "A".into(),
                "mag_mmf" => "A·turns".into(),
                _ => String::new(),
            });
        if is_func {
            comp.params.insert(key.clone(), Value::Func(FnSpec::Const { v: val }));
        } else {
            comp.params.insert(key.clone(), Value::Num(val));
        }
        Ok((key, unit))
    };

    let mut preview_proj = project.clone();
    let (key1, x_unit) = apply_val(&mut preview_proj, ds.primary_comp.trim(), ds.primary_attr.trim(), x_vals[0])?;
    let x_label = if ds.primary_attr.trim().is_empty() {
        ds.primary_comp.trim().to_string()
    } else {
        format!("{}.{}", ds.primary_comp.trim(), key1)
    };
    let (key2, unit2) = if has_outer {
        apply_val(&mut preview_proj, ds.secondary_comp.trim(), ds.secondary_attr.trim(), y_vals[0])?
    } else {
        (String::new(), String::new())
    };
    let fast_source1 = preview_proj
        .components
        .iter()
        .find(|c| c.name == ds.primary_comp.trim())
        .is_some_and(|c| matches!(c.kind.as_str(), "el_vsource" | "el_isource") && key1 == "dc");

    let total = x_vals.len() * y_vals.len();
    let mut done = 0usize;
    let mut x_unit_final = x_unit;

    for (j, &v2) in y_vals.iter().enumerate() {
        let mut proj_outer = project.clone();
        proj_outer.study.kind = crate::model::StudyKind::Static;
        if has_outer {
            apply_val(&mut proj_outer, ds.secondary_comp.trim(), &key2, v2)?;
        }

        let mut fast_built: Option<Built> = if fast_source1 {
            let (_, xu) = apply_val(&mut proj_outer, ds.primary_comp.trim(), &key1, x_vals[0])?;
            x_unit_final = xu;
            Some(crate::assemble::assemble(&proj_outer, case)?)
        } else {
            None
        };

        let mut ch_meta: Vec<(String, String, String)> = Vec::new();
        let mut ch_series: Vec<Vec<f64>> = Vec::new();
        let mut mag_ch_meta: Vec<(String, String, String, usize)> = Vec::new();
        let mut mag_ch_series: Vec<Vec<f64>> = Vec::new();
        let mut rec: Option<super::viz::Recorder> = None;
        let mut mag_rec: Option<CircuitMagRecorder> = None;
        let mut dc_mag: Option<crate::mag::viz::MagViz> = None;
        let mut dc_mag_3d: Option<crate::mag::viz::Mag3dViz> = None;

        for (i, &v1) in x_vals.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::run::STOPPED.into());
            }
            let mut b = if let Some(mut fb) = fast_built.take() {
                if let Some(rt) = fb.circuit_mut() {
                    for e in &mut rt.circuit.elems {
                        if e.comp == ds.primary_comp.trim() {
                            match &mut e.kind {
                                Kind::V(s) | Kind::I(s) => {
                                    s.wave = Waveform::Dc(v1);
                                    s.last = v1;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                fb
            } else {
                let mut proj_i = proj_outer.clone();
                let (_, xu) = apply_val(&mut proj_i, ds.primary_comp.trim(), &key1, v1)?;
                x_unit_final = xu;
                crate::assemble::assemble(&proj_i, case)?
            };

            b.do_static(project.study.static_nonlinear)?;
            if let Some(rt) = b.circuit_mut() {
                rt.circuit.collect();
                if i == 0 {
                    ch_meta = rt.circuit.labels.clone();
                    ch_series = vec![Vec::with_capacity(x_vals.len()); ch_meta.len()];
                }
                for (k, v) in rt.circuit.out.iter().enumerate() {
                    if k < ch_series.len() {
                        ch_series[k].push(*v);
                    }
                }
                if !kpi_only && j == 0 {
                    let r = rec.get_or_insert_with(|| super::viz::Recorder::new(&proj_outer, rt, case));
                    r.sample_at(rt, Some(v1));
                    let mr = mag_rec.get_or_insert_with(|| CircuitMagRecorder::new(&proj_outer, rt, case));
                    mr.sample(rt, v1, None);
                }
            }
            if let Some(m) = b.domains.get_mut_typed::<crate::mag::link::MagRuntime>() {
                if i == 0 {
                    mag_ch_meta = b
                        .channels
                        .iter()
                        .filter_map(|ch| match ch.probe {
                            Probe::Mag(idx) => Some((ch.comp.clone(), ch.name.clone(), ch.unit.clone(), idx)),
                            _ => None,
                        })
                        .collect();
                    mag_ch_series = vec![Vec::with_capacity(x_vals.len()); mag_ch_meta.len()];
                }
                for (k, &(_, _, _, idx)) in mag_ch_meta.iter().enumerate() {
                    if let Some(v) = m.out.get(idx).copied() {
                        mag_ch_series[k].push(v);
                    }
                }
                if !kpi_only && j == 0 {
                    m.collect_viz_frame(v1);
                    if !fast_source1 {
                        let (mv_i, mv3_i) = m.finish_viz();
                        append_mag_viz_frame(&mut dc_mag, mv_i);
                        append_mag3d_viz_frame(&mut dc_mag_3d, mv3_i);
                    }
                }
            }
            if fast_source1 {
                fast_built = Some(b);
            }
            done += 1;
            progress(done as f32 / total.max(1) as f32);
        }

        if let Some(r) = rec.take() {
            let mut viz = r.finish();
            viz.sweep_name = x_label.clone();
            viz.sweep_unit = x_unit_final.clone();
            if has_outer {
                viz.sweep_secondary = if unit2.is_empty() {
                    format!("{} = {}", ds.secondary_comp.trim(), crate::model::fmt_num(v2))
                } else {
                    format!("{} = {} {}", ds.secondary_comp.trim(), crate::model::fmt_num(v2), unit2)
                };
            }
            res.circ = Some(viz);
        }

        if !kpi_only && j == 0 {
            if fast_source1 && let Some((mv, mv3)) = fast_built.as_ref().and_then(|fb| fb.mag()).map(|m| m.finish_viz())
            {
                dc_mag = mv;
                dc_mag_3d = mv3;
            }
            let circ_mag = mag_rec.take().and_then(|mr| mr.finish());
            let mut merged_mag = crate::mag::viz::merge_mag_viz(dc_mag, circ_mag);
            if let Some(mv) = merged_mag.as_mut() {
                if mv.layout.is_none() && !mv.islands.is_empty() {
                    mv.layout = crate::mag::viz::build_mag_net_layout(&proj_outer);
                }
                mv.sweep_name = x_label.clone();
                mv.sweep_unit = x_unit_final.clone();
            }
            res.mag = merged_mag;
            if let Some(mv3) = dc_mag_3d.as_mut() {
                mv3.sweep_name = x_label.clone();
                mv3.sweep_unit = x_unit_final.clone();
            }
            res.mag_3d = dc_mag_3d;
        }

        let suffix = if has_outer {
            format!(" ({}={} {})", ds.secondary_comp.trim(), crate::model::fmt_num(v2), unit2)
        } else {
            String::new()
        };
        for ((comp, ch_name, unit), vals) in ch_meta.into_iter().zip(ch_series) {
            if vals.len() != x_vals.len() {
                continue;
            }
            let name = if suffix.is_empty() { ch_name } else { format!("{ch_name}{suffix}") };
            res.curves.push(crate::run::Curve {
                comp,
                name,
                x_name: x_label.clone(),
                x_unit: x_unit_final.clone(),
                unit,
                x: x_vals.clone(),
                y: vals,
                log_x: ds.log,
                log_y: false,
                domain: crate::run::CurveDomain::Circuit,
            });
        }
        for ((comp, ch_name, unit, _), vals) in mag_ch_meta.into_iter().zip(mag_ch_series) {
            if vals.len() != x_vals.len() {
                continue;
            }
            let name = if suffix.is_empty() { ch_name } else { format!("{ch_name}{suffix}") };
            res.curves.push(crate::run::Curve {
                comp,
                name,
                x_name: x_label.clone(),
                x_unit: x_unit_final.clone(),
                unit,
                x: x_vals.clone(),
                y: vals,
                log_x: ds.log,
                log_y: false,
                domain: crate::run::CurveDomain::Circuit,
            });
        }
    }

    say(format!("DC Sweep '{}': {} curves × {} points", x_label, res.curves.len(), x_vals.len()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    type Key = (u32, String);

    /// Former node builder: one union-find over the electrical and the signal interfaces, ground roots to node 0.
    #[allow(clippy::type_complexity)]
    fn legacy_nets(
        project: &Project,
    ) -> (HashMap<Key, usize>, usize, HashMap<Key, usize>, Vec<Vec<Key>>, HashMap<usize, usize>) {
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                r = p[r];
            }
            let mut j = i;
            while p[j] != r {
                let n = p[j];
                p[j] = r;
                j = n;
            }
            r
        }
        let mut keys: Vec<(u32, String, Domain)> = vec![];
        for c in project.components.iter().filter(|c| {
            crate::circuit::is_circuit(&c.kind)
                || c.kind == "voltage_bc"
                || crate::mag::is_magnetic(&c.kind)
                || crate::electrochem::comps::is_live_circuit_echem(project, c)
        }) {
            for pt in library::interfaces_of(c) {
                if matches!(pt.domain, Domain::Electric | Domain::Signal) {
                    keys.push((c.id, pt.name.clone(), pt.domain));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> =
            keys.iter().enumerate().map(|(i, k)| ((k.0, k.1.clone()), i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&a), Some(&b)) =
                (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
                && keys[a].2 == keys[b].2
            {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
        let mut ground_roots = vec![];
        for (i, k) in keys.iter().enumerate() {
            if k.2 == Domain::Electric && project.comp(k.0).map(|c| c.kind == "el_ground").unwrap_or(false) {
                ground_roots.push(find(&mut parent, i));
            }
        }
        let mut node_of_root: HashMap<usize, usize> = HashMap::new();
        for r in &ground_roots {
            node_of_root.insert(*r, 0);
        }
        let mut next = 1;
        let mut node = HashMap::new();
        let mut pins: HashMap<usize, usize> = HashMap::new();
        let mut sig_root: HashMap<usize, usize> = HashMap::new();
        let mut sig_of = HashMap::new();
        let mut sig_members: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            match k.2 {
                Domain::Electric => {
                    let n = *node_of_root.entry(r).or_insert_with(|| {
                        next += 1;
                        next - 1
                    });
                    node.insert((k.0, k.1.clone()), n);
                    *pins.entry(n).or_default() += 1;
                }
                _ => {
                    let s = *sig_root.entry(r).or_insert_with(|| {
                        sig_members.push(vec![]);
                        sig_members.len() - 1
                    });
                    sig_members[s].push((k.0, k.1.clone()));
                    sig_of.insert((k.0, k.1.clone()), s);
                }
            }
        }
        (node, next, sig_of, sig_members, pins)
    }

    /// Resistors, sources, grounds (zero, one or several), controllers with signal interfaces and wires between
    /// every kind of interface: duplicate, reversed and self connections, isolated parts, electrical to signal.
    fn random_circuit_project(seed: u64) -> Project {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n
        };
        let mut p = Project::default();
        let mut ends: Vec<(u32, String)> = vec![];
        for i in 0..2 + next(10) {
            let kind = ["el_resistor", "el_resistor", "el_vsource", "el_ground", "el_foc", "th_mass"][next(6)];
            let id = p.add(kind, [100.0 * i as f32, 0.0]);
            for pt in library::interfaces_of(p.comp(id).unwrap()) {
                ends.push((id, pt.name.clone()));
            }
        }
        for _ in 0..next(20) {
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
    fn circuit_nets_match_the_former_builder_on_generated_graphs() {
        let mut with_ground = 0;
        for seed in 0..400u64 {
            let p = random_circuit_project(seed);
            let (node, n_nodes, sig_of, sig_members, pins) = legacy_nets(&p);
            let nets = Nets::new(&p);
            assert_eq!(nets.node, node, "seed {seed}");
            assert_eq!(nets.n_nodes, n_nodes, "seed {seed}");
            assert_eq!(nets.sig_of, sig_of, "seed {seed}");
            assert_eq!(nets.sig_members, sig_members, "seed {seed}");
            assert_eq!(nets.pins, pins, "seed {seed}");
            if node.values().any(|&n| n == 0) {
                with_ground += 1;
            }
        }
        assert!(with_ground > 50, "the generator should produce grounded circuits ({with_ground})");
    }
}

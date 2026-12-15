//! Control blocks spanning the physics domains (`ctl_*` components): a PID controller that measures any
//! result channel of the model ('Component | channel') and drives an input attribute of another
//! component (a heat source, a pump speed, a convection coefficient, a voltage or current source, a drive reference,
//! a compressor speed, an expansion valve or gas valve opening, the set-point of a Chrono motor or shaft torque).
//!
//! Sampled-data control, one exchange per Run Setup step: at the start of a step the controller samples
//! the measured channel (the state at the end of the previous step), computes its output and imposes it on
//! the target, which holds it over the step (and up to the next sampling instant). The controllers are sampled
//! in dependency order: one that measures a channel of another controller (a cascade, e.g. 'Outer | output') comes
//! after it and sees its output of the same instant. A first sample is taken at t = 0 before the initial result frame.
//!
//! Control law at a sample k (time t_k, h = t_k − t_(k−1), the actual time between samples), with
//! e = s·(r − y), s = +1 (direct) or −1 (reverse):
//!   I_k   = I_(k−1) + K_i·e_(k−1)·h                    (the error held over the interval just ended, i.e. the exact
//!                                                       integral of a zero-order-hold error; no integral at the first sample)
//!   dy_k  = (y_k − y_(k−1))/h, filtered when τ_f > 0:  dyf_k = a·dyf_(k−1) + (1 − a)·dy_k,  a = exp(−h/τ_f)
//!   v_k   = bias + K_p·e_k + I_k − s·K_d·dyf_k         (the unclamped demand)
//!   u_k   = clamp(v_k, u_min, u_max)                   (or the 'off value' while the cut-off is active, see below)
//! The derivative acts on the measurement (no kick at set-point steps) with a backward difference over the actual
//! sample interval, so K_i and K_d keep their meaning for any step; the proportional term uses the set-point at the
//! sampling instant. The integral stops while the output sits at a limit and the error pushes it further out.
//!
//! Switch-off below the minimum ('below_min' = "Switch off"): a variable-speed machine cannot run slower than its
//! minimum speed, it stops when the demand falls below what the minimum delivers and restarts when it recovers.
//! A two-state machine on the unclamped demand v with hysteresis and optional minimum on / off times:
//!   ON  → OFF  when v < u_min − m_off  and  t − t_sw ≥ T_on,min
//!   OFF → ON   when v ≥ u_min + m_on   and  t − t_sw ≥ T_off,min       (t_sw: instant of the last change)
//! While OFF the output is exactly the off value (below u_min). The integral is not reset at a restart (the PI law
//! output v is continuous across it; the output jumps only from the off value to max(u_min, v) with v ≈ u_min + m_on,
//! i.e. exactly u_min for m_on = 0). The clamp anti-windup is applied against the switch-off level u_min − m_off
//! (also when 'Anti-windup' is off): while the demand is below it the integral cannot wind down (not while OFF, not
//! while a minimum on time holds the machine running with a demand below the switch-off level), but it keeps integrating
//! while the error calls for more output, so the demand can climb through u_min + m_on and restart the machine even
//! with K_p = 0. Inside the hysteresis band [u_min − m_off, u_min + m_on] it integrates in both directions: in a limit
//! cycle I returns to the same value after a period, hence the integral of the error over a cycle is zero (the plant
//! oscillates around the set-point), whereas a clamp at u_min itself would freeze I at its highest value and leave
//! the room permanently below the set-point. While the demand is within the band I = v − bias − K_p·e stays within
//! the band widened by K_p times the error swing. The initial state at the first sample is ON unless v < u_min − m_off;
//! the timers count from t = 0.

use crate::assemble::{eval_probe, Built, Ctx, EvalCache, Probe, P};
use crate::library::{boolean, choice, func, num, text, Cat, CompDef, Dim, ParamDef};
use crate::model::{FnSpec, Project};
use crate::validate::Issue;

/// Whether `kind` is a control block.
pub fn is_control(kind: &str) -> bool {
    kind.starts_with("ctl_")
}

/// Input attributes a controller may drive: (component kind, attribute, description).
pub const TARGETS: &[(&str, &str, &str)] = &[
    ("th_heat_source", "P", "heat flow [W]"),
    ("th_flow", "speed", "pump speed fraction [-]"),
    ("th_temperature", "T", "temperature [K]"),
    ("el_vsource", "dc", "DC voltage [V]"),
    ("el_isource", "dc", "DC current [A]"),
    ("el_dac", "sig_in", "DAC normalized input word [-] (0..1)"),
    ("th_convection", "h", "heat transfer coefficient h [W/(m²·K)] (convection between lumped nodes; e.g. fan speed)"),
    ("ref_compressor", "rpm", "compressor speed [rpm] (drive 'Speed over time')"),
    ("ref_valve", "opening", "expansion valve opening [fraction of the design flow area, 0–5] (dynamic loop, thermostatic or high-pressure valve)"),
    ("hyd_pump", "speed", "pump speed [rpm] (drive 'Speed over time')"),
    ("hyd_valve_2way", "position", "valve opening [-] (0 closed, 1 open)"),
    ("hyd_valve_3way", "position", "mixing / diverting valve stem position [-] (0 path common-a, 1 path common-b)"),
    ("hyd_valve_4way", "position", "spool position [-] (-1 to 1)"),
    ("hyd_hx", "air_flow", "radiator air mass flow [kg/s] (air-side heat exchanger)"),
    ("hyd_ambient", "p", "liquid reservoir pressure [bar] (absolute)"),
    ("hyd_ambient", "T", "liquid inflow temperature [K]"),
    ("gas_orifice", "open", "opening fraction [-] (0–1)"),
    ("gas_valve", "f", "opening fraction [-] (0–1; 'Opening from' = Time function)"),
    ("gas_throttle", "pos", "throttle position [%] ('Position from' = Position over time)"),
    ("el_foc", "ref", "FOC reference: speed [rpm] or torque [N·m] by its control mode"),
    ("el_dc_ctrl", "ref", "DC drive speed reference [rpm]"),
    ("el_vhz", "f_ref", "V/Hz stator frequency reference [Hz]"),
    ("motor_rot", "fn", "rotary motor set-point: speed [rad/s] ('Speed' control) or torque [N·m] ('Torque' control); positive about the motor axis"),
    ("motor_lin", "fn", "linear actuator set-point: speed [m/s] ('Speed' control) or force [N] ('Force' control); positive along the actuator axis"),
    ("motor_speed", "speed", "shaft speed motor: relative speed output − stator [rad/s]"),
    ("torque_source", "torque", "shaft torque source: torque on the output shaft against the stator [N·m]"),
    ("applied_torque", "torque", "torque applied to a single shaft [N·m]"),
    ("mag_mmf", "i_src", "0D magnetics winding current [A] (when p/n open)"),
    ("mag_mmf", "mmf", "0D magnetics imposed MMF [A·turns]"),
    ("mag_winding", "i_src", "FE winding current [A] (when p/n open)"),
    ("spatial_tendon", "payout", "active winch reel-in payout [m] (positive shortens rest length)"),
];

pub const ACTIONS: &[&str] = &["Direct (more output raises the measurement)", "Reverse (more output lowers the measurement)"];

/// What the controller does when the demand falls below the output minimum.
pub const BELOW_MIN: &[&str] = &["Hold minimum", "Switch off"];

fn params() -> Vec<ParamDef> {
    vec![
        text("meas", "Measured channel", "Signals", "").help("Output channel of the model as 'Component | channel', as listed in the Plots tab (e.g. 'Cabin | temperature'); the part after '|' may be shortened as long as it is unique."),
        func("sp", "Setpoint", "Signals", "t [s]", "unit of the channel", FnSpec::Const { v: 293.15 }).help("Target value r(t) of the measured channel as a function of time t [s], in the same units as the measured channel."),
        text("target", "Driven input", "Signals", "").help("Input driven by the output, as 'Component | attribute': a Heat Flow Source 'P' (W), a Coolant Flow 'speed' (fraction of full speed), a Fixed Temperature 'T' (K), a Convection 'h' (W/(m²·K), between lumped nodes), a Voltage or Current Source 'dc' (V / A; the source becomes a DC source with that value), a Refrigerant Compressor 'rpm' (drive 'Speed over time'; its start-up time constant still applies, the output limits set the speed range), an Expansion Valve 'opening' (fraction of the design flow area; replaces the valve's own controller), a gas Orifice 'open', Valve 'f' or Throttle 'pos', the reference of a FOC / DC Drive / V/Hz Controller ('ref' / 'f_ref'), the set-point 'fn' of a Rotary Motor or Linear Actuator in Speed, Torque or Force control (not Angle / Position), the 'speed' of a Speed Motor or the 'torque' of a Torque Source / Applied Torque. All of these are listed in the component notes."),
        choice("action", "Action", "Signals", ACTIONS, ACTIONS[0]).help("Direct: the error is setpoint − measurement (a heater raising a temperature). Reverse: measurement − setpoint (a cooler or fan lowering it)."),
        num("kp", "Proportional gain K_p", "Gains", "output/unit", 1.0).help("Proportional gain multiplying the control error e = ±(r − y) [driven-input units per measured-channel unit]. Larger values speed up response but can cause overshoot or oscillation."),
        num("ki", "Integral gain K_i", "Gains", "output/(unit·s)", 0.0).help("K_p / T_i. Zero: no integral action."),
        num("kd", "Derivative gain K_d", "Gains", "output·s/unit", 0.0).help("K_p·T_d, acting on the measurement (no derivative kick on setpoint steps): −K_d·dy/dt for direct action, +K_d·dy/dt for reverse action, dy/dt from the last two samples. Raw difference quotient unless the filter below is set: a noisy measurement needs a filter time constant of a few steps."),
        num("kd_tau", "Derivative filter time constant", "Gains", "s", 0.0).help("First-order low-pass on the derivative of the measurement, exp(−h/τ) per sample of length h. 0: no filter."),
        num("bias", "Output bias", "Gains", "output", 0.0).help("Constant added to the output (feed-forward / operating point)."),
        num("u_min", "Output minimum", "Limits", "output", 0.0).help("Lower saturation limit on the controller output u [driven-input units]. When 'Below the output minimum' is Switch off, this acts as the minimum running level above the off value."),
        num("u_max", "Output maximum", "Limits", "output", 1e9).help("Upper saturation limit on the controller output u [driven-input units]. Must be at least u_min."),
        boolean("antiwindup", "Anti-windup (stop integrating at the limits)", "Limits", true).help("Clamping anti-windup: freezes integral accumulation whenever the output is saturated at u_min or u_max and the error pushes it further into saturation."),
        choice("below_min", "Below the output minimum", "Limits", BELOW_MIN, BELOW_MIN[0]).help("Hold minimum: the output never drops below u_min (a variable-speed machine keeps running at its minimum speed). Switch off: when the demand (unclamped controller output) falls below u_min − switch-off margin the output is set to the off value; it restarts when the demand has recovered to u_min + restart margin and the minimum off time has passed, like an inverter compressor, pump or fan drive that cannot run below its minimum speed. Needs an output minimum above the off value."),
        num("off_value", "Output while switched off", "Limits", "output", 0.0).when("below_min", &["Switch off"]).help("Exact output while the controller is switched off (0: compressor stopped, pump off). Must be below the output minimum."),
        num("off_margin", "Switch-off margin below u_min", "Limits", "output", 0.0).when("below_min", &["Switch off"]).help("Switches off when the demand is below u_min − margin. Together with the restart margin it is the hysteresis band: (switch-off margin + restart margin) / K_p in units of the error. With 0 for both and no minimum times the machine may switch at every sample."),
        num("on_margin", "Restart margin above u_min", "Limits", "output", 0.0).when("below_min", &["Switch off"]).help("Restarts when the demand has risen to u_min + margin. 0: restart exactly when the minimum output is what the loop demands (the output then starts at u_min)."),
        num("min_off", "Minimum off time", "Limits", "s", 0.0).when("below_min", &["Switch off"]).help("A stopped machine is not restarted before this time has passed (compressor anti-short-cycle timer, typically 180 s). 0: no restriction. Counted in samples: rounded up to the sampling time."),
        num("min_on", "Minimum on time", "Limits", "s", 0.0).when("below_min", &["Switch off"]).help("A running machine is not stopped before this time has passed (typically 60 s for a compressor). 0: no restriction; the machine then runs at the minimum output in the meantime."),
        num("ts", "Sampling time (0: every Run Setup step)", "Timing", "s", 0.0).help("Discrete controller sampling period T_s [s] (zero-order hold between samples). Set 0 to sample at every Run Setup step; choose T_s well below the closed-loop time constants."),
    ]
}

pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: "ctl_pid",
        name: "PID Controller",
        dim: Dim::D0,
        cat: Cat::Electric,
        also: &[Dim::D3],
        icon: "PID",
        chrono: "Control block: sampled PID law u = bias + K_p·e + K_i·∫e dt − K_d·dy/dt with output limits, anti-windup and optional switch-off below the minimum output",
        description: "PID controller across physics domains: it measures any result channel of the model ('Component | channel', e.g. a Thermal Mass temperature, a battery temperature, a circuit voltage), compares it with a setpoint function of time and drives an input of another component: a Heat Flow Source, a Coolant Flow pump speed, a Fixed Temperature, a Convection film coefficient (fan speed), a Voltage or Current Source, a drive controller reference (FOC, DC drive, V/Hz), the speed of a Refrigerant Compressor, the opening of an Expansion Valve (superheat control), a gas Orifice / Valve / Throttle opening, or the set-point of a Chrono motor (Rotary Motor or Linear Actuator in speed / torque / force control, Speed Motor, Torque Source, Applied Torque). The control law is u = bias + K_p·e + K_i·∫e dt − K_d·dy/dt, limited to [u_min, u_max]; with anti-windup the integral stops while the output sits at a limit and the error pushes it further out. Sampled once per Run Setup step (or every 'Sampling time'): it reads the state at the start of the step and holds its output over it, so choose a step well below the closed-loop time constants. 'Below the output minimum' = Switch off models a machine that cannot run below a minimum speed (inverter compressor, pump or fan drive): the output drops to the off value when the demand falls below u_min minus a margin and the machine restarts at u_min when the demand has recovered (hysteresis, optional minimum on and off times). Channels: setpoint, measurement, error, output, integral term, enabled (1 running, 0 switched off).",
        interfaces: vec![],
        params: params(),
    }]
}

pub fn notes(kind: &str) -> &'static str {
    if !is_control(kind) {
        return "";
    }
    "Control blocks have no interfaces: they name the measured channel and the driven input in their attributes. The measured channel is any channel of the Plots tab; the driven input is 'Component | attribute' of one of: Heat Flow Source | P [W], Coolant Flow | speed [fraction], Fixed Temperature | T [K], Convection | h [W/(m²·K)] (between lumped nodes; not on an FE surface), Voltage Source | dc [V], Current Source | dc [A], FOC Controller | ref [rpm or N·m], DC Drive Controller | ref [rpm], V/Hz Controller | f_ref [Hz], Refrigerant Compressor | rpm (drive 'Speed over time'), Expansion Valve | opening [fraction of the design flow area, 0–5; thermostatic or high-pressure valve of a dynamic loop; the valve then follows the command instead of its own controller], Orifice / Throttle | open [0–1], Valve | f [0–1] (Opening from = Time function), Throttle Body | pos [%] (Position over time), Pump | speed [rpm], 2-way / 3-way Valve | position [0–1], 4-way Spool Valve | position [−1…1], Heat Exchanger | air_flow [kg/s], Ambient / Source | p [bar] or T [K], Rotary Motor | fn (Speed control [rad/s] or Torque control [N·m], positive about the motor axis), Linear Actuator | fn (Speed [m/s] or Force [N] control, positive along the axis), Speed Motor | speed [rad/s], Torque Source | torque [N·m], Applied Torque | torque [N·m]. Output limits and anti-windup apply to every target: the output is clamped to [u_min, u_max] and the integral stops while it sits at a limit; with 'Below the output minimum' = Switch off the output drops to the off value (default 0) when the demand falls below u_min − margin and returns when it has recovered to u_min + margin (hysteresis, minimum on / off times). Angle / Position control of a motor cannot be driven (the set-point is a trajectory). The controller and the driven component exchange once per Run Setup step (one step of delay), like the other co-simulated solvers; a motor set-point is held over the step."
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tgt {
    /// heat flow, coolant speed, fixed temperature or convection coefficient of the thermal network
    Thermal,
    /// DC voltage / current source of the circuit
    Source,
    /// reference of a drive controller of the circuit
    Drive,
    Compressor,
    /// opening of an expansion valve
    Valve,
    /// pump speed, valve position, radiator air flow or boundary of a liquid line
    Hyd,
    /// opening of a gas flow element
    Gas,
    /// set-point function of a Chrono motor or shaft torque
    Chrono,
    /// magnetics winding / MMF source
    Magnetic,
    /// active winch payout of a spatial_tendon
    Tendon,
    None,
}

#[derive(Clone, Debug)]
struct Pid {
    comp: String,
    meas: String,
    ch: Option<usize>,
    sp: FnSpec,
    target: String,
    target_comp: String,
    target_key: String,
    tgt: Tgt,
    /// set-point function driven in Chrono (Tgt::Chrono)
    fid: i32,
    sign: f64,
    kp: f64,
    ki: f64,
    kd: f64,
    bias: f64,
    lo: f64,
    hi: f64,
    aw: bool,
    ts: f64,
    next: f64,
    integ: f64,
    y_prev: Option<f64>,
    t_prev: f64,
    u: f64,
    e: f64,
    y: f64,
    r: f64,
    /// derivative filter time constant [s] (0: none) and the filtered derivative of the measurement
    kd_tau: f64,
    dyf: f64,
    /// switch-off below the minimum output: enabled, output while off, switch-off / restart margins, minimum
    /// off / on times
    cut: bool,
    /// last unclamped demand
    v: f64,
    off_val: f64,
    m_off: f64,
    m_on: f64,
    t_min_off: f64,
    t_min_on: f64,
    /// running (1) or switched off (0); instant of the last change; the one-time warning about a non-finite sample
    on: bool,
    t_sw: f64,
    warned: bool,
    /// settable functions of the channels: setpoint, measurement, error, output, integral, enabled
    fns: [i32; 6],
}

impl Pid {
    fn reset_state(&mut self) {
        self.next = 0.0;
        self.integ = 0.0;
        self.y_prev = None;
        self.t_prev = 0.0;
        self.u = 0.0;
        self.e = 0.0;
        self.y = 0.0;
        self.r = 0.0;
        self.dyf = 0.0;
        self.v = 0.0;
        self.on = true;
        self.t_sw = 0.0;
        self.warned = false;
    }
}

/// Guard comparison tracked for zero-crossing localization on `ctl_state_machine` transitions.
#[derive(Clone, Debug)]
struct FsmGuardMon {
    /// Input variable: 0 = u1, 1 = u2, 2 = u3, 3 = dwell, 4 = t.
    var: u8,
    /// Threshold value on the RHS of the guard expression.
    thresh: f64,
}

#[derive(Clone, Debug)]
struct FsmTransMon {
    from: usize,
    guards: Vec<FsmGuardMon>,
}

/// Lightweight monitor of one `ctl_state_machine` inside [`CtlRt::signal_graph`] for
/// event-driven zero-crossing alignment and ZOH order-drop detection.
#[derive(Clone, Debug)]
struct FsmMonitor {
    #[allow(dead_code)]
    comp: String,
    /// Pre-resolved upstream `(node_idx, out_slot)` in `SignalGraph` for `in1`, `in2`, `in3`.
    in_src_slots: [Option<(usize, usize)>; 3],
    /// Channel indices in `SignalGraph::record_frame()` for `state_id`, `dwell_time`, `transitions`.
    ch_state: Option<usize>,
    ch_dwell: Option<usize>,
    ch_trans: Option<usize>,
    min_dwell: f64,
    transitions: Vec<FsmTransMon>,
    init_active: usize,
    active: usize,
    enter_t: f64,
    last_transitions: u64,
    last_u: [f64; 3],
    last_t: f64,
    last_dwell: f64,
    last_margin: Option<f64>,
    prev_margin: Option<f64>,
    last_dt: f64,
}

impl FsmMonitor {
    fn reset_state(&mut self) {
        self.active = self.init_active;
        self.enter_t = 0.0;
        self.last_transitions = 0;
        self.last_u = [0.0; 3];
        self.last_t = 0.0;
        self.last_dwell = 0.0;
        self.last_margin = None;
        self.prev_margin = None;
        self.last_dt = 0.0;
    }
    /// Smallest-magnitude signed guard margin `lhs - thresh` across outgoing transitions of the
    /// active state (primarily `u1 - thresh` for signal guards).
    fn signed_margin(&self) -> Option<f64> {
        let mut best: Option<f64> = None;
        for tr in &self.transitions {
            if tr.from != self.active {
                continue;
            }
            for g in &tr.guards {
                let lhs = match g.var {
                    0 => self.last_u[0],
                    1 => self.last_u[1],
                    2 => self.last_u[2],
                    3 => self.last_dwell,
                    4 => self.last_t,
                    _ => continue,
                };
                let m = lhs - g.thresh;
                if m.is_finite() && best.is_none_or(|b| m.abs() < b.abs()) {
                    best = Some(m);
                }
            }
        }
        best
    }

    /// Earliest upcoming `dwell` or `t` guard breakpoint in `(t0, t_max)` for the active state.
    fn next_time_guard(&self, t0: f64, t_max: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        let eps = 1e-12 * t0.abs().max(1.0);
        let mut consider = |tb: f64| {
            if tb.is_finite() && tb > t0 + eps && tb < t_max - eps {
                best = Some(best.map_or(tb, |b| b.min(tb)));
            }
        };
        if self.min_dwell > 0.0 {
            consider(self.enter_t + self.min_dwell);
        }
        for tr in &self.transitions {
            if tr.from != self.active {
                continue;
            }
            for g in &tr.guards {
                if g.var == 3 {
                    consider(self.enter_t + g.thresh);
                } else if g.var == 4 {
                    consider(g.thresh);
                }
            }
        }
        best
    }
}

/// Extracts scheduled time breakpoints from a [`FnSpec`].
fn push_fn_breakpoints(f: &FnSpec, out: &mut Vec<f64>) {
    match f {
        FnSpec::Step { t0, t1, .. } => {
            out.push(*t0);
            out.push(*t1);
        }
        FnSpec::Pulse { t_on, t_off, .. } => {
            out.push(*t_on);
            out.push(*t_off);
        }
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
            for p in pts {
                out.push(p[0]);
            }
        }
        _ => {}
    }
}

/// Parses `ctl_state_machine` states and outgoing transition guards for [`FsmMonitor`].
fn parse_fsm_monitor_spec(states_spec: &str, trans_spec: &str) -> (Vec<String>, Vec<FsmTransMon>) {
    let mut state_names = Vec::new();
    for entry in states_spec.split([';', '\n']) {
        let e = entry.trim();
        if let Some((name, _)) = e.split_once('=') {
            state_names.push(name.trim().to_string());
        }
    }
    let mut out = Vec::new();
    for raw in trans_spec.split([';', '\n']) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let (arrow_part, cond_part) = match line.split_once("when") {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (line, ""),
        };
        let Some((src_s, _dst_s)) = arrow_part.split_once("->") else { continue };
        let Some(from) = state_names.iter().position(|n| n == src_s.trim()) else { continue };
        let mut guards = Vec::new();
        for atom in cond_part.split("and") {
            let a = atom.trim();
            if a.is_empty() {
                continue;
            }
            let sym = if a.contains(">=") {
                ">="
            } else if a.contains("<=") {
                "<="
            } else if a.contains("==") {
                "=="
            } else if a.contains("!=") {
                "!="
            } else if a.contains('>') {
                ">"
            } else if a.contains('<') {
                "<"
            } else {
                continue;
            };
            let Some((lhs, rhs)) = a.split_once(sym) else { continue };
            let Ok(thresh) = rhs.trim().parse::<f64>() else { continue };
            let var = match lhs.trim() {
                "u1" | "in1" | "u" => 0,
                "u2" | "in2" => 1,
                "u3" | "in3" => 2,
                "dwell" | "t_state" => 3,
                "t" | "time" => 4,
                _ => continue,
            };
            guards.push(FsmGuardMon { var, thresh });
        }
        out.push(FsmTransMon { from, guards });
    }
    (state_names, out)
}

/// The control blocks of a model.
pub struct CtlRt {
    pids: Vec<Pid>,
    saved_sp: std::collections::HashMap<String, FnSpec>,
    pub signal_graph: Option<crate::control_blocks::SignalGraph>,
    signal_fns: Vec<i32>,
    signal_t_prev: Option<f64>,
    /// Pre-parsed `(tgt, fid, comp, key)` aligned 1-to-1 with `signal_graph.actuator_targets_slice()`.
    signal_targets: Vec<(Tgt, i32, String, String)>,
    /// Pre-resolved channel indices aligned 1-to-1 with `signal_graph.sensor_specs_slice()`.
    signal_sensor_ch: Vec<Option<usize>>,
    signal_sensors_resolved: bool,
    /// Reusable scratch buffers for zero-allocation stepping of `signal_graph`.
    signal_sensor_vals: Vec<Option<f64>>,
    signal_writes_buf: Vec<(usize, f64)>,
    signal_frame_buf: Vec<f64>,
    signal_tables: std::collections::BTreeMap<String, crate::control_blocks::TableAsset>,
    /// Static scheduled breakpoints [s] from PID setpoints, grid faults, and time-guarded FSMs.
    breakpoints: Vec<f64>,
    /// Runtime monitors of `ctl_state_machine` blocks for zero-crossing alignment & ZOH drops.
    fsm_monitors: Vec<FsmMonitor>,
    /// Number of FSM transitions observed since the last call to [`CtlRt::take_fired_transitions`].
    fired_transitions: u64,
    /// Pure-Rust IEC 61131-3 PLC instances (`ctl_plc`).
    pub plcs: Option<crate::plc::PlcSystemRt>,
}

fn drive_target(b: &mut Built, tgt: Tgt, fid: i32, comp: &str, key: &str, u: f64) -> bool {
    match tgt {
        Tgt::None => true,
        Tgt::Thermal => b.thermal.as_mut().is_some_and(|th| th.set_input(comp, key, u)),
        Tgt::Source => b.circuit.as_mut().is_some_and(|rt| rt.set_source(comp, u)),
        Tgt::Drive => b.circuit.as_mut().is_some_and(|rt| rt.set_reference(comp, u)),
        Tgt::Compressor => b.refrig.as_mut().is_some_and(|r| r.set_speed(comp, u)),
        Tgt::Valve => b.refrig.as_mut().is_some_and(|r| r.set_opening(comp, u)),
        Tgt::Hyd => b.hyd.as_mut().is_some_and(|h| h.set_input(comp, key, u)),
        Tgt::Gas => b.gas.as_mut().is_some_and(|g| g.net.set_input(comp, key, u)),
        Tgt::Magnetic => b.mag.as_mut().is_some_and(|m| m.set_input(comp, key, u)),
        Tgt::Tendon => b.tendon.as_mut().is_some_and(|td| td.set_input(comp, key, u)),
        Tgt::Chrono => {
            if fid >= 0 {
                b.sim.function_set_const(fid, u);
            }
            true
        }
    }
}

impl CtlRt {
    /// Resets all controller states (PID integrators and filters, ONNX delay lines,
    /// robotics IK/OSC warm states, signal filters/delays, and FSM monitors) back to `t = 0`.
    pub fn reset_state(&mut self) {
        for p in &mut self.pids {
            p.reset_state();
        }
        if let Some(sg) = &mut self.signal_graph {
            sg.reset_state();
        }
        self.signal_t_prev = None;
        self.signal_writes_buf.clear();
        self.signal_frame_buf.clear();
        for mon in &mut self.fsm_monitors {
            mon.reset_state();
        }
        self.fired_transitions = 0;
        if let Some(plcs) = &mut self.plcs {
            plcs.reset_state();
        }
    }

    /// Returns true when every block in the control runtime supports fast in-place reset.
    pub fn can_reset_in_place(&self) -> bool {
        !self.signal_graph.as_ref().is_some_and(|sg| sg.has_unresettable_blocks())
    }
    /// Earliest scheduled control breakpoint strictly in `(t0, t_max)` [s], covering PID setpoint
    /// steps/pulses/tables, periodic PID sample instants, `ctl_grid_fault` windows, and active
    /// `ctl_state_machine` time/dwell guards.
    pub fn next_breakpoint(&self, t0: f64, t_max: f64) -> Option<f64> {
        if !(t_max > t0) {
            return None;
        }
        let eps = 1e-12 * t0.abs().max(1.0);
        let mut best: Option<f64> = None;
        let mut consider = |tb: f64| {
            if tb.is_finite() && tb > t0 + eps && tb < t_max - eps {
                best = Some(best.map_or(tb, |b| b.min(tb)));
            }
        };
        for &tb in &self.breakpoints {
            consider(tb);
        }
        for p in &self.pids {
            if p.ts > 0.0 {
                consider(p.next);
            }
        }
        for mon in &self.fsm_monitors {
            if let Some(tb) = mon.next_time_guard(t0, t_max) {
                consider(tb);
            }
        }
        if let Some(plcs) = &self.plcs {
            if let Some(tb) = plcs.next_breakpoint(t0, t_max) {
                consider(tb);
            }
        }
        best
    }

    /// Signed guard margin `u - thresh` closest to zero across active `ctl_state_machine`
    /// outgoing transitions (None if no state machine guard is active).
    pub fn guard_value(&self) -> Option<f64> {
        let mut best: Option<f64> = None;
        for mon in &self.fsm_monitors {
            if let Some(m) = mon.last_margin.or_else(|| mon.signed_margin())
                && best.is_none_or(|b| m.abs() < b.abs())
            {
                best = Some(m);
            }
        }
        best
    }

    /// Linear secant time-to-crossing estimate `dt_cross = -g / (dg/dt)` [s] for any active
    /// `ctl_state_machine` guard moving toward zero.
    pub fn guard_time_estimate(&self) -> Option<f64> {
        let mut best: Option<f64> = None;
        for mon in &self.fsm_monitors {
            if let (Some(g0), Some(g1)) = (mon.prev_margin, mon.last_margin)
                && mon.last_dt > 1e-15
            {
                let dg_dt = (g1 - g0) / mon.last_dt;
                if g1 * dg_dt < 0.0 && dg_dt.abs() > 1e-15 {
                    let dt_c = -g1 / dg_dt;
                    if dt_c.is_finite() && dt_c > 0.0 {
                        best = Some(best.map_or(dt_c, |b| b.min(dt_c)));
                    }
                }
            }
        }
        best
    }

    /// Returns and clears the count of `ctl_state_machine` transitions fired since the previous call.
    pub fn take_fired_transitions(&mut self) -> u64 {
        std::mem::take(&mut self.fired_transitions)
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a PID controller's setpoint.
    pub fn set_live_sp(&mut self, comp: &str, val: Option<f64>) {
        for p in self.pids.iter_mut().filter(|p| p.comp == comp) {
            match val {
                Some(v) => {
                    self.saved_sp.entry(comp.to_string()).or_insert_with(|| p.sp.clone());
                    p.sp = FnSpec::Const { v };
                }
                None => {
                    if let Some(orig) = self.saved_sp.remove(comp) {
                        p.sp = orig;
                    }
                }
            }
        }
    }

    /// Infers the engineering unit of a PID controller's setpoint from its measured channel (empty if unresolved).
    pub(crate) fn meas_unit(&self, channels: &[crate::assemble::Channel], comp: &str) -> String {
        let Some(pid) = self.pids.iter().find(|p| p.comp == comp) else { return String::new() };
        let Some((mc, ch_name)) = split(&pid.meas) else { return String::new() };
        let lc = ch_name.to_lowercase();
        channels
            .iter()
            .find(|c| c.comp == mc && c.name == ch_name)
            .or_else(|| channels.iter().find(|c| c.comp == mc && c.name.to_lowercase().contains(&lc)))
            .map(|c| c.unit.clone())
            .unwrap_or_default()
    }
}

/// Splits 'Component | rest'.
fn split(s: &str) -> Option<(String, String)> {
    let (a, b) = s.split_once('|')?;
    Some((a.trim().to_string(), b.trim().to_string()))
}

/// Whether a control block drives attribute `key` of component `comp`.
pub(crate) fn drives(project: &Project, comp: &str, key: &str) -> bool {
    project.components.iter().filter(|c| matches!(c.kind.as_str(), "ctl_pid" | "ctl_actuator")).any(|c| match c.params.get("target") {
        Some(crate::model::Value::Text(s)) => split(s).is_some_and(|(a, b)| a == comp && b == key),
        _ => false,
    }) || crate::plc::drives(project, comp, key)
}

/// Text of a choice attribute of `comp` (its default when not set).
fn choice_of(comp: &crate::model::Component, key: &str) -> String {
    match comp.params.get(key) {
        Some(crate::model::Value::Choice(s)) => s.clone(),
        _ => crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.display()).unwrap_or_default(),
    }
}

fn target_of(project: &Project, s: &str) -> Result<Tgt, String> {
    if s.trim().is_empty() {
        return Ok(Tgt::None);
    }
    let (c, a) = split(s).ok_or_else(|| format!("driven input '{s}' is not 'Component | attribute'"))?;
    let comp = project.components.iter().find(|x| x.name == c).ok_or_else(|| format!("driven input: no component '{c}'"))?;
    if !TARGETS.iter().any(|(k, key, _)| *k == comp.kind && *key == a) {
        let list: Vec<String> = TARGETS.iter().map(|(k, key, d)| format!("{} | {key} ({d})", crate::library::def(k).map(|d| d.name).unwrap_or(k))).collect();
        return Err(format!("driven input '{s}': attribute '{a}' of a {} cannot be driven; possible inputs: {}", comp.kind, list.join("; ")));
    }
    // set-points that are trajectories or taken from elsewhere cannot be driven
    let refuse = |why: &str| Err(format!("driven input '{s}': {why}"));
    match comp.kind.as_str() {
        "motor_rot" | "motor_lin" if matches!(choice_of(comp, "mode").as_str(), "Angle" | "Position") => {
            return refuse(&format!("the {} is in {} control, whose set-point is a trajectory: choose Speed or {} control to drive it", comp.kind, choice_of(comp, "mode"), if comp.kind == "motor_rot" { "Torque" } else { "Force" }));
        }
        "gas_valve" if choice_of(comp, "control") != crate::gas::defs::VALVE_CTRL[0] => return refuse("the valve takes its opening from the crank angle; set 'Opening from' to Time function"),
        "gas_throttle" if choice_of(comp, "control") != crate::gas::defs::THROTTLE_CTRL[0] => return refuse("the throttle follows the ECU command; set 'Position from' to Position over time"),
        _ => {}
    }
    Ok(match comp.kind.as_str() {
        "th_heat_source" | "th_flow" | "th_temperature" | "th_convection" => Tgt::Thermal,
        "ref_compressor" => Tgt::Compressor,
        "ref_valve" => Tgt::Valve,
        "gas_orifice" | "gas_valve" | "gas_throttle" => Tgt::Gas,
        "el_foc" | "el_dc_ctrl" | "el_vhz" => Tgt::Drive,
        "mag_mmf" | "mag_winding" => Tgt::Magnetic,
        "spatial_tendon" => Tgt::Tendon,
        "motor_rot" | "motor_lin" | "motor_speed" | "torque_source" | "applied_torque" => Tgt::Chrono,
        k if crate::hyd::is_hyd(k) => Tgt::Hyd,
        _ => Tgt::Source,
    })
}

pub(crate) fn build(cx: &mut Ctx, project: &Project, case: usize) -> Result<Option<CtlRt>, String> {
    let mut pids = vec![];
    for c in project.components.iter().filter(|c| c.kind == "ctl_pid") {
        let p = P { comp: c, project, case };
        let ctx = |e: String| format!("{}: {e}", c.name);
        let target = p.text("target");
        let tgt = target_of(project, &target).map_err(ctx)?;
        let fid = match (tgt, split(&target)) {
            (Tgt::Chrono, Some((comp, key))) => cx.driven.get(&(comp, key)).copied().ok_or_else(|| ctx(format!("the driven input '{target}' is not part of the model run")))?,
            _ => -1,
        };
        let (lo, hi) = (p.num("u_min")?, p.num("u_max")?);
        if hi < lo {
            return Err(ctx("the output maximum is below the minimum".into()));
        }
        // switch-off below the minimum output
        let cut = p.choice("below_min") == BELOW_MIN[1];
        let (off_val, m_off, m_on) = (p.num("off_value")?, p.num("off_margin")?, p.num("on_margin")?);
        let (t_min_off, t_min_on) = (p.num("min_off")?, p.num("min_on")?);
        if cut {
            if !(off_val < lo) {
                return Err(ctx(format!("'Below the output minimum' = Switch off needs an output minimum above the output while switched off ({off_val}), but the output minimum is {lo}: raise 'Output minimum' (the lowest output the machine can run at)")));
            }
            if m_off < 0.0 || m_on < 0.0 || t_min_off < 0.0 || t_min_on < 0.0 {
                return Err(ctx("the margins and minimum on / off times of the switch-off must not be negative".into()));
            }
        }
        let mut fns = [0; 6];
        let sp0 = p.func("sp").eval(0.0);
        let u0 = p.num("bias")?.clamp(lo, hi);
        for (k, (n, u)) in [("setpoint", ""), ("measurement", ""), ("error", ""), ("output", ""), ("integral term", ""), ("enabled", "")].iter().enumerate() {
            fns[k] = cx.sim.function(0, &[[sp0, sp0, 0.0, u0, 0.0, 1.0][k]])?;
            cx.ch(&c.name, n, u, Probe::Func(fns[k], 1.0));
        }
        let meas = p.text("meas");
        if meas.trim().is_empty() {
            cx.log.push(format!("{}: no measured channel: the controller is inactive", c.name));
        }
        let (target_comp, target_key) = split(&target).unwrap_or_default();
        pids.push(Pid {
            comp: c.name.clone(),
            meas,
            ch: None,
            sp: p.func("sp"),
            target,
            target_comp,
            target_key,
            tgt,
            fid,
            sign: if p.choice("action") == ACTIONS[1] { -1.0 } else { 1.0 },
            kp: p.num("kp")?,
            ki: p.num("ki")?,
            kd: p.num("kd")?,
            bias: p.num("bias")?,
            lo,
            hi,
            aw: p.boolean("antiwindup"),
            ts: p.num("ts")?.max(0.0),
            next: 0.0,
            integ: 0.0,
            y_prev: None,
            t_prev: 0.0,
            u: 0.0,
            e: 0.0,
            y: 0.0,
            r: 0.0,
            kd_tau: p.num("kd_tau")?.max(0.0),
            dyf: 0.0,
            cut,
            v: 0.0,
            off_val,
            m_off,
            m_on,
            t_min_off,
            t_min_on,
            on: true,
            t_sw: 0.0,
            warned: false,
            fns,
        });
    }
    let signal_graph = crate::control_blocks::build_signal_graph(project, case)?;
    let plcs = crate::plc::PlcSystemRt::build(cx, project, case)?;
    if pids.is_empty() && signal_graph.is_none() && plcs.is_none() {
        return Ok(None);
    }
    let mut signal_fns = Vec::new();
    let mut signal_targets = Vec::new();
    let mut signal_sensor_ch = Vec::new();
    let mut signal_sensor_vals = Vec::new();
    if let Some(sg) = &signal_graph {
        for (comp_name, ch_name, unit) in sg.channels() {
            let fid = cx.sim.function(0, &[0.0])?;
            cx.ch(&comp_name, &ch_name, &unit, Probe::Func(fid, 1.0));
            signal_fns.push(fid);
        }
        let sensor_count = sg.sensor_specs_slice().len();
        signal_sensor_ch.resize(sensor_count, None);
        signal_sensor_vals.resize(sensor_count, None);
        for target_str in sg.actuator_targets_slice() {
            let tgt = target_of(project, target_str)?;
            let (comp, key) = split(target_str).unwrap_or_default();
            let fid = if tgt == Tgt::Chrono {
                cx.driven.get(&(comp.clone(), key.clone())).copied().unwrap_or(-1)
            } else {
                -1
            };
            signal_targets.push((tgt, fid, comp, key));
        }
    }
    let mut signal_tables = std::collections::BTreeMap::new();
    for tbl in &project.tables {
        let extrap = match tbl.extrap {
            crate::materials::TableExtrap::Linear => crate::control_blocks::ExtrapMode::Linear,
            _ => crate::control_blocks::ExtrapMode::Clamp,
        };
        let converted = match tbl.axes.len() {
            1 => crate::control_blocks::TableAsset::new_1d(tbl.name.clone(), tbl.axes[0].coords.clone(), tbl.values.clone(), extrap).ok(),
            2 => crate::control_blocks::TableAsset::new_2d(
                tbl.name.clone(),
                tbl.axes[0].coords.clone(),
                tbl.axes[1].coords.clone(),
                tbl.values.clone(),
                extrap,
            )
            .ok(),
            3 => crate::control_blocks::TableAsset::new_3d(
                tbl.name.clone(),
                tbl.axes[0].coords.clone(),
                tbl.axes[1].coords.clone(),
                tbl.axes[2].coords.clone(),
                tbl.values.clone(),
                extrap,
            )
            .ok(),
            _ => None,
        };
        if let Some(ct) = converted {
            signal_tables.insert(tbl.name.clone(), ct);
        }
    }
    // a sampling time that is not a multiple of the step is realized on the step grid: the first step at or after
    // every multiple of ts
    let dt = project.study.dt;
    if project.study.kind == crate::model::StudyKind::Transient && dt > 0.0 {
        for c in pids.iter().filter(|c| c.ts > 0.0) {
            let ratio = c.ts / dt;
            if (ratio - ratio.round()).abs() > 1e-6 * ratio.max(1.0) || ratio < 1.0 - 1e-9 {
                cx.log.push(format!(
                    "warning: {}: the sampling time {} s is not a multiple of the Run Setup step {} s: the controller samples at the first step at or after each multiple of the sampling time, so its sampling interval varies{}",
                    c.comp,
                    crate::model::fmt_num(c.ts),
                    crate::model::fmt_num(dt),
                    if ratio < 1.0 { " (and is never shorter than the step)" } else { "" }
                ));
            }
        }
    }
    // cascaded controllers: a controller that measures a channel of another one is sampled after it, so that it
    // sees the output of the same instant instead of the previous sample
    let cyclic = sort_cascade(&mut pids);
    if !cyclic.is_empty() {
        cx.log.push(format!("warning: the controllers {} measure each other's channels in a loop: they cannot be ordered, so one of them sees the previous sample of the other (one step of delay)", cyclic.join(", ")));
    }
    let mut breakpoints: Vec<f64> = Vec::new();
    for p in &pids {
        push_fn_breakpoints(&p.sp, &mut breakpoints);
    }
    for c in project.components.iter().filter(|c| c.kind == "ctl_grid_fault") {
        let p = P { comp: c, project, case };
        if let Ok(tf) = p.num("t_fault") {
            breakpoints.push(tf);
        }
        if let Ok(tc) = p.num("t_clear") {
            breakpoints.push(tc);
        }
    }
    let mut fsm_monitors: Vec<FsmMonitor> = Vec::new();
    if let Some(sg) = &signal_graph {
        let chs = sg.channels();
        let comp_name_of = |id: u32| project.components.iter().find(|x| x.id == id).map(|x| x.name.clone());
        for c in project.components.iter().filter(|c| c.kind == "ctl_state_machine") {
            let p = P { comp: c, project, case };
            let (state_names, transitions) = parse_fsm_monitor_spec(&p.text("states"), &p.text("transitions"));
            let init_name = p.text("initial_state");
            let active = state_names.iter().position(|n| n == init_name.trim()).unwrap_or(0);
            let min_dwell = p.num("min_dwell").unwrap_or(0.0).max(0.0);
            for tr in &transitions {
                for g in &tr.guards {
                    if g.var == 4 {
                        breakpoints.push(g.thresh);
                    }
                }
            }
            let mut in_src_slots: [Option<(usize, usize)>; 3] = [None, None, None];
            for conn in &project.connections {
                let (dst_port, other) = if conn.a.comp == c.id {
                    (conn.a.interface.as_str(), &conn.b)
                } else if conn.b.comp == c.id {
                    (conn.b.interface.as_str(), &conn.a)
                } else {
                    continue;
                };
                let slot = match dst_port {
                    "in1" => 0,
                    "in2" => 1,
                    "in3" => 2,
                    _ => continue,
                };
                if let Some(src_name) = comp_name_of(other.comp) {
                    in_src_slots[slot] = signal_graph.as_ref().and_then(|sg| sg.resolve_output_slot(&src_name, &other.interface));
                }
            }
            let find_ch = |name: &str| chs.iter().position(|(cn, chn, _)| cn == &c.name && chn == name);
            fsm_monitors.push(FsmMonitor {
                comp: c.name.clone(),
                in_src_slots,
                ch_state: find_ch("state_id"),
                ch_dwell: find_ch("dwell_time"),
                ch_trans: find_ch("transitions"),
                min_dwell,
                transitions,
                init_active: active,
                active,
                enter_t: 0.0,
                last_transitions: 0,
                last_u: [0.0; 3],
                last_t: 0.0,
                last_dwell: 0.0,
                last_margin: None,
                prev_margin: None,
                last_dt: 0.0,
            });
        }
    }
    breakpoints.retain(|v| v.is_finite() && *v > 0.0);
    breakpoints.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    breakpoints.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    let signal_frame_buf = Vec::with_capacity(signal_fns.len());
    Ok(Some(CtlRt {
        pids,
        saved_sp: std::collections::HashMap::new(),
        signal_graph,
        signal_fns,
        signal_t_prev: None,
        signal_targets,
        signal_sensor_ch,
        signal_sensors_resolved: false,
        signal_sensor_vals,
        signal_writes_buf: Vec::new(),
        signal_frame_buf,
        signal_tables,
        breakpoints,
        fsm_monitors,
        fired_transitions: 0,
        plcs,
    }))
}

/// Orders the controllers so that every controller comes after the ones whose channels it measures (stable:
/// the order of the model otherwise). Returns the names of the controllers on a measurement loop, which stay in
/// the order of the model after the ordered ones.
fn sort_cascade(pids: &mut Vec<Pid>) -> Vec<String> {
    let n = pids.len();
    // dep[i]: the controllers that i measures
    let dep: Vec<Vec<usize>> = pids
        .iter()
        .enumerate()
        .map(|(i, c)| match split(&c.meas) {
            Some((comp, _)) => (0..n).filter(|j| *j != i && pids[*j].comp == comp).collect(),
            None => vec![],
        })
        .collect();
    let mut order: Vec<usize> = vec![];
    let mut done = vec![false; n];
    loop {
        // the first controller (in model order) whose measured controllers are all placed
        match (0..n).find(|i| !done[*i] && dep[*i].iter().all(|j| done[*j])) {
            Some(i) => {
                done[i] = true;
                order.push(i);
            }
            None => break,
        }
    }
    let cyclic: Vec<String> = (0..n).filter(|i| !done[*i]).map(|i| pids[i].comp.clone()).collect();
    order.extend((0..n).filter(|i| !done[*i]));
    if order.iter().enumerate().any(|(k, i)| k != *i) {
        let mut old: Vec<Option<Pid>> = std::mem::take(pids).into_iter().map(Some).collect();
        *pids = order.iter().filter_map(|i| old[*i].take()).collect();
    }
    cyclic
}

/// Index of the channel 'Component | name' (name exact, else the unique channel of the component containing it).
fn find_channel(b: &Built, spec: &str) -> Result<usize, String> {
    let (c, n) = split(spec).ok_or_else(|| format!("measured channel '{spec}' is not 'Component | channel'"))?;
    if let Some(i) = b.channels.iter().position(|x| x.comp == c && x.name == n) {
        return Ok(i);
    }
    let cands: Vec<usize> = b.channels.iter().enumerate().filter(|(_, x)| x.comp == c && x.name.contains(n.as_str())).map(|(i, _)| i).collect();
    match cands.len() {
        1 => Ok(cands[0]),
        0 => {
            let names: Vec<&str> = b.channels.iter().filter(|x| x.comp == c).map(|x| x.name.as_str()).collect();
            Err(format!("measured channel '{spec}' not found (channels of '{c}': {})", names.join(", ")))
        }
        _ => Err(format!("measured channel '{spec}' is ambiguous: {}", cands.iter().map(|i| b.channels[*i].name.as_str()).collect::<Vec<_>>().join(", "))),
    }
}

/// Unit of a driven input from its entry of [`TARGETS`] (the text in the first square brackets; none if the entry
/// lists several units, e.g. a set-point that is a speed or a torque by the control mode).
fn target_unit(project_kind: &str, key: &str) -> String {
    let Some((_, _, d)) = TARGETS.iter().find(|(k, a, _)| *k == project_kind && *a == key) else { return String::new() };
    if d.matches('[').count() != 1 {
        return String::new();
    }
    let unit = d.split('[').nth(1).and_then(|x| x.split(']').next()).unwrap_or("");
    let unit = unit.split(',').next().unwrap_or("").trim();
    if unit.starts_with("fraction") { "-".into() } else { unit.into() }
}

/// Gives the controller channels their units once all channels of the model exist: setpoint, measurement and error
/// take the unit of the measured channel, output and integral term that of the driven input.
pub fn label_units(b: &mut Built, project: &Project) {
    let Some(ctl) = &b.control else { return };
    let mut set = vec![];
    for c in &ctl.pids {
        let meas = find_channel(b, &c.meas).ok().map(|i| b.channels[i].unit.clone()).unwrap_or_default();
        let out = split(&c.target).and_then(|(comp, key)| project.components.iter().find(|x| x.name == comp).map(|x| target_unit(&x.kind, &key))).unwrap_or_default();
        set.push((c.comp.clone(), meas, out));
    }
    for (comp, meas, out) in set {
        for ch in b.channels.iter_mut().filter(|x| x.comp == comp) {
            match ch.name.as_str() {
                "setpoint" | "measurement" | "error" => ch.unit = meas.clone(),
                "output" | "integral term" => ch.unit = out.clone(),
                "enabled" => ch.unit = "-".into(),
                _ => {}
            }
        }
    }
}

/// Samples the controllers of the model due at `t` (see [`CtlRt::step`]); the study calls it with `t` = 0 before
/// the initial result frame is recorded, so that frame already shows the controller outputs and the driven inputs
/// hold them from the start (the first step samples at t = 0 again: with no time elapsed this repeats the same
/// output and changes no controller state).
pub fn sample(b: &mut Built, t: f64) -> Result<(), String> {
    if let Some(mut ctl) = b.control.take() {
        let r = ctl.step(b, t);
        b.control = Some(ctl);
        return r;
    }
    Ok(())
}

impl CtlRt {
    /// Samples the controllers due at `t` and imposes their outputs on the driven inputs.
    pub fn step(&mut self, b: &mut Built, t: f64) -> Result<(), String> {
        for c in self.pids.iter_mut() {
            if c.meas.trim().is_empty() {
                continue;
            }
            if c.ch.is_none() {
                let i = find_channel(b, &c.meas).map_err(|e| format!("{}: {e}", c.comp))?;
                c.ch = Some(i);
            }
        }
        if !self.pids.is_empty() {
            let mut pending_drives: Vec<(usize, f64)> = Vec::new();
            {
                let Built { sim, channels, log, circuit, thermal, gas, cfd, sph, refrig, hyd, mag, .. } = b;
                let mut cache = EvalCache {
                    circuit: circuit.as_ref().map_or(&[], |c| c.circuit.out.as_slice()),
                    thermal: thermal.as_ref().map_or(&[], |th| th.out.as_slice()),
                    gas: gas.as_ref().map_or(&[], |g| g.net.out.as_slice()),
                    cfd: cfd.as_ref().map_or(&[], |c| c.out.as_slice()),
                    sph: sph.as_ref().map_or(&[], |s| s.out.as_slice()),
                    refrig: refrig.as_ref().map_or(&[], |r| r.out.as_slice()),
                    hyd: hyd.as_ref().map_or(&[], |h| h.out.as_slice()),
                    mag: mag.as_ref().map_or(&[], |m| m.out.as_slice()),
                    ..EvalCache::default()
                };
                for (pid_idx, c) in self.pids.iter_mut().enumerate() {
                    if c.meas.trim().is_empty() {
                        continue;
                    }
                    let Some(ch) = c.ch else {
                        continue;
                    };
                    // Scale sampling-boundary tolerance with time and sampling period (consistent with Circuit::time_tol),
                    // capped at 1e-6 * ts so floating-point drift at large t never misses a sample or skips a period.
                    let tol = if c.ts > 0.0 {
                        (1e-9 * t.abs().max(c.ts)).min(1e-6 * c.ts)
                    } else {
                        1e-9 * t.abs().max(1e-3)
                    };
                    if t + tol >= c.next {
                        let y = eval_probe(sim, &mut cache, &channels[ch].probe);
                        let r = c.sp.eval(t);
                        if !(y.is_finite() && r.is_finite()) {
                            // a diverged plant or an undefined channel: hold the last output and the controller state
                            // rather than driving the target with NaN
                            if !c.warned {
                                c.warned = true;
                                log.push(format!("{}: the measured value or the setpoint is not finite at t = {t:.4} s: the output is held (check '{}')", c.comp, c.meas));
                            }
                            continue;
                        }
                        let e = c.sign * (r - y);
                        let h = t - c.t_prev;
                        let first = c.y_prev.is_none();
                        let dy = match c.y_prev {
                            Some(yp) if h > 0.0 => (y - yp) / h,
                            _ => 0.0,
                        };
                        c.dyf = if c.kd_tau > 0.0 && !first && h > 0.0 {
                            let a = (-h / c.kd_tau).exp();
                            a * c.dyf + (1.0 - a) * dy
                        } else {
                            dy
                        };
                        // integral over the interval just ended (error held from the last sample). With the switch-off the
                        // lower limit is the switch-off level of the demand: below it the machine is, or is about to be,
                        // off whatever the integral does, so it cannot wind down there (also without 'Anti-windup'); inside
                        // the hysteresis band it integrates in both directions, which keeps the mean error of a cycle zero
                        if !first && h > 0.0 {
                            let di = c.ki * c.e * h;
                            let sat_hi = c.u >= c.hi && di > 0.0;
                            let sat_lo = di < 0.0 && if c.cut { c.v < c.lo - c.m_off } else { c.u <= c.lo };
                            if !((c.aw || c.cut) && (sat_hi || sat_lo)) {
                                c.integ += di;
                            }
                        }
                        // unclamped demand
                        let v = c.bias + c.kp * e + c.integ - c.sign * c.kd * c.dyf;
                        c.v = v;
                        if c.cut {
                            if first {
                                // initial state: running unless the demand is already below the switch-off level
                                c.on = v >= c.lo - c.m_off;
                                c.t_sw = t;
                            } else if c.on {
                                if v < c.lo - c.m_off && t - c.t_sw + 1e-9 >= c.t_min_on {
                                    c.on = false;
                                    c.t_sw = t;
                                }
                            } else if v >= c.lo + c.m_on && t - c.t_sw + 1e-9 >= c.t_min_off {
                                c.on = true;
                                c.t_sw = t;
                            }
                        }
                        let u = if c.cut && !c.on { c.off_val } else { v.clamp(c.lo, c.hi) };
                        c.u = u;
                        c.e = e;
                        c.y = y;
                        c.r = r;
                        c.y_prev = Some(y);
                        c.t_prev = t;
                        // next sampling instant on the grid of the sampling time (a step grid coarser than ts samples at every step)
                        c.next = if c.ts > 0.0 {
                            let mut nx = c.next + c.ts;
                            while nx <= t + tol {
                                nx += c.ts;
                            }
                            nx
                        } else {
                            t
                        };
                        // drive Chrono functions immediately; defer other domain writes until `cache` releases its borrows
                        match c.tgt {
                            Tgt::None => {}
                            Tgt::Chrono => {
                                if c.fid >= 0 {
                                    sim.function_set_const(c.fid, u);
                                }
                            }
                            _ => pending_drives.push((pid_idx, u)),
                        }
                    }
                    let vals = [c.r, c.y, c.e, c.u, c.integ, if c.cut && !c.on { 0.0 } else { 1.0 }];
                    for (k, f) in c.fns.iter().enumerate() {
                        sim.function_set_const(*f, vals[k]);
                    }
                }
            }
            for (pid_idx, u) in pending_drives {
                let c = &self.pids[pid_idx];
                let ok = drive_target(b, c.tgt, c.fid, &c.target_comp, &c.target_key, u);
                if !ok {
                    let hint = match (c.tgt, c.target_key.as_str()) {
                        (Tgt::Valve, _) => " (an expansion valve opening can only be driven on a thermostatic or high-pressure-control valve of a dynamic refrigerant loop: Transient study, compressor model Dynamic)",
                        (Tgt::Thermal, "h") => " (a convection between two lumped thermal nodes, or one node and a fluid temperature, can be driven; one on a painted FE surface cannot)",
                        _ => "",
                    };
                    return Err(format!("{}: the driven input '{}' is not part of the model run{hint}", c.comp, c.target));
                }
            }
        }
        if let Some(sg) = self.signal_graph.as_mut() {
            if !self.signal_sensors_resolved {
                let specs = sg.sensor_specs_slice();
                if self.signal_sensor_ch.len() != specs.len() {
                    self.signal_sensor_ch.resize(specs.len(), None);
                }
                for (i, spec) in specs.iter().enumerate() {
                    self.signal_sensor_ch[i] = find_channel(b, spec).ok();
                }
                self.signal_sensors_resolved = true;
            }
            if self.signal_sensor_vals.len() != self.signal_sensor_ch.len() {
                self.signal_sensor_vals.resize(self.signal_sensor_ch.len(), None);
            }
            {
                let Built { sim, channels, circuit, thermal, gas, cfd, sph, refrig, hyd, mag, .. } = b;
                let mut cache = EvalCache {
                    circuit: circuit.as_ref().map_or(&[], |c| c.circuit.out.as_slice()),
                    thermal: thermal.as_ref().map_or(&[], |th| th.out.as_slice()),
                    gas: gas.as_ref().map_or(&[], |g| g.net.out.as_slice()),
                    cfd: cfd.as_ref().map_or(&[], |c| c.out.as_slice()),
                    sph: sph.as_ref().map_or(&[], |s| s.out.as_slice()),
                    refrig: refrig.as_ref().map_or(&[], |r| r.out.as_slice()),
                    hyd: hyd.as_ref().map_or(&[], |h| h.out.as_slice()),
                    mag: mag.as_ref().map_or(&[], |m| m.out.as_slice()),
                    ..EvalCache::default()
                };
                for (slot, &ch_opt) in self.signal_sensor_vals.iter_mut().zip(self.signal_sensor_ch.iter()) {
                    *slot = ch_opt.map(|ch| eval_probe(sim, &mut cache, &channels[ch].probe));
                }
            }
            let dt = self.signal_t_prev.map(|tp| (t - tp).max(0.0)).unwrap_or(0.0);
            self.signal_t_prev = Some(t);
            sg.step_indexed(t, dt, &self.signal_sensor_vals, &self.signal_tables, &mut self.signal_writes_buf);
            // an FMU of a ctl_fmu block that failed holds its outputs; the run stops with its message
            b.log.extend(sg.take_warnings());
            let fmu_errors = sg.take_errors();
            if !fmu_errors.is_empty() {
                return Err(fmu_errors.join("; "));
            }
            for &(target_idx, u) in &self.signal_writes_buf {
                if let Some((tgt, fid, comp, key)) = self.signal_targets.get(target_idx) {
                    let _ = drive_target(b, *tgt, *fid, comp, key, u);
                }
            }
            sg.record_frame_into(&mut self.signal_frame_buf);
            for mon in self.fsm_monitors.iter_mut() {
                for (slot, src) in mon.in_src_slots.iter().enumerate() {
                    if let Some((ni, oi)) = *src {
                        mon.last_u[slot] = sg.output_at_slot(ni, oi).unwrap_or(0.0);
                    }
                }
                if let Some(i) = mon.ch_state
                    && let Some(&sid) = self.signal_frame_buf.get(i)
                {
                    let next_active = sid.round().max(0.0) as usize;
                    if next_active != mon.active {
                        mon.active = next_active;
                        mon.enter_t = t;
                    }
                }
                if let Some(i) = mon.ch_dwell
                    && let Some(&dw) = self.signal_frame_buf.get(i)
                {
                    mon.last_dwell = dw.max(0.0);
                }
                if let Some(i) = mon.ch_trans
                    && let Some(&tc) = self.signal_frame_buf.get(i)
                {
                    let count = tc.round().max(0.0) as u64;
                    if count > mon.last_transitions {
                        self.fired_transitions += count - mon.last_transitions;
                        mon.last_transitions = count;
                        mon.enter_t = t;
                    }
                }
                mon.last_t = t;
                mon.last_dt = dt;
                mon.prev_margin = mon.last_margin;
                mon.last_margin = mon.signed_margin();
            }
            for (f, &val) in self.signal_fns.iter().zip(self.signal_frame_buf.iter()) {
                b.sim.function_set_const(*f, val);
            }
        }
        if let Some(plcs) = self.plcs.as_mut() {
            plcs.step(b, t)?;
        }
        Ok(())
    }
}

/// Model checks of the control blocks.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| c.kind == "ctl_pid") {
        let txt = |k: &str| match c.params.get(k) {
            Some(crate::model::Value::Text(s)) => s.clone(),
            _ => String::new(),
        };
        let meas = txt("meas");
        if meas.trim().is_empty() {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "no measured channel ('Component | channel'): the controller does nothing".into() });
        } else if let Some((mc, _)) = split(&meas) {
            if !p.components.iter().any(|x| x.name == mc) {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("measured channel: no component '{mc}'") });
            }
        } else {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("measured channel '{meas}' is not 'Component | channel'") });
        }
        let target = txt("target");
        if let Err(e) = target_of(p, &target) {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
        } else if !target.trim().is_empty() {
            let others: Vec<&str> = p
                .components
                .iter()
                .filter(|x| {
                    x.id != c.id
                        && matches!(x.kind.as_str(), "ctl_pid" | "ctl_actuator")
                        && matches!(x.params.get("target"), Some(crate::model::Value::Text(o)) if split(o) == split(&target))
                })
                .map(|x| x.name.as_str())
                .collect();
            if !others.is_empty() {
                out.push(Issue {
                    error: true,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!(
                        "driven input '{}' is also driven by another controller or actuator ({}): one driver per input (remove or retarget one of them)",
                        target.trim(),
                        others.join(", ")
                    ),
                });
            }
        }
        // output limits and the switch-off below the minimum (values given by case parameters are checked at build)
        let (lo, hi) = (pnum(c, "u_min"), pnum(c, "u_max"));
        if let (Some(lo), Some(hi)) = (lo, hi) {
            if hi < lo {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("the output maximum ({hi}) is below the output minimum ({lo})") });
            }
        }
        if choice_of(c, "below_min") == BELOW_MIN[1] {
            let (off, m_off, m_on) = (pnum(c, "off_value"), pnum(c, "off_margin"), pnum(c, "on_margin"));
            let (t_off, t_on) = (pnum(c, "min_off"), pnum(c, "min_on"));
            if let (Some(lo), Some(off)) = (lo, off) {
                if !(off < lo) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("'Below the output minimum' = Switch off needs an output minimum ({lo}) above the output while switched off ({off}): set 'Output minimum' to the lowest output the machine can run at") });
                }
            }
            if [m_off, m_on, t_off, t_on].iter().any(|v| v.is_some_and(|v| v < 0.0)) {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "the margins and minimum on / off times of the switch-off must not be negative".into() });
            } else if [m_off, m_on, t_off, t_on].iter().all(|v| *v == Some(0.0)) {
                out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "Switch off without hysteresis (switch-off margin, restart margin and minimum times all 0): the output may switch on and off at every sample; set a switch-off margin or minimum times".into() });
            }
        }
    }
}

/// Number attribute of a component (its default when not set); None for a value given by a case parameter.
fn pnum(c: &crate::model::Component, key: &str) -> Option<f64> {
    match c.params.get(key) {
        Some(crate::model::Value::Num(v)) => Some(*v),
        Some(crate::model::Value::Int(i)) => Some(*i as f64),
        None => crate::library::def(&c.kind).and_then(|d| d.param(key)).and_then(|p| if let crate::model::Value::Num(v) = &p.default { Some(*v) } else { None }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_pid() -> Pid {
        Pid {
            comp: "pid1".into(),
            meas: "m | x".into(),
            ch: Some(3),
            sp: FnSpec::Const { v: 1.0 },
            target: "a | b".into(),
            target_comp: "a".into(),
            target_key: "b".into(),
            tgt: Tgt::Thermal,
            fid: -1,
            sign: 1.0,
            kp: 2.0,
            ki: 1.0,
            kd: 0.1,
            bias: 0.0,
            lo: -10.0,
            hi: 10.0,
            aw: true,
            ts: 0.01,
            next: 0.25,
            integ: 4.5,
            y_prev: Some(0.8),
            t_prev: 0.24,
            u: 3.1,
            e: 0.2,
            y: 0.8,
            r: 1.0,
            kd_tau: 0.02,
            dyf: -1.5,
            cut: true,
            v: 3.1,
            off_val: 0.0,
            m_off: 0.1,
            m_on: 0.2,
            t_min_off: 0.5,
            t_min_on: 0.5,
            on: false,
            t_sw: 0.12,
            warned: true,
            fns: [1, 2, 3, 4, 5, 6],
        }
    }

    #[test]
    fn ctl_rt_reset_state_restores_pid_fsm_and_timestamps() {
        let fsm = FsmMonitor {
            comp: "fsm1".into(),
            in_src_slots: [Some((0, 0)), None, None],
            ch_state: Some(0),
            ch_dwell: Some(1),
            ch_trans: Some(2),
            min_dwell: 0.1,
            transitions: Vec::new(),
            init_active: 1,
            active: 3,
            enter_t: 2.5,
            last_transitions: 4,
            last_u: [9.0, 8.0, 7.0],
            last_t: 2.6,
            last_dwell: 0.1,
            last_margin: Some(-0.2),
            prev_margin: Some(-0.4),
            last_dt: 0.01,
        };
        let mut rt = CtlRt {
            pids: vec![dummy_pid()],
            saved_sp: std::collections::HashMap::new(),
            signal_graph: None,
            signal_fns: Vec::new(),
            signal_t_prev: Some(2.6),
            signal_targets: Vec::new(),
            signal_sensor_ch: vec![Some(1)],
            signal_sensors_resolved: true,
            signal_sensor_vals: vec![Some(42.0)],
            signal_writes_buf: vec![(0, 1.5)],
            signal_frame_buf: vec![1.0, 2.0],
            signal_tables: std::collections::BTreeMap::new(),
            breakpoints: vec![1.0],
            fsm_monitors: vec![fsm],
            fired_transitions: 7,
            plcs: None,
        };
        assert!(rt.can_reset_in_place());
        rt.reset_state();
        let p = &rt.pids[0];
        assert_eq!(p.next, 0.0);
        assert_eq!(p.integ, 0.0);
        assert_eq!(p.y_prev, None);
        assert_eq!(p.t_prev, 0.0);
        assert_eq!(p.dyf, 0.0);
        assert!(p.on);
        assert!(!p.warned);
        assert_eq!(p.ch, Some(3), "resolved channel index preserved across reset");
        let m = &rt.fsm_monitors[0];
        assert_eq!(m.active, 1);
        assert_eq!(m.enter_t, 0.0);
        assert_eq!(m.last_transitions, 0);
        assert_eq!(m.last_u, [0.0; 3]);
        assert_eq!(m.last_margin, None);
        assert_eq!(rt.signal_t_prev, None);
        assert_eq!(rt.fired_transitions, 0);
        assert!(rt.signal_writes_buf.is_empty());
        assert!(rt.signal_frame_buf.is_empty());
    }
}

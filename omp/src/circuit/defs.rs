//! Library definitions of the circuit components (`el_*`): passives, sources, semiconductors,
//! converters, electric machines, controllers, probes and the circuit setup.

use super::devices::{DIODE_PRESETS, IGBT_PRESETS, MOSFET_PRESETS};
use super::waveform::Carrier;
use crate::library::{boolean, choice, func, int, num, port, Cat, CompDef, Dim, Domain, ParamDef, PortDef, Side, FREQ_STUDY};
use crate::model::FnSpec;

/// Whether `kind` is a circuit component.
pub fn is_circuit(kind: &str) -> bool {
    kind.starts_with("el_")
}

pub const WAVES: &[&str] = &["DC", "Sine", "Pulse", "Function"];
/// Open-loop mode of a full bridge: ±V_dc square wave with an adjustable phase shift (dual active bridge).
pub const SQUARE_WAVE: &str = "Square wave (phase shift)";
pub const MODELS: &[&str] = &["Averaged (ideal duty)", "Switching (PWM, power devices)"];
pub const DEVICES: &[&str] = &["MOSFET", "IGBT", "Ideal switch"];
pub const PMSM_PRESETS: &[&str] = &["Custom", "2.2 kW / 400 V interior-magnet (generic)", "0.75 kW / 48 V surface-magnet (generic)"];
pub const IM_PRESETS: &[&str] = &["Custom", "2.2 kW / 400 V / 50 Hz (generic)", "0.37 kW / 230 V / 50 Hz (generic)"];
pub const DCM_PRESETS: &[&str] = &["Custom", "24 V / 100 W permanent magnet (generic)", "12 V / 20 W permanent magnet (generic)"];
pub const THERMAL_NOTE: &str = "Junction temperature from a two-stage Foster impedance driven by the conduction and switching losses; it feeds back on R_ds,on / V_ce0 / V_f.";

pub const HEAT_NOTE: &str = "Lumped heat transfer. The dissipated electrical power P heats a thermal mass C and leaves through a thermal resistance R_th to the ambient temperature (Run Setup): C·dT/dt = P − (T − T_amb)/R_th. The resistance follows the temperature: R(T) = R_ref·(1 + α·(T − T_ref)). Wire the heat port to Heat Transfer components or to a painted surface of a thermal FE part, and the heat flows there instead. R_th is then not used, C is added to the node the port is wired to, and the temperature comes from that node or surface.";

/// Self-heating attributes (heat capacity, thermal resistance to ambient, temperature coefficient of the resistance).
fn heat_params(c_th: f64, r_th: f64, alpha: f64) -> Vec<ParamDef> {
    vec![
        boolean("thermal", "Self-heating model", "Thermal", false).help(HEAT_NOTE),
        num("c_th", "Heat capacity", "Thermal", "J/K", c_th).when("thermal", &["true"]).help("Heat capacity (mass × specific heat) of the heated body, winding or core."),
        num("r_th", "Thermal resistance to ambient", "Thermal", "K/W", r_th).when("thermal", &["true"]).help("Heat transfer to the ambient by conduction / convection / radiation: the steady-state temperature rise is P·R_th."),
        num("alpha_r", "Resistance temperature coefficient α", "Thermal", "1/K", alpha).when("thermal", &["true"]).help("Relative change of the resistance per kelvin: ≈ +0.0039 copper, +0.0043 aluminium, negative for NTC elements, 0 for no feedback."),
        num("t_ref", "Reference temperature of R", "Thermal", "°C", 25.0).when("thermal", &["true"]),
        num("dt0", "Initial temperature rise", "Thermal", "K", 0.0).when("thermal", &["true"]).help("Starting temperature above the ambient (a pre-heated component)."),
    ]
}

/// Primary object of the built-in circuit engine (modified nodal analysis) that computes the component.
fn engine_object(kind: &str) -> &'static str {
    match kind {
        "el_ground" => "Circuit engine: reference node (node 0) of the modified nodal analysis",
        "el_resistor" => "Circuit engine: resistor element (conductance stamp of the modified nodal analysis)",
        "el_capacitor" => "Circuit engine: capacitor element (companion-model stamp of the modified nodal analysis)",
        "el_inductor" => "Circuit engine: inductor element (branch-current unknown of the modified nodal analysis)",
        "el_coupled_inductors" => "Circuit engine: mutually coupled inductor branches (inductance matrix in the modified nodal analysis)",
        "el_transformer" => "Circuit engine: transformer element (coupled windings with magnetizing branch)",
        "el_ideal_transformer" => "Circuit engine: ideal transformer (turns-ratio constraint of the modified nodal analysis)",
        "el_vsource" => "Circuit engine: independent voltage source (branch constraint of the modified nodal analysis)",
        "el_isource" => "Circuit engine: independent current source (right-hand-side stamp of the modified nodal analysis)",
        "el_pwm" => "Circuit engine: switched voltage source (carrier-compared PWM waveform)",
        "el_vcvs" | "el_vccs" | "el_ccvs" | "el_cccs" => "Circuit engine: controlled (dependent) source element",
        "el_diode" => "Circuit engine: diode element (piecewise-linear or Shockley, Newton-linearised)",
        "el_switch" => "Circuit engine: ideal switch element (state-dependent conductance)",
        "el_mosfet" | "el_igbt" => "Circuit engine: power semiconductor switch element (conduction and switching loss model, junction temperature)",
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => "Circuit engine: converter bridge (averaged or switching power-device model)",
        "el_pmsm" => "Circuit engine: permanent-magnet synchronous machine (dq model with flux-linkage states)",
        "el_induction" => "Circuit engine: squirrel-cage induction machine (inverse-Γ model with stator and rotor flux states)",
        "el_dc_motor" => "Circuit engine: DC machine model (armature circuit and back-EMF)",
        "el_foc" => "Circuit engine: field-oriented controller block (dq current and speed loops)",
        "el_vhz" => "Circuit engine: open-loop V/Hz controller block",
        "el_dc_ctrl" => "Circuit engine: DC drive controller block (cascaded current and speed loops)",
        "el_afe_ctrl" => "Circuit engine: grid-converter controller block (PLL, DC link voltage loop and dq current loops)",
        "el_dab_ctrl" => "Circuit engine: dual-active-bridge controller block (output voltage loop and phase-shift modulator)",
        "el_zprobe" => "Circuit engine: impedance probe (small-signal analysis of the modified nodal analysis)",
        _ => "Circuit engine: circuit element of the modified nodal analysis",
    }
}

fn ce(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, ports: Vec<PortDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Electric, also: &[], icon, chrono: engine_object(kind), description, ports, params }
}

fn pin(name: &str, side: Side) -> PortDef {
    port(name, Domain::Electric, false, side)
}

fn sig(name: &str, side: Side) -> PortDef {
    port(name, Domain::Signal, false, side)
}

fn two_pin() -> Vec<PortDef> {
    vec![pin("p", Side::Left), pin("n", Side::Right)]
}

/// Heat port: wired to a thermal network (Heat Transfer components) or to a painted surface of a
/// thermal FE part, the component's losses flow there and its temperature comes from there.
fn heat_port(side: Side) -> PortDef {
    port("heat", Domain::Heat, false, side)
}

fn two_pin_heat() -> Vec<PortDef> {
    vec![pin("p", Side::Left), pin("n", Side::Right), heat_port(Side::Bottom)]
}

fn source_params(unit: &'static str) -> Vec<ParamDef> {
    vec![
        choice("wave", "Waveform", "Main", WAVES, "DC"),
        num("dc", "DC value", "Main", unit, if unit == "V" { 10.0 } else { 1.0 }).when("wave", &["DC"]),
        num("amp", "Amplitude", "Main", unit, if unit == "V" { 10.0 } else { 1.0 }).when("wave", &["Sine"]),
        num("freq", "Frequency", "Main", "Hz", 50.0).when("wave", &["Sine"]),
        num("phase", "Phase", "Main", "deg", 0.0).when("wave", &["Sine"]),
        num("offset", "Offset", "Main", unit, 0.0).when("wave", &["Sine"]),
        num("delay", "Delay", "Main", "s", 0.0).when("wave", &["Sine", "Pulse"]),
        num("damping", "Damping", "Main", "1/s", 0.0).when("wave", &["Sine"]),
        num("v1", "Initial level", "Main", unit, 0.0).when("wave", &["Pulse"]),
        num("v2", "Pulsed level", "Main", unit, if unit == "V" { 10.0 } else { 1.0 }).when("wave", &["Pulse"]),
        num("rise", "Rise time", "Main", "s", 0.0).when("wave", &["Pulse"]),
        num("fall", "Fall time", "Main", "s", 0.0).when("wave", &["Pulse"]),
        num("width", "Pulse width", "Main", "s", 5e-4).when("wave", &["Pulse"]),
        num("period", "Period (0 = single pulse)", "Main", "s", 1e-3).when("wave", &["Pulse"]),
        func("fn", "Time function", "Main", "t [s]", unit, FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: if unit == "V" { 10.0 } else { 1.0 } }).when("wave", &["Function"]),
        num("ac_mag", "AC magnitude", "AC analysis", unit, 1.0).when("@study", FREQ_STUDY).help("Small-signal excitation of the AC sweep (Steady State study); the transient waveform is not used there."),
        num("ac_phase", "AC phase", "AC analysis", "deg", 0.0).when("@study", FREQ_STUDY),
    ]
}

fn mech_params(preset: &'static [&'static str], first: &'static str) -> Vec<ParamDef> {
    let _ = (preset, first);
    vec![
        num("j", "Rotor inertia", "Mechanics", "kg·m²", 0.01).help("Rotor inertia of the built-in mechanics. Used only while the shaft port is not connected: with a connected shaft the inertia comes from the shaft components."),
        num("b", "Viscous friction", "Mechanics", "N·m·s/rad", 1e-4).help("Used only while the shaft port is not connected."),
        func("load", "Load torque", "Mechanics", "t [s]", "N·m", FnSpec::Const { v: 0.0 }).help("Load torque opposing the rotation (built-in mechanics only)."),
        num("load_quad", "Fan load coefficient", "Mechanics", "N·m·s²/rad²", 0.0).help("Quadratic load torque k·ω·|ω| (built-in mechanics only)."),
        num("w0", "Initial speed", "Initial state", "rad/s", 0.0),
    ]
}

fn semi_params(kind: &str) -> Vec<ParamDef> {
    let presets: &'static [&'static str] = match kind {
        "mosfet" => MOSFET_PRESETS,
        "igbt" => IGBT_PRESETS,
        _ => DIODE_PRESETS,
    };
    let mut v = vec![choice("preset", "Device data", "Main", presets, if kind == "diode" { "Ideal (0.7 V)" } else { "Custom" }).help("Built-in generic device data (order-of-magnitude values, not manufacturer datasheets), or Custom to enter datasheet-style parameters.")];
    match kind {
        "mosfet" => {
            v.push(num("vth", "Gate threshold", "Channel", "V", 4.0).when("preset", &["Custom"]));
            v.push(num("rds_on", "R_ds,on at 25 °C", "Channel", "Ω", 0.05).when("preset", &["Custom"]));
            v.push(num("tc_r", "R_ds,on temperature coefficient", "Channel", "1/K", 0.006).when("preset", &["Custom"]));
        }
        "igbt" => {
            v.push(num("vth", "Gate threshold", "Channel", "V", 5.5).when("preset", &["Custom"]));
            v.push(num("vce0", "V_ce0 (saturation threshold)", "Channel", "V", 0.9).when("preset", &["Custom"]));
            v.push(num("rce", "r_ce (slope resistance)", "Channel", "Ω", 0.02).when("preset", &["Custom"]));
            v.push(num("tc_vce", "V_ce0 temperature coefficient", "Channel", "V/K", 1e-3).when("preset", &["Custom"]));
        }
        _ => {}
    }
    if kind == "diode" {
        v.push(num("vf", "Forward voltage V_f", "Diode", "V", 0.7).when("preset", &["Custom"]));
        v.push(num("rd", "Slope resistance", "Diode", "Ω", 0.01).when("preset", &["Custom"]));
        v.push(num("tc_vf", "V_f temperature coefficient", "Diode", "V/K", -2e-3).when("preset", &["Custom"]));
    } else {
        v.push(num("vf", "Body / free-wheeling diode V_f", "Diode", "V", 0.9).when("preset", &["Custom"]));
        v.push(num("rd", "Body diode slope resistance", "Diode", "Ω", 0.02).when("preset", &["Custom"]));
    }
    v.push(boolean("use_curve", "Conduction curve (table)", "Channel", false).help("Fit v = V0 + r·i to a measured conduction curve (current → voltage drop), like the linearized models of datasheet databases."));
    v.push(func("curve", "Conduction curve", "Channel", "i [A]", "v [V]", FnSpec::Table { pts: vec![[1.0, 0.1], [10.0, 0.6], [30.0, 1.6], [60.0, 3.2]] }).when("use_curve", &["true"]));
    v.push(num("eon", "Turn-on energy E_on", "Switching losses", "mJ", 0.2).when("preset", &["Custom"]));
    v.push(num("eoff", "Turn-off energy E_off", "Switching losses", "mJ", 0.2).when("preset", &["Custom"]));
    v.push(num("err", "Reverse recovery energy E_rr", "Switching losses", "mJ", 0.05).when("preset", &["Custom"]));
    v.push(num("i_ref", "Reference current", "Switching losses", "A", 20.0).when("preset", &["Custom"]));
    v.push(num("v_ref", "Reference voltage", "Switching losses", "V", 400.0).when("preset", &["Custom"]));
    v.push(num("ke", "Current exponent", "Switching losses", "-", 1.1).when("preset", &["Custom"]).help("E = E_ref·(i/i_ref)^ke·(v/v_ref)^kv·(1 + tc·(Tj − 25 °C))"));
    v.push(num("kv", "Voltage exponent", "Switching losses", "-", 1.2).when("preset", &["Custom"]));
    v.push(num("tc_e", "Energy temperature coefficient", "Switching losses", "1/K", 0.003).when("preset", &["Custom"]));
    v.push(boolean("thermal", "Junction temperature model", "Thermal", true).help(THERMAL_NOTE));
    v.push(num("rth_jc", "R_th junction → case", "Thermal", "K/W", 1.0).when("preset", &["Custom"]).when("thermal", &["true"]));
    v.push(num("tau1", "Time constant 1", "Thermal", "s", 2e-3).when("preset", &["Custom"]).when("thermal", &["true"]));
    v.push(num("tau2", "Time constant 2", "Thermal", "s", 0.05).when("preset", &["Custom"]).when("thermal", &["true"]));
    v.push(num("r_ca", "R_th case → ambient (heat sink)", "Thermal", "K/W", 0.5).when("thermal", &["true"]));
    v
}

fn leg_params() -> Vec<ParamDef> {
    let mut v = vec![
        choice("model", "Model", "Converter", MODELS, "Averaged (ideal duty)").help("Averaged: ideal, lossless leg with the duty ratio as its mean output (fast, no carrier). Switching: transistors with anti-parallel diodes driven by the PWM, with conduction / switching losses and junction temperature."),
        choice("device", "Power device", "Converter", DEVICES, "MOSFET").when("model", &["Switching (PWM, power devices)"]),
        num("fsw", "Switching frequency", "Converter", "Hz", 10e3),
        choice("carrier", "Carrier", "Converter", Carrier::NAMES, "Triangle (centre aligned)").when("model", &["Switching (PWM, power devices)"]),
        num("dead", "Dead time", "Converter", "s", 0.0).when("model", &["Switching (PWM, power devices)"]).help("Both transistors of a leg stay off for this time at every commutation; the solver step is reduced to resolve it (the effective dead time is a whole number of steps)."),
    ];
    // device data of the legs (MOSFET / IGBT data sets of the semiconductor components)
    v.push(choice("mosfet", "MOSFET data", "Device data", MOSFET_PRESETS, "Generic 650 V / 30 A Si MOSFET").when("model", &["Switching (PWM, power devices)"]).when("device", &["MOSFET"]));
    v.push(choice("igbt", "IGBT data", "Device data", IGBT_PRESETS, "Generic 600 V / 50 A IGBT").when("model", &["Switching (PWM, power devices)"]).when("device", &["IGBT"]));
    v.push(num("r_on", "Ideal switch R_on", "Device data", "Ω", 1e-3).when("device", &["Ideal switch"]).when("model", &["Switching (PWM, power devices)"]));
    v.push(boolean("thermal", "Junction temperature model", "Thermal", true).when("model", &["Switching (PWM, power devices)"]));
    v.push(num("r_ca", "R_th case → ambient per device", "Thermal", "K/W", 0.5).when("model", &["Switching (PWM, power devices)"]).when("thermal", &["true"]));
    v
}

fn machine_ports() -> Vec<PortDef> {
    vec![pin("a", Side::Left), pin("b", Side::Left), pin("c", Side::Left), port("shaft", Domain::Shaft, false, Side::Right), sig("sense", Side::Top), heat_port(Side::Bottom)]
}

pub fn defs() -> Vec<CompDef> {
    let mut v: Vec<CompDef> = vec![];
    // ---------------------------------------------------------------- reference and passives
    v.push(ce(
        "el_ground",
        "Electrical Ground",
        "⏚",
        "The reference node (0 V) of the circuit. Every circuit needs at least one ground; all pins wired to it form node 0.",
        vec![pin("p", Side::Top)],
        vec![],
    ));
    v.push(ce(
        "el_resistor",
        "Resistor",
        "⏛",
        "Resistor. Optionally with a self-heating model: the dissipated power v²/R heats a lumped thermal mass that cools to the ambient through a thermal resistance, and the resistance follows the temperature (heaters, power resistors, PTC / NTC elements).",
        two_pin_heat(),
        {
            let mut p = vec![num("r", "Resistance", "Main", "Ω", 1e3)];
            p.extend(heat_params(2.0, 20.0, 0.0039));
            p
        },
    ));
    v.push(ce(
        "el_capacitor",
        "Capacitor",
        "⊣⊢",
        "Ideal capacitor. Open in the DC operating point.",
        two_pin(),
        vec![num("c", "Capacitance", "Main", "F", 1e-6), num("ic", "Initial voltage", "Main", "V", 0.0).help("Voltage across the capacitor at t = 0 (p minus n); used when the circuit starts from zero state.")],
    ));
    v.push(ce(
        "el_inductor",
        "Inductor",
        "∿",
        "Inductor with optional series resistance (winding resistance). A short circuit in the DC operating point.",
        two_pin_heat(),
        {
            let mut p = vec![num("l", "Inductance", "Main", "H", 1e-3), num("r", "Series resistance", "Main", "Ω", 0.0), num("ic", "Initial current", "Main", "A", 0.0).help("Current from p to n at t = 0.")];
            p.extend(heat_params(5.0, 10.0, 0.0039));
            p
        },
    ));
    v.push(ce(
        "el_coupled_inductors",
        "Coupled Inductors",
        "⧖",
        "Two magnetically coupled windings with self inductances L1, L2 and coupling factor k (mutual inductance M = k·√(L1·L2)). Dots at p1 and p2.",
        vec![pin("p1", Side::Left), pin("n1", Side::Left), pin("p2", Side::Right), pin("n2", Side::Right)],
        vec![num("l1", "Inductance L1", "Main", "H", 1e-3), num("l2", "Inductance L2", "Main", "H", 1e-3), num("k", "Coupling factor k", "Main", "-", 0.95), num("r1", "Resistance R1", "Main", "Ω", 0.0), num("r2", "Resistance R2", "Main", "Ω", 0.0)],
    ));
    v.push(ce(
        "el_transformer",
        "Transformer",
        "⌬",
        "Transformer with magnetizing / leakage inductance: primary self inductance L1 (open-circuit, referred to the primary), turns ratio n = N1/N2 and coupling factor k (leakage inductance (1 − k)·L). Winding resistances R1, R2.",
        vec![pin("p1", Side::Left), pin("n1", Side::Left), pin("p2", Side::Right), pin("n2", Side::Right)],
        vec![
            num("l1", "Primary inductance L1", "Main", "H", 0.1),
            num("ratio", "Turns ratio N1/N2", "Main", "-", 2.0),
            num("k", "Coupling factor k", "Main", "-", 0.99),
            num("r1", "Primary resistance", "Main", "Ω", 0.05),
            num("r2", "Secondary resistance", "Main", "Ω", 0.01),
        ],
    ));
    v.push(ce(
        "el_ideal_transformer",
        "Ideal Transformer",
        "⌬",
        "Ideal transformer v1 = n·v2, i2 = −n·i1 (n = N1/N2): no magnetizing or leakage inductance.",
        vec![pin("p1", Side::Left), pin("n1", Side::Left), pin("p2", Side::Right), pin("n2", Side::Right)],
        vec![num("ratio", "Turns ratio N1/N2", "Main", "-", 2.0)],
    ));
    // ---------------------------------------------------------------- sources
    v.push(ce(
        "el_vsource",
        "Voltage Source",
        "⊕",
        "Independent voltage source (DC, sine, pulse or any time function). The terminal p is the positive pin. Channel 'current' is the current delivered out of p into the circuit.",
        vec![pin("p", Side::Top), pin("n", Side::Bottom)],
        source_params("V"),
    ));
    v.push(ce(
        "el_isource",
        "Current Source",
        "⊙",
        "Independent current source (DC, sine, pulse or any time function). The current flows out of the p pin into the circuit and returns into n.",
        vec![pin("p", Side::Top), pin("n", Side::Bottom)],
        source_params("A"),
    ));
    v.push(ce(
        "el_pwm",
        "PWM Voltage Source",
        "⊓",
        "Voltage source whose output switches between a low and a high level by comparing a duty ratio (a function of time) with a carrier. Drives the gate pins of transistors or a switch.",
        vec![pin("p", Side::Top), pin("n", Side::Bottom)],
        vec![
            num("lo", "Low level", "Main", "V", 0.0),
            num("hi", "High level", "Main", "V", 10.0),
            num("fsw", "Switching frequency", "Main", "Hz", 20e3),
            func("duty", "Duty ratio", "Main", "t [s]", "-", FnSpec::Const { v: 0.5 }),
            choice("carrier", "Carrier", "Main", Carrier::NAMES, "Sawtooth (trailing edge)"),
            num("phase", "Carrier phase", "Main", "-", 0.0).help("Shift of the carrier as a fraction of a period."),
            num("ac_mag", "AC magnitude", "AC analysis", "V", 0.0).when("@study", FREQ_STUDY),
        ],
    ));
    for (kind, name, desc, c_ports, gain, unit) in [
        ("el_vcvs", "Voltage-Controlled Voltage Source", "Output voltage v(p, n) = μ·v(cp, cn).", true, "mu", "-"),
        ("el_vccs", "Voltage-Controlled Current Source", "Output current gm·v(cp, cn) delivered out of p into the circuit.", true, "gm", "S"),
        ("el_ccvs", "Current-Controlled Voltage Source", "Output voltage v(p, n) = rm·i(c), the current i(c) flowing from cp to cn through the control branch (a 0 V sense branch).", false, "rm", "Ω"),
        ("el_cccs", "Current-Controlled Current Source", "Output current β·i(c) delivered out of p, i(c) flowing from cp to cn through the control branch (a 0 V sense branch).", false, "beta", "-"),
    ] {
        let _ = c_ports;
        v.push(ce(kind, name, "◇", desc, vec![pin("p", Side::Top), pin("n", Side::Bottom), pin("cp", Side::Left), pin("cn", Side::Left)], vec![num(gain, "Gain", "Main", unit, 1.0)]));
    }
    // ---------------------------------------------------------------- semiconductors
    v.push(ce(
        "el_diode",
        "Diode",
        "▷|",
        "Diode (p = anode, n = cathode). Piecewise-linear (V_f + r_d·i) with datasheet-style recovery energy, losses and junction temperature, or an exponential Shockley diode.",
        two_pin_heat(),
        {
            let mut p = vec![choice("mode", "Model", "Main", &["Piecewise linear (V_f + r_d)", "Shockley (exponential)"], "Piecewise linear (V_f + r_d)")];
            p.push(num("is", "Saturation current I_s", "Shockley", "A", 1e-12).when("mode", &["Shockley (exponential)"]));
            p.push(num("n", "Emission coefficient", "Shockley", "-", 1.0).when("mode", &["Shockley (exponential)"]));
            p.extend(semi_params("diode"));
            p
        },
    ));
    v.push(ce(
        "el_switch",
        "Ideal Switch",
        "⌿",
        "Voltage-controlled switch between d and s: on (R_on) while the gate pin voltage v(g) − v(s) exceeds the threshold, otherwise off (conductance G_off). Optional anti-parallel diode.",
        vec![pin("d", Side::Left), pin("s", Side::Right), pin("g", Side::Top)],
        vec![
            num("r_on", "On resistance", "Main", "Ω", 1e-3),
            num("g_off", "Off conductance", "Main", "S", 1e-9),
            num("vth", "Threshold voltage", "Main", "V", 2.5),
            boolean("diode", "Anti-parallel diode", "Main", false),
            num("vf", "Diode forward voltage", "Main", "V", 0.7).when("diode", &["true"]),
            num("rd", "Diode slope resistance", "Main", "Ω", 1e-3).when("diode", &["true"]),
        ],
    ));
    v.push(ce(
        "el_mosfet",
        "MOSFET",
        "⊣▷",
        "Power MOSFET with body diode: R_ds,on(Tj) channel conducting in both directions while v(g) − v(s) > V_th, body diode, switching energies E_on / E_off / E_rr scaled with current, voltage and temperature, conduction loss and junction temperature (Foster network). Generic device presets.",
        vec![pin("d", Side::Top), pin("g", Side::Left), pin("s", Side::Bottom), heat_port(Side::Right)],
        semi_params("mosfet"),
    ));
    v.push(ce(
        "el_igbt",
        "IGBT",
        "⊣▶",
        "IGBT with free-wheeling diode: unidirectional channel V_ce0(Tj) + r_ce·i while v(g) − v(e) > V_th, diode, switching energies E_on / E_off / E_rr scaled with current, voltage and temperature, losses and junction temperature. Pins: c = collector, g = gate, e = emitter.",
        vec![pin("c", Side::Top), pin("g", Side::Left), pin("e", Side::Bottom), heat_port(Side::Right)],
        semi_params("igbt"),
    ));
    // ---------------------------------------------------------------- converters
    {
        let mut p = leg_params();
        p.push(func("duty", "Duty ratio", "Converter", "t [s]", "-", FnSpec::Const { v: 0.5 }).help("Duty ratio of the high-side switch as a function of time (0..1)."));
        v.push(ce(
            "el_half_bridge",
            "Half Bridge",
            "⇅",
            "Half bridge (converter leg): a high-side and a low-side switch between dc+ and dc−, with the output at 'out'. The duty ratio is a function of time. Use it as the building block of buck, boost and synchronous converters.",
            vec![pin("dcp", Side::Top), pin("dcn", Side::Bottom), pin("out", Side::Right)],
            p,
        ));
    }
    {
        let mut p = leg_params();
        p.push(choice("ctrl", "Open-loop mode (without controller)", "Converter", &["Complementary legs (duty)", "Zero", SQUARE_WAVE], "Complementary legs (duty)").help("Complementary legs: bipolar PWM with the duty ratio below. Square wave (phase shift): switching model only; both legs run at 50 % duty in anti-phase, so the output is a ±V_dc square wave at the switching frequency, delayed against the common switching clock by the phase shift below (dual-active-bridge operation; every bridge in this mode shares the same clock, the carrier is a sawtooth). A dual-active-bridge controller wired to the cmd port sets the phase shift instead."));
        p.push(func("shift", "Phase shift (square wave)", "Converter", "t [s]", "deg", FnSpec::Const { v: 0.0 }).help("Delay of the output square wave against the common switching clock as a function of time, in degrees of the switching period (180° = half a period); the power flow of a dual active bridge is positive when the bridge on the power-source side leads.").when("ctrl", &[SQUARE_WAVE]));
        p.push(func("duty", "Duty ratio of leg A", "Converter", "t [s]", "-", FnSpec::Const { v: 0.75 }).help("Leg B uses 1 − duty (bipolar PWM): the mean output voltage is (2·duty − 1)·V_dc."));
        v.push(ce(
            "el_hbridge",
            "H-Bridge",
            "H",
            "Full bridge (two legs) for DC motors and DC/DC converters. Duty ratio from a function of time or a DC drive controller wired to the 'cmd' port.",
            vec![pin("dcp", Side::Top), pin("dcn", Side::Bottom), pin("a", Side::Left), pin("b", Side::Right), sig("cmd", Side::Top)],
            p,
        ));
    }
    {
        let mut p = leg_params();
        p.push(choice("modulation", "Modulation", "Converter", super::control::Modulation::NAMES, "SVPWM (min-max injection)"));
        p.push(num("vdc_nom", "Nominal DC link voltage", "Converter", "V", 540.0).help("Used by the controller until the DC link voltage is measured (and as the modulator scale if the link is not connected)."));
        p.push(num("m", "Open-loop modulation index", "Open loop", "-", 0.5).help("Used without a controller: duty = ½ + ½·m·sin(2π·f·t − k·120°)."));
        p.push(num("f_out", "Open-loop frequency", "Open loop", "Hz", 50.0));
        v.push(ce(
            "el_inverter3",
            "Three-Phase Inverter",
            "3~",
            "Two-level three-phase voltage-source inverter (three legs) with PWM modulator (carrier PWM with SPWM, SVPWM or DPWM). Voltage references come from a drive controller (FOC, V/Hz) wired to the 'cmd' port, or open loop (sinusoidal reference).",
            vec![pin("dcp", Side::Top), pin("dcn", Side::Bottom), pin("a", Side::Right), pin("b", Side::Right), pin("c", Side::Right), sig("cmd", Side::Left)],
            p,
        ));
    }
    // ---------------------------------------------------------------- machines
    {
        let mut p = vec![
            choice("preset", "Machine data", "Main", PMSM_PRESETS, "2.2 kW / 400 V interior-magnet (generic)"),
            int("pp", "Pole pairs", "Main", 3).when("preset", &["Custom"]),
            num("rs", "Stator resistance R_s", "Main", "Ω", 3.6).when("preset", &["Custom"]),
            num("ld", "d-axis inductance L_d", "Main", "H", 0.036).when("preset", &["Custom"]),
            num("lq", "q-axis inductance L_q", "Main", "H", 0.051).when("preset", &["Custom"]),
            num("psif", "Permanent magnet flux ψ_f", "Main", "Wb", 0.545).when("preset", &["Custom"]),
            num("th0", "Initial rotor angle (electrical)", "Initial state", "deg", 0.0),
        ];
        p.extend(mech_params(PMSM_PRESETS, "j"));
        p.extend(heat_params(600.0, 0.4, 0.0039));
        v.push(ce(
            "el_pmsm",
            "PMSM",
            "Ⓜ",
            "Permanent-magnet synchronous machine (PMSM): dq model with flux-linkage states and magnetic saliency, star connected. Wire the shaft port to a mechanical shaft and the rotor becomes part of the mechanical model: the electromagnetic torque drives the shaft, and the shaft speed is read back. Otherwise the built-in rotor mechanics (inertia, friction, load) apply. The 'sense' port gives a controller access to currents, angle and speed.",
            machine_ports(),
            p,
        ));
    }
    {
        let mut p = vec![
            choice("preset", "Machine data", "Main", IM_PRESETS, "2.2 kW / 400 V / 50 Hz (generic)"),
            int("pp", "Pole pairs", "Main", 2).when("preset", &["Custom"]),
            num("rs", "Stator resistance R_s", "Main", "Ω", 3.7).when("preset", &["Custom"]),
            num("rr", "Rotor resistance R_R (inverse-Γ)", "Main", "Ω", 2.1).when("preset", &["Custom"]),
            num("lsgm", "Leakage inductance L_σ (inverse-Γ)", "Main", "H", 0.021).when("preset", &["Custom"]),
            num("lm", "Magnetizing inductance L_M (inverse-Γ)", "Main", "H", 0.224).when("preset", &["Custom"]),
        ];
        p.extend(mech_params(IM_PRESETS, "j"));
        p.extend(heat_params(500.0, 0.5, 0.0039));
        v.push(ce(
            "el_induction",
            "Induction Motor",
            "Ⓘ",
            "Squirrel-cage induction machine, inverse-Γ model in stationary coordinates (stator and rotor flux states), star connected. Shaft coupling like the PMSM.",
            machine_ports(),
            p,
        ));
    }
    {
        let mut p = vec![
            choice("preset", "Machine data", "Main", DCM_PRESETS, "24 V / 100 W permanent magnet (generic)"),
            num("ra", "Armature resistance R_a", "Main", "Ω", 1.0).when("preset", &["Custom"]),
            num("la", "Armature inductance L_a", "Main", "H", 2e-3).when("preset", &["Custom"]),
            num("k", "Torque / back-EMF constant", "Main", "N·m/A", 0.1).when("preset", &["Custom"]).help("k = torque per ampere = back-EMF per rad/s (flux constant)."),
        ];
        p.extend(mech_params(DCM_PRESETS, "j"));
        p.extend(heat_params(60.0, 1.5, 0.0039));
        v.push(ce(
            "el_dc_motor",
            "DC Motor",
            "Ⓓ",
            "Permanent-magnet (constant flux) DC motor: v = R_a·i + L_a·di/dt + k·ω, T = k·i. Shaft coupling like the other machines.",
            vec![pin("p", Side::Left), pin("n", Side::Left), port("shaft", Domain::Shaft, false, Side::Right), sig("sense", Side::Top), heat_port(Side::Bottom)],
            p,
        ));
    }
    // ---------------------------------------------------------------- controllers
    v.push(ce(
        "el_foc",
        "FOC Controller (PMSM)",
        "FOC",
        "Field-oriented control (FOC) of a permanent-magnet synchronous machine (PMSM): speed PI → torque → current references (id = 0 or MTPA, optional field weakening) → dq current PI controllers with decoupling and voltage limitation → space-vector PWM (SVPWM) duty ratios. Wire 'meas' to the PMSM's sense port and 'cmd' to a three-phase inverter. Gains follow from the bandwidths and the machine data (internal-model design).",
        vec![sig("meas", Side::Left), sig("cmd", Side::Right)],
        vec![
            choice("mode", "Control mode", "Main", &["Speed", "Torque"], "Speed"),
            func("ref", "Reference (speed in rpm, or torque in N·m)", "Main", "t [s]", "rpm / N·m", FnSpec::Step { t0: 0.02, y0: 0.0, t1: 0.03, y1: 1000.0 }),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 300.0),
            num("alpha_s", "Speed loop bandwidth", "Gains", "Hz", 10.0),
            num("j_est", "Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0).help("Inertia used for the speed controller gains: include the connected mechanical load for a well damped response."),
            num("i_max", "Current limit (amplitude)", "Limits", "A", 10.0),
            boolean("mtpa", "MTPA (salient machine)", "Limits", true),
            boolean("fw", "Field weakening", "Limits", false),
            num("id_ref", "d-axis current reference", "Limits", "A", 0.0).when("mtpa", &["false"]),
            num("k_u", "Voltage utilization", "Limits", "-", 0.95),
            num("ts", "Sampling time (0 = PWM period)", "Timing", "s", 0.0),
        ],
    ));
    v.push(ce(
        "el_vhz",
        "V/Hz Controller (open loop)",
        "V/f",
        "Open-loop scalar control of an AC machine. The stator frequency follows a reference with a ramp limit. The voltage amplitude is proportional to the frequency (with a low-speed boost) up to the rated voltage. Wire 'cmd' to a three-phase inverter; 'meas' is optional.",
        vec![sig("meas", Side::Left), sig("cmd", Side::Right)],
        vec![
            num("v_rated", "Rated line-to-line voltage (RMS)", "Main", "V", 400.0),
            num("f_rated", "Rated frequency", "Main", "Hz", 50.0),
            num("v_boost", "Boost voltage at 0 Hz (peak phase)", "Main", "V", 15.0),
            func("f_ref", "Frequency reference", "Main", "t [s]", "Hz", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.01, y1: 50.0 }),
            num("ramp", "Frequency ramp limit", "Main", "Hz/s", 50.0),
            num("ts", "Sampling time (0 = PWM period)", "Timing", "s", 0.0),
        ],
    ));
    v.push(ce(
        "el_dc_ctrl",
        "DC Drive Controller",
        "PI",
        "Cascaded speed PI → current PI controller of a DC machine behind an H-bridge. Wire 'meas' to the DC motor's sense port and 'cmd' to the H-bridge.",
        vec![sig("meas", Side::Left), sig("cmd", Side::Right)],
        vec![
            func("ref", "Speed reference", "Main", "t [s]", "rpm", FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.06, y1: 1000.0 }),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 400.0),
            num("alpha_s", "Speed loop bandwidth", "Gains", "Hz", 15.0),
            num("j_est", "Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0),
            num("i_max", "Current limit", "Limits", "A", 5.0),
            num("ts", "Sampling time (0 = PWM period)", "Timing", "s", 0.0),
        ],
    ));
    v.push(ce(
        "el_afe_ctrl",
        "Active Front-End Controller",
        "AFE",
        "Voltage-oriented control of a grid-connected three-phase PWM rectifier (active front end). The controller has three stages:\n• a synchronous-frame phase-locked loop (PLL) on the sensed grid voltages (pins a, b, c against the neutral pin n; n open = ground)\n• a DC link voltage PI loop whose output is the d-axis current reference (power-balance linearised, so the gains do not depend on the operating point)\n• dq current PI loops with grid-voltage feed-forward and decoupling, followed by space-vector PWM (SVPWM)\nIt measures the converter currents in the legs of the converter. Wire 'cmd' to the three-phase inverter, whose AC side feeds the grid through the boost inductors. Positive d current takes active power from the grid into the DC link. Gains follow from the bandwidths and the filter inductance (internal-model design).",
        vec![pin("a", Side::Top), pin("b", Side::Top), pin("c", Side::Top), pin("n", Side::Top), sig("cmd", Side::Right)],
        vec![
            func("ref", "DC link voltage reference", "Main", "t [s]", "V", FnSpec::Const { v: 800.0 }),
            num("iq_ref", "Reactive current reference (q axis)", "Main", "A", 0.0).help("Amplitude of the reactive current: 0 for unity power factor; positive values draw lagging (inductive) current from the grid."),
            num("l", "Filter inductance L", "Plant data", "H", 1e-3).help("Series inductance between grid and converter per phase (used for the current-loop gains and the decoupling)."),
            num("r", "Filter resistance R", "Plant data", "Ω", 0.01),
            num("c_dc", "DC link capacitance estimate", "Plant data", "F", 2e-3).help("Used for the gains of the DC link voltage loop."),
            num("f_grid", "Nominal grid frequency", "Plant data", "Hz", 60.0).help("Feed-forward frequency of the PLL."),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 400.0),
            num("alpha_v", "DC voltage loop bandwidth", "Gains", "Hz", 25.0),
            num("pll_bw", "PLL bandwidth", "Gains", "Hz", 30.0),
            num("i_max", "Current limit (amplitude)", "Limits", "A", 130.0),
            num("k_u", "Voltage utilization", "Limits", "-", 0.95),
            num("ts", "Sampling time (0 = PWM period)", "Timing", "s", 0.0),
        ],
    ));
    v.push(ce(
        "el_dab_ctrl",
        "Dual Active Bridge Controller",
        "DAB",
        "Single-phase-shift controller of a dual active bridge DC-DC converter. An output voltage PI loop (DC voltage of the secondary bridge, wired to 'cmd') gives the output current command, limited to ±i_max. The power-transfer law I₂ = n·V₁·D·(1 − D)/(2·f·L), with the measured primary link voltage V₁, turns that command into the phase shift D (fraction of a half period). The secondary bridge lags the primary bridge (wired to 'pri') by D. The phase shift is limited to d_max, and its change per sampling period is limited too. Both bridges are H-Bridges in the switching model: the secondary one takes the phase from this controller, and the primary one is the reference clock.",
        vec![sig("pri", Side::Left), sig("cmd", Side::Right)],
        vec![
            func("ref", "Output voltage reference", "Main", "t [s]", "V", FnSpec::Const { v: 800.0 }),
            num("lk", "Series inductance L", "Plant data", "H", 50e-6).help("Total series (leakage + added) inductance of the transformer branch, referred to the primary winding."),
            num("ratio", "Turns ratio N1/N2", "Plant data", "-", 0.8),
            num("c_out", "Output capacitance estimate", "Plant data", "F", 1e-3).help("Used for the gains of the output voltage loop."),
            num("alpha_v", "Voltage loop bandwidth", "Gains", "Hz", 100.0).help("Bandwidth of the output voltage loop for an integrating plant (the output capacitor); a stiff battery load makes the closed loop slower."),
            num("i_max", "Output current limit", "Limits", "A", 80.0),
            num("d_max", "Maximum phase shift D", "Limits", "-", 0.45).help("Fraction of a half period (0.5 = 90° of the fundamental, the maximum power point)."),
            num("ts", "Sampling time (0 = switching period)", "Timing", "s", 0.0),
        ],
    ));
    // ---------------------------------------------------------------- probes, setup
    v.push(ce("el_voltmeter", "Voltmeter", "V", "Measures v(p) − v(n); with n unconnected, relative to ground. Channels: voltage, running RMS and mean value.", two_pin(), vec![]));
    v.push(ce("el_ammeter", "Ammeter", "A", "Series current meter (0 V source) between its pins; the current is positive from p to n. Channels: current, running RMS / mean, power v(p)·i with respect to ground, average power, energy.", two_pin(), vec![]));
    v.push(ce(
        "el_zprobe",
        "Impedance Probe",
        "Z",
        "AC sweep only (Steady State study): the impedance seen between p and n with all sources switched off (voltage sources shorted, current sources opened), from a 1 A test current. A voltage source wired directly across p and n is opened instead, so the probe gives the input impedance that source drives. Results: |Z| and phase spectra. No effect on the transient study.",
        two_pin(),
        vec![],
    ));
    v
}

/// Usage notes of a circuit component kind (component documentation).
pub fn notes(kind: &str) -> &'static str {
    match kind {
        "el_ground" => "Electrical connections: ports wired together form a node; the node connected to an Electrical Ground is the 0 V reference. Pins of the same node are shorted. All voltage channels refer to ground.",
        "el_resistor" | "el_capacitor" | "el_inductor" => "Passive two-terminal element. Channels: voltage (p − n), current (p → n), power / energy. With the self-heating model on, resistors and inductors also give their temperature and (winding) resistance, and the metrics list the average heat dissipation and the peak temperature.",
        "el_vsource" | "el_isource" | "el_pwm" => "Sources use the passive sign convention for their channels: 'current' is the current delivered into the circuit. In the Steady State study the AC magnitude and phase attributes define the small-signal excitation.",
        "el_mosfet" | "el_igbt" | "el_diode" | "el_half_bridge" | "el_hbridge" | "el_inverter3" => "Power semiconductors are piecewise-linear: gate edges of PWM converters are landed on exactly, diode and transistor commutations are located inside the step (the step is repeated up to the crossing), and every other on / off decision is iterated until it is consistent with the circuit solution. After a switching event the circuit is restarted with a second-order, L-stable TR-BDF2 step (no numerical ringing, almost no numerical loss).\n\nLosses:\n• conduction loss from the on-state voltage and current\n• switching energies E_on, E_off (transistor) and E_rr (diode recovery), scaled with current, blocking voltage and junction temperature and evaluated at the switching events\nThe average loss channels are totals over the run divided by the elapsed time. The Foster network turns the losses into a junction temperature that feeds back on the on-state parameters.\n\nWire the heat port to a heat sink (Heat Transfer components or a painted surface of a thermal FE part) and the case sits at that temperature. The junction is then the case plus the junction → case Foster stages, and the losses flow into the heat sink.",
        "el_pmsm" | "el_induction" | "el_dc_motor" => "Electro-mechanical coupling: wire the shaft port to a Shaft (or a power-train element). The circuit is advanced in sub-steps within each step of the Run Setup. The motor torque (mean over the step) is applied to the shaft, and the shaft speed is read back with one step of lag. A pure circuit model without mechanical parts runs with the built-in rotor mechanics.\n\nWith the self-heating model on, the copper loss (R·i²) heats the winding (lumped thermal mass and thermal resistance to the ambient of the Run Setup), and the winding resistance follows the temperature. Channels: winding temperature and resistance.",
        "el_afe_ctrl" | "el_dab_ctrl" => "Converter controllers are sampled-data blocks: at every sampling instant they read the DC link voltages, the sensed grid voltages or converter leg currents and update the duty ratios (active front end) or the phase shift of the secondary bridge (dual active bridge) held for the next period. The converters must use the switching model. Wire 'cmd' to the controlled converter.",
        "el_foc" | "el_vhz" | "el_dc_ctrl" => "Controllers are sampled-data blocks: at every sampling instant they read the machine currents, angle and speed and the DC link voltage and update the duty ratios held for the next period (one period of computation delay). Wire 'meas' to the machine's sense port and 'cmd' to the converter.",
        _ => "",
    }
}

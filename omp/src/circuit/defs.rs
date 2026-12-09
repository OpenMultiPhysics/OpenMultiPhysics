//! Library definitions of the circuit components (`el_*`): passives, sources, semiconductors,
//! converters, electric machines, controllers, probes and the circuit setup.

use super::devices::{DIODE_PRESETS, IGBT_PRESETS, MOSFET_PRESETS, NMOS_PRESETS, NPN_PRESETS, PMOS_PRESETS, PNP_PRESETS};
use super::waveform::Carrier;
use crate::library::{boolean, choice, func, housing_axis, housing_interface, int, num, interface, text, Cat, CompDef, Dim, Domain, ParamDef, InterfaceDef, Side, FREQ_STUDY};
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
/// Switching actions of a thermostat.
pub const TSTAT_ACTIONS: &[&str] = &["Opens on rising temperature (heating control, over-temperature cut-out)", "Closes on rising temperature (cooling / fan control)"];
/// Ways to give the data of a thermoelectric module.
pub const TEC_SPECS: &[&str] = &["Module parameters (α, R, K)", "Datasheet maxima (I_max, V_max, ΔT_max)"];
/// Number of RC polarization pairs of a battery model.
pub const RC_PAIRS: &[&str] = &["0 (R_int only)", "1 RC pair", "2 RC pairs"];
const RC_1: &[&str] = &["1 RC pair", "2 RC pairs"];
const RC_2: &[&str] = &["2 RC pairs"];
const TEC_P: &[&str] = &["Module parameters (α, R, K)"];
const TEC_D: &[&str] = &["Datasheet maxima (I_max, V_max, ΔT_max)"];
/// Open-circuit voltage of a generic NMC / graphite Li-ion cell versus state of charge.
pub fn nmc_ocv() -> FnSpec {
    FnSpec::Table { pts: vec![[0.0, 3.0], [0.05, 3.3], [0.1, 3.45], [0.2, 3.56], [0.3, 3.62], [0.4, 3.67], [0.5, 3.73], [0.6, 3.81], [0.7, 3.9], [0.8, 3.98], [0.9, 4.07], [1.0, 4.2]] }
}
pub const THERMAL_NOTE: &str = "Junction temperature from a two-stage Foster impedance driven by the conduction and switching losses; it feeds back on R_ds,on / V_ce0 / V_f.";

pub const HEAT_NOTE: &str = "Lumped heat transfer. The dissipated electrical power P heats a thermal mass C and leaves through a thermal resistance R_th to the ambient temperature (Run Setup): C·dT/dt = P − (T − T_amb)/R_th. The resistance follows the temperature: R(T) = R_ref·(1 + α·(T − T_ref)). Wire the heat interface to Heat Transfer components or to a painted surface of a thermal FE part, and the heat flows there instead. The temperature then comes from that node or surface, and R_th and the initial rise are not used. The resistance follows that temperature through α (or the NTC constant B) and T_ref whenever the heat interface is wired, whether or not the self-heating model is on (set α = 0 for a constant resistance). With the model on, its heat capacity C is also added to a lumped node the interface is wired to (a painted FE surface takes none): leave the model off when a Thermal Mass at the node already carries the mass of this component, or C is counted twice.";

/// Self-heating attributes (heat capacity, thermal resistance to ambient, temperature coefficient of the resistance).
fn heat_params(c_th: f64, r_th: f64, alpha: f64) -> Vec<ParamDef> {
    vec![
        boolean("thermal", "Self-heating model", "Thermal", false).help(HEAT_NOTE),
        num("c_th", "Heat capacity", "Thermal", "J/K", c_th).when("thermal", &["true"]).help("Heat capacity (mass × specific heat) of the heated body, winding or core."),
        num("r_th", "Thermal resistance to ambient", "Thermal", "K/W", r_th).when("thermal", &["true"]).help("Heat transfer to the ambient by conduction / convection / radiation: the steady-state temperature rise is P·R_th."),
        num("alpha_r", "Resistance temperature coefficient α", "Thermal", "1/K", alpha).help("Relative change of the resistance per kelvin: ≈ +0.0039 copper, +0.0043 aluminium, negative for NTC elements, 0 for no feedback. Applies whenever the component's heat interface is wired (the temperature of the node or surface then drives the resistance, with or without the self-heating model; set 0 for a constant resistance) and, unwired, with the self-heating model on."),
        num("T_ref", "Reference temperature of R", "Thermal", "°C", 25.0).help("Temperature at which the resistance attribute applies. Temperatures of circuit components are in °C (ambient: Run Setup, 25 °C by default); the Heat Transfer components and their channels use kelvin. Used with the self-heating model on or the heat interface wired."),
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
        "el_thermostat" => "Circuit engine: temperature-controlled switch (two-valued conductance with hysteresis, sensed at the heat interface node)",
        "el_battery" => "Circuit engine: battery equivalent circuit (OCV(SOC) source, series resistance, RC polarization pairs, Thevenin branch)",
        "el_pv" => "Circuit engine: photovoltaic single-diode model (photocurrent, diode, shunt and series resistance; Newton-linearized)",
        "el_peltier" => "Circuit engine: thermoelectric module (Seebeck EMF and series resistance; Peltier, Joule and conduction heat to two thermal nodes)",
        "el_voice_coil" => "Circuit engine: moving-coil transducer (Bl force factor, coil R and L, mass–spring–damper suspension)",
        "el_zprobe" => "Circuit engine: impedance probe (small-signal analysis of the modified nodal analysis)",
        "el_nmos" | "el_pmos" => "Circuit engine: EKV v2.6 4-terminal MOSFET (channel current, Ward–Dutton charges, body diodes)",
        "el_npn" | "el_pnp" => "Circuit engine: Gummel–Poon / Ebers–Moll BJT (transport current, Early/Kirk effects, depletion/transit charges)",
        "el_opamp" => "Circuit engine: behavioral single-pole slew-rate-limited op-amp macromodel",
        "el_comparator" => "Circuit engine: behavioral comparator with hysteresis and push-pull / open-drain output",
        "el_schmitt" => "Circuit engine: behavioral Schmitt trigger with V_T+ / V_T- hysteresis",
        "el_gate" => "Circuit engine: behavioral CMOS / tri-state logic gate with propagation delays",
        "el_dff" => "Circuit engine: edge-triggered D flip-flop with async/sync reset, set, and setup/hold checks",
        "el_dlatch" => "Circuit engine: level-sensitive D latch with async reset",
        "el_clock" => "Circuit engine: digital clock generator with duty, rise/fall ramps, and optional jitter",
        "el_pattern" => "Circuit engine: multi-bit digital pattern generator",
        "el_adc" => "Circuit engine: N-bit analog-to-digital converter",
        "el_dac" => "Circuit engine: N-bit digital-to-analog converter",
        "el_saturable_inductor" => "Circuit engine: saturable nonlinear inductor (Core B–H, ψ(i) table, or smooth L(i) with core loss)",
        "el_solenoid" => "Circuit engine: electro-mechanical solenoid actuator (nonlinear magnetic flux ψ(i,x), co-energy force, plunger dynamics)",
        _ => "Circuit engine: circuit element of the modified nodal analysis",
    }
}

fn ce(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, interfaces: Vec<InterfaceDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Electric, also: &[], icon, chrono: engine_object(kind), description, interfaces, params }
}

fn pin(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Electric, false, side)
}

fn sig(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Signal, false, side)
}

fn two_pin() -> Vec<InterfaceDef> {
    vec![pin("p", Side::Left), pin("n", Side::Right)]
}

/// Heat interface: wired to a thermal network (Heat Transfer components) or to a painted surface of a
/// thermal FE part, the component's losses flow there and its temperature comes from there.
fn heat_interface(side: Side) -> InterfaceDef {
    interface("heat", Domain::Heat, false, side)
}

fn two_pin_heat() -> Vec<InterfaceDef> {
    vec![pin("p", Side::Left), pin("n", Side::Right), heat_interface(Side::Bottom)]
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
        num("j", "Rotor inertia", "Mechanics", "kg·m²", 0.01).help("Rotor inertia of the built-in rotor mechanics, used only while the shaft interface is not connected. With the shaft interface wired, the rotor turns with the connected Shaft line and this attribute is not used (nor are friction, load torque, fan load and initial speed): put the rotor inertia on the Shaft wired to the machine (J of that Shaft = rotor + load on it), and set a speed controller's 'Total inertia estimate' to the inertia of the whole shaft line. The model check warns when one of these attributes is changed on a wired machine. The default suits kilowatt machines; small DC motors have 1e-6 to 1e-4 kg·m²."),
        num("b", "Viscous friction", "Mechanics", "N·m·s/rad", 1e-4).help("Built-in mechanics only (shaft interface not connected); on a Shaft line use a damper / friction component."),
        func("load", "Load torque", "Mechanics", "t [s]", "N·m", FnSpec::Const { v: 0.0 }).help("Load torque T_L(t) of the built-in mechanics: a positive value opposes positive rotation. It keeps its sign when the rotor turns backwards (an active load like a hoist or gravity); use the viscous friction or the fan load coefficient for passive loads that always oppose the motion."),
        num("load_quad", "Fan load coefficient", "Mechanics", "N·m·s²/rad²", 0.0).help("Quadratic load torque k·ω·|ω| (built-in mechanics only)."),
        num("w0", "Initial speed", "Initial state", "rad/s", 0.0),
        housing_axis("Mechanics"),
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

fn machine_interfaces() -> Vec<InterfaceDef> {
    vec![pin("a", Side::Left), pin("b", Side::Left), pin("c", Side::Left), interface("shaft", Domain::Shaft, false, Side::Right), sig("sense", Side::Top), heat_interface(Side::Bottom), housing_interface(Side::Right)]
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
            p.push(num("ntc_b", "NTC B constant (0: linear α)", "Thermal", "K", 0.0).help("Thermistor law R(T) = R_ref·exp(B·(1/T − 1/T_ref)) with absolute temperatures (B ≈ 2500–4500 K for NTC thermistors) instead of the linear coefficient α. 0 uses α. Used with the self-heating model on or the heat interface wired."));
            p
        },
    ));
    v.push(ce(
        "el_thermostat",
        "Thermostat / Thermal Switch",
        "🌡",
        "Temperature-controlled switch between p and n (bimetal thermostat, thermal cut-out, klixon motor protector, fan switch). The temperature is that of the thermal node wired to the heat interface (a Thermal Mass, a heat sink, a winding, a painted FE surface), or the ambient temperature of the circuit setup with the interface open. The contacts switch with a hysteresis: 'Opens on rising temperature' opens at T ≥ T_upper and closes again at T ≤ T_lower (a heater held between the two temperatures, an over-temperature cut-out); 'Closes on rising temperature' closes at T ≥ T_upper and opens at T ≤ T_lower (a fan or cooling pump switched on when hot). Closed it is the resistance R_on, open R_off. The switch takes the node temperature once per Run Setup step, so the band T_upper − T_lower should exceed the temperature change of one step. Channels: voltage, current, power, contacts closed (1/0), switching operations, sensed temperature.",
        two_pin_heat(),
        vec![
            choice("action", "Switching action", "Main", TSTAT_ACTIONS, TSTAT_ACTIONS[0]),
            num("T_hi", "Upper switching temperature", "Main", "K", 333.15).help("Opens (heating action) or closes (cooling action) when the sensed temperature reaches it."),
            num("T_lo", "Lower switching temperature", "Main", "K", 328.15).help("Closes (heating action) or opens (cooling action) when the sensed temperature falls to it. The difference to the upper temperature is the hysteresis (differential), typically 2–10 K for bimetal thermostats."),
            boolean("latch", "Manual reset (latches open)", "Main", false).help("Heating action only: once the contacts opened they stay open (one-shot thermal fuse / manual-reset cut-out)."),
            num("r_on", "Closed resistance R_on", "Contacts", "Ω", 0.01),
            num("r_off", "Open resistance R_off", "Contacts", "Ω", 1e8),
        ],
    ));
    v.push(ce(
        "el_capacitor",
        "Capacitor",
        "⊣⊢",
        "Ideal capacitor. Open in the DC operating point.",
        two_pin(),
        vec![num("c", "Capacitance", "Main", "F", 1e-6), num("ic", "Initial voltage", "Main", "V", 0.0).help("Voltage across the capacitor at t = 0 (p minus n); used when the circuit starts from zero state.")],
    ));
    v.push(super::piezo::def());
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
    for (kind, name, desc, c_interfaces, gain, unit) in [
        ("el_vcvs", "Voltage-Controlled Voltage Source", "Output voltage v(p, n) = μ·v(cp, cn).", true, "mu", "-"),
        ("el_vccs", "Voltage-Controlled Current Source", "Output current gm·v(cp, cn) delivered out of p into the circuit.", true, "gm", "S"),
        ("el_ccvs", "Current-Controlled Voltage Source", "Output voltage v(p, n) = rm·i(c), the current i(c) flowing from cp to cn through the control branch (a 0 V sense branch).", false, "rm", "Ω"),
        ("el_cccs", "Current-Controlled Current Source", "Output current β·i(c) delivered out of p, i(c) flowing from cp to cn through the control branch (a 0 V sense branch).", false, "beta", "-"),
    ] {
        let _ = c_interfaces;
        v.push(ce(kind, name, "◇", desc, vec![pin("p", Side::Top), pin("n", Side::Bottom), pin("cp", Side::Left), pin("cn", Side::Left)], vec![num(gain, "Gain", "Main", unit, 1.0)]));
    }
    // ---------------------------------------------------------------- energy storage and conversion
    {
        let mut p = vec![
            num("capacity", "Cell capacity", "Cell", "A·h", 3.0).help("Rated charge of one cell (≈ 2.5–5 A·h 18650 / 21700, 50–120 A·h prismatic / pouch automotive cells)."),
            func("ocv", "Open-circuit voltage OCV(SOC)", "Cell", "SOC [0–1]", "V", nmc_ocv()).help("Equilibrium voltage of one cell versus the state of charge (0 empty, 1 full). Default: generic NMC / graphite cell, 3.0–4.2 V. LFP: a flat ≈ 3.3 V plateau."),
            num("r0", "Series resistance R0", "Cell", "Ω", 0.02).help("Ohmic resistance of one cell (instantaneous voltage drop): ≈ 15–30 mΩ 18650, 0.5–2 mΩ large automotive cells."),
            choice("n_rc", "Polarization (RC pairs)", "Cell", RC_PAIRS, RC_PAIRS[2]).help("Diffusion and charge-transfer polarization: each pair is a resistance R_k parallel to a capacitance C_k (time constant τ_k = R_k·C_k), the drop after a current step relaxes with these time constants."),
            num("r1", "R1", "Cell", "Ω", 0.015).when("n_rc", RC_1),
            num("c1", "C1", "Cell", "F", 2000.0).when("n_rc", RC_1).help("τ1 = R1·C1, typically 10–60 s (charge transfer)."),
            num("r2", "R2", "Cell", "Ω", 0.01).when("n_rc", RC_2),
            num("c2", "C2", "Cell", "F", 30000.0).when("n_rc", RC_2).help("τ2 = R2·C2, typically 100–1000 s (diffusion)."),
            num("dudt", "Entropic coefficient dU/dT", "Cell", "mV/K", 0.0).help("Temperature coefficient of the open-circuit voltage of one cell (≈ −0.4 … +0.2 mV/K); gives the reversible heat −I·T·dU/dT."),
            num("ns", "Cells in series", "Pack", "-", 1.0),
            num("np", "Cells in parallel", "Pack", "-", 1.0).help("Pack values: OCV × ns, resistances × ns/np, capacitances × np/ns, capacity × np."),
            num("soc0", "Initial state of charge", "Initial state", "%", 100.0),
        ];
        p.extend(heat_params(40.0, 8.0, 0.0));
        v.push(ce(
            "el_battery",
            "Battery (Cell / Pack)",
            "🔋",
            "Battery cell or pack as an equivalent circuit (Thevenin model): open-circuit voltage OCV(SOC) from a table, series resistance R0 and up to two RC polarization pairs, ns cells in series and np in parallel. The state of charge follows the current, SOC = SOC0 − ∫I dt/Q (Coulomb counting; it may leave 0–100 %, the OCV is then held at the table ends). The heat generation is the Joule heat I²·R0 plus the dissipation v_k²/R_k of the RC pairs plus the reversible heat −I·T·dU/dT. Wire the heat interface to a Thermal Mass (cell mass × c_p ≈ 0.045 kg × 900 J/(kg·K) per 18650 cell) and a cooling path, or switch on the self-heating model. Terminal p is the positive pole; the discharge current flows out of p. Channels: terminal voltage, current and power (discharge positive), state of charge, OCV, RC voltages, heat generation and energy, charge and energy delivered, temperature.",
            two_pin_heat(),
            p,
        ));
    }
    v.push(ce(
        "el_pv",
        "Photovoltaic Module",
        "☀",
        "Photovoltaic cell or module (ns cells in series), single-diode model: I = I_ph − I_0·(exp((V + I·R_s)/a) − 1) − (V + I·R_s)/R_sh with a = n·ns·k·T/q, I the current delivered out of the + terminal p. The photocurrent follows the irradiance G(t) (I_ph ∝ G/1000 W/m²); I_0 and I_ph are fitted to the datasheet short-circuit current I_sc and open-circuit voltage V_oc at standard test conditions, shifted by their temperature coefficients at the cell temperature (attribute, or the node of the heat interface). With an area and absorptance given and the heat interface wired, the absorbed irradiance α·G·A minus the electrical output heats that node (a module with its mass and convection / radiation to the ambient: the NOCT behaviour). Load lines: a resistor (fixed operating point), a battery (voltage clamped by the battery) or a DC–DC converter. Channels: voltage, current, power, irradiance, energy, cell temperature.",
        two_pin_heat(),
        vec![
            num("isc", "Short-circuit current I_sc (STC)", "Datasheet", "A", 9.5).help("At 1000 W/m², 25 °C (≈ 9–14 A for 60–72-cell silicon modules)."),
            num("voc", "Open-circuit voltage V_oc (STC)", "Datasheet", "V", 38.0),
            num("ns", "Cells in series", "Datasheet", "-", 60.0),
            num("n_id", "Diode ideality factor n", "Datasheet", "-", 1.2),
            num("rs", "Series resistance R_s (module)", "Datasheet", "Ω", 0.3),
            num("rsh", "Shunt resistance R_sh (module)", "Datasheet", "Ω", 300.0),
            num("a_isc", "Temperature coefficient of I_sc", "Datasheet", "%/K", 0.05),
            num("b_voc", "Temperature coefficient of V_oc", "Datasheet", "%/K", -0.3),
            func("irr", "Irradiance G", "Operation", "t [s]", "W/m²", FnSpec::Const { v: 1000.0 }),
            num("T_cell", "Cell temperature (heat interface open)", "Operation", "°C", 25.0),
            num("area", "Area (heat to the heat interface)", "Thermal", "m²", 0.0).help("Absorbing area; 0: no heat to the heat interface (≈ 1.6 m² for a 60-cell module)."),
            num("absorb", "Absorptance", "Thermal", "-", 0.9),
        ],
    ));
    v.push(ce(
        "el_peltier",
        "Thermoelectric Module (Peltier)",
        "❄",
        "Thermoelectric module (Peltier cooler, TEC, or thermoelectric generator, TEG) between the circuit and two heat interfaces. Electrically: the Seebeck voltage α·(T_h − T_c) in series with the resistance R, v(p) − v(n) = α·ΔT + R·I. Thermally, a current I into p pumps heat from the cold to the hot side: Q_c = α·I·T_c − ½·I²·R − K·ΔT is absorbed at the cold side, Q_h = α·I·T_h + ½·I²·R − K·ΔT released at the hot side (Q_h = Q_c + V·I). With a temperature difference and a load resistor it is a generator delivering α·ΔT/(R + R_load). Give α, R, K of the whole module or the datasheet maxima (I_max, V_max, ΔT_max at the rated hot side temperature): α = V_max/T_h, R = V_max·(T_h − ΔT_max)/(I_max·T_h), K = I_max·V_max·(T_h − ΔT_max)/(2·T_h·ΔT_max). Wire 'cold' to the cooled object and 'hot' to the heat sink (Thermal Masses with Convection / Coolant Flow); an open side sits at the ambient temperature of the circuit setup. Channels: voltage, current, electrical power, cooling power Q_c, heat rejected Q_h, COP, side temperatures, ΔT, Seebeck voltage.",
        vec![pin("p", Side::Left), pin("n", Side::Left), interface("cold", Domain::Heat, false, Side::Top), interface("hot", Domain::Heat, false, Side::Bottom)],
        vec![
            choice("spec", "Data", "Main", TEC_SPECS, TEC_SPECS[1]),
            num("alpha", "Seebeck coefficient α (module)", "Main", "V/K", 0.05).when("spec", TEC_P).help("Sum over the couples: ≈ 2·N·200 µV/K for N Bi₂Te₃ couples (127 couples: ≈ 0.05 V/K)."),
            num("r", "Electrical resistance R (module)", "Main", "Ω", 2.0).when("spec", TEC_P),
            num("k", "Thermal conductance K (module)", "Main", "W/K", 0.5).when("spec", TEC_P),
            num("i_max", "Maximum current I_max", "Main", "A", 6.0).when("spec", TEC_D).help("Datasheet of a 40 × 40 mm, 127-couple module (TEC1-12706 class): I_max ≈ 6 A, V_max ≈ 15.4 V, ΔT_max ≈ 68 K, Q_max ≈ 50–60 W at T_h = 300 K."),
            num("v_max", "Maximum voltage V_max", "Main", "V", 15.4).when("spec", TEC_D),
            num("dt_max", "Maximum temperature difference ΔT_max", "Main", "K", 68.0).when("spec", TEC_D),
            num("T_rated", "Hot side temperature of the ratings", "Main", "K", 300.0).when("spec", TEC_D),
        ],
    ));
    v.push(ce(
        "el_voice_coil",
        "Voice Coil / Moving-Coil Actuator",
        "🔊",
        "Moving-coil transducer: loudspeaker driver, shaker, voice-coil linear actuator, haptic actuator, moving-coil valve. Electrically v = R_e·i + L_e·di/dt + Bl·u (u: coil velocity), mechanically the force F = Bl·i drives the moving mass M_ms on a suspension of stiffness K_ms with the mechanical resistance R_ms (Thiele–Small parameters). Wire the 'shaft' interface to a Shaft used as a translational coordinate (Shaft–Body Translation to a 3D cone / plunger body, with springs and dampers there); then M_ms, R_ms and K_ms of the built-in mechanics are not used in the transient run (they still give the motional impedance of the AC sweep). The force factor may follow the position (Bl(x) table, a coil leaving its gap). Resonance f_s = √(K_ms/M_ms)/(2π), impedance maximum R_e + Bl²/R_ms there, Q_ms = 2π·f_s·M_ms/R_ms, Q_es = 2π·f_s·M_ms·R_e/Bl². Channels: velocity, displacement, force, Bl, current, voltage, back EMF, powers, copper loss.",
        vec![pin("p", Side::Left), pin("n", Side::Left), interface("shaft", Domain::Shaft, false, Side::Right), heat_interface(Side::Bottom)],
        {
            let mut p = vec![
                num("re", "Coil resistance R_e", "Electrical", "Ω", 6.0).help("DC resistance of the voice coil (≈ 3.2 / 6 / 7 Ω for 4 / 8 Ω loudspeakers)."),
                num("le", "Coil inductance L_e", "Electrical", "H", 0.5e-3),
                num("bl", "Force factor Bl", "Electrical", "T·m", 7.0).help("Flux density in the gap × coil wire length in it: force per ampere = back EMF per m/s."),
                boolean("bl_curve", "Bl depends on the position", "Electrical", false),
                func("bl_table", "Bl(x)", "Electrical", "x [m]", "T·m", FnSpec::Table { pts: vec![[-0.01, 3.5], [-0.004, 6.8], [0.0, 7.0], [0.004, 6.8], [0.01, 3.5]] }).when("bl_curve", &["true"]),
                num("mms", "Moving mass M_ms", "Mechanics", "kg", 0.02).help("Cone, coil and air load. Used while the shaft interface is not connected, and for the motional impedance of the AC sweep. With the shaft interface wired the Shaft line (and the bodies on it) is the moving mass in the transient run; the model check warns when M_ms, R_ms, K_ms or the external force are changed on a wired coil."),
                num("b", "Mechanical resistance R_ms", "Mechanics", "N·s/m", 1.5),
                num("kms", "Suspension stiffness K_ms", "Mechanics", "N/m", 2000.0).help("Spider and surround (compliance C_ms = 1/K_ms)."),
                func("load", "External force", "Mechanics", "t [s]", "N", FnSpec::Const { v: 0.0 }).help("Force opposing the motion (built-in mechanics only)."),
                num("sd", "Diaphragm area S_d", "Mechanics", "m²", 0.0132).help("Effective radiating area of the cone (π·r² to the middle of the surround: ≈ 0.0013 for 2 in, 0.0055 for 4 in, 0.0132 for 6.5 in, 0.035 for 10 in drivers). Gives the 'volume velocity' channel S_d·u, the source strength of an acoustic monopole (Acoustic Point Source, 'Volume velocity' from that channel)."),
                num("x0", "Initial position", "Initial state", "m", 0.0),
                num("w0", "Initial velocity", "Initial state", "m/s", 0.0),
            ];
            p.extend(heat_params(5.0, 10.0, 0.0039));
            p
        },
    ));
    // ---------------------------------------------------------------- semiconductors
    v.push(ce(
        "el_diode",
        "Diode",
        "▷|",
        "Diode (p = anode, n = cathode). Piecewise-linear (V_f + r_d·i) with datasheet-style recovery energy, losses and junction temperature, or an exponential Shockley diode with series resistance, junction depletion/transit capacitance, and temperature scaling.",
        two_pin_heat(),
        {
            let mut p = vec![choice("mode", "Model", "Main", &["Piecewise linear (V_f + r_d)", "Shockley (exponential)"], "Piecewise linear (V_f + r_d)")];
            p.push(num("is", "Saturation current I_s", "Shockley", "A", 1e-12).when("mode", &["Shockley (exponential)"]));
            p.push(num("n", "Emission coefficient N", "Shockley", "-", 1.0).when("mode", &["Shockley (exponential)"]));
            p.push(num("rs", "Series resistance R_s", "Shockley", "Ω", 0.0).when("mode", &["Shockley (exponential)"]));
            p.push(num("cj0", "Zero-bias junction capacitance C_j0", "Shockley", "F", 0.0).when("mode", &["Shockley (exponential)"]));
            p.push(num("vj", "Junction built-in potential V_j", "Shockley", "V", 0.7).when("mode", &["Shockley (exponential)"]));
            p.push(num("m", "Grading exponent M", "Shockley", "-", 0.5).when("mode", &["Shockley (exponential)"]));
            p.push(num("tt", "Transit time τ_t", "Shockley", "s", 0.0).when("mode", &["Shockley (exponential)"]));
            p.push(num("eg", "Bandgap energy E_g", "Shockley", "eV", 1.11).when("mode", &["Shockley (exponential)"]));
            p.push(num("xti", "Saturation temperature exponent XTI", "Shockley", "-", 3.0).when("mode", &["Shockley (exponential)"]));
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
        vec![pin("d", Side::Top), pin("g", Side::Left), pin("s", Side::Bottom), heat_interface(Side::Right)],
        semi_params("mosfet"),
    ));
    v.push(ce(
        "el_igbt",
        "IGBT",
        "⊣▶",
        "IGBT with free-wheeling diode: unidirectional channel V_ce0(Tj) + r_ce·i while v(g) − v(e) > V_th, diode, switching energies E_on / E_off / E_rr scaled with current, voltage and temperature, losses and junction temperature. Pins: c = collector, g = gate, e = emitter.",
        vec![pin("c", Side::Top), pin("g", Side::Left), pin("e", Side::Bottom), heat_interface(Side::Right)],
        semi_params("igbt"),
    ));
    // ---------------------------------------------------------------- analog / logic transistors
    let logic_mos_params = |is_pmos: bool| -> Vec<ParamDef> {
        let presets = if is_pmos { PMOS_PRESETS } else { NMOS_PRESETS };
        let def_preset = if is_pmos { "Generic 180 nm PMOS" } else { "Generic 180 nm NMOS" };
        vec![
            choice("preset", "Device data", "Main", presets, def_preset),
            num("w", "Channel width W", "Geometry", "m", if is_pmos { 2e-6 } else { 1e-6 }),
            num("l", "Channel length L", "Geometry", "m", 180e-9),
            num("mult", "Multiplier M", "Geometry", "-", 1.0),
            num("vth0", "Zero-bias threshold V_th0", "EKV Model", "V", if is_pmos { -0.45 } else { 0.45 }),
            num("mu0", "Carrier mobility μ_0", "EKV Model", "m²/(V·s)", if is_pmos { 0.015 } else { 0.045 }).when("preset", &["Custom"]),
            num("tox", "Oxide thickness t_ox", "EKV Model", "m", 4.0e-9).when("preset", &["Custom"]),
            num("gamma", "Body-effect coefficient γ", "EKV Model", "V^0.5", if is_pmos { 0.45 } else { 0.42 }).when("preset", &["Custom"]),
            num("phi_f", "Surface potential 2φ_F", "EKV Model", "V", 0.7).when("preset", &["Custom"]),
            num("lambda", "Channel-length modulation λ", "EKV Model", "1/V", 0.1).when("preset", &["Custom"]),
            num("vsat", "Saturation velocity v_sat", "EKV Model", "m/s", if is_pmos { 8.0e4 } else { 1.0e5 }).when("preset", &["Custom"]),
            num("theta", "Mobility degradation θ", "EKV Model", "1/V", 0.2).when("preset", &["Custom"]),
            num("dibl", "DIBL coefficient η", "EKV Model", "-", 0.05).when("preset", &["Custom"]),
            num("alpha_vth", "Threshold tempco α_Vth", "Thermal", "V/K", if is_pmos { 1.5e-3 } else { -1.5e-3 }).when("preset", &["Custom"]),
            num("k_mu", "Mobility temperature exponent k_μ", "Thermal", "-", 1.5).when("preset", &["Custom"]),
            num("cj0", "Junction capacitance C_j0", "Capacitance", "F/m²", 1.0e-3).when("preset", &["Custom"]),
            num("cgso", "Gate-source overlap C_gso", "Capacitance", "F/m", 2.0e-10).when("preset", &["Custom"]),
            num("cgdo", "Gate-drain overlap C_gdo", "Capacitance", "F/m", 2.0e-10).when("preset", &["Custom"]),
            num("cgbo", "Gate-bulk overlap C_gbo", "Capacitance", "F/m", 0.0).when("preset", &["Custom"]),
            boolean("thermal", "Self-heating model", "Thermal", false),
            num("rth_jc", "R_th junction → case", "Thermal", "K/W", 100.0).when("thermal", &["true"]),
            num("r_ca", "R_th case → ambient", "Thermal", "K/W", 50.0).when("thermal", &["true"]),
            num("c_th", "Thermal capacitance C_th", "Thermal", "J/K", 1.0e-3).when("thermal", &["true"]),
            text("device_json", "Device JSON (omp-device/v1)", "Device data", "").help("Optional omp-device/v1 JSON payload overriding the preset and model parameters."),
        ]
    };
    v.push(ce(
        "el_nmos",
        "NMOS Transistor (4-pin)",
        "M_n",
        "4-terminal enhancement NMOS transistor (d, g, s, b) using the charge-conserving EKV v2.6 compact model (subthreshold, moderate, and strong inversion, velocity saturation, DIBL, body effect, Ward–Dutton channel charges, overlap and body-diode junction capacitances).",
        vec![pin("d", Side::Top), pin("g", Side::Left), pin("s", Side::Bottom), pin("b", Side::Right), heat_interface(Side::Bottom)],
        logic_mos_params(false),
    ));
    v.push(ce(
        "el_pmos",
        "PMOS Transistor (4-pin)",
        "M_p",
        "4-terminal enhancement PMOS transistor (d, g, s, b) using the charge-conserving EKV v2.6 compact model (subthreshold, moderate, and strong inversion, velocity saturation, DIBL, body effect, Ward–Dutton channel charges, overlap and body-diode junction capacitances).",
        vec![pin("d", Side::Bottom), pin("g", Side::Left), pin("s", Side::Top), pin("b", Side::Right), heat_interface(Side::Bottom)],
        logic_mos_params(true),
    ));
    let bjt_params = |is_pnp: bool| -> Vec<ParamDef> {
        let presets = if is_pnp { PNP_PRESETS } else { NPN_PRESETS };
        let def_preset = if is_pnp { "Generic Small-Signal PNP" } else { "Generic Small-Signal NPN" };
        vec![
            choice("preset", "Device data", "Main", presets, def_preset),
            num("is", "Transport saturation current I_S", "Gummel-Poon", "A", 1.0e-14).when("preset", &["Custom"]),
            num("bf", "Forward current gain β_F", "Gummel-Poon", "-", if is_pnp { 120.0 } else { 150.0 }).when("preset", &["Custom"]),
            num("br", "Reverse current gain β_R", "Gummel-Poon", "-", 2.0).when("preset", &["Custom"]),
            num("nf", "Forward emission N_F", "Gummel-Poon", "-", 1.0).when("preset", &["Custom"]),
            num("nr", "Reverse emission N_R", "Gummel-Poon", "-", 1.0).when("preset", &["Custom"]),
            num("vaf", "Forward Early voltage V_AF", "Gummel-Poon", "V", if is_pnp { 80.0 } else { 100.0 }).when("preset", &["Custom"]),
            num("var", "Reverse Early voltage V_AR", "Gummel-Poon", "V", 0.0).when("preset", &["Custom"]),
            num("ikf", "Forward knee current I_KF", "Gummel-Poon", "A", 0.1).when("preset", &["Custom"]),
            num("rb", "Base ohmic resistance R_B", "Parasitics", "Ω", 10.0).when("preset", &["Custom"]),
            num("rc", "Collector ohmic resistance R_C", "Parasitics", "Ω", 1.0).when("preset", &["Custom"]),
            num("re", "Emitter ohmic resistance R_E", "Parasitics", "Ω", 0.5).when("preset", &["Custom"]),
            num("cje", "B-E depletion capacitance C_je", "Capacitance", "F", 4.0e-12).when("preset", &["Custom"]),
            num("cjc", "B-C depletion capacitance C_jc", "Capacitance", "F", 2.0e-12).when("preset", &["Custom"]),
            num("tf", "Forward transit time τ_F", "Capacitance", "s", 2.0e-10).when("preset", &["Custom"]),
            num("tr", "Reverse transit time τ_R", "Capacitance", "s", 5.0e-9).when("preset", &["Custom"]),
            num("eg", "Bandgap energy E_g", "Thermal", "eV", 1.11).when("preset", &["Custom"]),
            num("xti", "Saturation temp exponent XTI", "Thermal", "-", 3.0).when("preset", &["Custom"]),
            num("xtb", "Beta temp exponent XTB", "Thermal", "-", 1.5).when("preset", &["Custom"]),
            boolean("thermal", "Self-heating model", "Thermal", false),
            num("rth_jc", "R_th junction → case", "Thermal", "K/W", 80.0).when("thermal", &["true"]),
            num("r_ca", "R_th case → ambient", "Thermal", "K/W", 40.0).when("thermal", &["true"]),
            num("c_th", "Thermal capacitance C_th", "Thermal", "J/K", 5.0e-3).when("thermal", &["true"]),
            text("device_json", "Device JSON (omp-device/v1)", "Device data", "").help("Optional omp-device/v1 JSON payload overriding the preset and model parameters."),
        ]
    };
    v.push(ce(
        "el_npn",
        "NPN BJT",
        "Q_n",
        "NPN bipolar junction transistor (c, b, e) with Gummel–Poon / Ebers–Moll transport currents, Early and Kirk high-injection effects, ohmic terminal resistances, depletion and transit charges, and temperature scaling.",
        vec![pin("c", Side::Top), pin("b", Side::Left), pin("e", Side::Bottom), heat_interface(Side::Right)],
        bjt_params(false),
    ));
    v.push(ce(
        "el_pnp",
        "PNP BJT",
        "Q_p",
        "PNP bipolar junction transistor (c, b, e) with Gummel–Poon / Ebers–Moll transport currents, Early and Kirk high-injection effects, ohmic terminal resistances, depletion and transit charges, and temperature scaling.",
        vec![pin("c", Side::Bottom), pin("b", Side::Left), pin("e", Side::Top), heat_interface(Side::Right)],
        bjt_params(true),
    ));
    // ---------------------------------------------------------------- analog & mixed-signal ICs / logic
    v.push(ce(
        "el_opamp",
        "Op-Amp",
        "▷",
        "Single-pole slew-rate-limited operational amplifier macromodel with finite open-loop gain A_0, GBW, slew rate SR, input R_in || C_in, input offset V_os, rail-clamped output behind R_out, and quiescent/load rail current.",
        vec![pin("inp", Side::Left), pin("inm", Side::Left), pin("out", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom), heat_interface(Side::Bottom)],
        {
            let mut p = vec![
                num("a0", "Open-loop DC gain A_0", "Main", "-", 1.0e5),
                num("gbw", "Gain-bandwidth product GBW", "Main", "Hz", 10.0e6),
                num("sr", "Slew rate SR", "Main", "V/s", 1.0e7),
                num("rin", "Differential input resistance R_in", "Main", "Ω", 1.0e12),
                num("cin", "Differential input capacitance C_in", "Main", "F", 2.0e-12),
                num("rout", "Output resistance R_out", "Main", "Ω", 50.0),
                num("vos", "Input offset voltage V_os", "Main", "V", 0.0),
                num("vdrop", "Rail saturation headroom V_drop", "Rails", "V", 0.1),
                boolean("rail_powered", "Powered by vdd / vss pins", "Rails", true),
                num("vdd_nom", "Nominal V_DD (when unpowered)", "Rails", "V", 15.0).when("rail_powered", &["false"]),
                num("vss_nom", "Nominal V_SS (when unpowered)", "Rails", "V", -15.0).when("rail_powered", &["false"]),
                num("iq", "Quiescent supply current I_Q", "Rails", "A", 1.0e-3),
            ];
            p.extend(heat_params(0.5, 50.0, 0.0));
            p
        },
    ));
    v.push(ce(
        "el_comparator",
        "Comparator",
        "⚖",
        "Behavioral analog comparator with hysteresis band, propagation delay t_pd, and push-pull or open-drain output stage.",
        vec![pin("inp", Side::Left), pin("inm", Side::Left), pin("out", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom)],
        vec![
            boolean("open_drain", "Open-drain output", "Main", false),
            num("tpd", "Propagation delay t_pd", "Main", "s", 10.0e-9),
            num("hyst", "Hysteresis voltage", "Main", "V", 5.0e-3),
            num("vos", "Input offset voltage V_os", "Main", "V", 0.0),
            num("rout", "Output resistance R_out", "Main", "Ω", 20.0),
            num("cin", "Input capacitance C_in", "Main", "F", 2.0e-12),
            num("cout", "Output capacitance C_out", "Main", "F", 5.0e-15),
            boolean("rail_powered", "Powered by vdd / vss pins", "Rails", true),
            num("vdd_nom", "Nominal V_DD", "Rails", "V", 5.0).when("rail_powered", &["false"]),
            num("vss_nom", "Nominal V_SS", "Rails", "V", 0.0).when("rail_powered", &["false"]),
        ],
    ));
    v.push(ce(
        "el_schmitt",
        "Schmitt Trigger",
        "⊓⊔",
        "Single-ended Schmitt trigger buffer/inverter with normalized upper/lower hysteresis thresholds V_T+ and V_T-.",
        vec![pin("in", Side::Left), pin("out", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom)],
        vec![
            boolean("inverting", "Inverting", "Main", true),
            num("vtp_frac", "Upper threshold V_T+ / (V_DD − V_SS)", "Main", "-", 0.65),
            num("vtn_frac", "Lower threshold V_T− / (V_DD − V_SS)", "Main", "-", 0.35),
            num("tpd", "Propagation delay t_pd", "Main", "s", 2.0e-9),
            num("rout", "Output resistance R_out", "Main", "Ω", 50.0),
            num("cin", "Input capacitance C_in", "Main", "F", 10.0e-15),
            num("cout", "Output capacitance C_out", "Main", "F", 10.0e-15),
            boolean("rail_powered", "Powered by vdd / vss pins", "Rails", true),
            num("vdd_nom", "Nominal V_DD", "Rails", "V", 1.8).when("rail_powered", &["false"]),
            num("vss_nom", "Nominal V_SS", "Rails", "V", 0.0).when("rail_powered", &["false"]),
        ],
    ));
    v.push(ce(
        "el_gate",
        "Logic Gate",
        "&",
        "Behavioral CMOS / tri-state logic gate (NOT, BUF, AND, NAND, OR, NOR, XOR, XNOR, MUX2, TRI) with asymmetric propagation delays t_pLH / t_pHL, input R_in || C_in, pull-up/pull-down drive impedances, and supply rail current.",
        vec![pin("a", Side::Left), pin("b", Side::Left), pin("c", Side::Left), pin("d", Side::Left), pin("en", Side::Top), pin("out", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom), heat_interface(Side::Bottom)],
        {
            let mut p = vec![
                choice("func", "Logic function", "Main", &["NOT", "BUF", "AND", "NAND", "OR", "NOR", "XOR", "XNOR", "MUX2", "TRI"], "NAND"),
                int("n_in", "Number of inputs (2..4)", "Main", 2),
                num("vil_frac", "V_IL / (V_DD − V_SS)", "Thresholds", "-", 0.3),
                num("vih_frac", "V_IH / (V_DD − V_SS)", "Thresholds", "-", 0.7),
                num("tp_lh", "Low-to-high delay t_pLH", "Timing", "s", 100.0e-12),
                num("tp_hl", "High-to-low delay t_pHL", "Timing", "s", 100.0e-12),
                num("rout_p", "Pull-up resistance R_out,p", "Drive", "Ω", 100.0),
                num("rout_n", "Pull-down resistance R_out,n", "Drive", "Ω", 100.0),
                num("cin", "Input capacitance C_in", "Drive", "F", 5.0e-15),
                num("cout", "Output capacitance C_out", "Drive", "F", 5.0e-15),
                boolean("internal_rails", "Use internal nominal rails", "Rails", false),
                num("vdd_nom", "Nominal V_DD", "Rails", "V", 1.8).when("internal_rails", &["true"]),
                num("vss_nom", "Nominal V_SS", "Rails", "V", 0.0).when("internal_rails", &["true"]),
            ];
            p.extend(heat_params(1.0e-3, 100.0, 0.0));
            p
        },
    ));
    v.push(ce(
        "el_dff",
        "D Flip-Flop",
        "DFF",
        "Edge-triggered D flip-flop with optional async/sync reset, async set, complementary outputs (q, qn), and setup/hold timing violation detection.",
        vec![pin("d", Side::Left), pin("clk", Side::Left), pin("rst", Side::Left), pin("set", Side::Left), pin("q", Side::Right), pin("qn", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom), heat_interface(Side::Bottom)],
        {
            let mut p = vec![
                choice("edge", "Clock edge", "Main", &["Rising", "Falling"], "Rising"),
                choice("reset_mode", "Reset mode", "Main", &["None", "Async High", "Async Low", "Sync High"], "None"),
                num("t_setup", "Setup time t_setup", "Timing", "s", 50.0e-12),
                num("t_hold", "Hold time t_hold", "Timing", "s", 30.0e-12),
                num("tp_cq", "Clock-to-Q delay t_pCQ", "Timing", "s", 150.0e-12),
                num("rout", "Output resistance R_out", "Drive", "Ω", 100.0),
                num("cin", "Input capacitance C_in", "Drive", "F", 5.0e-15),
                num("cout", "Output capacitance C_out", "Drive", "F", 5.0e-15),
                boolean("init_q", "Initial Q state", "Initial state", false),
                boolean("internal_rails", "Use internal nominal rails", "Rails", false),
                num("vdd_nom", "Nominal V_DD", "Rails", "V", 1.8).when("internal_rails", &["true"]),
                num("vss_nom", "Nominal V_SS", "Rails", "V", 0.0).when("internal_rails", &["true"]),
            ];
            p.extend(heat_params(1.0e-3, 100.0, 0.0));
            p
        },
    ));
    v.push(ce(
        "el_dlatch",
        "D Latch",
        "DLT",
        "Level-sensitive D latch with optional async reset and complementary outputs (q, qn).",
        vec![pin("d", Side::Left), pin("en", Side::Left), pin("rst", Side::Left), pin("q", Side::Right), pin("qn", Side::Right), pin("vdd", Side::Top), pin("vss", Side::Bottom), heat_interface(Side::Bottom)],
        {
            let mut p = vec![
                boolean("active_high", "Enable active high", "Main", true),
                num("tp_dq", "D-to-Q delay t_pDQ", "Timing", "s", 120.0e-12),
                num("tp_enq", "Enable-to-Q delay t_pENQ", "Timing", "s", 120.0e-12),
                num("rout", "Output resistance R_out", "Drive", "Ω", 100.0),
                num("cin", "Input capacitance C_in", "Drive", "F", 5.0e-15),
                num("cout", "Output capacitance C_out", "Drive", "F", 5.0e-15),
                boolean("init_q", "Initial Q state", "Initial state", false),
                boolean("internal_rails", "Use internal nominal rails", "Rails", false),
                num("vdd_nom", "Nominal V_DD", "Rails", "V", 1.8).when("internal_rails", &["true"]),
                num("vss_nom", "Nominal V_SS", "Rails", "V", 0.0).when("internal_rails", &["true"]),
            ];
            p.extend(heat_params(1.0e-3, 100.0, 0.0));
            p
        },
    ));
    v.push(ce(
        "el_clock",
        "Clock Generator",
        "CLK",
        "Digital clock generator with configurable frequency, duty ratio, voltage levels, rise/fall times, delay, optional deterministic RMS cycle jitter, and output resistance.",
        vec![pin("out", Side::Right), pin("vss", Side::Bottom)],
        vec![
            num("freq", "Clock frequency", "Main", "Hz", 100.0e6),
            num("duty", "Duty cycle", "Main", "-", 0.5),
            num("v_lo", "Low voltage V_lo", "Levels", "V", 0.0),
            num("v_hi", "High voltage V_hi", "Levels", "V", 1.8),
            num("tr", "Rise time t_r", "Timing", "s", 50.0e-12),
            num("tf", "Fall time t_f", "Timing", "s", 50.0e-12),
            num("delay", "Initial delay", "Timing", "s", 0.0),
            num("jitter_rms", "RMS cycle jitter", "Timing", "s", 0.0),
            num("rout", "Output resistance R_out", "Drive", "Ω", 10.0),
        ],
    ));
    v.push(ce(
        "el_pattern",
        "Digital Pattern Source",
        "PAT",
        "Multi-bit digital pattern generator (1..8 bits, pins b0..b7; pins b1..b7 optional depending on width) supporting binary, hex, and decimal word sequences.",
        vec![
            pin("b0", Side::Right), pin("b1", Side::Right), pin("b2", Side::Right), pin("b3", Side::Right),
            pin("b4", Side::Right), pin("b5", Side::Right), pin("b6", Side::Right), pin("b7", Side::Right),
            pin("vss", Side::Bottom),
        ],
        vec![
            int("width", "Bus width (1..8)", "Main", 4),
            num("f_bit", "Bit / word rate", "Main", "Hz", 100.0e6),
            text("pattern", "Pattern sequence", "Main", "0,1,2,3"),
            boolean("repeat", "Repeat sequence", "Main", true),
            num("v_lo", "Low voltage V_lo", "Levels", "V", 0.0),
            num("v_hi", "High voltage V_hi", "Levels", "V", 1.8),
            num("tr", "Rise time t_r", "Timing", "s", 50.0e-12),
            num("tf", "Fall time t_f", "Timing", "s", 50.0e-12),
            num("rout", "Output resistance R_out", "Drive", "Ω", 10.0),
        ],
    ));
    v.push(ce(
        "el_adc",
        "ADC (Analog → Digital)",
        "ADC",
        "N-bit analog-to-digital converter sampling (in − vref_n) on rising clk edges (or periodic ts > 0) and driving digital bit pins b0..b7 (optional) plus normalized signal output sig_out.",
        vec![
            pin("in", Side::Left), pin("vref_n", Side::Bottom), pin("clk", Side::Left),
            pin("b0", Side::Right), pin("b1", Side::Right), pin("b2", Side::Right), pin("b3", Side::Right),
            pin("b4", Side::Right), pin("b5", Side::Right), pin("b6", Side::Right), pin("b7", Side::Right),
            sig("sig_out", Side::Right),
        ],
        vec![
            int("bits", "Resolution (bits)", "Main", 8),
            num("v_fs", "Full-scale voltage V_fs", "Main", "V", 1.8),
            num("v_ref_lo", "Lower reference offset", "Main", "V", 0.0),
            num("v_lo", "Digital output V_lo", "Levels", "V", 0.0),
            num("v_hi", "Digital output V_hi", "Levels", "V", 1.8),
            num("ts", "Periodic sample interval (0 = clk pin)", "Timing", "s", 0.0),
            num("rout", "Bit output resistance R_out", "Drive", "Ω", 50.0),
            num("cin", "Analog input capacitance C_in", "Drive", "F", 10.0e-15),
            num("tr", "Bit output rise/fall time t_r", "Timing", "s", 50.0e-12),
        ],
    ));
    v.push(ce(
        "el_dac",
        "DAC (Digital → Analog)",
        "DAC",
        "N-bit digital-to-analog converter reconstructing the analog output voltage relative to vref_n. When sig_in is wired (for example to the sig_out of an ADC) the normalized word in [0, 1] sets the code (code = round(word * (2^N − 1))) and the bit pins are ignored; otherwise the code is read from the digital bit pins b0..b7.",
        vec![
            pin("b0", Side::Left), pin("b1", Side::Left), pin("b2", Side::Left), pin("b3", Side::Left),
            pin("b4", Side::Left), pin("b5", Side::Left), pin("b6", Side::Left), pin("b7", Side::Left),
            sig("sig_in", Side::Left), pin("out", Side::Right), pin("vref_n", Side::Bottom),
        ],
        vec![
            int("bits", "Resolution (bits)", "Main", 8),
            num("v_fs", "Full-scale voltage V_fs", "Main", "V", 1.8),
            num("v_ref_lo", "Lower reference offset", "Main", "V", 0.0),
            num("v_th", "Digital input threshold V_th", "Levels", "V", 0.9),
            boolean("full_scale_max", "Full-scale code = 2^N − 1", "Main", false),
            num("rout", "Analog output resistance R_out", "Drive", "Ω", 50.0),
            num("tr", "Output settling time t_r", "Timing", "s", 1.0e-9),
            num("cin", "Bit input capacitance C_in", "Drive", "F", 5.0e-15),
        ],
    ));
    // ---------------------------------------------------------------- saturable magnetics
    v.push(ce(
        "el_saturable_inductor",
        "Saturable Inductor",
        "∿B",
        "Nonlinear saturable inductor with Core B–H reluctance curve, monotone PCHIP ψ(i) table, or smooth L_diff(i) saturation, plus series copper resistance R(T) and Steinmetz/eddy core loss.",
        two_pin_heat(),
        {
            let mut p = vec![
                choice("model", "Saturation model", "Main", &["Smooth L(i)", "Core B-H", "Flux table psi(i)"], "Smooth L(i)"),
                num("l0", "Unsaturated inductance L_0", "Main", "H", 10.0e-3).when("model", &["Smooth L(i)"]),
                num("l_inf", "Saturated inductance L_∞", "Main", "H", 1.0e-3).when("model", &["Smooth L(i)"]),
                num("i_sat", "Saturation current I_sat", "Main", "A", 5.0).when("model", &["Smooth L(i)"]),
                num("sat_n", "Saturation sharpness exponent n", "Main", "-", 1.0).when("model", &["Smooth L(i)"]),
                choice("material", "Core material", "Core", &["M19 Silicon Steel", "MnZn power ferrite", "Custom B-H"], "M19 Silicon Steel").when("model", &["Core B-H"]),
                func("bh_table", "Core B(H) curve", "Core", "H [A/m]", "B [T]", FnSpec::Table { pts: vec![[0.0, 0.0], [100.0, 0.7], [500.0, 1.4], [5000.0, 1.75], [50000.0, 1.95]] }).when("model", &["Core B-H"]).when("material", &["Custom B-H"]),
                num("n_turns", "Turns N", "Core", "-", 100.0).when("model", &["Core B-H"]),
                num("a_c", "Core cross-section A_c", "Core", "m²", 2.0e-4).when("model", &["Core B-H"]),
                num("l_c", "Core path length l_c", "Core", "m", 0.10).when("model", &["Core B-H"]),
                num("gap", "Air gap length g", "Core", "m", 0.0).when("model", &["Core B-H"]),
                num("k_stack", "Stacking factor", "Core", "-", 0.95).when("model", &["Core B-H"]),
                func("psi_table", "Flux linkage ψ(i)", "Main", "i [A]", "ψ [Wb]", FnSpec::Table { pts: vec![[0.0, 0.0], [2.0, 0.02], [5.0, 0.035], [20.0, 0.05]] }).when("model", &["Flux table psi(i)"]),
                num("r", "Winding resistance R", "Electrical", "Ω", 0.1),
                num("ic", "Initial current", "Initial state", "A", 0.0),
                num("k_steinmetz", "Steinmetz constant k_i", "Core loss", "-", 0.0),
                num("alpha", "Steinmetz frequency exponent α", "Core loss", "-", 1.5),
                num("beta", "Steinmetz flux exponent β", "Core loss", "-", 2.2),
                num("k_eddy", "Eddy-current coefficient k_e", "Core loss", "-", 0.0),
            ];
            p.extend(heat_params(5.0, 10.0, 0.00393));
            p
        },
    ));
    v.push(ce(
        "el_solenoid",
        "Solenoid Actuator",
        "⌸",
        "Electro-mechanical solenoid actuator with nonlinear core reluctance / 2D flux LUT ψ(i, x), co-energy electromagnetic force F_em, internal plunger mass-spring-damper-stop mechanics, or translational Shaft coupling.",
        vec![pin("p", Side::Left), pin("n", Side::Left), interface("shaft", Domain::Shaft, false, Side::Right), housing_interface(Side::Right), heat_interface(Side::Bottom), sig("sense", Side::Top)],
        {
            let mut p = vec![
                choice("mag_mode", "Magnetic model", "Magnetic", &["Analytic reluctance", "2D LUT"], "Analytic reluctance"),
                choice("material", "Core material", "Magnetic", &["M19 Silicon Steel", "MnZn power ferrite", "Custom B-H"], "M19 Silicon Steel").when("mag_mode", &["Analytic reluctance"]),
                func("bh_table", "Core B(H) curve", "Magnetic", "H [A/m]", "B [T]", FnSpec::Table { pts: vec![[0.0, 0.0], [100.0, 0.7], [500.0, 1.4], [5000.0, 1.75], [50000.0, 1.95]] }).when("mag_mode", &["Analytic reluctance"]).when("material", &["Custom B-H"]),
                num("n_turns", "Turns N", "Magnetic", "-", 300.0).when("mag_mode", &["Analytic reluctance"]),
                num("a_c", "Core area A_c", "Magnetic", "m²", 2.0e-4).when("mag_mode", &["Analytic reluctance"]),
                num("l_c", "Core length l_c", "Magnetic", "m", 0.10).when("mag_mode", &["Analytic reluctance"]),
                num("k_stack", "Stacking factor", "Magnetic", "-", 0.95).when("mag_mode", &["Analytic reluctance"]),
                num("a_g", "Air-gap area A_g", "Magnetic", "m²", 2.0e-4).when("mag_mode", &["Analytic reluctance"]),
                num("g0", "Nominal gap g_0", "Magnetic", "m", 0.5e-3).when("mag_mode", &["Analytic reluctance"]),
                num("g_min", "Minimum gap floor g_min", "Magnetic", "m", 5.0e-5).when("mag_mode", &["Analytic reluctance"]),
                num("gap_sign", "Gap sign (+1 opens with +x)", "Magnetic", "-", 1.0).when("mag_mode", &["Analytic reluctance"]),
                num("r_leak", "Parasitic sleeve reluctance", "Magnetic", "1/H", 0.0).when("mag_mode", &["Analytic reluctance"]),
                num("l_leak", "Leakage inductance L_leak", "Magnetic", "H", 1.0e-3).when("mag_mode", &["Analytic reluctance"]),
                text("psi_lut", "2D Flux LUT ψ(i, x) JSON", "Magnetic", "").when("mag_mode", &["2D LUT"]),
                text("force_lut", "2D Force LUT F(i, x) JSON (optional)", "Magnetic", "").when("mag_mode", &["2D LUT"]),
                num("r", "Coil resistance R", "Electrical", "Ω", 4.0),
                num("mass", "Plunger mass", "Mechanics", "kg", 0.05),
                num("k_spring", "Return spring stiffness", "Mechanics", "N/m", 400.0),
                num("x_rest", "Spring rest position", "Mechanics", "m", 5.0e-3),
                num("b", "Viscous damping", "Mechanics", "N·s/m", 2.0),
                num("x_min", "Minimum stroke x_min", "Mechanics", "m", 0.0),
                num("x_max", "Maximum stroke x_max", "Mechanics", "m", 6.0e-3),
                num("k_stop", "End-stop stiffness", "Mechanics", "N/m", 1.0e6),
                num("c_stop", "End-stop damping", "Mechanics", "N·s/m", 50.0),
                func("load", "External force", "Mechanics", "t [s]", "N", FnSpec::Const { v: 0.0 }),
                num("x0", "Initial stroke", "Initial state", "m", 5.0e-3),
                num("w0", "Initial velocity", "Initial state", "m/s", 0.0),
                housing_axis("Mechanics"),
            ];
            p.extend(heat_params(10.0, 8.0, 0.00393));
            p
        },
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
        p.push(choice("ctrl", "Open-loop mode (without controller)", "Converter", &["Complementary legs (duty)", "Zero", SQUARE_WAVE], "Complementary legs (duty)").help("Complementary legs: bipolar PWM with the duty ratio below. Square wave (phase shift): switching model only; both legs run at 50 % duty in anti-phase, so the output is a ±V_dc square wave at the switching frequency, delayed against the common switching clock by the phase shift below (dual-active-bridge operation; every bridge in this mode shares the same clock, the carrier is a sawtooth). A dual-active-bridge controller wired to the cmd interface sets the phase shift instead."));
        p.push(func("shift", "Phase shift (square wave)", "Converter", "t [s]", "deg", FnSpec::Const { v: 0.0 }).help("Delay of the output square wave against the common switching clock as a function of time, in degrees of the switching period (180° = half a period); the power flow of a dual active bridge is positive when the bridge on the power-source side leads.").when("ctrl", &[SQUARE_WAVE]));
        p.push(func("duty", "Duty ratio of leg A", "Converter", "t [s]", "-", FnSpec::Const { v: 0.75 }).help("Leg B uses 1 − duty (bipolar PWM): the mean output voltage is (2·duty − 1)·V_dc."));
        v.push(ce(
            "el_hbridge",
            "H-Bridge",
            "H",
            "Full bridge (two legs) for DC motors and DC/DC converters. Duty ratio from a function of time or a DC drive controller wired to the 'cmd' interface.",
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
            "Two-level three-phase voltage-source inverter (three legs) with PWM modulator (carrier PWM with SPWM, SVPWM or DPWM). Voltage references come from a drive controller (FOC, V/Hz) wired to the 'cmd' interface, or open loop (sinusoidal reference).",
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
            num("psif", "Permanent magnet flux ψ_f", "Main", "Wb", 0.545).when("preset", &["Custom"]).help("Peak flux linkage of one phase (amplitude-invariant dq model): the no-load phase voltage amplitude is p·ω·ψ_f. From a datasheet back-EMF constant K_e in V (line-to-line RMS) per 1000 rpm: ψ_f = K_e·√2/√3 / (p·1000·2π/60). Torque T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q) with peak currents."),
            text("machine_lut", "Machine LUT JSON (inline)", "FEA Map", "").help("Optional MachineLut JSON payload exported from Tier-1 FEA (psi_d, psi_q, torque, and optional stator_core_loss_w, rotor_loss_w, winding_ac_loss_w over id_grid × iq_grid × angles_rad). When non-empty (or when lut_file is set), runs mapped-machine mode with bilinear/trilinear interpolation, incremental saturation inductances, and component-resolved losses fed to the heat interface; leave empty for the standard constant-(L_d, L_q, ψ_f) model."),
            text("lut_file", "Machine LUT JSON file", "FEA Map", "").help("Optional path to a MachineLut JSON file exported from Tier-1 FEA (used when machine_lut is empty)."),
            num("th0", "Initial rotor angle (electrical)", "Initial state", "deg", 0.0),
        ];
        p.extend(mech_params(PMSM_PRESETS, "j"));
        p.extend(heat_params(600.0, 0.4, 0.0039));
        v.push(ce(
            "el_pmsm",
            "PMSM",
            "Ⓜ",
            "Permanent-magnet synchronous machine (PMSM): dq model with flux-linkage states and magnetic saliency (or optional FEA MachineLut nonlinear flux, torque, and loss maps), star connected. Wire the shaft interface to a mechanical shaft and the rotor becomes part of the mechanical model: the electromagnetic torque drives the shaft, and the shaft speed is read back. Otherwise the built-in rotor mechanics (inertia, friction, load) apply. The 'sense' interface gives a controller access to currents, angle and speed.",
            machine_interfaces(),
            p,
        ));
    }
    {
        let mut p = vec![
            choice("preset", "Machine data", "Main", IM_PRESETS, "2.2 kW / 400 V / 50 Hz (generic)"),
            int("pp", "Pole pairs", "Main", 2).when("preset", &["Custom"]),
            num("rs", "Stator resistance R_s", "Main", "Ω", 3.7).when("preset", &["Custom"]),
            num("rr", "Rotor resistance R_R (inverse-Γ)", "Main", "Ω", 2.1).when("preset", &["Custom"]).help("Inverse-Γ rotor resistance per phase (star equivalent). From T-equivalent data (R_r′, L_ls, L_lr′, L_m): γ = L_m/(L_m + L_lr′), R_R = γ²·R_r′."),
            num("lsgm", "Leakage inductance L_σ (inverse-Γ)", "Main", "H", 0.021).when("preset", &["Custom"]).help("Total leakage inductance of the inverse-Γ model: L_σ = L_ls + γ·L_lr′ with γ = L_m/(L_m + L_lr′) from T-equivalent data."),
            num("lm", "Magnetizing inductance L_M (inverse-Γ)", "Main", "H", 0.224).when("preset", &["Custom"]).help("Inverse-Γ magnetizing inductance: L_M = γ·L_m with γ = L_m/(L_m + L_lr′) from T-equivalent data."),
        ];
        p.extend(mech_params(IM_PRESETS, "j"));
        p.extend(heat_params(500.0, 0.5, 0.0039));
        v.push(ce(
            "el_induction",
            "Induction Motor",
            "Ⓘ",
            "Squirrel-cage induction machine, inverse-Γ model in stationary coordinates (stator and rotor flux states), star connected. Shaft coupling like the PMSM.",
            machine_interfaces(),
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
            vec![pin("p", Side::Left), pin("n", Side::Left), interface("shaft", Domain::Shaft, false, Side::Right), sig("sense", Side::Top), heat_interface(Side::Bottom), housing_interface(Side::Right)],
            p,
        ));
    }
    // ---------------------------------------------------------------- controllers
    v.push(ce(
        "el_foc",
        "FOC Controller (PMSM)",
        "FOC",
        "Field-oriented control (FOC) of a permanent-magnet synchronous machine (PMSM): speed PI → torque → current references (id = 0 or MTPA, optional field weakening) → dq current PI controllers with decoupling and voltage limitation → space-vector PWM (SVPWM) duty ratios. Wire 'meas' to the PMSM's sense interface and 'cmd' to a three-phase inverter. Gains follow from the bandwidths and the machine data (internal-model design).",
        vec![sig("meas", Side::Left), sig("cmd", Side::Right)],
        vec![
            choice("mode", "Control mode", "Main", &["Speed", "Torque"], "Speed"),
            func("ref", "Reference (speed in rpm, or torque in N·m)", "Main", "t [s]", "rpm / N·m", FnSpec::Step { t0: 0.02, y0: 0.0, t1: 0.03, y1: 1000.0 }),
            func("enable", "Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }).help("1 = running, 0 = torque off: the current loops hold zero current and the speed loop is reset (e.g. after a holding brake has engaged). Default: always on."),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 300.0).help("Bandwidth of the dq current loops (internal-model design: k_p = 2π·α_c·L, integral gain cancelling the stator pole R/L): the closed current loop is first order with the time constant 1/(2π·α_c) while the voltage is not limited. Keep it below about a tenth of the sampling frequency."),
            num("alpha_s", "Speed loop bandwidth", "Gains", "Hz", 10.0).help("Speed PI k_p = 2·(2π·α_s)·J_est, k_i = (2π·α_s)²·J_est: a double closed-loop pole at 2π·α_s when J_est is the true inertia. Keep it well below the current loop bandwidth."),
            num("j_est", "Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0).help("Inertia used for the speed controller gains: the total inertia the motor accelerates, rotor plus load (a load behind a gear counts with the square of the speed ratio). 0 takes the machine's rotor inertia attribute, which is right only for the built-in mechanics: with the machine's shaft interface wired that attribute is not part of the dynamics, and the model check warns. An estimate r times the true inertia gives ζ = √r (r > 1 slower and over-damped, r < 1 faster and oscillatory)."),
            num("i_max", "Current limit (amplitude)", "Limits", "A", 10.0).help("Largest amplitude of the dq current vector (peak phase current). The torque reference is limited to the torque of i_max on the MTPA curve (or at the fixed d current); the channel 'current limited' shows when the limit acts."),
            boolean("mtpa", "MTPA (salient machine)", "Limits", true).help("Maximum torque per ampere: the d current of a salient machine (L_d ≠ L_q) is chosen for the least current at the requested torque. Off: the fixed d-axis current reference below, with the q current set for the torque including the reluctance torque of that d current."),
            boolean("fw", "Field weakening", "Limits", false).help("Above base speed the d current is lowered so that the steady-state stator voltage of the requested torque stays at 95 % of the voltage limit (the rest is headroom for the current loops), with the q current recomputed so that the torque is kept. The d current is found from the machine's steady-state voltage equation at every sample (plus a slow integral trim on the commanded voltage) and is bounded by −i_max and by the maximum-torque-per-voltage (MTPV) point; beyond that the q current is reduced (MTPV operation, shown as voltage limited). The drive then follows the voltage / current-limit envelope at 0.95·v_max; the speed loop has no steady-state error wherever the reference speed can be reached. 'id field weakening' is the weakening share of the d current."),
            num("id_ref", "d-axis current reference", "Limits", "A", 0.0).when("mtpa", &["false"]),
            num("k_u", "Voltage utilization", "Limits", "-", 0.95).help("Voltage limit of the current controllers as a share of the linear range of the modulator: v_max = k_u·V_dc/√3 (SVPWM, DPWM) or k_u·V_dc/2 (SPWM), with the measured DC link voltage. 'modulation index' is |v|/(V_dc/√3); 'voltage demand / limit' is the largest |v_unlimited|/v_max over each output interval (≥ 1: limited), 'voltage limited' the 0/1 flag of the same interval."),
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
            func("enable", "Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }).help("1 = running, 0 = output off: zero voltage and frequency (the frequency ramp starts from zero again when the drive is enabled); there is no current loop, so a machine that is still turning is braked by its own back-EMF through the zero-voltage inverter. Default: always on."),
            num("ramp", "Frequency ramp limit", "Main", "Hz/s", 50.0).help("Largest rate of change of the stator frequency (0 = no limit). Channels 'modulation index' (|v|/(V_dc/√3)) 'voltage demand / limit' (|v|/linear range of the modulator, ≥ 1: overmodulated) and the 0/1 flag 'voltage limited' show whether the DC link carries the V/Hz voltage."),
            num("ts", "Sampling time (0 = PWM period)", "Timing", "s", 0.0),
        ],
    ));
    v.push(ce(
        "el_dc_ctrl",
        "DC Drive Controller",
        "PI",
        "Cascaded speed PI → current PI controller of a DC machine behind an H-bridge. Wire 'meas' to the DC motor's sense interface and 'cmd' to the H-bridge.",
        vec![sig("meas", Side::Left), sig("cmd", Side::Right)],
        vec![
            func("ref", "Speed reference", "Main", "t [s]", "rpm", FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.06, y1: 1000.0 }),
            func("enable", "Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }).help("1 = running, 0 = torque off: the current loop holds zero current and the speed loop is reset. Default: always on."),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 400.0).help("Armature current loop (internal-model design, k_p = 2π·α_c·L_a, back-EMF fed forward): first order with the time constant 1/(2π·α_c) while the armature voltage is within ±V_dc."),
            num("alpha_s", "Speed loop bandwidth", "Gains", "Hz", 15.0).help("Speed PI k_p = 2·(2π·α_s)·J_est/k, k_i = (2π·α_s)²·J_est/k: a double closed-loop pole at 2π·α_s when J_est is the true inertia."),
            num("j_est", "Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0).help("Total inertia the motor accelerates, rotor plus load (a load behind a gear counts with the square of the speed ratio). 0 takes the motor's rotor inertia attribute, which is right only for the built-in mechanics: with the shaft interface wired the model check warns. An estimate r times the true inertia gives ζ = √r."),
            num("i_max", "Current limit", "Limits", "A", 5.0).help("Limit of the armature current reference. Channels: 'modulation index' |u|/V_dc, 'voltage demand / limit' (largest |u_unlimited|/V_dc over each output interval, ≥ 1: limited), 'current limited' and 'voltage limited' (0/1 flags)."),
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
            num("iq_ref", "Reactive current reference (q axis)", "Main", "A", 0.0).help("Amplitude of the reactive current: 0 for unity power factor; positive values draw leading (capacitive) current from the grid: the converter then delivers reactive power to the grid (channel 'reactive power' = −1.5·e_d·i_q, negative) and negative values draw lagging (inductive) current."),
            num("l", "Filter inductance L", "Plant data", "H", 1e-3).help("Series inductance between grid and converter per phase (used for the current-loop gains and the decoupling)."),
            num("r", "Filter resistance R", "Plant data", "Ω", 0.01),
            num("c_dc", "DC link capacitance estimate", "Plant data", "F", 2e-3).help("Used for the gains of the DC link voltage loop."),
            num("f_grid", "Nominal grid frequency", "Plant data", "Hz", 60.0).help("Feed-forward frequency of the PLL."),
            num("alpha_c", "Current loop bandwidth", "Gains", "Hz", 400.0).help("dq current loops: k_p = 2π·α_c·L, k_i = (2π·α_c)²·L/4 (closed loop: a double pole at π·α_c, −3 dB near 1.25·α_c, 13.5 % overshoot on a reference step; the reference from the DC voltage loop is smooth). The converter voltage is limited to k_u·V_dc/√3; 'voltage demand / limit' shows the largest demand per limit, 'voltage limited' the 0/1 flag."),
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
        "el_ground" => "Electrical connections: interfaces wired together form a node; the node connected to an Electrical Ground is the 0 V reference. Pins of the same node are shorted. All voltage channels refer to ground.",
        "el_piezo" => "Piezo stack actuator: the clamped capacitance C₀ between p and n and an ideal transformer (n = F_block/V_nom) into a mass–damper–spring loop (force–voltage analogy). Channels: the voltage and current of C₀ (the terminal current is this plus the motional current n·ẋ of the transformer), stack stroke, velocity and elastic force, load-spring force. Wire 'act' to the 'act' interface of a hydraulic Injector Nozzle (needle drive 'Piezo stack (act interface)'): the stack stroke drives the needle and the needle force loads the stack, exchanged once per study step. Resolve the mechanical resonance f₀ = √(k/m)/2π with the circuit step (about 20 steps per period). With the Bouc–Wen hysteresis on, the hysteretic displacement h is advanced over the voltage change of every study step and acts as a force k·h over the next one; the static stroke is x = d·V − h.",
        "el_resistor" | "el_capacitor" | "el_inductor" => "Passive two-terminal element. Channels: voltage (p − n), current (p → n), power / energy. With the self-heating model on, resistors and inductors also give their temperature and (winding) resistance, and the metrics list the average heat dissipation and the peak temperature.",
        "el_vsource" | "el_isource" | "el_pwm" => "Sources use the passive sign convention for their channels: 'current' is the current delivered into the circuit. In the Steady State study the AC magnitude and phase attributes define the small-signal excitation.",
        "el_mosfet" | "el_igbt" | "el_diode" | "el_half_bridge" | "el_hbridge" | "el_inverter3" => "Power semiconductors are piecewise-linear: gate edges of PWM converters are landed on exactly, diode and transistor commutations are located inside the step (the step is repeated up to the crossing), and every other on / off decision is iterated until it is consistent with the circuit solution. After a switching event the circuit is restarted with a second-order, L-stable TR-BDF2 step (no numerical ringing, almost no numerical loss).\n\nLosses:\n• conduction loss from the on-state voltage and current\n• switching energies E_on, E_off (transistor) and E_rr (diode recovery), scaled with current, blocking voltage and junction temperature and evaluated at the switching events\nThe average loss channels are totals over the run divided by the elapsed time. The Foster network turns the losses into a junction temperature that feeds back on the on-state parameters.\n\nWire the heat interface to a heat sink (Heat Transfer components or a painted surface of a thermal FE part) and the case sits at that temperature. The junction is then the case plus the junction → case Foster stages, and the losses flow into the heat sink.",
        "el_pmsm" | "el_induction" | "el_dc_motor" => "Electro-mechanical coupling: wire the shaft interface to a Shaft (or a power-train element). The circuit is advanced in sub-steps within each step of the Run Setup. The motor torque (mean over the step) is applied to the shaft, and the shaft speed is read back with one step of lag. A pure circuit model without mechanical parts runs with the built-in rotor mechanics.\n\nRotor mechanics: with the shaft interface unconnected (or wired to ground only), the built-in mechanics J·dω/dt = T_e − b·ω − T_load − k_fan·ω·|ω| apply with the attributes of the Mechanics group. With the shaft interface wired to a Shaft line, the machine turns with that shaft and the Mechanics attributes (rotor inertia, friction, load torque, fan load, initial speed) are not used: the rotor inertia belongs on the Shaft wired to the machine, loads and friction are components on the shaft line. The same holds for the voice coil (moving mass, suspension) in the transient run.\n\nWith the self-heating model on, the copper loss (R·i²) heats the winding (lumped thermal mass and thermal resistance to the ambient of the Run Setup), and the winding resistance follows the temperature. Channels: winding temperature (°C) and resistance.\n\nThe Chrono coupling is staggered, one exchange per Run Setup step: the machines are re-synchronized with the shaft angle and speed at the start of every step, and the torque is the mean over the step at the extrapolated speed. The electromagnetic damping of a voltage-fed machine (back-EMF: k²/R_a of a DC motor, (Bl)²/R_e of a voice coil, 1.5·p²·ψ²/R_r of an induction machine on a V/Hz drive or sine sources) is also given to Chrono implicitly as a damper on the shaft, with the explicit torque corrected by the same amount, so that a stiff motor on a light shaft stays stable at any step when the estimate reaches two thirds of the true damping (transient runs with the direct solvers; drive-controlled and current-fed machines have no such damping; a series impedance in the supply lowers the true damping below the estimate). With the iterative rigid-body solvers (BB, APGD, PSOR) the exchange stays explicit and needs a step below the electromechanical time constant (DC motor on a voltage source: J·R_a/k²); the model check warns.\n\nIn the AC sweep (Steady State study) three-phase machines are open terminals and a DC motor is its armature R_a + jωL_a (locked rotor, no back-EMF); the DC operating point (Static study) applies the stall torque k·i (DC motor) to a connected shaft.",
        "el_thermostat" => "Thermostat: a two-valued resistance (R_on / R_off) switched by the temperature of the node wired to its heat interface, with a hysteresis band. The node temperature is exchanged once per Run Setup step, so the band T_upper − T_lower should be larger than the temperature change of one step. A heater on a Thermal Mass behind an 'Opens on rising temperature' thermostat cycles between the two temperatures; its duty ratio is the heat loss at the mean temperature divided by the heater power. Channels: contacts closed (1/0), switching operations, sensed temperature (°C).",
        "el_battery" => "Battery equivalent circuit: v = n_s·OCV(SOC) − R0·I − Σ v_k (I discharge positive), dv_k/dt = (R_k·I − v_k)/(R_k·C_k). The RC voltages are integrated exactly for the current of each circuit step, the state of charge by Coulomb counting. Heat: I²·R0 + Σ v_k²/R_k − I·T·dU/dT (per cell × n_s). Wired to a thermal network, the heat goes to that node and the series resistance follows its temperature through α. For thermal runaway studies, wire an Exothermic Reaction (th_reaction, SEI decomposition) to the same node.",
        "el_peltier" => "Thermoelectric module: electrically α·(T_h − T_c) + R·I between p and n; the heat flows Q_c = α·I·T_c − ½·I²·R − K·ΔT (absorbed at the cold side) and Q_h = α·I·T_h + ½·I²·R − K·ΔT (released at the hot side) use the side temperatures of the start of each Run Setup step (Peltier and Joule heat as heat sources of the nodes, the conductance K as a heat path between them). Cooling performance at a given current: maximum ΔT = Z·T_c²/2 with Z = α²/(R·K) at the optimum current α·T_c/R. Generator mode: open-circuit voltage α·ΔT, matched-load power (α·ΔT)²/(4R).",
        "el_pv" => "Photovoltaic module: the single-diode equation is solved for the current inside the device at every Newton iteration of the circuit; I_0 = (I_sc − V_oc/R_sh)/(exp(V_oc/a) − 1) and I_ph = I_sc·(1 + R_s/R_sh) + I_0·(exp(I_sc·R_s/a) − 1) reproduce I_sc and V_oc exactly at standard test conditions. The maximum power point and the fill factor follow from the curve; a directly coupled battery fixes the voltage (no MPP tracking). Wire the heat interface to a Thermal Mass with Convection / Radiation and give the area for the cell temperature to follow the irradiance.",
        "el_voice_coil" => "Moving-coil transducer: the DC machine equations with translational mechanics (force factor Bl in place of the torque constant). Without the shaft interface the built-in mechanics M_ms·ẍ = Bl·i − R_ms·ẋ − K_ms·x − F_ext applies; with the shaft interface wired the Shaft (as a translational coordinate, e.g. through a Shaft–Body Translation) moves the coil. The AC sweep (Steady State study) includes the motional impedance Bl²/(R_ms + jωM_ms + K_ms/jω) of the built-in mechanics, so an Impedance Probe across the coil gives the loudspeaker impedance curve (peak R_e + Bl²/R_ms at f_s).",
        "el_afe_ctrl" | "el_dab_ctrl" => "Converter controllers are sampled-data blocks: at every sampling instant they read the DC link voltages, the sensed grid voltages or converter leg currents and update the duty ratios (active front end) or the phase shift of the secondary bridge (dual active bridge) held for the next period. The converters must use the switching model. Wire 'cmd' to the controlled converter.\n\nLimits: the active front end has the channels 'modulation index' (|v|/(V_dc/√3)), 'voltage demand / limit' (largest |v_unlimited|/v_max over each output interval, ≥ 1: the converter voltage was limited), 'current limited' and 'voltage limited' (0/1 flags of the interval); the dual active bridge has 'phase shift demand / limit' (largest requested share of the maximum power transfer, ≥ 1: limited by d_max, the slew limit or D = ½), 'current limited' and 'phase shift limited' (flags). The integrators of the outer loops stop while the limited inner quantity falls short of the demand, so they do not wind up. A run-log note lists every controller that was limited for more than 1 % of the run.",
        "el_foc" | "el_vhz" | "el_dc_ctrl" => "Controllers are sampled-data blocks: at every sampling instant they read the machine currents, angle and speed and the DC link voltage and update the duty ratios, which are applied from that instant and held over the next period (no computation delay; the FOC rotates its voltage with the rotor angle in the middle of that period). The FOC limits the voltage to the linear range of the modulator: V_dc/√3 (SVPWM, DPWM) or V_dc/2 (SPWM). Wire 'meas' to the machine's sense interface and 'cmd' to the converter.\n\nLimits (channels appended after the control signals): 'modulation index' |v|/(V_dc/√3) (DC drive: |u|/V_dc); 'voltage demand / limit', the largest ratio of the unlimited voltage command to the voltage limit over each output interval (≥ 1: the voltage was limited, even for a few samples); the 0/1 flags 'voltage limited' and 'current limited' of the interval; for the FOC also 'realizable torque', the torque the limited current and voltage can deliver (next to the requested 'torque reference' in torque mode), and 'id field weakening'. The metrics give the share of the run at each limit, and the run log notes every drive limited for more than 1 % of the run.\n\nInertia: with the machine's shaft interface wired, the machine's own inertia attribute is not part of the dynamics (the Shaft line is); set 'Total inertia estimate' of a speed controller to the inertia of that line.",
        "el_nmos" | "el_pmos" => "4-terminal compact EKV v2.6 MOSFET (d, g, s, b) with smooth weak/moderate/strong inversion, DIBL, velocity saturation, Ward–Dutton charge conservation, overlap capacitances, and body diodes.",
        "el_npn" | "el_pnp" => "Gummel–Poon / Ebers–Moll BJT (c, b, e) with transport currents, Early/Kirk effects, ohmic terminal resistances, depletion and transit charges, and temperature scaling.",
        "el_opamp" | "el_comparator" | "el_schmitt" => "Behavioral analog IC macromodels with finite bandwidth/slew rate (op-amp) or hysteresis (comparator, Schmitt trigger) and supply rail coupling.",
        "el_gate" | "el_dff" | "el_dlatch" | "el_clock" | "el_pattern" | "el_adc" | "el_dac" => "Behavioral digital and mixed-signal cells with rail-referenced thresholds, propagation delays, and timing violation monitoring.",
        "el_saturable_inductor" | "el_solenoid" => "Circuit-native nonlinear saturable magnetics with B–H / ψ(i) / 2D LUT saturation, Steinmetz/eddy core losses, and co-energy force.",
        _ => "",
    }
}

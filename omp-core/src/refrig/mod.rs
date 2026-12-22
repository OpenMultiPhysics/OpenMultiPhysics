//! Refrigeration and heat pump cycles (`ref_*` components): vapor-compression loops of real refrigerants
//! with phase change (R-134a, R-744 / CO2 including transcritical operation, R-718 / water, R-50 / methane
//! from Cantera's pure-fluid equations of state; R-290, R-600a, R-32, R-1234yf, R-1234ze(E), R-717, R-410A,
//! R-1233zd(E), R-1336mzz(Z) and the blends R-454B, R-454C, R-513A, R-515B from the Helmholtz library
//! [`crate::fluids`]), coupled to the lumped thermal network (cold
//! rooms, cabinets, water tanks, cascade heat exchanger walls) through the heat interfaces of the heat
//! exchangers and to Chrono shafts (motor- or engine-driven compressors).
//!
//! * [`fluid`]: tabulated refrigerant properties from Cantera or [`crate::fluids`] (blends with temperature
//!   glide: saturation temperature = dew point, subcooling below the bubble point).
//! * [`cycle`]: the quasi-steady cycle of one loop (Newton solve of the ring of components): the Static
//!   study, the quasi-steady Transient model and the design cycle that sizes the dynamic model.
//! * [`dynamic`]: the dynamic loop (mass and energy storage, pressure drops, equalization).
//! * [`rankine`]: the power cycle (Rankine / organic Rankine) of one loop owned by a feed pump: turbine with
//!   Stodola swallowing, pump, and the same heat exchangers.
//! * [`link`]: building the loops from the model, co-simulation with the thermal network and Chrono, channels.
//! * [`eev`]: electronic expansion valve (stepper, characteristic, superheat setpoint).
//! * [`ahri`]: AHRI 540 ten-coefficient compressor maps.
//! * [`frost`]: moist-air coil side of an evaporator (condensation, frost growth, blockage, defrost).
//! * [`hxgeom`]: tube and fin geometry of a heat exchanger: refrigerant inventory and two-phase pressure drop.

pub mod ahri;
pub mod cycle;
pub mod dynamic;
pub mod eev;
pub mod fluid;
pub mod frost;
pub mod hxgeom;
pub mod link;
pub mod rankine;
pub mod safety;
pub mod scop;

use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, choice, func, int, interface, num};
use crate::issue::Issue;
use crate::model::{FnSpec, Project, StudyKind};
use std::collections::{HashMap, HashSet};

/// Whether `kind` is a refrigeration cycle component.
pub fn is_refrig(kind: &str) -> bool {
    crate::library::is_kind_family(kind, "refrig")
}

pub const CLOSURES: &[&str] = &["Condenser subcooling", "Refrigerant charge"];
pub const ETA_V: &[&str] = &["Clearance (re-expansion)", "Constant"];
pub const DRIVES: &[&str] = &["Speed over time", "Thermostat on / off (sensor interface)", "Shaft (shaft interface)"];
pub const SECONDARY: &[&str] = &["Air / liquid stream", "Wall at the heat interface temperature"];
pub const ARRANGEMENTS: &[&str] = &["Cross flow (coil)", "Counter flow", "Parallel flow"];
pub const VALVES: &[&str] = &[
    "Thermostatic (superheat setpoint)",
    "Fixed orifice / capillary tube",
    "High-pressure control (setpoint)",
    "Electronic (stepper motor, superheat controller)",
];
pub const EEV_CHARACT: &[&str] = &["Linear", "Equal percentage"];
pub const PERF: &[&str] = &["Displacement and efficiencies", "AHRI 540 map (10-coefficient polynomials)"];
pub const AHRI_UNITS: &[&str] = &["SI (°C, kg/s, W)", "AHRI imperial (°F, lb/h, W)"];
pub const PUMP_PERF: &[&str] = &["Displacement (positive-displacement pump)", "Head curve (centrifugal pump)"];
pub const PWR_DRIVES: &[&str] = &["Speed over time", "Shaft (shaft interface)"];
pub const TURB_ETA: &[&str] = &["Constant", "Velocity-ratio curve"];
pub const STODOLA: &[&str] = &["Temperature form (ṁ·√T/p)", "Density form (ṁ/√(p·ρ))"];
pub const POWER_FLUID: &str = "R-1233zd(E)";
pub const GEOMETRY: &[&str] = &["Lumped (volume and pressure drop given)", "Tube and fin geometry"];

/// Coefficients as the text of an attribute.
fn coeff_text(c: &[f64; ahri::NC]) -> String {
    c.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(", ")
}

const GEOM_TUBE_FIN: &[&str] = &["Tube and fin geometry"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for heat-exchanger tube-and-fin geometry.
    pub struct RefHxGeomParams {
        geometry: choice("Geometry", "Geometry", GEOMETRY, GEOMETRY[0])
            .help("Lumped: the internal volume and the rated pressure drop are given. Tube and fin: the refrigerant volume follows from the tubes (circuits × length × bore) and, in the dynamic model, the pressure drop of every pass from the two-phase frictional correlation of Müller-Steinhagen and Heck (single-phase parts: Blasius / laminar friction) at the mass flow, states and fluid properties of the design cycle, so charge and pressure drop follow the geometry."),
        circuits: int("Parallel circuits", "Geometry", 4)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Parallel refrigerant paths; the mass flow divides among them."),
        tube_len: num("Tube length per circuit", "Geometry", "m", 8.0)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Total flow length of one parallel refrigerant circuit from header to header."),
        tube_id: num("Tube inner diameter", "Geometry", "mm", 7.0)
            .when("geometry", GEOM_TUBE_FIN)
            .help("≈ 7–8 mm round-tube coils, 3–5 mm microchannel / small-bore."),
        bend_k: num("Return-bend loss factor", "Geometry", "-", 0.0)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Loss coefficient of each 180° return bend in dynamic heads (0.5–1.5); 0 neglects them."),
        bends: num("Return bends per circuit", "Geometry", "-", 6.0)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Number of 180° return bends along each parallel circuit (multiplies the return-bend loss factor in the dynamic pressure drop)."),
        rough: num("Tube roughness", "Geometry", "µm", 1.5)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Inner wall absolute roughness ε of the refrigerant tubes (≈ 1.5 µm for drawn copper or aluminium)."),
        header_vol: num("Header and manifold volume", "Geometry", "L", 0.0)
            .when("geometry", GEOM_TUBE_FIN)
            .help("Refrigerant volume of the headers and distributor added to the tubes."),
    }
}

/// Attributes of the tube and fin geometry of a heat exchanger (inventory and two-phase pressure drop).
fn geometry_params() -> Vec<ParamDef> {
    RefHxGeomParams::param_defs()
}

pub const MODELS: &[&str] = &["Dynamic (storage and pressure drops)", "Quasi-steady cycle"];
pub const STARTS: &[&str] = &["At rest (equalized pressures)", "Running (steady cycle at t = 0)"];

/// Height of a loop element, for the static head of the refrigerant under gravity.
fn elevation() -> ParamDef {
    num("elevation", "Elevation", "Gravity", "m", 0.0).help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor).")
}

/// Attributes of the pressure drop (and wall) of an element in the dynamic model.
fn dp_params(dp: f64, cw: f64) -> Vec<ParamDef> {
    vec![
        num("dp", "Pressure drop (rated)", "Dynamics", "Pa", dp).help("Refrigerant pressure drop at the rated mass flow and density (dynamic model in the Transient study). It scales with ṁ²/ρ at the local density."),
        num("dp_mdot", "Rated mass flow", "Dynamics", "kg/s", 0.0).help("Mass flow of the rated pressure drop; 0: the flow of the design cycle (the steady cycle at the inputs of t = 0 and the compressor's design speed)."),
        num("dp_rho", "Rated density", "Dynamics", "kg/m³", 0.0).help("Density of the rated pressure drop; 0: that of the design cycle in this element."),
        num("cw", "Wall heat capacity", "Dynamics", "J/K", cw).help("Heat capacity of the metal that follows the refrigerant temperature (dynamic model)."),
        elevation(),
    ]
}

fn rp(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Refrigerant, false, side)
}

fn object(kind: &str) -> &'static str {
    match kind {
        "ref_compressor" => {
            "Refrigerant cycle: positive-displacement compressor (volumetric and isentropic efficiency) owning the loop; Cantera PureFluid properties"
        }
        "ref_condenser" => {
            "Refrigerant cycle: segmented condenser / gas cooler (ε-NTU per segment, phase change, secondary stream or wall)"
        }
        "ref_evaporator" => {
            "Refrigerant cycle: segmented evaporator (ε-NTU per segment, phase change, superheat, secondary stream or wall)"
        }
        "ref_valve" => {
            "Refrigerant cycle: isenthalpic expansion device (thermostatic, orifice / capillary or high-pressure control)"
        }
        "ref_pump" => "Power cycle: feed pump owning an organic Rankine / steam loop",
        "ref_turbine" => "Power cycle: turbine / expander (Stodola swallowing, isentropic efficiency, shaft power)",
        "ref_receiver" => "Refrigerant cycle: liquid receiver (saturated liquid outlet)",
        "ref_accumulator" => "Refrigerant cycle: suction accumulator (saturated vapor outlet)",
        "ref_ihx" => "Refrigerant cycle: internal (suction-line) heat exchanger of given effectiveness",
        _ => "Refrigerant cycle: element of a vapor-compression loop",
    }
}

fn cr(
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
        cat: Cat::Refrigeration,
        also: &[],
        icon,
        chrono: object(kind),
        description,
        interfaces,
        params,
    }
}

fn hx_params(evap: bool) -> Vec<ParamDef> {
    let mut v = vec![
        num("ua", "Conductance UA (two-phase)", "Main", "W/K", if evap { 150.0 } else { 120.0 }).help("Overall refrigerant-to-secondary conductance of the whole exchanger where the refrigerant boils / condenses (the air or water side film, fins and wall included)."),
        num("ua1", "Single-phase factor", "Main", "-", 0.4).help("Conductance of the superheated vapor and subcooled liquid parts relative to the two-phase part (lower refrigerant-side film coefficient). Use 1 for a CO2 gas cooler."),
        int("nseg", "Segments", "Main", 20).help("Segments along the refrigerant path (more resolve the superheat / subcooling zones and counter flow better)."),
        num("vol", "Internal volume", "Main", "L", if evap { 0.5 } else { 0.4 }).help("Refrigerant-side volume: it sets the charge (Refrigerant charge closure) and, in the dynamic model, the refrigerant stored."),
        choice("secondary", "Secondary side", "Secondary", SECONDARY, SECONDARY[0]).help("Stream: air through a coil or water / brine through a plate or coaxial exchanger, entering at the temperature of the thermal node wired to the heat interface (or the inlet temperature below with the interface open). Wall: the refrigerant exchanges heat with a surface at that temperature (cold plate, cascade exchanger wall, tank wall)."),
        num("flow", "Secondary mass flow", "Secondary", "kg/s", if evap { 0.15 } else { 0.25 }).when("secondary", &["Air / liquid stream"]).help("≈ 1.2 kg/s per m³/s of air; water 1 kg/s per L/s."),
        num("cp", "Secondary specific heat", "Secondary", "J/(kg·K)", 1006.0).when("secondary", &["Air / liquid stream"]).help("≈ 1006 air, 4180 water, 3500 brine."),
        choice("arrangement", "Flow arrangement", "Secondary", ARRANGEMENTS, if evap { ARRANGEMENTS[0] } else { ARRANGEMENTS[0] }).when("secondary", &["Air / liquid stream"]).help("Heat-exchanger flow arrangement used in the ε-NTU calculation of each segment: cross flow (finned coil), counter flow, or parallel flow."),
        func("fan", "Fan / pump speed (fraction)", "Secondary", "t [s]", "-", FnSpec::Const { v: 1.0 }).when("secondary", &["Air / liquid stream"]).help("Multiplies the secondary mass flow: 1 full speed, 0 off."),
        func("T_in", "Secondary temperature (heat interface open)", "Secondary", "t [s]", "K", FnSpec::Const { v: if evap { 300.0 } else { 308.15 } }).help("Inlet temperature of the stream, or the wall temperature, when the heat interface is not wired to a thermal node."),
    ];
    v.extend(dp_params(if evap { 15e3 } else { 20e3 }, 200.0));
    v.extend(geometry_params());
    v
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_compressor`.
    pub struct RefCompressorParams {
        fluid: choice("Refrigerant", "Refrigerant loop", fluid::FLUIDS, fluid::FLUIDS[0])
            .help("Real-fluid equation of state. Cantera's pure fluids (liquidvapor.yaml, need a build with Cantera): R-134a (Tillner-Roth & Baehr), R-744 CO2 (transcritical above 31 °C / 73.8 bar), R-718 water (vacuum), R-50 methane (cryogenic, LNG cascades), R-728 nitrogen, R-732 oxygen and R-702 hydrogen (cryogenic cycles). Built-in Helmholtz library (reference equations of state with CoolProp's coefficients, every build): R-290 propane, R-600a isobutane, R-32, R-1234yf, R-1234ze(E), R-717 ammonia, R-410A (pseudo-pure: one saturation pressure between bubble and dew, glide < 0.2 K), R-1233zd(E) and R-1336mzz(Z) (high-temperature heat pumps up to about 150 °C condensing), and R-134a, R-744 and R-718 from their reference equations (Tillner-Roth & Baehr, Span & Wagner, IAPWS-95). Blends (multi-fluid mixture model of Kunz & Wagner with CoolProp's binary parameters, fixed composition): R-454B (R-32/R-1234yf 68.9/31.1 %, glide about 1.5 K), R-454C (21.5/78.5 %, glide 5–8 K), R-513A (R-1234yf/R-134a, near-azeotropic) and R-515B (R-1234ze(E)/R-227ea, azeotropic). For blends the saturation (evaporating, condensing) temperature is the dew point, the subcooling is measured from the bubble point, and two-phase temperatures vary with quality at constant pressure."),
        model: choice("Transient model", "Refrigerant loop", MODELS, MODELS[0])
            .help("Dynamic: refrigerant mass and energy stored in every exchanger cell and vessel, pressure drops, and equalization and migration while the compressor stands. Quasi-steady: the steady cycle at every step (no pressure drops; faster). The Static study is always quasi-steady."),
        start: choice("Initial state", "Refrigerant loop", STARTS, STARTS[0])
            .when("model", &["Dynamic (storage and pressure drops)"])
            .help("At rest: uniform pressure and the mean secondary temperature. Running: the steady cycle at the inputs of t = 0."),
        leak: num("Leak area when stopped C_d·A", "Dynamics", "mm²", 0.0)
            .when("model", &["Dynamic (storage and pressure drops)"])
            .help("Flow through the standing compressor (both directions); 0: its check valve is tight and the pressures equalize through the expansion device."),
        max_step: num("Largest internal time step", "Dynamics", "s", 0.5)
            .when("model", &["Dynamic (storage and pressure drops)"])
            .help("The dynamic loop sub-steps each study step; smaller values resolve fast pressure transients more accurately."),
        closure: choice("High-side closure (no receiver)", "Refrigerant loop", CLOSURES, CLOSURES[0])
            .help("Without a liquid receiver or a high-pressure control valve, the high pressure follows from either the subcooling at the condenser outlet (a charge-optimized system) or the refrigerant mass in the heat exchangers. The dynamic model conserves its total charge: this one, or the charge of the design cycle with the subcooling set here."),
        subcool: num("Condenser outlet subcooling", "Refrigerant loop", "K", 3.0)
            .when("closure", &["Condenser subcooling"])
            .help("Liquid subcooling below the bubble-point temperature at the condenser outlet (sets the high-side pressure when no receiver or high-pressure valve is present)."),
        charge: num("Refrigerant charge (heat exchangers)", "Refrigerant loop", "kg", 0.1)
            .when("closure", &["Refrigerant charge"])
            .help("Mass of refrigerant in the internal volumes of the condensers and evaporators (two-phase density with the Zivi void fraction). The dynamic model adds the content of accumulators and internal heat exchangers; with a receiver it uses the design-cycle charge instead."),
        disp: num("Displacement", "Compressor", "cm³", 10.0)
            .help("Swept volume per revolution: ≈ 5–10 household, 100–200 automotive, 20–60 split AC (rotary / scroll)."),
        eta_is: num("Isentropic efficiency", "Compressor", "-", 0.65)
            .help("Overall: shaft power = ṁ·(h_2s − h_1)/η_is."),
        perf: choice("Performance model", "Compressor", PERF, PERF[0])
            .help("Displacement and efficiencies: ṁ = η_v·ρ·V_d·n and the isentropic efficiency. AHRI 540 map: the mass flow and the shaft power of the compressor from the manufacturer's ten-coefficient polynomials of the saturated suction and discharge temperatures (below); the displacement above then only gives the reference volumetric efficiency, and the discharge state follows from the power."),
        ahri_units: choice("Map units", "Compressor", AHRI_UNITS, AHRI_UNITS[0])
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("The unit set of the coefficients: SI (T in °C, mass flow in kg/s, power in W) or the imperial set of the standard (T in °F, mass flow in lb/h, power in W)."),
        ahri_m: text("Mass flow coefficients C1…C10", "Compressor", &coeff_text(&ahri::DEFAULT_MDOT))
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("X = C1 + C2·Ts + C3·Td + C4·Ts² + C5·Ts·Td + C6·Td² + C7·Ts³ + C8·Td·Ts² + C9·Ts·Td² + C10·Td³ with Ts, Td the saturated suction and discharge (dew-point) temperatures. Default: a synthetic R-134a map of a 10 cm³ compressor at 3000 rpm and 11.1 K superheat."),
        ahri_p: text("Power coefficients C1…C10", "Compressor", &coeff_text(&ahri::DEFAULT_POWER))
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("The same polynomial for the shaft (or electrical) power in W."),
        ahri_rpm: num("Speed of the map", "Compressor", "rpm", 3000.0)
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("The flow and the power scale with n / n_map (variable speed, n from the drive)."),
        ahri_sh: num("Suction superheat of the map", "Compressor", "K", 11.1)
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("Rated return-gas superheat of the map (AHRI 540: 20 °F = 11.1 K)."),
        ahri_corr: boolean("Correct for the suction density", "Compressor", true)
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("ṁ = ṁ_map·[1 + 0.75·(ρ_suc/ρ_map − 1)] with ρ_map the density at the map's superheat; the power scales with the same ratio. Off: the map is used as given."),
        ahri_scale: num("Capacity scale", "Compressor", "-", 1.0)
            .when("perf", &["AHRI 540 map (10-coefficient polynomials)"])
            .help("Multiplies both polynomials (a larger or smaller compressor of the same family)."),
        eta_v_mode: choice("Volumetric efficiency", "Compressor", ETA_V, ETA_V[0])
            .help("Volumetric efficiency model: clearance re-expansion η_v = k·(1 − c·((p_d/p_s)^(1/n) − 1)), or a fixed constant value."),
        clearance: num("Clearance ratio", "Compressor", "-", 0.04)
            .when("eta_v_mode", &["Clearance (re-expansion)"])
            .help("η_v = k·(1 − c·((p_d/p_s)^(1/n) − 1))."),
        n_poly: num("Re-expansion exponent n", "Compressor", "-", 1.1)
            .when("eta_v_mode", &["Clearance (re-expansion)"])
            .help("Polytropic re-expansion exponent n of the gas trapped in the clearance volume (typically 1.05–1.25)."),
        eta_v_k: num("Leakage / heating factor k", "Compressor", "-", 0.95)
            .when("eta_v_mode", &["Clearance (re-expansion)"])
            .help("Volumetric efficiency multiplier k accounting for suction heating and internal leakage (typically 0.90–0.98)."),
        eta_v: num("Volumetric efficiency η_v", "Compressor", "-", 0.8)
            .when("eta_v_mode", &["Constant"])
            .help("Constant volumetric efficiency η_v = ṁ / (ρ_suction·V_d·n) in (0, 1]."),
        f_loss: num("Shell heat loss (fraction of power)", "Compressor", "-", 0.0)
            .help("Part of the shaft power the shell rejects to the surroundings instead of the gas (lowers the discharge temperature)."),
        eta_motor: num("Motor efficiency", "Compressor", "-", 0.85)
            .help("Electrical input = shaft power / η (speed and thermostat drives; the COP is per electrical input). A shaft-driven compressor reports the COP per shaft power."),
        gravity: boolean("Gravity (static head)", "Gravity", true)
            .help("The gravity of the Run Setup acts on the refrigerant of this loop: the height differences between its components (their 'Elevation') add static head (dynamic Transient model). Off: the loop ignores gravity."),
        elevation: num("Elevation", "Gravity", "m", 0.0)
            .help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor)."),
        drive: choice("Drive", "Drive", DRIVES, DRIVES[0])
            .help("Compressor speed source: prescribed speed function of time, thermostat on/off cycling from the 'sensor' thermal node, or a Chrono shaft wired to 'shaft'."),
        housing_axis: vec3("Shaft axis in the housing frame", "Drive", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground)."),
        rpm: func("Speed", "Drive", "t [s]", "rpm", FnSpec::Const { v: 3000.0 })
            .when("drive", &["Speed over time"])
            .help("Prescribed compressor rotational speed over time (0 stops pumping)."),
        rpm_on: num("Speed when on", "Drive", "rpm", 3000.0)
            .when("drive", &["Thermostat on / off (sensor interface)"])
            .help("Compressor speed while switched on by the thermostat controller."),
        t_cut_in("T_cut_in"): num("Cut-in temperature (starts above)", "Drive", "K", 278.15)
            .when("drive", &["Thermostat on / off (sensor interface)"])
            .help("Sensor node temperature above which the thermostat switches the compressor on (must exceed Cut-out temperature)."),
        t_cut_out("T_cut_out"): num("Cut-out temperature (stops below)", "Drive", "K", 275.15)
            .when("drive", &["Thermostat on / off (sensor interface)"])
            .help("Sensor node temperature below which the thermostat switches the compressor off (must lie below Cut-in temperature)."),
        rpm_static: num("Speed in the Static study", "Drive", "rpm", 3000.0)
            .when("drive", &["Shaft (shaft interface)"])
            .help("Compressor speed used in the Static study when the drive is set to a Chrono shaft."),
        tau: num("Start-up time constant", "Drive", "s", 0.0)
            .help("First-order lag of the speed (and so of the capacity) after a speed step or a thermostat start; 0 instant."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_valve`.
    pub struct RefValveParams {
        mode: choice("Valve type", "Main", VALVES, VALVES[0])
            .help("Expansion device control: thermostatic superheat control, fixed orifice / capillary tube, high-pressure setpoint control (e.g. transcritical CO2), or stepper-driven electronic expansion valve (EEV)."),
        superheat: num("Superheat setpoint", "Main", "K", 5.0)
            .when("mode", &["Thermostatic (superheat setpoint)"])
            .help("Target vapor superheat above the dew point at the evaporator outlet (sets the low-side evaporating pressure)."),
        sh_set: func("Superheat setpoint over time", "Main", "t [s]", "K", FnSpec::Const { v: 5.0 })
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Electronic expansion valve: the evaporator outlet superheat its controller holds (a PI controller on the measured superheat drives the stepper motor). A function of time, so setpoint steps and schedules are possible."),
        cda_max: num("Flow coefficient C_d·A fully open", "Electronic valve", "mm²", 0.6)
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Equivalent orifice area at the full stroke: ṁ = C_d·A·√(2·ρ·Δp) with C_d·A = this value × the characteristic at the position. It must exceed the area the design cycle needs."),
        steps: num("Stroke (steps)", "Electronic valve", "-", 500.0)
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Steps of the stepper motor from closed to fully open (typically 480–6386)."),
        step_rate: num("Stepper speed", "Electronic valve", "steps/s", 50.0)
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Largest rate of the stepper motor (typically 30–200 steps/s)."),
        charact: choice("Flow characteristic", "Electronic valve", EEV_CHARACT, EEV_CHARACT[0])
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Valve flow area versus stroke fraction x: linear (A ∝ x) or modified equal percentage ((R^x − 1)/(R − 1))."),
        rangeability: num("Rangeability R", "Electronic valve", "-", 30.0)
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Equal percentage (modified): area fraction (R^x − 1)/(R − 1) of the stroke fraction x."),
        pos_min: num("Smallest controlled position", "Electronic valve", "-", 0.02)
            .when("mode", &["Electronic (stepper motor, superheat controller)"])
            .help("Fraction of the stroke the controller keeps open while the compressor runs; a commanded 'opening' from a control block (stroke fraction 0 to 1 for this valve) replaces the controller."),
        cda: num("Flow coefficient C_d·A", "Main", "mm²", 0.05)
            .when("mode", &["Fixed orifice / capillary tube"])
            .help("Equivalent orifice area: ≈ 0.02–0.06 mm² for a household capillary tube (0.6–0.8 mm × 2–3 m), 1–3 mm² for an automotive orifice tube."),
        p_set: func("High-pressure setpoint", "Main", "t [s]", "Pa", FnSpec::Const { v: 9e6 })
            .when("mode", &["High-pressure control (setpoint)"])
            .help("Target high-side discharge / gas-cooler pressure over time for transcritical or high-pressure-controlled cycles."),
        tau_s: num("Sensor time constant", "Dynamics", "s", 10.0)
            .when("mode", &["Thermostatic (superheat setpoint)", "Electronic (stepper motor, superheat controller)"])
            .help("Lag of the superheat measurement (dynamic model)."),
        kp: num("Controller gain (superheat)", "Dynamics", "-", 0.03)
            .when("mode", &["Thermostatic (superheat setpoint)", "Electronic (stepper motor, superheat controller)"])
            .help("Opening (fraction of the design flow area) per kelvin of superheat error."),
        kp_p: num("Controller gain (pressure)", "Dynamics", "-", 2.0)
            .when("mode", &["High-pressure control (setpoint)"])
            .help("Opening (fraction of the design flow area) per relative pressure error."),
        ti: num("Controller integral time", "Dynamics", "s", 60.0)
            .when("mode", &["Thermostatic (superheat setpoint)", "High-pressure control (setpoint)", "Electronic (stepper motor, superheat controller)"])
            .help("Integral time constant T_i of the valve PI controller in the dynamic Transient model (larger values slow integral trim)."),
        bleed: num("Bleed area C_d·A when closed", "Dynamics", "mm²", 0.02)
            .when("mode", &["Thermostatic (superheat setpoint)", "High-pressure control (setpoint)", "Electronic (stepper motor, superheat controller)"])
            .help("Smallest flow area; the controlled valve closes when the compressor stops and the pressures equalize through this area."),
        elevation: num("Elevation", "Gravity", "m", 0.0)
            .help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_receiver`.
    pub struct RefReceiverParams {
        vol: num("Volume", "Dynamics", "L", 1.0)
            .help("Vessel volume (dynamic model)."),
        fill: num("Liquid fraction of the design cycle", "Dynamics", "-", 0.3)
            .help("Liquid volume fraction at the design cycle; it sets the charge held in reserve."),
        dp: num("Pressure drop (rated)", "Dynamics", "Pa", 2e3)
            .help("Refrigerant pressure drop at the rated mass flow and density (dynamic model in the Transient study). It scales with ṁ²/ρ at the local density."),
        dp_mdot: num("Rated mass flow", "Dynamics", "kg/s", 0.0)
            .help("Mass flow of the rated pressure drop; 0: the flow of the design cycle (the steady cycle at the inputs of t = 0 and the compressor's design speed)."),
        dp_rho: num("Rated density", "Dynamics", "kg/m³", 0.0)
            .help("Density of the rated pressure drop; 0: that of the design cycle in this element."),
        cw: num("Wall heat capacity", "Dynamics", "J/K", 0.0)
            .help("Heat capacity of the metal that follows the refrigerant temperature (dynamic model)."),
        elevation: num("Elevation", "Gravity", "m", 0.0)
            .help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_accumulator`.
    pub struct RefAccumulatorParams {
        vol: num("Volume", "Dynamics", "L", 1.0)
            .help("Vessel volume (dynamic model)."),
        dp: num("Pressure drop (rated)", "Dynamics", "Pa", 3e3)
            .help("Refrigerant pressure drop at the rated mass flow and density (dynamic model in the Transient study). It scales with ṁ²/ρ at the local density."),
        dp_mdot: num("Rated mass flow", "Dynamics", "kg/s", 0.0)
            .help("Mass flow of the rated pressure drop; 0: the flow of the design cycle (the steady cycle at the inputs of t = 0 and the compressor's design speed)."),
        dp_rho: num("Rated density", "Dynamics", "kg/m³", 0.0)
            .help("Density of the rated pressure drop; 0: that of the design cycle in this element."),
        cw: num("Wall heat capacity", "Dynamics", "J/K", 0.0)
            .help("Heat capacity of the metal that follows the refrigerant temperature (dynamic model)."),
        elevation: num("Elevation", "Gravity", "m", 0.0)
            .help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_ihx`.
    pub struct RefIhxParams {
        eps: num("Effectiveness ε", "Main", "-", 0.5)
            .help("Of the steady cycle; the dynamic model derives a conductance from it at the design cycle."),
        vol: num("Volume per side", "Dynamics", "L", 0.05)
            .help("Internal refrigerant volume of each side (high-pressure liquid side and low-pressure suction side) for dynamic charge storage."),
        dp: num("Pressure drop (rated)", "Dynamics", "Pa", 5e3)
            .help("Refrigerant pressure drop at the rated mass flow and density (dynamic model in the Transient study). It scales with ṁ²/ρ at the local density."),
        dp_mdot: num("Rated mass flow", "Dynamics", "kg/s", 0.0)
            .help("Mass flow of the rated pressure drop; 0: the flow of the design cycle (the steady cycle at the inputs of t = 0 and the compressor's design speed)."),
        dp_rho: num("Rated density", "Dynamics", "kg/m³", 0.0)
            .help("Density of the rated pressure drop; 0: that of the design cycle in this element."),
        cw: num("Wall heat capacity", "Dynamics", "J/K", 50.0)
            .help("Heat capacity of the metal that follows the refrigerant temperature (dynamic model)."),
        elevation: num("Elevation", "Gravity", "m", 0.0)
            .help("Height of the component, measured against the gravity of the Run Setup (any common reference). Differences between the components add the static head of the refrigerant to the pipes between them (dynamic Transient model, with 'Gravity' on at the loop's compressor)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_pump`.
    pub struct RefPumpParams {
        fluid: choice("Working fluid", "Power cycle", fluid::FLUIDS, POWER_FLUID)
            .help("Real-fluid equation of state of the power cycle (see the refrigerant list of the compressor). Organic Rankine cycles: R-1233zd(E) (heat sources up to about 150 °C), R-1336mzz(Z), R-600a, R-290, R-1234ze(E); steam Rankine cycles: R-718 (IAPWS-95)."),
        closure: choice("Low-side closure (no receiver)", "Power cycle", CLOSURES, CLOSURES[0])
            .help("Without a liquid receiver the low (condensing) pressure follows from either the subcooling at the condenser outlet or the refrigerant mass in the heat exchangers. With a receiver after the condenser the pump inlet is saturated liquid and this setting is not used."),
        subcool: num("Condenser outlet subcooling", "Power cycle", "K", 3.0)
            .when("closure", &["Condenser subcooling"])
            .help("Liquid subcooling below the bubble point at the condenser outlet, which keeps the pump from cavitating (sets the condensing pressure when no receiver is present)."),
        charge: num("Refrigerant charge (heat exchangers)", "Power cycle", "kg", 1.0)
            .when("closure", &["Refrigerant charge"])
            .help("Mass of working fluid in the internal volumes of the condensers and evaporators (sets the condensing pressure)."),
        perf: choice("Performance model", "Pump", PUMP_PERF, PUMP_PERF[0])
            .help("Displacement: ṁ = η_v·ρ·V_d·n (diaphragm, gear, piston pumps; the flow does not depend on the pressure rise). Head curve: centrifugal pump with Δp = Δp_0·[(n/n_r)² − (Q/Q_max)²], so the flow follows from the pressure rise the turbine needs."),
        disp: num("Displacement", "Pump", "cm³", 5.0)
            .when("perf", &["Displacement (positive-displacement pump)"])
            .help("Swept volume per revolution."),
        eta_v: num("Volumetric efficiency η_v", "Pump", "-", 0.95)
            .when("perf", &["Displacement (positive-displacement pump)"])
            .help("ṁ = η_v·ρ_suction·V_d·n; ≈ 0.9 to 0.98 for liquids."),
        dp0: num("Shut-off pressure rise Δp_0", "Pump", "bar", 25.0)
            .when("perf", &["Head curve (centrifugal pump)"])
            .help("Pressure rise at zero flow and the rated speed."),
        q_max: num("Free-delivery flow Q_max", "Pump", "L/s", 0.2)
            .when("perf", &["Head curve (centrifugal pump)"])
            .help("Volume flow at zero pressure rise and the rated speed."),
        n_ref: num("Rated speed", "Pump", "rpm", 3000.0)
            .when("perf", &["Head curve (centrifugal pump)"])
            .help("Speed of the head curve (affinity laws: Q ∝ n, Δp ∝ n²)."),
        eta_is: num("Isentropic efficiency", "Pump", "-", 0.65)
            .help("Overall: shaft power = ṁ·(h_2s − h_1)/η_is, with h_2s the isentropic enthalpy at the discharge pressure."),
        eta_motor: num("Motor efficiency", "Pump", "-", 0.9)
            .help("Electrical input = shaft power / η for a speed-driven pump (the net-power channels use shaft power)."),
        drive: choice("Drive", "Drive", PWR_DRIVES, PWR_DRIVES[0])
            .help("Pump speed source: a prescribed speed over time, or a Chrono shaft wired to 'shaft' (motor), which it loads with its torque."),
        rpm: func("Speed", "Drive", "t [s]", "rpm", FnSpec::Const { v: 3000.0 })
            .when("drive", &["Speed over time"])
            .help("Prescribed pump speed over time (0 stops the cycle; PID-controllable). Setting the flow sets the high pressure of the cycle."),
        rpm_static: num("Speed in the Static study", "Drive", "rpm", 3000.0)
            .when("drive", &["Shaft (shaft interface)"])
            .help("Pump speed used in the Static study when the drive is a Chrono shaft."),
        tau: num("Start-up time constant", "Drive", "s", 0.0)
            .help("First-order lag of the speed after a speed step; 0 instant."),
        housing_axis: vec3("Shaft axis in the housing frame", "Drive", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to 'housing': the reaction of the shaft torque acts on that body about this axis. Unused while the housing interface is open (the reaction goes to the ground)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ref_turbine`.
    pub struct RefTurbineParams {
        mdot_d: num("Design mass flow", "Swallowing (design point)", "kg/s", 0.1)
            .help("Mass flow at the design point of Stodola's law: ṁ√T_in/p_in = K·√(1 − (p_out/p_in)²), with K fixed by this point."),
        p_in_d: num("Design inlet pressure", "Swallowing (design point)", "bar", 15.0)
            .help("Inlet pressure of the design point."),
        t_in_d: num("Design inlet temperature", "Swallowing (design point)", "K", 395.0)
            .help("Inlet temperature of the design point (superheated vapor: above the saturation temperature at the design inlet pressure)."),
        p_out_d: num("Design outlet pressure", "Swallowing (design point)", "bar", 2.0)
            .help("Outlet pressure of the design point."),
        stodola: choice("Swallowing law", "Swallowing (design point)", STODOLA, STODOLA[0])
            .help("Temperature form ṁ√T/p = K√(1 − π²) (ideal-gas-like vapors, steam); density form ṁ/√(p·ρ) = K√(1 − π²) (organic vapors close to the dome, where the real density departs from p/(R·T))."),
        eta_is: num("Isentropic efficiency", "Turbine", "-", 0.75)
            .help("h_out = h_in − η_is·(h_in − h_out,s); constant, or the value at the design speed for the velocity-ratio curve. Typical: 0.7–0.85 (ORC expanders, small steam turbines)."),
        eta_model: choice("Efficiency model", "Turbine", TURB_ETA, TURB_ETA[0])
            .help("Constant, or a parabola over the velocity ratio ν = u/√(2·Δh_s) of the wheel: η = η_d·(1 − c·(ν/ν_d − 1)²), with ν/ν_d = (n/n_d)·√(Δh_s,d/Δh_s). It gives the turbine a finite stall torque and a runaway speed (η = 0)."),
        c_nu: num("Velocity-ratio curvature c", "Turbine", "-", 1.0)
            .when("eta_model", &["Velocity-ratio curve"])
            .help("1: the classic η/η_d = 2·(ν/ν_d) − (ν/ν_d)² of a single stage; smaller: a flatter curve."),
        rpm_d: num("Design speed", "Turbine", "rpm", 6000.0)
            .help("Speed of the design point (reference of the velocity ratio; also the default of the prescribed speed)."),
        x_wet: num("Wet-expansion warning below quality", "Turbine", "-", 0.9)
            .help("A warning is logged when the outlet vapor quality falls below this value (blade erosion of steam turbines); 0 disables it. Dry organic fluids leave superheated."),
        drive: choice("Drive", "Drive", PWR_DRIVES, PWR_DRIVES[0])
            .help("Shaft speed source: a prescribed speed over time, or the Chrono shaft wired to 'shaft' (a generator, a load), which the turbine drives with its torque P/ω (finite stall torque with the velocity-ratio curve)."),
        rpm: func("Speed", "Drive", "t [s]", "rpm", FnSpec::Const { v: 6000.0 })
            .when("drive", &["Speed over time"])
            .help("Prescribed turbine speed over time."),
        rpm_static: num("Speed in the Static study", "Drive", "rpm", 6000.0)
            .when("drive", &["Shaft (shaft interface)"])
            .help("Speed used in the Static study when the drive is a Chrono shaft."),
        housing_axis: vec3("Shaft axis in the housing frame", "Drive", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to 'housing': the reaction of the shaft torque acts on that body about this axis. Unused while the housing interface is open (the reaction goes to the ground)."),
    }
}

pub fn defs() -> Vec<CompDef> {
    vec![
        cr(
            "ref_compressor",
            "Refrigerant Compressor",
            "⊚",
            "Positive-displacement compressor that owns a refrigerant loop: the ring of components from its discharge 'out' back to its suction 'in'. Mass flow ṁ = η_v·ρ_suction·V_d·n, shaft power ṁ·(h_2s − h_1)/η_is (h_2s at the discharge pressure and the suction entropy). Drive: a speed over time, a thermostat on a heat node (cut-in / cut-out temperatures on the 'sensor' interface) or the Chrono shaft wired to 'shaft' (motor, engine belt), which it loads with its torque (the quasi-steady model does not pump below 150 rpm and ramps up smoothly to the full cycle flow, heat and power at 300 rpm). The loop's refrigerant and the high-side closure are set here.",
            vec![
                rp("in", Side::Left),
                rp("out", Side::Right),
                interface("shaft", Domain::Shaft, false, Side::Bottom),
                interface("sensor", Domain::Heat, false, Side::Top),
                crate::comp_def::housing_interface(Side::Bottom),
            ],
            RefCompressorParams::param_defs(),
        ),
        cr(
            "ref_pump",
            "Feed Pump",
            "⊚",
            "Feed pump that owns a power-cycle loop (Rankine / organic Rankine): the ring from its discharge 'out' through [the cold side of a recuperator,] the evaporators, the turbine, [the hot side of the recuperator,] the condensers [and a receiver] back to its suction 'in'. Displacement pump ṁ = η_v·ρ·V_d·n or centrifugal head curve, shaft power ṁ·(h_2s − h_1)/η_is. The pump flow fixes the high pressure (the turbine swallows it, Stodola's law); the working fluid and the low-side closure are set here. Reports the cycle's net power, thermal efficiency, back-work ratio and heat flows. Quasi-steady cycle at every step (no storage); drive: a speed over time or a Chrono shaft.",
            vec![
                rp("in", Side::Left),
                rp("out", Side::Right),
                interface("shaft", Domain::Shaft, false, Side::Bottom),
                crate::comp_def::housing_interface(Side::Bottom),
            ],
            RefPumpParams::param_defs(),
        ),
        cr(
            "ref_turbine",
            "Turbine / Expander",
            "◔",
            "Turbine or expander of a power cycle: adiabatic expansion from the high to the low pressure with the isentropic efficiency (constant, or a parabola over the velocity ratio), ṁ from Stodola's law ṁ√T_in/p_in = K·√(1 − (p_out/p_in)²) fixed by a design point, shaft power ṁ·(h_in − h_out). Drives a Chrono shaft with the torque P/ω ('shaft', reaction on the body wired to 'housing') or runs at a prescribed speed. Warns of wet expansion below the set outlet quality.",
            vec![
                rp("in", Side::Left),
                rp("out", Side::Right),
                interface("shaft", Domain::Shaft, false, Side::Bottom),
                crate::comp_def::housing_interface(Side::Top),
            ],
            RefTurbineParams::param_defs(),
        ),
        cr(
            "ref_condenser",
            "Condenser / Gas Cooler",
            "⧉",
            "High-side heat exchanger: desuperheats, condenses and subcools the refrigerant (or cools supercritical CO2 as a gas cooler) against an air or water stream, or a wall. The secondary inlet / wall temperature is that of the thermal node wired to 'heat' (the rejected heat enters that node), or a temperature function with the interface open.",
            vec![rp("in", Side::Left), rp("out", Side::Right), interface("heat", Domain::Heat, false, Side::Top)],
            hx_params(false),
        ),
        cr(
            "ref_evaporator",
            "Evaporator",
            "⧈",
            "Low-side heat exchanger: the refrigerant boils and superheats taking heat from an air or liquid stream, or a wall (cold plate, cascade exchanger). The secondary inlet / wall temperature is that of the thermal node wired to 'heat' (the absorbed heat leaves that node: a cold room, cabinet, water tank), or a temperature function with the interface open.",
            vec![rp("in", Side::Left), rp("out", Side::Right), interface("heat", Domain::Heat, false, Side::Bottom)],
            hx_params(true),
        ),
        cr(
            "ref_valve",
            "Expansion Valve",
            "⋈",
            "Isenthalpic expansion from the high to the low pressure. Thermostatic: holds the superheat at the outlet of the evaporator ahead of the compressor. Electronic (EEV): the same superheat control by a PI controller that drives a stepper motor (stroke in steps, rate limit, linear or equal-percentage characteristic) whose position gives the flow area ṁ = C_d·A(x)·√(2ρΔp); the superheat setpoint is a function of time and a control block may command the stroke fraction through 'opening' (dynamic model; the quasi-steady cycle holds the setpoint exactly). Fixed orifice / capillary tube: ṁ = C_d·A·√(2ρ_in·Δp). High-pressure control: holds the high pressure at a setpoint (transcritical CO2; needs a suction accumulator).",
            vec![rp("in", Side::Left), rp("out", Side::Right)],
            RefValveParams::param_defs(),
        ),
        cr(
            "ref_receiver",
            "Liquid Receiver",
            "◫",
            "Vessel after the condenser that holds the excess charge: its outlet is saturated liquid, which fixes the condensing pressure (the condenser then has no subcooling, so place it before the expansion valve or an internal heat exchanger).",
            vec![rp("in", Side::Left), rp("out", Side::Right)],
            RefReceiverParams::param_defs(),
        ),
        cr(
            "ref_accumulator",
            "Suction Accumulator",
            "◪",
            "Low-pressure vessel ahead of the compressor that separates liquid: its outlet is saturated vapor, which fixes the evaporating pressure (systems with an orifice tube in automotive A/C, or a high-pressure control valve in transcritical CO2).",
            vec![rp("in", Side::Left), rp("out", Side::Right)],
            RefAccumulatorParams::param_defs(),
        ),
        cr(
            "ref_ihx",
            "Internal Heat Exchanger",
            "⇄",
            "Suction-line (liquid-to-suction) heat exchanger: the warm high-side stream 'hot_in → hot_out' heats the suction stream 'cold_in → cold_out' with the effectiveness ε of the limiting side. Subcools the liquid ahead of the valve and superheats the suction gas.",
            vec![
                rp("hot_in", Side::Left),
                rp("hot_out", Side::Right),
                rp("cold_in", Side::Bottom),
                rp("cold_out", Side::Top),
            ],
            RefIhxParams::param_defs(),
        ),
    ]
}

/// Per-attribute help overrides for the refrigeration domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `ref_*` components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if is_refrig(kind) { Some(notes(kind)) } else { None }
}

/// Usage notes (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_refrig(kind) {
        return "";
    }
    "A refrigerant loop is the ring of refrigerant interfaces (teal) from a compressor's discharge 'out' through the condensers / gas cooler, a receiver, an internal heat exchanger, exactly one expansion valve, the evaporators and an accumulator back to its suction 'in'. Wire every 'out' to the next 'in'. The elements between the compressor and the valve are the high side, the others the low side.\n\nTransient study, dynamic model (default): every exchanger cell and vessel stores refrigerant mass and energy, each component has a rated pressure drop, controlled valves follow their setpoint with a sensor lag, and while the compressor stands the pressures equalize through the expansion device and the refrigerant migrates. The total charge is conserved. Gravity: the Run Setup's gravity adds the static head of the refrigerant between components of different 'Elevation' (liquid columns, risers, thermosiphon loops); switch it off with 'Gravity' on the compressor. Quasi-steady model (compressor attribute, and always in the Static study): the steady cycle at every step, without pressure drops. Cold rooms, cabinets, products, water tanks and exchanger walls are Thermal Masses wired to the heat interfaces of the evaporators and condensers.\n\nClosures (steady cycle, and the design cycle that sizes the dynamic model): the low pressure follows from the valve (superheat setpoint, or the orifice flow) or a suction accumulator; the high pressure from a receiver, a high-pressure control valve, or the compressor's subcooling / charge setting.\n\nCascades: wire the condenser of the low stage and the evaporator of the high stage (both 'Wall' secondary sides) to one Thermal Mass, the cascade heat exchanger wall.\n\nResults: channels of every element (pressures, temperatures, superheat, subcooling, quality, heat flows, COP), and the p–h and T–s diagrams of the last running state of every loop in the Curves tab.\n\nPower cycles (Rankine / organic Rankine): a Feed Pump (ref_pump) owns the loop instead of a compressor. Wire pump out → [recuperator cold side] → Evaporator (boiler) → Turbine (ref_turbine) → [recuperator hot side] → Condenser → [Liquid Receiver] → pump in; no expansion valve. The pump flow is imposed and the turbine swallows it at the high pressure its Stodola law gives (ṁ√T/p = K√(1 − (p_out/p_in)²), K from a design point); the low pressure follows from the receiver, the condenser subcooling or the charge. The cycle is quasi-steady at every step (no refrigerant storage; the dynamics come from the thermal nodes and the shafts). The pump reports the net power, thermal efficiency and back-work ratio. The turbine drives a Chrono shaft (generator) or runs at a prescribed speed.\n\nRefrigerant properties come from Cantera's pure fluids (needs a build with Cantera)."
}

// ------------------------------------------------------------------------------------- topology

/// Role of an element in a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Hx,
    Valve,
    Receiver,
    Accum,
    IhxHot,
    IhxCold,
    /// turbine / expander of a power cycle
    Turbine,
}

/// Elements of a loop in flow order from the discharge of its owner (compressor, or feed pump of a power cycle):
/// (component id, role).
pub struct Topo {
    /// the owner of the loop: a `ref_compressor`, or a `ref_pump` when `power`
    pub comp: u32,
    pub seq: Vec<(u32, Role)>,
    /// power cycle (owned by a feed pump)
    pub power: bool,
}

fn is_owner(kind: &str) -> bool {
    matches!(kind, "ref_compressor" | "ref_pump")
}

fn outlet(interface: &str) -> bool {
    interface.ends_with("out")
}

/// Loops of the model: one per compressor. Errors: (component, message).
pub fn topology(p: &Project) -> Result<Vec<Topo>, (Option<u32>, String)> {
    let is_ref_interface = |id: u32, interface: &str| {
        p.comp(id)
            .map(|c| {
                crate::library::interfaces_of(c).iter().any(|x| x.name == interface && x.domain == Domain::Refrigerant)
            })
            .unwrap_or(false)
    };
    let mut next: HashMap<(u32, String), (u32, String)> = HashMap::new();
    let mut uses: HashMap<(u32, String), usize> = HashMap::new();
    for con in &p.connections {
        let (a, b) = (&con.a, &con.b);
        if !is_ref_interface(a.comp, &a.interface) || !is_ref_interface(b.comp, &b.interface) {
            continue;
        }
        *uses.entry((a.comp, a.interface.clone())).or_default() += 1;
        *uses.entry((b.comp, b.interface.clone())).or_default() += 1;
        let (o, i) = match (outlet(&a.interface), outlet(&b.interface)) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            _ => {
                return Err((
                    Some(a.comp),
                    format!(
                        "refrigerant interface '{}' is wired to '{}': wire an outlet (out) to an inlet (in)",
                        a.interface, b.interface
                    ),
                ));
            }
        };
        next.insert((o.comp, o.interface.clone()), (i.comp, i.interface.clone()));
    }
    for c in p.components.iter().filter(|c| is_refrig(&c.kind)) {
        for pt in crate::library::interfaces_of(c).iter().filter(|x| x.domain == Domain::Refrigerant) {
            match uses.get(&(c.id, pt.name.clone())).copied().unwrap_or(0) {
                0 => {
                    return Err((
                        Some(c.id),
                        format!(
                            "refrigerant interface '{}' is not connected: every element sits in a closed loop (compressor out → condenser → expansion valve → evaporator → compressor in, or pump out → evaporator → turbine → condenser → pump in); wire it to the next element's 'in' or the previous element's 'out'",
                            pt.name
                        ),
                    ));
                }
                1 => {}
                _ => {
                    return Err((
                        Some(c.id),
                        format!("refrigerant interface '{}' is wired more than once (loops do not branch)", pt.name),
                    ));
                }
            }
        }
    }
    let mut seen: HashSet<(u32, String)> = HashSet::new();
    let mut loops = vec![];
    for c in p.components.iter().filter(|c| is_owner(&c.kind)) {
        let power = c.kind == "ref_pump";
        let mut seq = vec![];
        let mut cur = (c.id, "out".to_string());
        loop {
            let Some((nid, pin)) = next.get(&cur).cloned() else {
                return Err((Some(cur.0), format!("refrigerant interface '{}' is not connected", cur.1)));
            };
            if nid == c.id && pin == "in" {
                break;
            }
            let Some(nc) = p.comp(nid) else { return Err((Some(c.id), "broken refrigerant connection".into())) };
            if is_owner(&nc.kind) {
                return Err((
                    Some(c.id),
                    format!("the loop reaches a second compressor or pump ({}): each loop has one", nc.name),
                ));
            }
            if !seen.insert((nid, pin.clone())) || seq.len() > 4 * p.components.len() {
                return Err((Some(nid), "the refrigerant loop does not return to its compressor".into()));
            }
            let role = match (nc.kind.as_str(), pin.as_str()) {
                ("ref_condenser" | "ref_evaporator", _) => Role::Hx,
                ("ref_valve", _) => Role::Valve,
                ("ref_turbine", _) => Role::Turbine,
                ("ref_receiver", _) => Role::Receiver,
                ("ref_accumulator", _) => Role::Accum,
                ("ref_ihx", "hot_in") => Role::IhxHot,
                ("ref_ihx", _) => Role::IhxCold,
                _ => return Err((Some(nid), "not a refrigerant loop element".into())),
            };
            seq.push((nid, role));
            let out = match pin.as_str() {
                "hot_in" => "hot_out",
                "cold_in" => "cold_out",
                _ => "out",
            };
            cur = (nid, out.to_string());
        }
        let valves = seq.iter().filter(|(_, r)| *r == Role::Valve).count();
        let turbines = seq.iter().filter(|(_, r)| *r == Role::Turbine).count();
        if power {
            if valves > 0 || seq.iter().any(|(_, r)| *r == Role::Accum) {
                return Err((
                    Some(c.id),
                    "a power cycle has no expansion valve or suction accumulator: the turbine sets the pressure drop and a receiver after the condenser sets the low pressure".into(),
                ));
            }
            if turbines != 1 {
                return Err((
                    Some(c.id),
                    format!("a power cycle has exactly one turbine ({turbines} in the loop): wire pump out → evaporator → turbine → condenser → pump in"),
                ));
            }
            loops.push(Topo { comp: c.id, seq, power: true });
            continue;
        }
        if turbines > 0 {
            return Err((Some(c.id), "a turbine belongs in a power cycle: give the loop a Feed Pump (ref_pump) instead of a compressor".into()));
        }
        if valves == 0 {
            return Err((Some(c.id), "the loop has no expansion valve: add an Expansion Valve (ref_valve) between the condenser outlet (or receiver) and the evaporator inlet".into()));
        }
        if valves > 1 {
            return Err((
                Some(c.id),
                format!(
                    "the loop has {valves} expansion valves: it needs exactly one (one high and one low pressure side); remove the extra valves or split the loop into stages with their own compressors (cascade)"
                ),
            ));
        }
        loops.push(Topo { comp: c.id, seq, power: false });
    }
    for c in p.components.iter().filter(|c| is_refrig(&c.kind) && !is_owner(&c.kind)) {
        let ins: Vec<&str> = if c.kind == "ref_ihx" { vec!["hot_in", "cold_in"] } else { vec!["in"] };
        for i in ins {
            if !seen.contains(&(c.id, i.to_string())) {
                return Err((Some(c.id), "not in a refrigerant loop with a compressor or feed pump".into()));
            }
        }
    }
    Ok(loops)
}

/// Model checks of one power loop (owned by a feed pump).
fn validate_power(p: &Project, l: &Topo, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let first_case = p.cases.cases.iter().position(|cs| cs.active).unwrap_or(0);
    let num_of = |id: u32, key: &str| -> Option<f64> {
        let c = p.comp(id)?;
        match c.params.get(key) {
            Some(crate::model::Value::Num(v)) => Some(*v),
            Some(crate::model::Value::Param(name)) => p.cases.value(name, first_case),
            None => crate::library::def(&c.kind)
                .and_then(|d| d.param(key))
                .and_then(|d| if let crate::model::Value::Num(v) = d.default { Some(v) } else { None }),
            _ => None,
        }
    };
    let choice_of = |id: u32, key: &str| -> String {
        let c = p.comp(id);
        match c.and_then(|c| c.params.get(key)) {
            Some(crate::model::Value::Choice(s)) => s.clone(),
            _ => c
                .and_then(|c| crate::library::def(&c.kind))
                .and_then(|d| d.param(key))
                .map(|d| d.default.display())
                .unwrap_or_default(),
        }
    };
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == id && x.a.interface == interface) || (x.b.comp == id && x.b.interface == interface))
    };
    let kind_of = |id: u32| p.comp(id).map(|c| c.kind.as_str()).unwrap_or("");
    let t_idx = l.seq.iter().position(|(_, r)| *r == Role::Turbine).unwrap_or(0);
    let turbine = l.seq[t_idx].0;
    for (i, (id, r)) in l.seq.iter().enumerate() {
        let high = i < t_idx;
        match r {
            Role::Hx if high && kind_of(*id) == "ref_condenser" => {
                err(out, Some(*id), "a condenser belongs after the turbine (low-pressure side) of a power cycle".into())
            }
            Role::Hx if !high && kind_of(*id) == "ref_evaporator" => err(
                out,
                Some(*id),
                "an evaporator belongs between the pump and the turbine (high-pressure side); reheat is not supported"
                    .into(),
            ),
            Role::Receiver if high => {
                err(out, Some(*id), "a liquid receiver belongs after the condenser (low-pressure side) of a power cycle".into())
            }
            Role::IhxHot if high => err(
                out,
                Some(*id),
                "the hot side of a recuperator takes the turbine exhaust: wire 'hot_in' after the turbine and 'cold_in' to the pump discharge".into(),
            ),
            Role::IhxCold if !high => err(
                out,
                Some(*id),
                "the cold side of a recuperator takes the pump discharge liquid: wire 'cold_in' ahead of the evaporator".into(),
            ),
            _ => {}
        }
    }
    let has = |high: bool, kind: &str| {
        l.seq.iter().enumerate().any(|(i, (id, r))| *r == Role::Hx && (i < t_idx) == high && kind_of(*id) == kind)
    };
    if !has(true, "ref_evaporator") {
        err(out, Some(l.comp), "the power cycle needs an evaporator between the pump and the turbine".into());
    }
    if !has(false, "ref_condenser") {
        err(out, Some(l.comp), "the power cycle needs a condenser between the turbine and the pump".into());
    }
    let pump = l.comp;
    let bad = |id: u32, key: &str, lo: f64, hi: f64| num_of(id, key).is_some_and(|v| !(v > lo && v <= hi));
    if choice_of(pump, "perf") == PUMP_PERF[0] {
        if bad(pump, "disp", 0.0, f64::INFINITY) {
            err(out, Some(pump), "pump displacement must be positive".into());
        }
        if bad(pump, "eta_v", 0.0, 1.0) {
            err(out, Some(pump), "pump volumetric efficiency must lie in (0, 1]".into());
        }
    } else if bad(pump, "dp0", 0.0, f64::INFINITY)
        || bad(pump, "q_max", 0.0, f64::INFINITY)
        || bad(pump, "n_ref", 0.0, f64::INFINITY)
    {
        err(out, Some(pump), "the pump head curve needs a positive shut-off pressure rise, free-delivery flow and rated speed".into());
    }
    if bad(pump, "eta_is", 0.0, 1.0) || bad(pump, "eta_motor", 0.0, 1.0) {
        err(out, Some(pump), "pump isentropic and motor efficiencies must lie in (0, 1]".into());
    }
    if num_of(pump, "tau").is_some_and(|v| v < 0.0) {
        err(out, Some(pump), "pump start-up time constant cannot be negative".into());
    }
    if bad(turbine, "mdot_d", 0.0, f64::INFINITY)
        || bad(turbine, "p_in_d", 0.0, f64::INFINITY)
        || bad(turbine, "t_in_d", 0.0, f64::INFINITY)
        || bad(turbine, "p_out_d", 0.0, f64::INFINITY)
        || bad(turbine, "rpm_d", 0.0, f64::INFINITY)
    {
        err(out, Some(turbine), "the design point of the swallowing law (mass flow, pressures, temperature, speed) must be positive".into());
    }
    if let (Some(pi), Some(po)) = (num_of(turbine, "p_in_d"), num_of(turbine, "p_out_d"))
        && po >= pi
    {
        err(out, Some(turbine), "the design outlet pressure must lie below the design inlet pressure".into());
    }
    if bad(turbine, "eta_is", 0.0, 1.0) {
        err(out, Some(turbine), "turbine isentropic efficiency must lie in (0, 1]".into());
    }
    if num_of(turbine, "c_nu").is_some_and(|v| v < 0.0) {
        err(out, Some(turbine), "the velocity-ratio curvature cannot be negative".into());
    }
    for id in [pump, turbine] {
        let drive = choice_of(id, "drive");
        let shaft = drive == PWR_DRIVES[1];
        if shaft && !wired(id, "shaft") {
            err(out, Some(id), "the shaft drive needs a shaft wired to the 'shaft' interface".into());
        }
        if !shaft && wired(id, "shaft") {
            out.push(Issue {
                error: false,
                comp: Some(id),
                conn: None,
                msg: format!(
                    "the 'shaft' interface is wired, but 'Drive' is '{drive}' — the shaft connection is ignored (switch 'Drive' to '{}' to use it)",
                    PWR_DRIVES[1]
                ),
            });
        }
    }
}

/// Model checks of the refrigerant loops.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    if !p.components.iter().any(|c| is_refrig(&c.kind)) {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Static) {
        err(out, None, "refrigerant cycles run in the Transient and Static studies".into());
    }
    let loops = match topology(p) {
        Ok(l) => l,
        Err((id, m)) => {
            err(out, id, m);
            return;
        }
    };
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == id && x.a.interface == interface) || (x.b.comp == id && x.b.interface == interface))
    };
    let choice = |id: u32, key: &str| -> String {
        let c = p.comp(id);
        match c.and_then(|c| c.params.get(key)) {
            Some(crate::model::Value::Choice(s)) => s.clone(),
            _ => c
                .and_then(|c| crate::library::def(&c.kind))
                .and_then(|d| d.param(key))
                .map(|d| d.default.display())
                .unwrap_or_default(),
        }
    };
    for l in &loops {
        if l.power {
            validate_power(p, l, out);
            continue;
        }
        let valve = l.seq.iter().position(|(_, r)| *r == Role::Valve).unwrap_or(0);
        let vmode = choice(l.seq[valve].0, "mode");
        let accs = l.seq.iter().filter(|(_, r)| *r == Role::Accum).count();
        let recs = l.seq.iter().filter(|(_, r)| *r == Role::Receiver).count();
        for (i, (id, r)) in l.seq.iter().enumerate() {
            let high = i < valve;
            if *r == Role::Accum && high {
                err(
                    out,
                    Some(*id),
                    "a suction accumulator belongs on the low-pressure side (between the valve and the compressor)"
                        .into(),
                );
            }
            if *r == Role::Receiver && !high {
                err(
                    out,
                    Some(*id),
                    "a liquid receiver belongs on the high-pressure side (between the compressor and the valve)".into(),
                );
            }
        }
        let low_closures = accs + usize::from(!vmode.starts_with("High-pressure"));
        if low_closures != 1 {
            err(
                out,
                Some(l.seq[valve].0),
                if accs > 0 && !vmode.starts_with("High-pressure") {
                    "a thermostatic / orifice valve and a suction accumulator both fix the low pressure: remove one (or use a high-pressure control valve)".into()
                } else {
                    "a high-pressure control valve needs a suction accumulator to fix the low pressure".into()
                },
            );
        }
        if recs > 1 || (recs == 1 && vmode.starts_with("High-pressure")) {
            err(
                out,
                Some(l.seq[valve].0),
                "the high pressure is fixed twice (receivers / high-pressure control valve): keep one".into(),
            );
        }
        if (vmode.starts_with("Thermostatic") || vmode.starts_with("Electronic"))
            && !l.seq[valve..]
                .iter()
                .any(|(id, r)| *r == Role::Hx && p.comp(*id).is_some_and(|c| c.kind == "ref_evaporator"))
        {
            err(out, Some(l.seq[valve].0), "a thermostatic / electronic valve needs an evaporator downstream (its superheat bulb sits at the evaporator outlet)".into());
        }
        if recs == 0
            && !vmode.starts_with("High-pressure")
            && choice(l.comp, "closure") == CLOSURES[0]
            && !l.seq[..valve]
                .iter()
                .any(|(id, r)| *r == Role::Hx && p.comp(*id).is_some_and(|c| c.kind == "ref_condenser"))
        {
            err(
                out,
                Some(l.comp),
                "the subcooling closure needs a condenser between the compressor and the valve".into(),
            );
        }
        let drive = choice(l.comp, "drive");
        if drive.starts_with("Thermostat") && !wired(l.comp, "sensor") {
            err(out, Some(l.comp), "the thermostat drive reads the temperature of the thermal node wired to the 'sensor' interface: wire it".into());
        }
        if drive.starts_with("Thermostat") {
            let num = |key: &str| -> Option<f64> {
                let c = p.comp(l.comp)?;
                match c.params.get(key) {
                    Some(crate::model::Value::Num(v)) => Some(*v),
                    None => crate::library::def(&c.kind)
                        .and_then(|d| d.param(key))
                        .and_then(|d| if let crate::model::Value::Num(v) = d.default { Some(v) } else { None }),
                    _ => None,
                }
            };
            if let (Some(t_in), Some(t_out)) = (num("T_cut_in"), num("T_cut_out"))
                && t_out >= t_in
            {
                err(
                    out,
                    Some(l.comp),
                    format!(
                        "the cut-out temperature ({t_out} K) must lie below the cut-in temperature ({t_in} K): the compressor starts above cut-in and stops below cut-out"
                    ),
                );
            }
        }
        if drive.starts_with("Shaft") && !wired(l.comp, "shaft") {
            err(out, Some(l.comp), "the shaft drive needs a shaft wired to the 'shaft' interface".into());
        }
        if !drive.starts_with("Shaft") && wired(l.comp, "shaft") {
            warn(
                out,
                Some(l.comp),
                format!(
                    "the 'shaft' interface is wired, but 'Drive' is '{drive}' — the shaft connection is ignored (switch 'Drive' to '{}' to use it)",
                    DRIVES[2]
                ),
            );
        }
        if !drive.starts_with("Thermostat") && wired(l.comp, "sensor") {
            warn(
                out,
                Some(l.comp),
                format!(
                    "the 'sensor' interface is wired, but 'Drive' is '{drive}' — the thermal sensor connection is ignored (switch 'Drive' to '{}' to use it)",
                    DRIVES[1]
                ),
            );
        }
    }
    let first_case = p.cases.cases.iter().position(|cs| cs.active).unwrap_or(0);
    let num_val = |c: &crate::model::Component, key: &str| -> Option<f64> {
        match c.params.get(key) {
            Some(crate::model::Value::Num(v)) => Some(*v),
            Some(crate::model::Value::Param(name)) => p.cases.value(name, first_case),
            None => crate::library::def(&c.kind)
                .and_then(|d| d.param(key))
                .and_then(|d| if let crate::model::Value::Num(v) = d.default { Some(v) } else { None }),
            _ => None,
        }
    };
    let fn_has_negative = |spec: &FnSpec, t_end: f64| -> bool {
        match spec {
            FnSpec::Const { v } => *v < 0.0,
            FnSpec::Ramp { y0, slope } => *y0 < 0.0 || (*y0 + *slope * t_end.max(0.0)) < 0.0,
            FnSpec::Sine { amp, offset, .. } => *offset - amp.abs() < 0.0,
            FnSpec::Step { y0, y1, .. } => *y0 < 0.0 || *y1 < 0.0,
            FnSpec::Pulse { value, .. } => *value < 0.0,
            FnSpec::Table { pts } => pts.iter().any(|pt| pt[1] < 0.0),
            FnSpec::File { pts, scale, .. } => pts.iter().any(|pt| pt[1] * *scale < 0.0),
            FnSpec::Poly { .. } => spec.eval(0.0) < 0.0 || spec.eval(t_end.max(0.0)) < 0.0,
        }
    };
    for c in p.components.iter().filter(|c| is_refrig(&c.kind)) {
        match c.kind.as_str() {
            "ref_compressor" => {
                if num_val(c, "disp").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "compressor displacement must be positive".into());
                }
                if num_val(c, "eta_is").is_some_and(|v| v <= 0.0 || v > 1.0) {
                    err(out, Some(c.id), "compressor isentropic efficiency must lie in (0, 1]".into());
                }
                if num_val(c, "eta_motor").is_some_and(|v| v <= 0.0 || v > 1.0) {
                    err(out, Some(c.id), "compressor motor efficiency must lie in (0, 1]".into());
                }
                if num_val(c, "f_loss").is_some_and(|v| v < 0.0 || v >= 1.0) {
                    err(out, Some(c.id), "compressor shell heat loss fraction must lie in [0, 1)".into());
                }
                if num_val(c, "tau").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "compressor start-up time constant cannot be negative".into());
                }
                if choice(c.id, "closure") == CLOSURES[1] && num_val(c, "charge").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "refrigerant charge must be positive".into());
                }
                let drive = choice(c.id, "drive");
                if drive == DRIVES[0] {
                    if let Some(crate::model::Value::Func(spec)) = c.params.get("rpm")
                        && fn_has_negative(spec, p.study.t_end)
                    {
                        err(out, Some(c.id), "compressor speed cannot be negative".into());
                    }
                } else if drive == DRIVES[1] {
                    if num_val(c, "rpm_on").is_some_and(|v| v < 0.0) {
                        err(out, Some(c.id), "compressor speed cannot be negative".into());
                    }
                } else if drive == DRIVES[2] && num_val(c, "rpm_static").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "compressor speed cannot be negative".into());
                }
            }
            "ref_condenser" | "ref_evaporator" => {
                if num_val(c, "ua").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "conductance UA cannot be negative".into());
                }
                if num_val(c, "ua1").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "single-phase conductance factor cannot be negative".into());
                }
                if num_val(c, "dp").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "rated pressure drop cannot be negative".into());
                }
                if choice(c.id, "geometry") == GEOMETRY[0] && num_val(c, "vol").is_some_and(|v| v < 0.0) {
                    err(out, Some(c.id), "internal volume cannot be negative".into());
                }
                if choice(c.id, "secondary") == SECONDARY[0] {
                    if num_val(c, "flow").is_some_and(|v| v < 0.0) {
                        err(out, Some(c.id), "secondary mass flow cannot be negative".into());
                    }
                    if num_val(c, "cp").is_some_and(|v| v <= 0.0) {
                        err(out, Some(c.id), "secondary specific heat must be positive".into());
                    }
                }
            }
            "ref_valve" => {
                let mode = choice(c.id, "mode");
                if mode == VALVES[1] && num_val(c, "cda").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "orifice flow area C_d·A must be positive".into());
                }
                if mode == VALVES[3] && num_val(c, "cda_max").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "electronic valve full-open flow area C_d·A must be positive".into());
                }
            }
            "ref_ihx" => {
                if num_val(c, "eps").is_some_and(|v| v < 0.0 || v > 1.0) {
                    err(out, Some(c.id), "internal heat exchanger effectiveness must lie in [0, 1]".into());
                }
            }
            _ => {}
        }
    }
}

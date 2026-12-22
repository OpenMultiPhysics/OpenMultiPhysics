//! Library definitions of the gas dynamics and combustion components (`gas_*`).

use super::chem::{CHEM_DUCT, CHEM_VOL};
use super::params::{
    GasCompressorParams, GasEcuParams, GasFuelInjectorParams, GasHelmholtzParams, GasInjectorParams, GasMicParams,
    GasMufflerParams, GasNozzleParams, GasOrificeParams, GasQuarterWaveParams, GasSetupParams, GasSourceParams,
    GasSparkPlugParams, GasThrottleParams, GasTurbineParams, GasValveParams,
};
use crate::comp_def::{
    Cat, CompDef, Dim, Domain, FREQ_STUDY, InterfaceDef, ParamDef, Side, boolean, choice, func, housing_axis,
    housing_interface, int, interface, num, text, vec3,
};
use crate::model::FnSpec;

/// Whether `kind` is a gas dynamics component.
pub fn is_gas(kind: &str) -> bool {
    kind.starts_with("gas_")
}

pub const MECHS: &[&str] = &[
    "gri30.yaml (natural gas, propane, hydrogen: 53 species)",
    "h2o2.yaml (hydrogen–oxygen: 10 species)",
    "nDodecane_Reitz.yaml (diesel surrogate: 100 species)",
    "air.yaml (air, no fuel)",
    "Custom mechanism file",
];
pub const COMP_MODES: &[&str] =
    &["Air (Gas Setup oxidizer)", "Fuel–air mixture", "Burned fuel–air mixture", "Mole fractions", "Mass fractions"];
pub const TERMS: &[&str] = &["Open end (unflanged)", "Open end (flanged)", "Pressure release (p = 0)", "Anechoic"];
pub const PROFILES: &[&str] = &["Conical (linear diameter)", "Exponential horn", "Area table A(x)"];
pub const FRICTION: &[&str] = &["Smooth wall (Blasius)", "Constant Darcy factor", "Frictionless"];
pub const PIPE_HEAT: &[&str] = &["Adiabatic", "Wall temperature (Dittus–Boelter)"];
pub const COMBUSTION: &[&str] = &[
    "Wiebe (prescribed burn rate)",
    "Spark ignition (spark plug / ECU)",
    "Detailed kinetics (Cantera)",
    "Global one-step (Westbrook–Dryer)",
    "Motored (no combustion)",
];
pub const INJ_MODES: &[&str] =
    &["Port injection (into the node it is wired to)", "Direct injection (into the cylinder)"];
pub const THROTTLE_CTRL: &[&str] = &["Position over time", "ECU (cmd interface)"];
pub const ADVANCE_MODES: &[&str] = &["Constant", "Speed table + load correction"];
pub const FUELING: &[&str] = &["Premixed (fuel in the intake charge)", "Direct injection"];
pub const HEAT_MODELS: &[&str] = &["Woschni", "Hohenberg", "Adiabatic"];
pub const VALVE_CTRL: &[&str] = &["Time function", "Crank angle (cycle, crank interface)"];
pub const ROTARY_PORTS: &[&str] = &["Peripheral (Race)", "Side (Street)", "Custom"];
pub const ROTARY_COMBUSTION: &[&str] = &[COMBUSTION[0], COMBUSTION[1], COMBUSTION[4]];

const COMP_HELP: &str = "Initial gas: air (the oxidizer of the Gas Setup), a fuel–air mixture at an equivalence ratio, its complete-combustion products, or explicit mole / mass fractions 'CH4:1, O2:2, N2:7.52' of mechanism species.";

/// Composition attributes (prefix-free keys: comp, fuel, phi, x).
pub fn comp_params(group: &'static str, default: &str, fuel: &str, phi: f64) -> Vec<ParamDef> {
    vec![
        choice("comp", "Composition", group, COMP_MODES, default).help(COMP_HELP),
        text("fuel", "Fuel (mole fractions)", group, fuel)
            .when("comp", &["Fuel–air mixture", "Burned fuel–air mixture"])
            .help("Fuel species of the mechanism, e.g. CH4, C3H8, H2, or a blend 'CH4:0.9, C2H6:0.1'."),
        num("phi", "Equivalence ratio φ", group, "-", phi)
            .when("comp", &["Fuel–air mixture", "Burned fuel–air mixture"])
            .help(
                "Fuel-to-oxidizer equivalence ratio φ = (F/O) / (F/O)_stoich (< 1 lean, 1 stoichiometric, > 1 rich).",
            ),
        text("x", "Fractions", group, "O2:1, N2:3.76").when("comp", &["Mole fractions", "Mass fractions"]).help(
            "Explicit species mole or mass fractions (matching the Composition mode), e.g. 'CH4:1, O2:2, N2:7.52'.",
        ),
    ]
}

fn state_params(p0: f64, t0: f64) -> Vec<ParamDef> {
    vec![
        num("p0", "Initial pressure", "Initial state", "Pa", p0).help("Initial uniform static pressure at t = 0."),
        num("T0", "Initial temperature", "Initial state", "K", t0),
    ]
}

fn g(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Gas, false, side)
}

/// Primary physics object of the component: a Cantera class where the component is a reactor-network
/// element, otherwise the built-in gas network element (Cantera `Solution` supplies the gas state).
fn gas_object(kind: &str) -> &'static str {
    match kind {
        "gas_setup" => "Cantera: Solution (mechanism file: species thermodynamics, kinetics and transport)",
        "gas_ambient" => "Cantera: Reservoir (gas at fixed pressure, temperature and composition)",
        "gas_volume" => "Cantera: IdealGasReactor (control volume with mass, energy and species balances)",
        "gas_combustor" => {
            "Cantera: IdealGasReactor (stirred combustion chamber with equilibrate or detailed kinetics)"
        }
        "gas_cylinder" => {
            "Cantera: IdealGasReactor with a moving Wall (slider-crank volume; Wiebe or kinetic combustion)"
        }
        "gas_rotary_rotor" => {
            "Gas network: 3-chamber Yamamoto Wankel rotary rotor (Benson port flow, dual-spark Wiebe, apex blowby, Woschni heat)"
        }
        "gas_duct" => "Cantera: Solution (thermodynamics and kinetics) in a reactive quasi-1D finite-volume duct",
        "gas_orifice" | "gas_valve" | "gas_throttle" => {
            "Cantera: Valve (flow element: isentropic compressible flow through C_d·A)"
        }
        "gas_injector" | "gas_fuel_injector" => "Cantera: MassFlowController (mass source of given composition)",
        "gas_pipe" => {
            "Gas network: quasi-1D compressible pipe (finite-volume Euler equations; Cantera Solution for the gas state)"
        }
        "gas_nozzle" => "Gas network: isentropic propulsion nozzle (choked flow, exit Mach number, thrust)",
        "gas_compressor" => "Gas network: Moore–Greitzer compressor (pressure-rise characteristic, surge dynamics)",
        "gas_turbine" => "Gas network: turbine (equivalent-nozzle swallowing capacity, isentropic efficiency)",
        "gas_source" => "Gas network: acoustic volume-velocity source",
        "gas_helmholtz" => "Gas network: Helmholtz resonator side branch (neck and cavity)",
        "gas_quarter_wave" => "Gas network: closed quarter-wave side-branch tube",
        "gas_muffler" => "Gas network: expansion-chamber muffler (short wide duct)",
        "gas_spark_plug" | "gas_ecu" => {
            "Gas network: engine control element (spark timing and fueling of the cylinder cycle)"
        }
        "gas_mic" => "Gas network: far-field monopole microphone on the open pipe ends of a node",
        _ => "Gas network: element of the gas dynamics network (Cantera Solution for the gas state)",
    }
}

fn cg(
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
        cat: Cat::Gas,
        also: &[Dim::D1],
        icon,
        chrono: gas_object(kind),
        description,
        interfaces,
        params,
    }
}

fn chem_param(opts: &'static [&'static str], default: &str) -> ParamDef {
    choice("chem", "Chemistry", "Chemistry", opts, default).help(
        "None: frozen composition. Equilibrium: the gas is held at chemical equilibrium (instant burning, Cantera equilibrate UV; without Cantera complete combustion). Detailed kinetics: the reactions of the mechanism in an adiabatic constant-volume reactor per step (Cantera). Global one-step: fuel + O2 → CO2 + H2O (+ N2 for NH3) at the Westbrook–Dryer rate (fast; also calibrated to Cantera ignition delays for ducts).",
    )
}

pub fn defs() -> Vec<CompDef> {
    let mut v = vec![];
    v.push(cg(
        "gas_setup",
        "Gas Setup",
        "⚗",
        "Gas model of the network: the Cantera mechanism (species thermodynamics, kinetics, transport), the oxidizer that 'air' means, the ambient state of open interfaces, solver and chemistry settings. Optional: without it gri30.yaml and standard air are used.",
        vec![],
        GasSetupParams::param_defs(),
    ));
    v.push(cg(
        "gas_ambient",
        "Ambient / Open End",
        "◌",
        "Reservoir of constant (or time-varying) pressure, temperature and composition: the atmosphere at an open pipe end, intake air, an exhaust tail pipe outlet, a high-pressure supply. Pipe ends wired to it are open ends (pressure-release reflection); in the frequency-domain study it is the radiation impedance of the open end.",
        vec![g("node", Side::Left)],
        {
            let mut p = vec![
                func("p", "Pressure", "Main", "t [s]", "Pa", FnSpec::Const { v: 101325.0 }).help("Static pressure of the reservoir over time (sets back pressure or supply pressure at wired nodes)."),
                func("T", "Temperature", "Main", "t [s]", "K", FnSpec::Const { v: 300.0 }).help("Static temperature of gas entering the network from this reservoir over time."),
            ];
            p.extend(comp_params("Main", COMP_MODES[0], "CH4", 1.0));
            p.push(choice("term", "Acoustic termination", "Acoustics", TERMS, TERMS[0]).when("@study", FREQ_STUDY).help("Impedance of the open end in the frequency-domain analysis: unflanged / flanged pipe radiation (Levine–Schwinger), ideal pressure release, or anechoic (non-reflecting, for transmission loss)."));
            p
        },
    ));
    v.push(cg(
        "gas_volume",
        "Volume / Plenum",
        "▢",
        "0D control volume (plenum, intake / exhaust manifold collector, air box, receiver, cavity, pressure vessel): filling and emptying with mass, energy and species balances, optional wall heat transfer and chemistry (a stirred reactor). All three gas interfaces connect to the same volume. The 'heat' interface couples the wall to a node of the thermal network (its temperature is the wall temperature, the wall heat flows into it).",
        vec![g("a", Side::Left), g("b", Side::Right), g("c", Side::Top), interface("heat", Domain::Heat, false, Side::Bottom)],
        {
            let mut p = vec![num("v", "Volume", "Main", "m³", 1e-3).help("Internal gas volume of the plenum or control volume (sets gas mass storage and acoustic compliance).")];
            p.extend(state_params(101325.0, 300.0));
            p.extend(comp_params("Initial state", COMP_MODES[0], "CH4", 1.0));
            p.push(choice("wall", "Wall heat transfer", "Thermal", &["Adiabatic", "Heat transfer (h·A)"], "Adiabatic").help("Heat transfer h·A·(T_wall − T) through the wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen."));
            p.push(num("h_wall", "Heat transfer coefficient h", "Thermal", "W/(m²·K)", 20.0).help("Convective heat transfer coefficient h between the volume gas and the wall (Q = h·A·(T_wall − T))."));
            p.push(num("a_wall", "Wall area A", "Thermal", "m²", 0.05).help("Internal wall surface area A participating in convective heat exchange with the volume gas."));
            p.push(num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 350.0).when("wall", &["Heat transfer (h·A)"]).help("Fixed wall temperature used when 'Heat transfer (h·A)' is active and the 'heat' interface is left unwired."));
            p.push(chem_param(CHEM_VOL, CHEM_VOL[0]));
            p
        },
    ));
    v.push(cg(
        "gas_combustor",
        "Combustor",
        "🔥",
        "Combustion chamber of gas turbines, jet engines, air-breathing combustors and burners: a 0D stirred volume with a fuel injector and chemistry (fast equilibrium chemistry, Cantera detailed kinetics: a perfectly stirred reactor whose residence time follows from the network, or global one-step). Air enters at 'in', products leave at 'out'. The 'heat' interface couples the chamber wall to a node of the thermal network (liner, casing, cooling jacket): its temperature is the wall temperature, and the wall heat the gas loses flows into it.",
        vec![g("in", Side::Left), g("out", Side::Right), interface("heat", Domain::Heat, false, Side::Bottom)],
        {
            let mut p = vec![num("v", "Volume", "Main", "m³", 2e-3).help("Internal chamber volume of the stirred combustor (sets residence time and acoustic storage).")];
            p.push(text("fuel_in", "Injected fuel (mole fractions)", "Fuel", "CH4").help("Composition of the injected fuel stream as mechanism species mole fractions, e.g. 'CH4' or 'H2:0.5, CH4:0.5'."));
            p.push(func("fuel_flow", "Fuel mass flow", "Fuel", "t [s]", "kg/s", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 0.01 }).help("Fuel mass flow rate injected into the combustion chamber over time."));
            p.push(num("fuel_T", "Fuel temperature", "Fuel", "K", 300.0).help("Static temperature of the fuel stream entering the combustion chamber."));
            p.push(chem_param(CHEM_VOL, CHEM_VOL[1]));
            p.push(num("ignite", "Ignition time", "Chemistry", "s", 0.0).help("Chemistry is active from this time on (an igniter)."));
            p.push(choice("wall", "Wall heat transfer", "Thermal", &["Adiabatic", "Heat transfer (h·A)"], "Adiabatic").help("Heat transfer h·A·(T_wall − T) through the chamber wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen. Channel 'wall heat flow' [W]: heat into the gas (negative: the gas loses heat)."));
            p.push(num("h_wall", "Heat transfer coefficient h", "Thermal", "W/(m²·K)", 100.0).help("Convective heat transfer coefficient h between the hot combustor gas and the liner/wall (Q = h·A·(T_wall − T))."));
            p.push(num("a_wall", "Wall area A", "Thermal", "m²", 0.03).help("Internal liner/wall surface area A exchanging heat with the combustor gas."));
            p.push(num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 600.0).when("wall", &["Heat transfer (h·A)"]).help("Fixed wall temperature used when 'Heat transfer (h·A)' is active and the 'heat' interface is left unwired."));
            p.extend(state_params(101325.0, 300.0));
            p.extend(comp_params("Initial state", COMP_MODES[0], "CH4", 1.0));
            p
        },
    ));
    v.push(cg(
        "gas_cylinder",
        "Engine Cylinder",
        "⛽",
        "Reciprocating engine cylinder (spark ignition, compression ignition, homogeneous-charge compression ignition (HCCI); four- or two-stroke). It models a slider-crank volume, intake and exhaust valves with lift profiles, combustion by a Wiebe burn rate, Cantera detailed kinetics or a global one-step rate, premixed charge or direct injection, and Woschni / Hohenberg wall heat transfer. Wire 'spark' to a Spark Plug and 'inj' to Fuel Injectors (port or direct) for spark-ignition engines controlled by an engine control unit (ECU). Wire 'crank' to a mechanical shaft: the indicated torque drives it, and its angle times the cycle. Or wire 'piston' to a body moving in the bore: the gas force pushes it, and 'housing' takes the reaction. Unconnected, the crank turns at the given speed. Wire 'intake_valve' / 'exhaust_valve' to the 'lift' interface of a Poppet Valve of a valvetrain: the simulated valve lift (float and bounce included) then sets the valve flow area instead of the sinusoidal lift of the attributes (the valve timing attributes stay the reference of the compression and the cycle statistics: set the closing angle of the intake valve to the closing of the simulated valve).",
        vec![g("intake", Side::Left), g("exhaust", Side::Right), interface("crank", Domain::Shaft, false, Side::Bottom), interface("piston", Domain::Mech, false, Side::Top), housing_interface(Side::Top), interface("intake_valve", Domain::Valvetrain, false, Side::Top), interface("exhaust_valve", Domain::Valvetrain, false, Side::Top), interface("spark", Domain::Signal, false, Side::Top), interface("inj", Domain::Signal, false, Side::Bottom), interface("heat", Domain::Heat, false, Side::Bottom)],
        {
            let mut p = vec![
                num("bore", "Bore", "Geometry", "m", 0.086).help("Cylinder inner bore diameter D (piston cross-sectional area π·D²/4)."),
                num("stroke", "Stroke", "Geometry", "m", 0.086).help("Piston stroke S = 2·r_crank between bottom dead center (BDC) and top dead center (TDC)."),
                num("rod", "Connecting rod length", "Geometry", "m", 0.145).help("Connecting-rod center-to-center length L (must exceed stroke/2; controls slider-crank piston kinematics)."),
                num("cr", "Compression ratio", "Geometry", "-", 10.5).help("Geometric compression ratio r_c = (V_d + V_c) / V_c (> 1; sets clearance volume V_c = V_d / (r_c − 1))."),
                choice("strokes", "Cycle", "Geometry", &["4-stroke", "2-stroke"], "4-stroke").help("Operating cycle: 4-stroke (720° crank cycle) or 2-stroke (360° crank cycle)."),
                num("phase", "Crank angle offset (firing order)", "Geometry", "deg", 0.0).help("This cylinder is at firing TDC when the crank shaft angle is −offset (inline four, 1-3-4-2: 0, 180, 540, 360)."),
                num("rpm", "Speed (crank interface open)", "Geometry", "rpm", 2000.0).help("Constant crankshaft speed when neither the 'crank' shaft nor the 'piston' body interface is wired."),
                vec3("housing_axis", "Crank axis in the block frame", "Geometry", "-", [0.0, 0.0, 1.0]).help("With the crank shaft wired and no piston body (crank mode), the reaction of the gas torque on the crank acts on the body wired to 'housing' about this axis (direction of positive crank rotation in the block frame): the engine's roll torque on its mounts. Open 'housing': the reaction goes to the ground."),
                num("p_cc", "Crankcase pressure", "Geometry", "Pa", 101325.0).help("Crankcase gas pressure acting on the underside of the piston (net piston gas force is (p − p_cc)·A_piston)."),
                vec3("axis", "Cylinder axis (toward the head)", "Piston body", "-", [0.0, 0.0, 1.0]).help("Bore axis for a 3D piston body (absolute, initial frame of the block)."),
                num("theta0", "Initial crank angle (piston body)", "Piston body", "deg", 0.0).help("Cycle crank angle at t = 0 when the timing comes from the piston motion (no crank interface): sets the TDC reference."),
            ];
            for (pre, nm, open, close, lift, d) in [("iv", "Intake valve", 350.0, -140.0, 0.009, 0.032), ("ev", "Exhaust valve", 130.0, -350.0, 0.0085, 0.028)] {
                let gname: &'static str = if pre == "iv" { "Intake valve" } else { "Exhaust valve" };
                let _ = nm;
                let k = |s: &str| -> &'static str { Box::leak(format!("{pre}_{s}").into_boxed_str()) };
                p.push(num(k("open"), "Opens at (cycle angle)", gname, "deg", open).help("Cycle crank angle from −360 to 360 (four-stroke) with 0 at firing TDC: intake opens near 350 (10° before gas-exchange TDC), closes near −140 (40° after BDC)."));
                p.push(num(k("close"), "Closes at (cycle angle)", gname, "deg", close).help("Cycle crank angle at which the valve closes (0° = firing TDC; four-stroke range −360° to 360°)."));
                p.push(num(k("lift"), "Maximum lift", gname, "m", lift).help("Peak sinusoidal valve lift (sets maximum curtain area π·d·lift when not driven by a valvetrain component)."));
                p.push(num(k("d"), "Valve diameter", gname, "m", d).help("Nominal valve head / seat diameter d (curtain flow area scales with π·d·lift)."));
                p.push(int(k("n"), "Number of valves", gname, 2).help("Number of identical parallel valves on this port (multiplies total effective flow area)."));
                p.push(num(k("cd"), "Discharge coefficient", gname, "-", 0.6).help("Discharge coefficient C_d multiplying the valve curtain area n·π·d·lift."));
            }
            p.extend([
                choice("comb", "Combustion model", "Combustion", COMBUSTION, COMBUSTION[0]).help("Wiebe: the fuel burns at x_b = 1 − exp(−a·((θ − θ_s)/Δθ)^(m+1)) by the global reaction (spark ignition). Detailed kinetics: Cantera chemistry of the whole charge (auto-ignition: HCCI, knock, compression ignition with direct injection). Motored: no combustion."),
                num("soc", "Start of combustion", "Combustion", "deg", -15.0).when("comb", &["Wiebe (prescribed burn rate)"]).help("Crank angle of start of combustion θ_s for the prescribed Wiebe burn law (0° = firing TDC; negative is before TDC)."),
                num("dur", "Combustion duration", "Combustion", "deg", 50.0).when("comb", &["Wiebe (prescribed burn rate)"]).help("Total burn duration Δθ in crank-angle degrees for the prescribed Wiebe burn law."),
                num("wiebe_a", "Wiebe efficiency parameter a", "Combustion", "-", 5.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Wiebe efficiency factor a in x_b = 1 − exp(−a·((θ − θ_s)/Δθ)^(m+1)) (a = 5 gives 99.3 % burned at Δθ; a = 6.9 gives 99.9 %)."),
                num("wiebe_m", "Wiebe form factor m", "Combustion", "-", 2.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Wiebe shape (form) factor m controlling burn-rate asymmetry (typically 1.5–2.5 for spark-ignition flames)."),
                num("eta_c", "Combustion efficiency", "Combustion", "-", 0.98).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Maximum fraction of available fuel mass burned during combustion (typically 0.95–0.99)."),
                num("burn_dur", "Burn duration (φ = 1, 3000 rpm)", "Combustion", "deg", 45.0).when("comb", &["Spark ignition (spark plug / ECU)"]).help("10–90 % burn angle of a stoichiometric charge at 3000 rpm; it grows for lean and rich mixtures (laminar flame speed) and mildly with speed. Start of combustion = spark + ignition delay (Spark Plug)."),
                num("octane", "Fuel octane number (knock)", "Combustion", "-", 95.0).when("comb", &["Spark ignition (spark plug / ECU)"]).help("Knock: Livengood–Wu integral of the Douaud–Eyzat auto-ignition delay of the unburned gas (isentropically compressed from intake valve closing); knock when it reaches 1 before the end of combustion."),
                choice("fueling", "Fueling", "Fuel", FUELING, FUELING[0]).help("Fuel delivery method: Premixed (fuel enters with the intake gas) or Direct injection (fuel added directly into the cylinder)."),
                text("inj_fuel", "Injected fuel (mole fractions)", "Fuel", "CH4").when("fueling", &["Direct injection"]).help("Species mole fractions of directly injected fuel, e.g. 'CH4', 'C3H8', or 'C12H26'."),
                num("inj_mass", "Fuel mass per cycle", "Fuel", "kg", 2.0e-5).when("fueling", &["Direct injection"]).help("Total fuel mass injected per engine cycle in direct-injection mode (overridden if a Fuel Injector or Hydraulic Injector is wired to 'inj')."),
                num("soi", "Start of injection", "Fuel", "deg", -20.0).when("fueling", &["Direct injection"]).help("Cycle crank angle at start of direct fuel injection (0° = firing TDC; negative is before TDC)."),
                num("inj_dur", "Injection duration", "Fuel", "deg", 15.0).when("fueling", &["Direct injection"]).help("Crank-angle duration of the constant-rate direct fuel injection event."),
                num("inj_T", "Fuel temperature", "Fuel", "K", 350.0).when("fueling", &["Direct injection"]).help("Static temperature of the directly injected fuel vapour entering the cylinder."),
                choice("ht", "Wall heat transfer", "Thermal", HEAT_MODELS, HEAT_MODELS[0]).help("In-cylinder wall heat-transfer correlation: Woschni, Hohenberg, or Adiabatic (no wall heat loss)."),
                num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 450.0).when("ht", &["Woschni", "Hohenberg"]).help("With the 'heat' interface wired to a thermal node (liner, head, coolant), the wall temperature is the node's and the wall heat flows into it."),
                num("ht_mult", "Heat transfer multiplier", "Thermal", "-", 1.0).when("ht", &["Woschni", "Hohenberg"]).help("Calibration multiplier applied to the Woschni or Hohenberg wall heat transfer coefficient."),
                choice("friction", "Engine friction", "Friction", &["None", "Chen–Flynn (FMEP)"], "None").help("Friction mean effective pressure FMEP = 0.4 bar + 0.005·p_max + 0.09·S_p + 0.0009·S_p² (p_max in bar, mean piston speed S_p in m/s) × multiplier, as a torque against the crank rotation (crank kinematics only; a piston body carries its own friction)."),
                num("fric_mult", "Friction multiplier", "Friction", "-", 1.0).when("friction", &["Chen–Flynn (FMEP)"]).help("Calibration multiplier applied to the Chen–Flynn friction mean effective pressure (FMEP)."),
            ]);
            p.extend(state_params(101325.0, 330.0));
            p.extend(comp_params("Initial state", COMP_MODES[1], "CH4", 1.0));
            p
        },
    ));
    v.push(cg(
        "gas_rotary_rotor",
        "Rotary Engine Rotor",
        "◬",
        "Wankel rotary engine rotor (Yamamoto epitrochoid geometry, three simultaneous working chambers 360° e-shaft apart, each completing a 1080° cycle). Models peripheral or side intake/exhaust porting with smooth raised-cosine apex-seal sweeps, multi-chamber Benson characteristic pipe coupling, apex-seal compressible blowby across the three chambers, dual-spark superposed Wiebe combustion (leading and trailing plugs), Wankel Woschni wall heat transfer, and rotary FMEP friction. Wire 'shaft' to the eccentric shaft, 'spark' to a Spark Plug, 'inj' to a port Fuel Injector, and 'heat' to a thermal wall node.",
        vec![
            g("intake", Side::Left),
            g("exhaust", Side::Right),
            interface("shaft", Domain::Shaft, false, Side::Bottom),
            housing_interface(Side::Top),
            interface("spark", Domain::Signal, false, Side::Top),
            interface("inj", Domain::Signal, false, Side::Bottom),
            interface("heat", Domain::Heat, false, Side::Bottom),
        ],
        {
            let mut p = vec![
                num("e", "Eccentricity e", "Geometry", "m", 0.015).help("Eccentric shaft crank throw e (swept volume per face V_d = 3·√3·e·R·B)."),
                num("r_gen", "Generating radius R", "Geometry", "m", 0.105).help("Epitrochoid generating radius R (K = R/e, default K = 7.0 gives 654.7 cm³ per rotor)."),
                num("width", "Housing width B", "Geometry", "m", 0.080).help("Axial rotor housing width B [m]."),
                num("rc", "Compression ratio", "Geometry", "-", 10.0).help("Geometric compression ratio r_c = (V_d + V_c) / V_c (> 1)."),
                num("phase_deg", "Eccentric phase offset", "Geometry", "deg", 0.0).help("Eccentric phase offset φ [deg e-shaft] (4-rotor 1-3-2-4 firing: 0, 180, 270, 90)."),
                num("rpm", "Speed (shaft interface open)", "Geometry", "rpm", 3000.0).help("Constant eccentric shaft speed [rpm] used when the 'shaft' interface is left unwired."),
                housing_axis("Geometry"),
                num("p_cc", "Housing / crankcase pressure", "Geometry", "Pa", 101325.0).help("Reference housing back-pressure p_cc (cancels identically across all 3 chambers)."),
                choice("port_type", "Port type", "Porting", ROTARY_PORTS, ROTARY_PORTS[0]).help("Port timing preset: Peripheral (Race, 135° overlap), Side (Street, 24° overlap), or Custom port open/close angles."),
                num("in_open", "Intake port opens", "Porting", "deg", 475.0).when("port_type", &["Custom"]).help("Intake port opening angle in [-540, 540) deg e-shaft (0 = firing TDC, ±540 = overlap TDC)."),
                num("in_close", "Intake port closes", "Porting", "deg", -195.0).when("port_type", &["Custom"]).help("Intake port closing angle in [-540, 540) deg e-shaft (-270 = intake BDC)."),
                num("ex_open", "Exhaust port opens", "Porting", "deg", 195.0).when("port_type", &["Custom"]).help("Exhaust port opening angle in [-540, 540) deg e-shaft (+270 = expansion BDC)."),
                num("ex_close", "Exhaust port closes", "Porting", "deg", -470.0).when("port_type", &["Custom"]).help("Exhaust port closing angle in [-540, 540) deg e-shaft (±540 = overlap TDC)."),
                num("a_in", "Intake port area", "Porting", "m²", 1.81e-3).help("Maximum geometric intake port area A_in [m²]."),
                num("cd_in", "Intake discharge coefficient", "Porting", "-", 0.78).help("Intake port discharge coefficient C_d."),
                num("a_ex", "Exhaust port area", "Porting", "m²", 1.66e-3).help("Maximum geometric exhaust port area A_ex [m²]."),
                num("cd_ex", "Exhaust discharge coefficient", "Porting", "-", 0.80).help("Exhaust port discharge coefficient C_d."),
                num("apex_clearance", "Apex-seal blowby clearance", "Sealing", "m", 4e-5).help("Effective apex-seal tip leakage clearance c_apex [m] (leakage area = c_apex · B, C_d = 0.65)."),
                choice("comb", "Combustion model", "Combustion", ROTARY_COMBUSTION, ROTARY_COMBUSTION[0]).help("Dual-spark superposed Wiebe prescribed burn, Spark ignition (driven by Spark Plug / ECU), or Motored."),
                num("soc", "Start of combustion (leading)", "Combustion", "deg", -15.0).when("comb", &["Wiebe (prescribed burn rate)"]).help("Leading-plug start of combustion angle [deg e-shaft] (0 = firing TDC, negative = BTDC)."),
                num("burn_dur", "Burn duration", "Combustion", "deg", 68.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Reference Wiebe burn duration Δθ [deg e-shaft] (at φ = 1, 3000 rpm in Spark ignition mode)."),
                num("spark_split_deg", "Dual-spark split (L → T)", "Combustion", "deg", 10.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Trailing spark delay relative to leading spark Δθ_split = θ_T − θ_L [deg e-shaft]."),
                num("lead_frac", "Leading spark burn fraction", "Combustion", "-", 0.75).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Weight w_L of the leading spark branch in x_b = w_L·x_b,L + (1 − w_L)·x_b,T."),
                num("wiebe_a", "Wiebe efficiency parameter a", "Combustion", "-", 5.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Wiebe efficiency factor a."),
                num("wiebe_m", "Wiebe form factor m", "Combustion", "-", 2.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Wiebe shape factor m."),
                num("eta_c", "Combustion efficiency", "Combustion", "-", 0.93).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]).help("Fraction of trapped fuel mass consumed during combustion."),
                num("octane", "Fuel octane number (knock)", "Combustion", "-", 98.0).when("comb", &["Spark ignition (spark plug / ECU)"]).help("Octane rating used in the Douaud–Eyzat auto-ignition knock integral."),
                choice("ht", "Wall heat transfer", "Thermal", &["Woschni", "Adiabatic"], "Woschni").help("In-chamber convective heat transfer: Wankel Woschni correlation or Adiabatic."),
                num("t_wall", "Wall temperature (heat interface open)", "Thermal", "K", 450.0).when("ht", &["Woschni"]).help("Housing / rotor wall temperature used when the 'heat' interface is unwired."),
                num("ht_mult", "Heat transfer multiplier", "Thermal", "-", 1.0).when("ht", &["Woschni"]).help("Calibration multiplier on the Wankel Woschni heat-transfer coefficient."),
                num("fmep_c0", "FMEP constant c₀", "Friction", "bar", 0.45).help("Constant friction mean effective pressure term c₀ [bar]."),
                num("fmep_cp", "FMEP peak-pressure coeff c_p", "Friction", "-", 0.004).help("Peak chamber pressure friction coefficient c_p (added to FMEP as c_p · p_max)."),
                num("fmep_c1", "FMEP linear speed coeff c₁", "Friction", "bar·s/m", 0.05).help("Linear apex-speed friction coefficient c₁ [bar/(m/s)] in FMEP(v_apex)."),
                num("fmep_c2", "FMEP quadratic speed coeff c₂", "Friction", "bar·s²/m²", 0.0005).help("Quadratic apex-speed windage coefficient c₂ [bar/(m/s)²] in FMEP(v_apex)."),
            ];
            p.extend(state_params(101325.0, 330.0));
            p.extend(comp_params("Initial state", COMP_MODES[1], "CH4", 1.0));
            p
        },
    ));
    let pipe_common = |p: &mut Vec<ParamDef>| {
        p.push(int("ncells", "Number of cells (0 = auto)", "Discretization", 0).help("Finite volumes along the pipe; auto: cells of about 'cell size'. Resolve the shortest acoustic wavelength of interest with ≥ 10 cells."));
        p.push(num("dx", "Cell size (auto)", "Discretization", "m", 0.02).help(
            "Target finite-volume cell length used to size the pipe grid automatically when 'Number of cells' is 0.",
        ));
        p.push(choice("friction", "Wall friction", "Wall", FRICTION, FRICTION[0]).help("Pipe wall friction model: Smooth wall (Blasius turbulent correlation), Constant Darcy factor f_D, or Frictionless."));
        p.push(
            num("f_d", "Darcy friction factor", "Wall", "-", 0.02)
                .when("friction", &["Constant Darcy factor"])
                .help("Constant Darcy–Weisbach friction factor f_D in wall shear stress τ_w = (f_D/8)·ρ·u|u|."),
        );
        p.push(num("k_loss", "Minor loss coefficient K (bends)", "Wall", "-", 0.0).help("Distributed minor loss coefficient K (bends, fittings) spread uniformly along the pipe length as Δp = K·½ρu²."));
        p.push(choice("heat", "Wall heat transfer", "Wall", PIPE_HEAT, PIPE_HEAT[0]).help("Pipe wall heat-transfer model: Adiabatic, or convective heat exchange to Wall temperature via Dittus–Boelter (a wired 'heat' node always couples via Dittus–Boelter)."));
        p.push(num("T_wall", "Wall temperature", "Wall", "K", 400.0).when("heat", &["Wall temperature (Dittus–Boelter)"]).help("Fixed pipe wall temperature used in Dittus–Boelter convection when the 'heat' interface is left unwired."));
        p.push(
            text("probes", "Pressure probes at x (m)", "Output", "")
                .help("Positions along the pipe from end a, e.g. '0.1, 0.25'."),
        );
        p.push(boolean("losses", "Viscothermal losses", "Acoustics", true).when("@study", FREQ_STUDY).help("Include viscothermal boundary-layer attenuation and dispersion in the frequency-domain acoustic transfer matrix."));
    };
    v.push(cg(
        "gas_pipe",
        "Pipe / Duct",
        "═",
        "Quasi-1D compressible pipe (intake runner, exhaust primary, manifold, tail pipe, generic, tapered, conical or horn-shaped tube): finite-volume Euler equations with species transport, friction, bends and wall heat transfer: gas-exchange waves, acoustics, shocks. Ends: closed when unconnected, open into volumes / ambient, joined to other pipes or fed by valves and orifices. The 'heat' interface couples the pipe wall to a node of the thermal network (Dittus–Boelter convection to the node temperature; the heat flows into the node).",
        vec![g("a", Side::Left), g("b", Side::Right), interface("heat", Domain::Heat, false, Side::Bottom)],
        {
            let mut p = vec![
                num("length", "Length", "Geometry", "m", 0.5).help("Axial length L of the pipe between ends 'a' and 'b'."),
                num("d_a", "Diameter at a", "Geometry", "m", 0.04).help("Inner circular diameter at end 'a' (constant along the pipe if 'Diameter at b' matches it)."),
                num("d_b", "Diameter at b", "Geometry", "m", 0.04).help("Tapered / conical pipe when different from the diameter at a."),
                choice("profile", "Area profile", "Geometry", PROFILES, PROFILES[0]).help("Axial cross-sectional area variation from 'a' to 'b': linear diameter taper (Conical), Exponential horn, or explicit Area table A(x)."),
                func("area_tab", "Area A(x)", "Geometry", "x [m]", "m²", FnSpec::Table { pts: vec![[0.0, 1.2566e-3], [0.5, 1.2566e-3]] }).when("profile", &["Area table A(x)"]).help("Tabulated cross-sectional area A(x) along the pipe from x = 0 (end 'a') to x = length (end 'b')."),
            ];
            pipe_common(&mut p);
            p.extend(state_params(101325.0, 300.0));
            p.push(num("u0", "Initial velocity", "Initial state", "m/s", 0.0).help("Initial uniform axial gas velocity at t = 0 (positive from end 'a' toward end 'b')."));
            p.extend(comp_params("Initial state", COMP_MODES[0], "CH4", 1.0));
            p.push(chem_param(CHEM_DUCT, CHEM_DUCT[0]));
            p
        },
    ));
    v.push(cg(
        "gas_duct",
        "Reactive Duct / Annulus",
        "◎",
        "Reactive quasi-1D duct for novel engines: rotating detonation engines (an annulus: ends joined, fed through distributed injectors from a plenum at 'feed', exhausting axially to 'exit'), pulse detonation tubes, pulsejets and supersonic-combustion duct experiments. Shock-capturing finite volumes with chemistry (global one-step calibrated to Cantera ignition delays, or Cantera kinetics per cell) and an ignition region.",
        vec![g("a", Side::Left), g("b", Side::Right), g("feed", Side::Bottom), g("exit", Side::Top)],
        {
            let mut p = vec![
                num("length", "Length (annulus: circumference)", "Geometry", "m", 0.3).help("Axial duct length (or mean annulus circumference when 'Annulus (ends joined, periodic)' is enabled)."),
                num("area", "Cross-section area", "Geometry", "m²", 2e-4).help("Uniform cross-sectional flow area of the reactive duct or detonation annulus."),
                boolean("periodic", "Annulus (ends joined, periodic)", "Geometry", false).help("Connect end 'b' back to end 'a' to form a continuous periodic annulus (e.g. rotating detonation engine)."),
                int("ncells", "Number of cells", "Discretization", 300).help("Number of uniform finite-volume cells along the duct (use ≥ 200–400 to resolve sharp detonation fronts)."),
                num("inj_area", "Injection area per length", "Injection / exit", "m²/m", 0.004).help("Open area of the injector holes or slot per unit length, fed from the node at 'feed' (only while the feed pressure exceeds the duct pressure)."),
                num("inj_cd", "Injector discharge coefficient", "Injection / exit", "-", 0.7).help("Discharge coefficient C_d of the distributed feed injectors from the 'feed' plenum."),
                num("exit_area", "Exit area per length", "Injection / exit", "m²/m", 0.01).help("Axial outflow area per unit length to the node at 'exit' (RDE exhaust)."),
                num("exit_cd", "Exit discharge coefficient", "Injection / exit", "-", 0.9).help("Discharge coefficient C_d of the distributed axial exhaust outflow to the 'exit' node."),
                choice("friction", "Wall friction", "Wall", FRICTION, "Frictionless").help("Duct wall friction model: Smooth wall (Blasius), Constant Darcy factor f_D, or Frictionless."),
                num("f_d", "Darcy friction factor", "Wall", "-", 0.02).when("friction", &["Constant Darcy factor"]).help("Constant Darcy–Weisbach friction factor f_D applied along the duct wall."),
                num("k_loss", "Minor loss coefficient K", "Wall", "-", 0.0).help("Distributed minor loss coefficient K spread uniformly along the duct length."),
                choice("heat", "Wall heat transfer", "Wall", PIPE_HEAT, PIPE_HEAT[0]).help("Duct wall heat-transfer model: Adiabatic, or convective Dittus–Boelter exchange to Wall temperature."),
                num("T_wall", "Wall temperature", "Wall", "K", 600.0).when("heat", &["Wall temperature (Dittus–Boelter)"]).help("Fixed duct wall temperature used when Dittus–Boelter wall heat transfer is enabled."),
                text("probes", "Pressure probes at x (m)", "Output", "").help("Comma-separated axial positions x [m] from end 'a' where static pressure time-history probes are recorded (e.g. '0.05, 0.15')."),
                chem_param(CHEM_DUCT, CHEM_DUCT[2]),
                num("cal_T1", "Calibration temperature 1", "Chemistry", "K", 1100.0).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]).help("Lower temperature for Cantera constant-volume ignition-delay calibration of the global one-step Arrhenius parameters."),
                num("cal_T2", "Calibration temperature 2", "Chemistry", "K", 1400.0).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]).help("Upper temperature for Cantera constant-volume ignition-delay calibration of the global one-step Arrhenius parameters."),
                num("cal_p", "Calibration pressure", "Chemistry", "Pa", 5e5).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]).help("Static pressure used for Cantera ignition-delay calibration of the global one-step reaction rate."),
                boolean("ignite", "Ignition region", "Ignition", true).help("Initialize a high-temperature, high-pressure ignition driver region at t = 0 to initiate detonation or combustion."),
                num("ign_x0", "Ignition region from x", "Ignition", "m", 0.0).when("ignite", &["true"]).help("Starting axial coordinate x of the initial ignition hot-spot region."),
                num("ign_x1", "Ignition region to x", "Ignition", "m", 0.01).when("ignite", &["true"]).help("Ending axial coordinate x of the initial ignition hot-spot region."),
                num("ign_T", "Ignition temperature", "Ignition", "K", 2800.0).when("ignite", &["true"]).help("Initial gas temperature inside the ignition hot-spot region."),
                num("ign_p", "Ignition pressure", "Ignition", "Pa", 3e6).when("ignite", &["true"]).help("Initial static pressure inside the ignition hot-spot region."),
                num("ign_u", "Ignition gas velocity", "Ignition", "m/s", 800.0).when("ignite", &["true"]).help("Velocity of the hot gas toward +x: launches a single wave in that direction."),
                num("inert_x0", "Inert (burned) region from x", "Ignition", "m", 0.0).when("ignite", &["true"]).help("Cells filled with combustion products: no wave can run into them (one-directional start of an RDE)."),
                num("inert_x1", "Inert region to x", "Ignition", "m", 0.0).when("ignite", &["true"]).help("Ending axial coordinate x of the initial burned (inert) blocking region."),
            ];
            p.extend(state_params(101325.0, 300.0));
            p.push(num("u0", "Initial velocity", "Initial state", "m/s", 0.0).help("Initial uniform axial gas velocity outside the ignition region at t = 0 (positive toward +x)."));
            p.extend(comp_params("Initial state", COMP_MODES[1], "H2", 1.0));
            p
        },
    ));
    v.push(cg(
        "gas_orifice",
        "Orifice / Throttle",
        "⊘",
        "Restriction between two nodes: quasi-steady isentropic compressible flow through C_d·A (choked at the critical pressure ratio), in either direction. The opening fraction f(t) makes it a throttle (or a valve opened by a schedule).",
        vec![g("a", Side::Left), g("b", Side::Right)],
        GasOrificeParams::param_defs(),
    ));
    v.push(cg(
        "gas_valve",
        "Valve",
        "⋈",
        "Valve of a given flow area opened by a time function or a cam profile over the crank angle (crank interface wired to a mechanical shaft): poppet, rotary, port or reed valves of novel engines, PDE valves, intake ports of two-strokes. Optional check (one-way a → b) behaviour.",
        vec![g("a", Side::Left), g("b", Side::Right), interface("crank", Domain::Shaft, false, Side::Bottom)],
        GasValveParams::param_defs(),
    ));
    v.push(cg(
        "gas_nozzle",
        "Nozzle (thrust)",
        "◁",
        "Converging or converging–diverging propulsion nozzle from the node at 'in' to the back pressure at 'out' (ambient when unconnected): isentropic choked flow, exit Mach number from the area ratio, thrust ṁ·u_e + (p_e − p_b)·A_e. With 'mount' wired to a body the thrust pushes it along the thrust direction (body frame).",
        vec![g("in", Side::Left), g("out", Side::Right), interface("mount", Domain::Mech, false, Side::Top)],
        GasNozzleParams::param_defs(),
    ));
    v.push(cg(
        "gas_compressor",
        "Turbo Compressor",
        "⟴",
        "Centrifugal / axial compressor with a Moore–Greitzer pressure-rise characteristic Ψ(Φ) scaled with the tip speed of the shaft, duct inertia (surge and rotating-stall dynamics with a plenum) and a parabolic efficiency island. The shaft interface takes the absorbed power from a mechanical shaft (turbocharger, gas-turbine spool); unconnected it turns at the given speed. Results: corrected mass flow ṁ·√(T01/288.15 K)/(p01/101325 Pa), corrected speed, tip speed and the surge margin (Φ − 2W)/(2W); curves give the compressor map (pressure ratio against corrected flow on speed lines of the characteristic at 50–110 % of the largest corrected speed reached, the surge line Φ = 2W and the operating trajectory).",
        vec![g("in", Side::Left), g("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Top)],
        GasCompressorParams::param_defs(),
    ));
    v.push(cg(
        "gas_turbine",
        "Turbine",
        "⟳",
        "Radial or axial turbine: swallowing capacity of an equivalent nozzle (choked at high expansion ratios), isentropic efficiency over the blade-speed ratio U/c_s. The power drives the mechanical shaft wired to 'shaft' (turbocharger, gas-turbine spool, free power turbine); unconnected it turns at the given speed. The efficiency (and so the torque) vanishes at standstill: a gas-turbine spool needs a starter torque to light up. Optional bearing and windage loss (mechanical efficiency, speed-squared drag torque). Results: corrected mass flow and speed, blade-speed ratio U/c_s, expansion ratio and mechanical loss.",
        vec![g("in", Side::Left), g("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Top)],
        GasTurbineParams::param_defs(),
    ));
    v.push(cg(
        "gas_injector",
        "Injector / Mass Source",
        "⇣",
        "Mass source into the node it is wired to: port fuel injection, secondary air, water injection, a gas supply. Mass flow ṁ(t) of the given composition at the given temperature (vapour).",
        vec![g("node", Side::Right)],
        GasInjectorParams::param_defs(),
    ));
    v.push(cg(
        "gas_source",
        "Acoustic Source",
        "♪",
        "Volume-velocity source at a node: a loudspeaker or test signal in the time domain (q(t)), the excitation of the frequency-domain acoustic analysis (amplitude; anechoic = plane-wave source of a transmission-loss rig).",
        vec![g("node", Side::Right)],
        GasSourceParams::param_defs(),
    ));
    v.push(cg(
        "gas_helmholtz",
        "Helmholtz Resonator",
        "⚱",
        "Side-branch Helmholtz resonator (cavity volume behind a neck) at the node it is wired to: tuned at f = c/(2π)·√(A/(V·L_eff)) to cancel an exhaust or intake order. The neck is a short pipe, the cavity a volume.",
        vec![g("node", Side::Left)],
        GasHelmholtzParams::param_defs(),
    ));
    v.push(cg(
        "gas_quarter_wave",
        "Quarter-Wave Resonator",
        "⊓",
        "Closed side-branch tube at the node it is wired to: cancels the frequencies f = (2n − 1)·c/(4L) (intake and exhaust order tuning).",
        vec![g("node", Side::Left)],
        GasQuarterWaveParams::param_defs(),
    ));
    v.push(cg(
        "gas_muffler",
        "Expansion Chamber Muffler",
        "▭",
        "Expansion chamber between the pipes wired to 'in' and 'out': a short wide duct. Its transmission loss is 10·log10(1 + ¼(m − 1/m)²·sin²(kL)) for the area ratio m.",
        vec![g("in", Side::Left), g("out", Side::Right)],
        GasMufflerParams::param_defs(),
    ));
    v.push(cg(
        "gas_throttle",
        "Throttle Body",
        "⊖",
        "Butterfly throttle valve between the air intake and the plenum: flow area of the tilted plate A = (π d²/4)(1 − cos θ / cos θ₀) plus an idle-air bypass, choked or subsonic in both directions. The position (0 = closed at θ₀, 100 % = wide open) follows a time function (pedal) or the ECU command at 'cmd' (drive-by-wire) through a first-order actuator.",
        vec![g("a", Side::Left), g("b", Side::Right), interface("cmd", Domain::Signal, false, Side::Top)],
        GasThrottleParams::param_defs(),
    ));
    v.push(cg(
        "gas_fuel_injector",
        "Fuel Injector",
        "💧",
        "Solenoid fuel injector of a spark-ignition engine, timed by the cycle of the cylinder wired to 'cyl' (its 'inj' interface): port injection sprays into the node its 'node' interface is wired to (intake runner end or port) with a wall-film (x–τ, Aquino) transport delay; direct injection sprays into the cylinder. Each cycle it opens for the pulse width = fuel mass / static flow, ending at the end-of-injection angle. Fuel mass and timing come from the ECU wired to 'ecu', or from the attributes.",
        vec![g("node", Side::Right), interface("cyl", Domain::Signal, false, Side::Bottom), interface("ecu", Domain::Signal, false, Side::Left)],
        GasFuelInjectorParams::param_defs(),
    ));
    v.push(cg(
        "gas_spark_plug",
        "Spark Plug",
        "⚡",
        "Ignition of the cylinder wired to 'cyl' (its 'spark' interface; combustion model 'Spark ignition'): the spark fires at the advance before firing TDC set by the ECU wired to 'ecu' or by the attribute; the flame develops after an ignition delay (longer for lean / rich mixtures) and the charge burns by a Wiebe law whose duration follows the mixture and speed. Mixtures outside the flammability limits (φ < 0.5 or > 1.7) misfire.",
        vec![interface("cyl", Domain::Signal, false, Side::Right), interface("ecu", Domain::Signal, false, Side::Left)],
        GasSparkPlugParams::param_defs(),
    ));
    v.push(cg(
        "gas_ecu",
        "Engine Control Unit",
        "🖥",
        "Engine control unit (ECU) of a spark-ignition engine, sampled every study step. It reads engine speed from its cylinders, manifold pressure and temperature from the sensor at 'map' (wire it to the plenum), and exhaust λ from the sensor at 'lambda'. It controls:\n• throttle: drive-by-wire from the pedal with idle-speed PI control (lead on the engine acceleration, anti-windup at the throttle limits)\n• fuel: speed-density (volumetric efficiency × manifold density × displacement) at a target equivalence ratio, with closed-loop λ trim, rev limiter, deceleration fuel cut-off and injection timing\n• ignition: constant advance, or a speed table with load correction\nWire 'throttle', 'injection' and 'ignition' to the throttle bodies, fuel injectors and spark plugs.",
        vec![g("map", Side::Top), g("lambda", Side::Top), interface("throttle", Domain::Signal, false, Side::Right), interface("injection", Domain::Signal, false, Side::Right), interface("ignition", Domain::Signal, false, Side::Right)],
        GasEcuParams::param_defs(),
    ));
    v.push(cg(
        "gas_mic",
        "Microphone (radiated sound)",
        "🎙",
        "Far-field sound pressure radiated by the open pipe ends of the node it is wired to (tail pipe or intake mouth, wired to the same node as the pipe end and the Ambient): monopole p = ρ₀·(dq/dt)(t − r/c)/(4πr) from the volume velocity q leaving the ends. Time histories (spectra in the FFT view), overall SPL; in the frequency-domain study the radiated SPL spectrum.",
        vec![g("node", Side::Left)],
        GasMicParams::param_defs(),
    ));
    v.push(super::nozzle::def());
    v
}

/// Usage notes of the gas components (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_gas(kind) {
        return "";
    }
    "Gas interfaces wired together form a node. A node with a volume component (Volume, Combustor, Ambient) is that volume; pipe ends are open into it. Two pipe ends wired together are joined (area changes allowed); three or more form a junction volume. Valves, orifices, nozzles, turbomachines and cylinder valves wired to a single pipe end feed its end cell. A pipe end with nothing wired is closed; an unconnected flow-element interface opens to the ambient of the Gas Setup. The network sub-steps inside every Run Setup step (acoustic CFL). Coupled mechanical shafts and bodies exchange torques and forces once per step. Thermodynamics follow the Cantera mechanism of the Gas Setup; kinetics, equilibrium and flame speeds use the Cantera library. In the Steady State (frequency-domain) study, the network is linearized about its initial state (plane-wave acoustics: transmission loss, radiated sound)."
}

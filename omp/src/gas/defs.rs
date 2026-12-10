//! Library definitions of the gas dynamics and combustion components (`gas_*`).

use super::chem::{CHEM_DUCT, CHEM_VOL};
use crate::library::{boolean, choice, file, func, housing_axis, housing_interface, int, num, interface, text, vec3, Cat, CompDef, Dim, Domain, ParamDef, InterfaceDef, Side, FREQ_STUDY, TIME_STUDIES};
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
pub const COMP_MODES: &[&str] = &["Air (Gas Setup oxidizer)", "Fuel–air mixture", "Burned fuel–air mixture", "Mole fractions", "Mass fractions"];
pub const TERMS: &[&str] = &["Open end (unflanged)", "Open end (flanged)", "Pressure release (p = 0)", "Anechoic"];
pub const PROFILES: &[&str] = &["Conical (linear diameter)", "Exponential horn", "Area table A(x)"];
pub const FRICTION: &[&str] = &["Smooth wall (Blasius)", "Constant Darcy factor", "Frictionless"];
pub const PIPE_HEAT: &[&str] = &["Adiabatic", "Wall temperature (Dittus–Boelter)"];
pub const COMBUSTION: &[&str] = &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)", "Detailed kinetics (Cantera)", "Global one-step (Westbrook–Dryer)", "Motored (no combustion)"];
pub const INJ_MODES: &[&str] = &["Port injection (into the node it is wired to)", "Direct injection (into the cylinder)"];
pub const THROTTLE_CTRL: &[&str] = &["Position over time", "ECU (cmd interface)"];
pub const ADVANCE_MODES: &[&str] = &["Constant", "Speed table + load correction"];
pub const FUELING: &[&str] = &["Premixed (fuel in the intake charge)", "Direct injection"];
pub const HEAT_MODELS: &[&str] = &["Woschni", "Hohenberg", "Adiabatic"];
pub const VALVE_CTRL: &[&str] = &["Time function", "Crank angle (cycle, crank interface)"];

const COMP_HELP: &str = "Initial gas: air (the oxidizer of the Gas Setup), a fuel–air mixture at an equivalence ratio, its complete-combustion products, or explicit mole / mass fractions 'CH4:1, O2:2, N2:7.52' of mechanism species.";

/// Composition attributes (prefix-free keys: comp, fuel, phi, x).
pub fn comp_params(group: &'static str, default: &str, fuel: &str, phi: f64) -> Vec<ParamDef> {
    vec![
        choice("comp", "Composition", group, COMP_MODES, default).help(COMP_HELP),
        text("fuel", "Fuel (mole fractions)", group, fuel).when("comp", &["Fuel–air mixture", "Burned fuel–air mixture"]).help("Fuel species of the mechanism, e.g. CH4, C3H8, H2, or a blend 'CH4:0.9, C2H6:0.1'."),
        num("phi", "Equivalence ratio φ", group, "-", phi).when("comp", &["Fuel–air mixture", "Burned fuel–air mixture"]),
        text("x", "Fractions", group, "O2:1, N2:3.76").when("comp", &["Mole fractions", "Mass fractions"]),
    ]
}

fn state_params(p0: f64, t0: f64) -> Vec<ParamDef> {
    vec![num("p0", "Initial pressure", "Initial state", "Pa", p0), num("T0", "Initial temperature", "Initial state", "K", t0)]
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
        "gas_combustor" => "Cantera: IdealGasReactor (stirred combustion chamber with equilibrate or detailed kinetics)",
        "gas_cylinder" => "Cantera: IdealGasReactor with a moving Wall (slider-crank volume; Wiebe or kinetic combustion)",
        "gas_duct" => "Cantera: Solution (thermodynamics and kinetics) in a reactive quasi-1D finite-volume duct",
        "gas_orifice" | "gas_valve" | "gas_throttle" => "Cantera: Valve (flow element: isentropic compressible flow through C_d·A)",
        "gas_injector" | "gas_fuel_injector" => "Cantera: MassFlowController (mass source of given composition)",
        "gas_pipe" => "Gas network: quasi-1D compressible pipe (finite-volume Euler equations; Cantera Solution for the gas state)",
        "gas_nozzle" => "Gas network: isentropic propulsion nozzle (choked flow, exit Mach number, thrust)",
        "gas_compressor" => "Gas network: Moore–Greitzer compressor (pressure-rise characteristic, surge dynamics)",
        "gas_turbine" => "Gas network: turbine (equivalent-nozzle swallowing capacity, isentropic efficiency)",
        "gas_source" => "Gas network: acoustic volume-velocity source",
        "gas_helmholtz" => "Gas network: Helmholtz resonator side branch (neck and cavity)",
        "gas_quarter_wave" => "Gas network: closed quarter-wave side-branch tube",
        "gas_muffler" => "Gas network: expansion-chamber muffler (short wide duct)",
        "gas_spark_plug" | "gas_ecu" => "Gas network: engine control element (spark timing and fueling of the cylinder cycle)",
        "gas_mic" => "Gas network: far-field monopole microphone on the open pipe ends of a node",
        _ => "Gas network: element of the gas dynamics network (Cantera Solution for the gas state)",
    }
}

fn cg(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, interfaces: Vec<InterfaceDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Gas, also: &[Dim::D1], icon, chrono: gas_object(kind), description, interfaces, params }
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
        vec![
            choice("mech", "Mechanism", "Gas model", MECHS, MECHS[0]).help("Cantera YAML mechanism. Species thermodynamics are read from the file; kinetics, equilibrium and flame speeds use the Cantera library (scripts/build_cantera.sh)."),
            file("file", "Mechanism file", "Gas model", "Cantera mechanism", &["yaml", "yml"]).when("mech", &["Custom mechanism file"]),
            text("phase", "Phase name (empty: first)", "Gas model", "").when("mech", &["Custom mechanism file"]),
            text("oxidizer", "Oxidizer / air (mole fractions)", "Gas model", "O2:1, N2:3.76"),
            num("p_amb", "Ambient pressure", "Ambient", "Pa", 101325.0).help("State of gas interfaces left unconnected (they open to the ambient)."),
            num("T_amb", "Ambient temperature", "Ambient", "K", 300.0),
            num("cfl", "CFL number", "Solver", "-", 0.8).help("Acoustic Courant number of the pipe cells (≤ 1); the network sub-steps inside every study step."),
            num("chem_tmin", "Chemistry frozen below", "Solver", "K", 700.0).help("Kinetics are skipped in gas colder than this to save time. No reactions proceed there on engine time scales. Chemistry = Equilibrium is not frozen: cold premixed fuel in an equilibrium volume or pipe burns at once."),
            num("rtol", "Kinetics relative tolerance", "Solver", "-", 1e-7),
            num("atol", "Kinetics absolute tolerance", "Solver", "-", 1e-14),
            text("species_out", "Species reported (mole fractions)", "Output", "O2, CO2, H2O, CO, NO"),
        ],
    ));
    v.push(cg(
        "gas_ambient",
        "Ambient / Open End",
        "◌",
        "Reservoir of constant (or time-varying) pressure, temperature and composition: the atmosphere at an open pipe end, intake air, an exhaust tail pipe outlet, a high-pressure supply. Pipe ends wired to it are open ends (pressure-release reflection); in the frequency-domain study it is the radiation impedance of the open end.",
        vec![g("node", Side::Left)],
        {
            let mut p = vec![
                func("p", "Pressure", "Main", "t [s]", "Pa", FnSpec::Const { v: 101325.0 }),
                func("T", "Temperature", "Main", "t [s]", "K", FnSpec::Const { v: 300.0 }),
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
            let mut p = vec![num("v", "Volume", "Main", "m³", 1e-3)];
            p.extend(state_params(101325.0, 300.0));
            p.extend(comp_params("Initial state", COMP_MODES[0], "CH4", 1.0));
            p.push(choice("wall", "Wall heat transfer", "Thermal", &["Adiabatic", "Heat transfer (h·A)"], "Adiabatic").help("Heat transfer h·A·(T_wall − T) through the wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen."));
            p.push(num("h_wall", "Heat transfer coefficient h", "Thermal", "W/(m²·K)", 20.0));
            p.push(num("a_wall", "Wall area A", "Thermal", "m²", 0.05));
            p.push(num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 350.0).when("wall", &["Heat transfer (h·A)"]));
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
            let mut p = vec![num("v", "Volume", "Main", "m³", 2e-3)];
            p.push(text("fuel_in", "Injected fuel (mole fractions)", "Fuel", "CH4"));
            p.push(func("fuel_flow", "Fuel mass flow", "Fuel", "t [s]", "kg/s", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 0.01 }));
            p.push(num("fuel_T", "Fuel temperature", "Fuel", "K", 300.0));
            p.push(chem_param(CHEM_VOL, CHEM_VOL[1]));
            p.push(num("ignite", "Ignition time", "Chemistry", "s", 0.0).help("Chemistry is active from this time on (an igniter)."));
            p.push(choice("wall", "Wall heat transfer", "Thermal", &["Adiabatic", "Heat transfer (h·A)"], "Adiabatic").help("Heat transfer h·A·(T_wall − T) through the chamber wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen. Channel 'wall heat flow' [W]: heat into the gas (negative: the gas loses heat)."));
            p.push(num("h_wall", "Heat transfer coefficient h", "Thermal", "W/(m²·K)", 100.0));
            p.push(num("a_wall", "Wall area A", "Thermal", "m²", 0.03));
            p.push(num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 600.0).when("wall", &["Heat transfer (h·A)"]));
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
                num("bore", "Bore", "Geometry", "m", 0.086),
                num("stroke", "Stroke", "Geometry", "m", 0.086),
                num("rod", "Connecting rod length", "Geometry", "m", 0.145),
                num("cr", "Compression ratio", "Geometry", "-", 10.5),
                choice("strokes", "Cycle", "Geometry", &["4-stroke", "2-stroke"], "4-stroke"),
                num("phase", "Crank angle offset (firing order)", "Geometry", "deg", 0.0).help("This cylinder is at firing TDC when the crank shaft angle is −offset (inline four, 1-3-4-2: 0, 180, 540, 360)."),
                num("rpm", "Speed (crank interface open)", "Geometry", "rpm", 2000.0),
                vec3("housing_axis", "Crank axis in the block frame", "Geometry", "-", [0.0, 0.0, 1.0]).help("With the crank shaft wired and no piston body (crank mode), the reaction of the gas torque on the crank acts on the body wired to 'housing' about this axis (direction of positive crank rotation in the block frame): the engine's roll torque on its mounts. Open 'housing': the reaction goes to the ground."),
                num("p_cc", "Crankcase pressure", "Geometry", "Pa", 101325.0),
                vec3("axis", "Cylinder axis (toward the head)", "Piston body", "-", [0.0, 0.0, 1.0]).help("Bore axis for a 3D piston body (absolute, initial frame of the block)."),
                num("theta0", "Initial crank angle (piston body)", "Piston body", "deg", 0.0).help("Cycle crank angle at t = 0 when the timing comes from the piston motion (no crank interface): sets the TDC reference."),
            ];
            for (pre, nm, open, close, lift, d) in [("iv", "Intake valve", 350.0, -140.0, 0.009, 0.032), ("ev", "Exhaust valve", 130.0, -350.0, 0.0085, 0.028)] {
                let gname: &'static str = if pre == "iv" { "Intake valve" } else { "Exhaust valve" };
                let _ = nm;
                let k = |s: &str| -> &'static str { Box::leak(format!("{pre}_{s}").into_boxed_str()) };
                p.push(num(k("open"), "Opens at (cycle angle)", gname, "deg", open).help("Cycle crank angle from −360 to 360 (four-stroke) with 0 at firing TDC: intake opens near 350 (10° before gas-exchange TDC), closes near −140 (40° after BDC)."));
                p.push(num(k("close"), "Closes at (cycle angle)", gname, "deg", close));
                p.push(num(k("lift"), "Maximum lift", gname, "m", lift));
                p.push(num(k("d"), "Valve diameter", gname, "m", d));
                p.push(int(k("n"), "Number of valves", gname, 2));
                p.push(num(k("cd"), "Discharge coefficient", gname, "-", 0.6));
            }
            p.extend([
                choice("comb", "Combustion model", "Combustion", COMBUSTION, COMBUSTION[0]).help("Wiebe: the fuel burns at x_b = 1 − exp(−a·((θ − θ_s)/Δθ)^(m+1)) by the global reaction (spark ignition). Detailed kinetics: Cantera chemistry of the whole charge (auto-ignition: HCCI, knock, compression ignition with direct injection). Motored: no combustion."),
                num("soc", "Start of combustion", "Combustion", "deg", -15.0).when("comb", &["Wiebe (prescribed burn rate)"]),
                num("dur", "Combustion duration", "Combustion", "deg", 50.0).when("comb", &["Wiebe (prescribed burn rate)"]),
                num("wiebe_a", "Wiebe efficiency parameter a", "Combustion", "-", 5.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]),
                num("wiebe_m", "Wiebe form factor m", "Combustion", "-", 2.0).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]),
                num("eta_c", "Combustion efficiency", "Combustion", "-", 0.98).when("comb", &["Wiebe (prescribed burn rate)", "Spark ignition (spark plug / ECU)"]),
                num("burn_dur", "Burn duration (φ = 1, 3000 rpm)", "Combustion", "deg", 45.0).when("comb", &["Spark ignition (spark plug / ECU)"]).help("10–90 % burn angle of a stoichiometric charge at 3000 rpm; it grows for lean and rich mixtures (laminar flame speed) and mildly with speed. Start of combustion = spark + ignition delay (Spark Plug)."),
                num("octane", "Fuel octane number (knock)", "Combustion", "-", 95.0).when("comb", &["Spark ignition (spark plug / ECU)"]).help("Knock: Livengood–Wu integral of the Douaud–Eyzat auto-ignition delay of the unburned gas (isentropically compressed from intake valve closing); knock when it reaches 1 before the end of combustion."),
                choice("fueling", "Fueling", "Fuel", FUELING, FUELING[0]),
                text("inj_fuel", "Injected fuel (mole fractions)", "Fuel", "CH4").when("fueling", &["Direct injection"]),
                num("inj_mass", "Fuel mass per cycle", "Fuel", "kg", 2.0e-5).when("fueling", &["Direct injection"]),
                num("soi", "Start of injection", "Fuel", "deg", -20.0).when("fueling", &["Direct injection"]),
                num("inj_dur", "Injection duration", "Fuel", "deg", 15.0).when("fueling", &["Direct injection"]),
                num("inj_T", "Fuel temperature", "Fuel", "K", 350.0).when("fueling", &["Direct injection"]),
                choice("ht", "Wall heat transfer", "Thermal", HEAT_MODELS, HEAT_MODELS[0]),
                num("T_wall", "Wall temperature (heat interface open)", "Thermal", "K", 450.0).when("ht", &["Woschni", "Hohenberg"]).help("With the 'heat' interface wired to a thermal node (liner, head, coolant), the wall temperature is the node's and the wall heat flows into it."),
                num("ht_mult", "Heat transfer multiplier", "Thermal", "-", 1.0).when("ht", &["Woschni", "Hohenberg"]),
                choice("friction", "Engine friction", "Friction", &["None", "Chen–Flynn (FMEP)"], "None").help("Friction mean effective pressure FMEP = 0.4 bar + 0.005·p_max + 0.09·S_p + 0.0009·S_p² (p_max in bar, mean piston speed S_p in m/s) × multiplier, as a torque against the crank rotation (crank kinematics only; a piston body carries its own friction)."),
                num("fric_mult", "Friction multiplier", "Friction", "-", 1.0).when("friction", &["Chen–Flynn (FMEP)"]),
            ]);
            p.extend(state_params(101325.0, 330.0));
            p.extend(comp_params("Initial state", COMP_MODES[1], "CH4", 1.0));
            p
        },
    ));
    let pipe_common = |p: &mut Vec<ParamDef>| {
        p.push(int("ncells", "Number of cells (0 = auto)", "Discretization", 0).help("Finite volumes along the pipe; auto: cells of about 'cell size'. Resolve the shortest acoustic wavelength of interest with ≥ 10 cells."));
        p.push(num("dx", "Cell size (auto)", "Discretization", "m", 0.02));
        p.push(choice("friction", "Wall friction", "Wall", FRICTION, FRICTION[0]));
        p.push(num("f_d", "Darcy friction factor", "Wall", "-", 0.02).when("friction", &["Constant Darcy factor"]));
        p.push(num("k_loss", "Minor loss coefficient K (bends)", "Wall", "-", 0.0));
        p.push(choice("heat", "Wall heat transfer", "Wall", PIPE_HEAT, PIPE_HEAT[0]));
        p.push(num("T_wall", "Wall temperature", "Wall", "K", 400.0).when("heat", &["Wall temperature (Dittus–Boelter)"]));
        p.push(text("probes", "Pressure probes at x (m)", "Output", "").help("Positions along the pipe from end a, e.g. '0.1, 0.25'."));
        p.push(boolean("losses", "Viscothermal losses", "Acoustics", true).when("@study", FREQ_STUDY));
    };
    v.push(cg(
        "gas_pipe",
        "Pipe / Duct",
        "═",
        "Quasi-1D compressible pipe (intake runner, exhaust primary, manifold, tail pipe, generic, tapered, conical or horn-shaped tube): finite-volume Euler equations with species transport, friction, bends and wall heat transfer: gas-exchange waves, acoustics, shocks. Ends: closed when unconnected, open into volumes / ambient, joined to other pipes or fed by valves and orifices. The 'heat' interface couples the pipe wall to a node of the thermal network (Dittus–Boelter convection to the node temperature; the heat flows into the node).",
        vec![g("a", Side::Left), g("b", Side::Right), interface("heat", Domain::Heat, false, Side::Bottom)],
        {
            let mut p = vec![
                num("length", "Length", "Geometry", "m", 0.5),
                num("d_a", "Diameter at a", "Geometry", "m", 0.04),
                num("d_b", "Diameter at b", "Geometry", "m", 0.04).help("Tapered / conical pipe when different from the diameter at a."),
                choice("profile", "Area profile", "Geometry", PROFILES, PROFILES[0]),
                func("area_tab", "Area A(x)", "Geometry", "x [m]", "m²", FnSpec::Table { pts: vec![[0.0, 1.2566e-3], [0.5, 1.2566e-3]] }).when("profile", &["Area table A(x)"]),
            ];
            pipe_common(&mut p);
            p.extend(state_params(101325.0, 300.0));
            p.push(num("u0", "Initial velocity", "Initial state", "m/s", 0.0));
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
                num("length", "Length (annulus: circumference)", "Geometry", "m", 0.3),
                num("area", "Cross-section area", "Geometry", "m²", 2e-4),
                boolean("periodic", "Annulus (ends joined, periodic)", "Geometry", false),
                int("ncells", "Number of cells", "Discretization", 300),
                num("inj_area", "Injection area per length", "Injection / exit", "m²/m", 0.004).help("Open area of the injector holes or slot per unit length, fed from the node at 'feed' (only while the feed pressure exceeds the duct pressure)."),
                num("inj_cd", "Injector discharge coefficient", "Injection / exit", "-", 0.7),
                num("exit_area", "Exit area per length", "Injection / exit", "m²/m", 0.01).help("Axial outflow area per unit length to the node at 'exit' (RDE exhaust)."),
                num("exit_cd", "Exit discharge coefficient", "Injection / exit", "-", 0.9),
                choice("friction", "Wall friction", "Wall", FRICTION, "Frictionless"),
                num("f_d", "Darcy friction factor", "Wall", "-", 0.02).when("friction", &["Constant Darcy factor"]),
                num("k_loss", "Minor loss coefficient K", "Wall", "-", 0.0),
                choice("heat", "Wall heat transfer", "Wall", PIPE_HEAT, PIPE_HEAT[0]),
                num("T_wall", "Wall temperature", "Wall", "K", 600.0).when("heat", &["Wall temperature (Dittus–Boelter)"]),
                text("probes", "Pressure probes at x (m)", "Output", ""),
                chem_param(CHEM_DUCT, CHEM_DUCT[2]),
                num("cal_T1", "Calibration temperature 1", "Chemistry", "K", 1100.0).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]),
                num("cal_T2", "Calibration temperature 2", "Chemistry", "K", 1400.0).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]),
                num("cal_p", "Calibration pressure", "Chemistry", "Pa", 5e5).when("chem", &["Global one-step (calibrated to Cantera ignition delay)"]),
                boolean("ignite", "Ignition region", "Ignition", true),
                num("ign_x0", "Ignition region from x", "Ignition", "m", 0.0).when("ignite", &["true"]),
                num("ign_x1", "Ignition region to x", "Ignition", "m", 0.01).when("ignite", &["true"]),
                num("ign_T", "Ignition temperature", "Ignition", "K", 2800.0).when("ignite", &["true"]),
                num("ign_p", "Ignition pressure", "Ignition", "Pa", 3e6).when("ignite", &["true"]),
                num("ign_u", "Ignition gas velocity", "Ignition", "m/s", 800.0).when("ignite", &["true"]).help("Velocity of the hot gas toward +x: launches a single wave in that direction."),
                num("inert_x0", "Inert (burned) region from x", "Ignition", "m", 0.0).when("ignite", &["true"]).help("Cells filled with combustion products: no wave can run into them (one-directional start of an RDE)."),
                num("inert_x1", "Inert region to x", "Ignition", "m", 0.0).when("ignite", &["true"]),
            ];
            p.extend(state_params(101325.0, 300.0));
            p.push(num("u0", "Initial velocity", "Initial state", "m/s", 0.0));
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
        vec![num("d", "Diameter", "Main", "m", 0.02), num("cd", "Discharge coefficient", "Main", "-", 0.7), func("open", "Opening fraction f(t)", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })],
    ));
    v.push(cg(
        "gas_valve",
        "Valve",
        "⋈",
        "Valve of a given flow area opened by a time function or a cam profile over the crank angle (crank interface wired to a mechanical shaft): poppet, rotary, port or reed valves of novel engines, PDE valves, intake ports of two-strokes. Optional check (one-way a → b) behaviour.",
        vec![g("a", Side::Left), g("b", Side::Right), interface("crank", Domain::Shaft, false, Side::Bottom)],
        vec![
            num("d", "Port diameter", "Main", "m", 0.03),
            num("cd", "Discharge coefficient", "Main", "-", 0.65),
            choice("control", "Opening from", "Main", VALVE_CTRL, VALVE_CTRL[0]),
            func("f", "Opening fraction f(t)", "Main", "t [s]", "-", FnSpec::Pulse { t_on: 0.01, t_off: 0.02, value: 1.0 }).when("control", &["Time function"]),
            func("cam", "Opening fraction over cycle angle", "Main", "θ [deg]", "-", FnSpec::Table { pts: vec![[-360.0, 0.0], [-60.0, 0.0], [0.0, 1.0], [60.0, 0.0], [360.0, 0.0]] }).when("control", &["Crank angle (cycle, crank interface)"]),
            num("period", "Cycle length", "Main", "deg", 720.0).when("control", &["Crank angle (cycle, crank interface)"]),
            boolean("check", "Check valve (one-way a → b)", "Main", false),
        ],
    ));
    v.push(cg(
        "gas_nozzle",
        "Nozzle (thrust)",
        "◁",
        "Converging or converging–diverging propulsion nozzle from the node at 'in' to the back pressure at 'out' (ambient when unconnected): isentropic choked flow, exit Mach number from the area ratio, thrust ṁ·u_e + (p_e − p_b)·A_e. With 'mount' wired to a body the thrust pushes it along the thrust direction (body frame).",
        vec![g("in", Side::Left), g("out", Side::Right), interface("mount", Domain::Mech, false, Side::Top)],
        vec![
            num("a_t", "Throat area", "Main", "m²", 0.01),
            num("a_e", "Exit area", "Main", "m²", 0.01),
            num("cd", "Discharge coefficient", "Main", "-", 0.98),
            vec3("dir", "Thrust direction (body frame)", "Main", "-", [1.0, 0.0, 0.0]),
        ],
    ));
    v.push(cg(
        "gas_compressor",
        "Turbo Compressor",
        "⟴",
        "Centrifugal / axial compressor with a Moore–Greitzer pressure-rise characteristic Ψ(Φ) scaled with the tip speed of the shaft, duct inertia (surge and rotating-stall dynamics with a plenum) and a parabolic efficiency island. The shaft interface takes the absorbed power from a mechanical shaft (turbocharger, gas-turbine spool); unconnected it turns at the given speed.",
        vec![g("in", Side::Left), g("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Top)],
        vec![
            num("r_tip", "Tip radius", "Main", "m", 0.05),
            num("area", "Flow area", "Main", "m²", 0.004),
            num("len", "Equivalent duct length", "Main", "m", 0.3),
            num("psi0", "Shut-off pressure coefficient ψ_c0", "Characteristic", "-", 0.3),
            num("H", "Characteristic semi-height H", "Characteristic", "-", 0.25),
            num("W", "Characteristic semi-width W", "Characteristic", "-", 0.25),
            num("eta_max", "Peak isentropic efficiency", "Efficiency", "-", 0.78),
            num("phi_opt", "Flow coefficient at peak efficiency", "Efficiency", "-", 0.55),
            num("phi_w", "Efficiency island width", "Efficiency", "-", 0.4),
            num("rpm", "Speed (shaft interface open)", "Main", "rpm", 60000.0),
            housing_axis("Main"),
        ],
    ));
    v.push(cg(
        "gas_turbine",
        "Turbine",
        "⟳",
        "Radial or axial turbine: swallowing capacity of an equivalent nozzle (choked at high expansion ratios), isentropic efficiency over the blade-speed ratio U/c_s. The power drives the mechanical shaft wired to 'shaft' (turbocharger, gas-turbine spool, free power turbine); unconnected it turns at the given speed. The efficiency (and so the torque) vanishes at standstill: a gas-turbine spool needs a starter torque to light up.",
        vec![g("in", Side::Left), g("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Top)],
        vec![
            num("area", "Equivalent nozzle area", "Main", "m²", 0.002),
            num("cd", "Discharge coefficient", "Main", "-", 1.0),
            num("r_tip", "Rotor tip radius", "Main", "m", 0.045),
            num("eta_max", "Peak isentropic efficiency", "Efficiency", "-", 0.8),
            num("bsr_opt", "Blade-speed ratio at peak efficiency", "Efficiency", "-", 0.7),
            num("rpm", "Speed (shaft interface open)", "Main", "rpm", 60000.0),
            housing_axis("Main"),
        ],
    ));
    v.push(cg(
        "gas_injector",
        "Injector / Mass Source",
        "⇣",
        "Mass source into the node it is wired to: port fuel injection, secondary air, water injection, a gas supply. Mass flow ṁ(t) of the given composition at the given temperature (vapour).",
        vec![g("node", Side::Right)],
        vec![
            text("species", "Composition (mole fractions)", "Main", "CH4"),
            func("flow", "Mass flow", "Main", "t [s]", "kg/s", FnSpec::Const { v: 1e-3 }),
            num("T", "Temperature", "Main", "K", 300.0),
        ],
    ));
    v.push(cg(
        "gas_source",
        "Acoustic Source",
        "♪",
        "Volume-velocity source at a node: a loudspeaker or test signal in the time domain (q(t)), the excitation of the frequency-domain acoustic analysis (amplitude; anechoic = plane-wave source of a transmission-loss rig).",
        vec![g("node", Side::Right)],
        vec![
            func("q", "Volume velocity q(t)", "Main", "t [s]", "m³/s", FnSpec::Const { v: 0.0 }).when("@study", TIME_STUDIES),
            num("q_amp", "Volume velocity amplitude", "Main", "m³/s", 1e-4).when("@study", FREQ_STUDY),
            boolean("anechoic", "Anechoic source (plane wave, transmission loss)", "Main", true).when("@study", FREQ_STUDY),
            num("area", "Source duct area (0: connected pipe)", "Main", "m²", 0.0).when("@study", FREQ_STUDY),
        ],
    ));
    v.push(cg(
        "gas_helmholtz",
        "Helmholtz Resonator",
        "⚱",
        "Side-branch Helmholtz resonator (cavity volume behind a neck) at the node it is wired to: tuned at f = c/(2π)·√(A/(V·L_eff)) to cancel an exhaust or intake order. The neck is a short pipe, the cavity a volume.",
        vec![g("node", Side::Left)],
        vec![
            num("v", "Cavity volume", "Main", "m³", 1e-3),
            num("neck_l", "Neck length", "Main", "m", 0.05),
            num("neck_d", "Neck diameter", "Main", "m", 0.025),
            boolean("end_corr", "Neck end corrections", "Main", true).help("Lengthens the 1D neck to L_eff = L + 0.85·r (flanged cavity end) + 0.61·r (open end at the pipe): the radiation mass of the air moving in and out of both neck ends (transient and frequency-domain studies alike). Off: L_eff = L."),
            int("ncells", "Neck cells", "Discretization", 6),
            num("T0", "Gas temperature", "Main", "K", 300.0),
        ],
    ));
    v.push(cg(
        "gas_quarter_wave",
        "Quarter-Wave Resonator",
        "⊓",
        "Closed side-branch tube at the node it is wired to: cancels the frequencies f = (2n − 1)·c/(4L) (intake and exhaust order tuning).",
        vec![g("node", Side::Left)],
        vec![num("length", "Length", "Main", "m", 0.3), num("d", "Diameter", "Main", "m", 0.03), num("dx", "Cell size", "Discretization", "m", 0.01), num("T0", "Gas temperature", "Main", "K", 300.0)],
    ));
    v.push(cg(
        "gas_muffler",
        "Expansion Chamber Muffler",
        "▭",
        "Expansion chamber between the pipes wired to 'in' and 'out': a short wide duct. Its transmission loss is 10·log10(1 + ¼(m − 1/m)²·sin²(kL)) for the area ratio m.",
        vec![g("in", Side::Left), g("out", Side::Right)],
        vec![
            num("length", "Chamber length", "Main", "m", 0.3),
            num("d", "Chamber diameter", "Main", "m", 0.15),
            num("dx", "Cell size", "Discretization", "m", 0.01),
            num("T0", "Gas temperature", "Main", "K", 300.0),
            boolean("losses", "Viscothermal losses", "Acoustics", true).when("@study", FREQ_STUDY),
        ],
    ));
    v.push(cg(
        "gas_throttle",
        "Throttle Body",
        "⊖",
        "Butterfly throttle valve between the air intake and the plenum: flow area of the tilted plate A = (π d²/4)(1 − cos θ / cos θ₀) plus an idle-air bypass, choked or subsonic in both directions. The position (0 = closed at θ₀, 100 % = wide open) follows a time function (pedal) or the ECU command at 'cmd' (drive-by-wire) through a first-order actuator.",
        vec![g("a", Side::Left), g("b", Side::Right), interface("cmd", Domain::Signal, false, Side::Top)],
        vec![
            num("d", "Bore diameter", "Main", "m", 0.05),
            num("theta0", "Closed plate angle θ₀", "Main", "deg", 7.0),
            num("bypass", "Idle bypass area", "Main", "m²", 4e-6).help("Air passing a closed throttle (idle air control / leakage)."),
            num("cd", "Discharge coefficient", "Main", "-", 0.85),
            choice("control", "Position from", "Control", THROTTLE_CTRL, THROTTLE_CTRL[0]),
            func("pos", "Throttle position", "Control", "t [s]", "%", FnSpec::Const { v: 100.0 }).when("control", &["Position over time"]),
            num("tau", "Actuator time constant", "Control", "s", 0.02),
        ],
    ));
    v.push(cg(
        "gas_fuel_injector",
        "Fuel Injector",
        "💧",
        "Solenoid fuel injector of a spark-ignition engine, timed by the cycle of the cylinder wired to 'cyl' (its 'inj' interface): port injection sprays into the node its 'node' interface is wired to (intake runner end or port) with a wall-film (x–τ, Aquino) transport delay; direct injection sprays into the cylinder. Each cycle it opens for the pulse width = fuel mass / static flow, ending at the end-of-injection angle. Fuel mass and timing come from the ECU wired to 'ecu', or from the attributes.",
        vec![g("node", Side::Right), interface("cyl", Domain::Signal, false, Side::Bottom), interface("ecu", Domain::Signal, false, Side::Left)],
        vec![
            choice("mode", "Injection", "Main", INJ_MODES, INJ_MODES[0]),
            text("species", "Fuel (mole fractions)", "Main", "CH4"),
            num("T", "Fuel temperature", "Main", "K", 300.0),
            num("rate", "Static flow", "Main", "kg/s", 4e-3).help("Mass flow of the open injector (sets the pulse width)."),
            num("mass", "Fuel per cycle (no ECU)", "Timing", "kg", 2.4e-5),
            num("eoi", "End of injection (no ECU)", "Timing", "deg", 300.0).help("Cycle crank angle (0 = firing TDC, −360…360). End port injection on closed intake valves (≈ 300, exhaust stroke), and direct injection in the intake (−300) or compression stroke (−60)."),
            num("film_x", "Wall-film fraction X", "Wall film", "-", 0.25).when("mode", &["Port injection (into the node it is wired to)"]).help("Fraction of the injected fuel that lands on the port wall; the film evaporates with the time constant τ (transient lean / rich excursions on tip-in / tip-out)."),
            num("film_tau", "Film evaporation τ", "Wall film", "s", 0.08).when("mode", &["Port injection (into the node it is wired to)"]),
        ],
    ));
    v.push(cg(
        "gas_spark_plug",
        "Spark Plug",
        "⚡",
        "Ignition of the cylinder wired to 'cyl' (its 'spark' interface; combustion model 'Spark ignition'): the spark fires at the advance before firing TDC set by the ECU wired to 'ecu' or by the attribute; the flame develops after an ignition delay (longer for lean / rich mixtures) and the charge burns by a Wiebe law whose duration follows the mixture and speed. Mixtures outside the flammability limits (φ < 0.5 or > 1.7) misfire.",
        vec![interface("cyl", Domain::Signal, false, Side::Right), interface("ecu", Domain::Signal, false, Side::Left)],
        vec![
            num("advance", "Spark advance (no ECU)", "Main", "deg BTDC", 25.0),
            num("delay", "Ignition delay (φ = 1)", "Main", "ms", 0.5).help("Flame kernel development time from the spark to the start of the main burn."),
        ],
    ));
    v.push(cg(
        "gas_ecu",
        "Engine Control Unit",
        "🖥",
        "Engine control unit (ECU) of a spark-ignition engine, sampled every study step. It reads engine speed from its cylinders, manifold pressure and temperature from the sensor at 'map' (wire it to the plenum), and exhaust λ from the sensor at 'lambda'. It controls:\n• throttle: drive-by-wire from the pedal with idle-speed PI control (lead on the engine acceleration, anti-windup at the throttle limits)\n• fuel: speed-density (volumetric efficiency × manifold density × displacement) at a target equivalence ratio, with closed-loop λ trim, rev limiter, deceleration fuel cut-off and injection timing\n• ignition: constant advance, or a speed table with load correction\nWire 'throttle', 'injection' and 'ignition' to the throttle bodies, fuel injectors and spark plugs.",
        vec![g("map", Side::Top), g("lambda", Side::Top), interface("throttle", Domain::Signal, false, Side::Right), interface("injection", Domain::Signal, false, Side::Right), interface("ignition", Domain::Signal, false, Side::Right)],
        vec![
            func("pedal", "Accelerator pedal", "Driver", "t [s]", "%", FnSpec::Const { v: 0.0 }),
            num("idle_rpm", "Idle speed target", "Throttle", "rpm", 850.0),
            num("idle_base", "Idle throttle (feed-forward)", "Throttle", "%", 3.0).help("Throttle position held while the pedal is released (about the throttle that balances the load at idle); the idle PI control adds to it. Too low a value only costs settling time: the integrator makes up the difference."),
            num("idle_kp", "Idle control gain Kp", "Throttle", "%/rpm", 0.003).help("Proportional gain on the speed error plus 0.3 s of the engine acceleration (lead against the manifold lag). The defaults give a phase margin of about 40° for an engine whose speed responds to the throttle at about 600 rpm/s per % (2 L four on a 0.2 kg·m² flywheel, 5.7 L V8 on 0.35 kg·m²); scale Kp and Ki with the flywheel inertia (larger flywheel: larger gains) and inversely with the engine size."),
            num("idle_ki", "Idle control gain Ki", "Throttle", "%/(rpm·s)", 0.002).help("Integral gain (integral time Kp / Ki = 1.5 s). The integrator stops while the throttle sits at its limits, during a fuel cut and keeps its value while the pedal is pressed."),
            num("thr_min", "Minimum throttle", "Throttle", "%", 1.5),
            num("rev_limit", "Rev limiter (fuel cut)", "Throttle", "rpm", 6500.0),
            num("phi_target", "Target equivalence ratio φ", "Fuel", "-", 1.0).help("1 = stoichiometric (λ = 1); richer for power enrichment, leaner for economy. Use a Case Setup parameter [phi] to sweep it."),
            func("ve", "Volumetric efficiency", "Fuel", "n [rpm]", "-", FnSpec::Table { pts: vec![[800.0, 0.95], [1300.0, 0.95], [2000.0, 0.85], [4000.0, 0.92], [6500.0, 0.87]] }).help("Full-load volumetric efficiency over speed (trapped fresh air / manifold density × displacement). The low-speed values are fitted to idle (the ve_load factor of the idle charge, MAP about 0.3 bar, is about 0.63) of the 2 L four example."),
            num("ve_load", "VE load sensitivity", "Fuel", "-", 0.55).help("VE × (1 − k·(1 − MAP / ambient)): part-load charges trap less fresh air (residual gas, back flow)."),
            num("eoi", "End of injection", "Fuel", "deg", 300.0),
            boolean("closed_loop", "Closed-loop λ control", "Fuel", true),
            num("cl_gain", "λ integral gain", "Fuel", "1/s", 3.0).when("closed_loop", &["true"]),
            num("cl_start", "Closed loop from", "Fuel", "s", 0.15).when("closed_loop", &["true"]),
            boolean("dfco", "Deceleration fuel cut-off", "Fuel", true),
            num("accel_enrich", "Acceleration enrichment", "Fuel", "s", 0.06).help("Extra fuel fraction per (bar/s) of rising manifold pressure (tip-in: the averaged MAP lags the filling cylinders); port injectors whose pulse is already done add an asynchronous pulse before the intake valve closes. The closed-loop λ trim is frozen while MAP changes faster than 0.5 bar/s, for 0.4 s after a fuel cut and, up to 1.6 s longer, while the sensor still reads the air flushed through the exhaust (λ above 1.1)."),
                        boolean("film_comp", "Wall-film compensation", "Fuel", true).help("Inverts the x–τ wall-film model of each port injector: on tip-in it adds the fuel the film absorbs, on tip-out it removes what the film releases (transient fueling)."),
            choice("adv_mode", "Spark advance", "Ignition", ADVANCE_MODES, ADVANCE_MODES[1]),
            num("advance", "Spark advance", "Ignition", "deg BTDC", 25.0).when("adv_mode", &["Constant"]),
            func("adv_table", "Advance over speed (full load)", "Ignition", "n [rpm]", "deg", FnSpec::Table { pts: vec![[800.0, 8.0], [2000.0, 20.0], [4000.0, 28.0], [6500.0, 32.0]] }).when("adv_mode", &["Speed table + load correction"]),
            num("adv_load", "Extra advance at zero load", "Ignition", "deg", 15.0).when("adv_mode", &["Speed table + load correction"]).help("Added × (1 − MAP / ambient): part-load charges burn slower."),
            num("adv_offset", "Advance offset", "Ignition", "deg", 0.0).help("Added to the advance (timing studies: sweep it with a Case Setup parameter)."),
        ],
    ));
    v.push(cg(
        "gas_mic",
        "Microphone (radiated sound)",
        "🎙",
        "Far-field sound pressure radiated by the open pipe ends of the node it is wired to (tail pipe or intake mouth, wired to the same node as the pipe end and the Ambient): monopole p = ρ₀·(dq/dt)(t − r/c)/(4πr) from the volume velocity q leaving the ends. Time histories (spectra in the FFT view), overall SPL; in the frequency-domain study the radiated SPL spectrum.",
        vec![g("node", Side::Left)],
        vec![num("r", "Distance", "Main", "m", 0.5), boolean("half_space", "Reflecting ground (half space)", "Main", false), num("t_start", "SPL from time", "Output", "s", 0.0)],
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

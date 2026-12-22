//! Component definitions of the liquid hydraulic and coolant network (`hyd_*`): pipes, junctions, pumps,
//! valves, thermostat, cold plate, heat exchanger, tank, ambient, poppet valves, the cylinder, the plunger pump
//! element and the injector nozzle.

use super::fluid::FLUIDS;
use super::friction::{CORRELATIONS, USER_FRICTION, WALL_BCS};
use super::net::{ARRANGEMENTS, CHARACTERISTICS};
use crate::comp_def::{
    Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, choice, func, housing_interface, interface, num,
};
use crate::model::{Component, FnSpec, Value};

pub const PIPE_MODES: &[&str] = &["Quasi-steady (incompressible)", "Wave (method of characteristics)"];
/// The choice of `HTC_MODELS` that takes the film coefficient from a user-code module.
pub const USER_HTC: &str = "User code (omp_htc)";
/// The choice of `HTC_MODELS` that computes the film coefficient from the Nusselt number.
pub const NUSSELT_HTC: &str = "Nusselt number (3.66 laminar, Gnielinski turbulent)";
pub const HTC_MODELS: &[&str] = &[NUSSELT_HTC, USER_HTC];
pub const HEAT_MODES: &[&str] = &["Single wall node (heat)", "Per subvolume (heat_1 … heat_N)"];
pub const ANCHORING: &[&str] = &["Anchored (no axial motion)", "Anchored at the upstream end only"];
pub const UNSTEADY: &[&str] =
    &["Off", "Zielke (laminar)", "Vardy–Brown (turbulent)", "Zielke – Trikha 3-term approximation"];
pub const WALL_MODELS: &[&str] = &["Elastic wall (E, thickness)", "Hose (volumetric expansion)"];
pub const AIR_MODELS: &[&str] = &[
    "Free air (Wylie)",
    "Henry equilibrium (air dissolves up to the critical pressure)",
    "Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)",
];
pub const PLUNGER_DRIVES: &[&str] = &["Cam speed", "Shaft (shaft interface)"];
pub const CAM_PROFILES: &[&str] = &["Harmonic (1 − cos)", "Table (cam angle, lift)"];
pub const INJ_DRIVES: &[&str] = &["Needle lift over time", "Piezo stack (act interface)"];
pub const PUMP_DRIVES: &[&str] = &["Speed over time", "Shaft (shaft interface)"];
pub const TURBINE_TYPES: &[&str] = &["Francis (reaction)", "Kaplan / propeller (reaction)", "Pelton (impulse)"];
pub const TURBINE_DRIVES: &[&str] = &["Speed over time", "Shaft (shaft interface)"];
pub const PUMP_CURVES: &[&str] = &["Quadratic (shut-off head, free delivery)", "Table (flow, head)"];
pub const COLD_PLATE_MODES: &[&str] = &["Geometry (Nusselt correlation)", "Bench (rated conductance)"];
pub const HX_SECONDARY: &[&str] = &["Liquid (in2 → out2)", "Air stream"];
pub const AMBIENT_MODES: &[&str] = &["Pressure (reservoir)", "Flow source"];

/// Maximum number of subvolumes of a pipe with one heat interface each.
pub const MAX_SUB: i64 = 12;

/// Whether `kind` is a hydraulic network component.
pub fn is_hyd(kind: &str) -> bool {
    crate::library::is_kind_family(kind, "hyd")
}

fn lq(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Liquid, false, side)
}

fn ht(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Heat, false, side)
}

fn object(kind: &str) -> &'static str {
    match kind {
        "hyd_pipe" => {
            "Hydraulic network: pipe or hose (Darcy–Weisbach friction, minor losses, elevation, fluid subvolumes with wall heat exchange; method-of-characteristics wave mode)"
        }
        "hyd_junction" => {
            "Hydraulic network: junction node (mass conservation, liquid mixing volume, optional vapour cavity / Rayleigh–Plesset nuclei)"
        }
        "hyd_pump" => "Hydraulic network: pump (head curve with affinity laws, efficiency, shaft or speed drive)",
        "hyd_turbine" => {
            "Hydraulic network: hydraulic turbine (Francis, Kaplan / propeller or Pelton; gate / needle, head-flow-speed characteristic, shaft drive)"
        }
        "hyd_valve_2way" => "Hydraulic network: 2-way flow-control valve (Kv, opening characteristic)",
        "hyd_valve_3way" => "Hydraulic network: 3-way mixing / diverting valve (two Kv paths on one stem)",
        "hyd_valve_4way" => "Hydraulic network: 4-way spool valve (four metering edges, spool dynamics)",
        "hyd_thermostat" => "Hydraulic network: wax thermostat (3-way valve with hysteresis and lag)",
        "hyd_cold_plate" => {
            "Hydraulic network: cold plate (bench pressure drop, wall conductance by Nusselt correlation or bench data, fluid cells)"
        }
        "hyd_hx" => {
            "Hydraulic network: heat exchanger, liquid–liquid or liquid–air (ε-NTU, bench-calibrated UA and pressure drop)"
        }
        "hyd_tank" => "Hydraulic network: tank, expansion tank or gas accumulator (pressure reference, mixing volume)",
        "hyd_ambient" => "Hydraulic network: pressure / temperature boundary or flow source",
        "hyd_orifice" => "Hydraulic network: fixed orifice (Cd·A)",
        "hyd_check_valve" => "Hydraulic network: spring-loaded check valve (poppet dynamics)",
        "hyd_relief_valve" => {
            "Hydraulic network: pressure relief valve (poppet dynamics, cracking and full-flow pressure)"
        }
        "hyd_cylinder" => {
            "Hydraulic network: double-acting cylinder (compressible chambers, piston dynamics or Chrono body coupling)"
        }
        "hyd_setup" => {
            "Hydraulic network: numerical settings (step limit, cavitation, entrained and dissolved air, bubble nuclei)"
        }
        "hyd_plunger" => {
            "Hydraulic network: cam-driven plunger pump element (fuel metering / injection pump: chamber, fill / spill ports, leakage gap)"
        }
        "hyd_injector" => {
            "Hydraulic network: injector nozzle (needle seat and holes; lift from a schedule or a piezo stack; spray into a gas cylinder)"
        }
        _ => "Hydraulic network: component of the liquid line network",
    }
}

fn ch(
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
        cat: Cat::Hydraulics,
        also: &[Dim::D3],
        icon,
        chrono: object(kind),
        description,
        interfaces,
        params,
    }
}

fn pos_fn(label: &'static str, v: f64) -> ParamDef {
    func("position", label, "Main", "t [s]", "-", FnSpec::Const { v }).help("Commanded valve opening / stem position over time in [0, 1] (for 2-way: 0 closed to 1 open; for 3-way: 0 routes common–a, 1 routes common–b; can be driven by a control block).")
}

fn valve_common(kvs: f64) -> Vec<ParamDef> {
    vec![
        num("kvs", "Flow coefficient Kvs", "Main", "m³/h", kvs).help("Flow of water at 1 bar pressure drop with the valve fully open (Q = Kvs·√(Δp/bar·1000/ρ)). Δp = ρ·(Q/Kv)²·1.296·10⁹ in SI units."),
        choice("characteristic", "Opening characteristic", "Main", CHARACTERISTICS, CHARACTERISTICS[0]).help("Kv(x)/Kvs against the opening x: linear, equal percentage (rangeability 50, (50^x − 1)/49) or quick opening (√x)."),
        num("leak", "Leakage", "Main", "-", 1e-4).help("Flow coefficient of the closed valve as a fraction of Kvs (keeps the network solvable)."),
        num("tau", "Actuator time constant", "Dynamics", "s", 0.0).help("First-order lag of the stem position behind its command (0: instantaneous)."),
    ]
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_pipe`.
    pub struct HydPipeParams {
        mode: choice("Model", "Main", PIPE_MODES, PIPE_MODES[0])
            .help("Flow model: Quasi-steady (incompressible branch resistance with fluid thermal subvolumes) or Wave (compressible method of characteristics for water hammer and pressure waves)."),
        len: num("Length", "Main", "m", 2.0)
            .help("Pipe or hose centerline length L between 'in' and 'out'."),
        d: num("Inner diameter", "Main", "mm", 20.0)
            .help("Inner bore diameter D of the pipe or hose (sets flow area π·D²/4, Reynolds number, and Darcy–Weisbach head loss)."),
        rough: num("Wall roughness", "Main", "µm", 15.0)
            .help("Absolute roughness ε of the wall: ≈ 1.5 µm drawn tube / plastic, 15 µm commercial steel and rubber hose, 50–100 µm cast iron."),
        k_minor: num("Minor losses ΣK", "Main", "-", 0.0)
            .help("Sum of the loss coefficients of bends, fittings and entries: Δp = K·ρ·v²/2. Elbow 90° ≈ 0.3–0.9, T branch 1.0, sudden contraction 0.5."),
        dz: num("Rise outlet − inlet", "Main", "m", 0.0)
            .help("Elevation of the outlet above the inlet: the static head ρ·g·dz is added to the pressure drop (standard gravity)."),
        corr: choice("Friction factor", "Main", CORRELATIONS, CORRELATIONS[0])
            .help("Turbulent Darcy friction factor. Laminar flow (Re < 2300) always has f = 64/Re; Colebrook and Haaland blend linearly to the turbulent value at Re = 4000; Churchill is one formula for all Re. 'User code' takes f from the omp_friction entry of a sandboxed module for all Reynolds numbers (laminar included) and replaces these correlations."),
        friction_module: file("Friction module", "Main", "User-code module with omp_friction: [Re, ε/D] → f (Darcy). WebAssembly (.wasm, or WAT text .wat; sandboxed) or a native plugin (.so / .dylib / .dll, only with OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:physics' is built in (64/Re laminar, Blasius turbulent). A relative path is looked up in the working folder and in OMP_USERCODE_DIR", &["wasm", "wat"])
            .when("corr", &[USER_FRICTION])
            .help("Path to a WebAssembly (.wasm / .wat) or native user-code module exporting omp_friction([Re, ε/D]) → f, or 'builtin:physics' for the built-in laminar/Blasius correlation."),
        friction_params: text("Friction module parameters", "Main", "")
            .when("corr", &[USER_FRICTION])
            .help("Numbers separated by ',' or ';' passed to the module's omp_init."),
        f_mult: num("Friction multiplier", "Main", "-", 1.0)
            .help("Calibration factor on the friction factor (bench data of a hose or an aged pipe)."),
        nsub: int("Subvolumes", "Thermal", 1)
            .help("Fluid cells in series that carry the liquid temperature along the pipe (1 to 12). More cells resolve the temperature profile and the wall heat exchange along the pipe."),
        heat_mode: choice("Heat interfaces", "Thermal", HEAT_MODES, HEAT_MODES[0])
            .help("One 'heat' interface for the whole pipe wall, or one interface per subvolume (heat_1 … heat_N) so that each subvolume exchanges heat with its own thermal node or painted FE surface (through a Conduction / Convection component of the heat network)."),
        htc_model: choice("Film coefficient", "Thermal", HTC_MODELS, HTC_MODELS[0])
            .help("Nusselt number of the flow (3.66 laminar, Gnielinski turbulent, blended over Re = 2300 … 4000), or the omp_htc entry of a sandboxed user-code module that returns the film coefficient h itself."),
        htc_module: file("Heat transfer module", "Thermal", "User-code module with omp_htc: [Re, Pr, k, D, L/D, μ_bulk/μ_wall] → h [W/(m²·K)]. WebAssembly (.wasm, or WAT text .wat; sandboxed) or a native plugin (.so / .dylib / .dll, only with OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:physics' is built in (Dittus–Boelter). A relative path is looked up in the working folder and in OMP_USERCODE_DIR", &["wasm", "wat"])
            .when("htc_model", &[USER_HTC])
            .help("Path to a WebAssembly (.wasm / .wat) or native user-code module exporting omp_htc([Re, Pr, k, D, L/D, μ_bulk/μ_wall]) → h, or 'builtin:physics' for built-in Dittus–Boelter."),
        htc_params: text("Heat transfer module parameters", "Thermal", "")
            .when("htc_model", &[USER_HTC])
            .help("Numbers separated by ',' or ';' passed to the module's omp_init."),
        h_mult: num("Heat transfer multiplier", "Thermal", "-", 1.0)
            .help("Calibration factor on the film coefficient h (h = Nu·k/D, or the value of the user-code module)."),
        wall_bc: choice("Wall thermal condition", "Thermal", WALL_BCS, WALL_BCS[0])
            .when("htc_model", &[NUSSELT_HTC])
            .help("Thermal boundary condition of the laminar Nusselt number (Re < 2300): uniform wall temperature (Nu = 3.66) or uniform wall heat flux (Nu = 48/11 = 4.364), both fully developed. Turbulent flow (Gnielinski, Re > 4000) does not depend on it; the Nusselt number is blended linearly in Re between."),
        entry_length: boolean("Thermal entry length", "Thermal", false)
            .when("htc_model", &[NUSSELT_HTC])
            .help("Laminar flow only: replaces the fully developed Nusselt number by the mean over the thermal entry region of the pipe length L (Graetz problem, parabolic profile, heating starting at the inlet) from Gz = Re·Pr·D/L: Nu_m³ = Nu_fd³ + (a·Gz^(1/3) − c)³ with a = 1.615, c = 0.7 (uniform temperature) or a = 1.736, c = 0.6 (uniform heat flux), within about 1 % of the exact solution; it tends to the fully developed value for long pipes and low Gz and exceeds it for short pipes and high Re·Pr. The same film coefficient applies to every subvolume."),
        t0("T0"): num("Initial temperature", "Thermal", "K", 0.0)
            .help("Initial liquid temperature; 0: the temperature of the line's tank or ambient boundary."),
        bend_deg: num("Total bend angle", "Main", "deg", 0.0)
            .help("Sum of the bend angles of a hose or bent pipe: adds the bend loss K to the minor losses, K = (angle/90°)·K₉₀ with K₉₀ of the smooth-bend correlation of Ito (1960) for a 90° bend at the radius ratio and Reynolds number below (the total angle is treated as a sequence of 90° bends), or from the equivalent length below."),
        bend_rd: num("Bend radius / diameter", "Main", "-", 3.0)
            .help("R/D of the bends (centreline radius over inner diameter). The radius ratio is held at R/D ≥ 1 below."),
        bend_re: num("Bend design Reynolds number", "Main", "-", 1.0e5)
            .help("Reynolds number at which the Ito bend loss K is evaluated (the minor-loss coefficient is constant in the solver). Ito's correlations are for turbulent flow (about 2·10⁴ and above)."),
        bend_ld: num("Bend equivalent length (L/D)eq", "Main", "-", 0.0)
            .help("Optional equivalent length ratio of a 90° bend from your fitting handbook or measurement: K = (angle/90°)·f_T·(L/D)eq with the fully rough friction factor f_T of the pipe. 0: use the Ito smooth-bend correlation."),
        wall: choice("Wall", "Wave", WALL_MODELS, WALL_MODELS[0])
            .when("mode", &["Wave (method of characteristics)"])
            .help("Elastic pipe wall (Korteweg wave speed from E, thickness and support), or a flexible hose characterized by its volumetric expansion: the wave speed is a = 1/√(ρ·(1/B + ΔV/(V·Δp)))."),
        vol_exp: num("Hose volumetric expansion", "Wave", "cm³/(m·bar)", 0.03)
            .when("mode", &["Wave (method of characteristics)"])
            .when("wall", &["Hose (volumetric expansion)"])
            .help("Increase of the inner volume per metre of hose and bar (datasheet: e.g. 3 cm³/m at 100 bar → 0.03). Wire-braided hydraulic hose 0.005–0.05, textile-braided low-pressure hose 0.1–1."),
        visco: boolean("Viscoelastic wall (Kelvin–Voigt creep)", "Wave", false)
            .when("mode", &["Wave (method of characteristics)"])
            .help("Retarded strain of polymer pipes and rubber hoses: creep compliance J(t) = J₀·(1 + Σ r_k·(1 − e^(−t/τ_k))) with J₀ the instantaneous compliance above. Damps and disperses the waves (Covas et al. 2005)."),
        creep1: num("Creep fraction r₁ = J₁/J₀", "Wave", "-", 0.3)
            .when("mode", &["Wave (method of characteristics)"])
            .when("visco", &["true"])
            .help("First Kelvin–Voigt viscoelastic creep compliance ratio r₁ = J₁/J₀ relative to the instantaneous elastic compliance J₀."),
        tau1: num("Retardation time τ₁", "Wave", "ms", 5.0)
            .when("mode", &["Wave (method of characteristics)"])
            .when("visco", &["true"])
            .help("Retardation time constant τ₁ of the first Kelvin–Voigt viscoelastic wall creep element."),
        creep2: num("Creep fraction r₂ = J₂/J₀", "Wave", "-", 0.0)
            .when("mode", &["Wave (method of characteristics)"])
            .when("visco", &["true"])
            .help("Second Kelvin–Voigt viscoelastic creep compliance ratio r₂ = J₂/J₀ (0 disables the second creep term)."),
        tau2: num("Retardation time τ₂", "Wave", "ms", 50.0)
            .when("mode", &["Wave (method of characteristics)"])
            .when("visco", &["true"])
            .help("Retardation time constant τ₂ of the second Kelvin–Voigt viscoelastic wall creep element."),
        e_wall("E_wall"): num("Wall Young's modulus", "Wave", "GPa", 200.0)
            .when("mode", &["Wave (method of characteristics)"])
            .when("wall", &["Elastic wall (E, thickness)"])
            .help("Steel ≈ 200, aluminium 70, copper 120, reinforced hydraulic hose 0.1–1, PVC 3. A very large value gives a rigid pipe."),
        t_wall: num("Wall thickness", "Wave", "mm", 2.0)
            .when("mode", &["Wave (method of characteristics)"])
            .when("wall", &["Elastic wall (E, thickness)"])
            .help("Pipe wall thickness e used in the Korteweg elastic wave speed a = √((B/ρ)/(1 + c₁·B·D/(E·e)))."),
        poisson: num("Poisson ratio", "Wave", "-", 0.3)
            .when("mode", &["Wave (method of characteristics)"])
            .when("wall", &["Elastic wall (E, thickness)"])
            .help("Wall material Poisson's ratio ν used in the pipe anchoring coefficient c₁ of the elastic wave speed."),
        anchoring: choice("Support", "Wave", ANCHORING, ANCHORING[0])
            .when("mode", &["Wave (method of characteristics)"])
            .when("wall", &["Elastic wall (E, thickness)"])
            .help("Wall coefficient c₁ of the wave speed a = √(B/ρ/(1 + c₁·B·D/(E·e))): 1 − ν² anchored, 1 − ν/2 anchored at the upstream end only."),
        nseg: int("Reaches (resolution)", "Wave", 10)
            .when("mode", &["Wave (method of characteristics)"])
            .help("Minimum number of reaches per pipe: the hydraulic step is the shortest of L/(a·N) over all wave pipes (Courant number 1); each pipe then has round(L/(a·Δt)) reaches and a wave speed adjusted to make that an integer."),
        unsteady: choice("Unsteady friction", "Wave", UNSTEADY, UNSTEADY[0])
            .when("mode", &["Wave (method of characteristics)"])
            .help("Zielke's convolution of the flow acceleration with the laminar weighting function (Zielke 1968), or the Vardy–Brown turbulent one (Vardy & Brown 2003), as a sum of exponentials (one recursion per term; 20 terms fitted to the weighting function, or Trikha's three terms, which over-damp the fundamental by about 25 %). Damps and disperses the pressure waves as measured."),
        re_ref: num("Reynolds number (Vardy–Brown)", "Wave", "-", 1e5)
            .when("mode", &["Wave (method of characteristics)"])
            .when("unsteady", &["Vardy–Brown (turbulent)"])
            .help("Reference turbulent Reynolds number used to compute the Vardy–Brown unsteady-friction weighting function."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_junction`.
    pub struct HydJunctionParams {
        vol: num("Mixing volume", "Main", "L", 0.01)
            .help("Liquid volume of the node for the temperature balance."),
        t0("T0"): num("Initial temperature", "Main", "K", 0.0)
            .help("0: the temperature of the line's tank or ambient boundary."),
        rp: boolean("Rayleigh–Plesset nuclei", "Cavitation", false)
            .help("A cloud of gas / vapour nuclei in the node volume follows the Rayleigh–Plesset equation with the node pressure; their volume change is a flow into the node. Use small time steps (the bubble dynamics are integrated adaptively inside every step)."),
        r_nuc: num("Nucleus radius", "Cavitation", "µm", 20.0)
            .when("rp", &["true"])
            .help("Equilibrium radius R₀ of the stabilized gas/vapour cavitation nuclei in the node liquid volume."),
        n_nuc: num("Nucleus density", "Cavitation", "1/m³", 1e9)
            .when("rp", &["true"])
            .help("Number of nuclei per m³ of liquid."),
        sigma: num("Surface tension", "Cavitation", "N/m", 0.072)
            .when("rp", &["true"])
            .help("Liquid–vapour surface tension σ used in the Rayleigh–Plesset bubble pressure balance (water ≈ 0.072 N/m, mineral oil ≈ 0.03 N/m)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_pump`.
    pub struct HydPumpParams {
        drive: choice("Drive", "Main", PUMP_DRIVES, PUMP_DRIVES[0])
            .help("Pump speed source: prescribed Speed over time, or angular speed of a Chrono shaft wired to 'shaft' (loaded with shaft torque)."),
        speed: func("Speed", "Main", "t [s]", "rpm", FnSpec::Const { v: 3000.0 })
            .when("drive", &["Speed over time"])
            .help("Pump speed; a control block can drive it ('Pump | speed')."),
        n_rated: num("Rated speed", "Main", "rpm", 3000.0)
            .help("Rated rotational speed at which the head curve and best-efficiency flow are specified (affinity laws scale H ∝ (n/n_rated)² and Q ∝ n/n_rated)."),
        curve: choice("Head curve", "Main", PUMP_CURVES, PUMP_CURVES[0])
            .help("Pump head–flow curve form at rated speed: parabolic shut-off / free-delivery curve, or an explicit (Q, H) lookup table."),
        h0: num("Shut-off head", "Main", "m", 20.0)
            .when("curve", &["Quadratic (shut-off head, free delivery)"])
            .help("Head at zero flow at the rated speed (ΔP = ρ·g·H)."),
        q_max: num("Free delivery", "Main", "L/min", 90.0)
            .when("curve", &["Quadratic (shut-off head, free delivery)"])
            .help("Flow at zero head at the rated speed: H = H₀·(1 − (Q/Q_max)²)."),
        table: func("Head over flow", "Main", "Q [L/min]", "m", FnSpec::Table { pts: vec![[0.0, 20.0], [30.0, 18.0], [60.0, 13.0], [90.0, 4.0]] })
            .when("curve", &["Table (flow, head)"])
            .help("Head against flow at the rated speed (head must fall with flow)."),
        eta_peak: num("Peak efficiency", "Efficiency", "-", 0.65)
            .help("Hydraulic efficiency at the best-efficiency flow, parabolic against flow: η = η_peak·(2x − x²) with x = Q/(s·Q_bep)."),
        q_bep: num("Best-efficiency flow", "Efficiency", "L/min", 45.0)
            .help("Flow rate at the best-efficiency point (BEP) at the rated speed (scales linearly with speed)."),
        eta_motor: num("Motor efficiency", "Efficiency", "-", 0.9)
            .help("Electric power = shaft power / motor efficiency (result channel; the motor's own heat is not given to the liquid)."),
        heat_frac: num("Loss heat to the liquid", "Efficiency", "-", 1.0)
            .help("Fraction of (shaft − hydraulic power) that heats the liquid."),
        no_reverse: boolean("Blocks reverse flow", "Main", true)
            .help("A check function in the pump: reverse flow meets a high resistance."),
        vol: num("Liquid volume", "Main", "mL", 50.0)
            .help("Internal liquid mixing volume inside the pump casing for the thermal energy balance."),
        housing_axis: vec3("Shaft axis in the housing frame", "Main", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_turbine`.
    pub struct HydTurbineParams {
        kind: choice("Type", "Main", TURBINE_TYPES, TURBINE_TYPES[0])
            .help("Runner type. Francis and Kaplan / propeller are reaction turbines (flow q = G·√h with a decrease at higher unit speed, parabolic efficiency hill); Pelton is an impulse turbine (jet speed √(2·g·H), needle area ∝ opening, torque from the bucket-speed ratio u/c₁, flow independent of the runner speed). Kaplan (double regulated) has a quarter of the Francis speed effect on the flow and 0.3 of its part-load efficiency droop; Pelton 0 and 0.15."),
        drive: choice("Drive", "Main", TURBINE_DRIVES, TURBINE_DRIVES[1])
            .help("Runner speed source: the angular speed of a Chrono shaft wired to 'shaft' (the turbine drives it with its torque; a generator or load brakes it), or a prescribed Speed over time (the unit then runs at that speed, the torque is a result)."),
        speed: func("Speed", "Main", "t [s]", "rpm", FnSpec::Const { v: 500.0 })
            .when("drive", &["Speed over time"])
            .help("Prescribed runner speed."),
        h_r: num("Rated head", "Main", "m", 100.0)
            .help("Rated net head H_r = Δp/(ρ·g) across the turbine (inlet minus outlet pressure) at the rated point (best efficiency, rated gate, rated speed)."),
        q_r: num("Rated flow", "Main", "m³/s", 2.0)
            .help("Flow Q_r at the rated head, speed and gate opening."),
        n_rated: num("Rated speed", "Main", "rpm", 500.0)
            .help("Rated runner speed n_r (synchronous speed of a grid-connected unit)."),
        eta_max: num("Efficiency at the rated point", "Efficiency", "-", 0.92)
            .help("Hydraulic-mechanical efficiency at the rated point, which is the peak of the hill: P_r = ρ·g·Q_r·H_r·η_max."),
        y_rated: num("Gate opening at the rated flow", "Main", "-", 0.8)
            .help("Gate (wicket gate / needle) opening y of the rated point; the flow is proportional to the gate G = y/y_rated at a given head and speed, so the gate can open up to 1/y_rated times the rated flow."),
        gate: func("Gate opening", "Main", "t [s]", "-", FnSpec::Const { v: 0.8 })
            .help("Commanded gate opening y in [0, 1] (0 closed, 1 fully open) over time; a governor drives it ('Turbine | gate'). The gate follows its command through the servo below."),
        tau: num("Servo time constant", "Dynamics", "s", 0.2)
            .help("First-order lag of the gate behind its command (0: none)."),
        t_open: num("Opening time", "Dynamics", "s", 0.0)
            .help("Fastest full-stroke opening time (0 → 1): the gate opens at most at 1/t_open per second (0: unlimited)."),
        t_close: num("Closing time", "Dynamics", "s", 0.0)
            .help("Fastest full-stroke closing time (1 → 0): the gate closes at most at 1/t_close per second (0: unlimited). Sets the water-hammer pressure rise of a load rejection."),
        k_flow: num("Speed effect on the flow", "Efficiency", "-", 0.2)
            .when("kind", &["Francis (reaction)", "Kaplan / propeller (reaction)"])
            .help("Decrease of the flow with the unit speed ν = n/√H (relative to rated): q = G·√h·(1 + k − k·ν). Francis 0.1–0.4 (the runner pumps), Kaplan about a quarter of that."),
        q_nl: num("No-load flow", "Efficiency", "-", 0.05)
            .help("Flow, as a fraction of the rated flow, at which the unit idles at the rated speed and head without torque (speed-no-load gate; mechanical and disc friction): the torque follows the flow above it, (q − q_nl)/(1 − q_nl). Francis 0.05–0.12, Pelton about 0.01."),
        n_run: num("Runaway speed ratio", "Efficiency", "-", 1.8)
            .when("kind", &["Francis (reaction)", "Kaplan / propeller (reaction)"])
            .help("Runaway unit speed over the rated one (torque zero at that ν = n/√H ratio, rated gate): Francis 1.6–2.0, Kaplan 2.0–2.8. The torque is linear in the speed (Euler turbine equation), so the efficiency is a parabola in ν through η_max at the rated point."),
        a_gate: num("Part-load efficiency droop", "Efficiency", "-", 0.35)
            .help("Efficiency factor 1 − a·(G − 1)² against the gate opening G = y/y_rated (Francis 0.2–0.5; Kaplan and Pelton use a fraction of it, see Type)."),
        x_best: num("Bucket-speed ratio at rated point", "Efficiency", "-", 0.47)
            .when("kind", &["Pelton (impulse)"])
            .help("u/c₁ of the rated point with the jet speed c₁ = √(2·g·H) (best efficiency near 0.45–0.5); sets the pitch circle diameter D = 2·x·c₁/ω."),
        x_run: num("Runaway bucket-speed ratio", "Efficiency", "-", 1.0)
            .when("kind", &["Pelton (impulse)"])
            .help("u/c₁ at which the torque is zero (no load): ≈ 0.9–1.0, linear torque between standstill and runaway."),
        d_runner: num("Runner diameter", "Efficiency", "m", 1.4)
            .when("kind", &["Francis (reaction)", "Kaplan / propeller (reaction)"])
            .help("Reference diameter for the unit speed n11 = n·D/√H result channel only (does not change the characteristic)."),
        vol: num("Liquid volume", "Main", "L", 200.0)
            .help("Liquid mixing volume of the casing for the thermal energy balance; the hydraulic loss (1 − η) heats it."),
        housing_axis: vec3("Shaft axis in the housing frame", "Main", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis. Unused while the housing interface is open (the reaction goes to the ground)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_cold_plate`.
    pub struct HydColdPlateParams {
        mode: choice("Wall conductance", "Main", COLD_PLATE_MODES, COLD_PLATE_MODES[0])
            .help("Wall-to-liquid thermal conductance model: internal channel geometry using Nusselt correlations, or a bench-rated conductance UA scaled with flow."),
        dh: num("Hydraulic diameter", "Main", "mm", 4.0)
            .when("mode", &["Geometry (Nusselt correlation)"])
            .help("Hydraulic diameter D_h = 4·A_c/P of each cooling channel (sets Nusselt film coefficient h = Nu·k/D_h and Reynolds number)."),
        area: num("Wetted area", "Main", "m²", 0.15)
            .when("mode", &["Geometry (Nusselt correlation)"])
            .help("Total wetted wall surface area A exchanging heat between the cold plate and the liquid."),
        n_ch: int("Parallel channels", "Main", 8)
            .when("mode", &["Geometry (Nusselt correlation)"])
            .help("Number of equal parallel channels of hydraulic diameter D_h: the Reynolds number is 4·ṁ/(n·π·D_h·μ)."),
        ua: num("Rated conductance UA", "Main", "W/K", 200.0)
            .when("mode", &["Bench (rated conductance)"])
            .help("Overall wall-to-liquid thermal conductance UA measured at the rated flow rate."),
        expn: num("Flow exponent", "Main", "-", 0.8)
            .when("mode", &["Bench (rated conductance)"])
            .help("UA ∝ ṁ^n (0.8 turbulent, 0.33 laminar developing)."),
        q_rated: num("Rated flow", "Main", "L/min", 10.0)
            .help("Flow of the bench pressure drop (and of the bench conductance)."),
        dp_rated: num("Pressure drop at rated flow", "Main", "kPa", 20.0)
            .help("Pressure drop Δp across the cold plate measured at the rated flow rate."),
        lam: num("Quadratic share of Δp", "Main", "-", 0.7)
            .help("Fraction of the rated Δp that follows Q² (the rest is linear in Q): 0 laminar, 1 fully turbulent."),
        vol: num("Liquid volume", "Main", "mL", 150.0)
            .help("Total internal liquid volume inside the cold plate passages (split equally across the thermal cells)."),
        nseg: int("Cells", "Thermal", 3)
            .help("Fluid cells in series; more cells approach the ε-NTU result of a single pass (1 − e^−NTU)."),
        t0("T0"): num("Initial temperature", "Thermal", "K", 0.0),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_hx`.
    pub struct HydHxParams {
        secondary: choice("Side 2", "Main", HX_SECONDARY, HX_SECONDARY[0])
            .help("Second heat-transfer medium: another hydraulic liquid network wired to 'in2' → 'out2', or a prescribed external air stream (radiator / fan)."),
        arrangement: choice("Arrangement", "Main", ARRANGEMENTS, ARRANGEMENTS[0])
            .help("Heat-exchanger flow arrangement used in the ε-NTU effectiveness correlation: counter flow, parallel flow, or unmixed cross flow."),
        ua: num("Rated conductance UA", "Main", "W/K", 800.0)
            .help("Overall heat-transfer conductance UA at the rated flows of both sides."),
        share: num("Resistance share of side 1", "Main", "-", 0.5)
            .help("Share of the total thermal resistance on side 1 at the rated flows (liquid–air radiator: usually the air side dominates, 0.1–0.3)."),
        expn: num("Flow exponent", "Main", "-", 0.8)
            .help("Flow-rate exponent n scaling each side's thermal conductance as (ṁ/ṁ_rated)^n (≈ 0.8 turbulent, 0.33 laminar developing)."),
        q_rated: num("Rated flow side 1", "Side 1", "L/min", 20.0)
            .help("Rated volumetric flow rate of side 1 (in → out) at which its bench pressure drop and conductance apply."),
        dp_rated: num("Pressure drop side 1", "Side 1", "kPa", 15.0)
            .help("Bench pressure drop across side 1 (in → out) at its rated flow rate."),
        lam: num("Quadratic share of Δp, side 1", "Side 1", "-", 0.6)
            .help("Quadratic (turbulent) fraction of side 1's rated pressure drop (0 purely laminar linear Δp ∝ Q, 1 purely quadratic Δp ∝ Q²)."),
        vol: num("Liquid volume side 1", "Side 1", "mL", 300.0)
            .help("Internal liquid mixing volume of side 1 (in → out) for thermal storage."),
        q_rated2: num("Rated flow side 2", "Side 2", "L/min", 20.0)
            .when("secondary", &["Liquid (in2 → out2)"])
            .help("Rated volumetric flow rate of liquid side 2 (in2 → out2) at which its bench pressure drop and conductance apply."),
        dp_rated2: num("Pressure drop side 2", "Side 2", "kPa", 15.0)
            .when("secondary", &["Liquid (in2 → out2)"])
            .help("Bench pressure drop across liquid side 2 (in2 → out2) at its rated flow rate."),
        lam2: num("Quadratic share of Δp, side 2", "Side 2", "-", 0.6)
            .when("secondary", &["Liquid (in2 → out2)"])
            .help("Quadratic (turbulent) fraction of liquid side 2's rated pressure drop (0 linear, 1 quadratic in Q)."),
        vol2: num("Liquid volume side 2", "Side 2", "mL", 300.0)
            .when("secondary", &["Liquid (in2 → out2)"])
            .help("Internal liquid mixing volume of liquid side 2 (in2 → out2) for thermal storage."),
        t_air("T_air"): func("Air inlet temperature", "Side 2", "t [s]", "K", FnSpec::Const { v: 303.15 })
            .when("secondary", &["Air stream"])
            .help("Inlet temperature of the secondary air stream over time."),
        air_flow: func("Air mass flow", "Side 2", "t [s]", "kg/s", FnSpec::Const { v: 0.8 })
            .when("secondary", &["Air stream"])
            .help("Air mass flow through the core (fan speed): a control block can drive it ('Heat Exchanger | air_flow')."),
        air_rated: num("Rated air mass flow", "Side 2", "kg/s", 0.8)
            .when("secondary", &["Air stream"])
            .help("Rated air mass flow rate at which the air-side share of UA is specified."),
        cp_air: num("Air specific heat", "Side 2", "J/(kg·K)", 1006.0)
            .when("secondary", &["Air stream"])
            .help("Specific heat capacity of the secondary air stream (dry air ≈ 1006 J/(kg·K))."),
        t0("T0"): num("Initial temperature", "Thermal", "K", 0.0),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_tank`.
    pub struct HydTankParams {
        fluid: choice("Liquid", "Fluid", FLUIDS, FLUIDS[0])
            .help("Water, ethylene or propylene glycol solutions (30 / 50 % by mass), a dielectric coolant oil and an ISO VG 46 hydraulic oil; temperature-dependent density, c_p, conductivity, viscosity, vapour pressure and bulk modulus."),
        vented: boolean("Vented", "Main", true)
            .help("Held at the pressure below; otherwise a gas cushion."),
        p: num("Pressure / gas pressure", "Main", "bar", 1.0)
            .help("Absolute pressure of the vented tank, or the gas cushion at the start (pre-charge of an accumulator)."),
        v_tank: num("Tank volume", "Main", "L", 2.0)
            .help("Total internal volume of the tank or accumulator (liquid volume plus gas cushion volume)."),
        fill: num("Liquid fraction", "Main", "-", 0.6)
            .help("Liquid fraction of the tank volume at the start; the rest is the gas cushion of a closed tank."),
        n_poly: num("Polytropic exponent", "Main", "-", 1.2)
            .when("vented", &["false"])
            .help("1 isothermal (slow cycling), 1.4 adiabatic (fast)."),
        surge: boolean("Open surge shaft (free surface)", "Main", false)
            .when("vented", &["false"])
            .help("Replaces the gas cushion by an open standpipe (surge tank) of constant cross-section open to the atmosphere: the liquid level z follows A·dz/dt = Q_in with the node pressure p = p_atm + ρ·g·z (a linear storage C = A/(ρ·g)); the gas cushion, tank volume and liquid fraction are not used. The level above the connection is the result 'level'. Wire it to the junction of a tunnel and a penstock to damp the water hammer and the mass oscillation."),
        area: num("Shaft cross-section", "Main", "m²", 20.0)
            .when("surge", &["true"])
            .help("Constant cross-section A of the open surge shaft."),
        t0("T0"): num("Liquid temperature", "Thermal", "K", 293.15)
            .help("Initial temperature of the liquid of the whole line."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_ambient`.
    pub struct HydAmbientParams {
        fluid: choice("Liquid", "Fluid", FLUIDS, FLUIDS[0])
            .help("Working liquid assigned to the connected hydraulic line (temperature-dependent density, viscosity, c_p, conductivity, vapour pressure, and bulk modulus)."),
        mode: choice("Boundary", "Main", AMBIENT_MODES, AMBIENT_MODES[0])
            .help("Boundary type: Pressure (reservoir) fixes node pressure p(t), or Flow source imposes volumetric flow Q(t) into the network."),
        p: func("Pressure", "Main", "t [s]", "bar", FnSpec::Const { v: 1.0 })
            .when("mode", &["Pressure (reservoir)"])
            .help("Absolute pressure."),
        q: func("Flow", "Main", "t [s]", "L/min", FnSpec::Const { v: 10.0 })
            .when("mode", &["Flow source"])
            .help("Volume flow into the network (negative: out)."),
        t("T"): func("Temperature", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 })
            .help("Fluid temperature over time of liquid entering the network from this boundary (also sets initial line temperature when not overridden)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_orifice`.
    pub struct HydOrificeParams {
        d: num("Diameter", "Main", "mm", 3.0)
            .help("Circular orifice bore diameter (flow area A = π·d²/4)."),
        cd: num("Discharge coefficient", "Main", "-", 0.65)
            .help("Discharge coefficient C_d in Δp = ρ·Q|Q| / (2·(C_d·A)²) (sharp-edged orifice ≈ 0.61–0.65)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_cylinder`.
    pub struct HydCylinderParams {
        bore: num("Bore", "Main", "mm", 50.0)
            .help("Cylinder inner bore diameter (cap-side piston area A_A = π·D²/4)."),
        rod_d: num("Rod diameter", "Main", "mm", 28.0)
            .help("Piston rod outer diameter (rod-side annulus area A_B = π·(D² − d_rod²)/4)."),
        stroke: num("Stroke", "Main", "mm", 200.0)
            .help("Total piston travel between the retracted (x = 0) and extended (x = stroke) end stops."),
        x0: num("Initial piston position", "Main", "mm", 0.0)
            .help("From the retracted end (rod side chamber B at its smallest volume at stroke, A at its smallest at 0)."),
        v_dead: num("Dead volume per chamber", "Main", "cm³", 20.0)
            .help("Hose and port volume of each chamber that adds compliance."),
        m_piston: num("Piston and load mass", "Internal dynamics", "kg", 5.0)
            .help("Combined moving mass of piston, rod, and attached load when the 'rod' interface is unwired (internal 1D dynamics)."),
        c_visc: num("Viscous friction", "Internal dynamics", "N·s/m", 500.0)
            .help("Viscous damping coefficient opposing piston velocity (−c_visc·x') in internal dynamics mode."),
        f_coul: num("Coulomb friction", "Internal dynamics", "N", 50.0)
            .help("Seal Coulomb sliding friction force magnitude opposing piston motion in internal dynamics mode."),
        f_ext: num("Load force", "Internal dynamics", "N", 0.0)
            .help("Constant force against extension (positive resists extension)."),
        k_load: num("Load spring", "Internal dynamics", "N/m", 0.0)
            .help("Spring force k·(x − x₀) against extension."),
        axis: vec3("Cylinder axis (body coupling)", "Body coupling", "-", [1.0, 0.0, 0.0])
            .help("Extension direction in the world frame at the start (the force on the rod body follows the rod body, the reaction the housing body)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_plunger`.
    pub struct HydPlungerParams {
        drive: choice("Cam drive", "Main", PLUNGER_DRIVES, PLUNGER_DRIVES[0])
            .help("Cam rotation source: constant Cam speed, or angle and speed of a Chrono shaft wired to 'shaft' (loaded with cam torque)."),
        rpm: num("Cam speed", "Main", "rpm", 1500.0)
            .when("drive", &["Cam speed"])
            .help("Constant rotational speed of the pump camshaft when 'Cam speed' drive is selected."),
        phase: num("Cam angle at t = 0", "Main", "deg", 0.0)
            .help("Initial cam angle at t = 0 (shifts injection timing relative to other shafts or cylinders)."),
        profile: choice("Cam profile", "Cam", CAM_PROFILES, CAM_PROFILES[0])
            .help("Cam lift law h(θ): analytic harmonic lobe h_max·(1 − cos(n·θ))/2 or a periodic lookup table over 0–360°."),
        h_max: num("Cam lift", "Cam", "mm", 8.0)
            .when("profile", &["Harmonic (1 − cos)"])
            .help("Peak plunger lift from bottom dead centre to top dead centre for the harmonic cam profile."),
        lobes: int("Lobes per revolution", "Cam", 1)
            .when("profile", &["Harmonic (1 − cos)"])
            .help("Harmonic lift h = h_max·(1 − cos(n·θ))/2: bottom dead centre at θ = 0."),
        lift_tab: func("Lift over cam angle", "Cam", "θ [deg]", "mm", FnSpec::Table { pts: vec![[0.0, 0.0], [90.0, 4.0], [180.0, 8.0], [270.0, 4.0], [360.0, 0.0]] })
            .when("profile", &["Table (cam angle, lift)"])
            .help("Plunger lift over one cam revolution (periodic in 360°)."),
        d_p: num("Plunger diameter", "Plunger", "mm", 8.0)
            .help("Plunger diameter (pumping area A_p = π·d_p²/4; sets swept volume and shaft reaction force)."),
        v_dead: num("Dead volume at top dead centre", "Plunger", "mm³", 200.0)
            .help("Clearance (dead) chamber volume remaining at top dead centre (adds hydraulic compliance V/B_eff)."),
        h_close: num("Port-closing lift", "Ports", "mm", 2.5)
            .help("Lift at which the plunger top edge has covered the fill port completely (start of delivery: geometric start of the effective stroke)."),
        h_spill: func("Spill (helix) lift", "Ports", "t [s]", "mm", FnSpec::Const { v: 6.0 })
            .help("Lift at which the helix starts to uncover the spill port (end of delivery). Rack position; a control block can drive it."),
        d_port: num("Port diameter", "Ports", "mm", 2.5)
            .help("Circular diameter of each fill / spill gallery port in the barrel wall."),
        n_port: int("Ports", "Ports", 2)
            .help("Number of parallel fill / spill ports connecting the plunger chamber to the supply gallery 'in'."),
        cd_port: num("Port discharge coefficient", "Ports", "-", 0.7)
            .help("Discharge coefficient C_d of the uncovered fill / spill port area."),
        d_out: num("Delivery bore diameter", "Ports", "mm", 1.5)
            .help("Diameter of the discharge bore connecting the plunger chamber to the delivery outlet 'out'."),
        cd_out: num("Delivery bore discharge coefficient", "Ports", "-", 0.75)
            .help("Discharge coefficient C_d of the delivery outlet bore."),
        gap: num("Radial clearance", "Leakage", "µm", 2.0)
            .help("Nominal radial clearance c between the plunger and barrel wall (annular leakage scales with c³)."),
        l_gap: num("Sealing length", "Leakage", "mm", 20.0)
            .help("Axial sealing land length L of the plunger–barrel leakage annulus (leakage scales with 1/L)."),
        ecc: num("Relative eccentricity", "Leakage", "-", 0.0)
            .help("0 concentric … 1 touching: the leakage grows by (1 + 1.5·ε²)."),
        t0("T0"): num("Initial temperature", "Thermal", "K", 0.0),
        housing_axis: vec3("Shaft axis in the housing frame", "Main", "-", [0.0, 0.0, 1.0])
            .help("Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_injector`.
    pub struct HydInjectorParams {
        drive: choice("Needle drive", "Main", INJ_DRIVES, INJ_DRIVES[0])
            .help("Needle actuation source: prescribed lift schedule over time, or coupled to a Piezo Stack Actuator wired to 'act'."),
        lift: func("Needle lift", "Main", "t [s]", "µm", FnSpec::Table { pts: vec![[0.0, 0.0], [0.001, 0.0], [0.0011, 60.0], [0.0021, 60.0], [0.0022, 0.0], [1.0, 0.0]] })
            .when("drive", &["Needle lift over time"])
            .help("Prescribed needle lift x(t) off its seat over time when using 'Needle lift over time' drive."),
        ratio: num("Stroke ratio needle / stack", "Main", "-", 1.0)
            .when("drive", &["Piezo stack (act interface)"])
            .help("Lever or hydraulic coupler between the stack and the needle (1: direct acting). The stack sees the needle force times this ratio (work balance)."),
        lash: num("Lash", "Main", "µm", 2.0)
            .when("drive", &["Piezo stack (act interface)"])
            .help("Stack travel before the needle lifts off its seat."),
        x_max: num("Maximum needle lift", "Main", "µm", 80.0)
            .help("Mechanical upper stop on needle lift."),
        k_c: num("Contact stiffness stack–needle", "Main", "N/m", 2e7)
            .when("drive", &["Piezo stack (act interface)"])
            .help("Stiffness of the lever / coupler and needle between the stack and the seat: the needle lifts once the contact force reaches the opening force F_pre + Δp·A_hyd. The exchange with the stack lags one study step, which is stable while ratio²·k_c·Δt stays below the stack damping 2·ζ·√(k·m)."),
        k_spring: num("Needle spring rate", "Main", "N/m", 1e5)
            .when("drive", &["Piezo stack (act interface)"])
            .help("Needle return spring stiffness resisting lift once unseated."),
        f_pre: num("Needle spring preload", "Main", "N", 20.0)
            .when("drive", &["Piezo stack (act interface)"])
            .help("Initial closing preload force of the needle return spring at zero lift."),
        a_hyd: num("Net pressure area of the needle", "Main", "mm²", 0.5)
            .when("drive", &["Piezo stack (act interface)"])
            .help("The rail pressure acting on the needle against its opening, (p_in − p_back)·A_hyd (0 for a pressure-balanced needle)."),
        d_seat: num("Seat diameter", "Nozzle", "mm", 1.5)
            .help("Effective needle seat diameter defining the seat curtain flow area C_d·π·d_seat·x·sin(α)."),
        seat_angle: num("Seat half angle", "Nozzle", "deg", 45.0)
            .help("Half-cone angle α of the conical needle seat (curtain width scales with sin α)."),
        cd_seat: num("Seat discharge coefficient", "Nozzle", "-", 0.8)
            .help("Discharge coefficient C_d of the needle seat restriction in series with the spray holes."),
        n_holes: int("Spray holes", "Nozzle", 8)
            .help("Number of nozzle spray orifices discharging in parallel."),
        d_hole: num("Hole diameter", "Nozzle", "µm", 110.0)
            .help("Diameter of each circular spray orifice (total geometric hole area n_holes·π·d_hole²/4)."),
        cd_hole: num("Hole discharge coefficient", "Nozzle", "-", 0.8)
            .help("Discharge coefficient C_d of the nozzle spray orifices (typically 0.7–0.85 for hydro-eroded holes)."),
        p_back: num("Back pressure ('cyl' open)", "Spray", "bar", 1.01325)
            .help("Absolute ambient / chamber back pressure receiving the spray when the 'cyl' interface is unwired."),
        n_couple: int("Coupling sub-steps", "Spray", 1)
            .help("Substeps of the nozzle per study step (1: one exchange per step). The needle lift is sampled, and the cylinder pressure and the stack stroke interpolated, at every substep; the mean mass flow of the step goes to the cylinder, so the injected mass is conserved for any N. A pulse should span about 10 substeps: N ≈ 10·Δt/t_pulse (a 0.1 ms pilot with a 50 µs study step: N ≥ 5). The whole liquid network then takes these substeps."),
        species: text("Vapour species (mole fractions)", "Spray", "C12H26")
            .help("Species of the gas mechanism that the injected liquid becomes in the cylinder (n-dodecane for diesel with nDodecane_Reitz.yaml, C3H8 for liquid propane with gri30)."),
        t_vap("T_vap"): num("Vapour temperature", "Spray", "K", 400.0)
            .help("Temperature of the fuel vapour entering the wired Engine Cylinder before evaporative cooling."),
        h_fg: num("Heat of vaporization", "Spray", "kJ/kg", 250.0)
            .help("Subtracted from the vapour enthalpy: the evaporating spray cools the charge (diesel ≈ 250, gasoline ≈ 350, propane ≈ 430)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hyd_setup`.
    pub struct HydSetupParams {
        max_step: num("Largest hydraulic step", "Main", "ms", 0.0)
            .help("0: the study step (shorter when poppets, cylinders or wave pipes need it)."),
        cavitation: boolean("Vapour cavities", "Wave", false)
            .help("Nodes and wave-pipe reaches whose pressure falls to the vapour pressure are held there while a vapour cavity exists (discrete vapour cavity model); the cavity volume follows the flow imbalance and collapses when it is used up (the pressure peak of the re-joining liquid columns follows)."),
        air: num("Entrained air", "Wave", "-", 0.0)
            .help("Free-air volume fraction at atmospheric pressure (typical 0.001–0.02 %): the effective bulk modulus 1/B = (1 − α)/B_l + α/(γ·p) falls, the wave speed with it."),
        gamma: num("Air polytropic exponent", "Wave", "-", 1.2)
            .help("Polytropic exponent γ of entrained free air bubbles in 1/B = (1 − α)/B_l + α/(γ·p) (1.0 isothermal, 1.4 adiabatic, 1.2 typical)."),
        air_model: choice("Air model", "Wave", AIR_MODELS, AIR_MODELS[0])
            .help("Free air (Wylie & Streeter): the entrained air stays free, 1/B = (1 − α)/B_l + α/(γ·p). Henry equilibrium: the air dissolves as the pressure rises (Bunsen coefficient), all of it above the critical pressure p_c = p₀·θ_tot/α_B, where the bulk modulus returns to the liquid's. Bubbly mixture: in wave pipes the free gas sits in Rayleigh–Plesset bubbles at every node (nuclei density), which grow and collapse with the pressure (gaseous and vaporous cavitation) and take up or release dissolved gas with first-order time constants (Henry's law); lumped volumes use the Henry equilibrium."),
        bunsen: num("Bunsen coefficient", "Wave", "-", 0.02)
            .when("air_model", &["Henry equilibrium (air dissolves up to the critical pressure)", "Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Normal volume of air dissolved per volume of liquid at 1 atm (Henry's law, proportional to the pressure): water 0.017–0.019 at 20 °C, mineral and hydraulic oils 0.08–0.10, diesel fuel ≈ 0.06."),
        p_sat: num("Saturation pressure of the dissolved air", "Wave", "bar", 1.01325)
            .when("air_model", &["Henry equilibrium (air dissolves up to the critical pressure)", "Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("The liquid holds the dissolved air of saturation at this absolute pressure (a tank open to the atmosphere: 1 atm)."),
        n_nuc: num("Bubble (nuclei) density", "Wave", "1/m³", 1e10)
            .when("air_model", &["Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Bubbles per m³ of liquid: 10⁸–10¹⁰ in tap water, 10¹⁰–10¹² in aerated oil. The free air is shared among them (radius from the air fraction)."),
        r_nuc: num("Nucleus radius", "Wave", "µm", 5.0)
            .when("air_model", &["Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Radius of a stabilized nucleus that has lost its free air: the bubbles never dissolve completely."),
        sigma: num("Surface tension", "Wave", "N/m", 0.072)
            .when("air_model", &["Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Water 0.072, oils and fuels 0.025–0.03."),
        tau_rel: num("Gas release time constant", "Wave", "s", 0.1)
            .when("air_model", &["Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Supersaturated liquid releases its excess dissolved gas into the bubbles with this time constant (fast: 0.01–1 s)."),
        tau_abs: num("Gas absorption time constant", "Wave", "s", 10.0)
            .when("air_model", &["Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)"])
            .help("Free gas dissolves into undersaturated liquid with this time constant (slow: 1–100 s)."),
        gravity: boolean("Gravity (pipe rises)", "Main", true)
            .help("Include hydrostatic head ρ·g·dz from pipe rises using the Run Setup gravity (switch off for weightless / horizontal-only lines)."),
    }
}

fn kind_defs() -> Vec<CompDef> {
    let mut v = vec![];

    // ------------------------------------------------------------------------------------------- pipe
    v.push(ch(
        "hyd_pipe",
        "Pipe / Hose",
        "━",
        "Liquid line of length L and inner diameter D: Darcy–Weisbach friction with the Colebrook, Churchill or Haaland friction factor, minor losses and a rise (static head). With N subvolumes the liquid is transported through N cells in series (upwind); each cell exchanges heat with a wall through the Nusselt number of the flow (laminar: 3.66 for a uniform wall temperature or 48/11 for a uniform wall heat flux, optionally the mean over the thermal entry region of the pipe length; turbulent: Gnielinski) ('heat' interface: the pipe wall as one thermal node, or one 'heat_i' interface per subvolume to resolve a temperature field of a wall or FE part along the pipe). In the wave mode the pipe is compressible (method of characteristics): pressure waves, water hammer, column separation or a bubbly mixture (Hydraulic Settings), frequency-dependent friction (Zielke, Vardy–Brown), elastic or flexible-hose walls with viscoelastic (Kelvin–Voigt) creep; bends add the Crane bend loss. The friction factor and the film coefficient can come from sandboxed user-code modules (omp_friction, omp_htc: custom correlations without recompiling).",
        vec![lq("in", Side::Left), lq("out", Side::Right), ht("heat", Side::Top)],
        HydPipeParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- junction
    v.push(ch(
        "hyd_junction",
        "Junction",
        "●",
        "Node of the liquid network: the flows of everything wired to it add up to zero (mass conservation) and the liquid mixes at the node (mixing volume). Wire any number of liquid interfaces to it; pipes may also be wired directly to each other. With vapour cavities on (Hydraulic Settings) the node pressure is held at the vapour pressure while a vapour volume exists (column separation); with Rayleigh–Plesset nuclei the vapour / gas bubbles in the node volume grow and collapse with the node pressure.",
        vec![lq("node", Side::Top)],
        HydJunctionParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- pump
    v.push(ch(
        "hyd_pump",
        "Pump",
        "◉",
        "Centrifugal or positive-displacement pump: pressure rise ρ·g·H(Q, n) from the head curve at the rated speed with the affinity laws (H ∝ n², Q ∝ n), a stalled or stopped pump is a flow resistance. The speed comes from a function of time or from the Chrono shaft wired to the 'shaft' interface (the pump loads the shaft with its torque P_shaft/ω, a motor drives it); the electric power is the shaft power over the motor efficiency. Losses (shaft power minus hydraulic power) heat the liquid.",
        vec![lq("in", Side::Left), lq("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Bottom)],
        HydPumpParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- turbine
    v.push(ch(
        "hyd_turbine",
        "Hydraulic Turbine",
        "◎",
        "Hydraulic turbine (Francis, Kaplan / propeller, Pelton) between the penstock 'in' and the tailrace 'out'. Reaction turbines pass q = G·√h·(1 + k − k·ν) (per unit of rated flow, head, speed; gate G = y/y_rated, unit speed ν = n/√H) and give the torque T = T_r·(q − q_nl)/(1 − q_nl)·E_g·(ν_run·√h − n̂)/(ν_run − 1): linear in the speed (Euler equation), so η is a parabola in the unit speed with η_max at the rated point (P_r = ρ·g·Q_r·H_r·η_max), zero torque at runaway and a finite stall torque. A Pelton jet speed √(2·g·H) with the needle area ∝ opening passes q = G·√h independently of the runner speed and gives the torque linear in the bucket-speed ratio u/c₁ (zero at the runaway ratio). The runner speed is the speed of the Chrono shaft wired to 'shaft' (the turbine drives it, the reaction acts on 'housing') or a function of time; the gate opening follows a command (function of time, or a governor: 'Turbine | gate') through a servo with a lag and stroke-time limits. The head is the pressure difference over the turbine, so the water column of the penstock (wave pipe) sees the gate closure as a valve: water hammer, surge. The loss (1 − η) heats the liquid. Based on the nonlinear IEEE working group turbine model (1992).",
        vec![lq("in", Side::Left), lq("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Bottom)],
        HydTurbineParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- valves
    let mut v2 = valve_common(5.0);
    v2.insert(0, pos_fn("Opening", 1.0));
    v.push(ch(
        "hyd_valve_2way",
        "2-way Valve",
        "⋈",
        "Flow-control valve: Δp = 1.296·10⁹·ρ·(Q/Kv)² with the flow coefficient Kv = Kvs·char(opening). The opening (0 closed … 1 open) is a function of time, or driven by a control block ('Valve | position').",
        vec![lq("in", Side::Left), lq("out", Side::Right)],
        v2,
    ));
    let mut v3 = valve_common(5.0);
    v3.insert(0, pos_fn("Stem position", 0.0));
    v.push(ch(
        "hyd_valve_3way",
        "3-way Valve",
        "⋔",
        "Mixing or diverting valve with the interfaces 'common', 'a' and 'b': the stem position x (0 … 1) opens the path common–a with (1 − x) and common–b with x (equal Kvs). Flow may run either way (diverting: common → a / b; mixing: a / b → common).",
        vec![lq("common", Side::Left), lq("a", Side::Right), lq("b", Side::Bottom)],
        v3,
    ));
    let mut v4 = valve_common(3.0);
    v4.insert(0, func("position", "Spool position", "Main", "t [s]", "-", FnSpec::Const { v: 0.0 }).help("−1 … 1: positive opens P → A and B → T, negative P → B and A → T (the closed edges leak by the leakage fraction)."));
    v4.push(num("fn_hz", "Spool natural frequency", "Dynamics", "Hz", 0.0).help("When above 0 the spool follows its command as a second-order system x'' = ωn²·(cmd − x) − 2·ζ·ωn·x' (proportional valve, bandwidth); 0 uses the first-order lag or none."));
    v4.push(num("zeta", "Spool damping ratio", "Dynamics", "-", 0.7).help("Damping ratio ζ of the second-order spool dynamics when Spool natural frequency > 0 (typical proportional valve: 0.6–0.8)."));
    v.push(ch(
        "hyd_valve_4way",
        "4-way Spool Valve",
        "▥",
        "Spool valve with the interfaces P (pressure), T (tank), A and B: four metering edges P–A, B–T (open for positive spool position) and P–B, A–T (open for negative position), each Kv = Kvs·char(opening). Drives a double-acting cylinder from a pump (P) and tank (T).",
        vec![lq("p", Side::Left), lq("t", Side::Right), lq("a", Side::Top), lq("b", Side::Bottom)],
        v4,
    ));
    v.push(ch(
        "hyd_thermostat",
        "Thermostat",
        "◒",
        "Wax-element thermostat as a 3-way valve: the 'common' interface (engine / battery outlet) is connected to the radiator branch 'rad' with the opening x and to the bypass 'byp' with 1 − x. The opening follows the temperature of the liquid at 'common' through a sensor lag and a play operator (hysteresis): it starts to open at T_open, is fully open at T_open + ΔT_full, and closes along a curve shifted down by the hysteresis.",
        vec![lq("common", Side::Left), lq("rad", Side::Right), lq("byp", Side::Bottom)],
        {
            let mut p = vec![
                num("T_open", "Start-to-open temperature", "Main", "K", 355.15).help("Wax melting point (82 °C = 355.15 K typical for engines, 60 °C for batteries)."),
                num("dT_full", "Full-open range", "Main", "K", 8.0).help("Temperature rise above Start-to-open temperature at which the wax thermostat reaches full radiator opening (x = 1)."),
                num("hyst", "Hysteresis", "Main", "K", 3.0).help("The closing curve is the opening curve shifted by this temperature."),
                num("tau_wax", "Wax time constant", "Dynamics", "s", 15.0).help("Lag of the wax element behind the liquid temperature."),
            ];
            p.extend(valve_common(8.0).into_iter().filter(|d| d.key != "tau"));
            p
        },
    ));

    // ------------------------------------------------------------------------------------------- cold plate
    v.push(ch(
        "hyd_cold_plate",
        "Cold Plate",
        "▦",
        "Liquid-cooled plate: pressure drop from the bench point (Δp at a rated flow, laminar + quadratic split), liquid in N cells in series exchanging heat with the wall through the conductance G = Nu·k/D_h·A (Nusselt correlation: 3.66 laminar, Gnielinski turbulent) or the bench conductance UA·(ṁ/ṁ_rated)^n. The 'heat' interface couples the plate wall to a thermal node (battery cell, power module, FE surface through a Conduction): the heat enters the liquid, the temperature rise is Q/(ṁ·c_p).",
        vec![lq("in", Side::Left), lq("out", Side::Right), ht("heat", Side::Top)],
        HydColdPlateParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- heat exchanger
    v.push(ch(
        "hyd_hx",
        "Heat Exchanger",
        "⇄",
        "Two-fluid heat exchanger with the ε-NTU method: side 1 (in → out) and side 2 (liquid in2 → out2, or an air stream from attributes, e.g. a radiator with a fan). Q = ε·C_min·(T₁,in − T₂,in), ε from NTU = UA/C_min and the flow arrangement; UA follows the bench value with the flow exponent, 1/UA = share/(UA₀·(ṁ₁/ṁ₁,₀)^n) + (1 − share)/(UA₀·(ṁ₂/ṁ₂,₀)^n). Each side has a bench pressure drop and a liquid volume (storage).",
        vec![lq("in", Side::Left), lq("out", Side::Right), lq("in2", Side::Bottom), lq("out2", Side::Top)],
        HydHxParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- tank, ambient
    v.push(ch(
        "hyd_tank",
        "Tank / Accumulator",
        "▭",
        "Pressure reference of a liquid line. Vented (expansion tank with cap, reservoir): the node is held at the pressure p. With a gas cushion: the gas volume follows p·Vⁿ = const as liquid flows in and out (accumulator, closed expansion tank), so the node pressure is a state; or an open surge shaft (free surface of constant area: surge tank of a hydro plant). The liquid in the tank mixes (volume for the temperature balance). The 'fluid' of a line is the one named by its tank or ambient boundary.",
        vec![lq("node", Side::Top)],
        HydTankParams::param_defs(),
    ));
    v.push(ch(
        "hyd_ambient",
        "Ambient / Source",
        "▲",
        "Boundary of a liquid line: a reservoir at the pressure p(t) and temperature T(t) (inflow temperature when liquid enters the network), or a flow source Q(t) at T(t) (displacement pump, ideal supply; the pressure is then set by the rest of the line, which needs a pressure reference elsewhere). Names the liquid of its line.",
        vec![lq("node", Side::Left)],
        HydAmbientParams::param_defs(),
    ));
    v.push(ch(
        "hyd_orifice",
        "Orifice",
        "⊓",
        "Fixed orifice or restriction: Δp = ρ·Q|Q|/(2·(Cd·A)²).",
        vec![lq("in", Side::Left), lq("out", Side::Right)],
        HydOrificeParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- poppet valves
    let poppet = |relief: bool| -> Vec<ParamDef> {
        vec![
            num("p_crack", "Cracking pressure", "Main", "bar", if relief { 80.0 } else { 0.05 }).help("Pressure difference at which the poppet starts to lift."),
            num("p_full", "Full-lift pressure", "Main", "bar", if relief { 100.0 } else { 0.3 }).help("Pressure difference at the maximum lift (sets the spring rate)."),
            num("d_seat", "Seat diameter", "Main", "mm", if relief { 10.0 } else { 20.0 }).help("Pressure area π·d²/4 and curtain flow area π·d·x."),
            num("x_max", "Maximum lift", "Main", "mm", if relief { 3.0 } else { 4.0 }).help("Maximum poppet stroke stop; sets the spring rate together with cracking and full-lift pressures and caps the curtain flow area π·d_seat·x."),
            num("cd", "Discharge coefficient", "Main", "-", 0.7).help("Orifice discharge coefficient C_d of the annular poppet seat curtain area π·d_seat·x."),
            num("m", "Poppet mass", "Dynamics", "g", if relief { 20.0 } else { 15.0 }).help("Effective moving mass of the poppet and one-third of the spring in the poppet equation of motion."),
            num("zeta", "Damping ratio", "Dynamics", "-", 0.6).help("Viscous damping c = 2·ζ·√(k·m) of the poppet motion (stabilizes chatter)."),
            num("a_leak", "Leak area (closed)", "Main", "mm²", 0.01).help("Residual leakage flow area when the poppet is seated (keeps pressure gradients regular across the closed valve)."),
        ]
    };
    v.push(ch(
        "hyd_check_valve",
        "Check Valve",
        "▷",
        "Spring-loaded check (non-return) valve with poppet dynamics m·x'' = A·Δp − k·(x₀ + x) − c·x': opens above the cracking pressure for flow from 'in' to 'out', closes (and blocks, up to its leak area) when the pressure difference reverses. Closing slam and chatter are resolved by the hydraulic step limit.",
        vec![lq("in", Side::Left), lq("out", Side::Right)],
        poppet(false),
    ));
    v.push(ch(
        "hyd_relief_valve",
        "Relief Valve",
        "⊳",
        "Direct-acting pressure relief valve with poppet dynamics: wire 'in' to the pressure line and 'out' to the tank. It lifts at the cracking pressure and passes the full flow at the full-lift pressure; the area is Cd·π·d·x.",
        vec![lq("in", Side::Left), lq("out", Side::Right)],
        poppet(true),
    ));

    // ------------------------------------------------------------------------------------------- cylinder
    v.push(ch(
        "hyd_cylinder",
        "Hydraulic Cylinder",
        "⊟",
        "Double-acting cylinder: the chambers A (cap side, area A_A) and B (rod side, annulus A_B) are compressible liquid volumes (C = V/B_eff, volume change from the piston speed); the piston force p_A·A_A − p_B·A_B moves the piston against its mass, viscous and Coulomb friction, a load spring and a constant load force, with end stops. When the 'rod' interface is wired to a body (and 'housing' to the cylinder body) the piston position and speed come from Chrono and the force acts on the two bodies along the cylinder axis (like a linear actuator); otherwise the piston dynamics are internal.",
        vec![lq("a", Side::Left), lq("b", Side::Right), interface("rod", Domain::Mech, false, Side::Top), interface("housing", Domain::Mech, false, Side::Bottom)],
        HydCylinderParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- plunger pump element
    v.push(ch(
        "hyd_plunger",
        "Plunger Pump Element",
        "⊥",
        "Cam-driven plunger of a fuel-metering / jerk injection pump (pump–line–nozzle, unit pump, plunger high-pressure pump). The cam lift h(θ) of the shaft angle θ moves the plunger (diameter d_p, area A_p): the chamber volume is V = V_dead + A_p·(h_max − h) and changes at dV/dt = −A_p·h'(θ)·ω. The chamber is a compressible node (C = V/B_eff, air model of the Hydraulic Settings) between three branches: the fill / spill port to 'in' (gallery), a circular port of diameter d_port whose uncovered segment closes as the plunger edge passes the port-closing lift and opens again when the helix reaches the spill lift (effective stroke = spill lift − port-closing lift; the spill lift is a function of time, the rack position of a control block: 'Plunger | h_spill'), the delivery bore to 'out' (wire a check / delivery valve and the line), and the leakage of the plunger–barrel gap back to 'in': Q = π·d·c³·Δp·(1 + 1.5·ε²)/(12·μ·L) (eccentric annulus, Merritt 1967). The cam is driven at a constant speed or by the Chrono shaft wired to 'shaft', which the plunger force (p − p_atm)·A_p loads with the torque F·dh/dθ. Delivered volume per stroke ≈ A_p·(spill lift − port-closing lift) − V(port closing)·Δp/B_eff − leakage.",
        vec![lq("in", Side::Left), lq("out", Side::Right), interface("shaft", Domain::Shaft, false, Side::Bottom), housing_interface(Side::Bottom)],
        HydPlungerParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- injector nozzle
    v.push(ch(
        "hyd_injector",
        "Injector Nozzle",
        "⋎",
        "Injector nozzle at the end of a liquid line ('in'): the needle seat (curtain area C_d·π·d_s·x·sin α) and the spray holes (C_d·n·π·d_h²/4) in series, 1/A_eff² = 1/A_seat² + 1/A_holes², pass Q = A_eff·√(2·Δp/ρ) to the back pressure. The needle lift x is a function of time, or follows a piezo stack: wire 'act' to the 'act' interface of an Piezo Stack Actuator; the stack closes the lash and presses on the needle through a contact stiffness k_c (lever, coupler, needle; i the stroke ratio); the needle lifts once the contact force reaches F₀ = F_pre + (p_in − p_back)·A_hyd, by x = (i·x_stack − lash − F₀/k_c)/(1 + k/k_c), and the stack is loaded by i·(F₀ + k·x) (i·k_c·(i·x_stack − lash) while the needle is still seated). Spray: wire 'cyl' to the 'inj' interface of an Engine Cylinder: the back pressure is the cylinder pressure and the injected mass flow enters the cylinder charge as vapour of the given species at T_vap, less the heat of vaporization (direct injection: evaporative cooling); otherwise the nozzle sprays into a chamber at p_back. The exchange is staggered by one study step (the cylinder uses the mean rate of the previous step), so the injected mass is conserved between the two domains. Coupling sub-steps N: within each study step the nozzle (needle lift, flow, the liquid network) is advanced in at least N substeps, with the cylinder pressure and the stack stroke interpolated linearly between the start and the end of the step; the cylinder still receives the mean mass flow of the step, so the mass balance stays exact. Use N > 1 for pilot injections shorter than a few study steps.",
        vec![lq("in", Side::Left), interface("cyl", Domain::Signal, false, Side::Right), interface("act", Domain::Signal, false, Side::Top)],
        HydInjectorParams::param_defs(),
    ));

    // ------------------------------------------------------------------------------------------- setup
    v.push(ch(
        "hyd_setup",
        "Hydraulic Settings",
        "⚙",
        "Optional numerical settings of the liquid line networks: a limit on the hydraulic step (the network is advanced in substeps of the study step), vapour cavities (column separation, cavitation clamp at the vapour pressure), entrained and dissolved air (free air of Wylie, Henry-equilibrium dissolution, or a bubbly mixture of Rayleigh–Plesset nuclei with gas release and absorption in the wave pipes), gravity for the pipe rises.",
        vec![],
        HydSetupParams::param_defs(),
    ));
    v
}

/// The component definitions.
pub fn defs() -> Vec<CompDef> {
    kind_defs()
}

/// Interfaces of a component whose list depends on attributes (a pipe with one heat interface per subvolume).
pub fn dynamic_interfaces(c: &Component) -> Option<Vec<InterfaceDef>> {
    if c.kind != "hyd_pipe" {
        return None;
    }
    let mut v = vec![lq("in", Side::Left), lq("out", Side::Right)];
    let n = int_param(c, "nsub", 1).clamp(1, MAX_SUB);
    let per = matches!(c.params.get("heat_mode"), Some(Value::Choice(s)) if s == HEAT_MODES[1]);
    if per && n > 1 {
        for i in 1..=n {
            v.push(ht(&format!("heat_{i}"), if i % 2 == 0 { Side::Bottom } else { Side::Top }));
        }
    } else {
        v.push(ht("heat", Side::Top));
    }
    Some(v)
}

/// Integer attribute of a component (stored value, else `default`).
pub fn int_param(c: &Component, key: &str, default: i64) -> i64 {
    match c.params.get(key) {
        Some(Value::Int(i)) => *i,
        Some(Value::Num(v)) => v.round() as i64,
        _ => default,
    }
}

/// Per-attribute help overrides for the hydraulics domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Notes of the hydraulic pipe: the notes of the liquid network plus the user-code correlations.
fn hyd_pipe_notes() -> &'static str {
    static NOTES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NOTES.get_or_init(|| {
        format!(
            "{}\n\nCustom friction and heat transfer correlations (user code). A pipe can take its Darcy friction factor and its film coefficient from a sandboxed user-code module (WebAssembly, plugin ABI 1; see the chapter 'User code and WebAssembly' of the user manual).\n\n\
- Friction: set 'Friction factor' (corr) to 'User code (omp_friction)' and name the module in 'Friction module' (friction_module). omp_friction gets [Re, ε/D] and returns the Darcy friction factor f. It replaces the correlation at every Reynolds number, so it must also return 64/Re in the laminar regime. 'Friction module parameters' (friction_params) are numbers passed to omp_init.\n\
- Heat transfer: set 'Film coefficient' (htc_model) to 'User code (omp_htc)' and name the module in 'Heat transfer module' (htc_module). omp_htc gets [Re, Pr, k, D, L/D, μ_bulk/μ_wall] (SI) and returns the film coefficient h in W/(m²·K), replacing Nu·k/D; 'Heat transfer multiplier' (h_mult) still scales it. 'Heat transfer module parameters' (htc_params) are numbers passed to omp_init.\n\
- 'builtin:physics' provides a Blasius friction factor (64/Re when laminar) and a Dittus–Boelter film coefficient as examples. A relative module path is looked up in the working folder and in OMP_USERCODE_DIR; native plugins need OMP_ALLOW_NATIVE_USERCODE=1.\n\
- The module is checked when the model is validated: it must load, export the entry point and return finite, positive values over Re = 1 … 10⁶. A module that fails during the run (trap, fuel, non-finite or non-positive value) stops it with the error of the module.",
            notes("hyd_pipe")
        )
    })
}

/// Component documentation notes for `hyd_*` components (including user-code notes for `hyd_pipe`).
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if kind == "hyd_pipe" {
        Some(hyd_pipe_notes())
    } else if is_hyd(kind) {
        Some(notes(kind))
    } else {
        None
    }
}

/// Usage notes (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_hyd(kind) {
        return "";
    }
    "A liquid line is a network of nodes and branches. Wire the liquid interfaces (blue) of pipes, valves, pumps, heat exchangers and cylinders to each other or to a Junction; every wire joins the interfaces to one node. Each line needs a pressure reference, a Tank (vented, or with a gas cushion) or an Ambient (reservoir), which also names the liquid. Hydraulic Settings is optional.\n\nHydraulics: at every node the mass flows add up to zero; every branch is a pressure drop that increases with the flow (pipe: Darcy–Weisbach with Colebrook / Churchill / Haaland friction; valve: Kv; pump: head curve with affinity laws, a stalled pump is a resistance). The node pressures follow from a Newton iteration with line search. Static head: the 'rise' of pipes with standard gravity. Temperature-dependent properties (water, glycols, oils) at the upstream temperature.\n\nEnergy: the liquid is carried through nodes and fluid cells in series (backward Euler, upwind). Pipe friction, valve losses and the pump's shaft losses heat the liquid. Wall heat exchange (pipes, cold plates) uses the Nusselt number of the flow; heat interfaces wire to the thermal network, which takes the wall heat flow implicitly (conductance and fluid temperature of the cells) so that the pair is stable and conserves energy. Heat exchangers use ε-NTU; side 2 is a second liquid line or an air stream.\n\nTime stepping: one hydraulic network step per study step; the network is substepped when poppets, cylinders or wave pipes need shorter steps (multi-rate). Wave pipes (method of characteristics) fix the substep to Δx/a and carry pressure waves: water hammer, column separation (Hydraulic Settings: vapour cavities), unsteady friction (Zielke / Trikha / Vardy–Brown weights), hoses (volumetric expansion), viscoelastic walls (Kelvin–Voigt creep) and bubbly liquids (Rayleigh–Plesset nuclei with gas release and absorption).\n\nInjection equipment: a Plunger Pump Element is a chamber node whose volume the cam changes, with fill / spill ports, a delivery bore and the gap leakage; an Injector Nozzle passes the needle seat and holes in series to a back pressure, or into an Engine Cylinder ('cyl'), and its needle can follow a Piezo Stack Actuator of the circuit ('act'). These exchanges with the circuit and the gas network lag by one study step.\n\nHydraulic turbines: a Hydraulic Turbine (Francis, Kaplan / propeller, Pelton) is a branch whose flow depends on the head, the gate opening and the runner speed (rated point H_r, Q_r, n_r, η_max); wire 'shaft' to a Shaft line with a generator or load (the turbine drives it with its torque). The gate follows a function of time or a governor ('Turbine | gate') through a servo with a lag and stroke-time limits; a wave pipe upstream (penstock) then carries the water hammer of the gate closure, and a Tank with an open surge shaft (free surface) damps the mass oscillation of a long tunnel.\n\nResults: flows, pressure drops, pressures, temperatures, heat flows, pump and turbine power, gate and valve openings, cylinder position and force, plunger delivery per stroke and cam torque, injection rate and injected mass."
}

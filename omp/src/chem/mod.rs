//! Chemistry, mixture thermodynamics and transport studies (`chem_*` components, Cantera): adiabatic flame
//! temperature and equilibrium composition, mixture properties and transport coefficients versus temperature,
//! ignition delay (Arrhenius plot), laminar flame speed and adiabatic reactor time histories. Every component
//! carries its own mixture (mechanism, composition, state) and runs on its own: a model of `chem_*` components
//! needs no Chrono system. Results are x–y [`crate::run::Curve`]s (sweeps) and time histories (reactor).
//! Without Cantera (`scripts/build_cantera.sh`) equilibrium (complete combustion only) and frozen mixture
//! properties use the built-in NASA-7 thermodynamics; the other studies need Cantera.
//!
//! Only the reactor represents a physical volume: it has a 'heat' interface (wall to a node of the lumped thermal
//! network, see [`reactor`]). The other components are property calculators and parameter sweeps with no volume that
//! could exchange heat or mass, so they have no interfaces.

mod reactor;
mod study;

pub use study::{check, run};

use crate::library::{boolean, choice, file, int, num, interface, text, Cat, CompDef, Dim, Domain, ParamDef, InterfaceDef, Side};
use crate::model::Project;

/// Reaction-path graph of one element at one instant of a reactor run (Cantera's ReactionPathDiagram): the net flux
/// of the atoms of the element between species by the reactions of the mechanism. Stored in `CaseResult::pathways`
/// (a few per run: at the ignition, the peak of the heat release and the end) and drawn by the Pathways panel of the
/// chemistry view.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PathGraph {
    /// reactor component
    pub comp: String,
    /// element symbol ("C", "H", "O", "N", ...)
    pub element: String,
    /// which instant: "ignition", "peak heat release", "end", ...
    pub label: String,
    /// time [s] and gas state of the instant
    pub time: f64,
    pub temperature: f64,
    /// pressure [Pa]
    pub pressure: f64,
    /// species that appear in an edge
    pub nodes: Vec<PathNode>,
    /// element flux between nodes, largest first
    pub edges: Vec<PathEdge>,
    /// edges of the mechanism that carry this element (the stored ones are the largest)
    pub n_edges_total: usize,
}

/// A species of a [`PathGraph`].
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PathNode {
    pub name: String,
    /// mole fraction at the instant
    pub x: f64,
    /// atoms of the element in the species
    pub atoms: f64,
}

/// Net element flux from node `from` to node `to` (indices into [`PathGraph::nodes`]), kmol of atoms / (m³·s).
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PathEdge {
    pub from: u32,
    pub to: u32,
    pub flux: f64,
}

/// Whether `kind` is a chemistry study component.
pub fn is_chem(kind: &str) -> bool {
    kind.starts_with("chem_")
}

/// Whether the project has chemistry components.
pub fn has_chem(p: &Project) -> bool {
    p.components.iter().any(|c| is_chem(&c.kind))
}

pub const MECHS: &[&str] = &[
    "gri30.yaml (methane, propane, hydrogen: 53 species)",
    "h2o2.yaml (hydrogen–oxygen: 10 species)",
    "air.yaml (air: O2, N2, AR)",
    "nDodecane_Reitz.yaml (diesel surrogate: 100 species)",
    "Custom mechanism file",
];
pub const COMP_MODES: &[&str] = &["Fuel–air mixture", "Air (oxidizer)", "Burned fuel–air mixture (complete combustion)", "Mole fractions", "Mass fractions"];
pub const FUEL_MODES: &[&str] = &["Fuel–air mixture", "Burned fuel–air mixture (complete combustion)"];
pub const OXID_MODES: &[&str] = &["Fuel–air mixture", "Air (oxidizer)", "Burned fuel–air mixture (complete combustion)"];
pub const FRAC_MODES: &[&str] = &["Mole fractions", "Mass fractions"];

pub const SW_PHI: &str = "Equivalence ratio φ";
pub const SW_T: &str = "Temperature";
pub const SW_P: &str = "Pressure";
pub const SWEEPS: &[&str] = &[SW_PHI, SW_T, SW_P];
const NOT_PHI: &[&str] = &[SW_T, SW_P];
const NOT_T: &[&str] = &[SW_PHI, SW_P];
const NOT_P: &[&str] = &[SW_PHI, SW_T];
const ONLY_PHI: &[&str] = &[SW_PHI];
const ONLY_T: &[&str] = &[SW_T];
const ONLY_P: &[&str] = &[SW_P];

pub const EQ_HP: &str = "HP: adiabatic, constant pressure (flame temperature)";
pub const EQ_TP: &str = "TP: fixed temperature and pressure";
pub const EQ_UV: &str = "UV: adiabatic, constant volume (explosion)";
pub const EQ_MODES: &[&str] = &[EQ_HP, EQ_TP, EQ_UV];
pub const STATE_FROZEN: &str = "Frozen composition";
pub const STATE_EQ: &str = "Chemical equilibrium";
pub const STATES: &[&str] = &[STATE_FROZEN, STATE_EQ];
pub const R_CV: &str = "Constant volume (adiabatic)";
pub const R_CP: &str = "Constant pressure (adiabatic)";
pub const REACTORS: &[&str] = &[R_CV, R_CP];
pub const X_T: &str = "Temperature T [K]";
pub const X_ARR: &str = "1000 / T [1/K] (Arrhenius plot)";
pub const XAXES: &[&str] = &[X_T, X_ARR];

/// How a study uses the temperature of the mixture state.
#[derive(Clone, Copy, PartialEq)]
enum State {
    /// temperature and pressure are attributes
    Fixed,
    /// the temperature is swept (pressure only)
    SweepT,
    /// the swept variable is chosen by the `sweep` attribute
    SweepAny,
}

/// Mixture and state attributes common to all studies.
fn mix_params(comp: &str, fuel: &str, phi: f64, t0: f64, p0: f64, state: State) -> Vec<ParamDef> {
    let g = "Mixture";
    let mut phi_p = num("phi", "Equivalence ratio φ", g, "-", phi).when("comp", FUEL_MODES);
    let mut t_p = num("T0", "Temperature", "Initial state", "K", t0);
    let mut p_p = num("p0", "Pressure", "Initial state", "Pa", p0);
    if state == State::SweepAny {
        phi_p = phi_p.when("sweep", NOT_PHI);
        t_p = t_p.when("sweep", NOT_T);
        p_p = p_p.when("sweep", NOT_P);
    }
    let mut v = vec![
        choice("mech", "Mechanism", g, MECHS, MECHS[0]).help("Cantera YAML mechanism (species thermodynamics, transport and kinetics)."),
        file("file", "Mechanism file", g, "Cantera mechanism", &["yaml", "yml"]).when("mech", &["Custom mechanism file"]),
        text("phase", "Phase name (empty: first)", g, "").when("mech", &["Custom mechanism file"]),
        choice("comp", "Composition", g, COMP_MODES, comp).help("Fuel–air mixture at an equivalence ratio, air (the oxidizer), the complete-combustion products of a fuel–air mixture, or explicit mole / mass fractions 'CH4:1, O2:2, N2:7.52' of mechanism species."),
        text("fuel", "Fuel (mole fractions)", g, fuel).when("comp", FUEL_MODES).help("Fuel species of the mechanism, e.g. CH4, H2, C3H8, or a blend 'CH4:0.9, C2H6:0.1'."),
        phi_p,
        text("oxidizer", "Oxidizer / air (mole fractions)", g, "O2:1, N2:3.76").when("comp", OXID_MODES),
        text("x", "Fractions", g, "O2:1, N2:3.76").when("comp", FRAC_MODES),
    ];
    match state {
        State::Fixed | State::SweepAny => v.push(t_p),
        State::SweepT => {}
    }
    v.push(p_p);
    v
}

/// Sweep range attributes: the swept variable by `sweep`, or the temperature only.
fn sweep_params(any: bool, t_a: f64, t_b: f64, n: i64) -> Vec<ParamDef> {
    let g = "Sweep";
    let mut v = vec![];
    if any {
        v.push(choice("sweep", "Swept variable", g, SWEEPS, SW_PHI));
        v.push(num("phi_a", "φ from", g, "-", 0.5).when("sweep", ONLY_PHI));
        v.push(num("phi_b", "φ to", g, "-", 1.5).when("sweep", ONLY_PHI));
        v.push(num("t_a", "Temperature from", g, "K", t_a).when("sweep", ONLY_T));
        v.push(num("t_b", "Temperature to", g, "K", t_b).when("sweep", ONLY_T));
        v.push(num("p_a", "Pressure from", g, "Pa", 101325.0).when("sweep", ONLY_P));
        v.push(num("p_b", "Pressure to", g, "Pa", 2.0e6).when("sweep", ONLY_P));
    } else {
        v.push(num("t_a", "Temperature from", g, "K", t_a));
        v.push(num("t_b", "Temperature to", g, "K", t_b));
    }
    v.push(int("n", "Points", g, n));
    v.push(boolean("log", "Logarithmic spacing", g, false));
    v
}

/// Primary Cantera object that computes the study.
fn cantera_object(kind: &str) -> &'static str {
    match kind {
        "chem_equilibrium" => "Cantera: Solution.equilibrate (chemical equilibrium of the mixture)",
        "chem_properties" => "Cantera: Solution (mixture thermodynamic properties)",
        "chem_transport" => "Cantera: Solution transport model (viscosity, conductivity, diffusivity)",
        "chem_ignition" => "Cantera: IdealGasConstPressureReactor + ReactorNet (ignition delay)",
        "chem_flame" => "Cantera: FreeFlame (burner-stabilised laminar flame speed)",
        "chem_reactor" => "Cantera: IdealGasReactor / IdealGasConstPressureReactor + ReactorNet (reactor time history; a Wall to a Reservoir carries the wall heat) and ReactionPathDiagram (reaction paths)",
        _ => "Cantera: Solution (thermodynamics, transport, kinetics)",
    }
}

fn cd(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, params: Vec<ParamDef>) -> CompDef {
    cdp(kind, name, icon, description, vec![], params)
}

/// A chemistry component with interfaces.
fn cdp(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, interfaces: Vec<InterfaceDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Chemistry, also: &[], icon, chrono: cantera_object(kind), description, interfaces, params }
}

pub const WALLS: &[&str] = &["Adiabatic", "Heat transfer (h·A)"];

pub fn defs() -> Vec<CompDef> {
    let mut v = vec![];
    // equilibrium sweep
    let mut p = mix_params(COMP_MODES[0], "CH4", 1.0, 300.0, 101325.0, State::SweepAny);
    p.extend(sweep_params(true, 300.0, 3000.0, 21));
    p.push(choice("mode", "Equilibrium at fixed", "Study", EQ_MODES, EQ_HP).help("HP: the adiabatic flame temperature of the burned mixture at constant pressure. TP: the composition at the given temperature and pressure (dissociation of air, water gas shift). UV: the adiabatic constant-volume explosion temperature and pressure."));
    p.push(text("species", "Species (mole fractions)", "Study", "CO2, H2O, CO, H2, O2, NO, OH").help("Species whose equilibrium mole fractions become curves."));
    v.push(cd(
        "chem_equilibrium",
        "Equilibrium Sweep",
        "⚖",
        "Chemical equilibrium of a mixture versus equivalence ratio, temperature or pressure: adiabatic flame temperature (HP), equilibrium composition at a given state (TP, e.g. dissociation of air or the combustion products), constant-volume explosion temperature and pressure (UV). Curves: equilibrium temperature (and pressure) and the mole fractions of the chosen species. It uses Cantera equilibrium; without Cantera it assumes complete combustion (no dissociation). A property calculator: it has no interfaces because it has no volume that exchanges heat or mass with other components.",
        p,
    ));
    // thermodynamic properties
    let mut p = mix_params(COMP_MODES[1], "CH4", 1.0, 300.0, 101325.0, State::SweepT);
    p.extend(sweep_params(false, 200.0, 3000.0, 57));
    p.push(choice("state", "Composition", "Study", STATES, STATE_FROZEN).help("Frozen: the mixture composition is kept at every temperature. Chemical equilibrium: the composition follows the equilibrium at (T, p) (dissociation), and cp is the equilibrium specific heat (Cantera)."));
    v.push(cd(
        "chem_properties",
        "Mixture Properties",
        "𝒄",
        "Thermodynamic properties of a gas mixture versus temperature at constant pressure: density, specific heats cp and cv, enthalpy, entropy, mean molecular weight, heat capacity ratio γ and speed of sound, with frozen or equilibrium composition. Cantera supplies the NASA polynomials of the mechanism. The frozen state without entropy also works without Cantera. A property table without interfaces (no volume that exchanges heat or mass with other components).",
        p,
    ));
    // transport
    let mut p = mix_params(COMP_MODES[1], "CH4", 1.0, 300.0, 101325.0, State::SweepT);
    p.extend(sweep_params(false, 250.0, 2500.0, 46));
    p.push(text("species", "Species (diffusion coefficients)", "Study", "O2").help("Species whose mixture-averaged diffusion coefficient D and Lewis number become curves (empty: none)."));
    v.push(cd(
        "chem_transport",
        "Transport Properties",
        "μ",
        "Transport properties of a gas mixture versus temperature at constant pressure: dynamic and kinematic viscosity, thermal conductivity and diffusivity, Prandtl number, and the mixture-averaged diffusion coefficients and Lewis numbers of chosen species (Cantera, kinetic theory with the mechanism's transport data). A property table without interfaces (no volume that exchanges heat or mass with other components).",
        p,
    ));
    // ignition delay
    let mut p = mix_params(COMP_MODES[0], "H2", 1.0, 1000.0, 101325.0, State::SweepT);
    p.extend(sweep_params(false, 900.0, 1500.0, 13));
    p.push(choice("reactor", "Reactor", "Study", REACTORS, R_CV).help("The mixture ignites in a closed adiabatic reactor at constant volume or constant pressure; the ignition delay is the time of the steepest temperature rise."));
    p.push(num("t_max", "Longest time", "Study", "s", 1.0).help("Mixtures not igniting within this time (temperature rise < 400 K) leave a gap in the curve."));
    p.push(choice("xaxis", "Horizontal axis", "Study", XAXES, X_ARR));
    v.push(cd(
        "chem_ignition",
        "Ignition Delay",
        "⏱",
        "Auto-ignition delay time of a mixture versus initial temperature in an adiabatic closed reactor (constant volume or constant pressure) with the detailed kinetics of the mechanism. Plotted against 1000/T, it is the Arrhenius plot of ignition. The apparent activation energy is reported as a metric. A parameter sweep over many small closed reactors, without interfaces (use Reactor Time History to wire a reactor to a heat network). Needs Cantera.",
        p,
    ));
    // flame speed
    let mut p = mix_params(COMP_MODES[0], "CH4", 1.0, 300.0, 101325.0, State::SweepAny);
    p.extend(sweep_params(true, 300.0, 700.0, 9));
    p.push(boolean("t_ad", "Adiabatic flame temperature", "Study", true).help("Also report the (equilibrium) adiabatic flame temperature at every point."));
    v.push(cd(
        "chem_flame",
        "Laminar Flame Speed",
        "🕯",
        "Laminar burning velocity of a premixed flame versus equivalence ratio, unburned temperature or pressure: freely propagating 1D flame with multicomponent-averaged transport and detailed kinetics (Cantera, adaptive grid). A point takes seconds to a minute with GRI-Mech. Points where the flame solver fails are skipped. A 1D flame calculation without interfaces (no volume that exchanges heat or mass with other components). Needs Cantera.",
        p,
    ));
    // reactor
    let mut p = mix_params(COMP_MODES[0], "H2", 1.0, 1100.0, 101325.0, State::Fixed);
    p.push(choice("reactor", "Reactor", "Reactor", REACTORS, R_CP).help("Ideal closed reactor, adiabatic unless the wall exchanges heat (below)."));
    p.push(num("t_end", "End time", "Reactor", "s", 5e-3).help("Alone or with a fixed wall temperature the reactor integrates to this time. With the 'heat' interface wired to a thermal network the run follows the study (Run Setup: end time and step) and this attribute is not used."));
    p.push(int("n_out", "Output points", "Reactor", 500).help("Output points of the stand-alone run (not used when the 'heat' interface is wired: the study's output interval applies)."));
    p.push(text("species", "Species (mole fractions)", "Reactor", "H2, O2, H2O, OH, H").help("Species recorded as channels (mole fractions X_<species> and mass fractions Y_<species>)."));
    p.push(num("v", "Volume", "Reactor", "m³", 1e-3).help("Volume of the reactor at the start: its mass is the heat capacity the gas brings to the wall heat exchange. The adiabatic histories (per unit volume) do not depend on it."));
    p.push(choice("wall", "Wall heat transfer", "Wall", WALLS, WALLS[0]).help("Heat transfer h·A·(T_wall − T) through the reactor wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen (the heat the gas loses flows into the node). Without a wire, 'Heat transfer' holds the wall at the temperature below. Channel 'wall heat flow' [W]: heat into the gas."));
    p.push(num("h_wall", "Heat transfer coefficient h", "Wall", "W/(m²·K)", 50.0));
    p.push(num("a_wall", "Wall area A", "Wall", "m²", 0.05));
    p.push(num("T_wall", "Wall temperature (heat interface open)", "Wall", "K", 400.0).when("wall", &["Heat transfer (h·A)"]));
    v.push(cdp(
        "chem_reactor",
        "Reactor Time History",
        "⚗",
        "Zero-dimensional closed reactor (constant pressure or constant volume) with the detailed kinetics of the mechanism: time history of temperature, pressure, density, the mole and mass fractions of chosen species and the heat release rate, from an initial mixture. Adiabatic by default; the wall can exchange heat h·A·(T_wall − T) with a fixed wall temperature, or through the 'heat' interface with a node of the lumped thermal network (a shell, a cooling jacket, a heat sink): the gas then receives the node's temperature as wall temperature, and the heat it loses enters the node (Transient study; the reactor is stepped with the study step). Results are channels in the Plots tab and the Chemistry tab; Pathways of the Chemistry tab shows the reaction paths (element fluxes between species) at the ignition, the peak heat release and the end; metrics: ignition time (steepest temperature rise), final temperature and pressure. At most one per model. Needs Cantera.",
        vec![interface("heat", Domain::Heat, false, Side::Bottom)],
        p,
    ));
    v
}

/// Usage notes of the chemistry components (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_chem(kind) {
        return "";
    }
    "Chemistry components carry their own mixture (mechanism, composition, state) and run on their own. A model made of chem_* components needs no mechanical system and ignores the study type of the Run Setup.\n\nInterfaces: the Reactor Time History is the one component that represents a physical volume, and has a 'heat' interface to a node of the lumped thermal network (th_* components, Transient study): the wall heat the gas loses enters the node, and the node temperature is the wall temperature of the gas. The equilibrium, property, transport, ignition-delay and flame-speed components are calculators and parameter sweeps with no volume that exchanges heat or mass with other components, so they have no interfaces.\n\nThe components give these results:\n• equilibrium sweeps, mixture properties, transport tables, ignition delay and flame speed sweeps produce x–y curves (Curves tab, with log axes and an Arrhenius option)\n• the reactor gives time histories (Plots and Chemistry tabs: species histories, ignition delay marker, composition bars, reaction-path diagrams)\nYou can place several components in one model; their curves are overlaid by name. You can combine them only with heat transfer components (through the reactor's 'heat' interface), not with other physics.\n\nThermodynamics, equilibrium, transport, kinetics and flames use Cantera (scripts/build_cantera.sh). Without it, only equilibrium (complete combustion) and frozen mixture properties are available."
}

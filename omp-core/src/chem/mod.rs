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

pub mod cryo_tank;
mod reactor;
mod study;

pub use study::{
    ChemSensitivityCliReport, ChemSensitivityCliRow, check, cli_sensitivity, run, run_burner_flame_study,
    run_counterflow_study, run_psr_network_study, run_psr_study, run_rop_study, run_sensitivity_study,
    run_shock_tube_study,
};

use crate::comp_def::{
    Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side, boolean, choice, file, int, interface, num, text,
};
use crate::issue::Issue;
use crate::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use crate::model::Project;
use std::cell::Cell;
use std::ffi::CString;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_double, c_int};
use std::sync::Once;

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
    crate::library::is_kind_family(kind, "chem")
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
/// Phase of a preset mechanism file that Cantera's ideal-gas reactors, ignition and flame solvers can use ("" = the
/// first phase of the file). The n-dodecane file lists a Redlich-Kwong real-gas phase first, which those solvers
/// reject ("Incompatible phase type"); its ideal-gas phase of the same 100 species carries the same kinetics.
pub fn preset_phase(file: &str) -> &'static str {
    match file {
        "nDodecane_Reitz.yaml" => "nDodecane_IG",
        _ => "",
    }
}

/// Whether the mechanism file is known to carry no transport data (no transport model for the phase, no
/// Lennard-Jones parameters for the species), so that transport properties and flames cannot be computed.
pub fn lacks_transport_data(file: &str) -> bool {
    std::path::Path::new(file).file_name().and_then(|n| n.to_str()) == Some("nDodecane_Reitz.yaml")
}

pub const COMP_MODES: &[&str] = &[
    "Fuel–air mixture",
    "Air (oxidizer)",
    "Burned fuel–air mixture (complete combustion)",
    "Mole fractions",
    "Mass fractions",
];
pub const FUEL_MODES: &[&str] = &["Fuel–air mixture", "Burned fuel–air mixture (complete combustion)"];
pub const OXID_MODES: &[&str] =
    &["Fuel–air mixture", "Air (oxidizer)", "Burned fuel–air mixture (complete combustion)"];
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
pub const R_PSR: &str = "Perfectly stirred reactor (steady PSR)";
pub const R_SHOCK: &str = "Shock tube (reflected-shock constant volume)";
pub const REACTORS: &[&str] = &[R_CV, R_CP];
pub const REACTOR_MODES: &[&str] = &[R_CV, R_CP, R_PSR, R_SHOCK];
const ONLY_PSR: &[&str] = &[R_PSR];
const NOT_PSR: &[&str] = &[R_CV, R_CP, R_SHOCK];
const CLOSED_REACTORS: &[&str] = &[R_CV, R_CP];

pub const FLAME_FREE: &str = "Freely propagating premixed (S_L)";
pub const FLAME_BURNER: &str = "Burner-stabilized premixed (1D profile)";
pub const FLAME_COUNTERFLOW: &str = "Counterflow diffusion (strain sweep)";
pub const FLAME_MODES: &[&str] = &[FLAME_FREE, FLAME_BURNER, FLAME_COUNTERFLOW];
const ONLY_FREE: &[&str] = &[FLAME_FREE];
const ONLY_BURNER: &[&str] = &[FLAME_BURNER];
const ONLY_CF: &[&str] = &[FLAME_COUNTERFLOW];
const PROFILE_FLAMES: &[&str] = &[FLAME_BURNER, FLAME_COUNTERFLOW];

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
    let mut phi_p = num("phi", "Equivalence ratio φ", g, "-", phi)
        .when("comp", FUEL_MODES)
        .help("Fuel-to-oxidizer equivalence ratio φ = (F/O) / (F/O)_stoich (< 1 lean, 1 stoichiometric, > 1 rich).");
    let mut t_p = num("T0", "Temperature", "Initial state", "K", t0);
    let mut p_p = num("p0", "Pressure", "Initial state", "Pa", p0).help("Mixture static pressure (constant across temperature or equivalence-ratio sweeps, or initial pressure of a constant-volume reactor).");
    if state == State::SweepAny {
        phi_p = phi_p.when("sweep", NOT_PHI);
        t_p = t_p.when("sweep", NOT_T);
        p_p = p_p.when("sweep", NOT_P);
    }
    let mut v = vec![
        choice("mech", "Mechanism", g, MECHS, MECHS[0]).help("Cantera YAML mechanism (species thermodynamics, transport and kinetics)."),
        file("file", "Mechanism file", g, "Cantera mechanism", &["yaml", "yml"]).when("mech", &["Custom mechanism file"]).help("Path to a custom Cantera YAML mechanism file containing species thermodynamics, reactions, and transport data."),
        text("phase", "Phase name (empty: first)", g, "").when("mech", &["Custom mechanism file"]).help("Phase name inside the custom YAML file (leave empty to load the first phase)."),
        choice("comp", "Composition", g, COMP_MODES, comp).help("Fuel–air mixture at an equivalence ratio, air (the oxidizer), the complete-combustion products of a fuel–air mixture, or explicit mole / mass fractions 'CH4:1, O2:2, N2:7.52' of mechanism species."),
        text("fuel", "Fuel (mole fractions)", g, fuel).when("comp", FUEL_MODES).help("Fuel species of the mechanism, e.g. CH4, H2, C3H8, or a blend 'CH4:0.9, C2H6:0.1'."),
        phi_p,
        text("oxidizer", "Oxidizer / air (mole fractions)", g, "O2:1, N2:3.76").when("comp", OXID_MODES).help("Oxidizer composition as species mole fractions, e.g. 'O2:1, N2:3.76' for dry air or 'O2:1' for pure oxygen."),
        text("x", "Fractions", g, "O2:1, N2:3.76").when("comp", FRAC_MODES).help("Explicit species mole or mass fractions (matching the Composition mode), e.g. 'CH4:1, O2:2, N2:7.52'."),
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
        v.push(choice("sweep", "Swept variable", g, SWEEPS, SW_PHI).help("Independent variable swept across the study points: equivalence ratio φ, initial temperature, or pressure."));
        v.push(
            num("phi_a", "φ from", g, "-", 0.5)
                .when("sweep", ONLY_PHI)
                .help("Starting equivalence ratio φ of the sweep."),
        );
        v.push(
            num("phi_b", "φ to", g, "-", 1.5).when("sweep", ONLY_PHI).help("Ending equivalence ratio φ of the sweep."),
        );
        v.push(
            num("t_a", "Temperature from", g, "K", t_a)
                .when("sweep", ONLY_T)
                .help("Starting temperature of the sweep."),
        );
        v.push(
            num("t_b", "Temperature to", g, "K", t_b).when("sweep", ONLY_T).help("Ending temperature of the sweep."),
        );
        v.push(
            num("p_a", "Pressure from", g, "Pa", 101325.0)
                .when("sweep", ONLY_P)
                .help("Starting pressure of the sweep."),
        );
        v.push(num("p_b", "Pressure to", g, "Pa", 2.0e6).when("sweep", ONLY_P).help("Ending pressure of the sweep."));
    } else {
        v.push(num("t_a", "Temperature from", g, "K", t_a).help("Starting temperature of the sweep."));
        v.push(num("t_b", "Temperature to", g, "K", t_b).help("Ending temperature of the sweep."));
    }
    v.push(
        int("n", "Points", g, n).help("Number of evaluation points spanning the sweep range (inclusive of endpoints)."),
    );
    v.push(boolean("log", "Logarithmic spacing", g, false).help("Space sweep points geometrically (logarithmically) rather than uniformly; requires positive start and end values."));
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
        "chem_reactor" => {
            "Cantera: IdealGasReactor / IdealGasConstPressureReactor + ReactorNet (reactor time history; a Wall to a Reservoir carries the wall heat) and ReactionPathDiagram (reaction paths)"
        }
        _ => "Cantera: Solution (thermodynamics, transport, kinetics)",
    }
}

fn cd(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    description: &'static str,
    params: Vec<ParamDef>,
) -> CompDef {
    cdp(kind, name, icon, description, vec![interface("gas", Domain::Gas, false, Side::Left)], params)
}

/// A chemistry component with interfaces.
fn cdp(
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
        cat: Cat::Chemistry,
        also: &[],
        icon,
        chrono: cantera_object(kind),
        description,
        interfaces,
        params,
    }
}

pub const WALLS: &[&str] = &["Adiabatic", "Heat transfer (h·A)"];

pub fn defs() -> Vec<CompDef> {
    let mut v = vec![];
    // equilibrium sweep
    let mut p = mix_params(COMP_MODES[0], "CH4", 1.0, 300.0, 101325.0, State::SweepAny);
    p.extend(sweep_params(true, 300.0, 3000.0, 21));
    p.push(choice("mode", "Equilibrium at fixed", "Study", EQ_MODES, EQ_HP).help("HP: the adiabatic flame temperature of the burned mixture at constant pressure. TP: the composition at the given temperature and pressure (dissociation of air, water gas shift). UV: the adiabatic constant-volume explosion temperature and pressure."));
    p.push(
        text("species", "Species (mole fractions)", "Study", "CO2, H2O, CO, H2, O2, NO, OH")
            .help("Species whose equilibrium mole fractions become curves."),
    );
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
    p.push(
        text("species", "Species (diffusion coefficients)", "Study", "O2").help(
            "Species whose mixture-averaged diffusion coefficient D and Lewis number become curves (empty: none).",
        ),
    );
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
    p.push(
        num("t_max", "Longest time", "Study", "s", 1.0)
            .help("Mixtures not igniting within this time (temperature rise < 400 K) leave a gap in the curve."),
    );
    p.push(choice("xaxis", "Horizontal axis", "Study", XAXES, X_ARR).help("Horizontal axis of the ignition-delay curve: temperature T [K] or inverse temperature 1000 / T [1/K] (standard Arrhenius plot)."));
    v.push(cd(
        "chem_ignition",
        "Ignition Delay",
        "⏱",
        "Auto-ignition delay time of a mixture versus initial temperature in an adiabatic closed reactor (constant volume or constant pressure) with the detailed kinetics of the mechanism. Plotted against 1000/T, it is the Arrhenius plot of ignition. The apparent activation energy is reported as a metric. A parameter sweep over many small closed reactors, without interfaces (use Reactor Time History to wire a reactor to a heat network). Needs Cantera.",
        p,
    ));
    // flame speed / 1D premixed & counterflow flames
    let mut p = mix_params(COMP_MODES[0], "CH4", 1.0, 300.0, 101325.0, State::SweepAny);
    p.extend(sweep_params(true, 300.0, 700.0, 9));
    p.push(
        choice("flame_mode", "Flame configuration", "Study", FLAME_MODES, FLAME_FREE).help(
            "Freely propagating premixed flame (laminar burning velocity S_L), burner-stabilized 1D premixed flame profile T(z)/Y_k(z)/HRR(z), or axisymmetric counterflow diffusion flame (S-curve strain sweep and T(Z) flamelet profile).",
        ),
    );
    p.push(
        boolean("t_ad", "Adiabatic flame temperature", "Study", true)
            .when("flame_mode", ONLY_FREE)
            .help("Also report the (equilibrium) adiabatic flame temperature at every point."),
    );
    p.push(
        num("mdot_flux", "Burner mass flux ṁ″", "Study", "kg/(m²·s)", 0.06)
            .when("flame_mode", ONLY_BURNER)
            .help("Inlet mass flux ρ·u imposed at the porous burner surface z = 0."),
    );
    p.push(
        num("length", "Domain length L", "Study", "m", 0.05)
            .when("flame_mode", ONLY_BURNER)
            .help("1D domain length from the burner surface to the downstream outlet."),
    );
    p.push(
        num("width", "Opposed-jet gap width L", "Study", "m", 0.02)
            .when("flame_mode", ONLY_CF)
            .help("Separation distance between the fuel (z = 0) and oxidizer (z = L) nozzles."),
    );
    p.push(
        num("T_ox", "Oxidizer inlet temperature", "Study", "K", 300.0)
            .when("flame_mode", ONLY_CF)
            .help("Temperature of the opposed oxidizer stream (fuel stream uses Initial state Temperature T0)."),
    );
    p.push(
        num("mdot_fuel", "Fuel mass flux ṁ″_fuel", "Study", "kg/(m²·s)", 0.15)
            .when("flame_mode", ONLY_CF)
            .help("Base mass flux at the fuel nozzle (z = 0)."),
    );
    p.push(
        num("mdot_ox", "Oxidizer mass flux ṁ″_ox", "Study", "kg/(m²·s)", 0.35)
            .when("flame_mode", ONLY_CF)
            .help("Base mass flux at the oxidizer nozzle (z = L)."),
    );
    p.push(
        num("scale_a", "Flux scale from", "Study", "-", 1.0)
            .when("flame_mode", ONLY_CF)
            .help("Lower multiplier applied to both nozzle fluxes for a strain-rate extinction sweep (set scale_a = scale_b or n = 1 for a single counterflow flame)."),
    );
    p.push(
        num("scale_b", "Flux scale to", "Study", "-", 1.0)
            .when("flame_mode", ONLY_CF)
            .help("Upper multiplier applied to both nozzle fluxes for a strain-rate extinction sweep."),
    );
    p.push(
        text("species", "Species (mass fractions)", "Study", "CO2, H2O, CO, OH")
            .when("flame_mode", PROFILE_FLAMES)
            .help("Species whose spatial / mixture-fraction mass-fraction profiles become curves."),
    );
    v.push(cd(
        "chem_flame",
        "Laminar Flame Speed",
        "🕯",
        "Laminar burning velocity of a premixed flame versus equivalence ratio, unburned temperature or pressure, burner-stabilized 1D premixed flame profiles, or axisymmetric counterflow diffusion flames with strain-rate extinction sweeps and Bilger mixture-fraction flamelet profiles (Cantera, adaptive grid). A point takes seconds to a minute with GRI-Mech. Points where the flame solver fails are skipped. A 1D flame calculation without interfaces (no volume that exchanges heat or mass with other components). Needs Cantera.",
        p,
    ));
    // reactor
    let mut p = mix_params(COMP_MODES[0], "H2", 1.0, 1100.0, 101325.0, State::Fixed);
    p.push(choice("reactor", "Reactor", "Reactor", REACTOR_MODES, R_CP).help("Ideal closed reactor (constant volume or constant pressure, adiabatic unless the wall exchanges heat), steady perfectly stirred reactor (PSR), or reflected-shock tube."));
    p.push(num("t_end", "End time", "Reactor", "s", 5e-3).when("reactor", NOT_PSR).help("Alone or with a fixed wall temperature the reactor integrates to this time. With the 'heat' interface wired to a thermal network the run follows the study (Run Setup: end time and step) and this attribute is not used."));
    p.push(int("n_out", "Output points", "Reactor", 500).when("reactor", NOT_PSR).help("Output points of the stand-alone run (not used when the 'heat' interface is wired: the study's output interval applies)."));
    p.push(
        num("tau_res", "Residence time τ", "Reactor", "s", 1e-3)
            .when("reactor", ONLY_PSR)
            .help("Mean gas residence time τ = ρ·V/ṁ of the steady perfectly stirred reactor."),
    );
    p.push(
        num("q_loss", "Heat loss Q_loss", "Reactor", "W", 0.0)
            .when("reactor", ONLY_PSR)
            .help("Steady wall heat loss leaving the PSR (positive = heat loss out of the gas)."),
    );
    p.push(
        text("species", "Species (mole fractions)", "Reactor", "H2, O2, H2O, OH, H")
            .help("Species recorded as channels (mole fractions X_<species> and mass fractions Y_<species>)."),
    );
    p.push(num("v", "Volume", "Reactor", "m³", 1e-3).help("Volume of the reactor at the start: its mass is the heat capacity the gas brings to the wall heat exchange (or the PSR volume V). The adiabatic histories (per unit volume) do not depend on it."));
    p.push(boolean("compute_rop", "Rates of progress (ROP)", "Diagnostics", false).help("Evaluate forward, reverse, and net reaction rates of progress at peak heat release (or steady state) and report the top reactions."));
    p.push(boolean("compute_sensitivity", "Kinetic sensitivity", "Diagnostics", false).when("reactor", NOT_PSR).help("Compute normalized CVODES temperature and species sensitivities S = (1/y)·(∂y/∂ln A_i) at ignition (or end time)."));
    p.push(text("sens_species", "Sensitivity target species", "Diagnostics", "").when("reactor", NOT_PSR).help("Optional species name (e.g. OH, H2O, CH4) for species sensitivity ranking when Kinetic sensitivity is enabled."));
    p.push(choice("wall", "Wall heat transfer", "Wall", WALLS, WALLS[0]).when("reactor", CLOSED_REACTORS).help("Heat transfer h·A·(T_wall − T) through the reactor wall. With the 'heat' interface wired to a thermal node, the wall temperature is the node's and h·A applies even when 'Adiabatic' is chosen (the heat the gas loses flows into the node). Without a wire, 'Heat transfer' holds the wall at the temperature below. Channel 'wall heat flow' [W]: heat into the gas."));
    p.push(
        num("h_wall", "Heat transfer coefficient h", "Wall", "W/(m²·K)", 50.0).when("reactor", CLOSED_REACTORS).help(
            "Convective heat transfer coefficient h between the reactor gas and the wall (Q = h·A·(T_wall − T)).",
        ),
    );
    p.push(
        num("a_wall", "Wall area A", "Wall", "m²", 0.05)
            .when("reactor", CLOSED_REACTORS)
            .help("Wetted internal wall surface area A participating in reactor wall heat transfer."),
    );
    p.push(num("T_wall", "Wall temperature (heat interface open)", "Wall", "K", 400.0).when("reactor", CLOSED_REACTORS).when("wall", &["Heat transfer (h·A)"]).help("Fixed wall temperature used when 'Heat transfer (h·A)' is active and the 'heat' interface is left unwired."));
    v.push(cdp(
        "chem_reactor",
        "Reactor Time History",
        "⚗",
        "Zero-dimensional closed reactor (constant pressure, constant volume, steady perfectly stirred reactor PSR, or reflected-shock tube) with the detailed kinetics of the mechanism: time history of temperature, pressure, density, the mole and mass fractions of chosen species and the heat release rate, from an initial mixture. Adiabatic by default; closed reactors can exchange heat h·A·(T_wall − T) with a fixed wall temperature or through the 'heat' interface with a node of the lumped thermal network, and wire 'gas' to a gas supply/plenum on the model map. Optional rate-of-progress (ROP) and CVODES sensitivity diagnostics rank controlling reactions. Results are channels in the Plots tab and the Chemistry tab; Pathways of the Chemistry tab shows the reaction paths (element fluxes between species) at the ignition, the peak heat release and the end; metrics: ignition time (steepest temperature rise), final temperature and pressure. At most one per model. Needs Cantera.",
        vec![
            interface("gas", Domain::Gas, false, Side::Left),
            interface("heat", Domain::Heat, false, Side::Bottom),
        ],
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

/// Validates all `chem_*` components in `p` (domain-registry entry point forwarding to [`check`]).
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    check(p, out);
}

/// Per-attribute help overrides for chemistry components (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for chemistry components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

// -------------------------------------------------------------------------------------------------
// A1–G6: Cantera kinetics diagnostics, steady PSR networks, 1D flames & shock-tube FFI wrappers
// -------------------------------------------------------------------------------------------------

unsafe extern "C" {
    fn omp_ct_add_data_dir(dir: *const c_char);
    fn omp_ct_gas_new(file: *const c_char, phase: *const c_char, err: *mut c_char, errlen: c_int) -> c_int;
    fn omp_ct_gas_free(h: c_int);
    fn omp_ct_nsp(h: c_int) -> c_int;
    fn omp_ct_species_name(h: c_int, k: c_int, buf: *mut c_char, len: c_int) -> c_int;
    fn omp_ct_props(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;

    fn omp_ct_nrxn(h: c_int) -> c_int;
    fn omp_ct_rxn_equation(h: c_int, i: c_int, buf: *mut c_char, len: c_int) -> c_int;
    fn omp_ct_rop(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        fwd: *mut c_double,
        rev: *mut c_double,
        net: *mut c_double,
        prod_sp: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_sensitivity(
        h: c_int,
        mode: c_int,
        t: c_double,
        p_or_rho: c_double,
        y: *const c_double,
        t_end: c_double,
        target_species: c_int,
        sens_t: *mut c_double,
        sens_y: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_psr_steady(
        h: c_int,
        t_in: c_double,
        p: c_double,
        y_in: *const c_double,
        tau_res: c_double,
        vol: c_double,
        q_loss: c_double,
        t_out: *mut c_double,
        y_out: *mut c_double,
        hrr_out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_burner_flame(
        h: c_int,
        t_burner: c_double,
        p: c_double,
        y_in: *const c_double,
        mdot_flux: c_double,
        length: c_double,
        max_pts: c_int,
        n_pts: *mut c_int,
        z_out: *mut c_double,
        t_out: *mut c_double,
        y_out_flat: *mut c_double,
        hrr_out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_counterflow_flame(
        h: c_int,
        p: c_double,
        width: c_double,
        t_fuel: c_double,
        mdot_fuel: c_double,
        y_fuel: *const c_double,
        t_ox: c_double,
        mdot_ox: c_double,
        y_ox: *const c_double,
        max_pts: c_int,
        n_pts: *mut c_int,
        z_out: *mut c_double,
        t_out: *mut c_double,
        strain_max_out: *mut c_double,
        t_max_out: *mut c_double,
        y_out_flat: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_shock_tube(
        h: c_int,
        t5: c_double,
        p5: c_double,
        y: *const c_double,
        t_end: c_double,
        n_out: c_int,
        t_grid: *const c_double,
        t_out: *mut c_double,
        p_out: *mut c_double,
        y_out_flat: *mut c_double,
        tau_ign: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
}

const CT_ERRLEN: usize = 2048;
static CT_DATA_INIT: Once = Once::new();

fn ct_init() {
    CT_DATA_INIT.call_once(|| {
        let d = crate::gas::cantera::data_dir();
        if !d.is_empty()
            && let Ok(c) = CString::new(d)
        {
            unsafe { omp_ct_add_data_dir(c.as_ptr()) };
        }
    });
}

fn ct_cstr(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| format!("string contains NUL: {s:?}"))
}

fn ct_buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn ct_call(f: impl FnOnce(*mut c_char, c_int) -> c_int) -> Result<(), String> {
    let mut err = vec![0u8; CT_ERRLEN];
    let rc = f(err.as_mut_ptr() as *mut c_char, CT_ERRLEN as c_int);
    if rc == 0 {
        Ok(())
    } else {
        let m = ct_buf_to_string(&err);
        Err(if m.is_empty() { "Cantera call failed".to_string() } else { m })
    }
}

/// Reactor constraint mode for [`KineticsGas::sensitivity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReactorMode {
    /// Constant-volume adiabatic `IdealGasReactor` (`p_or_rho` is density $\rho$ [kg/m³]).
    ConstantVolume = 0,
    /// Constant-pressure adiabatic `IdealGasConstPressureReactor` (`p_or_rho` is pressure $p$ [Pa]).
    ConstantPressure = 1,
}

/// One reaction entry ranked by magnitude (rate of progress or normalized sensitivity).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RankedReaction {
    /// Zero-based reaction index in the Cantera mechanism.
    pub index: usize,
    /// Stoichiometric reaction equation string (e.g. `"H + O2 <=> O + OH"`).
    pub equation: String,
    /// Signed quantity value (net ROP [kmol/(m³·s)] or dimensionless sensitivity $S$).
    pub value: f64,
}

/// Forward, reverse, and net reaction rates of progress and species net production rates.
///
/// Governing equations:
/// * $q_i = q_{f,i} - q_{r,i}$ [kmol/(m³·s)] for reaction $i \in \{0, \dots, N_r - 1\}$
/// * $\dot{\omega}_k = \sum_i (\nu''_{k,i} - \nu'_{k,i})\, q_i$ [kmol/(m³·s)] for species $k$
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RopResult {
    /// Forward rates of progress $q_{f,i}$ [kmol/(m³·s)].
    pub fwd: Vec<f64>,
    /// Reverse rates of progress $q_{r,i}$ [kmol/(m³·s)].
    pub rev: Vec<f64>,
    /// Net rates of progress $q_i = q_{f,i} - q_{r,i}$ [kmol/(m³·s)].
    pub net: Vec<f64>,
    /// Net molar production rates per species $\dot{\omega}_k$ [kmol/(m³·s)].
    pub net_production_rates: Vec<f64>,
    /// Reaction equation strings in mechanism order.
    pub equations: Vec<String>,
    /// Species names in mechanism order.
    pub species_names: Vec<String>,
}

impl RopResult {
    /// Top `k` reactions sorted by descending $|q_{\text{net}, i}|$.
    pub fn top_reactions(&self, k: usize) -> Vec<RankedReaction> {
        rank_values(&self.net, &self.equations, k)
    }

    /// Top `k` reactions sorted by descending $|q_{f, i}|$.
    pub fn top_forward_reactions(&self, k: usize) -> Vec<RankedReaction> {
        rank_values(&self.fwd, &self.equations, k)
    }
}

/// Normalized first-order kinetic sensitivities at $t = t_{\text{end}}$ in a 0D adiabatic reactor.
///
/// Governing definition (Cantera / CVODES forward sensitivity):
/// $$S_{T,i} = \frac{1}{T}\frac{\partial T}{\partial \ln A_i}, \qquad S_{Y_m,i} = \frac{1}{Y_m}\frac{\partial Y_m}{\partial \ln A_i}$$
/// where $A_i$ is the rate multiplier of reaction $i$ (dimensionless).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SensitivityResult {
    /// Normalized temperature sensitivities $S_{T,i}$ [-] per reaction.
    pub sens_t: Vec<f64>,
    /// Normalized target-species sensitivities $S_{Y,i}$ [-] per reaction (empty when no target species was requested).
    pub sens_y: Vec<f64>,
    /// Reaction equation strings in mechanism order.
    pub equations: Vec<String>,
    /// Requested target species index, if any.
    pub target_species: Option<usize>,
    /// Requested target species name, if any.
    pub target_species_name: Option<String>,
}

impl SensitivityResult {
    /// Top `k` reactions sorted by descending $|S_{T,i}|$, with equation strings.
    pub fn top_temp_sensitivities(&self, k: usize) -> Vec<RankedReaction> {
        rank_values(&self.sens_t, &self.equations, k)
    }

    /// Top `k` reactions sorted by descending $|S_{Y,i}|$, with equation strings.
    pub fn top_species_sensitivities(&self, k: usize) -> Vec<RankedReaction> {
        rank_values(&self.sens_y, &self.equations, k)
    }
}

fn rank_values(vals: &[f64], eqs: &[String], k: usize) -> Vec<RankedReaction> {
    if k == 0 || vals.is_empty() {
        return Vec::new();
    }
    let mut idxs: Vec<usize> = (0..vals.len()).filter(|&i| vals[i].is_finite()).collect();
    idxs.sort_by(|&a, &b| vals[b].abs().partial_cmp(&vals[a].abs()).unwrap_or(std::cmp::Ordering::Equal));
    idxs.truncate(k);
    idxs.into_iter()
        .map(|i| RankedReaction {
            index: i,
            equation: eqs.get(i).cloned().unwrap_or_else(|| format!("R{i}")),
            value: vals[i],
        })
        .collect()
}

/// Steady-state Perfectly Stirred Reactor (PSR) solution.
///
/// Governing steady balances at constant pressure $p$ [Pa]:
/// * Mass flow rate: $\dot{m} = \rho V / \tau_{\text{res}}$ [kg/s]
/// * Species: $\dot{m}(Y_k - Y_{k,\text{in}}) = V W_k \dot{\omega}_k$
/// * Energy: $\dot{m}(h - h_{\text{in}}) = -\dot{Q}_{\text{loss}}$ ($\dot{Q}_{\text{loss}} > 0$ leaves reactor)
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PsrSteadyResult {
    /// Reactor / outlet temperature [K].
    pub t_out: f64,
    /// Reactor / outlet species mass fractions [-].
    pub y_out: Vec<f64>,
    /// Volumetric chemical heat release rate $-\sum_k \bar{h}_k \dot{\omega}_k$ [W/m³].
    pub hrr: f64,
    /// Outlet density $\rho(T_{\text{out}}, p, Y_{\text{out}})$ [kg/m³].
    pub rho_out: f64,
    /// Residence time $\tau_{\text{res}}$ [s].
    pub tau_res: f64,
    /// Reactor volume $V$ [m³].
    pub volume: f64,
    /// Mass flow rate $\dot{m} = \rho_{\text{out}} V / \tau_{\text{res}}$ [kg/s].
    pub mdot: f64,
}

/// Node specification in a multi-reactor steady PSR network ([`KineticsGas::psr_network_tear_stream`]).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PsrNodeSpec {
    /// Human-readable reactor name (e.g. `"primary"`, `"secondary"`).
    pub name: String,
    /// Reactor volume $V_i$ [m³].
    pub volume: f64,
    /// Steady heat loss leaving this reactor $\dot{Q}_{\text{loss}, i}$ [W].
    pub q_loss: f64,
    /// External feed mass flow rate entering this reactor $\dot{m}_{\text{feed}, i}$ [kg/s] (may be 0).
    pub mdot_feed: f64,
    /// External feed temperature [K] (required when `mdot_feed > 0`).
    pub t_feed: f64,
    /// External feed mass fractions [-] (length `n_species` when `mdot_feed > 0`; may be empty if `mdot_feed == 0`).
    pub y_feed: Vec<f64>,
}

/// Directed mass-flow split from reactor `from` to reactor `to` with fraction $f_{\text{from}\to\text{to}} \in [0, 1]$.
///
/// Any unrouted fraction $1 - \sum_j f_{i\to j}$ exits the network as exhaust.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct PsrSplit {
    pub from: usize,
    pub to: usize,
    pub fraction: f64,
}

/// Converged solution of a multi-reactor steady PSR network solved via damped tear-stream iteration.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PsrNetworkResult {
    /// Steady PSR solution for each node in order.
    pub nodes: Vec<PsrSteadyResult>,
    /// Exact steady mass flow rate $\dot{m}_i$ [kg/s] through each node from $(I - F^T)\dot{\mathbf{m}} = \dot{\mathbf{m}}_{\text{feed}}$.
    pub node_mdot: Vec<f64>,
    /// Exhaust mass flow rate leaving each node [kg/s].
    pub exhaust_mdot: Vec<f64>,
    /// Mixed inlet temperature entering each node [K].
    pub node_t_in: Vec<f64>,
    /// Number of outer tear-stream iterations performed.
    pub iterations: usize,
    /// True when all tear-stream residuals met the convergence tolerances.
    pub converged: bool,
    /// Final maximum node temperature residual [K].
    pub max_dt: f64,
    /// Final maximum species mass-fraction residual [-].
    pub max_dy: f64,
    /// Global relative mass balance error $|\sum \dot{m}_{\text{exhaust}} - \sum \dot{m}_{\text{feed}}| / \sum \dot{m}_{\text{feed}}$.
    pub mass_balance_rel_err: f64,
    /// Global first-law enthalpy balance residual $(\sum \dot{m}_{\text{ex}} h_{\text{ex}} - \sum \dot{m}_{\text{feed}} h_{\text{feed}}) + \sum \dot{Q}_{\text{loss}}$ [W].
    pub energy_balance_residual_w: f64,
}

/// 1D burner-stabilized premixed flame solution.
///
/// Governing equations (constant mass flux $\dot{m}'' = \rho u$ [kg/(m²·s)]):
/// * Species: $\dot{m}'' \frac{dY_k}{dz} + \frac{d(\rho Y_k V_k)}{dz} = W_k \dot{\omega}_k$
/// * Energy: $\dot{m}'' c_p \frac{dT}{dz} - \frac{d}{dz}\!\left(\lambda\frac{dT}{dz}\right) + \sum_k \rho Y_k V_k c_{p,k}\frac{dT}{dz} = -\sum_k h_k W_k \dot{\omega}_k$
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Flame1DResult {
    /// Axial grid coordinates $z$ [m].
    pub z: Vec<f64>,
    /// Temperature profile $T(z)$ [K].
    pub t: Vec<f64>,
    /// Species mass fractions `y[j][k]` at grid point `j` for species `k` [-].
    pub y: Vec<Vec<f64>>,
    /// Volumetric heat release rate $\dot{q}(z)$ [W/m³].
    pub hrr: Vec<f64>,
    /// Species names corresponding to columns of `y`.
    pub species_names: Vec<String>,
    /// Total grid points solved by Cantera (may exceed `z.len()` if capped by `max_pts`).
    pub total_pts: usize,
    /// Peak flame temperature [K].
    pub t_max: f64,
    /// Peak volumetric heat release rate [W/m³].
    pub hrr_max: f64,
    /// Axial location of peak heat release rate (flame standoff) [m].
    pub z_peak_hrr: f64,
}

/// 1D axisymmetric counterflow diffusion flame solution.
///
/// Fuel enters at $z = 0$ ($Z = 1$) and oxidizer enters at $z = L$ ($Z = 0$).
/// Mixture fraction $Z$ uses Bilger's (1988) coupling function:
/// $$\beta(Y) = 2 n_C(Y) + \tfrac{1}{2} n_H(Y) - n_O(Y), \qquad Z = \frac{\beta - \beta_{\text{ox}}}{\beta_{\text{fuel}} - \beta_{\text{ox}}}$$
/// where $n_e(Y) = \sum_k a_{k,e} Y_k / W_k$ [kmol of element $e$ / kg mixture].
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CounterflowResult {
    /// Operating pressure $p$ [Pa].
    pub p: f64,
    /// Opposed-jet domain width $L$ [m].
    pub width: f64,
    /// Axial grid coordinates $z$ [m] from fuel nozzle ($z = 0$) to oxidizer nozzle ($z = L$).
    pub z: Vec<f64>,
    /// Bilger mixture fraction $Z(z) \in [0, 1]$ ($Z = 1$ fuel, $Z = 0$ oxidizer).
    pub z_mix: Vec<f64>,
    /// Stoichiometric Bilger mixture fraction $Z_{\text{st}} \in (0, 1)$, if defined.
    pub z_st: Option<f64>,
    /// Temperature profile $T(z)$ [K].
    pub t: Vec<f64>,
    /// Species mass fractions `y[j][k]` at grid point `j` for species `k` [-].
    pub y: Vec<Vec<f64>>,
    /// Species names corresponding to columns of `y`.
    pub species_names: Vec<String>,
    /// Maximum axial strain rate $a_{\max} = \max_j |du/dz|$ [1/s].
    pub strain_max: f64,
    /// Peak temperature $T_{\max} = \max_j T(z_j)$ [K].
    pub t_max: f64,
    /// Total grid points solved by Cantera (may exceed `z.len()` if capped by `max_pts`).
    pub total_pts: usize,
}

/// One point on a counterflow diffusion flame strain-rate S-curve.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CounterflowSweepPoint {
    /// Multiplier applied to the base fuel and oxidizer mass fluxes [-].
    pub scale: f64,
    /// Fuel nozzle mass flux [kg/(m²·s)].
    pub mdot_fuel: f64,
    /// Oxidizer nozzle mass flux [kg/(m²·s)].
    pub mdot_ox: f64,
    /// Maximum axial strain rate $a_{\max}$ [1/s].
    pub strain_max: f64,
    /// Peak temperature $T_{\max}$ [K].
    pub t_max: f64,
    /// True when the flame is on the burning branch ($T_{\max} > \max(T_f, T_o) + 250\text{ K}$).
    pub burning: bool,
    /// Full 1D counterflow profile at this operating point.
    pub profile: CounterflowResult,
}

/// Strain-rate S-curve sweep of a counterflow diffusion flame up to extinction.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CounterflowSweepResult {
    /// Solved operating points (`strain_max` vs `t_max`).
    pub points: Vec<CounterflowSweepPoint>,
    /// Highest strain rate observed on the burning branch [1/s].
    pub strain_ext_lower: Option<f64>,
    /// Lowest strain rate observed on the extinguished branch above `strain_ext_lower` [1/s].
    pub strain_ext_upper: Option<f64>,
    /// Estimated extinction strain rate $a_{\text{ext}}$ [1/s] when extinction is bracketed.
    pub strain_extinction: Option<f64>,
}

/// Reflected-shock constant-volume adiabatic shock-tube simulation result.
///
/// Governing equations behind the reflected shock state $(T_5, p_5, Y_0)$:
/// $\rho = \text{const}$, $du/dt = 0$, $dY_k/dt = W_k \dot{\omega}_k / \rho$.
/// Ignition delay $\tau_{\text{ign}}$ [s] is the time of peak $dT/dt$ on the adaptive CVODES path
/// (when $T_{\max} - T_5 > 200\text{ K}$).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ShockTubeResult {
    /// Sample times $t$ [s].
    pub t: Vec<f64>,
    /// Temperature history $T(t)$ [K].
    pub temp: Vec<f64>,
    /// Pressure history $p(t)$ [Pa].
    pub p: Vec<f64>,
    /// Species mass fractions `y[i][k]` at sample `i` for species `k` [-].
    pub y: Vec<Vec<f64>>,
    /// Species names corresponding to columns of `y`.
    pub species_names: Vec<String>,
    /// Ignition delay time $\tau_{\text{ign}}$ [s], or `None` if no ignition ($> 200\text{ K}$ rise) occurred within `t_end`.
    pub tau_ign: Option<f64>,
}

/// Cantera phase handle exposing A1–G6 kinetics diagnostics (ROP, CVODES sensitivities),
/// steady PSR / PSR networks, 1D burner-stabilized & counterflow flames, and shock-tube ignition.
///
/// Each handle owns an isolated C++ `CtGas` object in `libomp_cantera`. Like [`crate::gas::cantera::Gas`],
/// it is `Send` (may move to a worker thread) but not `Sync` (do not share one handle across threads).
pub struct KineticsGas {
    h: c_int,
    n_sp: usize,
    file: String,
    phase: String,
    _not_sync: PhantomData<Cell<()>>,
}

unsafe impl Send for KineticsGas {}

impl Drop for KineticsGas {
    fn drop(&mut self) {
        unsafe { omp_ct_gas_free(self.h) };
    }
}

impl KineticsGas {
    /// Loads a Cantera phase from a YAML mechanism (`phase = ""` selects the first phase).
    pub fn new(file: &str, phase: &str) -> Result<Self, String> {
        if !crate::gas::cantera::available() {
            return Err("OpenMultiPhysics was built without Cantera (run scripts/build_cantera.sh and rebuild)".into());
        }
        ct_init();
        let (f, p) = (ct_cstr(file)?, ct_cstr(phase)?);
        let mut h: c_int = -1;
        ct_call(|e, l| {
            h = unsafe { omp_ct_gas_new(f.as_ptr(), p.as_ptr(), e, l) };
            if h >= 0 { 0 } else { -1 }
        })?;
        let n_sp = unsafe { omp_ct_nsp(h) }.max(0) as usize;
        Ok(Self { h, n_sp, file: file.to_string(), phase: phase.to_string(), _not_sync: PhantomData })
    }

    pub fn file(&self) -> &str {
        &self.file
    }

    pub fn phase(&self) -> &str {
        &self.phase
    }

    pub fn n_species(&self) -> usize {
        self.n_sp
    }

    /// Species names in mechanism order.
    pub fn species_names(&self) -> Vec<String> {
        (0..self.n_sp)
            .map(|k| {
                let mut buf = vec![0u8; 128];
                unsafe { omp_ct_species_name(self.h, k as c_int, buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
                ct_buf_to_string(&buf)
            })
            .collect()
    }

    /// Looks up a species index by name (case-insensitive fallback).
    pub fn species_index(&self, name: &str) -> Option<usize> {
        let names = self.species_names();
        names.iter().position(|s| s == name).or_else(|| names.iter().position(|s| s.eq_ignore_ascii_case(name)))
    }

    /// Number of elementary/global reactions in the mechanism (`omp_ct_nrxn`).
    pub fn nrxn(&self) -> usize {
        unsafe { omp_ct_nrxn(self.h) }.max(0) as usize
    }

    /// Equation string for reaction `i` (`omp_ct_rxn_equation`).
    pub fn reaction_equation(&self, i: usize) -> Option<String> {
        if i >= self.nrxn() {
            return None;
        }
        let mut buf = vec![0u8; 256];
        let rc =
            unsafe { omp_ct_rxn_equation(self.h, i as c_int, buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
        if rc == 0 { Some(ct_buf_to_string(&buf)) } else { None }
    }

    /// Equation strings for all reactions in mechanism order.
    pub fn reaction_equations(&self) -> Vec<String> {
        let nr = self.nrxn();
        (0..nr).map(|i| self.reaction_equation(i).unwrap_or_else(|| format!("R{i}"))).collect()
    }

    fn check_y(&self, y: &[f64]) -> Result<(), String> {
        if y.len() == self.n_sp {
            Ok(())
        } else {
            Err(format!("composition has {} entries, mechanism has {} species", y.len(), self.n_sp))
        }
    }

    /// Thermodynamic state functions per unit mass (SI) at `(t [K], p [Pa], y [-])`.
    pub fn props(&self, t: f64, p: f64, y: &[f64]) -> Result<crate::gas::cantera::Props, String> {
        self.check_y(y)?;
        let mut o = [0.0f64; 8];
        ct_call(|e, l| unsafe { omp_ct_props(self.h, t, p, y.as_ptr(), o.as_mut_ptr(), e, l) })?;
        Ok(crate::gas::cantera::Props {
            rho: o[0],
            cp: o[1],
            cv: o[2],
            h: o[3],
            s: o[4],
            w: o[5],
            gamma: o[6],
            sound: o[7],
        })
    }

    /// Solves $h(T, p, Y) = h_{\text{target}}$ for $T$ [K] via Newton iteration using $c_p = (\partial h / \partial T)_{p,Y}$.
    pub fn temperature_from_enthalpy(&self, h_target: f64, p: f64, y: &[f64], t_guess: f64) -> Result<f64, String> {
        self.check_y(y)?;
        let mut t = t_guess.clamp(150.0, 6000.0);
        for _ in 0..40 {
            let pr = self.props(t, p, y)?;
            let dt = (pr.h - h_target) / pr.cp.max(100.0);
            t = (t - dt).clamp(100.0, 9000.0);
            if dt.abs() <= 1e-8 * t.max(1.0) {
                break;
            }
        }
        Ok(t)
    }

    /// Evaluates forward, reverse, and net reaction rates of progress [kmol/(m³·s)] and
    /// species net production rates [kmol/(m³·s)] at `(t [K], p [Pa], y [-])`.
    pub fn rop(&self, t: f64, p: f64, y: &[f64]) -> Result<RopResult, String> {
        self.check_y(y)?;
        if !(t > 0.0) || !(p > 0.0) {
            return Err("temperature and pressure must be positive".into());
        }
        let nr = self.nrxn();
        let mut fwd = vec![0.0f64; nr];
        let mut rev = vec![0.0f64; nr];
        let mut net = vec![0.0f64; nr];
        let mut prod_sp = vec![0.0f64; self.n_sp];
        let fwd_ptr = if nr > 0 { fwd.as_mut_ptr() } else { std::ptr::null_mut() };
        let rev_ptr = if nr > 0 { rev.as_mut_ptr() } else { std::ptr::null_mut() };
        let net_ptr = if nr > 0 { net.as_mut_ptr() } else { std::ptr::null_mut() };
        let prod_ptr = if self.n_sp > 0 { prod_sp.as_mut_ptr() } else { std::ptr::null_mut() };
        ct_call(|e, l| unsafe { omp_ct_rop(self.h, t, p, y.as_ptr(), fwd_ptr, rev_ptr, net_ptr, prod_ptr, e, l) })?;
        Ok(RopResult {
            fwd,
            rev,
            net,
            net_production_rates: prod_sp,
            equations: self.reaction_equations(),
            species_names: self.species_names(),
        })
    }

    /// Computes normalized CVODES forward sensitivities $S_{T,i}$ and (optionally) $S_{Y_m,i}$
    /// at `t_end` [s] in an adiabatic 0D reactor.
    ///
    /// * `mode = ReactorMode::ConstantVolume`: `p_or_rho` is gas density $\rho$ [kg/m³].
    /// * `mode = ReactorMode::ConstantPressure`: `p_or_rho` is pressure $p$ [Pa].
    pub fn sensitivity(
        &self,
        mode: ReactorMode,
        t: f64,
        p_or_rho: f64,
        y: &[f64],
        t_end: f64,
        target_species: Option<usize>,
    ) -> Result<SensitivityResult, String> {
        self.check_y(y)?;
        if !(t > 0.0) || !(p_or_rho > 0.0) {
            return Err("temperature and pressure/density must be positive".into());
        }
        if !(t_end >= 0.0) {
            return Err("t_end must be non-negative".into());
        }
        if let Some(sp) = target_species
            && sp >= self.n_sp
        {
            return Err(format!("target_species index {sp} out of range (mechanism has {} species)", self.n_sp));
        }
        let nr = self.nrxn();
        let equations = self.reaction_equations();
        let target_species_name = target_species.and_then(|k| self.species_names().into_iter().nth(k));
        if nr == 0 {
            return Ok(SensitivityResult {
                sens_t: Vec::new(),
                sens_y: Vec::new(),
                equations,
                target_species,
                target_species_name,
            });
        }
        let mut sens_t = vec![0.0f64; nr];
        let mut sens_y = if target_species.is_some() { vec![0.0f64; nr] } else { Vec::new() };
        let sp_c: c_int = target_species.map(|k| k as c_int).unwrap_or(-1);
        let sy_ptr = if target_species.is_some() { sens_y.as_mut_ptr() } else { std::ptr::null_mut() };
        ct_call(|e, l| unsafe {
            omp_ct_sensitivity(
                self.h,
                mode as c_int,
                t,
                p_or_rho,
                y.as_ptr(),
                t_end,
                sp_c,
                sens_t.as_mut_ptr(),
                sy_ptr,
                e,
                l,
            )
        })?;
        Ok(SensitivityResult { sens_t, sens_y, equations, target_species, target_species_name })
    }

    /// Solves a single steady-state Perfectly Stirred Reactor (PSR) at constant pressure `p` [Pa],
    /// residence time `tau_res` [s], volume `vol` [m³], and heat loss `q_loss` [W] (positive = leaving gas).
    pub fn psr_steady(
        &self,
        t_in: f64,
        p: f64,
        y_in: &[f64],
        tau_res: f64,
        vol: f64,
        q_loss: f64,
    ) -> Result<PsrSteadyResult, String> {
        self.check_y(y_in)?;
        if !(t_in > 0.0) || !(p > 0.0) || !(tau_res > 0.0) || !(vol > 0.0) {
            return Err("PSR inputs T_in, p, tau_res, and vol must all be positive".into());
        }
        let mut t_out = 0.0f64;
        let mut y_out = vec![0.0f64; self.n_sp];
        let mut hrr = 0.0f64;
        ct_call(|e, l| unsafe {
            omp_ct_psr_steady(
                self.h,
                t_in,
                p,
                y_in.as_ptr(),
                tau_res,
                vol,
                q_loss,
                &mut t_out,
                y_out.as_mut_ptr(),
                &mut hrr,
                e,
                l,
            )
        })?;
        let rho_out = self.props(t_out, p, &y_out)?.rho;
        let mdot = rho_out * vol / tau_res;
        Ok(PsrSteadyResult { t_out, y_out, hrr, rho_out, tau_res, volume: vol, mdot })
    }

    /// Solves a multi-reactor steady PSR network with arbitrary recycle splits via damped
    /// fixed-point tear-stream iteration.
    ///
    /// Governing balances across nodes $i \in \{0, \dots, N-1\}$ at uniform pressure $p$ [Pa]:
    /// * Total mass flow: $(I - F^T)\,\dot{\mathbf{m}} = \dot{\mathbf{m}}_{\text{feed}}$,
    ///   where $F_{j,i} = f_{j\to i}$ is the split fraction from node $j$ into node $i$.
    /// * Mixed inlet species: $\dot{m}_i Y_{k,\text{in},i} = \dot{m}_{\text{feed},i} Y_{k,\text{feed},i} + \sum_j f_{j\to i}\dot{m}_j Y_{k,\text{out},j}$.
    /// * Mixed inlet enthalpy: $\dot{m}_i h_{\text{in},i} = \dot{m}_{\text{feed},i} h_{\text{feed},i} + \sum_j f_{j\to i}\dot{m}_j h_{\text{out},j}$,
    ///   inverted to $T_{\text{in},i}$ via $h(T_{\text{in},i}, p, Y_{\text{in},i}) = h_{\text{in},i}$.
    /// * Residence time consistency: $\tau_i = \rho_i V_i / \dot{m}_i$.
    /// * Damped update on tear states ($m \ge 1$):
    ///   $T_i^{(m+1)} = (1 - \omega) T_i^{(m)} + \omega T_i^{\text{new}}$,
    ///   $Y_i^{(m+1)} = (1 - \omega) Y_i^{(m)} + \omega Y_i^{\text{new}}$ (renormalized).
    pub fn psr_network_tear_stream(
        &self,
        p: f64,
        nodes: &[PsrNodeSpec],
        splits: &[PsrSplit],
        damping: f64,
        max_iters: usize,
        tol_t: f64,
        tol_y: f64,
    ) -> Result<PsrNetworkResult, String> {
        let n = nodes.len();
        if n == 0 {
            return Err("PSR network requires at least one reactor node".into());
        }
        if !(p > 0.0) {
            return Err("PSR network pressure must be positive".into());
        }
        if !(0.0 < damping && damping <= 1.0) {
            return Err("PSR network damping factor must lie in (0, 1]".into());
        }
        let max_iters = max_iters.max(1);
        let tol_t = tol_t.max(1e-6);
        let tol_y = tol_y.max(1e-10);

        // Validate nodes and precompute feed enthalpies.
        let mut h_feed = vec![0.0f64; n];
        let mut total_feed_mdot = 0.0f64;
        let mut y_global = vec![0.0f64; self.n_sp];
        let mut t_global_num = 0.0f64;
        for (i, nd) in nodes.iter().enumerate() {
            if !(nd.volume > 0.0) {
                return Err(format!("PSR node '{}': volume must be positive", nd.name));
            }
            if !(nd.mdot_feed >= 0.0) {
                return Err(format!("PSR node '{}': mdot_feed must be non-negative", nd.name));
            }
            if nd.mdot_feed > 0.0 {
                if !(nd.t_feed > 0.0) {
                    return Err(format!("PSR node '{}': t_feed must be positive", nd.name));
                }
                self.check_y(&nd.y_feed).map_err(|e| format!("PSR node '{}': {e}", nd.name))?;
                h_feed[i] = self.props(nd.t_feed, p, &nd.y_feed)?.h;
                total_feed_mdot += nd.mdot_feed;
                t_global_num += nd.mdot_feed * nd.t_feed;
                for k in 0..self.n_sp {
                    y_global[k] += nd.mdot_feed * nd.y_feed[k];
                }
            }
        }
        if !(total_feed_mdot > 0.0) {
            return Err("PSR network must have positive total external feed mass flow".into());
        }
        normalize_mass_fractions(&mut y_global);
        let t_global = t_global_num / total_feed_mdot;

        // Build split matrix F[from][to] and check conservation of splits.
        let mut f_mat = vec![vec![0.0f64; n]; n];
        for s in splits {
            if s.from >= n || s.to >= n {
                return Err(format!("PSR split {} -> {} out of range for {n} nodes", s.from, s.to));
            }
            if !(s.fraction >= 0.0) {
                return Err(format!("PSR split {} -> {} has negative fraction {}", s.from, s.to, s.fraction));
            }
            f_mat[s.from][s.to] += s.fraction;
        }
        let mut exhaust_frac = vec![0.0f64; n];
        for i in 0..n {
            let sum_out: f64 = f_mat[i].iter().sum();
            if sum_out > 1.0 + 1e-9 {
                return Err(format!("PSR node '{}': outgoing split fractions sum to {sum_out:.4} > 1", nodes[i].name));
            }
            exhaust_frac[i] = (1.0 - sum_out).max(0.0);
        }

        // Exact steady mass flow balance: (I - F^T) * mdot = mdot_feed.
        let mut a = vec![vec![0.0f64; n]; n];
        let mut b = vec![0.0f64; n];
        for i in 0..n {
            b[i] = nodes[i].mdot_feed;
            for j in 0..n {
                a[i][j] = (if i == j { 1.0 } else { 0.0 }) - f_mat[j][i];
            }
        }
        let node_mdot = solve_dense_linear(a, b).ok_or_else(|| {
            "PSR network mass-flow matrix (I - F^T) is singular (check for a closed recycle loop with zero exhaust)"
                .to_string()
        })?;
        for (i, &m) in node_mdot.iter().enumerate() {
            if !(m > 1e-18) {
                return Err(format!(
                    "PSR node '{}': steady mass flow rate is non-positive ({m:.3e} kg/s)",
                    nodes[i].name
                ));
            }
        }

        // Initialize tear states (T, Y, rho, h) for every node.
        let mut t_state = vec![t_global; n];
        let mut y_state = vec![y_global.clone(); n];
        let mut rho_state = vec![0.0f64; n];
        let mut h_state = vec![0.0f64; n];
        for i in 0..n {
            if nodes[i].mdot_feed > 0.0 {
                t_state[i] = nodes[i].t_feed;
                y_state[i] = nodes[i].y_feed.clone();
            }
            let pr = self.props(t_state[i], p, &y_state[i])?;
            rho_state[i] = pr.rho;
            h_state[i] = pr.h;
        }

        let mut last_res = vec![PsrSteadyResult::default(); n];
        let mut node_t_in = vec![0.0f64; n];
        let mut converged = false;
        let mut iterations = 0usize;
        let mut max_dt = f64::INFINITY;
        let mut max_dy = f64::INFINITY;

        for iter in 0..max_iters {
            iterations = iter + 1;
            max_dt = 0.0;
            max_dy = 0.0;
            let mut max_mdot_rel = 0.0f64;

            for i in 0..n {
                let mut y_in = vec![0.0f64; self.n_sp];
                let mut h_in_num = 0.0f64;
                let mut t_guess_num = 0.0f64;
                let mut m_in_sum = 0.0f64;

                if nodes[i].mdot_feed > 0.0 {
                    let mf = nodes[i].mdot_feed;
                    m_in_sum += mf;
                    h_in_num += mf * h_feed[i];
                    t_guess_num += mf * nodes[i].t_feed;
                    for k in 0..self.n_sp {
                        y_in[k] += mf * nodes[i].y_feed[k];
                    }
                }
                for j in 0..n {
                    let frac = f_mat[j][i];
                    if frac > 0.0 {
                        let m_ij = frac * node_mdot[j];
                        m_in_sum += m_ij;
                        h_in_num += m_ij * h_state[j];
                        t_guess_num += m_ij * t_state[j];
                        for k in 0..self.n_sp {
                            y_in[k] += m_ij * y_state[j][k];
                        }
                    }
                }
                normalize_mass_fractions(&mut y_in);
                let h_in = h_in_num / m_in_sum;
                let t_guess = t_guess_num / m_in_sum;
                let t_in = self.temperature_from_enthalpy(h_in, p, &y_in, t_guess)?;
                node_t_in[i] = t_in;

                let tau_i = (rho_state[i] * nodes[i].volume / node_mdot[i]).max(1e-9);
                let r = self.psr_steady(t_in, p, &y_in, tau_i, nodes[i].volume, nodes[i].q_loss)?;

                max_dt = max_dt.max((r.t_out - t_state[i]).abs());
                for k in 0..self.n_sp {
                    max_dy = max_dy.max((r.y_out[k] - y_state[i][k]).abs());
                }
                max_mdot_rel = max_mdot_rel.max((r.mdot - node_mdot[i]).abs() / node_mdot[i].max(1e-30));

                // Accept burning-branch initialization undamped on iter 0; damp subsequent tear updates.
                let omega = if iter == 0 { 1.0 } else { damping };
                t_state[i] = (1.0 - omega) * t_state[i] + omega * r.t_out;
                for k in 0..self.n_sp {
                    y_state[i][k] = (1.0 - omega) * y_state[i][k] + omega * r.y_out[k];
                }
                normalize_mass_fractions(&mut y_state[i]);
                let pr = self.props(t_state[i], p, &y_state[i])?;
                rho_state[i] = pr.rho;
                h_state[i] = pr.h;
                last_res[i] = r;
            }

            if iter >= 1 && max_dt <= tol_t && max_dy <= tol_y && max_mdot_rel <= 1e-4 {
                converged = true;
                break;
            }
        }

        let exhaust_mdot: Vec<f64> = (0..n).map(|i| exhaust_frac[i] * last_res[i].mdot).collect();
        let total_ex_mdot: f64 = exhaust_mdot.iter().sum();
        let mass_balance_rel_err = (total_ex_mdot - total_feed_mdot).abs() / total_feed_mdot.max(1e-30);
        let h_in_total: f64 = (0..n).map(|i| nodes[i].mdot_feed * h_feed[i]).sum();
        let mut h_out_total = 0.0f64;
        for i in 0..n {
            if exhaust_mdot[i] > 0.0 {
                let pr = self.props(last_res[i].t_out, p, &last_res[i].y_out)?;
                h_out_total += exhaust_mdot[i] * pr.h;
            }
        }
        let q_loss_total: f64 = nodes.iter().map(|nd| nd.q_loss).sum();
        let energy_balance_residual_w = (h_out_total - h_in_total) + q_loss_total;

        Ok(PsrNetworkResult {
            nodes: last_res,
            node_mdot,
            exhaust_mdot,
            node_t_in,
            iterations,
            converged,
            max_dt,
            max_dy,
            mass_balance_rel_err,
            energy_balance_residual_w,
        })
    }

    /// Solves a 1D burner-stabilized premixed flame at burner temperature `t_burner` [K],
    /// pressure `p` [Pa], inlet mass fractions `y_in`, mass flux `mdot_flux` [kg/(m²·s)],
    /// and domain length `length` [m], returning up to `max_pts` grid points.
    pub fn burner_flame(
        &self,
        t_burner: f64,
        p: f64,
        y_in: &[f64],
        mdot_flux: f64,
        length: f64,
        max_pts: usize,
    ) -> Result<Flame1DResult, String> {
        self.check_y(y_in)?;
        if !(t_burner > 0.0) || !(p > 0.0) || !(mdot_flux > 0.0) || !(length > 0.0) {
            return Err("burner_flame requires positive T_burner, p, mdot_flux, and length".into());
        }
        let cap = max_pts.max(2);
        let mut n_pts: c_int = 0;
        let mut z = vec![0.0f64; cap];
        let mut t = vec![0.0f64; cap];
        let mut y_flat = vec![0.0f64; cap * self.n_sp];
        let mut hrr = vec![0.0f64; cap];
        ct_call(|e, l| unsafe {
            omp_ct_burner_flame(
                self.h,
                t_burner,
                p,
                y_in.as_ptr(),
                mdot_flux,
                length,
                cap as c_int,
                &mut n_pts,
                z.as_mut_ptr(),
                t.as_mut_ptr(),
                y_flat.as_mut_ptr(),
                hrr.as_mut_ptr(),
                e,
                l,
            )
        })?;
        let total_pts = n_pts.max(0) as usize;
        let ncopy = total_pts.min(cap);
        z.truncate(ncopy);
        t.truncate(ncopy);
        hrr.truncate(ncopy);
        let mut y = Vec::with_capacity(ncopy);
        for j in 0..ncopy {
            y.push(y_flat[j * self.n_sp..(j + 1) * self.n_sp].to_vec());
        }
        let t_max = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (z_peak_hrr, hrr_max) = z
            .iter()
            .zip(&hrr)
            .filter(|(_, q)| q.is_finite())
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(&zv, &qv)| (zv, qv))
            .unwrap_or((0.0, 0.0));
        Ok(Flame1DResult {
            z,
            t,
            y,
            hrr,
            species_names: self.species_names(),
            total_pts,
            t_max: if t_max.is_finite() { t_max } else { t_burner },
            hrr_max,
            z_peak_hrr,
        })
    }

    /// Solves a 1D axisymmetric counterflow diffusion flame between a fuel nozzle at $z = 0$
    /// (`t_fuel` [K], `mdot_fuel` [kg/(m²·s)], `y_fuel`) and an oxidizer nozzle at $z = \text{width}$
    /// (`t_ox` [K], `mdot_ox` [kg/(m²·s)], `y_ox`), returning up to `max_pts` grid points along
    /// with the Bilger mixture fraction profile $Z(z)$ and maximum axial strain rate $a_{\max}$.
    pub fn counterflow_flame(
        &self,
        p: f64,
        width: f64,
        t_fuel: f64,
        mdot_fuel: f64,
        y_fuel: &[f64],
        t_ox: f64,
        mdot_ox: f64,
        y_ox: &[f64],
        max_pts: usize,
    ) -> Result<CounterflowResult, String> {
        self.check_y(y_fuel)?;
        self.check_y(y_ox)?;
        if !(p > 0.0) || !(width > 0.0) || !(t_fuel > 0.0) || !(t_ox > 0.0) || !(mdot_fuel > 0.0) || !(mdot_ox > 0.0) {
            return Err("counterflow_flame requires positive p, width, temperatures, and mass fluxes".into());
        }
        let cap = max_pts.max(2);
        let mut n_pts: c_int = 0;
        let mut z = vec![0.0f64; cap];
        let mut t = vec![0.0f64; cap];
        let mut strain_max = 0.0f64;
        let mut t_max = 0.0f64;
        let mut y_flat = vec![0.0f64; cap * self.n_sp];
        ct_call(|e, l| unsafe {
            omp_ct_counterflow_flame(
                self.h,
                p,
                width,
                t_fuel,
                mdot_fuel,
                y_fuel.as_ptr(),
                t_ox,
                mdot_ox,
                y_ox.as_ptr(),
                cap as c_int,
                &mut n_pts,
                z.as_mut_ptr(),
                t.as_mut_ptr(),
                &mut strain_max,
                &mut t_max,
                y_flat.as_mut_ptr(),
                e,
                l,
            )
        })?;
        let total_pts = n_pts.max(0) as usize;
        let ncopy = total_pts.min(cap);
        z.truncate(ncopy);
        t.truncate(ncopy);
        let mut y = Vec::with_capacity(ncopy);
        for j in 0..ncopy {
            y.push(y_flat[j * self.n_sp..(j + 1) * self.n_sp].to_vec());
        }
        let (z_mix, z_st) = compute_bilger_z(&self.file, &self.phase, width, &z, &y, y_fuel, y_ox);
        Ok(CounterflowResult {
            p,
            width,
            z,
            z_mix,
            z_st,
            t,
            y,
            species_names: self.species_names(),
            strain_max,
            t_max,
            total_pts,
        })
    }

    /// Sweeps a counterflow diffusion flame across proportional inlet flux multipliers `flux_scales`
    /// to trace the strain-rate S-curve (`strain_max` vs `t_max`) and bracket the extinction strain rate.
    pub fn counterflow_extinction_sweep(
        &self,
        p: f64,
        width: f64,
        t_fuel: f64,
        mdot_fuel_base: f64,
        y_fuel: &[f64],
        t_ox: f64,
        mdot_ox_base: f64,
        y_ox: &[f64],
        flux_scales: &[f64],
        max_pts: usize,
    ) -> Result<CounterflowSweepResult, String> {
        if flux_scales.is_empty() {
            return Err("counterflow_extinction_sweep requires at least one flux scale".into());
        }
        let burn_threshold = t_fuel.max(t_ox) + 250.0;
        let mut points = Vec::with_capacity(flux_scales.len());
        let mut last_err = None;
        for &scale in flux_scales {
            if !(scale > 0.0) {
                return Err(format!("flux scale must be positive (got {scale})"));
            }
            let mf = mdot_fuel_base * scale;
            let mo = mdot_ox_base * scale;
            match self.counterflow_flame(p, width, t_fuel, mf, y_fuel, t_ox, mo, y_ox, max_pts) {
                Ok(profile) => {
                    let burning = profile.t_max > burn_threshold;
                    points.push(CounterflowSweepPoint {
                        scale,
                        mdot_fuel: mf,
                        mdot_ox: mo,
                        strain_max: profile.strain_max,
                        t_max: profile.t_max,
                        burning,
                        profile,
                    });
                }
                Err(e) => {
                    last_err = Some(e);
                    if !points.is_empty() {
                        break;
                    }
                }
            }
        }
        if points.is_empty() {
            return Err(last_err.unwrap_or_else(|| "counterflow_extinction_sweep: no operating point converged".into()));
        }
        let strain_ext_lower = points
            .iter()
            .filter(|pt| pt.burning && pt.strain_max.is_finite())
            .map(|pt| pt.strain_max)
            .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))));
        let strain_ext_upper = strain_ext_lower.and_then(|lo| {
            points
                .iter()
                .filter(|pt| !pt.burning && pt.strain_max.is_finite() && pt.strain_max >= lo)
                .map(|pt| pt.strain_max)
                .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.min(v))))
        });
        let strain_extinction = match (strain_ext_lower, strain_ext_upper) {
            (Some(lo), Some(hi)) => Some(0.5 * (lo + hi)),
            _ => None,
        };
        Ok(CounterflowSweepResult { points, strain_ext_lower, strain_ext_upper, strain_extinction })
    }

    /// Simulates constant-volume adiabatic reflected-shock ignition from `(t5 [K], p5 [Pa], y [-])`
    /// over `[0, t_end]` sampled on `t_grid` (if empty, uses 200 uniform points over `[0, t_end]`).
    pub fn shock_tube(
        &self,
        t5: f64,
        p5: f64,
        y: &[f64],
        t_end: f64,
        t_grid: &[f64],
    ) -> Result<ShockTubeResult, String> {
        self.check_y(y)?;
        if !(t5 > 0.0) || !(p5 > 0.0) || !(t_end > 0.0) {
            return Err("shock_tube requires positive T5, p5, and t_end".into());
        }
        let (times, grid_ptr) = if t_grid.is_empty() {
            (study::grid(0.0, t_end, 200, false), std::ptr::null())
        } else {
            (t_grid.to_vec(), t_grid.as_ptr())
        };
        let n_out = times.len();
        let mut temp = vec![0.0f64; n_out];
        let mut p = vec![0.0f64; n_out];
        let mut y_flat = vec![0.0f64; n_out * self.n_sp];
        let mut tau = -1.0f64;
        ct_call(|e, l| unsafe {
            omp_ct_shock_tube(
                self.h,
                t5,
                p5,
                y.as_ptr(),
                t_end,
                n_out as c_int,
                grid_ptr,
                temp.as_mut_ptr(),
                p.as_mut_ptr(),
                y_flat.as_mut_ptr(),
                &mut tau,
                e,
                l,
            )
        })?;
        let mut y_out = Vec::with_capacity(n_out);
        for i in 0..n_out {
            y_out.push(y_flat[i * self.n_sp..(i + 1) * self.n_sp].to_vec());
        }
        Ok(ShockTubeResult {
            t: times,
            temp,
            p,
            y: y_out,
            species_names: self.species_names(),
            tau_ign: if tau > 0.0 && tau.is_finite() { Some(tau) } else { None },
        })
    }
}

/// Bilger (1988) mixture fraction $Z \in [0, 1]$ from mechanism elemental composition,
/// falling back to $1 - z/L$ if thermodynamic metadata is unavailable or $\beta_f = \beta_o$.
fn compute_bilger_z(
    file: &str,
    phase: &str,
    width: f64,
    z: &[f64],
    y: &[Vec<f64>],
    y_fuel: &[f64],
    y_ox: &[f64],
) -> (Vec<f64>, Option<f64>) {
    if let Ok(mech) = crate::gas::thermo::load(file, phase)
        && mech.n() == y_fuel.len()
        && mech.n() == y_ox.len()
    {
        let beta = |comp: &[f64]| -> f64 {
            let e = mech.elements(comp);
            let nc = e.get("C").copied().unwrap_or(0.0);
            let nh = e.get("H").copied().unwrap_or(0.0);
            let no = e.get("O").copied().unwrap_or(0.0);
            2.0 * nc + 0.5 * nh - no
        };
        let bf = beta(y_fuel);
        let bo = beta(y_ox);
        let denom = bf - bo;
        if denom.abs() > 1e-12 {
            let z_mix: Vec<f64> = y.iter().map(|row| ((beta(row) - bo) / denom).clamp(0.0, 1.0)).collect();
            let z_st_raw = -bo / denom;
            let z_st = if (0.0..1.0).contains(&z_st_raw) { Some(z_st_raw) } else { None };
            return (z_mix, z_st);
        }
    }
    let l = width.max(1e-12);
    let z_mix = z.iter().map(|&zv| (1.0 - zv / l).clamp(0.0, 1.0)).collect();
    (z_mix, None)
}

/// Deduplicates and sorts `(Z, T, Y)` samples into strictly ascending `Z` breakpoints for E1 [`TableAsset`] export.
pub(super) fn sorted_flamelet_samples(cf: &CounterflowResult) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let n = cf.z_mix.len().min(cf.t.len());
    let n_sp = cf.y.first().map(|r| r.len()).unwrap_or(0);
    let mut idxs: Vec<usize> = (0..n).filter(|&i| cf.z_mix[i].is_finite() && cf.t[i].is_finite()).collect();
    idxs.sort_by(|&a, &b| cf.z_mix[a].partial_cmp(&cf.z_mix[b]).unwrap_or(std::cmp::Ordering::Equal));

    let mut zs: Vec<f64> = Vec::with_capacity(idxs.len());
    let mut ts: Vec<f64> = Vec::with_capacity(idxs.len());
    let mut ys: Vec<Vec<f64>> = Vec::with_capacity(idxs.len());
    let mut counts: Vec<usize> = Vec::with_capacity(idxs.len());

    const Z_EPS: f64 = 1e-9;
    for i in idxs {
        let zi = cf.z_mix[i];
        let ti = cf.t[i];
        if let Some(&last_z) = zs.last()
            && zi - last_z <= Z_EPS
        {
            let idx = zs.len() - 1;
            let c = counts[idx] as f64;
            let c1 = c + 1.0;
            ts[idx] = (ts[idx] * c + ti) / c1;
            if n_sp > 0 && i < cf.y.len() && cf.y[i].len() == n_sp {
                for k in 0..n_sp {
                    ys[idx][k] = (ys[idx][k] * c + cf.y[i][k]) / c1;
                }
            }
            counts[idx] += 1;
            continue;
        }
        zs.push(zi);
        ts.push(ti);
        if n_sp > 0 && i < cf.y.len() && cf.y[i].len() == n_sp {
            ys.push(cf.y[i].clone());
        } else {
            ys.push(vec![0.0; n_sp]);
        }
        counts.push(1);
    }
    (zs, ts, ys)
}

/// Exports the counterflow diffusion flamelet temperature profile $T(Z)$ [K] as a first-class
/// E1 [`TableAsset`] indexed by strictly ascending Bilger mixture fraction $Z \in [0, 1]$.
pub fn export_flamelet_lut(cf: &CounterflowResult, name: &str) -> TableAsset {
    let (zs, ts, _) = sorted_flamelet_samples(cf);
    let mut table = TableAsset::new_1d(name, "Z", "-", zs, ts, "K", TableInterp::MonotonicCubic, TableExtrap::Clamp)
        .unwrap_or_else(|_| {
            TableAsset::new_1d(
                name,
                "Z",
                "-",
                vec![0.0, 1.0],
                vec![cf.t_max.max(300.0), cf.t_max.max(300.0)],
                "K",
                TableInterp::Linear,
                TableExtrap::Clamp,
            )
            .expect("fallback 2-point TableAsset is valid")
        });
    table.description = format!(
        "Counterflow diffusion flamelet T(Z): p = {:.0} Pa, a_max = {:.2} 1/s, T_max = {:.1} K",
        cf.p, cf.strain_max, cf.t_max
    );
    table
}

/// Exports the counterflow diffusion flamelet species mass-fraction profile $Y_k(Z)$ [-]
/// for `species` as a first-class E1 [`TableAsset`].
pub fn export_flamelet_species_lut(cf: &CounterflowResult, species: &str, name: &str) -> Result<TableAsset, String> {
    let sp_idx = cf
        .species_names
        .iter()
        .position(|s| s == species)
        .or_else(|| cf.species_names.iter().position(|s| s.eq_ignore_ascii_case(species)))
        .ok_or_else(|| format!("species '{species}' not found in counterflow flamelet"))?;
    let (zs, _, ys) = sorted_flamelet_samples(cf);
    if zs.is_empty() {
        return Err("counterflow flamelet contains no finite grid points".into());
    }
    let yk: Vec<f64> = ys.iter().map(|row| row.get(sp_idx).copied().unwrap_or(0.0)).collect();
    let mut table = TableAsset::new_1d(name, "Z", "-", zs, yk, "-", TableInterp::MonotonicCubic, TableExtrap::Clamp)?;
    table.description = format!(
        "Counterflow diffusion flamelet Y_{}(Z): p = {:.0} Pa, a_max = {:.2} 1/s",
        cf.species_names[sp_idx], cf.p, cf.strain_max
    );
    Ok(table)
}

/// Exports a complete flamelet LUT bundle: `[T(Z), Y_{k1}(Z), Y_{k2}(Z), ...]` as E1 [`TableAsset`]s.
pub fn export_flamelet_table_bundle(
    cf: &CounterflowResult,
    prefix: &str,
    species: &[&str],
) -> Result<Vec<TableAsset>, String> {
    let mut tables = Vec::with_capacity(1 + species.len());
    tables.push(export_flamelet_lut(cf, &format!("{prefix}_T")));
    for &sp in species {
        tables.push(export_flamelet_species_lut(cf, sp, &format!("{prefix}_Y_{sp}"))?);
    }
    Ok(tables)
}

/// Exports a 2D strained flamelet temperature table $T(Z, a_{\max})$ [K] across the burning branch
/// of a [`CounterflowSweepResult`] onto the strictly ascending mixture-fraction grid `z_grid`.
pub fn export_flamelet_2d_lut(
    sweep: &CounterflowSweepResult,
    name: &str,
    z_grid: &[f64],
) -> Result<TableAsset, String> {
    if z_grid.is_empty() {
        return Err("z_grid must not be empty".into());
    }
    let mut pts: Vec<&CounterflowSweepPoint> =
        sweep.points.iter().filter(|pt| pt.burning && pt.strain_max.is_finite()).collect();
    if pts.is_empty() {
        pts = sweep.points.iter().filter(|pt| pt.strain_max.is_finite()).collect();
    }
    if pts.is_empty() {
        return Err("counterflow sweep contains no finite points for 2D flamelet export".into());
    }
    pts.sort_by(|a, b| a.strain_max.partial_cmp(&b.strain_max).unwrap_or(std::cmp::Ordering::Equal));
    let mut strains = Vec::new();
    let mut luts_1d = Vec::new();
    for pt in pts {
        if let Some(&last) = strains.last()
            && pt.strain_max - last <= 1e-9
        {
            continue;
        }
        strains.push(pt.strain_max);
        luts_1d.push(export_flamelet_lut(&pt.profile, name));
    }
    let nz = z_grid.len();
    let ns = strains.len();
    let mut values = vec![0.0f64; nz * ns];
    for (iz, &zv) in z_grid.iter().enumerate() {
        for (is, lut) in luts_1d.iter().enumerate() {
            values[iz * ns + is] = lut.eval_1d(zv)?;
        }
    }
    let mut table = TableAsset::new_2d(
        name,
        TableAxis { name: "Z".into(), unit: "-".into(), coords: z_grid.to_vec() },
        TableAxis { name: "strain_max".into(), unit: "1/s".into(), coords: strains },
        values,
        "K",
        TableInterp::MonotonicCubic,
        TableExtrap::Clamp,
    )?;
    table.description = format!("2D counterflow diffusion flamelet library T(Z, a_max) ({ns} strain levels)");
    Ok(table)
}

fn normalize_mass_fractions(y: &mut [f64]) {
    let mut s = 0.0f64;
    for v in y.iter_mut() {
        if !v.is_finite() || *v < 0.0 {
            *v = 0.0;
        }
        s += *v;
    }
    if s > 0.0 {
        for v in y.iter_mut() {
            *v /= s;
        }
    }
}

/// Dense Gaussian elimination with partial pivoting for small linear systems $A x = b$.
fn solve_dense_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for i in (k + 1)..n {
            let v = a[i][k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if !(best > 1e-12) {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let diag = a[k][k];
        for i in (k + 1)..n {
            let f = a[i][k] / diag;
            if f != 0.0 {
                for j in (k + 1)..n {
                    a[i][j] -= f * a[k][j];
                }
                b[i] -= f * b[k];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

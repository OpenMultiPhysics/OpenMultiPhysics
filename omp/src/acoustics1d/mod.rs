//! One-dimensional duct acoustics (transfer-matrix method), thermoviscous losses in narrow ducts and slits, and
//! Rayleigh-integral radiation of vibrating baffled surfaces (`duct_*` and `rayl_radiator` components).
//!
//! * [`tmm`] — plane-wave transfer matrices of straight ducts with mean flow, area changes, expansion chambers
//!   with extended inlet / outlet tubes, Helmholtz and quarter-wave side branches, perforated tubes, end
//!   impedances; transmission loss, insertion loss, noise reduction.
//! * [`lns`] — Zwikker–Kosten / Stinson low-reduced-frequency thermoviscous model (linearized Navier–Stokes) of
//!   circular, rectangular and slit ducts as a loss option of every duct element.
//! * [`rayleigh`] — Rayleigh integral for baffled surfaces: radiated pressure, sound power, radiation efficiency, from
//!   analytic velocity fields (piston, plate mode) or the complex surface velocities of an FE part.
//! * [`link`] — model layer: the chain of `duct_*` components between a `duct_source` and a `duct_end`, the
//!   Steady State (frequency sweep) study producing TL / IL / NR curves, the Rayleigh analyses.
//!
//! Interface domain: `Domain::Duct` ("duct acoustic"): `in` / `out` interfaces wire the elements into one chain
//! (`duct_source.out → element.in`, `element.out → next.in`, `last.out → duct_end.in`). Every chain is a
//! self-contained analysis: a model of `duct_*` components needs no Chrono system. A `rayl_radiator` with an analytic
//! velocity field runs on its own; with `FE surface` it is wired (its `body` interface) to an FE solid part and
//! radiates the vibration of the Chrono study.
//!
//! By default the coupling is one-way: the structural velocities drive the Rayleigh radiation. With `fluid_loading`
//! on, the radiator runs in the Modal study on the in-vacuo modes of the part and feeds the radiated pressure back
//! on the structure through the modal radiation impedance (two-way: added mass and radiation damping, wet natural
//! frequencies, fluid-loaded point-force response).

pub mod bpm;
pub mod link;
pub mod lns;
pub mod rayleigh;
pub mod special;
pub mod tmm;
pub mod transducer;

use crate::library::{boolean, choice, int, interface, num, text, vec3, Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side};
use crate::model::Project;

/// Name of the physics library in the `chrono` text of the component definitions (add it to
/// [`crate::library::PHYSICS_LIBS`]).
pub const PHYSICS_LIB: &str = "Duct acoustics";

/// Whether `kind` is a 1D duct acoustic element.
pub fn is_duct(kind: &str) -> bool {
    kind.starts_with("duct_")
}

/// Whether `kind` is the Rayleigh radiation analysis.
pub fn is_rayleigh(kind: &str) -> bool {
    kind == "rayl_radiator"
}

/// Whether `kind` belongs to this module.
pub fn is_acoustics1d(kind: &str) -> bool {
    is_duct(kind) || is_rayleigh(kind)
}

/// Whether the model consists only of components of this module with self-contained analyses (duct chains and
/// Rayleigh radiators with analytic velocity fields), so that it runs without a Chrono system.
pub fn is_standalone(p: &Project) -> bool {
    !p.components.is_empty()
        && p.components.iter().any(|c| is_acoustics1d(&c.kind))
        && p.components.iter().all(|c| is_duct(&c.kind) || (is_rayleigh(&c.kind) && !link::rayleigh_uses_fe(c)))
}

pub const SHAPE_CIRCLE: &str = "Circular";
pub const SHAPE_RECT: &str = "Rectangular";
pub const SHAPE_SLIT: &str = "Slit (parallel plates)";
pub const SHAPES: &[&str] = &[SHAPE_CIRCLE, SHAPE_RECT, SHAPE_SLIT];
pub const LOSS_NONE: &str = "None";
pub const LOSS_KIRCHHOFF: &str = "Kirchhoff (wide duct)";
pub const LOSS_LNS: &str = "LNS (narrow duct, Zwikker-Kosten / Stinson)";
pub const LOSSES: &[&str] = &[LOSS_NONE, LOSS_KIRCHHOFF, LOSS_LNS];
pub const SRC_ANECHOIC: &str = "Anechoic (matched)";
pub const SRC_PRESSURE: &str = "Constant pressure (Zs = 0)";
pub const SRC_VELOCITY: &str = "Constant velocity (Zs -> infinity)";
pub const SRC_IMPEDANCE: &str = "Impedance (Zs = zeta rho c / S)";
pub const SOURCES: &[&str] = &[SRC_ANECHOIC, SRC_PRESSURE, SRC_VELOCITY, SRC_IMPEDANCE];
pub const END_ANECHOIC: &str = "Anechoic";
pub const END_FLANGED: &str = "Flanged open end";
pub const END_UNFLANGED: &str = "Unflanged open end (Levine-Schwinger)";
pub const END_CLOSED: &str = "Closed";
pub const END_RELEASE: &str = "Pressure release";
pub const END_IMPEDANCE: &str = "Impedance (zeta = Z S / rho c)";
pub const ENDS: &[&str] = &[END_ANECHOIC, END_FLANGED, END_UNFLANGED, END_CLOSED, END_RELEASE, END_IMPEDANCE];
pub const STUB_CLOSED: &str = "Closed (quarter-wave resonator)";
pub const STUB_OPEN: &str = "Open (flanged)";
pub const STUB_ENDS: &[&str] = &[STUB_CLOSED, STUB_OPEN];
pub const RAD_PISTON: &str = "Baffled circular piston (uniform velocity)";
pub const RAD_PLATE: &str = "Simply supported plate mode (m, n)";
pub const RAD_FE: &str = "FE surface of the connected part";
pub const RAD_SOURCES: &[&str] = &[RAD_PISTON, RAD_PLATE, RAD_FE];
pub const FACES_FACING: &str = "Faces whose outward normal points along the direction (solid)";
pub const FACES_TURNED: &str = "All triangles, normals turned along the direction (shell / plate)";
pub const FACES: &[&str] = &[FACES_FACING, FACES_TURNED];

fn duct_if(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Duct, false, side)
}

fn element(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, interfaces: Vec<InterfaceDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D1, cat: Cat::Analysis, also: &[], icon, chrono: "Duct acoustics: plane-wave transfer matrix (TMM)", description, interfaces, params }
}

fn loss_param() -> ParamDef {
    choice("losses", "Wall losses", "Losses", LOSSES, LOSSES[0])
        .help("None: lossless. Kirchhoff: wide-duct viscous and thermal boundary-layer attenuation alpha = (1/(r_h c)) sqrt(nu w / 2) (1 + (gamma - 1)/sqrt(Pr)). LNS: linearized Navier-Stokes at low reduced frequency (Zwikker-Kosten / Stinson): effective density and bulk modulus of the fluid in the duct, exact for narrow tubes and slits (also valid wide). Mean flow and losses together are approximate.")
}

/// Component library entries of the duct acoustics and the Rayleigh radiation.
pub fn defs() -> Vec<CompDef> {
    let io = || vec![duct_if("in", Side::Left), duct_if("out", Side::Right)];
    vec![
        element(
            "duct_source",
            "Duct Source (gas, mean flow)",
            "◉",
            "Start of a chain of duct acoustic elements. Sets the gas (air as an ideal gas at temperature T and pressure p0), the Mach number of the mean flow in the inlet duct and the source impedance used for the insertion loss: anechoic (matched), constant pressure, constant velocity or a given impedance. The transmission loss is always evaluated with anechoic terminations on both sides. Run it in the Steady State (frequency domain) study: the sweep of the Run Setup gives TL, IL and NR curves of the chain.",
            vec![duct_if("out", Side::Right)],
            vec![
                num("T", "Gas temperature", "Gas", "K", 293.15).help("Air as an ideal gas: c = sqrt(1.4 R T), rho = p0/(R T), Sutherland viscosity."),
                num("p0", "Static pressure", "Gas", "Pa", 101325.0),
                num("mach", "Mach number in the inlet duct", "Mean flow", "-", 0.0).help("Mean flow in the direction source to termination (negative: reversed). Volume flow is constant along the chain (incompressible mean flow): the Mach number follows the local area. Must stay below 0.9."),
                choice("source", "Source impedance (insertion loss)", "Source", SOURCES, SOURCES[0]).help("Impedance of the acoustic source seen by the chain: it only affects the insertion loss (and the noise reduction through nothing). Anechoic: Zs = rho c / S_in."),
                num("zs_re", "Impedance ratio zeta, real part", "Source", "-", 1.0).when("source", &[SRC_IMPEDANCE]),
                num("zs_im", "Impedance ratio zeta, imaginary part", "Source", "-", 0.0).when("source", &[SRC_IMPEDANCE]),
            ],
        ),
        element(
            "duct_pipe",
            "Duct (straight pipe)",
            "═",
            "Straight duct (circular, rectangular or a slit between parallel plates) with optional wall losses. Plane-wave transfer matrix with mean flow: T = e^(-jMkL/(1-M^2)) [[cos kcL, j Zc sin kcL], [j sin kcL / Zc, cos kcL]]. Valid below the cut-on frequency of the first cross mode.",
            io(),
            vec![
                choice("shape", "Cross-section", "Geometry", SHAPES, SHAPES[0]),
                num("d", "Diameter", "Geometry", "m", 0.05).when("shape", &[SHAPE_CIRCLE]),
                num("w", "Width", "Geometry", "m", 0.05).when("shape", &[SHAPE_RECT, SHAPE_SLIT]),
                num("h", "Height (slit: gap)", "Geometry", "m", 0.02).when("shape", &[SHAPE_RECT, SHAPE_SLIT]),
                num("len", "Length", "Geometry", "m", 0.5),
                loss_param(),
            ],
        ),
        element(
            "duct_transition",
            "Duct Area Change",
            "◁",
            "Circular area change from the inlet diameter d1 to the outlet diameter d2: abrupt (length 0: p and Q continuous; with mean flow continuity of the perturbation mass flux and of the stagnation enthalpy) or conical over the given length (staircase of 24 short ducts).",
            io(),
            vec![
                num("d1", "Inlet diameter", "Geometry", "m", 0.05),
                num("d2", "Outlet diameter", "Geometry", "m", 0.1),
                num("len", "Length (0: abrupt)", "Geometry", "m", 0.0),
                loss_param(),
            ],
        ),
        element(
            "duct_chamber",
            "Expansion Chamber (extended tubes)",
            "▣",
            "Circular expansion chamber of diameter D and length L between an inlet tube d_in and an outlet tube d_out, with optional tubes extending into the chamber (extended inlet / outlet, Munjal): the annulus around an extension is a closed quarter-wave side branch at the tube end, which gives the characteristic TL peaks at f = c/(4 L_ext). Simple chamber: TL = 10 log10(1 + (m - 1/m)^2 sin^2(kL) / 4), m = (D/d)^2. The two extensions must not overlap.",
            io(),
            vec![
                num("d_in", "Inlet tube diameter", "Geometry", "m", 0.04),
                num("d_c", "Chamber diameter", "Geometry", "m", 0.12),
                num("d_out", "Outlet tube diameter", "Geometry", "m", 0.04),
                num("len", "Chamber length", "Geometry", "m", 0.3),
                num("ext_in", "Inlet tube extension into the chamber", "Extended tubes", "m", 0.0),
                num("ext_out", "Outlet tube extension into the chamber", "Extended tubes", "m", 0.0),
                loss_param(),
            ],
        ),
        element(
            "duct_helmholtz",
            "Helmholtz Resonator (side branch)",
            "∪",
            "Helmholtz resonator on the duct: a neck (diameter, length) into a cavity of volume V. Branch admittance Y = 1/(R + j w rho l_eff/S_n + rho c^2/(j w V)), l_eff = l + epsilon a; resonance f0 = c/(2 pi) sqrt(S_n/(V l_eff)). The neck resistance R = sqrt(2 w rho mu)/S_n (l/a + 2) (Ingard) can be switched off.",
            io(),
            vec![
                num("neck_d", "Neck diameter", "Neck", "m", 0.02),
                num("neck_len", "Neck length", "Neck", "m", 0.03),
                num("volume", "Cavity volume", "Cavity", "m³", 1.0e-3),
                num("end_corr", "End correction (neck radii, both ends)", "Neck", "-", 1.7).help("l_eff = l + end_corr * a. 1.7 for a neck flanged at both ends (0.85 a per end); about 1.45 when one end opens into the duct."),
                boolean("visc", "Viscous neck resistance", "Neck", true),
            ],
        ),
        element(
            "duct_stub",
            "Side Tube (quarter-wave / open)",
            "⊢",
            "Side tube on the duct: closed (quarter-wave resonator, Y = tanh(jkL)/Zc, strongest attenuation at f = c/(4 L_eff)) or open to the surroundings (Zin from the flanged radiation impedance).",
            io(),
            vec![
                num("d", "Tube diameter", "Geometry", "m", 0.02),
                num("len", "Tube length", "Geometry", "m", 0.25),
                num("end_corr", "End correction (tube radii)", "Geometry", "-", 0.0).help("L_eff = len + end_corr * a (for example 0.6 for an open end, a few tenths for the junction)."),
                choice("end", "Far end", "Geometry", STUB_ENDS, STUB_ENDS[0]),
                loss_param(),
            ],
        ),
        element(
            "duct_perforated",
            "Perforated Tube in a Cavity",
            "▦",
            "Perforated inner tube in a closed concentric cavity (Sullivan and Crocker, reactive / dissipative silencer): inner duct and annular cavity are coupled through the wall impedance zeta = (0.006 + j k (t_w + 0.75 d_h))/sigma (no flow), integrated exactly along the length with a matrix exponential; the cavity ends are closed. Mean flow is ignored inside the element.",
            io(),
            vec![
                num("d_in", "Inner tube diameter", "Geometry", "m", 0.05),
                num("d_out", "Cavity (shell) diameter", "Geometry", "m", 0.15),
                num("len", "Perforated length", "Geometry", "m", 0.3),
                num("hole_d", "Hole diameter", "Perforation", "m", 0.003),
                num("wall_t", "Wall thickness", "Perforation", "m", 0.001),
                num("porosity", "Porosity (open area fraction)", "Perforation", "-", 0.1),
                boolean("custom_zeta", "Given wall impedance", "Perforation", false),
                num("zeta_re", "Wall impedance ratio, real part", "Perforation", "-", 1.0).when("custom_zeta", &["true"]),
                num("zeta_im", "Wall impedance ratio, imaginary part", "Perforation", "-", 0.0).when("custom_zeta", &["true"]),
            ],
        ),
        element(
            "duct_end",
            "Duct Termination",
            "◌",
            "End of a duct chain: anechoic, open end in an infinite flange (exact piston radiation impedance), open end of a thin-walled pipe (Levine-Schwinger, Norris-Sheng fit), closed, pressure release or a given impedance. Used for the insertion loss and the noise reduction; the transmission loss always uses an anechoic termination.",
            vec![duct_if("in", Side::Left)],
            vec![
                choice("end", "Termination", "Main", ENDS, ENDS[1]),
                num("zeta_re", "Impedance ratio zeta, real part", "Main", "-", 1.0).when("end", &[END_IMPEDANCE]),
                num("zeta_im", "Impedance ratio zeta, imaginary part", "Main", "-", 0.0).when("end", &[END_IMPEDANCE]),
            ],
        ),
        CompDef {
            kind: "rayl_radiator",
            name: "Rayleigh Radiator (baffled surface)",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[Dim::D2],
            icon: "∿",
            chrono: "Duct acoustics: Rayleigh integral (rigid baffle)",
            description: "Sound radiated by a vibrating surface in an infinite rigid baffle (Rayleigh integral): pressure at observation points, radiated sound power and level, radiation efficiency. The velocity field is analytic (baffled circular piston with uniform velocity: radiation efficiency 1 - 2 J1(2ka)/(2ka); simply supported plate mode (m, n)) or the complex surface velocities of the connected FE solid part from the study (frequency response, or the Fourier transform of a transient run). By default the structure drives the radiation only (one-way). With 'Fluid loading' on (FE surface, Modal study) the coupling is two-way: the radiated pressure loads the in-vacuo modes of the part through the radiation impedance matrix (added mass and radiation damping, important for light structures in water), and the radiator reports the wet natural frequencies and the response to a point force with and without fluid loading over its own frequency range. Mesh the surface finer than a sixth of the wavelength; curved FE surfaces are treated as locally baffled triangles.",
            interfaces: vec![interface("body", Domain::Mech, false, Side::Left)],
            params: vec![
                choice("source", "Velocity field", "Main", RAD_SOURCES, RAD_SOURCES[0]),
                num("radius", "Piston radius", "Piston", "m", 0.05).when("source", &[RAD_PISTON]),
                int("rings", "Mesh rings", "Piston", 16).when("source", &[RAD_PISTON]),
                num("lx", "Plate length x", "Plate", "m", 0.3).when("source", &[RAD_PLATE]),
                num("ly", "Plate length y", "Plate", "m", 0.2).when("source", &[RAD_PLATE]),
                int("m", "Mode number m (x)", "Plate", 1).when("source", &[RAD_PLATE]),
                int("n", "Mode number n (y)", "Plate", 1).when("source", &[RAD_PLATE]),
                int("nx", "Cells in x", "Plate", 24).when("source", &[RAD_PLATE]),
                int("ny", "Cells in y", "Plate", 16).when("source", &[RAD_PLATE]),
                num("v0", "Velocity amplitude", "Main", "m/s", 1.0).when("source", &[RAD_PISTON, RAD_PLATE]).help("peak normal velocity of the piston / of the antinode of the plate mode (frequency independent)"),
                vec3("dir", "Baffle normal (radiating side)", "FE surface", "-", [0.0, 0.0, 1.0]).when("source", &[RAD_FE]),
                choice("faces", "Radiating triangles", "FE surface", FACES, FACES[0]).when("source", &[RAD_FE]),
                num("cos_min", "Smallest normal alignment", "FE surface", "-", 0.5).when("source", &[RAD_FE]).help("only triangles whose normal makes at least this cosine with the baffle normal radiate"),
                boolean("fluid_loading", "Fluid loading (two-way, Modal study)", "Fluid loading", false).when("source", &[RAD_FE]).help(
                    "Off: one-way radiation of the vibration of a frequency response or transient run. On: runs in the Modal study on the in-vacuo modes of the part; the pressure acts back on the structure (Z_ij = (jωρ/2π)∬ e^(-jkR)/R), giving the wet natural frequencies (added mass) and the fluid-loaded response to a point force.",
                ),
                int("n_wet", "Wet natural frequencies", "Fluid loading", 4).when("source", &[RAD_FE]).when("fluid_loading", &["true"]).help("number of lowest modes whose fluid-loaded frequency is computed (fixed-point iteration on the frequency-dependent added mass)"),
                num("eta", "Structural loss factor η", "Fluid loading", "-", 0.01).when("source", &[RAD_FE]).when("fluid_loading", &["true"]),
                num("f_rigid", "Ignore modes below", "Fluid loading", "Hz", 0.1).when("source", &[RAD_FE]).when("fluid_loading", &["true"]).help("rigid-body modes of a free part are not used"),
                num("force", "Force amplitude", "Fluid loading", "N", 1.0).when("source", &[RAD_FE]).when("fluid_loading", &["true"]),
                vec3("force_point", "Force point", "Fluid loading", "m", [0.0, 0.0, 0.0]).when("source", &[RAD_FE]).when("fluid_loading", &["true"]).help("the force acts on the surface vertex of the part nearest to this point"),
                vec3("force_dir", "Force direction", "Fluid loading", "-", [0.0, 0.0, 1.0]).when("source", &[RAD_FE]).when("fluid_loading", &["true"]),
                text("obs", "Observation points (x y z; x y z; ...)", "Observation", "0 0 1").help("in front of the baffle (z > 0 for the analytic sources: the baffle is the plane z = 0; the piston is centred on the origin, the plate spans x in [0, lx], y in [0, ly])"),
                num("rho", "Fluid density", "Fluid", "kg/m³", 1.204),
                num("c", "Speed of sound", "Fluid", "m/s", 343.2),
                num("f_min", "Lowest frequency", "Frequencies", "Hz", 50.0).when("@study", &["Transient", "Modal"]),
                num("f_max", "Highest frequency", "Frequencies", "Hz", 2000.0).when("@study", &["Transient", "Modal"]),
                int("n_freq", "Number of frequencies", "Frequencies", 40).when("@study", &["Transient", "Modal"]),
                choice("spacing", "Spacing", "Frequencies", &["Linear", "Logarithmic"], "Linear").when("@study", &["Transient", "Modal"]),
                num("t_from", "Fourier transform from", "Frequencies", "s", 0.0).when("@study", &["Transient"]).when("source", &[RAD_FE]),
                choice("window", "Fourier window", "Frequencies", &["Rectangular", "Hann"], "Rectangular").when("@study", &["Transient"]).when("source", &[RAD_FE]),
            ],
        },
    ]
}

/// Model checks of the duct chains and Rayleigh radiators.
pub fn validate(p: &Project, out: &mut Vec<crate::validate::Issue>) {
    link::validate(p, out);
}

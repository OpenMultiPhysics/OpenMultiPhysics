//! Wave based method (WBM) acoustics as an additional analysis of the model.
//!
//! The `wbm_acoustics` component runs after the Chrono study:
//! * **Radiation of the connected body (rigid or FE solid)** — the body's translational and angular
//!   velocity histories from a transient run are Fourier transformed; at every analysis
//!   frequency the body surface (split into patches) gets the normal velocity
//!   (v + ω × r)·n and the radiated field is solved with the hybrid FE–WB method of the
//!   WBM crate (FE region around the body, outgoing spherical waves outside).
//! * **WBM example model / model file** — any acoustic model of the WBM application
//!   (built-in example or JSON file), swept over the frequency range.
//!
//! Results are spectra: sound pressure level at the microphone points and radiated power.

use crate::cfd::acoustic::{Mirror, RotorSource};
use crate::comp_def::{
    Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, ParamKind, Side, boolean, choice, file, func, int, interface,
    num, text, vec3,
};
use crate::exec::{STOPPED, run_with_budget, thread_budget};
use crate::math::qrot;
use crate::model::{FnSpec, Project, Value};
use crate::params::P;
use crate::result::{ChannelMeta, Curve, CurveDomain};
use num_complex::Complex64 as C64;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use wbm::model::{Bc, Defaults, Dim as WDim, Exterior, Fluid, Model, Source, SourceKind};

/// Builder of the wave based model from the acoustic components wired to an Acoustics (WBM) component.
#[path = "map_model.rs"]
mod map_model;
pub use crate::cfd::acoustic::RotorTones;
pub use map_model::{build_model, build_model_with, build_model_with_sources};

pub fn is_wbm(kind: &str) -> bool {
    kind == "wbm_acoustics"
}

pub const MODES: &[&str] = &[
    "Radiation of the connected body (rigid or FE solid)",
    "Acoustic model built on the map",
    "WBM example model",
    "WBM model file (JSON)",
];

/// Acoustic model components (built on the map, wired to an Acoustics (WBM) component).
pub fn is_acoustic(kind: &str) -> bool {
    kind.starts_with("ac_")
}

const BCS: &[&str] = &["Rigid", "Sound-soft (p = 0)", "Impedance", "Normal velocity (vibrating)", "Absorbing (ρc)"];

/// Studies in which the Acoustics (WBM) analysis has its own frequency range (and acoustic
/// excitations can come from the Fourier transform of transient signals).
pub const TRANSIENT_STUDY: &[&str] = &["Transient"];

/// Where the amplitude of an acoustic excitation comes from.
pub const AMP_SOURCES: &[&str] =
    &["Constant amplitude", "Time history (Fourier transform)", "Study output channel (Fourier transform)"];

/// Attributes giving an acoustic excitation its spectrum in a transient study: a constant
/// amplitude `key`, or the Fourier transform of a time function or of an output channel of the
/// study. `(src, fn, ch)` are the attribute keys of the source choice, the function and the channel.
fn amp_params(
    group: &'static str,
    key: &'static str,
    label: &'static str,
    unit: &'static str,
    v: f64,
    keys: (&'static str, &'static str, &'static str),
    when: Option<(&'static str, &'static [&'static str])>,
    default_fn: FnSpec,
    val_help: &'static str,
    fn_help: &'static str,
) -> Vec<ParamDef> {
    let (src, f, ch) = keys;
    let mut s = choice(src, "Amplitude from", group, AMP_SOURCES, "Constant amplitude")
        .help("Transient study: the excitation of every analysis frequency is the complex Fourier coefficient (amplitude and phase) of a time history — a time function, or an output channel of the transient study such as a body velocity or a load — over the window set on the Acoustics (WBM) component. Other studies use the constant amplitude.");
    let mut a = num(key, label, group, unit, v).help(val_help);
    let mut fn_p = func(f, "Time history", group, "t [s]", unit, default_fn)
        .when("@study", TRANSIENT_STUDY)
        .when(src, &["Time history (Fourier transform)"])
        .help(fn_help);
    let mut ch_p = text(ch, "Output channel", group, "")
        .when("@study", TRANSIENT_STUDY)
        .when(src, &["Study output channel (Fourier transform)"])
        .help("an output channel of the study as 'Component | channel', as listed in the Plots tab (e.g. 'Box | velocity z'); the part after '|' may be shortened as long as it is unique");
    if let Some((k, vals)) = when {
        s = s.when(k, vals);
        a = a.when(k, vals);
        fn_p = fn_p.when(k, vals);
        ch_p = ch_p.when(k, vals);
    }
    vec![s.when("@study", TRANSIENT_STUDY), a.when(src, &["Constant amplitude"]), fn_p, ch_p]
}

const NORMAL_VELOCITY: &[&str] = &["Normal velocity (vibrating)"];

fn bc_params(group: &'static str) -> Vec<ParamDef> {
    let mut v = vec![
        choice("bc", "Boundary condition", group, BCS, "Rigid").help("Rigid: zero normal velocity. Sound-soft: zero pressure. Impedance: p = Z·vn. Normal velocity: prescribed vibration amplitude (radiation). Absorbing: Z = ρc."),
        num("z_rel", "Impedance, resistance (× ρc)", group, "-", 3.0).when("bc", &["Impedance"]),
        num("z_im", "Impedance, reactance (× ρc)", group, "-", 0.0).when("bc", &["Impedance"]).help("imaginary part of Z = ρc·(resistance + j·reactance) in the e^{+jωt} convention of the WBM crate; 0 for a purely resistive wall"),
    ];
    v.extend(amp_params(
        group,
        "vn",
        "Normal velocity amplitude",
        "m/s",
        1e-3,
        ("vn_src", "vn_fn", "vn_ch"),
        Some(("bc", NORMAL_VELOCITY)),
        FnSpec::Sine { amp: 1e-3, freq: 100.0, phase: 0.0, offset: 0.0 },
        "Constant harmonic normal surface velocity amplitude [m/s] prescribed on the vibrating boundary.",
        "Time-domain normal surface velocity v_n(t) [m/s] Fourier-transformed over the WBM analysis window to obtain per-frequency complex boundary amplitudes.",
    ));
    v.push(
        vec3("vn_dir", "Vibration direction (0: local normal)", group, "-", [0.0; 3])
            .when("bc", NORMAL_VELOCITY)
            .help("3D hybrid FE–WB obstacle/wall: when non-zero, prescribes a translational velocity vector V = vn · (vn_dir / |vn_dir|) projected onto each surface element's local outward normal (V · n), preserving exact projected piston volume velocity across curved 3D cones/diaphragms. Leave [0, 0, 0] for uniform normal pulsation."),
    );
    v
}

fn example_titles() -> Vec<&'static str> {
    wbm::examples::all().into_iter().map(|e| e.title).collect()
}

/// Primary object of the wave based method model that the component builds.
fn wbm_object(kind: &str) -> &'static str {
    match kind {
        "ac_domain" => "WBM: acoustic fluid domain (Trefftz wave-function expansion)",
        "ac_obstacle" => "WBM: scattering obstacle (wave-function model of the surface)",
        "ac_wall" => "WBM: wall boundary condition (rigid, impedance or prescribed velocity)",
        "ac_source" => "WBM: point source (monopole wave function)",
        "ac_plane_wave" => "WBM: incident plane wave",
        "ac_mic" => "WBM: field point (pressure evaluation)",
        "ac_block" => "WBM: bounded convex subdomain (box, hexahedron or polygon cell)",
        "ac_baffle" => "WBM: rigid baffle plane (semi-unbounded subdomains, image sources)",
        "ac_level" => "WBM: extra unbounded level (multi-level wave function expansion)",
        _ => "WBM: wave function model",
    }
}

fn ac(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    desc: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[Dim::D2],
        icon,
        chrono: wbm_object(kind),
        description: desc,
        interfaces,
        params,
    }
}

/// Regions of an Acoustic Fluid Domain.
pub const REGION_UNBOUNDED: &str = "Unbounded (radiation / scattering)";
pub const REGION_CAVITY: &str = "Bounded (cavity)";
pub const REGION_FE: &str = "Unbounded with FE near field (3D, hybrid FE–WB)";
const REGIONS: &[&str] = &[REGION_UNBOUNDED, REGION_CAVITY, REGION_FE];
/// Regions with a truncation circle / sphere.
const UNBOUNDED: &[&str] = &[REGION_UNBOUNDED, REGION_FE];

/// Partitioning of the fluid between a 2D obstacle and the truncation circle.
pub const PARTITION_AUTO: &str = "Automatic (convex pieces)";
pub const PARTITION_SECTORS: &str = "Sectors around the obstacle (2D)";

/// Level structure of an unbounded domain with several obstacles.
pub const LEVELS_AUTO: &str = "Automatic";
pub const LEVELS_MULTI: &str = "One level per obstacle (multi-level WBM)";

crate::define_params! {
    pub struct AcDomainParams {
        adim: choice("Dimension", "Main", &["2D", "3D"], "2D"),
        region: choice("Region", "Main", REGIONS, REGION_UNBOUNDED)
            .help("Unbounded: free space around the obstacles. Unbounded with FE near field: 3D hybrid FE–WB model, the obstacles are meshed with finite elements inside a core box and coupled to the outgoing waves on the truncation sphere. Bounded: a cavity (Geometry Asset on the domain or wired Acoustic Blocks)."),
        center: vec3("Center", "Main", "m", [0.0; 3]).when("region", UNBOUNDED),
        radius: num("Truncation radius (0: automatic)", "Main", "m", 0.0)
            .when("region", UNBOUNDED)
            .help("circle / sphere around the obstacles; outgoing wave functions outside"),
        segments: int("Truncation circle segments (2D)", "Main", 24)
            .when("region", &[REGION_UNBOUNDED])
            .when("adim", &["2D"])
            .help("the fluid inside the truncation circle is partitioned into convex subdomains bounded by this many arcs"),
        partition: choice("Partition of the near field (2D)", "Main", &[PARTITION_AUTO, PARTITION_SECTORS], PARTITION_AUTO)
            .when("region", &[REGION_UNBOUNDED])
            .when("adim", &["2D"])
            .help("Automatic: ear clipping and merging into convex subdomains. Sectors: the partition of Bergen (2010) into one sector per obstacle edge (one convex obstacle containing the center)"),
        span: num("Largest sector angle", "Main", "deg", 30.0)
            .when("region", &[REGION_UNBOUNDED])
            .when("adim", &["2D"])
            .when("partition", &[PARTITION_SECTORS])
            .help("sectors spanning more are subdivided; also used for the sectors around each obstacle of a multi-level model"),
        levels: choice("Levels", "Main", &[LEVELS_AUTO, LEVELS_MULTI], LEVELS_AUTO)
            .when("region", &[REGION_UNBOUNDED])
            .help("Automatic: one truncation around all obstacles (3D spheres are always separate levels). One level per obstacle: every obstacle (and every Transparent Level) has its own truncation circle / sphere and outgoing expansion; the field between them is the superposition (multi-level WBM, no partitioning of the space in between)."),
        fe_core: vec3("FE core half extents", "FE near field", "m", [0.5, 0.5, 0.5])
            .when("region", &[REGION_FE])
            .help("half sizes of the voxel core box around the center that is meshed with finite elements"),
        fe_h: num("FE element size", "FE near field", "m", 0.05).when("region", &[REGION_FE]),
        fe_layers: int("Element layers to the truncation sphere", "FE near field", 4).when("region", &[REGION_FE]),
        c: num("Speed of sound", "Fluid", "m/s", 340.0),
        rho: num("Density", "Fluid", "kg/m³", 1.225),
        eta: num("Loss factor", "Fluid", "-", 0.0),
    }
}

crate::define_params! {
    pub struct AcBaffleParams {
        offset: num("Baffle position", "Main", "m", 0.0)
            .help("y (2D) or z (3D) coordinate of the baffle plane; the center of the Acoustic Fluid Domain lies on it"),
        opening: num("Slit width (0: closed baffle, 2D)", "Main", "m", 0.0)
            .help("a slit centered on the domain center connects the two sides; its width is the diameter of the truncation circle. The incident wave comes from the side it arrives from."),
    }
}

crate::define_params! {
    pub struct AcLevelParams {
        center: vec3("Center", "Geometry", "m", [1.0, 0.0, 0.0]),
        radius: num("Radius", "Geometry", "m", 0.4),
    }
}

crate::define_params! {
    pub struct AcMicParams {
        layout: choice("Microphones", "Main", MIC_LAYOUTS, "Single point")
            .help("one microphone, a typed list of points, equally spaced points on a line, or on a circular arc"),
        pos: vec3("Position", "Main", "m", [1.0, 0.0, 0.0]).when("layout", &["Single point"]),
        points: text("Points (x y z; x y z; …)", "Main", "1 0 0; 0 1 0; 0 0 1")
            .when("layout", &["Point list"])
            .help("x y z of each microphone, separated by semicolons or new lines"),
        start: vec3("Line start", "Main", "m", [1.0, 0.0, 0.0])
            .when("layout", &["Line array"])
            .help("3D coordinates (x, y, z) [m] of the first microphone in the evenly spaced linear array."),
        end: vec3("Line end", "Main", "m", [3.0, 0.0, 0.0])
            .when("layout", &["Line array"])
            .help("3D coordinates (x, y, z) [m] of the last microphone in the evenly spaced linear array."),
        center: vec3("Arc center", "Main", "m", [0.0, 0.0, 0.0])
            .when("layout", &["Arc array"])
            .help("3D center coordinates (x, y, z) [m] of the circular microphone arc array."),
        radius: num("Arc radius", "Main", "m", 2.0)
            .when("layout", &["Arc array"])
            .help("Radius [m] of the circular microphone arc measured from 'Arc center'."),
        normal: vec3("Arc plane normal", "Main", "-", [0.0, 0.0, 1.0])
            .when("layout", &["Arc array"])
            .help("the arc lies in the plane through the center with this normal; angle 0 is along the plane's first in-plane axis (x unless the normal is along x)"),
        a0: num("Start angle", "Main", "deg", 0.0)
            .when("layout", &["Arc array"])
            .help("Starting azimuth angle [deg] of the microphone arc measured from the arc plane's first in-plane reference axis."),
        a1: num("End angle", "Main", "deg", 180.0)
            .when("layout", &["Arc array"])
            .help("Ending azimuth angle [deg] of the circular microphone arc array."),
        count: int("Number of microphones", "Main", 7)
            .when("layout", &["Line array", "Arc array"])
            .help("Total number of evenly spaced field points generated along the line or circular arc array."),
    }
}

fn acoustic_defs() -> Vec<CompDef> {
    let dom = || vec![interface("domain", Domain::Acoustic, false, Side::Top)];
    // baffle has a walls interface for 2D baffle strips
    let dom_walls = || {
        vec![
            interface("domain", Domain::Acoustic, false, Side::Top),
            interface("walls", Domain::Acoustic, true, Side::Bottom),
        ]
    };
    vec![
        ac(
            "ac_domain",
            "Acoustic Fluid Domain",
            "≋",
            "Fluid region of a wave based acoustic model: unbounded (radiation / scattering; truncated by a circle or sphere with outgoing waves outside, optionally with a finite element near field around meshed obstacles) or bounded (a cavity defined by its bound Geometry Asset or wired Acoustic Blocks). Obstacles, walls, blocks, a baffle, sources, incident waves, CFD rotors (their 'acoustic' interface) and microphones are wired to its boundaries interface (or to projected face/edge interfaces for cavity walls); the Acoustics (WBM) analysis is wired there too.",
            vec![interface("boundaries", Domain::Acoustic, true, Side::Bottom)],
            AcDomainParams::param_defs(),
        ),
        ac(
            "ac_obstacle",
            "Acoustic Obstacle",
            "●",
            "A scatterer or radiator in the fluid whose shape comes from its bound Geometry Asset, with a boundary condition on its surface. Acoustic Walls wired to projected face/edge interfaces on its Geometry Asset override individual faces or edges. In a hybrid FE–WB domain obstacles (including boolean cut-outs) are meshed with finite elements.",
            dom(),
            {
                let mut p = vec![
                    num("truncation", "Level truncation radius (0: automatic)", "Geometry", "m", 0.0).help("multi-level model: radius of this obstacle's own truncation circle around its center (the fluid between obstacle and circle is partitioned into sectors)"),
                ];
                p.extend(bc_params("Boundary"));
                p
            },
        ),
        ac(
            "ac_wall",
            "Acoustic Wall",
            "▕",
            "Boundary condition on a part of a boundary: wire it to a projected Face/Line interface of an Acoustic Fluid Domain (cavity), Acoustic Obstacle or Acoustic Block, or to the walls interface of an Acoustic Baffle (for a 2D strip); parts without one are rigid (or take the obstacle's base condition).",
            dom(),
            {
                let mut p = vec![
                    num("s0", "Baffle strip start (2D)", "Baffle strip", "m", -0.5)
                        .help("x (2D) coordinate along the wired Acoustic Baffle where the strip begins"),
                    num("s1", "Baffle strip end (2D)", "Baffle strip", "m", 0.5)
                        .help("x (2D) coordinate along the wired Acoustic Baffle where the strip ends"),
                ];
                p.extend(bc_params("Main"));
                p
            },
        ),
        ac(
            "ac_block",
            "Acoustic Block",
            "▭",
            "Bounded cell of a cavity model whose geometry comes from its bound Geometry Asset (box, hexahedron, polygon outline, or multi-region partition). Touching blocks are coupled through matching faces (box faces are split where they only partly touch). Acoustic Walls wired to its projected face/edge interfaces set their boundary conditions; the others are rigid.",
            dom(),
            vec![],
        ),
        ac(
            "ac_baffle",
            "Acoustic Baffle",
            "▬",
            "Infinite rigid baffle plane (y = offset in 2D, z = offset in 3D) with the fluid above it: semi-unbounded domain, sources and incident waves are reflected (image method), obstacles stand on it, strips of it can vibrate (Acoustic Wall wired to its walls interface). With a slit width the baffle has an opening and the fluid below it is part of the model (diffraction through a slit, 2D).",
            dom_walls(),
            AcBaffleParams::param_defs(),
        ),
        ac(
            "ac_level",
            "Transparent Level",
            "◌",
            "Extra unbounded level of a multi-level model (2D): a disc of fluid with its own outgoing wave expansion that does not disturb the field. The field of the other levels must be unchanged by it (validation of the multi-level coupling).",
            dom(),
            AcLevelParams::param_defs(),
        ),
        ac("ac_source", "Acoustic Point Source", "◉", "Monopole point source (line source in 2D).", dom(), {
            let mut p = vec![
                vec3("pos", "Position", "Main", "m", [0.0; 3]).help(
                    "3D coordinates (x, y, z) [m] of the acoustic monopole point source (or 2D line source in x, y).",
                ),
                choice(
                    "skind",
                    "Strength given as",
                    "Main",
                    &["Amplitude (Pa at 1 m)", "Volume velocity (m³/s)"],
                    "Amplitude (Pa at 1 m)",
                ),
            ];
            p.extend(amp_params(
                    "Main",
                    "strength",
                    "Strength",
                    "-",
                    1.0,
                    ("s_src", "s_fn", "s_ch"),
                    None,
                    FnSpec::Sine { amp: 1.0, freq: 100.0, phase: 0.0, offset: 0.0 },
                    "Constant monopole source strength magnitude, interpreted as pressure amplitude at 1 m [Pa] or volume velocity [m³/s] according to 'Strength given as'.",
                    "Time-domain monopole source strength history Fourier-transformed over the WBM analysis window to drive each frequency.",
                ));
            p
        }),
        ac(
            "ac_plane_wave",
            "Incident Plane Wave",
            "⇉",
            "Plane wave incident on the obstacles (scattering problems).",
            dom(),
            {
                let mut p = vec![vec3("dir", "Direction", "Main", "-", [1.0, 0.0, 0.0])];
                p.extend(amp_params(
                    "Main",
                    "amp",
                    "Amplitude",
                    "Pa",
                    1.0,
                    ("a_src", "a_fn", "a_ch"),
                    None,
                    FnSpec::Sine { amp: 1.0, freq: 100.0, phase: 0.0, offset: 0.0 },
                    "Constant complex pressure amplitude [Pa] of the incident plane wave.",
                    "Time-domain incident plane-wave pressure history p(t) [Pa] Fourier-transformed over the WBM analysis window to drive each analysis frequency.",
                ));
                p
            },
        ),
        ac(
            "ac_mic",
            "Microphone",
            "🎤",
            "Field points where SPL is evaluated over the sweep: one point, a list of points, a line array or a circular arc array (one SPL spectrum per point).",
            dom(),
            AcMicParams::param_defs(),
        ),
    ]
}

/// The acoustic components wired to `comp`'s "model" interface, directly or through other acoustic
/// components (a wall wired to an obstacle, a block or a baffle), in creation order.
fn acoustic_comps<'a>(project: &'a Project, comp: &crate::model::Component) -> Vec<&'a crate::model::Component> {
    use std::collections::BTreeSet;
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut stack: Vec<u32> = vec![];
    for c in &project.connections {
        if c.a.comp == comp.id && c.a.interface == "model" {
            stack.push(c.b.comp);
        }
        if c.b.comp == comp.id && c.b.interface == "model" {
            stack.push(c.a.comp);
        }
    }
    while let Some(id) = stack.pop() {
        if id == comp.id || !project.comp(id).is_some_and(|c| is_acoustic(&c.kind)) || !seen.insert(id) {
            continue;
        }
        for c in &project.connections {
            if c.a.comp == id {
                stack.push(c.b.comp);
            }
            if c.b.comp == id {
                stack.push(c.a.comp);
            }
        }
    }
    seen.iter().filter_map(|id| project.comp(*id)).collect()
}

pub fn defs() -> Vec<CompDef> {
    let mut v = defs_main();
    v.extend(acoustic_defs());
    v
}

/// Domain-specific parameter help for WBM acoustics components.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("wbm_acoustics", "h") => {
            "Size of the finite elements in the FE region around the radiating body (hybrid FE–WB method); roughly six elements per wavelength are needed."
        }
        ("wbm_acoustics", "file") => "WBM model saved by the WBM application (JSON).",
        ("ac_domain", "adim") => "2D (cross-section, line sources, Hankel waves outside) or 3D acoustic model.",
        ("ac_domain", "region") => {
            "Unbounded: radiation / scattering in free space (truncation circle / sphere with outgoing waves outside). Unbounded with FE near field: 3D hybrid FE–WB model, the obstacles are meshed with finite elements inside a core box. Bounded: a rectangular (2D) or box (3D) cavity, or the wired Acoustic Blocks; walls are rigid unless an Acoustic Wall sets another condition."
        }
        ("ac_domain", "center") => {
            "Center of the truncation circle / sphere (on the baffle plane when an Acoustic Baffle is wired)."
        }
        ("ac_domain", "radius") => {
            "Truncation radius; 0 encloses all obstacles with a 20 % margin. A single circle / sphere at the center is used directly as the truncation boundary (exact). With a baffle slit the slit width sets the radius; a multi-level model uses the radius of every obstacle."
        }
        ("ac_domain", "partition") => {
            "2D: Automatic splits the fluid between the obstacles and the truncation circle into convex subdomains by ear clipping and merging. Sectors uses one sector per obstacle edge around the center (the obstacle must be convex and contain the center), as in Pluymers (2006)."
        }
        ("ac_domain", "span") => {
            "Sectors spanning a larger angle are subdivided (also for the sectors around each obstacle of a multi-level model)."
        }
        ("ac_domain", "levels") => {
            "Multi-level WBM: every obstacle (and Transparent Level) is its own level with a truncation circle / sphere and an outgoing expansion; the field between them is the superposition of all expansions, so far-apart obstacles need no common large region."
        }
        ("ac_domain", "fe_core") | ("ac_domain", "fe_h") | ("ac_domain", "fe_layers") => {
            "Hybrid FE–WB: the voxel core box (half extents) around the center is meshed with hexahedral elements of the given size, with this many element layers between the core box and the truncation sphere."
        }
        ("ac_domain", "c") => "Speed of sound of the fluid.",
        ("ac_domain", "rho") => "Density of the fluid.",
        ("ac_domain", "eta") => "Loss factor (complex speed of sound c·(1 + jη)).",
        ("ac_obstacle", "truncation") => {
            "Multi-level model: radius of the truncation circle around the obstacle's center; 0 uses 1.5 times the radius of the circle through its corners."
        }
        ("ac_obstacle", "bc") | ("ac_wall", "bc") => {
            "Surface condition: rigid (vn = 0), sound-soft (p = 0), impedance p = Z·vn, prescribed normal velocity (vibrating surface), or absorbing (Z = ρc)."
        }
        ("ac_obstacle", "z_rel") | ("ac_wall", "z_rel") => {
            "Resistance of the normal impedance as a multiple of the characteristic impedance ρc."
        }
        ("ac_obstacle", "z_im") | ("ac_wall", "z_im") => {
            "Reactance of the normal impedance as a multiple of ρc (0: purely resistive)."
        }
        ("ac_obstacle", "vn") | ("ac_wall", "vn") => {
            "Amplitude of the prescribed normal velocity (positive out of the fluid region's boundary into the fluid)."
        }
        ("ac_obstacle", "vn_dir") | ("ac_wall", "vn_dir") => {
            "3D hybrid FE–WB: optional translational vibration direction vector (normalized); each face projects V = vn · dir onto its local outward normal (0, 0, 0 uses uniform normal pulsation)."
        }
        ("ac_wall", "s0") | ("ac_wall", "s1") => {
            "Extent of the strip along the baffle (x coordinate in 2D); strips of one baffle must not overlap, the rest of the baffle is rigid."
        }
        ("ac_baffle", "offset") => "y (2D) or z (3D) coordinate of the rigid baffle plane; the fluid is above it.",
        ("ac_baffle", "opening") => {
            "2D: width of a slit centered on the domain center. The fluid on both sides is modelled; the incident wave exists on the side it arrives from."
        }
        ("ac_level", "center") | ("ac_level", "radius") => {
            "Disc of fluid with its own outgoing expansion that adds no scatterer: the field of the other levels must not change."
        }
        ("ac_source", "skind") => "Strength as the pressure amplitude at 1 m or as a volume velocity (m³/s).",
        ("ac_plane_wave", "dir") => "Propagation direction of the incident plane wave (normalized).",
        ("ac_plane_wave", "amp") => "Pressure amplitude of the incident wave.",
        ("ac_mic", "pos") => "Microphone position; SPL there is a result spectrum.",
        ("ac_mic", "layout") => {
            "How the microphone positions are given: one point, a typed list, a line array or a circular arc array. Each point gives its own SPL spectrum."
        }
        _ => return None,
    })
}

/// Long-form documentation notes for WBM acoustics components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        "wbm_acoustics" => Some(
            "An additional analysis that runs after the structural (transient) study. It uses the wave based method (WBM): see [[manual:Acoustics (WBM)]].",
        ),
        _ => None,
    }
}

fn defs_main() -> Vec<CompDef> {
    vec![CompDef {
        kind: "wbm_acoustics",
        name: "Acoustics (WBM)",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[Dim::D2],
        icon: "♫",
        chrono: "WBM: wave function model (Trefftz wave functions, hybrid FE–WB exterior)",
        description: "Steady-state acoustic analysis with the wave based method. Either computes the sound radiated by the connected rigid body from its simulated vibration (transient study), or runs a WBM acoustic model over a frequency sweep. A model built on the map whose Acoustic Fluid Domain has a CFD rotor wired to its boundaries interface is solved at the blade passing harmonics of the rotor instead (transient study): the rotor loads of the CFD run become equivalent point sources of every harmonic and the obstacles and baffle scatter them. Results: SPL at microphones and radiated power versus frequency (rotor tones: SPL per tone, the Ffowcs Williams–Hawkings level of the rotor alone for comparison, pressure fields per tone).",
        interfaces: vec![interface("body", Domain::Mech, false, Side::Left), interface("model", Domain::Acoustic, false, Side::Bottom)],
        params: vec![
            choice("mode", "Analysis", "Main", MODES, "Radiation of the connected body (rigid or FE solid)")
                .help("Select the WBM acoustic analysis mode: radiate a connected vibrating body, solve an acoustic model wired on the map, run a built-in WBM benchmark example, or load a JSON WBM model file."),
            ParamDef {
                key: "example",
                label: "WBM example",
                group: "Main",
                kind: ParamKind::DynChoice(example_titles),
                default: Value::Choice("Pulsating sphere (exact reference)".into()),
                help: "Built-in WBM acoustic benchmark or verification model (scattering, radiation, cavity, baffle, or hybrid FE-WB) to sweep over the analysis frequencies.",
                show: Some(("mode", &["WBM example model"])),
                show2: None,
                show_extra: Vec::new(),
            },
            file("file", "WBM model file", "Main", "WBM model", &["json"]).when("mode", &["WBM model file (JSON)"]),
            num("f_min", "Lowest frequency", "Frequencies", "Hz", 50.0).when("@study", TRANSIENT_STUDY).help("transient study: the acoustic frequencies are set here (the vibration and the acoustic excitations are Fourier transformed at them); other studies use the frequency sweep of the Run Setup. With a CFD rotor wired to the acoustic domain there is no sweep: the blade passing harmonics of the rotor inside the range from the lowest to the highest frequency are solved (one frequency each)."),
            num("f_max", "Highest frequency", "Frequencies", "Hz", 500.0).when("@study", TRANSIENT_STUDY).help("transient study: highest frequency; with a CFD rotor wired to the acoustic domain the highest rotor tone that is solved (the harmonics above it are left out, which also bounds the size of the wave based model)"),
            int("n_freq", "Number of frequencies", "Frequencies", 12).when("@study", TRANSIENT_STUDY).help("Number of frequency evaluation points between f_min and f_max for the WBM sweep in a transient study."),
            choice("spacing", "Spacing", "Frequencies", &["Linear", "Logarithmic"], "Linear").when("@study", TRANSIENT_STUDY).help("Distribution of frequency sweep points across [f_min, f_max] in a transient study (Linear or Logarithmic)."),
            num("t_from", "Fourier transform from", "Frequencies", "s", 0.0).when("@study", TRANSIENT_STUDY).help("only the part of the transient run after this time is Fourier transformed (skip start-up transients); the window then spans to the end of the run"),
            choice("window", "Fourier window", "Frequencies", WINDOWS, "Rectangular").when("@study", TRANSIENT_STUDY).help("Rectangular: plain transform of the window. Hann: tapered (less leakage between frequencies for non-periodic signals), amplitude corrected"),
            num("n_trunc", "Truncation factor N", "Solver", "-", 1.5).help("number of wave functions per wavelength (WBM truncation rule)"),
            text("mics", "Microphones (x y z; x y z; …)", "Microphones", "1 0 0; 0 0 1").help("Semicolon-separated 3D microphone evaluation coordinates 'x y z' [m] where SPL spectra are computed (used when not defined by ac_mic components)."),
            num("c", "Speed of sound", "Fluid", "m/s", 343.0).when("mode", &["Radiation of the connected body (rigid or FE solid)"]).help("Acoustic speed of sound c in the fluid surrounding the radiating body [m/s] (~343 m/s in air at 20 °C)."),
            num("rho", "Fluid density", "Fluid", "kg/m³", 1.21).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            num("h", "FE element size around the body", "Radiator", "m", 0.03).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            int("patches", "Surface patches per direction", "Radiator", 4).when("mode", &["Radiation of the connected body (rigid or FE solid)"]).help("Number of surface subdivisions per axis on the radiating body used to assign spatially varying normal velocities (v + omega x r) · n."),
            boolean("store_fields", "Store pressure fields", "Fields", true).help("store the full pressure field at every analysis frequency for the 3D field viewer (Results → Fields)"),
            int("field_res", "Cut-plane resolution", "Fields", 80).when("store_fields", &["true"]).help("Grid points per side of each cut plane through the model (3 orthogonal planes in 3D, the model plane in 2D)."),
        ],
    }]
}

/// Complex field values where JSON `null` (a NaN when saved) reads back as NaN.
fn nan_pairs32<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vec<[f32; 2]>>, D::Error> {
    let v: Vec<Vec<[Option<f32>; 2]>> = serde::Deserialize::deserialize(d)?;
    Ok(v.into_iter().map(|f| f.into_iter().map(|p| [p[0].unwrap_or(f32::NAN), p[1].unwrap_or(f32::NAN)]).collect()).collect())
}

/// A complex field (e.g. acoustic pressure) on cut planes and boundary surfaces at a set of
/// frequencies, for the 3D field viewer. Generic: any analysis can produce one.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FieldResult {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub freqs: Vec<f64>,
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    /// per triangle: 0 cut plane, 1 boundary surface
    pub kinds: Vec<u8>,
    /// outlines of the geometry
    pub lines: Vec<[[f32; 3]; 2]>,
    /// probes / sources
    pub points: Vec<[f32; 3]>,
    /// values[frequency][vertex] = (Re, Im); NaN outside the domain
    #[serde(deserialize_with = "nan_pairs32")]
    pub values: Vec<Vec<[f32; 2]>>,
    /// evaluator of the field at new points (new slices); kept in memory only
    #[serde(skip)]
    pub eval: FieldEval,
}

/// Evaluates a field at arbitrary points from the solutions of its sweep (one per frequency
/// of `FieldResult::freqs`). Only results computed in this session have one: results opened
/// from a file show their stored cut planes.
#[derive(Clone, Default)]
pub struct FieldEval(Option<Arc<Vec<wbm::solver::Solution>>>);

impl std::fmt::Debug for FieldEval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FieldEval({} solutions)", self.0.as_ref().map(|s| s.len()).unwrap_or(0))
    }
}

impl FieldEval {
    pub fn available(&self) -> bool {
        self.0.is_some()
    }

    /// Accesses the stored in-memory WBM solutions (aligned with `FieldResult::freqs`).
    pub fn solutions(&self) -> Option<&[wbm::solver::Solution]> {
        self.0.as_deref().map(Vec::as_slice)
    }

    /// Field values (Re, Im) at `pts` for frequency index `k`; NaN outside the fluid or at
    /// singular points of the wave functions.
    pub fn eval(&self, k: usize, pts: &[[f64; 3]]) -> Vec<[f32; 2]> {
        let Some(sol) = self.0.as_ref().and_then(|s| s.get(k)) else { return vec![[f32::NAN; 2]; pts.len()] };
        let g = FieldGeo {
            verts: pts.iter().map(|p| v3a(*p)).collect(),
            src: pts.iter().map(|_| FSrc::Fluid).collect(),
            tris: vec![],
            kinds: vec![],
            lines: vec![],
            points: vec![],
        };
        field_values(sol, &g)
    }
}

/// Evaluates the far-field azimuthal directivity pattern (`SPL` at 1 m reference distance [dB re 20 µPa]
/// versus angle $\theta \in [0^\circ, 360^\circ]$ in the horizontal XY plane) of one exterior WBM solution.
/// Returns `None` for interior/bounded problems without an exterior far-field expansion.
pub fn directivity_curve(sol: &wbm::solver::Solution, comp: &str, freq_hz: f64, n_angles: usize) -> Option<Curve> {
    let n = n_angles.max(8);
    let mut angles = Vec::with_capacity(n + 1);
    let mut spl_db = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let deg = 360.0 * (i as f64) / (n as f64);
        let rad = deg.to_radians();
        let f = sol.far_field(wbm::geom::V3::new(rad.cos(), rad.sin(), 0.0))?;
        angles.push(deg);
        spl_db.push(wbm::solver::spl(f));
    }
    Some(Curve {
        comp: comp.to_string(),
        name: format!("directivity pattern ({} Hz)", crate::model::fmt_num(freq_hz)),
        x_name: "angle".into(),
        x_unit: "deg".into(),
        unit: "dB".into(),
        x: angles,
        y: spl_db,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    })
}

impl FieldResult {
    /// Computes far-field directivity curves (`SPL` [dB] vs angle [deg] at 1 m) for every frequency
    /// whose in-memory WBM solution has an exterior far-field expansion.
    pub fn directivity_curves(&self) -> Vec<Curve> {
        let Some(sols) = self.eval.solutions() else {
            return Vec::new();
        };
        sols.iter()
            .zip(&self.freqs)
            .filter_map(|(sol, &f)| directivity_curve(sol, &self.comp, f, 72))
            .collect()
    }
}

enum FSrc {
    Fluid,
    Sub(usize),
    Fe(usize),
}

struct FieldGeo {
    verts: Vec<wbm::geom::V3>,
    src: Vec<FSrc>,
    tris: Vec<[u32; 3]>,
    kinds: Vec<u8>,
    lines: Vec<[[f32; 3]; 2]>,
    points: Vec<[f32; 3]>,
}

fn v3a(a: [f64; 3]) -> wbm::geom::V3 {
    wbm::geom::V3::from_arr(a)
}
fn f3(v: wbm::geom::V3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// Cut planes (through the model center) and boundary surfaces of a prepared WBM model.
fn field_geometry(prep: &wbm::model::Prepared, n: usize) -> FieldGeo {
    let mut g = FieldGeo { verts: vec![], src: vec![], tris: vec![], kinds: vec![], lines: vec![], points: vec![] };
    let dim3 = prep.is_3d();
    let bb = prep.extent();
    let view = &prep.model.defaults.view;
    let (mut lo, mut hi) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
    if dim3 && view.len() == 6 {
        lo = [view[0], view[1], view[2]];
        hi = [view[3], view[4], view[5]];
    } else if !dim3 && view.len() == 4 {
        lo = [view[0], view[1], 0.0];
        hi = [view[2], view[3], 0.0];
    }
    if !(lo[0] < hi[0]) {
        lo = [-1.0, -1.0, if dim3 { -1.0 } else { 0.0 }];
        hi = [1.0, 1.0, if dim3 { 1.0 } else { 0.0 }];
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let n = n.clamp(4, 200);
    let axes: &[usize] = if dim3 { &[0, 1, 2] } else { &[2] };
    for &ax in axes {
        let (a, b) = ((ax + 1) % 3, (ax + 2) % 3);
        let base = g.verts.len() as u32;
        for j in 0..=n {
            for i in 0..=n {
                let mut p = c;
                p[ax] = c[ax];
                // a tiny irrational offset keeps grid points off wave-function centers (r = 0)
                p[a] = lo[a] + (hi[a] - lo[a]) * (i as f64 + 0.000_731) / (n as f64 + 0.001_462);
                p[b] = lo[b] + (hi[b] - lo[b]) * (j as f64 + 0.000_587) / (n as f64 + 0.001_174);
                g.verts.push(v3a(p));
                g.src.push(FSrc::Fluid);
            }
        }
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let k = base + j * (n as u32 + 1) + i;
                g.tris.push([k, k + 1, k + n as u32 + 2]);
                g.tris.push([k, k + n as u32 + 2, k + n as u32 + 1]);
                g.kinds.extend([0, 0]);
            }
        }
    }
    for f in &prep.faces {
        if f.bc == Bc::Interface {
            continue;
        }
        for strip in f.geom.outline() {
            for w in strip.windows(2) {
                g.lines.push([f3(w[0]), f3(w[1])]);
            }
        }
        if dim3 {
            let d = f.geom.diameter();
            let k = ((d / 0.04).ceil() as usize).clamp(2, 24);
            for t in f.geom.triangles(k) {
                let base = g.verts.len() as u32;
                for p in t {
                    g.verts.push(p);
                    g.src.push(FSrc::Sub(f.owner));
                }
                g.tris.push([base, base + 1, base + 2]);
                g.kinds.push(1);
            }
        }
    }
    if let Some(mesh) = &prep.fe {
        for bf in &mesh.bfaces {
            let base = g.verts.len() as u32;
            for k in 0..4 {
                g.verts.push(mesh.nodes[bf.nodes[k]]);
                g.src.push(FSrc::Fe(bf.elem));
            }
            g.tris.push([base, base + 1, base + 2]);
            g.tris.push([base, base + 2, base + 3]);
            g.kinds.extend([1, 1]);
        }
    }
    for p in &prep.model.probes {
        g.points.push([p[0] as f32, p[1] as f32, p[2] as f32]);
    }
    // the hundreds of equivalent sources of a CFD rotor would hide the field: only a handful of sources are marked
    if prep.model.sources.len() <= 64 {
        for s in &prep.model.sources {
            g.points.push([s.pos[0] as f32, s.pos[1] as f32, s.pos[2] as f32]);
        }
    }
    g
}

thread_local! {
    static SUPPRESS_PANIC_PRINT: Cell<usize> = const { Cell::new(0) };
}

/// Suppresses default stderr panic printing on the current thread while catching expected
/// singularities during `catch_unwind`, without mutating global panic hooks concurrently.
struct PanicPrintSuppressGuard;

impl PanicPrintSuppressGuard {
    fn enter() -> Self {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                if !SUPPRESS_PANIC_PRINT.with(|c| c.get() > 0) {
                    prev(info);
                }
            }));
        });
        SUPPRESS_PANIC_PRINT.with(|c| c.set(c.get() + 1));
        Self
    }
}

impl Drop for PanicPrintSuppressGuard {
    fn drop(&mut self) {
        SUPPRESS_PANIC_PRINT.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// Field values at the geometry's vertices; points where the evaluation fails (singular
/// points of the wave functions) are NaN.
fn field_values(sol: &wbm::solver::Solution, g: &FieldGeo) -> Vec<[f32; 2]> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let _quiet = PanicPrintSuppressGuard::enter();
    catch_unwind(AssertUnwindSafe(|| field_values_unchecked(sol, g))).unwrap_or_else(|_| {
        // retry point by point
        let one = |i: usize| -> [f32; 2] {
            catch_unwind(AssertUnwindSafe(|| {
                let p = match g.src[i] {
                    FSrc::Fluid => sol.eval(g.verts[i]).map(|f| f.p),
                    FSrc::Sub(o) => Some(sol.eval_in(o, g.verts[i]).p),
                    FSrc::Fe(e) => sol.prep.fe.as_ref().map(|m| m.interpolate_at(&sol.fe_values, e, g.verts[i]).0),
                };
                p.map(|p| [p.re as f32, p.im as f32]).unwrap_or([f32::NAN; 2])
            }))
            .unwrap_or([f32::NAN; 2])
        };
        (0..g.verts.len()).map(one).collect()
    })
}

fn field_values_unchecked(sol: &wbm::solver::Solution, g: &FieldGeo) -> Vec<[f32; 2]> {
    let fluid: Vec<usize> = (0..g.verts.len()).filter(|i| matches!(g.src[*i], FSrc::Fluid)).collect();
    let pts: Vec<wbm::geom::V3> = fluid.iter().map(|i| g.verts[*i]).collect();
    let ev = if wbm::sparse::active_parallel_solves() > 1 {
        pts.iter().map(|p| sol.eval(*p)).collect()
    } else {
        sol.eval_many(&pts)
    };
    let mut out = vec![[f32::NAN; 2]; g.verts.len()];
    for (k, i) in fluid.iter().enumerate() {
        if let Some(fp) = &ev[k] {
            out[*i] = [fp.p.re as f32, fp.p.im as f32];
        }
    }
    for (i, s) in g.src.iter().enumerate() {
        let p = match s {
            FSrc::Fluid => continue,
            FSrc::Sub(o) => sol.eval_in(*o, g.verts[i]).p,
            FSrc::Fe(e) => match &sol.prep.fe {
                Some(m) => m.interpolate_at(&sol.fe_values, *e, g.verts[i]).0,
                None => continue,
            },
        };
        out[i] = [p.re as f32, p.im as f32];
    }
    out
}

thread_local! {
    /// Notes of the last analysis on this thread (patches lost in the hybrid FE mesh), drained by [`take_notes`].
    static NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Takes the notes that the last WBM analysis on this thread left for the run log.
pub fn take_notes() -> Vec<String> {
    NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()))
}

/// Notes the vibrating patches that the hybrid FE mesh of `prep` could not resolve.
fn note_lost_patches(prep: &wbm::model::Prepared) {
    if let Some(fe) = prep.fe.as_ref()
        && !fe.lost_patches.is_empty()
    {
        let msg = format!(
            "{} vibrating surface patch{} ('{}') {} thinner or smaller than the FE element size h = {:.4} m and \
             radiate{} nothing; the neighbouring patches take their place. Reduce the near-field element size \
             'fe_h' to include {}",
            fe.lost_patches.len(),
            if fe.lost_patches.len() > 1 { "es" } else { "" },
            fe.lost_patches.join("', '"),
            if fe.lost_patches.len() > 1 { "are" } else { "is" },
            fe.cell[0],
            if fe.lost_patches.len() > 1 { "" } else { "s" },
            if fe.lost_patches.len() > 1 { "them" } else { "it" },
        );
        NOTES.with(|n| n.borrow_mut().push(msg));
    }
}

/// One frequency-domain result curve.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Spectrum {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub freq: Vec<f64>,
    pub data: Vec<f64>,
}

fn param(c: &crate::model::Component, project: &Project, case: usize, key: &str) -> f64 {
    let p = P { comp: c, project, case };
    p.num(key).unwrap_or(0.0)
}

/// Frequencies of an Acoustics (WBM) analysis component: its own range in a transient study,
/// otherwise the frequency sweep of the study (in a frequency-domain study the acoustic analysis
/// always runs at exactly the frequencies of the structural response).
pub fn analysis_freqs(project: &Project, case: usize, comp: u32) -> Vec<f64> {
    project.comp(comp).map(|c| freqs(c, project, case)).unwrap_or_default()
}

/// Warning when the output samples `time` of a transient run (the window of the Fourier transform: from
/// `t_from`) are too far apart for the highest analysis frequency of the Acoustics (WBM) analysis `comp`:
/// the Fourier coefficients of the sampled vibration and excitation signals alias when the output
/// interval is longer than 1/(2·f_max). None when the sampling is sufficient (or the analysis does not
/// transform the output, as with CFD rotor tones).
pub fn sampling_warning(project: &Project, case: usize, comp: u32, time: &[f64]) -> Option<String> {
    let c = project.comp(comp)?;
    if project.study.kind != crate::model::StudyKind::Transient || solves_rotor_tones(project, comp) {
        return None;
    }
    let f_max = freqs(c, project, case).into_iter().fold(0.0, f64::max);
    let t_from = Fourier::of(project, case, comp).t_from;
    let w: Vec<f64> = time.iter().copied().filter(|t| *t >= t_from - 1e-12).collect();
    let dt = w.windows(2).map(|p| p[1] - p[0]).fold(0.0, f64::max);
    (f_max > 0.0 && dt > 0.5 / f_max * (1.0 + 1e-9)).then(|| {
        format!(
            "{}: the output interval of {:.4} s samples at {:.1} Hz, below the Nyquist rate 2·f_max = {:.1} Hz of the highest acoustic frequency ({:.1} Hz): the Fourier transformed vibration and excitations alias; set the output interval to at most {:.4} s (or lower the highest frequency)",
            c.name,
            dt,
            1.0 / dt,
            2.0 * f_max,
            f_max,
            0.5 / f_max
        )
    })
}

/// Whether the Acoustics (WBM) analysis `comp` solves the tones of CFD rotors wired to its acoustic domain (at the
/// harmonics of the blade passing frequency inside its frequency range, once the speed is known) instead of a sweep.
pub fn solves_rotor_tones(project: &Project, comp: u32) -> bool {
    project.comp(comp).is_some_and(|c| {
        c.kind == "wbm_acoustics"
            && matches!(c.params.get("mode"), Some(Value::Choice(m)) if m == "Acoustic model built on the map")
            && !rotor_comps(project, c).is_empty()
    })
}

fn freqs(c: &crate::model::Component, project: &Project, case: usize) -> Vec<f64> {
    let st = &project.study;
    if st.kind != crate::model::StudyKind::Transient {
        return crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    }
    let (a, b) = (param(c, project, case, "f_min").max(1e-3), param(c, project, case, "f_max"));
    let n = (param(c, project, case, "n_freq") as usize).clamp(1, 400);
    let log = P { comp: c, project, case }.choice("spacing") == "Logarithmic";
    (0..n)
        .map(|i| {
            let s = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
            if log { a * (b / a).powf(s) } else { a + (b - a) * s }
        })
        .collect()
}

/// Layouts of a Microphone component.
pub const MIC_LAYOUTS: &[&str] = &["Single point", "Point list", "Line array", "Arc array"];

/// Microphone positions of a Microphone component (all its points).
pub fn mic_points(q: &P) -> Result<Vec<[f64; 3]>, String> {
    let mp = AcMicParams::try_read(q)?;
    let n = mp.count.max(1) as usize;
    let lerp = |k: usize| if n > 1 { k as f64 / (n - 1) as f64 } else { 0.5 };
    Ok(match mp.layout.as_str() {
        "Point list" => {
            let v = mics(&mp.points.replace('\n', ";"));
            if v.is_empty() {
                return Err(format!("{}: no microphone points (x y z; x y z; …)", q.comp.name));
            }
            v
        }
        "Line array" => {
            let (a, b) = (mp.start, mp.end);
            (0..n)
                .map(|k| {
                    let s = lerp(k);
                    [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])]
                })
                .collect()
        }
        "Arc array" => {
            let (c, r) = (mp.center, mp.radius);
            let nv = mp.normal;
            let l = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
            if l < 1e-12 {
                return Err(format!("{}: the arc plane normal is zero", q.comp.name));
            }
            let nz = [nv[0] / l, nv[1] / l, nv[2] / l];
            // in-plane axes: e1 from x (or y if the normal is along x), e2 = n × e1
            let h = if nz[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let d = h[0] * nz[0] + h[1] * nz[1] + h[2] * nz[2];
            let e1 = [h[0] - d * nz[0], h[1] - d * nz[1], h[2] - d * nz[2]];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            let e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
            let e2 = [nz[1] * e1[2] - nz[2] * e1[1], nz[2] * e1[0] - nz[0] * e1[2], nz[0] * e1[1] - nz[1] * e1[0]];
            let (a0, a1) = (mp.a0.to_radians(), mp.a1.to_radians());
            (0..n)
                .map(|k| {
                    let t = a0 + lerp(k) * (a1 - a0);
                    let (co, si) = (t.cos(), t.sin());
                    [
                        c[0] + r * (co * e1[0] + si * e2[0]),
                        c[1] + r * (co * e1[1] + si * e2[1]),
                        c[2] + r * (co * e1[2] + si * e2[2]),
                    ]
                })
                .collect()
        }
        _ => vec![mp.pos],
    })
}

fn mics(t: &str) -> Vec<[f64; 3]> {
    t.split(';')
        .filter_map(|s| {
            let v: Vec<f64> = s
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .filter_map(|x| x.parse().ok())
                .collect();
            if v.len() >= 3 {
                Some([v[0], v[1], v[2]])
            } else if v.len() == 2 {
                Some([v[0], v[1], 0.0])
            } else {
                None
            }
        })
        .collect()
}

/// Per-frequency results of a sweep: SPL per microphone [mic][freq], radiated power, and the
/// field values at the picked frequencies.
struct SweepOut {
    spl: Vec<Vec<f64>>,
    power: Vec<f64>,
    fields: Vec<(f64, Vec<[f32; 2]>)>,
    /// solutions at the picked frequencies (in frequency order), for evaluating new slices
    sols: Vec<wbm::solver::Solution>,
}

impl SweepOut {
    /// The field result of a sweep on geometry `g`.
    fn field(&mut self, g: &FieldGeo, comp: &str, name: &str) -> FieldResult {
        let mut fr = FieldResult {
            comp: comp.into(),
            name: name.into(),
            unit: "Pa".into(),
            verts: g.verts.iter().map(|v| f3(*v)).collect(),
            tris: g.tris.clone(),
            kinds: g.kinds.clone(),
            lines: g.lines.clone(),
            points: g.points.clone(),
            ..Default::default()
        };
        for (f, v) in std::mem::take(&mut self.fields) {
            fr.freqs.push(f);
            fr.values.push(v);
        }
        let sols = std::mem::take(&mut self.sols);
        if sols.len() == fr.freqs.len() {
            fr.eval = FieldEval(Some(Arc::new(sols)));
        }
        fr
    }
}

/// Estimates peak per-frequency working-set bytes `(n_fe_nodes, n_wb_dofs, est_bytes)` for a prepared model.
fn est_solve_bytes(prep: &wbm::model::Prepared, f_max: f64, n_trunc: f64) -> (usize, usize, f64) {
    let k = C64::new(2.0 * std::f64::consts::PI * f_max.max(1e-3), 0.0) / prep.model.fluid.c_complex();
    let n_wb = wbm::solver::build_sets(prep, k, &wbm::solver::Settings::new(f_max.max(1e-3), n_trunc))
        .map(|sets| sets.iter().map(|w| w.len()).sum())
        .unwrap_or(0);
    // Streamed face assembly + in-place equilibration keep dense WB working memory ~3 * n_wb^2 * 16 B.
    let wb_bytes = 3.0 * 16.0 * (n_wb as f64).powi(2);
    if let Some(mesh) = &prep.fe {
        let nfe = mesh.nodes.len();
        let m = n_wb + 1;
        // Bounded column-batched RHS buffers (<= 64 MiB combined) + triplet buffer + CSC storage.
        let rhs_bytes = wbm::solver::fe_rhs_working_bytes(nfe, m) as f64;
        let trip_bytes = (mesh.elems.len() as f64) * 64.0 * 32.0;
        let csc_bytes = (nfe as f64) * 26.0 * 24.0;
        // 3D sparse factorization fill-in scales ~O(N^(4/3)); faer LU needs roughly 2x symmetric LDL^T.
        let fill_coeff = match wbm::sparse::Backend::current() {
            wbm::sparse::Backend::Faer => 440.0,
            _ => 240.0,
        };
        let fill_bytes = fill_coeff * (nfe as f64).powf(4.0 / 3.0);
        (nfe, n_wb, wb_bytes + rhs_bytes + trip_bytes + csc_bytes + fill_bytes)
    } else {
        (0, n_wb, wb_bytes)
    }
}

fn fmt_wbm_rss() -> String {
    match wbm::sparse::process_footprint_bytes() {
        Some(b) => format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)),
        None => "n/a".into(),
    }
}

/// Solves a prepared model at every frequency. Frequencies are solved in parallel when memory allows,
/// or sequentially (`chunk = 1`) for heavy 3D hybrid FE-WB models on memory-constrained hosts so sparse
/// factorizations do not multiply RAM usage or oversubscribe cores.
fn solve_freqs(
    fs: &[f64],
    n_trunc: f64,
    mics: &[[f64; 3]],
    geo: Option<&FieldGeo>,
    picks: &[usize],
    prep_at: &(dyn Fn(usize) -> Arc<wbm::model::Prepared> + Sync),
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<SweepOut, String> {
    use rayon::prelude::*;
    if fs.is_empty() {
        return Ok(SweepOut { spl: vec![vec![]; mics.len()], power: vec![], fields: vec![], sols: vec![] });
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(STOPPED.to_string());
    }

    let timing = std::env::var("WBM_TIMING").is_ok();
    let prep0 = prep_at(0);
    let f_max = fs.iter().copied().fold(0.0_f64, f64::max);
    let (nfe, n_wb, est_bytes) = est_solve_bytes(&prep0, f_max, n_trunc);
    let host = crate::preflight::host_capabilities();
    let max_env_gb = std::env::var("OMP_WBM_MAX_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .or_else(|| {
            let cfg_gb = crate::exec::hardware_settings().wbm_max_gb;
            (cfg_gb > 0.0 && cfg_gb.is_finite()).then_some(cfg_gb)
        });
    let hard_limit_bytes = if let Some(gb) = max_env_gb {
        gb * 1e9
    } else if host.total_ram_bytes > 0 {
        (host.total_ram_bytes as f64) * 0.92
    } else {
        memory_limit_gb() * 1e9
    };
    if nfe > 0 && est_bytes > hard_limit_bytes {
        return Err(format!(
            "the 3D hybrid FE-WB model ({nfe} FE nodes) needs about {:.2} GB per frequency solve, exceeding the {:.2} GB safety limit: coarsen FE element size `h`, reduce radial layers, or raise the limit with OMP_WBM_MAX_GB",
            est_bytes / 1e9,
            hard_limit_bytes / 1e9
        ));
    }

    let cpu_budget = thread_budget().min(rayon::current_num_threads()).max(1);
    let avail_bytes =
        (host.available_ram_bytes as f64).max((host.total_ram_bytes as f64) * 0.25).max(512.0 * 1024.0 * 1024.0);
    let ram_chunk = ((avail_bytes * 0.50) / est_bytes.max(1024.0 * 1024.0)).floor().max(1.0) as usize;
    let mut chunk = if prep0.fe.is_some() {
        // Force sequential frequencies when FE-WB is large on <=24 GB available RAM or 2 solves > available RAM
        // so sparse symbolic ordering is computed once and fill-in RAM is never multiplied.
        if (nfe >= 12_000 && host.available_ram_bytes < 24 * 1024 * 1024 * 1024) || (2.0 * est_bytes > avail_bytes) {
            1
        } else {
            let fe_cap = if nfe >= 8_000 { 2 } else { 4 };
            cpu_budget.min(ram_chunk).min(fe_cap).max(1)
        }
    } else {
        cpu_budget.min(ram_chunk).max(1)
    };
    chunk = chunk.min(fs.len()).max(1);
    if timing {
        eprintln!(
            "wbm sweep start: nf = {}, nfe = {nfe}, n_wb = {n_wb}, est = {:.1} MB, avail = {:.1} MB, chunk = {chunk}, rhs_batch = {} cols, rss = {}",
            fs.len(),
            est_bytes / (1024.0 * 1024.0),
            avail_bytes / (1024.0 * 1024.0),
            wbm::solver::fe_rhs_batch_cols(nfe, n_wb + 1),
            fmt_wbm_rss()
        );
    }

    let one = |i: usize| -> Result<(Vec<f64>, f64, Option<(Vec<[f32; 2]>, wbm::solver::Solution)>), String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let _quiet = PanicPrintSuppressGuard::enter();
        let sol = wbm::solver::solve_cancellable(
            if i == 0 { prep0.clone() } else { prep_at(i) },
            &wbm::solver::Settings::new(fs[i], n_trunc),
            cancel,
        )?;
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let fv = match geo {
            Some(g) if picks.contains(&i) => Some(field_values(&sol, g)),
            _ => None,
        };
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        // singular points (wave-function centers) give NaN instead of aborting the sweep
        let spl = mics
            .iter()
            .map(|m| {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    sol.eval(wbm::geom::V3::from_arr(*m)).map(|fp| fp.p)
                })) {
                    Ok(Some(p)) => wbm::solver::spl(p),
                    _ => f64::NAN,
                }
            })
            .collect();
        let pw = sol.radiated_power().unwrap_or(f64::NAN);
        Ok((spl, pw, fv.map(|v| (v, sol))))
    };

    // the frequencies of a chunk are factorized at the same time: share the cores of the native sparse solver
    let _share = wbm::sparse::parallel_solves(chunk);
    let mut out = SweepOut { spl: vec![vec![]; mics.len()], power: vec![], fields: vec![], sols: vec![] };
    let mut err = None;
    for c0 in (0..fs.len()).step_by(chunk) {
        if cancel.load(Ordering::Relaxed) {
            err = Some(STOPPED.to_string());
            break;
        }
        let c1 = (c0 + chunk).min(fs.len());
        let res: Vec<_> = if chunk == 1 {
            run_with_budget(|| (c0..c1).map(|i| (i, one(i))).collect())
        } else {
            run_with_budget(|| (c0..c1).into_par_iter().map(|i| (i, one(i))).collect())
        };
        for (i, r) in res {
            match r {
                Ok((spl, pw, fv)) => {
                    for (k, v) in spl.into_iter().enumerate() {
                        out.spl[k].push(v);
                    }
                    out.power.push(pw);
                    if let Some((v, sol)) = fv {
                        out.fields.push((fs[i], v));
                        out.sols.push(sol);
                    }
                }
                Err(e) => err = err.or(Some(e)),
            }
        }
        if timing {
            eprintln!("wbm sweep chunk [{c0}..{c1}/{}] done (rss = {})", fs.len(), fmt_wbm_rss());
        }
        if err.is_some() {
            break;
        }
        progress(c1 as f32 / fs.len() as f32);
    }
    // Release cached FE symbolic factorizations immediately once the sweep finishes so retained
    // FieldEval solutions hold only geometry/coefficients/FE nodal pressures for plots & slices.
    prep0.fe_cache.clear();
    for sol in &out.sols {
        sol.prep.fe_cache.clear();
    }
    if timing {
        eprintln!("wbm sweep done (fe_cache cleared, rss = {})", fmt_wbm_rss());
    }
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Solves the model over the sweep: `models` holds one model for every frequency, or a single
/// model used at all of them (constant excitations). With `store`, the pressure field is kept at
/// every frequency (cut planes of `res` points per side).
/// Reference baffle-plane radiation power $\frac{1}{2}\rho c \int_{\Gamma_v} |\tilde{v}_n|^2\,dS$ [W]
/// over all vibrating (`Bc::Velocity`) faces of a prepared WBM model (complex peak amplitude convention),
/// used to compute radiation efficiency $\sigma_{\text{rad}} = W_{\text{rad}} / (\rho c S \langle v_n^2 \rangle)$.
fn velocity_ref_power(prep: &wbm::model::Prepared) -> Option<f64> {
    let rho_c = prep.model.fluid.rho * prep.model.fluid.c;
    if !(rho_c > 0.0 && rho_c.is_finite()) {
        return None;
    }
    let mut vn2_s = 0.0;
    for face in &prep.faces {
        if let Bc::Velocity { vn } = face.bc {
            let vn2 = vn.norm_sqr();
            if vn2 > 0.0 {
                let area: f64 = face.geom.quadrature(0.0, 2.0).iter().map(|qp| qp.w).sum();
                vn2_s += vn2 * area;
            }
        }
    }
    let pref = 0.5 * rho_c * vn2_s;
    (pref > 1e-30).then_some(pref)
}

fn sweep(
    models: &[Model],
    fs: &[f64],
    n_trunc: f64,
    mics: &[[f64; 3]],
    comp: &str,
    store: bool,
    res: usize,
    field: &mut Option<FieldResult>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<Spectrum>, String> {
    let mut preps = Vec::with_capacity(models.len());
    if models.len() > 1 && models[0].fe.is_some() && models[0].subdomains.is_empty() {
        // Hybrid FE–WB frequency sweep: mesh the 3D FE region once on models[0] and share both
        // the mesh and symbolic SolverCache across all frequencies via Prepared::with_patches.
        // Only the sources, the incident waves and the FE patch conditions are taken from the other
        // models: anything else that would change with frequency must be copied here as well.
        if cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.to_string());
        }
        let p0 = Arc::new(models[0].prepare()?);
        note_lost_patches(&p0);
        preps.push(p0.clone());
        for m in &models[1..] {
            if cancel.load(Ordering::Relaxed) {
                return Err(STOPPED.to_string());
            }
            let patches = m.fe.as_ref().map(|fe| fe.patches.as_slice()).unwrap_or(&[]);
            let mut pi = p0.with_patches(patches);
            pi.model.sources = m.sources.clone();
            pi.model.incident = m.incident.clone();
            preps.push(Arc::new(pi));
        }
    } else {
        for m in models {
            if cancel.load(Ordering::Relaxed) {
                return Err(STOPPED.to_string());
            }
            preps.push(Arc::new(m.prepare()?));
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(STOPPED.to_string());
    }
    let picks: Vec<usize> = if store { (0..fs.len()).collect() } else { vec![] };
    let geo = (!picks.is_empty()).then(|| field_geometry(&preps[0], res));
    let mut r = solve_freqs(
        fs,
        n_trunc,
        mics,
        geo.as_ref(),
        &picks,
        &|i| preps[if preps.len() == fs.len() { i } else { 0 }].clone(),
        cancel,
        progress,
    )?;
    if let Some(g) = &geo {
        *field = Some(r.field(g, comp, "acoustic pressure"));
    }
    let mut out = vec![];
    for (k, m) in mics.iter().enumerate() {
        out.push(spec(comp, format!("SPL at ({}, {}, {})", m[0], m[1], m[2]), "dB", fs.to_vec(), r.spl[k].clone()));
    }
    let power = r.power;
    if power.iter().any(|p| p.is_finite()) {
        let lw: Vec<f64> = power
            .iter()
            .map(|w| if w.is_finite() { 10.0 * (w.max(1e-30) / 1e-12).log10() } else { f64::NAN })
            .collect();
        let (sigma_f, sigma): (Vec<f64>, Vec<f64>) = power
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| {
                let prep = &preps[if preps.len() == fs.len() { i } else { 0 }];
                let f = fs[i];
                let s = velocity_ref_power(prep).filter(|_| w.is_finite()).map(|pref| w / pref)?;
                (f.is_finite() && s.is_finite()).then_some((f, s))
            })
            .unzip();
        out.push(Spectrum {
            comp: comp.into(),
            name: "radiated power".into(),
            unit: "W".into(),
            freq: fs.to_vec(),
            data: power,
        });
        out.push(Spectrum {
            comp: comp.into(),
            name: "sound power level".into(),
            unit: "dB".into(),
            freq: fs.to_vec(),
            data: lw,
        });
        if !sigma.is_empty() {
            out.push(Spectrum {
                comp: comp.into(),
                name: "radiation efficiency".into(),
                unit: "-".into(),
                freq: sigma_f,
                data: sigma,
            });
        }
    }
    Ok(out)
}

fn spec(comp: &str, name: String, unit: &str, freq: Vec<f64>, data: Vec<f64>) -> Spectrum {
    Spectrum { comp: comp.into(), name, unit: unit.into(), freq, data }
}

/// Body motion history for radiation: time, and per sample velocity (3) and angular velocity (3).
pub struct BodyHistory {
    pub time: Vec<f64>,
    pub state: Vec<[f64; 6]>,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
}

/// Fourier transform window of transient signals.
pub const WINDOWS: &[&str] = &["Rectangular", "Hann"];

/// How transient signals are turned into spectra: samples from `t_from` on, with a Hann taper or not.
#[derive(Clone, Copy, Debug)]
pub struct Fourier {
    pub t_from: f64,
    pub hann: bool,
}

impl Default for Fourier {
    fn default() -> Self {
        Fourier { t_from: 0.0, hann: false }
    }
}

impl Fourier {
    /// The transform settings of an Acoustics (WBM) component.
    pub fn of(project: &Project, case: usize, comp: u32) -> Fourier {
        let Some(c) = project.comp(comp) else { return Fourier::default() };
        let p = P { comp: c, project, case };
        Fourier { t_from: p.num("t_from").unwrap_or(0.0), hann: p.choice("window") == "Hann" }
    }

    /// Single-sided complex amplitude A at frequency f of a sampled signal, v(t) ≈ Re(A e^{iωt}):
    /// mean removed, over the samples at t ≥ `t_from`, normalized by the window's coherent gain.
    pub fn amp(&self, t: &[f64], v: &[f64], f: f64) -> C64 {
        let i0 = t.iter().position(|x| *x >= self.t_from - 1e-12).unwrap_or(t.len());
        let (t, v) = (&t[i0..], &v[i0.min(v.len())..]);
        let n = t.len().min(v.len());
        if n < 2 {
            return C64::new(0.0, 0.0);
        }
        let (t0, span) = (t[0], (t[n - 1] - t[0]).max(1e-12));
        let win = |x: f64| if self.hann { 0.5 * (1.0 - (std::f64::consts::TAU * (x - t0) / span).cos()) } else { 1.0 };
        // weighted mean (removed: the static part leaks into the low frequencies otherwise)
        let (mut sw, mut swv) = (0.0, 0.0);
        for i in 1..n {
            let (dt, tm) = (t[i] - t[i - 1], 0.5 * (t[i] + t[i - 1]));
            let w = win(tm) * dt;
            sw += w;
            swv += w * 0.5 * (v[i] + v[i - 1]);
        }
        let mean = if sw > 0.0 { swv / sw } else { 0.0 };
        let om = std::f64::consts::TAU * f;
        let mut acc = C64::new(0.0, 0.0);
        for i in 1..n {
            let (dt, tm) = (t[i] - t[i - 1], 0.5 * (t[i] + t[i - 1]));
            let vm = 0.5 * (v[i] + v[i - 1]) - mean;
            acc += C64::from_polar(vm * win(tm) * dt, -om * tm);
        }
        acc * (2.0 / sw.max(1e-300))
    }
}

/// Output histories of the transient study, for acoustic excitations taken from them.
pub struct TransientSignals<'a> {
    pub time: &'a [f64],
    pub channels: &'a [ChannelMeta],
    pub data: &'a [Vec<f64>],
    /// end time of the study (time functions are sampled up to it)
    pub t_end: f64,
    /// the CFD rotors of the run as tonal sources (loads averaged over the second half of the run)
    pub rotors: &'a [RotorTones],
}

impl TransientSignals<'_> {
    /// The channel 'Component | name' (the name part may be a unique abbreviation).
    fn channel(&self, spec: &str) -> Result<&[f64], String> {
        let (c, n) = spec
            .split_once('|')
            .or_else(|| spec.split_once('/'))
            .map(|(a, b)| (a.trim(), b.trim()))
            .unwrap_or(("", spec.trim()));
        let hits: Vec<usize> = (0..self.channels.len())
            .filter(|i| (c.is_empty() || self.channels[*i].comp == c) && self.channels[*i].name == n)
            .collect();
        let hits = if hits.is_empty() {
            (0..self.channels.len())
                .filter(|i| (c.is_empty() || self.channels[*i].comp == c) && self.channels[*i].name.contains(n))
                .collect()
        } else {
            hits
        };
        match hits.as_slice() {
            [i] => Ok(&self.data[*i]),
            [] => Err(format!("no output channel '{spec}' (write 'Component | channel' as in the Plots tab)")),
            _ => Err(format!("output channel '{spec}' is ambiguous ({} matches)", hits.len())),
        }
    }
}

/// Complex amplitude per analysis frequency of an acoustic excitation (`keys` = source choice,
/// constant amplitude, function, channel attributes): the constant for every frequency, or the
/// Fourier transform of a time function / study output channel in a transient study.
fn excitation(
    q: &P,
    keys: (&str, &str, &str, &str),
    fs: &[f64],
    tr: Option<&TransientSignals>,
    four: &Fourier,
) -> Result<Vec<C64>, String> {
    let (src, amp, f, ch) = keys;
    let src = if tr.is_some() { q.choice(src) } else { String::new() };
    match (src.as_str(), tr) {
        ("Time history (Fourier transform)", Some(tr)) => {
            let fun = q.func(f);
            // sampled finely enough for the highest analysis frequency
            let fmax = fs.iter().copied().fold(0.0, f64::max).max(1e-9);
            let t1 = tr.t_end.max(four.t_from + 1e-9);
            let h = (1.0 / (32.0 * fmax)).min((t1 - four.t_from) / 64.0).max((t1 - four.t_from) / 2e6);
            let n = ((t1 - four.t_from) / h).ceil() as usize + 1;
            let t: Vec<f64> = (0..n).map(|i| (four.t_from + i as f64 * h).min(t1)).collect();
            let v: Vec<f64> = t.iter().map(|x| fun.eval(*x)).collect();
            Ok(fs.iter().map(|fr| four.amp(&t, &v, *fr)).collect())
        }
        ("Study output channel (Fourier transform)", Some(tr)) => {
            let d = tr.channel(&q.text(ch)).map_err(|e| format!("{}: {e}", q.comp.name))?;
            Ok(fs.iter().map(|fr| four.amp(tr.time, d, *fr)).collect())
        }
        _ => Ok(vec![C64::new(q.num(amp)?, 0.0); fs.len()]),
    }
}

// ------------------------------------------------------------------------------------ CFD rotor tones

/// The CFD rotors wired through their 'acoustic' interface to the Acoustic Fluid Domain of the model of `comp`, in
/// creation order.
fn rotor_comps<'a>(project: &'a Project, comp: &crate::model::Component) -> Vec<&'a crate::model::Component> {
    let doms: Vec<u32> = acoustic_comps(project, comp).iter().filter(|c| c.kind == "ac_domain").map(|c| c.id).collect();
    let mut out: Vec<&crate::model::Component> = vec![];
    for x in &project.connections {
        for (r, o) in [(&x.a, &x.b), (&x.b, &x.a)] {
            if r.interface == "acoustic" && o.interface == "boundaries" && doms.contains(&o.comp) {
                if let Some(c) = project.comp(r.comp).filter(|c| c.kind == "cfd_rotor") {
                    if !out.iter().any(|k| k.id == c.id) {
                        out.push(c);
                    }
                }
            }
        }
    }
    out.sort_by_key(|c| c.id);
    out
}

/// Speed of sound [m/s], density [kg/m³] and whether the model is 3D, from the Acoustic Fluid Domain of the model of `comp`.
fn domain_fluid(project: &Project, case: usize, comp: &crate::model::Component) -> Result<(f64, f64, bool), String> {
    let d = acoustic_comps(project, comp)
        .into_iter()
        .find(|a| a.kind == "ac_domain")
        .ok_or("wire an Acoustic Fluid Domain to the model interface")?;
    let q = P { comp: d, project, case };
    let dp = AcDomainParams::try_read(&q)?;
    let (c, rho) = (dp.c, dp.rho);
    if !(c > 0.0 && c.is_finite()) {
        return Err(format!("{}: acoustic speed of sound c must be > 0 (got {c})", d.name));
    }
    if !(rho > 0.0 && rho.is_finite()) {
        return Err(format!("{}: acoustic fluid density rho must be > 0 (got {rho})", d.name));
    }
    Ok((c, rho, dp.adim == "3D"))
}

/// Limit [GB] of the dense wave based system a rotor model may need before the analysis stops with an error
/// (environment variable `OMP_WBM_MAX_GB`, default 16).
fn memory_limit_gb() -> f64 {
    std::env::var("OMP_WBM_MAX_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &f64| *v > 0.0 && v.is_finite())
        .or_else(|| {
            let cfg_gb = crate::exec::hardware_settings().wbm_max_gb;
            (cfg_gb > 0.0 && cfg_gb.is_finite()).then_some(cfg_gb)
        })
        .unwrap_or(16.0)
}

/// Unknowns of the dense wave based system of `model` at frequency `f` and the memory its assembly and
/// factorization need [GB]: about four dense complex n × n matrices (the system, its scaled copy, the factors and
/// the face blocks). The unknowns follow the truncation rule: Cartesian waves of a bounded subdomain grow as
/// (N·k·L/π)² per axis pair, spherical waves of an unbounded one as (N·k·R)², so a model of many wavelengths or a
/// long thin subdomain gets large quickly (a 0.02 × 0.6 × 0.6 m plate needed 84 GB at 800 Hz with the domain center outside it, 4–8 GB with the center inside). Hybrid FE–WB models
/// are not estimated.
pub fn size_estimate(model: &Model, f: f64, n_trunc: f64) -> Result<(usize, f64), String> {
    let prep = model.prepare()?;
    let (nfe, n_wb, bytes) = est_solve_bytes(&prep, f, n_trunc);
    let unknowns = if nfe > 0 { nfe + n_wb } else { n_wb };
    Ok((unknowns, bytes / 1e9))
}

/// Widens the plot window of a 3D model (its cut planes) to contain the points `pts` with a margin; a baffle stays
/// the lower limit.
fn widen_view(m: &mut Model, pts: &[[f64; 3]], margin: f64) {
    if m.defaults.view.len() != 6 {
        return;
    }
    let floor = m.baffle.as_ref().map(|b| b.offset);
    let v = &mut m.defaults.view;
    for p in pts {
        for k in 0..3 {
            v[k] = v[k].min(p[k] - margin);
            v[3 + k] = v[3 + k].max(p[k] + margin);
        }
    }
    if let Some(z) = floor {
        v[2] = z;
    }
}

/// The tones of the CFD rotors wired to a wave based model: one analysis frequency per blade passing harmonic of
/// every rotor inside the analysis band, solved by its own model with the equivalent point sources of that
/// harmonic. Time convention of the WBM crate and of the rotor harmonics: p(t) = Re(P e^{+iωt}), outgoing waves
/// e^{−ikr}/r, so the amplitudes of [`RotorTones::src`] go in as they are.
struct RotorChain<'t> {
    rotors: Vec<&'t RotorTones>,
    /// (index into `rotors`, harmonic m, frequency [Hz]) of every tone, by frequency
    tones: Vec<(usize, usize, f64)>,
    /// speed of sound and density of the acoustic fluid: the wavelength of the sources
    c: f64,
    rho: f64,
}

impl<'t> RotorChain<'t> {
    fn new(
        project: &Project,
        case: usize,
        comp: &crate::model::Component,
        wired: &[&crate::model::Component],
        all: Option<&'t [RotorTones]>,
        band: (f64, f64),
    ) -> Result<RotorChain<'t>, String> {
        let all = all.ok_or("a CFD rotor is the source of the acoustic model in the Transient study only: its loads come from the CFD run")?;
        let (c, rho, dim3) = domain_fluid(project, case, comp)?;
        if !dim3 {
            return Err(
                "a CFD rotor radiates in three dimensions: set the dimension of the Acoustic Fluid Domain to 3D".into(),
            );
        }
        let mut rotors = vec![];
        for w in wired {
            let r = all.iter().find(|r| r.comp == w.name).ok_or_else(|| {
                format!(
                    "{}: the rotor has no tonal source (it did not turn in the CFD run; is it wired to a CFD domain?)",
                    w.name
                )
            })?;
            rotors.push(r);
        }
        let mut tones = vec![];
        for (ri, r) in rotors.iter().enumerate() {
            for m in 1..=r.harmonics {
                let f = r.freq(m);
                if f >= band.0 && f <= band.1 {
                    tones.push((ri, m, f));
                }
            }
        }
        if tones.is_empty() {
            let bpf: Vec<String> = rotors.iter().map(|r| crate::model::fmt_num(r.freq(1))).collect();
            return Err(format!(
                "no rotor tone lies between {} and {} Hz (blade passing frequency {} Hz): set the lowest and highest frequency of the Acoustics (WBM) analysis around the tones",
                crate::model::fmt_num(band.0),
                crate::model::fmt_num(band.1),
                bpf.join(", ")
            ));
        }
        tones.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        Ok(RotorChain { rotors, tones, c, rho })
    }

    fn freqs(&self) -> Vec<f64> {
        self.tones.iter().map(|t| t.2).collect()
    }

    /// The rotor of tone `i` in the acoustic fluid (the wavelength and density of the model, blade 0 at azimuth 0 at t = 0).
    fn tuned(&self, i: usize) -> (RotorSource, f64, usize) {
        let (ri, m, _) = self.tones[i];
        let r = self.rotors[ri];
        let mut s = r.src.clone();
        s.c0 = self.c;
        s.rho0 = self.rho;
        s.phase = 0.0;
        (s, r.omega, m)
    }

    /// Equivalent point sources of tone `i` (amplitudes A of p = A e^{−ikr}/r).
    fn sources(&self, i: usize) -> Vec<Source> {
        let (s, w, m) = self.tuned(i);
        s.equivalent_sources(w, m)
            .into_iter()
            .map(|(pos, a)| Source { pos, strength: a, kind: SourceKind::Amplitude })
            .collect()
    }

    /// Level [dB] of tone `i` at `x` straight from the Ffowcs Williams–Hawkings model: the rotor alone in the
    /// fluid, with a rigid plane z = `floor` where the model has a baffle (the reference of the wave based result).
    fn direct_spl(&self, i: usize, x: [f64; 3], floor: Option<f64>) -> f64 {
        let (s, w, m) = self.tuned(i);
        let mirror = floor.map(|z| Mirror { point: [0.0, 0.0, z], normal: [0.0, 0.0, 1.0], refl: 1.0 });
        let p = s.harmonics(w, x, m, mirror.as_ref());
        crate::cfd::acoustic::spl(p[m - 1].norm() / 2f64.sqrt())
    }
}

/// Surface of a body split into patches: (OBJ text, patch centroids, outward normals, patch areas [m²]) in world coordinates.
fn body_surface(
    shape: u8,
    dims: [f64; 3],
    pos: [f64; 3],
    quat: [f64; 4],
    surf: Option<&crate::assemble::TriSurf>,
    k: usize,
) -> (String, Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>) {
    let rot = |v: [f64; 3]| qrot(quat, v);
    let w = |v: [f64; 3]| {
        let r = rot(v);
        [r[0] + pos[0], r[1] + pos[1], r[2] + pos[2]]
    };
    if shape == 4
        && let Some(ts) = surf
        && !ts.verts.is_empty()
        && !ts.tris.is_empty()
    {
        let wverts: Vec<[f64; 3]> = ts
            .verts
            .iter()
            .map(|v| w([v[0] as f64, v[1] as f64, v[2] as f64]))
            .collect();
        let fx = FlexSurface {
            name: "body".into(),
            verts: wverts.clone(),
            tris: ts.tris.clone(),
            freqs: Vec::new(),
            vel: Vec::new(),
        };
        let (obj, of_tri, np) = fx.patches(24 * k.max(1) * k.max(1));
        let mut p_area = vec![0.0f64; np];
        let mut p_cent = vec![[0.0f64; 3]; np];
        let mut p_norm = vec![[0.0f64; 3]; np];
        for (t, &pi) in ts.tris.iter().zip(&of_tri) {
            let (a, b, c) = (wverts[t[0] as usize], wverts[t[1] as usize], wverts[t[2] as usize]);
            let ar = tri_area(a, b, c);
            let n = tri_normal(a, b, c);
            p_area[pi] += ar;
            for d in 0..3 {
                p_cent[pi][d] += ar * (a[d] + b[d] + c[d]) / 3.0;
                p_norm[pi][d] += ar * n[d];
            }
        }
        for pi in 0..np {
            let ar = p_area[pi].max(1e-30);
            for d in 0..3 {
                p_cent[pi][d] /= ar;
            }
            let nl = (p_norm[pi][0].powi(2) + p_norm[pi][1].powi(2) + p_norm[pi][2].powi(2))
                .sqrt()
                .max(1e-30);
            p_norm[pi] = [p_norm[pi][0] / nl, p_norm[pi][1] / nl, p_norm[pi][2] / nl];
        }
        return (obj, p_cent, p_norm, p_area);
    }
    let mut obj = String::new();
    let mut nv = 0usize;
    let mut cents = vec![];
    let mut normals = vec![];
    let mut areas = vec![];
    let mut quad = |obj: &mut String, nv: &mut usize, name: &str, q: [[f64; 3]; 4], n: [f64; 3]| {
        // one closed shell ("o", for the inside test); each quad is a patch ("g")
        if obj.is_empty() {
            obj.push_str("o body\n");
        }
        obj.push_str(&format!("g {name}\n"));
        let mut c = [0.0; 3];
        let mut wx = [[0.0; 3]; 4];
        for (idx, p) in q.iter().enumerate() {
            let x = w(*p);
            wx[idx] = x;
            obj.push_str(&format!("v {} {} {}\n", x[0], x[1], x[2]));
            for i in 0..3 {
                c[i] += x[i] * 0.25;
            }
        }
        obj.push_str(&format!("f {} {} {}\nf {} {} {}\n", *nv + 1, *nv + 2, *nv + 3, *nv + 1, *nv + 3, *nv + 4));
        *nv += 4;
        cents.push(c);
        normals.push(rot(n));
        areas.push(tri_area(wx[0], wx[1], wx[2]) + tri_area(wx[0], wx[2], wx[3]));
    };
    let k = k.max(1);
    match shape {
        1 | 3 | 4 | 5 => {
            // sphere / ellipsoid: latitude-longitude patches
            let s = if shape == 3 { dims } else { [dims[0].max(0.01); 3] };
            let (nu, nvv) = (2 * k + 2, k + 2);
            let pt = |i: usize, j: usize| {
                let th = std::f64::consts::TAU * i as f64 / nu as f64;
                let ph = std::f64::consts::PI * j as f64 / nvv as f64;
                [s[0] * ph.sin() * th.cos(), s[1] * ph.sin() * th.sin(), s[2] * ph.cos()]
            };
            for i in 0..nu {
                for j in 0..nvv {
                    let q = [pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)];
                    let c = [
                        (q[0][0] + q[2][0]) / 2.0 / s[0] / s[0],
                        (q[0][1] + q[2][1]) / 2.0 / s[1] / s[1],
                        (q[0][2] + q[2][2]) / 2.0 / s[2] / s[2],
                    ];
                    let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
                    quad(&mut obj, &mut nv, &format!("p{i}_{j}"), q, [c[0] / l, c[1] / l, c[2] / l]);
                }
            }
        }
        2 => {
            let (r, l, ax) = (dims[0], dims[1], dims[2] as usize);
            let map = |v: [f64; 3]| -> [f64; 3] {
                match ax {
                    0 => [v[2], v[0], v[1]],
                    1 => [v[1], v[2], v[0]],
                    _ => v,
                }
            };
            let ns = 4 * k + 4;
            for i in 0..ns {
                let (a0, a1) =
                    (std::f64::consts::TAU * i as f64 / ns as f64, std::f64::consts::TAU * (i + 1) as f64 / ns as f64);
                let p = |a: f64, z: f64| map([r * a.cos(), r * a.sin(), z]);
                let am = 0.5 * (a0 + a1);
                for j in 0..k {
                    let (z0, z1) = (-l / 2.0 + l * j as f64 / k as f64, -l / 2.0 + l * (j + 1) as f64 / k as f64);
                    quad(
                        &mut obj,
                        &mut nv,
                        &format!("s{i}_{j}"),
                        [p(a0, z0), p(a1, z0), p(a1, z1), p(a0, z1)],
                        map([am.cos(), am.sin(), 0.0]),
                    );
                }
                quad(
                    &mut obj,
                    &mut nv,
                    &format!("t{i}"),
                    [map([0.0, 0.0, l / 2.0]), p(a0, l / 2.0), p(a1, l / 2.0), map([0.0, 0.0, l / 2.0])],
                    map([0.0, 0.0, 1.0]),
                );
                quad(
                    &mut obj,
                    &mut nv,
                    &format!("b{i}"),
                    [map([0.0, 0.0, -l / 2.0]), p(a1, -l / 2.0), p(a0, -l / 2.0), map([0.0, 0.0, -l / 2.0])],
                    map([0.0, 0.0, -1.0]),
                );
            }
        }
        _ => {
            let h = [dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0];
            for axis in 0..3 {
                for sgn in [-1.0, 1.0] {
                    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                    for i in 0..k {
                        for j in 0..k {
                            let u = |t: usize| -h[a] + 2.0 * h[a] * t as f64 / k as f64;
                            let v = |t: usize| -h[b] + 2.0 * h[b] * t as f64 / k as f64;
                            let mk = |x: f64, y: f64| {
                                let mut p = [0.0; 3];
                                p[axis] = sgn * h[axis];
                                p[a] = x;
                                p[b] = y;
                                p
                            };
                            let mut q =
                                [mk(u(i), v(j)), mk(u(i + 1), v(j)), mk(u(i + 1), v(j + 1)), mk(u(i), v(j + 1))];
                            if sgn < 0.0 {
                                q.reverse();
                            }
                            let mut n = [0.0; 3];
                            n[axis] = sgn;
                            quad(
                                &mut obj,
                                &mut nv,
                                &format!("f{axis}{}_{i}_{j}", if sgn > 0.0 { "p" } else { "m" }),
                                q,
                                n,
                            );
                        }
                    }
                }
            }
        }
    }
    (obj, cents, normals, areas)
}

/// Runs the analysis of component `comp_id`.
/// What the radiation analysis gets from the structural study.
pub enum Radiator<'a> {
    /// nothing connected
    None,
    /// a rigid body: its shape and dimensions, and its velocity as a transient history (Fourier
    /// transformed) or as complex amplitudes of a frequency-domain study (freqs, [V; Ω])
    Rigid {
        shape: u8,
        dims: [f64; 3],
        pos: [f64; 3],
        quat: [f64; 4],
        surf: Option<&'a crate::assemble::TriSurf>,
        hist: Option<&'a BodyHistory>,
        harmonic: Option<&'a (Vec<f64>, Vec<[C64; 6]>)>,
    },
    /// the boundary surface of a flexible FE solid part with complex nodal velocities
    Flexible(&'a FlexSurface),
}

/// Boundary surface of a flexible FE solid part and its vibration: complex velocity amplitude of
/// every surface vertex at every frequency (v(t) = Re(V e^{iωt})).
pub struct FlexSurface {
    pub name: String,
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub freqs: Vec<f64>,
    pub vel: Vec<Vec<[C64; 3]>>,
}

/// Modal model of the boundary surface of a flexible FE part from a Modal study, for the two-way
/// (fluid-loaded) vibroacoustic analyses: the in-vacuo natural frequencies, the generalized masses
/// and the displacement of every surface vertex in every mode. Shapes and masses share one scaling
/// (the mode shape scaled to a largest coordinate of 1, as shown by the Modal study), so that
/// `m_n = Φ_nᵀ M Φ_n` for the full shape whose surface trace is `shapes[n]`.
#[derive(Clone, Debug, Default)]
pub struct ModalSurface {
    pub name: String,
    /// equilibrium positions of the surface vertices [m]
    pub verts: Vec<[f64; 3]>,
    /// surface triangles over `verts` (outward for solids; shells: one side)
    pub tris: Vec<[u32; 3]>,
    /// undamped natural frequencies [Hz]
    pub freqs: Vec<f64>,
    /// generalized (modal) masses [kg]
    pub mass: Vec<f64>,
    /// displacement of every vertex per mode [m per unit modal coordinate]
    pub shapes: Vec<Vec<[f64; 3]>>,
}

impl ModalSurface {
    /// Index of the surface vertex nearest to `x` and its distance [m].
    pub fn nearest_vertex(&self, x: [f64; 3]) -> Option<(usize, f64)> {
        self.verts
            .iter()
            .enumerate()
            .map(|(i, v)| (i, ((v[0] - x[0]).powi(2) + (v[1] - x[1]).powi(2) + (v[2] - x[2]).powi(2)).sqrt()))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

impl FlexSurface {
    /// Builds the vibration from a sampled position history of the vertices (transient study):
    /// velocity amplitudes iω·X(f) of the Fourier coefficients X at the frequencies `fs`.
    pub fn from_history(
        name: &str,
        verts: Vec<[f64; 3]>,
        tris: Vec<[u32; 3]>,
        time: &[f64],
        pos: &[Vec<[f64; 3]>],
        fs: &[f64],
        four: &Fourier,
    ) -> FlexSurface {
        let n = verts.len();
        let mut vel = vec![vec![[C64::new(0.0, 0.0); 3]; n]; fs.len()];
        for i in 0..n {
            for k in 0..3 {
                // the transform removes the mean (static deflection)
                let x: Vec<f64> = pos.iter().map(|p| p[i][k] - verts[i][k]).collect();
                for (fi, f) in fs.iter().enumerate() {
                    vel[fi][i][k] = C64::new(0.0, 2.0 * std::f64::consts::PI * f) * four.amp(time, &x, *f);
                }
            }
        }
        FlexSurface { name: name.into(), verts, tris, freqs: fs.to_vec(), vel }
    }

    /// Splits the surface into about `target` patches (spatial cells × outward direction, so
    /// opposite faces of thin walls stay apart). Returns (OBJ text with one object per patch,
    /// patch of each triangle, patch count).
    fn patches(&self, target: usize) -> (String, Vec<usize>, usize) {
        let (lo, hi) = bbox(&self.verts);
        let ext = [(hi[0] - lo[0]).max(1e-9), (hi[1] - lo[1]).max(1e-9), (hi[2] - lo[2]).max(1e-9)];
        // cubic cells: about `target` cells on the bounding box surface
        let area = 2.0 * (ext[0] * ext[1] + ext[1] * ext[2] + ext[0] * ext[2]);
        let cell = (area / target.max(6) as f64).sqrt().max(1e-9);
        let mut ids: std::collections::HashMap<(i64, i64, i64, u8), usize> = std::collections::HashMap::new();
        let mut of_tri = Vec::with_capacity(self.tris.len());
        for t in &self.tris {
            let (a, b, c) = (self.verts[t[0] as usize], self.verts[t[1] as usize], self.verts[t[2] as usize]);
            let n = tri_normal(a, b, c);
            let ax = (0..3).max_by(|i, j| n[*i].abs().partial_cmp(&n[*j].abs()).unwrap()).unwrap();
            let dirk = (2 * ax + (n[ax] < 0.0) as usize) as u8;
            let g = |k: usize| (((a[k] + b[k] + c[k]) / 3.0 - lo[k]) / cell).floor() as i64;
            let key = (g(0), g(1), g(2), dirk);
            let n_ids = ids.len();
            of_tri.push(*ids.entry(key).or_insert(n_ids));
        }
        let np = ids.len();
        let mut obj = String::new();
        for v in &self.verts {
            obj.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
        }
        // one closed shell ("o", for the inside test); each patch is a group ("g")
        obj.push_str("o surface\n");
        for pi in 0..np {
            obj.push_str(&format!("g p{pi}\n"));
            for (t, q) in self.tris.iter().zip(&of_tri) {
                if *q == pi {
                    obj.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
                }
            }
        }
        (obj, of_tri, np)
    }
}

/// Half extents of the axis-aligned box about `center` that holds all vertices (`v` lines) of an OBJ text.
fn obj_half_extent(obj: &str, center: [f64; 3]) -> [f64; 3] {
    let mut ext = [1e-9_f64; 3];
    for l in obj.lines().filter(|l| l.starts_with("v ")) {
        let x: Vec<f64> = l[2..].split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if x.len() == 3 {
            for i in 0..3 {
                ext[i] = ext[i].max((x[i] - center[i]).abs());
            }
        }
    }
    ext
}

/// Axis-aligned bounding box of points.
fn bbox(v: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    v.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(l, h), p| {
        ([l[0].min(p[0]), l[1].min(p[1]), l[2].min(p[2])], [h[0].max(p[0]), h[1].max(p[1]), h[2].max(p[2])])
    })
}

/// Unit normal (right-hand rule) of a triangle.
fn tri_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-300);
    [n[0] / l, n[1] / l, n[2] / l]
}

/// Area of a triangle.
fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

/// Runs the Acoustics (WBM) analysis `comp_id`. `rad` is what its 'body' interface is connected to,
/// with the vibration computed by the study.
pub fn run(
    project: &Project,
    case: usize,
    comp_id: u32,
    rad: Radiator,
    tr: Option<&TransientSignals>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<(Vec<Spectrum>, Option<FieldResult>), String> {
    run_with_options(project, case, comp_id, rad, tr, true, cancel, progress)
}

/// [`run`] with an explicit `store_fields` switch; when `false`, 3D pressure field grids are not
/// evaluated or stored while spectra are still computed.
pub fn run_with_options(
    project: &Project,
    case: usize,
    comp_id: u32,
    rad: Radiator,
    tr: Option<&TransientSignals>,
    store_fields: bool,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<(Vec<Spectrum>, Option<FieldResult>), String> {
    let c = project.comp(comp_id).ok_or("component not found")?;
    let p = P { comp: c, project, case };
    // models saved before "store_fields" kept no fields with field_freqs = 0
    let store = store_fields
        && match (c.params.get("store_fields"), c.params.get("field_freqs")) {
            (Some(Value::Bool(b)), _) => *b,
            (None, Some(Value::Int(0))) => false,
            _ => true,
        };
    let res = p.num("field_res").unwrap_or(80.0).max(4.0) as usize;
    let mut field = None;
    let mode = p.choice("mode");
    let fs = freqs(c, project, case);
    let four = Fourier::of(project, case, comp_id);
    let n_trunc = p.num("n_trunc")?;
    let mut mic = mics(&p.text("mics"));
    match mode.as_str() {
        "Acoustic model built on the map" => {
            // CFD rotors wired to the domain: one analysis frequency per blade passing harmonic inside the band
            let wired = rotor_comps(project, c);
            let rotor = if wired.is_empty() {
                None
            } else {
                Some(RotorChain::new(
                    project,
                    case,
                    c,
                    &wired,
                    tr.map(|t| t.rotors),
                    (p.num("f_min")?, p.num("f_max")?),
                )?)
            };
            let fs = match &rotor {
                Some(r) => r.freqs(),
                None => fs,
            };
            // excitation spectra (constant, or Fourier transforms of transient signals)
            let mut amps: std::collections::HashMap<(u32, &str), Vec<C64>> = std::collections::HashMap::new();
            let mut driven = false;
            for a in acoustic_comps(project, c) {
                let q = P { comp: a, project, case };
                let keys: &[(&str, &str, &str, &str)] = match a.kind.as_str() {
                    "ac_obstacle" | "ac_wall" => &[("vn_src", "vn", "vn_fn", "vn_ch")],
                    "ac_source" => &[("s_src", "strength", "s_fn", "s_ch")],
                    "ac_plane_wave" => &[("a_src", "amp", "a_fn", "a_ch")],
                    _ => &[],
                };
                for k in keys {
                    let v = excitation(&q, *k, &fs, tr, &four)?;
                    driven |= tr.is_some() && q.choice(k.0) != "Constant amplitude";
                    amps.insert((a.id, k.1), v);
                }
            }
            let amps = &amps;
            let at = |i: usize| {
                move |a: &crate::model::Component, key: &str| -> Result<C64, String> {
                    amps.get(&(a.id, key)).map(|v| v[i]).ok_or_else(|| format!("{}: no amplitude '{key}'", a.name))
                }
            };
            let n_models = if driven || rotor.is_some() { fs.len() } else { 1 };
            let mut models = Vec::with_capacity(n_models);
            for i in 0..n_models {
                let extra = rotor.as_ref().map(|r| r.sources(i)).unwrap_or_default();
                let (model, m) = build_model_with_sources(project, case, c, &at(i), &extra)?;
                if i == 0 && !m.is_empty() {
                    mic = m;
                }
                models.push(model);
            }
            if let Some(rc) = &rotor {
                // the wave count (memory) of every tone is checked before the first solve: a model of many wavelengths or a
                // long thin obstacle needs far more memory than a compact one
                let limit = memory_limit_gb();
                for (model, f) in models.iter().zip(&fs) {
                    let (n, gb) = size_estimate(model, *f, n_trunc)?;
                    if gb > limit {
                        return Err(format!(
                            "the wave based model needs about {} GB at {} Hz ({n} unknowns, limit {} GB): use compact obstacles (a few wavelengths across), lower the highest tone, or raise the limit with OMP_WBM_MAX_GB",
                            crate::model::fmt_num(gb),
                            crate::model::fmt_num(*f),
                            crate::model::fmt_num(limit)
                        ));
                    }
                }
                let pts: Vec<[f64; 3]> = rc.rotors.iter().map(|r| r.src.hub).chain(mic.iter().copied()).collect();
                for model in models.iter_mut() {
                    widen_view(model, &pts, 0.6);
                }
            }
            let mut s = sweep(&models, &fs, n_trunc, &mic, &c.name, store, res, &mut field, cancel, progress)?;
            if let Some(rc) = &rotor {
                // the sources are inside the model: the radiated power through the truncation sphere is not the rotor's.
                // Every tone gets the level of the rotor alone (FW-H, with the baffle as a rigid plane) for comparison.
                s.retain(|x| x.name != "radiated power" && x.name != "sound power level");
                for x in s.iter_mut().filter(|x| x.name.starts_with("SPL at (")) {
                    x.name.push_str(", rotor tones");
                }
                let floor = models[0].baffle.as_ref().map(|b| b.offset);
                for m in &mic {
                    let data: Vec<f64> = (0..fs.len()).map(|i| rc.direct_spl(i, *m, floor)).collect();
                    s.push(spec(
                        &c.name,
                        format!("FW-H direct SPL at ({}, {}, {}), rotor tones", m[0], m[1], m[2]),
                        "dB",
                        fs.clone(),
                        data,
                    ));
                }
                s.push(spec(
                    &c.name,
                    "rotor tone harmonic number, rotor tones".into(),
                    "-",
                    fs.clone(),
                    rc.tones.iter().map(|t| t.1 as f64).collect(),
                ));
            }
            Ok((s, field))
        }
        "WBM example model" | "WBM model file (JSON)" => {
            let model = if mode == "WBM example model" {
                let t = p.choice("example");
                let ex = wbm::examples::all()
                    .into_iter()
                    .find(|e| e.title == t)
                    .ok_or_else(|| format!("unknown WBM example '{t}'"))?;
                (ex.build)()
            } else {
                let path = p.text("file");
                let s = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                serde_json::from_str::<Model>(&s).map_err(|e| format!("{path}: {e}"))?
            };
            if !model.probes.is_empty() && !p.comp.params.contains_key("mics") {
                mic = model.probes.clone();
            }
            let s = sweep(
                std::slice::from_ref(&model),
                &fs,
                n_trunc,
                &mic,
                &c.name,
                store,
                res,
                &mut field,
                cancel,
                progress,
            )?;
            Ok((s, field))
        }
        _ => {
            let hh = p.num("h")?;
            let c_snd = p.num("c")?;
            let rho_f = p.num("rho")?;
            if !(c_snd > 0.0 && c_snd.is_finite()) {
                return Err(format!("{}: acoustic speed of sound c must be > 0 (got {c_snd})", c.name));
            }
            if !(rho_f > 0.0 && rho_f.is_finite()) {
                return Err(format!("{}: acoustic fluid density rho must be > 0 (got {rho_f})", c.name));
            }
            let fluid = Fluid { c: c_snd, rho: rho_f, eta: 0.0 };
            let k = (p.num("patches")? as usize).clamp(1, 8);
            // radiating surface: OBJ with one object per patch, per-frequency patch normal
            // velocities, center and half extent, frequencies, surface velocity spectrum,
            // and per-frequency integral int_S |v_n|^2 dS [m^4/s^2] (peak amplitude) for sigma_rad.
            let (obj, names, center, ext, fs, vns, vel, vn2_int, label) = match rad {
                Radiator::None => return Err("connect the 'body' interface to a rigid body or an FE Solid Part".into()),
                Radiator::Rigid { shape, dims, pos, quat, surf, hist, harmonic } => {
                    // complex velocity amplitudes [V; Ω] per frequency
                    let (fs, amps): (Vec<f64>, Vec<[C64; 6]>) = match (harmonic, hist) {
                        (Some((f, v)), _) => (f.clone(), v.clone()),
                        (None, Some(h)) => {
                            if h.time.len() < 8 {
                                return Err("body radiation needs a transient run with enough output samples".into());
                            }
                            let comps: Vec<Vec<f64>> = (0..6).map(|i| h.state.iter().map(|s| s[i]).collect()).collect();
                            let amps = fs
                                .iter()
                                .map(|f| {
                                    let a: Vec<C64> = comps.iter().map(|v| four.amp(&h.time, v, *f)).collect();
                                    [a[0], a[1], a[2], a[3], a[4], a[5]]
                                })
                                .collect();
                            (fs.clone(), amps)
                        }
                        (None, None) => return Err("radiation needs a transient or a frequency-domain study".into()),
                    };
                    let (obj, cents, normals, pareas) = body_surface(shape, dims, pos, quat, surf, k);
                    let names: Vec<String> =
                        obj.lines().filter(|l| l.starts_with("g ")).map(|l| l[2..].to_string()).collect();
                    // half extents of the world-space bounding box about the body center (orientation included)
                    let ext = obj_half_extent(&obj, pos);
                    let mut vns: Vec<Vec<(C64, [C64; 3])>> = vec![];
                    let mut vel = vec![];
                    let mut vn2_int = vec![];
                    for a in &amps {
                        vel.push((a[0].norm_sqr() + a[1].norm_sqr() + a[2].norm_sqr()).sqrt());
                        let mut ms = 0.0;
                        let pv: Vec<(C64, [C64; 3])> = cents
                            .iter()
                            .zip(&normals)
                            .zip(&pareas)
                            .map(|((cc, n), &ar)| {
                                let r = [cc[0] - pos[0], cc[1] - pos[1], cc[2] - pos[2]];
                                // v_n = (V + Ω × r) · n
                                let wxr = [
                                    a[4] * r[2] - a[5] * r[1],
                                    a[5] * r[0] - a[3] * r[2],
                                    a[3] * r[1] - a[4] * r[0],
                                ];
                                let v = [a[0] + wxr[0], a[1] + wxr[1], a[2] + wxr[2]];
                                let vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
                                ms += vn.norm_sqr() * ar;
                                (vn, v)
                            })
                            .collect();
                        vn2_int.push(ms);
                        vns.push(pv);
                    }
                    (obj, names, pos, ext, fs, vns, vel, vn2_int, "body velocity amplitude |V|")
                }
                Radiator::Flexible(fx) => {
                    if fx.tris.is_empty() {
                        return Err(format!("{}: the FE part has no boundary surface", fx.name));
                    }
                    let (obj, of_tri, np) = fx.patches(24 * k * k);
                    let names: Vec<String> = (0..np).map(|i| format!("p{i}")).collect();
                    let (lo, hi) = bbox(&fx.verts);
                    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
                    let ext = [(hi[0] - lo[0]) / 2.0, (hi[1] - lo[1]) / 2.0, (hi[2] - lo[2]) / 2.0];
                    // area-weighted mean normal velocity of each patch
                    let geo: Vec<(f64, [f64; 3])> = fx
                        .tris
                        .iter()
                        .map(|t| {
                            let (a, b, c) = (fx.verts[t[0] as usize], fx.verts[t[1] as usize], fx.verts[t[2] as usize]);
                            (tri_area(a, b, c), tri_normal(a, b, c))
                        })
                        .collect();
                    let mut parea = vec![0.0; np];
                    for (t, q) in geo.iter().zip(&of_tri) {
                        parea[*q] += t.0;
                    }
                    let total: f64 = parea.iter().sum();
                    let mut vns: Vec<Vec<(C64, [C64; 3])>> = vec![];
                    let mut vel = vec![];
                    let mut vn2_int = vec![];
                    for v in &fx.vel {
                        let mut acc = vec![C64::new(0.0, 0.0); np];
                        let mut accv = vec![[C64::new(0.0, 0.0); 3]; np];
                        let mut ms = 0.0;
                        for (ti, t) in fx.tris.iter().enumerate() {
                            let (ar, n) = geo[ti];
                            let mut vm = [C64::new(0.0, 0.0); 3];
                            for j in 0..3 {
                                for d in 0..3 {
                                    vm[d] += v[t[j] as usize][d] / 3.0;
                                }
                            }
                            let vn = vm[0] * n[0] + vm[1] * n[1] + vm[2] * n[2];
                            acc[of_tri[ti]] += vn * ar;
                            for d in 0..3 {
                                accv[of_tri[ti]][d] += vm[d] * ar;
                            }
                            ms += vn.norm_sqr() * ar;
                        }
                        vel.push((ms / total.max(1e-300)).sqrt());
                        vn2_int.push(ms);
                        vns.push(
                            (0..np)
                                .map(|q| {
                                    let ar = parea[q].max(1e-300);
                                    (acc[q] / ar, [accv[q][0] / ar, accv[q][1] / ar, accv[q][2] / ar])
                                })
                                .collect(),
                        );
                    }
                    (obj, names, center, ext, fx.freqs.clone(), vns, vel, vn2_int, "surface normal velocity amplitude (RMS)")
                }
            };
            let core = [ext[0] * 1.3 + 2.0 * hh, ext[1] * 1.3 + 2.0 * hh, ext[2] * 1.3 + 2.0 * hh];
            let radius = (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt() * 1.05;
            let patches_at = |fi: usize| -> Vec<wbm::fe::PatchBc> {
                names
                    .iter()
                    .zip(&vns[fi])
                    .map(|(name, vn)| wbm::fe::PatchBc {
                        name: name.clone(),
                        bc: Bc::Velocity { vn: vn.0 },
                        vel: Some(vn.1),
                    })
                    .collect()
            };
            // the acoustic model (FE mesh of the surroundings) is built once; each frequency only
            // changes the patch velocities
            let model = Model {
                name: format!("{} radiation", c.name),
                description: String::new(),
                dim: WDim::Three,
                fluid: fluid.clone(),
                subdomains: vec![],
                exterior: Some(Exterior::new(center, radius)),
                exteriors: vec![],
                baffle: None,
                fe: Some(wbm::fe::FeSpec {
                    parts: vec![],
                    cuts: vec![],
                    mesh: Some(wbm::fe::MeshSource::Inline { obj: obj.clone() }),
                    mesh_scale: 1.0,
                    mesh_offset: [0.0; 3],
                    patches: patches_at(0),
                    core_half: core,
                    h: hh,
                    layers: 4,
                }),
                sources: vec![],
                incident: None,
                probes: mic.clone(),
                analytic: None,
                defaults: Defaults::default(),
            };
            // no note of lost patches here: the patches are clusters of the FE surface that sample its velocity
            // field more finely than the acoustic voxels, so a voxel face takes the velocity of the nearest one
            let prep0 = model.prepare()?;
            let picks: Vec<usize> = if store { (0..fs.len()).collect() } else { vec![] };
            let geo = (!picks.is_empty()).then(|| field_geometry(&prep0, res));
            let mut r = solve_freqs(
                &fs,
                n_trunc,
                &mic,
                geo.as_ref(),
                &picks,
                &|fi| Arc::new(prep0.with_patches(&patches_at(fi))),
                cancel,
                progress,
            )?;
            if let Some(g) = &geo {
                field = Some(r.field(g, &c.name, "radiated pressure"));
            }
            let (spl, power) = (r.spl, r.power);
            let mut out = vec![];
            out.push(spec(&c.name, label.into(), "m/s", fs.clone(), vel));
            for (k, m) in mic.iter().enumerate() {
                out.push(spec(
                    &c.name,
                    format!("SPL at ({}, {}, {})", m[0], m[1], m[2]),
                    "dB",
                    fs.clone(),
                    spl[k].clone(),
                ));
            }
            let lw: Vec<f64> = power
                .iter()
                .map(|w| if w.is_finite() { 10.0 * (w.max(1e-30) / 1e-12).log10() } else { f64::NAN })
                .collect();
            // Radiation efficiency sigma_rad = W_rad / (rho * c * S * <v_n^2>), with <v_n^2> = 0.5 * |v_n_peak|^2.
            let (sigma_f, sigma): (Vec<f64>, Vec<f64>) = fs
                .iter()
                .copied()
                .zip(&power)
                .zip(&vn2_int)
                .filter_map(|((f, &w), &ms)| {
                    let denom = 0.5 * rho_f * c_snd * ms;
                    let s = (w.is_finite() && denom > 1e-30).then(|| w / denom)?;
                    (f.is_finite() && s.is_finite()).then_some((f, s))
                })
                .unzip();
            out.push(spec(&c.name, "radiated power".into(), "W", fs.clone(), power));
            out.push(spec(&c.name, "sound power level".into(), "dB", fs.clone(), lw));
            if !sigma.is_empty() {
                out.push(spec(&c.name, "radiation efficiency".into(), "-", sigma_f, sigma));
            }
            Ok((out, field))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FieldResult;

    #[test]
    fn stored_field_values_outside_the_domain_read_back_as_nan() {
        let field = FieldResult { freqs: vec![100.0], values: vec![vec![[1.5, -2.0], [f32::NAN, f32::NAN]]], ..Default::default() };
        let text = serde_json::to_string(&field).unwrap();
        assert!(text.contains("[null,null]"), "a NaN is stored as null: {text}");
        let back: FieldResult = serde_json::from_str(&text).unwrap();
        assert_eq!(back.values[0][0], [1.5, -2.0]);
        assert!(back.values[0][1][0].is_nan() && back.values[0][1][1].is_nan());
    }
}

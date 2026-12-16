//! Time-domain potential-flow hydrodynamics of floating bodies (`hydro_body`): Chrono::FSI-TDPF (HydroChrono).
//!
//! A `hydro_body` is wired by its `body` interface to a rigid body. The hydrodynamic coefficients of that body
//! (hydrostatic stiffness, infinite-frequency added mass, radiation impulse response functions and wave excitation
//! coefficients) come from a HydroChrono / BEMIO `.h5` file computed by a boundary element solver (WAMIT, NEMOH, Capytaine).
//! Chrono::FSI-TDPF then applies, at every step of the multibody system, the force and torque of the water on the body
//!
//! ```text
//!   F = F_hydrostatic + F_excitation(t) + F_radiation(t)            (reference: equilibrium position of the body)
//!   F_hydrostatic = -C_hs · x                                       (C_hs: hydrostatic stiffness, x: 6-DOF displacement)
//!   F_excitation  = Re[ Σ_k  X(ω_k, β) · A_k · exp(i(ω_k t + φ_k)) ]  (regular or irregular linear waves)
//!   F_radiation   = -A_∞ · ẍ  -  ∫_0^t K(t - τ) · ẋ(τ) dτ         (Cummins equation: A_∞ added mass, K the radiation IRF)
//! ```
//!
//! The mass of the body, gravity and all mechanical connections (joints, springs, dampers, power take-off) are those of
//! the model: the body is in hydrostatic equilibrium when its weight equals the buoyancy of the file. Units are SI;
//! forces in N, torques in N·m about the hydrodynamic reference point of the file (or the custom point), z up, still
//! water at z = 0, waves propagate along the direction `direction` measured from +x.
//!
//! Regular wave of height H and period T: amplitude A = H/2, ω = 2π/T. Irregular sea of significant height Hs and peak
//! period Tp: a JONSWAP (peak enhancement γ) or Pierson-Moskowitz spectrum S(ω) sampled with `n_omega` components with random
//! phases from the seed (reproducible).
//!
//! Result channels per component: `surge`, `sway`, `heave` (displacement from the initial position, m),
//! `roll`, `pitch`, `yaw` (deg), `hydro force x/y/z` (N), `hydro torque x/y/z` (N·m), `wave elevation` at the body (m) and
//! the `wave velocity x/y/z` (m/s), the water particle velocity of the undisturbed linear wave at the body position
//! (u = ω A cosh(k(z+h))/sinh(kh) cos(kx − ωt + φ) horizontally, ω A sinh(k(z+h))/sinh(kh) sin(kx − ωt + φ) vertically,
//! summed over the spectral components; extrapolated by the same formulas when the point is above the mean water level).
//!
//! Limits of the current bridge: a radiation force and a wave excitation cannot be switched off separately (Chrono::FSI-TDPF
//! has no such option): 'Still water' removes the excitation, the radiation method chooses RIRF convolution or a
//! state-space approximation. The TDPF step replaces the plain Chrono step: the step size of the study is fixed at assembly.

pub mod bem;
pub mod bem_h5;
pub mod link;

use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Project, StudyKind};
use crate::params::P;
use std::path::PathBuf;

/// Component kind of this module.
pub const KIND: &str = "hydro_body";

/// Whether `kind` is a hydrodynamics component.
pub fn is_hydro(kind: &str) -> bool {
    kind == KIND
}

pub const WAVES: &[&str] = &["Still water", "Regular (Airy)", "Irregular (JONSWAP)", "Irregular (Pierson-Moskowitz)"];
const IRREGULAR: &[&str] = &["Irregular (JONSWAP)", "Irregular (Pierson-Moskowitz)"];
const JONSWAP: &[&str] = &["Irregular (JONSWAP)"];
const WAVY: &[&str] = &["Regular (Airy)", "Irregular (JONSWAP)", "Irregular (Pierson-Moskowitz)"];
pub const RADIATION: &[&str] = &["Convolution (RIRF)", "State-space"];

/// Result channels of a hydrodynamic body: (name, unit).
pub const CHANNELS: &[(&str, &str)] = &[
    ("surge", "m"),
    ("sway", "m"),
    ("heave", "m"),
    ("roll", "deg"),
    ("pitch", "deg"),
    ("yaw", "deg"),
    ("hydro force x", "N"),
    ("hydro force y", "N"),
    ("hydro force z", "N"),
    ("hydro torque x", "N·m"),
    ("hydro torque y", "N·m"),
    ("hydro torque z", "N·m"),
    ("wave elevation", "m"),
    ("wave velocity x", "m/s"),
    ("wave velocity y", "m/s"),
    ("wave velocity z", "m/s"),
];

/// Message of an unavailable TDPF module (names the Chrono build options).
pub const UNAVAILABLE: &str = "time-domain hydrodynamics is not available in this build: Chrono was built without Chrono::FSI-TDPF. Reconfigure Chrono with -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON (needs the HydroChrono-compatible Chrono::FSI-TDPF sources), rebuild Chrono and the bridge";

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `hydro_body`.
    pub struct HydroBodyParams {
        h5: file("Hydrodynamic data file", "Hydrodynamics", "HydroChrono / BEMIO .h5 file (hydrostatics, added mass, radiation IRF, excitation). A relative path is looked up in the working folder, in OMP_HYDRO_DIR and in the Chrono data folder (e.g. fsi-tdpf/sphere_5.0/sphere.h5)", &["h5"])
            .help("Path to the HydroChrono / BEMIO HDF5 (.h5) file containing hydrostatics, infinite-frequency added mass, radiation IRF, and wave excitation coefficients (relative paths resolve in working folder, OMP_HYDRO_DIR, or Chrono data folder)."),
        hydro_name: text("Body name in the file", "Hydrodynamics", "body1")
            .help("Name of the body group in the .h5 file (BEMIO writes body1, body2, ...). The Chrono body is renamed to it."),
        custom_ref: boolean("Custom reference point", "Hydrodynamics", false)
            .help("Off: the hydrodynamic reference point (centre of gravity) stored in the file. On: the point below, in the world frame. The hydrodynamic force and torque act about this point."),
        ref_point: vec3("Reference point", "Hydrodynamics", "m", [0.0; 3])
            .when("custom_ref", &["true"])
            .help("Custom hydrodynamic reference point [m] in world coordinates about which hydrostatic, radiation, and excitation forces and torques act (used when Custom reference point is enabled)."),
        wave: choice("Waves", "Waves", WAVES, WAVES[1])
            .help("Still water: no wave excitation (radiation and hydrostatics stay active). Regular: Airy wave of height H and period T. Irregular: a spectrum with significant height Hs and peak period Tp, sampled with random phases from the seed."),
        height: num("Wave height H / significant height Hs", "Waves", "m", 2.0)
            .when("wave", WAVY)
            .help("Regular wave: crest-to-trough height H (amplitude H/2). Irregular sea: significant wave height Hs = 4·sqrt(m0)."),
        period: num("Wave period T / peak period Tp", "Waves", "s", 8.0)
            .when("wave", WAVY)
            .help("Regular wave period T [s] (ω = 2π/T), or spectral peak period T_p [s] for an irregular JONSWAP / Pierson–Moskowitz sea (> 0; keep study step Δt ≤ T/20)."),
        direction: num("Propagation direction", "Waves", "deg", 0.0)
            .when("wave", WAVY)
            .help("Direction in which the waves travel, from +x about +z."),
        gamma: num("JONSWAP peak enhancement γ", "Waves", "-", 3.3)
            .when("wave", JONSWAP)
            .help("JONSWAP spectral peak enhancement factor γ [-] (≥ 1.0; γ = 3.3 is typical for North Sea spectra, γ = 1.0 reduces to Pierson–Moskowitz)."),
        seed: int("Random seed", "Waves", 42)
            .when("wave", IRREGULAR)
            .help("Seed of the random phases of the irregular sea: the same seed gives the same wave train."),
        n_omega: int("Spectral components", "Waves", 512)
            .when("wave", IRREGULAR)
            .help("Number of discrete frequency components (≥ 8, default 512) used to discretize the irregular wave spectrum S(ω)."),
        depth: num("Water depth", "Waves", "m", 0.0)
            .help("0: the value stored in the file."),
        ramp: num("Wave ramp-up time", "Waves", "s", 0.0)
            .when("wave", WAVY)
            .help("Linear ramp of the excitation from 0 to full strength over this time (avoids the start-up transient). 0: none."),
        radiation: choice("Radiation force", "Radiation", RADIATION, RADIATION[0])
            .help("RIRF convolution: the radiation memory integral of the impulse response function (default, exact for the file). State-space: an exponential-mode approximation of the memory (faster for long runs)."),
        rad_trunc: num("Radiation memory truncation", "Radiation", "s", 0.0)
            .help("Length of the radiation impulse response used in the convolution. 0: the full length stored in the file."),
    }
}

/// Library entry.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "Hydrodynamic Body (TDPF)",
        dim: Dim::D3,
        cat: Cat::Boundary,
        also: &[],
        icon: "≈",
        chrono: "ChFsiSystemTDPF / ChFsiFluidSystemTDPF (HydroChrono time-domain potential flow)",
        description: "Waves and water forces on a floating rigid body from linear potential-flow theory (Cummins equation): hydrostatic restoring force, wave excitation force (still water, regular Airy wave, or an irregular JONSWAP / Pierson-Moskowitz sea with a seed) and radiation force (added mass and memory of the radiated waves, RIRF convolution or state-space), from the hydrodynamic coefficients of a HydroChrono .h5 file of the body. Wire 'body' to the rigid body (its mass, gravity and its joints, springs, dampers and power take-off are those of the model; the body is in equilibrium when the weight equals the buoyancy of the file). The body name in the file must be given. Results: surge, sway, heave, roll, pitch and yaw, the hydrodynamic force and torque, the wave elevation and the water particle velocity of the wave at the body. Needs a Transient study and a Chrono build with Chrono::FSI-TDPF; the step size of the study is also the TDPF step. Linear theory: valid for small motions about the equilibrium position and waves of small steepness.",
        interfaces: vec![interface("body", Domain::Mech, false, Side::Left)],
        params: HydroBodyParams::param_defs(),
    }]
}

/// Per-attribute help overrides for the hydrodynamics domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `hydro_body`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        KIND => Some(
            "Waves and water forces on a floating rigid body from linear potential-flow theory in the time domain (Cummins equation), computed by Chrono::FSI-TDPF. Wire 'body' to the rigid body that floats; its mass, gravity and every joint, spring, damper or power take-off of the model act as usual.\n\n\
- Force on the body: F = F_hydrostatic + F_excitation(t) + F_radiation(t), about the equilibrium position. Hydrostatic restoring force −C_hs·x. Wave excitation: still water, a regular Airy wave of height H and period T, or an irregular JONSWAP / Pierson–Moskowitz sea with significant height Hs, peak period Tp and a random seed (reproducible). Radiation: the infinite-frequency added mass plus the memory integral of the radiation impulse response (RIRF convolution) or a state-space approximation of it. The body is in hydrostatic equilibrium when its weight equals the buoyancy of the data file.\n\
- Data file: a HydroChrono / BEMIO .h5 file written from a boundary-element solution (WAMIT, NEMOH, Capytaine) for the body: hydrostatic stiffness, added mass, radiation impulse response, excitation coefficients. A relative path is looked up in the working folder, in OMP_HYDRO_DIR and in the Chrono data folder. 'Body name in the file' is the body group of the file (body1, …).\n\
- Studies and limits: Transient only. The step of the study is fixed when the model is assembled; the model check warns below 20 steps per wave period. All hydrodynamic bodies of a model share one data file, one sea state and one radiation method. The radiation force and the wave excitation cannot be switched off separately: 'Still water' removes the excitation only. The theory is linear (small motions and waves about the mean wetted surface); it contains no viscous drag and no slamming.\n\
- Needs a Chrono built with Chrono::FSI-TDPF and HDF5; the model check names the missing option when it is not.\n\
- Channels: surge, sway, heave [m] (from the start position), roll, pitch, yaw [deg], hydro force x / y / z [N], hydro torque x / y / z [N·m] (about the reference point of the file, or the custom point), wave elevation [m] and the undisturbed wave velocity x / y / z [m/s] at the body.\n\
- Example: [[example:hydro_sphere_regular_waves]].",
        ),
        _ => None,
    }
}

/// A data file as given in a model: as is, else relative to `OMP_HYDRO_DIR`, else to the Chrono data folder.
pub fn resolve_h5(spec: &str) -> Result<PathBuf, String> {
    let s = spec.trim();
    if s.is_empty() {
        return Err("no hydrodynamic data file (.h5) is given".into());
    }
    let p = PathBuf::from(s);
    if p.is_file() {
        return Ok(p);
    }
    if let Ok(dir) = std::env::var("OMP_HYDRO_DIR") {
        let q = PathBuf::from(dir).join(s);
        if q.is_file() {
            return Ok(q);
        }
    }
    let q = PathBuf::from(crate::chrono::data_dir()).join(s);
    if q.is_file() {
        return Ok(q);
    }
    Err(format!(
        "the hydrodynamic data file '{s}' does not exist (a relative path is looked up in the working folder, in OMP_HYDRO_DIR and in the Chrono data folder)"
    ))
}

/// Checks that `path` starts with the HDF5 signature.
fn is_hdf5_file(path: &std::path::Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 8];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && crate::hdf5::is_hdf5_bytes(&head)
}

/// Model checks of the hydrodynamic bodies.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_hydro(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let mut first: Option<(&crate::model::Component, Vec<String>)> = None;
    for c in &comps {
        let pp = P { comp: c, project: p, case: 0 };
        let err =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        if !crate::chrono::tdpf_available() {
            err(out, UNAVAILABLE.into());
        }
        if p.study.kind != StudyKind::Transient {
            err(out, "hydrodynamics needs a Transient study".into());
        }
        // the file (a path given by a case parameter is checked when the model is built)
        let spec = pp.text("h5");
        match resolve_h5(&spec) {
            Ok(path) if !is_hdf5_file(&path) => {
                err(out, format!("'{}' is not an HDF5 file (a HydroChrono / BEMIO .h5 file is needed)", path.display()))
            }
            Ok(_) => {}
            Err(e) => err(out, e),
        }
        if pp.text("hydro_name").trim().is_empty() {
            err(out, "the name of the body in the data file is empty (BEMIO writes body1, body2, ...)".into());
        }
        let wired = p
            .connections
            .iter()
            .any(|k| (k.a.comp == c.id && k.a.interface == "body") || (k.b.comp == c.id && k.b.interface == "body"));
        if !wired {
            err(out, "wire 'body' to the rigid body that floats".into());
        }
        let wave = pp.choice("wave");
        let num = |k: &str| pp.num(k).ok();
        if WAVY.contains(&wave.as_str()) {
            if num("height").is_some_and(|v| !(v > 0.0)) {
                err(out, "the wave height must be > 0 (choose 'Still water' for no waves)".into());
            }
            match num("period") {
                Some(t) if !(t > 0.0) => err(out, "the wave period must be > 0".into()),
                Some(t) if p.study.dt > t / 20.0 => warn(
                    out,
                    format!(
                        "the step {} s resolves the wave period {t} s with fewer than 20 steps: use a smaller step",
                        crate::model::fmt_num(p.study.dt)
                    ),
                ),
                _ => {}
            }
            if num("ramp").is_some_and(|v| v < 0.0) {
                err(out, "the ramp-up time must be >= 0".into());
            }
        }
        if wave == JONSWAP[0] && num("gamma").is_some_and(|g| !(g >= 1.0)) {
            err(out, "the JONSWAP peak enhancement factor must be >= 1".into());
        }
        if IRREGULAR.contains(&wave.as_str()) && pp.int("n_omega").is_ok_and(|n| n < 8) {
            err(out, "an irregular sea needs at least 8 spectral components (the default is 512)".into());
        }
        if num("depth").is_some_and(|d| d < 0.0) || num("rad_trunc").is_some_and(|d| d < 0.0) {
            err(out, "the water depth and the radiation truncation time must be >= 0".into());
        }
        if !(p.study.dt > 0.0) {
            err(out, "the study step must be > 0".into());
        }
        // all hydrodynamic bodies share one file, sea state and radiation method
        let key: Vec<String> = [
            "h5",
            "wave",
            "height",
            "period",
            "direction",
            "gamma",
            "seed",
            "n_omega",
            "depth",
            "ramp",
            "radiation",
            "rad_trunc",
        ]
        .iter()
        .map(|k| pp.get(k).display())
        .collect();
        if let Some((f, fk)) = &first {
            if *fk != key {
                err(
                    out,
                    format!(
                        "the sea state, file and radiation method are shared by all hydrodynamic bodies: they differ from those of '{}'",
                        f.name
                    ),
                );
            }
        } else {
            first = Some((c, key));
        }
    }
}

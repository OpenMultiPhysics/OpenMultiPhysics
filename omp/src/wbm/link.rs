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

use crate::library::{Cat, CompDef, Dim, Domain, ParamKind, Side, choice, file, num, port, text, vec3};
use crate::model::{FnSpec, Project, Value};
use num_complex::Complex64 as C64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use wbm::model::{Bc, Defaults, Dim as WDim, Exterior, Fluid, Model};

pub fn is_wbm(kind: &str) -> bool {
    kind == "wbm_acoustics"
}

pub const MODES: &[&str] = &["Radiation of the connected body (rigid or FE solid)", "Acoustic model built on the map", "WBM example model", "WBM model file (JSON)"];

/// Acoustic model components (built on the map, wired to an Acoustics (WBM) component).
pub fn is_acoustic(kind: &str) -> bool {
    kind.starts_with("ac_")
}

const BCS: &[&str] = &["Rigid", "Sound-soft (p = 0)", "Impedance", "Normal velocity (vibrating)", "Absorbing (ρc)"];

/// Studies in which the Acoustics (WBM) analysis has its own frequency range (and acoustic
/// excitations can come from the Fourier transform of transient signals).
pub const TRANSIENT_STUDY: &[&str] = &["Transient"];

/// Where the amplitude of an acoustic excitation comes from.
pub const AMP_SOURCES: &[&str] = &["Constant amplitude", "Time history (Fourier transform)", "Study output channel (Fourier transform)"];

/// Attributes giving an acoustic excitation its spectrum in a transient study: a constant
/// amplitude `key`, or the Fourier transform of a time function or of an output channel of the
/// study. `(src, fn, ch)` are the attribute keys of the source choice, the function and the channel.
fn amp_params(group: &'static str, key: &'static str, label: &'static str, unit: &'static str, v: f64, keys: (&'static str, &'static str, &'static str), when: Option<(&'static str, &'static [&'static str])>, default_fn: FnSpec) -> Vec<crate::library::ParamDef> {
    let (src, f, ch) = keys;
    let mut s = choice(src, "Amplitude from", group, AMP_SOURCES, "Constant amplitude")
        .help("Transient study: the excitation of every analysis frequency is the complex Fourier coefficient (amplitude and phase) of a time history — a time function, or an output channel of the transient study such as a body velocity or a load — over the window set on the Acoustics (WBM) component. Other studies use the constant amplitude.");
    let mut a = num(key, label, group, unit, v);
    if let Some((k, vals)) = when {
        s = s.when(k, vals);
        a = a.when(k, vals);
    }
    vec![
        s.when("@study", TRANSIENT_STUDY),
        a.when(src, &["Constant amplitude"]),
        crate::library::func(f, "Time history", group, "t [s]", unit, default_fn).when(src, &["Time history (Fourier transform)"]),
        text(ch, "Output channel", group, "").when(src, &["Study output channel (Fourier transform)"]).help("an output channel of the study as 'Component | channel', as listed in the Plots tab (e.g. 'Box | velocity z'); the part after '|' may be shortened as long as it is unique"),
    ]
}

const NORMAL_VELOCITY: &[&str] = &["Normal velocity (vibrating)"];

fn bc_params(group: &'static str) -> Vec<crate::library::ParamDef> {
    let mut v = vec![
        choice("bc", "Boundary condition", group, BCS, "Rigid").help("Rigid: zero normal velocity. Sound-soft: zero pressure. Impedance: p = Z·vn. Normal velocity: prescribed vibration amplitude (radiation). Absorbing: Z = ρc."),
        num("z_rel", "Impedance (× ρc)", group, "-", 3.0).when("bc", &["Impedance"]),
    ];
    v.extend(amp_params(group, "vn", "Normal velocity amplitude", "m/s", 1e-3, ("vn_src", "vn_fn", "vn_ch"), Some(("bc", NORMAL_VELOCITY)), FnSpec::Sine { amp: 1e-3, freq: 100.0, phase: 0.0, offset: 0.0 }));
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
        _ => "WBM: wave function model",
    }
}

fn ac(kind: &'static str, name: &'static str, icon: &'static str, desc: &'static str, ports: Vec<crate::library::PortDef>, params: Vec<crate::library::ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D3, cat: Cat::Analysis, also: &[Dim::D2], icon, chrono: wbm_object(kind), description: desc, ports, params }
}

fn acoustic_defs() -> Vec<CompDef> {
    let dom = || vec![port("domain", Domain::Acoustic, false, Side::Top)];
    vec![
        ac(
            "ac_domain",
            "Acoustic Fluid Domain",
            "≋",
            "Fluid region of a wave based acoustic model: unbounded (radiation / scattering; truncated by a circle or sphere with outgoing waves outside) or bounded (a rectangular / box cavity). Obstacles, walls, sources, incident waves and microphones are wired to its boundaries port; the Acoustics (WBM) analysis is wired there too.",
            vec![port("boundaries", Domain::Acoustic, true, Side::Bottom)],
            vec![
                choice("adim", "Dimension", "Main", &["2D", "3D"], "2D"),
                choice("region", "Region", "Main", &["Unbounded (radiation / scattering)", "Bounded (cavity)"], "Unbounded (radiation / scattering)"),
                vec3("center", "Center", "Main", "m", [0.0; 3]).when("region", &["Unbounded (radiation / scattering)"]),
                num("radius", "Truncation radius (0: automatic)", "Main", "m", 0.0).when("region", &["Unbounded (radiation / scattering)"]).help("circle / sphere around the obstacles; outgoing wave functions outside"),
                crate::library::int("segments", "Truncation circle segments (2D)", "Main", 24).when("region", &["Unbounded (radiation / scattering)"]).help("the fluid inside the truncation circle is partitioned into convex subdomains bounded by this many arcs"),
                vec3("lo", "Cavity min. corner", "Main", "m", [0.0; 3]).when("region", &["Bounded (cavity)"]),
                vec3("hi", "Cavity max. corner", "Main", "m", [1.0, 1.0, 1.0]).when("region", &["Bounded (cavity)"]),
                num("c", "Speed of sound", "Fluid", "m/s", 340.0),
                num("rho", "Density", "Fluid", "kg/m³", 1.225),
                num("eta", "Loss factor", "Fluid", "-", 0.0),
            ],
        ),
        ac(
            "ac_obstacle",
            "Acoustic Obstacle",
            "●",
            "A scatterer or radiator in the fluid: circle, rectangle or regular polygon (2D), sphere or box (3D), with a boundary condition on its surface.",
            dom(),
            {
                let mut p = vec![
                    choice("shape", "Shape", "Geometry", &["Circle / sphere", "Rectangle / box", "Regular polygon (2D)"], "Circle / sphere"),
                    vec3("center", "Center", "Geometry", "m", [0.0; 3]),
                    num("radius", "Radius", "Geometry", "m", 0.5).when("shape", &["Circle / sphere", "Regular polygon (2D)"]),
                    vec3("size", "Size", "Geometry", "m", [0.5, 0.5, 0.5]).when("shape", &["Rectangle / box"]),
                    crate::library::int("sides", "Number of sides", "Geometry", 6).when("shape", &["Regular polygon (2D)"]),
                    num("phase", "Rotation", "Geometry", "deg", 0.0).when("shape", &["Regular polygon (2D)"]),
                ];
                p.extend(bc_params("Boundary"));
                p
            },
        ),
        ac(
            "ac_wall",
            "Acoustic Wall",
            "▕",
            "Boundary condition on one wall of a bounded (cavity) acoustic domain; walls without one are rigid.",
            dom(),
            {
                let mut p = vec![choice("face", "Wall", "Main", &["x min", "x max", "y min", "y max", "z min", "z max"], "x max")];
                p.extend(bc_params("Main"));
                p
            },
        ),
        ac(
            "ac_source",
            "Acoustic Point Source",
            "◉",
            "Monopole point source (line source in 2D).",
            dom(),
            {
                let mut p = vec![vec3("pos", "Position", "Main", "m", [0.0; 3]), choice("skind", "Strength given as", "Main", &["Amplitude (Pa at 1 m)", "Volume velocity (m³/s)"], "Amplitude (Pa at 1 m)")];
                p.extend(amp_params("Main", "strength", "Strength", "-", 1.0, ("s_src", "s_fn", "s_ch"), None, FnSpec::Sine { amp: 1.0, freq: 100.0, phase: 0.0, offset: 0.0 }));
                p
            },
        ),
        ac(
            "ac_plane_wave",
            "Incident Plane Wave",
            "⇉",
            "Plane wave incident on the obstacles (scattering problems).",
            dom(),
            {
                let mut p = vec![vec3("dir", "Direction", "Main", "-", [1.0, 0.0, 0.0])];
                p.extend(amp_params("Main", "amp", "Amplitude", "Pa", 1.0, ("a_src", "a_fn", "a_ch"), None, FnSpec::Sine { amp: 1.0, freq: 100.0, phase: 0.0, offset: 0.0 }));
                p
            },
        ),
        ac(
            "ac_mic",
            "Microphone",
            "🎤",
            "Field points where SPL is evaluated over the sweep: one point, a list of points, a line array or a circular arc array (one SPL spectrum per point).",
            dom(),
            vec![
                choice("layout", "Microphones", "Main", MIC_LAYOUTS, "Single point").help("one microphone, a typed list of points, equally spaced points on a line, or on a circular arc"),
                vec3("pos", "Position", "Main", "m", [1.0, 0.0, 0.0]).when("layout", &["Single point"]),
                text("points", "Points (x y z; x y z; …)", "Main", "1 0 0; 0 1 0; 0 0 1").when("layout", &["Point list"]).help("x y z of each microphone, separated by semicolons or new lines"),
                vec3("start", "Line start", "Main", "m", [1.0, 0.0, 0.0]).when("layout", &["Line array"]),
                vec3("end", "Line end", "Main", "m", [3.0, 0.0, 0.0]).when("layout", &["Line array"]),
                vec3("center", "Arc center", "Main", "m", [0.0, 0.0, 0.0]).when("layout", &["Arc array"]),
                num("radius", "Arc radius", "Main", "m", 2.0).when("layout", &["Arc array"]),
                vec3("normal", "Arc plane normal", "Main", "-", [0.0, 0.0, 1.0]).when("layout", &["Arc array"]).help("the arc lies in the plane through the center with this normal; angle 0 is along the plane's first in-plane axis (x unless the normal is along x)"),
                num("a0", "Start angle", "Main", "deg", 0.0).when("layout", &["Arc array"]),
                num("a1", "End angle", "Main", "deg", 180.0).when("layout", &["Arc array"]),
                crate::library::int("count", "Number of microphones", "Main", 7).when("layout", &["Line array", "Arc array"]),
            ],
        ),
    ]
}

/// Builds the WBM model of the acoustic components wired to `comp`'s "model" port (constant
/// excitation amplitudes); returns the model and the microphone positions.
pub fn build_model(project: &Project, case: usize, comp: &crate::model::Component) -> Result<(Model, Vec<[f64; 3]>), String> {
    build_model_with(project, case, comp, &|c, key| crate::assemble::P { comp: c, project, case }.num(key).map(|v| C64::new(v, 0.0)))
}

/// The acoustic components wired to `comp`'s "model" port (ids in creation order).
fn acoustic_comps<'a>(project: &'a Project, comp: &crate::model::Component) -> Vec<&'a crate::model::Component> {
    use std::collections::HashSet;
    let mut seen: HashSet<(u32, String)> = HashSet::new();
    let mut stack = vec![(comp.id, "model".to_string())];
    while let Some(e) = stack.pop() {
        if !seen.insert(e.clone()) {
            continue;
        }
        for c in &project.connections {
            if c.a.comp == e.0 && c.a.port == e.1 {
                stack.push((c.b.comp, c.b.port.clone()));
            }
            if c.b.comp == e.0 && c.b.port == e.1 {
                stack.push((c.a.comp, c.a.port.clone()));
            }
        }
    }
    let mut ids: Vec<u32> = seen.iter().map(|(id, _)| *id).filter(|id| *id != comp.id).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.iter().filter_map(|id| project.comp(*id)).filter(|c| is_acoustic(&c.kind)).collect()
}

/// [`build_model`] with the complex excitation amplitudes given by `ex(component, attribute)`
/// ("vn" of vibrating obstacles / walls, "strength" of sources, "amp" of plane waves).
pub fn build_model_with(project: &Project, case: usize, comp: &crate::model::Component, ex: &dyn Fn(&crate::model::Component, &str) -> Result<C64, String>) -> Result<(Model, Vec<[f64; 3]>), String> {
    use wbm::build2d::{self, Poly2, Region2, rect, regular_polygon};
    use wbm::build3d::{self, BoxSpec, ConvexObstacle};
    use wbm::geom::FaceGeom;
    use wbm::model::{Face, PlaneWave, Source, SourceKind, Subdomain};
    // deterministic order (component ids, i.e. creation order)
    let comps: Vec<&crate::model::Component> = acoustic_comps(project, comp);
    let domains: Vec<&&crate::model::Component> = comps.iter().filter(|c| c.kind == "ac_domain").collect();
    let d = match domains.as_slice() {
        [d] => **d,
        [] => return Err("wire an Acoustic Fluid Domain to the model port".into()),
        _ => return Err("only one Acoustic Fluid Domain per model".into()),
    };
    fn mk<'a>(c: &'a crate::model::Component, project: &'a Project, case: usize) -> crate::assemble::P<'a> {
        crate::assemble::P { comp: c, project, case }
    }
    let dp = mk(d, project, case);
    let dim3 = dp.choice("adim") == "3D";
    let fluid = Fluid { c: dp.num("c")?, rho: dp.num("rho")?, eta: dp.num("eta")? };
    let zc = fluid.c * fluid.rho;
    let bc_of = |c: &crate::model::Component| -> Result<Bc, String> {
        let q = mk(c, project, case);
        Ok(match q.choice("bc").as_str() {
            "Sound-soft (p = 0)" => Bc::Pressure { p: C64::new(0.0, 0.0) },
            "Impedance" => Bc::Impedance { z: C64::new(q.num("z_rel")? * zc, 0.0) },
            "Normal velocity (vibrating)" => Bc::Velocity { vn: ex(c, "vn")? },
            "Absorbing (ρc)" => Bc::Absorbing,
            _ => Bc::Rigid,
        })
    };
    let mut m = Model {
        name: d.name.clone(),
        description: String::new(),
        dim: if dim3 { WDim::Three } else { WDim::Two },
        fluid,
        subdomains: vec![],
        exterior: None,
        exteriors: vec![],
        baffle: None,
        fe: None,
        sources: vec![],
        incident: None,
        probes: vec![],
        analytic: None,
        defaults: Defaults::default(),
    };
    let obstacles: Vec<&crate::model::Component> = comps.iter().filter(|c| c.kind == "ac_obstacle").copied().collect();
    if dp.choice("region").starts_with("Unbounded") {
        let center = dp.vec3("center")?;
        // automatic truncation radius: enclose every obstacle with some margin
        let mut reach: f64 = 0.0;
        for o in &obstacles {
            let q = mk(o, project, case);
            let c = q.vec3("center")?;
            let ext = if q.choice("shape") == "Rectangle / box" {
                let s = q.vec3("size")?;
                0.5 * (s[0] * s[0] + s[1] * s[1] + if dim3 { s[2] * s[2] } else { 0.0 }).sqrt()
            } else {
                q.num("radius")?
            };
            let dist = ((c[0] - center[0]).powi(2) + (c[1] - center[1]).powi(2) + if dim3 { (c[2] - center[2]).powi(2) } else { 0.0 }).sqrt();
            reach = reach.max(dist + ext);
        }
        let given = dp.num("radius")?;
        let r = if given > 0.0 { given } else { (reach * 1.2).max(0.2) };
        let circles: Vec<&crate::model::Component> = obstacles.iter().filter(|o| mk(o, project, case).choice("shape") == "Circle / sphere").copied().collect();
        if dim3 {
            if !obstacles.is_empty() && circles.len() == obstacles.len() {
                // spheres: each its own unbounded subdomain (multi-level WBM), exact on the surface
                let mut exts = vec![];
                for o in &circles {
                    let q = mk(o, project, case);
                    let (c, a) = (q.vec3("center")?, q.num("radius")?);
                    exts.push(Exterior::new(c, a).with_faces(vec![Face { geom: FaceGeom::Sphere { c, r: a }, bc: bc_of(o)? }]));
                }
                m.exterior = Some(exts.remove(0));
                m.exteriors = exts;
            } else if obstacles.len() == 1 && mk(obstacles[0], project, case).choice("shape") == "Rectangle / box" {
                let q = mk(obstacles[0], project, case);
                let (c, s) = (q.vec3("center")?, q.vec3("size")?);
                let obs = ConvexObstacle::cuboid([c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[2] - s[2] / 2.0], [c[0] + s[0] / 2.0, c[1] + s[1] / 2.0, c[2] + s[2] / 2.0], bc_of(obstacles[0])?, 1);
                m.subdomains = build3d::sector_partition(&obs, center, r)?;
                m.exterior = Some(Exterior::new(center, r));
            } else {
                return Err("3D unbounded acoustic models take spheres or one box as obstacles".into());
            }
            let v = 2.5 * r.max(reach);
            m.defaults.view = vec![center[0] - v, center[1] - v, center[2] - v, center[0] + v, center[1] + v, center[2] + v];
        } else {
            if obstacles.len() == 1 && circles.len() == 1 && {
                let c = mk(circles[0], project, case).vec3("center")?;
                (c[0] - center[0]).abs() < 1e-12 && (c[1] - center[1]).abs() < 1e-12
            } {
                // a single centered circle: outgoing Hankel waves directly on its surface (exact)
                let a = mk(circles[0], project, case).num("radius")?;
                m.exterior = Some(Exterior::new(center, a).with_faces(vec![Face { geom: FaceGeom::Arc { c: [center[0], center[1]], r: a, t0: 0.0, t1: 2.0 * std::f64::consts::PI }, bc: bc_of(circles[0])? }]));
            } else {
                let mut holes = vec![];
                for o in &obstacles {
                    let q = mk(o, project, case);
                    let c = q.vec3("center")?;
                    let pts = match q.choice("shape").as_str() {
                        "Rectangle / box" => {
                            let s = q.vec3("size")?;
                            rect(c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[0] + s[0] / 2.0, c[1] + s[1] / 2.0)
                        }
                        "Regular polygon (2D)" => regular_polygon([c[0], c[1]], q.num("radius")?, (q.num("sides")? as usize).max(3), q.num("phase")?.to_radians()),
                        _ => regular_polygon([c[0], c[1]], q.num("radius")?, 16, 0.0),
                    };
                    holes.push(Poly2::uniform(pts, bc_of(o)?));
                }
                let segs = (dp.num("segments").unwrap_or(24.0) as usize).max(8);
                m.subdomains = build2d::auto_partition(&Region2 { outer: None, holes, circle: Some(([center[0], center[1]], r, segs)) })?;
                m.exterior = Some(Exterior::new(center, r));
            }
            let v = 2.5 * r.max(reach);
            m.defaults.view = vec![center[0] - v, center[1] - v * 0.8, center[0] + v, center[1] + v * 0.8];
        }
    } else {
        let (lo, hi) = (dp.vec3("lo")?, dp.vec3("hi")?);
        let mut bcs: Vec<Bc> = vec![Bc::Rigid; 6];
        for w in comps.iter().filter(|c| c.kind == "ac_wall") {
            let k = ["x min", "x max", "y min", "y max", "z min", "z max"].iter().position(|f| *f == mk(w, project, case).choice("face")).unwrap_or(1);
            bcs[k] = bc_of(w)?;
        }
        if dim3 {
            if !obstacles.is_empty() {
                return Err("3D cavities do not take obstacles in the map builder".into());
            }
            m.subdomains = build3d::boxes(&[BoxSpec { min: lo, max: hi, bcs: std::array::from_fn(|i| bcs[i].clone()) }]);
            m.defaults.view = vec![lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]];
        } else {
            // rect edges: bottom (y min), right (x max), top (y max), left (x min)
            let outer = Poly2 { pts: rect(lo[0], lo[1], hi[0], hi[1]), bcs: vec![bcs[2].clone(), bcs[1].clone(), bcs[3].clone(), bcs[0].clone()] };
            if obstacles.is_empty() {
                m.subdomains = vec![build2d::convex_polygon(&outer)];
            } else {
                let mut holes = vec![];
                for o in &obstacles {
                    let q = mk(o, project, case);
                    let c = q.vec3("center")?;
                    let pts = if q.choice("shape") == "Rectangle / box" {
                        let s = q.vec3("size")?;
                        rect(c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[0] + s[0] / 2.0, c[1] + s[1] / 2.0)
                    } else {
                        regular_polygon([c[0], c[1]], q.num("radius")?, (q.num("sides").unwrap_or(16.0) as usize).max(3), 0.0)
                    };
                    holes.push(Poly2::uniform(pts, bc_of(o)?));
                }
                m.subdomains = build2d::auto_partition(&Region2 { outer: Some(outer), holes, circle: None })?;
            }
            let pad = 0.05 * ((hi[0] - lo[0]).max(hi[1] - lo[1]));
            m.defaults.view = vec![lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad];
        }
    }
    let _: Vec<Subdomain> = vec![];
    for c in comps.iter().filter(|c| c.kind == "ac_source") {
        let q = mk(c, project, case);
        let kind = if q.choice("skind").starts_with("Volume") { SourceKind::VolumeVelocity } else { SourceKind::Amplitude };
        m.sources.push(Source { pos: q.vec3("pos")?, strength: ex(c, "strength")?, kind });
    }
    if let Some(c) = comps.iter().find(|c| c.kind == "ac_plane_wave") {
        let q = mk(c, project, case);
        let d = q.vec3("dir")?;
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
        m.incident = Some(PlaneWave { dir: [d[0] / l, d[1] / l, d[2] / l], amp: ex(c, "amp")? });
    }
    let mut mics: Vec<[f64; 3]> = vec![];
    for c in comps.iter().filter(|c| c.kind == "ac_mic") {
        mics.extend(mic_points(&mk(c, project, case))?);
    }
    m.probes = mics.clone();
    Ok((m, mics))
}

pub fn defs() -> Vec<CompDef> {
    let mut v = defs_main();
    v.extend(acoustic_defs());
    v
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
        description: "Steady-state acoustic analysis with the wave based method. Either computes the sound radiated by the connected rigid body from its simulated vibration (transient study), or runs a WBM acoustic model over a frequency sweep. Results: SPL at microphones and radiated power versus frequency.",
        ports: vec![port("body", Domain::Mech, false, Side::Left), port("model", Domain::Acoustic, false, Side::Bottom)],
        params: vec![
            choice("mode", "Analysis", "Main", MODES, "Radiation of the connected body (rigid or FE solid)"),
            crate::library::ParamDef {
                key: "example",
                label: "WBM example",
                group: "Main",
                kind: ParamKind::DynChoice(example_titles),
                default: Value::Choice("Pulsating sphere (exact reference)".into()),
                help: "",
                show: Some(("mode", &["WBM example model"])),
                show2: None,
            },
            file("file", "WBM model file", "Main", "WBM model", &["json"]).when("mode", &["WBM model file (JSON)"]),
            num("f_min", "Lowest frequency", "Frequencies", "Hz", 50.0).when("@study", TRANSIENT_STUDY).help("transient study: the acoustic frequencies are set here (the vibration and the acoustic excitations are Fourier transformed at them); other studies use the frequency sweep of the Run Setup"),
            num("f_max", "Highest frequency", "Frequencies", "Hz", 500.0).when("@study", TRANSIENT_STUDY),
            crate::library::int("n_freq", "Number of frequencies", "Frequencies", 12).when("@study", TRANSIENT_STUDY),
            choice("spacing", "Spacing", "Frequencies", &["Linear", "Logarithmic"], "Linear").when("@study", TRANSIENT_STUDY),
            num("t_from", "Fourier transform from", "Frequencies", "s", 0.0).when("@study", TRANSIENT_STUDY).help("only the part of the transient run after this time is Fourier transformed (skip start-up transients); the window then spans to the end of the run"),
            choice("window", "Fourier window", "Frequencies", WINDOWS, "Rectangular").when("@study", TRANSIENT_STUDY).help("Rectangular: plain transform of the window. Hann: tapered (less leakage between frequencies for non-periodic signals), amplitude corrected"),
            num("n_trunc", "Truncation factor N", "Solver", "-", 1.5).help("number of wave functions per wavelength (WBM truncation rule)"),
            text("mics", "Microphones (x y z; x y z; …)", "Microphones", "1 0 0; 0 0 1"),
            num("c", "Speed of sound", "Fluid", "m/s", 343.0).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            num("rho", "Fluid density", "Fluid", "kg/m³", 1.21).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            num("h", "FE element size around the body", "Radiator", "m", 0.03).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            crate::library::int("patches", "Surface patches per direction", "Radiator", 4).when("mode", &["Radiation of the connected body (rigid or FE solid)"]),
            crate::library::boolean("store_fields", "Store pressure fields", "Fields", true).help("store the full pressure field at every analysis frequency for the 3D field viewer (Results → Fields)"),
            crate::library::int("field_res", "Cut-plane resolution", "Fields", 80).when("store_fields", &["true"]).help("Grid points per side of each cut plane through the model (3 orthogonal planes in 3D, the model plane in 2D)."),
        ],
    }]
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

    /// Field values (Re, Im) at `pts` for frequency index `k`; NaN outside the fluid or at
    /// singular points of the wave functions.
    pub fn eval(&self, k: usize, pts: &[[f64; 3]]) -> Vec<[f32; 2]> {
        let Some(sol) = self.0.as_ref().and_then(|s| s.get(k)) else { return vec![[f32::NAN; 2]; pts.len()] };
        let g = FieldGeo { verts: pts.iter().map(|p| v3a(*p)).collect(), src: pts.iter().map(|_| FSrc::Fluid).collect(), tris: vec![], kinds: vec![], lines: vec![], points: vec![] };
        field_values(sol, &g)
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
    for s in &prep.model.sources {
        g.points.push([s.pos[0] as f32, s.pos[1] as f32, s.pos[2] as f32]);
    }
    g
}

/// Field values at the geometry's vertices; points where the evaluation fails (singular
/// points of the wave functions) are NaN.
fn field_values(sol: &wbm::solver::Solution, g: &FieldGeo) -> Vec<[f32; 2]> {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = catch_unwind(AssertUnwindSafe(|| field_values_unchecked(sol, g))).unwrap_or_else(|_| {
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
    });
    std::panic::set_hook(hook);
    r
}

fn field_values_unchecked(sol: &wbm::solver::Solution, g: &FieldGeo) -> Vec<[f32; 2]> {
    let fluid: Vec<usize> = (0..g.verts.len()).filter(|i| matches!(g.src[*i], FSrc::Fluid)).collect();
    let pts: Vec<wbm::geom::V3> = fluid.iter().map(|i| g.verts[*i]).collect();
    let ev = sol.eval_many(&pts);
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
    let p = crate::assemble::P { comp: c, project, case };
    p.num(key).unwrap_or(0.0)
}

/// Frequencies of an Acoustics (WBM) analysis component: its own range in a transient study,
/// otherwise the frequency sweep of the study (in a frequency-domain study the acoustic analysis
/// always runs at exactly the frequencies of the structural response).
pub fn analysis_freqs(project: &Project, case: usize, comp: u32) -> Vec<f64> {
    project.comp(comp).map(|c| freqs(c, project, case)).unwrap_or_default()
}

fn freqs(c: &crate::model::Component, project: &Project, case: usize) -> Vec<f64> {
    let st = &project.study;
    if st.kind != crate::model::StudyKind::Transient {
        return crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    }
    let (a, b) = (param(c, project, case, "f_min").max(1e-3), param(c, project, case, "f_max"));
    let n = (param(c, project, case, "n_freq") as usize).clamp(1, 400);
    let log = crate::assemble::P { comp: c, project, case }.choice("spacing") == "Logarithmic";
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
pub fn mic_points(q: &crate::assemble::P) -> Result<Vec<[f64; 3]>, String> {
    let layout = q.choice("layout");
    let n = q.int("count").unwrap_or(1).max(1) as usize;
    let lerp = |k: usize| if n > 1 { k as f64 / (n - 1) as f64 } else { 0.5 };
    Ok(match layout.as_str() {
        "Point list" => {
            let v = mics(&q.text("points").replace('\n', ";"));
            if v.is_empty() {
                return Err(format!("{}: no microphone points (x y z; x y z; …)", q.comp.name));
            }
            v
        }
        "Line array" => {
            let (a, b) = (q.vec3("start")?, q.vec3("end")?);
            (0..n).map(|k| {
                let s = lerp(k);
                [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])]
            })
            .collect()
        }
        "Arc array" => {
            let (c, r) = (q.vec3("center")?, q.num("radius")?);
            let nv = q.vec3("normal")?;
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
            let (a0, a1) = (q.num("a0")?.to_radians(), q.num("a1")?.to_radians());
            (0..n).map(|k| {
                let t = a0 + lerp(k) * (a1 - a0);
                let (co, si) = (t.cos(), t.sin());
                [c[0] + r * (co * e1[0] + si * e2[0]), c[1] + r * (co * e1[1] + si * e2[1]), c[2] + r * (co * e1[2] + si * e2[2])]
            })
            .collect()
        }
        _ => vec![q.vec3("pos")?],
    })
}

fn mics(t: &str) -> Vec<[f64; 3]> {
    t.split(';')
        .filter_map(|s| {
            let v: Vec<f64> = s.split(|c: char| c == ',' || c.is_whitespace()).filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
            if v.len() >= 3 { Some([v[0], v[1], v[2]]) } else if v.len() == 2 { Some([v[0], v[1], 0.0]) } else { None }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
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
        let mut fr = FieldResult { comp: comp.into(), name: name.into(), unit: "Pa".into(), verts: g.verts.iter().map(|v| f3(*v)).collect(), tris: g.tris.clone(), kinds: g.kinds.clone(), lines: g.lines.clone(), points: g.points.clone(), ..Default::default() };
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

/// Solves a prepared model at every frequency. Frequencies are independent, so they are solved
/// in parallel (in chunks of the thread count, reporting progress after each chunk); `prep_at`
/// gives the prepared model of frequency i (the same mesh and solver cache with, for vibrating
/// surfaces, that frequency's patch velocities).
fn solve_freqs(fs: &[f64], n_trunc: f64, mics: &[[f64; 3]], geo: Option<&FieldGeo>, picks: &[usize], prep_at: &(dyn Fn(usize) -> Arc<wbm::model::Prepared> + Sync), cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<SweepOut, String> {
    use rayon::prelude::*;
    let one = |i: usize| -> Result<(Vec<f64>, f64, Option<(Vec<[f32; 2]>, wbm::solver::Solution)>), String> {
        let sol = wbm::solver::solve(prep_at(i), &wbm::solver::Settings::new(fs[i], n_trunc))?;
        let fv = match geo {
            Some(g) if picks.contains(&i) => Some(field_values(&sol, g)),
            _ => None,
        };
        // singular points (wave-function centers) give NaN instead of aborting the sweep
        let spl = mics
            .iter()
            .map(|m| match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sol.eval(wbm::geom::V3::from_arr(*m)).map(|fp| fp.p))) {
                Ok(Some(p)) => wbm::solver::spl(p),
                _ => f64::NAN,
            })
            .collect();
        let pw = sol.radiated_power().unwrap_or(f64::NAN);
        Ok((spl, pw, fv.map(|v| (v, sol))))
    };
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let chunk = rayon::current_num_threads().max(1);
    // the frequencies of a chunk are factorized at the same time: share the cores of the native sparse solver
    let _share = wbm::sparse::parallel_solves(chunk.min(fs.len()));
    let mut out = SweepOut { spl: vec![vec![]; mics.len()], power: vec![], fields: vec![], sols: vec![] };
    let mut err = None;
    for c0 in (0..fs.len()).step_by(chunk) {
        if cancel.load(Ordering::Relaxed) {
            err = Some(crate::run::STOPPED.to_string());
            break;
        }
        let res: Vec<_> = (c0..(c0 + chunk).min(fs.len())).into_par_iter().map(|i| (i, one(i))).collect();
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
        if err.is_some() {
            break;
        }
        progress((c0 + chunk).min(fs.len()) as f32 / fs.len() as f32);
    }
    std::panic::set_hook(hook);
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Solves the model over the sweep: `models` holds one model for every frequency, or a single
/// model used at all of them (constant excitations). With `store`, the pressure field is kept at
/// every frequency (cut planes of `res` points per side).
#[allow(clippy::too_many_arguments)]
fn sweep(models: &[Model], fs: &[f64], n_trunc: f64, mics: &[[f64; 3]], comp: &str, store: bool, res: usize, field: &mut Option<FieldResult>, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<Vec<Spectrum>, String> {
    let preps: Vec<Arc<wbm::model::Prepared>> = models.iter().map(|m| m.prepare().map(Arc::new)).collect::<Result<_, _>>()?;
    let picks: Vec<usize> = if store { (0..fs.len()).collect() } else { vec![] };
    let geo = (!picks.is_empty()).then(|| field_geometry(&preps[0], res));
    let mut r = solve_freqs(fs, n_trunc, mics, geo.as_ref(), &picks, &|i| preps[if preps.len() == fs.len() { i } else { 0 }].clone(), cancel, progress)?;
    if let Some(g) = &geo {
        *field = Some(r.field(g, comp, "acoustic pressure"));
    }
    let mut out = vec![];
    for (k, m) in mics.iter().enumerate() {
        out.push(spec(comp, format!("SPL at ({}, {}, {})", m[0], m[1], m[2]), "dB", fs.to_vec(), r.spl[k].clone()));
    }
    let power = r.power;
    if power.iter().any(|p| p.is_finite()) {
        let lw: Vec<f64> = power.iter().map(|w| if *w > 0.0 { 10.0 * (w / 1e-12).log10() } else { f64::NAN }).collect();
        out.push(Spectrum { comp: comp.into(), name: "radiated power".into(), unit: "W".into(), freq: fs.to_vec(), data: power });
        out.push(Spectrum { comp: comp.into(), name: "sound power level".into(), unit: "dB".into(), freq: fs.to_vec(), data: lw });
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
        let p = crate::assemble::P { comp: c, project, case };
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
    pub channels: &'a [crate::run::ChannelMeta],
    pub data: &'a [Vec<f64>],
    /// end time of the study (time functions are sampled up to it)
    pub t_end: f64,
}

impl TransientSignals<'_> {
    /// The channel 'Component | name' (the name part may be a unique abbreviation).
    fn channel(&self, spec: &str) -> Result<&[f64], String> {
        let (c, n) = spec.split_once('|').or_else(|| spec.split_once('/')).map(|(a, b)| (a.trim(), b.trim())).unwrap_or(("", spec.trim()));
        let hits: Vec<usize> = (0..self.channels.len()).filter(|i| (c.is_empty() || self.channels[*i].comp == c) && self.channels[*i].name == n).collect();
        let hits = if hits.is_empty() { (0..self.channels.len()).filter(|i| (c.is_empty() || self.channels[*i].comp == c) && self.channels[*i].name.contains(n)).collect() } else { hits };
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
fn excitation(q: &crate::assemble::P, keys: (&str, &str, &str, &str), fs: &[f64], tr: Option<&TransientSignals>, four: &Fourier) -> Result<Vec<C64>, String> {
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

/// Surface of a body split into patches: (OBJ text, patch centroids, outward normals) in world coordinates.
fn body_surface(shape: u8, dims: [f64; 3], pos: [f64; 3], quat: [f64; 4], k: usize) -> (String, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let rot = |v: [f64; 3]| crate::assemble::qrot(quat, v);
    let w = |v: [f64; 3]| {
        let r = rot(v);
        [r[0] + pos[0], r[1] + pos[1], r[2] + pos[2]]
    };
    let mut obj = String::new();
    let mut nv = 0usize;
    let mut cents = vec![];
    let mut normals = vec![];
    let mut quad = |obj: &mut String, nv: &mut usize, name: &str, q: [[f64; 3]; 4], n: [f64; 3]| {
        // one closed shell ("o", for the inside test); each quad is a patch ("g")
        if obj.is_empty() {
            obj.push_str("o body\n");
        }
        obj.push_str(&format!("g {name}\n"));
        let mut c = [0.0; 3];
        for p in q {
            let x = w(p);
            obj.push_str(&format!("v {} {} {}\n", x[0], x[1], x[2]));
            for i in 0..3 {
                c[i] += x[i] * 0.25;
            }
        }
        obj.push_str(&format!("f {} {} {}\nf {} {} {}\n", *nv + 1, *nv + 2, *nv + 3, *nv + 1, *nv + 3, *nv + 4));
        *nv += 4;
        cents.push(c);
        normals.push(rot(n));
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
                    let c = [(q[0][0] + q[2][0]) / 2.0 / s[0] / s[0], (q[0][1] + q[2][1]) / 2.0 / s[1] / s[1], (q[0][2] + q[2][2]) / 2.0 / s[2] / s[2]];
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
                let (a0, a1) = (std::f64::consts::TAU * i as f64 / ns as f64, std::f64::consts::TAU * (i + 1) as f64 / ns as f64);
                let p = |a: f64, z: f64| map([r * a.cos(), r * a.sin(), z]);
                let am = 0.5 * (a0 + a1);
                for j in 0..k {
                    let (z0, z1) = (-l / 2.0 + l * j as f64 / k as f64, -l / 2.0 + l * (j + 1) as f64 / k as f64);
                    quad(&mut obj, &mut nv, &format!("s{i}_{j}"), [p(a0, z0), p(a1, z0), p(a1, z1), p(a0, z1)], map([am.cos(), am.sin(), 0.0]));
                }
                quad(&mut obj, &mut nv, &format!("t{i}"), [map([0.0, 0.0, l / 2.0]), p(a0, l / 2.0), p(a1, l / 2.0), map([0.0, 0.0, l / 2.0])], map([0.0, 0.0, 1.0]));
                quad(&mut obj, &mut nv, &format!("b{i}"), [map([0.0, 0.0, -l / 2.0]), p(a1, -l / 2.0), p(a0, -l / 2.0), map([0.0, 0.0, -l / 2.0])], map([0.0, 0.0, -1.0]));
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
                            let mut q = [mk(u(i), v(j)), mk(u(i + 1), v(j)), mk(u(i + 1), v(j + 1)), mk(u(i), v(j + 1))];
                            if sgn < 0.0 {
                                q.reverse();
                            }
                            let mut n = [0.0; 3];
                            n[axis] = sgn;
                            quad(&mut obj, &mut nv, &format!("f{axis}{}_{i}_{j}", if sgn > 0.0 { "p" } else { "m" }), q, n);
                        }
                    }
                }
            }
        }
    }
    (obj, cents, normals)
}

/// Runs the analysis of component `comp_id`.
#[allow(clippy::too_many_arguments)]
/// What the radiation analysis gets from the structural study.
pub enum Radiator<'a> {
    /// nothing connected
    None,
    /// a rigid body: its shape and dimensions, and its velocity as a transient history (Fourier
    /// transformed) or as complex amplitudes of a frequency-domain study (freqs, [V; Ω])
    Rigid { shape: u8, dims: [f64; 3], pos: [f64; 3], quat: [f64; 4], hist: Option<&'a BodyHistory>, harmonic: Option<&'a (Vec<f64>, Vec<[C64; 6]>)> },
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

impl FlexSurface {
    /// Builds the vibration from a sampled position history of the vertices (transient study):
    /// velocity amplitudes iω·X(f) of the Fourier coefficients X at the frequencies `fs`.
    pub fn from_history(name: &str, verts: Vec<[f64; 3]>, tris: Vec<[u32; 3]>, time: &[f64], pos: &[Vec<[f64; 3]>], fs: &[f64], four: &Fourier) -> FlexSurface {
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

/// Axis-aligned bounding box of points.
fn bbox(v: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    v.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(l, h), p| ([l[0].min(p[0]), l[1].min(p[1]), l[2].min(p[2])], [h[0].max(p[0]), h[1].max(p[1]), h[2].max(p[2])]))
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

/// Runs the Acoustics (WBM) analysis `comp_id`. `rad` is what its 'body' port is connected to,
/// with the vibration computed by the study.
pub fn run(project: &Project, case: usize, comp_id: u32, rad: Radiator, tr: Option<&TransientSignals>, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<(Vec<Spectrum>, Option<FieldResult>), String> {
    let c = project.comp(comp_id).ok_or("component not found")?;
    let p = crate::assemble::P { comp: c, project, case };
    // models saved before "store_fields" kept no fields with field_freqs = 0
    let store = match (c.params.get("store_fields"), c.params.get("field_freqs")) {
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
            // excitation spectra (constant, or Fourier transforms of transient signals)
            let mut amps: std::collections::HashMap<(u32, &str), Vec<C64>> = std::collections::HashMap::new();
            let mut driven = false;
            for a in acoustic_comps(project, c) {
                let q = crate::assemble::P { comp: a, project, case };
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
            let at = |i: usize| move |a: &crate::model::Component, key: &str| -> Result<C64, String> { amps.get(&(a.id, key)).map(|v| v[i]).ok_or_else(|| format!("{}: no amplitude '{key}'", a.name)) };
            let n_models = if driven { fs.len() } else { 1 };
            let mut models = Vec::with_capacity(n_models);
            for i in 0..n_models {
                let (model, m) = build_model_with(project, case, c, &at(i))?;
                if i == 0 && !m.is_empty() {
                    mic = m;
                }
                models.push(model);
            }
            let s = sweep(&models, &fs, n_trunc, &mic, &c.name, store, res, &mut field, cancel, progress)?;
            Ok((s, field))
        }
        "WBM example model" | "WBM model file (JSON)" => {
            let model = if mode == "WBM example model" {
                let t = p.choice("example");
                let ex = wbm::examples::all().into_iter().find(|e| e.title == t).ok_or_else(|| format!("unknown WBM example '{t}'"))?;
                (ex.build)()
            } else {
                let path = p.text("file");
                let s = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                serde_json::from_str::<Model>(&s).map_err(|e| format!("{path}: {e}"))?
            };
            if !model.probes.is_empty() && !p.comp.params.contains_key("mics") {
                mic = model.probes.clone();
            }
            let s = sweep(std::slice::from_ref(&model), &fs, n_trunc, &mic, &c.name, store, res, &mut field, cancel, progress)?;
            Ok((s, field))
        }
        _ => {
            let hh = p.num("h")?;
            let fluid = Fluid { c: p.num("c")?, rho: p.num("rho")?, eta: 0.0 };
            let k = (p.num("patches")? as usize).clamp(1, 8);
            // radiating surface: OBJ with one object per patch, per-frequency patch normal
            // velocities, center and half extent, frequencies, surface velocity spectrum
            let (obj, names, center, ext, fs, vns, vel, label) = match rad {
                Radiator::None => return Err("connect the 'body' port to a rigid body or an FE Solid Part".into()),
                Radiator::Rigid { shape, dims, pos, quat, hist, harmonic } => {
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
                    let (obj, cents, normals) = body_surface(shape, dims, pos, quat, k);
                    let names: Vec<String> = obj.lines().filter(|l| l.starts_with("g ")).map(|l| l[2..].to_string()).collect();
                    let ext = match shape {
                        0 => [dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0],
                        3 => dims,
                        2 => [dims[0].max(dims[1] / 2.0); 3],
                        _ => [dims[0]; 3],
                    };
                    let mut vns: Vec<Vec<(C64, [C64; 3])>> = vec![];
                    let mut vel = vec![];
                    for a in &amps {
                        vel.push((a[0].norm_sqr() + a[1].norm_sqr() + a[2].norm_sqr()).sqrt());
                        vns.push(
                            cents
                                .iter()
                                .zip(&normals)
                                .map(|(cc, n)| {
                                    let r = [cc[0] - pos[0], cc[1] - pos[1], cc[2] - pos[2]];
                                    // v_n = (V + Ω × r) · n
                                    let wxr = [a[4] * r[2] - a[5] * r[1], a[5] * r[0] - a[3] * r[2], a[3] * r[1] - a[4] * r[0]];
                                    let v = [a[0] + wxr[0], a[1] + wxr[1], a[2] + wxr[2]];
                                    (v[0] * n[0] + v[1] * n[1] + v[2] * n[2], v)
                                })
                                .collect(),
                        );
                    }
                    (obj, names, pos, ext, fs, vns, vel, "body velocity amplitude |V|")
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
                        vns.push((0..np).map(|q| {
                            let ar = parea[q].max(1e-300);
                            (acc[q] / ar, [accv[q][0] / ar, accv[q][1] / ar, accv[q][2] / ar])
                        }).collect());
                    }
                    (obj, names, center, ext, fx.freqs.clone(), vns, vel, "surface normal velocity amplitude (RMS)")
                }
            };
            let core = [ext[0] * 1.3 + 2.0 * hh, ext[1] * 1.3 + 2.0 * hh, ext[2] * 1.3 + 2.0 * hh];
            let radius = (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt() * 1.05;
            let patches_at = |fi: usize| -> Vec<wbm::fe::PatchBc> { names.iter().zip(&vns[fi]).map(|(name, vn)| wbm::fe::PatchBc { name: name.clone(), bc: Bc::Velocity { vn: vn.0 }, vel: Some(vn.1) }).collect() };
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
            let prep0 = model.prepare()?;
            let picks: Vec<usize> = if store { (0..fs.len()).collect() } else { vec![] };
            let geo = (!picks.is_empty()).then(|| field_geometry(&prep0, res));
            let mut r = solve_freqs(&fs, n_trunc, &mic, geo.as_ref(), &picks, &|fi| Arc::new(prep0.with_patches(&patches_at(fi))), cancel, progress)?;
            if let Some(g) = &geo {
                field = Some(r.field(g, &c.name, "radiated pressure"));
            }
            let (spl, power) = (r.spl, r.power);
            let mut out = vec![];
            out.push(spec(&c.name, label.into(), "m/s", fs.clone(), vel));
            for (k, m) in mic.iter().enumerate() {
                out.push(spec(&c.name, format!("SPL at ({}, {}, {})", m[0], m[1], m[2]), "dB", fs.clone(), spl[k].clone()));
            }
            let lw: Vec<f64> = power.iter().map(|w| if *w > 0.0 { 10.0 * (w / 1e-12).log10() } else { f64::NAN }).collect();
            out.push(spec(&c.name, "radiated power".into(), "W", fs.clone(), power));
            out.push(spec(&c.name, "sound power level".into(), "dB", fs, lw));
            Ok((out, field))
        }
    }
}

//! Acoustics (WBM) example models: the original WBM application examples, run as an
//! additional analysis or rebuilt on the model map from acoustic components.

use crate::prelude::*;
use omp_core::geom::convert::{box_face_interfaces, rect_edge_interfaces};
use omp_core::library::Domain;

crate::demo_group! {
    pub;
    wbm_radiation: "3D", "Acoustics (WBM)", "Sound radiated by a vibrating box (WBM)", "";
    wbm_example: "3D", "Acoustics (WBM)", "WBM acoustic model sweep (pulsating sphere)", "", Simple;
    wbm_cyl_rigid: "2D", "Acoustics (WBM)", "Rigid cylinder (exact reference)", "", Simple;
    wbm_cyl_soft: "2D", "Acoustics (WBM)", "Sound-soft cylinder (exact reference)", "", Simple;
    wbm_cylinder_boundary_conditions_cases: "2D", "Acoustics (WBM)", "Cylinder in a plane wave - rigid, sound-soft and absorbing boundary conditions against the exact series (2D acoustic WBM, cases)", "", Simple;
    wbm_duct_end_rigid_soft_cases: "2D", "Acoustics (WBM)", "Piston-driven duct with a rigid or a sound-soft end wall - resonances against the plane-wave solution (2D acoustic WBM, cases)", "", Simple;
    wbm_example_models_cases: "2D+3D", "Acoustics (WBM)", "WBM example models - scattering and radiation benchmarks of the wave based method (cases)", "", Simple;
    wbm_pulsating_sphere_transient_sources_cases: "3D", "Acoustics (WBM)", "Pulsating sphere in a transient study - velocity amplitude from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_plane_wave_cylinder_transient_sources_cases: "2D", "Acoustics (WBM)", "Plane wave on a rigid cylinder in a transient study - amplitude from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_monopole_transient_sources_cases: "3D", "Acoustics (WBM)", "Point source in a transient study - strength from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_baffle_piston_transient_sources_cases: "2D", "Acoustics (WBM)", "Strip piston in a baffle in a transient study - wall velocity from a constant, a time history or a study channel (WBM, cases)", "";
    wbm_square_rigid: "2D", "Acoustics (WBM)", "Rigid square cylinder", "";
    wbm_two_cylinders: "2D", "Acoustics (WBM)", "Two rigid cylinders (multiple scattering)", "";
    wbm_resonator2d: "2D", "Acoustics (WBM)", "Helmholtz resonator scatterer", "";
    wbm_sonic_crystal: "2D", "Acoustics (WBM)", "Sonic crystal (3x3 rod array)", "";
    wbm_barrier: "2D", "Acoustics (WBM)", "Noise barrier with line source", "";
    wbm_bassreflex: "2D", "Acoustics (WBM)", "Bass-reflex loudspeaker", "";
    wbm_pulsating_cyl: "2D", "Acoustics (WBM)", "Pulsating cylinder (exact reference)", "", Simple;
    wbm_car2d: "2D", "Acoustics (WBM)", "2D car-like cavity", "", Advanced;
    wbm_duct2d: "2D", "Acoustics (WBM)", "Anechoic duct (exact reference)", "", Simple;
    wbm_sphere_rigid: "3D", "Acoustics (WBM)", "Rigid sphere (exact reference)", "", Simple;
    wbm_sphere_soft: "3D", "Acoustics (WBM)", "Sound-soft sphere (exact reference)", "", Simple;
    wbm_cube_rigid: "3D", "Acoustics (WBM)", "Rigid cube", "";
    wbm_cube_source: "3D", "Acoustics (WBM)", "Monopole next to a rigid cube", "";
    wbm_pulsating_sphere: "3D", "Acoustics (WBM)", "Pulsating sphere (exact reference)", "", Simple;
    wbm_room: "3D", "Acoustics (WBM)", "Room with absorbing wall", "";
    wbm_two_rooms: "3D", "Acoustics (WBM)", "Two rooms coupled by a doorway", "", Advanced;
    wbm_cavity3d: "3D", "Acoustics (WBM)", "Non-convex 3D cavity", "", Advanced;
    wbm_c_shape: "2D", "Acoustics (WBM)", "C-shaped scatterer", "";
    wbm_impedance_sphere: "3D", "Acoustics (WBM)", "Impedance sphere (exact reference)", "";
    wbm_ml_transparent: "2D+3D", "Acoustics (WBM)", "Cylinder + transparent level (exact reference)", "", Advanced;
    wbm_ml_crystal: "2D+3D", "Acoustics (WBM)", "Sonic crystal - 5x5 rigid cylinders", "", Advanced;
    wbm_ml_squares: "2D+3D", "Acoustics (WBM)", "Two square cylinders, one level each", "", Advanced;
    wbm_ml_spheres: "2D+3D", "Acoustics (WBM)", "Three rigid spheres (3D)", "", Advanced;
    wbm_piston_baffle: "2D+3D", "Acoustics (WBM)", "Piston in a rigid baffle (exact reference)", "";
    wbm_hemisphere_baffle: "2D+3D", "Acoustics (WBM)", "Hemisphere on a baffle (exact reference)", "";
    wbm_slit_baffle: "2D+3D", "Acoustics (WBM)", "Diffraction through a slit in a baffle", "";
    wbm_outdoor_barrier: "2D+3D", "Acoustics (WBM)", "Outdoor noise barrier on rigid ground", "";
    wbm_engine_block: "3D", "Acoustics (WBM)", "Engine block radiation", "", Advanced;
    wbm_gearbox: "3D", "Acoustics (WBM)", "Ribbed gearbox housing", "", Advanced;
    wbm_cats_eye: "3D", "Acoustics (WBM)", "Cat's eye scattering", "";
    wbm_fe_sphere: "3D", "Acoustics (WBM)", "Rigid sphere via FE-WB (exact reference)", "", Advanced;
    wbm_fe_monopole: "3D", "Acoustics (WBM)", "Monopole inside the FE region (exact reference)", "", Advanced;
}

/// Turns a `wbm::examples::Example::title` into a cross-platform filename-safe `Project::name`.
fn clean_wbm_title(title: &str) -> String {
    title.replace(": ", " - ").replace('×', "x").replace('–', "-").replace('§', "sec. ")
}

/// Example model running one of the original WBM application examples (by id) as an
/// additional analysis: frequency sweep around the example's own frequency range, SPL at its
/// probes, radiated power and pressure fields for the 3D field viewer.
pub fn wbm_demo(id: &str) -> Project {
    let ex = ::wbm::examples::all().into_iter().find(|e| e.id == id).expect("WBM example");
    let m = (ex.build)();
    let d = &m.defaults;
    let (lo, hi) = if d.f_max > d.f_min && d.f_min > 0.0 { (d.f_min, d.f_max) } else { (d.freq * 0.5, d.freq * 1.5) };
    // microphones at the model's own probe points (else one point beside the model)
    let mics = if m.probes.is_empty() {
        let bb = m.prepare().map(|p| p.extent()).ok();
        let x =
            bb.map(|b| b.max.x + 0.25 * (b.max.x - b.min.x).abs().max(0.1)).filter(|x| x.is_finite()).unwrap_or(1.5);
        format!("{x} 0.013 0.011")
    } else {
        m.probes.iter().map(|p| format!("{} {} {}", p[0], p[1], p[2])).collect::<Vec<_>>().join("; ")
    };
    let mut b = B::new(
        &clean_wbm_title(ex.title),
        &format!(
            "{} — {} (from the WBM acoustics application). The Acoustics (WBM) component sweeps the model over frequency; Results show SPL at the model's probes, radiated power and the pressure field on cut planes and boundary surfaces (Fields tab).",
            ex.title, m.description
        ),
    );
    b.add(
        "wbm_acoustics",
        "Acoustics",
        360.0,
        200.0,
        &[
            ("mics", Value::Text(mics)),
            ("mode", ch("WBM example model")),
            ("example", ch(ex.title)),
            ("n_trunc", n(d.n_trunc.max(1.0))),
        ],
    );
    acoustic_sweep(&mut b.p, lo, hi, 6);
    b.p
}

/// One component of a map-built acoustic model: kind, name, attributes, and optional geometry asset.
pub struct AcPart {
    pub kind: &'static str,
    pub name: String,
    pub params: Vec<(&'static str, Value)>,
    pub geom: Option<GeometryAsset>,
}

pub fn ac_part(kind: &'static str, name: &str, params: Vec<(&'static str, Value)>) -> AcPart {
    AcPart { kind, name: name.into(), params, geom: None }
}

pub fn ac_part_geom(kind: &'static str, name: &str, params: Vec<(&'static str, Value)>, geom: GeometryAsset) -> AcPart {
    AcPart { kind, name: name.into(), params, geom: Some(geom) }
}

/// A WBM example rebuilt on the model map from acoustic components (fluid domain, obstacles /
/// walls, sources, incident wave, microphones) wired to the Acoustics (WBM) analysis; the
/// frequency range and microphones are those of the WBM application's example `id`.
pub fn wbm_map(id: &str, domain: Vec<(&'static str, Value)>, parts: Vec<AcPart>) -> Project {
    wbm_map_geom(id, domain, None, parts, &[])
}

/// [`wbm_map`] with an optional [`GeometryAsset`] on the domain and explicit wiring `links` of
/// `(child_index, parent_index_or_none_for_domain, parent_interface)` (e.g. a wall wired to a
/// cavity face on the domain, an edge of an obstacle/block, or `"walls"` on a baffle).
pub fn wbm_map_geom(
    id: &str,
    domain: Vec<(&'static str, Value)>,
    dom_geom: Option<GeometryAsset>,
    parts: Vec<AcPart>,
    links: &[(usize, Option<usize>, &str)],
) -> Project {
    let ex = ::wbm::examples::all().into_iter().find(|e| e.id == id).expect("WBM example");
    let m = (ex.build)();
    let d = &m.defaults;
    let (lo, hi) = if d.f_max > d.f_min && d.f_min > 0.0 { (d.f_min, d.f_max) } else { (d.freq * 0.5, d.freq * 1.5) };
    let mut b = B::new(
        &clean_wbm_title(ex.title),
        &format!(
            "{} Built on the model map: an Acoustic Fluid Domain with obstacles, walls, blocks or a baffle, sources, an incident wave and microphones wired to it, analysed by the Acoustics (WBM) component (frequency sweep, SPL at the microphones, pressure fields).",
            m.description
        ),
    );
    let dom = b.add("ac_domain", "Fluid", 380.0, 320.0, &domain);
    if let Some(g) = dom_geom {
        b.set_geom(dom, g);
    }
    let mut all = parts;
    // all probe points of the original model in one Microphone component
    match m.probes.len() {
        0 => {}
        1 => all.push(ac_part("ac_mic", "Mic", vec![("pos", v3(m.probes[0][0], m.probes[0][1], m.probes[0][2]))])),
        _ => {
            let pts = m.probes.iter().map(|p| format!("{} {} {}", p[0], p[1], p[2])).collect::<Vec<_>>().join("; ");
            all.push(ac_part(
                "ac_mic",
                "Microphones",
                vec![("layout", ch("Point list")), ("points", Value::Text(pts))],
            ));
        }
    }
    let count = all.len().max(1);
    let mut ids = Vec::with_capacity(all.len());
    for (k, part) in all.into_iter().enumerate() {
        let x = 80.0 + 600.0 * k as f32 / (count as f32 - 1.0).max(1.0);
        let cid = b.add(part.kind, &part.name, x, 130.0, &part.params);
        if let Some(g) = part.geom {
            b.set_geom(cid, g);
        }
        ids.push(cid);
    }
    for (k, id) in ids.iter().enumerate() {
        match links.iter().find(|(child, _, _)| *child == k) {
            Some((_, Some(parent), iface)) => b.con(*id, "domain", ids[*parent], iface),
            Some((_, None, iface)) => b.con(*id, "domain", dom, iface),
            None => b.con(*id, "domain", dom, "boundaries"),
        }
    }
    let ac = b.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(d.n_trunc.max(1.0)))],
    );
    b.con(ac, "model", dom, "boundaries");
    acoustic_sweep(&mut b.p, lo, hi, 6);
    b.p
}

/// Study of an acoustic-only model: a frequency-domain study (no structural DOF) whose sweep
/// is the acoustic analysis frequencies.
pub fn acoustic_sweep(p: &mut Project, lo: f64, hi: f64, n: usize) {
    let s = &mut p.study;
    s.kind = omp_core::model::StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = lo;
    s.f_max = hi;
    s.n_freq = n;
    s.freq_log = false;
}

/// Helpers for map-built acoustic models.
pub fn ac_dom2(radius: f64) -> Vec<(&'static str, Value)> {
    vec![("adim", ch("2D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(radius))]
}
pub fn ac_dom3(radius: f64) -> Vec<(&'static str, Value)> {
    vec![("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(radius))]
}
/// Unbounded 3D domain whose obstacles are meshed with finite elements near the model (hybrid FE–WB).
pub fn ac_dom_fe(radius: f64, core: f64, h: f64, layers: i64) -> Vec<(&'static str, Value)> {
    vec![
        ("adim", ch("3D")),
        ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
        ("radius", n(radius)),
        ("fe_core", v3(core, core, core)),
        ("fe_h", n(h)),
        ("fe_layers", i(layers)),
    ]
}
/// Bounded cavity domain (2D or 3D); geometry comes from the domain's Geometry Asset or wired Acoustic Blocks.
pub fn ac_cavity(dim: &'static str) -> Vec<(&'static str, Value)> {
    vec![("adim", ch(dim)), ("region", ch("Bounded (cavity)"))]
}
pub fn ac_circle2(name: &str, c: [f64; 2], r: f64, bc: &str) -> AcPart {
    ac_part_geom("ac_obstacle", name, vec![("bc", ch(bc))], circle_asset(name, c, r))
}
pub fn ac_sphere3(name: &str, c: [f64; 3], r: f64, bc: &str) -> AcPart {
    ac_part_geom("ac_obstacle", name, vec![("bc", ch(bc))], sphere_asset(name, c, r))
}
pub fn ac_rect2(name: &str, c: [f64; 2], size: [f64; 2], bc: &str) -> AcPart {
    ac_part_geom("ac_obstacle", name, vec![("bc", ch(bc))], rect_asset(name, c, size, 0.0))
}
pub fn ac_box3(name: &str, c: [f64; 3], size: [f64; 3], bc: &str) -> AcPart {
    ac_part_geom("ac_obstacle", name, vec![("bc", ch(bc))], box_asset(name, c, size, [0.0; 3]))
}
pub fn ac_polygon(name: &str, pts: &[[f64; 2]], bc: &str) -> AcPart {
    ac_part_geom("ac_obstacle", name, vec![("bc", ch(bc))], poly_asset(name, pts.to_vec()))
}
pub fn ac_wave(d: [f64; 3]) -> AcPart {
    ac_part("ac_plane_wave", "Plane wave", vec![("dir", v3(d[0], d[1], d[2])), ("amp", n(1.0))])
}
/// Monopole (3D) / line (2D) source of pressure amplitude `amp` (Pa at 1 m).
pub fn ac_monopole(name: &str, pos: [f64; 3], amp: f64) -> AcPart {
    ac_part(
        "ac_source",
        name,
        vec![("pos", v3(pos[0], pos[1], pos[2])), ("strength", n(amp)), ("skind", ch("Amplitude (Pa at 1 m)"))],
    )
}
pub fn ac_wall(name: &str, bc: Vec<(&'static str, Value)>) -> AcPart {
    ac_part("ac_wall", name, bc)
}
/// 3D box Geometry Asset with `"x min"`..`"z max"` acoustic face interfaces.
pub fn box_cavity_asset(name: &str, lo: [f64; 3], hi: [f64; 3]) -> GeometryAsset {
    let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let sz = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let mut a = box_asset(name, ctr, sz, [0.0; 3]);
    a.interfaces =
        box_face_interfaces(ctr, sz, ["x min", "x max", "y min", "y max", "z min", "z max"], Some(Domain::Acoustic));
    a
}
/// 2D rectangle Geometry Asset with `"x min"`..`"y max"` acoustic edge interfaces.
pub fn rect_cavity_asset(name: &str, lo: [f64; 2], hi: [f64; 2]) -> GeometryAsset {
    let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
    let sz = [hi[0] - lo[0], hi[1] - lo[1]];
    let mut a = rect_asset(name, ctr, sz, 0.0);
    a.interfaces = rect_edge_interfaces(ctr, sz, 0.0, ["x min", "x max", "y min", "y max"], Some(Domain::Acoustic));
    a
}
/// Named 2D line interface on edge `edge_1based` (1-based) of polygon `pts`.
pub fn poly_edge_iface(name: &str, pts: &[[f64; 2]], edge_1based: usize) -> GeomInterfaceDef {
    let a = pts[edge_1based - 1];
    let b = pts[edge_1based % pts.len()];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = (dx * dx + dy * dy).sqrt().max(1e-12);
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Line,
        selectors: vec![GeomSelector::Plane {
            point: [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.0],
            normal: [dy / len, -dx / len, 0.0],
            tol: 1e-6 * (1.0 + len),
        }],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Acoustic),
    }
}

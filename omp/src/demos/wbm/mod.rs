//! Acoustics (WBM) example models: the original WBM application examples, run as an
//! additional analysis or rebuilt on the model map from acoustic components.

use super::*;

pub mod wbm_radiation;
pub mod wbm_example;
pub mod wbm_cyl_rigid;
pub mod wbm_cyl_soft;
pub mod wbm_square_rigid;
pub mod wbm_two_cylinders;
pub mod wbm_resonator2d;
pub mod wbm_sonic_crystal;
pub mod wbm_barrier;
pub mod wbm_bassreflex;
pub mod wbm_pulsating_cyl;
pub mod wbm_car2d;
pub mod wbm_duct2d;
pub mod wbm_sphere_rigid;
pub mod wbm_sphere_soft;
pub mod wbm_cube_rigid;
pub mod wbm_cube_source;
pub mod wbm_pulsating_sphere;
pub mod wbm_room;
pub mod wbm_two_rooms;
pub mod wbm_cavity3d;
pub mod wbm_c_shape;
pub mod wbm_impedance_sphere;
pub mod wbm_ml_transparent;
pub mod wbm_ml_crystal;
pub mod wbm_ml_squares;
pub mod wbm_ml_spheres;
pub mod wbm_piston_baffle;
pub mod wbm_hemisphere_baffle;
pub mod wbm_slit_baffle;
pub mod wbm_outdoor_barrier;
pub mod wbm_engine_block;
pub mod wbm_gearbox;
pub mod wbm_cats_eye;
pub mod wbm_fe_sphere;
pub mod wbm_fe_monopole;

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
        let x = bb.map(|b| b.max.x + 0.25 * (b.max.x - b.min.x).abs().max(0.1)).filter(|x| x.is_finite()).unwrap_or(1.5);
        format!("{x} 0.013 0.011")
    } else {
        m.probes.iter().map(|p| format!("{} {} {}", p[0], p[1], p[2])).collect::<Vec<_>>().join("; ")
    };
    let mut b = B::new(ex.title, &format!("{} — {} (from the WBM acoustics application). The Acoustics (WBM) component sweeps the model over frequency; Results show SPL at the model's probes, radiated power and the pressure field on cut planes and boundary surfaces (Fields tab).", ex.title, m.description));
    b.add(
        "wbm_acoustics",
        "Acoustics",
        360.0,
        200.0,
        &[("mics", Value::Text(mics)), ("mode", ch("WBM example model")), ("example", ch(ex.title)), ("n_trunc", n(d.n_trunc.max(1.0)))],
    );
    acoustic_sweep(&mut b.p, lo, hi, 6);
    b.p
}

/// One component of a map-built acoustic model: (kind, name, attributes).
pub type AcPart = (&'static str, String, Vec<(&'static str, Value)>);

/// A WBM example rebuilt on the model map from acoustic components (fluid domain, obstacles /
/// walls, sources, incident wave, microphones) wired to the Acoustics (WBM) analysis; the
/// frequency range and microphones are those of the WBM application's example `id`.
pub fn wbm_map(id: &str, domain: Vec<(&'static str, Value)>, parts: Vec<AcPart>) -> Project {
    wbm_map_linked(id, domain, parts, &[])
}

/// [`wbm_map`] with parts wired to other parts instead of to the domain: `links` holds
/// (child, parent) pairs of indices into `parts`, e.g. a wall on an obstacle's edges, on the face of a
/// block or on a strip of a baffle (the child's domain interface goes to the parent's walls interface).
pub fn wbm_map_linked(id: &str, domain: Vec<(&'static str, Value)>, parts: Vec<AcPart>, links: &[(usize, usize)]) -> Project {
    let ex = ::wbm::examples::all().into_iter().find(|e| e.id == id).expect("WBM example");
    let m = (ex.build)();
    let d = &m.defaults;
    let (lo, hi) = if d.f_max > d.f_min && d.f_min > 0.0 { (d.f_min, d.f_max) } else { (d.freq * 0.5, d.freq * 1.5) };
    let mut b = B::new(ex.title, &format!("{} Built on the model map: an Acoustic Fluid Domain with obstacles, walls, blocks or a baffle, sources, an incident wave and microphones wired to it, analysed by the Acoustics (WBM) component (frequency sweep, SPL at the microphones, pressure fields).", m.description));
    let dom = b.add("ac_domain", "Fluid", 380.0, 320.0, &domain);
    let mut all = parts;
    // all probe points of the original model in one Microphone component
    match m.probes.len() {
        0 => {}
        1 => all.push(("ac_mic", "Mic".into(), vec![("pos", v3(m.probes[0][0], m.probes[0][1], m.probes[0][2]))])),
        _ => {
            let pts = m.probes.iter().map(|p| format!("{} {} {}", p[0], p[1], p[2])).collect::<Vec<_>>().join("; ");
            all.push(("ac_mic", "Microphones".into(), vec![("layout", ch("Point list")), ("points", Value::Text(pts))]));
        }
    }
    let count = all.len().max(1);
    let mut ids = Vec::with_capacity(all.len());
    for (k, (kind, name, prm)) in all.iter().enumerate() {
        let x = 80.0 + 600.0 * k as f32 / (count as f32 - 1.0).max(1.0);
        ids.push(b.add(kind, name, x, 130.0, prm));
    }
    for (k, id) in ids.iter().enumerate() {
        match links.iter().find(|(child, _)| *child == k) {
            Some((_, parent)) => b.con(*id, "domain", ids[*parent], "walls"),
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
    s.kind = crate::model::StudyKind::Frequency;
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
    vec![("adim", ch("3D")), ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")), ("radius", n(radius)), ("fe_core", v3(core, core, core)), ("fe_h", n(h)), ("fe_layers", i(layers))]
}
/// Bounded cavity domain (2D or 3D); the cells and walls are separate components.
pub fn ac_cavity(dim: &'static str) -> Vec<(&'static str, Value)> {
    vec![("adim", ch(dim)), ("region", ch("Bounded (cavity)"))]
}
pub fn ac_circle(name: &str, c: [f64; 3], r: f64, bc: &str) -> AcPart {
    ("ac_obstacle", name.into(), vec![("shape", ch("Circle / sphere")), ("center", v3(c[0], c[1], c[2])), ("radius", n(r)), ("bc", ch(bc))])
}
pub fn ac_box(name: &str, c: [f64; 3], size: [f64; 3], bc: &str) -> AcPart {
    ("ac_obstacle", name.into(), vec![("shape", ch("Rectangle / box")), ("center", v3(c[0], c[1], c[2])), ("size", v3(size[0], size[1], size[2])), ("bc", ch(bc))])
}
/// Polygon obstacle from its vertices (relative to its center, which is the origin here).
pub fn ac_polygon(name: &str, pts: &[[f64; 2]], bc: &str) -> AcPart {
    ("ac_obstacle", name.into(), vec![("shape", ch("Polygon (vertex list, 2D)")), ("vertices", Value::Text(vertex_text(pts))), ("bc", ch(bc))])
}
/// `x y; x y; …` text of a vertex list (shortest exact representation of every number).
pub fn vertex_text(pts: &[[f64; 2]]) -> String {
    pts.iter().map(|p| format!("{} {}", p[0], p[1])).collect::<Vec<_>>().join("; ")
}
pub fn ac_wave(d: [f64; 3]) -> AcPart {
    ("ac_plane_wave", "Plane wave".into(), vec![("dir", v3(d[0], d[1], d[2])), ("amp", n(1.0))])
}
/// Monopole (3D) / line (2D) source of pressure amplitude `amp` (Pa at 1 m).
pub fn ac_monopole(name: &str, pos: [f64; 3], amp: f64) -> AcPart {
    ("ac_source", name.into(), vec![("pos", v3(pos[0], pos[1], pos[2])), ("strength", n(amp)), ("skind", ch("Amplitude (Pa at 1 m)"))])
}
/// Wall condition on edges `first..=last` (counted from 1) of the polygon it is wired to.
pub fn ac_edges(name: &str, first: i64, last: i64, bc: Vec<(&'static str, Value)>) -> AcPart {
    let mut p = vec![("face", ch("Polygon edges (2D)")), ("edge", i(first)), ("edge_last", i(last))];
    p.extend(bc);
    ("ac_wall", name.into(), p)
}

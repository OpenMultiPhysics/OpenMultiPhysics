//! Gearbox housing radiation: an FE Solid Part (the WBM application's ribbed gearbox geometry)
//! bolted down at its base flange and excited by the gear-mesh force at its bearing bosses, in a
//! frequency-domain study; the Acoustics (WBM) analysis computes the radiated sound from the
//! surface vibration of the part.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomFeature, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{Project, StudyKind, Value};

fn bx(lo: [f64; 3], hi: [f64; 3]) -> GeomFeature {
    geom_union(GeomOp::Box {
        center: pv3([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]),
        size: pv3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]),
        rot_deg: pv3([0.0; 3]),
    })
}
fn cyl(a: [f64; 3], b: [f64; 3], r: f64) -> GeomFeature {
    geom_union(GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) })
}

pub fn build() -> Project {
    let mut m = B::new(
        "Ribbed gearbox housing",
        "Vibro-acoustics of a gearbox housing (the geometry of the WBM application's ribbed gearbox example — casing with ten stiffening ribs, bearing bosses, shafts, inspection cover and base flange — rebuilt from solid primitives in an FE Solid Part, cast iron, tetrahedral mesh; the casing is solid, not a thin-walled shell, so it is far stiffer than a real housing and its wall modes are missing). The base flange is bolted down; the gear-mesh force (300 N on the input boss, 300 N in anti-phase on the output boss) excites the housing. The steady-state frequency-domain study computes the forced vibration from 100 to 800 Hz, and the Acoustics (WBM) analysis wired to the FE part computes the sound it radiates (SPL at four microphones, sound power, pressure fields).",
    );
    let mut f = vec![bx([-0.20, -0.14, -0.15], [0.20, 0.14, 0.12]), bx([-0.12, -0.09, 0.12], [0.12, 0.09, 0.16])];
    for x in [-0.16, -0.08, 0.0, 0.08, 0.16] {
        f.push(bx([x - 0.012, 0.14, -0.13], [x + 0.012, 0.18, 0.10]));
        f.push(bx([x - 0.012, -0.18, -0.13], [x + 0.012, -0.14, 0.10]));
    }
    f.push(cyl([-0.10, -0.14, 0.02], [-0.10, -0.21, 0.02], 0.065));
    f.push(cyl([0.10, 0.14, -0.05], [0.10, 0.21, -0.05], 0.075));
    f.push(cyl([-0.10, -0.21, 0.02], [-0.10, -0.30, 0.02], 0.025));
    f.push(cyl([0.10, 0.21, -0.05], [0.10, 0.31, -0.05], 0.03));
    f.push(bx([-0.22, -0.16, -0.19], [0.22, 0.16, -0.15]));
    let interfaces = vec![
        geom_iface("surface", GeomEntityKind::Face, GeomSelector::All),
        plane_iface("base", [0.0, 0.0, -0.19], [0.0, 0.0, 1.0]),
        box_iface("input boss", [-0.17, -0.215, -0.05], [-0.03, -0.14, 0.09]),
        box_iface("output boss", [0.02, 0.14, -0.13], [0.18, 0.215, 0.03]),
    ];
    let gb = m.add("fe_solid", "Housing", 300.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("E", n(1.1e11)), ("nu", n(0.28)), ("rho", n(7200.0)), ("gravity", b(false))]);
    let asset = GeometryAsset { name: "Housing".into(), dim: GeomDim::D3, features: f, interfaces, ..Default::default() };
    m.set_geom_mesh(gb, asset, ElemShape::Tet4, 0.024, 0.012, 1.4);
    let base = m.add("fixed_support", "Bolted base", 300.0, 380.0, &[]);
    m.con(base, "to", gb, "base");
    let fi = m.add("force", "Mesh force (input)", 100.0, 120.0, &[("dir", v3(0.0, 0.0, 300.0))]);
    m.con(fi, "to", gb, "input boss");
    let fo = m.add("force", "Mesh force (output)", 100.0, 280.0, &[("dir", v3(0.0, 0.0, 300.0)), ("phase", n(180.0))]);
    m.con(fo, "to", gb, "output boss");
    let ac = m.add(
        "wbm_acoustics",
        "Acoustics",
        520.0,
        200.0,
        &[("mode", ch("Radiation of the connected body (rigid or FE solid)")), ("mics", Value::Text("0.8 0 0; 0 0.8 0; 0 0 0.8; 0.5 0.5 0.5".into())), ("h", n(0.025)), ("patches", i(4)), ("n_trunc", n(1.5))],
    );
    m.con(ac, "body", gb, "surface");
    let s = &mut m.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 100.0;
    s.f_max = 800.0;
    s.n_freq = 8;
    s.loss_factor = 0.02;
    m.p
}

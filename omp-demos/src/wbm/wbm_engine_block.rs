//! Engine block radiation: an FE Solid Part (the WBM application's inline-four engine geometry)
//! shaken by its second-order inertia force in a frequency-domain study; the Acoustics (WBM)
//! analysis takes the surface vibration of the part and computes the radiated sound.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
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

/// The inline-four engine of the WBM examples (crankshaft along x), as solid primitives.
pub fn engine_features() -> Vec<GeomFeature> {
    let mut f = vec![
        bx([-0.25, -0.13, -0.05], [0.25, 0.13, 0.20]),
        bx([-0.25, -0.15, -0.15], [0.25, 0.15, -0.05]),
        bx([-0.22, -0.12, -0.26], [0.18, 0.12, -0.15]),
        bx([-0.25, -0.12, 0.20], [0.25, 0.12, 0.28]),
        bx([-0.23, -0.09, 0.28], [0.23, 0.09, 0.33]),
        bx([0.25, -0.12, -0.12], [0.29, 0.12, 0.25]),
        cyl([0.29, 0.0, -0.05], [0.33, 0.0, -0.05], 0.08),
        cyl([-0.25, 0.0, -0.03], [-0.33, 0.0, -0.03], 0.17),
    ];
    for x in [-0.18, -0.06, 0.06, 0.18] {
        f.push(cyl([x, 0.10, 0.24], [x, 0.21, 0.24], 0.03));
        f.push(cyl([x, -0.10, 0.23], [x, -0.19, 0.23], 0.028));
    }
    f.push(bx([-0.24, 0.19, 0.17], [0.24, 0.26, 0.29]));
    f.push(cyl([-0.22, -0.20, 0.20], [0.22, -0.20, 0.20], 0.04));
    f.push(cyl([0.21, -0.20, 0.20], [0.21, -0.20, -0.10], 0.035));
    f.push(cyl([0.12, 0.20, 0.05], [0.26, 0.20, 0.05], 0.06));
    f.push(bx([0.12, 0.13, 0.0], [0.26, 0.16, 0.10]));
    f.push(bx([0.0, 0.15, -0.10], [0.08, 0.19, 0.0]));
    f.push(bx([0.0, -0.19, -0.10], [0.08, -0.15, 0.0]));
    f
}

pub fn build() -> Project {
    let mut m = B::new(
        "Engine block radiation",
        "Vibro-acoustics of an inline-four engine (the geometry of the WBM application's engine block example, rebuilt from solid primitives in an FE Solid Part, aluminium, tetrahedral mesh; the block is solid, not cast with thin walls and water jackets, so it is stiffer than a real engine). The engine rests on its two mount pads (vertical supports) and is shaken by its second-order inertia force (vertical, 800 N, along the crank axis). The steady-state frequency-domain study computes its forced vibration from 50 to 600 Hz; the Acoustics (WBM) analysis is wired to the FE part and turns the surface normal velocities into the radiated sound (hybrid FE–wave based method): SPL at four microphones, radiated power and pressure fields.",
    );
    let interfaces = vec![
        geom_iface("surface", GeomEntityKind::Face, GeomSelector::All),
        GeomInterfaceDef {
            name: "crank axis".into(),
            entity_kind: GeomEntityKind::Volume,
            selectors: vec![GeomSelector::Box { min: [-0.24, -0.04, -0.09], max: [0.24, 0.04, -0.01] }],
            surface_only: false,
            frame_axis: None,
            default_domain: None,
        },
        box_iface("mount right", [-0.001, 0.185, -0.101], [0.081, 0.191, 0.001]),
        box_iface("mount left", [-0.001, -0.191, -0.101], [0.081, -0.185, 0.001]),
    ];
    let eng = m.add("fe_solid", "Engine", 300.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("E", n(7e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("gravity", b(false))]);
    let asset = GeometryAsset { name: "Engine".into(), dim: GeomDim::D3, features: engine_features(), interfaces, ..Default::default() };
    m.set_geom_mesh(eng, asset, ElemShape::Tet4, 0.04, 0.02, 1.4);
    for (interface, y) in [("mount right", 380.0), ("mount left", 60.0)] {
        let s = m.add("fixed_support", &format!("Mount {}", &interface[6..]), 120.0, y, &[("cx", b(false)), ("cy", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))]);
        m.con(s, "to", eng, interface);
    }
    let f = m.add("force", "Inertia force", 120.0, 220.0, &[("dir", v3(0.0, 0.0, 800.0)), ("distribute", ch("Total (split equally)"))]);
    m.con(f, "to", eng, "crank axis");
    let ac = m.add(
        "wbm_acoustics",
        "Acoustics",
        520.0,
        200.0,
        &[("mode", ch("Radiation of the connected body (rigid or FE solid)")), ("mics", Value::Text("1 0 0; 0 1 0; 0 0 -1; 0 0 1".into())), ("h", n(0.03)), ("patches", i(4)), ("n_trunc", n(1.5))],
    );
    m.con(ac, "body", eng, "surface");
    let s = &mut m.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 50.0;
    s.f_max = 600.0;
    s.n_freq = 8;
    s.loss_factor = 0.02;
    m.p
}

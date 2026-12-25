//! Engine block radiation: an FE Solid Part (the WBM application's inline-four engine geometry)
//! shaken by an 800 N force at the frequencies of the second-order inertia force, in a
//! frequency-domain study; the Acoustics (WBM) analysis takes the surface vibration of the part and
//! computes the radiated sound.
use crate::prelude::*;

/// The inline-four engine of the WBM examples (crankshaft along x), as solid primitives.
pub fn engine_features() -> Vec<GeomFeature> {
    let mut f = vec![
        geom_union_box([-0.25, -0.13, -0.05], [0.25, 0.13, 0.20]),
        geom_union_box([-0.25, -0.15, -0.15], [0.25, 0.15, -0.05]),
        geom_union_box([-0.22, -0.12, -0.26], [0.18, 0.12, -0.15]),
        geom_union_box([-0.25, -0.12, 0.20], [0.25, 0.12, 0.28]),
        geom_union_box([-0.23, -0.09, 0.28], [0.23, 0.09, 0.33]),
        geom_union_box([0.25, -0.12, -0.12], [0.29, 0.12, 0.25]),
        geom_union_cyl([0.29, 0.0, -0.05], [0.33, 0.0, -0.05], 0.08),
        geom_union_cyl([-0.25, 0.0, -0.03], [-0.33, 0.0, -0.03], 0.17),
    ];
    for x in [-0.18, -0.06, 0.06, 0.18] {
        f.push(geom_union_cyl([x, 0.10, 0.24], [x, 0.21, 0.24], 0.03));
        f.push(geom_union_cyl([x, -0.10, 0.23], [x, -0.19, 0.23], 0.028));
    }
    f.push(geom_union_box([-0.24, 0.19, 0.17], [0.24, 0.26, 0.29]));
    f.push(geom_union_cyl([-0.22, -0.20, 0.20], [0.22, -0.20, 0.20], 0.04));
    f.push(geom_union_cyl([0.21, -0.20, 0.20], [0.21, -0.20, -0.10], 0.035));
    f.push(geom_union_cyl([0.12, 0.20, 0.05], [0.26, 0.20, 0.05], 0.06));
    f.push(geom_union_box([0.12, 0.13, 0.0], [0.26, 0.16, 0.10]));
    f.push(geom_union_box([0.0, 0.15, -0.10], [0.08, 0.19, 0.0]));
    f.push(geom_union_box([0.0, -0.19, -0.10], [0.08, -0.15, 0.0]));
    f
}

pub fn build() -> Project {
    let mut m = B::new(
        "Engine block radiation",
        "How does the sound of an engine block respond to the second-order inertia force of an inline four? The picture shows the block on its two mount pads; the results give the sound pressure around it from 800 to 7000 rpm (27 to 233 Hz).\n\n\
Model: the block of the WBM application's engine example, rebuilt from solid primitives in an FE Solid Part (aluminium, tetrahedral mesh, no material damping beyond a loss factor of 2 %). It is solid, not cast with thin walls and water jackets, so it is stiffer than a real engine. An 800 N vertical force acts along the crank axis with the same amplitude at all 12 frequencies; the Acoustics (WBM) analysis turns the surface velocities into radiated sound.\n\n\
Results: the sound power level rises from 15 dB at 27 Hz to a resonance of 73 dB at 121 Hz and lies between 47 and 61 dB above it; 68 dB at 1 m above and below the block at 121 Hz. The 19 Hz spacing samples the resonance only roughly. The real inertia force grows with the square of the speed: if it is 800 N at 7000 rpm, add 40 log10(n/7000) dB to the levels at speed n.",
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
    let eng = m.add("fe_solid", "Engine", 300.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("E", n(7e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("beta", n(0.0)), ("gravity", b(false))]);
    let asset = GeometryAsset { name: "Engine".into(), dim: GeomDim::D3, features: engine_features(), interfaces, ..Default::default() };
    let aid = m.set_geom_mesh(eng, asset, ElemShape::Tet4, 0.05, 0.025, 1.4);
    // no automatic refinement: it multiplies the elements of this block with its many bosses and ribs
    if let Some(spec) = m.p.geometry_mut(aid).and_then(|a| a.mesh_spec.as_mut()) {
        spec.auto_refine = false;
    }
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
        &[("mode", ch("Radiation of the connected body (rigid or FE solid)")), ("mics", Value::Text("1 0 0; 0 1 0; 0 0 -1; 0 0 1".into())), ("h", n(0.06)), ("patches", i(4)), ("n_trunc", n(1.5))],
    );
    m.con(ac, "body", eng, "surface");
    let s = &mut m.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 27.0;
    s.f_max = 233.0;
    s.n_freq = 12;
    s.freq_log = false;
    s.loss_factor = 0.02;
    m.p
}

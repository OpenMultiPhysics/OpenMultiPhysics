//! Gearbox housing radiation: an FE Solid Part (a hollow casting after the WBM application's ribbed
//! gearbox geometry) bolted down at its base flange and excited by the gear-mesh force at its bearing bosses, in a
//! frequency-domain study; the Acoustics (WBM) analysis computes the radiated sound from the
//! surface vibration of the part.
use crate::prelude::*;

pub fn build() -> Project {
    let mut m = B::new(
        "Ribbed gearbox housing",
        "At which frequencies does a gearbox housing ring and radiate when the gear mesh shakes its bearings? The picture shows the cast casing with ribs, bearing bosses, shaft ends and inspection cover; the results show the sound peaks at the structural resonances.\n\n\
Model: after the geometry of the WBM application's ribbed gearbox example, rebuilt as a hollow casting in an FE Solid Part (cast iron, 30 mm walls, which is thick for a real casting, tetrahedral mesh, loss factor 4 %). The base flange is bolted down; the gear-mesh force is 300 N on the input boss and 300 N in anti-phase on the output boss, with the same amplitude at all 31 frequencies from 500 to 1250 Hz. The Acoustics (WBM) analysis computes the radiated sound from the surface vibration.\n\n\
Results: two resonances, the sound power level rising from 59 dB at 500 Hz to 87 dB at 800 Hz, falling to 75 dB near 950 Hz and reaching 80 dB again at 1025 Hz; 80 dB sound pressure at (0.5, 0.5, 0.5) m at 800 Hz. They are the first two natural frequencies of the clamped casing, about 790 and 1035 Hz in a modal study of the same mesh. Linear tetrahedra with one element through the wall are stiff: quadratic elements give frequencies 5 to 7 % lower.",
    );
    // flange with a solid floor, hollow casing with 30 mm walls (cast this thick to keep the tetrahedral mesh small),
    // three ribs on each long side, the two bearing bosses with their shaft ends and the inspection cover
    let mut f = vec![
        geom_union_box([-0.22, -0.16, -0.20], [0.22, 0.16, -0.18]),
        geom_union_box([-0.20, -0.14, -0.18], [0.20, 0.14, 0.12]),
        geom_sub(GeomOp::Box { center: pv3([0.0, 0.0, -0.045]), size: pv3([0.34, 0.22, 0.27]), rot_deg: pv3([0.0; 3]) }),
    ];
    for x in [-0.16, 0.0, 0.16] {
        f.push(geom_union_box([x - 0.02, 0.14, -0.18], [x + 0.02, 0.16, 0.10]));
        f.push(geom_union_box([x - 0.02, -0.16, -0.18], [x + 0.02, -0.14, 0.10]));
    }
    f.push(geom_union_cyl([-0.10, -0.13, 0.02], [-0.10, -0.18, 0.02], 0.07));
    f.push(geom_union_cyl([0.10, 0.13, -0.06], [0.10, 0.18, -0.06], 0.08));
    f.push(geom_union_cyl([-0.10, -0.17, 0.02], [-0.10, -0.28, 0.02], 0.03));
    f.push(geom_union_cyl([0.10, 0.17, -0.06], [0.10, 0.28, -0.06], 0.03));
    f.push(geom_union_box([-0.12, -0.08, 0.12], [0.12, 0.08, 0.14]));
    let interfaces = vec![
        geom_iface("surface", GeomEntityKind::Face, GeomSelector::All),
        plane_iface("base", [0.0, 0.0, -0.20], [0.0, 0.0, 1.0]),
        box_iface("input boss", [-0.18, -0.20, -0.06], [-0.02, -0.145, 0.10]),
        box_iface("output boss", [0.01, 0.145, -0.15], [0.19, 0.20, 0.03]),
    ];
    let gb = m.add("fe_solid", "Housing", 300.0, 200.0, &[("element", ch("Tetra 4 (corotational)")), ("E", n(1.1e11)), ("nu", n(0.28)), ("rho", n(7200.0)), ("beta", n(0.0)), ("gravity", b(false))]);
    let asset = GeometryAsset { name: "Housing".into(), dim: GeomDim::D3, features: f, interfaces, ..Default::default() };
    m.set_geom_mesh(gb, asset, ElemShape::Tet4, 0.045, 0.022, 1.4);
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
        &[("mode", ch("Radiation of the connected body (rigid or FE solid)")), ("mics", Value::Text("0.8 0 0; 0 0.8 0; 0 0 0.8; 0.5 0.5 0.5".into())), ("h", n(0.04)), ("patches", i(4)), ("n_trunc", n(1.5))],
    );
    m.con(ac, "body", gb, "surface");
    let s = &mut m.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 500.0;
    s.f_max = 1250.0;
    s.n_freq = 31;
    s.freq_log = false;
    s.loss_factor = 0.04;
    m.p
}

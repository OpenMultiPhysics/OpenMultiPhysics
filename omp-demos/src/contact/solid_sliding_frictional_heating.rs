use crate::prelude::*;

/// Pad sliding on a disc: Coulomb mortar contact, frictional heat μNv split by effusivity, contact conductance.
///
/// Checks: T = μN = 1600 N; Q = μNv = 160 W; heat out = Q (energy balance).
pub fn build() -> Project {
    let mut b = B::new(
        "Brake pad on a disc - Coulomb sliding contact with frictional heating (plane strain FE)",
        "A resin brake pad (40 mm x 10 mm, E = 10 GPa, k = 5 W/(m K), rho cp = 2.5 MJ/(m^3 K)) pressed by 2 MPa on a cast-iron disc segment (k = 50 W/(m K), rho cp = 3.6 MJ/(m^3 K)), 50 mm wide, mu = 0.4, sliding at 0.1 m/s (Contact 2D, mortar, Coulomb friction, non-matching meshes). Checks: in full slip the tangential force is T = mu N = 0.4 x 4000 N = 1600 N ('T / N' = 0.400); the frictional power Q = mu N v = 160 W is split by the effusivity ratio sqrt(k rho cp): 20.9 % into the pad (Blok 1937); with a contact conductance of 5e4 W/(m^2 K) and both outer faces at 300 K the heat leaves through the pad back (14.7 W) and the disc (145.3 W), which add up to Q (metric 'energy balance' ~1e-13). Interface temperature about 325 K (curve and field 'temperature T'). Model map: the PadDisc part carries the pad material; the clamp load (pressure x width x depth = 2 MPa x 40 mm x 50 mm = 4000 N) and the disc support are set by the attributes of the Contact 2D analysis (pressure, width, drag, speed, materials, thermal parameters), which read only the material from the part and the temperature from the wired AmbientSink, so there are no separate force or support components.",
    );
    // Contact pressure, pad width and depth are attributes of the analysis; clamp force = pressure x width x depth = 4000 N.
    let (pressure, width, thick) = (2.0e6, 0.04, 0.05);
    let part = b.add(
        "fe_solid",
        "PadDisc",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(10.0e9)), ("nu", n(0.25))],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [width, 0.02, thick],
            vec![all_iface("domain")],
            0.01,
        ),
        ElemShape::Tet10,
        0.01,
        0.01,
        1.3,
    );
    let sink = b.add("th_temperature", "AmbientSink", 500.0, 310.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let analysis = b.add(
        "solid_contact_2d",
        "Pad on disc",
        500.0,
        160.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(width)),
            ("h_top", n(0.01)),
            ("h_base", n(0.01)),
            ("pressure", n(pressure)),
            ("drag", n(2.0e-5)),
            ("e1", n(10.0e9)),
            ("nu1", n(0.25)),
            ("e2", n(120.0e9)),
            ("nu2", n(0.26)),
            ("plane", ch("Plane strain")),
            ("thickness", n(thick)),
            ("mode", ch("Coulomb friction")),
            ("mu", n(0.4)),
            ("basis", ch("Standard")),
            ("thermal", yes()),
            ("speed", n(0.1)),
            ("k1", n(5.0)),
            ("rho1", n(2500.0)),
            ("cp1", n(1000.0)),
            ("k2", n(50.0)),
            ("rho2", n(7200.0)),
            ("cp2", n(500.0)),
            ("partition", ch("Effusivity ratio (Blok)")),
            ("tcc", ch("Constant conductance")),
            ("h_c", n(5.0e4)),
            ("t_sink", n(300.0)),
            ("n_mesh", i(20)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.con(analysis, "thermal", sink, "node");
    b.note(280.0, 50.0, "mu = 0.4, p = 2 MPa, v = 0.1 m/s: Q = mu N v = 160 W, 21 % into the pad.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

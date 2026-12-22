use crate::prelude::*;

/// Frictional heating of a sliding contact with a prescribed heat partition f into body 1: with insulated bodies each side conducts its share to its sink, so the heat leaving through the pad top is f Q and through the disc bottom (1 - f) Q (Blok, 1937, flash temperature theory; Carslaw and Jaeger, Conduction of Heat in Solids, ch. 1 for the 1D resistances R = H/(k A)).
pub fn build() -> Project {
    let mut b = B::new(
        "Sliding contact - frictional heat partition given as a fraction (cases)",
        concat!(
            "A resin pad (40 mm x 10 mm, E = 10 GPa, k = 5 W/(m K)) pressed by 2 MPa on a cast-iron disc segment (10 mm, k = 50 W/(m K)) slides at 0.1 m/s with mu = 0.4 (Contact 2D, mortar, Coulomb friction, plane strain, 50 mm deep): N = 4000 N, T = mu N = 1600 N and the frictional power Q = mu N v = 160 W. The interface is thermally insulated and the heat partition is 'Given fraction': the case parameter [f] puts the fraction f = 0.1, 0.3, 0.5, 0.7 and 0.9 of Q into the pad.
",
            "Analytic check: both bodies conduct to sinks at their far faces, so the heat leaving through the pad top is f Q = 16, 48, 80, 112 and 144 W and through the disc bottom (1 - f) Q = 144, 112, 80, 48 and 16 W (computed identical, energy balance below 6e-14). The temperature rises are proportional to the heat flows, and the ratio of the flows divided by the thermal resistances gives (T_max,pad - 300 K)/f divided by (T_max,disc - 300 K)/(1 - f) = R_pad/R_disc = k_disc H_pad/(k_pad H_disc) = 10: simulated maximum interface temperatures 327.4, 382.1, 436.8, 491.5 and 546.3 K in the pad (273.6 f K above the sink) and 324.4, 319.0, 313.6, 308.1 and 302.7 K in the disc (27.1 (1 - f) K), ratio 10.1. Model map: the PadDisc part carries the pad material; the clamp load (pressure x width x depth = 2 MPa x 40 mm x 50 mm = 4000 N) and the disc support are set by the attributes of the Contact 2D analysis (pressure, width, drag, speed, materials, thermal parameters), which read only the material from the part and the temperature from the wired AmbientSink, so there are no separate force or support components.",
        ),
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
            ("e1", n(10000000000.0)),
            ("nu1", n(0.25)),
            ("e2", n(120000000000.0)),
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
            ("partition", ch("Given fraction")),
            ("f_upper", Value::Param("f".into())),
            ("tcc", ch("None (bodies insulated from each other)")),
            ("t_sink", n(300.0)),
            ("n_mesh", i(20)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.con(analysis, "thermal", sink, "node");
    b.p.cases.cases = vec![Case { name: "f = 0.1".into(), active: true }, Case { name: "f = 0.3".into(), active: true }, Case { name: "f = 0.5".into(), active: true }, Case { name: "f = 0.7".into(), active: true }, Case { name: "f = 0.9".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "f".into(), unit: "-".into(), description: String::new(), values: vec![0.1, 0.3, 0.5, 0.7, 0.9] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Static;
s.gravity = [0.0, 0.0, 0.0];
    b.p
}

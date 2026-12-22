use crate::prelude::*;

/// Resin pad sliding on a cast-iron disc segment (Coulomb mortar contact, frictional heating Q = mu N v) with three models of the thermal
/// contact conductance of the interface: insulated bodies ('None'), a constant conductance and the pressure-dependent
/// Cooper-Mikic-Yovanovich correlation (`solid_contact_2d`, block-on-block configuration).
///
/// Lumped 1D heat-flow estimate (steady state, the pad and the disc conduct to a sink at their far faces over the heights H, with resistances
/// R_i = H_i / (k_i A), A = 2e-3 m^2: R_pad = 1.0 K/W, R_disc = 0.1 K/W): the frictional heat Q = 160 W is split as f Q into the pad (Blok 1937, f = 0.2086,
/// effusivity ratio) and (1 - f) Q into the disc; an interface conductance hA lets heat cross from the hotter to the colder side, so the heat leaving through the pad top is
/// q_pad = Q (f + hA R_disc) / (1 + hA (R_pad + R_disc)). hA = 0: q_pad = f Q = 33.37 W. h = 5e4 W/(m^2 K): 14.715 W. CMY (Yovanovich 1981),
/// h = 1.25 k_s (m / sigma) (p / H_c)^0.95 with k_s = 2 k1 k2 / (k1 + k2) = 9.09 W/(m K), m = 0.1, sigma = 1 um, H_c = 1 GPa, p = 2 MPa: h = 3 101 W/(m^2 K) and 16.95 W.
pub fn build() -> Project {
    let mut b = B::new(
        "Brake pad on a disc - thermal contact conductance: none, constant and Cooper-Mikic-Yovanovich (cases)",
        "A resin pad (40 mm x 10 mm, E = 10 GPa, k = 5 W/(m K), rho cp = 2.5 MJ/(m^3 K)) pressed by 2 MPa on a cast-iron disc segment (10 mm thick, k = 50 W/(m K), rho cp = 3.6 MJ/(m^3 K)) \
and sliding at 0.1 m/s with mu = 0.4 (Contact 2D, mortar, Coulomb friction, plane strain, 50 mm deep): T = mu N = 1600 N and Q = mu N v = 160 W, split by the effusivity ratio (20.86 % into the pad). \
The case parameter [tcc] sets the contact conductance of the interface: 'None (bodies insulated from each other)', 'Constant conductance' (5e4 W/(m^2 K)) and 'Cooper-Mikic-Yovanovich (pressure dependent)' \
(m = 0.1, sigma = 1 um, H_c = 1 GPa). Check with the steady 1D heat-flow estimate q_pad = Q (f + hA R_disc) / (1 + hA (R_pad + R_disc)) with R = H/(kA): the 'heat out through the block top' \
(the pad) is 33.37 W without conductance (computed 33.37 W, exactly f Q), 14.715 W with the constant conductance (computed 14.715 W) and 16.95 W with CMY (h = 1.25 k_s (m/sigma)(p/H_c)^0.95 = 3 101 W/(m^2 K); computed 16.89 W, -0.4 %). \
In all cases the energy balance (heat out - Q)/Q is below 1e-13 and the maximum interface temperatures differ most for the insulated interface (357 K in the pad, 321 K in the disc) \
against 325 K and 325 K with the constant conductance. Model map: the PadDisc part carries the pad material; the clamp load (pressure x width x depth = 2 MPa x 40 mm x 50 mm = 4000 N) and the disc support are set by the attributes of the Contact 2D analysis (pressure, width, drag, speed, materials, thermal parameters), which read only the material from the part and the temperature from the wired AmbientSink, so there are no separate force or support components.",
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
            ("tcc", Value::Param("tcc".into())),
            ("h_c", n(5.0e4)),
            ("slope", n(0.1)),
            ("roughness", n(1.0e-6)),
            ("hardness", n(1.0e9)),
            ("t_sink", n(300.0)),
            ("n_mesh", i(20)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.con(analysis, "thermal", sink, "node");
    b.note(280.0, 50.0, "Q = mu N v = 160 W. Heat out through the pad top: 33.37 W (insulated), 14.72 W (h = 5e4), 16.95 W (CMY).");
    let tccs = ["None (bodies insulated from each other)", "Constant conductance", "Cooper-Mikic-Yovanovich (pressure dependent)"];
    b.p.cases.cases = vec![
        Case { name: "No conductance".into(), active: true },
        Case { name: "Constant conductance".into(), active: true },
        Case { name: "Cooper-Mikic-Yovanovich".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "tcc".into(),
        description: "thermal contact conductance model of the interface".into(),
        options: tccs.iter().map(|s| (*s).into()).collect(),
        values: tccs.iter().map(|s| (*s).into()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

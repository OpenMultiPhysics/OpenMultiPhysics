use crate::prelude::*;

/// Two bonded layers (steel 10 mm on aluminium 10 mm, 1 m long, 50 mm deep) sheared by a tangential displacement of 10 um on the top face, joined by a tied
/// mortar interface with non-matching meshes (`solid_contact_2d`, block-on-block configuration, mode 'Tied (bonded)'), with the standard and the dual Lagrange
/// multiplier basis and in plane strain and plane stress.
///
/// Analytic reference: layers in series in simple shear carry the same shear stress, so the tangential force is
/// T = L t delta_t / (H_1 / G_1 + H_2 / G_2) with G = E / (2 (1 + nu)): G_1 = 76.92 GPa (E = 200 GPa, nu = 0.3), G_2 = 26.32 GPa (E = 70 GPa, nu = 0.33),
/// so T = 1.0 m x 0.05 m x 1e-5 m / (0.01 / 76.92e9 + 0.01 / 26.32e9) = 9.804e5 N (the shear stress is 19.6 MPa). The free ends of the finite strip lower it by
/// the order of H / L: 0.6 % here.
pub fn build() -> Project {
    let mut b = B::new(
        "Bonded steel-aluminium strip in shear - tied mortar interface, standard and dual multipliers (cases)",
        "A 10 mm steel layer (E = 200 GPa, nu = 0.3) is bonded to a 10 mm aluminium layer (E = 70 GPa, nu = 0.33), 1 m long and 50 mm deep, by a tied (bonded) mortar interface on non-matching \
meshes (Contact 2D, block-on-block configuration, 20 and 28 elements across the layers). The top face is dragged by 10 um while a pressure of 0.2 MPa holds the layers together (normal force N = 1e4 N). \
Three cases through [basis] and [plane]: standard multipliers in plane strain, dual (biorthogonal) multipliers in plane strain and dual multipliers in plane stress. Analytic check: two layers in series in simple \
shear carry the same shear stress, so T = L t delta / (H1/G1 + H2/G2) = 9.804e5 N (G1 = 76.92 GPa, G2 = 26.32 GPa). The computed 'tangential contact force T' is 9.747e5 N (standard, -0.6 %), 9.749e5 N (dual, -0.6 %) and \
9.734e5 N (dual, plane stress, -0.7 %); the free ends of the finite strip lower the force by about H/L. The dual basis gives the same result as the standard one (a difference of 3e-4) with a localized constraint. No node slips and \
the normal force is exactly 1e4 N. Model map: the BondedLayers part carries one material (steel); the Contact 2D analysis imposes the 10 um drag and the 0.2 MPa pressure through its own attributes, defines both layer materials itself (steel and aluminium) and reads only the part material; the series-shear force 9.804e5 N is a result, so there are no separate force or support components.",
    );
    // Strip: length, depth, layer thickness, drag, normal pressure and layer moduli are the attributes of the analysis below.
    let (len, thick, h_layer, drag, pressure) = (1.0, 0.05, 0.01, 1.0e-5, 2.0e5);
    let (e1, nu1, e2, nu2) = (200.0e9, 0.3, 70.0e9, 0.33);
    let part = b.add(
        "fe_solid",
        "BondedLayers",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(e1)), ("nu", n(nu1))],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [len, 2.0 * h_layer, thick],
            vec![all_iface("domain")],
            0.02,
        ),
        ElemShape::Tet10,
        0.02,
        0.02,
        1.3,
    );
    let analysis = b.add(
        "solid_contact_2d",
        "Bonded strip",
        500.0,
        160.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(len)),
            ("h_top", n(h_layer)),
            ("h_base", n(h_layer)),
            ("pressure", n(pressure)),
            ("drag", n(drag)),
            ("e1", n(e1)),
            ("nu1", n(nu1)),
            ("e2", n(e2)),
            ("nu2", n(nu2)),
            ("plane", Value::Param("plane".into())),
            ("thickness", n(thick)),
            ("mode", ch("Tied (bonded)")),
            ("basis", Value::Param("basis".into())),
            ("thermal", no()),
            ("n_mesh", i(20)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "Tied steel / aluminium strip, drag 10 um: T = 9.804e5 N (series shear), computed 9.75e5 N.");
    b.p.cases.cases = vec![
        Case { name: "Standard, plane strain".into(), active: true },
        Case { name: "Dual, plane strain".into(), active: true },
        Case { name: "Dual, plane stress".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "basis".into(),
            description: "Lagrange multiplier basis of the mortar interface".into(),
            options: vec!["Standard".into(), "Dual".into()],
            values: vec!["Standard".into(), "Dual".into(), "Dual".into()],
        },
        ChoiceCaseParam {
            name: "plane".into(),
            description: "plane state".into(),
            options: vec!["Plane stress".into(), "Plane strain".into()],
            values: vec!["Plane strain".into(), "Plane strain".into(), "Plane stress".into()],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

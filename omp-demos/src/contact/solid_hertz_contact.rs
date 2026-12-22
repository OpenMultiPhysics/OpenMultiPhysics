use crate::prelude::*;

/// Hertz line contact of a cylinder on a block with mortar contact.
///
/// Johnson (1985) §4.2: a = √(4PR/(πE*)) = 0.686 mm, p0 = 2P/(πa) = 3.956 GPa for P = 4.261 MN/m; FE peak +0.2 %.
pub fn build() -> Project {
    let mut b = B::new(
        "Roller on a flat plate - Hertz line contact with mortar contact (plane strain FE)",
        "Steel roller of radius 10 mm pressed 0.1 mm into a steel block (E = 210 GPa, nu = 0.3, plane strain, 20 mm long), half model, non-matching meshes coupled by frictionless mortar contact (Contact 2D, primal-dual active set, 11 iterations). Analytic check (Hertz line contact, Johnson 1985): with the FE contact force P = 4.261 MN/m, a = sqrt(4 P R / (pi E*)) = 0.686 mm and p0 = 2 P / (pi a) = 3.956 GPa (E* = E / (2 (1 - nu^2))). The FE peak pressure is 3.964 GPa (+0.2 %), the last active node lies at 0.619 mm (one element inside a), and the pressure curve follows p0 sqrt(1 - x^2/a^2) (curves 'contact pressure' and 'Hertz pressure'). The pressures exceed the yield stress of real steel: this is the elastic reference. Model map: the contact force (4.261 MN/m x 20 mm = 85.2 kN) is a result of the analysis for the 0.1 mm approach, not an input; the Contact 2D analysis is driven by its own attributes (radius, approach, materials, plane state, thickness) and reads only the material from the part, so there are no separate force or support components.",
    );
    // Depth of the block (the analysis attribute 'thickness'); the contact force is a result of the 0.1 mm approach.
    let thick = 0.02;
    let part = b.add(
        "fe_solid",
        "RollerBlock",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(210.0e9)), ("nu", n(0.3))],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.02, 0.02, 0.02],
            vec![all_iface("domain")],
            0.005,
        ),
        ElemShape::Tet10,
        0.005,
        0.005,
        1.3,
    );
    let analysis = b.add(
        "solid_contact_2d",
        "Roller on plate",
        500.0,
        160.0,
        &[
            ("config", ch("Cylinder on block (Hertz)")),
            ("radius", n(0.01)),
            ("approach", n(1.0e-4)),
            ("e1", n(210.0e9)),
            ("nu1", n(0.3)),
            ("e2", n(210.0e9)),
            ("nu2", n(0.3)),
            ("plane", ch("Plane strain")),
            ("thickness", n(thick)),
            ("mode", ch("Frictionless")),
            ("basis", ch("Standard")),
            ("n_mesh", i(60)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "R = 10 mm roller pressed 0.1 mm into a block. p0: FE 3.964 GPa vs Hertz 3.956 GPa.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

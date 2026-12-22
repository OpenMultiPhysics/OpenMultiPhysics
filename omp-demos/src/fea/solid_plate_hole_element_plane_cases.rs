use crate::prelude::*;

/// Square steel plate (2w = 0.2 m, central hole of radius r = 10 mm, E = 200 GPa, nu = 0.3) under a remote tension of 100 MPa, quarter model with
/// symmetry (`solid_elastic_2d`, Static study, 32 x 20 elements, no submodel) for the elements Q8 (quadratic) and Q4 (bilinear) in plane stress and in
/// plane strain.
///
/// Analytic reference: Heywood's finite-width stress concentration factor K_t = [2 + (1 - d/W)^3] / (1 - d/W) = 3.032 for d/W = 0.1
/// (Pilkey & Pilkey, Peterson's Stress Concentration Factors, 3rd ed., Eq. 4.2), so sigma_xx at (0, r) is about 303 MPa. In plane elasticity the stresses of a
/// plate loaded by tractions only do not depend on Poisson's ratio (Michell 1899; Timoshenko & Goodier, Theory of Elasticity, sec. 28), so plane stress and plane strain must
/// give the same K_t as the mesh is refined: on 64 x 40 elements all four cases are 1.8 to 2.3 % above Heywood's fit.
pub fn build() -> Project {
    let mut b = B::new(
        "Plate with a hole - Q4 and Q8 elements in plane stress and plane strain (cases)",
        "Quarter model of a 0.2 m square steel plate with a central hole (r = 10 mm), remote tension 100 MPa, E = 200 GPa, nu = 0.3, thickness 10 mm (Elastic part 2D, \
Static study, 32 x 20 elements around the hole, submodel off). The case parameters [element] (Q8 quadratic, Q4 bilinear) and [plane] (plane stress, plane strain) form four \
cases. Check against Heywood's finite-width concentration factor K_t = [2 + (1 - d/W)^3]/(1 - d/W) = 3.032 (peak sigma_xx = 303 MPa at the hole edge; Peterson's Stress Concentration \
Factors, Eq. 4.2): for a traction-loaded body the in-plane stresses do not depend on Poisson's ratio (Michell), so the plane-stress and plane-strain cases must agree as the mesh converges \
(on 64 x 40 elements all four are 1.8 to 2.3 % above the fit). On the 32 x 20 mesh the computed 'K_t (global)' is 3.096 (Q8, plane stress), 3.154 (Q4, plane stress), 3.105 (Q8, \
plane strain) and 3.227 (Q4, plane strain), i.e. +2.1, +4.0, +2.4 and +6.4 % over Heywood: the bilinear element overshoots the peak and locks more in plane strain (effective Poisson ratio nu/(1 - nu) = 0.43), \
the quadratic element is less sensitive to the plane state. Model map: the quarter-plate FE part (with the hole) carries the material; the load case is set by the attributes of the Elastic part 2D analysis (half_w, hole_r, sigma = the 100 MPa remote tension, E, nu, plane state, thickness, mesh), which read only the material from the part. The symmetry supports are part of the quarter-plate model of the analysis, so there are no separate force or support components.",
    );
    // Quarter plate: half width, hole radius, remote stress and thickness are the attributes of the analysis below.
    let (half_w, hole_r, thick, sigma) = (0.1, 0.01, 0.01, 100.0e6);
    let part = b.add(
        "fe_solid",
        "SteelPlate",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(200.0e9)), ("nu", n(0.3))],
    );
    let mut plate = solid_box_asset(
            [0.0, 0.0, 0.0],
            [half_w, half_w, thick],
            vec![all_iface("domain")],
            0.01,
        );
    // Hole of the quarter model at the origin corner.
    plate.features.push(geom_sub(GeomOp::Cylinder {
        a: pv3([0.0, 0.0, -thick]),
        b: pv3([0.0, 0.0, 2.0 * thick]),
        radius: pnum(hole_r),
    }));
    b.set_geom_mesh(part, plate, ElemShape::Tet10, 0.01, 0.01, 1.3);
    let analysis = b.add(
        "solid_elastic_2d",
        "Plate",
        500.0,
        160.0,
        &[
            ("shape", ch("Plate with hole")),
            ("half_w", n(half_w)),
            ("hole_r", n(hole_r)),
            ("sigma", n(sigma)),
            ("e", n(200.0e9)),
            ("nu", n(0.3)),
            ("plane", Value::Param("plane".into())),
            ("thickness", n(thick)),
            ("element", Value::Param("element".into())),
            ("n_t", i(32)),
            ("n_r", i(20)),
            ("submodel", Value::Bool(false)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "Kt (Heywood) = 3.032, sigma_xx = 303 MPa at the hole edge; plane stress and strain agree on a converged mesh.");
    let combos = [
        ("Q8, plane stress", "Q8 (quadratic)", "Plane stress"),
        ("Q4, plane stress", "Q4 (bilinear)", "Plane stress"),
        ("Q8, plane strain", "Q8 (quadratic)", "Plane strain"),
        ("Q4, plane strain", "Q4 (bilinear)", "Plane strain"),
    ];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "element".into(),
            description: "element type".into(),
            options: vec!["Q8 (quadratic)".into(), "Q4 (bilinear)".into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "plane".into(),
            description: "plane state".into(),
            options: vec!["Plane stress".into(), "Plane strain".into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

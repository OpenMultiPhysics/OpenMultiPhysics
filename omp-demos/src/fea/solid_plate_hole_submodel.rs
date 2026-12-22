use crate::prelude::*;

/// Plate with a hole: global coarse model plus a submodel of the hole region.
///
/// Heywood (1952) K_t = [2 + (1 − d/W)³]/(1 − d/W) = 3.032 for d/W = 0.1. Prototype: global K_t 3.169 (+4.5 %),
/// submodel 3.083 (+1.7 %), fine global model 3.086.
pub fn build() -> Project {
    let mut b = B::new(
        "Plate with a hole - stress concentration with a submodel (plane FE)",
        "Steel plate 0.2 m x 0.2 m (E = 200 GPa, nu = 0.3, 10 mm thick) with a central hole of radius 10 mm under 100 MPa tension, quarter model with Q8 elements (Elastic part 2D, Static). The coarse global mesh (16 x 10 elements) gives the peak stress 'peak stress sigma_xx (global)' = 316.9 MPa, K_t = 3.169. A submodel of the ring r <= 30 mm, three times finer, takes its cut-boundary displacements from the global solution and gives 'K_t (submodel)' = 3.083 (-2.7 %), the value of a fully refined global model (3.086). Analytic check (Heywood 1952, finite-width plate, d/W = 0.1): K_t = [2 + (1 - d/W)^3] / (1 - d/W) = 3.032; the submodel lies 1.7 % above it, the residual difference being the plate height (Heywood assumes a long strip). Fields: displacement and stresses of both meshes; curves: sigma_xx around the hole edge. Model map: the quarter-plate FE part (with the hole) carries the material; the load case is set by the attributes of the Elastic part 2D analysis (half_w, hole_r, sigma = the 100 MPa remote tension, E, nu, plane state, thickness, mesh), which read only the material from the part. The symmetry supports are part of the quarter-plate model of the analysis, so there are no separate force or support components.",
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
            ("plane", ch("Plane stress")),
            ("thickness", n(thick)),
            ("element", ch("Q8 (quadratic)")),
            ("n_t", i(16)),
            ("n_r", i(10)),
            ("submodel", yes()),
            ("cut_ratio", n(3.0)),
            ("sub_refine", i(3)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "Quarter plate, sigma = 100 MPa, hole r = 10 mm. K_t: global 3.17, submodel 3.08, Heywood 3.03.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

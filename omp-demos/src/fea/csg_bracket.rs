use crate::prelude::*;
use omp_core::geom::ExtrudeTarget;

/// Triangular stiffening rib in the x-z plane between the base plate and the wall, 12 mm thick.
fn rib() -> GeomOp {
    let outline = GeomFeature {
        id: 1,
        name: "Outline".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Polygon { pts: vec![pv2([0.01, 0.01]), pv2([0.125, 0.01]), pv2([0.01, 0.105])] },
    };
    GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline { features: vec![outline] }),
        origin: pv3([0.0, -0.006, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.012, 0.0]),
    }
}

pub fn build() -> Project {
    let mut b = B::new(
        "CSG bracket",
        "A bracket made with boolean operations (base plate ∪ wall ∪ extruded triangular rib ∖ two bolt holes) and meshed with a graded mesh of quadratic tetrahedra (8 mm near the surface, growing to 20 mm). The bolt holes are connection areas: one is clamped, the other carries a bolt load (2 kN down, 0.5 kN along x) spread over the hole surface in proportion to the face areas (total force, uniform traction). Check: equilibrium. The clamp must carry the bolt load: reaction (-500, 0, +2000) N against the applied (500, 0, -2000) N (run: -500.000, -0.000, 2000.000 N, resultant 2061.55 N = sqrt(2000^2 + 500^2)).",
    );
    let br = b.add(
        "fe_solid",
        "Bracket",
        360.0,
        200.0,
        &[
            ("element", ch("Tetra 10 (corotational)")),
            ("E", n(7e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let asset = GeometryAsset {
        name: "Bracket".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box {
                center: pv3([0.1, 0.0, 0.01]),
                size: pv3([0.2, 0.08, 0.02]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.01, 0.0, 0.08]),
                size: pv3([0.02, 0.08, 0.16]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(rib()),
            geom_sub(GeomOp::Cylinder { a: pv3([0.15, 0.0, -0.01]), b: pv3([0.15, 0.0, 0.03]), radius: pnum(0.012) }),
            geom_sub(GeomOp::Cylinder { a: pv3([-0.01, 0.0, 0.12]), b: pv3([0.03, 0.0, 0.12]), radius: pnum(0.012) }),
        ],
        interfaces: vec![
            // spheres about the hole centres reaching the whole bore (√(12² + 10²) mm = 15.6 mm) but
            // no face of the plate around it
            geom_iface(
                "base hole",
                GeomEntityKind::Face,
                GeomSelector::Sphere { center: [0.15, 0.0, 0.01], radius: 0.0162 },
            ),
            geom_iface(
                "wall hole",
                GeomEntityKind::Face,
                GeomSelector::Sphere { center: [0.01, 0.0, 0.12], radius: 0.0162 },
            ),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(br, asset, ElemShape::Tet10, 0.02, 0.008, 1.4);
    b.fix(br, "base hole", 140.0, 200.0);
    let ld = b.add("force", "BoltLoad", 580.0, 200.0, &[("dir", v3(500.0, 0.0, -2000.0))]);
    b.con(ld, "to", br, "wall hole");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = true;
    if LinearSolver::PardisoMkl.available() {
        s.solver = Some(LinearSolver::PardisoMkl);
    }
    b.p
}

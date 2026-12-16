//! Global equilibrium with a load on a curved face: a block with a bore (CSG, quadratic
//! tetrahedra) clamped on its end face x = 0 carries a total force on the bore surface (shared
//! over the curved faces like a uniform traction). The support reaction must balance the applied
//! force to solver precision (1e-8 relative), for the nonlinear and for the linear static study:
//! the reaction of a linear analysis is the linear internal force K·u of the fixed nodes, not the
//! corotational force at the displaced state (that differs by O(rotation × load), 0.6 % of the
//! force in the CSG bracket example).

use crate::common::*;

fn model(nonlinear: bool) -> Project {
    let mut bld = B::new("bore load", "");
    let blk = bld.add(
        "fe_solid",
        "Block",
        300.0,
        100.0,
        &[
            ("element", ch("Tetra 10 (corotational)")),
            ("size", n(0.01)),
            ("min_size", n(0.005)),
            ("growth", n(1.4)),
            ("E", n(7e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("gravity", b(false)),
        ],
    );
    // bore of radius 8 mm through y at x = 0.08; a sphere about its centre reaching the whole bore
    let r = 0.008;
    bld.set_fe(
        blk,
        fe::FePart {
            dim: PartDim::Solid,
            features: vec![
                u(Shape::Box { center: [0.05, 0.0, 0.0], size: [0.1, 0.03, 0.03], rot: [0.0; 3] }),
                s(Shape::Cylinder { a: [0.08, -0.02, 0.0], b: [0.08, 0.02, 0.0], r }),
            ],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                fe::Area {
                    name: "bore".into(),
                    sel: vec![fe::Selector::Sphere {
                        center: [0.08, 0.0, 0.0],
                        r: (r * r + 0.015f64.powi(2)).sqrt() + 0.0005,
                    }],
                    surface_only: true,
                },
            ],
        },
    );
    bld.fix(blk, "x0", 100.0, 100.0);
    let ld = bld.add("force", "BoltLoad", 500.0, 100.0, &[("dir", v3(500.0, 150.0, -2000.0))]);
    bld.con(ld, "to", blk, "bore");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = nonlinear;
    prj
}

#[test]
fn mesh_curved_face_load_equilibrium() {
    let applied: [f64; 3] = [500.0, 150.0, -2000.0];
    let fmag = (applied[0] * applied[0] + applied[1] * applied[1] + applied[2] * applied[2]).sqrt();
    for nonlinear in [true, false] {
        let prj = model(nonlinear);
        let sup = prj.components.iter().find(|c| c.kind == "fixed_support").unwrap().name.clone();
        let r = run(&prj, 0);
        let rx = [last(&r, &sup, "reaction Fx"), last(&r, &sup, "reaction Fy"), last(&r, &sup, "reaction Fz")];
        let err =
            ((rx[0] + applied[0]).powi(2) + (rx[1] + applied[1]).powi(2) + (rx[2] + applied[2]).powi(2)).sqrt() / fmag;
        println!("nonlinear {nonlinear}: reaction {rx:?} N, |R + F| / |F| = {err:.2e}");
        // the linear solve balances to solver precision; the nonlinear (Newton) solve to its convergence tolerance
        let tol = if nonlinear { 1e-6 } else { 1e-8 };
        assert!(
            err < tol,
            "nonlinear {nonlinear}: reaction {rx:?} does not balance the applied force {applied:?} (relative error {err:.2e})"
        );
    }
}

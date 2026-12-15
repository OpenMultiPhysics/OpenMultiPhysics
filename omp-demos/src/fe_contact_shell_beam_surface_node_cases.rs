#![allow(unused_imports)]
use super::*;
use omp_core::fe::Plane;
use omp_core::geom::GeomOp;
use omp_core::model::{Case, ChoiceCaseParam, Integrator, Project, StudyKind, Value};

/// A square shell plate and an Euler beam fall onto the floor with smooth penalty (SMC) contact: the plate's contact surface is the sphere-swept boundary
/// face mesh ('Surface mesh (faces)') or a sphere on every node ('Node cloud') as a case parameter, the beam always has the face mesh.
///
/// Analytic reference: free fall from rest, z(t) = z0 - g t^2 / 2 (49.05 mm at 0.1 s), contact when the swept surface touches the floor after
/// t = sqrt(2 (z0 - r) / g) = 0.141 s (plate, sphere-swept radius r = 2 mm), and rest with the mid-surface (centre line) at the swept radius above the
/// floor, reduced by the small penalty penetration: z = r (2 mm plate, 6 mm beam).
pub fn build() -> Project {
    let mut b = B::new(
        "Shell plate and beam dropped on the floor - surface-mesh and node-cloud contact (SMC, cases)",
        "A 0.2 x 0.2 m aluminium plate (ANCF shell 3423, 10 mm thick, 8 x 8 elements, E = 70 GPa) and a 0.6 m steel Euler beam (10 x 10 mm, E = 210 GPa) are released from rest 0.1 m above a rigid floor and settle on it under gravity (smooth penalty contact, ChSystemSMC, 0.2 ms steps, \
contact stiffness 0.1 MPa, friction 0.3, restitution 0.2). The contact surface of the plate is a case parameter [ct]: 'Surface mesh (faces)' (ChContactSurfaceMesh, boundary faces swept by a sphere of 2 mm) or 'Node cloud' (a sphere of 2 mm at every node, node-to-surface contact only); \
the beam has 'Surface mesh (faces)' on its elements (swept radius 6 mm). 'Segments (beams, cables)' is only offered for beams and cables (the model check refuses it on a shell or a solid), which is why the plate does not use it. \
Analytic check: free fall from rest z(t) = -g t^2 / 2 gives -49.05 mm at 0.1 s (run: -49.15 mm for both parts, +0.2 % from the first-order time stepping); the plate's swept surface reaches the floor at t = sqrt(2 (0.1 - 0.002) / g) = 0.141 s, and at rest the mid-surface of the plate sits at the swept radius, 2 mm, \
minus the penalty penetration, the beam centre line at 6 mm minus its penetration. Run: the plate rests at 1.766 mm (face mesh, penetration 0.23 mm) and at 1.799 mm (node cloud, 0.20 mm), the beam at 5.781 mm (0.22 mm); the two contact representations agree to 0.03 mm. \
Each case runs in about 6 s.",
    );
    let fl = b.add("floor", "Floor", 300.0, 420.0, &[("young", n(1e7)), ("friction", n(0.3))]);
    b.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [2.0, 2.0, 0.2], [0.0; 3]));
    let plate = b.add(
        "fe_shell",
        "Panel",
        140.0,
        160.0,
        &[
            ("element", ch("ANCF shell 3423 (4-node)")),
            ("t", n(0.01)),
            ("E", n(7.0e10)),
            ("nu", n(0.3)),
            ("rho", n(2700.0)),
            ("contact", Value::Param("ct".into())),
            ("contact_radius", n(0.002)),
            ("contact_friction", n(0.3)),
            ("contact_young", n(1e5)),
        ],
    );
    let mut asset = shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.1, 0.1]), size: pv2([0.2, 0.2]), angle_deg: pnum(0.0) })], vec![], 0.025);
    asset.plane = Plane { origin: [-0.1, -0.1, 0.1], rot: [0.0; 3] };
    b.set_geom(plate, asset);
    let rod = b.add(
        "fe_line",
        "Beam",
        460.0,
        160.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(0.01)),
            ("wz", n(0.01)),
            ("E", n(2.1e11)),
            ("rho", n(7800.0)),
            ("contact", ch("Surface mesh (faces)")),
            ("contact_radius", n(0.006)),
            ("contact_friction", n(0.2)),
            ("contact_young", n(1e5)),
        ],
    );
    b.set_geom(rod, line_asset(vec![[-0.3, 0.4, 0.1], [0.3, 0.4, 0.1]], vec![], 0.02));
    b.note(300.0, 60.0, "Free fall 49.05 mm at 0.1 s; at rest the swept radius above the floor: plate 2 mm, beam 6 mm (minus about 0.2 mm penetration).");
    let surf = "Surface mesh (faces)";
    let node = "Node cloud";
    b.p.cases.cases = vec![Case { name: "Plate with face-mesh contact".into(), active: true }, Case { name: "Plate with node-cloud contact".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "ct".into(),
        description: "contact surface of the plate".into(),
        options: vec![surf.into(), node.into()],
        values: vec![surf.into(), node.into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "FEA contacts (SMC)",
        "After demo_FEA_contacts_SMC: a soft tetrahedral block (ChContactSurfaceMesh on its boundary faces) drops onto a rigid cube and the floor, and an ANCF cable (ChContactSurfaceNodeCloud) drapes over a fixed sphere. Smooth penalty contact (ChSystemSMC, Bullet collision). Check: the block (0.3 x 0.08 x 0.08 m, bottom at 0.25 m) falls 0.15 m onto the 0.1 m cube, hitting at sqrt(2 h / g) = 0.175 s with 1.72 m/s, and ends resting on it with its centre at z = 0.14 m, a mean displacement of -0.15 m (run: -0.148 m); the cube stays on the floor at z = 0.050 m (run: 0.0497 m).",
    );
    b.add("floor", "Floor", 300.0, 420.0, &[("height", n(0.0)), ("size", n(1.0)), ("young", n(1e7)), ("friction", n(0.3))]);
    let block = b.add(
        "fe_solid",
        "Block",
        140.0,
        160.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(0.03)),
            ("min_size", n(0.03)),
            ("E", n(2e6)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("beta", n(2e-3)),
            ("contact", ch("Surface mesh (faces)")),
            ("contact_radius", n(0.002)),
            ("contact_friction", n(0.3)),
            ("contact_young", n(1e7)),
        ],
    );
    b.set_fe(block, solid_box([-0.15, 0.16, 0.25], [0.15, 0.24, 0.33], vec![all_area("all")]));
    let cube = b.add(
        "body",
        "Cube",
        140.0,
        320.0,
        &[("shape", ch("Box")), ("size", v3(0.1, 0.1, 0.1)), ("density", n(2700.0)), ("pos", v3(0.0, 0.2, 0.05)), ("collide", Value::Bool(true)), ("young", n(1e7)), ("friction", n(0.3))],
    );
    let _ = cube;
    let cable = b.add(
        "fe_line",
        "Cable",
        460.0,
        160.0,
        &[
            ("element", ch("ANCF cable")),
            ("size", n(0.02)),
            ("min_size", n(0.02)),
            ("d", n(0.006)),
            ("E", n(1e8)),
            ("rho", n(1500.0)),
            // as in Chrono's demo: a node cloud for the light cable, with a soft penalty
            ("contact", ch("Node cloud")),
            ("contact_radius", n(0.006)),
            ("contact_friction", n(0.2)),
            ("contact_young", n(1e5)),
        ],
    );
    b.set_fe(cable, line(vec![[-0.3, -0.2, 0.32], [0.3, -0.2, 0.32]], vec![]));
    let sphere = b.add(
        "body",
        "Sphere",
        460.0,
        320.0,
        &[("shape", ch("Sphere")), ("radius", n(0.1)), ("density", n(2700.0)), ("pos", v3(0.0, -0.2, 0.15)), ("collide", Value::Bool(true)), ("young", n(1e7)), ("friction", n(0.2))],
    );
    b.fix(sphere, "frame", 620.0, 320.0);
    b.add("energy_probe", "Energy", 620.0, 420.0, &[]);
    let s = &mut b.p.study;
    s.t_end = 0.8;
    // 0.4 ms: the explicit SMC contact of the light cable nodes needs ω·dt below about 1 (contact stiffness against nodal mass)
    s.dt = 4e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic crane",
        "Interface of Chrono's demo_MBS_hydraulic_crane: a 500 kg boom hinged to the ground is lifted by a hydraulic cylinder (pump, tank, directional valve, hoses — ChHydraulicActuator2) and carries a 100 kg pendulum. Checks: at the initial pose the weight of the boom (500 kg at 0.433 m) and the pendulum (100 kg at 0.866 m), 2970 N m about the hinge, is carried by the preloaded cylinder: f0 = 2970 N m / 0.433 m = 6860 N (run: actuator force 6860.0 N, boom unmoved at pitch -30.00 deg and x = 0.433013 m until the valve opens at 0.5 s; chamber pressures 4.163 / 3.461 MPa give p1 A1 - p2 A2 = 6858 N). At 10 s the boom is at x = 0.350876 m, pitch -45.43 deg.",
    );
    let a = std::f64::consts::PI / 6.0;
    let cp = [0.5 * a.cos(), 0.0, 0.5 * a.sin()];
    let pp = [2.0 * cp[0], 0.0, 2.0 * cp[2] - 0.3];
    // initial actuator load from the moment balance about the pivot
    let g = 9.8;
    let gt = 500.0 * g * cp[0] + 100.0 * g * pp[0];
    let att = [3f64.sqrt() / 2.0, 0.0, 0.0];
    let d = [cp[0] - att[0], 0.0, cp[2] - att[2]];
    let dl = (d[0] * d[0] + d[2] * d[2]).sqrt();
    let dir = [d[0] / dl, 0.0, d[2] / dl];
    let lever = (dir[2] * cp[0] - dir[0] * cp[2]).abs();
    let f0 = gt / lever;
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    let crane = b.add("body", "Boom", 420.0, 120.0, &[("mass", n(500.0)), ("pos", v3(cp[0], cp[1], cp[2])), ("rot", v3(0.0, -30.0, 0.0))]);
    b.set_geom(crane, box_asset("Boom", [0.0; 3], [1.0, 0.1, 0.1], [0.0; 3]));
    let ball = b.add("body", "Payload", 760.0, 120.0, &[("mass", n(100.0)), ("pos", v3(pp[0], pp[1], pp[2]))]);
    b.set_geom(ball, sphere_asset("Payload", [0.0; 3], 0.08));
    let rev = b.add("revolute", "Pivot", 240.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let sph = b.add("spherical", "Hook", 600.0, 200.0, &[("pos", v3(2.0 * cp[0], 0.0, 2.0 * cp[2]))]);
    let act = b.add(
        "hydraulic_actuator",
        "Cylinder",
        240.0,
        360.0,
        &[
            ("pa", v3(att[0], att[1], att[2])),
            ("pb", v3(cp[0], cp[1], cp[2])),
            ("f0", n(f0)),
            ("input", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [2.0, 0.6], [7.0, 0.6], [9.0, -1.0], [10.0, 0.0]] })),
        ],
    );
    b.con(rev, "A", gnd, "frame");
    b.con(rev, "B", crane, "frame");
    b.con(sph, "A", crane, "frame");
    b.con(sph, "B", ball, "frame");
    b.con(act, "A", gnd, "frame");
    b.con(act, "B", crane, "frame");
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 50;
    s.tol = 1e-4;
    s.gravity = [0.0, 0.0, -9.8];
    b.p
}

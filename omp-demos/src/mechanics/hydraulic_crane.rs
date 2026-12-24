use crate::prelude::*;

/// The payload on its sling: a shackle around the hook eye of the boom at 0.3 m above the origin, a rod and a steel
/// weight.
fn payload_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let pin = GeomOp::Cylinder { a: pv3([0.0, -0.072, 0.3]), b: pv3([0.0, 0.072, 0.3]), radius: pnum(0.013) };
    cad_union(
        "Payload",
        vec![
            ("Weight", cyl(-0.14, 0.05, 0.13)),
            ("Top plate", cyl(0.05, 0.075, 0.08)),
            ("Sling rod", cyl(0.07, 0.24, 0.012)),
            ("Yoke", bx([0.0, 0.0, 0.235], [0.04, 0.15, 0.025])),
            ("Shackle cheek front", bx([0.0, -0.064, 0.27], [0.035, 0.012, 0.085])),
            ("Shackle cheek rear", bx([0.0, 0.064, 0.27], [0.035, 0.012, 0.085])),
            ("Shackle pin", pin),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic crane",
        "How does a hydraulic cylinder hold a loaded boom, and how does the boom move when the valve opens? A 500 kg boom hinged to the ground is lifted by a hydraulic cylinder (pump, tank, directional valve, hoses — ChHydraulicActuator2) and carries a 100 kg pendulum (after Chrono's demo_MBS_hydraulic_crane). Checks: at the initial pose the weight of the boom (500 kg at 0.433 m) and the pendulum (100 kg at 0.866 m), 2970 N m about the hinge, is carried by the preloaded cylinder: f0 = 2970 N m / 0.433 m = 6860 N (run: actuator force 6860.0 N, boom unmoved at pitch -30.00 deg and x = 0.433013 m until the valve opens at 0.5 s; chamber pressures 4.163 / 3.461 MPa give p1 A1 - p2 A2 = 6858 N). At 10 s the boom is at x = 0.350876 m, pitch -45.43 deg.",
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
    // masses and inertias of a 1 x 0.1 x 0.1 m beam and of an 80 mm ball; the fabricated shapes are drawn only
    let part = |b: &mut B, name: &str, x: f32, m: f64, inertia: [f64; 3], at: [f64; 3], rot: f64| {
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(at[0], at[1], at[2])),
            ("rot", v3(0.0, rot, 0.0)),
        ];
        b.add("body", name, x, 120.0, &params)
    };
    let crane = part(
        &mut b,
        "Boom",
        420.0,
        500.0,
        [0.833_333_333_333_333_4, 42.083_333_333_333_336, 42.083_333_333_333_336],
        cp,
        -30.0,
    );
    import_step(&mut b, crane, "crane_boom");
    let ball = part(&mut b, "Payload", 760.0, 100.0, [0.256, 0.256, 0.256], pp, 0.0);
    b.set_geom(ball, payload_asset());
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
            (
                "input",
                f(FnSpec::Table {
                    pts: vec![[0.0, 0.0], [0.5, 0.0], [2.0, 0.6], [7.0, 0.6], [9.0, -1.0], [10.0, 0.0]],
                }),
            ),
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

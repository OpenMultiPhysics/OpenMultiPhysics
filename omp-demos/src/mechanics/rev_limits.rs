use crate::prelude::*;

/// Two stop pins under and over the bar at 45 deg, on a plate fixed to the column of the hinge stand.
fn stops_asset() -> GeometryAsset {
    let pin =
        |z: f64| GeomOp::Cylinder { a: pv3([0.1251, -0.095, z]), b: pv3([0.1251, 0.015, z]), radius: pnum(0.012) };
    let plate =
        GeomOp::Box { center: pv3([0.07, -0.095, 0.0]), size: pv3([0.15, 0.012, 0.35]), rot_deg: pv3([0.0; 3]) };
    cad_union("Stops", vec![("Stop plate", plate), ("Lower stop pin", pin(-0.1577)), ("Upper stop pin", pin(0.1577))])
}

pub fn build() -> Project {
    let mut b = B::new(
        "Revolute limits",
        "After demo_MBS_rev_limits: a pendulum on a revolute joint with angle limits of ±45° (ChLinkLockRevolute with LimitRz). Check: the 0.8 m, 1.28 kg rod released horizontally falls against the lower limit and rests there at 45 deg below the horizontal, its centre at z = -0.4 sin 45 deg = -0.283 m (run: 45.02 deg and -0.2827 m) with the full weight 12.56 N at the hinge (run: 12.557 N); the hinge torque is m g * 0.283 m = 3.553 N m from statics. The bar is drawn as an imported round rod resting on a stop pin; its mass and inertia are those of a 0.04 m square bar.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let rod = b.add(
        "body",
        "Pendulum",
        380.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.28)),
            ("inertia", v3(1.28 * 0.6416 / 12.0, 1.28 * 0.6416 / 12.0, 1.28 * 0.0032 / 12.0)),
            ("pos", v3(0.4, 0.0, 0.0)),
            ("rot", v3(0.0, 90.0, 0.0)),
        ],
    );
    import_step(&mut b, rod, "pendulum_rod");
    let j = b.add(
        "revolute",
        "LimitedHinge",
        230.0,
        200.0,
        &[
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("limits", Value::Bool(true)),
            ("lim_min", n(-0.785)),
            ("lim_max", n(0.785)),
        ],
    );
    b.con(j, "A", rod, "frame");
    b.con(j, "B", gnd, "frame");
    let stand = b.add("body", "HingeStand", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(stand).unwrap().material = Some("steel_s355".into());
    import_step(&mut b, stand, "joint_pin_stand_750");
    let stops = b.add("body", "Stops", 80.0, 60.0, &[("fixed", yes())]);
    b.p.comp_mut(stops).unwrap().material = Some("steel_s355".into());
    b.set_geom(stops, stops_asset());
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    b.p
}

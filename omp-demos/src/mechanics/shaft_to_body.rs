use crate::prelude::*;

/// Balance weight bolted to the flywheel rim; the origin is 50 mm above the middle of the wheel.
fn unbalance_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Unbalance",
        vec![
            ("Weight", cyl(-0.012, 0.014, 0.03)),
            ("Washer", cyl(0.014, 0.018, 0.019)),
            ("Bolt head", cyl(0.018, 0.03, 0.013)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Shaft line to 3D flywheel",
        "Coupled 0D/3D model: a speed-controlled motor (ChShaftsMotorSpeed) drives a 1D shaft line with a compliant coupling; ChShaftBodyRotation transmits the shaft rotation to a 3D flywheel turning on a revolute hinge, with an unbalance mass. Checks: the 110 kg, 0.3 m flywheel (J = 5.02 kg m^2 with the unbalance mass) hangs on the 200 N m/rad coupling, whose damping (0.5 N m s/rad) is far below critical, so its speed rings about the motor speed 30 rad/s (run: between 16 and 44 rad/s, mean 30.2) with period 2 pi sqrt(J / k) = 0.997 s (run: 0.997 s). The 1 kg unbalance at 0.25 m loads the bearing with m e omega^2, up to 0.49 kN at the 44 rad/s peaks (run: 0.49 kN). The wheel is drawn with a heavy rim; its mass and inertia are those of a solid 50 mm steel disc.",
    );
    let g = b.add("shaft_ground", "MotorHousing", 60.0, 340.0, &[]);
    let m = b.add(
        "motor_speed",
        "Motor",
        120.0,
        160.0,
        &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1.0, y1: 30.0 }))],
    );
    let s1 = b.add("shaft", "MotorShaft", 280.0, 80.0, &[("inertia", n(0.01))]);
    let c = b.add("torsion_spring", "Coupling", 420.0, 160.0, &[("k", n(200.0)), ("c", n(0.5))]);
    let s2 = b.add("shaft", "OutputShaft", 560.0, 80.0, &[("inertia", n(0.01))]);
    let sb = b.add("shaft_body", "ShaftToFlywheel", 700.0, 160.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    // mass and inertia of a solid steel disc, 0.3 m radius and 50 mm thick; the drawn wheel has its mass in the rim
    let (disc, r, t) = (7800.0 * std::f64::consts::PI * 0.3 * 0.3 * 0.05, 0.3, 0.05);
    let across = disc * (3.0 * r * r + t * t) / 12.0;
    let fw = b.add(
        "body",
        "Flywheel",
        860.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(disc)),
            ("inertia", v3(across, across, disc * r * r / 2.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, fw, "web_flywheel");
    let gnd = b.add("ground", "Frame", 1000.0, 340.0, &[]);
    let rev = b.add("revolute", "Bearing", 860.0, 280.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let ub = b.add(
        "body",
        "Unbalance",
        1040.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(3.6e-4, 3.6e-4, 3.6e-4)),
            ("pos", v3(0.25, 0.0, 0.05)),
        ],
    );
    b.set_geom(ub, unbalance_asset());
    let fj = b.add("fixed_joint", "Bolt", 960.0, 180.0, &[("loc_mode", ch("Relative to A"))]);
    b.con(m, "out", s1, "shaft");
    b.con(m, "stator", g, "shaft");
    b.con(c, "A", s1, "shaft");
    b.con(c, "B", s2, "shaft");
    b.con(sb, "shaft", s2, "shaft");
    b.con(sb, "body", fw, "frame");
    b.con(rev, "A", fw, "frame");
    b.con(rev, "B", gnd, "frame");
    b.con(fj, "A", ub, "frame");
    b.con(fj, "B", fw, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

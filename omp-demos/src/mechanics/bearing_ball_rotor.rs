use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Rotor drum on a stepped shaft with the inner rings of the two bearings; the shaft axis is x and the origin is its
/// middle. The body has the inertia of this shape in steel, scaled to 200 kg.
fn rotor_asset() -> GeometryAsset {
    let cyl =
        |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let mut shapes = vec![
        ("Shaft", Union, cyl(-0.12, 0.12, 0.03)),
        ("Seat left", Union, cyl(-0.18, -0.12, 0.0225)),
        ("Seat right", Union, cyl(0.12, 0.18, 0.0225)),
        ("Shaft end left", Union, cyl(-0.2, -0.18, 0.018)),
        ("Shaft end right", Union, cyl(0.18, 0.2, 0.018)),
        ("Inner ring A", Union, cyl(-0.1595, -0.1405, 0.03)),
        ("Inner ring B", Union, cyl(0.1405, 0.1595, 0.03)),
        ("Drum", Union, cyl(-0.11, 0.11, 0.192)),
        ("Coupling half", Union, cyl(0.182, 0.2, 0.035)),
    ];
    let holes = [
        "Balancing hole 1",
        "Balancing hole 2",
        "Balancing hole 3",
        "Balancing hole 4",
        "Balancing hole 5",
        "Balancing hole 6",
    ];
    for (k, name) in holes.into_iter().enumerate() {
        let (s, c) = (k as f64 * std::f64::consts::PI / 3.0).sin_cos();
        let (y, z) = (0.13 * c, 0.13 * s);
        let hole = GeomOp::Cylinder { a: pv3([-0.13, y, z]), b: pv3([0.13, y, z]), radius: pnum(0.022) };
        shapes.push((name, Subtract, hole));
    }
    cad_csg("Rotor", shapes)
}

/// Rigid rotor in two deep groove ball bearings: Hertzian load distribution, varying compliance and
/// the ISO 281 life of the bearings.
pub fn build() -> Project {
    let mut b = B::new(
        "Rotor in deep groove ball bearings (Hertz load zone, varying compliance)",
        "A 200 kg rigid rotor (shaft along x) runs at 1500 rpm in two deep groove ball bearings (Z = 9 balls of 12.7 mm on a 65 mm pitch circle, groove conformities 0.52 / 0.53, steel, zero clearance) 0.3 m apart; gravity loads each bearing radially with F_r = m g / 2 = 981 N. The bearings sum the Hertz contacts Q = K delta^1.5 of the balls, K = 1.10e10 N/m^1.5 from the Hamrock-Brewe contact ellipses (3.47e5 N/mm^1.5, as Harris gives for the 209 bearing). Checks: with a ball on the load line the shaft drops x = (F_r / (K sum cos^2.5 psi_j))^(2/3) = 12.37 um and that ball carries Q_max = 478.0 N (Z Q_max / F_r = 4.385, the Stribeck-Sjovall load-zone integral gives 4.37); half a ball pitch later 432.6 N and 12.32 um. The balls orbit with the cage at (1 - D/d_m)/2 = 0.402 of the shaft speed, so the radial displacement and Q_max pulse at the outer-race ball-pass frequency Z f_c = 90.5 Hz (varying compliance), well below the 174 Hz bounce mode of the rotor on the bearings (radial stiffness 1.19e8 N/m each; the contact damping of 1e4 N s/m per loaded ball settles the drop from the centred start within 0.1 s). The Bearing Life monitor reads the radial load and speed: L10 = (C / P)^3 = (30 kN / 981 N)^3 = 28 600 Mrev = 317 800 h at 1500 rpm (C is a generic round value: enter the rating of your bearing). The rotor drum, the bearing rings and the pedestals are drawn for orientation; mass and inertia are given on the body.",
    );
    // the two pedestals on their base plate; a fixed body so that they can be drawn
    let gnd = b.add("body", "Housing", 80.0, 300.0, &[("pos", v3(0.0, 0.0, -0.25)), ("fixed", yes())]);
    import_step(&mut b, gnd, "bearing_pedestals");
    let rotor = b.add(
        "body",
        "Rotor",
        420.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(200.0)),
            ("inertia", v3(3.657, 2.694, 2.694)),
            ("angvel", v3(157.07963, 0.0, 0.0)),
        ],
    );
    b.set_geom(rotor, rotor_asset());
    let brg = |b: &mut B, name: &str, x: f64, px: f32, py: f32| -> u32 {
        b.add(
            "bearing_rolling",
            name,
            px,
            py,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x, 0.0, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("type", ch("Deep groove ball")),
                ("z", i(9)),
                ("d", n(0.0127)),
                ("dm", n(0.065)),
                ("clearance", n(0.0)),
                ("fi", n(0.52)),
                ("fo", n(0.53)),
                ("E", n(2.08e11)),
                ("nu", n(0.3)),
                ("c_contact", n(1e4)),
                ("cage", b_(true)),
            ],
        )
    };
    let ba = brg(&mut b, "BearingA", -0.15, 260.0, 300.0);
    let bb = brg(&mut b, "BearingB", 0.15, 580.0, 300.0);
    let mot = b.add(
        "motor_rot",
        "Drive",
        420.0,
        20.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Const { v: 157.07963 })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Free")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.con(ba, "A", rotor, "frame");
    b.con(ba, "B", gnd, "frame");
    b.con(bb, "A", rotor, "frame");
    b.con(bb, "B", gnd, "frame");
    let probe = b.add("point_probe", "BearingProbe", 580.0, 140.0, &[("point", v3(-0.15, 0.0, 0.0))]);
    let imu = b.add("sens_imu", "RotorIMU", 580.0, 60.0, &[("rate", n(1000.0)), ("offset", v3(-0.15, 0.0, 0.0))]);
    b.con(mot, "rotor", rotor, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(probe, "at", rotor, "frame");
    b.con(imu, "body", rotor, "frame");
    b.add(
        "ctl_life_bearing",
        "LifeA",
        260.0,
        440.0,
        &[
            ("meas", txt("BearingA | radial force Fr")),
            ("speed_meas", txt("BearingA | speed (rpm)")),
            ("t_skip", n(0.1)),
            ("type", ch("Ball (deep groove, angular contact)")),
            ("c_dyn", n(30000.0)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-4;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

fn b_(v: bool) -> Value {
    Value::Bool(v)
}

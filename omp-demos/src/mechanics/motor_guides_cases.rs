use crate::prelude::*;

/// Body parameters with the mass and inertia of the plain 0.4 x 0.04 x 0.04 m aluminium bar; the forged arm is drawn
/// only. The hub is on the motor axis, 0.2 m from the origin.
fn arm_params(pos: Value) -> [(&'static str, Value); 4] {
    let m = 2700.0 * 0.4 * 0.04 * 0.04;
    let (along, across) = (m * 2.0 * 0.04 * 0.04 / 12.0, m * (0.4 * 0.4 + 0.04 * 0.04) / 12.0);
    [
        ("mass_mode", ch("Given mass, COM and inertia")),
        ("mass", n(m)),
        ("inertia", v3(along, across, across)),
        ("pos", pos),
    ]
}

/// Body parameters of a carriage with the mass `m` and the inertia of a 0.1 m cube.
fn carriage_params(m: f64, pos: Value) -> [(&'static str, Value); 4] {
    let i = m * 0.02 / 12.0;
    [("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(m)), ("inertia", v3(i, i, i)), ("pos", pos)]
}

/// A bar on a speed-driven rotary motor and a block on a force-driven linear actuator, under gravity along -z, with three guide settings as cases:
/// revolute / prismatic, cylindrical / prismatic and free / free.
pub fn build() -> Project {
    let mut b = B::new(
        "Motor guides - revolute, cylindrical and free (cases)",
        "A 0.4 m arm (the 'Bar': 1.73 kg and the inertia of a 40 x 40 mm aluminium bar) hangs off a rotary motor in speed mode (2 pi rad/s about the vertical z axis, pivot at the inner end of the bar, 1 m above the origin) and a 2 kg block is pushed along x by a linear actuator in force mode (10 N); gravity acts along -z. The 'guide' attribute of the two motors is the case choice parameter: the motor adds a guide besides its driven degree of freedom. Case 'Guided': revolute and prismatic guides, the bar circles the axis in the plane z = 1 m and the block slides along x. Case 'Axial slide': a cylindrical guide lets the bar also slide along the axis, so it keeps circling the axis (x = 0.2 cos(2 pi t) m) and falls freely, z = 1 - g t^2 / 2. Case 'Free': the rotary motor with a free guide drives only the relative angle, nothing holds the pivot, so the centre of mass of the bar moves on a straight line, x = 0.2 m, y = 0, falling freely; the linear actuator with a free guide drives only the position along x and the block falls too. Checks: yaw angle 2 pi t (-180 deg at 0.5 s, back to 0 at 1 s) in every case; the block moves with a = F / m = 5 m/s^2, x = 0.625 m at 0.5 s and 2.5 m at 1 s in every case (run: 0.626 and 2.503 m); the free fall is z(0.5 s) = 1 - 1.226 = -0.226 m and z(1 s) = -3.905 m (run, implicit Euler with a step of 1 ms: -0.229 and -3.910 m); the bar centre x is -0.200 m at 0.5 s and +0.200 m at 1 s in the guided cases (run: -0.2000 and +0.2000 m).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 340.0, &[]);
    let bar = b.add("body", "Bar", 300.0, 80.0, &arm_params(v3(0.2, 0.0, 1.0)));
    import_step(&mut b, bar, "drive_arm");
    let spin = b.add(
        "motor_rot",
        "SpinMotor",
        300.0,
        240.0,
        &[
            ("mode", ch("Speed")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(-0.2, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: 2.0 * std::f64::consts::PI })),
            ("guide", Value::Param("rot_guide".into())),
        ],
    );
    let block = b.add("body", "Block", 560.0, 80.0, &carriage_params(2.0, v3(0.0, 1.0, 1.0)));
    import_step(&mut b, block, "linear_carriage");
    let push = b.add(
        "motor_lin",
        "PushMotor",
        560.0,
        240.0,
        &[
            ("mode", ch("Force")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 1.0, 1.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Const { v: 10.0 })),
            ("guide", Value::Param("lin_guide".into())),
        ],
    );
    b.con(spin, "rotor", bar, "frame");
    b.con(spin, "stator", gnd, "frame");
    b.con(push, "slider", block, "frame");
    b.con(push, "guide", gnd, "frame");
    b.p.cases.cases = vec![Case::new("Guided"), Case::new("Axial slide"), Case::new("Free")];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "rot_guide".into(),
            description: "guide of the rotary motor".into(),
            options: vec!["Revolute".into(), "Cylindrical".into(), "Free".into()],
            values: vec!["Revolute".into(), "Cylindrical".into(), "Free".into()],
        },
        ChoiceCaseParam {
            name: "lin_guide".into(),
            description: "guide of the linear actuator".into(),
            options: vec!["Prismatic".into(), "Free".into()],
            values: vec!["Prismatic".into(), "Prismatic".into(), "Free".into()],
        },
    ];
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

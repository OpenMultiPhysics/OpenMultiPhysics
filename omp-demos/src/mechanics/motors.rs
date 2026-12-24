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

pub fn build() -> Project {
    let mut b = B::new(
        "Motors",
        "After demo_MBS_motors: a rotary motor in angle mode swings an arm through a smooth step, a linear actuator in force mode pushes a 2 kg slider against a 200 N/m return spring along X (50 N for 0.5 s: up to 0.42 m), and a linear position motor follows a sine. Checks: the angle motor ends at 1.57 rad = 89.95 deg (run: 89.954 deg); the actuator (m = 2 kg, k = 200 N/m, c = 5 N s/m, zeta = 0.125, omega = 10 rad/s) peaks at (F / k) (1 + exp(-pi zeta / sqrt(1 - zeta^2))) = 0.25 * 1.673 = 0.418 m at t_on + pi / omega_d = 0.82 s (run: 0.418 m at 0.816 s); the position motor follows 0.2 sin(pi t) (0.2 m at 0.5 s, run 0.200 m).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 400.0, &[]);
    let arm = b.add("body", "Arm", 300.0, 80.0, &arm_params(v3(0.2, 0.0, 0.0)));
    import_step(&mut b, arm, "drive_arm");
    let m1 = b.add(
        "motor_rot",
        "AngleMotor",
        300.0,
        240.0,
        &[
            ("mode", ch("Angle")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(-0.2, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 1.57 })),
        ],
    );
    let sl = b.add("body", "Slider", 560.0, 80.0, &carriage_params(2.0, v3(0.0, 1.0, 0.0)));
    let carriage_geom = import_step(&mut b, sl, "linear_carriage");
    let m2 = b.add(
        "motor_lin",
        "ForceActuator",
        560.0,
        240.0,
        &[
            ("mode", ch("Force")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 1.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Pulse { t_on: 0.5, t_off: 1.0, value: 50.0 })),
        ],
    );
    let sp = b.add(
        "tsda",
        "ReturnSpring",
        700.0,
        160.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.0, 1.0, 0.0)),
            ("pb", v3(-0.5, 1.0, 0.0)),
            ("k", n(200.0)),
            ("c", n(5.0)),
            ("l0", n(0.5)),
        ],
    );
    let sl2 = b.add("body", "Shuttle", 820.0, 80.0, &carriage_params(1.0, v3(0.0, 2.0, 0.0)));
    b.bind_geom(sl2, carriage_geom);
    let m3 = b.add(
        "motor_lin",
        "PositionMotor",
        820.0,
        240.0,
        &[
            ("mode", ch("Position")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 2.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Sine { amp: 0.2, freq: 0.5, phase: 0.0, offset: 0.0 })),
        ],
    );
    b.con(m1, "rotor", arm, "frame");
    b.con(m1, "stator", gnd, "frame");
    b.con(m2, "slider", sl, "frame");
    b.con(m2, "guide", gnd, "frame");
    b.con(sp, "A", sl, "frame");
    b.con(sp, "B", gnd, "frame");
    b.con(m3, "slider", sl2, "frame");
    b.con(m3, "guide", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

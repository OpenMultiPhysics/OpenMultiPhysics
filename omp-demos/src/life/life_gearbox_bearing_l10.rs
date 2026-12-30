use crate::prelude::*;

/// Rating life (L10 / L10m) of the input shaft bearing of a gearbox under a three-step duty cycle.
///
/// Pinion pitch radius r = 30 mm (z = 20, module 3 mm), pressure angle 20 deg, two identical bearings
/// share the radial gear force: P = T_in / (2 r cos 20 deg) = 17.74 N per N m of input torque.
pub fn build() -> Project {
    let mut b = B::new(
        "Gearbox input bearing life - L10 and L10m",
        "A speed-controlled motor turns the input shaft of a 4:1 reduction gearbox at 1500 rpm; the output shaft carries a three-step load of 800 / 1500 / 2000 N m for 1 s each (the 0.5 s start-up is not evaluated), which the gearbox passes back to the input as 200 / 375 / 500 N m. The Bearing Life monitor converts the motor torque to the radial load of one of the two input-shaft bearings, P = T / (2 r cos 20 deg) = 17.74 N per N m (pinion pitch radius r = 30 mm), i.e. 3547 / 6651 / 8868 N, and takes the speed from the input shaft. Bearing: generic deep groove ball bearing with C = 50 kN (enter the values of your bearing). Checks: equivalent load P_m = (mean P^3)^(1/3) = 7016.6 N, basic rating life L10 = (C / P_m)^3 = 361.8 Mrev = 4021 h at 1500 rpm; at 95 % reliability the Weibull factor (slope 1.5) is a1 = [ln(1/0.95) / ln(1/0.9)]^(1/1.5) = 0.6189 and the life modification factor is left at a_life = 1 (enter the factor of your bearing maker's method for fatigue limit, lubrication and contamination), so L10m = a1 a_life L10 = 0.6189 L10 = 223.9 Mrev = 2488 h. The damage of the evaluated 3 s (75 revolutions at 1500 rpm) is 75 / (L10m 10^6) = 3.35e-7.",
    );
    let stator = b.add("shaft_ground", "Stator", 60.0, 340.0, &[]);
    let motor = b.add("motor_speed", "Motor", 160.0, 200.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 157.07963 }))]);
    let sin = b.add("shaft", "InputShaft", 300.0, 100.0, &[("inertia", n(0.01))]);
    let gb = b.add(
        "gearbox",
        "Gearbox",
        460.0,
        200.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Spur")),
            ("internal", Value::Bool(false)),
            ("teeth_in", i(20)),
            ("teeth_out", i(80)),
            ("module_mm", n(3.0)),
            ("pressure_angle_deg", n(20.0)),
            ("face_width_mm", n(30.0)),
            ("profile_shift_a", n(0.0)),
            ("profile_shift_b", n(0.0)),
            ("backlash_mm", n(0.10)),
            ("tip_relief_um", n(18.0)),
            ("tip_relief_b_um", n(18.0)),
            ("lead_crowning_um", n(12.0)),
            ("edge_chamfer_mm", n(0.4)),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let sout = b.add("shaft", "OutputShaft", 620.0, 100.0, &[("inertia", n(0.5))]);
    let duty = FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [0.52, -800.0], [1.5, -800.0], [1.52, -1500.0], [2.5, -1500.0], [2.52, -2000.0], [3.5, -2000.0]] };
    let load = b.add("torque_source", "Load", 780.0, 100.0, &[("torque", f(duty))]);
    let gnd = b.add("ground", "Housing ground", 460.0, 380.0, &[]);
    b.con(motor, "out", sin, "shaft");
    b.con(motor, "stator", stator, "shaft");
    b.con(gb, "in", sin, "shaft");
    b.con(gb, "out", sout, "shaft");
    b.con(gb, "housing", gnd, "frame");
    b.con(load, "out", sout, "shaft");
    b.add(
        "ctl_life_bearing",
        "InputBearing",
        300.0,
        460.0,
        &[
            ("meas", txt("Motor | motor torque")),
            ("scale", n(17.7366)),
            ("speed_meas", txt("InputShaft | speed (rpm)")),
            ("t_skip", n(0.5)),
            ("type", ch("Ball (deep groove, angular contact)")),
            ("c_dyn", n(50000.0)),
                        ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(95.0)),
            ("a_life", n(1.0)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}

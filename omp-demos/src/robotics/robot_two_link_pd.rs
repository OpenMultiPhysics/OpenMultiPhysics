//! Two-link arm in a vertical plane: PD position control with gravity compensation.
use crate::prelude::*;

/// Two-link arm (shoulder and elbow torque motors) lifted from the horizontal to q1 = 60°, q2 = −45° by the PID
/// Controller blocks 'ShoulderPD' and 'ElbowPD', which measure the motor angles and set the motor torques.
/// Gravity torques (angles measured up from +X, g = 9.81 m/s²):
///   g1(q) = g·[(m1·lc1 + m2·l1)·cos q1 + m2·lc2·cos(q1 + q2)],   g2(q) = g·m2·lc2·cos(q1 + q2).
/// PD only: the arm settles where K·(q_d − q) = g(q) (a fixed point of q = q_d − K⁻¹·g(q)); with the constant feed-forward
/// bias g(q_d) (Takegaki–Arimoto) the equilibrium is q = q_d exactly.
fn gravity(q1: f64, q2: f64) -> (f64, f64) {
    let (g, m1, m2, l1, lc1, lc2) = (9.81, 5.0, 3.0, 0.5, 0.25, 0.2);
    (g * ((m1 * lc1 + m2 * l1) * q1.cos() + m2 * lc2 * (q1 + q2).cos()), g * m2 * lc2 * (q1 + q2).cos())
}

pub fn build() -> Project {
    let mut b = B::new(
        "Two-link arm - PD control with gravity compensation",
        "A planar two-link arm in a vertical plane (shoulder: 0.5 m, 5 kg link; elbow: 0.4 m, 3 kg link) is driven by two Rotary Motors in Torque control. Two PID Controller blocks (no wires: each names the measured motor angle and the driven torque) lift it from the horizontal to q1 = 60°, q2 = −45° (setpoint ramp from 0.5 s to 1.5 s); shoulder K_p = 400 N·m/rad, K_d = 60 N·m·s/rad, elbow K_p = 150, K_d = 15. Three cases (case parameters [g1], [g2], [ki1], [ki2]): PD only; PD with the constant gravity feed-forward g(q_d) as the controller bias; PID with integral gains 600 and 200 N·m/(rad·s). Analytic check: the holding torques are g1 = 19.17 N·m and g2 = 5.69 N·m at the target (the run gives 19.17 and 5.69 N·m with the feed-forward, and with the integral action once it has settled). PD only cannot hold the target: it settles where K·(q_d − q) = g(q), q1 = 57.07°, q2 = −47.21° (errors 2.93° and 2.22°); the run gives 57.07° and −47.22° with holding torques 20.5 and 5.8 N·m. With the feed-forward the steady error is zero (below 1e-10 rad) and the arm is within 2 % of the target from 1.67 s; PID removes the offset too, but more slowly (within 2 % from 2.8 s, 8.4° overshoot at the shoulder). The peak shoulder torque is 41 N·m while lifting.",
    );
    let (m1, m2, l1, l2) = (5.0, 3.0, 0.5, 0.4);
    let (q1d, q2d) = (60.0_f64.to_radians(), (-45.0_f64).to_radians());
    let (g1, g2) = gravity(q1d, q2d);
    let base = b.add("ground", "Base", 80.0, 260.0, &[]);
    // Mass properties of a solid box (0.5 x 0.06 x 0.06 m and 0.4 x 0.05 x 0.05 m); the CAD links only draw the arm.
    let box_inertia = |m: f64, l: f64, h: f64| {
        let across = m * (l * l + h * h) / 12.0;
        v3(m * 2.0 * h * h / 12.0, across, across)
    };
    let link1 = b.add(
        "body",
        "Link1",
        360.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m1)),
            ("inertia", box_inertia(m1, l1, 0.06)),
            ("pos", v3(l1 / 2.0, 0.0, 0.0)),
        ],
    );
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link1, "arm_link_500y");
    let link2 = b.add(
        "body",
        "Link2",
        640.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m2)),
            ("inertia", box_inertia(m2, l2, 0.05)),
            ("pos", v3(l1 + l2 / 2.0, 0.0, 0.0)),
        ],
    );
    b.p.comp_mut(link2).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, link2, "arm_link_400y");
    // axis -Y: a positive angle swings the arm up from +X
    let shoulder = b.add("motor_rot", "Shoulder", 220.0, 260.0, &[("mode", ch("Torque")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, -1.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    let elbow = b.add("motor_rot", "Elbow", 500.0, 260.0, &[("mode", ch("Torque")), ("pos", v3(l1, 0.0, 0.0)), ("axis", v3(0.0, -1.0, 0.0)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    b.con(shoulder, "rotor", link1, "frame");
    b.con(shoulder, "stator", base, "frame");
    b.con(elbow, "rotor", link2, "frame");
    b.con(elbow, "stator", link1, "frame");
    let pd = |name: &str, x: f32, joint: &str, q_d: f64, kp: f64, kd: f64, ki: &str, bias: &str, lim: f64| {
        (
            name.to_string(),
            x,
            vec![
                ("meas", Value::Text(format!("{joint} | angle"))),
                ("sp", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: q_d })),
                ("target", Value::Text(format!("{joint} | fn"))),
                ("kp", n(kp)),
                ("ki", Value::Param(ki.into())),
                ("kd", n(kd)),
                ("kd_tau", n(5e-3)),
                ("bias", Value::Param(bias.into())),
                ("u_min", n(-lim)),
                ("u_max", n(lim)),
            ],
        )
    };
    for (name, x, p) in [pd("ShoulderPD", 220.0, "Shoulder", q1d, 400.0, 60.0, "ki1", "g1", 150.0), pd("ElbowPD", 500.0, "Elbow", q2d, 150.0, 15.0, "ki2", "g2", 100.0)] {
        b.add("ctl_pid", &name, x, 100.0, &p);
    }
    b.p.cases.cases = vec![
        Case::new("PD only"),
        Case::new("PD + gravity compensation"),
        Case::new("PID"),
    ];
    b.p.cases.params = vec![
        CaseParam { name: "g1".into(), unit: "N·m".into(), description: "shoulder feed-forward torque (bias of ShoulderPD)".into(), values: vec![0.0, g1, 0.0] },
        CaseParam { name: "g2".into(), unit: "N·m".into(), description: "elbow feed-forward torque (bias of ElbowPD)".into(), values: vec![0.0, g2, 0.0] },
        CaseParam { name: "ki1".into(), unit: "N·m/(rad·s)".into(), description: "shoulder integral gain".into(), values: vec![0.0, 0.0, 600.0] },
        CaseParam { name: "ki2".into(), unit: "N·m/(rad·s)".into(), description: "elbow integral gain".into(), values: vec![0.0, 0.0, 200.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

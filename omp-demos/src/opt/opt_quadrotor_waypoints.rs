//! Quadrotor waypoint flight with tilt-to-translate control and BOBYQA gain optimization.
use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};
use std::f64::consts::{PI, SQRT_2};

// Physical parameters (SI): rigid quadrotor, m = 1.20 kg, I = [0.015, 0.015, 0.028] kg*m^2, rotor arms 0.22 m.
const M_QUAD: f64 = 1.20;
const I_XX: f64 = 0.015;
const I_YY: f64 = 0.015;
const I_ZZ: f64 = 0.028;
const G: f64 = 9.81;
const WP_X: f64 = 2.0;
const WP_Y: f64 = 1.5;
const WP_Z: f64 = 2.0;
const Z0: f64 = 0.5;
/// Attitude loop stiffness [N m/rad] and damping [N m s/rad]: omega = 20 rad/s, zeta = 0.8 with I = 0.015 kg m^2.
const K_ANG: f64 = 6.0;
const K_RATE: f64 = 0.48;

/// Fixed target ring on a post that stands on the floor; `z` is the height of the ring center.
fn gate(name: &str, z: f64, radius: f64) -> GeometryAsset {
    cad_union(
        name,
        vec![
            (
                "Ring",
                GeomOp::Torus { center: pv3([0.0; 3]), axis: pv3([0.8, 0.6, 0.0]), major: pnum(radius), minor: pnum(0.018) },
            ),
            ("Post", GeomOp::Cylinder { a: pv3([0.0, 0.0, -z]), b: pv3([0.0, 0.0, 0.01 - radius]), radius: pnum(0.015) }),
            ("Foot", GeomOp::Cylinder { a: pv3([0.0, 0.0, -z]), b: pv3([0.0, 0.0, 0.025 - z]), radius: pnum(0.14) }),
        ],
    )
}

/// A quadrotor has one thrust along its body axis, so it moves sideways only by tilting. Per horizontal axis:
///
/// - outer loop: tilt command theta_c = -(kp_xy e + kd_xy v)/g from the position error e and velocity v,
/// - inner loop: moment M = k_ang (theta_c - theta) - k_rate q (omega = 20 rad/s, zeta = 0.8),
/// - lateral force F = +-m g theta, the small-angle component of the hover thrust (`ThrustX`, `ThrustY`),
///
/// with a separate altitude PD (`AltPD`, feedforward m g) and yaw PD. The closed horizontal loop is close to
/// x'' + kd_xy x' + kp_xy x = kp_xy x_w, so kp_xy = omega^2 and kd_xy = 2 zeta omega: the nominal 1.69 1/s^2 and
/// 2.34 1/s are omega = 1.3 rad/s, zeta = 0.9. Faster gains tilt further: omega = 2.5 rad/s reaches 64 degrees, where
/// the small-angle force model no longer holds, hence the 25 degree tilt limit of the optimization.
pub fn build() -> Project {
    let omega_p: f64 = 1.3;
    let kp_nom = omega_p * omega_p; // 1.69 1/s^2
    let kd_nom = 1.8 * omega_p; // 2.34 1/s
    let omega_z = 3.6;
    let kp_z_nom = M_QUAD * omega_z * omega_z; // 15.552 N/m
    let kd_z_nom = SQRT_2 * M_QUAD * omega_z; // 6.109 N s/m
    let f_hover = M_QUAD * G; // 11.772 N

    let mut b = B::new(
        "Quadrotor 3D waypoint tracking - PD gain optimization",
        &format!(
            "How fast can a quadrotor fly to a waypoint without tilting more than 25 degrees? The craft (m = {M_QUAD:.2} kg, \
             I = [{I_XX:.3}, {I_YY:.3}, {I_ZZ:.3}] kg·m²) starts tilted at (0, 0, {Z0:.2}) m (roll +6, pitch −5, yaw \
             +10 degrees), flies through a ring and hovers at ({WP_X:.1}, {WP_Y:.1}, {WP_Z:.1}) m; BOBYQA optimizes the \
             position and altitude gains.\n\n\
             Model: it moves sideways only by tilting. For x and y, a position loop commands a tilt, an attitude loop \
             (20 rad/s, damping 0.8) turns it into a pitch or roll moment, and the tilt sensor drives the lateral part \
             m·g·θ of the thrust. Altitude (PD with feedforward m·g = {f_hover:.2} N) and yaw have their own PD blocks. \
             Forces and moments act on the center of mass; rotor dynamics and drag are left out.\n\n\
             Design variables: [kp_xy] 0.5–8 1/s², [kd_xy] 0.5–6 1/s, [kp_z] 2–25 N/m, [kd_z] 0.5–15 N·s/m. Objective: \
             squared waypoint error at 2 s plus at 5 s. Constraints: pitch and roll ≤ 25 degrees, overshoot in x, y, z.\n\n\
             Checks: nominal gains [kp_xy] = {kp_nom:.2}, [kd_xy] = {kd_nom:.2} (natural frequency {omega_p:.1} rad/s) reach \
             (1.997, 1.498, 2.000) m at 5 s with 19 degrees of tilt; their objective is 0.29 m². A 40-evaluation run from \
             detuned gains (0.8, 1.2) ends near [kp_xy] = 1.65, [kd_xy] = 1.69 with 0.07 m². Plot Quadrotor | position x, y, z \
             and orientation pitch (Y), roll (X)."
        ),
    );

    b.note(
        60.0,
        20.0,
        "Quadrotor flight to (2.0, 1.5, 2.0) m: position loop commands tilt, attitude loop commands the moment, tilted thrust moves the craft.",
    );

    // ------------------------------------------------------------------ 3D quadrotor, floor & waypoint gates
    let gnd = b.add("ground", "Ground", 120.0, 460.0, &[]);
    let floor = b.add("floor", "Floor", 120.0, 560.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [1.0, 0.75, -0.04], [4.0, 3.2, 0.08], [0.0; 3]));
    let pad = b.add("body", "LaunchPad", 120.0, 660.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pad, cyl_asset("LaunchPad", [0.0, 0.0, 0.0], [0.0, 0.0, 0.02], 0.35));
    b.p.comp_mut(pad).unwrap().material = Some("steel_s355".into());

    let quad = b.add(
        "body",
        "Quadrotor",
        520.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_QUAD)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(I_XX, I_YY, I_ZZ)),
            ("pos", v3(0.0, 0.0, Z0)),
            ("rot", v3(6.0, -5.0, 10.0)),
        ],
    );
    b.p.comp_mut(quad).unwrap().material = Some("cfrp_t300_epoxy".into());
    import_step(&mut b, quad, "quadrotor");

    // target rings: the hover point and the middle of the flight path
    let wp = b.add(
        "body",
        "Waypoint",
        860.0,
        360.0,
        &[("fixed", yes()), ("mass", n(1.0)), ("pos", v3(WP_X, WP_Y, WP_Z)), ("collide", no())],
    );
    b.set_geom(wp, gate("Waypoint", WP_Z, 0.32));
    b.p.comp_mut(wp).unwrap().material = Some("brass_c360".into());

    let mid_gate = b.add(
        "body",
        "MidWaypointGate",
        860.0,
        460.0,
        &[
            ("fixed", yes()),
            ("mass", n(1.0)),
            ("pos", v3(0.5 * WP_X, 0.5 * WP_Y, 1.95)),
            ("collide", no()),
        ],
    );
    b.set_geom(mid_gate, gate("MidWaypointGate", 1.95, 0.34));
    b.p.comp_mut(mid_gate).unwrap().material = Some("al_6061_t6".into());

    // Six unconstrained ("Free") actuators acting at Quadrotor CoM
    let lin_specs = [
        ("ThrustX", [1.0, 0.0, 0.0], 0.0, 260.0_f32, 260.0_f32),
        ("ThrustY", [0.0, 1.0, 0.0], 0.0, 260.0_f32, 340.0_f32),
        ("ThrustZ", [0.0, 0.0, 1.0], f_hover, 260.0_f32, 420.0_f32),
    ];
    for (name, axis, f0, x_ui, y_ui) in lin_specs {
        let act = b.add(
            "motor_lin",
            name,
            x_ui,
            y_ui,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Free")),
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(0.0, 0.0, 0.0)),
                ("axis", v3(axis[0], axis[1], axis[2])),
                ("fn", fc(f0)),
            ],
        );
        b.con(act, "slider", quad, "frame");
        b.con(act, "guide", gnd, "frame");
    }

    let rot_specs = [
        ("RollTorque", [1.0, 0.0, 0.0], 260.0_f32, 500.0_f32),
        ("PitchTorque", [0.0, 1.0, 0.0], 260.0_f32, 580.0_f32),
        ("YawTorque", [0.0, 0.0, 1.0], 260.0_f32, 660.0_f32),
    ];
    for (name, axis, x_ui, y_ui) in rot_specs {
        let act = b.add(
            "motor_rot",
            name,
            x_ui,
            y_ui,
            &[
                ("mode", ch("Torque")),
                ("guide", ch("Free")),
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(0.0, 0.0, 0.0)),
                ("axis", v3(axis[0], axis[1], axis[2])),
                ("fn", fc(0.0)),
            ],
        );
        b.con(act, "rotor", quad, "frame");
        b.con(act, "stator", gnd, "frame");
    }

    // ------------------------------------------------------------------ horizontal control: position -> tilt -> moment
    // (axis, waypoint, tilt angle channel, rate channel, moment, names, sign of the lateral force per tilt)
    let axes = [
        ("x", WP_X, "pitch (Y)", "y", "PitchTorque", ["ErrX", "VelX", "PitchAngle", "PitchRate"], 1.0, 100.0_f32),
        ("y", WP_Y, "roll (X)", "x", "RollTorque", ["ErrY", "VelY", "RollAngle", "RollRate"], -1.0, 180.0_f32),
    ];
    for (axis, target, angle, rate_axis, moment, names, sign, y_ui) in axes {
        let upper = axis.to_uppercase();
        let sensor = |b: &mut B, name: &str, x: f32, meas: String, scale: f64, offset: f64| {
            b.add("ctl_sensor", name, x, y_ui, &[("meas", txt(&meas)), ("scale", n(scale)), ("offset", n(offset))])
        };
        let err = sensor(&mut b, names[0], 120.0, format!("Quadrotor | position {axis}"), 1.0, -target);
        let vel = sensor(&mut b, names[1], 200.0, format!("Quadrotor | velocity {axis}"), 1.0, 0.0);
        let ang = sensor(&mut b, names[2], 280.0, format!("Quadrotor | orientation {angle}"), PI / 180.0, 0.0);
        let rate = sensor(&mut b, names[3], 360.0, format!("Quadrotor | angular velocity {rate_axis}"), 1.0, 0.0);
        // tilt command: theta = -sign (kp e + kd v) / g
        let gain = |k: &str| Value::Param(format!("{}{k} / {G}", if sign > 0.0 { "-" } else { "" }));
        let pos_loop = b.add("ctl_sum", &format!("PosLoop{upper}"), 460.0, y_ui, &[("s1", gain("kp_xy")), ("s2", gain("kd_xy"))]);
        let att_loop = b.add(
            "ctl_sum",
            &format!("AttLoop{upper}"),
            560.0,
            y_ui,
            &[("s1", n(K_ANG)), ("s2", n(-K_ANG)), ("s3", n(-K_RATE))],
        );
        let drive = b.add(
            "ctl_actuator",
            &format!("Moment{upper}"),
            660.0,
            y_ui,
            &[("target", txt(&format!("{moment} | fn"))), ("u_min", n(-1.5)), ("u_max", n(1.5))],
        );
        let lateral = b.add(
            "ctl_actuator",
            &format!("TiltForce{upper}"),
            760.0,
            y_ui,
            &[("target", txt(&format!("Thrust{upper} | fn"))), ("scale", n(sign * f_hover)), ("u_min", n(-8.0)), ("u_max", n(8.0))],
        );
        b.con(err, "out", pos_loop, "in1");
        b.con(vel, "out", pos_loop, "in2");
        b.con(pos_loop, "out", att_loop, "in1");
        b.con(ang, "out", att_loop, "in2");
        b.con(rate, "out", att_loop, "in3");
        b.con(att_loop, "out", drive, "in");
        b.con(ang, "out", lateral, "in");
    }

    b.add(
        "ctl_pid",
        "AltPD",
        440.0,
        100.0,
        &[
            ("meas", txt("Quadrotor | position z")),
            ("sp", f(FnSpec::Step { t0: 0.1, y0: Z0, t1: 0.6, y1: WP_Z })),
            ("target", txt("ThrustZ | fn")),
            ("kp", Value::Param("kp_z".into())),
            ("ki", n(0.0)),
            ("kd", Value::Param("kd_z".into())),
            ("kd_tau", n(0.01)),
            ("bias", n(f_hover)),
            ("u_min", n(0.0)),
            ("u_max", n(30.0)),
        ],
    );

    b.add(
        "ctl_pid",
        "YawPD",
        920.0,
        100.0,
        &[
            ("meas", txt("Quadrotor | orientation yaw (Z)")),
            ("sp", f(FnSpec::Const { v: 0.0 })),
            ("target", txt("YawTorque | fn")),
            ("kp", n(0.036)),
            ("ki", n(0.0)),
            ("kd", n(0.0060)),
            ("kd_tau", n(0.01)),
            ("bias", n(0.0)),
            ("u_min", n(-1.5)),
            ("u_max", n(1.5)),
        ],
    );

    // ------------------------------------------------------------------ Case & BOBYQA optimization setup
    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "kp_xy".into(), unit: "1/s²".into(), description: "horizontal position gain (acceleration per meter)".into(), values: vec![kp_nom] },
        CaseParam { name: "kd_xy".into(), unit: "1/s".into(), description: "horizontal velocity gain (acceleration per m/s)".into(), values: vec![kd_nom] },
        CaseParam { name: "kp_z".into(), unit: "N/m".into(), description: "altitude proportional gain".into(), values: vec![kp_z_nom] },
        CaseParam { name: "kd_z".into(), unit: "N·s/m".into(), description: "altitude derivative gain".into(), values: vec![kd_z_nom] },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "kp_xy".into(), kind: VarKind::Continuous { lo: 0.5, hi: 8.0, log_scale: false }, unit: "1/s²".into(), initial: Some(0.8) },
            DesignVar { param: "kd_xy".into(), kind: VarKind::Continuous { lo: 0.5, hi: 6.0, log_scale: false }, unit: "1/s".into(), initial: Some(1.2) },
            DesignVar { param: "kp_z".into(), kind: VarKind::Continuous { lo: 2.0, hi: 25.0, log_scale: false }, unit: "N/m".into(), initial: Some(4.0) },
            DesignVar { param: "kd_z".into(), kind: VarKind::Continuous { lo: 0.5, hi: 15.0, log_scale: false }, unit: "N·s/m".into(), initial: Some(1.5) },
        ],
        objectives: vec![Objective {
            name: "3D waypoint tracking error".into(),
            expr: format!(
                "pow(at_time(\"Quadrotor.position x\", 2.0) - {WP_X:.1}, 2) \
                 + pow(at_time(\"Quadrotor.position y\", 2.0) - {WP_Y:.1}, 2) \
                 + pow(at_time(\"Quadrotor.position z\", 2.0) - {WP_Z:.1}, 2) \
                 + pow(final(\"Quadrotor.position x\") - {WP_X:.1}, 2) \
                 + pow(final(\"Quadrotor.position y\") - {WP_Y:.1}, 2) \
                 + pow(final(\"Quadrotor.position z\") - {WP_Z:.1}, 2)"
            ),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: "m²".into(),
        }],
        constraints: vec![
            Constraint {
                name: "Altitude overshoot <= 2.15 m".into(),
                expr: "max(\"Quadrotor.position z\")".into(),
                op: CmpOp::Le,
                limit: 2.15,
                tol: 0.0,
            },
            Constraint {
                name: "X overshoot <= 2.15 m".into(),
                expr: "max(\"Quadrotor.position x\")".into(),
                op: CmpOp::Le,
                limit: 2.15,
                tol: 0.0,
            },
            Constraint {
                name: "Y overshoot <= 1.65 m".into(),
                expr: "max(\"Quadrotor.position y\")".into(),
                op: CmpOp::Le,
                limit: 1.65,
                tol: 0.0,
            },
            Constraint {
                name: "Pitch tilt <= 25 deg".into(),
                expr: "max(max(\"Quadrotor.orientation pitch (Y)\"), -min(\"Quadrotor.orientation pitch (Y)\"))".into(),
                op: CmpOp::Le,
                limit: 25.0,
                tol: 0.0,
            },
            Constraint {
                name: "Roll tilt <= 25 deg".into(),
                expr: "max(max(\"Quadrotor.orientation roll (X)\"), -min(\"Quadrotor.orientation roll (X)\"))".into(),
                op: CmpOp::Le,
                limit: 25.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::Bobyqa,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 40,
            seed: 42,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 5.0;
    s.dt = 2e-3;
    s.out_dt = 0.01;
    b.p
}

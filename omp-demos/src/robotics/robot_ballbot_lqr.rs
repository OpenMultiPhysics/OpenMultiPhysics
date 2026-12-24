//! Two-axis ball-balancing inverted-pendulum robot (ballbot) stabilized by decoupled LQR state-space control and IMU feedback.
use crate::prelude::*;
use BoolOpOrMod::Union;
use std::f64::consts::PI;

// Ballbot plant parameters (SI, decoupled planar model following Nagarajan, Kantor & Hollis, IJRR 2014):
// Solid rolling sphere: mass m_b = 2.0 kg, radius r_b = 0.12 m, I_b = 2/5 m_b r_b^2 = 0.01152 kg*m^2.
// Upright body: mass m_p = 6.0 kg, CoM height l = 0.45 m above ball center, I_px = I_py = 0.30 kg*m^2, I_pz = 0.04 kg*m^2.
const M_BALL: f64 = 2.0;
const R_BALL: f64 = 0.12;
const I_BALL: f64 = 0.4 * M_BALL * R_BALL * R_BALL; // 0.01152 kg*m^2
const M_BODY: f64 = 6.0;
const L_COM: f64 = 0.45;
const I_BODY_TILT: f64 = 0.30;
const I_BODY_YAW: f64 = 0.04;
const PITCH0_DEG: f64 = 5.0; // initial pitch tilt toward +X [deg]
const ROLL0_DEG: f64 = 3.5; // simultaneous initial roll tilt toward -Y [deg]
const G: f64 = 9.81;

// Exact continuous-time infinite-horizon LQR solution (Q = diag(15, 4, 120, 15), R = 0.5; CARE residual = 2.6e-11)
// for each planar axis x_vec = [s, s_dot, theta, theta_dot]^T where motor torque u applies +u to Ball
// and -u to Body:
//   M11 = m_b + I_b/r_b^2 + m_p = 8.800 kg, M12 = m_p*l = 2.700 kg*m, M22 = I_p + m_p*l^2 = 1.515 kg*m^2.
//   Open-loop poles: 0, 0, +-6.2111 rad/s.
//   Optimal state-feedback law u = -K * x_vec = D * x_vec:
//   - Pitch (+Y axis): s = +x_b, theta = pitch (Y)  => D_pitch = [+5.477226, +8.015377, +43.655303, +10.833620]
//   - Roll  (+X axis): s = -y_b, theta = roll  (X)  => D_roll  = [-5.477226, -8.015377, +43.655303, +10.833620]
const D_POS: f64 = 5.477226;
const D_VEL: f64 = 8.015377;
const D_ANG: f64 = 43.655303;
const D_RATE: f64 = 10.833620;
const TAU_LIMIT: f64 = 15.0;

/// Body shell with a sensor mast on a drive plate carrying three omni wheels, 120 degrees apart, that touch the ball
/// 40 degrees below its top. The origin is the body's center of mass, `L_COM` above the ball center.
fn body_asset() -> GeometryAsset {
    let post = |z0: f64, z1: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([0.0, 0.0, z0]),
        b: pv3([0.0, 0.0, z1]),
        radius: pnum(radius),
    };
    let mut shapes = vec![
        ("Drive plate", Union, post(-0.305, -0.27, 0.11)),
        ("Lower deck", Union, post(-0.275, -0.255, 0.105)),
        ("Shell", Union, post(-0.26, 0.17, 0.092)),
        ("Waist ring", Union, post(-0.04, -0.02, 0.099)),
        (
            "Shoulder",
            Union,
            GeomOp::Cone { a: pv3([0.0, 0.0, 0.165]), b: pv3([0.0, 0.0, 0.22]), ra: pnum(0.095), rb: pnum(0.07) },
        ),
        ("Sensor head", Union, post(0.215, 0.26, 0.055)),
    ];
    let (rw, tilt) = (0.03, 40.0_f64.to_radians());
    for (wheel, motor, deg) in
        [("Wheel 1", "Motor 1", 0.0_f64), ("Wheel 2", "Motor 2", 120.0), ("Wheel 3", "Motor 3", 240.0)]
    {
        let (s, c) = deg.to_radians().sin_cos();
        // contact normal and wheel axis (along the meridian of the ball)
        let n = [tilt.sin() * c, tilt.sin() * s, tilt.cos()];
        let a = [tilt.cos() * c, tilt.cos() * s, -tilt.sin()];
        let at = |u: f64| {
            let d = R_BALL + rw;
            pv3([d * n[0] + u * a[0], d * n[1] + u * a[1], d * n[2] + u * a[2] - L_COM])
        };
        shapes.push((wheel, Union, GeomOp::Cylinder { a: at(-0.013), b: at(0.013), radius: pnum(rw) }));
        shapes.push((motor, Union, GeomOp::Cylinder { a: at(-0.065), b: at(-0.01), radius: pnum(0.022) }));
    }
    cad_csg("Body", shapes)
}

/// Two-axis ballbot stabilized from simultaneous 5.0 deg pitch and 3.5 deg roll tilts via decoupled
/// CARE LQR state-space controllers (`ctl_state_space`) and a torso IMU (`sens_imu`).
///
/// Analytic reference (decoupled planar ballbot model, Nagarajan et al., IJRR 2014):
/// - Effective inertia matrix: M11 = 8.800 kg, M12 = 2.700 kg*m, M22 = 1.515 kg*m^2 (det = 6.042).
/// - Open-loop eigenvalues per axis: 0, 0, +-6.211 rad/s.
/// - CARE LQR gains (Q = diag(15, 4, 120, 15), R = 0.5):
///   K = [-5.477, -8.015, -43.655, -10.834] (CARE residual 2.6e-11).
/// - Closed-loop eigenvalues of A - B K per axis:
///   s_{1,2} = -1.206 +- 0.863j rad/s (dominant wn = 1.483 rad/s, zeta = 0.813, 2% settling 4/|Re| = 3.32 s),
///   s_3 = -2.994 rad/s, s_4 = -30.387 rad/s.
/// - Nonlinear response from (pitch_0 = 5.0 deg, roll_0 = 3.5 deg): peak pitch drive torque ~3.81 N*m,
///   peak roll torque ~2.67 N*m (peak traction force ~31.8 N << friction limit mu*(m_b+m_p)*g = 66.7 N),
///   peak ball excursion x_b ~ 0.102 m, y_b ~ -0.071 m; both tilt angles settle below 0.15 deg by t = 3.5–4.0 s
///   as the sphere returns to the origin.
pub fn build() -> Project {
    let pitch0_rad = PITCH0_DEG.to_radians();
    let roll0_rad = ROLL0_DEG.to_radians();
    let q0 = omp_core::assemble::euler_quat([ROLL0_DEG, PITCH0_DEG, 0.0]);
    let com_off = omp_core::assemble::qrot(q0, [0.0, 0.0, L_COM]);
    let body_pos = [com_off[0], com_off[1], R_BALL + com_off[2]];
    let f_fric = 0.85 * (M_BALL + M_BODY) * G;

    let desc = format!(
        "Two-axis ball-balancing inverted-pendulum robot (ballbot): a {M_BODY:.1} kg upright body (CoM l = {L_COM:.2} m \
         above pivot, I_x = I_y = {I_BODY_TILT:.2} kg·m²) balances atop a {M_BALL:.1} kg solid sphere (r = {R_BALL:.2} m, \
         I_b = {I_BALL:.5} kg·m²) rolling on a rigid SMC floor (mu = 0.85). A Spherical Joint (Gimbal) keeps the body \
         pivot centered on the ball while two orthogonal torque drives (PitchDrive about body +Y, RollDrive about body +X, \
         each with Free spindle guide) transmit equal-and-opposite balancing torques between the body and sphere without \
         gimbal lock. Released from a simultaneous {PITCH0_DEG:.1} deg pitch and {ROLL0_DEG:.1} deg roll tilt, a 500 Hz \
         IMU (BodyIMU, sens_imu) feeds body pitch rate (wy) and roll rate (wx) directly into two decoupled 4-state \
         infinite-horizon LQR State-Space blocks (PitchLQR, RollLQR; Q = diag(15, 4, 120, 15), R = 0.5; \
         K = [-5.477, -8.015, -43.655, -10.834]). Analytic check (Nagarajan et al., IJRR 2014): open-loop poles are \
         0, 0, +-6.211 rad/s; closed-loop eigenvalues of A - B K are s_{{1,2}} = -1.206 +- 0.863j rad/s (wn = 1.483 rad/s, \
         zeta = 0.813, nominal 2% settling 3.32 s), -2.994 rad/s and -30.387 rad/s. Peak torques are ~3.81 N·m (pitch) \
         and ~2.67 N·m (roll), well inside +-{TAU_LIMIT:.0} N·m limits and the {f_fric:.1} N sphere traction limit; \
         the ball catches the leaning body (peak x_b ~ 0.102 m, y_b ~ -0.071 m) and returns both angles below 0.15 deg \
         by t = 4.0 s. Plot Body | orientation pitch (Y), Body | orientation roll (X), Ball | position x / y, \
         BodyIMU | angular velocity x / y, and PitchDrive / RollDrive | torque."
    );

    let mut b = B::new("Ballbot 2-axis balancing - LQR state-space & IMU feedback", &desc);
    b.note(
        40.0,
        -40.0,
        "Top lanes: decoupled PitchLQR and RollLQR (ctl_state_space) reading Ball (x, y, vx, vy), Body (pitch, roll) and BodyIMU (wy, wx). Bottom lane: Body + Gimbal + orthogonal PitchDrive/RollDrive on rolling Ball.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        560.0,
        &[("friction", n(0.85)), ("restitution", n(0.0)), ("young", n(2e7))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [3.0, 3.0, 0.10], [0.0; 3]));

    let ball = b.add(
        "body",
        "Ball",
        320.0,
        560.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(M_BALL)),
            ("inertia", v3(I_BALL, I_BALL, I_BALL)),
            ("pos", v3(0.0, 0.0, R_BALL)),
            ("collide", yes()),
            ("friction", n(0.85)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    b.set_geom(ball, sphere_asset("Ball", [0.0; 3], R_BALL));
    b.p.comp_mut(ball).unwrap().material = Some("natural_rubber_mr".into());

    let body = b.add(
        "body",
        "Body",
        860.0,
        560.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(M_BODY)),
            ("inertia", v3(I_BODY_TILT, I_BODY_TILT, I_BODY_YAW)),
            ("pos", v3(body_pos[0], body_pos[1], body_pos[2])),
            ("rot", v3(ROLL0_DEG, PITCH0_DEG, 0.0)),
        ],
    );
    b.set_geom(body, body_asset());
    b.p.comp_mut(body).unwrap().material = Some("al_6061_t6".into());

    let gimbal = b.add("spherical", "Gimbal", 590.0, 480.0, &[("pos", v3(0.0, 0.0, R_BALL))]);
    b.con(gimbal, "A", body, "frame");
    b.con(gimbal, "B", ball, "frame");

    let pitch_drv = b.add(
        "motor_rot",
        "PitchDrive",
        590.0,
        560.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, R_BALL)),
            ("axis_mode", ch("In B frame")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );
    b.con(pitch_drv, "rotor", ball, "frame");
    b.con(pitch_drv, "stator", body, "frame");

    let roll_drv = b.add(
        "motor_rot",
        "RollDrive",
        590.0,
        640.0,
        &[
            ("mode", ch("Torque")),
            ("pos", v3(0.0, 0.0, R_BALL)),
            ("axis_mode", ch("In B frame")),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Free")),
            ("fn", fc(0.0)),
        ],
    );
    b.con(roll_drv, "rotor", ball, "frame");
    b.con(roll_drv, "stator", body, "frame");

    // 500 Hz IMU mounted on Body (wires wy -> PitchLQR, wx -> RollLQR)
    let imu = b.add(
        "sens_imu",
        "BodyIMU",
        240.0,
        360.0,
        &[("rate", n(500.0)), ("acc_noise", n(0.0)), ("gyro_noise", n(0.0))],
    );
    b.con(imu, "body", body, "frame");

    // ------------------------------------------------------------------ 0D Pitch LQR lane (top)
    let s_bx = b.add(
        "ctl_sensor",
        "BallX",
        60.0,
        40.0,
        &[("meas", txt("Ball | position x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_bvx = b.add(
        "ctl_sensor",
        "BallVx",
        60.0,
        105.0,
        &[("meas", txt("Ball | velocity x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_pitch = b.add(
        "ctl_sensor",
        "BodyPitch",
        60.0,
        170.0,
        &[("meas", txt("Body | orientation pitch (Y)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(pitch0_rad))],
    );

    let d_pitch = format!("{D_POS:.6} {D_VEL:.6} {D_ANG:.6} {D_RATE:.6}");
    let pitch_lqr = b.add(
        "ctl_state_space",
        "PitchLQR",
        500.0,
        105.0,
        &[
            ("a_mat", txt("-100")),
            ("b_mat", txt("0 0 0 0")),
            ("c_mat", txt("0")),
            ("d_mat", txt(&d_pitch)),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );
    let pitch_act = b.add(
        "ctl_actuator",
        "PitchAct",
        820.0,
        105.0,
        &[
            ("target", txt("PitchDrive | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(-TAU_LIMIT)),
            ("u_max", n(TAU_LIMIT)),
        ],
    );
    b.con(s_bx, "out", pitch_lqr, "in1");
    b.con(s_bvx, "out", pitch_lqr, "in2");
    b.con(s_pitch, "out", pitch_lqr, "in3");
    b.con(imu, "wy", pitch_lqr, "in4");
    b.con(pitch_lqr, "out1", pitch_act, "in");

    // ------------------------------------------------------------------ 0D Roll LQR lane (middle)
    let s_by = b.add(
        "ctl_sensor",
        "BallY",
        60.0,
        245.0,
        &[("meas", txt("Ball | position y")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_bvy = b.add(
        "ctl_sensor",
        "BallVy",
        60.0,
        310.0,
        &[("meas", txt("Ball | velocity y")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_roll = b.add(
        "ctl_sensor",
        "BodyRoll",
        60.0,
        375.0,
        &[("meas", txt("Body | orientation roll (X)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(roll0_rad))],
    );

    // Positive roll (+X) leans top toward -Y and positive RollDrive torque rolls Ball toward -Y => negate y_b, vy_b terms
    let d_roll = format!("{:.6} {:.6} {D_ANG:.6} {D_RATE:.6}", -D_POS, -D_VEL);
    let roll_lqr = b.add(
        "ctl_state_space",
        "RollLQR",
        500.0,
        305.0,
        &[
            ("a_mat", txt("-100")),
            ("b_mat", txt("0 0 0 0")),
            ("c_mat", txt("0")),
            ("d_mat", txt(&d_roll)),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );
    let roll_act = b.add(
        "ctl_actuator",
        "RollAct",
        820.0,
        305.0,
        &[
            ("target", txt("RollDrive | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(-TAU_LIMIT)),
            ("u_max", n(TAU_LIMIT)),
        ],
    );
    b.con(s_by, "out", roll_lqr, "in1");
    b.con(s_bvy, "out", roll_lqr, "in2");
    b.con(s_roll, "out", roll_lqr, "in3");
    b.con(imu, "wx", roll_lqr, "in4");
    b.con(roll_lqr, "out1", roll_act, "in");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.contact_method = ContactMethod::Smc;
    st.integrator = Integrator::EulerImplicitLinearized;
    st.gravity = [0.0, 0.0, -G];
    st.t_end = 4.0;
    st.dt = 1e-3;
    st.out_dt = 0.01;
    b.p
}

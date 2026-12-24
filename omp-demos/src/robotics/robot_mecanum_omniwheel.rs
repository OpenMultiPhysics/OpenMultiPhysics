//! Four-wheel mecanum omnidirectional mobile robot executing forward drive, lateral strafe, and zero-radius yaw spin.
use crate::prelude::*;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

// Robot geometry [m] and masses [kg] (academic 4-wheel X-configuration mecanum platform):
// Half-wheelbase l_x = 0.20 m, half-track l_y = 0.20 m (l_x + l_y = 0.40 m), wheel radius r_w = 0.08 m.
const LX: f64 = 0.20;
const LY: f64 = 0.20;
const R_W: f64 = 0.08;
const M_CHASSIS: f64 = 12.0;
const M_HUB: f64 = 0.50;
const M_ROLLER: f64 = 0.50;
const M_TOTAL: f64 = M_CHASSIS + 4.0 * (M_HUB + M_ROLLER); // 16.0 kg

// Nominal wheel speed command [rad/s] and three 1.2 s holonomic maneuver segments (t_end = 3.6 s):
// Each phase uses a symmetric trapezoid: 0.25 s ramp-up, 0.70 s cruise, 0.25 s ramp-down (effective area = 0.95 s).
//   Phase 1 (0.0..1.2 s): Forward drive (+X)   w = (+7.5, +7.5, +7.5, +7.5) => v_x = +0.60 m/s, dx = +0.570 m
//   Phase 2 (1.2..2.4 s): Lateral strafe (+Y)  w = (-7.5, +7.5, +7.5, -7.5) => v_y = +0.60 m/s, dy = +0.570 m
//   Phase 3 (2.4..3.6 s): Zero-radius CCW spin w = (-7.5, +7.5, -7.5, +7.5) => w_z = +1.50 rad/s, dpsi = +1.425 rad
const W_NOM: f64 = 7.5;
const K_VEL: f64 = 0.40; // roller traction speed-loop proportional gain [N*m*s/rad]
const TAU_LIMIT: f64 = 2.0; // per-wheel traction torque limit [N*m] (below mu*N*r = 2.67 N*m slip threshold)
const T_END: f64 = 3.6;

/// Builds the 3-phase trapezoidal wheel speed command table `[t, omega_cmd]` [rad/s] for one wheel.
/// Signs `(s_fwd, s_lat, s_yaw)` follow X-pattern mecanum inverse kinematics (Lynch & Park, Ch. 13.2).
fn wheel_speed_table(s_fwd: f64, s_lat: f64, s_yaw: f64) -> Vec<[f64; 2]> {
    let w1 = s_fwd * W_NOM;
    let w2 = s_lat * W_NOM;
    let w3 = s_yaw * W_NOM;
    vec![
        // Phase 1: forward drive (0.0..1.2 s)
        [0.00, 0.0],
        [0.25, w1],
        [0.95, w1],
        [1.20, 0.0],
        // Phase 2: lateral strafe +Y (1.2..2.4 s)
        [1.45, w2],
        [2.15, w2],
        [2.40, 0.0],
        // Phase 3: zero-radius CCW yaw spin +Z (2.4..3.6 s)
        [2.65, w3],
        [3.35, w3],
        [3.60, 0.0],
    ]
}

/// Narrow deck (half width 0.11 m, clear of the rollers) with a drive motor at each wheel, the two axles, a battery box
/// and a scanner.
fn chassis_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Deck", block([0.0, 0.0, 0.0], [0.46, 0.14, 0.07])),
        ("Top plate", block([0.0, 0.0, 0.03], [0.34, 0.22, 0.01])),
        ("Battery box", block([-0.06, 0.0, 0.052], [0.16, 0.13, 0.04])),
        ("Scanner", cyl([0.11, 0.0, 0.03], [0.11, 0.0, 0.072], 0.04)),
        ("Front axle", cyl([LX, -0.14, -0.04], [LX, 0.14, -0.04], 0.016)),
        ("Rear axle", cyl([-LX, -0.14, -0.04], [-LX, 0.14, -0.04], 0.016)),
    ];
    for (name, x, s) in [("Motor FL", LX, 1.0), ("Motor FR", LX, -1.0), ("Motor RL", -LX, 1.0), ("Motor RR", -LX, -1.0)] {
        shapes.push((name, cyl([x, s * 0.035, -0.032], [x, s * 0.108, -0.032], 0.03)));
    }
    cad_union("Chassis", shapes)
}

/// Four-wheel mecanum omnidirectional mobile robot demonstrating forward drive, lateral strafe,
/// and zero-radius yaw spin on a frictional SMC floor.
///
/// Analytic reference (X-pattern mecanum kinematics, r = 0.08 m, l_x = l_y = 0.20 m, w_nom = 7.5 rad/s):
/// - Forward kinematics (Lynch & Park, Modern Robotics, Eq. 13.10):
///     v_x   = (r / 4) * ( w_FL + w_FR + w_RL + w_RR)
///     v_y   = (r / 4) * (-w_FL + w_FR + w_RL - w_RR)
///     psi'  = (r / (4*(l_x + l_y))) * (-w_FL + w_FR - w_RL + w_RR)
/// - Phase 1 (0.0..1.2 s, forward): cruise v_x = r*w_nom = 0.600 m/s, v_y = 0, psi' = 0;
///   ideal displacement dx = 0.95 * 0.600 = 0.570 m.
/// - Phase 2 (1.2..2.4 s, lateral strafe +Y): cruise v_y = 0.600 m/s, v_x = 0, psi' = 0;
///   ideal displacement dy = 0.95 * 0.600 = 0.570 m.
/// - Phase 3 (2.4..3.6 s, zero-radius yaw spin): cruise psi' = r*w_nom/(l_x + l_y) = 1.500 rad/s,
///   v_x = v_y = 0; ideal heading change dpsi = 0.95 * 1.500 = 1.425 rad (81.65 deg).
/// - No-slip traction margin: peak acceleration 2.4 m/s^2 requires 13.6 N per roller along its
///   45 deg traction axis vs. Coulomb limit mu*m*g/4 = 33.4 N (2.45x safety margin).
pub fn build() -> Project {
    let v_nom = R_W * W_NOM;
    let wz_nom = R_W * W_NOM / (LX + LY);
    let dx_ideal = 0.95 * v_nom;
    let dpsi_rad = 0.95 * wz_nom;
    let dpsi_deg = dpsi_rad.to_degrees();
    let mu_n = 0.85 * M_TOTAL * 9.81 * 0.25;

    let desc = format!(
        "Four-wheel X-pattern mecanum omnidirectional mobile robot (12.0 kg chassis, four driven wheel hubs \
         and four 45 deg omnidirectional contact rollers on spherical gimbal mounts, total mass {M_TOTAL:.1} kg, \
         r = {R_W:.2} m, l_x = l_y = {LX:.2} m) rolling on a rigid SMC floor (mu = 0.85). Each corner pairs a \
         visible speed-driven wheel hub with a colliding spherical contact roller driven only along its chassis-fixed \
         45 deg traction axis (motor_rot Torque with Free guide) while remaining completely free to spin about its \
         orthogonal 45 deg passive roller axis, faithfully capturing continuous infinite-roller mecanum contact \
         without polygonal chatter. A wired body-frame velocity projection and 4x3 State-Space inverse kinematics \
         block (MecanumIK) close each wheel's traction speed loop against the three-phase command sequence. \
         Analytic checks (no-slip mecanum forward kinematics): (1) Phase 1 (0.0–1.2 s, forward): cruise \
         v_x = r*w = {v_nom:.3} m/s, displacement dx = {dx_ideal:.3} m, v_y = 0, yaw = 0; (2) Phase 2 (1.2–2.4 s, \
         lateral strafe +Y): cruise v_y = {v_nom:.3} m/s, dy = {dx_ideal:.3} m, v_x = 0, yaw = 0; (3) Phase 3 \
         (2.4–3.6 s, zero-radius CCW yaw spin): cruise psi' = r*w/(l_x + l_y) = {wz_nom:.3} rad/s, final heading \
         {dpsi_rad:.3} rad ({dpsi_deg:.2} deg) while Chassis (x, y) remains stationary at ({dx_ideal:.3}, {dx_ideal:.3}) m. \
         Peak roller traction force ~13.6 N stays well below the Coulomb friction limit mu*N = {mu_n:.1} N. \
         Plot Chassis | position x / y, Chassis | velocity x / y, Chassis | angular velocity z, and Chassis | orientation yaw (Z)."
    );

    let mut b = B::new("Mecanum omnidirectional robot - forward, strafe and yaw spin", &desc);
    b.note(
        40.0,
        -40.0,
        "Top lane: body-frame velocity projection + MecanumIK (ctl_state_space) + 4 wheel traction loops. Bottom lane: 3D chassis, 4 speed-driven hubs, and 4 gimbaled 45 deg contact rollers on SMC Floor.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        660.0,
        &[("friction", n(0.85)), ("young", n(2e7)), ("restitution", n(0.0))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [4.0, 4.0, 0.10], [0.0; 3]));

    let chassis = b.add(
        "body",
        "Chassis",
        300.0,
        660.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_CHASSIS)),
            // of a 0.46 x 0.22 x 0.07 m deck with two axles 40 mm below its middle
            ("com", v3(0.0, 0.0, -0.0019754816)),
            ("inertia", v3(0.055882603, 0.22964164, 0.27418197)),
            ("pos", v3(0.0, 0.0, R_W + 0.04)),
        ],
    );
    b.set_geom(chassis, chassis_asset());
    b.p.comp_mut(chassis).unwrap().material = Some("al_6061_t6".into());

    // wheel hubs: side plates around the roller sphere that stands for the ring of rollers (one part for all four)
    let mut hub_geom = None;
    let roller_geom = b.add_geom(sphere_asset("ContactRoller", [0.0; 3], R_W));

    struct WheelCfg {
        tag: &'static str,
        x: f64,
        y: f64,
        /// Roller traction sign s_i: traction vector u_trac = (1, s_i, 0)/sqrt(2),
        /// driven roll axis a_drv = (-s_i, 1, 0)/sqrt(2).
        s_trac: f64,
        s_fwd: f64,
        s_lat: f64,
        s_yaw: f64,
        ik_out: &'static str,
        row_y: f32,
    }
    let wheels = [
        WheelCfg { tag: "FL", x: LX, y: LY, s_trac: -1.0, s_fwd: 1.0, s_lat: -1.0, s_yaw: -1.0, ik_out: "out1", row_y: 440.0 },
        WheelCfg { tag: "FR", x: LX, y: -LY, s_trac: 1.0, s_fwd: 1.0, s_lat: 1.0, s_yaw: 1.0, ik_out: "out2", row_y: 580.0 },
        WheelCfg { tag: "RL", x: -LX, y: LY, s_trac: 1.0, s_fwd: 1.0, s_lat: 1.0, s_yaw: -1.0, ik_out: "out3", row_y: 720.0 },
        WheelCfg { tag: "RR", x: -LX, y: -LY, s_trac: -1.0, s_fwd: 1.0, s_lat: -1.0, s_yaw: 1.0, ik_out: "out4", row_y: 860.0 },
    ];

    // ------------------------------------------------------------------ 0D control & IK lane (top)
    let s_yaw = b.add(
        "ctl_sensor",
        "Yaw",
        60.0,
        40.0,
        &[("meas", txt("Chassis | orientation yaw (Z)")), ("scale", n(PI / 180.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_vxw = b.add(
        "ctl_sensor",
        "VxWorld",
        60.0,
        120.0,
        &[("meas", txt("Chassis | velocity x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_vyw = b.add(
        "ctl_sensor",
        "VyWorld",
        60.0,
        200.0,
        &[("meas", txt("Chassis | velocity y")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_wz = b.add(
        "ctl_sensor",
        "YawRate",
        60.0,
        280.0,
        &[("meas", txt("Chassis | angular velocity z")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );

    let cos_psi = b.add("ctl_math", "CosYaw", 220.0, 40.0, &[("op", ch("Cos"))]);
    let sin_psi = b.add("ctl_math", "SinYaw", 220.0, 120.0, &[("op", ch("Sin"))]);
    b.con(s_yaw, "out", cos_psi, "in1");
    b.con(s_yaw, "out", sin_psi, "in1");

    // Rotate world-frame chassis velocity into chassis body frame:
    //   v_x^B =  v_x^W cos(psi) + v_y^W sin(psi)
    //   v_y^B = -v_x^W sin(psi) + v_y^W cos(psi)
    let vx_cos = b.add("ctl_math", "VxCos", 380.0, 40.0, &[("op", ch("Multiply"))]);
    let vy_sin = b.add("ctl_math", "VySin", 380.0, 110.0, &[("op", ch("Multiply"))]);
    let vx_sin = b.add("ctl_math", "VxSin", 380.0, 180.0, &[("op", ch("Multiply"))]);
    let vy_cos = b.add("ctl_math", "VyCos", 380.0, 250.0, &[("op", ch("Multiply"))]);
    b.con(s_vxw, "out", vx_cos, "in1");
    b.con(cos_psi, "out", vx_cos, "in2");
    b.con(s_vyw, "out", vy_sin, "in1");
    b.con(sin_psi, "out", vy_sin, "in2");
    b.con(s_vxw, "out", vx_sin, "in1");
    b.con(sin_psi, "out", vx_sin, "in2");
    b.con(s_vyw, "out", vy_cos, "in1");
    b.con(cos_psi, "out", vy_cos, "in2");

    let vx_body = b.add("ctl_sum", "VxBody", 540.0, 75.0, &[("s1", n(1.0)), ("s2", n(1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let vy_body = b.add("ctl_sum", "VyBody", 540.0, 215.0, &[("s1", n(-1.0)), ("s2", n(1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    b.con(vx_cos, "out", vx_body, "in1");
    b.con(vy_sin, "out", vx_body, "in2");
    b.con(vx_sin, "out", vy_body, "in1");
    b.con(vy_cos, "out", vy_body, "in2");

    // 4x3 Mecanum Inverse Kinematics matrix mapping [v_x^B, v_y^B, psi', 0]^T -> [w_FL, w_FR, w_RL, w_RR]^T:
    let inv_r = 1.0 / R_W; // 12.5 rad/m
    let yaw_r = (LX + LY) / R_W; // 5.0
    let d_ik = format!(
        "{inv_r:.4} -{inv_r:.4} -{yaw_r:.4} 0; \
         {inv_r:.4} {inv_r:.4} {yaw_r:.4} 0; \
         {inv_r:.4} {inv_r:.4} -{yaw_r:.4} 0; \
         {inv_r:.4} -{inv_r:.4} {yaw_r:.4} 0"
    );
    let ik = b.add(
        "ctl_state_space",
        "MecanumIK",
        720.0,
        150.0,
        &[
            ("a_mat", txt("-100")),
            ("b_mat", txt("0 0 0 0")),
            ("c_mat", txt("0; 0; 0; 0")),
            ("d_mat", txt(&d_ik)),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );
    b.con(vx_body, "out", ik, "in1");
    b.con(vy_body, "out", ik, "in2");
    b.con(s_wz, "out", ik, "in3");

    for (idx, w) in wheels.iter().enumerate() {
        let tag = w.tag;
        let y0 = w.row_y;
        let tab = wheel_speed_table(w.s_fwd, w.s_lat, w.s_yaw);

        // Visible driven wheel hub (non-colliding cylinder spinning on the chassis axle)
        let hub = b.add(
            "body",
            &format!("{tag}_Hub"),
            740.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_HUB)),
                // of a solid cylinder about Y, r = 36 mm and 164 mm long
                (
                    "inertia",
                    v3(
                        M_HUB * (3.0 * 0.036 * 0.036 + 0.164 * 0.164) / 12.0,
                        M_HUB * 0.036 * 0.036 / 2.0,
                        M_HUB * (3.0 * 0.036 * 0.036 + 0.164 * 0.164) / 12.0,
                    ),
                ),
                ("pos", v3(w.x, w.y, R_W)),
            ],
        );
        b.p.comp_mut(hub).unwrap().material = Some("steel_aisi304".into());
        match hub_geom {
            Some(g) => b.bind_geom(hub, g),
            None => hub_geom = Some(import_step(&mut b, hub, "mecanum_hub")),
        }

        let hub_mot = b.add(
            "motor_rot",
            &format!("{tag}_Motor"),
            540.0,
            y0,
            &[
                ("mode", ch("Speed")),
                ("pos", v3(w.x, w.y, R_W)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", f(FnSpec::Table { pts: tab })),
            ],
        );
        b.con(hub_mot, "rotor", hub, "frame");
        b.con(hub_mot, "stator", chassis, "frame");

        // Omnidirectional contact roller sphere (free about passive 45 deg roller axis, driven about orthogonal traction axis)
        let roller = b.add(
            "body",
            &format!("{tag}_Roller"),
            1160.0,
            y0,
            &[
                ("mass", n(M_ROLLER)),
                ("pos", v3(w.x, w.y, R_W)),
                ("collide", yes()),
                ("friction", n(0.85)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        b.bind_geom(roller, roller_geom);
        b.p.comp_mut(roller).unwrap().material = Some("natural_rubber_mr".into());

        let mount = b.add(
            "spherical",
            &format!("{tag}_Mount"),
            950.0,
            y0 - 25.0,
            &[("pos", v3(w.x, w.y, R_W))],
        );
        b.con(mount, "A", roller, "frame");
        b.con(mount, "B", chassis, "frame");

        let ax_drv = [-w.s_trac * FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0];
        let trac = b.add(
            "motor_rot",
            &format!("{tag}_Traction"),
            950.0,
            y0 + 30.0,
            &[
                ("mode", ch("Torque")),
                ("pos", v3(w.x, w.y, R_W)),
                ("axis_mode", ch("In B frame")),
                ("axis", v3(ax_drv[0], ax_drv[1], ax_drv[2])),
                ("guide", ch("Free")),
                ("fn", fc(0.0)),
            ],
        );
        b.con(trac, "rotor", roller, "frame");
        b.con(trac, "stator", chassis, "frame");

        // Wheel traction speed-error control loop in top control lane
        let cy = 40.0 + 90.0 * (idx as f32);
        let cmd_s = b.add(
            "ctl_sensor",
            &format!("{tag}_Cmd"),
            900.0,
            cy,
            &[("meas", txt(&format!("{tag}_Motor | speed"))), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
        );
        let err = b.add(
            "ctl_sum",
            &format!("{tag}_Ctrl"),
            1060.0,
            cy,
            &[("s1", n(K_VEL)), ("s2", n(-K_VEL)), ("s3", n(0.0)), ("bias", n(0.0))],
        );
        let act = b.add(
            "ctl_actuator",
            &format!("{tag}_Act"),
            1220.0,
            cy,
            &[
                ("target", txt(&format!("{tag}_Traction | fn"))),
                ("scale", n(1.0)),
                ("offset", n(0.0)),
                ("u_min", n(-TAU_LIMIT)),
                ("u_max", n(TAU_LIMIT)),
            ],
        );
        b.con(cmd_s, "out", err, "in1");
        b.con(ik, w.ik_out, err, "in2");
        b.con(err, "out", act, "in");
    }

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.contact_method = ContactMethod::Smc;
    st.gravity = [0.0, 0.0, -9.81];
    st.t_end = T_END;
    st.dt = 1e-3;
    st.out_dt = 0.01;
    b.p
}

//! Articulated 3R arm supervised by a 7-state `ctl_state_machine` + live `ctl_ik` and an SMC
//! elastomer fingertip parallel gripper stacking a pick cube cleanly onto a target base cube.
use crate::prelude::*;
use std::f64::consts::PI;

// Planar vertical (XZ) 3R articulated arm with +Y revolute joints and vertical-down wrist flange:
//   J1 (shoulder): (0, 0, 0.18) m, initial pitch 0.35 rad, upper arm L1 = 0.34 m, m1 = 2.0 kg
//   J2 (elbow):    initial bend 1.65 rad (cumulative 2.00 rad), forearm L2 = 0.32 m, m2 = 1.5 kg
//   J3 (wrist):    initial bend PI - 2.00 rad (cumulative PI -> wrist flange points along -Z),
//                  palm length L3 = 0.06 m, m3 = 0.6 kg, TCP grasp center at +0.12 m along Link3 +Z
// At q = [0, 0, 0], TCP(0) = (0.407560, 0.0, 0.246220) m pointing strictly vertically downward.
const Z_BASE: f64 = 0.18;
const L1: f64 = 0.34;
const L2: f64 = 0.32;
const L3: f64 = 0.06;
const TCP_Z_LOCAL: f64 = 0.12;

const TH1_0: f64 = 0.35;
const TH2_0: f64 = 1.65;
const TH3_0: f64 = PI - (TH1_0 + TH2_0);

const CUBE_L: f64 = 0.050; // 50 mm cubes (PickCube and BaseCube)
const M_PICK: f64 = 0.10; // weight W = 0.981 N
const M_BASE: f64 = 0.50; // stable target base cube on Floor
const E_SMC: f64 = 4.0e7; // elastomer fingertip SMC modulus [Pa]
const MU_SMC: f64 = 0.90;
const E_REST: f64 = 0.02; // near-inelastic elastomer damping for low-bounce SMC grasp & stacking
const F_GRIP: f64 = 18.0; // capped normal pinch force per fingertip [N]
const G: f64 = 9.81;

const X_PICK: f64 = 0.36;
const X_STACK: f64 = 0.52;
const Z_PICK: f64 = 0.030;
const Z_TRANSIT: f64 = 0.160;
const Z_PLACE: f64 = 0.082;
const Z_RETREAT: f64 = 0.200;

/// Bolted base column with the fork around the drum of the first joint.
fn pedestal_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Flange", cyl([0.0, 0.0, 0.0], [0.0, 0.0, 0.016], 0.095)),
        ("Column", cyl([0.0, 0.0, 0.014], [0.0, 0.0, Z_BASE - 0.045], 0.055)),
        ("Fork bridge", cyl([0.0, 0.0, Z_BASE - 0.05], [0.0, 0.0, Z_BASE - 0.032], 0.062)),
        ("Fork cheek left", block([0.0, 0.041, Z_BASE - 0.01], [0.064, 0.016, 0.06])),
        ("Fork cheek right", block([0.0, -0.041, Z_BASE - 0.01], [0.064, 0.016, 0.06])),
        ("Joint drive", cyl([0.0, 0.045, Z_BASE], [0.0, 0.085, Z_BASE], 0.032)),
        ("Joint cap", cyl([0.0, -0.058, Z_BASE], [0.0, -0.045, Z_BASE], 0.022)),
    ];
    for (name, x, y) in [("Bolt 1", 0.056, 0.056), ("Bolt 2", -0.056, 0.056), ("Bolt 3", -0.056, -0.056), ("Bolt 4", 0.056, -0.056)]
    {
        shapes.push((name, cyl([x, y, 0.014], [x, y, 0.024], 0.008)));
    }
    cad_union("BasePedestal", shapes)
}

/// Wrist drum on the third joint, the gripper housing and the rail the two jaws slide on (rail face at z = +66 mm).
fn palm_asset(name: &str) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_union(
        name,
        vec![
            ("Wrist drum", cyl([0.0, -0.026, -0.03], [0.0, 0.026, -0.03], 0.022)),
            ("Neck", cyl([0.0, 0.0, -0.028], [0.0, 0.0, 0.0], 0.02)),
            ("Housing", block([0.0, 0.0, 0.01], [0.056, 0.07, 0.044])),
            ("Guide rail", block([0.0, 0.0, 0.048], [0.048, 0.13, 0.036])),
        ],
    )
}

/// Multi-phase cube stacking using `ctl_state_machine` + `ctl_ik` + SMC elastomer fingertip gripper.
///
/// Analytic reference:
/// - A 7-state Finite State Machine (`PhaseFSM`: `approach -> grasp -> lift -> transit -> place ->
///   release -> retreat`) sequences the pick-and-stack task using live closed-loop sensor guards:
///   `TcpProbe | position z / x` confirms waypoint arrival and `PadForce | fn >= 8.0 N`
///   (`sensor_contact` on `JawL` filtered to `PickCube`) confirms SMC fingertip grasp engagement
///   before lifting.
/// - Piecewise-constant FSM waypoints map through 1D lookup tables (`TargetX`, `TargetZ`, `GripLut`)
///   and slew-rate limiters (`SmoothX`, `SmoothZ` at 0.35 m/s; `GripSmooth` at 0.12 m/s, initialized
///   at exact `FK(0)` with zero startup jump) into `ctl_ik` (`n_dof = 3`, `use_orientation = true`,
///   keeping the wrist strictly vertical down throughout).
/// - SMC Hertz contact (`stiff_contact = true`, `E = 40 MPa`, `mu = 0.90`, `e = 0.02`):
///   `PickCube` weight `W = 0.10 * 9.81 = 0.981 N` requires `F_n >= W/(2*mu) = 0.545 N` per
///   fingertip; the capped `18.0 N` normal pinch provides `2*mu*F_n = 32.4 N` friction capacity
///   (safety factor `33.0`).
/// - Expected final stacked geometry (after `PhaseFSM` completes all 6 transitions into `retreat`):
///   `BaseCube` remains at `(0.52, 0.0, 0.025) m` and `PickCube` settles squarely on top of
///   `BaseCube` at `x ≈ 0.52 m`, `z = 1.5 * L = 0.075 m` (`+0.050 m` above its start height) while
///   `IK | pos_err < 1e-7 m` and `IK | rot_err < 1e-7 rad` at every step.
pub fn build() -> Project {
    let w_pick = M_PICK * G;
    let fn_min = w_pick / (2.0 * MU_SMC);
    let cap = 2.0 * MU_SMC * F_GRIP;
    let sf = cap / w_pick;

    let ry_vec = |ang: f64, v: [f64; 3]| -> [f64; 3] {
        let (s, c) = ang.sin_cos();
        [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
    };

    struct JointDef {
        name: &'static str,
        link: &'static str,
        pos_parent: [f64; 3],
        pitch_rel: f64,
        len: f64,
        width: f64,
        mass: f64,
    }
    let defs = [
        JointDef { name: "J1", link: "Link1", pos_parent: [0.0, 0.0, Z_BASE], pitch_rel: TH1_0, len: L1, width: 0.058, mass: 2.0 },
        JointDef { name: "J2", link: "Link2", pos_parent: [0.0, 0.0, L1], pitch_rel: TH2_0, len: L2, width: 0.048, mass: 1.5 },
        JointDef { name: "J3", link: "Link3", pos_parent: [0.0, 0.0, L2], pitch_rel: TH3_0, len: L3, width: 0.044, mass: 0.6 },
    ];

    let mut p_cur = [0.0; 3];
    let mut pitch_cur = 0.0;
    let mut j_pos = [[0.0; 3]; 3];
    let mut link_com = [[0.0; 3]; 3];
    let mut link_pitch = [0.0; 3];
    let mut json_joints = Vec::with_capacity(3);

    for (k, d) in defs.iter().enumerate() {
        let dp = ry_vec(pitch_cur, d.pos_parent);
        p_cur = [p_cur[0] + dp[0], p_cur[1] + dp[1], p_cur[2] + dp[2]];
        pitch_cur += d.pitch_rel;
        j_pos[k] = p_cur;
        link_pitch[k] = pitch_cur;
        let dc = ry_vec(pitch_cur, [0.0, 0.0, 0.5 * d.len]);
        link_com[k] = [p_cur[0] + dc[0], p_cur[1] + dc[1], p_cur[2] + dc[2]];

        let i_xy = d.mass * (d.len * d.len + d.width * d.width) / 12.0;
        let i_zz = d.mass * (d.width * d.width + d.width * d.width) / 12.0;
        json_joints.push(format!(
            r#"{{"name":"{}","type":"R","axis":[0,1,0],"pos":[{:.6},{:.6},{:.6}],"rpy":[0,{:.15},0],"mass":{:.3},"com":[0,0,{:.6}],"inertia":[{:.8},{:.8},{:.8}],"limits":[-3.0,3.0],"qd_max":8.0}}"#,
            d.name,
            d.pos_parent[0],
            d.pos_parent[1],
            d.pos_parent[2],
            d.pitch_rel,
            d.mass,
            0.5 * d.len,
            i_xy,
            i_xy,
            i_zz,
        ));
    }
    let dtcp = ry_vec(pitch_cur, [0.0, 0.0, TCP_Z_LOCAL]);
    let tcp0 = [p_cur[0] + dtcp[0], p_cur[1] + dtcp[1], p_cur[2] + dtcp[2]];

    let chain_json = format!(
        r#"{{"joints":[{}],"tcp_pos":[0,0,{:.6}],"tcp_rpy":[0,{:.15},0],"gravity":[0,0,-9.81]}}"#,
        json_joints.join(","),
        TCP_Z_LOCAL,
        PI,
    );

    let desc = format!(
        "A 3R vertical-plane articulated robot arm (J1 shoulder at z = 0.18 m, L1 = 0.34 m, L2 = \
         0.32 m, L3 wrist palm with an SMC elastomer fingertip parallel gripper, E = 40 MPa, mu = \
         {MU_SMC:.2}, e = {E_REST:.2}) executes an autonomous 7-phase pick-and-stack sequence \
         supervised by a Finite State Machine (PhaseFSM: approach -> grasp -> lift -> transit -> \
         place -> release -> retreat). Live TcpProbe position feedback (x, z) and Contact Force \
         Sensor feedback (PadForce | fn on JawL against PickCube) guard the state transitions; \
         state-indexed 1D lookup tables and rate limiters (0.35 m/s Cartesian, 0.12 m/s jaw stroke) \
         feed smooth targets into Inverse Kinematics (ctl_ik, vertical-down orientation lock) and \
         wired PI joint velocity servos (J1..J3). Analytic check: ctl_ik solves every 0.5 ms step \
         to IK | pos_err < 1e-7 m and IK | rot_err < 1e-7 rad; PickCube (50 mm cube, m = {M_PICK:.2} kg, \
         W = {w_pick:.3} N) requires F_n >= {fn_min:.3} N per jaw while the capped {F_GRIP:.1} N \
         SMC fingertip pinch supplies {cap:.1} N friction capacity (safety factor {sf:.1}). After \
         all 6 FSM transitions complete into retreat (t = 3.5 s), PickCube rests squarely on top \
         of BaseCube (at x = {X_STACK:.2} m, z = 0.025 m) at stacked height z = 1.5*L = 0.075 m \
         with x ≈ {X_STACK:.2} m. Plot PhaseFSM | out, PadForce | fn, PickCube | position x / z \
         and IK | pos_err."
    );

    let mut b = B::new("Articulated arm - FSM + live IK cube stacking (SMC)", &desc);
    b.note(
        60.0,
        20.0,
        "Top supervisory lane: TcpProbe + PadForce -> PhaseFSM (7 states) -> LUTs + RateLimiters -> IK (ctl_ik) -> S1..S3 servos & JawL/JawR SMC gripper. Bottom 3D lane: 3R arm stacking PickCube onto BaseCube.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 560.0, &[]);
    let pedestal = b.add(
        "body",
        "BasePedestal",
        60.0,
        690.0,
        &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(pedestal, pedestal_asset());
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());
    let floor = b.add(
        "floor",
        "Floor",
        960.0,
        690.0,
        &[("young", n(E_SMC)), ("friction", n(0.85)), ("restitution", n(E_REST))],
    );
    b.set_geom(floor, box_asset("Floor", [0.44, 0.0, -0.025], [1.20, 0.80, 0.05], [0.0; 3]));

    let mut links = Vec::with_capacity(3);
    let mut prev = base;
    for (k, d) in defs.iter().enumerate() {
        let i_xy = d.mass * (d.len * d.len + d.width * d.width) / 12.0;
        let i_zz = d.mass * (d.width * d.width + d.width * d.width) / 12.0;
        let x_j = 210.0 + 240.0 * k as f32;
        let x_l = x_j + 120.0;
        let lid = b.add(
            "body",
            d.link,
            x_l,
            560.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("com", v3(0.0, 0.0, 0.0)),
                ("mass", n(d.mass)),
                ("inertia", v3(i_xy, i_xy, i_zz)),
                ("pos", v3(link_com[k][0], link_com[k][1], link_com[k][2])),
                ("rot", v3(0.0, link_pitch[k].to_degrees(), 0.0)),
            ],
        );
        let mat = ["al_6061_t6", "steel_aisi304", "steel_s355"][k];
        b.p.comp_mut(lid).unwrap().material = Some(mat.into());
        if k == 2 {
            b.set_geom(lid, palm_asset(d.link));
        } else {
            import_step(&mut b, lid, ["tube_link_340", "tube_link_320"][k]);
        }
        let jid = b.add(
            "motor_rot",
            d.name,
            x_j,
            560.0,
            &[
                ("mode", ch("Speed")),
                ("pos", v3(j_pos[k][0], j_pos[k][1], j_pos[k][2])),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        b.con(jid, "rotor", lid, "frame");
        b.con(jid, "stator", prev, "frame");
        links.push(lid);
        prev = lid;
    }

    let palm = links[2];
    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        960.0,
        560.0,
        &[("point", v3(0.0, 0.0, TCP_Z_LOCAL - 0.5 * L3))],
    );
    b.con(tcp_probe, "at", palm, "frame");

    // SMC elastomer fingertip parallel gripper (open gap = 82 mm > 50 mm cube; height = 44 mm)
    let jaw_y0 = 0.048; // inner face at +-0.041 m (16 mm clearance per side)
    let jaw_l = b.add(
        "body",
        "JawL",
        1180.0,
        490.0,
        &[
            ("mass", n(0.10)),
            ("pos", v3(tcp0[0], jaw_y0, tcp0[2])),
            ("collide", yes()),
            ("young", n(E_SMC)),
            ("friction", n(MU_SMC)),
            ("restitution", n(E_REST)),
        ],
    );
    b.set_geom(jaw_l, box_asset("JawL", [0.0, 0.0, 0.002], [0.036, 0.014, 0.048], [0.0; 3]));
    b.p.comp_mut(jaw_l).unwrap().material = Some("cfrp_t300_epoxy".into());

    let jaw_r = b.add(
        "body",
        "JawR",
        1180.0,
        630.0,
        &[
            ("mass", n(0.10)),
            ("pos", v3(tcp0[0], -jaw_y0, tcp0[2])),
            ("collide", yes()),
            ("young", n(E_SMC)),
            ("friction", n(MU_SMC)),
            ("restitution", n(E_REST)),
        ],
    );
    b.set_geom(jaw_r, box_asset("JawR", [0.0, 0.0, 0.002], [0.036, 0.014, 0.048], [0.0; 3]));
    b.p.comp_mut(jaw_r).unwrap().material = Some("cfrp_t300_epoxy".into());

    let jaw_l_act = b.add(
        "motor_lin",
        "JawL_Act",
        1040.0,
        490.0,
        &[
            ("mode", ch("Force")),
            ("pos", v3(tcp0[0], jaw_y0, tcp0[2])),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Prismatic")),
            ("fn", fc(0.0)),
        ],
    );
    let jaw_r_act = b.add(
        "motor_lin",
        "JawR_Act",
        1040.0,
        630.0,
        &[
            ("mode", ch("Force")),
            ("pos", v3(tcp0[0], -jaw_y0, tcp0[2])),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("guide", ch("Prismatic")),
            ("fn", fc(0.0)),
        ],
    );
    b.con(jaw_l_act, "slider", jaw_l, "frame");
    b.con(jaw_l_act, "guide", palm, "frame");
    b.con(jaw_r_act, "slider", jaw_r, "frame");
    b.con(jaw_r_act, "guide", palm, "frame");

    // Live contact wrench sensor on JawL measuring fingertip pinch normal force against PickCube
    let pad_force = b.add(
        "sensor_contact",
        "PadForce",
        60.0,
        290.0,
        &[("counterpart", txt("PickCube")), ("rate", n(0.0))],
    );
    b.con(pad_force, "body", jaw_l, "frame");

    // PickCube (mobile 50 mm cube) and BaseCube (target 50 mm cube to stack onto)
    let pick_cube = b.add(
        "body",
        "PickCube",
        1360.0,
        520.0,
        &[
            ("mass", n(M_PICK)),
            ("pos", v3(X_PICK, 0.0, 0.5 * CUBE_L)),
            ("collide", yes()),
            ("young", n(E_SMC)),
            ("friction", n(MU_SMC)),
            ("restitution", n(E_REST)),
        ],
    );
    b.set_geom(pick_cube, box_asset("PickCube", [0.0; 3], [CUBE_L; 3], [0.0; 3]));
    b.p.comp_mut(pick_cube).unwrap().material = Some("cu_c11000".into());

    let base_cube = b.add(
        "body",
        "BaseCube",
        1360.0,
        650.0,
        &[
            ("mass", n(M_BASE)),
            ("pos", v3(X_STACK, 0.0, 0.5 * CUBE_L)),
            ("collide", yes()),
            ("young", n(E_SMC)),
            ("friction", n(0.85)),
            ("restitution", n(E_REST)),
        ],
    );
    b.set_geom(base_cube, box_asset("BaseCube", [0.0; 3], [CUBE_L; 3], [0.0; 3]));
    b.p.comp_mut(base_cube).unwrap().material = Some("brass_c360".into());

    // ------------------------------------------------------------------ 0D FSM + IK + servo lane (top)
    let tcp_z_meas = b.add(
        "ctl_sensor",
        "TcpZMeas",
        60.0,
        90.0,
        &[("meas", txt("TcpProbe | position z")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(tcp0[2]))],
    );
    let tcp_x_meas = b.add(
        "ctl_sensor",
        "TcpXMeas",
        60.0,
        190.0,
        &[("meas", txt("TcpProbe | position x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(tcp0[0]))],
    );

    let fsm = b.add(
        "ctl_state_machine",
        "PhaseFSM",
        250.0,
        190.0,
        &[
            ("states", txt("approach=1; grasp=2; lift=3; transit=4; place=5; release=6; retreat=7")),
            ("initial_state", txt("approach")),
            (
                "transitions",
                txt("approach -> grasp when u1 <= 0.036 and dwell >= 0.65; grasp -> lift when u3 >= 8.0 and dwell >= 0.35; lift -> transit when u1 >= 0.150 and dwell >= 0.45; transit -> place when u2 >= 0.514 and dwell >= 0.55; place -> release when u1 <= 0.088 and dwell >= 0.45; release -> retreat when dwell >= 0.35"),
            ),
            ("min_dwell", n(0.0)),
        ],
    );
    b.con(tcp_z_meas, "out", fsm, "in1");
    b.con(tcp_x_meas, "out", fsm, "in2");
    b.con(pad_force, "fn", fsm, "in3");

    let target_x = b.add(
        "ctl_lut1d",
        "TargetX",
        440.0,
        80.0,
        &[
            ("inline_x", txt("1, 2, 3, 4, 5, 6, 7")),
            ("inline_y", txt(&format!("{X_PICK}, {X_PICK}, {X_PICK}, {X_STACK}, {X_STACK}, {X_STACK}, {X_STACK}"))),
            ("extrap", ch("Clamp")),
        ],
    );
    let target_z = b.add(
        "ctl_lut1d",
        "TargetZ",
        440.0,
        190.0,
        &[
            ("inline_x", txt("1, 2, 3, 4, 5, 6, 7")),
            ("inline_y", txt(&format!("{Z_PICK}, {Z_PICK}, {Z_TRANSIT}, {Z_TRANSIT}, {Z_PLACE}, {Z_PLACE}, {Z_RETREAT}"))),
            ("extrap", ch("Clamp")),
        ],
    );
    let grip_lut = b.add(
        "ctl_lut1d",
        "GripLut",
        440.0,
        320.0,
        &[
            ("inline_x", txt("1, 2, 3, 4, 5, 6, 7")),
            ("inline_y", txt("0.0, -0.025, -0.025, -0.025, -0.025, 0.0, 0.0")),
            ("extrap", ch("Clamp")),
        ],
    );
    b.con(fsm, "out", target_x, "in1");
    b.con(fsm, "out", target_z, "in1");
    b.con(fsm, "out", grip_lut, "in1");

    let smooth_x = b.add(
        "ctl_rate_limit",
        "SmoothX",
        620.0,
        80.0,
        &[("du_pos", n(0.35)), ("du_neg", n(-0.35)), ("y0", n(tcp0[0])), ("init_from_input", no())],
    );
    let smooth_z = b.add(
        "ctl_rate_limit",
        "SmoothZ",
        620.0,
        190.0,
        &[("du_pos", n(0.35)), ("du_neg", n(-0.35)), ("y0", n(tcp0[2])), ("init_from_input", no())],
    );
    let grip_smooth = b.add(
        "ctl_rate_limit",
        "GripSmooth",
        620.0,
        320.0,
        &[("du_pos", n(0.12)), ("du_neg", n(-0.12)), ("y0", n(0.0)), ("init_from_input", no())],
    );
    b.con(target_x, "out", smooth_x, "in");
    b.con(target_z, "out", smooth_z, "in");
    b.con(grip_lut, "out", grip_smooth, "in");

    let ik = b.add(
        "ctl_ik",
        "IK",
        810.0,
        135.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(3)),
            ("use_orientation", yes()),
            ("rot_mode", ch("Euler XYZ (RPY)")),
            ("damping", n(1e-4)),
            ("max_iters", i(30)),
            ("tol", n(1e-8)),
            ("posture_weight", n(0.0)),
            ("q0", txt("0, 0, 0")),
            ("q_meas", txt("J1 | angle; J2 | angle; J3 | angle")),
        ],
    );
    b.con(smooth_x, "out", ik, "tx");
    b.con(smooth_z, "out", ik, "tz");

    for k in 1..=3 {
        let y_row = 55.0 + 95.0 * (k - 1) as f32;
        let qm = b.add(
            "ctl_sensor",
            &format!("Q{k}"),
            990.0,
            y_row,
            &[("meas", txt(&format!("J{k} | angle"))), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
        );
        let sv = b.add(
            "ctl_pid_gs",
            &format!("S{k}"),
            1160.0,
            y_row,
            &[
                ("sched_pts", txt("0, 1")),
                ("kp_pts", txt("90, 90")),
                ("ki_pts", txt("2000, 2000")),
                ("kd_pts", txt("0, 0")),
                ("u_min", n(-8.0)),
                ("u_max", n(8.0)),
                ("antiwindup", yes()),
            ],
        );
        let act = b.add(
            "ctl_actuator",
            &format!("A{k}"),
            1330.0,
            y_row,
            &[("target", txt(&format!("J{k} | fn"))), ("u_min", n(-8.0)), ("u_max", n(8.0))],
        );
        b.con(ik, &format!("out{k}"), sv, "sp");
        b.con(qm, "out", sv, "meas");
        b.con(sv, "out", act, "in");
    }

    // Parallel SMC gripper wired force-capped impedance servos (symmetric opposing stroke)
    let grip_inv = b.add("ctl_gain", "GripInv", 810.0, 385.0, &[("gain", n(-1.0)), ("bias", n(0.0))]);
    b.con(grip_smooth, "out", grip_inv, "in");

    let jaw_l_pos = b.add(
        "ctl_sensor",
        "JawL_Pos",
        990.0,
        320.0,
        &[("meas", txt("JawL_Act | position")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let jaw_l_pd = b.add(
        "ctl_pid_gs",
        "JawL_PD",
        1160.0,
        320.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("3000, 3000")),
            ("ki_pts", txt("0, 0")),
            ("kd_pts", txt("40, 40")),
            ("kd_tau", n(5e-3)),
            ("u_min", n(-F_GRIP)),
            ("u_max", n(F_GRIP)),
            ("antiwindup", yes()),
        ],
    );
    let jaw_l_cmd = b.add(
        "ctl_actuator",
        "JawL_Cmd",
        1330.0,
        320.0,
        &[("target", txt("JawL_Act | fn")), ("u_min", n(-F_GRIP)), ("u_max", n(F_GRIP))],
    );
    b.con(grip_smooth, "out", jaw_l_pd, "sp");
    b.con(jaw_l_pos, "out", jaw_l_pd, "meas");
    b.con(jaw_l_pd, "out", jaw_l_cmd, "in");

    let jaw_r_pos = b.add(
        "ctl_sensor",
        "JawR_Pos",
        990.0,
        405.0,
        &[("meas", txt("JawR_Act | position")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let jaw_r_pd = b.add(
        "ctl_pid_gs",
        "JawR_PD",
        1160.0,
        405.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("3000, 3000")),
            ("ki_pts", txt("0, 0")),
            ("kd_pts", txt("40, 40")),
            ("kd_tau", n(5e-3)),
            ("u_min", n(-F_GRIP)),
            ("u_max", n(F_GRIP)),
            ("antiwindup", yes()),
        ],
    );
    let jaw_r_cmd = b.add(
        "ctl_actuator",
        "JawR_Cmd",
        1330.0,
        405.0,
        &[("target", txt("JawR_Act | fn")), ("u_min", n(-F_GRIP)), ("u_max", n(F_GRIP))],
    );
    b.con(grip_inv, "out", jaw_r_pd, "sp");
    b.con(jaw_r_pos, "out", jaw_r_pd, "meas");
    b.con(jaw_r_pd, "out", jaw_r_cmd, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Smc;
    s.contact_model = ContactModel::Hertz;
    s.stiff_contact = true;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 3.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}

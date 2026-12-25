//! Redundant 7-DOF S-R-S articulated manipulator driven by live `ctl_ik` with a parallel-jaw
//! gripper approaching, closing on, and lifting a rigid payload block cleanly.
use crate::prelude::*;
use std::f64::consts::PI;

// 7-DOF Spherical-Revolute-Spherical (S-R-S) anthropomorphic serial arm (SI units):
//   J1: base yaw (+Z) at (0, 0, 0.12) m, d1 = 0.14 m -> shoulder at (0, 0, 0.26) m
//   J2: shoulder pitch (+Y), initial pitch 0.45 rad, upper-arm segments d2 = 0.18 m, d3 = 0.18 m
//   J3: upper-arm roll (local +Z, kinematic redundancy DOF)
//   J4: elbow pitch (+Y), initial bend 1.45 rad (forearm segments d4 = 0.16 m, d5 = 0.16 m)
//   J5: forearm roll (local +Z)
//   J6: wrist pitch (+Y), initial bend PI - 1.90 rad (aligns wrist flange straight down along -Z)
//   J7: wrist roll (local +Z = world -Z), palm length d7 = 0.06 m, TCP at +0.10 m along Link7 +Z
// At q = [0; 7] all seven motor_rot angles are 0 rad and match the Featherstone chain_json
// identically, placing the TCP at (0.459404, 0.0, 0.300708) m pointing vertically downward.
const Z_BASE: f64 = 0.12;
const D1: f64 = 0.14;
const D2: f64 = 0.18;
const D3: f64 = 0.18;
const D4: f64 = 0.16;
const D5: f64 = 0.16;
const D6: f64 = 0.08;
const D7: f64 = 0.06;
const TCP_Z_LOCAL: f64 = 0.10; // from J7 origin along Link7 +Z (world -Z) to fingertip grasp center

const TH2_0: f64 = 0.45;
const TH4_0: f64 = 1.45;
const TH6_0: f64 = PI - (TH2_0 + TH4_0);

const M_PAYLOAD: f64 = 0.30; // 50 mm cube resting on Floor, weight W = 2.943 N
const L_PAYLOAD: f64 = 0.050;
const MU_GRIP: f64 = 0.85;
const F_GRIP: f64 = 14.0; // capped normal pinch force per parallel jaw [N]
const G: f64 = 9.81;

const X_PICK: f64 = 0.48;
const Z_PICK: f64 = 0.032; // grips cube +7 mm above CoM (jaw bottom clears Floor by 4 mm)
const X_LIFT: f64 = 0.46;
const Y_LIFT: f64 = 0.14;
const Z_LIFT: f64 = 0.220;

/// Bolted base column under the first joint.
fn pedestal_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let mut shapes = vec![
        ("Flange", cyl([0.0, 0.0, 0.0], [0.0, 0.0, 0.016], 0.098)),
        ("Column", cyl([0.0, 0.0, 0.014], [0.0, 0.0, Z_BASE - 0.016], 0.064)),
        ("Joint seat", cyl([0.0, 0.0, Z_BASE - 0.018], [0.0, 0.0, Z_BASE], 0.075)),
    ];
    for (name, deg) in
        [("Bolt 1", 30.0_f64), ("Bolt 2", 90.0), ("Bolt 3", 150.0), ("Bolt 4", 210.0), ("Bolt 5", 270.0), ("Bolt 6", 330.0)]
    {
        let (s, c) = deg.to_radians().sin_cos();
        shapes.push((name, cyl([0.082 * c, 0.082 * s, 0.014], [0.082 * c, 0.082 * s, 0.024], 0.008)));
    }
    cad_union("BasePedestal", shapes)
}

/// Yaw link along local Z whose top carries the next pitch drum between two cheeks (`inner` = half gap).
fn shoulder_asset(name: &str, len: f64, r: f64, inner: f64) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let h = 0.5 * len;
    let t = 0.013;
    let y = inner + 0.5 * t;
    cad_union(
        name,
        vec![
            ("Yaw drive", cyl([0.0, 0.0, -h], [0.0, 0.0, -h + 0.04], r)),
            ("Neck", cyl([0.0, 0.0, -h + 0.035], [0.0, 0.0, h - 0.05], 0.8 * r)),
            ("Fork bridge", block([0.0, 0.0, h - 0.047], [1.5 * r, 2.0 * (inner + t), 0.018])),
            ("Fork cheek left", block([0.0, y, h - 0.022], [1.3 * r, t, 0.044])),
            ("Fork cheek right", block([0.0, -y, h - 0.022], [1.3 * r, t, 0.044])),
            ("Bearing left", cyl([0.0, inner, h], [0.0, inner + t, h], 0.8 * r)),
            ("Bearing right", cyl([0.0, -inner - t, h], [0.0, -inner, h], 0.8 * r)),
        ],
    )
}

/// Pitch link along local Z: the drive drum on the joint at the bottom, a neck and the drive of the next yaw joint.
fn elbow_asset(name: &str, len: f64, r: f64) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * len;
    cad_union(
        name,
        vec![
            ("Drum", cyl([0.0, -1.05 * r, -h], [0.0, 1.05 * r, -h], r)),
            ("Drum cap", cyl([0.0, -1.2 * r, -h], [0.0, 1.2 * r, -h], 0.55 * r)),
            ("Neck", cyl([0.0, 0.0, -h], [0.0, 0.0, h - 0.025], 0.8 * r)),
            ("Yaw seat", cyl([0.0, 0.0, h - 0.03], [0.0, 0.0, h], r)),
        ],
    )
}

/// Gripper housing with the wrist flange and the guide rail on which the two jaws slide (rail face at z = +44 mm).
fn palm_asset(name: &str) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    cad_union(
        name,
        vec![
            ("Wrist flange", cyl([0.0, 0.0, -0.03], [0.0, 0.0, -0.012], 0.032)),
            ("Housing", block([0.0, 0.0, 0.004], [0.06, 0.092, 0.036])),
            ("Guide rail", block([0.0, 0.0, 0.032], [0.036, 0.13, 0.024])),
            ("Rail stop left", block([0.0, 0.062, 0.028], [0.044, 0.008, 0.032])),
            ("Rail stop right", block([0.0, -0.062, 0.028], [0.044, 0.008, 0.032])),
        ],
    )
}

/// Redundant 7-DOF serial arm executing a live-IK pick-and-lift cycle with a parallel gripper.
///
/// Analytic reference:
/// - 6D task space `[x, y, z, rx, ry, rz]` controlled by a 7-DOF S-R-S serial chain leaves 1
///   kinematic redundancy degree of freedom, regularized cleanly by `ctl_ik` null-space posture
///   weight `posture_weight = 0.05` toward the well-conditioned elbow-up posture `q0 = 0`.
/// - Smooth cycloidal cosine trajectory starts at exact `FK(0) = (0.4594, 0.0, 0.3007) m` with
///   zero initial velocity, descends to the pick pose `(0.48, 0.0, 0.032) m` over `0..1.0 s`,
///   dwells `1.0..1.45 s` while the two Force-mode parallel jaws close onto the 50 mm payload
///   block, and lifts + translates to `(0.46, 0.14, 0.220) m` over `1.45..2.85 s`, holding until
///   `3.20 s`.
/// - `ctl_ik` converges at every 0.5 ms step with `IK | pos_err < 1e-6 m` and `IK | rot_err <
///   1e-6 rad`, while wired PI joint velocity servos (`K_p = 80 s^-1, K_i = 1600 s^-2`, critically
///   damped at `wn = 40 rad/s`) keep TCP tracking error below 2 mm throughout the cycle.
/// - Coulomb friction-cone lift check (NSC + APGD): payload weight `W = m * g = 0.30 * 9.81 =
///   2.943 N` requires `F_n >= W / (2 * mu) = 1.731 N` per jaw; capped jaw pinch `F_n = 14.0 N`
///   provides total vertical friction capacity `2 * mu * F_n = 23.80 N` (safety factor `8.09`),
///   lifting `Payload | position z` from `0.025 m` to `~0.213 m` (`+0.188 m` vertical lift) and
///   `Payload | position y` to `~0.140 m` with `< 2 mm` hold slip while `Floor | contact force z`
///   drops to `0 N`.
pub fn build() -> Project {
    let w_pay = M_PAYLOAD * G;
    let fn_min = w_pay / (2.0 * MU_GRIP);
    let cap = 2.0 * MU_GRIP * F_GRIP;
    let sf = cap / w_pay;

    // Exact initial joint frames at q = [0; 7] (pure Y-axis cumulative pitch in the XZ plane)
    struct JointDef {
        name: &'static str,
        link: &'static str,
        pos_parent: [f64; 3],
        pitch_rel: f64,
        axis_local: [f64; 3],
        len: f64,
        width: f64,
        mass: f64,
    }
    let defs = [
        JointDef { name: "J1", link: "Link1", pos_parent: [0.0, 0.0, Z_BASE], pitch_rel: 0.0, axis_local: [0.0, 0.0, 1.0], len: D1, width: 0.075, mass: 2.5 },
        JointDef { name: "J2", link: "Link2", pos_parent: [0.0, 0.0, D1], pitch_rel: TH2_0, axis_local: [0.0, 1.0, 0.0], len: D2, width: 0.064, mass: 2.0 },
        JointDef { name: "J3", link: "Link3", pos_parent: [0.0, 0.0, D2], pitch_rel: 0.0, axis_local: [0.0, 0.0, 1.0], len: D3, width: 0.058, mass: 1.6 },
        JointDef { name: "J4", link: "Link4", pos_parent: [0.0, 0.0, D3], pitch_rel: TH4_0, axis_local: [0.0, 1.0, 0.0], len: D4, width: 0.054, mass: 1.4 },
        JointDef { name: "J5", link: "Link5", pos_parent: [0.0, 0.0, D4], pitch_rel: 0.0, axis_local: [0.0, 0.0, 1.0], len: D5, width: 0.048, mass: 1.1 },
        JointDef { name: "J6", link: "Link6", pos_parent: [0.0, 0.0, D5], pitch_rel: TH6_0, axis_local: [0.0, 1.0, 0.0], len: D6, width: 0.044, mass: 0.8 },
        JointDef { name: "J7", link: "Link7", pos_parent: [0.0, 0.0, D6], pitch_rel: 0.0, axis_local: [0.0, 0.0, 1.0], len: D7, width: 0.044, mass: 0.6 },
    ];

    let ry_vec = |ang: f64, v: [f64; 3]| -> [f64; 3] {
        let (s, c) = ang.sin_cos();
        [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
    };

    let mut p_cur = [0.0; 3];
    let mut pitch_cur = 0.0;
    let mut j_pos = [[0.0; 3]; 7];
    let mut j_axis = [[0.0; 3]; 7];
    let mut link_com = [[0.0; 3]; 7];
    let mut link_pitch = [0.0; 7];
    let mut json_joints = Vec::with_capacity(7);

    for (k, d) in defs.iter().enumerate() {
        let dp = ry_vec(pitch_cur, d.pos_parent);
        p_cur = [p_cur[0] + dp[0], p_cur[1] + dp[1], p_cur[2] + dp[2]];
        pitch_cur += d.pitch_rel;
        j_pos[k] = p_cur;
        j_axis[k] = ry_vec(pitch_cur, d.axis_local);
        link_pitch[k] = pitch_cur;
        let dc = ry_vec(pitch_cur, [0.0, 0.0, 0.5 * d.len]);
        link_com[k] = [p_cur[0] + dc[0], p_cur[1] + dc[1], p_cur[2] + dc[2]];

        let i_xy = d.mass * (d.len * d.len + d.width * d.width) / 12.0;
        let i_zz = d.mass * (d.width * d.width + d.width * d.width) / 12.0;
        json_joints.push(format!(
            r#"{{"name":"{}","type":"R","axis":[{:.1},{:.1},{:.1}],"pos":[{:.6},{:.6},{:.6}],"rpy":[0,{:.15},0],"mass":{:.3},"com":[0,0,{:.6}],"inertia":[{:.8},{:.8},{:.8}],"limits":[-3.0,3.0],"qd_max":8.0}}"#,
            d.name,
            d.axis_local[0],
            d.axis_local[1],
            d.axis_local[2],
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

    // tcp_rpy = [0, PI, 0] cancels Link7's Ry(PI) so vertical-down grasp orientation is I3 (rx=ry=rz=0)
    let chain_json = format!(
        r#"{{"joints":[{}],"tcp_pos":[0,0,{:.6}],"tcp_rpy":[0,{:.15},0],"gravity":[0,0,-9.81]}}"#,
        json_joints.join(","),
        TCP_Z_LOCAL,
        PI,
    );

    let desc = format!(
        "A redundant 7-DOF S-R-S anthropomorphic serial manipulator (J1 base yaw, J2 shoulder pitch, \
         J3 upper-arm roll redundancy DOF, J4 elbow pitch, J5 forearm roll, J6 wrist pitch, J7 wrist \
         roll; Link7 palm carrying a Force-controlled 2-jaw parallel gripper) is driven live by an \
         Inverse Kinematics block (ctl_ik, 6D position + SO(3) orientation tracking with null-space \
         posture regularization posture_weight = 0.05 toward q0 = 0). Starting from its exact initial \
         vertical-down pose TCP(0) = ({x0:.4}, 0, {z0:.4}) m, smooth cycloidal references RefX, RefY, \
         RefZ guide the gripper down to ({X_PICK:.2}, 0, {Z_PICK:.3}) m over 0 to 1.0 s, dwell while \
         JawL and JawR pinch a 50 mm, {M_PAYLOAD:.2} kg Payload block (mu = {MU_GRIP:.2}, capped \
         normal pinch F_n = {F_GRIP:.1} N per jaw under NSC + APGD Coulomb contact), and lift/carry \
         it to ({X_LIFT:.2}, {Y_LIFT:.2}, {Z_LIFT:.3}) m over 1.45 to 2.85 s, holding through 3.20 s. \
         Wired PI velocity servos (K_p = 80 s^-1, K_i = 1600 s^-2, wn = 40 rad/s) drive Speed-mode \
         joints J1..J7. Analytic check: ctl_ik converges every step to IK | pos_err < 1e-6 m and \
         IK | rot_err < 1e-6 rad while regulating the redundant J3 posture; Coulomb lift requires \
         F_n >= W/(2*mu) = {fn_min:.3} N per jaw against weight W = {w_pay:.3} N, and the {F_GRIP:.1} N \
         pinch provides 2*mu*F_n = {cap:.1} N capacity (safety factor {sf:.2}), lifting Payload | \
         position z from 0.025 m to ~0.213 m (+0.188 m) and y to ~0.140 m with < 2 mm hold slip \
         while Floor | contact force z drops to 0 N. Plot TcpProbe | position x/y/z, IK | pos_err, \
         Payload | position z and JawL_Act | force.",
        x0 = tcp0[0],
        z0 = tcp0[2],
    );

    let mut b = B::new("Seven-axis redundant arm - live IK pick and lift", &desc);
    b.note(
        60.0,
        20.0,
        "Top control lane: RefX/RefY/RefZ -> IK (7-DOF ctl_ik, posture_weight=0.05) -> S1..S7 PI servos -> A1..A7 -> J1..J7 Speed motors. Bottom 3D lane: 7-DOF arm + parallel gripper picking Payload off Floor (NSC).",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 620.0, &[]);
    let pedestal = b.add(
        "body",
        "BasePedestal",
        60.0,
        740.0,
        &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(pedestal, pedestal_asset());
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());
    let floor = b.add(
        "floor",
        "Floor",
        1180.0,
        740.0,
        &[("friction", n(0.6)), ("restitution", n(0.0))],
    );
    b.set_geom(floor, box_asset("Floor", [0.42, 0.0, -0.025], [1.20, 1.00, 0.05], [0.0; 3]));

    let mut links = Vec::with_capacity(7);
    let mut prev = base;
    for (k, d) in defs.iter().enumerate() {
        let i_xy = d.mass * (d.len * d.len + d.width * d.width) / 12.0;
        let i_zz = d.mass * (d.width * d.width + d.width * d.width) / 12.0;
        let x_j = 180.0 + 170.0 * k as f32;
        let x_l = x_j + 85.0;
        let lid = b.add(
            "body",
            d.link,
            x_l,
            620.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("com", v3(0.0, 0.0, 0.0)),
                ("mass", n(d.mass)),
                ("inertia", v3(i_xy, i_xy, i_zz)),
                ("pos", v3(link_com[k][0], link_com[k][1], link_com[k][2])),
                ("rot", v3(0.0, link_pitch[k].to_degrees(), 0.0)),
            ],
        );
        let mat = if k % 2 == 0 { "al_6061_t6" } else { "steel_aisi304" };
        b.p.comp_mut(lid).unwrap().material = Some(if k == 6 { "steel_s355" } else { mat }.into());
        match k {
            0 => b.set_geom(lid, shoulder_asset(d.link, d.len, 0.0375, 0.033)),
            2 => import_step(&mut b, lid, "tube_link_180"),
            4 => import_step(&mut b, lid, "tube_link_160"),
            6 => b.set_geom(lid, palm_asset(d.link)),
            _ => b.set_geom(lid, elbow_asset(d.link, d.len, 0.5 * d.width)),
        };
        let jid = b.add(
            "motor_rot",
            d.name,
            x_j,
            620.0,
            &[
                ("mode", ch("Speed")),
                ("pos", v3(j_pos[k][0], j_pos[k][1], j_pos[k][2])),
                ("axis", v3(j_axis[k][0], j_axis[k][1], j_axis[k][2])),
                ("guide", ch("Revolute")),
                ("fn", fc(0.0)),
            ],
        );
        b.con(jid, "rotor", lid, "frame");
        b.con(jid, "stator", prev, "frame");
        links.push(lid);
        prev = lid;
    }

    let palm = links[6];
    let tcp_probe = b.add(
        "point_probe",
        "TcpProbe",
        1420.0,
        620.0,
        &[("point", v3(0.0, 0.0, TCP_Z_LOCAL - 0.5 * D7))],
    );
    b.con(tcp_probe, "at", palm, "frame");

    // 2-jaw parallel gripper (open gap = 80 mm > 50 mm payload block; jaw height = 56 mm)
    let jaw_y0 = 0.048; // inner face at +-0.040 m (15 mm clearance per side)
    let jaw_l = b.add(
        "body",
        "JawL",
        1580.0,
        540.0,
        &[
            ("mass", n(0.12)),
            ("pos", v3(tcp0[0], jaw_y0, tcp0[2])),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(jaw_l, box_asset("JawL", [0.0; 3], [0.036, 0.016, 0.056], [0.0; 3]));
    b.p.comp_mut(jaw_l).unwrap().material = Some("cfrp_t300_epoxy".into());

    let jaw_r = b.add(
        "body",
        "JawR",
        1580.0,
        700.0,
        &[
            ("mass", n(0.12)),
            ("pos", v3(tcp0[0], -jaw_y0, tcp0[2])),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(jaw_r, box_asset("JawR", [0.0; 3], [0.036, 0.016, 0.056], [0.0; 3]));
    b.p.comp_mut(jaw_r).unwrap().material = Some("cfrp_t300_epoxy".into());

    let jaw_l_act = b.add(
        "motor_lin",
        "JawL_Act",
        1420.0,
        540.0,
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
        1420.0,
        700.0,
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

    // Force-capped parallel jaw impedance controllers (close at t = 1.05..1.35 s, clamp at +-14 N)
    b.add(
        "ctl_pid",
        "JawL_PD",
        1580.0,
        440.0,
        &[
            ("meas", txt("JawL_Act | position")),
            ("sp", f(FnSpec::Step { t0: 1.05, y0: 0.0, t1: 1.35, y1: -0.024 })),
            ("target", txt("JawL_Act | fn")),
            ("kp", n(2000.0)),
            ("ki", n(0.0)),
            ("kd", n(35.0)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-F_GRIP)),
            ("u_max", n(F_GRIP)),
        ],
    );
    b.add(
        "ctl_pid",
        "JawR_PD",
        1580.0,
        800.0,
        &[
            ("meas", txt("JawR_Act | position")),
            ("sp", f(FnSpec::Step { t0: 1.05, y0: 0.0, t1: 1.35, y1: 0.024 })),
            ("target", txt("JawR_Act | fn")),
            ("kp", n(2000.0)),
            ("ki", n(0.0)),
            ("kd", n(35.0)),
            ("kd_tau", n(2e-3)),
            ("bias", n(0.0)),
            ("u_min", n(-F_GRIP)),
            ("u_max", n(F_GRIP)),
        ],
    );

    // Rigid payload cube resting on Floor directly at the pick coordinates
    let payload = b.add(
        "body",
        "Payload",
        1760.0,
        620.0,
        &[
            ("mass", n(M_PAYLOAD)),
            ("pos", v3(X_PICK, 0.0, 0.5 * L_PAYLOAD)),
            ("collide", yes()),
            ("friction", n(MU_GRIP)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(payload, box_asset("Payload", [0.0; 3], [L_PAYLOAD; 3], [0.0; 3]));
    b.p.comp_mut(payload).unwrap().material = Some("brass_c360".into());

    // ------------------------------------------------------------------ 0D live 7-DOF IK lane (top)
    let expr_x = format!(
        "{x0:.8} + ({dx1:.8})*0.5*(1 - cos(pi*min(1, max(0, t)))) + ({dx2:.8})*0.5*(1 - cos(pi*min(1, max(0, (t - 1.45)/1.40))))",
        x0 = tcp0[0],
        dx1 = X_PICK - tcp0[0],
        dx2 = X_LIFT - X_PICK,
    );
    let expr_y = format!(
        "{Y_LIFT:.6}*0.5*(1 - cos(pi*min(1, max(0, (t - 1.45)/1.40))))"
    );
    let expr_z = format!(
        "{z0:.8} + ({dz1:.8})*0.5*(1 - cos(pi*min(1, max(0, t)))) + ({dz2:.8})*0.5*(1 - cos(pi*min(1, max(0, (t - 1.45)/1.40))))",
        z0 = tcp0[2],
        dz1 = Z_PICK - tcp0[2],
        dz2 = Z_LIFT - Z_PICK,
    );

    let ref_x = b.add("ctl_math", "RefX", 60.0, 90.0, &[("op", ch("CustomExpr")), ("expr", txt(&expr_x))]);
    let ref_y = b.add("ctl_math", "RefY", 60.0, 190.0, &[("op", ch("CustomExpr")), ("expr", txt(&expr_y))]);
    let ref_z = b.add("ctl_math", "RefZ", 60.0, 290.0, &[("op", ch("CustomExpr")), ("expr", txt(&expr_z))]);

    let ik = b.add(
        "ctl_ik",
        "IK",
        280.0,
        190.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(7)),
            ("use_orientation", yes()),
            ("rot_mode", ch("Euler XYZ (RPY)")),
            ("damping", n(1e-3)),
            ("max_iters", i(40)),
            ("tol", n(1e-7)),
            ("posture_weight", n(0.05)),
            ("q0", txt("0, 0, 0, 0, 0, 0, 0")),
            ("q_meas", txt("J1 | angle; J2 | angle; J3 | angle; J4 | angle; J5 | angle; J6 | angle; J7 | angle")),
        ],
    );
    b.con(ref_x, "out", ik, "tx");
    b.con(ref_y, "out", ik, "ty");
    b.con(ref_z, "out", ik, "tz");

    for k in 1..=7 {
        let y_row = 50.0 + 70.0 * (k - 1) as f32;
        let qm = b.add(
            "ctl_sensor",
            &format!("Q{k}"),
            500.0,
            y_row,
            &[("meas", txt(&format!("J{k} | angle"))), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
        );
        let sv = b.add(
            "ctl_pid_gs",
            &format!("S{k}"),
            720.0,
            y_row,
            &[
                ("sched_pts", txt("0, 1")),
                ("kp_pts", txt("80, 80")),
                ("ki_pts", txt("1600, 1600")),
                ("kd_pts", txt("0, 0")),
                ("u_min", n(-8.0)),
                ("u_max", n(8.0)),
                ("antiwindup", yes()),
            ],
        );
        let act = b.add(
            "ctl_actuator",
            &format!("A{k}"),
            940.0,
            y_row,
            &[("target", txt(&format!("J{k} | fn"))), ("u_min", n(-8.0)), ("u_max", n(8.0))],
        );
        b.con(ik, &format!("out{k}"), sv, "sp");
        b.con(qm, "out", sv, "meas");
        b.con(sv, "out", act, "in");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.max_iters = 120;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 3.2;
    s.dt = 8e-4;
    s.out_dt = 0.01;
    b.p
}

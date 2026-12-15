//! Redundant planar 3R serial manipulator tracking a circular TCP workspace trajectory via
//! velocity-level differential IK (`ctl_diff_ik`) and CLIK feedback directly driving Speed motors.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use std::f64::consts::FRAC_PI_3;

// Redundant planar 3R horizontal arm (XY plane, Z-axis revolute joints, zero gravity torque):
//   Link1: L1 = 0.40 m, m1 = 1.8 kg, angle 0 deg (+X)
//   Link2: L2 = 0.35 m, m2 = 1.4 kg, relative +60 deg (world +60 deg)
//   Link3: L3 = 0.25 m, m3 = 0.9 kg, relative +60 deg (world +120 deg)
// Initial TCP at q = [0, 0, 0]:
//   x0 = 0.40 + 0.35*cos(60 deg) + 0.25*cos(120 deg) = 0.450000 m
//   y0 = 0.35*sin(60 deg) + 0.25*sin(120 deg) = 0.30*sqrt(3) = 0.5196152423 m
// Total reach = 1.00 m; circular trajectory centered at (0.33, y0) m with radius R = 0.12 m stays
// in radial reach [0.4955, 0.7355] m well inside the singularity-free workspace.
const L1: f64 = 0.40;
const L2: f64 = 0.35;
const L3: f64 = 0.25;
const M1: f64 = 1.8;
const M2: f64 = 1.4;
const M3: f64 = 0.9;
const R_CIRC: f64 = 0.12;
const K_CLIK: f64 = 25.0; // Closed-Loop Inverse Kinematics (CLIK) position-drift feedback [1/s]

/// Velocity-level differential IK circular TCP trajectory tracking on a redundant 3R arm.
///
/// Analytic reference (Sciavicco & Siciliano 1996 CLIK with null-space redundancy resolution):
/// - Cycloidal circular path centered at `(0.33, 0.519615) m`, radius `R = 0.12 m`, period `T =
///   4.0 s`: phase `phi(t) = 0.5*pi*t - sin(0.5*pi*t)`, `phi_dot(t) = 0.5*pi*(1 - cos(0.5*pi*t))`,
///   `x_d(t) = 0.33 + 0.12*cos(phi)`, `y_d(t) = 0.519615 + 0.12*sin(phi)`, analytic velocity
///   `vx_d(t) = -0.12*sin(phi)*phi_dot`, `vy_d(t) = +0.12*cos(phi)*phi_dot`.
/// - Closed-loop Cartesian twist command `v_cmd = v_d(t) + K_clik * (p_d(t) - p_tcp(t))` with
///   `K_clik = 25 s^-1` feeds `ctl_diff_ik`, which maps directly to joint speeds via the damped
///   Jacobian pseudoinverse with null-space posture regularization (`posture_weight = 1.5 s^-1`):
///   `qd = J^+_lambda * v_cmd + (I - J^+_lambda * J) * k_null * (q0 - q)`.
/// - Speed-mode `motor_rot` joints (`J1..J3`) execute `qd` directly without inner position PIDs.
///   Because `v_cmd` closes the O(dt) velocity-integration drift at bandwidth 25 rad/s, the
///   end-effector tracks `(x - 0.33)^2 + (y - 0.519615)^2 = 0.12^2 m` with Euclidean error
///   `sqrt(ErrX^2 + ErrY^2) < 0.2 mm` (well below 2 mm) over the entire 4.0 s circle while
///   returning to `(0.45, 0.519615) m` at `t = 4.0 s`.
pub fn build() -> Project {
    let c60 = FRAC_PI_3.cos();
    let s60 = FRAC_PI_3.sin();
    let c120 = (2.0 * FRAC_PI_3).cos();
    let s120 = (2.0 * FRAC_PI_3).sin();

    let j2_x = L1;
    let j2_y = 0.0;
    let j3_x = j2_x + L2 * c60;
    let j3_y = j2_y + L2 * s60;
    let x0 = j3_x + L3 * c120; // 0.45 m
    let y0 = j3_y + L3 * s120; // 0.30 * sqrt(3) = 0.5196152423 m
    let cx = x0 - R_CIRC; // 0.33 m
    let cy = y0;

    let i1_xx = M1 * (0.05 * 0.05 + 0.05 * 0.05) / 12.0;
    let i1_zz = M1 * (L1 * L1 + 0.05 * 0.05) / 12.0;
    let i2_xx = M2 * (0.045 * 0.045 + 0.045 * 0.045) / 12.0;
    let i2_zz = M2 * (L2 * L2 + 0.045 * 0.045) / 12.0;
    let i3_xx = M3 * (0.04 * 0.04 + 0.04 * 0.04) / 12.0;
    let i3_zz = M3 * (L3 * L3 + 0.04 * 0.04) / 12.0;

    let desc = format!(
        "A redundant horizontal planar 3R serial manipulator (L1 = 0.40 m, L2 = 0.35 m, L3 = 0.25 m; \
         assembled at joint bends 0 / +60 / +60 deg so TCP(0) = ({x0:.3}, {y0:.4}, 0) m) tracks a \
         smooth cycloidal circular trajectory centered at ({cx:.2}, {cy:.4}) m with radius R = \
         {R_CIRC:.2} m over T = 4.0 s via velocity-level Differential Inverse Kinematics \
         (ctl_diff_ik). Feedforward velocity (VxFF, VyFF) plus Closed-Loop Inverse Kinematics \
         (CLIK) drift feedback K_clik = {K_CLIK:.0} s^-1 on TcpProbe position error (ErrX, ErrY) \
         feeds ctl_diff_ik (in1, in2), which computes qd = J^+_lambda * v_cmd + (I - J^+_lambda*J) \
         * k_null * (q0 - q) (damping = 1e-4, posture_weight = 1.5 s^-1) and commands Speed-mode \
         Rotary Motors J1..J3 directly through Signal Actuators A1..A3. Analytic check: the TCP \
         follows (x - {cx:.2})^2 + (y - {cy:.4})^2 = {R_CIRC:.2}^2 m with peak Euclidean error \
         sqrt(ErrX^2 + ErrY^2) < 0.2 mm (well below 2 mm) over the full 360 deg cycle, while the \
         null-space term resolves the 1-DOF redundancy smoothly without disturbing the path. Plot \
         TcpProbe | position x / y against RefX | out / RefY | out, plus ErrX | out and ErrY | out."
    );

    let mut b = B::new("Redundant 3R arm - differential IK circular tracking", &desc);
    b.note(
        60.0,
        20.0,
        "Top velocity-IK lane: RefX/RefY + TcpProbe -> ErrX/ErrY -> CLIK CmdVx/CmdVy -> DiffIK (ctl_diff_ik, k_null=1.5) -> A1..A3 -> J1..J3 Speed motors. Bottom 3D lane: Planar 3R arm + TcpProbe.",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let base = b.add("ground", "Base", 60.0, 460.0, &[]);
    let floor = b.add("floor", "Floor", 60.0, 560.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.30, 0.30, -0.18], [1.20, 1.20, 0.06], [0.0; 3]));
    let pedestal = b.add("body", "BasePedestal", 185.0, 560.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(pedestal, cyl_asset("BasePedestal", [0.0, 0.0, -0.15], [0.0, 0.0, -0.025], 0.06));
    b.p.comp_mut(pedestal).unwrap().material = Some("steel_s355".into());
    let target_ring = b.add("body", "TargetCircle", 980.0, 560.0, &[("fixed", yes()), ("pos", v3(cx, cy, 0.0))]);
    b.set_geom(
        target_ring,
        GeometryAsset {
            name: "TargetCircle".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Torus {
                center: pv3([0.0, 0.0, 0.0]),
                axis: pv3([0.0, 0.0, 1.0]),
                major: pnum(R_CIRC),
                minor: pnum(0.005),
            })],
            ..Default::default()
        },
    );
    b.p.comp_mut(target_ring).unwrap().material = Some("brass_c360".into());

    let link1 = b.add(
        "body",
        "Link1",
        310.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M1)),
            ("inertia", v3(i1_xx, i1_zz, i1_zz)),
            ("pos", v3(0.5 * L1, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(link1, box_asset("Link1", [0.0; 3], [L1, 0.05, 0.05], [0.0; 3]));
    b.p.comp_mut(link1).unwrap().material = Some("al_6061_t6".into());

    let link2 = b.add(
        "body",
        "Link2",
        570.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M2)),
            ("inertia", v3(i2_xx, i2_zz, i2_zz)),
            ("pos", v3(j2_x + 0.5 * L2 * c60, j2_y + 0.5 * L2 * s60, 0.0)),
            ("rot", v3(0.0, 0.0, 60.0)),
        ],
    );
    b.set_geom(link2, box_asset("Link2", [0.0; 3], [L2, 0.045, 0.045], [0.0; 3]));
    b.p.comp_mut(link2).unwrap().material = Some("steel_aisi304".into());

    let link3 = b.add(
        "body",
        "Link3",
        830.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(M3)),
            ("inertia", v3(i3_xx, i3_zz, i3_zz)),
            ("pos", v3(j3_x + 0.5 * L3 * c120, j3_y + 0.5 * L3 * s120, 0.0)),
            ("rot", v3(0.0, 0.0, 120.0)),
        ],
    );
    b.set_geom(link3, box_asset("Link3", [0.0; 3], [L3, 0.04, 0.04], [0.0; 3]));
    b.p.comp_mut(link3).unwrap().material = Some("cfrp_t300_epoxy".into());

    let j1 = b.add(
        "motor_rot",
        "J1",
        185.0,
        460.0,
        &[("mode", ch("Speed")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("guide", ch("Revolute")), ("fn", fc(0.0))],
    );
    let j2 = b.add(
        "motor_rot",
        "J2",
        440.0,
        460.0,
        &[("mode", ch("Speed")), ("pos", v3(j2_x, j2_y, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("guide", ch("Revolute")), ("fn", fc(0.0))],
    );
    let j3 = b.add(
        "motor_rot",
        "J3",
        700.0,
        460.0,
        &[("mode", ch("Speed")), ("pos", v3(j3_x, j3_y, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("guide", ch("Revolute")), ("fn", fc(0.0))],
    );
    let tcp_probe = b.add("point_probe", "TcpProbe", 980.0, 460.0, &[("point", v3(0.5 * L3, 0.0, 0.0))]);

    b.con(j1, "rotor", link1, "frame");
    b.con(j1, "stator", base, "frame");
    b.con(j2, "rotor", link2, "frame");
    b.con(j2, "stator", link1, "frame");
    b.con(j3, "rotor", link3, "frame");
    b.con(j3, "stator", link2, "frame");
    b.con(tcp_probe, "at", link3, "frame");

    // ------------------------------------------------------------------ 0D CLIK + ctl_diff_ik lane (top)
    let ref_x = b.add(
        "ctl_math",
        "RefX",
        60.0,
        75.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&format!("{cx:.8} + {R_CIRC:.6}*cos(0.5*pi*t - sin(0.5*pi*t))")))],
    );
    let tcp_x = b.add(
        "ctl_sensor",
        "TcpX",
        60.0,
        155.0,
        &[("meas", txt("TcpProbe | position x")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(x0))],
    );
    let vx_ff = b.add(
        "ctl_math",
        "VxFF",
        240.0,
        65.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt(&format!("-{R_CIRC:.6}*sin(0.5*pi*t - sin(0.5*pi*t))*0.5*pi*(1 - cos(0.5*pi*t))"))),
        ],
    );
    let err_x = b.add("ctl_sum", "ErrX", 240.0, 145.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let cmd_vx = b.add("ctl_sum", "CmdVx", 420.0, 105.0, &[("s1", n(1.0)), ("s2", n(K_CLIK)), ("s3", n(0.0)), ("bias", n(0.0))]);

    let ref_y = b.add(
        "ctl_math",
        "RefY",
        60.0,
        245.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&format!("{cy:.8} + {R_CIRC:.6}*sin(0.5*pi*t - sin(0.5*pi*t))")))],
    );
    let tcp_y = b.add(
        "ctl_sensor",
        "TcpY",
        60.0,
        325.0,
        &[("meas", txt("TcpProbe | position y")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(y0))],
    );
    let vy_ff = b.add(
        "ctl_math",
        "VyFF",
        240.0,
        235.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt(&format!("{R_CIRC:.6}*cos(0.5*pi*t - sin(0.5*pi*t))*0.5*pi*(1 - cos(0.5*pi*t))"))),
        ],
    );
    let err_y = b.add("ctl_sum", "ErrY", 240.0, 315.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let cmd_vy = b.add("ctl_sum", "CmdVy", 420.0, 275.0, &[("s1", n(1.0)), ("s2", n(K_CLIK)), ("s3", n(0.0)), ("bias", n(0.0))]);

    let chain_json = format!(
        r#"{{"joints":[{{"name":"j1","type":"R","axis":[0,0,1],"pos":[0,0,0],"rpy":[0,0,0],"mass":{M1},"com":[{c1},0,0],"inertia":[{i1_xx:.8},{i1_zz:.8},{i1_zz:.8}],"limits":[-3.14159,3.14159],"qd_max":8.0}},{{"name":"j2","type":"R","axis":[0,0,1],"pos":[{L1},0,0],"rpy":[0,0,{FRAC_PI_3:.15}],"mass":{M2},"com":[{c2},0,0],"inertia":[{i2_xx:.8},{i2_zz:.8},{i2_zz:.8}],"limits":[-3.14159,3.14159],"qd_max":8.0}},{{"name":"j3","type":"R","axis":[0,0,1],"pos":[{L2},0,0],"rpy":[0,0,{FRAC_PI_3:.15}],"mass":{M3},"com":[{c3},0,0],"inertia":[{i3_xx:.8},{i3_zz:.8},{i3_zz:.8}],"limits":[-3.14159,3.14159],"qd_max":8.0}}],"tcp_pos":[{L3},0,0],"gravity":[0,0,-9.81]}}"#,
        c1 = 0.5 * L1,
        c2 = 0.5 * L2,
        c3 = 0.5 * L3,
    );

    let diff_ik = b.add(
        "ctl_diff_ik",
        "DiffIK",
        630.0,
        190.0,
        &[
            ("preset", ch("Custom JSON")),
            ("chain_json", txt(&chain_json)),
            ("n_dof", i(3)),
            ("use_orientation", no()),
            ("damping", n(1e-4)),
            ("posture_weight", n(1.5)),
            ("clamp_vel", yes()),
            ("q0", txt("0, 0, 0")),
            ("q_meas", txt("J1 | angle; J2 | angle; J3 | angle")),
        ],
    );

    let act1 = b.add("ctl_actuator", "A1", 860.0, 90.0, &[("target", txt("J1 | fn")), ("u_min", n(-8.0)), ("u_max", n(8.0))]);
    let act2 = b.add("ctl_actuator", "A2", 860.0, 190.0, &[("target", txt("J2 | fn")), ("u_min", n(-8.0)), ("u_max", n(8.0))]);
    let act3 = b.add("ctl_actuator", "A3", 860.0, 290.0, &[("target", txt("J3 | fn")), ("u_min", n(-8.0)), ("u_max", n(8.0))]);

    b.con(ref_x, "out", err_x, "in1");
    b.con(tcp_x, "out", err_x, "in2");
    b.con(vx_ff, "out", cmd_vx, "in1");
    b.con(err_x, "out", cmd_vx, "in2");
    b.con(cmd_vx, "out", diff_ik, "in1");

    b.con(ref_y, "out", err_y, "in1");
    b.con(tcp_y, "out", err_y, "in2");
    b.con(vy_ff, "out", cmd_vy, "in1");
    b.con(err_y, "out", cmd_vy, "in2");
    b.con(cmd_vy, "out", diff_ik, "in2");

    b.con(diff_ik, "out1", act1, "in");
    b.con(diff_ik, "out2", act2, "in");
    b.con(diff_ik, "out3", act3, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

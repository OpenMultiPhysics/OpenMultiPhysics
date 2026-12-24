//! Delta (Clavel) robot: three actuated arms with parallelogram forearms carry a platform through a pick-and-place cycle.
use crate::prelude::*;
use BoolOpOrMod::Union;
use omp_core::math::v3_dot as dot3;
use std::f64::consts::PI;

// Geometry [m] of a small pick-and-place delta robot hanging from its base plate:
const R_B: f64 = 0.20; // base plate: distance of each arm axis from the centre
const R_P: f64 = 0.05; // platform: distance of each rod pair from the centre
const L_A: f64 = 0.30; // upper arm
const L_F: f64 = 0.80; // forearm rods (carbon tubes)
const W: f64 = 0.10; // distance between the two rods of a parallelogram
const Z_B: f64 = 1.00; // height of the arm axes above the work plane

// Masses [kg]. The rods are massless Distance Constraints; half of the mass of every rod is lumped on each of its ends
// (exact for the potential energy, a point-mass approximation of the rod inertia).
const M_TUBE: f64 = 0.25; // upper arm tube with its fittings
const M_ROD: f64 = 0.07; // one forearm rod with its two ball joints
const M_PLATE: f64 = 0.30; // platform plate
const M_PAY: f64 = 0.60; // gripper and part
const M_ARM: f64 = M_TUBE + M_ROD; // arm with the rod halves lumped at its tip (2 rods x half)
const L_C: f64 = (M_TUBE * 0.5 * L_A + M_ROD * L_A) / M_ARM; // centre of mass of the arm from its axis [m]
const I_J: f64 = M_TUBE * L_A * L_A / 3.0 + M_ROD * L_A * L_A; // arm inertia about its axis [kg m^2]
const M_PLAT: f64 = M_PLATE + 3.0 * M_ROD; // platform body: plate and half of the six rods
const M_LOAD: f64 = M_PLAT + M_PAY; // everything that moves with the platform
const G: f64 = 9.81;

// Pick-and-place path of the platform centre: the Adept cycle (25 mm up, 305 mm across, 25 mm down).
const Z_PICK: f64 = 0.14;
const X_HALF: f64 = 0.1525;
const LIFT: f64 = 0.025;
const PICK: [f64; 3] = [-X_HALF, 0.0, Z_PICK];
const PLACE: [f64; 3] = [X_HALF, 0.0, Z_PICK];
const TAB_DT: f64 = 0.005;

// Position loop of every arm [N m / rad, N m / (rad s), N m s / rad].
const KP: f64 = 2000.0;
const KI: f64 = 15000.0;
const KD: f64 = 8.0;
const TAU_MAX: f64 = 20.0;

fn phi(i: usize) -> f64 {
    2.0 * PI * i as f64 / 3.0
}
/// Radial direction of arm `i` in the horizontal plane.
fn e_r(i: usize) -> [f64; 3] {
    [phi(i).cos(), phi(i).sin(), 0.0]
}
/// Direction of the axis of arm `i` (tangent to the base circle); a positive rotation swings the arm down.
fn e_t(i: usize) -> [f64; 3] {
    [-phi(i).sin(), phi(i).cos(), 0.0]
}
/// Point of the axis of arm `i` on the base plate.
fn base_pt(i: usize) -> [f64; 3] {
    let e = e_r(i);
    [R_B * e[0], R_B * e[1], Z_B]
}
/// Tip of arm `i` for the angle `th` below the horizontal (middle of the rod pair).
fn elbow(th: f64, i: usize) -> [f64; 3] {
    let e = e_r(i);
    [(R_B + L_A * th.cos()) * e[0], (R_B + L_A * th.cos()) * e[1], Z_B - L_A * th.sin()]
}
/// Middle of the rod pair of arm `i` on the platform whose centre is `c`.
fn attach(c: [f64; 3], i: usize) -> [f64; 3] {
    let e = e_r(i);
    [c[0] + R_P * e[0], c[1] + R_P * e[1], c[2]]
}
fn det3(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}
/// Solution of the 3 x 3 system a x = b (Cramer's rule).
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let d = det3(a);
    let mut x = [0.0; 3];
    for k in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = b[r];
        }
        x[k] = det3(m) / d;
    }
    x
}

/// Closed-form inverse kinematics: arm angles below the horizontal [rad] for a platform centre `c`. The rod of arm `i`
/// joins the tip of the arm to the platform, |Q_i - E_i| = L_F, which is a cosine equation in the arm angle
/// (elbow outside and below the base plate).
fn ik(c: [f64; 3]) -> [f64; 3] {
    let mut th = [0.0; 3];
    for i in 0..3 {
        let (e, t) = (e_r(i), e_t(i));
        let cr = c[0] * e[0] + c[1] * e[1] + R_P - R_B;
        let ct = c[0] * t[0] + c[1] * t[1];
        let cz = c[2] - Z_B;
        let k = (L_A * L_A + cr * cr + ct * ct + cz * cz - L_F * L_F) / (2.0 * L_A);
        th[i] = -cz.atan2(cr) - (k / cr.hypot(cz)).acos();
    }
    th
}

/// Holding torques of the three arm motors at rest with the platform centre at `c`: the virtual work
/// tau_i = dU/dq_i of the arms and the platform load, U = g (M_LOAD z_C + sum M_ARM (Z_B - L_C sin q_i)), where
/// dz_C/dq_i follows from differentiating the rod lengths, D dC = diag(h) dq with D the rows Q_i - E_i.
fn holding_torque(c: [f64; 3]) -> [f64; 3] {
    let th = ik(c);
    let (mut d, mut h) = ([[0.0; 3]; 3], [0.0; 3]);
    for i in 0..3 {
        let (e, q, el) = (e_r(i), attach(c, i), elbow(th[i], i));
        d[i] = [q[0] - el[0], q[1] - el[1], q[2] - el[2]];
        let de = [-L_A * th[i].sin() * e[0], -L_A * th[i].sin() * e[1], -L_A * th[i].cos()];
        h[i] = dot3(d[i], de);
    }
    let mut tau = [0.0; 3];
    for i in 0..3 {
        let mut rhs = [0.0; 3];
        rhs[i] = h[i];
        let dcz = solve3(d, rhs)[2];
        tau[i] = -M_ARM * G * L_C * th[i].cos() + M_LOAD * G * dcz;
    }
    tau
}

/// (name, platform centre, duration [s]); every move is a straight minimum-jerk line from rest to rest.
fn cycle() -> Vec<(&'static str, [f64; 3], f64)> {
    let up = |p: [f64; 3]| [p[0], p[1], p[2] + LIFT];
    vec![
        ("grip", PICK, 0.30),
        ("up", up(PICK), 0.12),
        ("across", up(PLACE), 0.36),
        ("down", PLACE, 0.12),
        ("release", PLACE, 0.30),
        ("up", up(PLACE), 0.12),
        ("back", up(PICK), 0.36),
        ("down", PICK, 0.12),
        ("hold", PICK, 0.40),
    ]
}

/// Motion tables of the three arm angles from the pick pose: the joint-space image of the platform path.
fn trajectory() -> (Vec<f64>, Vec<[f64; 3]>) {
    let th0 = ik(PICK);
    let mut t = 0.0;
    let (mut times, mut rows) = (vec![0.0], vec![[0.0; 3]]);
    let mut p0 = PICK;
    for (_, tgt, dur) in cycle() {
        let n = ((dur / TAB_DT).round() as usize).max(1);
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let th = ik([p0[0] + (tgt[0] - p0[0]) * s, p0[1] + (tgt[1] - p0[1]) * s, p0[2] + (tgt[2] - p0[2]) * s]);
            t += dur / n as f64;
            times.push(t);
            rows.push([th[0] - th0[0], th[1] - th0[1], th[2] - th0[2]]);
        }
        p0 = tgt;
    }
    (times, rows)
}

/// Upper arm along local X about its center of mass: shoulder hub and elbow cross bar, both across the arm plane
/// (local Y), joined by a tube. The ball studs of the two forearm rods are at y = +/- W/2.
fn arm_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let (x0, x1) = (-L_C, L_A - L_C);
    cad_union(
        "Arm",
        vec![
            ("Shoulder hub", cyl([x0, -0.027, 0.0], [x0, 0.027, 0.0], 0.022)),
            ("Root", cyl([x0, 0.0, 0.0], [x0 + 0.06, 0.0, 0.0], 0.017)),
            ("Tube", cyl([x0 + 0.05, 0.0, 0.0], [x1, 0.0, 0.0], 0.012)),
            ("Elbow block", cyl([x1 - 0.03, 0.0, 0.0], [x1 + 0.008, 0.0, 0.0], 0.016)),
            ("Cross bar", cyl([x1, -0.058, 0.0], [x1, 0.058, 0.0], 0.007)),
            ("Ball stud left", GeomOp::Sphere { center: pv3([x1, 0.5 * W, 0.0]), radius: pnum(0.011) }),
            ("Ball stud right", GeomOp::Sphere { center: pv3([x1, -0.5 * W, 0.0]), radius: pnum(0.011) }),
        ],
    )
}

/// Overhead base: the mounting disc, a lug on each frame leg, and for each arm the two bearing cheeks and the drive of
/// its shoulder axis. The origin is at the height of the arm axes.
fn base_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let mut shapes = vec![("Mounting disc", Union, cyl([0.0, 0.0, 0.03], [0.0, 0.0, 0.055], R_B + 0.04))];
    let names = [
        ["Leg lug 1", "Cheek 1a", "Cheek 1b", "Drive 1"],
        ["Leg lug 2", "Cheek 2a", "Cheek 2b", "Drive 2"],
        ["Leg lug 3", "Cheek 3a", "Cheek 3b", "Drive 3"],
    ];
    for (i, n) in names.iter().enumerate() {
        let (s, c) = (phi(i) + PI / 3.0).sin_cos();
        shapes.push((n[0], Union, cyl([0.22 * c, 0.22 * s, -0.02], [0.22 * c, 0.22 * s, 0.035], 0.034)));
        let (b0, t) = (base_pt(i), e_t(i));
        let at = |u: f64, z: f64| [b0[0] + u * t[0], b0[1] + u * t[1], z];
        let angle = phi(i).to_degrees();
        for (name, u) in [(n[1], -0.036), (n[2], 0.036)] {
            let cheek = GeomOp::Box {
                center: pv3(at(u, 0.01)),
                size: pv3([0.05, 0.014, 0.05]),
                rot_deg: pv3([0.0, 0.0, angle]),
            };
            shapes.push((name, Union, cheek));
        }
        shapes.push((n[3], Union, cyl(at(0.04, 0.0), at(0.11, 0.0), 0.03)));
    }
    cad_csg("BasePlate", shapes)
}

/// Frame leg from `p0` on the floor to `p1` under the base, with a foot disc.
fn leg_asset(name: &str, p0: [f64; 3], p1: [f64; 3]) -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    cad_union(
        name,
        vec![
            ("Tube", cyl(p0, p1, 0.022)),
            ("Foot", cyl([p0[0], p0[1], 0.0], [p0[0], p0[1], 0.012], 0.05)),
        ],
    )
}

/// Gripper with the carried part: flange under the platform, two jaws and the part. The origin is the center of mass of
/// the payload.
fn payload_asset() -> GeometryAsset {
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Flange", block([0.0, 0.0, 0.023], [0.06, 0.06, 0.014])),
        ("Part", block([0.0, 0.0, -0.009], [0.036, 0.036, 0.032])),
    ];
    for (name, x) in [("Jaw left", -0.024), ("Jaw right", 0.024)] {
        shapes.push((name, block([x, 0.0, 0.0], [0.012, 0.03, 0.036])));
    }
    cad_union("Payload", shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Delta robot pick and place (parallelogram forearms)",
        "A three-arm delta (Clavel) robot hangs from a base plate: three 0.30 m upper arms (0.32 kg each with its share of the rod mass) on torque-driven revolute joints 0.20 m from the centre, 120° apart, each pulling a 0.51 kg platform through a parallelogram of two 0.80 m carbon rods 0.10 m apart; the platform carries a 0.60 kg gripper and part, modelled as a rigid payload welded to the platform for the whole cycle (no grasp or release is simulated; the pick and place dwells only mark the end points of the motion), and stays level. Every rod is a massless Distance Constraint (half of its 0.07 kg lumped on each end), so there is no redundant constraint by construction. Degrees of freedom (Grübler): 4 moving bodies (three arms and the platform, the payload is welded to it) = 24, minus 3 revolute joints x 5 = 15, minus 6 rods x 1 = 6, gives 3. The 21 constraint equations are independent (rank 21 of the constraint Jacobian at the pick pose, checked numerically) and the three remaining motions are pure platform translations: three actuators place the platform and it cannot tilt. Rods modelled as bodies with a ball joint at each end would add one free spin motion per rod (a harmless but needless zero-energy mode); the massless constraint avoids it. Drive: each arm has a PID Controller block (K_p 2000 N·m/rad, K_i 15000 N·m/(rad·s), K_d 8 N·m·s/rad, limit ±20 N·m, bias = the holding torque of the start pose) on the measured motor angle; the set-points are the closed-form inverse kinematics of the platform path, sampled every 5 ms. The path is the Adept cycle in minimum-jerk lines: pick at (−0.1525, 0, 0.14) m, 25 mm up, 305 mm across, 25 mm down, dwell, back (2.2 s, peak platform speed 1.6 m/s, peak acceleration 13.6 m/s² = 1.4 g). Analytic check: at rest the motor torque equals the virtual work tau_i = dU/dq_i, U = g [M_load z_C + sum M_arm (Z_B − l_c sin q_i)] with M_load = 1.11 kg (platform 0.51 plus payload 0.60), M_arm = 0.32 kg, l_c = 0.1828 m and dz_C/dq_i from the rod-length equations (confirmed by a rod force balance of the platform): at the pick dwell J1, J2, J3 hold −0.720, −2.145, −2.145 N·m, at the place dwell −2.562, −1.228, −1.228 N·m (negative: the motors hold the arms up; the torque channels of the run reach these values within 3 % at the dwells). A reduced-model simulation of the same drive (exact for the lumped-mass model) predicts: platform centre within 4 mm of the path while moving and within 0.1 mm at the dwells, roll / pitch / yaw below 0.01°, arm angles between 17° and 50° below the horizontal, peak torque 9.5 N·m at J1 (5.2 N·m at J2, J3), peak joint speed 2.9 rad/s (28 rpm), peak mechanical power 18 W. Look at 'Platform | position x / y / z' (x = −0.1525 m until 0.30 s, +0.1525 m from 0.78 s to 1.32 s, z = 0.14 m at the dwells and 0.165 m while carrying), 'Platform | orientation', the J1 to J3 'torque' and 'angle' channels and the PID setpoint / error channels.",
    );
    let th0 = ik(PICK);
    let (times, rows) = trajectory();
    let col = |j: usize| f(FnSpec::Table { pts: times.iter().zip(&rows).map(|(t, r)| [*t, r[j]]).collect() });
    let row = |k: usize| 230.0 * k as f32;

    let base = b.add("ground", "Base", 0.0, row(1), &[]);
    // Grounded work table, overhead triangular/circular base plate at z = Z_B, and 3 frame legs
    let table = b.add("floor", "WorkTable", 0.0, row(2) + 120.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(table, box_asset("WorkTable", [0.0, 0.0, -0.03], [1.10, 1.10, 0.06], [0.0; 3]));
    let top_plate = b.add("body", "BasePlate", 0.0, row(0) - 90.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, Z_B))]);
    b.set_geom(top_plate, base_asset());
    b.p.comp_mut(top_plate).unwrap().material = Some("steel_s355".into());
    for leg_i in 0..3 {
        let ang = phi(leg_i) + PI / 3.0;
        let p_top = [0.22 * ang.cos(), 0.22 * ang.sin(), Z_B];
        let p_bot = [0.42 * ang.cos(), 0.42 * ang.sin(), 0.0];
        let leg = b.add(
            "body",
            &format!("FrameLeg{}", leg_i + 1),
            -180.0,
            row(leg_i),
            &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))],
        );
        b.set_geom(leg, leg_asset(&format!("FrameLeg{}", leg_i + 1), p_bot, p_top));
        b.p.comp_mut(leg).unwrap().material = Some("steel_s355".into());
    }
    for (name, xy, y_ui) in [("PickStation", PICK, row(2) + 210.0), ("PlaceStation", PLACE, row(2) + 290.0)] {
        let pad = b.add("body", name, 950.0, y_ui, &[("fixed", yes()), ("pos", v3(xy[0], xy[1], 0.01))]);
        b.set_geom(pad, box_asset(name, [0.0; 3], [0.10, 0.10, 0.02], [0.0; 3]));
        b.p.comp_mut(pad).unwrap().material = Some("al_6061_t6".into());
    }
    // platform (disc) and payload (box) hang below the rod pairs
    let ix = M_PLAT * (3.0 * 0.08 * 0.08 + 0.01 * 0.01) / 12.0;
    let platform = b.add(
        "body",
        "Platform",
        950.0,
        row(1),
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(M_PLAT)),
            ("inertia", v3(ix, ix, 0.5 * M_PLAT * 0.08 * 0.08)),
            ("pos", v3(PICK[0], PICK[1], PICK[2])),
        ],
    );
    b.p.comp_mut(platform).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, platform, "delta_platform");
    // mass properties of a 60 x 60 x 55 mm box whose top meets the platform bottom (z = 0.135 m), center 2.5 mm up
    let payload = b.add(
        "body",
        "Payload",
        1220.0,
        row(1),
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_PAY)),
            ("com", v3(0.0, 0.0, 0.0025)),
            (
                "inertia",
                v3(
                    M_PAY * (0.06 * 0.06 + 0.055 * 0.055) / 12.0,
                    M_PAY * (0.06 * 0.06 + 0.055 * 0.055) / 12.0,
                    M_PAY * (0.06 * 0.06 + 0.06 * 0.06) / 12.0,
                ),
            ),
            ("pos", v3(PICK[0], PICK[1], PICK[2] - 0.035)),
        ],
    );
    b.set_geom(payload, payload_asset());
    b.p.comp_mut(payload).unwrap().material = Some("brass_c360".into());
    let grip = b.add("fixed_joint", "Grip", 1090.0, row(1), &[("pos", v3(PICK[0], PICK[1], PICK[2] - 0.015))]);
    b.con(grip, "A", payload, "frame");
    b.con(grip, "B", platform, "frame");

    // arm: x along the arm, y along its axis; inertia about the centre of mass
    let i_t = I_J - M_ARM * L_C * L_C;
    let arm_geom = b.add_geom(arm_asset());
    for i in 0..3 {
        let (e, t) = (e_r(i), e_t(i));
        let th = th0[i];
        let com = [(R_B + L_C * th.cos()) * e[0], (R_B + L_C * th.cos()) * e[1], Z_B - L_C * th.sin()];
        let arm = b.add(
            "body",
            &format!("Arm{}", i + 1),
            480.0,
            row(i),
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("com", v3(0.0, 0.0, 0.0)),
                ("mass", n(M_ARM)),
                ("inertia", v3(2.1e-4, i_t, i_t + 1.75e-4)),
                ("pos", v3(com[0], com[1], com[2])),
                ("rot", v3(0.0, th.to_degrees(), phi(i).to_degrees())),
            ],
        );
        b.bind_geom(arm, arm_geom);
        b.p.comp_mut(arm).unwrap().material = Some("cfrp_t300_epoxy".into());
        let b0 = base_pt(i);
        let motor = b.add("motor_rot", &format!("J{}", i + 1), 250.0, row(i) + 35.0, &[("mode", ch("Torque")), ("pos", v3(b0[0], b0[1], b0[2])), ("axis", v3(t[0], t[1], t[2])), ("fn", f(FnSpec::Const { v: 0.0 }))]);
        b.con(motor, "rotor", arm, "frame");
        b.con(motor, "stator", base, "frame");
        // the two rods of the parallelogram: one at each end of the cross bar of the arm tip and of the platform
        let el = elbow(th, i);
        let q = attach(PICK, i);
        for (s, tag, dy) in [(-1.0_f64, "a", -50.0_f32), (1.0, "b", 50.0)] {
            let pa = [el[0] + s * 0.5 * W * t[0], el[1] + s * 0.5 * W * t[1], el[2]];
            let pb = [q[0] + s * 0.5 * W * t[0], q[1] + s * 0.5 * W * t[1], q[2]];
            let rod = b.add("distance", &format!("Rod{}{}", i + 1, tag), 730.0, row(i) + dy, &[("pa", v3(pa[0], pa[1], pa[2])), ("pb", v3(pb[0], pb[1], pb[2]))]);
            b.con(rod, "A", arm, "frame");
            b.con(rod, "B", platform, "frame");
        }
        // position loop: measures the motor angle and sets the motor torque
        let tau0 = holding_torque(PICK)[i];
        b.add(
            "ctl_pid",
            &format!("J{} PID", i + 1),
            250.0,
            row(i) - 70.0,
            &[
                ("meas", Value::Text(format!("J{} | angle", i + 1))),
                ("sp", col(i)),
                ("target", Value::Text(format!("J{} | fn", i + 1))),
                ("kp", n(KP)),
                ("ki", n(KI)),
                ("kd", n(KD)),
                ("kd_tau", n(2e-3)),
                ("bias", n(tau0)),
                ("u_min", n(-TAU_MAX)),
                ("u_max", n(TAU_MAX)),
            ],
        );
    }
    b.note(
        0.0,
        -150.0,
        "Each forearm parallelogram is two Distance Constraints (massless rods) between the arm tip and the platform; 3 arms x 2 rods = 6 independent constraints on the 6 platform motions, so only the 3 arm angles remain free and the platform cannot tilt.",
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = *times.last().unwrap();
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

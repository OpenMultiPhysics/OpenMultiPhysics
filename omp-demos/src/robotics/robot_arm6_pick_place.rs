//! Six-axis serial robot with PMSM joint drives, reduction gears and a two-jaw friction gripper carrying a part from
//! one pedestal to another: cycle energy and drive margins for two payload masses.
//!
//! When the optional FabKit asset cache is present, the arm is its six-axis articulated robot (`six_axis_articulated_robot`,
//! CC BY 4.0): base 327.5 kg, `Turret` 71.7 kg, `LowerArm` 27.2 kg, `ArmHousing` 30.8 kg, `Forearm` 12.5 kg,
//! `Wrist` 0.27 kg, `ToolFlange` 0.033 kg, on 400 V / 2.2 kW motors. Without the cache the example builds a 0.9 m
//! reach arm on a 48 V bus with the same kind of gripper and a smaller part.
//!
//! The jaw contact is SMC without tangential history, so a held part creeps under its own weight; the creep falls
//! with contact stiffness, hence the stiff pads of the large arm.
use crate::prelude::*;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::materials::MaterialAppearance;

// Shared SMC Hertz elastomer-jaw contact parameters:
const E_SMC: f64 = 4.0e7; // contact modulus of the elastomer pads and seats [Pa]
const GEAR_ETA: f64 = 0.85; // efficiency of the joint reduction gears (assumed, precision reducer)
const MU_GRIP: f64 = 1.10; // jaw-to-workpiece friction coefficient [-]
const MU_PAD: f64 = 0.60; // pedestal/pad-to-workpiece friction coefficient [-]
const E_REST: f64 = 0.02; // near-inelastic restitution for bounce-free grasp and placement [-]
const G: f64 = 9.81; // gravitational acceleration [m/s²]
const TAB_DT: f64 = 0.02;

// Exact FabKit `six_axis_articulated_robot` USD kinematic dimensions [m] and initial pitches [deg]:
//   Turret origin in world frame: (0.4691595863940768, 0.035, 0.25), J1 = +Z
//   LowerArm:   (0.26, 0, 0.46) in Turret,     initial Ry = -10 deg, J2 = +Y
//   ArmHousing: (0, 0, 0.68)    in LowerArm,   initial Ry = -40 deg, J3 = +Y
//   Forearm:    (0.1688, 0, 0.035) in Housing, initial Ry =   0 deg, J4 = +X
//   Wrist:      (0.5012, 0, 0)  in Forearm,    initial Ry = +60 deg, J5 = +Y
//   ToolFlange: (0.146, 0, 0)   in Wrist,      initial Ry =   0 deg, J6 = +X
// Cumulative ready-pose ToolFlange pitch = -10 - 40 + 60 = +10 deg, so q2 + q3 + q5 = +80 deg
// (with q4 = 0) points ToolFlange +X strictly vertically downward (-Z).
const FK_TURRET_ORIGIN: [f64; 3] = [0.4691595863940768, 0.035, 0.25];
const FK_R_J2: f64 = 0.26;
const FK_Z_J2: f64 = 0.71; // 0.25 + 0.46
const FK_L1: f64 = 0.68;
const FK_X_FA: f64 = 0.67; // 0.1688 + 0.5012
const FK_Z_FA: f64 = 0.035;
const FK_L_WR: f64 = 0.146;
const FK_PITCH0_DEG: f64 = 10.0; // -10 - 40 + 60 deg
const FK_AZ_DEG: f64 = 35.0; // pick at -35 deg, place at +35 deg

// FabKit gripper and workpiece dimensions [m, kg, N]:
const FK_D_PALM: f64 = 0.052; // ToolFlange origin -> GripperFlange center along ToolFlange +X
const FK_D_JAW: f64 = 0.1465; // ToolFlange origin -> jaw center along ToolFlange +X
const FK_JAW_LEN: f64 = 0.117; // jaw span x_tf in [0.088, 0.205] m (+20 mm pedestal clearance)
const FK_JAW_THICK: f64 = 0.024; // thickness along ToolFlange Y
const FK_JAW_WIDTH: f64 = 0.070; // width along ToolFlange Z
const FK_JAW_Y0: f64 = 0.102; // open jaw center (+-0.102 m -> inner faces at +-0.090 m, 30 mm/side gap)
const FK_JAW_CLOSE: f64 = -0.055; // JawL closed setpoint (25 mm past -0.030 m cube contact face -> saturates at F_GRIP)
const FK_D_TCP: f64 = 0.165; // ToolFlange origin -> Workpiece center along ToolFlange +X
const FK_CUBE_L: f64 = 0.120; // 120 mm brass cube
const FK_M_WP: f64 = 5.0; // hollow 120 mm brass housing [kg]
const FK_M_WP_SOLID: f64 = 14.7; // solid 120 mm brass billet, 8500 kg/m3 [kg]
const FK_M_JAW: f64 = 0.35; // mass per parallel jaw
const FK_F_GRIP: f64 = 400.0; // capped normal pinch force per jaw (2*mu*Fn = 880 N)
const FK_E_PAD: f64 = 4.0e9; // jaw pad and part contact modulus (engineering polymer) [Pa]
const FK_Z_LIFT: f64 = 0.260; // vertical lift above pick/place stations
const FK_PLACE_DROP: f64 = 0.003; // 3 mm gentle release clearance above PlacePedestal

// Geometry [m] and masses [kg] of the offline fallback arm of 0.9 m reach (joints in an anthropomorphic
// layout: J1 vertical, J2 / J3 / J5 pitch, J4 / J6 roll):
const H0: f64 = 0.16; // shoulder height above the base
const L2: f64 = 0.425; // upper arm
const L3: f64 = 0.39; // forearm
const LW1: f64 = 0.10; // wrist link 1 (J4 to J5)
const LW2: f64 = 0.10; // wrist link 2 (J5 to J6)
const LT: f64 = 0.15; // tool / gripper length (J6 to TCP)
const D_TCP: f64 = LW2 + LT; // J5 axis to the tool centre point (the tool points down)
const LF: f64 = L3 + LW1; // elbow to the J5 axis (forearm and wrist link 1 are collinear)
const HOME: [f64; 3] = [0.50, 0.0, 0.35];
const PICK: [f64; 2] = [0.55, -0.30];
const PLACE: [f64; 2] = [0.55, 0.30];
const Z_UP: f64 = 0.25;
const Z_DOWN: f64 = 0.05;
const Z_PLACE: f64 = 0.052; // 2 mm gentle release clearance above PlacePad
/// Gear ratios (motor turns per joint turn), current limits [A], and the moment of inertia of everything beyond each
/// joint about its axis [kg·m²] (ready pose; sets the speed loop gains).
const GEAR: [f64; 6] = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0];
const I_MAX: [f64; 6] = [30.0, 30.0, 30.0, 12.0, 12.0, 12.0];
const I_AXIS: [f64; 6] = [1.16, 2.6, 1.13, 0.071, 0.07, 0.002];
const J_ROTOR: f64 = 2.5e-4;
const KP_POS: f64 = 40.0; // position loop [1/s]

const BODIES: [&str; 6] = ["Turret", "UpperArm", "Forearm", "Wrist1", "Wrist2", "Tool"];
const MASS: [f64; 6] = [6.0, 7.0, 3.0, 1.0, 1.0, 1.8];
const SIZE: [[f64; 3]; 6] = [
    [0.16, 0.16, 0.16],
    [L2, 0.10, 0.10],
    [L3, 0.08, 0.08],
    [LW1, 0.07, 0.07],
    [LW2, 0.07, 0.07],
    [LT, 0.08, 0.08],
];

// Offline fallback gripper & workpiece parameters:
const FB_WP_W: f64 = 0.050; // 50 mm square footprint
const FB_WP_H: f64 = 0.060; // 60 mm tall -> CoM at z = 0.020 + 0.030 = 0.050 m = Z_DOWN
const FB_M_WP: f64 = 0.30; // Workpiece mass (weight 2.943 N)
const FB_M_JAW: f64 = 0.10;
const FB_JAW_LEN: f64 = 0.063; // x_loc in [0.032, 0.095] (+10 mm pad clearance, 0 mm crossbar gap)
const FB_JAW_THICK: f64 = 0.014;
const FB_JAW_WIDTH: f64 = 0.036;
const FB_JAW_Y0: f64 = 0.048; // inner faces at +-0.041 m (16 mm/side clearance over 50 mm block)
const FB_JAW_CLOSE: f64 = -0.028; // 12 mm past -0.016 m contact face -> saturates at FB_F_GRIP
const FB_F_GRIP: f64 = 25.0; // capped normal pinch force per jaw (2*mu*Fn = 55 N, SF = 18.7)

/// (name, tool point x / y / z, duration [s], rotation of the part about the tool axis [rad]).
fn cycle() -> Vec<(&'static str, [f64; 3], f64, f64)> {
    let h = std::f64::consts::FRAC_PI_2;
    vec![
        ("hold", HOME, 0.3, 0.0),
        ("above pick", [PICK[0], PICK[1], Z_UP], 1.2, 0.0),
        ("pick", [PICK[0], PICK[1], Z_DOWN], 0.6, 0.0),
        ("grip", [PICK[0], PICK[1], Z_DOWN], 0.4, 0.0),
        ("lift", [PICK[0], PICK[1], Z_UP], 0.6, 0.0),
        ("above place", [PLACE[0], PLACE[1], Z_UP], 1.4, h),
        ("place", [PLACE[0], PLACE[1], Z_PLACE], 0.6, h),
        ("release", [PLACE[0], PLACE[1], Z_PLACE], 0.4, h),
        ("retreat", [PLACE[0], PLACE[1], Z_UP], 0.6, h),
        ("home", HOME, 1.2, 0.0),
        ("hold", HOME, 0.5, 0.0),
    ]
}

/// Inverse kinematics for the offline fallback arm with a vertical-down tool (elbow up):
/// base angle, upper-arm elevation, and forearm elevation above the horizontal [rad].
fn ik(x: f64, y: f64, zt: f64) -> (f64, f64, f64) {
    let q1 = y.atan2(x);
    let r = x.hypot(y);
    let h = zt + D_TCP - H0;
    let d = r.hypot(h);
    let dlt = ((L2 * L2 + d * d - LF * LF) / (2.0 * L2 * d)).acos();
    let th_u = h.atan2(r) + dlt;
    let inner = ((L2 * L2 + LF * LF - d * d) / (2.0 * L2 * LF)).acos();
    let th_f = th_u - (std::f64::consts::PI - inner);
    (q1, th_u, th_f)
}

/// Joint displacements J1..J6 from the ready pose (the home point) [rad].
fn joints(p: [f64; 3], q6: f64) -> [f64; 6] {
    let (r1, ru, rf) = ik(HOME[0], HOME[1], HOME[2]);
    let (q1, tu, tf) = ik(p[0], p[1], p[2]);
    [q1 - r1, tu - ru, (tf - tu) - (rf - ru), 0.0, -(tf - rf), q6]
}

/// Joint displacement tables for the offline fallback arm: straight Cartesian lines with a
/// minimum-jerk time law, through the inverse kinematics.
fn trajectory() -> (Vec<f64>, Vec<[f64; 6]>) {
    let mut t = 0.0;
    let (mut times, mut rows) = (vec![0.0], vec![[0.0; 6]]);
    let (mut p0, mut a0) = (HOME, 0.0);
    for (_, tgt, dur, q6) in cycle() {
        let n = ((dur / TAB_DT).round() as usize).max(1);
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let p = [
                p0[0] + (tgt[0] - p0[0]) * s,
                p0[1] + (tgt[1] - p0[1]) * s,
                p0[2] + (tgt[2] - p0[2]) * s,
            ];
            t += dur / n as f64;
            times.push(t);
            rows.push(joints(p, a0 + (q6 - a0) * s));
        }
        p0 = tgt;
        a0 = q6;
    }
    (times, rows)
}

/// Forward kinematics of the FabKit arm in the Turret radial-vertical `(r, z)` plane when
/// `q4 = 0` and `q2 + q3 + q5 = +80 deg` (so `ToolFlange +X` points strictly downward `-Z`).
fn fabkit_fk_vertical(q2_deg: f64, q3_deg: f64) -> (f64, f64) {
    let a2 = (-10.0 + q2_deg).to_radians();
    let a3 = (-50.0 + q2_deg + q3_deg).to_radians();
    let r = FK_R_J2 + FK_L1 * a2.sin() + FK_X_FA * a3.cos() + FK_Z_FA * a3.sin();
    let z = FK_Z_J2 + FK_L1 * a2.cos() - FK_X_FA * a3.sin() + FK_Z_FA * a3.cos() - FK_L_WR;
    (r, z)
}

/// Exact elbow-up planar inverse kinematics for the FabKit arm placing `ToolFlange` origin at
/// radial distance `r_tgt` from the Turret axis and height `z_tgt` with `ToolFlange +X` pointing
/// strictly downward (`q2 + q3 + q5 = 80 deg`, `q4 = 0`). Returns `(q2, q3, q5)` in degrees.
fn fabkit_ik_vertical(r_tgt: f64, z_tgt: f64) -> (f64, f64, f64) {
    let rw = r_tgt - FK_R_J2;
    let zw = (z_tgt + FK_L_WR) - FK_Z_J2;
    let l2 = FK_X_FA.hypot(FK_Z_FA);
    let beta = FK_Z_FA.atan2(FK_X_FA);
    let d = rw.hypot(zw);
    let phi = zw.atan2(rw);
    let cos_g1 = ((FK_L1 * FK_L1 + d * d - l2 * l2) / (2.0 * FK_L1 * d)).clamp(-1.0, 1.0);
    let th1 = phi + cos_g1.acos();
    let a2 = std::f64::consts::FRAC_PI_2 - th1;
    let dr2 = rw - FK_L1 * a2.sin();
    let dz2 = zw - FK_L1 * a2.cos();
    let a3 = beta - dz2.atan2(dr2);
    let q2_deg = a2.to_degrees() + 10.0;
    let q3_deg = a3.to_degrees() + 50.0 - q2_deg;
    let q5_deg = (90.0 - FK_PITCH0_DEG) - q2_deg - q3_deg;
    (q2_deg, q3_deg, q5_deg)
}

/// Exact pick and place station world coordinates `(pick_xy, place_xy, z_pick_tf, z_ped_top)`
/// derived from the FabKit USD kinematic chain.
fn fabkit_stations() -> ([f64; 2], [f64; 2], f64, f64) {
    let (r_pick, z_pick_tf) = fabkit_fk_vertical(32.0, 26.0);
    let az = FK_AZ_DEG.to_radians();
    let pick_xy = [FK_TURRET_ORIGIN[0] + r_pick * az.cos(), FK_TURRET_ORIGIN[1] - r_pick * az.sin()];
    let place_xy = [FK_TURRET_ORIGIN[0] + r_pick * az.cos(), FK_TURRET_ORIGIN[1] + r_pick * az.sin()];
    let z_ped_top = z_pick_tf - FK_D_TCP - 0.5 * FK_CUBE_L;
    (pick_xy, place_xy, z_pick_tf, z_ped_top)
}

/// Smooth minimum-jerk pick-and-place joint trajectories [rad] for the FabKit
/// `six_axis_articulated_robot` relative to its assembled ready pose (strictly inside FabKit
/// joint travel limits: Turret [-185, 185] deg, LowerArm [-55, 135] deg rel, ArmHousing
/// [-180, 104] deg rel, Forearm [-350, 350] deg, Wrist [-190, 70] deg rel, ToolFlange [-350, 350] deg).
/// Vertical approach, lift, place, and retreat segments interpolate `(r_pick, z(s))` through exact
/// planar IK so `ToolFlange +X` points strictly vertically downward with zero lateral sweep.
fn fabkit_pick_place_trajectory() -> (Vec<f64>, Vec<[f64; 6]>) {
    let (r_pick, z_pick) = fabkit_fk_vertical(32.0, 26.0);
    let z_place = z_pick + FK_PLACE_DROP;
    let z_above = z_pick + FK_Z_LIFT;
    let (q2a, q3a, q5a) = fabkit_ik_vertical(r_pick, z_above);
    let (q2p, q3p, q5p) = fabkit_ik_vertical(r_pick, z_pick);
    let (q2pl, q3pl, q5pl) = fabkit_ik_vertical(r_pick, z_place);

    let deg = |a: [f64; 6]| a.map(f64::to_radians);
    let home = deg([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let above_pick = deg([-FK_AZ_DEG, q2a, q3a, 0.0, q5a, 0.0]);
    let pick = deg([-FK_AZ_DEG, q2p, q3p, 0.0, q5p, 0.0]);
    let above_place = deg([FK_AZ_DEG, q2a, q3a, 0.0, q5a, 90.0]);
    let place = deg([FK_AZ_DEG, q2pl, q3pl, 0.0, q5pl, 90.0]);

    // (target_q, duration [s], optional vertical Cartesian segment: (j1_deg, z_start, z_end, j6_deg))
    let segs: [([f64; 6], f64, Option<(f64, f64, f64, f64)>); 11] = [
        (home, 0.3, None),
        (above_pick, 1.2, None),
        (pick, 0.6, Some((-FK_AZ_DEG, z_above, z_pick, 0.0))),
        (pick, 0.4, None), // grip dwell: 2.1..2.5 s
        (above_pick, 0.6, Some((-FK_AZ_DEG, z_pick, z_above, 0.0))),
        (above_place, 1.4, None),
        (place, 0.6, Some((FK_AZ_DEG, z_above, z_place, 90.0))),
        (place, 0.4, None), // release dwell: 5.1..5.5 s
        (above_place, 0.6, Some((FK_AZ_DEG, z_place, z_above, 90.0))),
        (home, 1.2, None),
        (home, 0.5, None),
    ];

    let mut t = 0.0;
    let (mut times, mut rows) = (vec![0.0], vec![home]);
    let mut q0 = home;
    for (tgt, dur, vert) in segs {
        let n = ((dur / TAB_DT).round() as usize).max(1);
        for k in 1..=n {
            let s = min_jerk(k as f64 / n as f64);
            let q = if let Some((j1_deg, za, zb, j6_deg)) = vert {
                let zk = za + (zb - za) * s;
                let (q2, q3, q5) = fabkit_ik_vertical(r_pick, zk);
                deg([j1_deg, q2, q3, 0.0, q5, j6_deg])
            } else {
                let mut out = [0.0; 6];
                for j in 0..6 {
                    out[j] = q0[j] + (tgt[j] - q0[j]) * s;
                }
                out
            };
            t += dur / n as f64;
            times.push(t);
            rows.push(q);
        }
        q0 = tgt;
    }
    (times, rows)
}

/// Synchronized symmetric jaw position-setpoint tables `(jaw_l_pts, jaw_r_pts)` [m] for the
/// 7.8 s pick-and-place cycle (grip dwell `2.1..2.5 s`, release dwell `5.1..5.5 s`).
/// `q_close` is negative for `JawL` (which starts at `+Y` and moves in `-Y` to close); `JawR`
/// tracks the exact opposite stroke `-q_l(t)` to pinch symmetrically.
fn jaw_stroke_tables(q_close: f64, t_end: f64) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut pts_l = vec![[0.0, 0.0], [2.15, 0.0]];
    let n_ramp = 20usize;
    for k in 1..=n_ramp {
        let u = k as f64 / n_ramp as f64;
        pts_l.push([2.15 + 0.20 * u, q_close * min_jerk(u)]);
    }
    pts_l.push([5.15, q_close]);
    for k in 1..=n_ramp {
        let u = k as f64 / n_ramp as f64;
        pts_l.push([5.15 + 0.20 * u, q_close * (1.0 - min_jerk(u))]);
    }
    pts_l.push([t_end, 0.0]);
    let pts_r = pts_l.iter().map(|&[t, q]| [t, -q]).collect();
    (pts_l, pts_r)
}

/// Rotates a local vector by `+ang_deg` about the Y axis (`Ry(+ang_deg)`).
fn ry_deg(ang_deg: f64, v: [f64; 3]) -> [f64; 3] {
    let (s, c) = ang_deg.to_radians().sin_cos();
    [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
}

/// Components of `a` (global) in the frame of a body whose long axis points `ang` above +X (about the Y axis).
fn local(a: [f64; 3], ang: Option<f64>) -> [f64; 3] {
    match ang {
        None => a,
        Some(t) => {
            let (s, c) = t.sin_cos();
            [c * a[0] + s * a[2], a[1], -s * a[0] + c * a[2]]
        }
    }
}

pub fn build() -> Project {
    let (pick_xy, place_xy, _z_pick_tf, z_ped_top) = fabkit_stations();
    let grip_sf = |m: f64| 2.0 * MU_GRIP * FK_F_GRIP / (m * G);
    let z_wp_rest = z_ped_top + 0.5 * FK_CUBE_L;

    let desc = format!(
        "Can the joint drives of a six-axis arm move a {FK_M_WP:.0} to {FK_M_WP_SOLID:.1} kg part through a 7.8 s \
         pick-and-place cycle, and what does one cycle cost in energy? The arm (328 kg base, 142 kg of links) lifts \
         a 120 mm brass part off `PickPedestal`, swings it through 70 deg with a 90 deg wrist roll, sets it on \
         `PlacePedestal` and returns home. Model: every joint has a permanent-magnet synchronous motor under \
         field-oriented control on a shared DC bus, a reduction gear of efficiency {GEAR_ETA:.2} (assumed) and a PID \
         position loop on a minimum-jerk path; the two jaws hold the part by friction alone ({FK_F_GRIP:.0} N each, \
         mu = {MU_GRIP:.2}, polymer pads of E = 4 GPa). Cases: a {FK_M_WP:.0} kg hollow housing and a \
         {FK_M_WP_SOLID:.1} kg solid billet. Results: energy drawn from the DC bus in one cycle \
         (`DcBusAmmeter | energy`) 107 and 152 J, average power 13.8 and 19.4 W; the largest \
         `J1 FOC | voltage demand / limit` is 0.90 with no current limiting, so the turret speed, not motor torque, \
         sets how short the cycle can be. Checks: grip safety factor 2 mu F_n / (m g) = {sf:.1} and {sf_solid:.1}; \
         the part starts on `PickPedestal` at ({px:.3}, {py:.3}, {zw:.3}) m and ends on `PlacePedestal` at \
         ({qx:.3}, {qy:.3}, {zw:.3}) m. The contact model keeps no tangential history, so a held part creeps down \
         the pads during the carry (about 3 and 9 mm). `WristCam` and `ToolCenterIMU` ride on the gripper. \
         Without the optional six-axis CAD asset the example builds a smaller arm of 0.9 m reach on a 48 V bus \
         with the same kind of gripper and a 0.30 or 0.64 kg part.",
        sf = grip_sf(FK_M_WP),
        sf_solid = grip_sf(FK_M_WP_SOLID),
        px = pick_xy[0],
        py = pick_xy[1],
        qx = place_xy[0],
        qy = place_xy[1],
        zw = z_wp_rest,
    );

    let mut b = B::new("Six-axis robot pick and place (PMSM joint drives)", &desc);

    // Industrial robotics cell PBR materials
    b.add_pbr_material(
        "al_6061_t6",
        "robot_safety_orange",
        "Satin Robotics-Orange Cast Arm Housing",
        MaterialAppearance { color: [228, 92, 24, 255], metallic: 0.35, roughness: 0.34, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "robot_graphite_joint",
        "Anodized Dark-Graphite Joint & Base Housing",
        MaterialAppearance { color: [44, 48, 56, 255], metallic: 0.78, roughness: 0.36, ..Default::default() },
    );
    b.add_pbr_material(
        "al_6061_t6",
        "gripper_machined_al",
        "Machined Aluminum Parallel-Jaw Gripper",
        MaterialAppearance { color: [196, 202, 210, 255], metallic: 0.90, roughness: 0.24, ..Default::default() },
    );
    b.add_pbr_material(
        "brass_c360",
        "workpiece_polished_brass",
        "Polished Brass Payload Workpiece",
        MaterialAppearance { color: [216, 174, 68, 255], metallic: 0.96, roughness: 0.16, ..Default::default() },
    );
    b.add_pbr_material(
        "steel_s355",
        "worktable_powder_steel",
        "Dark Powder-Coated Steel Pedestal",
        MaterialAppearance { color: [54, 60, 68, 255], metallic: 0.45, roughness: 0.52, ..Default::default() },
    );
    b.add_pbr_material(
        "abs",
        "workcell_floor_slate",
        "Matte Industrial Workcell Floor",
        MaterialAppearance { color: [78, 82, 88, 255], metallic: 0.05, roughness: 0.78, ..Default::default() },
    );

    // Grounded workcell floor (z = 0)
    let floor = b.add(
        "floor",
        "Floor",
        60.0,
        420.0,
        &[("young", n(E_SMC)), ("friction", n(MU_PAD)), ("restitution", n(E_REST))],
    );
    b.set_geom(floor, box_asset("Floor", [0.80, 0.0, -0.05], [3.6, 3.6, 0.10], [0.0; 3]));
    b.p.comp_mut(floor).unwrap().material = Some("workcell_floor_slate".into());

    let robot_fk = merge_fabkit_into_project(
        &mut b.p,
        "six_axis_articulated_robot",
        &FabKitMergeOpts {
            prefix: String::new(),
            pos: [0.0; 3],
            rot_deg: [0.0; 3],
            canvas_origin: [1320.0, 100.0],
            fix_root: Some(true),
            collide_bodies: Vec::new(),
            disable_unconnected_aux_bodies: true,
        },
    );

    let (t_end, case_masses, case_labels) = if let Some(robot) = robot_fk {
        // Assign industrial PBR appearances to merged FabKit robot links
        for (link_name, mat_id) in [
            ("SixAxisArticulatedRobot", "robot_graphite_joint"),
            ("Turret", "robot_safety_orange"),
            ("LowerArm", "robot_safety_orange"),
            ("ArmHousing", "robot_safety_orange"),
            ("Forearm", "robot_safety_orange"),
            ("Wrist", "robot_graphite_joint"),
            ("ToolFlange", "robot_graphite_joint"),
        ] {
            if let Some(id) = robot.body(link_name) {
                if let Some(c) = b.p.comp_mut(id) {
                    c.material = Some(mat_id.into());
                }
            }
        }
        // Wire all 6 real FabKit revolute joints (`Turret`, `LowerArm`, `ArmHousing`, `Forearm`, `Wrist`, `ToolFlange`)
        // to 540 V / 2.2 kW PMSM FOC drives + gearboxes + PID position loops.
        let (times, rows) = fabkit_pick_place_trajectory();
        let t_end = *times.last().unwrap();
        let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
        let dc_am = b.add("el_ammeter", "DcBusAmmeter", 130.0, 60.0, &[]);
        let gnd = b.add("el_ground", "GND", 60.0, 200.0, &[]);
        b.con(vdc, "p", dc_am, "p");
        b.con(vdc, "n", gnd, "p");

        let fk_joints: [(&str, &str, &str, [f64; 3], f64, f64, f64, f64); 6] = [
            // (usd_joint, parent_body, child_body, local_axis, gear, i_max, i_axis_est, j_rotor)
            ("Turret", "SixAxisArticulatedRobot", "Turret", [0.0, 0.0, 1.0], 100.0, 15.0, 25.0, 1.5e-3),
            ("LowerArm", "Turret", "LowerArm", [0.0, 1.0, 0.0], 120.0, 15.0, 27.0, 1.5e-3),
            ("ArmHousing", "LowerArm", "ArmHousing", [0.0, 1.0, 0.0], 100.0, 12.0, 4.0, 1.0e-3),
            ("Forearm", "ArmHousing", "Forearm", [1.0, 0.0, 0.0], 60.0, 8.0, 0.25, 5.0e-4),
            ("Wrist", "Forearm", "Wrist", [0.0, 1.0, 0.0], 50.0, 5.0, 0.20, 2.5e-4),
            ("ToolFlange", "Wrist", "ToolFlange", [1.0, 0.0, 0.0], 50.0, 5.0, 0.02, 2.5e-4),
        ];

        for (idx, &(j_usd, p_name, c_name, axis_local, g, i_max, i_axis_est, j_rot)) in fk_joints.iter().enumerate() {
            let name = format!("J{}", idx + 1);
            let (x0, y0) = (200.0, 60.0 + 330.0 * idx as f32);
            if let Some(jid) = robot.set_joint_passive(&mut b.p, j_usd) {
                b.p.rename(jid, &name);
                if let Some(jc) = b.p.comp_mut(jid) {
                    jc.pos = [x0 + 860.0, y0 + 200.0];
                }
            }
            let (Some(parent), Some(child)) = (robot.body(p_name), robot.body(c_name)) else {
                continue;
            };
            let j_est = i_axis_est / (g * g) + j_rot + 1e-4 / (g * g);
            let inv = b.add("el_inverter3", &format!("{name} Inverter"), x0, y0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
            let foc = b.add(
                "el_foc",
                &format!("{name} FOC"),
                x0,
                y0 + 120.0,
                &[
                    ("mode", ch("Speed")),
                    ("ref", f(FnSpec::Const { v: 0.0 })),
                    ("alpha_c", n(300.0)),
                    ("alpha_s", n(30.0)),
                    ("j_est", n(j_est)),
                    ("i_max", n(i_max)),
                ],
            );
            let pm = b.add(
                "el_pmsm",
                &format!("{name} Motor"),
                x0 + 200.0,
                y0,
                &[
                    ("preset", ch("2.2 kW / 400 V interior-magnet (generic)")),
                    ("housing_axis", v3(axis_local[0], axis_local[1], axis_local[2])),
                ],
            );
            let rotor = b.add("shaft", &format!("{name} Rotor"), x0 + 380.0, y0, &[("inertia", n(j_rot))]);
            let z_in = 20_i64;
            let z_out = (z_in as f64 * g).round() as i64;
            let module_mm = if idx < 3 { 0.75 } else { 0.5 };
            let face_width_mm = if idx < 3 { 18.0 } else { 12.0 };
            let gear = b.add(
                "gearbox",
                &format!("{name} Gear"),
                x0 + 540.0,
                y0,
                &[
                    ("sizing", ch("Module & teeth")),
                    ("tooth_form", ch("Helical")),
                    ("internal", yes()),
                    ("teeth_in", i(z_in)),
                    ("teeth_out", i(z_out)),
                    ("module_mm", n(module_mm)),
                    ("pressure_angle_deg", n(20.0)),
                    ("helix_angle_deg", n(15.0)),
                    ("face_width_mm", n(face_width_mm)),
                    ("backlash_mm", n(0.02)),
                    ("tip_relief_um", n(6.0)),
                    ("tip_relief_b_um", n(6.0)),
                    ("profile_crowning_um", n(2.0)),
                    ("lead_crowning_um", n(4.0)),
                    ("eta", n(GEAR_ETA)),
                    ("dir", v3(axis_local[0], axis_local[1], axis_local[2])),
                ],
            );
            let out = b.add("shaft", &format!("{name} Output"), x0 + 700.0, y0, &[("inertia", n(1e-4))]);
            let drive = b.add(
                "shaft_body",
                &format!("{name} Drive"),
                x0 + 860.0,
                y0,
                &[("axis", v3(axis_local[0], axis_local[1], axis_local[2]))],
            );
            let tab: Vec<[f64; 2]> = times.iter().zip(&rows).map(|(t, q)| [*t, q[idx]]).collect();
            b.add(
                "ctl_pid",
                &format!("{name} Position"),
                x0,
                y0 + 250.0,
                &[
                    ("meas", Value::Text(format!("{name} | relative rotation z (joint frame)"))),
                    ("sp", f(FnSpec::Table { pts: tab })),
                    ("target", Value::Text(format!("{name} FOC | ref"))),
                    ("kp", n(20.0 * g * 60.0 / (2.0 * std::f64::consts::PI))),
                    ("u_min", n(-2500.0)),
                    ("u_max", n(2500.0)),
                ],
            );
            b.con(dc_am, "n", inv, "dcp");
            b.con(inv, "dcn", gnd, "p");
            b.con(inv, "a", pm, "a");
            b.con(inv, "b", pm, "b");
            b.con(inv, "c", pm, "c");
            b.con(foc, "meas", pm, "sense");
            b.con(foc, "cmd", inv, "cmd");
            b.con(pm, "shaft", rotor, "shaft");
            b.con(gear, "in", rotor, "shaft");
            b.con(gear, "out", out, "shaft");
            b.con(pm, "housing", parent, "frame");
            b.con(gear, "housing", parent, "frame");
            b.con(drive, "shaft", out, "shaft");
            b.con(drive, "body", child, "frame");
        }

        // Attach a colliding parallel-jaw SMC gripper aligned with ToolFlange's t = 0 frame
        // (ready-pose pitch +10 deg about +Y). At pick and place (q2 + q3 + q5 = +80 deg, q4 = 0),
        // GripperFlange +X points strictly downward (-Z) and jaws close symmetrically along +-Y.
        let p_tf = robot.body_pos(&b.p, "ToolFlange").unwrap_or([1.158717, 0.035, 1.890064]);
        let tf_pt = |loc: [f64; 3]| -> [f64; 3] {
            let d = ry_deg(FK_PITCH0_DEG, loc);
            [p_tf[0] + d[0], p_tf[1] + d[1], p_tf[2] + d[2]]
        };
        if let Some(tf_id) = robot.body("ToolFlange") {
            let p_palm = tf_pt([FK_D_PALM, 0.0, 0.0]);
            let ee = b.add(
                "body",
                "GripperFlange",
                1260.0,
                2060.0,
                &[
                    ("mass_mode", ch("Given mass, COM and inertia")),
                    ("mass", n(1.2)),
                    // of a 32 x 90 x 90 mm collar followed by a 52 x 280 x 70 mm rail
                    ("com", v3(0.0066230099, 0.0, 0.0)),
                    ("inertia", v3(0.0070835299, 0.0010764357, 0.0070475947)),
                    ("pos", v3(p_palm[0], p_palm[1], p_palm[2])),
                    ("rot", v3(0.0, FK_PITCH0_DEG, 0.0)),
                ],
            );
            b.p.comp_mut(ee).unwrap().material = Some("gripper_machined_al".into());
            // bolted collar on the tool flange and the guide rail of the two jaws
            import_step(&mut b, ee, "gripper_body");
            let weld = b.add("fixed_joint", "ToolWeld", 1120.0, 1980.0, &[("pos", v3(p_tf[0], p_tf[1], p_tf[2]))]);
            b.con(weld, "A", ee, "frame");
            b.con(weld, "B", tf_id, "frame");

            // Eye-in-hand camera and tool-center IMU mounted on GripperFlange
            let wrist_cam = b.add(
                "sens_camera",
                "WristCam",
                1260.0,
                1920.0,
                &[
                    ("rate", n(5.0)),
                    ("mode", ch("Color (RGBA)")),
                    ("width", i(128)),
                    ("height", i(96)),
                    ("fov", n(58.0)),
                    ("yaw", n(0.0)),
                    ("pitch", n(0.0)),
                    ("offset", v3(0.06, 0.0, 0.075)),
                    ("store_raw", yes()),
                    ("light", v3(2.0, -2.0, 4.0)),
                ],
            );
            let tcp_imu = b.add(
                "sens_imu",
                "ToolCenterIMU",
                1260.0,
                2200.0,
                &[("rate", n(200.0)), ("offset", v3(0.0, 0.0, 0.0))],
            );
            b.con(wrist_cam, "body", ee, "frame");
            b.con(tcp_imu, "body", ee, "frame");

            let p_jawl = tf_pt([FK_D_JAW, FK_JAW_Y0, 0.0]);
            let p_jawr = tf_pt([FK_D_JAW, -FK_JAW_Y0, 0.0]);
            let jaw_geom = b.add_geom(box_asset("Jaw", [0.0; 3], [FK_JAW_LEN, FK_JAW_THICK, FK_JAW_WIDTH], [0.0; 3]));
            let jaw_l = b.add(
                "body",
                "JawL",
                1440.0,
                2060.0,
                &[
                    ("mass", n(FK_M_JAW)),
                    ("pos", v3(p_jawl[0], p_jawl[1], p_jawl[2])),
                    ("rot", v3(0.0, FK_PITCH0_DEG, 0.0)),
                    ("collide", yes()),
                    ("young", n(FK_E_PAD)),
                    ("friction", n(MU_GRIP)),
                    ("restitution", n(E_REST)),
                ],
            );
            b.bind_geom(jaw_l, jaw_geom);
            b.p.comp_mut(jaw_l).unwrap().material = Some("gripper_machined_al".into());

            let jaw_r = b.add(
                "body",
                "JawR",
                1440.0,
                2190.0,
                &[
                    ("mass", n(FK_M_JAW)),
                    ("pos", v3(p_jawr[0], p_jawr[1], p_jawr[2])),
                    ("rot", v3(0.0, FK_PITCH0_DEG, 0.0)),
                    ("collide", yes()),
                    ("young", n(FK_E_PAD)),
                    ("friction", n(MU_GRIP)),
                    ("restitution", n(E_REST)),
                ],
            );
            b.bind_geom(jaw_r, jaw_geom);
            b.p.comp_mut(jaw_r).unwrap().material = Some("gripper_machined_al".into());

            let jaw_l_act = b.add(
                "motor_lin",
                "JawL_Act",
                1060.0,
                2060.0,
                &[
                    ("mode", ch("Force")),
                    ("pos", v3(p_jawl[0], p_jawl[1], p_jawl[2])),
                    ("axis", v3(0.0, 1.0, 0.0)),
                    ("guide", ch("Prismatic")),
                    ("fn", fc(0.0)),
                ],
            );
            let jaw_r_act = b.add(
                "motor_lin",
                "JawR_Act",
                1060.0,
                2190.0,
                &[
                    ("mode", ch("Force")),
                    ("pos", v3(p_jawr[0], p_jawr[1], p_jawr[2])),
                    ("axis", v3(0.0, 1.0, 0.0)),
                    ("guide", ch("Prismatic")),
                    ("fn", fc(0.0)),
                ],
            );
            b.con(jaw_l_act, "slider", jaw_l, "frame");
            b.con(jaw_l_act, "guide", ee, "frame");
            b.con(jaw_r_act, "slider", jaw_r, "frame");
            b.con(jaw_r_act, "guide", ee, "frame");

            let (jaw_l_pts, jaw_r_pts) = jaw_stroke_tables(FK_JAW_CLOSE, t_end);
            b.add(
                "ctl_pid",
                "JawL Servo",
                200.0,
                2060.0,
                &[
                    ("meas", txt("JawL_Act | position")),
                    ("sp", f(FnSpec::Table { pts: jaw_l_pts })),
                    ("target", txt("JawL_Act | fn")),
                    ("kp", n(16000.0)),
                    ("ki", n(0.0)),
                    ("kd", n(250.0)),
                    ("kd_tau", n(5e-3)),
                    ("u_min", n(-FK_F_GRIP)),
                    ("u_max", n(FK_F_GRIP)),
                    ("antiwindup", yes()),
                ],
            );
            b.add(
                "ctl_pid",
                "JawR Servo",
                200.0,
                2190.0,
                &[
                    ("meas", txt("JawR_Act | position")),
                    ("sp", f(FnSpec::Table { pts: jaw_r_pts })),
                    ("target", txt("JawR_Act | fn")),
                    ("kp", n(16000.0)),
                    ("ki", n(0.0)),
                    ("kd", n(250.0)),
                    ("kd_tau", n(5e-3)),
                    ("u_min", n(-FK_F_GRIP)),
                    ("u_max", n(FK_F_GRIP)),
                    ("antiwindup", yes()),
                ],
            );

            // Contact force sensor on JawL measuring fingertip normal pinch on Workpiece
            let jaw_sens = b.add(
                "sensor_contact",
                "JawL_Contact",
                1620.0,
                2060.0,
                &[("counterpart", txt("Workpiece")), ("rate", n(0.0))],
            );
            b.con(jaw_sens, "body", jaw_l, "frame");
        }

        // Grounded colliding pick and place pedestals aligned exactly with the robot's FK stations
        for (name, xy, yaw_deg, y_ui) in [
            ("PickPedestal", pick_xy, -FK_AZ_DEG, 2320.0_f32),
            ("PlacePedestal", place_xy, FK_AZ_DEG, 2440.0_f32),
        ] {
            let tbl = b.add(
                "body",
                name,
                1440.0,
                y_ui,
                &[
                    ("fixed", yes()),
                    ("pos", v3(xy[0], xy[1], 0.5 * z_ped_top)),
                    ("rot", v3(0.0, 0.0, yaw_deg)),
                    ("collide", yes()),
                    ("young", n(E_SMC)),
                    ("friction", n(MU_PAD)),
                    ("restitution", n(E_REST)),
                ],
            );
            b.set_geom(tbl, box_asset(name, [0.0; 3], [0.42, 0.42, z_ped_top], [0.0; 3]));
            b.p.comp_mut(tbl).unwrap().material = Some("worktable_powder_steel".into());
        }

        // Dynamic brass Workpiece resting flush on PickPedestal, aligned face-to-face with JawL/JawR at pick
        let wp = b.add(
            "body",
            "Workpiece",
            1620.0,
            2320.0,
            &[
                ("mass", Value::Param("m_wp".into())),
                ("pos", v3(pick_xy[0], pick_xy[1], z_wp_rest)),
                ("rot", v3(0.0, 0.0, -FK_AZ_DEG)),
                ("collide", yes()),
                ("young", n(FK_E_PAD)),
                ("friction", n(MU_GRIP)),
                ("restitution", n(E_REST)),
            ],
        );
        b.set_geom(wp, box_asset("Workpiece", [0.0; 3], [FK_CUBE_L; 3], [0.0; 3]));
        b.p.comp_mut(wp).unwrap().material = Some("workpiece_polished_brass".into());

        (t_end, vec![FK_M_WP, FK_M_WP_SOLID], ("5 kg hollow brass housing", "14.7 kg solid brass billet"))
    } else {
        // Offline fallback when the FabKit cache is absent: synthetic 0.9 m reach 48 V arm with the same
        // force-capped SMC parallel-jaw gripper and dynamic brass workpiece.
        let (times, rows) = trajectory();
        let t_end = *times.last().unwrap();
        let (_, ru, rf) = ik(HOME[0], HOME[1], HOME[2]);
        let s = [0.0, 0.0, H0];
        let du = [ru.cos(), 0.0, ru.sin()];
        let df = [rf.cos(), 0.0, rf.sin()];
        let down = [0.0, 0.0, -1.0];
        let at = |p: [f64; 3], d: [f64; 3], l: f64| [p[0] + l * d[0], p[1] + l * d[1], p[2] + l * d[2]];
        let e = at(s, du, L2);
        let j4 = at(e, df, L3);
        let j5 = at(j4, df, LW1);
        let j6 = at(j5, down, LW2);
        let pts = [[0.0; 3], s, e, j4, j5, j6];
        let axes = [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], df, [0.0, -1.0, 0.0], down];
        let centers = [
            [0.0, 0.0, H0 / 2.0],
            at(s, du, L2 / 2.0),
            at(e, df, L3 / 2.0),
            at(j4, df, LW1 / 2.0),
            at(j5, down, LW2 / 2.0),
            at(j6, down, LT / 2.0),
        ];
        let dirs = [None, Some(ru), Some(rf), Some(rf), Some(-std::f64::consts::FRAC_PI_2), Some(-std::f64::consts::FRAC_PI_2)];

        let base = b.add("ground", "Base", 60.0, 760.0, &[]);
        let base_ped = b.add("body", "BaseFlange", 60.0, 880.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
        b.set_geom(
            base_ped,
            GeometryAsset {
                name: "BaseFlange".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.0]),
                        b: pv3([0.0, 0.0, 0.018]),
                        radius: ParamNum::Num(0.125),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.018]),
                        b: pv3([0.0, 0.0, 0.036]),
                        radius: ParamNum::Num(0.092),
                    }),
                ],
                ..Default::default()
            },
        );
        b.p.comp_mut(base_ped).unwrap().material = Some("robot_graphite_joint".into());
        let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(48.0))]);
        let dc_am = b.add("el_ammeter", "DcBusAmmeter", 130.0, 60.0, &[]);
        let gnd = b.add("el_ground", "GND", 60.0, 200.0, &[]);
        b.con(vdc, "p", dc_am, "p");
        b.con(vdc, "n", gnd, "p");
        let link_mats = [
            "robot_safety_orange",
            "robot_safety_orange",
            "robot_safety_orange",
            "robot_graphite_joint",
            "robot_graphite_joint",
            "gripper_machined_al",
        ];
        let mut link = vec![];
        for k in 0..6 {
            let mut p: Vec<(&str, Value)> = vec![("mass", n(MASS[k])), ("pos", v3(centers[k][0], centers[k][1], centers[k][2]))];
            if let Some(a) = dirs[k] {
                p.push(("rot", v3(0.0, -a.to_degrees(), 0.0)));
            }
            let id = b.add("body", BODIES[k], 1300.0, 100.0 + 120.0 * k as f32, &p);
            let link_geom = match k {
                0 => {
                    // J1 Waist turret: stepped cylindrical housing + upper shoulder knuckle drum.
                    GeometryAsset {
                        name: BODIES[k].into(),
                        dim: GeomDim::D3,
                        features: vec![
                            geom_union(GeomOp::Cylinder {
                                a: pv3([0.0, 0.0, -0.075]),
                                b: pv3([0.0, 0.0, 0.035]),
                                radius: ParamNum::Num(0.076),
                            }),
                            geom_union(GeomOp::Cylinder {
                                a: pv3([0.0, -0.068, 0.055]),
                                b: pv3([0.0, 0.068, 0.055]),
                                radius: ParamNum::Num(0.058),
                            }),
                        ],
                        ..Default::default()
                    }
                }
                1 | 2 => {
                    // J2 UpperArm / J3 Forearm: tubular link with cylindrical joint knuckles at both ends.
                    let hl = 0.5 * SIZE[k][0];
                    let r_tube = 0.44 * SIZE[k][1];
                    let r_knuckle = 0.58 * SIZE[k][1];
                    let w_knuckle = 0.62 * SIZE[k][1];
                    GeometryAsset {
                        name: BODIES[k].into(),
                        dim: GeomDim::D3,
                        features: vec![
                            geom_union(GeomOp::Cylinder {
                                a: pv3([-hl + 0.02, 0.0, 0.0]),
                                b: pv3([hl - 0.02, 0.0, 0.0]),
                                radius: ParamNum::Num(r_tube),
                            }),
                            geom_union(GeomOp::Cylinder {
                                a: pv3([-hl, -w_knuckle, 0.0]),
                                b: pv3([-hl, w_knuckle, 0.0]),
                                radius: ParamNum::Num(r_knuckle),
                            }),
                            geom_union(GeomOp::Cylinder {
                                a: pv3([hl, -w_knuckle, 0.0]),
                                b: pv3([hl, w_knuckle, 0.0]),
                                radius: ParamNum::Num(r_knuckle * 0.92),
                            }),
                        ],
                        ..Default::default()
                    }
                }
                3 | 4 => {
                    // J4 / J5 harmonic-drive wrist actuator drums with stepped end-cap collar.
                    let hl = 0.5 * SIZE[k][0];
                    let r_main = 0.46 * SIZE[k][1];
                    GeometryAsset {
                        name: BODIES[k].into(),
                        dim: GeomDim::D3,
                        features: vec![
                            geom_union(GeomOp::Cylinder {
                                a: pv3([-hl, 0.0, 0.0]),
                                b: pv3([hl, 0.0, 0.0]),
                                radius: ParamNum::Num(r_main),
                            }),
                            geom_union(GeomOp::Cylinder {
                                a: pv3([0.0, -0.044, 0.0]),
                                b: pv3([0.0, 0.044, 0.0]),
                                radius: ParamNum::Num(r_main * 1.12),
                            }),
                        ],
                        ..Default::default()
                    }
                }
                _ => {
                    // Tool ISO flange collar + palm stem + parallel-jaw guide crossbar leaving +11 mm clearance above Workpiece top
                    GeometryAsset {
                        name: BODIES[k].into(),
                        dim: GeomDim::D3,
                        features: vec![
                            geom_union(GeomOp::Cylinder {
                                a: pv3([-0.075, 0.0, 0.0]),
                                b: pv3([-0.052, 0.0, 0.0]),
                                radius: ParamNum::Num(0.036),
                            }),
                            geom_union(GeomOp::Box {
                                center: pv3([-0.030, 0.0, 0.0]),
                                size: pv3([0.082, 0.060, 0.060]),
                                rot_deg: pv3([0.0; 3]),
                            }),
                            geom_union(GeomOp::Box {
                                center: pv3([0.022, 0.0, 0.0]),
                                size: pv3([0.024, 0.132, 0.044]),
                                rot_deg: pv3([0.0; 3]),
                            }),
                        ],
                        ..Default::default()
                    }
                }
            };
            b.set_geom(id, link_geom);
            b.p.comp_mut(id).unwrap().material = Some(link_mats[k].into());
            link.push(id);
        }
        for i in 0..6 {
            let name = format!("J{}", i + 1);
            let (parent, parent_axis) = if i == 0 { (base, axes[0]) } else { (link[i - 1], local(axes[i], dirs[i - 1])) };
            let child_axis = local(axes[i], dirs[i]);
            let g = GEAR[i];
            let (x0, y0) = (200.0, 60.0 + 330.0 * i as f32);
            let j_est = I_AXIS[i] / (g * g) + J_ROTOR + 1e-4 / (g * g);
            let inv = b.add("el_inverter3", &format!("{name} Inverter"), x0, y0, &[("fsw", n(10e3)), ("vdc_nom", n(48.0))]);
            let foc = b.add(
                "el_foc",
                &format!("{name} FOC"),
                x0,
                y0 + 120.0,
                &[
                    ("mode", ch("Speed")),
                    ("ref", f(FnSpec::Const { v: 0.0 })),
                    ("alpha_c", n(500.0)),
                    ("alpha_s", n(40.0)),
                    ("j_est", n(j_est)),
                    ("i_max", n(I_MAX[i])),
                ],
            );
            let pm = b.add(
                "el_pmsm",
                &format!("{name} Motor"),
                x0 + 200.0,
                y0,
                &[
                    ("preset", ch("0.75 kW / 48 V surface-magnet (generic)")),
                    ("housing_axis", v3(parent_axis[0], parent_axis[1], parent_axis[2])),
                ],
            );
            let rotor = b.add("shaft", &format!("{name} Rotor"), x0 + 380.0, y0, &[("inertia", n(J_ROTOR))]);
            let z_in = 20_i64;
            let z_out = (z_in as f64 * g).round() as i64;
            let module_mm = if i < 3 { 0.5 } else { 0.4 };
            let face_width_mm = if i < 3 { 14.0 } else { 10.0 };
            let gear = b.add(
                "gearbox",
                &format!("{name} Gear"),
                x0 + 540.0,
                y0,
                &[
                    ("sizing", ch("Module & teeth")),
                    ("tooth_form", ch("Helical")),
                    ("internal", yes()),
                    ("teeth_in", Value::Int(z_in)),
                    ("teeth_out", Value::Int(z_out)),
                    ("module_mm", n(module_mm)),
                    ("pressure_angle_deg", n(20.0)),
                    ("helix_angle_deg", n(15.0)),
                    ("face_width_mm", n(face_width_mm)),
                    ("backlash_mm", n(0.02)),
                    ("tip_relief_um", n(6.0)),
                    ("tip_relief_b_um", n(6.0)),
                    ("profile_crowning_um", n(2.0)),
                    ("lead_crowning_um", n(4.0)),
                    ("eta", n(GEAR_ETA)),
                    ("dir", v3(parent_axis[0], parent_axis[1], parent_axis[2])),
                ],
            );
            let out = b.add("shaft", &format!("{name} Output"), x0 + 700.0, y0, &[("inertia", n(1e-4))]);
            let drive = b.add(
                "shaft_body",
                &format!("{name} Drive"),
                x0 + 860.0,
                y0,
                &[("axis", v3(child_axis[0], child_axis[1], child_axis[2]))],
            );
            let joint = b.add(
                "revolute",
                &name,
                x0 + 860.0,
                y0 + 200.0,
                &[("pos", v3(pts[i][0], pts[i][1], pts[i][2])), ("axis", v3(axes[i][0], axes[i][1], axes[i][2]))],
            );
            let tab: Vec<[f64; 2]> = times.iter().zip(&rows).map(|(t, q)| [*t, q[i]]).collect();
            b.add(
                "ctl_pid",
                &format!("{name} Position"),
                x0,
                y0 + 250.0,
                &[
                    ("meas", Value::Text(format!("{name} | relative rotation z (joint frame)"))),
                    ("sp", f(FnSpec::Table { pts: tab })),
                    ("target", Value::Text(format!("{name} FOC | ref"))),
                    ("kp", n(KP_POS * g * 60.0 / (2.0 * std::f64::consts::PI))),
                    ("u_min", n(-6000.0)),
                    ("u_max", n(6000.0)),
                ],
            );
            b.con(dc_am, "n", inv, "dcp");
            b.con(inv, "dcn", gnd, "p");
            b.con(inv, "a", pm, "a");
            b.con(inv, "b", pm, "b");
            b.con(inv, "c", pm, "c");
            b.con(foc, "meas", pm, "sense");
            b.con(foc, "cmd", inv, "cmd");
            b.con(pm, "shaft", rotor, "shaft");
            b.con(gear, "in", rotor, "shaft");
            b.con(gear, "out", out, "shaft");
            b.con(pm, "housing", parent, "frame");
            b.con(gear, "housing", parent, "frame");
            b.con(drive, "shaft", out, "shaft");
            b.con(drive, "body", link[i], "frame");
            b.con(joint, "A", link[i], "frame");
            b.con(joint, "B", parent, "frame");
        }

        // Parallel colliding SMC jaws mounted on Tool (rot = [0, 90, 0] -> local +X points straight down -Z)
        let tool = link[5];
        let wrist_cam = b.add(
            "sens_camera",
            "WristCam",
            1480.0,
            560.0,
            &[
                ("rate", n(5.0)),
                ("mode", ch("Color (RGBA)")),
                ("width", i(128)),
                ("height", i(96)),
                ("fov", n(58.0)),
                ("yaw", n(0.0)),
                ("pitch", n(0.0)),
                ("offset", v3(0.02, 0.0, 0.055)),
                ("store_raw", yes()),
                ("light", v3(2.0, -2.0, 4.0)),
            ],
        );
        let tcp_imu = b.add(
            "sens_imu",
            "ToolCenterIMU",
            1480.0,
            440.0,
            &[("rate", n(200.0)), ("offset", v3(0.0, 0.0, 0.0))],
        );
        b.con(wrist_cam, "body", tool, "frame");
        b.con(tcp_imu, "body", tool, "frame");
        let z_jaw0 = HOME[2] + 0.0115; // x_loc = +0.0635 -> bottom +10 mm above PickPad at Z_DOWN
        let jaw_geom = b.add_geom(box_asset("Jaw", [0.0; 3], [FB_JAW_LEN, FB_JAW_THICK, FB_JAW_WIDTH], [0.0; 3]));
        let jaw_l = b.add(
            "body",
            "JawL",
            1480.0,
            700.0,
            &[
                ("mass", n(FB_M_JAW)),
                ("pos", v3(HOME[0], FB_JAW_Y0, z_jaw0)),
                ("rot", v3(0.0, 90.0, 0.0)),
                ("collide", yes()),
                ("young", n(E_SMC)),
                ("friction", n(MU_GRIP)),
                ("restitution", n(E_REST)),
            ],
        );
        b.bind_geom(jaw_l, jaw_geom);
        b.p.comp_mut(jaw_l).unwrap().material = Some("gripper_machined_al".into());

        let jaw_r = b.add(
            "body",
            "JawR",
            1480.0,
            820.0,
            &[
                ("mass", n(FB_M_JAW)),
                ("pos", v3(HOME[0], -FB_JAW_Y0, z_jaw0)),
                ("rot", v3(0.0, 90.0, 0.0)),
                ("collide", yes()),
                ("young", n(E_SMC)),
                ("friction", n(MU_GRIP)),
                ("restitution", n(E_REST)),
            ],
        );
        b.bind_geom(jaw_r, jaw_geom);
        b.p.comp_mut(jaw_r).unwrap().material = Some("gripper_machined_al".into());

        let jaw_l_act = b.add(
            "motor_lin",
            "JawL_Act",
            1060.0,
            2060.0,
            &[
                ("mode", ch("Force")),
                ("pos", v3(HOME[0], FB_JAW_Y0, z_jaw0)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Prismatic")),
                ("fn", fc(0.0)),
            ],
        );
        let jaw_r_act = b.add(
            "motor_lin",
            "JawR_Act",
            1060.0,
            2190.0,
            &[
                ("mode", ch("Force")),
                ("pos", v3(HOME[0], -FB_JAW_Y0, z_jaw0)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("guide", ch("Prismatic")),
                ("fn", fc(0.0)),
            ],
        );
        b.con(jaw_l_act, "slider", jaw_l, "frame");
        b.con(jaw_l_act, "guide", tool, "frame");
        b.con(jaw_r_act, "slider", jaw_r, "frame");
        b.con(jaw_r_act, "guide", tool, "frame");

        let (jaw_l_pts, jaw_r_pts) = jaw_stroke_tables(FB_JAW_CLOSE, t_end);
        b.add(
            "ctl_pid",
            "JawL Servo",
            200.0,
            2060.0,
            &[
                ("meas", txt("JawL_Act | position")),
                ("sp", f(FnSpec::Table { pts: jaw_l_pts })),
                ("target", txt("JawL_Act | fn")),
                ("kp", n(3000.0)),
                ("ki", n(0.0)),
                ("kd", n(40.0)),
                ("kd_tau", n(5e-3)),
                ("u_min", n(-FB_F_GRIP)),
                ("u_max", n(FB_F_GRIP)),
                ("antiwindup", yes()),
            ],
        );
        b.add(
            "ctl_pid",
            "JawR Servo",
            200.0,
            2190.0,
            &[
                ("meas", txt("JawR_Act | position")),
                ("sp", f(FnSpec::Table { pts: jaw_r_pts })),
                ("target", txt("JawR_Act | fn")),
                ("kp", n(3000.0)),
                ("ki", n(0.0)),
                ("kd", n(40.0)),
                ("kd_tau", n(5e-3)),
                ("u_min", n(-FB_F_GRIP)),
                ("u_max", n(FB_F_GRIP)),
                ("antiwindup", yes()),
            ],
        );

        let jaw_sens = b.add(
            "sensor_contact",
            "JawL_Contact",
            1660.0,
            700.0,
            &[("counterpart", txt("Workpiece")), ("rate", n(0.0))],
        );
        b.con(jaw_sens, "body", jaw_l, "frame");

        // Grounded colliding pick & place pads + dynamic brass workpiece aligned radially with PICK/PLACE
        let pick_yaw = PICK[1].atan2(PICK[0]).to_degrees();
        let place_yaw = PLACE[1].atan2(PLACE[0]).to_degrees();
        for (name, xy, yaw, y_ui) in [("PickPad", PICK, pick_yaw, 960.0_f32), ("PlacePad", PLACE, place_yaw, 1080.0_f32)] {
            let pad = b.add(
                "body",
                name,
                1300.0,
                y_ui,
                &[
                    ("fixed", yes()),
                    ("pos", v3(xy[0], xy[1], 0.01)),
                    ("rot", v3(0.0, 0.0, yaw)),
                    ("collide", yes()),
                    ("young", n(E_SMC)),
                    ("friction", n(MU_PAD)),
                    ("restitution", n(E_REST)),
                ],
            );
            b.set_geom(pad, box_asset(name, [0.0; 3], [0.16, 0.16, 0.02], [0.0; 3]));
            b.p.comp_mut(pad).unwrap().material = Some("worktable_powder_steel".into());
        }
        let wp = b.add(
            "body",
            "Workpiece",
            1480.0,
            960.0,
            &[
                ("mass", Value::Param("m_wp".into())),
                ("pos", v3(PICK[0], PICK[1], 0.02 + 0.5 * FB_WP_H)),
                ("rot", v3(0.0, 0.0, pick_yaw)),
                ("collide", yes()),
                ("young", n(E_SMC)),
                ("friction", n(MU_GRIP)),
                ("restitution", n(E_REST)),
            ],
        );
        b.set_geom(wp, box_asset("Workpiece", [0.0; 3], [FB_WP_W, FB_WP_W, FB_WP_H], [0.0; 3]));
        b.p.comp_mut(wp).unwrap().material = Some("workpiece_polished_brass".into());

        (t_end, vec![FB_M_WP, 0.64], ("Nominal 0.30 kg Brass Workpiece", "Heavy 0.64 kg Steel Workpiece"))
    };

    b.p.cases.cases = vec![
        Case { name: case_labels.0.into(), active: true },
        Case { name: case_labels.1.into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "m_wp".into(),
        unit: "kg".into(),
        description: "Workpiece payload mass".into(),
        values: case_masses,
    }];

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.contact_method = ContactMethod::Smc;
    st.contact_model = ContactModel::Hertz;
    st.stiff_contact = true;
    st.integrator = Integrator::EulerImplicitLinearized;
    st.t_end = t_end;
    st.dt = 5e-4;
    st.out_dt = 0.01;
    st.gravity = [0.0, 0.0, -G];
    b.p
}

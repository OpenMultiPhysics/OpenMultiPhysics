//! Compact 8-DOF articulated quadruped robot standing and stepping on a two-way coupled
//! 3D Drucker-Prager MPM granular sand bed.
use crate::prelude::*;
use std::f64::consts::PI;

// Compact quadruped geometry [m] and masses [kg]:
const X_CENTER: f64 = 0.32; // center of 0.64 m x 0.48 m sand bed
const Y_CENTER: f64 = 0.24;
const Z_BED: f64 = 0.12; // top elevation of the 12 cm sand bed
const LX_HIP: f64 = 0.13; // half wheelbase (0.26 m total)
const LY_HIP: f64 = 0.10; // half track width (0.20 m total)
const L1: f64 = 0.14; // thigh length
const L2: f64 = 0.14; // shin length
const FOOT_SX: f64 = 0.08; // rigid foot pad footprint X (2.0 * dx)
const FOOT_SY: f64 = 0.07; // rigid foot pad footprint Y (1.75 * dx)
const FOOT_SZ: f64 = 0.04; // rigid foot pad thickness Z (1.0 * dx)
const THETA0_DEG: f64 = 35.0; // nominal crouch thigh forward angle from -Z

const M_TORSO: f64 = 2.40;
const M_THIGH: f64 = 0.18;
const M_SHIN: f64 = 0.12;
const M_FOOT: f64 = 0.10;
const M_ROBOT: f64 = M_TORSO + 4.0 * (M_THIGH + M_SHIN + M_FOOT); // 4.00 kg
const G: f64 = 9.81;

// Stepping cycle parameters: quiet seating over [0, 0.30] s, then gentle diagonal stepping
// (duty factor 0.65 gives 15% four-foot double support at each transition for roll/pitch stability).
const T_SETTLE: f64 = 0.30;
const T_RAMP: f64 = 0.10;
const T_END: f64 = 1.80;
const GAIT_FREQ: f64 = 2.0; // Hz (period T = 0.50 s)
const DUTY: f64 = 0.65;
const A_X: f64 = 0.020; // half-stride amplitude [m]
const A_Z: f64 = 0.025; // swing foot vertical lift [m]
const TAB_DT: f64 = 0.005;

/// Closed-form 2-link leg IK for foot offset `(dx, dz)` relative to nominal stance
/// `(0, -2*L1*cos(THETA0))`. Returns `(dq_hip, dq_knee)` [rad] about `-Y`.
fn leg_ik(dx: f64, dz: f64) -> (f64, f64) {
    let th0 = THETA0_DEG.to_radians();
    let x = dx;
    let z = -2.0 * L1 * th0.cos() + dz;
    let r2 = x * x + z * z;
    let cos_q2 = ((r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)).clamp(-1.0, 1.0);
    let q2 = -cos_q2.acos();
    let beta = x.atan2(-z);
    let psi = (L2 * (-q2).sin()).atan2(L1 + L2 * q2.cos());
    let a1 = beta + psi;
    (a1 - th0, q2 - (-2.0 * th0))
}

/// Tabulated hip and knee relative angle commands `[rad]` for a diagonal leg pair
/// (`phase_frac = 0.0` for FL+RR, `0.5` for FR+RL).
fn step_tables(phase_frac: f64) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = ((T_END / TAB_DT).round() as usize).max(1);
    let mut hip = Vec::with_capacity(n + 1);
    let mut knee = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f64) * TAB_DT;
        let amp_env = if t <= T_SETTLE {
            0.0
        } else if t < T_SETTLE + T_RAMP {
            min_jerk((t - T_SETTLE) / T_RAMP)
        } else {
            1.0
        };
        let cyc = ((t - T_SETTLE).max(0.0) * GAIT_FREQ + phase_frac).rem_euclid(1.0);
        let (dx, dz) = if cyc < DUTY {
            let s = cyc / DUTY;
            (A_X * (1.0 - 2.0 * s), 0.0)
        } else {
            let s = (cyc - DUTY) / (1.0 - DUTY);
            let x = A_X * (-1.0 + 2.0 * min_jerk(s));
            let z = A_Z * (PI * s).sin().powi(2);
            (x, z)
        };
        let (dq1, dq2) = leg_ik(amp_env * dx, amp_env * dz);
        hip.push([t, dq1]);
        knee.push([t, dq2]);
    }
    (hip, knee)
}

/// Body shell with a lid and a sensor head, and at each corner the drive of a hip axle that reaches the leg plane.
fn torso_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let block = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![
        ("Shell", block([0.0, 0.0, 0.0], [0.30, 0.13, 0.05])),
        ("Belly", block([0.0, 0.0, 0.0], [0.19, 0.16, 0.06])),
        ("Lid", block([-0.01, 0.0, 0.03], [0.21, 0.11, 0.012])),
        ("Sensor head", block([0.153, 0.0, 0.0], [0.016, 0.06, 0.036])),
    ];
    let corners = [
        ("Hip drive FL", "Hip axle FL", 1.0, 1.0),
        ("Hip drive FR", "Hip axle FR", 1.0, -1.0),
        ("Hip drive RL", "Hip axle RL", -1.0, 1.0),
        ("Hip drive RR", "Hip axle RR", -1.0, -1.0),
    ];
    for (drive, axle, sx, sy) in corners {
        let x = sx * LX_HIP;
        shapes.push((drive, cyl([x, sy * 0.05, 0.0], [x, sy * 0.084, 0.0], 0.026)));
        shapes.push((axle, cyl([x, sy * 0.08, 0.0], [x, sy * (LY_HIP + 0.008), 0.0], 0.012)));
    }
    cad_union("Torso", shapes)
}

/// Upper leg along local Z: hip drive at the top, a tapering beam and the knee fork at the bottom.
fn thigh_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * L1;
    cad_union(
        "ThighLink",
        vec![
            ("Hip drive", cyl([0.0, -0.014, h], [0.0, 0.014, h], 0.019)),
            (
                "Beam",
                GeomOp::Cone { a: pv3([0.0, 0.0, h]), b: pv3([0.0, 0.0, -h + 0.014]), ra: pnum(0.012), rb: pnum(0.009) },
            ),
            ("Fork cheek left", cyl([0.0, 0.0065, -h], [0.0, 0.012, -h], 0.012)),
            ("Fork cheek right", cyl([0.0, -0.012, -h], [0.0, -0.0065, -h], 0.012)),
            ("Fork bridge", cyl([0.0, -0.012, -h + 0.014], [0.0, 0.012, -h + 0.014], 0.007)),
            ("Knee pin", cyl([0.0, -0.014, -h], [0.0, 0.014, -h], 0.004)),
        ],
    )
}

/// Lower leg along local Z: the knee eye at the top, a tapering tube and the ankle stub in the foot pad.
fn shin_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let h = 0.5 * L2;
    cad_union(
        "ShinLink",
        vec![
            ("Knee eye", cyl([0.0, -0.006, h], [0.0, 0.006, h], 0.011)),
            (
                "Tube",
                GeomOp::Cone { a: pv3([0.0, 0.0, h]), b: pv3([0.0, 0.0, -h]), ra: pnum(0.0095), rb: pnum(0.0065) },
            ),
            ("Ankle collar", cyl([0.0, 0.0, -h], [0.0, 0.0, -h + 0.014], 0.01)),
        ],
    )
}

/// Compact 8-DOF articulated quadruped standing and stepping on a 3D Drucker-Prager MPM
/// granular sand bed (`mpm_domain`, Klar et al. 2016; Hu et al. 2018).
///
/// Analytic / physical checks:
/// - Granular sand bed: 0.64 m x 0.48 m x 0.12 m confined tray (V_0 = 0.036864 m^3) at dx = 0.04 m,
///   ppc = 8 (step = 0.02 m) => 32 x 24 x 6 = 4,608 particles; exact mass invariance
///   SandBed | total_mass = rho_0 * V_0 = 1800.0 * 0.036864 = 66.3552 kg and
///   SandBed | particle_count = 4608 across all steps (phi = 32 deg, E = 400 kPa, nu = 0.25).
/// - Quadruped mass & vertical load transfer:
///   m_robot = 2.40 + 4*(0.18 + 0.12 + 0.10) = 4.00 kg, total weight W = m_robot * g = 39.24 N.
///   During quiet standing (t in [0.10, 0.30] s) and averaged over the diagonal stepping cycle
///   (t in [0.30, 0.80] s), the upward granular support force transferred to the four coupled foot
///   pads (`FL_Foot; FR_Foot; RL_Foot; RR_Foot`) balances robot weight:
///   SandBed | rigid_fz ~= +39.24 N (static load 9.81 N per foot pad).
/// - Bearing capacity & bounded foot sinkage: each 0.08 m x 0.07 m foot pad (A = 5.6e-3 m^2)
///   exerts nominal bearing pressure q_4 = 1.75 kPa in four-foot stance (q_2 = 3.50 kPa on two
///   diagonal feet), well below the Terzaghi surface bearing capacity of phi = 32 deg dry sand
///   (q_u ~= 0.5 * 0.6 * rho * g * B * N_gamma ~= 11.2 kPa for N_gamma ~= 30.2), so foot sinkage
///   remains strictly bounded in the upper sand bed (foot center z well above floor z = 0 m).
pub fn build() -> Project {
    let th0 = THETA0_DEG.to_radians();
    let s_th = th0.sin();
    let c_th = th0.cos();
    let z_foot0 = Z_BED + 0.5 * FOOT_SZ + 0.002; // bottom face 2 mm above sand top (z = 0.12 m)
    let z_torso0 = z_foot0 + 2.0 * L1 * c_th;
    let weight = M_ROBOT * G;

    let desc = format!(
        "A compact 8-DOF articulated quadruped robot (2.40 kg torso + four 2-DOF pitch legs with \
         hip/knee angle-controlled rotary motors and 0.08 m x 0.07 m x 0.04 m rigid box foot pads; \
         total mass {M_ROBOT:.2} kg, weight {weight:.2} N) stands and executes a gentle 2.0 Hz \
         diagonal stepping gait (duty factor 0.65, stride half-amplitude 20 mm, swing lift 25 mm \
         after a 0.30 s quiet seating phase) on a two-way coupled 3D Drucker-Prager granular sand \
         bed (0.64 m x 0.48 m x 0.12 m, rho_0 = 1800 kg/m^3, E = 400 kPa, nu = 0.25, phi = 32 deg, \
         dx = 0.04 m, ppc = 8, 4,608 particles; Klar et al. 2016 + Hu et al. 2018 MLS-MPM/APIC \
         rigid-body SDF coupling via coupled_bodies = FL_Foot; FR_Foot; RL_Foot; RR_Foot). \
         Analytic checks: (1) exact granular mass conservation SandBed | total_mass = 66.3552 kg \
         and SandBed | particle_count = 4608; (2) vertical support load transfer into the sand bed \
         balances the robot weight during stance and stride-averaged stepping: \
         SandBed | rigid_fz ~= +m_robot * g = +{weight:.2} N (9.81 N per foot in four-foot stance); \
         (3) nominal pad bearing pressure (1.75 kPa in 4-foot stance, 3.50 kPa on a diagonal pair) \
         lies well below the Terzaghi sand bearing capacity (~11.2 kPa), keeping foot sinkage \
         strictly bounded in the upper sand bed (Torso | position z settles smoothly from \
         {z_torso0:.3} m with bounded ~1-4 cm sinkage, feet well above tray floor z = 0 m). The 0.04 m grid cells put only about two cells under a 0.08 x 0.07 m foot: read the sinkage as indicative.",
    );

    let mut b = B::new(
        "Quadruped robot standing and stepping on MPM granular sand",
        &desc,
    );
    b.note(
        40.0,
        20.0,
        "Compact 4.00 kg quadruped (8 angle-driven leg joints + 4 coupled box foot pads) on 3D Drucker-Prager sand (4,608 particles): SandBed | rigid_fz ~= +39.24 N with bounded sinkage",
    );

    b.add(
        "mpm_domain",
        "SandBed",
        80.0,
        260.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.64, 0.48, 0.56)),
            ("dx", n(0.04)),
            ("rho", n(1800.0)),
            ("young", n(4.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(32.0)),
            ("wall_friction", n(-1.0)),
            ("seed_min", v3(0.0, 0.0, 0.0)),
            ("seed_max", v3(0.64, 0.48, Z_BED)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            (
                "coupled_bodies",
                txt("FL_Foot; FR_Foot; RL_Foot; RR_Foot"),
            ),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let floor = b.add(
        "floor",
        "Floor",
        80.0,
        460.0,
        &[("friction", n(0.65)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [X_CENTER, Y_CENTER, -0.05], [0.88, 0.72, 0.10], [0.0; 3]),
    );

    // Transparent polycarbonate sandbox frame enclosing the 0.64 x 0.48 x 0.12 m sand bed
    // (visual containment matching the MPM domain box boundaries without altering rigid_fz balance)
    let box_walls: [(&str, [f64; 3], [f64; 3], f32); 4] = [
        ("SandboxPosX", [0.65, Y_CENTER, 0.08], [0.02, 0.52, 0.16], 540.0),
        ("SandboxNegX", [-0.01, Y_CENTER, 0.08], [0.02, 0.52, 0.16], 600.0),
        ("SandboxPosY", [X_CENTER, 0.49, 0.08], [0.64, 0.02, 0.16], 660.0),
        ("SandboxNegY", [X_CENTER, -0.01, 0.08], [0.64, 0.02, 0.16], 720.0),
    ];
    for (name, pos, size, y_ui) in box_walls {
        let w = b.add("body", name, 80.0, y_ui, &[("fixed", yes()), ("pos", v3(pos[0], pos[1], pos[2]))]);
        b.set_geom(w, box_asset(name, [0.0; 3], size, [0.0; 3]));
        b.p.comp_mut(w).unwrap().material = Some("polycarbonate".into());
    }

    let torso = b.add(
        "body",
        "Torso",
        280.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_TORSO)),
            // of a 0.30 x 0.16 x 0.06 m box with two hip axles of 16 mm radius through its ends
            ("inertia", v3(0.0063130813, 0.019388327, 0.024295642)),
            ("pos", v3(X_CENTER, Y_CENTER, z_torso0)),
        ],
    );
    b.set_geom(torso, torso_asset());
    b.p.comp_mut(torso).unwrap().material = Some("al_6061_t6".into());

    let thigh_geom = b.add_geom(thigh_asset());
    let shin_geom = b.add_geom(shin_asset());
    let foot_geom = b.add_geom(box_asset(
        "FootPad",
        [0.0; 3],
        [FOOT_SX, FOOT_SY, FOOT_SZ],
        [0.0; 3],
    ));

    let (hip_a, knee_a) = step_tables(0.0);
    let (hip_b, knee_b) = step_tables(0.5);

    struct LegCfg {
        tag: &'static str,
        sx: f64,
        sy: f64,
        pair_b: bool,
        row_y: f32,
    }
    let legs = [
        LegCfg { tag: "FL", sx: 1.0, sy: 1.0, pair_b: false, row_y: 100.0 },
        LegCfg { tag: "FR", sx: 1.0, sy: -1.0, pair_b: true, row_y: 280.0 },
        LegCfg { tag: "RL", sx: -1.0, sy: 1.0, pair_b: true, row_y: 460.0 },
        LegCfg { tag: "RR", sx: -1.0, sy: -1.0, pair_b: false, row_y: 640.0 },
    ];

    for leg in &legs {
        let tag = leg.tag;
        let y0 = leg.row_y;
        let x_hip = X_CENTER + leg.sx * LX_HIP;
        let y_leg = Y_CENTER + leg.sy * LY_HIP;

        let hip_pos = [x_hip, y_leg, z_torso0];
        let thigh_com = [x_hip + 0.5 * L1 * s_th, y_leg, z_torso0 - 0.5 * L1 * c_th];
        let knee_pos = [x_hip + L1 * s_th, y_leg, z_torso0 - L1 * c_th];
        let shin_com = [knee_pos[0] - 0.5 * L2 * s_th, y_leg, knee_pos[2] - 0.5 * L2 * c_th];
        let foot_pos = [x_hip, y_leg, z_foot0];

        let thigh = b.add(
            "body",
            &format!("{tag}_Thigh"),
            640.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_THIGH)),
                ("inertia", box_inertia(M_THIGH, [0.026, 0.024, L1])),
                ("pos", v3(thigh_com[0], thigh_com[1], thigh_com[2])),
                ("rot", v3(0.0, -THETA0_DEG, 0.0)),
            ],
        );
        b.bind_geom(thigh, thigh_geom);
        b.p.comp_mut(thigh).unwrap().material = Some("steel_aisi304".into());

        let shin = b.add(
            "body",
            &format!("{tag}_Shin"),
            980.0,
            y0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(M_SHIN)),
                ("inertia", box_inertia(M_SHIN, [0.022, 0.022, L2])),
                ("pos", v3(shin_com[0], shin_com[1], shin_com[2])),
                ("rot", v3(0.0, THETA0_DEG, 0.0)),
            ],
        );
        b.bind_geom(shin, shin_geom);
        b.p.comp_mut(shin).unwrap().material = Some("cfrp_t300_epoxy".into());

        let foot = b.add(
            "body",
            &format!("{tag}_Foot"),
            1320.0,
            y0,
            &[
                ("mass", n(M_FOOT)),
                ("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2])),
                ("collide", yes()),
                ("friction", n(0.65)),
                ("restitution", n(0.05)),
            ],
        );
        b.bind_geom(foot, foot_geom);
        b.p.comp_mut(foot).unwrap().material = Some("natural_rubber_mr".into());

        let (hip_pts, knee_pts) = if leg.pair_b {
            (hip_b.clone(), knee_b.clone())
        } else {
            (hip_a.clone(), knee_a.clone())
        };

        let hip = b.add(
            "motor_rot",
            &format!("{tag}_Hip"),
            470.0,
            y0,
            &[
                ("mode", ch("Angle")),
                ("pos", v3(hip_pos[0], hip_pos[1], hip_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", f(FnSpec::Table { pts: hip_pts })),
            ],
        );
        let knee = b.add(
            "motor_rot",
            &format!("{tag}_Knee"),
            810.0,
            y0,
            &[
                ("mode", ch("Angle")),
                ("pos", v3(knee_pos[0], knee_pos[1], knee_pos[2])),
                ("axis", v3(0.0, -1.0, 0.0)),
                ("guide", ch("Revolute")),
                ("fn", f(FnSpec::Table { pts: knee_pts })),
            ],
        );
        let ankle = b.add(
            "fixed_joint",
            &format!("{tag}_Ankle"),
            1150.0,
            y0,
            &[("pos", v3(foot_pos[0], foot_pos[1], foot_pos[2]))],
        );

        b.con(hip, "rotor", thigh, "frame");
        b.con(hip, "stator", torso, "frame");
        b.con(knee, "rotor", shin, "frame");
        b.con(knee, "stator", thigh, "frame");
        b.con(ankle, "A", foot, "frame");
        b.con(ankle, "B", shin, "frame");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = T_END;
    s.dt = 1.5e-3;
    s.out_dt = 5.0e-3;
    s.gravity = [0.0, 0.0, -G];
    b.p
}

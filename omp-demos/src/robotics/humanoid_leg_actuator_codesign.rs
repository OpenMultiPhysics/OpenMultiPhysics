//! Three-joint humanoid leg squatting under its own weight and a payload: which knee reduction carries the load, and
//! how long can the motors hold the pose?
//!
//! The pelvis rides on a rig that leaves it free to move up and down and fore-aft without rotating, so the foot on the
//! floor carries the whole weight. Hip and knee follow position loops; the ankle drive runs in torque mode and places
//! the centre of pressure. 48 V pack, three FOC PMSM drives, hip-bearing and knee-pinion life monitors and a
//! winding-to-housing thermal network.
use crate::prelude::*;
use omp_core::drivetrain::actuator::MotorThermalModel;
use omp_core::materials::MaterialAppearance;

const L_THIGH: f64 = 0.42;
const L_SHANK: f64 = 0.40;
const M_PELVIS: f64 = 12.0;
const M_THIGH: f64 = 6.5;
const M_SHANK: f64 = 4.2;
const M_FOOT: f64 = 1.4;
const X_FOOT: f64 = 0.06; // foot mass center ahead of the ankle axis [m]
const FOOT_DROP: f64 = 0.025; // foot mass center below the ankle axis [m]
const SOLE_DROP: f64 = 0.028; // lowest points of the sole (toe and heel rolls) below the foot mass center [m]
const G: f64 = 9.81;
const Q_HIP_DEG: f64 = -28.0; // squat pose; the ankle angle that keeps the foot flat is -(hip + knee)
const Q_KNEE_DEG: f64 = 56.0;
const COP_ARM: f64 = 0.048; // ankle torque / total weight: distance of the commanded centre of pressure [m]
const PAYLOAD: [f64; 4] = [0.0, 10.0, 20.0, 20.0];
const KNEE_RATIO: [f64; 4] = [10.0, 10.0, 10.0, 14.0];
// 48 V surface-magnet motor preset: 4 pole pairs, 0.02 Wb, 0.08 ohm per phase
const KT: f64 = 1.5 * 4.0 * 0.02; // torque per ampere of current amplitude [N m/A]
const R_PHASE: f64 = 0.08;
const R_WH_HIP: f64 = 0.35; // winding to housing [K/W]
const R_WH_KNEE: f64 = 0.30;
const HA: f64 = 22.0 * 0.14; // housing to air [W/K]
const T_AIR: f64 = 25.0;
const T_MAX: f64 = 120.0; // winding temperature limit [degC]

/// Static joint torques [N m] in the squat pose with total mass `m` above and including the foot: (knee, hip, ankle).
/// The ankle torque M g c sets the floor reaction at x_c = c + m_f x_f / M ahead of the ankle axis.
fn holding_torques(m: f64) -> (f64, f64, f64) {
    let s = (Q_KNEE_DEG + Q_HIP_DEG).to_radians().sin();
    let x_knee = L_SHANK * s;
    let x_hip = x_knee + L_THIGH * Q_HIP_DEG.to_radians().sin();
    let (x_shank, x_thigh) = (0.5 * x_knee, 0.5 * (x_knee + x_hip));
    let x_c = COP_ARM + M_FOOT * X_FOOT / m;
    let knee = G * (m * (x_knee - x_c) - M_SHANK * (x_knee - x_shank) - M_FOOT * (x_knee - X_FOOT));
    let hip = G
        * (m * (x_c - x_hip)
            - M_THIGH * (x_thigh - x_hip)
            - M_SHANK * (x_shank - x_hip)
            - M_FOOT * (X_FOOT - x_hip));
    (knee, hip, m * G * COP_ARM)
}

/// Holding the pose from a cold start with copper losses `p_hip` and `p_leg` (knee and ankle) [W]: the steady
/// temperature of the knee / ankle winding and the time [s] at which it passes `T_MAX`, if it does.
fn holding_heat(p_hip: f64, p_leg: f64, c_w: f64, c_h: f64) -> (f64, Option<f64>) {
    let (mut t_hip, mut t_leg, mut t_house, mut t) = (T_AIR, T_AIR, T_AIR, 0.0);
    let dt = 0.5;
    let steady = T_AIR + (p_hip + p_leg) / HA + R_WH_KNEE * p_leg;
    while t < 7200.0 {
        let (q_hip, q_leg) = ((t_hip - t_house) / R_WH_HIP, (t_leg - t_house) / R_WH_KNEE);
        t_hip += dt * (p_hip - q_hip) / c_w;
        t_leg += dt * (p_leg - q_leg) / (1.5 * c_w);
        t_house += dt * (q_hip + q_leg - HA * (t_house - T_AIR)) / c_h;
        t += dt;
        if t_leg >= T_MAX {
            return (steady, Some(t));
        }
    }
    (steady, None)
}

pub fn build() -> Project {
    let motor_th = MotorThermalModel::default();
    let (c_w, c_h) = (motor_th.c_winding_j_k, 2.5 * motor_th.c_housing_j_k);
    let (l_thigh, l_shank) = (L_THIGH, L_SHANK);
    let (m_thigh, m_shank, m_foot) = (M_THIGH, M_SHANK, M_FOOT);

    let q_hip_tgt = Q_HIP_DEG.to_radians();
    let q_knee_tgt = Q_KNEE_DEG.to_radians();

    let mass: Vec<f64> = PAYLOAD.iter().map(|p| M_PELVIS + p + M_THIGH + M_SHANK + M_FOOT).collect();
    let tau: Vec<(f64, f64, f64)> = mass.iter().map(|&m| holding_torques(m)).collect();
    // copper loss 1.5 R i^2 of each motor while it holds, with i = joint torque / (reduction x torque per ampere)
    let loss = |joint_torque: f64, ratio: f64| 1.5 * R_PHASE * (joint_torque / (ratio * KT)).powi(2);
    let heat = |k: usize| {
        let (knee, hip, ankle) = tau[k];
        holding_heat(loss(hip, 20.0), loss(knee, KNEE_RATIO[k]) + loss(ankle, 6.0), c_w, c_h)
    };
    let (t_free, _) = heat(0);
    let minutes = |k: usize| heat(k).1.map_or(f64::INFINITY, |t| t / 60.0);

    let desc = format!(
        "Which knee reduction does a three-joint humanoid leg need to squat with a payload, and can its motors hold \
         the pose? The leg stands on the floor under a pelvis that moves up and down and fore-aft without rotating, \
         lowers it by 94 mm in 0.6 s (hip -28, knee +56, ankle -28 deg) and holds. Model: a 48 V pack and three FOC \
         PMSM drives (hip 20:1, knee 10:1 or 14:1, ankle 6:1) with 5.4 N m peak motor torque at hip and knee and \
         3.6 N m at the ankle; hip and knee under position loops, the ankle in torque mode with M g x 48 mm, which \
         places the centre of pressure ahead of the ankle; pelvis 12 kg, thigh 6.5 kg, shank 4.2 kg, foot 1.4 kg. \
         Cases: payload 0, 10 and 20 kg at knee 10:1, and 20 kg at 14:1. Results (statics, which the settled motor \
         torques times their reductions reproduce): knee holding torque {k0:.1}, {k1:.1} and {k2:.1} N m, hip {h0:.1}, \
         {h1:.1} and {h2:.1} N m for 0, 10 and 20 kg. A 10:1 knee gives at most 54 N m, the static demand at 20 kg \
         with nothing left to move it, so it stalls and the pelvis drops to its lower stop; 14:1 carries the load at \
         {i3:.0} A of the 45 A limit. Holding is a thermal limit, not only a torque limit: from 25 degC the unloaded \
         pose settles at a knee / ankle winding temperature of {t_free:.0} degC, while with 10 kg (10:1) and 20 kg \
         (14:1) the winding passes 120 degC after about {m1:.0} and {m3:.0} min (two windings and a common housing, \
         copper loss 1.5 R i^2). Plot `Pelvis | position z`, `KneeMotor | electromagnetic torque` and the joint \
         angles; hip bearing and knee pinion life monitors run along.",
        k0 = tau[0].0,
        k1 = tau[1].0,
        k2 = tau[2].0,
        h0 = tau[0].1,
        h1 = tau[1].1,
        h2 = tau[2].1,
        i3 = tau[3].0 / (KNEE_RATIO[3] * KT),
        m1 = minutes(1),
        m3 = minutes(3),
    );

    let mut b = B::new(
        "Humanoid leg squat with payload: knee reduction and motor heating",
        &desc,
    );

    // Authentic humanoid robotics PBR materials: brushed Ti pelvis and rig, woven CFRP links, rubber sole
    b.add_pbr_material(
        "ti_6al_4v",
        "humanoid_ti_pelvis",
        "Brushed Titanium Ti-6Al-4V Pelvis Chassis",
        MaterialAppearance {
            color: [176, 184, 194, 255],
            metallic: 0.88,
            roughness: 0.26,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "cfrp_t300_epoxy",
        "humanoid_cfrp_limb",
        "Woven Carbon-Fiber Monocoque Limb Shell",
        MaterialAppearance {
            color: [42, 46, 54, 255],
            metallic: 0.22,
            roughness: 0.36,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "natural_rubber_mr",
        "humanoid_rubber_sole",
        "High-Grip Vulcanized Foot Sole Elastomer",
        MaterialAppearance {
            color: [36, 38, 40, 255],
            metallic: 0.02,
            roughness: 0.84,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "cu_c11000",
        "humanoid_copper_stator",
        "Copper PMSM Stator Winding",
        MaterialAppearance {
            color: [198, 118, 72, 255],
            metallic: 0.92,
            roughness: 0.22,
            ..Default::default()
        },
    );
    b.note(
        40.0,
        -50.0,
        "48 V bus -> 3 FOC PMSM drives (hip 20:1, knee 10:1 or 14:1, ankle 6:1) -> leg standing on the floor; winding heat -> housing -> air. Ankle in torque mode, hip and knee in position loops.",
    );

    // ------------------------------------------------------------------ 3D sagittal leg mechanics & IMU
    let base = b.add("ground", "BaseFrame", 1220.0, 560.0, &[]);
    let pelvis = b.add(
        "body",
        "Pelvis",
        1420.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", Value::Param("m_pelvis".into())),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.0772, 0.0596, 0.0976)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    // Machined Ti-6Al-4V humanoid pelvis block with hip QDD mounting drum, spine interface collar & IMU pack
    b.set_geom(
        pelvis,
        compound_asset(
            "Pelvis",
            "humanoid_ti_pelvis",
            [176, 184, 194],
            vec![
                ("PelvisCoreBlock", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.02]), size: pv3([0.19, 0.22, 0.12]), rot_deg: pv3([0.0; 3]) }),
                ("SpineInterfaceCollar", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.07]), b: pv3([0.0, 0.0, 0.13]), radius: pnum(0.062) }),
                ("SpineFlangeRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.125]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.065), minor: pnum(0.012) }),
                ("HipActuatorDrum", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.145, 0.0]), b: pv3([0.0, 0.145, 0.0]), radius: pnum(0.062) }),
                ("HipStatorFinL", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.125, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.066), minor: pnum(0.010) }),
                ("HipStatorFinR", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, -0.125, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.066), minor: pnum(0.010) }),
                ("RearImuAvionicsPack", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.105, 0.0, 0.045]), size: pv3([0.055, 0.14, 0.085]), rot_deg: pv3([0.0; 3]) }),
                ("GuideSleeve", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.19, 0.0, 0.0]), size: pv3([0.08, 0.085, 0.07]), rot_deg: pv3([0.0; 3]) }),
                ("SleeveArm", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.125, 0.0, 0.0]), size: pv3([0.07, 0.05, 0.04]), rot_deg: pv3([0.0; 3]) }),
                ("BatteryRailGuard", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.095, 0.0, 0.035]), size: pv3([0.04, 0.16, 0.07]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(pelvis).unwrap().material = Some("humanoid_ti_pelvis".into());

    // vertical guide of the pelvis on a carriage that slides fore-aft, so that the rig exerts no horizontal force
    let pel_guide = b.add(
        "prismatic",
        "PelvisGuide",
        1320.0,
        260.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("limits", yes()),
            ("lim_min", n(-0.2)),
            ("lim_max", n(0.1)),
        ],
    );
    let carriage = b.add(
        "body",
        "SlideCarriage",
        1320.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.5)),
            ("inertia", v3(0.001, 0.001, 0.001)),
            ("pos", v3(-0.20, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        carriage,
        compound_asset(
            "SlideCarriage",
            "humanoid_ti_pelvis",
            [176, 184, 194],
            vec![
                ("GuidePost", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, -0.01]), size: pv3([0.034, 0.046, 0.42]), rot_deg: pv3([0.0; 3]) }),
                ("SlideShoe", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.215]), size: pv3([0.11, 0.075, 0.04]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(carriage).unwrap().material = Some("humanoid_ti_pelvis".into());
    let slide_x = b.add(
        "prismatic",
        "SlideX",
        1320.0,
        500.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(-0.20, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    let imu = b.add("sens_imu", "TorsoIMU", 1600.0, 140.0, &[("rate", n(100.0))]);

    let thigh = b.add(
        "body",
        "Thigh",
        1420.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_thigh)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.0999375, 0.0999375, 0.008775)),
            ("pos", v3(0.0, 0.0, -0.5 * l_thigh)),
        ],
    );
    // Tapered woven carbon-fiber thigh monocoque with hip drive yoke, knee actuator drum, and cable channel
    b.set_geom(
        thigh,
        compound_asset(
            "Thigh",
            "humanoid_cfrp_limb",
            [42, 46, 54],
            vec![
                ("ThighTaperedSpar", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -0.19]), b: pv3([0.0, 0.0, 0.19]), ra: pnum(0.042), rb: pnum(0.056) }),
                ("ThighSideShell", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.012, 0.0, 0.0]), size: pv3([0.088, 0.072, 0.34]), rot_deg: pv3([0.0; 3]) }),
                ("HipYokeCheekL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.068, 0.195]), size: pv3([0.095, 0.022, 0.085]), rot_deg: pv3([0.0; 3]) }),
                ("HipYokeCheekR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, -0.068, 0.195]), size: pv3([0.095, 0.022, 0.085]), rot_deg: pv3([0.0; 3]) }),
                ("KneeActuatorDrum", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.068, -0.21]), b: pv3([0.0, 0.068, -0.21]), radius: pnum(0.052) }),
                ("KneeCoolingRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.21]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.055), minor: pnum(0.008) }),
                ("KneeClevisEarL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.052, -0.175]), size: pv3([0.072, 0.018, 0.08]), rot_deg: pv3([0.0; 3]) }),
                ("KneeClevisEarR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, -0.052, -0.175]), size: pv3([0.072, 0.018, 0.08]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(thigh).unwrap().material = Some("humanoid_cfrp_limb".into());

    let shank = b.add(
        "body",
        "Shank",
        1420.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_shank)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.057715, 0.057715, 0.00343)),
            ("pos", v3(0.0, 0.0, -(l_thigh + 0.5 * l_shank))),
        ],
    );
    // Tapered carbon-fiber shin strut with calf actuator cowling, twin Achilles pushrods & ankle drive hub
    b.set_geom(
        shank,
        compound_asset(
            "Shank",
            "humanoid_cfrp_limb",
            [42, 46, 54],
            vec![
                ("ShinTaperedTube", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -0.19]), b: pv3([0.0, 0.0, 0.19]), ra: pnum(0.028), rb: pnum(0.044) }),
                ("KneePivotBoss", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.048, 0.20]), b: pv3([0.0, 0.048, 0.20]), radius: pnum(0.038) }),
                ("CalfActuatorPod", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.032, 0.0, 0.06]), size: pv3([0.055, 0.068, 0.17]), rot_deg: pv3([0.0; 3]) }),
                ("AchillesRodL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.038, 0.024, 0.04]), b: pv3([-0.024, 0.022, -0.185]), radius: pnum(0.007) }),
                ("AchillesRodR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.038, -0.024, 0.04]), b: pv3([-0.024, -0.022, -0.185]), radius: pnum(0.007) }),
                ("AnkleDriveHub", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.045, -0.20]), b: pv3([0.0, 0.045, -0.20]), radius: pnum(0.032) }),
                ("ShinGuardRib", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.032, 0.0, -0.01]), size: pv3([0.024, 0.046, 0.30]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(shank).unwrap().material = Some("humanoid_cfrp_limb".into());

    let foot = b.add(
        "body",
        "Foot",
        1420.0,
        620.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_foot)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.0012366667, 0.0070116667, 0.007665)),
            ("pos", v3(X_FOOT, 0.0, -(l_thigh + l_shank + FOOT_DROP))),
            ("collide", yes()),
            ("friction", n(0.8)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    // Anatomical robotic biped foot with treaded vulcanized sole plate, rounded toe bumper, arch bridge & ankle clevis
    b.set_geom(
        foot,
        compound_asset(
            "Foot",
            "humanoid_rubber_sole",
            [36, 38, 40],
            vec![
                ("SoleBasePlate", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, -0.014]), size: pv3([0.215, 0.092, 0.022]), rot_deg: pv3([0.0; 3]) }),
                ("ToeBumperCylinder", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.108, -0.044, -0.012]), b: pv3([0.108, 0.044, -0.012]), radius: pnum(0.016) }),
                ("HeelPadCylinder", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.105, -0.044, -0.012]), b: pv3([-0.105, 0.044, -0.012]), radius: pnum(0.016) }),
                ("DorsalArchBridge", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.018, 0.0, 0.006]), size: pv3([0.145, 0.070, 0.026]), rot_deg: pv3([0.0, 8.0, 0.0]) }),
                ("AnkleClevisL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.06, 0.036, 0.022]), size: pv3([0.048, 0.016, 0.038]), rot_deg: pv3([0.0; 3]) }),
                ("AnkleClevisR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.06, -0.036, 0.022]), size: pv3([0.048, 0.016, 0.038]), rot_deg: pv3([0.0; 3]) }),
                ("AnklePinBoss", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.06, -0.048, 0.025]), b: pv3([-0.06, 0.048, 0.025]), radius: pnum(0.015) }),
            ],
        ),
    );
    b.p.comp_mut(foot).unwrap().material = Some("humanoid_rubber_sole".into());

    // fixed frame of the rig: a column behind the leg that carries the fore-aft rail
    let rig = b.add("body", "RigFrame", 1600.0, 540.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    let z_floor = -(l_thigh + l_shank + FOOT_DROP + SOLE_DROP);
    b.set_geom(
        rig,
        compound_asset(
            "RigFrame",
            "humanoid_ti_pelvis",
            [176, 184, 194],
            vec![
                ("BasePlate", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.42, 0.0, z_floor + 0.015]), size: pv3([0.24, 0.26, 0.03]), rot_deg: pv3([0.0; 3]) }),
                ("Column", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.42, 0.0, 0.5 * (z_floor + 0.27)]), size: pv3([0.05, 0.06, 0.27 - z_floor]), rot_deg: pv3([0.0; 3]) }),
                ("Rail", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.25, 0.0, 0.25]), size: pv3([0.34, 0.04, 0.03]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(rig).unwrap().material = Some("humanoid_ti_pelvis".into());

    let floor = b.add(
        "floor",
        "Floor",
        1600.0,
        620.0,
        &[("friction", n(0.9)), ("restitution", n(0.0)), ("young", n(2e7))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, z_floor - 0.05], [1.2, 0.8, 0.1], [0.0; 3]));

    b.con(pel_guide, "A", pelvis, "frame");
    b.con(pel_guide, "B", carriage, "frame");
    b.con(slide_x, "A", carriage, "frame");
    b.con(slide_x, "B", base, "frame");
    b.con(imu, "body", pelvis, "frame");

    // ------------------------------------------------------------------ 48 V Li-ion power bus
    let batt = b.add(
        "el_battery",
        "Bus48V",
        40.0,
        240.0,
        &[("capacity", n(20.0)), ("ns", n(13.0)), ("np", n(2.0)), ("soc0", n(95.0)), ("r0", n(0.004))],
    );
    let gnd_e = b.add("el_ground", "GND", 40.0, 420.0, &[]);
    b.con(batt, "n", gnd_e, "p");

    // ------------------------------------------------------------------ 3 QDD / planetary joint drives
    struct JointSpec {
        name: &'static str,
        ratio: f64,
        j_rotor: f64,
        j_est: f64,
        i_max: f64,
        q_tgt: f64,
        pos: [f64; 3],
        parent: u32,
        child: u32,
        y0: f32,
    }
    let specs = [
        JointSpec {
            name: "Hip",
            ratio: 20.0,
            j_rotor: 1.2e-4,
            j_est: 0.0045,
            i_max: 45.0,
            q_tgt: q_hip_tgt,
            pos: [0.0, 0.0, 0.0],
            parent: pelvis,
            child: thigh,
            y0: 40.0,
        },
        JointSpec {
            name: "Knee",
            ratio: 10.0,
            j_rotor: 1.2e-4,
            j_est: 0.0050,
            i_max: 45.0,
            q_tgt: q_knee_tgt,
            pos: [0.0, 0.0, -l_thigh],
            parent: thigh,
            child: shank,
            y0: 290.0,
        },
        JointSpec {
            name: "Ankle",
            ratio: 6.0,
            j_rotor: 8.0e-5,
            j_est: 0.0015,
            i_max: 30.0,
            q_tgt: 0.0, // torque mode
            pos: [0.0, 0.0, -(l_thigh + l_shank)],
            parent: shank,
            child: foot,
            y0: 540.0,
        },
    ];

    let mut motor_ids = Vec::with_capacity(3);

    for sp in &specs {
        let nm = sp.name;
        let y = sp.y0;
        let inv = b.add(
            "el_inverter3",
            &format!("{nm}Inverter"),
            220.0,
            y,
            &[("fsw", n(20e3)), ("vdc_nom", n(48.0))],
        );
        let foc = b.add(
            "el_foc",
            &format!("{nm}FOC"),
            220.0,
            y + 110.0,
            &[
                ("mode", ch(if nm == "Ankle" { "Torque" } else { "Speed" })),
                ("ref", if nm == "Ankle" { Value::Param("tau_ankle".into()) } else { fc(0.0) }),
                ("alpha_c", n(400.0)),
                ("alpha_s", n(30.0)),
                ("j_est", n(sp.j_est)),
                ("i_max", n(sp.i_max)),
            ],
        );
        let mot = b.add(
            "el_pmsm",
            &format!("{nm}Motor"),
            420.0,
            y,
            &[
                ("preset", ch("0.75 kW / 48 V surface-magnet (generic)")),
                ("housing_axis", v3(0.0, 1.0, 0.0)),
            ],
        );
        motor_ids.push(mot);

        let rotor = b.add("shaft", &format!("{nm}Rotor"), 600.0, y, &[("inertia", n(sp.j_rotor))]);
        let gear_params: Vec<(&str, Value)> = if nm == "Knee" {
            vec![
                ("sizing", ch("Ratio")),
                ("ratio", Value::Param("knee_ratio".into())),
                ("tooth_form", ch("Helical")),
                ("module_mm", n(1.0)),
                ("pressure_angle_deg", n(20.0)),
                ("helix_angle_deg", n(12.0)),
                ("face_width_mm", n(14.0)),
                ("backlash_mm", n(0.04)),
                ("tip_relief_um", n(6.0)),
                ("tip_relief_b_um", n(6.0)),
                ("profile_crowning_um", n(2.0)),
                ("lead_crowning_um", n(4.0)),
                ("dir", v3(0.0, 1.0, 0.0)),
            ]
        } else {
            let z_in = 20_i64;
            let z_out = (z_in as f64 * sp.ratio).round() as i64;
            let face_w = if nm == "Hip" { 14.0 } else { 12.0 };
            vec![
                ("sizing", ch("Module & teeth")),
                ("tooth_form", ch("Helical")),
                ("internal", yes()),
                ("teeth_in", i(z_in)),
                ("teeth_out", i(z_out)),
                ("module_mm", n(1.0)),
                ("pressure_angle_deg", n(20.0)),
                ("helix_angle_deg", n(12.0)),
                ("face_width_mm", n(face_w)),
                ("backlash_mm", n(0.04)),
                ("tip_relief_um", n(6.0)),
                ("tip_relief_b_um", n(6.0)),
                ("profile_crowning_um", n(2.0)),
                ("lead_crowning_um", n(4.0)),
                ("dir", v3(0.0, 1.0, 0.0)),
            ]
        };
        let gear = b.add("gearbox", &format!("{nm}Reducer"), 760.0, y, &gear_params);
        let out = b.add("shaft", &format!("{nm}Out"), 920.0, y, &[("inertia", n(0.005))]);
        let drive = b.add(
            "shaft_body",
            &format!("{nm}Drive"),
            1080.0,
            y,
            &[("axis", v3(0.0, 1.0, 0.0))],
        );
        let joint = b.add(
            "revolute",
            &format!("{nm}Joint"),
            1080.0,
            y + 120.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(sp.pos[0], sp.pos[1], sp.pos[2])),
                ("axis", v3(0.0, 1.0, 0.0)),
            ],
        );
        // position loop: speed command of the motor [rpm] per radian of joint error
        if nm != "Ankle" {
            let kp = 30.0 * sp.ratio * 60.0 / std::f64::consts::TAU;
            b.add(
                "ctl_pid",
                &format!("{nm}PID"),
                420.0,
                y + 130.0,
                &[
                    ("meas", txt(&format!("{nm}Joint | relative rotation z (joint frame)"))),
                    ("sp", f(FnSpec::Step { t0: 0.10, y0: 0.0, t1: 0.70, y1: sp.q_tgt })),
                    ("target", txt(&format!("{nm}FOC | ref"))),
                    ("kp", if nm == "Knee" { Value::Param("kp_knee".into()) } else { n(kp) }),
                    ("u_min", n(-4500.0)),
                    ("u_max", n(4500.0)),
                ],
            );
        }

        b.con(batt, "p", inv, "dcp");
        b.con(inv, "dcn", gnd_e, "p");
        b.con(inv, "a", mot, "a");
        b.con(inv, "b", mot, "b");
        b.con(inv, "c", mot, "c");
        b.con(foc, "meas", mot, "sense");
        b.con(foc, "cmd", inv, "cmd");
        b.con(mot, "shaft", rotor, "shaft");
        b.con(mot, "housing", sp.parent, "frame");
        b.con(gear, "in", rotor, "shaft");
        b.con(gear, "out", out, "shaft");
        b.con(gear, "housing", sp.parent, "frame");
        b.con(drive, "shaft", out, "shaft");
        b.con(drive, "body", sp.child, "frame");
        b.con(joint, "A", sp.child, "frame");
        b.con(joint, "B", sp.parent, "frame");

    }

    // ------------------------------------------------------------------ bearing life (ISO 281) from the joint loads
    b.add(
        "ctl_life_bearing",
        "HipBearingLife",
        1600.0,
        360.0,
        &[
            // each of the two output bearings carries half of the joint reaction
            ("meas", txt("HipJoint | reaction |F|")),
            ("scale", n(0.5)),
            ("speed_meas", txt("HipOut | speed (rpm)")),
            ("t_skip", n(0.1)),
            ("type", ch("Ball (deep groove, angular contact)")),
            ("c_dyn", n(18_000.0)),
            ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(95.0)),
            ("a_life", n(1.0)),
        ],
    );
    b.add(
        "ctl_life_bearing",
        "KneePinionLife",
        1600.0,
        460.0,
        &[
            ("meas", txt("KneeMotor | electromagnetic torque")),
            ("scale", n(40.0)),
            ("speed_meas", txt("KneeRotor | speed (rpm)")),
            ("t_skip", n(0.1)),
            ("type", ch("Ball (deep groove, angular contact)")),
            ("c_dyn", n(14_000.0)),
            ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(95.0)),
            ("a_life", n(1.0)),
        ],
    );

    // ------------------------------------------------------------------ Winding / housing thermal CHT network
    let hip_w = b.add("th_mass", "HipWinding", 420.0, 780.0, &[("c", n(motor_th.c_winding_j_k)), ("T0", n(298.15))]);
    let ka_w = b.add("th_mass", "KneeAnkleWinding", 600.0, 780.0, &[("c", n(1.5 * motor_th.c_winding_j_k)), ("T0", n(298.15))]);
    let r_hw = b.add("th_conduction", "HipWindingRth", 510.0, 860.0, &[("mode", ch("Thermal resistance")), ("r", n(R_WH_HIP))]);
    let r_kw = b.add("th_conduction", "KneeWindingRth", 690.0, 860.0, &[("mode", ch("Thermal resistance")), ("r", n(R_WH_KNEE))]);
    let house_th = b.add("th_mass", "LegHousing", 860.0, 820.0, &[("c", n(c_h)), ("T0", n(298.15))]);
    let house_cool = b.add(
        "th_convection",
        "HousingAirCHT",
        1040.0,
        820.0,
        &[("h", n(22.0)), ("area", n(0.14)), ("Tf", fc(298.15))],
    );
    b.con(motor_ids[0], "heat", hip_w, "node");
    b.con(motor_ids[1], "heat", ka_w, "node");
    b.con(motor_ids[2], "heat", ka_w, "node");
    b.con(r_hw, "a", hip_w, "node");
    b.con(r_hw, "b", house_th, "node");
    b.con(r_kw, "a", ka_w, "node");
    b.con(r_kw, "b", house_th, "node");
    b.con(house_cool, "surface", house_th, "node");

    b.p.cases.cases = PAYLOAD
        .iter()
        .zip(KNEE_RATIO)
        .map(|(p, r)| Case { name: format!("payload {p:.0} kg, knee {r:.0}:1"), active: true })
        .collect();
    let param = |name: &str, unit: &str, description: &str, values: Vec<f64>| CaseParam {
        name: name.into(),
        unit: unit.into(),
        description: description.into(),
        values,
    };
    b.p.cases.params = vec![
        param("m_pelvis", "kg", "Pelvis with payload", PAYLOAD.iter().map(|p| M_PELVIS + p).collect()),
        // motor torque of the 6:1 ankle drive
        param("tau_ankle", "N·m", "Ankle motor torque", tau.iter().map(|t| t.2 / 6.0).collect()),
        param("knee_ratio", "-", "Knee speed ratio (output / input)", KNEE_RATIO.iter().map(|r| 1.0 / r).collect()),
        param(
            "kp_knee",
            "rpm/rad",
            "Knee position-loop gain",
            KNEE_RATIO.iter().map(|r| 30.0 * r * 60.0 / std::f64::consts::TAU).collect(),
        ),
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.contact_method = ContactMethod::Smc;
    s.contact_model = ContactModel::Hertz;
    s.stiff_contact = true;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}

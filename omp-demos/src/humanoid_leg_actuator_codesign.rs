//! Full 3-DOF humanoid leg (Hip + Knee + Ankle) electromechanical-thermal-reliability co-design:
//! 48 V Li-ion pack, three FOC PMSM QDD/planetary actuators with housing reaction torques,
//! PID joint trajectory tracking, torso balance IMU, QDD output rolling bearings with ISO 281 L10m
//! life monitors, and winding-to-housing thermal CHT.
#![allow(unused_imports)]
use super::*;
use omp_core::drivetrain::actuator::{ActuatorReducer, MotorThermalModel, simulate_actuator_duty_cycle};
use omp_core::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("ti_6al_4v").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn compound_asset(name: &str, mat_id: &str, color: [u8; 3], ops: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        });
    }
    asset
}

pub fn build() -> Project {
    let reducer_hip = ActuatorReducer::planetary_20_to_1();
    let reducer_knee = ActuatorReducer::qdd_6_to_1();
    let motor_th = MotorThermalModel::default();
    let traj: Vec<(f64, f64, f64)> = (0..=3000)
        .map(|k| {
            let t = 0.02 * (k as f64);
            let cyc = t % 2.0;
            let tau = if cyc < 1.0 { 68.0 } else { 28.0 };
            let vel = 3.2 * (std::f64::consts::PI * t).cos();
            (t, tau, vel)
        })
        .collect();
    let (_, cycle) = simulate_actuator_duty_cycle(&reducer_hip, &motor_th, &traj, 298.15);

    let m_pelvis = 12.0;
    let m_thigh = 6.5;
    let m_shank = 4.2;
    let m_foot = 1.4;
    let l_thigh = 0.42;
    let l_shank = 0.40;
    let _l_foot = 0.24;

    let q_hip_tgt = (-28.0_f64).to_radians();
    let q_knee_tgt = 56.0_f64.to_radians();
    let q_ankle_tgt = (-28.0_f64).to_radians();

    // Analytic static gravity holding torques at the target squat pose
    let g = 9.81;
    let th_t = q_hip_tgt;
    let th_s = q_hip_tgt + q_knee_tgt;
    let th_f = q_hip_tgt + q_knee_tgt + q_ankle_tgt;
    let tau_ankle_g = (m_foot * g * (0.06 * th_f.cos() - 0.02 * th_f.sin())).abs();
    let tau_knee_g = (m_shank * g * (0.5 * l_shank * th_s.sin())
        + m_foot * g * (l_shank * th_s.sin() + 0.06 * th_f.cos()))
        .abs();
    let tau_hip_g = (m_thigh * g * (0.5 * l_thigh * th_t.sin())
        + m_shank * g * (l_thigh * th_t.sin() + 0.5 * l_shank * th_s.sin())
        + m_foot * g * (l_thigh * th_t.sin() + l_shank * th_s.sin() + 0.06 * th_f.cos()))
        .abs();

    let desc = format!(
        "Full 3-DOF sagittal humanoid leg (Hip + Knee + Ankle) electromechanical, thermal, and \
         bearing-reliability co-design. A 48 V Li-ion pack (13s2p, 20 A·h) powers three FOC PMSM \
         QDD/planetary joint drives (Hip 20:1, Knee 10:1, Ankle 6:1) whose gearbox and motor-housing \
         reaction torques act on the parent links (Pelvis 12 kg on a compliant vertical suspension \
         monitored by a 100 Hz torso balance IMU, Thigh 6.5 kg / 0.42 m, Shank 4.2 kg / 0.40 m, \
         Foot 1.4 kg / 0.24 m). Cascaded PID outer position loops command each FOC speed loop through \
         a coordinated squat flexion (hip -28 deg, knee +56 deg, ankle -28 deg). A dedicated QDD output \
         carrier rides on twin deep-groove ball bearings (Z = 12, D = 8 mm, d_m = 60 mm) monitored by \
         ISO 281 modified L10m life tracking alongside a knee pinion-bearing monitor, while motor copper \
         losses conduct from winding thermal masses into the leg housing cooled by ambient convection. \
         Analytic checks: reflected inertia J_refl = N²·J_m + J_g = {jref_h:.4} kg·m² (Hip 20:1) and \
         {jref_q:.4} kg·m² (QDD 6:1); static gravity holding torques at target pose are τ_hip ≈ {th:.1} N·m, \
         τ_knee ≈ {tk:.1} N·m, τ_ankle ≈ {ta:.2} N·m; hip bearing static radial load is F_r = m_hub·g/2 = 19.6 N \
         per bearing; over a 60 s squat duty cycle (T_amb = 25 C), RMS torque = {t_rms:.1} N·m, continuous \
         rated torque = {t_cont:.1} N·m, peak winding temp = {t_peak:.1} C ({derate}).",
        jref_h = reducer_hip.reflected_inertia_kg_m2(),
        jref_q = reducer_knee.reflected_inertia_kg_m2(),
        th = tau_hip_g,
        tk = tau_knee_g,
        ta = tau_ankle_g,
        t_rms = cycle.rms_output_torque_nm,
        t_cont = cycle.continuous_output_torque_nm,
        t_peak = cycle.peak_winding_temp_k - 273.15,
        derate = if cycle.thermally_feasible {
            "within continuous thermal envelope"
        } else {
            "transient thermal derating active"
        },
    );

    let mut b = B::new(
        "Humanoid leg actuator electromagnetic and thermal co-design",
        &desc,
    );

    // Authentic humanoid robotics PBR materials: brushed Ti pelvis, woven CFRP links, cobalt QDD housing, rubber sole
    b.p.materials.extend([
        custom_mat(
            "ti_6al_4v",
            "humanoid_ti_pelvis",
            "Brushed Titanium Ti-6Al-4V Pelvis Chassis",
            MaterialAppearance {
                color: [176, 184, 194, 255],
                metallic: 0.88,
                roughness: 0.26,
                ..Default::default()
            },
        ),
        custom_mat(
            "cfrp_t300_epoxy",
            "humanoid_cfrp_limb",
            "Woven Carbon-Fiber Monocoque Limb Shell",
            MaterialAppearance {
                color: [42, 46, 54, 255],
                metallic: 0.22,
                roughness: 0.36,
                ..Default::default()
            },
        ),
        custom_mat(
            "al_6061_t6",
            "humanoid_cobalt_qdd",
            "Anodized Cobalt-Blue QDD Actuator Housing",
            MaterialAppearance {
                color: [38, 108, 212, 255],
                metallic: 0.85,
                roughness: 0.25,
                ..Default::default()
            },
        ),
        custom_mat(
            "natural_rubber_mr",
            "humanoid_rubber_sole",
            "High-Grip Vulcanized Foot Sole Elastomer",
            MaterialAppearance {
                color: [36, 38, 40, 255],
                metallic: 0.02,
                roughness: 0.84,
                ..Default::default()
            },
        ),
        custom_mat(
            "cu_c11000",
            "humanoid_copper_stator",
            "Copper PMSM Stator Winding",
            MaterialAppearance {
                color: [198, 118, 72, 255],
                metallic: 0.92,
                roughness: 0.22,
                ..Default::default()
            },
        ),
    ]);
    b.note(
        40.0,
        -50.0,
        "48 V Li-ion bus -> 3 QDD/planetary FOC PMSM drives (Hip 20:1, Knee 10:1, Ankle 6:1) + PID trajectory tracking -> 3-DOF Pelvis/Thigh/Shank/Foot + IMU + rolling bearings + winding CHT.",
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
            ("mass", n(m_pelvis)),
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
                ("BatteryRailGuard", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.095, 0.0, 0.035]), size: pv3([0.04, 0.16, 0.07]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(pelvis).unwrap().material = Some("humanoid_ti_pelvis".into());

    let pel_guide = b.add(
        "prismatic",
        "PelvisGuide",
        1320.0,
        360.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    let pel_spring = b.add(
        "tsda",
        "PelvisSupport",
        1320.0,
        480.0,
        &[
            ("pa", v3(0.0, 0.0, -0.50)),
            ("pb", v3(0.0, 0.0, 0.0)),
            ("l0", n(0.50)),
            ("k", n(5.0e4)),
            ("c", n(1.5e3)),
        ],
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
            ("pos", v3(0.06, 0.0, -(l_thigh + l_shank + 0.025))),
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

    b.con(pel_guide, "A", pelvis, "frame");
    b.con(pel_guide, "B", base, "frame");
    b.con(pel_spring, "A", base, "frame");
    b.con(pel_spring, "B", pelvis, "frame");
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
        z_in: i64,
        z_out: i64,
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
            z_in: 16,
            z_out: 320,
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
            z_in: 18,
            z_out: 180,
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
            z_in: 20,
            z_out: 120,
            j_rotor: 8.0e-5,
            j_est: 0.0015,
            i_max: 30.0,
            q_tgt: q_ankle_tgt,
            pos: [0.0, 0.0, -(l_thigh + l_shank)],
            parent: shank,
            child: foot,
            y0: 540.0,
        },
    ];

    let mut motor_ids = Vec::with_capacity(3);
    let mut hip_out_shaft = 0u32;
    let mut knee_rotor_shaft = 0u32;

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
                ("mode", ch("Speed")),
                ("ref", fc(0.0)),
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
        let gear = b.add(
            "gearbox",
            &format!("{nm}Reducer"),
            760.0,
            y,
            &[
                ("ratio", n(1.0 / sp.ratio)),
                ("teeth_in", i(sp.z_in)),
                ("teeth_out", i(sp.z_out)),
                ("dir", v3(0.0, 1.0, 0.0)),
            ],
        );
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
        let kp_rpm_per_rad = 30.0 * sp.ratio * 60.0 / std::f64::consts::TAU;
        b.add(
            "ctl_pid",
            &format!("{nm}PID"),
            420.0,
            y + 130.0,
            &[
                ("meas", txt(&format!("{nm}Joint | relative rotation z (joint frame)"))),
                ("sp", f(FnSpec::Step { t0: 0.10, y0: 0.0, t1: 0.70, y1: sp.q_tgt })),
                ("target", txt(&format!("{nm}FOC | ref"))),
                ("kp", n(kp_rpm_per_rad)),
                ("u_min", n(-4500.0)),
                ("u_max", n(4500.0)),
            ],
        );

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

        if nm == "Hip" {
            hip_out_shaft = out;
        } else if nm == "Knee" {
            knee_rotor_shaft = rotor;
        }
    }
    let _ = knee_rotor_shaft;

    // ------------------------------------------------------------------ QDD output rolling bearings & ISO 281 life
    let carrier = b.add(
        "body",
        "HipOutputCarrier",
        1600.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(4.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.006825, 0.00405, 0.006825)),
            ("pos", v3(0.0, 0.30, 0.0)),
        ],
    );
    // Anodized cobalt-blue QDD/cycloidal output carrier drum with bearing shoulders and 6 drive pins
    let mut carrier_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("CarrierCoreHub", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.062, 0.0]), b: pv3([0.0, 0.062, 0.0]), radius: pnum(0.044) }),
        ("OutputFlangeDisk", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, -0.018, 0.0]), b: pv3([0.0, 0.018, 0.0]), radius: pnum(0.064) }),
        ("BearingShoulderA", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, -0.050, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.047), minor: pnum(0.008) }),
        ("BearingShoulderB", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.050, 0.0]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.047), minor: pnum(0.008) }),
    ];
    for k in 0..6 {
        let ang = std::f64::consts::TAU * (k as f64) / 6.0;
        let (px, pz) = (0.052 * ang.cos(), 0.052 * ang.sin());
        carrier_ops.push((
            "CycloidalDrivePin",
            BoolOpOrMod::Union,
            GeomOp::Cylinder {
                a: pv3([px, -0.032, pz]),
                b: pv3([px, 0.032, pz]),
                radius: pnum(0.0065),
            },
        ));
    }
    b.set_geom(
        carrier,
        compound_asset("HipOutputCarrier", "humanoid_cobalt_qdd", [38, 108, 212], carrier_ops),
    );
    b.p.comp_mut(carrier).unwrap().material = Some("humanoid_cobalt_qdd".into());
    let brg_cpl = b.add("shaft_body", "HipCarrierCouple", 1600.0, 260.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    let make_brg = |b: &mut B, name: &str, y_pos: f64, px: f32| -> u32 {
        b.add(
            "bearing_rolling",
            name,
            px,
            480.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(0.0, y_pos, 0.0)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("type", ch("Deep groove ball")),
                ("z", i(12)),
                ("d", n(0.008)),
                ("dm", n(0.060)),
                ("clearance", n(0.0)),
                ("fi", n(0.52)),
                ("fo", n(0.53)),
                ("E", n(2.08e11)),
                ("nu", n(0.3)),
                ("c_contact", n(1.0e4)),
                ("cage", yes()),
            ],
        )
    };
    let brg_a = make_brg(&mut b, "HipBearingA", 0.25, 1540.0);
    let brg_b = make_brg(&mut b, "HipBearingB", 0.35, 1680.0);
    b.con(brg_cpl, "shaft", hip_out_shaft, "shaft");
    b.con(brg_cpl, "body", carrier, "frame");
    b.con(brg_a, "A", carrier, "frame");
    b.con(brg_a, "B", base, "frame");
    b.con(brg_b, "A", carrier, "frame");
    b.con(brg_b, "B", base, "frame");

    b.add(
        "ctl_life_bearing",
        "HipBearingLife",
        1540.0,
        620.0,
        &[
            ("meas", txt("HipBearingA | radial force Fr")),
            ("speed_meas", txt("HipBearingA | speed (rpm)")),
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
        1700.0,
        620.0,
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
    let r_hw = b.add("th_conduction", "HipWindingRth", 510.0, 860.0, &[("mode", ch("Thermal resistance")), ("r", n(0.35))]);
    let r_kw = b.add("th_conduction", "KneeWindingRth", 690.0, 860.0, &[("mode", ch("Thermal resistance")), ("r", n(0.30))]);
    let house_th = b.add("th_mass", "LegHousing", 860.0, 820.0, &[("c", n(2.5 * motor_th.c_housing_j_k)), ("T0", n(298.15))]);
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

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -g];
    s.t_end = 1.2;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}

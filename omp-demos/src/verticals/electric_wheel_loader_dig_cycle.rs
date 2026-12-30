//! Electric wheel loader dig cycle: Li-ion traction pack, inverter and FOC PMSM crowd the loader into a DEM loam
//! pile while the boom lifts and the bucket curls; the McKyes-Ali (1977) passive soil wedge is the hand estimate of
//! the bucket force, and a LiDAR, a camera and an IMU watch the pile.
//!
//! Drive kinematics: the motor follows 550 rpm = 57.6 rad/s and the loader moves 0.02 m per motor radian, a 32.5:1
//! axle / hub reduction on tyres of 0.65 m radius, so the crowd speed is 1.15 m/s. The DEM bed is coarse (9 cm
//! radius spheres, three layers, no cohesion), so the bucket force is only of the same order as the wedge value.
use crate::prelude::*;
use omp_core::drivetrain::excavation::{BladeTool, SoilProps, mckyes_ali_3d_force, simulate_dig_cycle};
use omp_core::materials::MaterialAppearance;

pub fn build() -> Project {
    let soil = SoilProps::loam();
    let tool = BladeTool { width_m: 2.75, depth_m: 0.30, rake_deg: 55.0, speed_mps: 1.15 };
    let wedge = mckyes_ali_3d_force(&soil, &tool);
    // the crowd speed table of the drive [m/s] with a half-sine bucket depth and the lift of the boom
    let crowd = FnSpec::Table { pts: vec![[0.0, 0.0], [0.40, 1.152], [1.15, 1.152], [1.45, 0.0], [2.0, 0.0]] };
    let profile: Vec<(f64, f64, f64, f64)> = (0..=20)
        .map(|k| {
            let t = 0.1 * (k as f64);
            let phase = (t / 2.0) * std::f64::consts::PI;
            let depth = 0.30 * phase.sin().max(0.0);
            let lift = if t > 1.0 { 0.6 * ((t - 1.0) / 1.0) } else { 0.0 };
            (t, depth, crowd.eval(t), lift)
        })
        .collect();
    let (_, dig) = simulate_dig_cycle(&soil, tool.width_m, tool.rake_deg, 3.2, 0.85, &profile);

    let m_loader = 12_500.0;
    let m_boom = 950.0;
    let m_bucket = 650.0;

    let desc = format!(
        "How hard does the soil push back when a 12.5 t electric wheel loader crowds its bucket into a loam pile, and \
         what does that ask of the traction drive? The 3D view shows the loader driving 1.3 m into a bed of soil \
         particles in front of a stockpile wall while the bucket curls and the boom lifts; the plots give the bucket \
         contact force, the crowd speed, the pack and motor currents and temperatures and the IMU, LiDAR and camera \
         signals. Transient study, 2 s, penalty contact. \
         Model: a 700 V Li-ion pack (192S4P of 60 Ah cells, 168 kWh) feeds an inverter and a PMSM under field-oriented \
         speed control, whose losses warm a thermal node; a 32.5:1 axle / hub reduction on 0.65 m tyres (0.02 m per \
         motor radian) turns the motor into a crowd force on the chassis. The 2.75 m bucket covers the 2.72 m tyre \
         track and meets about 460 DEM spheres (radius 9 cm, three layers, loam density, friction 0.55, no cohesion). \
         A 100 Hz IMU, a 10 Hz LiDAR with 45 x 5 rays and a 128 x 96 colour camera ride on the chassis. \
         Check: the McKyes-Ali (1977) passive wedge for dense loam (c = {c:.0} kPa, phi = {phi:.0} deg, delta = \
         {del:.0} deg, unit weight {gam:.1} kN/m^3) gives a draft of {fh:.0} kN at 0.30 m depth and 1.15 m/s, and {eng:.0} kJ \
         of cutting and lifting work for this {stroke:.2} m stroke. In the run the particles push back with up to \
         about 30 kN (about 24 kN while the bucket is in the pile): the same order as the wedge, below it because \
         the bed is coarse, shallow and cohesionless. The loader reaches 1.16 m/s and 1.32 m, and the motor runs at \
         its 350 A current limit while it accelerates the machine. \
         Limits: the boom lift (0.38 rad over 1.0 to 1.9 s) and the bucket curl (0.55 rad over 0.8 to 1.55 s) are \
         prescribed angle steps and the wheels turn at a prescribed speed, so no hydraulic circuit is modelled: the \
         pack current and the heating contain the crowd work only.",
        c = soil.cohesion_pa * 1e-3,
        phi = soil.phi_deg,
        del = soil.delta_deg,
        gam = soil.unit_weight_n_m3() * 1e-3,
        fh = wedge.horizontal_draft_n * 1e-3,
        eng = dig.total_mechanical_energy_j * 1e-3,
        stroke = 0.5 * 1.152 * (0.40 + 0.30) + 1.152 * 0.75,
    );

    let mut b = B::new("Electric wheel loader dig cycle - DEM soil, traction drive and LiDAR/camera/IMU", &desc);

    // Authentic construction-equipment PBR materials: amber-yellow chassis, charcoal wear steel, rubber tires, chrome rods
    b.add_pbr_material(
        "steel_s355",
        "loader_amber_yellow",
        "Heavy-Equipment Amber-Yellow Enamel Steel",
        MaterialAppearance {
            color: [236, 174, 22, 255],
            metallic: 0.25,
            roughness: 0.34,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "steel_s355",
        "loader_steel_charcoal",
        "High-Wear Charcoal Structural Boom & Bucket Steel",
        MaterialAppearance {
            color: [54, 58, 64, 255],
            metallic: 0.75,
            roughness: 0.45,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "natural_rubber_mr",
        "loader_tire_rubber",
        "Off-Highway Heavy Rubber Tire Compound",
        MaterialAppearance {
            color: [34, 36, 38, 255],
            metallic: 0.02,
            roughness: 0.82,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "steel_aisi304",
        "loader_chrome_rod",
        "Hard-Chrome Hydraulic Cylinder Rod",
        MaterialAppearance {
            color: [220, 226, 232, 255],
            metallic: 0.95,
            roughness: 0.10,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "steel_s355",
        "loader_concrete_bunker",
        "Precast Concrete Stockpile Retaining Wall",
        MaterialAppearance {
            color: [148, 146, 140, 255],
            metallic: 0.02,
            roughness: 0.88,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "natural_rubber_mr",
        "loader_soil_loam",
        "Granular Earth Loam Soil",
        MaterialAppearance {
            color: [128, 92, 58, 255],
            metallic: 0.0,
            roughness: 0.90,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "nbk7",
        "loader_cab_glass",
        "Tinted Safety Cab Glazing",
        MaterialAppearance {
            color: [140, 178, 202, 255],
            metallic: 0.05,
            roughness: 0.08,
            opacity: 0.35,
            transmission: 0.70,
            ior: 1.52,
            ..Default::default()
        },
    );

    b.note(
        40.0,
        -60.0,
        "Top: 700 V battery and cooling -> FOC PMSM traction drive -> 32.5:1 axle / hub reduction. Middle: 12.5 t chassis, boom and bucket in the DEM soil pile. Bottom: LiDAR, camera and IMU.",
    );

    // ------------------------------------------------------------------ 700 V battery + FOC PMSM traction drive
    let gnd_e = b.add("el_ground", "GND", 40.0, 220.0, &[]);
    let batt = b.add(
        "el_battery",
        "TractionPack",
        160.0,
        110.0,
        &[
            ("capacity", n(60.0)),
            ("ns", n(192.0)),
            ("np", n(4.0)),
            ("soc0", n(85.0)),
            ("r0", n(0.002)),
            ("thermal", no()),
        ],
    );
    let pack_th = b.add("th_mass", "PackThermalMass", 160.0, 260.0, &[("c", n(7.2e5)), ("T0", n(298.15))]);
    let pack_cool = b.add(
        "th_convection",
        "PackCooling",
        330.0,
        260.0,
        &[("h", n(40.0)), ("area", n(2.0)), ("Tf", fc(293.15))],
    );

    let inv = b.add(
        "el_inverter3",
        "TractionInverter",
        330.0,
        110.0,
        &[
            ("fsw", n(10e3)),
            ("vdc_nom", n(700.0)),
            ("avg_loss", yes()),
            ("avg_r_on", n(0.015)),
            ("avg_tc_r", n(0.004)),
            ("avg_e_sw", n(2.5)),
            ("avg_i_ref", n(200.0)),
            ("avg_v_ref", n(700.0)),
        ],
    );
    let mot = b.add(
        "el_pmsm",
        "TractionMotor",
        510.0,
        110.0,
        &[
            ("preset", ch("Custom")),
            ("pp", i(4)),
            ("rs", n(0.035)),
            ("ld", n(0.0012)),
            ("lq", n(0.0016)),
            ("psif", n(0.35)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
            ("housing_axis", v3(0.0, 1.0, 0.0)),
        ],
    );
    let mot_th = b.add("th_mass", "MotorThermalMass", 510.0, 260.0, &[("c", n(2.2e4)), ("T0", n(298.15))]);
    let mot_cool = b.add(
        "th_convection",
        "MotorCooling",
        680.0,
        260.0,
        &[("h", n(55.0)), ("area", n(1.2)), ("Tf", fc(293.15))],
    );
    let hub_ratio = 0.02;
    let foc = b.add(
        "el_foc",
        "CrowdFOC",
        420.0,
        10.0,
        &[
            ("mode", ch("Speed")),
            ("ref", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.40, 550.0], [1.15, 550.0], [1.45, 0.0], [2.0, 0.0]] })),
            ("alpha_c", n(150.0)),
            ("alpha_s", n(4.0)),
            ("j_est", n(0.25 + hub_ratio * hub_ratio * (1.0 + m_loader + m_boom + m_bucket))),
            ("i_max", n(350.0)),
        ],
    );
    let m_shaft = b.add("shaft", "MotorShaft", 680.0, 110.0, &[("inertia", n(0.25))]);
    let gear = b.add(
        "gear",
        "HubReduction",
        830.0,
        110.0,
        &[
            ("sizing", ch("Ratio")),
            ("ratio", n(hub_ratio)),
            ("tooth_form", ch("Helical")),
            ("module_mm", n(6.0)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(15.0)),
            ("face_width_mm", n(65.0)),
            ("backlash_mm", n(0.18)),
            ("tip_relief_um", n(25.0)),
            ("tip_relief_b_um", n(25.0)),
            ("profile_crowning_um", n(6.0)),
            ("lead_crowning_um", n(15.0)),
            ("edge_chamfer_mm", n(0.6)),
        ],
    );
    let wheel_eq = b.add("shaft", "CrowdDrive", 980.0, 110.0, &[("inertia", n(1.0))]);

    b.con(batt, "n", gnd_e, "p");
    b.con(batt, "p", inv, "dcp");
    b.con(inv, "dcn", gnd_e, "p");
    b.con(batt, "heat", pack_th, "node");
    b.con(pack_cool, "surface", pack_th, "node");
    b.con(inv, "a", mot, "a");
    b.con(inv, "b", mot, "b");
    b.con(inv, "c", mot, "c");
    b.con(foc, "meas", mot, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(inv, "heat", mot_th, "node");
    b.con(mot, "heat", mot_th, "node");
    b.con(mot_cool, "surface", mot_th, "node");
    b.con(mot, "shaft", m_shaft, "shaft");
    b.con(gear, "in", m_shaft, "shaft");
    b.con(gear, "out", wheel_eq, "shaft");

    // ------------------------------------------------------------------ 3D loader chassis, articulated boom & colliding bucket
    let terrain = b.add("ground", "HaulGround", 460.0, 460.0, &[]);
    let chassis = b.add(
        "body",
        "LoaderChassis",
        640.0,
        350.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_loader)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(8500.0, 18000.0, 16000.0)),
            ("pos", v3(0.0, 0.0, 1.0)),
        ],
    );
    // Multi-feature electric wheel loader chassis: lower frame, rear battery hood & counterweight,
    // ROPS operator cab lower body & 4 corner pillars (glazing attached separately), roof LiDAR dome & camera pod, twin boom towers, axles
    let chassis_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("MainLowerFrame", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.05, 0.0, -0.08]), size: pv3([3.55, 1.68, 0.68]), rot_deg: pv3([0.0; 3]) }),
        ("RearBatteryHood", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-1.05, 0.0, 0.56]), size: pv3([1.50, 1.56, 0.78]), rot_deg: pv3([0.0; 3]) }),
        ("RearCounterweight", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-1.72, -0.82, -0.18]), b: pv3([-1.72, 0.82, -0.18]), radius: pnum(0.42) }),
        ("RopsCabLower", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.38, 0.0, 0.44]), size: pv3([1.28, 1.46, 0.42]), rot_deg: pv3([0.0; 3]) }),
        ("RopsPillarFL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.98, 0.68, 0.90]), size: pv3([0.09, 0.09, 0.62]), rot_deg: pv3([0.0; 3]) }),
        ("RopsPillarFR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.98, -0.68, 0.90]), size: pv3([0.09, 0.09, 0.62]), rot_deg: pv3([0.0; 3]) }),
        ("RopsPillarRL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.22, 0.68, 0.90]), size: pv3([0.09, 0.09, 0.62]), rot_deg: pv3([0.0; 3]) }),
        ("RopsPillarRR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.22, -0.68, 0.90]), size: pv3([0.09, 0.09, 0.62]), rot_deg: pv3([0.0; 3]) }),
        ("RopsCabRoofCanopy", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.46, 0.0, 1.24]), size: pv3([1.48, 1.54, 0.14]), rot_deg: pv3([0.0; 3]) }),
        ("RoofLidarTurret", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([1.40, 0.0, 1.08]), b: pv3([1.40, 0.0, 1.26]), radius: pnum(0.11) }),
        ("FrontCameraPod", BoolOpOrMod::Union, GeomOp::Box { center: pv3([1.46, 0.0, 1.04]), size: pv3([0.18, 0.24, 0.14]), rot_deg: pv3([0.0; 3]) }),
        ("BoomTowerL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([1.68, 0.48, 0.28]), size: pv3([0.52, 0.18, 0.92]), rot_deg: pv3([0.0; 3]) }),
        ("BoomTowerR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([1.68, -0.48, 0.28]), size: pv3([0.52, 0.18, 0.92]), rot_deg: pv3([0.0; 3]) }),
        ("FrontAxleHousing", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([1.22, -1.18, -0.35]), b: pv3([1.22, 1.18, -0.35]), radius: pnum(0.16) }),
        ("RearAxleHousing", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-1.22, -1.18, -0.35]), b: pv3([-1.22, 1.18, -0.35]), radius: pnum(0.16) }),
    ];
    b.set_geom(
        chassis,
        compound_asset("LoaderChassis", "loader_amber_yellow", [236, 174, 22], chassis_ops),
    );
    b.p.comp_mut(chassis).unwrap().material = Some("loader_amber_yellow".into());

    // Tinted safety glass cab glazing welded to LoaderChassis
    let cab_glass = b.add(
        "body",
        "CabGlassWindow",
        640.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(35.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(4.0, 4.0, 4.0)),
            ("pos", v3(0.38, 0.0, 1.90)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        cab_glass,
        compound_asset(
            "CabGlassWindow",
            "loader_cab_glass",
            [140, 178, 202],
            vec![
                ("FrontWindshield", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.60, 0.0, 0.0]), size: pv3([0.025, 1.32, 0.56]), rot_deg: pv3([0.0; 3]) }),
                ("RearCabGlass", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.60, 0.0, 0.0]), size: pv3([0.025, 1.32, 0.56]), rot_deg: pv3([0.0; 3]) }),
                ("SideGlassL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.68, 0.0]), size: pv3([1.16, 0.025, 0.56]), rot_deg: pv3([0.0; 3]) }),
                ("SideGlassR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, -0.68, 0.0]), size: pv3([1.16, 0.025, 0.56]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(cab_glass).unwrap().material = Some("loader_cab_glass".into());
    let cab_weld = b.add("fixed_joint", "CabGlassMount", 540.0, 240.0, &[]);
    b.con(cab_weld, "A", cab_glass, "frame");
    b.con(cab_weld, "B", chassis, "frame");

    // 4 separate rotating black-rubber off-highway tires mounted on the front and rear axles
    let wheel_omega = 1.15 / 0.65;
    let mut tyre = None;
    for (idx, (wname, wx, wy)) in [
        ("WheelFL", 1.22, 1.10),
        ("WheelFR", 1.22, -1.10),
        ("WheelRL", -1.22, 1.10),
        ("WheelRR", -1.22, -1.10),
    ]
    .iter()
    .enumerate()
    {
        let py = 470.0 + 45.0 * (idx as f32);
        let wh = b.add(
            "body",
            wname,
            320.0,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(120.0)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(22.0, 38.0, 22.0)),
                ("pos", v3(*wx, *wy, 0.65)),
                ("collide", no()),
            ],
        );
        b.p.comp_mut(wh).unwrap().material = Some("loader_tire_rubber".into());
        shared_part(&mut b, wh, "loader_wheel", &mut tyre);
        let wj = b.add(
            "motor_rot",
            &format!("{wname}Hub"),
            400.0,
            py,
            &[
                ("mode", ch("Speed")),
                ("loc_mode", ch("Absolute")),
                ("pos", v3(*wx, *wy, 0.65)),
                ("axis", v3(0.0, 1.0, 0.0)),
                (
                    "fn",
                    f(FnSpec::Table {
                        pts: vec![[0.0, 0.0], [0.40, wheel_omega], [1.15, wheel_omega], [1.45, 0.0], [2.0, 0.0]],
                    }),
                ),
                ("guide", ch("Revolute")),
            ],
        );
        b.con(wj, "rotor", wh, "frame");
        b.con(wj, "stator", chassis, "frame");
    }

    let crowd_tx = b.add(
        "shaft_body_trans",
        "DrivetrainForceCouple",
        830.0,
        230.0,
        &[("axis", v3(1.0, 0.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    let track = b.add(
        "prismatic",
        "GroundTrack",
        460.0,
        350.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );

    let boom = b.add(
        "body",
        "LoaderBoom",
        960.0,
        350.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_boom)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(180.0, 420.0, 400.0)),
            ("pos", v3(2.45, 0.0, 0.90)),
        ],
    );
    // lift-arm weldment (CAD): two bent side plates with pin eyes, torque tube, Z-bar bellcrank and cylinder barrels
    b.p.comp_mut(boom).unwrap().material = Some("loader_steel_charcoal".into());
    import_step(&mut b, boom, "loader_lift_arms");

    // Hard-chrome hydraulic piston rods welded to LoaderBoom
    let chrome_rods = b.add(
        "body",
        "HydraulicChromeRods",
        960.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(25.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.0, 2.0, 2.0)),
            ("pos", v3(2.45, 0.0, 0.90)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        chrome_rods,
        compound_asset(
            "HydraulicChromeRods",
            "loader_chrome_rod",
            [220, 226, 232],
            vec![
                ("TiltPistonRod", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.05, 0.0, 0.02]), b: pv3([0.68, 0.0, -0.14]), radius: pnum(0.042) }),
                ("LiftPistonRodL", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.12, 0.48, -0.10]), b: pv3([0.48, 0.48, -0.04]), radius: pnum(0.042) }),
                ("LiftPistonRodR", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.12, -0.48, -0.10]), b: pv3([0.48, -0.48, -0.04]), radius: pnum(0.042) }),
            ],
        ),
    );
    b.p.comp_mut(chrome_rods).unwrap().material = Some("loader_chrome_rod".into());
    let rod_weld = b.add("fixed_joint", "ChromeRodMount", 1040.0, 240.0, &[]);
    b.con(rod_weld, "A", chrome_rods, "frame");
    b.con(rod_weld, "B", boom, "frame");

    let boom_lift = b.add(
        "motor_rot",
        "BoomLiftActuator",
        800.0,
        350.0,
        &[
            ("mode", ch("Angle")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(1.80, 0.0, 1.15)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 1.00, y0: 0.0, t1: 1.90, y1: 0.38 })),
            ("guide", ch("Revolute")),
        ],
    );

    let bucket = b.add(
        "body",
        "LoaderBucket",
        1260.0,
        350.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_bucket)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(220.0, 180.0, 240.0)),
            ("pos", v3(3.55, 0.0, 0.42)),
            ("collide", yes()),
            ("friction", n(0.5)),
            ("restitution", n(0.1)),
        ],
    );
    // Open-front heavy-duty U-shaped wheel-loader scoop bucket with thick floor, backplate, side cheeks,
    // top spill guard, rear coupler ears, and 5 forged digging teeth along the cutting edge
    let mut bucket_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("BucketFloorPlate", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, -0.275]), size: pv3([0.85, tool.width_m, 0.10]), rot_deg: pv3([0.0; 3]) }),
        ("BucketBackPlate", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.37, 0.0, 0.0]), size: pv3([0.11, tool.width_m, 0.65]), rot_deg: pv3([0.0; 3]) }),
        ("BucketSpillGuard", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.24, 0.0, 0.28]), size: pv3([0.36, tool.width_m, 0.09]), rot_deg: pv3([0.0, 14.0, 0.0]) }),
        ("SideCheekL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.03, 0.5 * tool.width_m - 0.06, -0.02]), size: pv3([0.80, 0.12, 0.58]), rot_deg: pv3([0.0; 3]) }),
        ("SideCheekR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.03, -0.5 * tool.width_m + 0.06, -0.02]), size: pv3([0.80, 0.12, 0.58]), rot_deg: pv3([0.0; 3]) }),
        ("CouplerEarL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.46, 0.48, 0.06]), size: pv3([0.14, 0.10, 0.34]), rot_deg: pv3([0.0; 3]) }),
        ("CouplerEarR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([-0.46, -0.48, 0.06]), size: pv3([0.14, 0.10, 0.34]), rot_deg: pv3([0.0; 3]) }),
    ];
    for ti in 0..5 {
        let ty = -1.10 + 0.55 * (ti as f64);
        bucket_ops.push((
            "DiggingTooth",
            BoolOpOrMod::Union,
            GeomOp::Cone {
                a: pv3([0.39, ty, -0.275]),
                b: pv3([0.52, ty, -0.295]),
                ra: pnum(0.050),
                rb: pnum(0.016),
            },
        ));
    }
    b.set_geom(
        bucket,
        compound_asset("LoaderBucket", "loader_steel_charcoal", [54, 58, 64], bucket_ops),
    );
    b.p.comp_mut(bucket).unwrap().material = Some("loader_steel_charcoal".into());
    let curl = b.add(
        "motor_rot",
        "BucketCurlActuator",
        1110.0,
        350.0,
        &[
            ("mode", ch("Angle")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(3.10, 0.0, 0.54)),
            ("axis", v3(0.0, -1.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.80, y0: 0.0, t1: 1.55, y1: 0.55 })),
            ("guide", ch("Revolute")),
        ],
    );

    // ------------------------------------------------------------------ 3D granular DEM soil pile, floor pad & stockpile wall
    let pad = b.add(
        "floor",
        "HaulPad",
        1260.0,
        610.0,
        &[
            ("friction", n(0.55)),
            ("restitution", n(0.08)),
            ("young", n(2.0e6)),
        ],
    );
    b.set_geom(pad, box_asset("HaulPad", [2.50, 0.0, -0.10], [11.0, 9.0, 0.20], [0.0; 3]));
    b.p.comp_mut(pad).unwrap().material = Some("loader_concrete_bunker".into());

    let pile = b.add(
        "granular",
        "DEM_SoilPile",
        1260.0,
        510.0,
        &[
            ("radius", n(0.09)),
            ("layers", i(3)),
            ("density", n(1850.0)),
            ("friction", n(0.55)),
            ("restitution", n(0.08)),
            ("young", n(2.0e6)),
            ("bin", no()),
            ("seed", i(1)),
        ],
    );
    b.set_geom(pile, box_asset("DEM_SoilPile", [5.15, 0.0, 0.30], [2.00, 2.60, 0.58], [0.0; 3]));
    b.p.comp_mut(pile).unwrap().material = Some("loader_soil_loam".into());

    let wall = b.add(
        "body",
        "StockpileWall",
        1080.0,
        510.0,
        &[
            ("fixed", yes()),
            ("collide", yes()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(5000.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1000.0, 1000.0, 1000.0)),
            ("pos", v3(6.45, 0.0, 0.60)),
        ],
    );
    // buttressed precast concrete stockpile wall, 1.2 m high so that the bucket and the pile stay visible
    b.set_geom(
        wall,
        compound_asset(
            "StockpileWall",
            "loader_concrete_bunker",
            [148, 146, 140],
            vec![
                ("RetainingWallSlab", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.60, 4.6, 1.20]), rot_deg: pv3([0.0; 3]) }),
                ("BaseFootingSlab", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.34, 0.0, -0.49]), size: pv3([1.25, 4.8, 0.22]), rot_deg: pv3([0.0; 3]) }),
                ("TopCopingCap", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.02, 0.0, 0.64]), size: pv3([0.74, 4.7, 0.14]), rot_deg: pv3([0.0; 3]) }),
                ("RearButtressL", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.55, 1.70, -0.15]), size: pv3([0.65, 0.32, 0.90]), rot_deg: pv3([0.0; 3]) }),
                ("RearButtressMid", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.55, 0.0, -0.15]), size: pv3([0.65, 0.32, 0.90]), rot_deg: pv3([0.0; 3]) }),
                ("RearButtressR", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.55, -1.70, -0.15]), size: pv3([0.65, 0.32, 0.90]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    b.p.comp_mut(wall).unwrap().material = Some("loader_concrete_bunker".into());

    // ------------------------------------------------------------------ autonomous perception suite (LiDAR + Camera + IMU)
    let imu = b.add(
        "sens_imu",
        "ChassisIMU",
        500.0,
        540.0,
        &[("rate", n(100.0)), ("offset", v3(0.0, 0.0, 0.7))],
    );
    let lidar = b.add(
        "sens_lidar",
        "RoofLiDAR",
        680.0,
        540.0,
        &[
            ("rate", n(10.0)),
            ("h_samples", i(45)),
            ("v_channels", i(5)),
            ("hfov", n(60.0)),
            ("v_max", n(10.0)),
            ("v_min", n(-15.0)),
            ("max_dist", n(50.0)),
            ("store_raw", yes()),
            ("offset", v3(1.4, 0.0, 1.15)),
            ("yaw", n(0.0)),
            ("pitch", n(5.0)),
        ],
    );
    let cam = b.add(
        "sens_camera",
        "FrontCamera",
        860.0,
        540.0,
        &[
            ("rate", n(10.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(128)),
            ("height", i(96)),
            ("fov", n(60.0)),
            ("store_raw", yes()),
            ("offset", v3(1.5, 0.0, 1.05)),
            ("light", v3(2.0, -4.0, 14.0)),
        ],
    );
    let bucket_force = b.add(
        "sensor_contact",
        "BucketForce",
        1260.0,
        240.0,
        &[("rate", n(0.0))],
    );

    b.con(crowd_tx, "shaft", wheel_eq, "shaft");
    b.con(crowd_tx, "body", chassis, "frame");
    b.con(mot, "housing", chassis, "frame");
    b.con(track, "A", chassis, "frame");
    b.con(track, "B", terrain, "frame");
    b.con(boom_lift, "rotor", boom, "frame");
    b.con(boom_lift, "stator", chassis, "frame");
    b.con(curl, "rotor", bucket, "frame");
    b.con(curl, "stator", boom, "frame");
    b.con(imu, "body", chassis, "frame");
    b.con(lidar, "body", chassis, "frame");
    b.con(cam, "body", chassis, "frame");
    b.con(bucket_force, "body", bucket, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.multicore = MulticoreMode::Auto;
    s.collision_margin = 0.0;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 2.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    b.p
}

use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(b: &mut B, base_id: &str, id: &str, name: &str, app: MaterialAppearance) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = app.color;
        m.appearance = Some(app);
        b.p.materials.push(m);
    }
}

pub fn build() -> Project {
    let mut b = B::new("Sedan lane change", "After demo_VEH_paths: a sedan follows a double-lane-change path (Chrono's DoubleLaneChangePath: 4 m lateral offset, 13.5 m transitions, 11 m in the passing lane) with Chrono's path-follower driver (lateral PID + speed PI, gains 0.6 and 0.5 per m/s). Case 0 runs at 15 m/s (54 km/h, original default) and Case 1 runs a higher-speed evasive maneuver at 23 m/s (83 km/h). The sedan starts at the case target speed with its wheels rolling, standing on its tires from the first step (initial height 0.22 m). The path is 138 m long as given (50 m runs), the 10 s run covers about 150 m at 15 m/s (230 m at 23 m/s): the driver lengthens the final run automatically so the path never ends under the vehicle. Equipped with an ADAS perception suite mounted on the sedan chassis (forward camera, roof LiDAR, bumper radar, IMU at the CG, RTK GPS, and vehicle performance metrics) observing fixed non-colliding ISO 3888-2 lane-boundary cones along the double-lane-change corridor. Result (Case 0, 15 m/s): speed 14.7 to 15.2 m/s from 1 s on (it drops by 0.3 m/s in the lane changes), a lateral offset of +4.05 m (to the left) in the passing lane after an overshoot to 4.15 m, and back on the first lane (0.00 m) at the end. Checks (Case 0, 15 m/s): on the straight the tire loads add up to 16.46 kN (1.68 t) and the longitudinal tire force is below 100 N (no net drive force); the first lane change covers its 80 % of the 4 m offset (y from 0.4 m to 3.6 m) in x = 10.8 m, which is the 0.8 * 13.5 m of the transition (run: x from 51.4 to 62.5 m), at a peak yaw angle of 0.40 rad between the straight-line value atan(4 / 13.5) = 0.29 rad and the cosine-transition value atan(pi / 2 * 4 / 13.5) = 0.44 rad.");
    // Automotive PBR palette: metallic blue body, dark tinted glass, satin alloy wheels, vulcanized tires, dark asphalt track, orange/white ISO 3888-2 cones
    push_pbr_mat(
        &mut b,
        "al_6061_t6",
        "sedan_metallic_blue",
        "Metallic Cobalt-Blue Sedan Bodywork",
        MaterialAppearance { color: [34, 86, 168, 255], metallic: 0.78, roughness: 0.22, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "soda_lime_glass",
        "sedan_tinted_glass",
        "Dark Tinted Automotive Glazing",
        MaterialAppearance {
            color: [28, 36, 46, 195],
            metallic: 0.05,
            roughness: 0.06,
            opacity: 0.76,
            transmission: 0.45,
            ior: 1.52,
            ..Default::default()
        },
    );
    push_pbr_mat(
        &mut b,
        "al_6061_t6",
        "sedan_satin_alloy",
        "Satin Machined Alloy Wheels",
        MaterialAppearance { color: [192, 198, 206, 255], metallic: 0.90, roughness: 0.28, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "natural_rubber_mr",
        "sedan_vulcanized_tire",
        "Vulcanized Rubber Tire Compound",
        MaterialAppearance { color: [32, 34, 38, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "granite",
        "track_dark_asphalt",
        "Dark Test-Track Asphalt Surface",
        MaterialAppearance { color: [54, 58, 62, 255], metallic: 0.0, roughness: 0.90, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "safety_orange",
        "cone_hivis_orange",
        "High-Vis Safety-Orange ISO 3888-2 Cone",
        MaterialAppearance { color: [242, 92, 24, 255], metallic: 0.02, roughness: 0.44, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "abs",
        "cone_reflective_white",
        "Reflective White ISO 3888-2 Cone",
        MaterialAppearance { color: [238, 242, 246, 255], metallic: 0.04, roughness: 0.34, ..Default::default() },
    );

    let v = b.add("vehicle_wheeled", "Sedan", 360.0, 220.0, &[("model", ch("Sedan")), ("init_pos", v3(0.0, 0.0, 0.22)), ("init_speed", Value::Param("v_target".into()))]);
    if let Some(c) = b.p.comp_mut(v) {
        c.material = Some("sedan_metallic_blue".into());
    }
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Rigid box patch")), ("length", n(400.0)), ("width", n(50.0))]);
    if let Some(c) = b.p.comp_mut(t) {
        c.material = Some("track_dark_asphalt".into());
    }
    let d = b.add("vehicle_driver", "PathFollower", 360.0, 380.0, &[("type", ch("Path follower")), ("path", ch("Double lane change")), ("path_length", n(50.0)), ("offset", n(4.0)), ("speed", f(FnSpec::Const { v: 15.0 }))]);
    if let Some(c) = b.p.comp_mut(d) {
        c.fn_exprs.insert("speed.const.v".into(), "v_target".into());
    }
    let metrics = b.add("vehicle_metrics", "PerfMetrics", 520.0, 380.0, &[]);

    // ADAS perception rail attached to Sedan.chassis
    let cam = b.add(
        "sens_camera",
        "WindshieldCam",
        120.0,
        80.0,
        &[
            ("rate", n(5.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(96)),
            ("height", i(64)),
            ("fov", n(70.0)),
            ("store_raw", yes()),
            ("offset", v3(0.75, 0.0, 1.25)),
            ("light", v3(60.0, -20.0, 40.0)),
        ],
    );
    let lidar = b.add(
        "sens_lidar",
        "RoofLiDAR",
        240.0,
        80.0,
        &[
            ("rate", n(5.0)),
            ("h_samples", i(90)),
            ("v_channels", i(8)),
            ("hfov", n(120.0)),
            ("v_max", n(10.0)),
            ("v_min", n(-15.0)),
            ("max_dist", n(80.0)),
            ("store_raw", yes()),
            ("offset", v3(0.20, 0.0, 1.45)),
        ],
    );
    let radar = b.add(
        "sens_radar",
        "FrontRadar",
        360.0,
        80.0,
        &[
            ("rate", n(5.0)),
            ("h_samples", i(48)),
            ("v_samples", i(8)),
            ("hfov", n(45.0)),
            ("vfov", n(12.0)),
            ("max_dist", n(120.0)),
            ("store_raw", yes()),
            ("offset", v3(2.20, 0.0, 0.45)),
        ],
    );
    let imu = b.add("sens_imu", "ChassisIMU", 480.0, 80.0, &[("rate", n(50.0)), ("offset", v3(0.0, 0.0, 0.50))]);
    let gps = b.add("sens_gps", "RtkGps", 600.0, 80.0, &[("rate", n(10.0)), ("offset", v3(-0.30, 0.0, 1.45))]);

    // Lightweight fixed visual/ray-trace lane-boundary cones (collide = false so tire dynamics are untouched)
    for (idx, (cx, cy)) in [
        (30.0, -2.0),
        (30.0, 2.0),
        (48.0, -2.0),
        (48.0, 2.0),
        (64.0, 2.0),
        (64.0, 6.0),
        (74.0, 2.0),
        (74.0, 6.0),
        (90.0, -2.0),
        (90.0, 2.0),
        (120.0, -2.0),
        (120.0, 2.0),
    ]
    .iter()
    .enumerate()
    {
        let name = format!("LaneCone{}", idx + 1);
        let cone = b.add(
            "body",
            &name,
            740.0 + ((idx / 4) as f32) * 90.0,
            100.0 + ((idx % 4) as f32) * 70.0,
            &[
                ("fixed", yes()),
                ("collide", no()),
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(2.0)),
                ("pos", v3(*cx, *cy, 0.35)),
            ],
        );
        b.set_geom(cone, cone_asset(&name, [0.0, 0.0, -0.35], [0.0, 0.0, 0.35], 0.18, 0.05));
        if let Some(c) = b.p.comp_mut(cone) {
            c.material = Some(if idx % 2 == 0 { "cone_hivis_orange" } else { "cone_reflective_white" }.into());
        }
    }

    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    b.con(metrics, "vehicle", v, "systems");
    b.con(cam, "body", v, "chassis");
    b.con(lidar, "body", v, "chassis");
    b.con(radar, "body", v, "chassis");
    b.con(imu, "body", v, "chassis");
    b.con(gps, "body", v, "chassis");

    b.p.cases.cases = vec![
        Case { name: "15 m/s (54 km/h) ISO lane change".into(), active: true },
        Case { name: "23 m/s (83 km/h) high-speed evasive maneuver".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "v_target".into(),
        unit: "m/s".into(),
        description: "initial vehicle speed and path-follower target speed".into(),
        values: vec![15.0, 23.0],
    }];

    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}

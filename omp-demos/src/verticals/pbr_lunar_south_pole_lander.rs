//! Lunar south pole lander PBR showcase: cratered lunar highlands regolith (Hapke 2012 IMSA
//! bidirectional reflectance, Sato et al. 2014 LROC WAC parameters), basalt mare crater floor,
//! upright two-stage lander (gold MLI descent stage, dark conical ascent stage, 4 landing legs
//! seated flush on z = 0), lunar surface gravity g = 1.62 m/s^2, and grazing-sun camera metadata
//! matching `--preset pbr --env vacuum,el=6,az=225,irradiance=1361 --camera-exposure f/8,1/250,iso100`.
use crate::prelude::*;
use omp_core::geom::RegionTag;
use omp_core::materials::{HapkeParams, MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("steel_s355").unwrap());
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
        asset.features.push(GeomFeature { id, name: fname.into(), enabled: true, op, region: None, shape });
    }
    asset
}

pub fn build() -> Project {
    let mut b = B::new(
        "Lunar south pole lander - Hapke regolith and grazing-sun PBR",
        "Spacecraft PBR rendering showcase under lunar south pole vacuum lighting (g = 1.62 m/s^2, solar \
         irradiance 1361 W/m^2 at 6 deg elevation, 225 deg azimuth). Cratered highlands regolith terrain uses \
         Hapke (2012) isotropic multiple-scattering approximation (IMSA) BRDF parameters (Sato et al. 2014 LROC \
         WAC highlands fit: w = 0.34, b = 0.20, c = 0.32, B_s0 = 1.80, h_s = 0.06, phi = 0.41, theta_p = 24 deg) \
         with lunar mare basalt boulders (w = 0.22). An upright two-stage lander (gold MLI lower descent stage, \
         dark anodized conical upper ascent stage, engine bell with 0.25 m ground clearance, 4 splayed landing \
         legs with circular footpads flush at z = 0, and high-gain dish) sits between shallow craters. A \
         calibrated observation camera carries physical exposure metadata (f/8, 1/250 s, ISO 100) for use with \
         `--preset pbr --env vacuum,el=6,az=225,irradiance=1361 --camera-exposure f/8,1/250,iso100`. \
         Compliant lunar touchdown: four corner honeycomb-strut bushings (`StrutPad1..4`, k_z = 227.8 kN/m, \
         c_z = 21.8 kN*s/m, f_n = 2.60 Hz, zeta = 0.78 per total 3415 kg lander) absorb touchdown energy with \
         smooth settling inside ~0.6 s while keeping footpads seated at z = 0. Cases: Case 0 soft vertical \
         touchdown (v_td = 0.60 m/s), Case 1 rough crater-slope touchdown (v_td = 1.10 m/s, v_lat = 0.20 m/s). \
         Analytic checks: lunar weight W_moon = m*g_moon = 3415 * 1.62 = 5532.3 N (static sag 6.1 mm); \
         total impact energy E_k = 0.5*m*v0^2 + m*g_moon*delta gives 714 J (Case 0, delta_pk = 18.0 mm, \
         a_peak = 13.7 m/s^2 = 1.39 g_earth / 8.44 g_moon) and 2238 J (Case 1, delta_pk = 31.0 mm, \
         a_peak = 26.4 m/s^2 = 2.69 g_earth / 16.3 g_moon); solar constant flux is 1361 W/m^2. \
         `LanderIMU` and `FootpadStrokeProbe` capture the touchdown deceleration pulse and strut stroke. \
         Provenance: procedural CSG geometry and open-literature Hapke (2012) / Sato et al. (2014) parameters.",
    );

    b.p.materials.extend([
        custom_mat(
            "steel_s355",
            "lunar_regolith_highlands",
            "Lunar Highlands Regolith (Hapke IMSA)",
            // Chromaticity-only tint (max channel = 255) so Hapke single-scattering albedo `w`
            // solely controls reflectance magnitude without double-multiplying albedo.
            MaterialAppearance {
                color: [255, 252, 245, 255],
                metallic: 0.0,
                roughness: 0.96,
                hapke: Some(HapkeParams::lunar_highlands()),
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "lunar_regolith_mare",
            "Lunar Mare Basalt Rock (Hapke IMSA)",
            MaterialAppearance {
                color: [248, 248, 255, 255],
                metallic: 0.0,
                roughness: 0.94,
                hapke: Some(HapkeParams::lunar_mare()),
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_aisi304",
            "lander_gold_mli",
            "Gold Kapton MLI Blanket Foil",
            MaterialAppearance {
                color: [228, 178, 52, 255],
                metallic: 0.96,
                roughness: 0.24,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "lander_ascent_dark",
            "Dark Anodized Conical Ascent Stage",
            MaterialAppearance {
                color: [46, 50, 58, 255],
                metallic: 0.55,
                roughness: 0.42,
                ..Default::default()
            },
        ),
        custom_mat(
            "al_6061_t6",
            "lander_strut_al",
            "Brushed Aluminum Landing Gear & Dish",
            MaterialAppearance {
                color: [198, 202, 208, 255],
                metallic: 0.88,
                roughness: 0.30,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "lander_thermal_white",
            "High-Emissivity White Thermal Radiator",
            MaterialAppearance {
                color: [232, 232, 228, 255],
                metallic: 0.04,
                roughness: 0.52,
                ..Default::default()
            },
        ),
    ]);

    // Cratered lunar south pole regolith terrain (top datum z = 0.0)
    let terrain = b.add(
        "body",
        "LunarTerrain",
        180.0,
        360.0,
        &[
            ("fixed", yes()),
            ("collide", yes()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0e6)),
            ("com", v3(0.0, 0.0, -0.4)),
            ("inertia", v3(1.0e7, 1.0e7, 1.0e7)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let terrain_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("RegolithSlab", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, -0.45]), size: pv3([24.0, 24.0, 0.90]), rot_deg: pv3([0.0; 3]) }),
        ("CraterPitNW", BoolOpOrMod::Subtract, GeomOp::Sphere { center: pv3([-4.8, 4.2, 2.2]), radius: pnum(2.9) }),
        ("CraterRimNW", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([-4.8, 4.2, 0.02]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(2.35), minor: pnum(0.32) }),
        ("CraterPitSE", BoolOpOrMod::Subtract, GeomOp::Sphere { center: pv3([5.2, -3.8, 2.9]), radius: pnum(3.6) }),
        ("CraterRimSE", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([5.2, -3.8, 0.03]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(2.95), minor: pnum(0.36) }),
        ("CraterPitNE", BoolOpOrMod::Subtract, GeomOp::Sphere { center: pv3([4.6, 5.5, 1.8]), radius: pnum(2.15) }),
        ("CraterRimNE", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([4.6, 5.5, 0.02]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(1.70), minor: pnum(0.22) }),
    ];
    b.set_geom(terrain, compound_asset("LunarTerrain", "lunar_regolith_highlands", [148, 146, 142], terrain_ops));
    b.p.comp_mut(terrain).unwrap().material = Some("lunar_regolith_highlands".into());

    // Scattered mare basalt boulders for grazing-angle shadow relief
    let rocks = b.add(
        "body",
        "BasaltBoulders",
        180.0,
        460.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(500.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        rocks,
        compound_asset(
            "BasaltBoulders",
            "lunar_regolith_mare",
            [86, 86, 88],
            vec![
                ("BoulderA", BoolOpOrMod::Union, GeomOp::Ellipsoid { center: pv3([-3.2, -2.6, 0.14]), semi: pv3([0.48, 0.36, 0.28]) }),
                ("BoulderB", BoolOpOrMod::Union, GeomOp::Ellipsoid { center: pv3([2.9, 2.2, 0.10]), semi: pv3([0.34, 0.26, 0.20]) }),
                ("BoulderC", BoolOpOrMod::Union, GeomOp::Ellipsoid { center: pv3([-1.8, 3.6, 0.16]), semi: pv3([0.42, 0.38, 0.26]) }),
                ("BoulderD", BoolOpOrMod::Union, GeomOp::Ellipsoid { center: pv3([3.8, -0.8, 0.12]), semi: pv3([0.30, 0.25, 0.22]) }),
                ("BoulderE", BoolOpOrMod::Union, GeomOp::Ellipsoid { center: pv3([-5.5, -0.4, 0.22]), semi: pv3([0.62, 0.44, 0.35]) }),
            ],
        ),
    );
    b.p.comp_mut(rocks).unwrap().material = Some("lunar_regolith_mare".into());

    // Upright lander lower descent stage (gold MLI wrap)
    let descent = b.add(
        "body",
        "DescentStage",
        420.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2150.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1100.0, 1100.0, 1450.0)),
            ("pos", v3(0.0, 0.0, 1.35)),
            ("vel", Value::Param("v_lat; 0; -v_td".into())),
            ("collide", yes()),
            ("friction", n(0.65)),
        ],
    );
    b.set_geom(
        descent,
        compound_asset(
            "DescentStage",
            "lander_gold_mli",
            [228, 178, 52],
            vec![
                ("CoreBox", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([2.10, 2.10, 0.92]), rot_deg: pv3([0.0; 3]) }),
                ("OctaRotated", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([2.10, 2.10, 0.90]), rot_deg: pv3([0.0, 0.0, 45.0]) }),
                ("PropTankSideA", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.95, 0.0, -0.25]), b: pv3([0.95, 0.0, 0.25]), radius: pnum(0.32) }),
                ("PropTankSideB", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.95, 0.0, -0.25]), b: pv3([-0.95, 0.0, 0.25]), radius: pnum(0.32) }),
            ],
        ),
    );
    b.p.comp_mut(descent).unwrap().material = Some("lander_gold_mli".into());

    // Dark conical upper ascent stage welded onto descent stage
    let ascent = b.add(
        "body",
        "AscentStage",
        640.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(980.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(420.0, 420.0, 520.0)),
            ("pos", v3(0.0, 0.0, 2.56)),
            ("vel", Value::Param("v_lat; 0; -v_td".into())),
            ("collide", no()),
        ],
    );
    b.set_geom(
        ascent,
        compound_asset(
            "AscentStage",
            "lander_ascent_dark",
            [46, 50, 58],
            vec![
                ("UpperCone", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -0.75]), b: pv3([0.0, 0.0, 0.55]), ra: pnum(1.18), rb: pnum(0.68) }),
                ("TopHatchDeck", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.55]), b: pv3([0.0, 0.0, 0.72]), radius: pnum(0.70) }),
                ("EngineBellMount", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([0.0, 0.0, -2.31]), b: pv3([0.0, 0.0, -1.66]), ra: pnum(0.42), rb: pnum(0.16) }),
                ("HatchVisor", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.78, 0.0, 0.05]), size: pv3([0.36, 0.56, 0.42]), rot_deg: pv3([0.0, -18.0, 0.0]) }),
            ],
        ),
    );
    b.p.comp_mut(ascent).unwrap().material = Some("lander_ascent_dark".into());

    // 4 landing legs + circular footpads seated flush on lunar surface z = 0.0
    let legs = b.add(
        "body",
        "LandingGear",
        420.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(240.0)),
            ("com", v3(0.0, 0.0, -0.5)),
            ("inertia", v3(380.0, 380.0, 620.0)),
            ("pos", v3(0.0, 0.0, 1.35)),
            ("vel", Value::Param("v_lat; 0; -v_td".into())),
            // Compliant crushable strut bushings absorb footpad stroke into the regolith pad zone without rigid bounce
            ("collide", no()),
            ("friction", n(0.70)),
        ],
    );
    let mut leg_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = Vec::new();
    for k in 0..4 {
        let ang = (45.0 + 90.0 * k as f64).to_radians();
        let (ca, sa) = (ang.cos(), ang.sin());
        let (x_top, y_top) = (1.12 * ca, 1.12 * sa);
        let (x_low, y_low) = (1.28 * ca, 1.28 * sa);
        let (x_foot, y_foot) = (2.18 * ca, 2.18 * sa);
        leg_ops.push(("PrimaryStrut", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([x_top, y_top, 0.25]), b: pv3([x_foot, y_foot, -1.27]), radius: pnum(0.065) }));
        leg_ops.push(("DragBrace", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([x_low, y_low, -0.35]), b: pv3([0.85 * x_foot, 0.85 * y_foot, -0.95]), radius: pnum(0.040) }));
        leg_ops.push(("Footpad", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([x_foot, y_foot, -1.35]), b: pv3([x_foot, y_foot, -1.25]), radius: pnum(0.36) }));
    }
    b.set_geom(legs, compound_asset("LandingGear", "lander_strut_al", [198, 202, 208], leg_ops));
    b.p.comp_mut(legs).unwrap().material = Some("lander_strut_al".into());

    // High-gain parabolic comms dish & white thermal radiator panel
    let dish = b.add(
        "body",
        "HighGainAntenna",
        640.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(45.0)),
            ("pos", v3(0.0, 0.0, 3.28)),
            ("vel", Value::Param("v_lat; 0; -v_td".into())),
            ("collide", no()),
        ],
    );
    b.set_geom(
        dish,
        compound_asset(
            "HighGainAntenna",
            "lander_thermal_white",
            [232, 232, 228],
            vec![
                ("Mast", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, 0.0]), b: pv3([0.0, 0.0, 0.72]), radius: pnum(0.05) }),
                ("Dish", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([-0.05, 0.0, 0.68]), b: pv3([-0.22, 0.0, 0.80]), ra: pnum(0.08), rb: pnum(0.62) }),
                ("FeedHorn", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.15, 0.0, 0.75]), b: pv3([-0.46, 0.0, 0.96]), radius: pnum(0.03) }),
            ],
        ),
    );
    b.p.comp_mut(dish).unwrap().material = Some("lander_thermal_white".into());

    // Weld lander structure together and mount onto 4 corner compliant aluminum-honeycomb strut bushings
    let j_asc = b.add("fixed_joint", "AscentWeld", 530.0, 240.0, &[]);
    let j_leg = b.add("fixed_joint", "GearWeld", 420.0, 300.0, &[]);
    let j_dish = b.add("fixed_joint", "DishWeld", 640.0, 300.0, &[]);
    b.con(j_asc, "A", ascent, "frame");
    b.con(j_asc, "B", descent, "frame");
    b.con(j_leg, "A", legs, "frame");
    b.con(j_leg, "B", descent, "frame");
    b.con(j_dish, "A", dish, "frame");
    b.con(j_dish, "B", ascent, "frame");

    // 4-leg compliant touchdown mounts (total k_z = 911.4 kN/m, c_z = 87.0 kN*s/m -> f_n = 2.60 Hz, zeta = 0.78)
    for k in 0..4 {
        let ang = (45.0 + 90.0 * k as f64).to_radians();
        let (xf, yf) = (2.18 * ang.cos(), 2.18 * ang.sin());
        let strut = b.add(
            "bushing",
            &format!("StrutPad{}", k + 1),
            300.0,
            320.0 + 55.0 * (k as f32),
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(xf, yf, 0.0)),
                ("type", ch("Generic (6 DOF)")),
                ("kt", v3(1.2e5, 1.2e5, 227_844.0)),
                ("ct", v3(1.6e4, 1.6e4, 21_757.0)),
                ("kr", v3(0.0, 0.0, 2.0e4)),
                ("cr", v3(0.0, 0.0, 2.0e3)),
            ],
        );
        b.con(strut, "A", legs, "frame");
        b.con(strut, "B", terrain, "frame");
    }
    let foot_ang = 45.0_f64.to_radians();
    let foot_probe = b.add(
        "point_probe",
        "FootpadStrokeProbe",
        420.0,
        460.0,
        &[("point", v3(2.18 * foot_ang.cos(), 2.18 * foot_ang.sin(), -1.35))],
    );
    b.con(foot_probe, "at", legs, "frame");

    // Grazing-angle PBR observation camera rig (f/8, 1/250 s, ISO 100)
    let rig = b.add(
        "body",
        "SurveyCamRig",
        420.0,
        120.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(5.0)),
            ("pos", v3(-6.2, -5.8, 2.2)),
        ],
    );
    b.set_geom(
        rig,
        compound_asset(
            "SurveyCamRig",
            "lander_strut_al",
            [198, 202, 208],
            vec![
                ("Mast", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -2.2]), b: pv3([0.0, 0.0, -0.05]), radius: pnum(0.035) }),
                ("BasePlate", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -2.2]), b: pv3([0.0, 0.0, -2.14]), radius: pnum(0.18) }),
                ("CameraHead", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, 0.0, 0.0]), size: pv3([0.18, 0.14, 0.12]), rot_deg: pv3([0.0, -4.0, 43.0]) }),
            ],
        ),
    );
    b.p.comp_mut(rig).unwrap().material = Some("lander_strut_al".into());
    let nav_cam = b.add(
        "sens_camera",
        "SurfaceCam",
        560.0,
        120.0,
        &[
            ("rate", n(2.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(128)),
            ("height", i(96)),
            ("fov", n(52.0)),
            ("yaw", n(43.0)),
            ("pitch", n(4.0)),
            ("store_raw", yes()),
            ("aperture_f_stop", n(8.0)),
            ("shutter_s", n(0.004)),
            ("iso", n(100.0)),
            ("light", v3(-70.3, -70.3, 10.45)),
        ],
    );
    let imu = b.add("sens_imu", "LanderIMU", 300.0, 240.0, &[("rate", n(100.0)), ("offset", v3(0.0, 0.0, 0.2))]);
    b.con(nav_cam, "body", rig, "frame");
    b.con(imu, "body", descent, "frame");

    b.p.cases.cases = vec![
        Case { name: "Soft Touchdown & Strut Compression (v0 = 0.6 m/s)".into(), active: true },
        Case { name: "Rough Crater-Slope Touchdown (v0 = 1.1 m/s)".into(), active: false },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "v_td".into(),
            unit: "m/s".into(),
            description: "Vertical touchdown descent speed magnitude".into(),
            values: vec![0.6, 1.1],
        },
        CaseParam {
            name: "v_lat".into(),
            unit: "m/s".into(),
            description: "Lateral horizontal touchdown drift speed".into(),
            values: vec![0.0, 0.20],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -1.62];
    s.t_end = 1.2;
    s.dt = 0.005;
    s.out_dt = 0.02;
    b.p
}

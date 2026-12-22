//! Automotive LiDAR / optical telescope mount thermo-elastic STOP athermalization benchmark.
use crate::prelude::*;
use omp_core::geom::{ExtrudeTarget, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("al_6061_t6").unwrap());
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

/// Thermo-elastic LiDAR / telescope optical barrel metering segment (`100 x 32 x 32 mm`,
/// `Hexa 8` thermo-elastic multiphysics elements, 4 layers across thickness) undergoing asymmetric
/// solar/laser bezel heating (`28 kW/m^2`), front optical-cell ambient convection (`h = 25 W/(m^2*K)`
/// to `328.15 K`), lower-shell ambient convection (`h = 8 W/(m^2*K)` to `303.15 K`), and cold rear
/// flange clamping (`293.15 K` at `x = 0`) over a `120 s` thermal soak.
///
/// Cases compare passive barrel materials for Structural-Thermal-Optical Performance (STOP)
/// athermalization:
/// - **Case 0 (`Aluminum 6061-T6`)**: `E = 68.9 GPa`, `k = 167 W/(m*K)`, `alpha = 23.1e-6 1/K` ->
///   strong axial thermal defocus (`dx ≈ alpha * dT_mean * L ~ 25–45 um`) and asymmetric vertical
///   sag driving wavefront error (`WFE > 0.05 waves`, Strehl drop) that requires active refocusing
///   in [`omp_core::optics::fe_bridge`].
/// - **Case 1 (`Invar-36 athermalized`)**: `E = 141 GPa`, `k = 10.5 W/(m*K)`, `alpha = 1.2e-6 1/K`
///   (~19x lower CTE) -> axial despace and thermo-elastic bending sag drop by an order of magnitude,
///   preserving optical focus passively without refocus actuation.
pub fn build() -> Project {
    let mut b = B::new(
        "LiDAR optical barrel - thermo-elastic STOP athermalization (Al 6061-T6 vs Invar-36)",
        "Thermo-elastic Structural-Thermal-Optical Performance (STOP) study of a 100 x 32 x 32 mm LiDAR / \
telescope optical metering barrel (Hexa 8 thermo-elastic multiphysics, 8 mm mesh giving 4 elements across \
thickness, T0 = 293.15 K, no gravity). The rear flange (x = 0) is structurally clamped and held at a cold \
mount temperature of 293.15 K while asymmetric solar/laser absorption (28 kW/m^2) heats the upper bezel (+z), \
hot ambient air (h = 25 W/(m^2*K), T_inf = 328.15 K) convects over the front optical cell (x = 0.10 m), \
and cooler housing air (h = 8 W/(m^2*K), T_inf = 303.15 K) cools the lower shell (-z) over a 120 s thermal \
soak (L-stable implicit Euler, dt = 4 s). Four optical-aperture probes record front lens-seat axial despace, \
upper bezel-rim differential tilt, barrel mid-plane sag, and near-mount rear mirror-seat drift. Cases compare \
an Aluminum 6061-T6 barrel (alpha = 23.1 ppm/K, k = 167 W/(m*K)) against a passively athermalized Invar-36 \
barrel (alpha = 1.2 ppm/K, k = 10.5 W/(m*K)). Analytic check: axial defocus scales as dx ~ alpha * dT_avg * L \
and bending tilt as dtheta ~ alpha * (dT_top - dT_bot) * L / H; switching from Al 6061-T6 to Invar-36 cuts \
axial despace by > 10x (~30–40 um down to ~2–3 um) while coupled Sellmeier dn/dT raytracing, Zernike WFE, \
and 2D FFT MTF recovery are evaluated via omp_core::optics::fe_bridge on OpticalBarrel. Coupling notes: the \
OpticalBarrel is the only thermo-elastic part; the ObjectiveLens is carried by it at the front lens seat (no guide to \
the bench, so the barrel is free to sag and tilt), the Invar DatumCage and the gold PrimaryMirrorCell are fixed to the \
bench as visual references and are not coupled to the barrel. The STOP raytrace (wavefront, Strehl, MTF) uses the \
built-in LiDAR objective prescription, displaced by the FE axial despace, sag and temperature of the barrel; it does \
not trace the modelled lens geometry.",
    );

    // Authentic optical instrument PBR materials (anodized baffle, N-BK7 glass, gold mirror, Invar-36 datum cage)
    b.p.materials.extend([
        custom_mat(
            "al_6061_t6",
            "optical_baffle_black",
            "Matte-Black Anodized Optical Baffle Barrel",
            MaterialAppearance {
                color: [34, 38, 44, 255],
                metallic: 0.75,
                roughness: 0.42,
                ..Default::default()
            },
        ),
        custom_mat(
            "nbk7",
            "nbk7_optical_lens",
            "N-BK7 Optical Glass Objective Singlet",
            MaterialAppearance {
                color: [190, 225, 255, 160],
                metallic: 0.02,
                roughness: 0.04,
                opacity: 0.62,
                transmission: 0.88,
                ior: 1.517,
                ..Default::default()
            },
        ),
        custom_mat(
            "al_6061_t6",
            "optical_gold_mirror",
            "Gold-Coated Primary Mirror Cell",
            MaterialAppearance {
                color: [230, 184, 58, 255],
                metallic: 0.95,
                roughness: 0.12,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_aisi304",
            "invar_metering_silver",
            "Satin Silver Invar-36 Datum Cage",
            MaterialAppearance {
                color: [204, 212, 220, 255],
                metallic: 0.88,
                roughness: 0.24,
                ..Default::default()
            },
        ),
    ]);

    let barrel = b.add(
        "fe_solid",
        "OpticalBarrel",
        380.0,
        220.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", Value::Param("E_barrel".into())),
            ("nu", Value::Param("nu_barrel".into())),
            ("rho", Value::Param("rho_barrel".into())),
            ("k", Value::Param("k_barrel".into())),
            ("cp", Value::Param("cp_barrel".into())),
            ("alpha", Value::Param("alpha_barrel".into())),
            ("T0", n(293.15)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let mut barrel_asset = solid_box_asset(
        [0.0, 0.0, 0.0],
        [0.10, 0.032, 0.032],
        vec![
            plane_iface("rear_mount", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("front_cell", [0.10, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("top_bezel", [0.0, 0.0, 0.032], [0.0, 0.0, 1.0]),
            plane_iface("bottom_shell", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            near_iface("front_lens_seat", [0.10, 0.016, 0.016]),
            near_iface("front_bezel_rim", [0.10, 0.016, 0.032]),
            near_iface("barrel_mid", [0.05, 0.016, 0.016]),
            near_iface("rear_mirror_seat", [0.016, 0.016, 0.016]),
        ],
        0.008,
    );
    barrel_asset.regions.push(RegionTag {
        name: "optical_baffle_black".into(),
        color: Some([34, 38, 44]),
        note: String::new(),
    });
    b.set_geom_mesh(barrel, barrel_asset, ElemShape::Hex8, 0.008, 0.008, 1.3);
    b.p.comp_mut(barrel).unwrap().material = Some("optical_baffle_black".into());

    // Connected optical elements framing the live thermo-elastic OpticalBarrel:
    let bench = b.add("ground", "OpticalBench", 20.0, 220.0, &[]);

    // 1) Revolved plano-convex N-BK7 objective singlet lens carried by the barrel at front_lens_seat
    let lens_xr: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [0.0, 0.014],
        [0.0022, 0.014],
        [0.0038, 0.011],
        [0.0052, 0.007],
        [0.0059, 0.003],
        [0.0061, 0.0],
    ];
    let obj_lens = b.add(
        "body",
        "ObjectiveLens",
        660.0,
        40.0,
        &[
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.015)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1e-6, 1e-6, 1e-6)),
            ("pos", v3(0.102, 0.016, 0.016)),
        ],
    );
    b.set_geom(
        obj_lens,
        compound_asset(
            "ObjectiveLens",
            "nbk7_optical_lens",
            [190, 225, 255],
            vec![
                (
                    "PlanoConvexSinglet",
                    BoolOpOrMod::Union,
                    GeomOp::Revolve2D {
                        profile: Box::new(ExtrudeTarget::Inline {
                            features: vec![GeomFeature {
                                id: 1,
                                name: "LensProfile".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::Polygon { pts: lens_xr.iter().map(|&p| pv2(p)).collect() },
                            }],
                        }),
                        origin: pv3([0.0, 0.0, 0.0]),
                        rot_deg: pv3([0.0, 0.0, 0.0]),
                        axis_origin: pv3([0.0, 0.0, 0.0]),
                        axis_dir: pv3([1.0, 0.0, 0.0]),
                        angle_deg: pnum(360.0),
                    },
                ),
                (
                    "LensRetainerRing",
                    BoolOpOrMod::Union,
                    GeomOp::Torus {
                        center: pv3([0.001, 0.0, 0.0]),
                        axis: pv3([1.0, 0.0, 0.0]),
                        major: pnum(0.0155),
                        minor: pnum(0.0020),
                    },
                ),
            ],
        ),
    );
    b.p.comp_mut(obj_lens).unwrap().material = Some("nbk7_optical_lens".into());
    // The lens rides on the barrel only: one node attachment at front_lens_seat. No guide to the bench, so the
    // barrel stays free to sag and tilt under the asymmetric heating the probes measure.
    b.con(obj_lens, "frame", barrel, "front_lens_seat");

    // 2) Gold-coated primary mirror cell & kinematic mount welded to OpticalBench behind rear flange (x = -0.008 m)
    let mirror_xr: Vec<[f64; 2]> = vec![
        [-0.006, 0.0],
        [-0.006, 0.022],
        [0.005, 0.022],
        [0.005, 0.018],
        [0.0025, 0.012],
        [0.0012, 0.005],
        [0.0008, 0.0],
    ];
    let mirror_cell = b.add(
        "body",
        "PrimaryMirrorCell",
        120.0,
        40.0,
        &[
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.08)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(5e-6, 5e-6, 5e-6)),
            ("pos", v3(-0.008, 0.016, 0.016)),
        ],
    );
    b.set_geom(
        mirror_cell,
        compound_asset(
            "PrimaryMirrorCell",
            "optical_gold_mirror",
            [230, 184, 58],
            vec![
                (
                    "ConcaveMirrorDisk",
                    BoolOpOrMod::Union,
                    GeomOp::Revolve2D {
                        profile: Box::new(ExtrudeTarget::Inline {
                            features: vec![GeomFeature {
                                id: 1,
                                name: "MirrorProfile".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::Polygon { pts: mirror_xr.iter().map(|&p| pv2(p)).collect() },
                            }],
                        }),
                        origin: pv3([0.0, 0.0, 0.0]),
                        rot_deg: pv3([0.0, 0.0, 0.0]),
                        axis_origin: pv3([0.0, 0.0, 0.0]),
                        axis_dir: pv3([1.0, 0.0, 0.0]),
                        angle_deg: pnum(360.0),
                    },
                ),
                ("MirrorBezelRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.003, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.021), minor: pnum(0.003) }),
                ("RearKinematicHub", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.014, 0.0, 0.0]), b: pv3([-0.005, 0.0, 0.0]), radius: pnum(0.012) }),
            ],
        ),
    );
    b.p.comp_mut(mirror_cell).unwrap().material = Some("optical_gold_mirror".into());
    let mirror_weld = b.add("fixed_joint", "MirrorBenchMount", 20.0, 40.0, &[]);
    b.con(mirror_weld, "A", mirror_cell, "frame");
    b.con(mirror_weld, "B", bench, "frame");

    // 3) Satin-silver Invar-36 datum cage fixed to the bench: a visual reference frame around the barrel (clearance
    //    R >= 25.0 mm > 22.63 mm barrel diagonal). It is not coupled to the barrel and adds no athermalization.
    let metering = b.add(
        "body",
        "DatumCage",
        120.0,
        380.0,
        &[
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.25)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2e-4, 2e-4, 2e-4)),
            ("pos", v3(0.05, 0.016, 0.016)),
        ],
    );
    b.set_geom(
        metering,
        compound_asset(
            "DatumCage",
            "invar_metering_silver",
            [204, 212, 220],
            vec![
                ("FrontLensBezel", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.048, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.028), minor: pnum(0.0028) }),
                ("MidBaffleRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.028), minor: pnum(0.0025) }),
                ("RearMountFlange", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([-0.050, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.029), minor: pnum(0.0035) }),
                ("MeteringStrutPP", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.050, 0.0205, 0.0205]), b: pv3([0.048, 0.0205, 0.0205]), radius: pnum(0.0022) }),
                ("MeteringStrutPN", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.050, 0.0205, -0.0205]), b: pv3([0.048, 0.0205, -0.0205]), radius: pnum(0.0022) }),
                ("MeteringStrutNP", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.050, -0.0205, 0.0205]), b: pv3([0.048, -0.0205, 0.0205]), radius: pnum(0.0022) }),
                ("MeteringStrutNN", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.050, -0.0205, -0.0205]), b: pv3([0.048, -0.0205, -0.0205]), radius: pnum(0.0022) }),
            ],
        ),
    );
    b.p.comp_mut(metering).unwrap().material = Some("invar_metering_silver".into());
    let truss_weld = b.add("fixed_joint", "DatumCageMount", 20.0, 380.0, &[]);
    b.con(truss_weld, "A", metering, "frame");
    b.con(truss_weld, "B", bench, "frame");

    // Structural clamp + cold-mount temperature on rear flange (left)
    b.fix(barrel, "rear_mount", 120.0, 140.0);
    let mount_t = b.add("temperature_bc", "RearFlangeTemp", 120.0, 260.0, &[("T", fc(293.15))]);
    b.con(mount_t, "surface", barrel, "rear_mount");

    // Thermal loads: solar bezel heating (top) + ambient convection (bottom & front cell)
    let solar = b.add("heat_flux_bc", "SolarAbsorbedFlux", 300.0, 50.0, &[("q", fc(28_000.0))]);
    b.con(solar, "surface", barrel, "top_bezel");

    let lower_conv = b.add(
        "convection_bc",
        "LowerShellConv",
        300.0,
        390.0,
        &[("h", n(8.0)), ("Tinf", fc(303.15))],
    );
    b.con(lower_conv, "surface", barrel, "bottom_shell");

    let hot_air = b.add(
        "convection_bc",
        "HotAmbientCell",
        500.0,
        50.0,
        &[("h", n(25.0)), ("Tinf", fc(328.15))],
    );
    b.con(hot_air, "surface", barrel, "front_cell");

    // Optical-aperture displacement probes (right)
    let front_lens = b.add("point_probe", "FrontLensSeat", 660.0, 120.0, &[]);
    b.con(front_lens, "at", barrel, "front_lens_seat");

    let bezel_rim = b.add("point_probe", "FrontBezelRim", 660.0, 200.0, &[]);
    b.con(bezel_rim, "at", barrel, "front_bezel_rim");

    let mid_probe = b.add("point_probe", "BarrelMidPlane", 660.0, 280.0, &[]);
    b.con(mid_probe, "at", barrel, "barrel_mid");

    let rear_mirror = b.add("point_probe", "RearMirrorSeat", 660.0, 360.0, &[]);
    b.con(rear_mirror, "at", barrel, "rear_mirror_seat");

    b.note(
        380.0,
        460.0,
        "STOP athermalization: Al 6061-T6 (23.1 ppm/K) axial despace & bezel tilt vs Invar-36 (1.2 ppm/K).",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Al 6061-T6 barrel (23.1 ppm/K)".into(),
            active: true,
        },
        Case {
            name: "Invar-36 athermalized barrel (1.2 ppm/K)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "E_barrel".into(),
            unit: "Pa".into(),
            description: "barrel Young's modulus".into(),
            values: vec![68.9e9, 141.0e9],
        },
        CaseParam {
            name: "nu_barrel".into(),
            unit: "-".into(),
            description: "barrel Poisson's ratio".into(),
            values: vec![0.33, 0.29],
        },
        CaseParam {
            name: "rho_barrel".into(),
            unit: "kg/m³".into(),
            description: "barrel density".into(),
            values: vec![2700.0, 8050.0],
        },
        CaseParam {
            name: "k_barrel".into(),
            unit: "W/(m·K)".into(),
            description: "barrel thermal conductivity".into(),
            values: vec![167.0, 10.5],
        },
        CaseParam {
            name: "cp_barrel".into(),
            unit: "J/(kg·K)".into(),
            description: "barrel specific heat capacity".into(),
            values: vec![896.0, 515.0],
        },
        CaseParam {
            name: "alpha_barrel".into(),
            unit: "1/K".into(),
            description: "barrel coefficient of thermal expansion".into(),
            values: vec![23.1e-6, 1.2e-6],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 120.0;
    s.dt = 4.0;
    s.out_dt = 8.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

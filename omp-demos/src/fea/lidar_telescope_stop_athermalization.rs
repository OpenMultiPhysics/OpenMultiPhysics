//! Automotive LiDAR / optical telescope barrel thermo-elastic STOP athermalization benchmark.
use crate::prelude::*;
use omp_core::fe::{Plane, meshops::MeshExt, meshops::SweepSpec, sweep::SweepPath};
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::MaterialAppearance;

/// Thermo-elastic LiDAR / telescope objective barrel: a tube of 32 mm outer and 24 mm bore diameter, 100 mm long,
/// swept into 800 `Hexa 8` thermo-elastic multiphysics elements (32 around x 25 along), clamped and held at
/// `293.15 K` at its rear flange (`x = 0`). Electronics around the barrel put `2 kW/m^2` (20 W) into its outer
/// surface; hot air (`h = 25 W/(m^2*K)`, `328.15 K`) acts on the front face and cooler air (`h = 8 W/(m^2*K)`,
/// `303.15 K`) on the lower sector of the shell, over a `120 s` soak.
///
/// Cases compare barrel materials for Structural-Thermal-Optical Performance (STOP):
/// - **Case 0 (`Aluminum 6061-T6`)**: `E = 68.9 GPa`, `k = 167 W/(m*K)`, `alpha = 23.1e-6 1/K`.
/// - **Case 1 (`Invar-36`)**: `E = 141 GPa`, `k = 10.5 W/(m*K)`, `alpha = 1.2e-6 1/K`.
pub fn build() -> Project {
    let mut b = B::new(
        "LiDAR optical barrel - thermo-elastic STOP athermalization (Al 6061-T6 vs Invar-36)",
        "Does an aluminium LiDAR objective barrel hold focus while the electronics around it warm it up, or does it \
need Invar? A 100 mm barrel tube (32 mm outer, 24 mm bore, 800 thermo-elastic Hexa 8 elements) is clamped to a \
293.15 K mount at its rear flange; 20 W (2 kW/m^2) enter its outer surface, 328.15 K air acts on the front face \
(h = 25 W/(m^2*K)) and 303.15 K air on the lower shell (h = 8 W/(m^2*K)) for 120 s (implicit Euler, dt = 4 s). The \
optics result of OpticalBarrel gives axial despace, focal shift, wavefront error, Strehl ratio and MTF, with the \
image plane left in place (deformed) and moved to best focus (athermalized here means this active refocus). \
Aluminum 6061-T6 (23.1 ppm/K): despace 23 um, focal shift 20 um, wavefront error 0.17 waves rms (Strehl 0.28), \
0.009 waves after refocus. Invar-36 (1.2 ppm/K): despace 1.8 um, 0.003 waves (Strehl 0.9997) with no actuator. \
Hand check: despace = alpha * integral of the section mean temperature rise along the barrel, about 23.1e-6 x \
10 K x 0.1 m = 23 um for aluminium. The optics are not traced through the modelled lens: a built-in prescription \
(plano-convex hyperbolic N-BK7 singlet, 12 mm clear radius, 60 mm back focal length, 632.8 nm) is displaced by \
the front-face motion of the barrel and heated to its mean temperature. The lens and the rear cell are visual \
bodies and load nothing.",
    );

    // Authentic optical instrument PBR materials (anodized baffle, N-BK7 glass, gold rear cell)
    b.add_pbr_material(
        "al_6061_t6",
        "optical_baffle_black",
        "Matte-Black Anodized Optical Baffle Barrel",
        MaterialAppearance {
            color: [34, 38, 44, 255],
            metallic: 0.75,
            roughness: 0.42,
            ..Default::default()
        },
    );
    b.add_pbr_material(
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
    );
    b.add_pbr_material(
        "al_6061_t6",
        "optical_gold_mirror",
        "Gold-Coated Primary Mirror Cell",
        MaterialAppearance {
            color: [230, 184, 58, 255],
            metallic: 0.95,
            roughness: 0.12,
            ..Default::default()
        },
    );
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
    // Wall cross-section (r = 12..16 mm along x = 0..100 mm), revolved about the optical axis into the hexahedra
    let section = b.add_geom(GeometryAsset {
        name: "BarrelWallSection".into(),
        dim: GeomDim::D2,
        plane: Plane { origin: [0.0, 0.016, 0.016], rot: [0.0; 3] },
        features: vec![geom_union(GeomOp::Rect {
            center: pv2([0.05, 0.014]),
            size: pv2([0.10, 0.004]),
            angle_deg: pnum(0.0),
        })],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Quad4,
            size: 0.004,
            min_size: 0.002,
            growth: 1.3,
            auto_refine: false,
            ..Default::default()
        }),
        ..Default::default()
    });
    let axis = |x: f64| pv3([x, 0.016, 0.016]);
    let mut barrel_asset = compound_asset(
        "OpticalBarrel",
        "optical_baffle_black",
        [34, 38, 44],
        vec![
            ("Barrel tube", BoolOpOrMod::Union, GeomOp::Cylinder { a: axis(0.0), b: axis(0.10), radius: pnum(0.016) }),
            (
                "Optical bore",
                BoolOpOrMod::Subtract,
                GeomOp::Cylinder { a: axis(-0.002), b: axis(0.102), radius: pnum(0.012) },
            ),
        ],
    );
    barrel_asset.interfaces = vec![
        plane_iface("rear_mount", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        plane_iface("front_cell", [0.10, 0.0, 0.0], [1.0, 0.0, 0.0]),
        geom_iface(
            "outer_shell",
            GeomEntityKind::Face,
            GeomSelector::Tangent { seed: [0.05, 0.016, 0.032], angle_deg: 20.0 },
        ),
        box_iface("bottom_shell", [-0.001, -0.001, -0.001], [0.101, 0.033, 0.0035]),
        near_iface("front_lens_seat", [0.10, 0.004, 0.016]),
        near_iface("front_probe", [0.10, 0.028, 0.016]),
        near_iface("front_bezel_rim", [0.10, 0.016, 0.032]),
        near_iface("barrel_mid", [0.05, 0.0, 0.016]),
        near_iface("rear_mirror_seat", [0.016, 0.004, 0.016]),
    ];
    barrel_asset.mesh_spec = Some(MeshSpec {
        enabled: true,
        shape: ElemShape::Hex8,
        size: 0.004,
        min_size: 0.004,
        growth: 1.3,
        ext: MeshExt {
            sweep: Some(SweepSpec {
                profile_asset: section,
                path: SweepPath::Revolve { point: [0.0, 0.016, 0.016], axis: [1.0, 0.0, 0.0], angle_deg: 360.0 },
                layers: 32,
                grading: 1.0,
            }),
            ..Default::default()
        },
        ..Default::default()
    });
    b.set_geom(barrel, barrel_asset);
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
            ("pos", v3(0.101, 0.016, 0.016)),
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
                        major: pnum(0.0142),
                        minor: pnum(0.0018),
                    },
                ),
            ],
        ),
    );
    b.p.comp_mut(obj_lens).unwrap().material = Some("nbk7_optical_lens".into());
    // The lens rides on the barrel only: one node attachment at front_lens_seat, no guide to the bench, so the
    // barrel stays free to grow and sag.
    b.con(obj_lens, "frame", barrel, "front_lens_seat");

    // 2) Gold-coated rear cell fixed to OpticalBench behind the rear flange (x = -0.008 m)
    let mirror_xr: Vec<[f64; 2]> = vec![
        [-0.006, 0.0],
        [-0.006, 0.016],
        [0.005, 0.016],
        [0.005, 0.013],
        [0.0025, 0.009],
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
                (
                    "MirrorBezelRing",
                    BoolOpOrMod::Union,
                    GeomOp::Torus {
                        center: pv3([0.003, 0.0, 0.0]),
                        axis: pv3([1.0, 0.0, 0.0]),
                        major: pnum(0.0145),
                        minor: pnum(0.002),
                    },
                ),
                (
                    "RearKinematicHub",
                    BoolOpOrMod::Union,
                    GeomOp::Cylinder { a: pv3([-0.014, 0.0, 0.0]), b: pv3([-0.005, 0.0, 0.0]), radius: pnum(0.009) },
                ),
            ],
        ),
    );
    b.p.comp_mut(mirror_cell).unwrap().material = Some("optical_gold_mirror".into());
    let mirror_weld = b.add("fixed_joint", "MirrorBenchMount", 20.0, 40.0, &[]);
    b.con(mirror_weld, "A", mirror_cell, "frame");
    b.con(mirror_weld, "B", bench, "frame");

    // Structural clamp + cold-mount temperature on rear flange (left)
    b.fix(barrel, "rear_mount", 120.0, 140.0);
    let mount_t = b.add("temperature_bc", "RearFlangeTemp", 120.0, 260.0, &[("T", fc(293.15))]);
    b.con(mount_t, "surface", barrel, "rear_mount");

    // Thermal loads: electronics heat on the outer surface, ambient convection (lower shell and front face)
    let electronics = b.add("heat_flux_bc", "ElectronicsHeat", 300.0, 50.0, &[("q", fc(2_000.0))]);
    b.con(electronics, "surface", barrel, "outer_shell");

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
    b.con(front_lens, "at", barrel, "front_probe");

    let bezel_rim = b.add("point_probe", "FrontBezelRim", 660.0, 200.0, &[]);
    b.con(bezel_rim, "at", barrel, "front_bezel_rim");

    let mid_probe = b.add("point_probe", "BarrelMidPlane", 660.0, 280.0, &[]);
    b.con(mid_probe, "at", barrel, "barrel_mid");

    let rear_mirror = b.add("point_probe", "RearMirrorSeat", 660.0, 360.0, &[]);
    b.con(rear_mirror, "at", barrel, "rear_mirror_seat");

    b.note(
        380.0,
        460.0,
        "STOP athermalization: Al 6061-T6 (23.1 ppm/K) axial despace and focus vs Invar-36 (1.2 ppm/K).",
    );

    b.p.cases.cases = vec![
        Case::new("Al 6061-T6 barrel (23.1 ppm/K)"),
        Case::new("Invar-36 athermalized barrel (1.2 ppm/K)"),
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

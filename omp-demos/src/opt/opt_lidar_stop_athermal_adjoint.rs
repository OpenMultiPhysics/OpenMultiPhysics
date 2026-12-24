use crate::prelude::*;
use omp_core::fe::{Plane, meshops::MeshExt, meshops::SweepSpec, sweep::SweepPath};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind,
};

/// Passive athermalization of a LiDAR lens barrel with a re-entrant compensating sleeve: which two materials hold the
/// lens at its focus over a +60 K hot soak (Static thermo-elastic study, T0 = 293.15 K to 353.15 K, no gravity)?
///
/// - `OpticalBarrel` (`fe_solid`, 1920 swept `Hexa 8`, 120 mm long, radii 26 to 36 mm, drawn translucent): clamped at
///   the optical bench (`x = 0`), grows forward.
/// - `FrontFlange` (rigid ring) joins the front faces of the barrel and of the sleeve.
/// - `AthermalSpacer` (`fe_solid`, 960 swept `Hexa 8`, 45 mm long, radii 17 to 23 mm): runs back inside the barrel and
///   carries the lens seat, so its growth moves the lens backwards.
/// - `ObjectiveLens` (N-BK7, radius 20 mm) on the seat, read by `FocalPlaneProbe` (axial displacement).
///
/// Free expansion gives `u_x = (L1 alpha_barrel - L2 alpha_spacer) dT`; the clamp and the bonded ring faces hold the
/// radial growth at the tube ends, so the finite element result differs from this by a few micrometres. The depth of
/// focus is `+- 2 lambda N^2 = +- 5.9 um` (905 nm, f/1.8). The optimizer (Bayesian optimization, derivative-free)
/// finds the pair of expansion coefficients closest to Ti-6Al-4V / Al 6061 that
/// keeps `|u_x| <= 1 um`.
pub fn build() -> Project {
    let mut b = B::new(
        "LiDAR optical barrel athermalization - which alloy pair holds focus",
        "Which barrel and sleeve materials keep a LiDAR lens in focus over a +60 K hot soak (293.15 to 353.15 K)? A \
120 mm barrel (radii 26 to 36 mm) is clamped to the bench; a ring at its front carries a 45 mm sleeve that runs \
back inside the bore and holds the N-BK7 lens, so barrel growth moves the lens forward and sleeve growth moves it \
back. Static thermo-elastic study, swept Hexa 8 meshes. Depth of focus: 2 lambda N^2 = 5.9 um at 905 nm and \
f/1.8.\n\n\
Case 0 (steel-like pair, 11.5 and 16 ppm/K): the lens moves +40 um (hand: (L1 alpha1 - L2 alpha2) dT = 39.6 um). \
Case 1 (Ti-6Al-4V barrel 8.8, Al 6061 sleeve 23.4 ppm/K): -3.6 um, inside the depth of focus. The hand formula \
gives +0.2 um for this pair; the difference is the radial restraint of the clamped and bonded ends, which the \
finite element model resolves.\n\n\
Optimization (Bayesian optimization, derivative-free; 40 static solves): find the expansion \
coefficients closest to the Ti / Al pair that keep the defocus within +-1 um. Result: about 9.0 ppm/K (barrel) and \
23.1 ppm/K (sleeve). The coefficient is varied alone: stiffness and density stay those of Ti-6Al-4V and Al 6061. \
Not modelled: the thermal focus shift of the lens itself (dn/dT and glass expansion, a few micrometres), and the \
optics behind the lens.",
    );

    b.note(
        40.0,
        -60.0,
        "Left: bench, gold MirrorCell and +60 K soak | Center: OpticalBarrel (L1 = 120 mm) -> FrontFlange -> \
AthermalSpacer (L2 = 45 mm) | Right: N-BK7 ObjectiveLens and FocalPlaneProbe",
    );

    // ------------------------------------------------------------------ Vivid PBR material definitions
    let mut mat_barrel = find_builtin_material("ti_6al_4v").expect("builtin ti_6al_4v");
    mat_barrel.id = "lidar_anodized_black_barrel".into();
    mat_barrel.name = "Smoked Translucent Inspection Metering Barrel".into();
    mat_barrel.color = [64, 72, 84, 255];
    mat_barrel.appearance = Some(MaterialAppearance {
        color: [64, 72, 84, 255],
        metallic: 0.35,
        roughness: 0.24,
        opacity: 0.42,
        transmission: 0.45,
        ior: 1.50,
        ..Default::default()
    });

    let mut mat_spacer = find_builtin_material("al_6061_t6").expect("builtin al_6061_t6");
    mat_spacer.id = "lidar_silver_athermal_spacer".into();
    mat_spacer.name = "Brushed Silver Compensating Spacer".into();
    mat_spacer.color = [212, 218, 226, 255];
    mat_spacer.appearance = Some(MaterialAppearance {
        color: [212, 218, 226, 255],
        metallic: 0.92,
        roughness: 0.24,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_flange = find_builtin_material("ti_6al_4v").expect("builtin ti_6al_4v");
    mat_flange.id = "lidar_titanium_flange".into();
    mat_flange.name = "Satin Titanium Front Bezel Flange".into();
    mat_flange.color = [148, 154, 164, 255];
    mat_flange.appearance = Some(MaterialAppearance {
        color: [148, 154, 164, 255],
        metallic: 0.88,
        roughness: 0.28,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_lens = find_builtin_material("nbk7").expect("builtin nbk7");
    mat_lens.id = "lidar_nbk7_lens".into();
    mat_lens.name = "Clear N-BK7 Objective Lens".into();
    mat_lens.color = [196, 234, 248, 120];
    mat_lens.appearance = Some(MaterialAppearance {
        color: [196, 234, 248, 120],
        metallic: 0.02,
        roughness: 0.02,
        opacity: 0.45,
        transmission: 1.0,
        ior: 1.517,
        ..Default::default()
    });

    let mut mat_gold = find_builtin_material("brass_c360").expect("builtin brass_c360");
    mat_gold.id = "lidar_gold_mirror_cell".into();
    mat_gold.name = "Optical Gold-Coated Mirror Cell".into();
    mat_gold.color = [232, 194, 84, 255];
    mat_gold.appearance = Some(MaterialAppearance {
        color: [232, 194, 84, 255],
        metallic: 0.96,
        roughness: 0.16,
        opacity: 1.0,
        ..Default::default()
    });

    for m in [&mat_barrel, &mat_spacer, &mat_flange, &mat_lens, &mat_gold] {
        b.p.materials.push(m.clone());
    }

    // ------------------------------------------------------------------ Optical bench & rear gold mirror cell (coaxial z = 0)
    let bench = b.add("ground", "OpticalBench", 60.0, 340.0, &[]);
    let mirror = b.add(
        "body",
        "MirrorCell",
        60.0,
        180.0,
        &[("mass", n(0.25)), ("pos", v3(-0.010, 0.0, 0.0))],
    );
    b.set_geom(
        mirror,
        GeometryAsset {
            name: "MirrorCell".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Cylinder {
                    a: pv3([-0.010, 0.0, 0.0]),
                    b: pv3([0.009, 0.0, 0.0]),
                    radius: pnum(0.034),
                }),
                geom_union(GeomOp::Cylinder {
                    a: pv3([-0.018, 0.0, 0.0]),
                    b: pv3([-0.010, 0.0, 0.0]),
                    radius: pnum(0.020),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(mirror) {
        c.material = Some(mat_gold.id.clone());
    }
    let mirror_mount = b.add("fixed_joint", "MirrorBenchMount", 60.0, 260.0, &[]);
    b.con(mirror_mount, "A", mirror, "frame");
    b.con(mirror_mount, "B", bench, "frame");

    // ------------------------------------------------------------------ thermo-elastic OpticalBarrel (L1 = 120 mm)
    let barrel = b.add(
        "fe_solid",
        "OpticalBarrel",
        290.0,
        180.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(114.0e9)),
            ("nu", n(0.32)),
            ("rho", n(4430.0)),
            ("k", n(16.0)),
            ("cp", n(526.0)),
            ("alpha", Value::Param("alpha_barrel".into())),
            ("T0", n(293.15)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(barrel) {
        c.material = Some(mat_barrel.id.clone());
    }
    // Wall cross-section revolved about the optical axis into hexahedra
    let barrel_section = b.add_geom(wall_section("BarrelWallSection", [0.0, 0.120], [0.026, 0.036], 0.005));
    let barrel_asset = GeometryAsset {
        name: "OpticalBarrel".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Cylinder {
                a: pv3([0.0, 0.0, 0.0]),
                b: pv3([0.120, 0.0, 0.0]),
                radius: pnum(0.036),
            }),
            geom_sub(GeomOp::Cylinder {
                a: pv3([-0.002, 0.0, 0.0]),
                b: pv3([0.122, 0.0, 0.0]),
                radius: pnum(0.026),
            }),
        ],
        interfaces: vec![
            plane_iface("rear_mount", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("front_flange", [0.120, 0.0, 0.0], [1.0, 0.0, 0.0]),
            all_iface("all"),
        ],
        mesh_spec: Some(swept_hex(barrel_section, 40, 0.005)),
        ..Default::default()
    };
    b.set_geom(barrel, barrel_asset);

    let rear_clamp = b.add("fixed_support", "RearClamp", 170.0, 80.0, &[]);
    b.con(rear_clamp, "to", barrel, "rear_mount");

    let soak_barrel = b.add("temperature_bc", "HotSoakBarrel", 290.0, 340.0, &[("T", fc(353.15))]);
    b.con(soak_barrel, "surface", barrel, "all");

    // ------------------------------------------------------------------ Coaxial annular FrontFlange bezel linking barrel to re-entrant spacer
    let flange = b.add(
        "body",
        "FrontFlange",
        490.0,
        180.0,
        &[("mass", n(0.18)), ("pos", v3(0.124, 0.0, 0.0))],
    );
    b.set_geom(
        flange,
        GeometryAsset {
            name: "FrontFlange".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Cylinder {
                    a: pv3([-0.004, 0.0, 0.0]),
                    b: pv3([0.004, 0.0, 0.0]),
                    radius: pnum(0.038),
                }),
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.004, 0.0, 0.0]),
                    b: pv3([0.012, 0.0, 0.0]),
                    radius: pnum(0.036),
                }),
                geom_sub(GeomOp::Cylinder {
                    a: pv3([-0.006, 0.0, 0.0]),
                    b: pv3([0.014, 0.0, 0.0]),
                    radius: pnum(0.017),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(flange) {
        c.material = Some(mat_flange.id.clone());
    }

    // ------------------------------------------------------------------ thermo-elastic re-entrant AthermalSpacer (L2 = 45 mm)
    let spacer = b.add(
        "fe_solid",
        "AthermalSpacer",
        690.0,
        180.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(68.9e9)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("k", n(167.0)),
            ("cp", n(896.0)),
            ("alpha", Value::Param("alpha_spacer".into())),
            ("T0", n(293.15)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(spacer) {
        c.material = Some(mat_spacer.id.clone());
    }
    // Wall cross-section revolved about the optical axis into hexahedra
    let spacer_section = b.add_geom(wall_section("SleeveWallSection", [0.075, 0.120], [0.017, 0.023], 0.003));
    let spacer_asset = GeometryAsset {
        name: "AthermalSpacer".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Cylinder {
                a: pv3([0.075, 0.0, 0.0]),
                b: pv3([0.120, 0.0, 0.0]),
                radius: pnum(0.023),
            }),
            geom_sub(GeomOp::Cylinder {
                a: pv3([0.073, 0.0, 0.0]),
                b: pv3([0.122, 0.0, 0.0]),
                radius: pnum(0.017),
            }),
        ],
        interfaces: vec![
            plane_iface("front_attach", [0.120, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("lens_seat", [0.075, 0.0, 0.0], [1.0, 0.0, 0.0]),
            all_iface("all"),
        ],
        mesh_spec: Some(swept_hex(spacer_section, 32, 0.003)),
        ..Default::default()
    };
    b.set_geom(spacer, spacer_asset);

    let soak_spacer = b.add("temperature_bc", "HotSoakSpacer", 690.0, 340.0, &[("T", fc(353.15))]);
    b.con(soak_spacer, "surface", spacer, "all");

    b.con(flange, "frame", barrel, "front_flange");
    b.con(flange, "frame", spacer, "front_attach");

    // ------------------------------------------------------------------ Coaxial clear N-BK7 ObjectiveLens (z = 0) & FocalPlaneProbe
    let lens = b.add(
        "body",
        "ObjectiveLens",
        890.0,
        180.0,
        &[("mass", n(0.08)), ("pos", v3(0.068, 0.0, 0.0))],
    );
    b.set_geom(
        lens,
        cyl_asset("ObjectiveLens", [-0.006, 0.0, 0.0], [0.006, 0.0, 0.0], 0.020),
    );
    if let Some(c) = b.p.comp_mut(lens) {
        c.material = Some(mat_lens.id.clone());
    }
    b.con(lens, "frame", spacer, "lens_seat");

    let probe = b.add("point_probe", "FocalPlaneProbe", 1060.0, 180.0, &[("point", v3(0.0, 0.0, 0.0))]);
    b.con(probe, "at", lens, "frame");

    // ------------------------------------------------------------------ Case Setup parameters & optimization
    b.p.cases.cases = vec![
        Case::new("Steel-like pair (11.5 ppm/K barrel, 16.0 ppm/K sleeve)"),
        Case::new("Ti-6Al-4V barrel + Al 6061 sleeve (8.8 and 23.4 ppm/K)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "alpha_barrel".into(),
            unit: "1/K".into(),
            description: "outer metering barrel coefficient of thermal expansion".into(),
            values: vec![11.5e-6, 8.8e-6],
        },
        CaseParam {
            name: "alpha_spacer".into(),
            unit: "1/K".into(),
            description: "re-entrant compensating sleeve coefficient of thermal expansion".into(),
            values: vec![16.0e-6, 23.4e-6],
        },
    ];

    let defocus = |name: &str, op: CmpOp, limit: f64| Constraint {
        name: name.into(),
        // in micrometres, so that the violation is of the order of the objective
        expr: "1e6 * final(\"FocalPlaneProbe.displacement x\")".into(),
        op,
        limit,
        tol: 0.0,
    };
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "alpha_barrel".into(),
                kind: VarKind::Continuous { lo: 1.2e-6, hi: 15.0e-6, log_scale: false },
                unit: "1/K".into(),
                initial: Some(11.5e-6),
            },
            DesignVar {
                param: "alpha_spacer".into(),
                kind: VarKind::Continuous { lo: 10.0e-6, hi: 28.0e-6, log_scale: false },
                unit: "1/K".into(),
                initial: Some(16.0e-6),
            },
        ],
        objectives: vec![Objective {
            name: "Distance from the Ti-6Al-4V / Al 6061 CTE pair".into(),
            expr: "pow((alpha_barrel - 8.8e-6) / 3.0e-6, 2) + pow((alpha_spacer - 23.4e-6) / 5.0e-6, 2)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![
            defocus("Axial defocus <= +1 um", CmpOp::Le, 1.0),
            defocus("Axial defocus >= -1 um", CmpOp::Ge, -1.0),
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            max_evals: 40,
            seed: 42,
            ..OptSettings::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

/// Rectangle `x` by radius `r` in the x-y plane, the profile of a revolved sweep about the x axis.
fn wall_section(name: &str, x: [f64; 2], r: [f64; 2], h: f64) -> GeometryAsset {
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D2,
        plane: Plane { origin: [0.0; 3], rot: [0.0; 3] },
        features: vec![geom_union(GeomOp::Rect {
            center: pv2([0.5 * (x[0] + x[1]), 0.5 * (r[0] + r[1])]),
            size: pv2([x[1] - x[0], r[1] - r[0]]),
            angle_deg: pnum(0.0),
        })],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Quad4,
            size: h,
            min_size: h,
            growth: 1.3,
            auto_refine: false,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Hexahedral mesh made by revolving the meshed section `profile` about the x axis in `layers` steps.
fn swept_hex(profile: u32, layers: u32, h: f64) -> MeshSpec {
    MeshSpec {
        enabled: true,
        shape: ElemShape::Hex8,
        size: h,
        min_size: h,
        growth: 1.3,
        ext: MeshExt {
            sweep: Some(SweepSpec {
                profile_asset: profile,
                path: SweepPath::Revolve { point: [0.0; 3], axis: [1.0, 0.0, 0.0], angle_deg: 360.0 },
                layers,
                grading: 1.0,
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

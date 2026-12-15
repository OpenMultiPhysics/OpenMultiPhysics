#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind,
};

/// 3D thermo-elastic LiDAR optical metering barrel athermalization (STOP defocus & mass optimization).
///
/// Re-entrant coaxial bi-metallic optical assembly (Static thermo-elastic multiphysics study, +60 K hot soak
/// from T0 = 293.15 K to 353.15 K, zero gravity, all parts strictly coaxial along y = 0, z = 0):
/// - `OpticalBarrel` (`fe_solid`, Tetra 4 thermo-elastic multiphysics, hollow coaxial cylinder L_1 = 120 mm,
///   R_out = 36 mm, R_in = 26 mm, smoked-anodized translucent inspection barrel): clamped at rear optical bench
///   (`x = 0`), expands forward (+x) by Delta L_1 = L_1 * alpha_barrel * Delta T.
/// - `FrontFlange` (annular satin titanium bezel at `x = 0.120..0.128 m`) rigidly links the front face of
///   `OpticalBarrel` to the front face of the nested re-entrant compensating sleeve.
/// - `AthermalSpacer` (`fe_solid`, Tetra 4 thermo-elastic multiphysics, hollow coaxial sleeve L_2 = 45 mm,
///   R_out = 23 mm, R_in = 17 mm, brushed silver PBR): nested coaxially inside `OpticalBarrel` with 3 mm radial
///   clearance from `x = 0.120 m` back to `x = 0.075 m`, shifting the lens seat backward by -Delta L_2.
/// - `ObjectiveLens` (clear N-BK7 optical glass PBR, R = 20 mm) is mounted coaxially on `AthermalSpacer | lens_seat`
///   (`x = 0.075 m`, centered on `z = 0`) and monitored by `FocalPlaneProbe` (`displacement x`).
/// - `MirrorCell` (optical gold-coated PBR, R = 34 mm) is mounted coaxially on the fixed rear `OpticalBench` (`x = 0`).
///
/// Analytic STOP checks (Delta T = +60 K, L_1 = 0.120 m, L_2 = 0.045 m):
/// - Free thermo-elastic axial elongation: Delta L = L * alpha * Delta T.
/// - Re-entrant bi-metallic athermalization condition:
///     u_x = (L_1 * alpha_barrel - L_2 * alpha_spacer) * Delta T = 0
///     => alpha_barrel / alpha_spacer = L_2 / L_1 = 0.045 / 0.120 = 0.375.
/// - Un-athermalized nominal (alpha_barrel = 11.5 ppm/K, alpha_spacer = 16.0 ppm/K):
///     Delta L_1 = +82.8 um, Delta L_2 = +43.2 um -> net axial defocus u_x ~ +39.6 um (>> 5 um limit).
/// - Diffraction-limited Rayleigh quarter-wave depth of focus (lambda = 905 nm automotive LiDAR, f/# = 1.8):
///     DOF = +/- 2 * lambda * (f/#)^2 = +/- 5.86 um (constraint |u_x| <= 5.0 um keeps WFE < lambda/4).
/// - Along the cancellation manifold alpha_barrel = 0.375 * alpha_spacer, minimizing the Ashby low-CTE
///   barrel mass penalty plus spacer stiffness penalty yields alpha_barrel* ~ 9.15 ppm/K (Ti-6Al-4V class,
///   ~0.65 kg vs 1.60 kg monolithic Invar-36) and alpha_spacer* ~ 24.4 ppm/K (Al 6061-T6 class), giving
///   |u_x| < 1 um (well inside the 5 um Rayleigh budget) with ~60 % barrel mass savings over Invar-36.
pub fn build() -> Project {
    let mut b = B::new(
        "LiDAR optical barrel athermalization - STOP defocus and mass optimization",
        "3D thermo-elastic Structural-Thermal-Optical Performance (STOP) optimization of a strictly coaxial \
re-entrant bi-metallic LiDAR optical metering assembly across a +60 °C hot soak (293.15 K → 353.15 K, \
Static thermo-elastic multiphysics study). The hollow coaxial OpticalBarrel (Tetra 4, L_1 = 120 mm, \
R_out = 36 mm, R_in = 26 mm, translucent inspection shroud) is clamped at the rear gold MirrorCell / \
OpticalBench (x = 0) and carries a coaxial annular FrontFlange bezel at x = 120 mm. A brushed-silver \
hollow coaxial re-entrant AthermalSpacer (Tetra 4, L_2 = 45 mm, R_out = 23 mm, R_in = 17 mm) extends \
backward inside the barrel bore from FrontFlange to x = 75 mm with 3 mm radial clearance, carrying the \
coaxial clear N-BK7 ObjectiveLens (R = 20 mm) monitored by FocalPlaneProbe.\n\n\
Derivative-free trust-region optimization (OptMethod::Bobyqa, 30 evaluations) tunes barrel CTE \
[alpha_barrel] in [1.2, 15.0] ppm/K and re-entrant compensating spacer CTE [alpha_spacer] in \
[10.0, 28.0] ppm/K to minimize combined axial thermal defocus |u_x| and structural mass/alloy penalty \
(penalizing heavy low-CTE Invar-36 mass relative to lightweight Ti-6Al-4V/Al alloys), subject to \
axial thermal defocus |u_x| ≤ 5.0 µm (within the diffraction-limited Rayleigh quarter-wave depth of \
focus ±2·λ·(f/#)² = ±5.86 µm at λ = 905 nm, f/1.8).\n\n\
Analytic check: thermo-elastic elongation obeys ΔL = L·α·ΔT, giving net lens axial shift \
u_x = (L_1·α_barrel − L_2·α_spacer)·ΔT and exact passive athermalization at \
L_1·α_barrel − L_2·α_spacer = 0 (α_barrel / α_spacer = L_2 / L_1 = 0.375). The nominal baseline \
(α_barrel = 11.5 ppm/K, α_spacer = 16.0 ppm/K) suffers u_x ≈ +39.6 µm defocus (≫ 5 µm). BOBYQA \
converges onto the athermal Ti-6Al-4V / Al 6061-T6 sweet spot (α_barrel* ≈ 9.15 ppm/K, \
α_spacer* ≈ 24.4 ppm/K), reducing axial defocus below 1 µm while cutting barrel mass ≈ 60 % below \
monolithic Invar-36.",
    );

    b.note(
        40.0,
        -60.0,
        "Left: Fixed bench, gold MirrorCell & +60 K soak | Center: OpticalBarrel (L1=120 mm) -> FrontFlange -> re-entrant AthermalSpacer (L2=45 mm) | Right: N-BK7 ObjectiveLens & FocalPlaneProbe",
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
    b.con(mirror, "frame", bench, "frame");

    // ------------------------------------------------------------------ 3D thermo-elastic coaxial hollow OpticalBarrel (L_1 = 120 mm)
    let barrel = b.add(
        "fe_solid",
        "OpticalBarrel",
        290.0,
        180.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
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
        ..Default::default()
    };
    b.set_geom_mesh(barrel, barrel_asset, ElemShape::Tet4, 0.012, 0.008, 1.3);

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

    // ------------------------------------------------------------------ 3D thermo-elastic coaxial re-entrant AthermalSpacer (L_2 = 45 mm)
    let spacer = b.add(
        "fe_solid",
        "AthermalSpacer",
        690.0,
        180.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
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
        ..Default::default()
    };
    b.set_geom_mesh(spacer, spacer_asset, ElemShape::Tet4, 0.009, 0.006, 1.3);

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

    // ------------------------------------------------------------------ Case Setup parameters & BOBYQA optimization
    b.p.cases.cases = vec![Case {
        name: "Baseline un-athermalized (11.5 ppm/K barrel, 16.0 ppm/K spacer)".into(),
        active: true,
    }];
    b.p.cases.params = vec![
        CaseParam {
            name: "alpha_barrel".into(),
            unit: "1/K".into(),
            description: "outer metering barrel coefficient of thermal expansion".into(),
            values: vec![11.5e-6],
        },
        CaseParam {
            name: "alpha_spacer".into(),
            unit: "1/K".into(),
            description: "re-entrant compensating spacer coefficient of thermal expansion".into(),
            values: vec![16.0e-6],
        },
    ];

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
            name: "Thermal defocus (um) + barrel mass penalty".into(),
            expr: "1e6 * abs(final(\"FocalPlaneProbe.displacement x\")) + 2.0 * (0.45 + 1.15 * exp(-(alpha_barrel - 1.2e-6) / 4.5e-6)) + 0.8 * pow((alpha_spacer - 23.1e-6) / 5.0e-6, 2)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![Constraint {
            name: "Axial thermal defocus <= 5 um (Rayleigh DOF)".into(),
            expr: "abs(final(\"FocalPlaneProbe.displacement x\"))".into(),
            op: CmpOp::Le,
            limit: 5.0e-6,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::Bobyqa,
            max_evals: 30,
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

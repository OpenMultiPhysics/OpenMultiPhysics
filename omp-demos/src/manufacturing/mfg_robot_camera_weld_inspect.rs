use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Robotic overhead thermal camera inspection (`sens_camera` with `render_fe_thermal = true`,
/// `store_raw = true`, `t_min_k = 300`, `t_max_k = 800`) mounted directly on an actuated 6-axis
/// FabKit cobot (`cobot_6axis` carrying `kit_thermal_camera` with its lens cap opened clear of the
/// FOV), observing a heated 3D FE weld plate (`fe_solid` `Thermal (multiphysics)` +
/// `heat_source_moving`) fixtured on a FabKit `welding_table`, and scored automatically by
/// `ctl_vision_measure` (`ThermalHotspot`).
///
/// Analytic checks (Pinhole optics; Goldak et al. 1984; Rosenthal 1946):
/// - Plate geometry: S355 steel coupon `80 x 40 x 6 mm` (`k = 42 W/(m*K)`, `rho = 7850 kg/m^3`,
///   `cp = 520 J/(kg*K)`, `T0 = 300 K`), Hex8 mesh (`4 mm` spacing, `20 x 10 x 2` elements) seated
///   flush on `WeldingTable` top (`z = 0..0.006 m`).
/// - Moving Goldak double-ellipsoid weld arc (`P = 2200 W`, `eta = 0.85`, `Q_eff = 1870 W`,
///   `v = 15 mm/s`) traverses `60 mm` from `x = 10 mm` to `x = 70 mm` over `t in [0, 4.0] s`.
/// - Overhead camera (`ThermalCam`) mounted directly on `CamBody_KitThermalCamera`, which is
///   rigidly bolted to `Cobot_ToolFlange` at working distance `d_cam = 0.200 m` above the plate
///   top face (`z = 6 mm`), `W = 160 px`, `H = 100 px`, `fov = 36.0 deg`:
///     `W_scene = 2 * d_cam * tan(fov/2) = 2 * 0.200 * tan(18 deg) = 129.97 mm`,
///     `s_mm_per_px = 129.97 / 160 = 0.8123 mm/px`.
/// - Case 0 (Nominal continuous weld, `mid_power = 2200 W`): unbroken hot thermal trail over the
///   plate yields `gap_count = 0` and continuous hotspot length inside `[28, 75] mm` (`pass = 1`).
/// - Case 1 (Mid-seam arc-loss fault, `mid_power = 0 W` during `t in [1.5, 2.5] s`): 1.0 s power
///   dropout splits or shortens the hot weld trail (`gap_count >= 1` or length `< 28 mm`), clearly
///   flagging `WeldVision | pass = 0`.
pub fn build() -> Project {
    let mut b = B::new(
        "Robotic camera thermal weld inspection & arc-loss detection (cases)",
        "Robotic thermal-inspection cell combining an actuated 6-axis cobot (`cobot_6axis`) on a \
         floor riser pedestal, a steel welding table (`welding_table`), and an end-of-arm thermal \
         camera housing (`kit_thermal_camera`, lens cap opened out of the FOV) bolted directly to \
         `Cobot_ToolFlange`. The calibrated thermal-overlay camera (`ThermalCam`, `sens_camera` \
         with `render_fe_thermal = true`, `store_raw = true`, `t_min_k = 300 K`, `t_max_k = 800 K`, \
         160 × 100 px, 36 deg FOV at 2 Hz) sits d_cam = 0.200 m above an 80 × 40 × 6 mm S355 steel \
         FE weld coupon (`WeldPlate`, `fe_solid` Thermal multiphysics, Hex8) seated flush on the \
         table top (`z = 0..6 mm`) while the cobot tracks the weld seam clear of the table. A \
         moving Goldak double-ellipsoid heat source (`WeldArc`, `heat_source_moving`, P = 2200 W, \
         η = 0.85, v = 15 mm/s) traverses 60 mm in 4.0 s while `WeldVision` (`ctl_vision_measure`, \
         `ThermalHotspot` mode) performs pinhole calibration, 4-connected blob labeling, \
         continuity gap detection, and PCA length metrology. Analytic checks: pinhole object scale \
         is s = 2000·d_cam·tan(18°)/160 = 0.8123 mm/px (scene width 130.0 mm). Case 0 (nominal \
         continuous arc, 2200 W) produces an unbroken thermal bead inside the [28, 75] mm pass \
         band (`gap_count = 0`, `pass = 1`); Case 1 (mid-seam arc-loss fault, P = 0 W over \
         1.5–2.5 s) opens a cold mid-seam discontinuity (`gap_count >= 1` or shortened bead < 28 mm) \
         and flags inspection failure (`pass = 0`). The surrounding cobot arm and welding table \
         act as synchronized kinematic scenery positioning the inspection camera above the FE weld \
         coupon without transferring structural forces to the coupon.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: FE Thermal WeldPlate + moving Goldak WeldArc (Case 0 nominal vs Case 1 arc-loss). Middle: Cobot_ToolFlange -> CamBody_KitThermalCamera -> ThermalCam -> WeldVision. Bottom: WeldingTable + CobotPedestal + actuated 6-axis Cobot.",
    );

    // ------------------------------------------------------------------ 0. FabKit Cell Hardware (WeldingTable, Cobot6axis, KitThermalCamera)
    let table_loaded = merge_fabkit_into_project(
        &mut b.p,
        "welding_table",
        &FabKitMergeOpts {
            pos: [0.0, 0.0, -0.85],
            canvas_origin: [60.0, 500.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some();

    // Place the 6-axis cobot on a floor-mounted steel riser pedestal south of WeldingTable
    // (table Y = [-0.502, 0.502], cobot base Y = [-2.629, -0.921] -> 0.42 m horizontal clearance)
    // rotated +90 deg about Z so its forearm reaches north (+Y) at Z = +0.356 m (well above the
    // z = 0 tabletop) with Cobot_ToolFlange centered at (0.040, -0.3625, 0.3568).
    let cobot = merge_fabkit_into_project(
        &mut b.p,
        "cobot_6axis",
        &FabKitMergeOpts {
            prefix: "Cobot_".into(),
            pos: [0.3125, -1.4675, -0.4546],
            rot_deg: [0.0, 0.0, 90.0],
            canvas_origin: [280.0, 500.0],
            fix_root: Some(true),
            ..Default::default()
        },
    );
    let cobot_loaded = if let Some(ref cb) = cobot {
        // Steel riser pedestal supporting Cobot_Cobot6axis from the floor (z = -0.850) to z = -0.455.
        let ped = b.add(
            "body",
            "CobotPedestal",
            60.0,
            660.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(120.0)),
                ("inertia", v3(12.0, 12.0, 12.0)),
                ("pos", v3(0.375, -1.775, -0.6523)),
            ],
        );
        b.set_geom(ped, box_asset("CobotPedestal", [0.0; 3], [0.48, 1.74, 0.3954], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(ped) {
            c.material = Some("steel_s355".into());
        }

        // Smooth shoulder tracking slew (-0.025 rad -> +27 mm along +X along the weld seam) while
        // holding the wrist level so the end-of-arm thermal camera stays strictly nadir at d_cam = 0.200 m.
        cb.set_motor(
            &mut b.p,
            "Shoulder",
            "Angle",
            FnSpec::Step { t0: 0.0, y0: 0.0, t1: 4.0, y1: -0.025 },
        );
        for jname in ["UpperArm", "Forearm", "Wrist1", "Wrist2", "ToolFlange"] {
            cb.lock_joint(&mut b.p, jname);
        }
        true
    } else {
        false
    };

    // Mount FabKit thermal camera housing directly onto Cobot_ToolFlange with rot = [90, 0, 180]
    // so its mounting bracket meets the flange at (0.040, -0.3625, 0.3568) and its front lens
    // sits at (0.040, 0.020, 0.206) looking straight down (-Z) at WeldPlate (d_cam = 0.200 m).
    let cam_body = merge_fabkit_into_project(
        &mut b.p,
        "kit_thermal_camera",
        &FabKitMergeOpts {
            prefix: "CamBody_".into(),
            pos: [0.040, -0.3625, 0.3568],
            rot_deg: [90.0, 0.0, 180.0],
            canvas_origin: [60.0, 790.0],
            fix_root: Some(!cobot_loaded),
            ..Default::default()
        },
    );
    let cam_body_loaded = if let Some(ref cb) = cam_body {
        cb.lock_joint(&mut b.p, "FocusRing");
        // Flip LensCap open (-2.4 rad = -138 deg) out of the camera FOV before the first capture.
        cb.set_motor(
            &mut b.p,
            "LensCap",
            "Angle",
            FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.15, y1: -2.4 },
        );
        if let (Some(cobot_ref), Some(cam_root)) = (&cobot, cb.root_body)
            && let Some(flange_id) = cobot_ref.body("ToolFlange")
        {
            let mount = b.add(
                "fixed_joint",
                "CamFlangeMount",
                260.0,
                340.0,
                &[
                    ("loc_mode", ch("Absolute")),
                    ("pos", v3(0.040, -0.3625, 0.3568)),
                ],
            );
            b.con(mount, "A", flange_id, "frame");
            b.con(mount, "B", cam_root, "frame");
        }
        true
    } else {
        false
    };

    // Offline fallback when FabKit cache is absent: attach parametric SimReady welding table + 6-axis cobot CAD.
    if !table_loaded
        && let Ok((tbl_asm, _)) = build_kit_asset(
            "welding_table_fixture",
            SizePreset::Small,
            &BTreeMap::from([("table_height".into(), 0.85)]),
            Transform3D::from_translation([0.0, 0.0, -0.85]),
        )
    {
        b.p.assemblies.push(tbl_asm);
    }
    if !cobot_loaded
        && !cam_body_loaded
        && let Ok((asm, _)) = build_kit_asset(
            "cobot_6axis",
            SizePreset::Small,
            &BTreeMap::new(),
            Transform3D::from_translation([-0.52, 0.02, -0.85]),
        )
    {
        b.p.assemblies.push(asm);
    }

    // ------------------------------------------------------------------ 1. 3D Thermal FE Weld Plate & Moving Goldak Arc
    let plate = b.add(
        "fe_solid",
        "WeldPlate",
        420.0,
        140.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(42.0)),
            ("rho", n(7850.0)),
            ("cp", n(520.0)),
            ("T0", n(300.0)),
        ],
    );

    b.set_geom_mesh(
        plate,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.080, 0.040, 0.006],
            vec![
                all_iface("volume"),
                plane_iface("top", [0.0, 0.0, 0.006], [0.0, 0.0, 1.0]),
                plane_iface("bottom", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ],
            0.004,
        ),
        ElemShape::Hex8,
        0.004,
        0.004,
        1.3,
    );

    let arc = b.add(
        "heat_source_moving",
        "WeldArc",
        140.0,
        140.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            (
                "power",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 2200.0],
                        [1.4, 2200.0],
                        [1.5, 2200.0],
                        [2.5, 2200.0],
                        [2.6, 2200.0],
                        [4.0, 2200.0],
                    ],
                }),
            ),
            ("eta", n(0.85)),
            ("speed", n(0.015)),
            ("start_pos", v3(0.010, 0.020, 0.006)),
            ("end_pos", v3(0.070, 0.020, 0.006)),
            ("up", v3(0.0, 0.0, 1.0)),
            ("a", n(0.005)),
            ("b", n(0.004)),
            ("c_f", n(0.004)),
            ("c_r", n(0.010)),
            ("f_f", n(0.60)),
        ],
    );
    if let Some(c) = b.p.comp_mut(arc) {
        c.fn_exprs.insert("power.table.2.y".into(), "mid_power".into());
        c.fn_exprs.insert("power.table.3.y".into(), "mid_power".into());
    }
    b.con(arc, "region", plate, "volume");

    let top_conv = b.add(
        "convection_bc",
        "TopConv",
        680.0,
        90.0,
        &[("h", n(25.0)), ("Tinf", fc(300.0))],
    );
    b.con(top_conv, "surface", plate, "top");

    let fix_sink = b.add(
        "convection_bc",
        "FixtureSink",
        680.0,
        190.0,
        &[("h", n(140.0)), ("Tinf", fc(300.0))],
    );
    b.con(fix_sink, "surface", plate, "bottom");

    // ------------------------------------------------------------------ 2. End-of-Arm Inspection Camera & Vision Metrology
    // Optics shared by the camera and the vision calibration: pinhole height above the plate top face
    // (z = 0.206 m pinhole, z = 0.006 m plate top) and the horizontal field of view.
    let pinhole_z = 0.206;
    let plate_top_z = 0.006;
    let d_cam = pinhole_z - plate_top_z;
    let cam_fov_deg = 36.0;
    let (cam_parent, cam_offset, cam_yaw, cam_pitch) = if let Some(ref cb) = cam_body
        && let Some(cam_root) = cb.root_body
    {
        // Local offset (0, -0.1508, 0.3825) transforms under rot=[90, 0, 180] to world (0, +0.3825, -0.1508),
        // placing the pinhole at (0.040, 0.020, 0.206) looking straight down (-Z) with +u along +X.
        (cam_root, [0.0, -0.1508, 0.3825], -90.0, 0.0)
    } else {
        let fallback = b.add(
            "body",
            "CameraBracket",
            140.0,
            340.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(1.5)),
                ("inertia", v3(0.01, 0.01, 0.01)),
                ("pos", v3(0.040, 0.020, 0.206)),
            ],
        );
        // Multi-feature industrial thermal camera housing seated strictly behind the z=0 pinhole
        // (z >= +0.004 m) so the downward -Z optical FOV remains completely unobstructed.
        b.set_geom(
            fallback,
            GeometryAsset {
                name: "CameraBracket".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.004]),
                        b: pv3([0.0, 0.0, 0.028]),
                        radius: ParamNum::Num(0.017),
                    }),
                    geom_union(GeomOp::Box {
                        center: pv3([0.0, 0.0, 0.056]),
                        size: pv3([0.058, 0.052, 0.056]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                    geom_union(GeomOp::Box {
                        center: pv3([-0.036, 0.0, 0.068]),
                        size: pv3([0.016, 0.044, 0.044]),
                        rot_deg: pv3([0.0; 3]),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, 0.084]),
                        b: pv3([0.0, 0.0, 0.104]),
                        radius: ParamNum::Num(0.011),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(fallback) {
            c.material = Some("electronics_bay".into());
        }
        (fallback, [0.0, 0.0, 0.0], 90.0, 90.0)
    };

    let cam = b.add(
        "sens_camera",
        "ThermalCam",
        420.0,
        340.0,
        &[
            ("rate", n(2.0)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(160)),
            ("height", i(100)),
            ("fov", n(cam_fov_deg)),
            ("light", v3(0.04, 0.02, 0.60)),
            ("store_raw", yes()),
            ("render_fe_thermal", yes()),
            ("t_min_k", n(300.0)),
            ("t_max_k", n(800.0)),
            ("offset", v3(cam_offset[0], cam_offset[1], cam_offset[2])),
            ("yaw", n(cam_yaw)),
            ("pitch", n(cam_pitch)),
        ],
    );
    b.con(cam, "body", cam_parent, "frame");

    b.add(
        "ctl_vision_measure",
        "WeldVision",
        680.0,
        340.0,
        &[
            ("camera_comp", txt("ThermalCam")),
            ("mode", ch("ThermalHotspot")),
            ("threshold", n(0.22)),
            ("min_blob_px", i(4)),
            ("roi_u0", n(0.05)),
            ("roi_v0", n(0.15)),
            ("roi_u1", n(0.95)),
            ("roi_v1", n(0.85)),
            ("mm_per_px", n(0.0)),
            ("camera_distance_m", n(d_cam)),
            ("fov_h_deg", n(cam_fov_deg)),
            ("min_length_mm", n(28.0)),
            ("max_length_mm", n(75.0)),
            ("max_gap_count", i(0)),
        ],
    );

    b.p.cases.cases = vec![
        Case { name: "Nominal continuous weld".into(), active: true },
        Case { name: "Mid-seam arc-loss fault (1.5–2.5 s)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "mid_power".into(),
        unit: "W".into(),
        description: "weld arc power during mid-seam window t in [1.5, 2.5] s".into(),
        values: vec![2200.0, 0.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0;
    s.dt = 0.10;
    s.out_dt = 0.20;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    b.p
}

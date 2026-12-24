use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// 6-DOF Wire-Arc Additive Manufacturing (WAAM) robotic cell (`waam_robot_cell` FabKit OpenUSD
/// SimReady rigid-body/joint hierarchy, with offline fallback to parametric `waam_robot_cell`)
/// paired with bidirectional 2-pass `weld_process` element-birth deposition on 316L stainless
/// steel, comparing hot continuous stacking (Case 0) vs active interpass cooling (Case 1).
///
/// Analytic checks (Williams et al. 2016, *Mater. Sci. Technol.* 32:641–647; Ding et al. 2011):
/// - Bidirectional 2-pass GMAW bead deposition along an 80 mm track (Pass 1 forward x: 10→90 mm
///   over 0–8 s, interpass turn-around dwell 8–12 s at P = 0, Pass 2 reverse x: 90→10 mm over
///   12–20 s; total active path length L_path = 160 mm, v = 10 mm/s, P = 2600 W, η = 0.80,
///   linear heat input E_l = η·P/v = 208 kJ/m per pass).
/// - 316L stainless steel substrate (100 × 40 × 8 mm Hex8 + 8 × 3 mm quiet bead birth,
///   T_solidus = 1648 K, low thermal conductivity k ≈ 20 W/(m·K)).
/// - Articulated 6-axis WAAM arm (`Turret`, `LowerArm`, `UpperArm`, `Forearm`) sweeps smoothly in
///   phase with Pass 1 (0–8 s), dwell (8–12 s), and Pass 2 (12–20 s) while `SafetyGate`,
///   `PositionerTilt`, `PositionerTable`, `WristHousing`, and `Flange` hold steady.
/// - Interpass thermal management comparison:
///   * Case 0 (Hot continuous build: substrate T_0 = 523.15 K, insulated fixture h_fix = 60 W/(m²·K)):
///     strong interpass heat buildup yields higher peak temperature, wider fusion pool, longer t_85,
///     and higher post-deposition substrate warpage.
///   * Case 1 (Active interpass chill: substrate T_0 = 293.15 K, water-cooled positioner plate
///     h_fix = 500 W/(m²·K)): enhanced conductive heat extraction shortens t_85, narrows the
///     molten pool, and reduces final thermo-elastoplastic distortion.
pub fn build() -> Project {
    let mut b = B::new(
        "WAAM robotic multi-pass deposition - interpass cooling and distortion (cases)",
        "Wire-Arc Additive Manufacturing (WAAM) bidirectional 2-pass bead-deposition simulation \
         (`weld_process`, 316L stainless steel Hex8 mesh with quiet element birth and J2 \
         thermo-elastoplasticity) built on the articulated 6-axis FabKit `waam_robot_cell` \
         OpenUSD SimReady rigid-body hierarchy (offline fallback: parametric `waam_robot_cell`). \
         The cell is positioned so `PositionerTable` supports the 100 × 40 × 8 mm 316L substrate \
         at z = 0 while `Turret`, `LowerArm`, `UpperArm`, and `Forearm` sweep smoothly through \
         Pass 1 forward (x = 10 → 90 mm, 0–8 s), interpass dwell (8–12 s, arc off), and Pass 2 \
         reverse (x = 90 → 10 mm, 12–20 s; the 4 s dwell is compressed, practice waits far longer between \
         passes) at P = 2600 W, η = 0.80, v = 10 mm/s (linear heat \
         input E_l = 208 kJ/m, active path length 160 mm), with `SafetyGate`, `PositionerTilt`, \
         and `PositionerTable` held closed/steady. Parametric cases compare Case 0 (hot \
         continuous stacking: T_0 = 523 K, low fixture chill h = 60 W/(m²·K)) against Case 1 \
         (active interpass cooling: T_0 = 293 K, water-cooled chuck h = 500 W/(m²·K)). Analytic \
         checks (Williams et al. 2016; Ding et al. 2011): active interpass cooling accelerates \
         t_85 heat extraction, keeps fusion width controlled across the second pass, and lowers \
         peak substrate distortion compared to hot uncooled stacking. The surrounding 6-axis WAAM \
         robot cell and positioner move as synchronized kinematic scenery and do not exchange \
         structural reaction forces with the FE weld substrate; the torch path is the programmed \
         `GmawTorch` heat-source path, not the tool pose of the robot arm.",
    );

    if let Some(ss) = find_builtin_material("steel_aisi316l").or_else(|| find_builtin_material("steel_aisi304")) {
        b.p.materials.push(ss);
    }

    b.note(
        60.0,
        35.0,
        "2-pass 316L WAAM deposition (E_l = 208 kJ/m) on PositionerTable top (Z = 0) with IK-tracked torch: SubstrateClamp + GmawTorch -> WaamSubstrate + AirConvection -> WaamDeposition.",
    );

    // Bidirectional 2-pass waypoints: t,x,y,z,nx,ny,nz,P
    let two_pass_waypoints = "0.0,0.010,0.0,0.003,0,0,1,2600; \
                              8.0,0.090,0.0,0.003,0,0,1,2600; \
                              8.05,0.090,0.0,0.003,0,0,1,0; \
                              11.95,0.090,0.0,0.003,0,0,1,0; \
                              12.0,0.090,0.0,0.003,0,0,1,2600; \
                              20.0,0.010,0.0,0.003,0,0,1,2600";

    // 100 x 40 x 8 mm 316L stainless steel substrate seated flush on top of PositionerTable pedestal at z = 0
    let sub = b.add(
        "fe_solid",
        "WaamSubstrate",
        210.0,
        150.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(193.0e9)),
            ("nu", n(0.30)),
            ("rho", n(7950.0)),
            ("k", n(14.2)),
            ("cp", n(490.0)),
            ("alpha", n(1.58e-5)),
            ("T0", n(293.15)),
            ("gravity", no()),
        ],
    );
    let sub_geom = GeometryAsset {
        name: "WaamSubstrate316L".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.050, 0.0, 0.004]),
            size: pv3([0.100, 0.040, 0.008]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            all_iface("substrate"),
            plane_iface("clamp_x0", [0.0, 0.0, 0.004], [-1.0, 0.0, 0.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(sub, sub_geom, ElemShape::Tet4, 0.006, 0.003, 1.3);
    let sub_mat = b.p.materials.last().map(|m| m.id.clone());
    if let Some(c) = b.p.comp_mut(sub) {
        c.material = sub_mat;
    }

    let clamp_bc = b.add(
        "fixed_support",
        "SubstrateClamp",
        70.0,
        110.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    let torch = b.add(
        "heat_source_moving",
        "GmawTorch",
        70.0,
        195.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", fc(2600.0)),
            ("eta", n(0.80)),
            ("speed", n(0.010)),
            ("start_pos", v3(0.010, 0.0, 0.008)),
            ("end_pos", v3(0.090, 0.0, 0.008)),
            ("a", n(0.004)),
            ("b", n(0.003)),
            ("c_f", n(0.0025)),
            ("c_r", n(0.0075)),
            ("f_f", n(0.6)),
            ("waypoints", txt(two_pass_waypoints)),
        ],
    );
    let air_conv = b.add(
        "th_convection",
        "AirConvection",
        430.0,
        265.0,
        &[("h", n(25.0)), ("area", n(0.0040)), ("Tf", fc(293.15))],
    );

    let weld = b.add(
        "weld_process",
        "WaamDeposition",
        430.0,
        150.0,
        &[
            ("material", ch("316L stainless steel")),
            ("elem_kind", ch("Hex8")),
            ("length", n(0.100)),
            ("width", n(0.040)),
            ("thickness", n(0.008)),
            ("bead_birth", yes()),
            ("bead_width", n(0.008)),
            ("bead_height", n(0.003)),
            ("nx", i(14)),
            ("ny", i(8)),
            ("nz", i(2)),
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", n(2600.0)),
            ("eta", n(0.80)),
            ("speed", n(0.010)),
            ("a", n(0.004)),
            ("b", n(0.003)),
            ("c_f", n(0.0025)),
            ("c_r", n(0.0075)),
            ("f_f", n(0.6)),
            ("arc_dropout", no()),
            ("waypoints", txt(two_pass_waypoints)),
            ("t_init", Value::Param("t_substrate".into())),
            ("h_conv", n(25.0)),
            ("h_fixture", Value::Param("h_chill".into())),
            ("clamp_mode", ch("Cantilever (x=0 fixed)")),
            ("t_cool", n(4.0)),
            ("dt", n(0.50)),
            ("record_frames", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(clamp_bc, "to", sub, "clamp_x0");
    b.con(torch, "region", sub, "substrate");
    b.con(sub, "substrate", weld, "part");
    b.con(air_conv, "surface", weld, "thermal");

    // Merge real FabKit 6-DOF WAAM robotic cell aligned so the top of `PositionerTable`'s 416 mm
    // pedestal (local Z = 0.860 + 0.2433 = 1.1033 m) sits flush at world Z = 0.000 m directly
    // beneath `WaamSubstrate` (Z = [0, 0.008]), avoiding burial inside the pre-baked pedestal.
    if let Some(fk) = merge_fabkit_into_project(
        &mut b.p,
        "waam_robot_cell",
        &FabKitMergeOpts {
            pos: [-0.01465, 0.140, -1.1033],
            canvas_origin: [60.0, 380.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        // Hold SafetyGate closed, PositionerTilt/PositionerTable steady, and Forearm/wrist fixed.
        for jname in fk.joints.keys() {
            if !matches!(jname.as_str(), "Turret" | "LowerArm" | "UpperArm") {
                fk.lock_joint(&mut b.p, jname);
            }
        }

        // Exact 3-DOF IK torch trajectory keeping the GMAW torch tip at y = 0.000 m, z = 0.025 m
        // (~14 mm above the active 11 mm weld bead) while sweeping FORWARD in +X along Pass 1
        // (0.5–8 s: x = 15 -> 90 mm), holding through interpass dwell (8–12 s), and sweeping
        // REVERSE in -X along Pass 2 (12–20 s: x = 90 -> 10 mm).
        fk.set_motor(
            &mut b.p,
            "Turret",
            "Angle",
            FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [0.5, -0.02625],
                    [4.0, 0.0],
                    [8.0, 0.02999],
                    [12.0, 0.02999],
                    [16.0, 0.0],
                    [20.0, -0.02999],
                    [24.0, -0.02999],
                ],
            },
        );
        fk.set_motor(
            &mut b.p,
            "LowerArm",
            "Angle",
            FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [0.5, -0.05504],
                    [4.0, -0.05570],
                    [8.0, -0.05484],
                    [12.0, -0.05484],
                    [16.0, -0.05570],
                    [20.0, -0.05484],
                    [24.0, -0.05484],
                ],
            },
        );
        fk.set_motor(
            &mut b.p,
            "UpperArm",
            "Angle",
            FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [0.5, 0.05048],
                    [4.0, 0.05113],
                    [8.0, 0.05028],
                    [12.0, 0.05028],
                    [16.0, 0.05113],
                    [20.0, 0.05028],
                    [24.0, 0.05028],
                ],
            },
        );
    } else if let Ok((asm, _)) = build_kit_asset(
        "waam_robot_cell",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::identity(),
    ) {
        // Offline fallback when local FabKit OpenUSD cache is absent.
        b.p.assemblies.push(asm);
    }

    b.p.cases.cases = vec![
        Case::new("Hot continuous stacking (523 K, h_fix = 60)"),
        Case::new("Active interpass chill (293 K, h_fix = 500)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "t_substrate".into(),
            unit: "K".into(),
            description: "initial substrate / interpass base temperature".into(),
            values: vec![523.15, 293.15],
        },
        CaseParam {
            name: "h_chill".into(),
            unit: "W/(m²·K)".into(),
            description: "positioner table bottom-clamping chill conductance".into(),
            values: vec![60.0, 500.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 24.0;
    s.dt = 0.50;
    s.out_dt = 0.50;
    s.gravity = [0.0; 3];
    b.p
}

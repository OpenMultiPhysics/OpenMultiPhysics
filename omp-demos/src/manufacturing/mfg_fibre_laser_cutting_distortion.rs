use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Fiber laser shuttle-table cutting cell (`fibre_laser_cutting_machine` FabKit OpenUSD SimReady
/// rigid-body/joint hierarchy, with offline fallback to `fibre_laser_shuttle`) paired with a
/// moving Gaussian surface laser source (`weld_process`, `heat_model = "Gaussian surface"`) on
/// a 2 mm thin S355 steel sheet, predicting kerf/fusion width, HAZ thermal cycle, and warpage.
///
/// Analytic checks (Rosenthal 1946; Adams 1958 2D thin-sheet peak-temperature relation):
/// - Thin S355 steel sheet (80 × 32 × 2 mm, ρ = 7850 kg/m³, c_p ≈ 580 J/(kg·K), T_solidus = 1713 K,
///   T_0 = 293.15 K, ΔT_m = 1420 K, ΔT_HAZ ≈ 707 K for 1000 K austenitization isotherm).
/// - Moving Gaussian fiber laser: P = 3200 W, absorptivity η = 0.80, Gaussian spot radius a = 2.5 mm,
///   pinned at four corners (`Four corners pinned`, simulating shuttle slat-bed clamping), while the
///   real FabKit `Gantry` (263.5 kg carrying `CuttingHeadCarriage` + `CuttingHead`) traverses along
///   +X at `[v_cut]` directly above the FEA sheet on `PalletInside`.
/// - Parametric traverse speed sweep `[v_cut]`:
///   * Case 0 (v = 20 mm/s): higher line energy yields wider `fusion_width`, higher peak temperature,
///     and larger thermo-elastoplastic sheet warpage.
///   * Case 1 (v = 40 mm/s): doubling cut speed halves line energy, markedly shrinking
///     `fusion_width`, peak temperature, and thermo-elastoplastic sheet warpage `max_distortion`.
pub fn build() -> Project {
    let mut b = B::new(
        "Fiber laser sheet cutting - Gaussian HAZ width and thermal warpage (cases)",
        "3D thermo-elastoplastic thin-sheet fiber laser cutting simulation (`weld_process` with \
         `Gaussian surface` laser source and J2 plasticity, no filler bead) built on the \
         articulated FabKit `fibre_laser_cutting_machine` OpenUSD SimReady rigid-body hierarchy \
         (offline fallback: parametric `fibre_laser_shuttle`). The machine frame is positioned so \
         its `PalletInside` slat bed sits at z = 0 and the `CuttingHead` nozzle starts directly \
         above the laser cut entry on an 80 × 32 × 2 mm S355 steel sheet pinned at its four \
         corners; the real `Gantry` (263.5 kg) traverses along +X synchronously at `[v_cut]` \
         while auxiliary axes (`CuttingHeadCarriage`, `CuttingHead`, `Console`, doors, pallets) \
         are locked. Parametric cases sweep cutting traverse speed `[v_cut]` between Case 0 \
         (20 mm/s) and Case 1 (40 mm/s). Analytic checks (Adams 1958 2D thin-plate line-source \
         scaling): fusion kerf width scales inversely with speed as w_m ≈ 2·η·P / \
         (√(2πe)·ρ·c_p·h·v·ΔT_m); doubling traverse speed to 40 mm/s halves heat input per unit \
         length and significantly reduces both `LaserSheetCut | fusion_width` and thermal \
         warpage `max_distortion`. The surrounding laser-cutter machine and traversing gantry move \
         as synchronized kinematic scenery and do not exchange structural reaction forces with the \
         FE sheet.",
    );

    if let Some(steel) = find_builtin_material("steel_s355") {
        b.p.materials.push(steel);
    }

    b.note(
        60.0,
        35.0,
        "Gaussian fiber laser on 2 mm S355 sheet (67.2 mm cut): CornerPins + FiberLaserBeam -> SteelSheet2mm + AssistGasCooling/SlatBedContact -> LaserSheetCut.",
    );

    // 80 x 32 x 2 mm S355 thin steel sheet resting on PalletInside slat bed at z = 0
    let sheet = b.add(
        "fe_solid",
        "SteelSheet2mm",
        210.0,
        150.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(205.0e9)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("k", n(50.0)),
            ("cp", n(465.0)),
            ("alpha", n(1.18e-5)),
            ("T0", n(293.15)),
            ("gravity", no()),
        ],
    );
    let sheet_geom = GeometryAsset {
        name: "S355LaserSheet2mm".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.040, 0.0, 0.001]),
            size: pv3([0.080, 0.032, 0.002]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            all_iface("sheet"),
            plane_iface("slats", [0.040, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(sheet, sheet_geom, ElemShape::Tet4, 0.005, 0.002, 1.3);
    if let Some(c) = b.p.comp_mut(sheet) {
        c.material = Some("steel_s355".into());
    }

    let pins = b.add(
        "fixed_support",
        "CornerPins",
        70.0,
        110.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    let laser = b.add(
        "heat_source_moving",
        "FiberLaserBeam",
        70.0,
        195.0,
        &[
            ("heat_model", ch("Gaussian surface")),
            ("power", fc(3200.0)),
            ("eta", n(0.80)),
            ("speed", n(0.020)),
            ("start_pos", v3(0.0064, 0.0, 0.002)),
            ("end_pos", v3(0.0736, 0.0, 0.002)),
            ("a", n(0.0025)),
            ("b", n(0.0020)),
        ],
    );
    let gas_cool = b.add(
        "th_convection",
        "AssistGasCooling",
        380.0,
        255.0,
        &[("h", n(35.0)), ("area", n(0.00256)), ("Tf", fc(293.15))],
    );
    let slat_chill = b.add(
        "th_convection",
        "SlatBedContact",
        520.0,
        255.0,
        &[("h", n(40.0)), ("area", n(0.00256)), ("Tf", fc(293.15))],
    );

    let weld = b.add(
        "weld_process",
        "LaserSheetCut",
        430.0,
        150.0,
        &[
            ("material", ch("S355 structural steel")),
            ("elem_kind", ch("Hex8")),
            ("length", n(0.080)),
            ("width", n(0.032)),
            ("thickness", n(0.002)),
            ("bead_birth", no()),
            ("nx", i(20)),
            ("ny", i(20)),
            ("nz", i(2)),
            ("heat_model", ch("Gaussian surface")),
            ("power", n(3200.0)),
            ("eta", n(0.80)),
            ("speed", Value::Param("v_cut".into())),
            ("a", n(0.0025)),
            ("b", n(0.0020)),
            ("arc_dropout", no()),
            ("t_init", n(293.15)),
            ("h_conv", n(35.0)),
            ("h_fixture", n(40.0)),
            ("clamp_mode", ch("Four corners pinned")),
            ("t_cool", n(2.5)),
            ("dt", n(0.15)),
            ("record_frames", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(pins, "to", sheet, "slats");
    b.con(laser, "region", sheet, "sheet");
    b.con(sheet, "sheet", weld, "part");
    b.con(gas_cool, "surface", weld, "thermal");
    b.con(slat_chill, "surface", weld, "thermal");

    // Merge real FabKit fiber laser cutting machine so `PalletInside` top (z = 0.920) sits at
    // z = 0 and `CuttingHead` aligns over laser cut entry x0 = 0.0064 m.
    if let Some(fk) = merge_fabkit_into_project(
        &mut b.p,
        "fibre_laser_cutting_machine",
        &FabKitMergeOpts {
            pos: [-0.8939, -0.4570, -0.920],
            canvas_origin: [60.0, 380.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        // Plunge `CuttingHead` down -0.110 m (from Z_min = +0.115 m to +0.005 m) so the laser
        // nozzle hovers 3.0 mm above the 2 mm steel sheet instead of 11.3 cm up in mid-air.
        if let Some(hp) = fk.body_pos(&b.p, "CuttingHead") {
            if let Some(hid) = fk.body("CuttingHead") {
                b.p.set(hid, "pos", v3(hp[0], hp[1], hp[2] - 0.110));
            }
            if let Some(hjid) = fk.joint("CuttingHead") {
                if let Some((jp, _)) = fk.joint_pos_axis(&b.p, "CuttingHead") {
                    b.p.set(hjid, "pos", v3(jp[0], jp[1], jp[2] - 0.110));
                }
            }
        }
        // Lock all joints except the X-axis `Gantry` carrying the cutting head.
        for jname in fk.joints.keys() {
            if jname != "Gantry" {
                fk.lock_joint(&mut b.p, jname);
            }
        }
        // Drive `Gantry` across the exact 67.2 mm laser cut length (0 -> 0.0672 m over 0..3.36 s),
        // then hold stationary during post-cut cooling instead of overshooting past the 80 mm sheet.
        fk.set_motor(
            &mut b.p,
            "Gantry",
            "Position",
            FnSpec::Table { pts: vec![[0.0, 0.0], [3.36, 0.0672], [6.0, 0.0672]] },
        );
    } else if let Ok((asm, _)) = build_kit_asset(
        "fibre_laser_shuttle",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::identity(),
    ) {
        // Offline fallback when local FabKit OpenUSD cache is absent.
        b.p.assemblies.push(asm);
    }

    b.p.cases.cases = vec![
        Case { name: "Standard speed (20 mm/s, 70 kJ/m)".into(), active: true },
        Case { name: "High-speed cut (40 mm/s, 35 kJ/m)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "v_cut".into(),
        unit: "m/s".into(),
        description: "laser head traverse cutting speed".into(),
        values: vec![0.020, 0.040],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6.0;
    s.dt = 0.15;
    s.out_dt = 0.15;
    s.gravity = [0.0; 3];
    b.p
}

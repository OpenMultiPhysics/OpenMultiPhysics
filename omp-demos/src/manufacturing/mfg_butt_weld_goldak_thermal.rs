use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// 3D Goldak double-ellipsoid butt-weld plate (`weld_process`) with quiet element birth,
/// fixtured on the FabKit OpenUSD SimReady `welding_table` and `toggle_clamp` rigid-body
/// assemblies (with offline fallback to the parametric `weldment_butt_plate` CAD assembly).
///
/// Modelling note: the structural restraint of the weld solution is the wired `EndClamps` fixed support.
/// It is wired to both end-face interfaces of the coupon (`clamps` at x = 0 and `clamps_far` at
/// x = 80 mm), so the plate nodes on both end faces are pinned in x, y and z (`weld_process` leaves
/// its `clamp_mode` choice unused when a support is wired). The FabKit table and toggle clamp are
/// shown as scenery around the coupon.
///
/// Analytic checks (Rosenthal 1946; Goldak, Chakravarti & Bibby 1984; AWS/EN 1011-2):
/// - S355 structural steel butt-weld coupon (80 × 40 × 6 mm Hex8 mesh + 6 × 2 mm quiet weld bead),
///   torch power P = 3200 W, absorptivity η = 0.85 (Q_eff = 2720 W), travel speed v = 8 mm/s
///   along the 67.2 mm central seam (x ∈ [6.4, 73.6] mm), T_init = 293.15 K.
/// - At 700 °C (973.15 K), S355 conductivity k = 31.5 W/(m·K). The 3D semi-infinite Rosenthal
///   cooling time from 800 °C to 500 °C is:
///     t_{8/5,Rosenthal} = (η P) / (2 π k v) · (1/(T_500 − T_0) − 1/(T_800 − T_0))
///                       = (2720 / (2π · 31.5 · 0.008)) · (1/480 − 1/780) = 1.38 s.
///   Because the plate is 6 mm thick (finite-thickness transition), the 3D FE t_85 lies slightly
///   above the thick-plate Rosenthal baseline (~1.5–4.0 s), while peak centerline temperature
///   exceeds S355 solidus (1713.15 K).
/// - Case 0 (Nominal continuous weld: drop_start = 0.90, drop_end = 0.92, 98% powered seam)
///   produces near-complete seam fusion (melt_length ≈ 65–66 mm of 67.2 mm), whereas Case 1
///   (Mid-seam arc-loss fault: drop_start = 0.30, drop_end = 0.70, 40% arc dropout) cuts the
///   fused length to melt_length ≈ 40 mm, clearly exposing the incomplete-fusion defect.
pub fn build() -> Project {
    let mut b = B::new(
        "Butt-weld Goldak 3D thermal & arc-loss fault (cases)",
        "3D staggered thermo-elastoplastic butt-weld simulation (`weld_process`, Hex8 mesh with \
         quiet weld-bead element birth and J2 radial-return plasticity) fixtured on a steel \
         welding table (`welding_table`) with a toggle clamp (`toggle_clamp`) holding the coupon \
         edge (offline fallback: parametric `weldment_butt_plate` CAD assembly). A moving Goldak \
         double-ellipsoid arc (P = 3200 W, η = 0.85, Q_eff = 2720 W, v = 8 mm/s, a = 3 mm, \
         b = 2.5 mm, c_f = 2 mm, c_r = 6 mm) traverses an 80 × 40 × 6 mm S355 structural steel \
         butt-weld coupon clamped at both ends (the restraint is the `EndClamps` fixed support wired \
         to the two end faces of the coupon, x = 0 and x = 80 mm; the FabKit fixture is shown \
         scenery). Parametric cases \
         compare Case 0 (nominal continuous weld across 98% of the 67.2 mm seam) against Case 1 (mid-seam arc-loss fault \
         from 30% to 70% of travel). Analytic checks (Rosenthal 1946; Goldak et al. 1984): at \
         k(700 °C) = 31.5 W/(m·K), the 3D semi-infinite Rosenthal baseline cooling time is \
         t_85 = (η·P)/(2π·k·v)·(1/480 − 1/780) = 1.38 s (finite 6 mm plate yields slightly slower \
         cooling above 1.38 s), centerline T_max exceeds S355 solidus (1713.15 K), and Case 1 arc \
         loss reduces `ButtWeld | melt_length` by ~40% relative to Case 0.",
    );

    if let Some(steel) = find_builtin_material("steel_s355") {
        b.p.materials.push(steel);
    }

    b.note(
        60.0,
        35.0,
        "Goldak 3D butt weld on S355 plate (80x40x6 mm, Q_eff = 2720 W, v = 8 mm/s): PlateClamp + GoldakArc -> S355ButtPlate + AirConvection/FixtureChill -> ButtWeld.",
    );

    // S355 structural steel butt-weld coupon (80 x 40 x 6 mm, bottom face flush on WeldingTable at z = 0)
    let plate = b.add(
        "fe_solid",
        "S355ButtPlate",
        210.0,
        140.0,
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
    let plate_geom = GeometryAsset {
        name: "S355ButtCoupon".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.040, 0.0, 0.003]),
            size: pv3([0.080, 0.040, 0.006]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            all_iface("plate"),
            plane_iface("clamps", [0.0, 0.0, 0.003], [-1.0, 0.0, 0.0]),
            plane_iface("clamps_far", [0.080, 0.0, 0.003], [1.0, 0.0, 0.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(plate, plate_geom, ElemShape::Tet4, 0.006, 0.003, 1.3);
    if let Some(c) = b.p.comp_mut(plate) {
        c.material = Some("steel_s355".into());
    }

    let clamp_bc = b.add(
        "fixed_support",
        "EndClamps",
        70.0,
        105.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    let arc = b.add(
        "heat_source_moving",
        "GoldakArc",
        70.0,
        185.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", fc(3200.0)),
            ("eta", n(0.85)),
            ("speed", n(0.008)),
            ("start_pos", v3(0.0064, 0.0, 0.006)),
            ("end_pos", v3(0.0736, 0.0, 0.006)),
            ("a", n(0.003)),
            ("b", n(0.0025)),
            ("c_f", n(0.002)),
            ("c_r", n(0.006)),
            ("f_f", n(0.6)),
        ],
    );
    let air_conv = b.add(
        "th_convection",
        "AirConvection",
        380.0,
        245.0,
        &[("h", n(20.0)), ("area", n(0.0032)), ("Tf", fc(293.15))],
    );
    let fix_chill = b.add(
        "th_convection",
        "FixtureChill",
        520.0,
        245.0,
        &[("h", n(200.0)), ("area", n(0.0032)), ("Tf", fc(293.15))],
    );

    let weld = b.add(
        "weld_process",
        "ButtWeld",
        430.0,
        140.0,
        &[
            ("material", ch("S355 structural steel")),
            ("elem_kind", ch("Hex8")),
            ("length", n(0.080)),
            ("width", n(0.040)),
            ("thickness", n(0.006)),
            ("bead_birth", yes()),
            ("bead_width", n(0.006)),
            ("bead_height", n(0.002)),
            ("nx", i(16)),
            ("ny", i(8)),
            ("nz", i(2)),
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", n(3200.0)),
            ("eta", n(0.85)),
            ("speed", n(0.008)),
            ("a", n(0.003)),
            ("b", n(0.0025)),
            ("c_f", n(0.002)),
            ("c_r", n(0.006)),
            ("f_f", n(0.6)),
            ("arc_dropout", yes()),
            ("dropout_frac_start", Value::Param("drop_start".into())),
            ("dropout_frac_end", Value::Param("drop_end".into())),
            ("t_init", n(293.15)),
            ("h_conv", n(20.0)),
            ("h_fixture", n(200.0)),
            ("t_cool", n(4.0)),
            ("dt", n(0.4)),
            ("record_frames", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(clamp_bc, "to", plate, "clamps");
    b.con(clamp_bc, "to", plate, "clamps_far");
    b.con(arc, "region", plate, "plate");
    b.con(plate, "plate", weld, "part");
    b.con(air_conv, "surface", weld, "thermal");
    b.con(fix_chill, "surface", weld, "thermal");

    // Load FabKit OpenUSD SimReady welding table (top deck at local z = 0.850 m -> world z = 0.000 m
    // flush beneath the S355 plate Z = [0, 0.006]) and toggle clamp rotated +90 deg onto the +Y plate
    // flange (y = +0.098 base -> arm tip at y = +0.013 m, completely clear of the y = 0 weld seam).
    let table_loaded = merge_fabkit_into_project(
        &mut b.p,
        "welding_table",
        &FabKitMergeOpts {
            pos: [0.0, 0.0, -0.850],
            canvas_origin: [80.0, 355.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some();

    let clamp_loaded = if let Some(clamp) = merge_fabkit_into_project(
        &mut b.p,
        "toggle_clamp",
        &FabKitMergeOpts {
            prefix: "Clamp_".into(),
            pos: [0.040, 0.098, 0.0],
            rot_deg: [0.0, 0.0, 90.0],
            canvas_origin: [320.0, 355.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        for j in ["Handle", "ClampArm", "LinkBar_01", "LinkBar_02"] {
            clamp.lock_joint(&mut b.p, j);
        }
        true
    } else {
        false
    };

    // Offline fallback when FabKit cache is absent: attach parametric SimReady butt-weld plate pair.
    if !table_loaded && !clamp_loaded {
        let mut ov = BTreeMap::new();
        ov.insert("length".into(), 0.12);
        ov.insert("plate_width".into(), 0.05);
        ov.insert("plate_thickness".into(), 0.006);
        ov.insert("bead_width".into(), 0.008);
        if let Ok((asm, _)) = build_kit_asset(
            "weldment_butt_plate",
            SizePreset::Default,
            &ov,
            Transform3D::identity(),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    b.p.cases.cases = vec![
        Case { name: "Nominal continuous weld".into(), active: true },
        Case { name: "Mid-seam arc-loss fault (30–70%)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "drop_start".into(),
            unit: "-".into(),
            description: "arc-loss start fraction along weld seam".into(),
            values: vec![0.90, 0.30],
        },
        CaseParam {
            name: "drop_end".into(),
            unit: "-".into(),
            description: "arc-loss recovery fraction along weld seam".into(),
            values: vec![0.92, 0.70],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 12.4;
    s.dt = 0.4;
    s.out_dt = 0.4;
    s.gravity = [0.0; 3];
    b.p
}

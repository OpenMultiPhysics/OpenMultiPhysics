use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Structural fillet-welded T-joint distortion and clamping-restraint trade-off (`weld_process`),
/// supported by the FabKit OpenUSD SimReady `weld_positioner` tilt-and-rotate table (with offline
/// fallback to the parametric `weldment_tjoint` CAD assembly).
///
/// Modelling notes: only the flange plate with its 6 x 3 mm fillet bead is modelled (the web plate of
/// a full T-joint is not meshed). The clamping that drives `max_distortion` / residual stress comes
/// from the fixed supports wired to the flange: `FlangeClamp` pins the x = 0 end face (`clamp_end`)
/// in both cases, and `FarEndClamp` on the x = 90 mm end face (`far_end`) pins x, y and z where the
/// case parameter `far_clamp` is 1 and is free where it is 0 (`weld_process` leaves its
/// `clamp_mode` choice unused when supports are wired).
///
/// Analytic checks (Masubuchi 1980, *Analysis of Welded Structures*; Radaj 1992; Rosenthal 1946):
/// - S355 structural steel coupon (90 × 50 × 8 mm Hex8 + 6 × 3 mm quiet fillet-bead birth),
///   Goldak arc P = 2800 W, η = 0.80 (Q_eff = 2240 W), v = 8 mm/s, T_init = 293.15 K.
/// - Rosenthal 3D cooling-time baseline at k(700 °C) = 31.5 W/(m·K):
///     t_{8/5,Rosenthal} = (0.80 · 2800) / (2π · 31.5 · 0.008) · (1/480 − 1/780) = 1.13 s.
/// - Classic welding distortion vs. residual-stress restraint trade-off:
///   * Case 0 (`far_clamp` = 0, cantilever: only `FlangeClamp` at x = 0): free end bows upward due to top-surface thermal
///     contraction, producing larger `max_distortion` with lower mechanical restraint.
///   * Case 1 (`far_clamp` = 1, ends clamped: `FlangeClamp` and `FarEndClamp`): rigid end clamping strongly suppresses free-end bending
///     distortion (`max_distortion` drops sharply vs Case 0) while trapping yield-level
///     tensile residual von Mises stress near S355 yield (σ_y = 355 MPa) and higher
///     equivalent plastic strain `max_plastic_strain`.
pub fn build() -> Project {
    let mut b = B::new(
        "Fillet weld bead on a T-joint flange: distortion and clamping restraint (cases)",
        "Thermo-elastoplastic J2 welding distortion and residual-stress benchmark (`weld_process`, \
         Hex8 staggered thermal + quiet bead-birth plasticity) mounted atop a 2-axis tilt/rotate \
         weld positioner (`weld_positioner` with `TiltHead` locked at flat pose and `Faceplate` \
         holding steady during welding before post-weld indexing; offline fallback: parametric \
         `weldment_tjoint` CAD assembly). A Goldak double-ellipsoid fillet weld (P = 2800 W, \
         η = 0.80, Q_eff = 2240 W, v = 8 mm/s) deposits a 6 × 3 mm S355 steel bead along a \
         90 × 50 × 8 mm flange plate (flange plate only: the web plate and the clamp jaw are \
         drawn for orientation, not meshed or coupled; the clamp \
         restraint comes from the wired fixed supports: `FlangeClamp` pins the x = 0 end face, \
         `FarEndClamp` pins the x = 90 mm end face when `[far_clamp]` = 1). Parametric cases compare \
         clamping restraint via `[far_clamp]`: Case 0 (`far_clamp` = 0, cantilever clamped at \
         x = 0 only) allows free-end thermal bowing, whereas Case 1 (`far_clamp` = 1, both ends \
         clamped) locks both ends to demonstrate the classic welding trade-off \
         (Masubuchi 1980; Radaj 1992). Analytic checks: 3D Rosenthal cooling baseline is \
         t_85 = 1.13 s at k(700 °C) = 31.5 W/(m·K); clamping both ends markedly reduces \
         `TJointWeld | max_distortion` while elevating locked-in residual von Mises stress toward \
         S355 yield (355 MPa) and increasing plastic strain. The surrounding 2-axis weld positioner \
         serves as synchronized moving scenery and does not exchange structural loads with the \
         FE T-joint.",
    );

    if let Some(steel) = find_builtin_material("steel_s355") {
        b.p.materials.push(steel);
    }

    b.note(
        60.0,
        35.0,
        "S355 T-joint fillet weld on horizontal WeldPositioner faceplate: FlangeClamp + FarEndClamp + FilletArc -> TJointFlange + AirConvection/PositionerChill -> TJointWeld.",
    );

    // S355 T-joint flange plate (90 x 50 x 8 mm, Z = [0, 0.008] seated squarely on horizontal Faceplate top at Z = 0)
    let plate = b.add(
        "fe_solid",
        "TJointFlange",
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
        name: "S355TJointFlange".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.045, 0.0, 0.004]),
            size: pv3([0.090, 0.050, 0.008]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            all_iface("plate"),
            plane_iface("clamp_end", [0.0, 0.0, 0.004], [-1.0, 0.0, 0.0]),
            plane_iface("far_end", [0.090, 0.0, 0.004], [1.0, 0.0, 0.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(plate, plate_geom, ElemShape::Tet4, 0.006, 0.003, 1.3);
    if let Some(c) = b.p.comp_mut(plate) {
        c.material = Some("steel_s355".into());
    }

    // Web of the T-joint and the jaw at the clamped end: drawn only, not meshed, no thermal or contact coupling.
    for (name, col, center, size) in [
        ("TJointWeb", 330.0, [0.045, 0.007, 0.028], [0.090, 0.008, 0.040]),
        ("ClampJaw", 450.0, [-0.008, 0.0, 0.006], [0.016, 0.060, 0.012]),
    ] {
        let part = b.add("body", name, col, 60.0, &[("fixed", yes()), ("pos", v3(center[0], center[1], center[2]))]);
        b.set_geom(part, box_asset(name, [0.0; 3], size, [0.0; 3]));
        if let Some(c) = b.p.comp_mut(part) {
            c.material = Some("steel_s355".into());
        }
    }

    let clamp_bc = b.add(
        "fixed_support",
        "FlangeClamp",
        70.0,
        105.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    // Far end of the flange: pinned only where the case parameter `far_clamp` is non-zero.
    let far_clamp_bc = b.add(
        "fixed_support",
        "FarEndClamp",
        335.0,
        105.0,
        &[
            ("cx", Value::Param("far_clamp".into())),
            ("cy", Value::Param("far_clamp".into())),
            ("cz", Value::Param("far_clamp".into())),
        ],
    );
    let arc = b.add(
        "heat_source_moving",
        "FilletArc",
        70.0,
        185.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", fc(2800.0)),
            ("eta", n(0.80)),
            ("speed", n(0.008)),
            ("start_pos", v3(0.0072, 0.0, 0.008)),
            ("end_pos", v3(0.0828, 0.0, 0.008)),
            ("a", n(0.0035)),
            ("b", n(0.0030)),
            ("c_f", n(0.0025)),
            ("c_r", n(0.0070)),
            ("f_f", n(0.6)),
        ],
    );
    let air_conv = b.add(
        "th_convection",
        "AirConvection",
        380.0,
        245.0,
        &[("h", n(20.0)), ("area", n(0.0045)), ("Tf", fc(293.15))],
    );
    let pos_chill = b.add(
        "th_convection",
        "PositionerChill",
        520.0,
        245.0,
        &[("h", n(300.0)), ("area", n(0.0045)), ("Tf", fc(293.15))],
    );

    let weld = b.add(
        "weld_process",
        "TJointWeld",
        430.0,
        140.0,
        &[
            ("material", ch("S355 structural steel")),
            ("elem_kind", ch("Hex8")),
            ("length", n(0.090)),
            ("width", n(0.050)),
            ("thickness", n(0.008)),
            ("bead_birth", yes()),
            ("bead_width", n(0.006)),
            ("bead_height", n(0.003)),
            ("nx", i(14)),
            ("ny", i(8)),
            ("nz", i(2)),
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", n(2800.0)),
            ("eta", n(0.80)),
            ("speed", n(0.008)),
            ("a", n(0.0035)),
            ("b", n(0.0030)),
            ("c_f", n(0.0025)),
            ("c_r", n(0.0070)),
            ("f_f", n(0.6)),
            ("arc_dropout", no()),
            ("t_init", n(293.15)),
            ("h_conv", n(20.0)),
            ("h_fixture", n(300.0)),
            ("t_cool", n(5.0)),
            ("dt", n(0.4)),
            ("record_frames", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(clamp_bc, "to", plate, "clamp_end");
    b.con(far_clamp_bc, "to", plate, "far_end");
    b.con(arc, "region", plate, "plate");
    b.con(plate, "plate", weld, "part");
    b.con(air_conv, "surface", weld, "thermal");
    b.con(pos_chill, "surface", weld, "thermal");

    // Load FabKit OpenUSD SimReady 2-axis weld positioner and pre-pose TiltHead by -90 deg about X
    // (within its [-90, +45] deg limit) so the 1.0 m diameter Faceplate lies completely HORIZONTAL
    // with its flat top surface flush at world z = 0.000 m, centered at (0.045, 0.0) under TJointWeld.
    let pos_loaded = if let Some(pos) = merge_fabkit_into_project(
        &mut b.p,
        "weld_positioner",
        &FabKitMergeOpts {
            pos: [0.045, 0.364, -0.9354],
            canvas_origin: [140.0, 355.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        if let Some(pivot) = pos.body_pos(&b.p, "TiltHead") {
            if let Some(tid) = pos.body("TiltHead") {
                b.p.set(tid, "rot", v3(-90.0, 0.0, 0.0));
            }
            if let Some(fp_pos) = pos.body_pos(&b.p, "Faceplate") {
                let dp = [fp_pos[0] - pivot[0], fp_pos[1] - pivot[1], fp_pos[2] - pivot[2]];
                // R_x(-90 deg) * [dx, dy, dz] = [dx, dz, -dy]
                let new_fp = [pivot[0] + dp[0], pivot[1] + dp[2], pivot[2] - dp[1]];
                if let Some(fid) = pos.body("Faceplate") {
                    b.p.set(fid, "pos", v3(new_fp[0], new_fp[1], new_fp[2]));
                    b.p.set(fid, "rot", v3(-90.0, 0.0, 0.0));
                }
                if let Some(fjid) = pos.joint("Faceplate") {
                    b.p.set(fjid, "pos", v3(new_fp[0], new_fp[1], new_fp[2]));
                    b.p.set(fjid, "axis", v3(0.0, 0.0, -1.0));
                }
            }
        }
        pos.lock_joint(&mut b.p, "TiltHead");
        pos.lock_joint(&mut b.p, "Faceplate");
        true
    } else {
        false
    };

    // Offline fallback when FabKit cache is absent: attach parametric SimReady T-joint assembly.
    if !pos_loaded {
        let mut ov = BTreeMap::new();
        ov.insert("length".into(), 0.12);
        ov.insert("flange_width".into(), 0.08);
        ov.insert("web_height".into(), 0.06);
        ov.insert("plate_thickness".into(), 0.008);
        ov.insert("fillet_leg".into(), 0.006);
        if let Ok((asm, _)) = build_kit_asset(
            "weldment_tjoint",
            SizePreset::Default,
            &ov,
            Transform3D::identity(),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    b.p.cases.cases = vec![
        Case::new("Unrestrained cantilever (x=0 fixed)"),
        Case::new("High-restraint both ends clamped"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "far_clamp".into(),
        unit: "-".into(),
        description: "far-end clamp FarEndClamp at x = 90 mm (0 = free end, non-zero = pinned)".into(),
        values: vec![0.0, 1.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 14.5;
    s.dt = 0.4;
    s.out_dt = 0.4;
    s.gravity = [0.0; 3];
    b.p
}

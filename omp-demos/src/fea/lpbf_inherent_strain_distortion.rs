use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// LPBF Ti-6Al-4V cantilever inherent-strain distortion, sacrificial support-release springback,
/// per-layer recoater-blade clearance screening, and iterative pre-distortion compensation
/// using the native `am_lpbf` solver paired with the parametric `lpbf_metal_printer` CAD assembly.
///
/// Analytic checks (Keller & Ploshikhin 2014; Liang et al. 2018):
/// - 3D Hex8 Ti-6Al-4V cantilever overhang (L = 40 mm, W = 8 mm, H = 12 mm, E = 114 GPa,
///   ν = 0.34, σ_y = 950 MPa, 4 activated layers, 40 µm powder layer thickness) with
///   sacrificial overhang support removal.
/// - Linear inherent-strain scaling: both post-release tip distortion `max_displacement` and
///   residual `max_vm_stress` scale directly with the imposed inherent shrinkage strain tensor
///   ε* = (ε*_xx, ε*_yy, ε*_zz). Comparing Case 0 (as-built cold build plate, ε*_xx = −0.0040,
///   ε*_yy = −0.0020) against Case 1 (preheated stress-reduced build plate, ε*_xx = −0.0018,
///   ε*_yy = −0.0009) cuts peak curling distortion and residual stress by 2.22×.
/// - Recoater-blade clearance: `recoater_min_clearance = 40 µm − recoater_max_upward` screens
///   every activated layer for blade interference.
/// - Pre-distortion compensation (`compensate = true`, 4 iterations, α = 1.0) drives
///   `compensated_max_error` down by > 2 orders of magnitude relative to uncompensated distortion.
pub fn build() -> Project {
    let mut b = B::new(
        "LPBF inherent-strain cantilever - support release, recoater clearance & compensation",
        "Native 3D Hex8 Laser Powder-Bed Fusion (`am_lpbf`) layer-by-layer inherent-strain FEM \
         paired with the parametric `lpbf_metal_printer` SimReady CAD assembly. A 40 × 8 × 12 mm \
         Ti-6Al-4V cantilever overhang (E = 114 GPa, ν = 0.34, σ_y = 950 MPa) is built across 4 \
         incremental element-birth layers (40 µm physical powder layer thickness) with anisotropic \
         inherent plastic strain (`[eps_xx]`, `[eps_yy]`, ε*_zz = −0.001), followed by sacrificial \
         support cut-off springback, per-layer recoater-blade interference screening, and 4-step \
         fixed-point geometric pre-distortion compensation. Parametric cases compare Case 0 \
         (as-built cold build plate, ε*_xx = −0.0040) against Case 1 (preheated stress-relieved \
         plate, ε*_xx = −0.0018). Analytic checks (Keller & Ploshikhin 2014; Liang et al. 2018): \
         released distortion and residual von Mises stress drop by ~2.2× with preheating, \
         `LpbfCantilever | recoater_min_clearance = 40 µm − recoater_max_upward` checks blade \
         clearance per layer, and 4 compensation iterations reduce `compensated_max_error` by > 100×. The `CantileverPart` FE part supplies the build size and the alloy constants to `am_lpbf`, which meshes its own layered Hex8 grid and emits the deformed 3D cantilever mesh (fields: displacement and von Mises stress) inside the printer chamber assembly.",
    );

    if let Some(ti) = find_builtin_material("ti_6al_4v") {
        b.p.materials.push(ti);
    }

    b.note(
        60.0,
        35.0,
        "Ti-6Al-4V LPBF cantilever (40x8x12 mm, 4 layers): BuildPlateAnchor -> CantileverPart + HeatedBed -> LpbfCantilever (cold -0.004 vs preheated -0.0018).",
    );

    // 40 x 8 x 12 mm Ti-6Al-4V cantilever overhang seated flush on top of Z-Elevator Build Plate (z_bp_top = 0.9070 m)
    let z_plate_top = 0.9070;
    let part = b.add(
        "fe_solid",
        "CantileverPart",
        210.0,
        200.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(114.0e9)),
            ("nu", n(0.34)),
            ("rho", n(4430.0)),
            ("k", n(6.7)),
            ("cp", n(526.0)),
            ("alpha", n(9.0e-6)),
            ("T0", n(473.15)),
            ("gravity", no()),
        ],
    );
    let part_geom = GeometryAsset {
        name: "Ti64CantileverOverhang".into(),
        dim: GeomDim::D3,
        features: vec![
            // Anchor leg (x = -0.020..-0.006, full height 12 mm)
            geom_union(GeomOp::Box {
                center: pv3([-0.013, 0.0, z_plate_top + 0.006]),
                size: pv3([0.014, 0.008, 0.012]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Upper cantilever beam arm (x = -0.020..+0.020, top 8 mm)
            geom_union(GeomOp::Box {
                center: pv3([0.0, 0.0, z_plate_top + 0.008]),
                size: pv3([0.040, 0.008, 0.008]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Sacrificial tooth support legs beneath overhang (z_plate_top..z_plate_top+4 mm)
            geom_union(GeomOp::Box {
                center: pv3([0.004, 0.0, z_plate_top + 0.002]),
                size: pv3([0.002, 0.008, 0.004]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.016, 0.0, z_plate_top + 0.002]),
                size: pv3([0.002, 0.008, 0.004]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        interfaces: vec![
            all_iface("part"),
            plane_iface("build_plate", [0.0, 0.0, z_plate_top], [0.0, 0.0, -1.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Hex8, 0.004, 0.002, 1.3);
    if let Some(c) = b.p.comp_mut(part) {
        c.material = Some("ti_6al_4v".into());
    }

    let clamp = b.add(
        "fixed_support",
        "BuildPlateAnchor",
        70.0,
        200.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    let bed_temp = b.add(
        "th_temperature",
        "HeatedBed",
        430.0,
        335.0,
        &[("T", fc(473.15))],
    );

    let lpbf = b.add(
        "am_lpbf",
        "LpbfCantilever",
        430.0,
        200.0,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("3D Hex8")),
            ("specimen", ch("Cantilever overhang")),
            ("length", n(0.040)),
            ("width", n(0.008)),
            ("height", n(0.012)),
            ("nx", i(12)),
            ("ny", i(2)),
            ("n_layers", i(4)),
            ("layer_thickness", n(4.0e-5)),
            ("eps_xx", Value::Param("eps_xx".into())),
            ("eps_yy", Value::Param("eps_yy".into())),
            ("eps_zz", n(-0.001)),
            ("release_supports", yes()),
            ("compensate", yes()),
            ("comp_iters", i(4)),
            ("comp_alpha", n(1.0)),
        ],
    );
    if let Some(c) = b.p.comp_mut(lpbf) {
        c.size = Some([140.0, 78.0]);
    }
    b.con(clamp, "to", part, "build_plate");
    b.con(part, "part", lpbf, "part");
    b.con(bed_temp, "node", lpbf, "thermal");

    // Attach parametric SimReady LPBF metal printer CAD assembly for 3D visualization.
    if let Ok((asm, _)) = build_kit_asset(
        "lpbf_metal_printer",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::identity(),
    ) {
        b.p.assemblies.push(asm);
    }

    b.p.cases.cases = vec![
        Case { name: "As-built cold plate (ε*_xx = −0.0040)".into(), active: true },
        Case { name: "Preheated stress-reduced (ε*_xx = −0.0018)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "eps_xx".into(),
            unit: "-".into(),
            description: "longitudinal inherent shrinkage strain".into(),
            values: vec![-0.0040, -0.0018],
        },
        CaseParam {
            name: "eps_yy".into(),
            unit: "-".into(),
            description: "transverse inherent shrinkage strain".into(),
            values: vec![-0.0020, -0.0009],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

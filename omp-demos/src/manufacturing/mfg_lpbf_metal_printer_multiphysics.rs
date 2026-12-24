use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::materials::find_builtin_material;
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Parametric LPBF metal powder-bed fusion printer (`lpbf_metal_printer` CAD assembly) with
/// native `am_lpbf` 3D Hex8 layer-birth inherent-strain FEM, sacrificial support springback,
/// recoater-blade clearance screening, and iterative fixed-point pre-distortion compensation.
///
/// Analytic checks (Keller & Ploshikhin 2014; Liang et al. 2018):
/// - 3D Hex8 Ti-6Al-4V cantilever overhang specimen (L = 40 mm, W = 8 mm, H = 10 mm, 4 lumped
///   super-layers of 2.5 mm each (about 62 physical 40 µm powder layers per super-layer); the
///   40 µm `layer_thickness` is used only by the recoater-clearance screen) with sacrificial overhang supports cut after build.
/// - Linear inherent-strain scaling: post-release distortion `max_displacement` and residual
///   `max_vm_stress` scale linearly with the applied anisotropic inherent strain tensor ε*, so
///   reducing ε*_xx from −0.005 (Case 0, aggressive cold-plate scan) to −0.002 (Case 1, preheated
///   stress-reduced scan) reduces tip curling and residual stress by exactly 2.5×.
/// - Recoater-blade clearance diagnostic: `recoater_min_clearance = layer_thickness − recoater_max_upward`
///   screens each activated layer against the 40 µm powder layer (`recoater_collision_risk = 1` if
///   upward curl reaches or exceeds 40 µm).
/// - Fixed-point geometric pre-distortion compensation (4 iterations, α = 1.0): converges
///   `compensated_max_error` down by > 2 orders of magnitude relative to uncompensated `max_displacement`
///   (a linear model without scatter; hardware improves shape error by a much smaller factor).
pub fn build() -> Project {
    let mut b = B::new(
        "LPBF metal printer - layer-birth inherent strain, recoater clearance & compensation (cases)",
        "Native 3D Hex8 Laser Powder-Bed Fusion (`am_lpbf`) inherent-strain thermomechanical build \
         simulation paired with the parametric `lpbf_metal_printer` SimReady CAD assembly. Four \
         lumped super-layers (2.5 mm each, about 62 physical 40 µm powder layers per super-layer) \
         of a 40 × 8 × 10 mm Ti-6Al-4V cantilever overhang (E = 114 GPa, ν = 0.34, \
         σ_y = 950 MPa) are activated incrementally with anisotropic inherent plastic strain \
         ([eps_xx], [eps_yy], ε*_zz = −0.001), followed by sacrificial overhang support cut-off \
         springback, recoater-blade interference screening of the upward curl against the 40 µm powder \
         layer (screen only, not a per-powder-layer simulation), and 4-iteration fixed-point geometric pre-distortion compensation (α = 1.0). \
         Parametric cases compare Case 0 (aggressive cold-plate scan ε*_xx = −0.005) against \
         Case 1 (preheated low-stress scan ε*_xx = −0.002). Analytic checks (Keller & Ploshikhin \
         2014; Liang et al. 2018): released distortion and von Mises stress scale by 2.5× between \
         cases, `recoater_min_clearance = 40 µm − recoater_max_upward` directly flags blade-crash \
         margin, and 4 compensation iterations reduce `compensated_max_error` by > 100×. That is the fixed point \
         of a linear model without process scatter; a real machine typically improves shape error only by a \
         small factor (of order 2 to 5).",
    );

    if let Some(ti) = find_builtin_material("ti_6al_4v") {
        b.p.materials.push(ti);
    }

    b.note(
        60.0,
        35.0,
        "LPBF printer build-chamber study (40x8x10 mm bounding-box cantilever coupon on Z-elevator plate Z = 0.907 m): BuildPlateClamp -> LpbfBuildPart + BuildPlateHeater -> LpbfBuild.",
    );

    // 40 x 8 x 10 mm Ti-6Al-4V T-cantilever qualification coupon seated flush on top of Z-Elevator Build Plate
    // (lpbf_metal_printer Default preset: build_plate center Z = 0.8895 m, thickness = 0.035 m -> top face Z = 0.9070 m)
    let z_plate_top = 0.9070;
    let part = b.add(
        "fe_solid",
        "LpbfBuildPart",
        210.0,
        200.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(114.0e9)),
            ("nu", n(0.34)),
            ("rho", n(4430.0)),
            ("k", n(6.7)),
            ("cp", n(526.0)),
            ("alpha", n(9.0e-6)),
            ("T0", n(453.15)),
            ("gravity", no()),
        ],
    );
    let part_geom = GeometryAsset {
        name: "LpbfQualificationCoupon".into(),
        dim: GeomDim::D3,
        features: vec![
            // Solid anchor pedestal (x = -0.020..-0.008, full 10 mm height)
            geom_union(GeomOp::Box {
                center: pv3([-0.014, 0.0, z_plate_top + 0.005]),
                size: pv3([0.012, 0.008, 0.010]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Upper cantilevered deck (x = -0.020..+0.020, top 5.5 mm)
            geom_union(GeomOp::Box {
                center: pv3([0.0, 0.0, z_plate_top + 0.00725]),
                size: pv3([0.040, 0.008, 0.0055]),
                rot_deg: pv3([0.0; 3]),
            }),
            // Three thin sacrificial support fins beneath overhang (x = 0.000, 0.009, 0.018)
            geom_union(GeomOp::Box {
                center: pv3([0.000, 0.0, z_plate_top + 0.00225]),
                size: pv3([0.0018, 0.008, 0.0045]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.009, 0.0, z_plate_top + 0.00225]),
                size: pv3([0.0018, 0.008, 0.0045]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_union(GeomOp::Box {
                center: pv3([0.018, 0.0, z_plate_top + 0.00225]),
                size: pv3([0.0018, 0.008, 0.0045]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        interfaces: vec![
            all_iface("part"),
            plane_iface("build_plate", [0.0, 0.0, z_plate_top], [0.0, 0.0, -1.0]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.004, 0.002, 1.3);
    if let Some(c) = b.p.comp_mut(part) {
        c.material = Some("ti_6al_4v".into());
    }

    let clamp = b.add(
        "fixed_support",
        "BuildPlateClamp",
        70.0,
        200.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    let bed_temp = b.add(
        "th_temperature",
        "BuildPlateHeater",
        430.0,
        335.0,
        &[("T", fc(453.15))],
    );

    let lpbf = b.add(
        "am_lpbf",
        "LpbfBuild",
        430.0,
        200.0,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("3D Hex8")),
            ("specimen", ch("Cantilever overhang")),
            ("length", n(0.040)),
            ("width", n(0.008)),
            ("height", n(0.010)),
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

    // Attach parametric SimReady LPBF metal powder-bed fusion printer CAD assembly.
    if let Ok((asm, _)) = build_kit_asset(
        "lpbf_metal_printer",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::identity(),
    ) {
        b.p.assemblies.push(asm);
    }

    b.p.cases.cases = vec![
        Case::new("High-stress cold scan (ε*_xx = −0.005)"),
        Case::new("Preheated low-stress scan (ε*_xx = −0.002)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "eps_xx".into(),
            unit: "-".into(),
            description: "longitudinal inherent shrinkage strain".into(),
            values: vec![-0.005, -0.002],
        },
        CaseParam {
            name: "eps_yy".into(),
            unit: "-".into(),
            description: "transverse inherent shrinkage strain".into(),
            values: vec![-0.0025, -0.001],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

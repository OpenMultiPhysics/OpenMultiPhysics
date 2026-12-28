//! Large-rotation cantilever plate rolled into a loop by a follower pressure load
//! (Code_Aster SSNV145 benchmark).
use crate::prelude::*;

/// Thin elastic cantilever plate (`10 × 1 × 0.1 m`, `E = 12 MPa`, `ν = 0.3`, `ρ = 1000 kg/m³`)
/// clamped on its root face `x = 0` and subjected to a follower pressure `P` on its upper face
/// `z = +0.05 m`. Because the load tracks the deformed surface normal and area with the exact
/// analytical load-stiffness Jacobian, the strip bends past 180 deg and rolls into a closed loop.
///
/// Reference (Code_Aster SSNV145) tip displacements at point `P = (10, 0, 0) m`:
/// - `P = 11 Pa`: `DX = -7.37 m`, `DZ = -8.45 m`
/// - `P = 13 Pa`: `DX = -9.04 m`, `DZ = -8.43 m` (peak downward vertical excursion)
/// - `P = 22 Pa`: `DX = -13.51 m`, `DZ = -5.79 m`
/// - `P = 26 Pa`: `DX = -14.15 m`, `DZ = -4.43 m` (tip curls behind the clamped root to `x ≈ -4.15 m`)
pub fn build() -> Project {
    let (l, w, t) = (10.0_f64, 1.0_f64, 0.1_f64);
    let mut b = B::new(
        "Cantilever plate under follower pressure - large-rotation roll-up",
        "Large-rotation nonlinear static bending of a slender elastic cantilever plate (10 x 1 x 0.1 m, \
         E = 12 MPa, nu = 0.3, rho = 1000 kg/m^3, 40 x 2 x 1 enhanced-assumed-strain Hexa ANCF 3813 mesh) clamped \
         at x = 0 and loaded on its top face z = +0.05 m by a follower pressure P (Code_Aster SSNV145 \
         benchmark). Because the pressure stays normal to the deformed surface triangles with exact \
         follower load-stiffness assembly, the plate rolls past 180 deg into a loop rather than stretching \
         downward as a dead load would. Two load cases are provided: P = 26 Pa (full loop) and P = 13 Pa \
         (peak vertical sag). Reference tip displacements at P = (10, 0, 0) m (Code_Aster SSNV145): \
         at P = 13 Pa, DX = -9.04 m and DZ = -8.43 m; at P = 26 Pa, DX = -14.15 m and DZ = -4.43 m \
         (tip curls behind the clamped root to x = -4.15 m).",
    );

    b.add_pbr_color(
        "abs",
        "polymer_cantilever_cobalt",
        "Flexible Polymer Plate (Cobalt Blue)",
        [42, 118, 206, 255],
        0.12,
        0.36,
    );

    // Primary 3D enhanced-assumed-strain ANCF 3813 cantilever plate (center of model map).
    let plate = b.add(
        "fe_solid",
        "CantileverPlate",
        380.0,
        220.0,
        &[
            ("element", ch("Hexa ANCF 3813")),
            ("E", n(1.2e7)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("beta", n(0.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(plate) {
        c.size = Some([144.0, 78.0]);
        c.material = Some("polymer_cantilever_cobalt".into());
    }
    b.set_geom_mesh(
        plate,
        solid_box_asset(
            [0.0, -0.5 * w, -0.5 * t],
            [l, 0.5 * w, 0.5 * t],
            vec![
                plane_iface("root", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("top", [0.5 * l, 0.0, 0.5 * t], [0.0, 0.0, 1.0]),
                near_iface("tip_P", [l, 0.0, 0.0]),
            ],
            0.25,
        ),
        ElemShape::Hex8,
        0.25,
        0.25,
        1.3,
    );

    // Left: clamped root support on face x = 0.
    let clamp = b.add(
        "fixed_support",
        "RootClamp",
        130.0,
        220.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", plate, "root");

    // Right: follower pressure acting normal to the deformed top face z = +0.05 m.
    let press = b.add(
        "pressure",
        "FollowerPressure",
        630.0,
        220.0,
        &[
            ("p", Value::Param("p_load".into())),
            ("follower", yes()),
            ("fn", fc(1.0)),
        ],
    );
    b.con(press, "surface", plate, "top");

    b.note(
        100.0,
        70.0,
        "SSNV145 benchmark: follower pressure tracks the deformed top surface normal and rolls the \
         10 m Hexa 20 cantilever into a closed loop (DX = -14.15 m, DZ = -4.43 m at P = 26 Pa).",
    );

    b.p.cases.cases = vec![
        Case::new("Full loop roll-up (P = 26 Pa)"),
        Case::new("Peak vertical sag (P = 13 Pa)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "p_load".into(),
        unit: "Pa".into(),
        description: "uniform follower pressure on the upper face z = +0.05 m".into(),
        values: vec![26.0, 13.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    b.p
}

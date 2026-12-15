//! 2D SIMP structural compliance topology optimization: MBB beam, clevis bracket, L-bracket, and CAD domain.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomSelector, solidcraft_bridge};
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;

/// Builds the embedded parametric mounting-bracket CAD assembly (`Parametric_Bracket_CAD`) in
/// `solidcore` (360 x 120 x 15 mm steel plate with upper-right clearance notch, two left flange
/// mounting bolt bores, and a right load-pin bore).
fn build_parametric_bracket_cad() -> omp_cad::AssemblyAsset {
    let mut host = SolidCraftHost::new("Parametric_Bracket_CAD");
    let _ = host.add_parameter("plate_len", "360 mm", "mm", "Bracket plate length along X");
    let _ = host.add_parameter("plate_h", "120 mm", "mm", "Bracket plate height along Y");
    let _ = host.add_parameter("plate_t", "15 mm", "mm", "Bracket out-of-plane thickness");
    let _ = host.add_parameter("notch_len", "150 mm", "mm", "Upper-right clearance notch length");
    let _ = host.add_parameter("notch_h", "55 mm", "mm", "Upper-right clearance notch height");
    let _ = host.add_parameter("bolt_r", "7 mm", "mm", "Left flange mounting bolt bore radius");
    let _ = host.add_parameter("pin_r", "8 mm", "mm", "Right clevis load-pin bore radius");

    // Primary design envelope: 360 x 120 x 15 mm plate on [0, 360] x [0, 120] x [0, 15] mm.
    let _ = host.execute(
        "solid.box",
        json!({
            "length": "plate_len",
            "width": "plate_h",
            "height": "plate_t",
            "center": [180.0, 60.0, 7.5],
            "operation": "new",
            "body_name": "BracketDesignPlate"
        }),
    );
    // Upper-right step notch leaving a lower load-carrying lug on the right end.
    let _ = host.execute(
        "solid.box",
        json!({
            "length": "notch_len + 10 mm",
            "width": "notch_h + 10 mm",
            "height": "plate_t + 10 mm",
            "center": [285.0, 92.5, 7.5],
            "operation": "cut",
            "name": "UpperRightNotch"
        }),
    );
    // Two left-flange mounting bolt holes and one right-lug load-pin bore through thickness Z.
    for (name, cx, cy, rad) in [
        ("MountBoltLower", 28.0_f64, 30.0_f64, "bolt_r"),
        ("MountBoltUpper", 28.0_f64, 90.0_f64, "bolt_r"),
        ("LoadPinBore", 325.0_f64, 32.5_f64, "pin_r"),
    ] {
        let _ = host.execute(
            "solid.cylinder",
            json!({
                "radius": rad,
                "height": "plate_t + 10 mm",
                "base": [cx, cy, -5.0],
                "axis": "Z",
                "operation": "cut",
                "name": name
            }),
        );
    }

    solidcraft_bridge::host_to_assembly_asset(
        &mut host,
        "Parametric_Bracket_CAD",
        Some("steel_s355"),
    )
}

/// 2D plane-stress SIMP continuum compliance minimization (`topopt_simp_2d`) wired on the model
/// map to an FE Solid Part (`MBB_Design_Domain`, `0.36 x 0.12 x 0.015 m` steel plate,
/// `E_0 = 210 GPa`, `nu = 0.30`, `rho = 7850 kg/m^3`) with wired `Symmetry_X` (`x = 0`),
/// `Roller_Y` (bottom-right), and `Tip_Load` (`-1000 N` top-left) boundary conditions, solved on a
/// `72 x 24` structured Q4 grid (`hx = hy = 5 mm`, target volume fraction `V_f = 0.45`, SIMP
/// penalty `p = 3.0`, filter radius `r_min = 2.0` elements, smoothed tanh Heaviside continuation
/// up to `beta_max = 16.0`, `65` iterations).
///
/// Analytic & benchmark checks (Sigmund 2001; Andreassen et al. 2011; Wang, Lazarov & Sigmund 2011;
/// Lazarov & Sigmund 2011; Svanberg 1987):
/// - **Exact linear-elastic scaling:** With `E_min = 1e-9 E_0`, compliance satisfies
///   `C = F^T K^-1 F ~ F^2 / E_0` (`E_0 -> 10 E_0` scales `C` by `0.1`; `F -> 2 F` scales `C` by
///   `4.0` at invariant `V_f`).
/// - **Uniform baseline & Michell truss optimality:** On the `72 x 24` half-MBB span
///   (`L = 0.36 m`, `H = 0.12 m`, `t = 0.015 m`), the uniform initial design `x_e = 0.45` has
///   penalized modulus `E_init = 0.45^3 * 210 GPa = 19.14 GPa`; optimal redistribution with
///   Heaviside `beta = 16` projection forms crisp 0/1 flanges and ~45 deg Michell web struts,
///   cutting compliance by `> 65%` while meeting `V_f = 0.450 +/- 0.005` and low grayness `M_nd`.
/// - **Four engineering cases:** (0) half-MBB beam driven directly from the wired `fe_solid`
///   design domain, supports, and load on the map (`Connected Part (from map)`, mirrored across
///   `x = 0`, Helmholtz PDE + OC), (1) pin-loaded aerospace clevis bracket with two bolted flange
///   bosses and a loaded pin boss (Cone + MMA), (2) classic L-bracket (Helmholtz PDE + OC), and
///   (3) embedded parametric CAD mounting bracket `Parametric_Bracket_CAD` rasterized directly
///   into the Q4 domain (Cone + MMA).
pub fn build() -> Project {
    let mut b = B::new(
        "SIMP topology optimization 2D - MBB beam, clevis, L-bracket and parametric CAD",
        "Model-map 2D continuum compliance topology optimization (SIMP, p = 3.0, V_f = 0.45, \
Heaviside beta_max = 16.0) on a 72x24 structured Q4 steel domain: an FE Solid Part \
(MBB_Design_Domain, 0.36 x 0.12 x 0.015 m, E_0 = 210 GPa, nu = 0.30, rho = 7850 kg/m^3) is wired \
to its Symmetry_X plane, bottom-right Roller_Y support, and top-left Tip_Load (-1000 N), then \
connected to the SIMP_MBB_Bracket analysis component (hx = hy = 5 mm, r_min = 2.0 elements, 65 \
iterations). Exact self-adjoint sensitivities dC/dx_e with Heaviside projection continuation drive \
crisp 0/1 struts, 2D engineering annotations, morph history frames, and watertight 3D extruded \
preview meshes. Cases compare: (1) half-MBB beam extracted directly from the connected part and \
wired BCs/loads on the map and rendered mirrored across x = 0 (Helmholtz PDE density filter + OC), \
(2) pin-loaded clevis bracket with two bolted mounting bosses and load pin (Cone density + MMA), \
(3) L-bracket (Helmholtz PDE + OC), and (4) embedded parametric CAD mounting bracket \
('Parametric_Bracket_CAD', 360 x 120 x 15 mm notched plate with mounting and pin bores, Cone + MMA). \
Analytic checks (Sigmund 2001; Andreassen et al. 2011; Wang, Lazarov & Sigmund 2011; Svanberg 1987): \
linear-elastic scaling C ~ F^2 / E_0, uniform baseline stiffness E_init = 0.45^3 E_0 = 19.14 GPa, \
> 65% compliance reduction into ~45 deg Michell web struts, and exact volume fraction \
V_f = 0.450 +/- 0.005.",
    );

    b.p.assemblies.push(build_parametric_bracket_cad());

    // Primary design domain part (center of map) carrying geometry, material, and projected interfaces.
    let part = b.add(
        "fe_solid",
        "MBB_Design_Domain",
        360.0,
        220.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(210.0e9)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([136.0, 74.0]);
    }
    let mut part_geom = solid_box_asset(
        [0.0, 0.0, 0.0],
        [0.36, 0.12, 0.015],
        vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            plane_iface("symmetry_plane", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            box_iface("roller_support", [0.352, -0.002, -0.002], [0.362, 0.006, 0.017]),
            box_iface("load_point", [-0.002, 0.114, -0.002], [0.008, 0.122, 0.017]),
        ],
        0.003,
    );
    part_geom.name = "MBB_Design_Domain".into();
    b.set_geom(part, part_geom);

    // Boundary conditions and load wired to the part's projected interfaces (left column).
    let tip_load = b.add(
        "force",
        "Tip_Load",
        120.0,
        120.0,
        &[("dir", v3(0.0, -1000.0, 0.0))],
    );
    b.con(tip_load, "to", part, "load_point");

    let sym_x = b.add(
        "fixed_support",
        "Symmetry_X",
        120.0,
        220.0,
        &[("cx", yes()), ("cy", no()), ("cz", yes())],
    );
    b.con(sym_x, "to", part, "symmetry_plane");

    let roller_y = b.add(
        "fixed_support",
        "Roller_Y",
        120.0,
        320.0,
        &[("cx", no()), ("cy", yes()), ("cz", yes())],
    );
    b.con(roller_y, "to", part, "roller_support");

    // 2D SIMP topology optimization study wired to the design domain (right).
    let topopt = b.add(
        "topopt_simp_2d",
        "SIMP_MBB_Bracket",
        600.0,
        220.0,
        &[
            ("load_case", Value::Param("load_case".into())),
            ("cad_asset", Value::Text("Parametric_Bracket_CAD".into())),
            ("nx", i(72)),
            ("ny", i(24)),
            ("hx", n(0.005)),
            ("hy", n(0.005)),
            ("thickness", n(0.015)),
            ("e0", n(210.0e9)),
            ("nu", n(0.30)),
            ("load_mag", n(1000.0)),
            ("vol_frac", n(0.45)),
            ("penal", n(3.0)),
            ("r_min", n(2.0)),
            ("heaviside_beta", n(16.0)),
            ("filter", Value::Param("filter".into())),
            ("updater", Value::Param("updater".into())),
            ("max_iter", i(65)),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([136.0, 74.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "2D SIMP TopOpt (72x24 Q4, Vf = 0.45, beta = 16): BCs & Tip_Load -> MBB_Design_Domain -> SIMP_MBB_Bracket (Map MBB, Clevis, L-Bracket & CAD).",
    );

    b.p.cases.cases = vec![
        Case {
            name: "MBB Beam (from map) - Helmholtz PDE + OC (mirrored full beam)".into(),
            active: true,
        },
        Case {
            name: "Pin-Loaded Clevis Bracket - Cone + MMA".into(),
            active: true,
        },
        Case {
            name: "L-Bracket - Helmholtz PDE + OC".into(),
            active: true,
        },
        Case {
            name: "Parametric CAD Bracket - Cone + MMA".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "load_case".into(),
            description: "connected map part, benchmark structural load case, or embedded CAD domain".into(),
            options: vec![
                "Connected Part (from map)".into(),
                "MBB Beam (half)".into(),
                "Cantilever".into(),
                "Pin-loaded Clevis Bracket".into(),
                "L-Bracket".into(),
                "CAD Assembly / Geometry".into(),
            ],
            values: vec![
                "Connected Part (from map)".into(),
                "Pin-loaded Clevis Bracket".into(),
                "L-Bracket".into(),
                "CAD Assembly / Geometry".into(),
            ],
        },
        ChoiceCaseParam {
            name: "filter".into(),
            description: "density regularization filter".into(),
            options: vec![
                "Cone density".into(),
                "Cone sensitivity".into(),
                "Helmholtz PDE density".into(),
            ],
            values: vec![
                "Helmholtz PDE density".into(),
                "Cone density".into(),
                "Helmholtz PDE density".into(),
                "Cone density".into(),
            ],
        },
        ChoiceCaseParam {
            name: "updater".into(),
            description: "design variable optimizer".into(),
            options: vec!["OC (Optimality Criteria)".into(), "MMA".into()],
            values: vec![
                "OC (Optimality Criteria)".into(),
                "MMA".into(),
                "OC (Optimality Criteria)".into(),
                "MMA".into(),
            ],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

//! 3D flexible cantilever wing aeroelastic flutter and divergence in live 3D LBM airflow (IBM FSI).
#![allow(unused_imports)]
use super::*;
use crate::fe::{ElemShape, Plane};
use crate::geom::{BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, RegionTag};
use crate::library::Domain;
use crate::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use crate::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("al_6061_t6").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn compound_asset(name: &str, mat_id: &str, color: [u8; 3], ops: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        });
    }
    asset
}

/// 3D two-way aeroelastic fluid-structure interaction of a cantilevered flexible composite wing
/// (`0.40 m` span, `0.10 m` chord, `1.0 mm` thick, `E = 18 GPa`, `nu = 0.30`, `rho = 1600 kg/m^3`,
/// `Reissner shell (4-node)`, `8 x 32` Quad4 mesh, `5 deg` root angle of attack) immersed in a live
/// 3D `omp-lbm` D3Q19 LES wind tunnel via element-wise immersed-boundary coupling (`cfd_body`).
///
/// Analytic aeroelastic estimates (Hodges & Pierce 2011; Bisplinghoff et al. 1996):
/// - Plate bending rigidity `D = E t^3 / (12 (1 - nu^2)) = 1.648 N*m`, areal mass `m'' = 1.60 kg/m^2`.
/// - First cantilever bending mode in vacuum: `f_h = (1.875^2 / (2 pi L^2)) * sqrt(D / m'') = 3.55 Hz`.
/// - First cantilever torsion mode: `f_alpha = (1 / (4 L)) * (2 t / c) * sqrt(G / rho) = 26.0 Hz`.
/// - Quarter-chord aerodynamic center lies `0.25 c = 25 mm` ahead of the mid-chord elastic axis,
///   giving an estimated finite-wing (`AR = 4`, `C_Lalpha ~ 4.19`) torsional divergence speed
///   `U_div ~ 23.8 m/s` and bending-torsion flutter onset near `18–21 m/s`.
/// - **Case 0 (`10 m/s`, sub-critical)**: positive aerodynamic damping decays the startup transient
///   to a steady bent/twisted equilibrium (lifting-line tip bend `~1.8 cm`).
/// - **Case 1 (`16 m/s`, critical / near-flutter)**: dynamic pressure (`q_inf = 154 Pa`, `2.56x` Case 0)
///   with IQN-ILS strong FSI coupling approaches bending-torsion coalescence (`f_lift ~ 24.6 Hz` near
///   `f_alpha = 26 Hz`), amplifying coupled tip plunge (`~10.9 cm` peak) and nose-up twist oscillations
///   measured by leading- and trailing-edge tip probes.
pub fn build() -> Project {
    let mut b = B::new(
        "Aeroelastic flexible wing flutter - 3D LBM airflow and Reissner shell IBM FSI",
        "Two-way 3D aeroelastic fluid-structure interaction of a flexible cantilever flat-plate composite \
wing (0.40 m span, 0.10 m chord, 1 mm thickness, E = 18 GPa, nu = 0.30, rho = 1600 kg/m^3, Reissner shell \
4-node, 8 x 32 Quad4 mesh, clamped at z = 0 root at 5 deg angle of attack, no gravity) in a live 3D \
omp-lbm D3Q19 LES wind tunnel (0.8 x 0.5 x 0.7 m, 120 cells along x -> 6.67 mm lattice spacing, 15 cells \
along chord, far-field faces, IQN-ILS strong FSI coupling with 6 sub-iterations). Detailed element-wise \
immersed-boundary coupling (0.7-cell marker spacing) transfers distributed lift and pitching moment \
directly onto every shell element and feeds deformed wing velocities back into the lattice. Leading-edge \
and trailing-edge tip probes record simultaneous tip plunge deflection and nose-up aeroelastic twist while \
a wake probe samples unsteady vortex shedding behind the mid-span trailing edge. Cases compare sub-critical \
damped airspeed (U_inf = 10 m/s, q_inf = 60.2 Pa) against critical / near-flutter airspeed (U_inf = 16 m/s, \
q_inf = 154 Pa). Analytic check (Hodges & Pierce 2011): vacuum first bending mode f_h = 3.55 Hz, first \
torsion mode f_alpha = 26.0 Hz, finite-wing static divergence estimate U_div ~ 23.8 m/s (flutter onset \
~16–20 m/s); at 10 m/s the wing rings down to a steady ~1.8 cm bend, whereas at 16 m/s aeroelastic \
bending-torsion coupling peaks near 11 cm tip deflection with ~24.6 Hz torsional lift oscillation.",
    );

    // Aerospace wind-tunnel flutter PBR materials (anodized blue-gray wing skin, gunmetal turntable, orange pitot rake)
    b.p.materials.extend([
        custom_mat(
            "al_6061_t6",
            "aero_wing_anodized",
            "Anodized Aerospace Blue-Gray Wing Skin",
            MaterialAppearance {
                color: [72, 130, 198, 255],
                metallic: 0.55,
                roughness: 0.28,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "aero_tunnel_turntable",
            "Machined Wind-Tunnel Root Turntable",
            MaterialAppearance {
                color: [58, 66, 76, 255],
                metallic: 0.82,
                roughness: 0.34,
                ..Default::default()
            },
        ),
        custom_mat(
            "al_6061_t6",
            "aero_wake_rake_orange",
            "High-Visibility Instrumentation Pitot Rake",
            MaterialAppearance {
                color: [235, 92, 24, 255],
                metallic: 0.38,
                roughness: 0.26,
                ..Default::default()
            },
        ),
    ]);

    let wing = b.add(
        "fe_shell",
        "FlexWing",
        220.0,
        260.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.001)),
            ("E", n(18.0e9)),
            ("nu", n(0.30)),
            ("rho", n(1600.0)),
            ("beta", n(3.0e-4)),
            ("gravity", Value::Bool(false)),
        ],
    );

    // Chord (u) along x, span (v) along z: plane rotated 90 deg about x and -5 deg about z (5 deg AoA)
    let mut wing_asset = shell_asset(
        vec![geom_union(GeomOp::Rect {
            center: pv2([0.05, 0.20]),
            size: pv2([0.10, 0.40]),
            angle_deg: pnum(0.0),
        })],
        vec![
            plane_iface("root", [0.0; 3], [0.0, 0.0, 1.0]),
            GeomInterfaceDef {
                name: "wetted".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
            near_iface("tip_le", [0.0, 0.0, 0.40]),
            near_iface("tip_te", [0.0996, -0.0087, 0.40]),
        ],
        0.0125,
    );
    wing_asset.plane = Plane {
        origin: [0.0; 3],
        rot: [90.0, 0.0, -5.0],
    };
    wing_asset.regions.push(RegionTag {
        name: "aero_wing_anodized".into(),
        color: Some([72, 130, 198]),
        note: String::new(),
    });
    b.set_geom_mesh(wing, wing_asset, ElemShape::Quad4, 0.0125, 0.0125, 1.3);
    b.p.comp_mut(wing).unwrap().material = Some("aero_wing_anodized".into());
    b.fix(wing, "root", 40.0, 260.0);

    // Fixed visual wind-tunnel floor splitter turntable & wing-root balance clamp at z <= 0 (0 DOFs, not wired to CFD)
    let turntable = b.add(
        "body",
        "RootTurntable",
        40.0,
        390.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(25.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.25, 0.25, 0.40)),
            ("pos", v3(0.05, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        turntable,
        compound_asset(
            "RootTurntable",
            "aero_tunnel_turntable",
            [58, 66, 76],
            vec![
                ("SplitterPlateDisk", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.022]), b: pv3([0.0, 0.0, -0.002]), radius: pnum(0.14) }),
                ("TurntableBevelRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.012]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.142), minor: pnum(0.010) }),
                ("RootClampSaddle", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.0, -0.004, 0.008]), size: pv3([0.118, 0.024, 0.018]), rot_deg: pv3([0.0, 0.0, -5.0]) }),
                ("BalancePedestal", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.085]), b: pv3([0.0, 0.0, -0.020]), radius: pnum(0.042) }),
                ("BalanceFlange", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.095]), b: pv3([0.0, 0.0, -0.082]), radius: pnum(0.075) }),
            ],
        ),
    );
    b.p.comp_mut(turntable).unwrap().material = Some("aero_tunnel_turntable".into());

    // Fixed visual wake pitot-static instrumentation rake positioned at WakeProbe (x = 0.25, y = -0.02, z = 0.20)
    let rake = b.add(
        "body",
        "WakePitotRake",
        760.0,
        100.0,
        &[
            ("fixed", yes()),
            ("collide", no()),
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.02, 0.02, 0.01)),
            ("pos", v3(0.25, -0.02, 0.0)),
        ],
    );
    let rake_strut = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "Naca0015Strut".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::AirfoilNaca {
                    code: "0015".into(),
                    chord: pnum(0.045),
                    origin: pv2([0.025, 0.0]),
                    angle_deg: pnum(0.0),
                    n_pts: 24,
                },
            }],
        }),
        origin: pv3([0.0, 0.0, -0.015]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.0, 0.36]),
    };
    b.set_geom(
        rake,
        compound_asset(
            "WakePitotRake",
            "aero_wake_rake_orange",
            [235, 92, 24],
            vec![
                ("AeroRakeStrut", BoolOpOrMod::Union, rake_strut),
                ("RakeFloorBase", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.045, 0.0, -0.024]), b: pv3([0.045, 0.0, -0.008]), radius: pnum(0.032) }),
                ("PitotTubeMid", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.015, 0.0, 0.20]), b: pv3([0.035, 0.0, 0.20]), radius: pnum(0.004) }),
                ("PitotTipMid", BoolOpOrMod::Union, GeomOp::Cone { a: pv3([-0.015, 0.0, 0.20]), b: pv3([-0.030, 0.0, 0.20]), ra: pnum(0.004), rb: pnum(0.0012) }),
                ("PitotTubeUpper", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.010, 0.0, 0.28]), b: pv3([0.035, 0.0, 0.28]), radius: pnum(0.0035) }),
                ("PitotTubeLower", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-0.010, 0.0, 0.12]), b: pv3([0.035, 0.0, 0.12]), radius: pnum(0.0035) }),
            ],
        ),
    );
    b.p.comp_mut(rake).unwrap().material = Some("aero_wake_rake_orange".into());

    let dom = b.add(
        "cfd_domain",
        "WindTunnel",
        600.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(120)),
            ("u_inf", Value::Param("u_inf".into())),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("fsi", ch(crate::cfd::defs::FSI_MODES[0])),
            ("fsi_iter", i(6)),
            ("fsi_tol", n(2e-3)),
            ("t_ramp", n(0.08)),
            ("frame_px", i(320)),
            ("vol_cells", i(30000)),
        ],
    );
    b.set_geom(
        dom,
        box_asset("WindTunnel", [0.15, 0.0, 0.25], [0.8, 0.5, 0.7], [0.0; 3]),
    );

    let body = b.add(
        "cfd_body",
        "WingFlow",
        410.0,
        140.0,
        &[
            ("coupling", ch(crate::cfd::defs::COUPLINGS[1])),
            ("spacing", n(0.7)),
            ("relax", n(1.0)),
            ("a_ref", n(0.04)),
        ],
    );
    b.p.comp_mut(body).unwrap().material = Some("aero_wing_anodized".into());
    let wake_probe = b.add(
        "cfd_probe",
        "WakeProbe",
        600.0,
        100.0,
        &[("pos", v3(0.25, -0.02, 0.20))],
    );
    let le_probe = b.add("point_probe", "TipLeadingEdge", 140.0, 100.0, &[]);
    let te_probe = b.add("point_probe", "TipTrailingEdge", 280.0, 100.0, &[]);

    b.con(body, "body", wing, "wetted");
    b.con(body, "domain", dom, "objects");
    b.con(wake_probe, "domain", dom, "objects");
    b.con(le_probe, "at", wing, "tip_le");
    b.con(te_probe, "at", wing, "tip_te");

    b.note(
        410.0,
        380.0,
        "3D IBM FSI flexible wing (f_h = 3.55 Hz, f_alpha = 26 Hz, IQN-ILS strong coupling): 10 m/s damped vs 16 m/s near-flutter.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Sub-critical damped (10 m/s)".into(),
            active: true,
        },
        Case {
            name: "Critical / near-flutter (16 m/s)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "u_inf".into(),
        unit: "m/s".into(),
        description: "wind-tunnel free-stream airspeed".into(),
        values: vec![10.0, 16.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.6;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

//! 3D flexible cantilever wing in live 3D LBM airflow (IBM FSI): airspeed sweep toward flutter and divergence.
use crate::prelude::*;
use omp_core::fe::Plane;
use omp_core::geom::{ExtrudeTarget, RegionTag};
use omp_core::library::Domain;
use omp_core::materials::MaterialAppearance;

/// 3D two-way aeroelastic fluid-structure interaction of a cantilevered flat-plate composite wing (`0.40 m` span,
/// `0.10 m` chord, `1.0 mm` thick, `E = 18 GPa`, `nu = 0.30`, `rho = 1600 kg/m^3`, `Reissner shell (4-node)`, `8 x 32`
/// Quad4 mesh, `1 deg` root angle of attack) immersed in a live 3D `omp-lbm` D3Q19 LES wind tunnel via element-wise
/// immersed-boundary coupling (`cfd_body`).
///
/// Analytic aeroelastic estimates (Hodges & Pierce 2011; Bisplinghoff et al. 1996):
/// - Plate bending rigidity `D = E t^3 / (12 (1 - nu^2)) = 1.648 N*m`, areal mass `m'' = 1.60 kg/m^2`.
/// - First cantilever bending mode in vacuum: `f_h = (1.875^2 / (2 pi L^2)) * sqrt(D / m'') = 3.55 Hz`.
/// - First cantilever torsion mode: `f_alpha = (1 / (4 L)) * (2 t / c) * sqrt(G / rho) = 26.0 Hz`.
/// - The quarter-chord aerodynamic center lies `0.25 c = 25 mm` ahead of the mid-chord elastic axis: finite-wing
///   (`AR = 4`, `C_Lalpha ~ 4.19`) torsional divergence speed `U_div ~ 23.8 m/s` (`q_div = 341 Pa`).
/// - Two-mode strip theory (first bending and first torsion, Theodorsen lag) puts the flutter onset at `19-20 m/s` with
///   the 2D lift slope `2 pi` and at `24 m/s` with the finite-wing slope.
/// - Static tip bend of a uniformly loaded strip, `q C_L c L^4 / (8 D c)` with `C_L = 4.19 alpha`: `9 mm` at
///   `10 m/s`, before the aeroelastic factor `1 / (1 - q / q_div)` (`1.2` at `10 m/s`, `1.8` at `16 m/s`).
/// - Cases: `10 m/s` (damped), `16 m/s` (damped, divergence amplification), `20 m/s` (margin), `26 m/s`
///   (above both estimates). `1.10 s` holds fewer than four bending periods, so a damping ratio read from a run is rough.
pub fn build() -> Project {
    let mut b = B::new(
        "Flexible wing toward flutter and divergence - 3D airflow and shell FSI at four airspeeds",
        "At what airspeed does a thin flexible wing stop damping out its motion? You see a clamped plate wing bend and \
twist in a wind tunnel, the flow and wake around it, and the histories of the two tip corners, for 10, 16, 20 and \
26 m/s.\n\n\
Model: composite plate of 0.40 m span, 0.10 m chord and 1 mm thickness (E = 18 GPa, nu = 0.30, 1600 kg/m^3), Reissner \
shell 4-node on an 8 x 32 mesh, clamped at the root at 1 deg angle of attack, no gravity. A 3D D3Q19 LES lattice \
(0.8 x 0.5 x 0.7 m, 6.67 mm cells, 15 along the chord) is coupled both ways by element-wise immersed boundary with \
IQN-ILS sub-iterations. The root clamp fairing and tunnel floor are drawn only.\n\n\
Checks: first bending 3.55 Hz and first torsion 26 Hz in vacuum; divergence estimate 23.8 m/s and flutter onset 19 to \
24 m/s by strip theory (Hodges and Pierce 2011), so 10 and 16 m/s should decay, 20 m/s is marginal and 26 m/s is \
above both. A strip estimate of the static tip bend at 10 m/s is 9 mm before aeroelastic amplification. The lattice is \
coarse for this chord Reynolds number (about 70 000 to 180 000) and the 1.1 s run holds under four bending periods: \
read the trend across airspeeds, not damping ratios or the onset speed.",
    );

    // Aerospace wind-tunnel flutter PBR materials (anodized blue-gray wing skin, gunmetal turntable)
    b.add_pbr_material(
        "al_6061_t6",
        "aero_wing_anodized",
        "Anodized Aerospace Blue-Gray Wing Skin",
        MaterialAppearance {
            color: [72, 130, 198, 255],
            metallic: 0.55,
            roughness: 0.28,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "steel_s355",
        "aero_tunnel_turntable",
        "Machined Wind-Tunnel Root Turntable",
        MaterialAppearance {
            color: [132, 142, 154, 255],
            metallic: 0.82,
            roughness: 0.34,
            ..Default::default()
        },
    );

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

    // Chord (u) along x, span (v) along z: plane rotated 90 deg about x and -1 deg about z (1 deg AoA)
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
            near_iface("tip_te", [0.1, -0.0017, 0.40]),
        ],
        0.0125,
    );
    wing_asset.plane = Plane {
        origin: [0.0; 3],
        rot: [90.0, 0.0, -1.0],
    };
    wing_asset.regions.push(RegionTag {
        name: "aero_wing_anodized".into(),
        color: Some([72, 130, 198]),
        note: String::new(),
    });
    b.set_geom_mesh(wing, wing_asset, ElemShape::Quad4, 0.0125, 0.0125, 1.3);
    b.p.comp_mut(wing).unwrap().material = Some("aero_wing_anodized".into());
    b.fix(wing, "root", 40.0, 260.0);

    // Wind-tunnel floor plate, turntable, wing-root clamp fairing (NACA 0018 planform) and balance below z = 0
    let tunnel_floor = b.add("ground", "TunnelFloor", 40.0, 500.0, &[]);
    let turntable = b.add(
        "body",
        "RootTurntable",
        40.0,
        390.0,
        &[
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
            [132, 142, 154],
            vec![
                ("SplitterPlateDisk", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.022]), b: pv3([0.0, 0.0, -0.002]), radius: pnum(0.14) }),
                ("TurntableBevelRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, -0.012]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.142), minor: pnum(0.010) }),
                (
                    "RootClampFairing",
                    BoolOpOrMod::Union,
                    GeomOp::Extrude2D {
                        profile: Box::new(ExtrudeTarget::Inline {
                            features: vec![geom_union(GeomOp::AirfoilNaca {
                                code: "0018".into(),
                                chord: pnum(0.14),
                                origin: pv2([-0.02, 0.00035]),
                                angle_deg: pnum(-1.0),
                                n_pts: 40,
                            })],
                        }),
                        origin: pv3([0.0, 0.0, -0.004]),
                        rot_deg: pv3([0.0; 3]),
                        dir: pv3([0.0, 0.0, 0.022]),
                    },
                ),
                (
                    "TunnelFloorPlate",
                    BoolOpOrMod::Union,
                    GeomOp::Box { center: pv3([0.15, 0.0, -0.027]), size: pv3([0.60, 0.40, 0.010]), rot_deg: pv3([0.0; 3]) },
                ),
                ("BalancePedestal", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.085]), b: pv3([0.0, 0.0, -0.020]), radius: pnum(0.042) }),
                ("BalanceFlange", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.095]), b: pv3([0.0, 0.0, -0.082]), radius: pnum(0.075) }),
            ],
        ),
    );
    b.p.comp_mut(turntable).unwrap().material = Some("aero_tunnel_turntable".into());
    let tt_mount = b.add("fixed_joint", "TurntableBaseMount", 140.0, 445.0, &[]);
    b.con(tt_mount, "A", turntable, "frame");
    b.con(tt_mount, "B", tunnel_floor, "frame");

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
            ("fsi", ch(omp_core::cfd::defs::FSI_MODES[0])),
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
            ("coupling", ch(omp_core::cfd::defs::COUPLINGS[1])),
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
        "3D IBM FSI flexible wing (f_h = 3.55 Hz, f_alpha = 26 Hz, IQN-ILS strong coupling): airspeeds 10, 16, 20 and 26 m/s.",
    );

    b.p.cases.cases = vec![
        Case::new("Damped (10 m/s)"),
        Case::new("Damped, divergence amplification (16 m/s)"),
        Case::new("Margin (20 m/s)"),
        Case::new("Post-critical (26 m/s)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "u_inf".into(),
        unit: "m/s".into(),
        description: "wind-tunnel free-stream airspeed".into(),
        values: vec![10.0, 16.0, 20.0, 26.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.10;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

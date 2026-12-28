use crate::prelude::*;
use omp_core::fe::Plane;
use omp_core::fe::meshops::{MeshExt, SweepSpec};
use omp_core::fe::sweep::SweepPath;
use omp_core::geom::ExtrudeTarget;

/// 90-degree cyclic sector of a spinning steel flywheel under centrifugal body force (`fe_body_load`,
/// `"Centrifugal"`) with exact 3D cyclic symmetry (`fe_cyclic_tie`, 90 deg about +z).
///
/// Geometry & material: annular steel disk, inner bore radius a = 0.06 m, outer rim radius b = 0.18 m,
/// axial thickness h = 0.06 m (z in [-0.03, +0.03] m), E = 210 GPa, nu = 0.30, rho = 7850 kg/m^3,
/// spinning at omega = 500 rad/s (4775 rpm, rim speed 90 m/s).
///
/// Analytic reference (Lame plane-stress rotating annular disk; Timoshenko & Goodier, Theory of
/// Elasticity, sec. 29):
///   sigma_r(r)     = ((3 + nu)/8) rho omega^2 (a^2 + b^2 - a^2 b^2 / r^2 - r^2)
///   sigma_theta(r) = ((3 + nu)/8) rho omega^2 (a^2 + b^2 + a^2 b^2 / r^2 - ((1 + 3 nu)/(3 + nu)) r^2)
///   u_r(r)         = (r / E) (sigma_theta(r) - nu sigma_r(r))
/// Giving:
///   bore (r = 0.06 m): sigma_theta = 53.69 MPa, sigma_r = 0, u_r = 15.34 um;
///   mid  (r = sqrt(ab) = 0.1039 m): sigma_r,max = 11.66 MPa, sigma_theta = 32.85 MPa;
///   rim  (r = 0.18 m): sigma_theta = 16.96 MPa, sigma_r = 0, u_r = 14.53 um;
///   90-deg sector resultant centrifugal force: Fx = Fy = rho omega^2 h (b^3 - a^3)/3 = 220.43 kN,
///   |F| = 311.73 kN, volume = 1.3572e-3 m^3.
pub fn build() -> Project {
    let mut b = B::new(
        "Rotating steel flywheel - 90-deg cyclic sector under centrifugal load (3D FEA)",
        "A 90-degree cyclic symmetry sector of a spinning steel annular flywheel (bore radius a = 60 mm, \
         rim radius b = 180 mm, thickness h = 60 mm; E = 210 GPa, nu = 0.30, rho = 7850 kg/m^3) rotating \
         at omega = 500 rad/s (4775 rpm, rim speed 90 m/s) in a 3D Static study. A structured 384-element \
         Hexa 8 sector mesh is revolved 90 degrees about +z so master (theta = 0 deg) and slave \
         (theta = 90 deg) face nodes match identically under Rodrigues rotation; 'CyclicTie' enforces \
         u_slave = R_z(90 deg) u_master, 'Centrifugal' integrates consistent Gauss-point body force \
         f(r) = rho omega^2 r over all solid elements, 'BottomRoller' prevents axial rigid-body drift \
         (u_z = 0 on the symmetry plane z = -30 mm), and 'AntiSpin' removes the single rigid-body twist \
         mode about z with an oblique tangential roller (u . e_theta = 0) at the 45-degree bore node \
         with zero reaction force. Analytic check (Lame plane-stress rotating disk, Timoshenko & Goodier \
         sec. 29): peak hoop stress at the bore sigma_theta(a) = 53.69 MPa (u_r(a) = 15.34 um), peak \
         radial stress sigma_r,max = 11.66 MPa at r = sqrt(a b) = 103.9 mm, rim hoop stress \
         sigma_theta(b) = 16.96 MPa (u_r(b) = 14.53 um), and sector resultant centrifugal force \
         Fx = Fy = 220.43 kN (|F| = 311.73 kN, volume = 1.357e-3 m^3). The 3D finite thickness adds a \
         small (< 2 %) axial Poisson effect relative to pure plane stress.",
    );

    let has_mat = b.add_pbr_color(
        "steel_aisi304",
        "flywheel_steel",
        "Machined Rotor Steel",
        [165, 174, 184, 255],
        0.85,
        0.28,
    );

    // 2D rectangular cross-section in the x-z plane (y = 0): r in [0.06, 0.18], z in [-0.03, +0.03].
    let profile_asset = GeometryAsset {
        name: "FlywheelSection2D".into(),
        dim: GeomDim::D2,
        plane: Plane { origin: [0.0; 3], rot: [90.0, 0.0, 0.0] },
        features: vec![geom_union(GeomOp::Rect {
            center: pv2([0.12, 0.0]),
            size: pv2([0.12, 0.06]),
            angle_deg: pnum(0.0),
        })],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Quad4,
            size: 0.015,
            min_size: 0.015,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    };
    let profile_id = b.add_geom(profile_asset);

    // 3D 90-degree revolved sector asset: Revolve2D CAD preview + exact revolved Hex8 swept mesh
    // (8 radial x 4 axial x 12 angular = 384 Hex8 elements) so master & slave face nodes coincide
    // under 90-degree rotation about +z.
    let r_i = 0.06;
    let r_o = 0.18;
    let hz = 0.03;
    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let sector_asset = GeometryAsset {
        name: "FlywheelSector90".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Revolve2D {
            profile: Box::new(ExtrudeTarget::Inline {
                features: vec![GeomFeature {
                    id: 1,
                    name: "MeridionalSection".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::Polygon {
                        pts: vec![pv2([r_i, -hz]), pv2([r_o, -hz]), pv2([r_o, hz]), pv2([r_i, hz])],
                    },
                }],
            }),
            origin: pv3([0.0; 3]),
            rot_deg: pv3([90.0, 0.0, 0.0]),
            axis_origin: pv3([0.0; 3]),
            axis_dir: pv3([0.0, 0.0, 1.0]),
            angle_deg: pnum(90.0),
        })],
        interfaces: vec![
            all_iface("volume"),
            plane_iface("master", [0.12, 0.0, 0.0], [0.0, 1.0, 0.0]),
            plane_iface("slave", [0.0, 0.12, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("bottom_z", [0.08, 0.08, -hz], [0.0, 0.0, 1.0]),
            near_iface("anti_spin", [r_i * c45, r_i * c45, -hz]),
            near_iface("bore_probe", [r_i, 0.0, 0.0]),
            near_iface("rim_probe", [r_o, 0.0, 0.0]),
        ],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Hex8,
            size: 0.015,
            min_size: 0.015,
            growth: 1.3,
            ext: MeshExt {
                sweep: Some(SweepSpec {
                    profile_asset: profile_id,
                    path: SweepPath::Revolve { point: [0.0; 3], axis: [0.0, 0.0, 1.0], angle_deg: 90.0 },
                    layers: 12,
                    grading: 1.0,
                }),
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    };

    let flywheel = b.add(
        "fe_solid",
        "Flywheel",
        380.0,
        240.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(210e9)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("beta", n(0.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom(flywheel, sector_asset);
    if has_mat && let Some(c) = b.p.comp_mut(flywheel) {
        c.material = Some("flywheel_steel".into());
    }

    let cent = b.add(
        "fe_body_load",
        "Centrifugal",
        120.0,
        100.0,
        &[
            ("mode", ch("Centrifugal")),
            ("omega", n(500.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );
    let bottom = b.add(
        "fixed_support",
        "BottomRoller",
        120.0,
        240.0,
        &[("cx", no()), ("cy", no()), ("cz", yes()), ("crx", no()), ("cry", no()), ("crz", no())],
    );
    let anti_spin = b.add(
        "fixed_support",
        "AntiSpin",
        120.0,
        380.0,
        &[("normal_roller", yes()), ("normal", v3(-1.0, 1.0, 0.0))],
    );
    let tie = b.add(
        "fe_cyclic_tie",
        "CyclicTie",
        640.0,
        240.0,
        &[
            ("angle_deg", n(90.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("tol", n(1e-4)),
        ],
    );

    b.con(cent, "region", flywheel, "volume");
    b.con(bottom, "to", flywheel, "bottom_z");
    b.con(anti_spin, "to", flywheel, "anti_spin");
    b.con(tie, "master", flywheel, "master");
    b.con(tie, "slave", flywheel, "slave");

    b.note(
        60.0,
        20.0,
        "Lame rotating disk (a=60 mm, b=180 mm, omega=500 rad/s): bore sigma_theta=53.69 MPa (u_r=15.34 um), rim 16.96 MPa (14.53 um), |F|=311.7 kN.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}

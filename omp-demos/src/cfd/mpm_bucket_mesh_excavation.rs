use crate::prelude::*;
use omp_core::geom::ExtrudeTarget;

/// Builds a closed, watertight curved scoop/blade `TriSurf` mesh asset (`Extrude2D` of a CCW
/// concave excavator bucket profile in the local XZ plane extruded 0.30 m along +Y).
///
/// The leading underside has an upward cutting bevel (`(-0.03, -0.11) -> (0.07, -0.08)`) so
/// sweeping along +X generates both horizontal digging resistance (`rigid_fx < 0`) and upward
/// vertical reaction (`rigid_fz > 0`), while the concave C-profile scoops sand upward.
fn bucket_blade_asset() -> GeometryAsset {
    // Strictly CCW 2D profile in local (x, z) [m], thickness 2.0-4.5 cm everywhere for crisp SDF
    let profile_xz: &[[f64; 2]] = &[
        [-0.030, -0.110], // bottom shoe heel
        [0.070, -0.080],  // bevelled cutting tip underside
        [0.070, -0.060],  // cutting tip leading edge
        [-0.010, -0.060], // inner scoop floor
        [-0.060, -0.010], // inner lower curve
        [-0.070, 0.050],  // inner mid moldboard
        [-0.030, 0.110],  // inner upper lip
        [0.030, 0.140],   // top crest front
        [0.000, 0.170],   // top crest back
        [-0.070, 0.130],  // outer upper back
        [-0.115, 0.050],  // outer mid back
        [-0.105, -0.040], // outer lower heel
    ];

    let extrude = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "BucketProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon {
                    pts: profile_xz.iter().map(|&p| pv2(p)).collect(),
                },
            }],
        }),
        // Rotate 2D (x, y) -> 3D (x, 0, y) and extrude symmetrically y in [-0.15, +0.15] m
        origin: pv3([0.0, -0.15, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.30, 0.0]),
    };

    GeometryAsset {
        name: "CurvedBucketBlade".into(),
        dim: GeomDim::D3,
        features: vec![GeomFeature {
            id: 1,
            name: "ScoopBlade".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: extrude,
        }],
        ..Default::default()
    }
}

/// 3D rigid curved scoop/blade (`TriSurf` -> `MeshSdf`) sweeping through a Drucker-Prager MPM
/// sand bed (`mpm_domain`, Klar et al. 2016; Hu et al. 2018).
///
/// Analytic / physical checks:
/// - Sand bed seed region: `0.48 m x 0.44 m x 0.16 m` (`V_0 = 0.033792 m^3`) at `dx = 0.04 m`,
///   `ppc = 8` (`step = 0.02 m`) => `24 x 22 x 8 = 4,224` particles; exact mass conservation
///   `Sand | total_mass = rho_0 * V_0 = 1800 * 0.033792 = 60.8256 kg` and
///   `Sand | particle_count = 4224` across all time steps.
/// - Kinematic blade contact timing: blade starts at `x_ref = 0.24 m` (cutting tip at `x = 0.31 m`),
///   sand bed begins at `x = 0.36 m`. At prescribed speed `v = 0.75 m/s`, tip enters the bed at
///   `t_hit = (0.36 - 0.31) / 0.75 = 0.067 s` and sweeps `0.638 m` across the full sand bed over `t_end = 0.85 s`.
/// - Passive Rankine earth-pressure digging resistance scale (phi = 30 deg, K_p = (1+sin phi)/(1-sin phi) = 3.0,
///   gamma = rho * g = 17.66 kN/m^3, submerged cut depth H = 0.13 m, width W = 0.30 m):
///   `F_p = 0.5 * K_p * gamma * H^2 * W ~= 134 N`. As the curved bevelled blade cuts through the
///   sand bed, `Sand | rigid_fx` turns strongly negative (horizontal digging resistance opposing +X
///   travel, balanced by `BladeDrive | force`), and `Sand | rigid_fz` develops a positive upward
///   cutting reaction on the bevelled underside while lifting `Sand | com_z` as granular material
///   rolls up the concave scoop.
pub fn build() -> Project {
    let mut b = B::new(
        "MPM curved bucket blade mesh excavation in Drucker-Prager sand",
        "A rigid curved excavator scoop blade (0.30 m wide watertight TriSurf CAD extrusion coupled \
         via a 3D SparseVoxelSdf -> MeshSdf grid with trilinear distance and central-difference normals) \
         is driven horizontally along +X at 0.75 m/s through a 3D Drucker-Prager granular sand bed \
         (0.48 m x 0.44 m x 0.16 m, rho_0 = 1800 kg/m^3, E = 200 kPa, nu = 0.25, phi = 30 deg, \
         dx = 0.04 m, ppc = 8, 4,224 particles, Klar et al. 2016 elastoplasticity + Hu et al. 2018 \
         two-way MLS-MPM/APIC rigid-body momentum exchange). Analytic checks: (1) exact Lagrangian \
         mass invariance Sand | total_mass = 60.8256 kg and Sand | particle_count = 4224 throughout \
         the 0.85 s sweep; (2) blade cutting edge (x_0 = 0.31 m) contacts the sand face (x = 0.36 m) \
         at t ~= 0.067 s and develops strong horizontal digging resistance Sand | rigid_fx < 0 \
         (Rankine passive earth-pressure scale F_p = 0.5 * K_p * rho * g * H^2 * W ~= 134 N for \
         K_p = 3.0, H = 0.13 m, W = 0.30 m); (3) the bevelled cutting lip and concave scoop produce \
         a positive vertical reaction Sand | rigid_fz > 0 and lift sand particles up the curved moldboard.",
    );

    b.add(
        "mpm_domain",
        "Sand",
        180.0,
        210.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(2.0, 0.60, 0.48)),
            ("dx", n(0.04)),
            ("rho", n(1800.0)),
            ("young", n(2.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(30.0)),
            ("wall_friction", n(-1.0)),
            ("seed_min", v3(0.36, 0.08, 0.0)),
            ("seed_max", v3(0.84, 0.52, 0.16)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", txt("BucketBlade")),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let blade = b.add(
        "body",
        "BucketBlade",
        440.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(18.0)),
            ("pos", v3(0.24, 0.30, 0.14)),
            ("collide", yes()),
            ("friction", n(0.45)),
            ("restitution", n(0.1)),
        ],
    );
    b.set_geom(blade, bucket_blade_asset());
    b.p.comp_mut(blade).unwrap().material = Some("brass_c360".into());

    // Carrier arm welded to BucketBlade (zero acceleration at constant v = 0.75 m/s -> preserves exact
    // BladeDrive | force == -Sand | rigid_fx) riding along a grounded overhead gantry beam.
    let carrier = b.add(
        "body",
        "CarrierArm",
        440.0,
        40.0,
        &[("mass", n(1.5)), ("pos", v3(0.20, 0.30, 0.36))],
    );
    b.set_geom(
        carrier,
        GeometryAsset {
            name: "CarrierArm".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.0, 0.0]),
                    size: pv3([0.05, 0.08, 0.22]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.0, 0.11]),
                    size: pv3([0.14, 0.10, 0.05]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(carrier).unwrap().material = Some("al_6061_t6".into());
    let arm_weld = b.add("fixed_joint", "CarrierWeld", 560.0, 40.0, &[("pos", v3(0.20, 0.30, 0.27))]);
    b.con(arm_weld, "A", carrier, "frame");
    b.con(arm_weld, "B", blade, "frame");

    let gantry = b.add("body", "GantryFrame", 680.0, 40.0, &[("fixed", yes()), ("pos", v3(0.0, 0.30, 0.0))]);
    b.set_geom(
        gantry,
        GeometryAsset {
            name: "GantryFrame".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box {
                    center: pv3([1.00, 0.0, 0.48]),
                    size: pv3([2.06, 0.06, 0.05]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.02, 0.0, 0.24]),
                    size: pv3([0.05, 0.08, 0.48]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([2.02, 0.0, 0.24]),
                    size: pv3([0.05, 0.08, 0.48]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-0.02, 0.0, 0.006]),
                    size: pv3([0.16, 0.20, 0.012]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([2.02, 0.0, 0.006]),
                    size: pv3([0.16, 0.20, 0.012]),
                    rot_deg: pv3([0.0; 3]),
                }),
                // knee braces between the columns and the beam
                geom_union(GeomOp::Box {
                    center: pv3([0.045, 0.0, 0.415]),
                    size: pv3([0.17, 0.03, 0.025]),
                    rot_deg: pv3([0.0, -45.0, 0.0]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([1.955, 0.0, 0.415]),
                    size: pv3([0.17, 0.03, 0.025]),
                    rot_deg: pv3([0.0, 45.0, 0.0]),
                }),
                // guide rail under the beam
                geom_union(GeomOp::Box {
                    center: pv3([1.00, 0.0, 0.449]),
                    size: pv3([1.90, 0.02, 0.014]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(gantry).unwrap().material = Some("steel_s355".into());

    // Transparent polycarbonate soil bin enclosing the MPM domain footprint (visual-only so rigid_fx stays exact)
    let bin_walls: [(&str, [f64; 3], [f64; 3], f32); 4] = [
        ("SoilBinPosY", [1.00, 0.61, 0.11], [2.02, 0.02, 0.22], 420.0),
        ("SoilBinNegY", [1.00, -0.01, 0.11], [2.02, 0.02, 0.22], 480.0),
        ("SoilBinPosX", [2.01, 0.30, 0.11], [0.02, 0.60, 0.22], 540.0),
        ("SoilBinNegX", [-0.01, 0.30, 0.11], [0.02, 0.60, 0.22], 600.0),
    ];
    for (name, pos, size, y_ui) in bin_walls {
        let w = b.add("body", name, 680.0, y_ui, &[("fixed", yes()), ("pos", v3(pos[0], pos[1], pos[2]))]);
        b.set_geom(w, box_asset(name, [0.0; 3], size, [0.0; 3]));
        b.p.comp_mut(w).unwrap().material = Some("polycarbonate".into());
    }

    let drive = b.add(
        "motor_lin",
        "BladeDrive",
        680.0,
        140.0,
        &[
            ("mode", ch("Speed")),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pos", v3(0.24, 0.30, 0.14)),
            ("fn", f(FnSpec::Const { v: 0.75 })),
        ],
    );

    let rail_gnd = b.add("ground", "RailGround", 900.0, 140.0, &[]);
    b.con(blade, "frame", drive, "slider");
    b.con(drive, "guide", rail_gnd, "frame");

    let floor = b.add(
        "floor",
        "Floor",
        440.0,
        320.0,
        &[("friction", n(0.58)), ("restitution", n(0.1))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [1.00, 0.30, -0.05], [2.20, 0.80, 0.10], [0.0; 3]),
    );

    b.note(
        80.0,
        35.0,
        "Curved TriSurf scoop blade (MeshSdf, v = 0.75 m/s) cutting Drucker-Prager sand (4,224 particles, M = 60.83 kg)",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.85;
    s.dt = 2.0e-3;
    s.out_dt = 5.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

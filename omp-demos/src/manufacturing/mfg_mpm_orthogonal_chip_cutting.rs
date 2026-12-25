use crate::prelude::*;
use omp_core::geom::ExtrudeTarget;

/// Builds a closed, watertight rigid orthogonal cutting tool wedge (`Extrude2D` in XZ plane,
/// extruded symmetrically across Y ∈ [-0.09, +0.09] m so it straddles the 0.16 m wide workpiece).
///
/// Geometry: positive rake angle α = 15° from vertical (+Z), clearance angle γ = 7° above the
/// horizontal cut plane (−X), cutting tip placed at local (0, 0).
fn cutting_tool_asset() -> GeometryAsset {
    // Strictly CCW 2D profile in local (x, z) [m]
    let profile_xz: &[[f64; 2]] = &[
        [0.000, 0.000],  // sharp cutting edge tip
        [-0.024, 0.090], // positive 15° rake face top
        [-0.090, 0.090], // tool shank top rear
        [-0.090, 0.011], // flank clearance face rear (7° clearance angle)
    ];

    let extrude = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "WedgeProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon {
                    pts: profile_xz.iter().map(|&p| pv2(p)).collect(),
                },
            }],
        }),
        origin: pv3([0.0, -0.09, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.18, 0.0]),
    };

    GeometryAsset {
        name: "OrthogonalCuttingTool".into(),
        dim: GeomDim::D3,
        features: vec![GeomFeature {
            id: 1,
            name: "ToolWedge".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: extrude,
        }],
        ..Default::default()
    }
}

/// 3D MLS-MPM orthogonal chip-cutting continuum benchmark (`mpm_domain` + two-way coupled rigid
/// `TriSurf`/`MeshSdf` positive-rake cutting wedge) on a soft, clay-like model material, compared with
/// Merchant (1945) shear-plane theory as a scale estimate: the theory is quasi-static, while here
/// `rho v^2 = 6.1 kPa` is 0.76 of the flow stress, so chip momentum adds about `rho v^2 w t_1 = 39 N`.
///
/// Analytic checks (Merchant 1945, *J. Appl. Phys.* 16:267–275; Hu et al. 2018; Stomakhin et al. 2013):
/// - Workpiece block: 0.32 × 0.16 × 0.10 m (V_0 = 0.00512 m³) at dx = 0.02 m, ppc = 8 (step = 0.01 m)
///   => 32 × 16 × 10 = 5,120 Lagrangian material points, ρ_0 = 2700 kg/m³ => exact mass invariance
///   `Workpiece | total_mass = 13.8240 kg` and `Workpiece | particle_count = 5120`.
/// - Clamping fixture: rigid steel `ViseBackstop` (`X = [0.48, 0.56] m, Z = [0.00, 0.052] m`, below
///   the `Z = 0.060 m` cut plane) is two-way SDF-coupled to `Workpiece` together with high bed
///   friction (`wall_friction = 1.0`) so the lower workpiece body remains firmly clamped instead of
///   sliding rigidly across `WorktableFixture`.
/// - Fixed-corotated elastoplastic continuum (`Snow (Compaction)` surrogate with mild work hardening
///   `E_0 = 250 kPa`, `ν = 0.30`, `hardening ξ = 1.0`): critical compression yield (`θ_c = 0.025`)
///   with modest strain hardening gives effective flow stress `σ_y ≈ 8.0 kPa` and shear flow stress
///   `τ_s = σ_y / √3 ≈ 4.6 kPa`.
/// - Cutting geometry: width of cut w = 0.16 m, uncut chip thickness t_1 = 0.04 m (z ∈ [0.06, 0.10] m),
///   rake angle α = 15°, tool-chip friction μ = 0.35 (friction angle β = arctan μ = 19.29°), cutting
///   speed v_c = 1.50 m/s along +X. Tip starts at x = 0.14 m and contacts workpiece face (x = 0.16 m)
///   at t_hit = 0.02 / 1.50 = 0.0133 s.
/// - Merchant minimum-energy shear plane angle:
///     φ = 45° + α/2 − β/2 = 45° + 7.5° − 9.65° = 42.85°,
///     chip thickness ratio r_c = sin(φ) / cos(φ − α) = 0.769 (chip thickens by 1.30× along rake face).
/// - Merchant quasi-static orthogonal cutting and thrust forces (scale estimate):
///     F_c = τ_s · w · t_1 · cos(β − α) / (sin φ · cos(φ + β − α)) ≈ 64–95 N,
///     F_t = F_c · tan(β − α) ≈ 5–7 N.
///   During steady cutting (t ∈ [0.04, 0.18] s), `Workpiece | rigid_fx` turns strongly negative
///   (opposing +X tool travel) while the workpiece base stays clamped by `ViseBackstop` and chip
///   material shears upward along the 15° rake face (`Workpiece | com_z` rises).
pub fn build() -> Project {
    let mut b = B::new(
        "MPM orthogonal chip cutting of a soft model material - Merchant shear-plane estimate",
        "How does a chip form and curl up the rake face of a cutting wedge, and how large is the cutting \
         force? The particle view shows the chip; `Workpiece | rigid_fx` and `FeedDrive | force` show the \
         force. The workpiece is a soft, clay-like model material (E_0 = 250 kPa, flow stress σ_y ≈ 8 kPa, \
         ν = 0.30, mild hardening ξ = 1.0, ρ_0 = 2700 kg/m³), not a metal, so that chips form at moderate \
         force and time step. 3D MLS-MPM (`mpm_domain`, fixed-corotated elastoplasticity, two-way \
         `SparseVoxelSdf` -> `MeshSdf` coupling; dx = 0.02 m, ppc = 8, 5,120 particles): a rigid wedge \
         (`CuttingTool`, rake α = 15°, clearance 7°, width 0.18 m, μ = 0.35) advances at 1.50 m/s and \
         shears an uncut chip t_1 = 0.04 m (w = 0.16 m) from a 0.32 × 0.16 × 0.10 m block held by \
         `ViseBackstop` on `WorktableFixture`. Checks: exact Lagrangian mass conservation (`total_mass` = \
         13.8240 kg, `particle_count` = 5120); the tool tip meets the workpiece at t = 0.0133 s. Merchant \
         (1945) gives φ = 45° + α/2 − β/2 = 42.85° (β = 19.29°), chip thickness ratio 0.769 and a force \
         scale F_c = τ_s·w·t_1·cos(β−α)/(sin φ·cos(φ+β−α)) ≈ 64–95 N (τ_s ≈ 4.6 kPa). Merchant is \
         quasi-static, but here ρ_0·v² = 6.1 kPa is 0.76 of σ_y (about 1e-5 in metal cutting): the \
         momentum of the chip adds about ρ_0·v²·w·t_1 ≈ 39 N, so read F_c as an order of magnitude only.",
    );

    b.note(
        60.0,
        35.0,
        "MLS-MPM orthogonal cutting of a soft clay-like block (α = 15°, μ = 0.35, t_1 = 40 mm, clamped by ViseBackstop, 5,120 particles, M = 13.82 kg): Merchant φ = 42.9°, force scale F_c ≈ 65–95 N plus about 39 N chip momentum.",
    );

    b.add(
        "mpm_domain",
        "Workpiece",
        180.0,
        210.0,
        &[
            ("material", ch("Snow (Compaction)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.60, 0.24, 0.32)),
            ("dx", n(0.02)),
            ("rho", n(2700.0)),
            ("young", n(2.5e5)),
            ("nu", n(0.30)),
            ("hardening", n(1.0)),
            ("wall_friction", n(1.0)),
            ("seed_min", v3(0.16, 0.04, 0.0)),
            ("seed_max", v3(0.48, 0.20, 0.10)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", txt("CuttingTool;ViseBackstop")),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let tool = b.add(
        "body",
        "CuttingTool",
        460.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(12.0)),
            ("pos", v3(0.14, 0.12, 0.06)),
            ("collide", yes()),
            ("friction", n(0.35)),
            ("restitution", n(0.05)),
        ],
    );
    b.set_geom(tool, cutting_tool_asset());
    if let Some(c) = b.p.comp_mut(tool) {
        c.material = Some("ti_6al_4v".into());
    }

    let feed = b.add(
        "motor_lin",
        "FeedDrive",
        700.0,
        140.0,
        &[
            ("mode", ch("Speed")),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pos", v3(0.14, 0.12, 0.06)),
            ("fn", fc(1.50)),
        ],
    );
    let bed_gnd = b.add("ground", "MachineBed", 920.0, 140.0, &[]);
    b.con(tool, "frame", feed, "slider");
    b.con(feed, "guide", bed_gnd, "frame");

    // Rigid steel vise backstop clamping the rear face of the workpiece below the z = 0.060 m cut plane.
    let vise_back = b.add(
        "body",
        "ViseBackstop",
        460.0,
        240.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(25.0)),
            ("inertia", v3(0.2, 0.2, 0.2)),
            ("pos", v3(0.52, 0.12, 0.026)),
            ("collide", yes()),
            ("friction", n(0.95)),
            ("restitution", n(0.02)),
        ],
    );
    b.set_geom(vise_back, box_asset("ViseBackstop", [0.0; 3], [0.08, 0.20, 0.052], [0.0; 3]));
    if let Some(c) = b.p.comp_mut(vise_back) {
        c.material = Some("steel_s355".into());
    }

    let fixture = b.add(
        "floor",
        "WorktableFixture",
        460.0,
        340.0,
        &[("friction", n(0.95)), ("restitution", n(0.05))],
    );
    b.set_geom(
        fixture,
        box_asset("WorktableFixture", [0.30, 0.12, -0.04], [0.80, 0.40, 0.08], [0.0; 3]),
    );
    if let Some(c) = b.p.comp_mut(fixture) {
        c.material = Some("steel_aisi304".into());
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.20;
    s.dt = 1.0e-3;
    s.out_dt = 4.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

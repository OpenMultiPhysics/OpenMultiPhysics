//! 3D VOF free-surface pour of a shear-thinning Carreau-Yasuda viscous fluid through a conical funnel onto a collector plate.
use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS, LIQUID_SOURCES, RHEOLOGIES};
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use std::f64::consts::PI;

/// Compact 3D GPU VOF (`omp-lbm`, D3Q19, FP32) simulation of a shear-thinning Carreau–Yasuda liquid
/// draining by gravity from a conical funnel onto a circular collector plate.
///
/// Lattice: `0.12 × 0.12 × 0.16 m` (`36 × 36 × 48 = 62,208` cells, `Δx = 3.333 mm`, no-slip walls),
/// `ρ = 1150 kg/m³`, Carreau–Yasuda rheology (`ν₀ = 0.003 m²/s`, `ν_∞ = 0.0006 m²/s`, `λ = 0.10 s`,
/// `n = 0.45`, `a = 2.0`), `σ = 0.045 N/m`, `θ_w = 90°`, `u_ref = 1.60 m/s`, `u_lat = 0.06`
/// (`Δt_LBM = 1.25e-4 s`, `τ₀ = 0.601`, `τ_∞ = 0.520`), run for `0.50 s` (`4000` LBM steps).
///
/// Analytic checks:
/// - Conical liquid charge (`z ∈ [0.056, 0.130] m`, `r_a = 14.5 mm`, `r_b = 41.0 mm`, `h₀ = 74 mm`):
///   exact frustum volume `V₀ = (π h₀ / 3)(r_a² + r_a r_b + r_b²) = 1.926e-4 m³` (`192.6 mL`) and
///   liquid mass `M₀ = ρ V₀ = 0.2215 kg` (weight `W₀ = 2.173 N`), conserved on `'Funnel chamber'`.
/// - Initial hydrostatic head above exit (`z_exit = 0.056 m`): `H₀ = 0.074 m`, giving inviscid
///   Torricelli upper bound `v_Torr = √(2 g H₀) = 1.205 m/s`; shear-thinning inside the 30 mm bore
///   sustains a viscous downward jet (`~0.4–0.9 m/s`) at `'Spout probe'`.
/// - Free-fall gap `H_drop = 0.028 m` from exit (`z = 0.056 m`) to `'Collector plate'` (`z = 0.028 m`):
///   pure free-fall bound `t_fall = √(2 H_drop / g) = 0.076 s`, so the jet impacts `'Collector plate'`
///   early (`t ≈ 0.05–0.07 s`), produces a nonzero downward impact/weight force on `'Collector plate'`,
///   and spreads radially past `'Plate probe'` and `'Spread probe'`.
fn funnel_asset() -> GeometryAsset {
    // Axisymmetric conical funnel cross-section in (r, z): 10 mm (= 3*dx) wall thickness for watertight voxelization.
    let pts_rz: &[[f64; 2]] = &[
        [0.015, 0.056], // inner exit bore (D = 30 mm = 9*dx)
        [0.025, 0.056], // outer exit lip
        [0.054, 0.136], // outer top rim
        [0.044, 0.136], // inner top rim
    ];
    let rev = GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "FunnelWall".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: pts_rz.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.0]),
        axis_dir: pv3([0.0, 0.0, 1.0]),
        angle_deg: pnum(360.0),
    };
    GeometryAsset {
        name: "Funnel".into(),
        dim: GeomDim::D3,
        features: vec![GeomFeature {
            id: 1,
            name: "FunnelShell".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: rev,
        }],
        ..Default::default()
    }
}

pub fn build() -> Project {
    let rho = 1150.0;
    let g = 9.81;
    let r_a = 0.0145;
    let r_b = 0.0410;
    let z_exit = 0.056;
    let z_fill_top = 0.130;
    let z_plate = 0.028;
    let h_charge = z_fill_top - z_exit;
    let vol_0 = (PI * h_charge / 3.0) * (r_a * r_a + r_a * r_b + r_b * r_b);
    let mass_0 = rho * vol_0;
    let weight_0 = mass_0 * g;
    let v_torr = (2.0 * g * h_charge).sqrt();
    let h_drop = z_exit - z_plate;
    let t_fall = (2.0 * h_drop / g).sqrt();

    let mut b = B::new(
        "3D viscous Carreau-Yasuda funnel pour onto collector plate (VOF)",
        &format!(
            "3D free-surface Volume-of-Fluid (VOF) pour of a shear-thinning Carreau–Yasuda liquid \
             (ρ = 1150 kg/m³, ν₀ = 0.003 m²/s, ν_∞ = 0.0006 m²/s, λ = 0.10 s, n = 0.45, a = 2.0, σ = 0.045 N/m) \
             draining by gravity (g = 9.81 m/s² along −z) through a 3D conical funnel (30 mm exit bore, 10 mm wall) \
             onto a raised 92 mm collector plate inside a compact 0.12 × 0.12 × 0.16 m closed chamber \
             (D3Q19, FP32, 36 × 36 × 48 = 62 208 cells, Δx = 3.33 mm, u_ref = 1.60 m/s, u_lat = 0.06, \
             Δt_LBM = 1.25×10⁻⁴ s, τ₀ = 0.601, τ_∞ = 0.520, 4000 steps over 0.50 s). High wall shear inside \
             the converging funnel bore thins the fluid so a coherent viscous jet discharges smoothly, impacts \
             the plate, and thickens back toward ν₀ as it spreads into a viscous puddle. Analytic checks: \
             (1) initial frustum liquid volume V₀ = (πh/3)(r_a² + r_a r_b + r_b²) = {:.2} mL and mass \
             M₀ = {mass_0:.4} kg (total weight W₀ = {weight_0:.2} N) remain conserved on 'Funnel chamber'; \
             (2) downward speed at 'Spout probe' stays below the inviscid Torricelli bound \
             √(2gH₀) = {v_torr:.3} m/s (H₀ = {h_charge:.3} m); (3) the falling jet crosses the {h_drop:.3} m gap \
             to 'Collector plate' within the free-fall bound √(2H_drop/g) = {t_fall:.3} s, registering a clear \
             downward load on 'Collector plate | force z' and radial spreading past 'Plate probe' and 'Spread probe'.",
            vol_0 * 1e6,
        ),
    );

    let dom = b.add(
        "cfd_domain",
        "Funnel chamber",
        380.0,
        240.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(48)),
            ("fluid", ch(FLUIDS[2])),
            ("rho", n(rho)),
            ("nu", n(0.003)),
            ("k", n(0.35)),
            ("cp", n(2800.0)),
            ("beta", n(5.0e-4)),
            ("rheology", ch(RHEOLOGIES[1])),
            ("nu_zero", n(0.003)),
            ("nu_inf", n(0.0006)),
            ("cy_lambda", n(0.10)),
            ("cy_n", n(0.45)),
            ("cy_a", n(2.0)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch(BCS[2])),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("free_surface", yes()),
            ("surface_tension", n(0.045)),
            ("contact_angle", n(90.0)),
            ("u_ref", n(1.60)),
            ("u_lat", n(0.06)),
            ("precision", ch("FP32")),
            ("frame_px", i(144)),
            ("vol_cells", i(24000)),
        ],
    );
    b.set_geom(dom, box_asset("Funnel chamber", [0.0, 0.0, 0.08], [0.12, 0.12, 0.16], [0.0; 3]));

    // Transparent borosilicate glass material for the conical funnel so the draining viscous charge is visible
    if let Some(mut m) = find_builtin_material("fused_silica") {
        m.id = "borosilicate_funnel_glass".into();
        m.name = "Transparent Borosilicate Glass Funnel".into();
        m.color = [212, 236, 248, 255];
        m.appearance = Some(MaterialAppearance {
            color: [212, 236, 248, 255],
            metallic: 0.02,
            roughness: 0.05,
            opacity: 0.28,
            transmission: 0.90,
            ior: 1.47,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    let funnel = b.add(
        "cfd_body",
        "Funnel",
        140.0,
        120.0,
        &[("source", ch(BODY_SOURCES[1])), ("gravity", no())],
    );
    b.set_geom(funnel, funnel_asset());
    b.p.comp_mut(funnel).unwrap().material = Some("borosilicate_funnel_glass".into());

    let plate = b.add(
        "cfd_body",
        "Collector plate",
        140.0,
        240.0,
        &[("source", ch(BODY_SOURCES[1])), ("gravity", no())],
    );
    b.set_geom(plate, cyl_asset("Collector plate", [0.0, 0.0, 0.008], [0.0, 0.0, z_plate], 0.046));
    b.p.comp_mut(plate).unwrap().material = Some("steel_aisi304".into());

    let charge = b.add(
        "cfd_liquid",
        "Viscous charge",
        140.0,
        360.0,
        &[("source", ch(LIQUID_SOURCES[2]))],
    );
    b.set_geom(charge, cone_asset("Viscous charge", [0.0, 0.0, z_exit], [0.0, 0.0, z_fill_top], r_a, r_b));

    // ring stand holding the funnel and pedestal of the plate (drawn only, not part of the lattice)
    let stand = b.add("body", "Ring stand", 300.0, 60.0, &[("fixed", yes())]);
    import_step(&mut b, stand, "ring_stand_funnel");

    let spout_probe = b.add("cfd_probe", "Spout probe", 620.0, 120.0, &[("pos", v3(0.0, 0.0, 0.052))]);
    let plate_probe = b.add("cfd_probe", "Plate probe", 620.0, 240.0, &[("pos", v3(0.0, 0.0, 0.034))]);
    let spread_probe = b.add("cfd_probe", "Spread probe", 620.0, 360.0, &[("pos", v3(0.024, 0.0, 0.034))]);

    for obj in [funnel, plate, charge, spout_probe, plate_probe, spread_probe] {
        b.con(obj, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -g];
    s.t_end = 0.50;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}

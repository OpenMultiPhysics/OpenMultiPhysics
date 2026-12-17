use crate::prelude::*;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;

/// Baffled simply-supported square steel plate loaded on one side by water: two-way fluid loading
/// via `rayl_radiator` (`fluid_loading = true` in a Modal study) comparing wet vs. dry natural
/// frequencies and drive-point frequency response.
///
/// Analytic check (Kirchhoff plate theory + Rayleigh integral added virtual mass; Kwak 1996):
/// - Plate: 0.30 × 0.30 m, h = 3 mm steel (E = 210 GPa, ν = 0.30, ρ_s = 7850 kg/m³),
///   flexural rigidity D = E·h³ / (12(1 − ν²)) = 519.23 N·m.
/// - In-vacuo (dry) natural frequencies f_mn = (π/2)√(D/(ρ_s·h))·((m² + n²)/a²):
///   f_(1,1) = 163.9 Hz, f_(1,2) = f_(2,1) = 409.8 Hz, f_(2,2) = 655.6 Hz.
/// - One-sided water loading (ρ_f = 1000 kg/m³, c = 1480 m/s): incompressible Rayleigh-integral
///   non-dimensional added virtual mass incremental factor Γ_(1,1) = 0.4074 gives
///   β_(1,1) = Γ_(1,1)·(ρ_f/ρ_s)·(a/h) = 5.190 and wet fundamental frequency
///   f_(1,1),wet = f_(1,1),dry / √(1 + β_(1,1)) = 65.9 Hz (~60% frequency reduction).
pub fn build() -> Project {
    let mut b = B::new(
        "Baffled plate in water - wet versus dry modal frequencies (two-way fluid loading)",
        "Two-way fluid–structure acoustic loading of a baffled simply-supported square steel plate \
         (0.30 × 0.30 m, 3 mm thick, E = 210 GPa, ν = 0.30, ρ_s = 7850 kg/m³, 12 × 12 Reissner \
         shells) immersed on one side in water (ρ_f = 1000 kg/m³, c = 1480 m/s) in a Modal study. \
         With `fluid_loading = true` on `WaterRadiator` (`rayl_radiator`), the panel radiation \
         impedance matrix Z_ij = (jωρ/2π)∬ e^(−jkR)/R dS dS' feeds acoustic pressure back onto \
         the in-vacuo structural modes (added fluid mass and radiation damping), computing both the \
         wet natural frequencies next to the in-vacuo (dry) ones and the fluid-loaded versus dry \
         drive-point response to a 1 N centre force across 30–450 Hz. Analytic check (Kirchhoff \
         plate + Rayleigh added-mass integral): dry frequencies are f_(1,1) = 163.9 Hz, \
         f_(1,2) = f_(2,1) = 409.8 Hz, f_(2,2) = 655.6 Hz; water added-mass factor for mode (1,1) \
         is β_(1,1) = 0.4074·(ρ_f/ρ_s)·(a/h) = 5.190, lowering the fundamental frequency by 60% \
         to f_(1,1),wet = 163.9 / √(1 + 5.190) = 65.9 Hz.",
    );

    let plate = b.add(
        "fe_shell",
        "SteelPlate",
        360.0,
        220.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.003)),
            ("E", n(2.1e11)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    let mut ifaces = rect_edge_interfaces(
        [0.15, 0.15],
        [0.30, 0.30],
        0.0,
        ["edge x0", "edge x1", "edge y0", "edge y1"],
        Some(Domain::Mech),
    );
    ifaces.push(GeomInterfaceDef {
        name: "wetted".into(),
        entity_kind: GeomEntityKind::Face,
        selectors: vec![GeomSelector::All],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    });
    b.set_geom(
        plate,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: pv2([0.15, 0.15]),
                size: pv2([0.30, 0.30]),
                angle_deg: pnum(0.0),
            })],
            ifaces,
            0.025,
        ),
    );

    // Simply supported on all four edges (translations fixed, bending rotations free)
    let pinned = [("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))];
    for (k, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        let sup = b.add("fixed_support", &format!("Pin {edge}"), 100.0, 100.0 + 80.0 * k as f32, &pinned);
        b.con(sup, "to", plate, edge);
    }

    let rad = b.add(
        "rayl_radiator",
        "WaterRadiator",
        620.0,
        220.0,
        &[
            ("source", ch("FE surface of the connected part")),
            ("faces", ch("All triangles, normals turned along the direction (shell / plate)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fluid_loading", yes()),
            ("n_wet", i(4)),
            ("eta", n(0.02)),
            ("force", n(1.0)),
            ("force_point", v3(0.15, 0.15, 0.0)),
            ("force_dir", v3(0.0, 0.0, 1.0)),
            ("rho", n(1000.0)),
            ("c", n(1480.0)),
            ("obs", txt("0.15 0.15 1.0")),
            ("f_min", n(30.0)),
            ("f_max", n(450.0)),
            ("n_freq", i(43)),
            ("spacing", ch("Linear")),
        ],
    );
    b.con(rad, "body", plate, "wetted");

    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.gravity = [0.0; 3];
    b.p
}

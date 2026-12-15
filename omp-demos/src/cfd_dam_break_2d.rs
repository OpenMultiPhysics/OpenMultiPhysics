#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 2D dam break surge front (Martin & Moyce 1952) simulated with single-phase VOF free-surface LBM.
///
/// Column width `a = 0.05 m`, height `H = 2a = 0.10 m`, tank `0.30 m × 0.15 m` (`144 × 72` cells,
/// `Δx = 2.083e-3 m`), `ρ = 1000 kg/m³`, `ν = 2.0e-4 m²/s`, `g = 9.81 m/s²`, `σ = 0 N/m`.
/// Analytic / empirical check:
/// - Total liquid volume `V = a·H·depth = 0.005 m³` and mass `M = 5.0 kg` (for `depth = 1 m`) are conserved.
/// - Martin & Moyce (1952) surge front correlation for `H/a = 2` vs. dimensionless time `T* = t·√(g/a)`
///   (and `τ_MM = t·√(2g/a) = √2·T*`): at `T* = 0.71, 1.41, 1.77` (`τ_MM = 1.0, 2.0, 2.5`, i.e.
///   `t = 0.050, 0.101, 0.126 s`), the surge front reaches `X/a ≈ 1.45, 2.65, 3.28` (`X ≈ 0.073, 0.133, 0.164 m`),
///   passing the floor probe at `x = 0.15 m` (`X/a ≈ 3.0`) near `t ≈ 0.115 s`.
pub fn build() -> Project {
    let mut b = B::new(
        "2D dam break surge front (VOF free surface)",
        "Collapse of a 2D water column of width a = 0.05 m and height H = 2a = 0.10 m in a 0.30 m × 0.15 m closed tank \
         (no-slip walls on all sides, gravity g = 9.81 m/s² along −y), simulated with single-phase Volume-of-Fluid (VOF) \
         free-surface LBM (D2Q9, 144 × 72 cells, Δx = 2.083 mm, ρ = 1000 kg/m³, ν = 2.0×10⁻⁴ m²/s, σ = 0 N/m). \
         Analytic & empirical checks: (1) discrete VOF liquid mass (5.0 kg per meter depth) and volume (0.005 m³) remain \
         conserved on the 'Dam tank' channels ('liquid mass', 'liquid volume'); (2) by Martin & Moyce (1952) for H/a = 2, \
         with dimensionless time T* = t·√(g/a) (τ_MM = t·√(2g/a)), the surge front X/a reaches ≈ 1.45, 2.65 and 3.28 at \
         T* = 0.71, 1.41 and 1.77 (t = 0.050, 0.101 and 0.126 s), crossing 'Floor probe' at x = 0.15 m (X/a = 3.0) near \
         t ≈ 0.115 s (T* ≈ 1.61). CFD view: fill fraction φ and speed; Plots: liquid volume/mass conservation and floor \
         probe speed/pressure.",
    );

    let dx = 0.30 / 144.0;
    let dom = b.add(
        "cfd_domain",
        "Dam tank",
        360.0,
        260.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(1.0)),
            ("cells", i(144)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(2.0e-4)),
            ("k", n(0.6)),
            ("cp", n(4182.0)),
            ("beta", n(2.0e-4)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("free_surface", yes()),
            ("surface_tension", n(0.0)),
            ("u_lat", n(0.08)),
            ("frame_px", i(288)),
        ],
    );
    b.set_geom(dom, rect_asset("Dam tank", [0.15, 0.075], [0.30, 0.15], 0.0));

    let col = b.add(
        "cfd_liquid",
        "Water column",
        140.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.025 + dx, 0.050 + dx, 0.0)),
            ("size", v3(0.050, 0.100, 0.100)),
        ],
    );

    let probe = b.add(
        "cfd_probe",
        "Floor probe",
        560.0,
        120.0,
        &[("pos", v3(0.15, 0.005, 0.0))],
    );

    b.con(col, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 0.15;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}

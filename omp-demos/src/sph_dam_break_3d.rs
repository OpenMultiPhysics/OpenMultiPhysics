#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{
    BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, PLANES, SOLVERS,
    WALL_MODES,
};

/// 3D dam break wave impacting a rigid obstacle (Kleefsman et al. 2005 benchmark layout, scaled)
/// simulated with incompressible DFSPH and two-way rigid-body FSI load extraction.
///
/// Open-top tank `0.80 m × 0.30 m × 0.40 m` (`Δx = 0.025 m`, `32 × 12 × 16` spacing, Water at
/// `20 °C`: `ρ₀ = 998.2 kg/m³`, `ν = 1.004×10⁻⁶ m²/s`, gravity `g = 9.81 m/s²` along `−z`).
/// Water column `0.25 m × 0.30 m × 0.30 m` (`10 × 12 × 12 = 1,440` fluid particles) collapses
/// and impacts a fixed rigid obstacle (`0.08 m × 0.12 m × 0.10 m` centered at `[0.52, 0.15, 0.05]`).
///
/// Analytic & benchmark checks:
/// - Exact Lagrangian liquid conservation: `1,440` fluid particles, volume
///   `V = 0.25 × 0.30 × 0.30 = 0.0225 m³` and mass `M = ρ₀·V = 22.46 kg` on `'3D tank'`.
/// - Initial hydrostatic floor pressure: `p₀ = ρ₀·g·H = 998.2 × 9.81 × 0.30 = 2.938 kPa`.
/// - Surge arrival at `'Impact probe'` (`x = 0.46 m`, `0.21 m` ahead of the column front) and the
///   obstacle front face (`x = 0.48 m`): shallow-water celerity `√(g·H) = 1.716 m/s`, surge front
///   speed `u_f ≈ 1.1–1.4·√(g·H) ≈ 1.9–2.4 m/s`, giving impact near `t ≈ 0.14–0.19 s`.
/// - Impact loading on the front face (`A_front = 0.12 × 0.10 = 0.012 m²`): dynamic pressure scale
///   `½·ρ₀·u_f² ≈ 1.8–2.9 kPa` (transient impact spike `~2–4 kPa` on `'Impact probe | pressure'`),
///   producing streamwise impact force peak `F_x ~ 25–60 N` on `'Obstacle FSI | fluid force x'`
///   before the split wave reflects off the downstream wall (`x = 0.80 m`) near `t ≈ 0.35–0.42 s`.
pub fn build() -> Project {
    let mut b = B::new(
        "3D dam break impacting a rigid obstacle (SPH)",
        "Three-dimensional dam break wave impacting a rigid rectangular obstacle (scaled layout of the \
         Kleefsman et al. 2005 benchmark) using incompressible DFSPH (open-top 0.80 m × 0.30 m × 0.40 m \
         tank, Δx = 25 mm, Water at 20 °C: ρ₀ = 998.2 kg/m³, ν = 1.004×10⁻⁶ m²/s, gravity g = 9.81 m/s² \
         along −z). A 0.25 m × 0.30 m × 0.30 m water column (10 × 12 × 12 = 1,440 fluid particles) \
         collapses and slams into a fixed 0.08 m × 0.12 m × 0.10 m rigid obstacle centered at \
         [0.52, 0.15, 0.05] m coupled via 'Obstacle FSI' (Akinci 2012 boundary particles with pressure \
         and viscous force integration). Analytic & benchmark checks: (1) exact Lagrangian mass \
         (22.46 kg) and volume (0.0225 m³) remain conserved on '3D tank'; (2) initial floor hydrostatic \
         pressure is p₀ = ρ₀·g·H = 2.938 kPa; (3) with characteristic celerity √(g·H) = 1.716 m/s and \
         surge front speed u_f ≈ 1.9–2.4 m/s, the wave reaches 'Impact probe' (x = 0.46 m) and the \
         obstacle front face (x = 0.48 m) at t ≈ 0.14–0.19 s, generating a dynamic pressure pulse \
         of order ½·ρ₀·u_f² ≈ 1.8–2.9 kPa (peak ~2–4 kPa) and a streamwise impact force pulse of \
         ~25–60 N on 'Obstacle FSI | fluid force x' before the split bore reflects off the far wall \
         near t ≈ 0.38 s. 3D view: translucent water surface, splash droplets, and obstacle; Plots: \
         'Obstacle FSI | fluid force x', 'Impact probe | pressure', and '3D tank | kinetic energy'.",
    );

    let col = b.add(
        "sph_liquid",
        "Water column",
        140.0,
        140.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.125, 0.15, 0.15)),
            ("size", v3(0.25, 0.30, 0.30)),
        ],
    );

    let obs = b.add(
        "body",
        "Obstacle block",
        140.0,
        300.0,
        &[
            ("density", n(2500.0)),
            ("pos", v3(0.52, 0.15, 0.05)),
            ("fixed", yes()),
        ],
    );
    b.set_geom(obs, box_asset("Obstacle block", [0.0; 3], [0.08, 0.12, 0.10], [0.0; 3]));

    let fsi = b.add(
        "sph_body",
        "Obstacle FSI",
        340.0,
        300.0,
        &[("source", ch(BODY_SOURCES[0])), ("loads", yes())],
    );

    let dom = b.add(
        "sph_domain",
        "3D tank",
        560.0,
        220.0,
        &[
            ("dim", ch(DIMS[1])),
            ("plane", ch(PLANES[1])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[0])),
            ("wall_mode", ch(WALL_MODES[1])),
            ("center", v3(0.40, 0.15, 0.20)),
            ("size", v3(0.80, 0.30, 0.40)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.025)),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("vol_cells", i(40)),
            ("frame_px", i(120)),
            ("gravity", yes()),
        ],
    );

    let probe = b.add(
        "sph_probe",
        "Impact probe",
        780.0,
        220.0,
        &[("pos", v3(0.46, 0.15, 0.04))],
    );

    b.con(col, "domain", dom, "objects");
    b.con(fsi, "body", obs, "frame");
    b.con(fsi, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.60;
    s.dt = 0.01;
    s.out_dt = 0.01;
    b.p
}

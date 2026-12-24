use crate::prelude::*;
use std::f64::consts::PI;

/// 2-way VOF free-surface FSI of a buoyant rigid cylinder released fully submerged in a closed water tank.
///
/// Closed 2D water tank `0.40 m × 0.32 m` (`80 × 64` D2Q9 cells, `Δx = 5.0 mm`, span `L = 1.0 m`,
/// no-slip walls), `ρ_w = 1000 kg/m³`, `ν = 0.015 m²/s`, `σ = 0.0728 N/m`, `g = 9.81 m/s²` (`−y`),
/// `u_lat = 0.035` (`u_ref = √(g·L_x) = 1.981 m/s`, `Δt_LBM = 8.834×10⁻⁵ s`, `τ = 0.659`). Water
/// initially fills `y ∈ [−0.16, +0.025] m` (`0.180 m` above the 1-cell bottom wall).
///
/// Rigid Chrono cylinder (`R = 0.035 m`, diameter `D = 0.070 m = 14 Δx`, span `L = 1.0 m`,
/// `ρ_b = 750 kg/m³`, mass `m = ρ_b·π·R²·L = 2.886 kg`, weight `W = m·g = 28.32 N`) starts fully
/// submerged at rest at `y_0 = −0.040 m` (`y ∈ [−0.075, −0.005] m`, `0.030 m` beneath the free
/// surface), constrained to vertical heave along `y` by a `prismatic` joint and a linear vertical
/// heave/PTO damper (`tsda`, `k = 0`, `c = 60 N·s/m`, zero force at equilibrium) to `ground`, and
/// two-way coupled via `cfd_body` (`source = "Wired body"`, `relax = 0.5`).
///
/// Staggered coupling: the cylinder moves `m_a = ρ_w·π·R²·L = 3.85 kg = 1.33 m` of water, and it is re-voxelized
/// at every exchange, so the strong coupling is not available. The lattice's feedback within one exchange is
/// `r₀ = 0.7·k_imp/m = 1.1` at the step `Δt = 1 ms` (11 LBM steps; `coupling::stability`). The loop of body motion
/// and lattice force also drives the tank's pressure (sound) modes, which the BGK collision damps only at `ν k²`;
/// the free-surface lattice therefore relaxes the trace of the momentum flux at its own rate (bulk viscosity, `INIT
/// bulk=`, default `ν_b = 2` lattice units; Dellar 2001). With it this buoy runs stably for `Δt` from 0.5 to 4 ms and
/// `ν` from 0.003 to 0.02 m²/s: the force stays within 5 N of its running mean (one burst of 19 N at 0.5 ms and
/// 0.02 m²/s that decays within 0.1 s), where the BGK collision gave a sawtooth or growing oscillations of several
/// hundred newtons. A body whose feedback is beyond the plain scheme (`r₀ > coupling::AMP_R0_MIN`, or the stability
/// estimate warns; here at `Δt = 4 ms`) is coupled by added-mass partitioning (Banks et al. 2017; the run log says
/// so), and the run log warns above `coupling::R0_VOF_BODY`.
///
/// Checks:
/// - Fully submerged Archimedes buoyancy force: `F_b = ρ_w·g·π·R²·L = 1000 × 9.81 × π × 0.035² × 1.0 = 37.75 N`,
///   net upward force `F_b − W = 9.44 N`. With the body held fixed the lattice gives `38.3 N` at `y = −0.040 m`
///   (+1.4 %), `34.8 N` at `y = 0.0` (analytic `34.5 N` from the segment of the circle below the waterline) and
///   `22.6 N` at `y = +0.020 m` (analytic `22.3 N`): the buoyancy comes solely from the wetted-boundary pressure.
/// - The kinematic viscosity (`ν = 0.015 m²/s`, `15 000 ×` water, a lattice-stability choice: `τ = 0.659`) makes
///   the ascent creeping flow (`Re = U·D/ν ≈ 0.1`): the viscous drag of the closed tank (`≈ 350 N·s/m`) and the
///   damper bound the rise at `v ≈ (F_b − W)/(c + c_visc) ≈ 0.023 m/s`, not the `0.16 m/s` of the damper alone.
///   Force balance on the buoy, `F_y = W + c·v + m·dv/dt`, over `0.1–0.5 s`: measured `29.75 N` against
///   `28.32 + 60 × 0.0234 + 2.886 × 0.005 = 29.73 N`. The buoy slows as its top nears the waterline and is at
///   `y = −0.0231 m`, `v = 0.017 m/s` at `t = 0.8 s`.
/// - Floating hydrostatic equilibrium (`ρ_b/ρ_w = 0.75`, zero damper force at rest): submerged
///   circular segment satisfies `(α − sin α·cos α)/π = 0.75` (`α = 113.9°`), giving equilibrium draft
///   `T_eq = R·(1 − cos α) = 0.0492 m` (`70.2 %` of diameter) and equilibrium center height
///   `y_eq = y_surf,eq + R·cos α ≈ +0.0084 m` (accounting for the `−2.5 mm` closed-tank waterline
///   drop from `y_surf,0 = +0.025 m` to `y_surf,eq = +0.0225 m` as `25 %` of the cylinder emerges;
///   total upward heave `Δy ≈ +48.4 mm`). The run stops at `t = 0.8 s`, before the top of the cylinder
///   reaches the waterline (`y = −0.010 m`, `t ≈ 1.8 s`). Run on to `8 s`, the buoy breaks through the surface
///   smoothly (force RMS about `0.6 N`, the flicker of the interface cells at the waterline) and creeps up to
///   `y ≈ +0.004 m` with `F_y ≈ W`, `4 mm` below `y_eq`: the lattice leaves a liquid film of about one cell on the
///   emerged top (a few newtons of extra load), a known limitation of the free-surface model.
/// - Discrete liquid mass conservation: initial water volume excluding the submerged cylinder is
///   `V_w ≈ 0.39 × 0.180 − π·0.035² = 0.0664 m³` (`M_w ≈ 66.4 kg`), tracked on `'Water tank'`
///   channels `'liquid mass'` and `'liquid volume'`, conserved to `1.2×10⁻⁷` over the run (`66.356 kg`) while the
///   cells the body passes are re-voxelized.
pub fn build() -> Project {
    let mut b = B::new(
        "2D buoyant cylinder rising under water (2-way VOF FSI)",
        "How fast does a submerged buoyant cylinder rise when a heave damper brakes it in a liquid 15 000 times as \
         viscous as water (ν = 0.015 m²/s, chosen for lattice stability: creeping flow, not a wave buoy in water)? \
         Two-way Volume-of-Fluid (VOF) free-surface fluid–structure interaction of a horizontal rigid cylinder \
         (R = 0.035 m, D = 0.070 m = 14 Δx, span L = 1.0 m, ρ_b = 750 kg/m³, mass m = 2.886 kg, weight W = 28.32 N) \
         constrained to vertical heave by a Chrono prismatic joint and a linear power-take-off (PTO) heave damper \
         (c = 60 N·s/m, zero force at static equilibrium) in a closed 0.40 m × 0.32 m water tank \
         (80 × 64 D2Q9 cells, Δx = 5.0 mm, ρ_w = 1000 kg/m³, ν = 0.015 m²/s, σ = 0.0728 N/m, g = 9.81 m/s² along −y, \
         u_lat = 0.035, τ = 0.659). The cylinder is released from rest fully submerged at y_0 = −0.040 m beneath a still \
         waterline at y_surf,0 = +0.025 m and rises under VOF: no analytical buoyancy is added, wetted-boundary pressure \
         and momentum exchange alone lift it. The cylinder moves 1.33 times its mass of water and is re-voxelized at every \
         exchange, so it is coupled by the staggered scheme ('Buoy FSI', load relaxation 0.5). The free-surface lattice damps \
         its pressure waves with a bulk viscosity, which keeps the loop stable from Δt = 0.5 to 4 ms (the run log names \
         the added-mass partitioned coupling where a step needs it). \
         Analytic checks: (1) full-submergence Archimedes buoyancy F_b = ρ_w·g·π·R²·L = 37.75 N exceeds weight \
         W = 28.32 N by 9.44 N (the lattice gives 38.3 N on the held buoy); (2) the viscosity makes the \
         ascent creeping flow, so the rise is bounded by the viscous drag and the damper at v ≈ 0.023 m/s (not 0.16 m/s), \
         with the force balance 'Buoy FSI | force y' = W + c·v + m·dv/dt ≈ 29.7 N, and y = −0.0231 m at t = 0.8 s; (3) the floating \
         equilibrium at ρ_b/ρ_w = 0.75 is the submerged circular segment (α − sin α·cos α)/π = 0.75 (α = 113.9°), draft \
         T_eq = R·(1 − cos α) = 0.0492 m (70.2 % of D), center height y_eq ≈ +0.0084 m after the 2.5 mm closed-tank \
         waterline drop to y_surf,eq = +0.0225 m; the run ends at 0.8 s, before the cylinder reaches the waterline at about \
         1.8 s (run on, it floats about 4 mm below y_eq: the lattice leaves a liquid film of about one cell on the \
         emerged top); (4) water volume V_w ≈ 0.0664 m³ and mass M_w ≈ 66.4 kg on 'Water tank', conserved to 1e-7. \
         CFD view: fill fraction φ and moving cylinder wake; Plots: 'Buoy motion | position y', 'Buoy FSI | force y', and \
         'Water tank | liquid mass'.",
    );

    let rho_w = 1000.0;
    let rho_b = 750.0;
    let rad = 0.035;
    let y0 = -0.040;
    let mass = rho_b * PI * rad * rad; // unit span L = 1.0 m

    let gnd = b.add("ground", "Ground", 100.0, 360.0, &[]);
    let buoy = b.add(
        "body",
        "Buoy",
        260.0,
        140.0,
        &[("mass", n(mass)), ("pos", v3(0.0, y0, 0.0))],
    );
    b.set_geom(buoy, cyl_asset("Buoy", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], rad));

    let rail = b.add(
        "prismatic",
        "Heave rail",
        200.0,
        260.0,
        &[("pos", v3(0.0, y0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    let pto = b.add(
        "tsda",
        "PTO damper",
        320.0,
        260.0,
        &[
            ("pa", v3(0.0, -0.16, 0.0)),
            ("pb", v3(0.0, y0, 0.0)),
            ("k", n(0.0)),
            ("c", n(60.0)),
            ("l0", n(0.12)),
        ],
    );

    let motion = b.add("point_probe", "Buoy motion", 260.0, 40.0, &[]);

    let dom = b.add(
        "cfd_domain",
        "Water tank",
        600.0,
        220.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(1.0)),
            ("cells", i(80)),
            ("fluid", ch("Custom")),
            ("rho", n(rho_w)),
            ("nu", n(0.015)),
            ("k", n(0.6)),
            ("cp", n(4182.0)),
            ("beta", n(2.0e-4)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("free_surface", yes()),
            ("surface_tension", n(0.0728)),
            ("u_lat", n(0.035)),
            ("frame_px", i(240)),
        ],
    );
    b.set_geom(dom, rect_asset("Water tank", [0.0, 0.0], [0.40, 0.32], 0.0));

    // Water fills y in [-0.16, +0.025] so the cylinder at y0 = -0.040 (R = 0.035) starts fully submerged
    let water = b.add(
        "cfd_liquid",
        "Water",
        440.0,
        280.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.0675, 0.0)),
            ("size", v3(0.40, 0.185, 1.0)),
        ],
    );

    let fsi = b.add(
        "cfd_body",
        "Buoy FSI",
        440.0,
        140.0,
        &[("source", ch("Wired body")), ("relax", n(0.5))],
    );

    let floor_probe = b.add(
        "cfd_probe",
        "Tank floor probe",
        780.0,
        220.0,
        &[("pos", v3(0.14, -0.14, 0.0))],
    );

    b.con(rail, "A", buoy, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(pto, "A", gnd, "frame");
    b.con(pto, "B", buoy, "frame");
    b.con(motion, "at", buoy, "frame");
    b.con(fsi, "body", buoy, "frame");
    b.con(fsi, "domain", dom, "objects");
    b.con(water, "domain", dom, "objects");
    b.con(floor_probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 0.80;
    s.dt = 0.001;
    s.out_dt = 0.01;
    b.p
}

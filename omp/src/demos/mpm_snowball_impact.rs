#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// 3D elastoplastic snowball impact against a fixed coupled rigid target wall using `mpm_domain`
/// (MLS-MPM / APIC with Stomakhin et al. 2013 compaction-hardening snow and Hu et al. 2018
/// two-way rigid-body SDF momentum exchange).
///
/// Analytic / physical references (Stomakhin et al. 2013; Hu et al. 2018):
/// - Seeded snow block: 0.20 m x 0.20 m x 0.20 m (V_0 = 0.008000 m^3) at dx = 0.04 m, ppc = 8
///   (step = 0.02 m) => 10 x 10 x 10 = 1,000 Lagrangian material points; exact mass conservation
///   Snowball | total_mass = rho_0 * V_0 = 400.0 * 0.008 = 3.2000 kg and
///   Snowball | particle_count = 1000 throughout the run.
/// - Constitutive law: fixed-corotated elastoplastic snow (E_0 = 60 kPa, nu = 0.20, hardening
///   exponent xi = 10.0, critical singular-value stretch bounds [0.975, 1.0075] -> compressive
///   yield stress sigma_y ~= E_0 * 0.025 = 1.5 kPa). At launch speed v_0 = 5.0 m/s, dynamic
///   impact pressure rho_0 * v_0^2 = 10.0 kPa ~= 6.7 * sigma_y drives deep compressive plastic
///   splat and compaction hardening against the target wall while dissipating >95% of the initial
///   kinetic energy K_0 = 0.5 * m * v_0^2 = 40.00 J.
/// - Impact timing & horizontal impulse conservation: leading snow face (x = 0.40 m) travels
///   0.20 m to the fixed target wall front face (x = 0.60 m) in t_hit = 0.20 / 5.0 = 0.040 s
///   (dropping only 0.5 * g * t_hit^2 = 7.8 mm under gravity). Crushing completes across
///   Delta_t ~= L / v_0 = 0.040 s (t in [0.04, 0.14] s), arresting the splatted mass near the
///   wall face and transferring horizontal momentum into the wall reaction channel:
///   integral(Snowball | rigid_fx dt) = m * (v_0 - v_rebound) >= m * v_0 = 16.00 N*s
///   (typically 16-20 N*s with small residual elastic springback).
pub fn build() -> Project {
    let mut b = B::new(
        "MPM elastoplastic snowball impact on a rigid wall (Compaction)",
        "A 0.20 m x 0.20 m x 0.20 m elastoplastic snow block (rho_0 = 400 kg/m^3, m = 3.200 kg, \
         E_0 = 60 kPa, nu = 0.20, exponential compaction hardening xi = 10, dx = 0.04 m, ppc = 8, \
         1,000 Lagrangian particles) is launched horizontally at v_0 = 5.0 m/s along +X into a fixed \
         two-way coupled rigid target wall (front face at x = 0.60 m, mu = 0.35). Simulated with the \
         3D MLS-MPM / APIC continuum solver (mpm_domain, Stomakhin et al. 2013 fixed-corotated snow \
         plasticity + Hu et al. 2018 rigid-body SDF momentum exchange on CubeCL GPU or Rayon CPU). \
         Analytic checks: (1) exact mass invariance Snowball | total_mass = 3.2000 kg and \
         Snowball | particle_count = 1000 across all time steps; (2) leading face impacts the wall \
         at t_hit = 0.20 / 5.0 = 0.040 s with dynamic pressure rho_0 * v_0^2 = 10.0 kPa (~6.7x yield \
         stress 1.5 kPa), producing a deep compressive plastic splat that dissipates >95% of the \
         initial K_0 = 40.00 J kinetic energy; (3) the integrated horizontal wall reaction impulse \
         satisfies int(Snowball | rigid_fx dt) = m * (v_0 - v_rebound) >= m * v_0 = 16.00 N*s \
         (typically 16-20 N*s with small elastic springback).",
    );

    b.add(
        "mpm_domain",
        "Snowball",
        200.0,
        210.0,
        &[
            ("material", ch("Snow (Compaction)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(1.0, 0.60, 0.60)),
            ("dx", n(0.04)),
            ("rho", n(400.0)),
            ("young", n(6.0e4)),
            ("nu", n(0.20)),
            ("hardening", n(10.0)),
            ("wall_friction", n(-1.0)),
            ("seed_min", v3(0.20, 0.20, 0.20)),
            ("seed_max", v3(0.40, 0.40, 0.40)),
            ("init_vel", v3(5.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", txt("TargetWall")),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let wall = b.add(
        "body",
        "TargetWall",
        480.0,
        140.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.66, 0.30, 0.30)),
            ("collide", yes()),
            ("friction", n(0.35)),
            ("restitution", n(0.05)),
        ],
    );
    b.set_geom(
        wall,
        box_asset("TargetWall", [0.0; 3], [0.12, 0.56, 0.60], [0.0; 3]),
    );

    let floor = b.add(
        "floor",
        "Floor",
        480.0,
        300.0,
        &[("friction", n(0.35)), ("restitution", n(0.05))],
    );
    b.set_geom(
        floor,
        box_asset("Floor", [0.50, 0.30, -0.05], [1.20, 0.80, 0.10], [0.0; 3]),
    );

    b.note(
        80.0,
        40.0,
        "Elastoplastic snow (m = 3.20 kg, v_0 = 5.0 m/s, E = 60 kPa, 1,000 particles) impacting TargetWall: plastic splat + int(rigid_fx dt) >= 16.0 N*s",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.25;
    s.dt = 1.0e-3;
    s.out_dt = 2.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

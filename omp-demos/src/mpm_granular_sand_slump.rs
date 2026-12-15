#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 3D Drucker-Prager granular sand column slump and two-way rigid sphere impact using `mpm_domain`
/// (MLS-MPM / APIC via `omp-mpm` CubeCL GPU or Rayon CPU fallback).
///
/// Analytic / physical references (Klar et al. 2016; Hu et al. 2018; Lajeunesse et al. 2005):
/// - Seeded column: 0.28 m x 0.28 m x 0.24 m (V_0 = 0.018816 m^3), dx = 0.04 m, ppc = 8
///   => 14 x 14 x 12 = 2,352 Lagrangian material points; exact mass conservation
///   M_sand = rho_0 * V_0 = 1800 * 0.018816 = 33.8688 kg (constant across all steps).
/// - Drucker-Prager internal friction angle phi = 30 deg:
///   yield cone parameter alpha_DP = sqrt(2/3) * 2*sin(phi)/(3 - sin(phi)) = 0.3266,
///   automatic base friction mu_w = tan(30 deg) = 0.5774.
/// - Slump & angle of repose: column collapses under gravity toward a pile with slope near
///   theta_r ~= 30 deg (equivalent-volume circular cone: R_f = (3*V_0/(pi*tan 30 deg))^(1/3) = 0.315 m,
///   H_f = 0.182 m), lowering Sand | com_z from 0.120 m while dissipating plastic kinetic energy.
/// - Two-way sphere impact: rigid sphere (R = 0.07 m, m = 2.5 kg, weight W = 24.53 N) released from
///   z = 0.36 m impacts the column top (z = 0.24 m) at t ~= sqrt(2*0.05/9.81) = 0.101 s (v_imp ~= 0.99 m/s),
///   generating an upward granular reaction Sand | rigid_fz > 0 that arrests and supports the sphere.
pub fn build() -> Project {
    let mut b = B::new(
        "MPM granular sand slump and rigid sphere impact (Drucker-Prager)",
        "A 3D granular sand column (0.28 m x 0.28 m x 0.24 m, rho_0 = 1800 kg/m^3, E = 200 kPa, nu = 0.25, \
         internal friction angle phi = 30 deg) slumps under gravity while a 2.5 kg rigid sphere (R = 0.07 m, \
         released 5 cm above the column crown at z = 0.36 m) impacts the sand bed. Simulated with the 3D \
         MLS-MPM / APIC continuum solver (mpm_domain, Klar et al. 2016 Hencky-strain Drucker-Prager \
         elastoplasticity and Hu et al. 2018 two-way rigid-body momentum exchange on CubeCL GPU or Rayon CPU \
         fallback; compact grid dx = 0.04 m, ppc = 8, 2,352 particles). Analytic checks: (1) exact Lagrangian \
         mass conservation Sand | total_mass = 33.8688 kg and Sand | particle_count = 2352 throughout the run; \
         (2) Drucker-Prager cone parameter alpha_DP = 0.3266 (mu_w = tan 30 deg = 0.5774) arrests lateral spread \
         near the 30 deg angle of repose (equivalent cone R_f = 0.315 m, H_f = 0.182 m), dropping Sand | com_z \
         from 0.120 m into a settled heap; (3) the falling sphere contacts the sand around t ~= 0.10 s at \
         v_imp ~= 0.99 m/s and experiences a strong upward granular reaction (Sand | rigid_fz > 0, weight 24.5 N).",
    );

    b.add(
        "mpm_domain",
        "Sand",
        240.0,
        200.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(1.0, 1.0, 0.64)),
            ("dx", n(0.04)),
            ("rho", n(1800.0)),
            ("young", n(2.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(30.0)),
            ("wall_friction", n(-1.0)),
            ("seed_min", v3(0.36, 0.36, 0.0)),
            ("seed_max", v3(0.64, 0.64, 0.24)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", txt("Impactor")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let sphere = b.add(
        "body",
        "Impactor",
        480.0,
        140.0,
        &[
            ("mass", n(2.5)),
            ("pos", v3(0.50, 0.50, 0.36)),
            ("collide", yes()),
            ("friction", n(0.4)),
            ("restitution", n(0.1)),
        ],
    );
    b.set_geom(sphere, sphere_asset("Impactor", [0.0; 3], 0.07));
    b.p.comp_mut(sphere).unwrap().material = Some("steel_s355".into());

    let floor = b.add(
        "floor",
        "Floor",
        480.0,
        300.0,
        &[("friction", n(0.58)), ("restitution", n(0.1))],
    );
    b.set_geom(floor, box_asset("Floor", [0.5, 0.5, -0.05], [1.2, 1.2, 0.1], [0.0; 3]));

    b.note(
        80.0,
        40.0,
        "Drucker-Prager sand (phi = 30 deg, 2,352 particles, M = 33.87 kg) + two-way coupled 2.5 kg sphere (R = 0.07 m)",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.75;
    s.dt = 2.0e-3;
    s.out_dt = 5.0e-3;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}

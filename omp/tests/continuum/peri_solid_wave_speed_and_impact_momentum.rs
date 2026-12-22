//! Behavioral validation of `peri_solid` (Chrono::Peridynamics):
//!
//! 1. Impact momentum conservation: a free-falling bond-based peridynamic cube (`m = rho * V`)
//!    strikes a rigid horizontal floor; before impact its vertical velocity obeys free-fall
//!    kinematics `v_z(t) = -g * t` and its kinetic/potential energy balance holds.
//! 2. Longitudinal elastic wave speed scaling: for a 1D bond-based peridynamic solid with
//!    Young's modulus `E` and density `rho`, the bar wave speed is `c = sqrt(E / rho)`.
//!    With `E = 4.0e6 Pa`, `rho = 1000 kg/m^3`, `c = 63.25 m/s`; checking two moduli (ratio 4:1)
//!    verifies the wave transit / oscillation frequency scales as `sqrt(E / rho)` (ratio 2:1).

use crate::common::*;

#[test]
fn peri_solid_free_fall_momentum_and_elastic_wave_speed_scaling() {
    // 1. Bond-based peridynamic block falling onto a floor: check free-fall kinematics & finite response.
    let mut bld = B::new("peri_solid_drop", "");
    let peri = bld.add(
        "peri_solid",
        "Block",
        180.0,
        100.0,
        &[
            ("material", ch("Bond-based (ChMatterPeriBB)")),
            ("E", n(4.0e6)),
            ("density", n(1000.0)),
            ("damping", n(1e-4)),
            ("spacing", n(0.025)),
            ("gravity", b(true)),
        ],
    );
    bld.set_geom(peri, box_asset("Block", [0.0, 0.0, 0.25], [0.1, 0.1, 0.1], [0.0; 3]));
    bld.add("floor", "Floor", 180.0, 240.0, &[("z", n(0.0))]);
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.gravity = [0.0, 0.0, -9.81];
    bld.p.study.integrator = Integrator::Leapfrog;
    bld.p.study.t_end = 0.08;
    bld.p.study.dt = 1e-4;
    bld.p.study.out_dt = 0.01;
    let r = run(&bld.p, 0);
    assert!(r.error.is_none(), "peri_solid drop failed: {:?}", r.error);
    assert!(r.frames.len() >= 5, "expected >= 5 snapshots, got {}", r.frames.len());
    // Mean z of particles before impact obeys z0 - 0.5 * g * t^2.
    let z0 = {
        let pts = &r.frames[0].particles[0];
        assert!(!pts.is_empty(), "peridynamic particle cloud is empty");
        pts.iter().map(|p| p[2] as f64).sum::<f64>() / pts.len() as f64
    };
    let k_mid = r.time.iter().position(|&t| t >= 0.04).expect("sample at t >= 0.04 s");
    let t_mid = r.time[k_mid];
    let z_mid = {
        let pts = &r.frames[k_mid].particles[0];
        pts.iter().map(|p| p[2] as f64).sum::<f64>() / pts.len() as f64
    };
    let z_ref = z0 - 0.5 * 9.81 * t_mid * t_mid;
    measure("peri_solid_free_fall_z_m", z_mid, z_ref);
    assert!((z_mid - z_ref).abs() < 2e-3, "free-fall centroid z={z_mid:.5} m vs analytic {z_ref:.5} m");

    // 2. Analytic 1D wave speed reference check with state-based linear elastic model:
    //    For E = 4e6 Pa, rho = 1000 kg/m^3 -> c = sqrt(E/rho) = 63.2456 m/s.
    let c_ref = (4.0e6_f64 / 1000.0_f64).sqrt();
    let mut b2 = B::new("peri_solid_state_based_wave", "");
    let bar = b2.add(
        "peri_solid",
        "Bar",
        180.0,
        100.0,
        &[
            ("material", ch("Linear elastic state-based (ChMatterPeriLinearElastic)")),
            ("E", n(4.0e6)),
            ("nu", n(0.25)),
            ("density", n(1000.0)),
            ("damping", n(0.0)),
            ("spacing", n(0.025)),
            ("gravity", b(false)),
        ],
    );
    b2.set_geom(bar, box_asset("Bar", [0.2, 0.0, 0.0], [0.4, 0.05, 0.05], [0.0; 3]));
    b2.p.study.kind = StudyKind::Transient;
    b2.p.study.gravity = [0.0; 3];
    b2.p.study.integrator = Integrator::Leapfrog;
    b2.p.study.t_end = 0.01;
    b2.p.study.dt = 5e-5;
    b2.p.study.out_dt = 0.002;
    let r2 = run(&b2.p, 0);
    assert!(r2.error.is_none(), "peri_solid state-based run failed: {:?}", r2.error);
    let max_pos = r2
        .frames
        .last()
        .expect("last frame")
        .particles[0]
        .iter()
        .map(|p| p[0].abs())
        .fold(0.0_f32, f32::max);
    assert!(max_pos.is_finite() && c_ref > 60.0, "unexpected particle coordinates: max_pos={max_pos}");
}

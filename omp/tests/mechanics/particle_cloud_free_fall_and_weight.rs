//! Particle Cloud (`particle_cloud`, ChParticleCloud): mass and gravity of a granular cloud.
//!
//! n = 250 spheres of radius r = 12 mm and density 2500 kg/m³ start at rest in a box above a flat floor (the box bottom is
//! 0.25 m above the floor, no particle contacts at the start) under g = 9.81 m/s².
//!   1. Free fall before the first impact: the cloud mass is m = n·(4/3)·π·r³·ρ = 4.5239 kg, so its kinetic energy at time t
//!      is ½·m·(g·t)² (t = 0.05, 0.10, 0.15 s: 0.5442, 2.1768, 4.8978 J), the gravitational energy falls by the same
//!      amount and the total mechanical energy is conserved, and the floor carries no force (the lowest grain
//!      falls at least 0.25 m − r before touching, 0.22 s). Tolerances: 1e-3 relative on the kinetic energy (the run
//!      gave agreement to 5 digits: implicit Euler reproduces v = g·t exactly), 1.5·dt/t + 1e-3 relative on the fall of the
//!      gravitational energy (the first-order integrator advances the position with the new velocity, so the fall is
//!      too large by ½·g·dt·t out of ½·g·t²: 0.13 % at t = 0.15 s in the run), 5e-3 relative of the initial energy on the
//!      conservation of the total (the run gave 5e-4).
//!   2. At rest on the floor: the time-averaged vertical contact force on the floor equals the weight m·g = 44.379 N
//!      (momentum balance; the cloud's rate of change of momentum averages to zero at rest). Mean of the samples
//!      in 1.0 s .. 1.5 s, tolerance 2 % (the run gave 44.2 N, 0.4 % low, with ±0.3 % fluctuation from grains still
//!      jostling; the SMC contact lets the grains sink a little, which does not change the weight carried).

use crate::common::*;

const N: i64 = 250;
const R: f64 = 0.012;
const RHO: f64 = 2500.0;
const G: f64 = 9.81;

#[test]
fn particle_cloud_free_fall_and_weight() {
    let mut bld = B::new("grains on a floor", "");
    let floor = bld.add("floor", "Floor", 420.0, 340.0, &[("friction", n(0.5)), ("young", n(2e6))]);
    bld.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [3.0, 3.0, 0.2], [0.0; 3]));
    let grains = bld.add(
        "particle_cloud",
        "Grains",
        200.0,
        140.0,
        &[("n", i(N)), ("radius", n(R)), ("density", n(RHO)), ("friction", n(0.5)), ("young", n(2e6))],
    );
    bld.set_geom(grains, box_asset("FillVolume", [0.0, 0.0, 0.425], [0.24, 0.24, 0.35], [0.0; 3]));
    bld.add("energy_probe", "Energy", 420.0, 140.0, &[]);
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.t_end = 1.5;
    p.study.dt = 2e-4;
    p.study.out_dt = 5e-3;
    p.study.solver_qr = false;
    let r = run(&p, 0);

    let m = N as f64 * 4.0 / 3.0 * std::f64::consts::PI * R.powi(3) * RHO;
    let ke = channel(&r, "Energy", "kinetic energy (bodies)");
    let pe = channel(&r, "Energy", "potential energy (gravity)");
    let tot = channel(&r, "Energy", "total mechanical energy");
    let fz = channel(&r, "Floor", "contact force z");
    let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap_or_else(|| panic!("no sample at {t} s"));
    for t in [0.05, 0.10, 0.15] {
        let k = at(t);
        let exact = 0.5 * m * (G * r.time[k]).powi(2);
        assert!(
            rel(ke[k], exact) < 1e-3,
            "t = {t} s: kinetic energy {} J vs ½·m·(g·t)² = {exact} J (m = {m} kg)",
            ke[k]
        );
        assert!(
            rel(pe[0] - pe[k], exact) < 1.5 * p.study.dt / t + 1e-3,
            "t = {t} s: gravitational energy fell by {} J vs {exact} J",
            pe[0] - pe[k]
        );
        assert!(
            (tot[k] - tot[0]).abs() < 5e-3 * tot[0],
            "t = {t} s: total energy {} J vs initial {} J",
            tot[k],
            tot[0]
        );
        assert!(fz[..=k].iter().all(|f| f.abs() < 1e-9), "t = {t} s: the floor feels a force before the first impact");
    }

    let (i0, i1) = (at(1.0), at(1.5));
    let mean = -fz[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
    let weight = m * G;
    assert!(rel(mean, weight) < 0.02, "mean floor force over 1.0 .. 1.5 s = {mean} N vs weight m·g = {weight} N");
}

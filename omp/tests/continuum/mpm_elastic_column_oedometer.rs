//! MPM elastic column in laterally confined compression under its own weight.
//!
//! Source: one-dimensional confined compression (oedometer). With zero lateral strain the axial
//! stress `rho g (h - z)` is carried by the constrained modulus `M = E (1 - nu) / ((1 + nu)(1 - 2 nu))`, so
//! the centre of mass sinks by `rho g h^2 / (3 M)`. Example `mpm_elastic_column_oedometer`
//! (`rho = 1000 kg/m^3`, `h = 0.20 m`, `E = 200 kPa`, `nu = 0.3`): `M = 269.2 kPa`, drop 0.486 mm,
//! mass `rho * 0.1 * 0.1 * 0.2 = 2.0 kg`, 2000 particles (5 x 5 x 10 cells, 8 per cell).
//!
//! The released column rings about its static state (no physical damping), so the reference is the
//! time average over the last 0.3 s (several periods of about 0.05 s). Tolerance 5 %: the average
//! over a finite, non-integer number of periods, the MPM grid transfer, and the nonlinear
//! hyperelastic response (strain below 1 %).

use crate::common::*;

#[test]
fn mpm_elastic_column_sinks_by_rho_g_h2_over_3m() {
    const RHO: f64 = 1000.0;
    const G: f64 = 9.81;
    const H: f64 = 0.20;
    const E: f64 = 2.0e5;
    const NU: f64 = 0.3;

    let p = demo_id("mpm_elastic_column_oedometer");
    let r = run(&p, 0);

    assert_rel_close(last(&r, "Sand", "total_mass"), RHO * 0.1 * 0.1 * H, 1e-6, "total mass");
    assert_eq!(last(&r, "Sand", "particle_count"), 2000.0, "particle count");
    let z = channel(&r, "Sand", "com_z");
    assert!((z[0] - 0.10).abs() < 1e-3, "initial centre of mass {} m", z[0]);

    let m_oed = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU));
    let drop_ref = RHO * G * H * H / (3.0 * m_oed);
    let tail: Vec<f64> = r.time.iter().zip(&z).filter(|(t, _)| **t >= 0.3).map(|(_, z)| *z).collect();
    let drop = 0.10 - tail.iter().sum::<f64>() / tail.len() as f64;
    assert!(
        rel(drop, drop_ref) < 0.05,
        "mean centre-of-mass drop {drop:.6e} m vs rho g h^2 / (3 M) = {drop_ref:.6e} m"
    );
}

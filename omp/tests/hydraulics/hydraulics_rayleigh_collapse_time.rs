//! Rayleigh collapse of an empty bubble: t_c = 0.91468 R0 sqrt(rho/dp) (Rayleigh 1917).
//!
//! R0 = 1 mm in water (rho = 998.2 kg/m3) under dp = 1 bar, no gas, vapour or surface tension. The integrator
//! holds the collapse at 1e-3 R0, which is reached 3e-8 of t_c before the singularity. Tolerance 0.5 %.

use omp::hyd::bubble::Bubble;

#[test]
fn rayleigh_collapse_time() {
    let (r0, rho, dp) = (1e-3, 998.2, 1e5);
    let mut b = Bubble::equilibrium(r0, 0.0, 0.0, 0.0, rho, 0.0, 1.4);
    assert_eq!(b.p_g0, 0.0);
    let dt = 1e-7;
    let mut t = 0.0;
    while b.r > 1.01 * b.r_min * r0 && t < 1e-3 {
        b.advance(dp, dt);
        t += dt;
    }
    let tc = 0.91468 * r0 * (rho / dp).sqrt();
    assert!((t - tc).abs() / tc < 0.005, "collapse after {t} s vs {tc} s");
}

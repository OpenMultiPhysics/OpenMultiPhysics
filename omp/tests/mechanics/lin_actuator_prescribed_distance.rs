//! Lock linear actuator (ChLinkLockLinActuator, example `lock_links`): the distance between a point of the mass
//! (sphere, centre at (3.5, 0, 0.5)) and a point on ground (3.5, 0, 1.2) is imposed as d(t) = d₀ + f(t), with the initial
//! distance d₀ = 0.7 m and f = 0.15·sin(2π·t) m. The mass therefore moves on z(t) = 1.2 − d(t) = 0.5 − 0.15·sin(2π·t),
//! with acceleration z̈ = 0.15·(2π)²·sin(2π·t), and the actuator must carry the weight plus the inertia force, so the
//! reaction on the second part (ground) is F_z = −m·(g + z̈) (the force on ground is opposite to the force that holds up the
//! mass). Source: kinematics of a prescribed-distance constraint; Newton's second law for the mass.
//!
//! Mass: sphere r = 0.08 m, ρ = 2000 kg/m³, m = 4.2893 kg (weight 42.08 N, inertia force amplitude 25.4 N). Tolerances:
//! position 1e-3 m (0.7 % of the 0.15 m stroke; the constraint is solved at position level, the run gives 1e-8 m
//! violation), acceleration 2 % of its 5.92 m/s² peak (backward-Euler acceleration error ≈ A·ω³·dt = 0.04 m/s²), reaction
//! force 2 % of the weight.

use crate::common::*;

#[test]
fn lin_actuator_prescribed_distance() {
    let r = run(&demo_id("lock_links"), 0);
    let (amp, w, g) = (0.15f64, 2.0 * std::f64::consts::PI, 9.81f64);
    let m = 4.0 / 3.0 * std::f64::consts::PI * 0.08f64.powi(3) * 2000.0;
    let z = channel(&r, "Mass", "position z");
    let az = channel(&r, "Mass", "acceleration z");
    let fz = channel(&r, "Actuator", "reaction Fz");
    let cv = channel(&r, "Actuator", "constraint violation");
    let (mut zmin, mut zmax) = (f64::MAX, f64::MIN);
    for k in 0..r.time.len() {
        let t = r.time[k];
        let z_exact = 0.5 - amp * (w * t).sin();
        let a_exact = amp * w * w * (w * t).sin();
        assert!((z[k] - z_exact).abs() < 1e-3, "t = {t}: z = {} vs {z_exact}", z[k]);
        // accelerations and reactions are results of the solves, so they exist from the first step on
        if k > 0 {
            assert!((az[k] - a_exact).abs() < 0.02 * amp * w * w, "t = {t}: z̈ = {} vs {a_exact}", az[k]);
            let f_exact = -m * (g + a_exact);
            assert!(
                (fz[k] - f_exact).abs() < 0.02 * m * g,
                "t = {t}: actuator reaction {} N vs −m·(g + z̈) = {f_exact}",
                fz[k]
            );
        }
        assert!(cv[k] < 1e-4, "t = {t}: constraint violation {} m", cv[k]);
        zmin = zmin.min(z[k]);
        zmax = zmax.max(z[k]);
    }
    assert!((zmax - zmin - 2.0 * amp).abs() < 2e-3, "stroke {} m vs {}", zmax - zmin, 2.0 * amp);
}

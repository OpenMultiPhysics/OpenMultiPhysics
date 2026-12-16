//! Heat delivered through the `heat` interface of a 2D axisymmetric magnetic domain. A conducting rod (R = 25 mm,
//! sigma = 2e6 S/m, 0.6 m long) in a 0.7 m, 100-turn solenoid sees a current step to 10 A; the eddy-current loss of the domain
//! heats a thermal mass C = 1 mJ/K that has no path to an ambient. Checked:
//!   heat that left the domain = sum(P_k dt)  (each step delivers its loss over the step, so the right-rectangle sum),
//!   temperature rise = that heat / C         (adiabatic mass),
//!   total heat = B0^2 V / (2 mu0)            (the source supplies B0^2 V / mu0 while the field energy in the rod grows
//!                                             by B0^2 V / (2 mu0)), B0 = field applied in the gap, V = pi R^2 L;
//! and that the loss is zero before the step and ends near zero (the field has soaked in).
//!
//! Tolerances: the heat interface moves the loss of a step into the mass in the same exchange step, with any rest as a debt
//! paid in the next one; after 160 steps the last debt is a negligible part, so the balance holds to 1e-3. The closed form is for a long rod:
//! the 0.6 m rod has end regions that are not shielded the same way and backward Euler at 12.5 us still under-resolves the
//! fastest mode (the heat rises from 0.99 mJ at 50 us to 1.05 mJ at 12.5 us and 1.07 mJ at 6 us), so it is compared to 25%.

use crate::common::*;
use omp::mag::MU0;

const C_MASS: f64 = 1e-3;
const R_ROD: f64 = 0.025;
const L_ROD: f64 = 0.6;

#[test]
fn axisymmetric_eddy_loss_heats_the_mass_connected_to_the_domain() {
    let r = run(&demo_id("mag_axi_eddy_loss_heat"), 0);
    let t = &r.time;
    let n = t.len();
    let p = channel(&r, "RodDomain", "total eddy loss");
    let temp = channel(&r, "Rod", "temperature");
    let b0 = last(&r, "GapBz", "Bz");

    let e_loss: f64 = (1..n).map(|k| p[k] * (t[k] - t[k - 1])).sum();
    let rise = temp[n - 1] - temp[0];
    assert!(rise > 0.1, "the mass must warm: {rise} K");
    assert_rel_close(rise * C_MASS, e_loss, 1e-3, "heat stored in the mass vs integral of the eddy loss");
    assert!(temp.windows(2).all(|w| w[1] >= w[0] - 1e-12), "an adiabatic mass only warms");
    assert!(p[0].abs() < 1e-9, "no loss before the step: {} W", p[0]);
    assert!(
        p[n - 1] < 1e-3 * p.iter().cloned().fold(0.0, f64::max),
        "the loss dies out after the field has soaked in: {} W",
        p[n - 1]
    );

    let v = std::f64::consts::PI * R_ROD * R_ROD * L_ROD;
    let w_long_rod = b0 * b0 * v / (2.0 * MU0);
    assert_rel_close(e_loss, w_long_rod, 0.25, "Joule heat B0^2 V / (2 mu0)");
}

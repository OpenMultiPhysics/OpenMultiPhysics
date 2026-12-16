//! Heat delivered through the `heat` interface of a 3D edge-element magnetic domain. An aluminium sphere (a = 30 mm,
//! sigma = 3.5e7 S/m) in a toroidal ring coil sees a current step to 100 A; the eddy-current loss of the domain heats a
//! thermal mass C = 0.5 J/K that has no path to an ambient. Checked:
//!   heat that left the domain = sum(P_k dt)  (each step delivers its loss over the step, so the right-rectangle sum),
//!   temperature rise = that heat / C         (adiabatic mass),
//!   total heat = pi a^3 B0^2 / mu0           (the sphere first excludes the field like a perfect diamagnet, induced moment
//!                                             m = -(2 pi a^3 / mu0) B0, and the eddy currents dissipate the energy |m| B0 / 2),
//! with B0 the final field at the centre; the loss is zero before the step and ends near zero.
//!
//! Tolerances: the heat interface passes the loss of a step into the mass in the same exchange step (the rest as a debt paid in
//! the next), so after 80 steps the balance holds to 1e-3 (2e-8 measured). The closed form is for a uniform applied field: the
//! ring field is 24% stronger at the rim of the sphere than at its centre, and the coarse Tet4 mesh (45 mm to 11 mm) with
//! backward Euler at 0.5 ms adds some error, so it is compared to 25% (13% measured).

use crate::common::*;
use omp::mag::MU0;

const C_MASS: f64 = 0.5;
const A_SPHERE: f64 = 0.03;

#[test]
fn edge_element_eddy_loss_heats_the_mass_connected_to_the_domain() {
    let r = run(&demo_id("mag_edge_3d_eddy_loss_heat"), 0);
    let t = &r.time;
    let n = t.len();
    let p = channel(&r, "SphereDomain", "total eddy loss");
    let temp = channel(&r, "Sphere", "temperature");
    let b0 = last(&r, "SphereCentre", "Bz");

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

    let w_sphere = std::f64::consts::PI * A_SPHERE.powi(3) * b0 * b0 / MU0;
    assert_rel_close(e_loss, w_sphere, 0.25, "Joule heat pi a^3 B0^2 / mu0");
}

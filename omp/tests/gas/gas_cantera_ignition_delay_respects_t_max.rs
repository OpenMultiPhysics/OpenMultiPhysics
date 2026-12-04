//! The Cantera constant-volume ignition delay of the bridge honours its time limit `t_max`: stoichiometric H2–air at
//! 1100 K, 10 bar (GRI-Mech 3.0) ignites after some τ; a limit of 3 τ finds the same τ, and a limit of τ/2, before
//! the thermal runaway, returns "no ignition" instead of a delay beyond the limit (the old code checked the limit only
//! after recording the temperature rise, so a step that crossed `t_max` could report a delay above it).
//!
//! Reference: the delay is a property of the mixture (steepest temperature rise of the adiabatic constant-volume
//! reactor), independent of the search window: the two windows that contain τ agree to the integrator tolerance (1 %).
//! A window ending at 0.5 τ cannot contain the maximum of dT/dt, which lies at τ, and the temperature rise there is
//! well below the 400 K ignition criterion.

use crate::common::*;

#[test]
fn ignition_delay_window_respects_t_max() {
    if !omp::gas::cantera::available() {
        return;
    }
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let path = omp::gas::thermo::resolve(&mech.file).map(|p| p.display().to_string()).unwrap_or(mech.file.clone());
    let gas = omp::gas::cantera::Gas::new(&path, &mech.phase).unwrap();
    let y = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let (t, p) = (1100.0, 1e6);

    let tau = gas.ignition_delay(t, p, &y, 3e-3).unwrap().expect("H2-air at 1100 K, 10 bar ignites within 3 ms");
    assert!(tau > 1e-6 && tau < 2e-3, "ignition delay {tau} s");

    let wide = gas.ignition_delay(t, p, &y, 3.0 * tau).unwrap().expect("window of 3 tau contains the ignition");
    assert!(rel(wide, tau) < 0.01, "delay {wide} s with t_max = 3 tau vs {tau} s");

    let short = gas.ignition_delay(t, p, &y, 0.5 * tau).unwrap();
    assert!(short.is_none_or(|d| d <= 0.5 * tau), "delay {short:?} s reported beyond t_max = {} s", 0.5 * tau);
    assert!(short.is_none(), "no ignition can be found in a window ending at 0.5 tau, got {short:?}");
}

//! Sum rule of the normalized kinetic sensitivities of an adiabatic ignition: scaling every reaction rate by the same
//! factor is a rescaling of time, so the sensitivities add up to the logarithmic time derivative of the state
//! (Cantera CVODES forward sensitivities, `h2o2.yaml`, stoichiometric H2-air, constant pressure, 1200 K, 1 atm).
//!
//! Reference: let every rate multiplier m_i = s. The governing equations d y / d t = F(y; s k) are those of the original
//! system with t replaced by s t, so y(t; s) = y(s t; 1) for the constant-pressure adiabatic reactor, whose equations
//! have no explicit time dependence. Differentiating at s = 1,
//!   sum_i d y / d ln A_i = d y / d ln s = t dy/dt   =>   sum_i S_i = t (dy/dt) / y,
//! for the temperature and for any species mass fraction (the multiplier of a reaction scales its net rate, forward and
//! reverse together, so the thermodynamics are untouched). The right-hand side is a finite difference of the reactor
//! history, which involves none of the sensitivity code: for the temperature and the H2O mass fraction at 0.88 of the
//! ignition delay (about 40 us of 45 us, where T has risen by about 40 K and the sum is 0.5 for T), central
//! differences over +/- 0.1 % of the time.
//!
//! Tolerance: 5 %. The sensitivities are integrated with a relative tolerance of 1e-4 (the 29 terms are of both signs
//! and of the order of the sum, so the summed error stays below a few 1e-3), the reactor history with 1e-9, and the
//! central difference has a truncation error below 1e-4 for these smooth histories.
//!
//! Skipped without Cantera. Run: about 0.5 s in release mode.

use omp::chem::{KineticsGas, ReactorMode};
use omp::gas::cantera::Gas;
use omp::gas::thermo;
use omp::model::ChemSettings;

const T0: f64 = 1200.0;
const P0: f64 = 101_325.0;

#[test]
fn ignition_sensitivities_sum_to_the_logarithmic_time_derivative() {
    if !crate::require_cantera() {
        return;
    }
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml thermo");
    let kg = KineticsGas::new("h2o2.yaml", "").expect("load h2o2.yaml KineticsGas");
    let gas = Gas::new("h2o2.yaml", "").expect("load h2o2.yaml Gas");
    let y0 = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoichiometric H2/air");
    let i_h2o = kg.species_index("H2O").expect("H2O");

    let tau = gas
        .ignition_delay_mode(true, T0, P0, &y0, 5e-3, &ChemSettings::default())
        .expect("ignition delay")
        .expect("1200 K stoichiometric H2/air ignites");
    let t = 0.88 * tau;
    let sens = kg.sensitivity(ReactorMode::ConstantPressure, T0, P0, &y0, t, Some(i_h2o)).expect("sensitivity");
    assert_eq!(sens.sens_t.len(), kg.nrxn());
    let sum_t: f64 = sens.sens_t.iter().sum();
    let sum_y: f64 = sens.sens_y.iter().sum();

    let h = 1e-3 * t;
    let hist = gas.reactor(true, T0, P0, &y0, &[t - h, t, t + h], 0.0, 0.0).expect("reactor history");
    let ref_t = t * (hist.t[2] - hist.t[0]) / (2.0 * h) / hist.t[1];
    let ref_y = t * (hist.y[2][i_h2o] - hist.y[0][i_h2o]) / (2.0 * h) / hist.y[1][i_h2o];

    assert!(ref_t > 0.1 && ref_y > 1.0, "the reference sums are not significant: T {ref_t}, H2O {ref_y}");
    assert!(
        (sum_t - ref_t).abs() <= 0.05 * ref_t,
        "sum of S_T over all reactions {sum_t:.5} vs t (dT/dt) / T = {ref_t:.5} at t = {t:.3e} s"
    );
    assert!(
        (sum_y - ref_y).abs() <= 0.05 * ref_y,
        "sum of S_H2O over all reactions {sum_y:.5} vs t (dY/dt) / Y = {ref_y:.5} at t = {t:.3e} s"
    );
}

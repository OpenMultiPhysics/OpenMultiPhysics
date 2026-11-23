//! Constant-volume auto-ignition of stoichiometric H2–air from 1100 K, 10 bar (Cantera kinetics):
//! the final temperature approaches the adiabatic constant-volume (UV) equilibrium temperature.

mod common;
use common::*;
use omp::gas::chem::Chem;

#[test]
fn constant_volume_ignition_reaches_uv_equilibrium_temperature() {
    if !omp::gas::cantera::available() {
        return;
    }
    let p = demo_id("gas_cv_ignition");
    let r = run(&p, 0);
    let t = channel(&r, "Reactor", "temperature");
    let tend = *r.time.last().unwrap();
    // ignition (T rise by 400 K) happens within the run, not in the first or last 10 %
    let k = t.iter().position(|x| *x > 1500.0).expect("no ignition");
    assert!(r.time[k] > 1e-5 && r.time[k] < 0.9 * tend, "ignition at {} s", r.time[k]);
    assert!(t.iter().cloned().fold(0.0, f64::max) > 2400.0);
    // adiabatic constant-volume equilibrium of the initial mixture
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mut chem = Chem::new(mech.clone(), true).unwrap();
    let y0 = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let mix = mech.mix(&y0);
    let (t0, p0) = (1100.0, 1e6);
    let rho = p0 / (mix.r * t0);
    let e0 = mix.e(t0);
    let mut ye = y0.clone();
    chem.equilibrate_uv(t0, rho, &mut ye).unwrap();
    let t_eq = mech.mix(&ye).t_from_e(e0, 2800.0);
    let tf = *t.last().unwrap();
    assert!(rel(tf, t_eq) < 0.02, "final temperature {tf} K vs UV equilibrium {t_eq} K");
    // pressure ratio of the closed vessel follows the temperature and the mole change
    let pf = last(&r, "Reactor", "pressure");
    assert!(pf > 2.0 * p0 && pf < 3.2 * p0, "final pressure {pf} Pa");
}

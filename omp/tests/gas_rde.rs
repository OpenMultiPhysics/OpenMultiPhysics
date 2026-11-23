//! Rotating detonation engine (H2–air annulus): the detonation wave launched by the igniter kernel
//! circles the annulus at the Chapman–Jouguet speed of the mixture.

mod common;
use common::*;

#[test]
fn rde_wave_runs_at_the_chapman_jouguet_speed() {
    let p = demo_id("gas_rde");
    let r = run(&p, 0);
    let wave = r.metrics.iter().find(|m| m.0 == "Annulus" && m.1 == "rotating wave speed").expect("rotating wave speed metric").2;
    // CJ speed of the fresh mixture of the model (stoichiometric H2–air)
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let cj = omp::gas::chem::cj_speed(&mech, &y, 300.0, 2e5).unwrap();
    assert!(cj > 1800.0 && cj < 2300.0, "CJ speed {cj} m/s");
    assert!(wave > 0.7 * cj && wave < 1.3 * cj, "rotating wave speed {wave} m/s vs CJ {cj} m/s");
    // the front is a real detonation: pressure probes see a peak well above the initial 2 bar
    let pk = channel(&r, "Annulus", "peak pressure").into_iter().fold(0.0_f64, f64::max);
    assert!(pk > 1.0e6, "peak pressure {pk} Pa");
}

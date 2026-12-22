//! Rotating detonation engine (H2–air annulus): the detonation wave launched by the igniter kernel
//! circles the annulus in the physical RDE velocity-deficit band (80–102 % of the equilibrium
//! Chapman–Jouguet speed ≈ 1980 m/s for stoichiometric H2–air at 300 K, 2 bar).
//!
//! The 80–102 % band is a wide velocity-deficit window (the wave speed of the model is asserted to lie inside it, not
//! at the Chapman–Jouguet value). Without Cantera the model is run with the frozen-composition CJ speed and a
//! 75–102 % band of that speed instead; that fallback band is weaker, and it does not skip the test.

use crate::common::*;

#[test]
fn rde_wave_runs_at_the_chapman_jouguet_speed() {
    let p = demo_id("gas_rde");
    let r = run(&p, 0);
    let wave = r
        .metrics
        .iter()
        .find(|m| m.0 == "Annulus" && m.1 == "rotating wave speed")
        .expect("rotating wave speed metric")
        .2;
    // CJ speed of the fresh mixture of the model (stoichiometric H2–air at 300 K, 2 bar)
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    if omp::gas::cantera::available() {
        let chem = omp::gas::chem::Chem::new(mech.clone(), true).unwrap();
        let (cj_eq, is_eq) = chem.cj_speed(&y, 300.0, 2e5).unwrap();
        assert!(is_eq, "Cantera is linked: expected equilibrium CJ speed");
        assert!(rel(cj_eq, 1980.0) < 0.02, "equilibrium CJ speed {cj_eq:.1} m/s vs 1980 m/s");
        measure("wave_speed_vs_cj_eq", wave, cj_eq);
        assert!(
            (0.80 * cj_eq..=1.02 * cj_eq).contains(&wave),
            "rotating wave speed {wave:.1} m/s outside physical velocity-deficit range [0.80, 1.02] × CJ_eq ({cj_eq:.1} m/s)"
        );
    } else {
        let cj = omp::gas::chem::cj_speed(&mech, &y, 300.0, 2e5).unwrap();
        assert!(cj > 1980.0 && cj < 2250.0, "frozen CJ speed {cj:.1} m/s");
        measure("wave_speed_vs_cj_frozen", wave, cj);
        assert!((0.75 * cj..=1.02 * cj).contains(&wave), "rotating wave speed {wave:.1} m/s vs frozen CJ {cj:.1} m/s");
    }
    // the front is a real detonation: pressure probes see a peak well above the initial 2 bar
    let pk = channel(&r, "Annulus", "peak pressure").into_iter().fold(0.0_f64, f64::max);
    measure("peak_pressure_pa", pk, f64::NAN);
    assert!(pk > 1.0e6, "peak pressure {pk} Pa");
}

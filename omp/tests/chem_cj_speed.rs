//! Chapman–Jouguet detonation speed of stoichiometric hydrogen–air at 1 atm, 300 K: 1968 m/s with equilibrium
//! products (Shock & Detonation Toolbox, GRI-Mech 3.0 thermodynamics). The frozen complete-combustion estimate
//! (used without Cantera) ignores dissociation and lies above it.
//! Also the adiabatic flame temperature of stoichiometric methane–air at constant pressure from 300 K: ≈ 2330 K for
//! complete combustion without dissociation (thermodynamics only), 2225 K at chemical equilibrium (Cantera).

mod common;
use omp::gas::chem::{cj_speed, Chem};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn chapman_jouguet_speed_and_flame_temperature() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let frozen = cj_speed(&mech, &y, 300.0, 101325.0).unwrap();
    // complete combustion, no dissociation: CH4–air at constant pressure
    let ych4 = mech.fuel_air("CH4", "O2:1, N2:3.76", 1.0).unwrap();
    let yb = mech.complete_combustion(&ych4).unwrap();
    let t_cc = mech.mix(&yb).t_from_h(mech.mix(&ych4).h(300.0), 2000.0);
    assert!(rel(t_cc, 2330.0) < 0.01, "complete-combustion flame temperature {t_cc} K");
    if !omp::gas::cantera::available() {
        assert!(frozen > 1968.0 && frozen < 1.12 * 1968.0, "frozen CJ speed {frozen} m/s");
        return;
    }
    let chem = Chem::new(mech.clone(), true).unwrap();
    let (d, eq) = chem.cj_speed(&y, 300.0, 101325.0).unwrap();
    assert!(eq, "Cantera is linked: equilibrium products");
    assert!(rel(d, 1968.0) < 0.02, "CJ speed {d} m/s vs 1968 m/s");
    assert!(frozen > d, "frozen estimate {frozen} m/s must bound the equilibrium value {d} m/s from above");
    let mut chem = chem;
    let (t_eq, _) = chem.equilibrate_hp(300.0, 101325.0, &ych4).unwrap();
    assert!((t_eq - 2225.0).abs() < 15.0, "HP equilibrium flame temperature {t_eq} K");
}

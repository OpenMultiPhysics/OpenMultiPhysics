//! Global one-step oxidation of ammonia, NH3 + 3/4 O2 → 3/2 H2O + 1/2 N2: mass and the elements N, H and O are
//! conserved, and the nitrogen leaves as N2 (before the fix the model deleted the 1/2 N2, 34 % of the mass of the
//! reacting fuel and oxygen, and with it the nitrogen of the fuel).
//!
//! Reference: stoichiometry of the reaction. For every kmol of NH3 burned, 3/4 kmol O2 are consumed and 3/2 kmol H2O
//! and 1/2 kmol N2 appear; the element amounts per kg of gas (N, H, O) and the total mass are unchanged. Both the
//! sub-stepped rate form (`one_step`, used for volumes and pipes) and the mass-budget form (`burn`, used for
//! fed ducts) are checked, against the mechanism's molar masses (GRI-Mech 3.0, NH3 17.031, O2 31.998, N2 28.014,
//! H2O 18.015 kg/kmol).
//!
//! Tolerances: the update applies exact stoichiometric coefficients, so conservation holds to round-off of the sums,
//! 1e-10 relative (the species are clipped at zero, which only acts for fractions of order 1e-20).

use crate::common::*;
use omp::gas::chem::Chem;

#[test]
fn one_step_ammonia_combustion_conserves_mass_and_elements() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let chem = Chem::new(mech.clone(), false).unwrap();
    let (nh3, o2, n2, h2o) =
        (mech.index("NH3").unwrap(), mech.index("O2").unwrap(), mech.index("N2").unwrap(), mech.index("H2O").unwrap());
    assert!(chem.fuel_species().contains(&nh3), "NH3 is a fuel of the global model");

    // lean ammonia–air (φ = 0.8) at 1600 K, 20 kg/m³: the one-step rate burns the fuel within the step
    let y0 = mech.fuel_air("NH3:1", "O2:1, N2:3.76", 0.8).unwrap();
    let (t0, rho) = (1600.0, 20.0);
    let e = mech.mix(&y0).e(t0);
    let mut y = y0.clone();
    chem.one_step(t0, rho, e, &mut y, 1.0, 1.0, None).unwrap();

    let burned = (y0[nh3] - y[nh3]) / mech.species[nh3].w; // kmol per kg
    assert!(y[nh3] < 1e-3 * y0[nh3], "NH3 not consumed: {} of {}", y[nh3], y0[nh3]);
    // species budget per kmol of NH3 burned
    assert!(rel((y0[o2] - y[o2]) / mech.species[o2].w, 0.75 * burned) < 1e-9, "O2 consumed");
    assert!(rel((y[h2o] - y0[h2o]) / mech.species[h2o].w, 1.5 * burned) < 1e-9, "H2O formed");
    assert!(
        rel((y[n2] - y0[n2]) / mech.species[n2].w, 0.5 * burned) < 1e-9,
        "N2 formed: {} vs {}",
        (y[n2] - y0[n2]) / mech.species[n2].w,
        0.5 * burned
    );
    // mass and elements
    let sum: f64 = y.iter().sum();
    assert!((sum - 1.0).abs() < 1e-10, "mass fractions sum to {sum}");
    let (ea, eb) = (mech.elements(&y0), mech.elements(&y));
    for el in ["N", "H", "O"] {
        assert!(rel(eb[el], ea[el]) < 1e-10, "element {el}: {} vs {} kmol/kg", eb[el], ea[el]);
    }
}

#[test]
fn mass_budget_burn_of_ammonia_conserves_mass_and_nitrogen() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let chem = Chem::new(mech.clone(), false).unwrap();
    let (nh3, o2, n2, h2o) =
        (mech.index("NH3").unwrap(), mech.index("O2").unwrap(), mech.index("N2").unwrap(), mech.index("H2O").unwrap());
    let mut ms = vec![0.0; mech.n()];
    ms[nh3] = 1.0;
    ms[o2] = 2.0; // 0.75 kmol O2 per kmol NH3 is 1.41 kg per kg of fuel: oxygen is in excess
    let total0: f64 = ms.iter().sum();
    let burned = chem.burn(&mut ms, nh3, 0.6);
    assert!(rel(burned, 0.6) < 1e-12, "burned mass {burned}");
    let kmol = 0.6 / mech.species[nh3].w;
    assert!(rel(ms[n2], 0.5 * kmol * mech.species[n2].w) < 1e-10, "N2 mass {} kg", ms[n2]);
    assert!(rel(ms[h2o], 1.5 * kmol * mech.species[h2o].w) < 1e-10, "H2O mass {} kg", ms[h2o]);
    assert!(rel(2.0 - ms[o2], 0.75 * kmol * mech.species[o2].w) < 1e-10, "O2 consumed {} kg", 2.0 - ms[o2]);
    let total: f64 = ms.iter().sum();
    assert!(rel(total, total0) < 1e-10, "mass {total} vs {total0} kg");
}

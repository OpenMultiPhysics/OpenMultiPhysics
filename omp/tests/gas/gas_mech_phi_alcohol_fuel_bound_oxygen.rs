//! Equivalence ratio of an alcohol–air mixture: the oxygen bound in the fuel molecule is not available to the
//! oxidation, so φ = (2C + H/2 − O_fuel) / (O − O_fuel) (per kg of gas) returns the φ the mixture was made with.
//!
//! Reference: methanol CH3OH + 3/2 O2 → CO2 + 2 H2O. One kmol of fuel needs 2·1 + 4/2 − 1 = 3 kmol of O atoms
//! (1.5 kmol O2); a mixture of 1 kmol CH3OH and n kmol O2 has φ = 1.5/n. Counting the fuel's own O atom as oxidizer
//! (the old formula φ = (2C + H/2)/O) gives 4/(1 + 2n): at φ = 0.6 (n = 2.5) 0.667, at φ = 1.5 (n = 1) 1.333 and
//! equal to 1 only at the stoichiometric point. For burned gas of the same mixture the fuel is gone and the oxygen
//! it contained cannot be told from the oxidizer's: `phi_stream` takes the fuel composition and returns φ from the
//! element amounts (carbon of the gas / carbon of the fuel gives the fuel burned).
//!
//! Tolerance: algebra on element amounts, 1e-9 relative.

use crate::common::*;

#[test]
fn methanol_air_equivalence_ratio_excludes_fuel_bound_oxygen() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let fuel = mech.y_of_x("CH3OH:1").unwrap();
    for phi in [0.6, 1.0, 1.5, 2.0] {
        let y = mech.fuel_air("CH3OH:1", "O2:1, N2:3.76", phi).unwrap();
        let got = mech.phi(&y);
        assert!(rel(got, phi) < 1e-9, "unburned methanol–air: phi {got} vs {phi}");
        // hand count: 1 kmol CH3OH with n = 1.5/phi kmol O2: demand (4 − 1), supply 2n
        let n = 1.5 / phi;
        let x = mech.y_to_x(&y);
        let (xf, xo2) = (x[mech.index("CH3OH").unwrap()], x[mech.index("O2").unwrap()]);
        assert!(rel(xo2 / xf, n) < 1e-9, "O2 to fuel mole ratio {} vs {n}", xo2 / xf);
        // the same mixture after complete combustion: φ from the elements and the fuel stream
        let burned = mech.complete_combustion(&y).unwrap();
        let gb = mech.phi_stream(&burned, &fuel);
        assert!(rel(gb, phi) < 1e-9, "burned methanol–air: phi_stream {gb} vs {phi}");
    }
}

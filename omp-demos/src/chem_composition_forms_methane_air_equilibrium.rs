#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Equilibrium of one stoichiometric methane-air mixture given as fuel-air, mole fractions, mass fractions and burned products, plus the adiabatic flame temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "Composition forms of methane-air equilibrium - fuel-air, mole and mass fractions, burned products and flame temperature",
        "Chemical equilibrium of a stoichiometric methane-air mixture (GRI-Mech 3.0, 1 atm) with the composition given in four ways: 'Fuel–air mixture' (CH4 at φ = 1 in O2:1, N2:3.76), 'Mole fractions' (CH4:1, O2:2, N2:7.52), 'Mass fractions' (CH4:0.0551867, O2:0.2201412, N2:0.7246721) and 'Burned fuel–air mixture (complete combustion)' (CO2 + 2 H2O + 7.52 N2). Four Equilibrium Sweep components hold temperature and pressure (TP) and sweep the temperature from 300 K to 3300 K in 13 points: the equilibrium composition depends only on the elements, so all four give the same curves. A fifth component (mass fractions, adiabatic constant pressure HP) sweeps the initial temperature from 300 K to 900 K and gives the adiabatic flame temperature. Analytic checks. (1) Complete combustion CH4 + 2 O2 + 7.52 N2 -> CO2 + 2 H2O + 7.52 N2 has 10.52 mol of products: at low temperature X_CO2 = 1/10.52 = 0.09506 and X_H2O = 2/10.52 = 0.19011 (simulated 0.095057 and 0.190114 at 300 K, with 1e-5 and smaller radicals), and X_N2 = 7.52/10.52 = 0.715; the four forms agree at every temperature (X_CO2 at 2550 K = 0.06544 in all, X_CO = 0.0272, X_OH = 0.0109; the mass-fraction form differs by less than 1e-6, the rounding of its fractions). Dissociation: X_CO2 falls to 0.0127 and CO and H2 rise to 0.068 and 0.041 at 3300 K. (2) The adiabatic flame temperature of the stoichiometric methane-air mixture at 300 K and 1 atm is 2226 K in the literature (Turns, An Introduction to Combustion, 3rd ed., equilibrium products with dissociation, about 2230 K); simulated 2225.5 K, rising to 2297.5 K at 450 K, 2366.8 K at 600 K, 2434.0 K at 750 K and 2499.0 K at 900 K of preheat (about 0.45 K per K of preheat). Look at the curves 'X_CO2', 'X_H2O', 'X_CO', 'X_OH' of the four TP components and 'T_eq' of 'Flame Mass'.",
    );
    b.add(
        "chem_equilibrium",
        "Eq Fuel-air",
        100.0,
        100.0,
        &[
            (
                "mech",
                ch("gri30.yaml (methane, propane, hydrogen: 53 species)"),
            ),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(13)),
            ("mode", ch("TP: fixed temperature and pressure")),
            ("species", txt("CO2, H2O, CO, H2, O2, NO, OH")),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Eq Mole",
        100.0,
        220.0,
        &[
            (
                "mech",
                ch("gri30.yaml (methane, propane, hydrogen: 53 species)"),
            ),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(13)),
            ("mode", ch("TP: fixed temperature and pressure")),
            ("species", txt("CO2, H2O, CO, H2, O2, NO, OH")),
            ("comp", ch("Mole fractions")),
            ("x", txt("CH4:1, O2:2, N2:7.52")),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Eq Mass",
        100.0,
        340.0,
        &[
            (
                "mech",
                ch("gri30.yaml (methane, propane, hydrogen: 53 species)"),
            ),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(13)),
            ("mode", ch("TP: fixed temperature and pressure")),
            ("species", txt("CO2, H2O, CO, H2, O2, NO, OH")),
            ("comp", ch("Mass fractions")),
            ("x", txt("CH4:0.0551867, O2:0.2201412, N2:0.7246721")),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Eq Burned",
        100.0,
        460.0,
        &[
            (
                "mech",
                ch("gri30.yaml (methane, propane, hydrogen: 53 species)"),
            ),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(13)),
            ("mode", ch("TP: fixed temperature and pressure")),
            ("species", txt("CO2, H2O, CO, H2, O2, NO, OH")),
            ("comp", ch("Burned fuel–air mixture (complete combustion)")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "chem_equilibrium",
        "Flame Mass",
        400.0,
        100.0,
        &[
            ("comp", ch("Mass fractions")),
            ("x", txt("CH4:0.0551867, O2:0.2201412, N2:0.7246721")),
            (
                "mech",
                ch("gri30.yaml (methane, propane, hydrogen: 53 species)"),
            ),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(900.0)),
            ("n", i(5)),
            (
                "mode",
                ch("HP: adiabatic, constant pressure (flame temperature)"),
            ),
            ("species", txt("CO2, H2O, CO, NO")),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}

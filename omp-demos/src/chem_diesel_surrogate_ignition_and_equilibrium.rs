#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// n-Dodecane as a diesel surrogate with the reduced Redlich-Kwong mechanism of Wang, Ra, Jia and Reitz (Fuel 136, 2014, 25): the ignition delay of a stoichiometric dodecane-air
/// mixture at 20 bar in an adiabatic constant-volume reactor, plotted against temperature (Cantera, 100 species, ideal-gas phase nDodecane_IG of the same file), and the adiabatic
/// flame temperature (HP equilibrium, 1 atm, 300 K) over the equivalence ratio. Alkane ignition shows a negative temperature coefficient (NTC) region where the delay grows with temperature
/// between the low-temperature chain branching of the peroxy radicals and the high-temperature branch (Westbrook, Combust. Flame 2000; Curran et al., Combust. Flame 2002).
pub fn build() -> Project {
    let mut b = B::new(
        "Diesel surrogate n-dodecane - ignition delay with an NTC region and adiabatic flame temperature",
        concat!(
            "Two property calculators for n-dodecane (c12h26) with the mechanism 'nDodecane_Reitz.yaml' (diesel surrogate, 100 species, Wang, Ra, Jia and Reitz 2014). 'Dodecane ignition 20 bar': stoichiometric dodecane-air at 20 bar in an adiabatic constant-volume reactor from 650 to 1250 K in 13 steps, plotted against temperature (Axis = 'Temperature T [K]'); the ideal-gas phase nDodecane_IG of the mechanism file is loaded through 'Custom mechanism file' because the default phase of the preset (nDodecane_RK, Redlich-Kwong real gas) cannot be integrated by Cantera's ideal-gas reactors. 'Dodecane flame temperature': HP equilibrium (adiabatic, constant pressure, 1 atm, 300 K reactants) of dodecane-air over phi = 0.5 to 1.5 with the preset mechanism.
",
            "Expected behaviour (Westbrook 2000; Curran et al. 2002 for alkane ignition): the delay falls from 14.9 ms at 650 K to 0.99 ms at 850 K, then shows the negative temperature coefficient region where it rises with temperature, 1.12 ms at 900 K and 1.35 ms at 950 K, and falls again on the high-temperature branch to 0.94 ms at 1000 K, 0.12 ms at 1150 K and 35 microseconds at 1250 K; above 1000 K the Arrhenius slope gives an apparent activation energy R ln(0.937 ms/0.0355 ms)/(1/1000 K - 1/1250 K) = 136 kJ/mol. The metric 'E_a (apparent)' of the whole range is 53.7 kJ/mol because the NTC region bends the Arrhenius line.
",
            "Adiabatic flame temperature: lean of stoichiometric the first law gives T_ad close to T0 + phi Y_st LHV/c_p: for phi = 0.5 (fuel mass fraction 0.0313 with a stoichiometric air-fuel ratio of 14.96 and LHV 44.2 MJ/kg) the heat release is 1.38 MJ per kg of mixture, and air heated from 300 K to the computed 1518 K takes 1.34 MJ/kg (Cantera air enthalpy), 3 % less because the CO2 and H2O products have a higher specific heat. The peak temperatures are 2286 K at phi = 1.0 and 2287 K at phi = 1.1 (the maximum lies slightly rich of stoichiometric because dissociation absorbs less energy there), falling to 1990 K at phi = 1.5 as CO and H2 appear (X_CO 11 %, X_H2 5.8 %).",
        ),
    );
    let hp_feed = b.add(
        "gas_ambient",
        "HighPressFeed",
        120.0,
        120.0,
        &[
            ("p", f(FnSpec::Const { v: 2000000.0 })),
            ("T", f(FnSpec::Const { v: 650.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("c12h26".into())),
            ("phi", n(1.0)),
        ],
    );
    let ign = b.add(
        "chem_ignition",
        "Dodecane ignition 20 bar",
        380.0,
        120.0,
        &[
            ("mech", ch("Custom mechanism file")),
            ("file", ch("nDodecane_Reitz.yaml")),
            ("phase", ch("nDodecane_IG")),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", ch("c12h26")),
            ("phi", n(1.0)),
            ("oxidizer", ch("o2:1, n2:3.76")),
            ("p0", n(2000000.0)),
            ("t_a", n(650.0)),
            ("t_b", n(1250.0)),
            ("n", i(13)),
            ("log", no()),
            ("reactor", ch("Constant volume (adiabatic)")),
            ("t_max", n(0.2)),
            ("xaxis", ch("Temperature T [K]")),
        ],
    );
    let atm_feed = b.add(
        "gas_ambient",
        "AtmFeed",
        120.0,
        300.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 300.0 })),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("c12h26".into())),
            ("phi", n(1.0)),
        ],
    );
    let eq = b.add(
        "chem_equilibrium",
        "Dodecane flame temperature",
        380.0,
        300.0,
        &[
            ("mech", ch("nDodecane_Reitz.yaml (diesel surrogate: 100 species)")),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", ch("c12h26")),
            ("oxidizer", ch("o2:1, n2:3.76")),
            ("T0", n(300.0)),
            ("p0", n(101325.0)),
            ("sweep", ch("Equivalence ratio φ")),
            ("phi_a", n(0.5)),
            ("phi_b", n(1.5)),
            ("n", i(11)),
            ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
            ("species", ch("co2, h2o, co, h2, o2")),
        ],
    );
    b.con(hp_feed, "node", ign, "gas");
    b.con(atm_feed, "node", eq, "gas");
    let s = &mut b.p.study;
s.kind = StudyKind::Static;
    b.p
}

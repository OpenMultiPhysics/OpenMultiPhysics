#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Hydrogen-air ignition delay and flame speed from the fuel-air, mole-fraction and mass-fraction forms of one mixture, plus a counterflow flame with an air oxidizer.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen-air ignition delay and flame speed from mole and mass fractions, and a counterflow flame (air oxidizer)",
        "Hydrogen-air (h2o2 mechanism, 1 atm) ignition delay and laminar flame speed with the unburned mixture given as the fuel-air mixture (H2 at φ = 1), as mole fractions (H2:2, O2:1, N2:3.76) and as mass fractions (H2:0.0285224, O2:0.2263540, N2:0.7451236), which are one and the same mixture, plus a counterflow diffusion flame whose composition choice is 'Air (oxidizer)'. Ignition Delay: adiabatic constant-volume reactors from 1000 K to 1400 K (5 points); Laminar Flame Speed: freely propagating premixed flame at 300 K and 500 K unburned temperature. Analytic checks. The three forms are one state, so the results agree: ignition delay at 1000 K 0.3120 ms for the fuel-air and mole forms (identical) and 0.3120 ms for the mass form (differs by 2e-5, the rounding of its fractions), apparent activation energy 81.0 kJ/mol (typical of hydrogen-air shock-tube data, 1 atm, 1000 to 1400 K, ignition delays of 0.02 to 0.3 ms); flame speed S_L = 2.341 m/s at 300 K and 5.342 m/s at 500 K with the adiabatic flame temperatures 2388 K and 2486 K (equilibrium; the literature gives S_L about 2.1 to 2.4 m/s for stoichiometric hydrogen-air at 300 K, Law, Combustion Physics, 2006, and about 2390 K, Turns, An Introduction to Combustion). The counterflow flame burns H2:1, N2:1 (mole) from the fuel nozzle against air at 300 K, 2 cm apart (0.10 and 0.35 kg/(m²·s)): the flame sits where the mixture fraction is stoichiometric, Z_st = 1/(1 + 8 Y_F/Y_O2) = 1/(1 + 8 × 0.0671/0.2330) = 0.3025 (simulated Bilger Z_st = 0.3043), peak temperature 2116 K at a strain rate of 131 1/s. In the counterflow mode the two streams come from the fuel and oxidizer attributes, so the composition choice does not change that result (it is 'Air (oxidizer)' here, the oxidizer stream). A burned-products or pure-air composition has no fuel-oxidizer pair, so the ignition and premixed-flame studies report that they find no ignition or flame for it.",
    );
    b.add(
        "chem_ignition",
        "Ign Fuel-air",
        100.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(1000.0)),
            ("t_b", n(1400.0)),
            ("n", i(5)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_max", n(0.1)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "chem_ignition",
        "Ign Mole",
        100.0,
        220.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(1000.0)),
            ("t_b", n(1400.0)),
            ("n", i(5)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_max", n(0.1)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "chem_ignition",
        "Ign Mass",
        100.0,
        340.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(1000.0)),
            ("t_b", n(1400.0)),
            ("n", i(5)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_max", n(0.1)),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
        ],
    );
    b.add(
        "chem_flame",
        "Flame Fuel-air",
        400.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(500.0)),
            ("n", i(2)),
            ("flame_mode", ch("Freely propagating premixed (S_L)")),
            ("t_ad", yes()),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "chem_flame",
        "Flame Mole",
        400.0,
        220.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(500.0)),
            ("n", i(2)),
            ("flame_mode", ch("Freely propagating premixed (S_L)")),
            ("t_ad", yes()),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "chem_flame",
        "Flame Mass",
        400.0,
        340.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("sweep", ch("Temperature")),
            ("t_a", n(300.0)),
            ("t_b", n(500.0)),
            ("n", i(2)),
            ("flame_mode", ch("Freely propagating premixed (S_L)")),
            ("t_ad", yes()),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285224, O2:0.2263540, N2:0.7451236")),
        ],
    );
    b.add(
        "chem_flame",
        "Counterflow Air",
        400.0,
        700.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Air (oxidizer)")),
            ("fuel", txt("H2:1, N2:1")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("T_ox", n(300.0)),
            ("flame_mode", ch("Counterflow diffusion (strain sweep)")),
            ("width", n(0.02)),
            ("mdot_fuel", n(0.1)),
            ("mdot_ox", n(0.35)),
            ("scale_a", n(1.0)),
            ("scale_b", n(1.0)),
            ("n", i(1)),
            ("species", txt("H2O, OH")),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}

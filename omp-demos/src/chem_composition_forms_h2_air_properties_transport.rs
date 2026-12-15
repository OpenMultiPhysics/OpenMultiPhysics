#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// One stoichiometric hydrogen-air mixture given as fuel-air, mole fractions, mass fractions and as its burned products, in the property and transport calculators.
pub fn build() -> Project {
    let mut b = B::new(
        "Composition forms of a stoichiometric H2-air mixture - properties and transport (fuel-air, mole and mass fractions, burned)",
        "Thermodynamic and transport properties of one stoichiometric hydrogen-air mixture (H2 + 0.5 (O2 + 3.76 N2), mole fractions 0.2959 / 0.1479 / 0.5562) given in the four ways a Mixture Properties and a Transport Properties component accept a composition (h2o2.yaml mechanism, 10 species, 1 atm, 300 to 2000 K, frozen composition): 'Fuel–air mixture' (H2 at φ = 1 in the oxidizer O2:1, N2:3.76), 'Mole fractions' (H2:2, O2:1, N2:3.76), 'Mass fractions' (H2:0.0285224, O2:0.2263540, N2:0.7451236, the same mixture) and 'Burned fuel–air mixture (complete combustion)' (the products H2O + 1.88 N2 of that mixture). Analytic check at 300 K, 1 atm: the three unburned forms are one state, so every curve agrees to the rounding of the mass fractions (1e-5): molar mass W = (2 × 2.016 + 31.998 + 3.76 × 28.014)/6.76 = 20.912 kg/kmol (simulated 20.9116), density ρ = pW/(R_u T) = 101325 × 20.912/(8314.46 × 300) = 0.8495 kg/m³ (simulated 0.84947), cp = 1389 J/(kg·K) (mole-fraction sum of the species cp, 29.08 J/(mol·K), over W = 1390), γ = 1.4009 and the frozen sound speed a = √(γ R_u T/W) = 408.8 m/s (simulated 408.77). The burned form is H2O + 1.88 N2: W = (18.015 + 1.88 × 28.014)/2.88 = 24.542 (simulated 24.5421), ρ = 0.9969 kg/m³ (0.99695), γ = 1.3723, a = 373.5 m/s (373.47). Transport at 300 K (Cantera kinetic theory): the unburned forms give μ = 1.835e-5 Pa·s, λ = 0.05473 W/(m·K) and Pr = 0.466 (the light, conductive hydrogen makes Pr low), the burned form μ = 1.532e-5 Pa·s, λ = 0.02640 W/(m·K), Pr = 0.725 (a diatomic-gas value near 0.7). Look at the curves and metrics of the eight components: they come in pairs, one per composition form.",
    );
    b.add(
        "chem_properties",
        "Props Fuel-air",
        100.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("state", ch("Frozen composition")),
        ],
    );
    b.add(
        "chem_transport",
        "Transport Fuel-air",
        400.0,
        100.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("species", txt("H2")),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "chem_properties",
        "Props Mole",
        100.0,
        220.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
            ("state", ch("Frozen composition")),
        ],
    );
    b.add(
        "chem_transport",
        "Transport Mole",
        400.0,
        220.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("species", txt("H2")),
            ("comp", ch("Mole fractions")),
            ("x", txt("H2:2, O2:1, N2:3.76")),
        ],
    );
    b.add(
        "chem_properties",
        "Props Mass",
        100.0,
        340.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285230, O2:0.2263570, N2:0.7451200")),
            ("state", ch("Frozen composition")),
        ],
    );
    b.add(
        "chem_transport",
        "Transport Mass",
        400.0,
        340.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("species", txt("H2")),
            ("comp", ch("Mass fractions")),
            ("x", txt("H2:0.0285230, O2:0.2263570, N2:0.7451200")),
        ],
    );
    b.add(
        "chem_properties",
        "Props Burned",
        100.0,
        460.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("comp", ch("Burned fuel–air mixture (complete combustion)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("state", ch("Frozen composition")),
        ],
    );
    b.add(
        "chem_transport",
        "Transport Burned",
        400.0,
        460.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("p0", n(101325.0)),
            ("t_a", n(300.0)),
            ("t_b", n(2000.0)),
            ("n", i(18)),
            ("species", txt("H2")),
            ("comp", ch("Burned fuel–air mixture (complete combustion)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
        ],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}

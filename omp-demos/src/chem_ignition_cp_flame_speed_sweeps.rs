#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Auto-ignition delay of stoichiometric H2-air over 1000-1400 K (constant pressure and constant volume) and laminar flame speed of stoichiometric methane-air over unburnt temperature and pressure sweeps.
pub fn build() -> Project {
    let mut b = B::new(
        "Ignition delay at constant pressure and volume, and methane flame speed versus temperature and pressure",
        "Four property sweeps (Static study, about 25 s). Ignition: stoichiometric H2-air at 1 atm, initial temperature 1000-1400 K in 5 steps, for the constant-pressure (adiabatic) and constant-volume (adiabatic) reactor. Flames: freely propagating stoichiometric CH4-air (GRI-Mech 3.0) with the unburnt temperature swept 300-600 K at 1 atm and the pressure swept 1-4 atm at 300 K. Checks: (1) the ignition delay follows the Arrhenius form τ = A·exp(E_a/RT): the log of τ against 1/T over 1000-1400 K is nearly a straight line with E_a about 81 kJ/mol, and τ(1000 K) = 0.31 ms (3.12e-4 s constant pressure, 3.05e-4 s constant volume); (2) flame speed power law S_L = S_L0·(T_u/T_0)^α·(p/p_0)^β of Metghalchi and Keck (Combust. Flame 48, 1982): S_L(300 K, 1 atm) = 0.381 m/s (the accepted value for stoichiometric CH4-air is 0.36-0.40 m/s), 1.298 m/s at 600 K (α = 1.77) and 0.214 m/s at 4 atm (β = -0.41); (3) the adiabatic flame temperature at 300 K is 2225.5 K.",
    );
    b.add(
        "chem_ignition",
        "IgnitionCP",
        118.0,
        110.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("p0", n(101325.0)),
            ("t_a", n(1000.0)),
            ("t_b", n(1400.0)),
            ("n", i(5)),
            ("reactor", ch("Constant pressure (adiabatic)")),
            ("t_max", n(0.1)),
        ],
    );
    b.add(
        "chem_ignition",
        "IgnitionCV",
        244.0,
        110.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("p0", n(101325.0)),
            ("t_a", n(1000.0)),
            ("t_b", n(1400.0)),
            ("n", i(5)),
            ("reactor", ch("Constant volume (adiabatic)")),
            ("t_max", n(0.1)),
        ],
    );
    b.add(
        "chem_flame",
        "FlameVsT",
        380.0,
        116.0,
        &[("sweep", ch("Temperature")), ("fuel", txt("CH4")), ("phi", n(1.0)), ("p0", n(101325.0)), ("t_a", n(300.0)), ("t_b", n(600.0)), ("n", i(4)), ("t_ad", yes())],
    );
    b.add(
        "chem_flame",
        "FlameVsP",
        526.0,
        116.0,
        &[("sweep", ch("Pressure")), ("fuel", txt("CH4")), ("phi", n(1.0)), ("T0", n(300.0)), ("p_a", n(101325.0)), ("p_b", n(405300.0)), ("n", i(3)), ("t_ad", yes())],
    );

    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    b.p
}

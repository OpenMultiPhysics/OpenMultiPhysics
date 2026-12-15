#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// The same stoichiometric methane-air charge (2 bar, 1400 K) burns in a constant-volume vessel, a closed pipe, a closed periodic duct and a combustor without feed, one chemistry model per case.
pub fn build() -> Project {
    let mut b = B::new(
        "Gas-network chemistry models - equilibrium, one-step and detailed kinetics in closed reactors",
        "A stoichiometric CH4-air mixture at 2 bar and 1400 K (above the auto-ignition temperature) is held in four closed gas-network elements: a 1 L volume (Bomb), a 0.4 m, 40 mm pipe in 8 cells (Tube), a 0.4 m periodic duct ring of 10 cm² cross-section whose walls are held at 1400 K with Dittus-Boelter heat transfer and constant-Darcy-factor friction (Duct), and a 1 L combustor with no fuel flow (Chamber). Four cases step the chemistry model of all of them: frozen (no reaction), equilibrium / global one-step Westbrook-Dryer, the one-step law calibrated to the Cantera ignition delay, and detailed kinetics (GRI-Mech 3.0). Checks, adiabatic constant volume (Bomb and Chamber, 0.05 s is long enough to reach the end state): frozen mixtures stay at 2 bar. Detailed kinetics and equilibrium give the same state, T = 2934 K and p = 4.391 bar, X_CO2 = 0.0475 and X_CO = 0.0432 (strong dissociation at this temperature). The Westbrook-Dryer one-step reaction burns to CO2 and H2O without dissociation and so overshoots: T = 3661 K, and since the mole number is unchanged (CH4 + 2 O2 gives CO2 + 2 H2O) the pressure follows the temperature, p = p_0·T/T_0 = 2 bar × 3661/1400 = 5.230 bar (simulated 5.2299 bar). The detailed mechanism overshoots to 4.414 bar and 2948 K before the CO oxidation settles at the equilibrium values. The cases pair the models of the four elements: case 2 uses equilibrium in the volume and the combustor and the one-step reaction in the pipe and the duct, case 3 the one-step reaction in the volume and the combustor and the calibrated one-step reaction in the pipe and the duct. The duct ring first reaches the adiabatic pressure of its model (5.22 bar one-step, 4.41 bar detailed) and then cools towards the 1400 K wall (3.3 kK for the one-step reactions and 2.84 kK for detailed kinetics at 0.05 s). Run time about 12-23 s per case.",
    );
    b.add(
        "gas_volume",
        "Bomb",
        118.0,
        110.0,
        &[("v", n(0.001)), ("p0", n(200000.0)), ("T0", n(1400.0)), ("chem", Value::Param("chem_vol".into())), ("comp", ch("Fuel–air mixture")), ("fuel", txt("CH4")), ("phi", n(1.0))],
    );
    b.add(
        "gas_pipe",
        "Tube",
        244.0,
        110.0,
        &[
            ("length", n(0.4)),
            ("d_a", n(0.04)),
            ("d_b", n(0.04)),
            ("ncells", i(8)),
            ("p0", n(200000.0)),
            ("T0", n(1400.0)),
            ("chem", Value::Param("chem_pipe".into())),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "gas_duct",
        "Duct",
        370.0,
        110.0,
        &[
            ("length", n(0.4)),
            ("area", n(0.001)),
            ("ncells", i(8)),
            ("p0", n(200000.0)),
            ("T0", n(1400.0)),
            ("chem", Value::Param("chem_duct".into())),
            ("ignite", no()),
            ("friction", ch("Constant Darcy factor")),
            ("f_d", n(0.02)),
            ("heat", ch("Wall temperature (Dittus–Boelter)")),
            ("T_wall", n(1400.0)),
            ("periodic", yes()),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    b.add(
        "gas_combustor",
        "Chamber",
        506.0,
        116.0,
        &[
            ("v", n(0.001)),
            ("p0", n(200000.0)),
            ("T0", n(1400.0)),
            ("fuel_flow", fc(0.0)),
            ("chem", Value::Param("chem_comb".into())),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
        ],
    );
    b.add("gas_setup", "GasSetup", 110.0, 236.0, &[("species_out", txt("O2, CO2, H2O, CO, NO"))]);

    b.p.cases.cases = ["Frozen", "Equilibrium / one-step", "One-step calibrated", "Detailed kinetics"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "chem_vol".into(),
            description: "".into(),
            options: vec!["None (frozen)", "Equilibrium (fast chemistry)", "Global one-step (Westbrook–Dryer)", "Detailed kinetics (Cantera)"].into_iter().map(String::from).collect(),
            values: vec!["None (frozen)", "Equilibrium (fast chemistry)", "Global one-step (Westbrook–Dryer)", "Detailed kinetics (Cantera)"].into_iter().map(String::from).collect(),
        },
        ChoiceCaseParam {
            name: "chem_pipe".into(),
            description: "".into(),
            options: vec!["None (frozen)", "Global one-step (Westbrook–Dryer)", "Global one-step (calibrated to Cantera ignition delay)", "Detailed kinetics (Cantera)"]
                .into_iter()
                .map(String::from)
                .collect(),
            values: vec!["None (frozen)", "Global one-step (Westbrook–Dryer)", "Global one-step (calibrated to Cantera ignition delay)", "Detailed kinetics (Cantera)"]
                .into_iter()
                .map(String::from)
                .collect(),
        },
        ChoiceCaseParam {
            name: "chem_duct".into(),
            description: "".into(),
            options: vec!["None (frozen)", "Global one-step (Westbrook–Dryer)", "Global one-step (calibrated to Cantera ignition delay)", "Detailed kinetics (Cantera)"]
                .into_iter()
                .map(String::from)
                .collect(),
            values: vec!["None (frozen)", "Global one-step (Westbrook–Dryer)", "Global one-step (calibrated to Cantera ignition delay)", "Detailed kinetics (Cantera)"]
                .into_iter()
                .map(String::from)
                .collect(),
        },
        ChoiceCaseParam {
            name: "chem_comb".into(),
            description: "".into(),
            options: vec!["None (frozen)", "Equilibrium (fast chemistry)", "Global one-step (Westbrook–Dryer)", "Detailed kinetics (Cantera)"].into_iter().map(String::from).collect(),
            values: vec!["None (frozen)", "Equilibrium (fast chemistry)", "Global one-step (Westbrook–Dryer)", "Detailed kinetics (Cantera)"].into_iter().map(String::from).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.05;
    s.dt = 0.0001;
    s.out_dt = 0.0005;
    s.gravity = [0.0; 3];
    b.p
}

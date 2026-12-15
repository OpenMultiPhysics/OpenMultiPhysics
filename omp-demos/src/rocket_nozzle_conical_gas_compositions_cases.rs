#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Conical nozzle fed by a fuel-air gas, burned products and the same products as mass fractions, with the quasi-1D and the 2D axisymmetric flow models: area-Mach relation, c* and the cone divergence factor.
pub fn build() -> Project {
    let mut b = B::new(
        "Conical nozzle on three gas compositions - fuel-air, burned and mass fractions, quasi-1D and 2D (cases)",
        "A 15° half-angle conical nozzle (throat radius 15 mm, expansion ratio A_e/A_t = 8, 30° converging section with contraction ratio 4, frozen chemistry) discharges a gas from a large chamber (1 m³, 20 bar) to a 0.1 bar back pressure (supersonic, no shock in the nozzle). The gas is selected by the cases: 'Fuel–air mixture' (stoichiometric CH4-air at a 600 K chamber, a cold-flow gas), 'Burned fuel–air mixture' (its complete-combustion products CO2 + 2 H2O + 7.52 N2 at 1500 K), the same products given as 'Mass fractions' (CO2:0.1513875, H2O:0.1239404, N2:0.7246721) and, for the last case, the same products with the 2D axisymmetric finite-volume flow model instead of the quasi-1D pipe. The chamber and the initial nozzle gas carry the same composition; the nozzle starts from the steady quasi-1D flow of the chamber state. Analytic checks (isentropic nozzle flow, Sutton and Biblarz, Rocket Propulsion Elements, ch. 3). (1) The two forms of the products are one gas: thrust 2299.733 N, c* 1011.98 m/s, exit Mach 3.3803 in both. (2) Mass flow and c*: p_c A_t/ṁ = c*, with the ideal-rocket c* = √(γ R T_c)/(γ √((2/(γ+1))^((γ+1)/(γ-1)))) = 629.6 m/s for the fuel-air gas (γ = 1.342, W = 27.633 kg/kmol, 600 K) and 1015.8 m/s for the products (γ = 1.267, 1500 K); simulated 626.7 and 1012.0 m/s (0.5 % and 0.4 % lower: the chamber drains slightly during the run). (3) Exit Mach number from the area-Mach relation A/A* = (1/M)[(2/(γ+1))(1 + (γ-1)/2 M²)]^((γ+1)/(2(γ-1))) = 8: with the chamber γ it gives 3.505 (fuel-air) and 3.296 (products), with the γ at the exit temperature (1.397 at 172 K and 1.345 at 542 K) 3.669 and 3.512; the nozzle gives 3.616 and 3.380 in the run and 3.623 and 3.387 in the steady analysis, between the two bounds (γ rises as the gas cools); the thrust coefficient is 1.598 and 1.629 (ideal rocket at the chamber γ: 1.610 and 1.641). (4) Divergence loss of the cone, λ = (1 + cos α)/2 = 0.98296 for α = 15°: the quasi-1D flow is area-averaged and has no divergence loss, the 2D axisymmetric flow has it: its thrust is 2245.7 N against 2294.4 N of the steady quasi-1D flow at the same chamber state (ratio 0.9788), its exit momentum efficiency Σṁu_x/Σṁ|u| is 0.9839 and the divergence factor of the exit wall angle that it reports is 0.98296. The thrust ratio is about 0.4 % below λ because the flow also turns at the throat arc. A case takes 0.3 to 1 s (quasi-1D) and about 15 s (2D). In the fuel-air case the steady shifting-equilibrium analysis stops with a warning (the contraction ratio is beyond its tabulated isentrope of the unburned mixture); the frozen steady values are still reported and match.",
    );
    let chamber = b.add(
        "gas_volume",
        "Chamber",
        100.0,
        100.0,
        &[
            ("v", n(1.0)),
            ("p0", n(2000000.0)),
            ("T0", Value::Param("T_c".into())),
            ("comp", Value::Param("comp".into())),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
            ("x", txt("CO2:0.1513900, H2O:0.1239410, N2:0.7246690")),
        ],
    );
    let nozzle = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        360.0,
        100.0,
        &[
            ("geom_src", ch("Built-in bell or cone")),
            ("shape", ch("Conical")),
            ("r_t", n(0.015)),
            ("eps", n(8.0)),
            ("cr", n(4.0)),
            ("half", n(15.0)),
            ("theta_c", n(30.0)),
            ("l_cyl", n(0.02)),
            ("model", Value::Param("model".into())),
            ("chem", ch("Frozen (chamber composition)")),
            ("ncells", i(100)),
            ("n_ax", i(60)),
            ("n_rad", i(12)),
            ("cfl", n(0.45)),
            ("p0", n(2000000.0)),
            ("T0", Value::Param("T_c".into())),
            ("comp", Value::Param("comp".into())),
            (
                "init",
                ch("Steady quasi-1D flow of the chamber's initial state"),
            ),
            ("steady", yes()),
            ("kinetic", no()),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
            ("x", txt("CO2:0.1513900, H2O:0.1239410, N2:0.7246690")),
        ],
    );
    let backpressure = b.add(
        "gas_ambient",
        "BackPressure",
        640.0,
        100.0,
        &[("p", fc(10000.0)), ("T", fc(300.0))],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        360.0,
        300.0,
        &[
            (
                "mech",
                ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)"),
            ),
            ("species_out", txt("CO2, H2O, N2, CH4, O2")),
        ],
    );
    b.con(chamber, "a", nozzle, "in");
    b.con(nozzle, "out", backpressure, "node");
    b.p.cases.cases = [
        "Fuel-air 1D",
        "Burned 1D",
        "Burned mass fractions 1D",
        "Burned mass fractions 2D",
    ]
    .iter()
    .map(|c| Case {
        name: c.to_string(),
        active: true,
    })
    .collect();
    b.p.cases.params = vec![CaseParam {
        name: "T_c".into(),
        unit: "K".into(),
        description: "chamber and initial gas temperature".into(),
        values: vec![600.0, 1500.0, 1500.0, 1500.0],
    }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "comp".into(),
            description: String::new(),
            options: vec![
                "Air (Gas Setup oxidizer)".into(),
                "Fuel–air mixture".into(),
                "Burned fuel–air mixture".into(),
                "Mole fractions".into(),
                "Mass fractions".into(),
            ],
            values: vec![
                "Fuel–air mixture".into(),
                "Burned fuel–air mixture".into(),
                "Mass fractions".into(),
                "Mass fractions".into(),
            ],
        },
        ChoiceCaseParam {
            name: "model".into(),
            description: String::new(),
            options: vec![
                "Quasi-1D (pipe of the gas network)".into(),
                "2D axisymmetric (finite volume)".into(),
                "3D (finite volume)".into(),
            ],
            values: vec![
                "Quasi-1D (pipe of the gas network)".into(),
                "Quasi-1D (pipe of the gas network)".into(),
                "Quasi-1D (pipe of the gas network)".into(),
                "2D axisymmetric (finite volume)".into(),
            ],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.003;
    s.dt = 0.0001;
    s.out_dt = 0.0001;
    s.gravity = [0.0; 3];
    b.p
}

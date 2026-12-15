#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// The air tank blowdown with the Gas Setup mechanism as case parameter: the full GRI-Mech, the hydrogen-oxygen and the air-only mechanism give the same choked blowdown.
pub fn build() -> Project {
    let mut b = B::new(
        "Tank blowdown with each Gas Setup mechanism - gri30, h2o2 and air (cases)",
        "The 10 L air tank at 10 bar and 300 K blowing down through a 5 mm orifice (C_d = 0.8) of the 'Tank blowdown through a choked orifice' example, run with the mechanism of the Gas Setup as case parameter: 'gri30.yaml', 'h2o2.yaml' and 'air.yaml (air, no fuel)', the minimal air mechanism (O2, N2, Ar) that a gas network without fuel needs. The air of the tank and the atmosphere is the oxidizer of the setup (O2:1, N2:3.76) in all cases, whose species and NASA polynomials are the same in the three files, so the three results coincide: initial choked flow 36.573 g/s, and after 2 s 4.3404 bar, 236.25 K and 63.75 g in the tank in every case. Analytic check (isentropic blowdown, constant γ = 1.4, R = R_u/28.856 = 288.1 J/(kg·K) for O2:1, N2:3.76): ṁ0 = C_d A p0 √(γ/(R T0)) (2/(γ+1))^((γ+1)/(2(γ-1))) = 0.8 × 1.9635e-5 m² × 1e6 Pa × 4.0246e-3 × 0.5787 = 36.58 g/s (simulated 36.573 g/s); with p/p0 = (m/m0)^γ and T = T0 (m/m0)^(γ-1) integrated over 2 s the tank reaches 4.3418 bar, 236.37 K and 63.75 g (simulated 4.3404 bar, 236.25 K, 63.75 g; the difference of 0.03 % is the temperature dependence of γ in the NASA polynomials). While the pressure ratio exceeds the critical value 1.893 (tank above 1.92 bar) the orifice is choked. The mechanism changes the number of species (53, 10 and 3) and so the run time of the setup, not the answer.",
    );
    let tank = b.add(
        "gas_volume",
        "Tank",
        200.0,
        100.0,
        &[("v", n(0.01)), ("p0", n(1000000.0)), ("T0", n(300.0))],
    );
    let orifice = b.add(
        "gas_orifice",
        "Orifice",
        400.0,
        100.0,
        &[("d", n(0.005)), ("cd", n(0.8))],
    );
    let atmosphere = b.add("gas_ambient", "Atmosphere", 600.0, 100.0, &[]);
    b.add(
        "gas_setup",
        "GasSetup",
        400.0,
        260.0,
        &[
            ("mech", Value::Param("mech".into())),
            ("species_out", txt("")),
        ],
    );
    b.con(tank, "a", orifice, "a");
    b.con(orifice, "b", atmosphere, "node");
    b.p.cases.cases = ["gri30.yaml", "h2o2.yaml", "air.yaml"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "mech".into(),
        description: String::new(),
        options: vec![
            "gri30.yaml (natural gas, propane, hydrogen: 53 species)".into(),
            "h2o2.yaml (hydrogen–oxygen: 10 species)".into(),
            "nDodecane_Reitz.yaml (diesel surrogate: 100 species)".into(),
            "air.yaml (air, no fuel)".into(),
            "Custom mechanism file".into(),
        ],
        values: vec![
            "gri30.yaml (natural gas, propane, hydrogen: 53 species)".into(),
            "h2o2.yaml (hydrogen–oxygen: 10 species)".into(),
            "air.yaml (air, no fuel)".into(),
        ],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 0.005;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    b.p
}

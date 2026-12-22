use crate::prelude::*;
use omp_core::gas::nozzle::{BellSpec, CHEM_EQ, CHEM_FROZEN, CHEM_KIN, CHEM_NOZ, SRC_GEOM, bell_geom};

/// Gaseous H2/O2 rocket (7 MPa, O/F 6) with an 80 % Rao bell nozzle run at 30 km altitude with the nozzle chemistry
/// as case parameter: frozen composition, shifting equilibrium and finite-rate kinetics (Cantera).
///
/// Reference: Sutton and Biblarz, Rocket Propulsion Elements, chapter 5 - the specific impulse of a nozzle flow that keeps
/// the chamber composition (frozen) is lower than that of shifting equilibrium, where recombination in the expansion
/// returns the dissociation energy as kinetic energy; finite-rate kinetics lies in between, close to equilibrium for this
/// hot, high pressure chamber.
pub fn build() -> Project {
    let mut b = B::new(
        "Rocket nozzle chemistry models - frozen, shifting equilibrium and finite-rate kinetics (cases)",
        "The H2/O2 bell nozzle of the 'Rocket nozzle' example (O/F = 6, 300 K feed of 5.82 kg/s into a 2 L equilibrium chamber, throat radius 25 mm, expansion ratio 40, 80 % Rao bell, 100 cells) started against a 1.2 kPa back pressure (30 km altitude) for 6 ms, with the chemistry of the nozzle flow as case parameter: frozen chamber composition, shifting equilibrium (Cantera equilibrium at every cell) and finite-rate kinetics (Cantera H2/O2 mechanism, the reactions are integrated through the nozzle). Check: the chamber is the same equilibrium chamber in all cases (T_c = 3615 K, p_c = 6.5 MPa, c* = p_c·A_t/ṁ = 2335 m/s for equilibrium and finite rate; 2300 m/s for the frozen composition, 0.7 % below the ideal-rocket value 2316 m/s at the frozen γ = 1.198, R = 627 J/(kg·K), T_c = 3595 K). The specific impulse follows the ordering of Sutton and Biblarz, frozen < finite rate < shifting equilibrium: 438.6 s, 463.7 s and 467.0 s (+5.7 % and +6.5 % over the frozen value); the thrust is 23.3, 24.5 and 24.7 kN and the thrust coefficient 1.84, 1.91 and 1.93. The finite-rate result reaches 99.3 % of the equilibrium value because the recombination reactions are fast in the high-pressure part of the expansion and freeze out only downstream of the throat. About 70-90 s per case with Cantera (the frozen case about 1 s). Needs Cantera. The end-of-run steady quasi-1D analysis is on (Chemistry view and steady metrics: frozen and shifting-equilibrium profiles and performance, c*, C_F and Isp at the back pressure and in vacuum, from the final chamber state); its finite-rate kinetics march is left off ('kinetic' = no), so the finite-rate result of the third case is the transient one.",
    );
    let mut wall = omp_core::geom::convert::from_geom2d(&bell_geom(&BellSpec::default()).expect("bell geom"), "NozzleWall");
    wall.mesh_spec = None;
    b.add("gas_setup", "GasSetup", 120.0, 360.0, &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("species_out", Value::Text("H2O, OH, H, O, H2, O2".into()))]);
    let cmb = b.add(
        "gas_combustor",
        "Chamber",
        120.0,
        180.0,
        &[
            ("v", n(2.0e-3)),
            ("fuel_in", Value::Text("H2:2.646, O2:1".into())),
            ("fuel_flow", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.005, y1: 5.824 })),
            ("fuel_T", n(300.0)),
            ("chem", ch("Equilibrium (fast chemistry)")),
            ("ignite", n(0.0)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
        ],
    );
    let noz = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        420.0,
        180.0,
        &[
            ("geom_src", ch(SRC_GEOM)),
            ("chem", Value::Param("chem".into())),
            ("ncells", i(100)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:1".into())),
            ("steady", yes()),
            ("kinetic", no()),
        ],
    );
    let wall_id = b.add_geom(wall);
    b.bind_geom_ext(noz, wall_id, None, Some("wall"));
    let amb = b.add("gas_ambient", "BackPressure", 720.0, 180.0, &[("p", n(1197.0)), ("T", fc(300.0))]);
    b.con(cmb, "out", noz, "in");
    b.con(noz, "out", amb, "node");
    b.p.cases.cases = ["Frozen composition", "Shifting equilibrium", "Finite-rate kinetics"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "chem".into(),
        description: "chemistry model of the nozzle flow".into(),
        options: CHEM_NOZ.iter().map(|s| (*s).into()).collect(),
        values: vec![CHEM_FROZEN.into(), CHEM_EQ.into(), CHEM_KIN.into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.006;
    s.dt = 1e-5;
    s.out_dt = 2e-4;
    b.p
}

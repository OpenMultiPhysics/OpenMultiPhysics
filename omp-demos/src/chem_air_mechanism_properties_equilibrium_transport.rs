#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Air with the mechanism file air.yaml (O2, N2, AR as the initial composition): thermodynamic properties of frozen and equilibrium air from 300 to 3300 K and the transport properties
/// from kinetic theory. Perfect-gas theory gives rho = p W/(R_u T), a = sqrt(gamma R_u T/W), c_p - c_v = R_u/W; for transport the Sutherland laws of White (Viscous Fluid Flow;
/// mu = 1.716e-5 (T/273.15)^1.5 (273.15 + 110.4)/(T + 110.4) Pa s, k = 0.0241 (T/273.15)^1.5 (273.15 + 194)/(T + 194) W/(m K)) are accurate to a few percent between 250 and 1000 K.
pub fn build() -> Project {
    let mut b = B::new(
        "Air mechanism (air.yaml) - properties, equilibrium dissociation and transport against perfect-gas theory",
        concat!(
            "Dry air (O2:1, N2:3.76, AR:0.045 by mole) at 1 atm with the mechanism 'air.yaml (air: O2, N2, AR)': 'Air frozen' (Mixture Properties, composition kept at every temperature, 300 to 3300 K in 11 steps), 'Air equilibrium' (the same sweep with the composition at chemical equilibrium) and 'Air transport' (Transport Properties, 300 to 1200 K in 10 steps).
",
            "Analytic check at 300 K (perfect gas, mean molar mass W = 28.955 kg/kmol): rho = p W/(R_u T) = 1.1762 kg/m^3 (simulated 1.1762), the frozen gamma = 1.4007 with c_p = 1003.7 J/(kg K) (R = R_u/W = 287.1 J/(kg K), c_p - c_v = 287.2) and the sound speed a = sqrt(gamma R T) = 347.4 m/s (simulated 347.37 m/s); c_p is 0.3 % below the 1007 J/(kg K) tabulated for air at 300 K (Incropera and DeWitt). The vibrational modes raise c_p and lower gamma with temperature: c_p = 1122 J/(kg K) and gamma = 1.344 at 900 K, 1257 and 1.296 at 2100 K. The frozen mixture keeps W = 28.955 kg/kmol at all temperatures, the equilibrium mixture starts to dissociate above about 2000 K: W falls to 28.73 kg/kmol at 2700 K and 27.49 kg/kmol at 3300 K (5.3 % more moles from O2 dissociation and NO formation), and the equilibrium c_p rises from 1.37 kJ/(kg K) at 2100 K to 1.98 at 2700 K and 3.62 at 3300 K, 2.8 times the frozen value (1.30).
",
            "Transport at 300 K: mu = 1.868e-5 Pa s against Sutherland 1.846e-5 (+1.2 %), k = 0.02639 W/(m K) against 0.02623 (+0.6 %), Pr = 0.710 (Incropera and DeWitt: 0.707); at 1000 K mu = 4.298e-5 against 4.152e-5 (+3.5 %); the Prandtl number stays between 0.705 and 0.714 and the O2 Lewis number between 1.08 and 1.10 over the sweep.",
        ),
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        80.0,
        &[
            ("mech", ch("air.yaml (air, no fuel)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("p_amb", n(101325.0)),
            ("T_amb", n(300.0)),
        ],
    );
    let feed = b.add(
        "gas_ambient",
        "AirFeed",
        120.0,
        260.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 300.0 })),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let p_froz = b.add(
        "chem_properties",
        "Air frozen",
        380.0,
        120.0,
        &[
            ("mech", ch("air.yaml (air: O2, N2, AR)")),
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", ch("O2:1, N2:3.76, AR:0.045")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(11)),
            ("p0", n(101325.0)),
            ("state", ch("Frozen composition")),
        ],
    );
    let p_eq = b.add(
        "chem_properties",
        "Air equilibrium",
        380.0,
        260.0,
        &[
            ("mech", ch("air.yaml (air: O2, N2, AR)")),
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", ch("O2:1, N2:3.76, AR:0.045")),
            ("t_a", n(300.0)),
            ("t_b", n(3300.0)),
            ("n", i(11)),
            ("p0", n(101325.0)),
            ("state", ch("Chemical equilibrium")),
        ],
    );
    let p_tr = b.add(
        "chem_transport",
        "Air transport",
        380.0,
        400.0,
        &[
            ("mech", ch("air.yaml (air: O2, N2, AR)")),
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", ch("O2:1, N2:3.76, AR:0.045")),
            ("t_a", n(300.0)),
            ("t_b", n(1200.0)),
            ("n", i(10)),
            ("p0", n(101325.0)),
            ("species", ch("O2")),
        ],
    );
    b.con(feed, "node", p_froz, "gas");
    b.con(feed, "node", p_eq, "gas");
    b.con(feed, "node", p_tr, "gas");
    let s = &mut b.p.study;
s.kind = StudyKind::Static;
    b.p
}

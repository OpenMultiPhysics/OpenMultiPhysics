#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Thermodynamic properties of air, frozen and in equilibrium.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermodynamic properties of air versus temperature",
        "Density, specific heats, enthalpy, entropy, molar mass, heat capacity ratio and speed of sound of dry air at 1 atm from 200 K to 4000 K (Cantera, NASA polynomials of GRI-Mech 3.0), once with frozen composition and once with the composition at chemical equilibrium. Reference values at 300 K: cp ≈ 1005 J/(kg·K), γ ≈ 1.40, a ≈ 347 m/s. The vibrational modes of N2 and O2 raise cp with temperature (γ falls from 1.40 to ≈ 1.3 at 2000 K); above ≈ 2500 K dissociation adds a large peak to the equilibrium cp.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        120.0,
        80.0,
        &[
            ("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
            ("p_amb", n(101325.0)),
            ("T_amb", n(300.0)),
        ],
    );
    let feed = b.add(
        "gas_ambient",
        "AirFeed",
        120.0,
        240.0,
        &[
            ("p", f(FnSpec::Const { v: 101325.0 })),
            ("T", f(FnSpec::Const { v: 300.0 })),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let common = |name: &str, y: f32, state: &str| {
        (
            name.to_string(),
            y,
            vec![
                ("comp", ch("Air (oxidizer)")),
                ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())),
                ("t_a", n(200.0)),
                ("t_b", n(4000.0)),
                ("n", i(77)),
                ("p0", n(101325.0)),
                ("state", ch(state)),
            ],
        )
    };
    for (name, y, params) in [common("Air frozen", 160.0, "Frozen composition"), common("Air equilibrium", 320.0, "Chemical equilibrium")] {
        let id = b.add("chem_properties", &name, 380.0, y, &params);
        b.con(feed, "node", id, "gas");
    }
    b.p.study.kind = StudyKind::Static;
    b.p
}

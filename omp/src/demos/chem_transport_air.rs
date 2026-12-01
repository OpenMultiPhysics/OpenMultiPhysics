#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Transport properties of air versus temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "Transport properties of air versus temperature",
        "Viscosity, thermal conductivity, kinematic viscosity, thermal diffusivity, Prandtl number and the mixture-averaged O2 diffusion coefficient with its Lewis number of air at 1 atm from 250 K to 2500 K (Cantera kinetic theory with the GRI-Mech transport data). Reference values at 300 K: μ ≈ 1.85·10⁻⁵ Pa·s, λ ≈ 0.026 W/(m·K), Pr ≈ 0.71; viscosity and conductivity grow like T^0.7 and the kinematic viscosity like T^1.7 at constant pressure. Needs Cantera.",
    );
    b.add(
        "chem_transport",
        "Air",
        100.0,
        100.0,
        &[("comp", ch("Air (oxidizer)")),
            ("oxidizer", Value::Text("O2:1, N2:3.76, AR:0.045".into())), ("t_a", n(250.0)), ("t_b", n(2500.0)), ("n", i(46)), ("p0", n(101325.0)), ("species", Value::Text("O2".into()))],
    );
    b.p.study.kind = StudyKind::Static;
    b.p
}

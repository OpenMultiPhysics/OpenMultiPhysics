#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Stoichiometric H2–air at 1100 K, 10 bar in a closed adiabatic vessel: auto-ignition with Cantera detailed kinetics.
pub fn build() -> Project {
    let mut b = B::new(
        "Constant-volume ignition (Cantera kinetics)",
        "Zero-dimensional auto-ignition: a closed, adiabatic 1 L vessel holds a stoichiometric hydrogen–air mixture (φ = 1) at 1100 K and 10 bar and reacts with the detailed kinetics of the GRI-Mech 3.0 mechanism (Cantera, needs scripts/build_cantera.sh): after an induction period of ≈ 0.8 ms the radical pool grows explosively and the temperature jumps to the adiabatic constant-volume flame temperature (≈ 3100 K, pressure ≈ 2.5× the initial 10 bar, partly dissociated products). Watch the temperature, pressure, heat release rate and the species X H2, X O2, X H2O, X OH.",
    );
    let v = b.add(
        "gas_volume",
        "Reactor",
        300.0,
        100.0,
        &[("v", n(1e-3)), ("p0", n(1e6)), ("T0", n(1100.0)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("H2".into())), ("phi", n(1.0)), ("chem", ch("Detailed kinetics (Cantera)"))],
    );
    let _ = v;
    b.add("gas_setup", "GasSetup", 300.0, 260.0, &[("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")), ("species_out", Value::Text("H2, O2, H2O, OH".into()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3e-3;
    s.dt = 2e-6;
    s.out_dt = 1e-5;
    b.p
}

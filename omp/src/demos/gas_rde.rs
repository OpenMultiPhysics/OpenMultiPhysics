#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Rotating detonation engine on hydrogen–air: one detonation wave circles an annulus fed from a plenum.
pub fn build() -> Project {
    let mut b = B::new(
        "Rotating detonation engine (H2–air)",
        "Rotating detonation engine (RDE) unrolled to a periodic quasi-1D duct of 0.28 m circumference (≈ 90 mm annulus diameter), stoichiometric hydrogen–air. A plenum (6 bar, 300 K) feeds the annulus through distributed injectors (only where the duct pressure is below the plenum pressure); the burned gas leaves axially to the atmosphere (1 bar). A hot, high-pressure igniter kernel launches a single detonation wave in +x; a block of inert products behind it suppresses the counter-running wave. The injected reactants form a stratified fresh layer that only the detonation shock ignites (not the products left in the cells). One-step chemistry calibrated to Cantera ignition delays of hydrogen–air (see the log). The wave settles at ≈ 1800 m/s (≈ 91 % of the Chapman–Jouguet speed of ≈ 1980 m/s printed in the log, equilibrium products; real RDEs run at 80–95 %), ≈ 55–60 bar peak pressure, circling the annulus every ≈ 0.16 ms (≈ 6 kHz): the pressure probes record the passing fronts (FFT view). The metric 'rotating wave speed' is its mean speed over the second half of the run.",
    );
    let plenum = b.add("gas_ambient", "Plenum", 80.0, 80.0, &[("p", f(FnSpec::Const { v: 6e5 })), ("T", f(FnSpec::Const { v: 300.0 })), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("H2".into())), ("phi", n(1.0))]);
    let rde = b.add(
        "gas_duct",
        "Annulus",
        320.0,
        80.0,
        &[
            ("length", n(0.28)),
            ("area", n(3.5e-4)),
            ("periodic", b_true()),
            ("ncells", i(400)),
            ("inj_area", n(0.024)),
            ("inj_cd", n(0.7)),
            ("exit_area", n(0.012)),
            ("exit_cd", n(0.9)),
            ("chem", ch("Global one-step (calibrated to Cantera ignition delay)")),
            ("cal_T1", n(1200.0)),
            ("cal_T2", n(1500.0)),
            ("cal_p", n(1e6)),
            ("ignite", b_true()),
            ("ign_x0", n(0.05)),
            ("ign_x1", n(0.06)),
            ("ign_T", n(2800.0)),
            ("ign_p", n(3e6)),
            ("ign_u", n(500.0)),
            ("inert_x0", n(0.0)),
            ("inert_x1", n(0.05)),
            ("p0", n(2e5)),
            ("T0", n(300.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("probes", Value::Text("0.07, 0.14, 0.21".into())),
        ],
    );
    let atm = b.add("gas_ambient", "Atmosphere", 560.0, 80.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(plenum, "port", rde, "feed");
    b.con(atm, "port", rde, "exit");
    b.add("gas_setup", "GasSetup", 320.0, 260.0, &[("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")), ("T_amb", n(300.0)), ("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0e-3;
    s.dt = 5e-7;
    s.out_dt = 2e-6;
    b.p
}

fn b_true() -> Value {
    b(true)
}

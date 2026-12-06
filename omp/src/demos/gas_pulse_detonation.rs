#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Pulse detonation tube: closed head end, open exhaust, stoichiometric H2–air, ignition at the closed end.
pub fn build() -> Project {
    let mut b = B::new(
        "Pulse detonation tube (H2-air)",
        "Pulse detonation engine tube: 0.6 m long, 50 mm bore, filled with a stoichiometric hydrogen–air mixture at 1 bar / 300 K, closed at the head end (end a left unconnected) and open to the atmosphere at b. A hot, high-pressure igniter kernel at the closed end directly initiates a detonation (one-step chemistry calibrated to Cantera ignition delays) that runs down the tube at ≈ 2000 m/s (Chapman–Jouguet speed in the log), with a pressure spike of ≈ 20 bar at the front, followed by the Taylor rarefaction wave and the blow-down through the open end. Probes along the tube show the arrival of the front; the head-end pressure ('pressure a') plateaus at ≈ 6 bar (≈ 0.4 of the Chapman–Jouguet pressure) behind the Taylor wave while the tube empties through the open end.",
    );
    let tube = b.add(
        "gas_duct",
        "Tube",
        260.0,
        120.0,
        &[
            ("length", n(0.6)),
            ("area", n(1.96e-3)),
            ("ncells", i(600)),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("chem", ch("Global one-step (calibrated to Cantera ignition delay)")),
            ("cal_T1", n(1200.0)),
            ("cal_T2", n(1500.0)),
            ("cal_p", n(1e6)),
            ("ignite", crate::demos::b(true)),
            ("ign_x0", n(0.0)),
            ("ign_x1", n(0.01)),
            ("ign_T", n(2800.0)),
            ("ign_p", n(3e6)),
            ("ign_u", n(0.0)),
            ("p0", n(1.01325e5)),
            ("T0", n(300.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("probes", Value::Text("0.1, 0.3, 0.5".into())),
        ],
    );
    let atm = b.add("gas_ambient", "Atmosphere", 520.0, 120.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(tube, "b", atm, "node");
    b.add("gas_setup", "GasSetup", 260.0, 280.0, &[("T_amb", n(300.0)), ("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6e-4;
    s.dt = 5e-7;
    s.out_dt = 2e-6;
    b.p
}

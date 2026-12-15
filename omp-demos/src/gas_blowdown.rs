#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 10 L air tank at 10 bar, 300 K, blowing down through a 5 mm orifice to the atmosphere.
pub fn build() -> Project {
    let mut b = B::new(
        "Tank blowdown through a choked orifice",
        "A 10 L pressure vessel of air (10 bar, 300 K, adiabatic) discharges through a 5 mm orifice (C_d = 0.8) into the atmosphere (1 atm). While p_tank/p_amb exceeds the critical ratio 1.893 the flow is choked: ṁ = C_d·A·p·√(γ/(R·T))·(2/(γ+1))^((γ+1)/(2(γ−1))) ≈ 37 g/s, falling as the tank empties; the tank gas cools by the expansion work (isentropic blowdown, T ∝ p^((γ−1)/γ)). Afterwards the flow turns subsonic and p → 1 atm.",
    );
    let tank = b.add("gas_volume", "Tank", 200.0, 100.0, &[("v", n(0.01)), ("p0", n(1e6)), ("T0", n(300.0))]);
    let ori = b.add("gas_orifice", "Orifice", 400.0, 100.0, &[("d", n(0.005)), ("cd", n(0.8))]);
    let amb = b.add("gas_ambient", "Atmosphere", 600.0, 100.0, &[]);
    b.con(tank, "a", ori, "a");
    b.con(ori, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 400.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 10.0;
    s.dt = 5e-3;
    s.out_dt = 0.05;
    b.p
}

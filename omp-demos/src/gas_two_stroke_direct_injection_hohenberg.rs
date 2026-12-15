#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A single-cylinder two-stroke engine with crank-angle controlled scavenge valve, direct injection of methane, a Wiebe burn and the Hohenberg heat transfer correlation, loaded by a constant brake torque on a flywheel.
pub fn build() -> Project {
    let mut b = B::new(
        "Two-stroke engine - port scavenging, direct injection and Hohenberg wall heat transfer",
        "A 70 × 70 mm two-stroke cylinder (rod 120 mm, compression ratio 9, displacement 269 cm³) is scavenged with 1.4 bar, 320 K air through a rotary valve whose crank angle cam opens it while the transfer ports are open (|θ| > 130°, check valve one-way) and exhausts through a port into the ambient. Methane is injected directly (10 mg per cycle, start of injection 100° before TDC, 15° duration, 300 K) after the ports close, burns with a Wiebe function (start 12° before TDC, 45° duration) and loses heat with the Hohenberg correlation (wall 450 K). A 0.05 kg·m² flywheel under a constant 30 N·m brake torque starts at 3000 rpm. Checks: (1) the indicated work per cycle is IMEP·V_d with V_d = π/4·0.07²·0.07 = 2.694e-4 m³: the run gives IMEP = 7.15 bar and W_i = 192.6 J (7.15e5 Pa × 2.694e-4 m³); (2) the fuel energy supplied per cycle is m_f·LHV = 1.0e-5 kg × 50.0 MJ/kg = 500 J (500.25 J), of which 98 % is released, so the indicated efficiency is 0.385, below the ideal Otto limit 1 - 9^(-0.4) = 0.585; (3) the burn peaks at 36.4 bar about 17.5° after TDC (CA50 = 11.3°) and the indicated power is about 9.5 kW at 2930 rpm; (4) the mean indicated torque of a two-stroke cycle is W_i/(2π) = 192.6 J/2π = 30.7 N·m, which balances the 30 N·m brake torque, so the flywheel speed stays near the initial value (2930 rpm at 0.2 s, minimum 2824 rpm in the first cycles).",
    );
    let c1 = b.add("gas_ambient", "ScavengeAir", 118.0, 254.0, &[("p", fc(140000.0)), ("T", fc(320.0))]);
    let c2 = b.add(
        "gas_valve",
        "RotaryValve",
        290.0,
        254.0,
        &[
            ("d", n(0.03)),
            ("cd", n(0.8)),
            ("control", ch("Crank angle (cycle, crank interface)")),
            ("cam", f(FnSpec::Table { pts: vec![[-180.0, 1.0], [-130.0, 1.0], [-110.0, 0.0], [110.0, 0.0], [130.0, 1.0], [180.0, 1.0]] })),
            ("period", n(360.0)),
            ("check", yes()),
        ],
    );
    let c3 = b.add(
        "gas_cylinder",
        "Cylinder",
        476.0,
        120.0,
        &[
            ("bore", n(0.07)),
            ("stroke", n(0.07)),
            ("rod", n(0.12)),
            ("cr", n(9.0)),
            ("strokes", ch("2-stroke")),
            ("phase", n(0.0)),
            ("iv_open", n(125.0)),
            ("iv_close", n(-125.0)),
            ("iv_lift", n(0.008)),
            ("iv_d", n(0.03)),
            ("iv_n", i(2)),
            ("ev_open", n(110.0)),
            ("ev_close", n(-110.0)),
            ("ev_lift", n(0.008)),
            ("ev_d", n(0.03)),
            ("ev_n", i(2)),
            ("comb", ch("Wiebe (prescribed burn rate)")),
            ("soc", n(-12.0)),
            ("dur", n(45.0)),
            ("fueling", ch("Direct injection")),
            ("inj_fuel", txt("CH4")),
            ("inj_mass", n(1e-05)),
            ("soi", n(-100.0)),
            ("inj_dur", n(15.0)),
            ("inj_T", n(300.0)),
            ("ht", ch("Hohenberg")),
            ("T_wall", n(450.0)),
            ("p0", n(140000.0)),
            ("T0", n(350.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let c4 = b.add("gas_ambient", "Exhaust", 662.0, 120.0, &[]);
    let c5 = b.add("shaft", "Flywheel", 476.0, 358.0, &[("inertia", n(0.05)), ("angle0", n(-6.283185307)), ("speed0", n(314.16))]);
    let c6 = b.add("applied_torque", "Dyno", 476.0, 244.0, &[("torque", fc(-30.0))]);
    b.add("gas_setup", "GasSetup", 110.0, 472.0, &[("species_out", txt("O2, CO2, H2O, CO"))]);
    b.con(c1, "node", c2, "a");
    b.con(c2, "b", c3, "intake");
    b.con(c3, "exhaust", c4, "node");
    b.con(c3, "crank", c5, "shaft");
    b.con(c6, "shaft", c5, "shaft");
    b.con(c2, "crank", c5, "shaft");
    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.2;
    s.dt = 2e-05;
    s.out_dt = 0.0002;
    s.gravity = [0.0; 3];
    b.p
}

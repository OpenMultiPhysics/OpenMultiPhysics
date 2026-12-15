#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Air flows from a 1.03 bar, 300 K supply through a 1.5 m, 20 mm pipe to a 1.0 bar exhaust. The pipe wall is a heat network node held at 400 K, wired to the 'heat' interface of the pipe
/// (the pipe's own heat option stays 'Adiabatic': the wired interface switches on the Dittus-Boelter wall heat transfer to the node temperature). Analytic check: the gas approaches the wall
/// temperature exponentially, T_out = T_w - (T_w - T_in) exp(-NTU), NTU = h pi D L / (m_dot c_p) with h = Nu k / D, Nu = 0.023 Re^0.8 Pr^0.4 (Pr = 0.7), Re = 4 m_dot / (pi D mu)
/// (Incropera and DeWitt); the heat the wall node gives up equals the enthalpy flux gained by the gas, m_dot (h0_out - h0_in).
pub fn build() -> Project {
    let mut b = B::new(
        "Heated pipe on a wall node - the pipe heat interface and the exponential approach to the wall temperature",
        concat!(
            "Dry air from a 1.03 bar, 300 K supply flows through a 1.5 m, 20 mm pipe (30 finite volumes, smooth-wall Blasius friction) to a 1.0 bar exhaust. The wall is a fixed-temperature heat node at 400 K wired to the 'heat' interface of the pipe; ",
            "the pipe's heat option is 'Adiabatic', and the wired interface alone switches on the Dittus-Boelter convection to the node temperature.\n",
            "Analytic check (Incropera and DeWitt): T_out = T_w - (T_w - T_in) exp(-NTU) with NTU = h pi D L/(m_dot c_p), h = Nu k/D, Nu = 0.023 Re^0.8 Pr^0.4 with Pr = 0.7, Re = 4 m_dot/(pi D mu): for m_dot of about 14.5 g/s (Mach number 0.13 at the exit), Re about 4.7e4, h about 154 W/(m^2 K), ",
            "NTU about 1.0 and T_out about 363 K (simulated 362.6 K). The heat that the wall node gives to the network ('heat flow in' of the fixed temperature) equals the gain of total enthalpy flux of the gas, m_dot (h0_out - h0_in) with the stagnation temperature at the exit (939 W simulated, 934 W from the exhaust temperature), to 2 %.",
        ),
    );
    let supply = b.add("gas_ambient", "Supply", 100.0, 100.0, &[("p", fc(103000.0)), ("T", fc(300.0))]);
    let pipe = b.add(
        "gas_pipe",
        "Pipe",
        400.0,
        100.0,
        &[
            ("friction", ch("Smooth wall (Blasius)")),
            ("heat", ch("Adiabatic")),
            ("length", n(1.5)),
            ("d_a", n(0.02)),
            ("d_b", n(0.02)),
            ("ncells", i(30)),
            ("p0", n(101500.0)),
            ("T0", n(300.0)),
            ("u0", n(0.0)),
        ],
    );
    let exhaust = b.add("gas_ambient", "Exhaust", 700.0, 100.0, &[("p", fc(100000.0)), ("T", fc(300.0)), ("term", ch("Anechoic"))]);
    let wall = b.add("th_temperature", "Wall", 400.0, 260.0, &[("T", fc(400.0))]);
    b.add("gas_setup", "GasSetup", 100.0, 260.0, &[("species_out", txt(""))]);
    b.con(supply, "node", pipe, "a");
    b.con(pipe, "b", exhaust, "node");
    b.con(pipe, "heat", wall, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 5.0e-5;
    s.out_dt = 0.005;
    b.p
}

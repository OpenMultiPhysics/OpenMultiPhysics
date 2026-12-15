#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Compressible pipe flow with three wall models between a 1.2 bar supply and a 1.0 bar exhaust (300 K air): a pipe with a constant Darcy factor, a smooth-wall pipe
/// (Blasius) and the same smooth-wall pipe with a 400 K wall (Dittus-Boelter convection), all 5 m long with a 20 mm bore; plus a closed reactive-duct ring (Blasius friction)
/// that spins down from 60 m/s. Checks: adiabatic Fanno flow from the reservoir (isentropic entry, subsonic exit at the exhaust pressure) with f L/D from the wall model
/// (Shapiro, Dynamics and Thermodynamics of Compressible Fluid Flow, ch. 6), the NTU solution of the heated pipe with Nu = 0.023 Re^0.8 Pr^0.4 (Incropera and DeWitt),
/// and the momentum balance of the ring du/dt = -(f/2D) u^2 with f = 0.316 Re^(-1/4).
pub fn build() -> Project {
    let mut b = B::new(
        "Pipe friction and wall heat models - Darcy factor, Blasius, Dittus-Boelter wall and a spinning-down duct ring",
        concat!(
            "Three 5 m air pipes (20 mm bore, 50 finite volumes) connect a 1.2 bar, 300 K supply to a 1.0 bar exhaust of the same temperature: 'Pipe Darcy' has Friction = 'Constant Darcy factor' (f = 0.025) and an adiabatic wall; 'Pipe Blasius' has Friction = 'Smooth wall (Blasius)' (f = 0.316 Re^-1/4) and an adiabatic wall; 'Pipe heated' has the Blasius friction and Heat = 'Wall temperature (Dittus-Boelter)' with a 400 K wall. A fourth element, a reactive duct closed to a ring (Periodic, no injection or exhaust, frozen air), starts at 60 m/s with Friction = 'Smooth wall (Blasius)' and spins down.
",
            "Analytic check 1 (Fanno flow, Shapiro, ch. 6): an adiabatic pipe fed isentropically from the reservoir (p0 = 1.2 bar, T0 = 300 K) with a subsonic exit at 1.0 bar passes the mass flow given by f L/D = (1 - M^2)/(gamma M^2) + (gamma + 1)/(2 gamma) ln[(gamma + 1) M^2/(2 + (gamma - 1) M^2)] evaluated between the entry and exit Mach numbers. For f L/D = 0.025 x 250 = 6.25 this gives 25.87 g/s (entry Mach 0.173; simulated 25.83 g/s, -0.2 %). With the Blasius factor f = 0.316 Re^-1/4 at Re = 4 mdot/(pi D mu) = 1.03e5 (mu = 1.85e-5 Pa s, f = 0.0177) the Fanno flow is 29.78 g/s (entry Mach 0.20; simulated 29.74 g/s, -0.1 %), and the mass flow is the same at both ends of each pipe in steady state.
",
            "Analytic check 2 (wall heat transfer, Incropera and DeWitt): the 400 K wall heats the gas with the NTU h pi D L/(mdot cp) of the Dittus-Boelter coefficient Nu = 0.023 Re^0.8 Pr^0.4 (Re about 7.7e4 at the film temperature, Pr = 0.70, h about 240 W/(m^2 K), NTU about 3.0), so T_out = T_w - (T_w - T_in) exp(-NTU) = 395 K; the simulated exit temperature of 'Pipe heated' is 394.6 K. The hot, less dense gas lowers its mass flow to 25.2 g/s (against 29.7 g/s of the adiabatic Blasius pipe) at the same pressure drop.
",
            "Analytic check 3 (ring): with the density fixed by the closed ring (1.161 kg/m^3) the Darcy friction decelerates the gas as du/dt = -(f/(2 D)) u^2 = -(0.158/D)(rho D/mu)^-1/4 u^7/4, so u^-3/4 = u0^-3/4 + 0.75 K t with K = 1.327 (SI): 46.3, 37.3 and 26.3 m/s after 10, 20 and 40 ms and 2.95 m/s after the 0.4 s of the run; the simulated final velocity is 2.96 m/s. The dissipated kinetic energy heats the closed gas by (60^2 - 2.95^2)/(2 c_v) = 2.5 K (simulated 300 to 302.5 K).",
        ),
    );
    let supply = b.add(
        "gas_ambient",
        "Supply",
        100.0,
        100.0,
        &[
            ("p", fc(120000.0)),
            ("T", fc(300.0)),
        ],
    );
    let exhaust = b.add(
        "gas_ambient",
        "Exhaust",
        700.0,
        100.0,
        &[
            ("p", fc(100000.0)),
            ("T", fc(300.0)),
            ("term", ch("Anechoic")),
        ],
    );
    let pipe_darcy = b.add(
        "gas_pipe",
        "Pipe Darcy",
        400.0,
        0.0,
        &[
            ("friction", ch("Constant Darcy factor")),
            ("f_d", n(0.025)),
            ("heat", ch("Adiabatic")),
            ("length", n(5.0)),
            ("d_a", n(0.02)),
            ("d_b", n(0.02)),
            ("ncells", i(50)),
            ("p0", n(110000.0)),
            ("T0", n(300.0)),
            ("u0", n(0.0)),
        ],
    );
    let pipe_blasius = b.add(
        "gas_pipe",
        "Pipe Blasius",
        400.0,
        100.0,
        &[
            ("friction", ch("Smooth wall (Blasius)")),
            ("heat", ch("Adiabatic")),
            ("length", n(5.0)),
            ("d_a", n(0.02)),
            ("d_b", n(0.02)),
            ("ncells", i(50)),
            ("p0", n(110000.0)),
            ("T0", n(300.0)),
            ("u0", n(0.0)),
        ],
    );
    let pipe_heated = b.add(
        "gas_pipe",
        "Pipe heated",
        400.0,
        200.0,
        &[
            ("friction", ch("Smooth wall (Blasius)")),
            ("heat", ch("Wall temperature (Dittus–Boelter)")),
            ("T_wall", n(400.0)),
            ("length", n(5.0)),
            ("d_a", n(0.02)),
            ("d_b", n(0.02)),
            ("ncells", i(50)),
            ("p0", n(110000.0)),
            ("T0", n(300.0)),
            ("u0", n(0.0)),
        ],
    );
    b.add(
        "gas_duct",
        "Duct ring",
        400.0,
        330.0,
        &[
            ("length", n(1.0)),
            ("area", n(0.0003141592653589793)),
            ("periodic", yes()),
            ("ncells", i(20)),
            ("inj_area", n(0.0)),
            ("exit_area", n(0.0)),
            ("friction", ch("Smooth wall (Blasius)")),
            ("heat", ch("Adiabatic")),
            ("chem", ch("None (frozen)")),
            ("ignite", no()),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("p0", n(100000.0)),
            ("T0", n(300.0)),
            ("u0", n(60.0)),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        100.0,
        330.0,
        &[
        ],
    );
    b.con(supply, "node", pipe_darcy, "a");
    b.con(pipe_darcy, "b", exhaust, "node");
    b.con(supply, "node", pipe_blasius, "a");
    b.con(pipe_blasius, "b", exhaust, "node");
    b.con(supply, "node", pipe_heated, "a");
    b.con(pipe_heated, "b", exhaust, "node");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.4;
s.dt = 2.0e-5;
s.out_dt = 0.001;
    b.p
}

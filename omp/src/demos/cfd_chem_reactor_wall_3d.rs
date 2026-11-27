#![allow(unused_imports)]
use super::*;
use crate::cfd::defs::{BCS, DIMS, HEAT_MODES, SHAPES, SLICES};
use crate::gas::chem::CHEM_VOL;
use crate::gas::defs::COMP_MODES;
use crate::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Hydrogen–air stirred reactor (Cantera GRI-Mech kinetics in the gas network) whose finned shell is cooled by the
/// flow of a 3D lattice Boltzmann duct (FluidX3D): chemistry → wall heat → thermal node → film coefficient of the flow.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen–air stirred reactor with a flow-cooled shell (Cantera kinetics + 3D CFD + heat transfer)",
        "A stoichiometric hydrogen–air feed (0.15 g/s at 300 K) burns in a small perfectly stirred reactor (42 mL: a tube of 26 mm bore and 80 mm length, about 1.2 bar, residence time ≈ 60 ms) with the detailed GRI-Mech 3.0 kinetics of Cantera (needs scripts/build_cantera.sh): in every step the gas of the reactor reacts as an adiabatic constant-volume reactor, the fresh feed mixes in continuously, and the products leave through a 1.8 mm orifice into the atmosphere. The chemical power is ṁ·y_H2·LHV = 0.15 g/s × 0.0285 × 120 MJ/kg ≈ 513 W; without heat loss the burned gas would leave at the adiabatic flame temperature of the mixture (Cantera HP equilibrium from 300 K at 1 atm: ≈ 2 380 K). The reactor wall is a thin finned steel shell of 3 J/K (thermal node 'Shell'): it receives heat from the gas through h·A = 25 W/(m²·K) × 6.5·10⁻³ m² ≈ 0.16 W/K (the heat port of the reactor) and gives it to the air of a 3D duct (0.24 × 0.12 × 0.10 m, no-slip walls, 20 °C air along x). FluidX3D (D3Q19 with LES, 80 cells along the duct, 10 cells across the tube) computes the flow around the tube (D = 30 mm, 80 mm long, 10 mm clearance to the duct walls at both ends), and the shell is cooled with the Churchill–Bernstein film coefficient of the approach flow it samples, over an effective outer area of 0.04 m² (fins, fin efficiency taken as 1; radiation neglected). Case parameter [u]: free-stream speed 1.5 and 5 m/s. Expected (steady-state energy balance: with ṁ·c_p ≈ 0.26 W/K of the burned gas and the inner conductance G_in = 0.16 W/K, the gas gives the wall G_in/(1 + G_in/(ṁ·c_p)) · (T_ad − T_w) ≈ 0.10 W/K · (T_ad − T_w), and the shell passes it on with G_out = h·A_out): film coefficient h ≈ 24 and ≈ 46 W/(m²·K) at the approach speed of the free stream (27 and 52 with a 25 % speed-up from the duct blockage), shell temperature ≈ 470–490 K and ≈ 390–400 K, heat to the shell ≈ 190 W (≈ 37 % of the chemical power; the heat flows of 'Reactor' (wall heat flow) and 'Reactor tube' (heat flow) agree within C·dT/dt), burned gas ≈ 1 650 K and ≈ 1 620 K (H2O and N2 with well under 1 % of H2, O2 and OH at this temperature: no dissociation, the heat loss keeps the reactor far below the 2 380 K flame temperature), thermal time constant ≈ C/(G_in' + G_out) ≈ 2.8 s and ≈ 1.6 s so that the 15 s run settles. The faster flow cools the shell by ≈ 90 K but changes the gas temperature by only ≈ 30 K: the inner film is the bottleneck. Channels: reactor temperature, pressure (≈ 1.2 bar), heat release rate, mole fractions; shell temperature; film coefficient, approach speed and heat flow of the tube. CFD view: speed in the x–y mid-plane (wake of the tube), streamlines.",
    );
    // ---------------------------------------------------------------- gas row (Cantera reactor)
    let feed = b.add("gas_injector", "Premix feed", 0.0, 0.0, &[("species", Value::Text("H2:2, O2:1, N2:3.76".into())), ("flow", f(FnSpec::Const { v: 1.5e-4 })), ("T", n(300.0))]);
    let reactor = b.add(
        "gas_volume",
        "Reactor",
        240.0,
        0.0,
        &[
            ("v", n(4.2e-5)),
            ("p0", n(1.2e5)),
            ("T0", n(1700.0)),
            ("comp", ch(COMP_MODES[2])),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(1.0)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(25.0)),
            ("a_wall", n(6.5e-3)),
            ("t_wall", n(293.15)),
            ("chem", ch(CHEM_VOL[2])),
        ],
    );
    let outlet = b.add("gas_orifice", "Outlet", 450.0, 0.0, &[("d", n(1.8e-3)), ("cd", n(0.7))]);
    let exhaust = b.add("gas_ambient", "Exhaust", 620.0, 0.0, &[]);
    b.add("gas_setup", "GasSetup", 620.0, -110.0, &[("species_out", Value::Text("H2, O2, H2O, OH".into()))]);
    b.con(feed, "port", reactor, "a");
    b.con(reactor, "b", outlet, "a");
    b.con(outlet, "b", exhaust, "port");
    // ---------------------------------------------------------------- shell (heat node)
    let shell = b.add("th_mass", "Shell", 240.0, 190.0, &[("c", n(3.0)), ("T0", n(293.15))]);
    b.con(reactor, "heat", shell, "node");
    // ---------------------------------------------------------------- 3D flow
    let dom = b.add(
        "cfd_domain",
        "Cross-flow duct",
        540.0,
        380.0,
        &[
            ("dim", ch(DIMS[1])),
            ("size", v3(0.24, 0.12, 0.10)),
            ("cells", i(80)),
            ("u_inf", Value::Param("u".into())),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("slice", ch(SLICES[0])),
            ("T0", n(293.15)),
            ("frame_px", i(200)),
            ("vol_cells", i(20000)),
        ],
    );
    let tube = b.add(
        "cfd_body",
        "Reactor tube",
        240.0,
        380.0,
        &[("shape", ch(SHAPES[3])), ("radius", n(0.015)), ("length", n(0.08)), ("pos", v3(-0.02, 0.0, 0.0)), ("heat", ch(HEAT_MODES[1])), ("area", n(0.04))],
    );
    let probe = b.add("cfd_probe", "Wake probe", 790.0, 380.0, &[("pos", v3(0.04, 0.0, 0.0))]);
    b.con(tube, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    b.con(tube, "heat", shell, "node");
    b.p.cases.cases = vec![Case { name: "1.5 m/s".into(), active: true }, Case { name: "5 m/s".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "u".into(), unit: "m/s".into(), description: "free-stream speed of the cooling air".into(), values: vec![1.5, 5.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 15.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    b.p
}

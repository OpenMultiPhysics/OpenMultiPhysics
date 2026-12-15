#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, HEAT_MODES};
use omp_core::cfd::react::REACTIONS;
use omp_core::gas::chem::CHEM_VOL;
use omp_core::gas::defs::COMP_MODES;
use omp_core::geom::convert::box_face_interfaces;
use omp_core::library::Domain;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Hydrogen–air stirred reactor (Cantera GRI-Mech kinetics in the gas network) whose finned shell is cooled by the
/// flow of a 3D lattice Boltzmann duct (`omp-lbm`): chemistry → wall heat → thermal node → film coefficient of the flow.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen-air stirred reactor with a flow-cooled shell (Cantera kinetics + 3D CFD + heat transfer)",
        "A stoichiometric hydrogen–air feed (0.15 g/s at 300 K) burns in a small perfectly stirred reactor (42 mL: a tube of 26 mm bore and 80 mm length, about 1.2 bar, residence time ≈ 60 ms) with the detailed GRI-Mech 3.0 kinetics of Cantera (needs scripts/build_cantera.sh): in every step the gas of the reactor reacts as an adiabatic constant-volume reactor and the fresh feed mixes in continuously. The products leave through a 1.8 mm orifice and are vented into the cooling-air duct: a CFD Gas Inlet (a 12 mm opening in the duct floor, 60 mm downstream of the reactor tube) takes what the gas network delivers (mass flow, total enthalpy, composition) and injects it into the lattice; the duct carries a passive temperature field and the mass fractions of H2O, H2 and O2 (the rest, the N2 and Ar of the air and the OH of the exhaust, lumped), and the hydrogen the reactor leaves unburned burns in the duct itself: every lattice cell reacts H2 + ½ O2 → H2O at the global Westbrook–Dryer rate ('Reactions in the flow' of the duct), with the heat of reaction into the air. The reactor wall is a thin finned steel shell of 3 J/K (thermal node 'Shell'): it receives heat from the gas through h·A = 25 W/(m²·K) × 6.5·10⁻³ m² ≈ 0.16 W/K and gives it to the air of the 3D duct (0.24 × 0.12 × 0.10 m, no-slip walls, 20 °C air along x) with the Churchill–Bernstein film coefficient of the approach flow it samples, over an effective outer area of 0.04 m² (fins, fin efficiency 1, no radiation); that heat enters the air next to the tube. `omp-lbm` (D3Q19 with LES, 72 cells along the duct, 9 cells across the tube) computes the flow. Case parameters: [u] free-stream speed 1.5 and 5 m/s; [T_shell] the shell starts at about its steady temperature (500 / 405 K), so that the 6 s run settles (shell time constant C/(G_in' + G_out) ≈ 2.5 / 1.6 s). Reactor (steady-state energy balance of the stirred reactor): with ṁ·c_p ≈ 0.25 W/K of the burned gas and G_in = 0.16 W/K the gas gives the wall ≈ 0.098 W/K·(T_ad − T_w) (T_ad ≈ 2 540 K of complete combustion) and the shell passes it on with G_out = h·A_out: h ≈ 24 / 46 W/(m²·K) (27 / 52 with the blockage speed-up); measured (means over the last 3 s): shell ≈ 499 / 407 K, reactor wall heat flow 195.7 / 204.8 W, burned gas 1 722 / 1 686 K, Y_H2O 0.251 with Y_H2 4·10⁻⁴, Y_O2 2.8·10⁻³ and Y_OH 8·10⁻⁴ left unburned or dissociated, so the heat release rate is 500.8 / 501.2 W, 2.3 % below the chemical power of complete combustion ṁ·Y_H2·LHV = 0.15 g/s × 0.0285 × 120 MJ/kg = 513 W. Duct (the checks of the coupling): what the reactor releases ends up in the air: the shell heat (the tube's 'heat into the fluid', 193.1 / 204.5 W, the reactor's wall heat flow minus what the shell still stores, C·dT/dt ≈ 2.5 / 0.3 W) plus the sensible enthalpy of the exhaust above 20 °C ('sensible heat flow into the box' of 'Exhaust', 309.8 / 301.0 W ≈ heat release − wall heat flow + 1 W for the feed entering at 300 K; the remaining 3–4 W, 0.7 %, are the difference between the heat release rate channel (ρ·c·dT/dt of the reactor) and the enthalpy balance). Energy balance: 'heat into the fluid' of the duct 503.0 / 505.6 W = heat release (≈ 501 W) + 1 W + 3 W − shell storage. Afterburning in the duct: the exhaust carries Y_H2 ≈ 4·10⁻⁴ ('Y_H2 of the gas' 3.99 / 3.86·10⁻⁴), i.e. 0.15 g/s × 4·10⁻⁴ = 6.0·10⁻⁸ kg/s of hydrogen. At 1.5 m/s the jet (velocity ratio 0.6) keeps its source cells hot (the exhaust enters at its equivalent temperature, ≈ 2 300 K) and the hydrogen burns there at once, with the exhaust's own O2 (Y_O2 2.8·10⁻³, enough for 88 %) and the air it entrains: 'H2 conversion' of the duct ≈ 1 and 'heat release rate' = 6.0·10⁻⁸ kg/s × 119.9 MJ/kg (q of H2 at 20 °C) ≈ 7.3 W (measured 7.25 W, conversion 1.01, 'H2 mass flow out of the box' 4·10⁻¹⁰ kg/s). At 5 m/s the jet (velocity ratio 0.19) is diluted by the cross-flow in its first cells: they stay cool, and only part of the hydrogen burns before the plume quenches (measured conversion 0.62, 4.33 W; 2.2·10⁻⁸ kg/s of H2 leave the box; the lattice resolves the 12 mm opening with 15 cells, so the quench is a property of this resolution as much as of the flow). 'heat flow out of the box' carries the heat into the fluid plus the heat release a residence time later: measured 511.1 / 507.6 W against 506.2 + 7.3 = 513.4 / 505.8 + 4.3 = 510.1 W (within 0.5 %; means over the last 3 s). Mass: 'mass flow into the box' of 'Exhaust' = − its 'mass flow into network' = 0.15 g/s; 'H2O mass flow out of the box' = the reactor's water vapour plus that of the afterburning, 3.762·10⁻⁵ + 8.94 × the H2 burned = 3.82 / 3.79·10⁻⁵ kg/s (measured 3.814 / 3.804·10⁻⁵ kg/s); without the reactions in the duct 0.15 g/s × 0.251 = 3.76·10⁻⁵ kg/s. The lattice is incompressible: the exhaust enters with its mass flow at ṁ/(ρ_air·A) ('jet velocity' 0.93 m/s through 'opening area' 1.33·10⁻⁴ m², the 15 cells whose centres lie in the 12 mm circle), not with the 6–7 m/s of the hot gas, and its enthalpy as the air-equivalent temperature T0 + Δh/c_p,air ('equivalent temperature' 2 348 / 2 290 K, above the gas temperature because the flue gas holds more heat per kelvin), which mixes down within a few opening diameters. The jet (velocity ratio ≈ 0.6 / 0.19 to the cross-flow) is bent over at once and creeps along the floor: 'Plume probe', 50 mm downstream of the opening and 13 mm above the floor, sits in it (means over the last 3 s: Y_H2O 0.040 / 0.024, X_H2O ≈ 0.064 / 0.038, temperature ≈ 777 / 557 K, with the afterburning in the duct), 'Wake probe' behind the tube is outside it (Y_H2O = 0; the warm wake of the shell, ≈ 455 / 350 K). The faster flow cools the shell by ≈ 90 K but changes the gas temperature by only ≈ 36 K: the inner film is the bottleneck. Channels: reactor temperature, pressure (≈ 1.24 bar), heat release rate, wall heat flow, mole fractions; shell temperature; film coefficient, approach speed, heat flow and heat into the fluid of the tube; inlet mass flow, sensible heat flow, gas and equivalent temperatures, jet velocity; duct heat into the fluid, heat flow out of the box, heat release rate, H2 burned and conversion, H2O and H2 mass flow out of the box; probe temperatures, Y and X of H2O. CFD views: temperature, Y_H2O and X_H2O in a plane cut 10 mm above the floor (the plume) and in the x–y mid-plane, streamlines.",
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
            ("T_wall", n(293.15)),
            ("chem", ch(CHEM_VOL[2])),
        ],
    );
    let outlet = b.add("gas_orifice", "Outlet", 450.0, 0.0, &[("d", n(1.8e-3)), ("cd", n(0.7))]);
    b.add("gas_setup", "GasSetup", 450.0, -110.0, &[("species_out", Value::Text("H2, O2, H2O, OH".into()))]);
    b.con(feed, "node", reactor, "a");
    b.con(reactor, "b", outlet, "a");
    // ---------------------------------------------------------------- shell (heat node)
    // the shell starts near its steady temperature (case parameter): the run settles within its 6 s
    let shell = b.add("th_mass", "Shell", 240.0, 190.0, &[("c", n(3.0)), ("T0", Value::Param("T_shell".into()))]);
    b.con(reactor, "heat", shell, "node");
    // ---------------------------------------------------------------- 3D flow
    let dom = b.add(
        "cfd_domain",
        "Cross-flow duct",
        540.0,
        380.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(72)),
            ("u_inf", Value::Param("u".into())),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("T0", n(293.15)),
            ("frame_px", i(200)),
            ("vol_cells", i(20000)),
            // the heat of the shell and the exhaust warm the air; the exhaust's water vapour is carried
            ("passive_t", Value::Bool(true)),
            ("species", Value::Text("H2O".into())),
            // the hydrogen the reactor leaves unburned burns in the duct (afterburning in the exhaust plume): little heat
            // (ΔT_ad ≈ 42 K in the exhaust), the regime of the constant-density lattice
            ("reaction", ch(REACTIONS[1])),
            ("r_fuels", Value::Text("H2".into())),
        ],
    );
    let mut dom_asset = box_asset("Cross-flow duct", [0.0; 3], [0.24, 0.12, 0.10], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [0.0; 3],
        [0.24, 0.12, 0.10],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);
    // the reactor exhaust vented into the duct through an opening in its floor, downstream of the tube
    let exhaust = b.add(omp_core::cfd::defs::INLET, "Exhaust", 660.0, 190.0, &[]);
    b.set_geom(exhaust, circle_asset("Exhaust opening", [0.04, 0.0], 0.006));
    b.con(outlet, "b", exhaust, "gas");
    b.con(exhaust, "domain", dom, "face y0");
    let tube = b.add(
        "cfd_body",
        "Reactor tube",
        240.0,
        380.0,
        &[("source", ch(BODY_SOURCES[1])), ("heat", ch(HEAT_MODES[1])), ("area", n(0.04))],
    );
    b.set_geom(tube, cyl_asset("Reactor tube", [-0.02, 0.0, -0.04], [-0.02, 0.0, 0.04], 0.015));
    let probe = b.add("cfd_probe", "Wake probe", 790.0, 380.0, &[("pos", v3(0.04, 0.0, 0.0))]);
    // in the exhaust plume, which the cross-flow bends over onto the floor
    let plume = b.add("cfd_probe", "Plume probe", 900.0, 190.0, &[("pos", v3(0.09, -0.047, 0.0))]);
    b.con(tube, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    b.con(plume, "domain", dom, "objects");
    b.con(tube, "heat", shell, "node");
    b.p.cases.cases = vec![Case { name: "1.5 m/s".into(), active: true }, Case { name: "5 m/s".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "u".into(), unit: "m/s".into(), description: "free-stream speed of the cooling air".into(), values: vec![1.5, 5.0] },
        CaseParam { name: "T_shell".into(), unit: "K".into(), description: "initial shell temperature (about its steady value)".into(), values: vec![500.0, 405.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6.0;
    // the chemistry of the gas network is split from the flow once per study step: keep the step well below the
    // 60 ms residence time (at 10 ms the burned gas was 100 K too hot and 7 % of the fuel left unburned)
    s.dt = 0.0025;
    s.out_dt = 0.1;
    b.p
}

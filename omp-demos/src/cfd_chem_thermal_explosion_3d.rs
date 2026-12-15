#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, HEAT_MODES};
use omp_core::gas::chem::CHEM_VOL;
use omp_core::gas::defs::COMP_MODES;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Thermal explosion (self-ignition) of hydrogen–air in an electrically heated, flow-cooled vessel: Cantera detailed
/// kinetics in a closed gas volume, wall heating and cooling in the thermal network, cooling by a 3D lattice Boltzmann flow.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermal explosion of hydrogen-air in a heated vessel - the cooling flow decides ignition (Cantera kinetics + 3D CFD + heat transfer)",
        "A closed 0.2 L vessel holds a lean hydrogen–air mixture (φ = 0.6, 1 atm, 20 °C; 0.195 g of gas, 3.4 mg of hydrogen) whose reactions are computed with the detailed GRI-Mech 3.0 kinetics of Cantera (needs scripts/build_cantera.sh; below 700 K the kinetics are skipped as frozen). The vessel is a thin finned shell (8 J/K) with an electric heating cartridge of 900 W; heat flows from the shell to the gas through h·A = 100 W/(m²·K) × 0.02 m² = 2 W/K (the heat interface of the vessel), so the gas follows the wall within ≈ 0.1 s. The shell is a sphere of D = 50 mm (effective outer area 0.06 m² with its fins, fin efficiency taken as 1; radiation neglected) in the air of a 3D duct (0.24 × 0.12 × 0.12 m, no-slip walls, 20 °C): `omp-lbm` (D3Q19 with LES, 64 cells along the duct, 13 across the sphere) computes the flow, and the shell is cooled with the Ranz–Marshall film coefficient of the approach flow it samples. Case parameter [u]: free-stream speed 1 and 6 m/s. Without chemistry the shell would settle at T_ss = T_air + P/(h·A_out) with the time constant τ = C/(h·A_out) (C ≈ 8.2 J/K with the gas): at 1 m/s h ≈ 17–19 W/(m²·K), T_ss ≈ 1 100–1 180 K, τ ≈ 7–8 s; at 6 m/s h ≈ 40–44 W/(m²·K), T_ss ≈ 630–670 K, τ ≈ 3 s (the approach speed is the free stream or up to 25 % higher). Expected: at 6 m/s the vessel never reaches the 700 K at which the kinetics start: no ignition, the gas only heats up with the wall (closed vessel: p = p0·T/T0 ≈ 2.2 bar at 650 K), the pressure and temperature follow the shell. At 1 m/s the shell passes the self-ignition temperature of the mixture (≈ 800–900 K, after ≈ 6–10 s) and the gas explodes: its temperature jumps to the constant-volume (UV) adiabatic flame temperature of Cantera, ≈ 2 400 K from 850 K (the result frames, every 50 ms, catch the short peak at ≈ 2 100 K), and the pressure rises from ≈ 2.9 bar to ≈ 7 bar (p ratio = (T_UV/T_ign)·(n_burned/n_unburned) ≈ 2.8 × 0.90); the burned gas then gives the heat back to the shell within ≈ 0.3 s: the total heat release is m_H2·LHV = 3.4 mg × 120 MJ/kg ≈ 405 J (integral of the heat release rate of the vessel), which lifts the shell by ≈ 405 J / 8.2 J/K ≈ 40–50 K above its heating curve before the flow and the heater bring it back (the 1 m/s case also shows the pressure drop to ≈ 0.9 × the pre-ignition value as the gas cools down to the shell temperature). The boundary between the two outcomes is T_ss = T_ignition, i.e. h·A_out ≈ 1.6 W/K (u ≈ 2.3–2.5 m/s). The heat the shell loses enters the air next to it (the duct carries a passive temperature field: finite volumes on the lattice flow, no buoyancy), so the warm wake of the sphere and, at 1 m/s, the heat pulse of the explosion leave through the outlet face: energy check of the coupling: the sphere's 'heat into the fluid' (the heat its thermal node lost in the step before) and, a residence time later (0.24 m / 1 m/s ≈ 0.24 s, / 6 m/s ≈ 0.04 s), the duct's 'heat flow out of the box' carry the same heat: at 6 m/s both settle at the heater power minus what the shell still stores, → 900 W after ≈ 3τ ≈ 10 s; at 1 m/s 900 W of heating plus the ≈ 405 J of the explosion over ≈ 0.3–1 s on top. The approach temperature of the correlation is the upstream air (20 °C), unaffected by the wake. Channels: vessel temperature, pressure, heat release rate, wall heat flow, mole fractions of H2, O2, H2O, OH; shell temperature; film coefficient, approach speed, heat flow and heat into the fluid of the sphere; heat into the fluid and heat flow out of the box of the duct; wake probe temperature. CFD view: temperature (the warm wake) and speed in the x–z mid-plane behind the sphere, streamlines.",
    );
    // ---------------------------------------------------------------- vessel (Cantera kinetics)
    let vessel = b.add(
        "gas_volume",
        "H2-air vessel",
        330.0,
        0.0,
        &[
            ("v", n(2e-4)),
            ("p0", n(101325.0)),
            ("T0", n(293.15)),
            ("comp", ch(COMP_MODES[1])),
            ("fuel", Value::Text("H2".into())),
            ("phi", n(0.6)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(100.0)),
            ("a_wall", n(0.02)),
            ("T_wall", n(293.15)),
            ("chem", ch(CHEM_VOL[2])),
        ],
    );
    b.add("gas_setup", "GasSetup", 80.0, -100.0, &[("species_out", Value::Text("H2, O2, H2O, OH".into()))]);
    // ---------------------------------------------------------------- shell: heater and heat node
    let heater = b.add("th_heat_source", "Heater", 60.0, 200.0, &[("P", f(FnSpec::Const { v: 900.0 }))]);
    let wall = b.add("th_mass", "Vessel wall", 330.0, 200.0, &[("c", n(8.0)), ("T0", n(293.15))]);
    b.con(vessel, "heat", wall, "node");
    b.con(heater, "node", wall, "node");
    // ---------------------------------------------------------------- 3D flow around the vessel
    let dom = b.add(
        "cfd_domain",
        "Cooling-air duct",
        650.0,
        400.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(64)),
            ("u_inf", Value::Param("u".into())),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("T0", n(293.15)),
            ("frame_px", i(200)),
            ("vol_cells", i(12000)),
            // the heat of the shell warms the air (passive temperature: forced convection, no buoyancy)
            ("passive_t", Value::Bool(true)),
        ],
    );
    b.set_geom(dom, box_asset("Cooling-air duct", [0.0; 3], [0.24, 0.12, 0.12], [0.0; 3]));
    let ball = b.add(
        "cfd_body",
        "Finned sphere",
        330.0,
        400.0,
        &[("source", ch(BODY_SOURCES[1])), ("heat", ch(HEAT_MODES[1])), ("area", n(0.06))],
    );
    b.set_geom(ball, sphere_asset("Finned sphere", [-0.03, 0.0, 0.0], 0.025));
    let probe = b.add("cfd_probe", "Wake probe", 900.0, 400.0, &[("pos", v3(0.06, 0.0, 0.0))]);
    b.con(ball, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    b.con(ball, "heat", wall, "node");
    b.p.cases.cases = vec![Case { name: "1 m/s".into(), active: true }, Case { name: "6 m/s".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "u".into(), unit: "m/s".into(), description: "free-stream speed of the cooling air".into(), values: vec![1.0, 6.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 18.0;
    s.dt = 0.005;
    s.out_dt = 0.05;
    b.p
}

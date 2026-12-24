use crate::prelude::*;

/// Micro gas-turbine generator set: compressor, combustor and turbine on one high-speed shaft that drives a
/// permanent-magnet DC generator into a resistive load.
pub fn build() -> Project {
    let mut b = B::new(
        "Micro gas-turbine genset - spool-up, shaft power balance and electrical output",
        "How does a small gas turbine spool up, where does it settle and what share of the fuel power reaches the load? Watch the spool speed, the compressor and turbine powers, the combustor temperature, the generator winding temperature and the load-bank power.\n\n\
Micro gas-turbine generator set (distributed power, ≈ 35 kW class, no recuperator): ambient air at 15 °C → centrifugal compressor → combustor (methane, equilibrium chemistry, fuel ramped to 6 g/s from 0.5 to 1.5 s) → radial turbine → exhaust duct. Compressor, turbine and a permanent-magnet DC generator (k = 0.04 V·s, R_a = 50 mΩ, α_r = +0.0039 /K, stator reaction wired to GensetFrame via `housing` and copper loss wired via `heat` to GenStator cooled by GenCooling convection at 15 °C) share one high-speed shaft (4·10⁻⁴ kg·m²); the generator feeds an 8 Ω load bank, so its braking torque k·i grows with the speed. A 3 N·m starter turns the spool for 0.8 s.\n\n\
The engine lights, accelerates and settles near 132 500 rpm at a compressor pressure ratio of 3.64 (η_c ≈ 0.76, 0.51 kg/s), turbine inlet temperature ≈ 975 K and turbine efficiency ≈ 0.78 (values at 5 s). Shaft power balance: turbine ≈ 126 kW = compressor ≈ 87 kW + generator ≈ 38 kW (within 1 %); the load receives 38 kW at 552 V and 69 A, an electrical efficiency of ≈ 13 % of the 300 kW fuel energy (simple-cycle microturbines without recuperator: 12–17 %).\n\n\
Limits: a DC generator stands in for the high-speed alternator with its rectifier at 132 500 rpm; the compressor tip speed of about 625 m/s is near the limit of titanium wheels.",
    );
    // ---------------------------------------------------------------- gas path (row 1)
    let amb = b.add("gas_ambient", "Atmosphere", 0.0, 0.0, &[("T", f(FnSpec::Const { v: 288.15 }))]);
    let inlet = b.add("gas_pipe", "InletDuct", 150.0, 0.0, &[("length", n(0.2)), ("T0", n(288.15)), ("d_a", n(0.1)), ("d_b", n(0.1)), ("ncells", i(10)), ("friction", ch("Frictionless"))]);
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        300.0,
        0.0,
        &[("r_tip", n(0.045)), ("area", n(1.2e-3)), ("len", n(0.1)), ("psi0", n(0.3)), ("H", n(0.5)), ("W", n(0.2)), ("eta_max", n(0.78)), ("phi_opt", n(0.5)), ("phi_w", n(0.4))],
    );
    let cmb = b.add(
        "gas_combustor",
        "Combustor",
        450.0,
        0.0,
        &[("v", n(3e-3)), ("T0", n(288.15)), ("fuel_in", Value::Text("CH4".into())), ("fuel_flow", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [1.5, 0.006], [6.0, 0.006]] })), ("chem", ch("Equilibrium (fast chemistry)"))],
    );
    let tur = b.add("gas_turbine", "Turbine", 600.0, 0.0, &[("area", n(1.1e-3)), ("cd", n(1.0)), ("r_tip", n(0.045)), ("eta_max", n(0.82)), ("bsr_opt", n(0.65))]);
    let ex = b.add("gas_pipe", "ExhaustDuct", 750.0, 0.0, &[("length", n(0.3)), ("T0", n(288.15)), ("d_a", n(0.12)), ("d_b", n(0.12)), ("ncells", i(10)), ("friction", ch("Frictionless"))]);
    let out = b.add("gas_ambient", "Stack", 900.0, 0.0, &[("T", f(FnSpec::Const { v: 288.15 }))]);
    b.con(amb, "node", inlet, "a");
    b.con(inlet, "b", comp, "in");
    b.con(comp, "out", cmb, "in");
    b.con(cmb, "out", tur, "in");
    b.con(tur, "out", ex, "a");
    b.con(ex, "b", out, "node");
    b.add("gas_setup", "GasSetup", 0.0, 120.0, &[("T_amb", n(288.15)), ("species_out", Value::Text("O2, CO2".into()))]);
    // ---------------------------------------------------------------- shaft (row 2)
    let spool = b.add("shaft", "Spool", 450.0, 240.0, &[("inertia", n(4e-4))]);
    let starter = b.add("applied_torque", "Starter", 300.0, 240.0, &[("torque", f(FnSpec::Table { pts: vec![[0.0, 3.0], [0.8, 3.0], [0.9, 0.0], [6.0, 0.0]] }))]);
    b.con(comp, "shaft", spool, "shaft");
    b.con(tur, "shaft", spool, "shaft");
    b.con(starter, "shaft", spool, "shaft");
    // ---------------------------------------------------------------- generator, housing, thermal & load (row 3)
    let dyn_gen = b.add(
        "el_dc_motor",
        "Generator",
        450.0,
        360.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.05)),
            ("la", n(5e-5)),
            ("k", n(0.04)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(15.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let frame = b.add("ground", "GensetFrame", 300.0, 360.0, &[]);
    let gen_stator = b.add("th_mass", "GenStator", 300.0, 480.0, &[("c", n(8000.0)), ("T0", n(288.15))]);
    let gen_cool = b.add("th_convection", "GenCooling", 150.0, 480.0, &[("h", n(60.0)), ("area", n(0.35)), ("Tf", fc(288.15))]);
    let load = b.add("el_resistor", "LoadBank", 600.0, 360.0, &[("r", n(8.0))]);
    let gnd = b.add("el_ground", "GND", 750.0, 360.0, &[]);
    b.con(dyn_gen, "shaft", spool, "shaft");
    b.con(dyn_gen, "housing", frame, "frame");
    b.con(dyn_gen, "heat", gen_stator, "node");
    b.con(gen_cool, "surface", gen_stator, "node");
    b.con(dyn_gen, "p", load, "p");
    b.con(load, "n", gnd, "p");
    b.con(dyn_gen, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 5.0;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    b.p
}

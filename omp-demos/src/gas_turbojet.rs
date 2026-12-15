#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Small single-spool turbojet on a thrust stand, started by an electric starter and fuelled with methane.
pub fn build() -> Project {
    let mut b = B::new(
        "Single-spool turbojet on a thrust stand",
        "Micro turbojet (≈ 130 N class, methane): ambient air → inlet duct → centrifugal compressor → combustor (equilibrium chemistry, fuel ramp) → turbine → convergent nozzle → ambient. Compressor and turbine share one Chrono shaft (spool inertia 1.5·10⁻⁴ kg·m²). An electric starter (2 N·m, 0.6 s) spins the spool up, the fuel flow ramps up from 0.5 s to 1.5 s and the engine accelerates on its own to ≈ 110 000 rpm (pressure ratio ≈ 2.9, turbine inlet temperature ≈ 1100 K, thrust ≈ 130 N). The nozzle thrust acts on the engine body on a prismatic rail restrained by a spring to the ground (thrust stand load cell): the spring deflection times its stiffness is the measured thrust. Results: spool speed (rpm), thrust, compressor pressure ratio and mass flow, combustor (turbine inlet) temperature.",
    );
    let amb = b.add("gas_ambient", "Atmosphere", 60.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let inlet = b.add("gas_pipe", "Inlet", 200.0, 200.0, &[("length", n(0.15)), ("T0", n(300.0)), ("d_a", n(0.08)), ("d_b", n(0.08)), ("ncells", i(10)), ("friction", ch("Frictionless"))]);
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        380.0,
        200.0,
        &[("r_tip", n(0.04)), ("area", n(9e-4)), ("len", n(0.1)), ("psi0", n(0.3)), ("H", n(0.5)), ("W", n(0.2)), ("eta_max", n(0.78)), ("phi_opt", n(0.5)), ("phi_w", n(0.4))],
    );
    let cmb = b.add(
        "gas_combustor",
        "Combustor",
        560.0,
        200.0,
        &[("v", n(1.5e-3)), ("T0", n(300.0)), ("fuel_in", Value::Text("CH4".into())), ("fuel_flow", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [1.5, 0.004], [5.0, 0.004]] })), ("chem", ch("Equilibrium (fast chemistry)"))],
    );
    let tur = b.add("gas_turbine", "Turbine", 740.0, 200.0, &[("area", n(7.5e-4)), ("cd", n(1.0)), ("r_tip", n(0.04)), ("eta_max", n(0.82)), ("bsr_opt", n(0.6))]);
    let noz = b.add("gas_nozzle", "Nozzle", 920.0, 200.0, &[("a_t", n(1.45e-3)), ("a_e", n(1.45e-3)), ("cd", n(0.97))]);
    let out = b.add("gas_ambient", "Exhaust", 1080.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let spool = b.add("shaft", "Spool", 470.0, 40.0, &[("inertia", n(1.5e-4))]);
    let starter = b.add("applied_torque", "Starter", 300.0, 40.0, &[("torque", f(FnSpec::Table { pts: vec![[0.0, 2.0], [0.6, 2.0], [0.7, 0.0], [5.0, 0.0]] }))]);
    let eng = b.add("body", "Engine", 920.0, 340.0, &[("mass", n(1.5)), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(eng, box_asset("Engine", [0.0; 3], [0.3, 0.1, 0.1], [0.0; 3]));
    let pr = b.add("prismatic", "Rail", 760.0, 340.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let sp = b.add("tsda", "LoadCell", 760.0, 440.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(-0.1, 0.0, 0.0)), ("k", n(2.0e4)), ("c", n(200.0)), ("l0", n(0.1))]);
    let gnd = b.add("ground", "Stand", 600.0, 340.0, &[]);
    b.con(amb, "node", inlet, "a");
    b.con(inlet, "b", comp, "in");
    b.con(comp, "out", cmb, "in");
    b.con(cmb, "out", tur, "in");
    b.con(tur, "out", noz, "in");
    b.con(noz, "out", out, "node");
    b.con(comp, "shaft", spool, "shaft");
    b.con(tur, "shaft", spool, "shaft");
    b.con(starter, "shaft", spool, "shaft");
    b.con(noz, "mount", eng, "frame");
    b.con(pr, "A", eng, "frame");
    b.con(pr, "B", gnd, "frame");
    b.con(sp, "A", eng, "frame");
    b.con(sp, "B", gnd, "frame");
    b.add("gas_setup", "GasSetup", 60.0, 380.0, &[("T_amb", n(300.0)), ("species_out", Value::Text("O2, CO2, H2O".into()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    b.p
}

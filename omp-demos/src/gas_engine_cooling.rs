#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Engine cooling system: the wall heat of a fired cylinder (gas wall heat interface) through the liner and head metal
/// into a water–glycol loop with a pump and a radiator.
pub fn build() -> Project {
    let mut b = B::new(
        "Engine cooling system - cylinder wall heat, coolant loop and radiator",
        "Automotive engine cooling: a fired single-cylinder SI engine (86 × 86 mm, 0.5 L, CR 10, methane, Wiebe combustion, held at 3000 rpm by a speed-controlled dyno) loses heat to its walls by Woschni convection (multiplier 1.4, calibrated to the coolant heat of production engines). The cylinder's heat interface feeds the liner and head metal (Thermal Mass), which conducts 60 W/K into the coolant jacket; a pump circulates 40 L/min of 50 % water–glycol from the jacket to the radiator and back (Coolant Flows), and the radiator rejects heat to 30 °C air (h·A = 128 W/K). The heat capacities are scaled down so that the warm-up from 27 °C settles within the 2 s run (the heat flows and steady temperatures are those of the full-size parts; real warm-up takes minutes). Result: IMEP 11.0 bar, indicated efficiency 0.39; at steady state the coolant reaches ≈ 91 °C (radiator outlet ≈ 88 °C, liner/head metal ≈ 200 °C) and the radiator rejects ≈ 7.3 kW, the cylinder wall heat, ≈ 21 % of the 35.5 kW fuel energy. Watch the 'wall heat loss' of the cylinder (it pulses with every combustion), the metal, jacket and radiator temperatures and the heat flows of WallToCoolant and RadiatorAir.",
    );
    let fuel = |v: &mut Vec<(&'static str, Value)>| v.extend([("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    // ---------------------------------------------------------------- gas path (row 1)
    let mut pa = vec![];
    fuel(&mut pa);
    let air = b.add("gas_ambient", "IntakeAir", 0.0, 0.0, &pa);
    let mut pr = vec![("length", n(0.35)), ("d_a", n(0.036)), ("d_b", n(0.036)), ("dx", n(0.02))];
    fuel(&mut pr);
    let run = b.add("gas_pipe", "IntakeRunner", 150.0, 0.0, &pr);
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        300.0,
        0.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(3000.0)),
            ("comb", ch("Wiebe (prescribed burn rate)")),
            ("soc", n(-22.0)),
            ("dur", n(50.0)),
            ("ht", ch("Woschni")),
            ("ht_mult", n(1.4)),
            ("p0", n(1.3e5)),
            ("T0", n(900.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let exh = b.add("gas_pipe", "ExhaustPipe", 450.0, 0.0, &[("length", n(0.8)), ("d_a", n(0.032)), ("d_b", n(0.032)), ("dx", n(0.025)), ("p0", n(1.1e5)), ("T0", n(800.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let out = b.add("gas_ambient", "Atmosphere", 600.0, 0.0, &[]);
    b.con(air, "node", run, "a");
    b.con(run, "b", cyl, "intake");
    b.con(cyl, "exhaust", exh, "a");
    b.con(exh, "b", out, "node");
    b.add("gas_setup", "GasSetup", 0.0, 120.0, &[("species_out", Value::Text("O2, CO2".into()))]);
    // ---------------------------------------------------------------- metal and coolant loop (row 2)
    // heat capacities scaled down (time-compressed warm-up): the heat flows and the steady temperatures are those
    // of the full-size parts, the time constants are fractions of a second
    let t0 = 300.0;
    let wall = b.add("th_mass", "LinerAndHead", 300.0, 240.0, &[("c", n(8.0)), ("T0", n(t0))]);
    let cond = b.add("th_conduction", "WallToCoolant", 450.0, 240.0, &[("mode", ch("Thermal conductance")), ("g", n(60.0))]);
    let jacket = b.add("th_mass", "CoolantJacket", 600.0, 240.0, &[("c", n(15.0)), ("T0", n(t0))]);
    let glycol = |v: &mut Vec<(&'static str, Value)>| v.extend([("rho", n(1070.0)), ("cp", n(3300.0))]);
    let mut pp = vec![("q", n(40.0))];
    glycol(&mut pp);
    let pump = b.add("th_flow", "Pump", 750.0, 240.0, &pp);
    let rad = b.add("th_mass", "Radiator", 900.0, 240.0, &[("c", n(15.0)), ("T0", n(t0))]);
    let ret = b.add("th_flow", "ReturnHose", 750.0, 360.0, &[("same_as", Value::Text("Pump".into()))]);
    let air_side = b.add("th_convection", "RadiatorAir", 1050.0, 240.0, &[("h", n(80.0)), ("area", n(1.6)), ("Tf", f(FnSpec::Const { v: 303.15 }))]);
    b.con(cyl, "heat", wall, "node");
    b.con(cond, "a", wall, "node");
    b.con(cond, "b", jacket, "node");
    b.con(pump, "in", jacket, "node");
    b.con(pump, "out", rad, "node");
    b.con(ret, "in", rad, "node");
    b.con(ret, "out", jacket, "node");
    b.con(air_side, "surface", rad, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.0;
    s.dt = 2e-5;
    s.out_dt = 2e-3;
    b.p
}

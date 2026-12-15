#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Single-cylinder four-stroke spark-ignition engine (0.5 L, CR 10) at about 3000 rpm.
pub fn build() -> Project {
    let mut b = B::new(
        "Single-cylinder SI engine - gas exchange, combustion, exhaust noise",
        "Four-stroke spark-ignition single (86 mm bore, 86 mm stroke, 0.5 L, compression ratio 10) on a premixed stoichiometric methane–air charge, burning by a Wiebe law (start 22° before TDC, 50° duration) with Woschni wall heat transfer. Intake: ambient → 0.35 m runner → intake valve. Exhaust: exhaust valve → 0.45 m primary → expansion chamber muffler → 0.7 m tail pipe → ambient, with a microphone 0.5 m from the tail pipe mouth. The crank drives a 0.12 kg·m² flywheel (Chrono shaft) loaded by a constant 46 N·m dynamometer torque; the indicated torque of the cylinder is applied to the shaft in every step. The engine starts at gas-exchange TDC with the flywheel at 3000 rpm; metrics (IMEP, power, peak pressure, indicated efficiency) belong to the last complete cycle, the microphone gives the overall radiated sound level.",
    );
    let air_in = b.add("gas_ambient", "IntakeAir", 60.0, 120.0, &[("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let run = b.add(
        "gas_pipe",
        "IntakeRunner",
        220.0,
        120.0,
        &[("length", n(0.35)), ("d_a", n(0.036)), ("d_b", n(0.036)), ("dx", n(0.02)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0)), ("probes", Value::Text("0.3".into()))],
    );
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        400.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("phase", n(0.0)),
            ("comb", ch("Wiebe (prescribed burn rate)")),
            ("soc", n(-22.0)),
            ("dur", n(50.0)),
            ("ht", ch("Woschni")),
            ("T_wall", n(450.0)),
            ("p0", n(1.3e5)),
            ("T0", n(900.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let pri = b.add(
        "gas_pipe",
        "ExhaustPrimary",
        580.0,
        120.0,
        &[("length", n(0.45)), ("d_a", n(0.032)), ("d_b", n(0.032)), ("dx", n(0.02)), ("p0", n(1.2e5)), ("T0", n(900.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0)), ("probes", Value::Text("0.05".into()))],
    );
    let muf = b.add("gas_muffler", "Muffler", 740.0, 120.0, &[("length", n(0.30)), ("d", n(0.14)), ("T0", n(600.0))]);
    let tail = b.add("gas_pipe", "TailPipe", 900.0, 120.0, &[("length", n(0.7)), ("d_a", n(0.036)), ("d_b", n(0.036)), ("dx", n(0.02)), ("T0", n(450.0)), ("comp", ch("Air (Gas Setup oxidizer)"))]);
    let out = b.add("gas_ambient", "Atmosphere", 1060.0, 120.0, &[]);
    let mic = b.add("gas_mic", "TailMic", 1060.0, 260.0, &[("r", n(0.5))]);
    b.add("gas_setup", "GasSetup", 560.0, 340.0, &[("species_out", Value::Text("O2, CO2, H2O".into()))]);
    // crank, flywheel, dyno
    let fw = b.add("shaft", "Flywheel", 400.0, 380.0, &[("inertia", n(0.12)), ("angle0", n(-2.0 * std::f64::consts::PI)), ("speed0", n(314.16))]);
    let load = b.add("applied_torque", "Dyno", 240.0, 380.0, &[("torque", f(FnSpec::Const { v: -46.0 }))]);
    b.con(air_in, "node", run, "a");
    b.con(run, "b", cyl, "intake");
    b.con(cyl, "exhaust", pri, "a");
    b.con(pri, "b", muf, "in");
    b.con(muf, "out", tail, "a");
    b.con(tail, "b", out, "node");
    b.con(mic, "node", out, "node");
    b.con(cyl, "crank", fw, "shaft");
    b.con(load, "shaft", fw, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.4;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}

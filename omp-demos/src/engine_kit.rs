//! Building blocks of the ECU-controlled spark-ignition engine examples: an intake with a
//! drive-by-wire throttle body and plenum, cylinders with port fuel injectors and spark plugs, an
//! engine control unit, crank shaft with flywheel and dynamometer, exhaust lines.

use crate::prelude::*;

/// Engine geometry and settings.
pub struct Engine {
    pub bore: f64,
    pub stroke: f64,
    pub rod: f64,
    pub cr: f64,
    pub valves: [(f64, f64); 2],
    pub runner: (f64, f64),
    pub primary: (f64, f64),
    pub inj_rate: f64,
    pub fuel: &'static str,
    pub burn_dur: f64,
}

/// Air intake: ambient → filter pipe → throttle body → plenum (with the ECU MAP sensor). Returns
/// (throttle, plenum).
pub fn intake(b: &mut B, x: f32, y: f32, d_throttle: f64, plenum_v: f64) -> (u32, u32) {
    let air = b.add("gas_ambient", "AirIntake", x, y, &[]);
    let pipe = b.add(
        "gas_pipe",
        "AirFilterPipe",
        x + 130.0,
        y,
        &[("length", n(0.3)), ("d_a", n(d_throttle * 1.1)), ("d_b", n(d_throttle * 1.1)), ("dx", n(0.03))],
    );
    let thr = b.add(
        "gas_throttle",
        "Throttle",
        x + 260.0,
        y,
        &[("d", n(d_throttle)), ("control", ch("ECU (cmd interface)")), ("bypass", n(6e-6 * d_throttle / 0.05))],
    );
    let plen = b.add("gas_volume", "Plenum", x + 390.0, y, &[("v", n(plenum_v)), ("p0", n(0.6e5))]);
    b.con(air, "node", pipe, "a");
    b.con(pipe, "b", thr, "a");
    b.con(thr, "b", plen, "a");
    (thr, plen)
}

/// Engine control unit wired to the throttle, the plenum (MAP) and an exhaust node (λ).
pub fn ecu(b: &mut B, x: f32, y: f32, throttle: u32, plenum: u32, pedal: FnSpec, extra: &[(&str, Value)]) -> u32 {
    let mut p: Vec<(&str, Value)> = vec![("pedal", f(pedal))];
    p.extend(extra.iter().cloned());
    let e = b.add("gas_ecu", "ECU", x, y, &p);
    b.con(e, "throttle", throttle, "cmd");
    b.con(e, "map", plenum, "c");
    e
}

/// One cylinder with its intake runner (from `plenum`), port injector, spark plug and exhaust
/// primary; returns (cylinder, primary pipe).
pub fn cylinder(
    b: &mut B,
    eng: &Engine,
    k: usize,
    phase: f64,
    x: f32,
    y: f32,
    plenum: u32,
    ecu: u32,
    crank: Option<u32>,
) -> (u32, u32) {
    let fuel_air = [("comp", ch("Fuel–air mixture")), ("fuel", txt(eng.fuel)), ("phi", n(1.0))];
    let run = b.add(
        "gas_pipe",
        &format!("Runner{k}"),
        x,
        y,
        &[
            ("length", n(eng.runner.0)),
            ("d_a", n(eng.runner.1)),
            ("d_b", n(eng.runner.1)),
            ("dx", n(0.025)),
            ("p0", n(0.6e5)),
        ],
    );
    let inj = b.add(
        "gas_fuel_injector",
        &format!("Injector{k}"),
        x + 20.0,
        y - 95.0,
        &[("species", txt(eng.fuel)), ("rate", n(eng.inj_rate))],
    );
    let mut cp: Vec<(&str, Value)> = vec![
        ("bore", n(eng.bore)),
        ("stroke", n(eng.stroke)),
        ("rod", n(eng.rod)),
        ("cr", n(eng.cr)),
        ("phase", n(phase)),
        ("comb", ch("Spark ignition (spark plug / ECU)")),
        ("burn_dur", n(eng.burn_dur)),
        ("octane", n(120.0)),
        ("friction", ch("Chen–Flynn (FMEP)")),
        ("ht", ch("Woschni")),
        ("T_wall", n(450.0)),
        ("p0", n(0.8e5)),
        ("T0", n(500.0)),
        ("iv_d", n(eng.valves[0].0)),
        ("iv_lift", n(eng.valves[0].1)),
        ("ev_d", n(eng.valves[1].0)),
        ("ev_lift", n(eng.valves[1].1)),
    ];
    cp.extend(fuel_air.iter().cloned());
    let cyl = b.add("gas_cylinder", &format!("Cylinder{k}"), x + 170.0, y, &cp);
    let plug = b.add("gas_spark_plug", &format!("SparkPlug{k}"), x + 250.0, y - 75.0, &[]);
    let prim = b.add(
        "gas_pipe",
        &format!("Primary{k}"),
        x + 330.0,
        y,
        &[
            ("length", n(eng.primary.0)),
            ("d_a", n(eng.primary.1)),
            ("d_b", n(eng.primary.1)),
            ("dx", n(0.025)),
            ("p0", n(1.05e5)),
            ("T0", n(800.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt(eng.fuel)),
            ("phi", n(1.0)),
        ],
    );
    b.con(plenum, "b", run, "a");
    b.con(run, "b", cyl, "intake");
    b.con(inj, "node", run, "b");
    b.con(inj, "cyl", cyl, "inj");
    b.con(ecu, "injection", inj, "ecu");
    b.con(plug, "cyl", cyl, "spark");
    b.con(ecu, "ignition", plug, "ecu");
    b.con(cyl, "exhaust", prim, "a");
    if let Some(s) = crank {
        b.con(cyl, "crank", s, "shaft");
    }
    (cyl, prim)
}

/// Flywheel (Chrono shaft) with a dynamometer torque; returns the shaft.
pub fn flywheel(b: &mut B, x: f32, y: f32, inertia: f64, rpm0: f64, load: FnSpec) -> u32 {
    let shaft = b.add(
        "shaft",
        "Flywheel",
        x,
        y,
        &[
            ("inertia", n(inertia)),
            ("angle0", n(-2.0 * std::f64::consts::PI)),
            ("speed0", n(rpm0 * std::f64::consts::PI / 30.0)),
        ],
    );
    let dyno = b.add("applied_torque", "Dyno", x - 180.0, y, &[("torque", f(load))]);
    b.con(dyno, "shaft", shaft, "shaft");
    shaft
}

/// Exhaust line from the collector node of the primaries: downpipe (λ sensor) → muffler →
/// tail pipe → atmosphere, with a microphone. Returns the microphone.
pub fn exhaust(b: &mut B, tag: &str, x: f32, y: f32, primaries: &[u32], ecu: Option<u32>, d: f64, fuel: &str) -> u32 {
    let hot =
        |t: f64| vec![("T0", n(t)), ("comp", ch("Burned fuel–air mixture")), ("fuel", txt(fuel)), ("phi", n(1.0))];
    let mut dp = vec![("length", n(0.5)), ("d_a", n(d)), ("d_b", n(d)), ("dx", n(0.025)), ("p0", n(1.05e5))];
    dp.extend(hot(800.0));
    let down = b.add("gas_pipe", &format!("Downpipe{tag}"), x, y, &dp);
    for p in primaries {
        b.con(*p, "b", down, "a");
    }
    if let Some(e) = ecu {
        b.con(e, "lambda", down, "a");
    }
    let muf = b.add(
        "gas_muffler",
        &format!("Muffler{tag}"),
        x + 150.0,
        y,
        &[("length", n(0.4)), ("d", n(3.6 * d)), ("T0", n(650.0))],
    );
    let mut tp = vec![("length", n(0.7)), ("d_a", n(d)), ("d_b", n(d)), ("dx", n(0.025))];
    tp.extend(hot(500.0));
    let tail = b.add("gas_pipe", &format!("TailPipe{tag}"), x + 300.0, y, &tp);
    let amb = b.add("gas_ambient", &format!("Atmosphere{tag}"), x + 450.0, y, &[]);
    let mic = b.add(
        "gas_mic",
        &format!("Mic{tag}"),
        x + 450.0,
        y + 120.0,
        &[("r", n(0.5)), ("half_space", Value::Bool(true))],
    );
    b.con(down, "b", muf, "in");
    b.con(muf, "out", tail, "a");
    b.con(tail, "b", amb, "node");
    b.con(mic, "node", amb, "node");
    mic
}

/// Gas Setup and study settings of the engine examples.
pub fn finish(b: &mut B, t_end: f64, out_dt: f64) {
    b.add("gas_setup", "GasSetup", 60.0, 900.0, &[("species_out", txt("O2, CO2, H2O, CO"))]);
    let s = &mut b.p.study;
    s.kind = omp_core::model::StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = t_end;
    s.dt = 2e-5;
    s.out_dt = out_dt;
}

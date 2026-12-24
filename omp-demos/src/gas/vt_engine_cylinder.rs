use crate::prelude::*;

/// Single-cylinder four-stroke SI engine of the gas-exchange demo with the valve lifts simulated by finger-follower cam
/// valvetrains instead of the prescribed valve lift profiles.
pub fn build() -> Project {
    let mut b = B::new(
        "Single-cylinder SI engine with simulated valvetrain (cam-driven valve lift)",
        "What do the valves really do when a cam drives them through a finger follower, and what does the engine make of it? Results at 3000 rpm: peak valve lifts 8.99 and 8.45 mm, no bounce, seating below 0.1 m/s, IMEP 10.5 bar, peak cylinder pressure 62.8 bar at 11.6° after firing TDC. The single-cylinder spark-ignition engine of the gas exchange example (86 mm bore and stroke, compression ratio 10, methane–air, Wiebe burn, 3000 rpm) with the valves driven by two finger-follower valvetrains (rocker ratio 1.5, roller) on a camshaft at half the crank speed (Chrono shaft of the flywheel, ratio 0.5): the valve lift that sets the flow area of the cylinder is the simulated lift of the valve, with the cam profile, the tappet and valve inertia, the lash and the spring. \
         Intake cam: polydyne, 6.06 mm cam lift (9.0 mm valve lift at 0.1 mm lash), nose at 232.5° cam angle with 57.5° flanks, i.e. the valve opens 10° before gas-exchange TDC and closes about 40° after BDC (cycle angle 350° and −140°, the defaults of the cylinder). Exhaust cam: 5.7 mm cam lift (8.45 mm valve lift), nose at 125°, 60° flanks: opens 50° before BDC, closes 10° after gas-exchange TDC. The spring valves do not float at this speed (kinematic float speed of the valve metric well above the 1500 cam rpm at which the cam turns): the valve lift channels equal the kinematic lift (peak 9.0 and 8.45 mm), 0 bounces, seating velocities below 0.3 m/s, and the cam torque reaction appears on the flywheel as the small valvetrain friction-free spring work per cycle (a net torque near zero on average, with a ripple at the lobes). \
         Analytic check: opening angles follow from the cam angle φ = 0.5·θ: the nominal lobe of the intake valve spans φ = 175° to 290° (cycle angle −370° to −140°) and that of the exhaust valve φ = 65° to 185° (cycle angle 130° to 370°); the measurable lift starts about 10° of cam angle later and ends about 10° earlier because of the clearance ramps and the lash (intake valve lift of 8.5 mm at φ = 225°, peak 8.99 mm at 232.5°, back on the seat at φ ≈ 280°); the gas metrics (IMEP, power, peak pressure) equal those of the example with sinusoidal valve lift profiles within a few percent, because the valve timing is the same.",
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
    let mic = b.add("gas_mic", "TailMic", 1060.0, 260.0, &[("r", n(0.5)), ("half_space", Value::Bool(true))]);
    b.add("gas_setup", "GasSetup", 560.0, 340.0, &[("species_out", Value::Text("O2, CO2, H2O".into()))]);
    // crank, flywheel, dyno
    let fw = b.add("shaft", "Flywheel", 400.0, 380.0, &[("inertia", n(0.12)), ("angle0", n(-2.0 * std::f64::consts::PI)), ("speed0", n(314.16))]);
    let load = b.add("applied_torque", "Dyno", 240.0, 380.0, &[("torque", f(FnSpec::Const { v: -46.0 }))]);
    // valvetrains: cam -> finger follower -> valve (+ spring), cam on the flywheel shaft at half speed
    let cam_params = |lift: f64, nose: f64, flank: f64| -> Vec<(&'static str, Value)> {
        vec![
            ("profile", ch("Polydyne (high speed)")),
            ("lift", n(lift)),
            ("nose", n(nose)),
            ("dur_open", n(flank)),
            ("dur_close", n(flank)),
            ("ramp_h", n(0.08)),
            ("ramp_dur", n(14.0)),
            ("nose_k", n(4.0)),
            ("base_r", n(20.0)),
            ("speed_drive", ch("Shaft interface (Chrono shaft)")),
            ("ratio", n(0.5)),
        ]
    };
    let icam = b.add("vt_cam", "IntakeCam", 60.0, 560.0, &cam_params(6.06, 232.5, 57.5));
    let ecam = b.add("vt_cam", "ExhaustCam", 60.0, 760.0, &cam_params(5.7, 125.0, 60.0));
    let finger = |b: &mut B, name: &str, y: f32| {
        b.add("vt_rocker", name, 260.0, y, &[("l_in", n(20.0)), ("l_out", n(30.0)), ("inertia", n(25.0)), ("k_in", n(1.0e6)), ("k_arm", n(3.0e5)), ("zeta", n(0.02)), ("return_force", n(8.0)), ("face", ch("Roller")), ("r_roller", n(10.0))])
    };
    let itap = finger(&mut b, "IntakeFinger", 560.0);
    let etap = finger(&mut b, "ExhaustFinger", 760.0);
    let ivalve = b.add("vt_valve", "IntakeValve", 480.0, 560.0, &[("mass", n(45.0)), ("diameter", n(32.0)), ("k_tip", n(3.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.10)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))]);
    let evalve = b.add("vt_valve", "ExhaustValve", 480.0, 760.0, &[("mass", n(42.0)), ("diameter", n(28.0)), ("k_tip", n(3.0e5)), ("zeta", n(0.05)), ("tip_lash", n(0.10)), ("k_seat", n(5.0e5)), ("seat_zeta", n(0.4))]);
    let ispr = b.add("vt_spring", "IntakeSpring", 480.0, 680.0, &[("preload", n(150.0)), ("rate", n(25.0)), ("damping", n(1.5)), ("mass", n(20.0))]);
    let espr = b.add("vt_spring", "ExhaustSpring", 480.0, 880.0, &[("preload", n(160.0)), ("rate", n(28.0)), ("damping", n(1.5)), ("mass", n(20.0))]);
    b.con(air_in, "node", run, "a");
    b.con(run, "b", cyl, "intake");
    b.con(cyl, "exhaust", pri, "a");
    b.con(pri, "b", muf, "in");
    b.con(muf, "out", tail, "a");
    b.con(tail, "b", out, "node");
    b.con(mic, "node", out, "node");
    b.con(cyl, "crank", fw, "shaft");
    b.con(load, "shaft", fw, "shaft");
    b.con(icam, "shaft", fw, "shaft");
    b.con(ecam, "shaft", fw, "shaft");
    b.con(icam, "follower", itap, "in");
    b.con(itap, "out", ivalve, "in");
    b.con(ispr, "valve", ivalve, "spring");
    b.con(ivalve, "lift", cyl, "intake_valve");
    b.con(ecam, "follower", etap, "in");
    b.con(etap, "out", evalve, "in");
    b.con(espr, "valve", evalve, "spring");
    b.con(evalve, "lift", cyl, "exhaust_valve");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.4;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}

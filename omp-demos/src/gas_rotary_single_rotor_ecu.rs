#![allow(unused_imports)]
use super::engine_kit::{self as ek};
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Single-rotor Wankel engine with every interface of the rotor wired: intake from an ECU-controlled throttle and plenum, port fuel injector, spark plug, exhaust with a lambda sensor,
/// the eccentric shaft held at 3000 rpm by a speed motor, and a thermal node on the heat interface. Swept volume per chamber V_d = 3 sqrt(3) e R B = 654.7 cm^3 (e = 15 mm, R = 105 mm, B = 80 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Single-rotor Wankel engine - ECU fueling and ignition, eccentric shaft, wall heat node and lambda sensor",
        concat!(
            "One 654.7 cm^3 rotor (epitrochoid, e = 15 mm, R = 105 mm, B = 80 mm, compression ratio 10, side intake and exhaust ports, dual-spark burn driven by a spark plug) breathes through a drive-by-wire throttle, a plenum with the ECU pressure sensor and a 0.3 m runner with a port fuel injector. ",
            "The ECU commands the throttle, the injector and the spark plug; a lambda sensor sits in the downpipe. The eccentric shaft is held at 3000 rpm by a speed motor, so the motor torque is the load of the rotor; the 'heat' interface hands the chamber wall heat to a 500 J/K housing node.\n",
            "Open-loop fueling at phi = 1 from the ECU speed-density map with a volumetric efficiency of about 0.6 (the rotor traps less than the piston-engine default of the ECU); with the default peripheral ports (wide overlap) the same map gives a rich charge (phi 1.5 to 2.9, outside the ignition limits of the model) and 3 of every 5 cycles misfire, so the side ports are used. ",
            "Run (0.4 s, 20 revolutions): every chamber cycle fires from the start (no misfires), the charge equivalence ratio is 0.97 to 1.0, the exhaust lambda sensor reads about 1.01, the ECU injects about 26 mg per cycle, and the last cycle has IMEP about 6.1 bar, i.e. an indicated work of about 398 J per chamber cycle and 19.9 kW at 3000 rpm.\n",
            "Checks: the indicated work per chamber cycle is IMEP x V_d (V_d = 3 sqrt(3) e R B); the indicated power of the three chambers is the mean indicated torque times the shaft speed; the motor holds the speed against the net torque (indicated minus friction); ",
            "the heat the housing node gains is the integral of the rotor's wall heat loss; the ECU fuel per cycle scales with the commanded equivalence ratio, and so does the fuel energy of the charge.",
        ),
    );
    let eng_fuel = "CH4";
    let (thr, plen) = ek::intake(&mut b, 60.0, 300.0, 0.05, 1.5e-3);
    let ecu = ek::ecu(
        &mut b,
        520.0,
        80.0,
        thr,
        plen,
        FnSpec::Const { v: 100.0 },
        &[
            ("adv_mode", ch("Constant")),
            ("advance", n(22.0)),
            ("phi_target", n(1.0)),
            ("closed_loop", Value::Bool(false)),
            ("dfco", Value::Bool(false)),
            // volumetric efficiency of the rotor with side ports as seen from the plenum (the default table is that of a piston engine)
            ("ve", f(FnSpec::Table { pts: vec![[800.0, 0.627], [1300.0, 0.627], [2000.0, 0.561], [4000.0, 0.607], [6500.0, 0.574]] })),
        ],
    );
    let run = b.add("gas_pipe", "Runner1", 560.0, 300.0, &[("length", n(0.3)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("dx", n(0.025)), ("p0", n(0.6e5))]);
    let inj = b.add("gas_fuel_injector", "Injector1", 580.0, 205.0, &[("species", txt(eng_fuel)), ("rate", n(8e-3)), ("film_x", n(0.0))]);
    let rot = b.add(
        "gas_rotary_rotor",
        "Rotor1",
        730.0,
        300.0,
        &[
            ("e", n(0.015)),
            ("r_gen", n(0.105)),
            ("width", n(0.080)),
            ("rc", n(10.0)),
            ("port_type", ch("Side (Street)")),
            ("comb", ch("Spark ignition (spark plug / ECU)")),
            ("burn_dur", n(68.0)),
            ("ht", ch("Woschni")),
            ("p0", n(0.8e5)),
            ("T0", n(420.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", txt(eng_fuel)),
            ("phi", n(1.0)),
        ],
    );
    let plug = b.add("gas_spark_plug", "SparkPlug1", 800.0, 225.0, &[]);
    let prim = b.add(
        "gas_pipe",
        "Primary1",
        900.0,
        300.0,
        &[("length", n(0.5)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("dx", n(0.025)), ("p0", n(1.05e5)), ("T0", n(800.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", txt(eng_fuel)), ("phi", n(1.0))],
    );
    b.con(plen, "b", run, "a");
    b.con(run, "b", rot, "intake");
    b.con(inj, "node", run, "b");
    b.con(inj, "cyl", rot, "inj");
    b.con(ecu, "injection", inj, "ecu");
    b.con(plug, "cyl", rot, "spark");
    b.con(ecu, "ignition", plug, "ecu");
    b.con(rot, "exhaust", prim, "a");
    ek::exhaust(&mut b, "", 1050.0, 300.0, &[prim], Some(ecu), 0.04, eng_fuel);

    // eccentric shaft at 3000 rpm and the housing node
    let w = 3000.0 * std::f64::consts::PI / 30.0;
    let eshaft = b.add("shaft", "Eshaft", 730.0, 440.0, &[("inertia", n(0.05)), ("angle0", n(0.0)), ("speed0", n(w))]);
    let dyno = b.add("motor_speed", "Dyno", 600.0, 440.0, &[("speed", fc(w))]);
    b.con(rot, "shaft", eshaft, "shaft");
    b.con(dyno, "out", eshaft, "shaft");
    let housing = b.add("th_mass", "Housing", 830.0, 440.0, &[("c", n(500.0)), ("T0", n(300.0))]);
    b.con(rot, "heat", housing, "node");
    ek::finish(&mut b, 0.4, 2e-4);
    b.p
}

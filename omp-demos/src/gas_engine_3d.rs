#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Single-cylinder engine as a 3D slider-crank (crank, rod, piston, block on elastic mounts) driven by the gas force.
pub fn build() -> Project {
    let mut b = B::new(
        "Engine slider-crank in 3D - gas force on a Chrono piston",
        "Single-cylinder four-stroke engine (86 × 86 mm, compression ratio 10, Wiebe combustion, premixed methane–air) whose slider-crank is built from Chrono bodies: crank (r = 43 mm), connecting rod (145 mm) and piston on a prismatic guide, all carried by an engine block (50 kg) on elastic mounts (bushing, 6 Hz bounce). The gas network of the cylinder reads the piston position from the Chrono body (volume, dV/dt), applies the gas force to the piston and its reaction to the block through the 'piston' and 'block' interfaces; the crank is coupled to a 0.15 kg·m² flywheel (Chrono shaft with a 46 N·m dynamometer load) whose angle times the gas exchange and combustion. Compare the cylinder pressure with the single-cylinder example (0D crank kinematics); the block rocks and bounces on its mounts under the gas force and the reciprocating inertia of the piston and rod (block displacement channels).",
    );
    let r = 0.043;
    let l = 0.145;
    let w = 314.159;
    // gas side
    let air = b.add("gas_ambient", "IntakeAir", 60.0, 100.0, &[("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let run = b.add("gas_pipe", "IntakeRunner", 200.0, 100.0, &[("length", n(0.35)), ("d_a", n(0.036)), ("d_b", n(0.036)), ("dx", n(0.02)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        360.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(2.0 * r)),
            ("rod", n(l)),
            ("cr", n(10.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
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
    let pri = b.add("gas_pipe", "ExhaustPipe", 520.0, 100.0, &[("length", n(0.8)), ("d_a", n(0.034)), ("d_b", n(0.034)), ("dx", n(0.02)), ("p0", n(1.2e5)), ("T0", n(900.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let out = b.add("gas_ambient", "Atmosphere", 680.0, 100.0, &[]);
    b.add("gas_setup", "GasSetup", 520.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    b.con(air, "node", run, "a");
    b.con(run, "b", cyl, "intake");
    b.con(cyl, "exhaust", pri, "a");
    b.con(pri, "b", out, "node");
    // Chrono: crank on the block, flywheel on a shaft, dyno load
    let gnd = b.add("ground", "Foundation", 100.0, 640.0, &[]);
    let block = b.add("body", "Block", 360.0, 640.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(50.0)), ("pos", v3(0.0, 0.0, 0.10))]);
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.16, 0.10, 0.25], [0.0; 3]));
    let crank = b.add(
        "body",
        "Crank",
        560.0,
        640.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.9)), ("pos", v3(0.0, 0.0, 0.5 * r)), ("angvel", v3(0.0, w, 0.0))],
    );
    b.set_geom(crank, box_asset("Crank", [0.0; 3], [0.02, 0.04, r], [0.0; 3]));
    let rod = b.add(
        "body",
        "Rod",
        760.0,
        640.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.6)), ("pos", v3(0.0, 0.0, r + 0.5 * l)), ("vel", v3(0.5 * r * w, 0.0, 0.0)), ("angvel", v3(0.0, -r * w / l, 0.0))],
    );
    b.set_geom(rod, box_asset("Rod", [0.0; 3], [0.02, 0.02, l], [0.0; 3]));
    let piston = b.add("body", "Piston", 960.0, 640.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.45)), ("pos", v3(0.0, 0.0, r + l))]);
    b.set_geom(piston, box_asset("Piston", [0.0; 3], [0.086, 0.086, 0.045], [0.0; 3]));
    let main = b.add("revolute", "MainBearing", 460.0, 760.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let pin = b.add("spherical", "CrankPin", 660.0, 760.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, r))]);
    let wrist = b.add("spherical", "WristPin", 860.0, 760.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, r + l))]);
    let bore = b.add("prismatic", "CylinderBore", 960.0, 760.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, r + l)), ("axis", v3(0.0, 0.0, 1.0))]);
    let mount = b.add(
        "bushing",
        "EngineMounts",
        230.0,
        760.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.10)), ("kt", v3(6e4, 6e4, 6e4)), ("ct", v3(900.0, 900.0, 900.0)), ("kr", v3(3e4, 3e4, 3e4)), ("cr", v3(200.0, 200.0, 200.0))],
    );
    b.con(main, "A", crank, "frame");
    b.con(main, "B", block, "frame");
    b.con(pin, "A", crank, "frame");
    b.con(pin, "B", rod, "frame");
    b.con(wrist, "A", rod, "frame");
    b.con(wrist, "B", piston, "frame");
    b.con(bore, "A", piston, "frame");
    b.con(bore, "B", block, "frame");
    b.con(mount, "A", block, "frame");
    b.con(mount, "B", gnd, "frame");
    b.con(cyl, "piston", piston, "frame");
    b.con(cyl, "housing", block, "frame");
    let fw = b.add("shaft", "Flywheel", 360.0, 380.0, &[("inertia", n(0.15)), ("angle0", n(-2.0 * std::f64::consts::PI)), ("speed0", n(w))]);
    let sb = b.add("shaft_body", "ShaftToCrank", 560.0, 460.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    let load = b.add("applied_torque", "Dyno", 200.0, 380.0, &[("torque", f(FnSpec::Const { v: -46.0 }))]);
    b.con(sb, "shaft", fw, "shaft");
    b.con(sb, "body", crank, "frame");
    b.con(load, "shaft", fw, "shaft");
    b.con(cyl, "crank", fw, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.3;
    s.dt = 2e-5;
    s.out_dt = 2e-4;
    b.p
}

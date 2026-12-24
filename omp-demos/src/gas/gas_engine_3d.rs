use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Crank throw with two webs, half-disc counterweights, the crank pin and the main journals (axis y). The origin is
/// halfway between the shaft axis (z = -r/2) and the pin (z = r/2).
fn crank_asset(r: f64) -> GeometryAsset {
    let (axis, pin) = (-0.5 * r, 0.5 * r);
    let ycyl = |y0: f64, y1: f64, z: f64, radius: f64| GeomOp::Cylinder { a: pv3([0.0, y0, z]), b: pv3([0.0, y1, z]), radius: pnum(radius) };
    let bar = |y: f64| GeomOp::Box { center: pv3([0.0, y, 0.0]), size: pv3([0.04, 0.01, r]), rot_deg: pv3([0.0; 3]) };
    let upper = GeomOp::Box { center: pv3([0.0, 0.0, axis + 0.03]), size: pv3([0.12, 0.06, 0.06]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Crank",
        vec![
            ("Counterweight front", Union, ycyl(0.011, 0.021, axis, 0.05)),
            ("Counterweight rear", Union, ycyl(-0.021, -0.011, axis, 0.05)),
            ("Counterweight half", Subtract, upper),
            ("Web front", Union, bar(0.016)),
            ("Web rear", Union, bar(-0.016)),
            ("Pin boss front", Union, ycyl(0.011, 0.021, pin, 0.022)),
            ("Pin boss rear", Union, ycyl(-0.021, -0.011, pin, 0.022)),
            ("Hub front", Union, ycyl(0.011, 0.021, axis, 0.024)),
            ("Hub rear", Union, ycyl(-0.021, -0.011, axis, 0.024)),
            ("Crank pin", Union, ycyl(-0.012, 0.012, pin, 0.014)),
            ("Main journal front", Union, ycyl(-0.065, -0.02, axis, 0.018)),
            ("Main journal rear", Union, ycyl(0.02, 0.066, axis, 0.018)),
        ],
    )
}

/// Trunk piston of 86 mm bore with three ring grooves, open at the rod side. The origin is on the pin axis (y).
fn piston_asset() -> GeometryAsset {
    let zcyl = |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let mut shapes = vec![("Skirt and crown", Union, zcyl(-0.0225, 0.0225, 0.0429)), ("Inside", Subtract, zcyl(-0.03, 0.0185, 0.036))];
    for (name, z) in [("Oil ring groove", 0.003), ("Second ring groove", 0.01), ("Top ring groove", 0.016)] {
        shapes.push((name, Subtract, GeomOp::Torus { center: pv3([0.0, 0.0, z]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.0429), minor: pnum(0.0013) }));
    }
    shapes.push(("Wrist pin", Union, GeomOp::Cylinder { a: pv3([0.0, -0.04, 0.0]), b: pv3([0.0, 0.04, 0.0]), radius: pnum(0.0098) }));
    cad_csg("Piston", shapes)
}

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
    // mass properties of the four bodies: solid boxes about their centres (block 160 x 100 x 250 mm, crank
    // 20 x 40 x 43 mm, rod 20 x 20 x 145 mm, piston 86 x 86 x 45 mm); the drawn shapes do not set them
    let given = |mass: f64, size: [f64; 3], pos: [f64; 3]| {
        let j = |p: f64, q: f64| mass / 12.0 * (p * p + q * q);
        [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(mass)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(j(size[1], size[2]), j(size[0], size[2]), j(size[0], size[1]))),
            ("pos", v3(pos[0], pos[1], pos[2])),
        ]
    };
    // engine block cut open on the -y side, to show the crank drive
    let block = b.add("body", "Block", 360.0, 640.0, &given(50.0, [0.16, 0.10, 0.25], [0.0, 0.0, 0.10]));
    import_step(&mut b, block, "engine_block_half");
    let mut crank_params = given(0.9, [0.02, 0.04, r], [0.0, 0.0, 0.5 * r]).to_vec();
    crank_params.push(("angvel", v3(0.0, w, 0.0)));
    let crank = b.add("body", "Crank", 560.0, 640.0, &crank_params);
    b.set_geom(crank, crank_asset(r));
    let mut rod_params = given(0.6, [0.02, 0.02, l], [0.0, 0.0, r + 0.5 * l]).to_vec();
    rod_params.push(("vel", v3(0.5 * r * w, 0.0, 0.0)));
    rod_params.push(("angvel", v3(0.0, -r * w / l, 0.0)));
    let rod = b.add("body", "Rod", 760.0, 640.0, &rod_params);
    import_step(&mut b, rod, "connecting_rod_145");
    let piston = b.add("body", "Piston", 960.0, 640.0, &given(0.45, [0.086, 0.086, 0.045], [0.0, 0.0, r + l]));
    b.set_geom(piston, piston_asset());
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

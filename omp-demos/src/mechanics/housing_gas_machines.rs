use crate::prelude::*;

/// Cylinder between `a` and `b`.
fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Box of the given center and size, turned by `deg` about z.
fn block(center: [f64; 3], size: [f64; 3], deg: f64) -> GeomOp {
    GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0, 0.0, deg]) }
}

// The three frames are all at the origin and turn about the shaft axis z there, so each casing is drawn at its
// own height: the engine cylinder above, the turbine in the middle, the rotary housing (part `rotary_engine_housing`) below.

/// Air-cooled engine cylinder on its crankcase, the bore along x and the crank axis z.
fn engine_asset() -> GeometryAsset {
    let z = 0.45;
    let along_x = |x0: f64, x1: f64, r: f64| rod([x0, 0.0, z], [x1, 0.0, z], r);
    let mut shapes = vec![
        ("Crankcase", rod([0.0, 0.0, z - 0.06], [0.0, 0.0, z + 0.06], 0.09)),
        ("Main bearing cap", rod([0.0, 0.0, z - 0.08], [0.0, 0.0, z + 0.08], 0.032)),
        ("Barrel", along_x(0.07, 0.25, 0.055)),
        ("Cylinder head", block([0.275, 0.0, z], [0.055, 0.15, 0.15], 0.0)),
        ("Intake stub", rod([0.275, 0.06, z], [0.275, 0.12, z], 0.022)),
        ("Exhaust stub", rod([0.275, -0.12, z], [0.275, -0.06, z], 0.022)),
        ("Spark plug", along_x(0.3, 0.335, 0.01)),
    ];
    let fins = ["Fin 1", "Fin 2", "Fin 3", "Fin 4", "Fin 5", "Fin 6"];
    for (k, fin) in fins.into_iter().enumerate() {
        let x = 0.11 + 0.023 * k as f64;
        shapes.push((fin, along_x(x, x + 0.007, 0.08)));
    }
    cad_union("FrameCyl", shapes)
}

/// Reaction of gas machines on their housing: a turbine driving a flywheel, a motored reciprocating cylinder and a motored
/// rotary engine rotor, each with its housing interface on a free body. Angular momentum about the shaft axis is conserved.
pub fn build() -> Project {
    let mut b = B::new(
        "Gas machines on a free housing - momentum of the reaction (turbine, engine cylinder, rotary rotor)",
        "Three independent lanes, no gravity, no joints. The gas torque on the shaft acts between the shaft and the housing body, so the reaction turns the free frame instead of loading the ground. \
Lane 1: a radial turbine (nozzle area 1 cm², tip radius 45 mm, peak efficiency 0.8) expands air from a 4 bar, 400 K supply to the 1 bar ambient and accelerates a 0.01 kg·m² flywheel that starts at 2000 rad/s (185 rad/s² at the start); the frame is 0.1 kg·m² and counter-rotates. \
Lane 2: a motored (no combustion, adiabatic) 86 × 86 mm cylinder with compression ratio 10 on a crank with a 0.5 kg·m² flywheel at 1500 rpm, started at bottom dead centre of the compression stroke (crank offset 540°); the valves are shut (the intake and exhaust are wired to ambient reservoirs), so the gas is compressed from 1 bar to 24.2 bar at top dead centre and expanded again: the torque pulses (peak 164 N·m) swing a 0.5 kg·m² frame up to +2.0 rad/s and the adiabatic cycle does no net work, so the frame is back at zero (1e-4 rad/s) after the 720° of the 0.08 s run while the flywheel dips by 2.0 rad/s and recovers. \
Lane 3: a motored Wankel rotor (3 chambers, 654 cm³ per face, ports open to the ambient reservoirs wired to the intake and exhaust) on an e-shaft with a 0.5 kg·m² flywheel at 3000 rpm that pumps the ports and slows slightly. \
Check, for every lane: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every instant (the frame carries the opposite momentum). After 0.08 s the turbine flywheel gained 14.8 rad/s and the turbine frame turns at −J_f·Δω/J_b = −1.48 rad/s; the rotor flywheel lost 3.87 rad/s and its frame turns at +3.87 rad/s. The housings are drawn one above the other: engine cylinder, turbine casing, rotor housing with its front plate off.",
    );
    b.add(
        "gas_setup",
        "GasSetup",
        0.0,
        0.0,
        &[("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")), ("chem_tmin", n(800.0))],
    );
    // lane 1: turbine
    let sup = b.add("gas_ambient", "Supply", 40.0, 120.0, &[("p", fc(4e5)), ("T", fc(400.0))]);
    let tur = b.add("gas_turbine", "Turbine", 240.0, 120.0, &[("area", n(1e-4)), ("housing_axis", v3(0.0, 0.0, 1.0))]);
    let exh = b.add("gas_ambient", "Exhaust", 440.0, 120.0, &[]);
    let w1 = b.add("shaft", "FlyTurbine", 240.0, 260.0, &[("inertia", n(0.01)), ("speed0", n(2000.0))]);
    let f1 = reaction_frame(&mut b, "FrameTurbine", 240.0, 0.0, 2.0, 0.1);
    frame_only(&mut b, f1);
    import_step(&mut b, f1, "volute_casing");
    b.con(sup, "node", tur, "in");
    b.con(tur, "out", exh, "node");
    b.con(tur, "shaft", w1, "shaft");
    b.con(tur, "housing", f1, "frame");
    // lane 2: motored cylinder
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        240.0,
        480.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(1500.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("T_wall", n(300.0)),
            ("p0", n(1e5)),
            ("T0", n(300.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("phase", n(540.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let w2 = b.add("shaft", "FlyCyl", 240.0, 620.0, &[("inertia", n(0.5)), ("speed0", n(157.08))]);
    let f2 = reaction_frame(&mut b, "FrameCyl", 240.0, 360.0, 5.0, 0.5);
    let cyl_in = b.add("gas_ambient", "CylIntakeAmbient", 40.0, 440.0, &[]);
    let cyl_ex = b.add("gas_ambient", "CylExhaustAmbient", 440.0, 440.0, &[]);
    frame_only(&mut b, f2);
    b.set_geom(f2, engine_asset());
    b.con(cyl_in, "node", cyl, "intake");
    b.con(cyl, "exhaust", cyl_ex, "node");
    b.con(cyl, "crank", w2, "shaft");
    b.con(cyl, "housing", f2, "frame");
    // lane 3: motored rotary rotor
    let rot = b.add(
        "gas_rotary_rotor",
        "Rotor",
        240.0,
        840.0,
        &[("comb", ch("Motored (no combustion)")), ("ht", ch("Adiabatic")), ("housing_axis", v3(0.0, 0.0, 1.0))],
    );
    let w3 = b.add("shaft", "FlyRotor", 240.0, 980.0, &[("inertia", n(0.5)), ("speed0", n(314.16))]);
    let f3 = reaction_frame(&mut b, "FrameRotor", 240.0, 720.0, 5.0, 0.5);
    let rot_in = b.add("gas_ambient", "RotorIntakeAmbient", 40.0, 800.0, &[]);
    let rot_ex = b.add("gas_ambient", "RotorExhaustAmbient", 440.0, 800.0, &[]);
    frame_only(&mut b, f3);
    import_step(&mut b, f3, "rotary_engine_housing");
    b.con(rot_in, "node", rot, "intake");
    b.con(rot, "exhaust", rot_ex, "node");
    b.con(rot, "shaft", w3, "shaft");
    b.con(rot, "housing", f3, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.08;
    s.dt = 5e-5;
    s.out_dt = 1e-3;
    b.p
}

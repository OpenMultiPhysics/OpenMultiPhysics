use crate::prelude::*;

type Shapes = Vec<(String, GeomOp)>;

fn block(shapes: &mut Shapes, name: &str, lo: [f64; 3], hi: [f64; 3]) {
    let center = pv3([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]);
    let size = pv3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
    shapes.push((name.into(), GeomOp::Box { center, size, rot_deg: pv3([0.0; 3]) }));
}

fn rod(shapes: &mut Shapes, name: &str, a: [f64; 3], b: [f64; 3], r: f64) {
    shapes.push((name.into(), GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }));
}

/// Tube along the points `pts`, with rounded bends.
fn tube(shapes: &mut Shapes, name: &str, pts: &[[f64; 3]], r: f64) {
    for (k, w) in pts.windows(2).enumerate() {
        rod(shapes, &format!("{name} run {}", k + 1), w[0], w[1], r);
        if k > 0 {
            shapes.push((format!("{name} bend {k}"), GeomOp::Sphere { center: pv3(w[0]), radius: pnum(r) }));
        }
    }
}

fn union_of(name: &str, shapes: &Shapes) -> GeometryAsset {
    cad_union(name, shapes.iter().map(|(n, g)| (n.as_str(), g.clone())).collect())
}

// The skid is drawn only (z = 0 is its deck). Front row (y = -0.2 m): compressor train; back row (y = 0.22 m): pump
// train; left to right: motors, compressor and pump, plate evaporator, cold plate, condenser and coolant tank.

/// Motors, scroll compressor, air-cooled condenser, plate evaporator, coolant tank, the cold plate with the heat load
/// and the braided coolant hoses.
fn units_asset() -> GeometryAsset {
    let mut v: Shapes = vec![];
    let s = &mut v;
    // permanent-magnet DC motors, shaft height 0.14 m
    for (who, y) in [("Compressor", -0.2), ("Pump", 0.22)] {
        rod(s, &format!("{who} motor yoke"), [-0.6, y, 0.14], [-0.46, y, 0.14], 0.074);
        for k in 0..4 {
            let x = -0.58 + 0.03 * k as f64;
            rod(s, &format!("{who} motor rib {}", k + 1), [x, y, 0.14], [x + 0.008, y, 0.14], 0.08);
        }
        rod(s, &format!("{who} motor brush cover"), [-0.62, y, 0.14], [-0.6, y, 0.14], 0.042);
        rod(s, &format!("{who} motor end shield"), [-0.46, y, 0.14], [-0.44, y, 0.14], 0.078);
        rod(s, &format!("{who} motor shaft"), [-0.44, y, 0.14], [-0.39, y, 0.14], 0.011);
        block(s, &format!("{who} motor terminal box"), [-0.56, y - 0.03, 0.21], [-0.49, y + 0.03, 0.245]);
    }
    // couplings and the open-drive scroll compressor
    rod(s, "Compressor coupling", [-0.405, -0.2, 0.14], [-0.36, -0.2, 0.14], 0.032);
    rod(s, "Pump coupling", [-0.405, 0.22, 0.14], [-0.334, 0.22, 0.14], 0.028);
    rod(s, "Compressor front bearing", [-0.36, -0.2, 0.14], [-0.32, -0.2, 0.14], 0.036);
    rod(s, "Compressor front flange", [-0.32, -0.2, 0.14], [-0.3, -0.2, 0.14], 0.092);
    rod(s, "Compressor shell", [-0.3, -0.2, 0.14], [-0.17, -0.2, 0.14], 0.085);
    rod(s, "Compressor rear cover", [-0.17, -0.2, 0.14], [-0.14, -0.2, 0.14], 0.07);
    block(s, "Compressor mounting lug", [-0.3, -0.25, 0.055], [-0.2, -0.15, 0.08]);
    // air-cooled condenser: finned coil and fan shroud
    block(s, "Condenser bottom frame", [0.42, -0.38, 0.0], [0.54, 0.02, 0.03]);
    block(s, "Condenser top frame", [0.42, -0.38, 0.4], [0.54, 0.02, 0.42]);
    for k in 0..21 {
        let y = -0.378 + 0.0196 * k as f64;
        block(s, &format!("Condenser fin {}", k + 1), [0.43, y, 0.03], [0.53, y + 0.004, 0.4]);
    }
    block(s, "Condenser side plate front", [0.42, -0.38, 0.03], [0.54, -0.374, 0.4]);
    block(s, "Condenser side plate rear", [0.42, 0.014, 0.03], [0.54, 0.02, 0.4]);
    let ring = GeomOp::Torus { center: pv3([0.575, -0.18, 0.215]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.155), minor: pnum(0.014) };
    s.push(("Fan shroud ring".into(), ring));
    rod(s, "Fan hub", [0.54, -0.18, 0.215], [0.59, -0.18, 0.215], 0.045);
    for k in 0..5 {
        let a = std::f64::consts::TAU * k as f64 / 5.0;
        rod(s, &format!("Fan blade {}", k + 1), [0.575, -0.18, 0.215], [0.575, -0.18 + 0.14 * a.cos(), 0.215 + 0.14 * a.sin()], 0.018);
    }
    // brazed plate evaporator (the chiller exchanger)
    for k in 0..11 {
        let x = 0.052 + 0.0125 * k as f64;
        block(s, &format!("Evaporator plate {}", k + 1), [x, -0.055, 0.02], [x + 0.009, 0.055, 0.35]);
    }
    block(s, "Evaporator port channel", [0.052, -0.04, 0.05], [0.186, 0.04, 0.33]);
    block(s, "Evaporator foot", [0.04, -0.065, 0.0], [0.2, 0.065, 0.02]);
    // coolant tank (4 L) and the motor cold plate carrying the process heat load
    rod(s, "Coolant tank", [0.55, 0.24, 0.0], [0.55, 0.24, 0.2], 0.08);
    rod(s, "Coolant tank cap", [0.55, 0.24, 0.2], [0.55, 0.24, 0.225], 0.03);
    block(s, "Cold plate", [0.2, 0.16, 0.015], [0.38, 0.32, 0.045]);
    block(s, "Heat load block", [0.23, 0.18, 0.045], [0.35, 0.3, 0.125]);
    for k in 0..3 {
        let x = 0.255 + 0.035 * k as f64;
        rod(s, &format!("Heat load terminal {}", k + 1), [x, 0.24, 0.125], [x, 0.24, 0.145], 0.008);
    }
    // coolant hoses: tank -> pump -> evaporator -> cold plate -> tank
    tube(s, "Pump suction hose", &[[0.55, 0.3, 0.035], [0.55, 0.37, 0.035], [-0.1, 0.37, 0.035], [-0.1, 0.22, 0.14], [-0.166, 0.22, 0.14]], 0.014);
    tube(s, "Pump delivery hose", &[[-0.24, 0.31, 0.062], [-0.24, 0.34, 0.062], [-0.05, 0.34, 0.062], [-0.05, 0.1, 0.07], [0.08, 0.1, 0.07], [0.08, 0.04, 0.07]], 0.014);
    tube(s, "Chilled coolant hose", &[[0.08, 0.04, 0.3], [0.08, 0.11, 0.3], [0.17, 0.2, 0.2], [0.17, 0.2, 0.03], [0.2, 0.2, 0.03]], 0.014);
    tube(s, "Return hose", &[[0.38, 0.24, 0.03], [0.43, 0.24, 0.03], [0.43, 0.24, 0.26], [0.55, 0.19, 0.26], [0.55, 0.21, 0.2]], 0.014);
    union_of("PlantUnits", &v)
}

/// Copper refrigerant lines and the thermostatic expansion valve.
fn refrigerant_lines_asset() -> GeometryAsset {
    let mut v: Shapes = vec![];
    let s = &mut v;
    rod(s, "Compressor discharge port", [-0.245, -0.2, 0.2], [-0.245, -0.2, 0.245], 0.014);
    block(s, "Expansion valve body", [0.23, -0.12, 0.045], [0.28, -0.08, 0.095]);
    rod(s, "Expansion valve head", [0.255, -0.1, 0.095], [0.255, -0.1, 0.135], 0.025);
    tube(s, "Discharge line", &[[-0.245, -0.2, 0.245], [-0.245, -0.2, 0.46], [0.48, -0.2, 0.46], [0.48, -0.2, 0.42]], 0.009);
    tube(s, "Liquid line", &[[0.43, -0.1, 0.07], [0.28, -0.1, 0.07]], 0.007);
    tube(s, "Injection line", &[[0.23, -0.1, 0.07], [0.12, -0.1, 0.07], [0.12, -0.055, 0.07]], 0.008);
    tube(s, "Suction line", &[[0.12, -0.055, 0.31], [0.12, -0.2, 0.31], [-0.11, -0.2, 0.31], [-0.11, -0.2, 0.14], [-0.14, -0.2, 0.14]], 0.012);
    union_of("RefrigerantLines", &v)
}

/// Four-domain electro-mechanical-hydraulic-refrigeration chiller plant:
/// - Electrical bus (48 V DC) feeds two PM DC motors (`CompMotor` + `PumpMotor`) with temperature-
///   dependent copper resistance (`alpha_r = 0.0039 /K`) and stator reactions grounded on `PlantFrame`.
/// - `CompMotor` drives `Compressor` (`ref_compressor`, R-134a quasi-steady cycle) via `CompShaft`;
///   `PumpMotor` drives `CoolantPump` (`hyd_pump`, water loop) via `PumpShaft`.
/// - Both motors' electrical copper losses (`heat` interfaces) flow into the same thermal node
///   (`MotorThermalBlock`) alongside a 1200 W process load; `MotorColdPlate` transfers the combined
///   heat into the shaft-pumped water loop, which rejects it at `ChillerPlate` -> `ChillerExchanger`
///   into the shaft-driven R-134a `Evaporator`.
///
/// Analytic checks:
/// - Motor speed/torque balance: each DC motor settles where k·(V − k·ω)/R_a(T) matches its shaft
///   load torque (`Compressor` torque ṁ·(h_2s − h_1)/(η_is·ω) and `CoolantPump` torque P_shaft/ω).
/// - Hydraulic mass conservation: Kirchhoff mass residual = 0 across the water loop.
/// - Thermal first-law balance: at steady state, `Evaporator` cooling capacity equals
///   `ProcessLoad` (2200 W) + `CompMotor` copper loss + `PumpMotor` copper loss + `CoolantPump`
///   shaft power, and `Condenser` rejection equals `Evaporator` cooling + `Compressor` shaft power.
pub fn build() -> Project {
    let mut b = B::new(
        "Motor-driven hydraulic pump and refrigerant chiller - shared electro-thermal loop",
        "Can a small 48 V liquid chiller hold a 2.2 kW process load, and where does the heat of its own motors go? The scene shows the skid: compressor train in front (motor, open-drive scroll compressor, air-cooled condenser with fan, expansion valve), pump train behind (motor, centrifugal pump, plate evaporator, cold plate under the load, coolant tank); it is drawn only, the physics is the network on the map. Model (1800 s): a 48 V DC bus feeds two permanent-magnet DC motors (`CompMotor` R_a = 0.30 Ω, k = 0.14 N·m/A; `PumpMotor` R_a = 120 mΩ, k = 0.12 N·m/A; copper α_r = 0.0039 /K). `CompMotor` drives an 18 cm³ R-134a scroll compressor (quasi-steady cycle, η_is = 0.70, 30 °C condenser air, thermostatic valve at 5 K superheat); `PumpMotor` drives a water pump (affinity laws). The copper loss of both motors and the 2.2 kW load heat one thermal node; the water loop carries that heat to the evaporator. Run: the compressor settles at 3070 rpm and the pump at 3800 rpm (36 L/min); at 1800 s the evaporator takes 2.36 kW for 0.46 kW of compressor shaft power (COP 5.1) and the condenser rejects 2.82 kW. Check: the evaporator heat equals the load plus the copper losses (31 and 0.4 W) and the pump shaft power (87 W), 2.32 kW, within 2 %; the block is still cooling by about 20 W at 20 °C. The compressor motor converts 94 % of its 490 W into shaft power, so the motors add little to the load.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: 48 V DC bus -> CompMotor & PumpMotor -> shafts -> R-134a compressor and water pump. Bottom: shared thermal block receiving both motor copper losses + 2.2 kW load, chilled by the water loop and the R-134a evaporator.",
    );

    let t_amb = 303.15; // 30 °C ambient air
    let t_init = 298.15; // 25 °C initial liquid/block temperature

    // ------------------------------------------------------------------ 1. Electrical bus + two DC motors
    let supply = b.add(
        "el_vsource",
        "Supply48V",
        40.0,
        140.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 48.0 }))],
    );
    let gnd = b.add("el_ground", "GND", 40.0, 290.0, &[]);
    let frame = b.add("ground", "PlantFrame", 460.0, 210.0, &[]);

    let comp_mot = b.add(
        "el_dc_motor",
        "CompMotor",
        240.0,
        80.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.30)),
            ("la", n(2.0e-4)),
            ("k", n(0.14)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let pump_mot = b.add(
        "el_dc_motor",
        "PumpMotor",
        240.0,
        240.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.12)),
            ("la", n(2.0e-4)),
            ("k", n(0.12)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );

    b.con(supply, "p", comp_mot, "p");
    b.con(supply, "p", pump_mot, "p");
    b.con(comp_mot, "n", gnd, "p");
    b.con(pump_mot, "n", gnd, "p");
    b.con(supply, "n", gnd, "p");
    b.con(comp_mot, "housing", frame, "frame");
    b.con(pump_mot, "housing", frame, "frame");

    // ------------------------------------------------------------------ 2. Chrono shafts
    let comp_sh = b.add("shaft", "CompShaft", 460.0, 80.0, &[("inertia", n(2.0e-3))]);
    let pump_sh = b.add("shaft", "PumpShaft", 460.0, 320.0, &[("inertia", n(1.0e-3))]);
    b.con(comp_mot, "shaft", comp_sh, "shaft");
    b.con(pump_mot, "shaft", pump_sh, "shaft");

    // ------------------------------------------------------------------ 3. R-134a vapor-compression chiller loop
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        680.0,
        80.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(18.0)),
            ("eta_is", n(0.70)),
            ("clearance", n(0.02)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(4.0)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3000.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        920.0,
        80.0,
        &[
            ("ua", n(450.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.5)),
            ("flow", n(0.5)),
            ("cp", n(1006.0)),
        ],
    );
    // condenser air enters at the Ambient node temperature and the rejected heat is absorbed there
    let ambient = b.add("th_temperature", "Ambient", 1140.0, 20.0, &[("T", fc(t_amb))]);
    b.con(cond, "heat", ambient, "node");
    let txv = b.add(
        "ref_valve",
        "TXV",
        1140.0,
        160.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        920.0,
        240.0,
        &[("ua", n(350.0)), ("ua1", n(0.40)), ("vol", n(0.5)), ("flow", n(0.40)), ("cp", n(4180.0))],
    );
    b.con(comp, "shaft", comp_sh, "shaft");
    b.con(comp, "housing", frame, "frame");
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");

    // ------------------------------------------------------------------ 4. Shaft-driven hydraulic coolant loop
    let tank = b.add(
        "hyd_tank",
        "CoolantTank",
        460.0,
        480.0,
        &[("fluid", ch("Water")), ("T0", n(t_init)), ("v_tank", n(4.0))],
    );
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        680.0,
        480.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("n_rated", n(3000.0)),
            ("h0", n(10.0)),
            ("q_max", n(40.0)),
            ("q_bep", n(20.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    let chiller_plate = b.add(
        "hyd_cold_plate",
        "ChillerPlate",
        920.0,
        480.0,
        &[("mode", ch("Bench (rated conductance)")), ("ua", n(500.0)), ("q_rated", n(15.0)), ("dp_rated", n(8.0))],
    );
    let motor_plate = b.add(
        "hyd_cold_plate",
        "MotorColdPlate",
        680.0,
        620.0,
        &[("mode", ch("Bench (rated conductance)")), ("ua", n(400.0)), ("q_rated", n(15.0)), ("dp_rated", n(8.0))],
    );

    b.con(pump, "shaft", pump_sh, "shaft");
    b.con(pump, "housing", frame, "frame");
    b.con(tank, "node", pump, "in");
    b.con(pump, "out", chiller_plate, "in");
    b.con(chiller_plate, "out", motor_plate, "in");
    b.con(motor_plate, "out", tank, "node");

    // ------------------------------------------------------------------ 5. Shared thermal network (motor losses + load <-> chiller)
    let mot_block = b.add("th_mass", "MotorThermalBlock", 240.0, 620.0, &[("c", n(2.0e4)), ("T0", n(t_init))]);
    let proc_load = b.add("th_heat_source", "ProcessLoad", 40.0, 620.0, &[("P", fc(2200.0))]);
    let chiller_node = b.add("th_mass", "ChillerExchanger", 920.0, 360.0, &[("c", n(1.5e4)), ("T0", n(t_init))]);

    b.con(comp_mot, "heat", mot_block, "node");
    b.con(pump_mot, "heat", mot_block, "node");
    b.con(proc_load, "node", mot_block, "node");
    b.con(motor_plate, "heat", mot_block, "node");
    b.con(chiller_plate, "heat", chiller_node, "node");
    b.con(evap, "heat", chiller_node, "node");

    // ------------------------------------------------------------------ 6. The skid (drawn only: fixed bodies)
    let drawn = |b: &mut B, name: &str, x: f32, pos: [f64; 3], rot: [f64; 3], mass: f64| {
        b.add(
            "body",
            name,
            x,
            780.0,
            &[
                ("fixed", yes()),
                ("collide", no()),
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(mass)),
                ("inertia", v3(1.0, 1.0, 1.0)),
                ("pos", v3(pos[0], pos[1], pos[2])),
                ("rot", v3(rot[0], rot[1], rot[2])),
            ],
        )
    };
    let skid = drawn(&mut b, "Skid", 240.0, [0.0; 3], [0.0; 3], 40.0);
    let units = drawn(&mut b, "PlantUnits", 460.0, [0.0; 3], [0.0; 3], 50.0);
    let lines = drawn(&mut b, "RefrigerantLines", 680.0, [0.0; 3], [0.0; 3], 3.0);
    // the pump casing with its shaft (the part's z axis) along +x
    let casing = drawn(&mut b, "PumpCasing", 920.0, [-0.24, 0.22, 0.14], [0.0, 90.0, 0.0], 6.0);
    for (body, material) in [(skid, "steel_s355"), (units, "al_6061_t6"), (lines, "cu_c11000"), (casing, "cast_iron")] {
        b.p.comp_mut(body).unwrap().material = Some(material.into());
    }
    import_step(&mut b, skid, "chiller_skid");
    b.set_geom(units, units_asset());
    b.set_geom(lines, refrigerant_lines_asset());
    import_step(&mut b, casing, "volute_casing");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 0.05;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}

use crate::prelude::*;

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
///   `ProcessLoad` (1200 W) + `CompMotor` copper loss + `PumpMotor` copper loss + `CoolantPump`
///   shaft losses, and `Condenser` rejection equals `Evaporator` cooling + `Compressor` shaft power.
pub fn build() -> Project {
    let mut b = B::new(
        "Motor-driven hydraulic pump and refrigerant chiller - shared electro-thermal loop",
        "Four-domain coupled liquid-chiller cooling plant (Transient study, 300 s): a 48 V DC bus \
         powers two permanent-magnet DC motors (`CompMotor` with R_a = 80 mΩ, k = 0.14 N·m/A and \
         `PumpMotor` with R_a = 120 mΩ, k = 0.12 N·m/A, both with copper α_r = +0.0039 /K and \
         housing reactions grounded on `PlantFrame`). `CompMotor` drives an 18 cm³ R-134a scroll \
         `Compressor` (`ref_compressor`, shaft-driven quasi-steady cycle, η_is = 0.70, 30 °C \
         air-cooled `Condenser`, thermostatic `TXV` at 5 K superheat, `Evaporator`) through \
         `CompShaft`, while `PumpMotor` drives a centrifugal water `CoolantPump` (`hyd_pump`, \
         shaft-driven affinity laws, 40 L/min free delivery) through `PumpShaft`. Both motors' \
         `heat` interfaces feed directly into the shared `MotorThermalBlock` thermal node alongside \
         a 1200 W `ProcessLoad`; the pumped water loop carries that combined heat from \
         `MotorColdPlate` to `ChillerPlate` -> `ChillerExchanger` -> `Evaporator`, closing electrical, \
         mechanical, hydraulic, refrigeration, and thermal balances simultaneously. Analytic checks: \
         each motor settles where k·(V − k·ω)/R_a(T) meets its compressor or pump shaft torque \
         (`CompShaft` near 3000–3200 rpm, `PumpShaft` near 3500–3700 rpm); hydraulic loop mass \
         residual is zero; steady `Evaporator` cooling equals `ProcessLoad` (1200 W) + both motors' \
         copper losses + pump hydraulic dissipation, and `Condenser` heat rejection equals \
         `Evaporator` cooling + `Compressor` shaft power.",
    );

    b.note(
        40.0,
        -40.0,
        "Top: 48 V DC bus -> CompMotor & PumpMotor -> shafts -> R-134a Compressor & Water CoolantPump. Bottom: shared thermal block receiving both motor copper losses + 1.2 kW load, chilled by the water loop and R-134a Evaporator.",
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
            ("ra", n(0.08)),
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
    let proc_load = b.add("th_heat_source", "ProcessLoad", 40.0, 620.0, &[("P", fc(1200.0))]);
    let chiller_node = b.add("th_mass", "ChillerExchanger", 920.0, 360.0, &[("c", n(1.5e4)), ("T0", n(t_init))]);

    b.con(comp_mot, "heat", mot_block, "node");
    b.con(pump_mot, "heat", mot_block, "node");
    b.con(proc_load, "node", mot_block, "node");
    b.con(motor_plate, "heat", mot_block, "node");
    b.con(chiller_plate, "heat", chiller_node, "node");
    b.con(evap, "heat", chiller_node, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 0.05;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}

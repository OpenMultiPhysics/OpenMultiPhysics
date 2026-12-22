use crate::prelude::*;

/// Low-temperature cold room (−20 °C) with an R-134a condensing unit: pull-down from 30 °C, thermostat cycling and
/// door openings.
pub fn build() -> Project {
    let mut b = B::new(
        "Cold room at -20 C - R-134a condensing unit, pull-down and door openings",
        "Low-temperature cold room (frozen food at −20 °C) with an R-134a condensing unit: a 180 cm³ semi-hermetic compressor at 2900 rpm (η_is = 0.65, motor 0.88) switched by a thermostat on the room air (cut-in −18 °C, cut-out −22 °C), an air-cooled condenser (UA = 700 W/K, 1.2 kg/s of 30 °C outdoor air) with a liquid receiver, a thermostatic valve (6 K superheat) and a unit cooler in the room (UA = 650 W/K, 1.2 kg/s of room air). The room with its goods (400 kJ/K) leaks 35 W/K through the insulated panels to 30 °C outdoors; after four hours the door opens for 60 s every 30 minutes (4 kW of warm, moist air while open). The dynamic refrigerant loop starts at rest at 30 °C. Results: the pull-down to −20 °C takes ≈ 70 minutes (−18 °C after 1 h), the room then cycles between −22 and −18 °C with a duty of ≈ 56 % (≈ 1.8 kW of transmission load at −20 °C; the 'duty cycle' metric of the Compressor, 61 %, is taken over the whole run with the pull-down), the evaporating temperature falls to ≈ −42 °C at the end of an on-period, and over the 8 h run the unit removes 19.3 kWh for 13.2 kWh of electricity (mean COP ≈ 1.47, 1.59 during the first hour of pull-down). Watch the room temperature, the compressor 'running' state, the suction / discharge pressures, the cooling capacity and the COP.",
    );
    let t_amb = 303.15;
    // ---------------------------------------------------------------- refrigerant loop (row 1)
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(180.0)),
            ("eta_is", n(0.65)),
            ("eta_motor", n(0.88)),
            ("f_loss", n(0.1)),
            ("drive", ch("Thermostat on / off (sensor interface)")),
            ("rpm_on", n(2900.0)),
            ("T_cut_in", n(255.15)),
            ("T_cut_out", n(251.15)),
        ],
    );
    let cond = b.add("ref_condenser", "Condenser", 150.0, 0.0, &[("ua", n(700.0)), ("ua1", n(0.45)), ("vol", n(1.5)), ("flow", n(1.2)), ("cp", n(1006.0))]);
    let rec = b.add("ref_receiver", "Receiver", 300.0, 0.0, &[("vol", n(3.0))]);
    let txv = b.add("ref_valve", "TXV", 450.0, 0.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))]);
    let evap = b.add("ref_evaporator", "UnitCooler", 600.0, 0.0, &[("ua", n(650.0)), ("ua1", n(0.4)), ("vol", n(2.5)), ("flow", n(1.2)), ("cp", n(1006.0))]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    // ---------------------------------------------------------------- cold room (row 2)
    let outdoor = b.add("th_temperature", "Outdoor", 0.0, 240.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    let walls = b.add("th_conduction", "InsulatedWalls", 150.0, 240.0, &[("mode", ch("Thermal conductance")), ("g", n(35.0))]);
    let room = b.add("th_mass", "RoomAndGoods", 300.0, 240.0, &[("c", n(400e3)), ("T0", n(t_amb))]);
    // door openings: 60 s every 30 min after the first 4 hours (warm, moist air: 4 kW while open)
    let mut door = vec![[0.0, 0.0]];
    let mut t = 4.0 * 3600.0;
    while t < 8.0 * 3600.0 {
        door.extend([[t, 0.0], [t + 1.0, 4000.0], [t + 60.0, 4000.0], [t + 61.0, 0.0]]);
        t += 1800.0;
    }
    door.push([8.0 * 3600.0, 0.0]);
    let doors = b.add("th_heat_source", "DoorOpenings", 450.0, 240.0, &[("P", f(FnSpec::Table { pts: door }))]);
    b.con(walls, "a", outdoor, "node");
    // condenser air enters at the outdoor temperature node (single source for the 30 C ambient)
    b.con(cond, "heat", outdoor, "node");
    b.con(walls, "b", room, "node");
    b.con(doors, "node", room, "node");
    b.con(evap, "heat", room, "node");
    b.con(comp, "sensor", room, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 8.0 * 3600.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

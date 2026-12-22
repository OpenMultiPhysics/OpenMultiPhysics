use crate::prelude::*;

/// Liquid cooling loop of an EV battery pack: pump, cold plate, thermostat, radiator and reservoir around a
/// battery pack whose equivalent-circuit cells (`el_battery`, heat interface) are charged at 90.7 A (fast charging, 3 kW of cell heat).
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery liquid cooling loop - pump, cold plate, thermostat and radiator",
        "Water loop of a 100 kg battery pack (1.0e5 J/K thermal mass, 96s2p of 25 A·h cells = 17.7 kWh) that is fast charged at a constant 90.7 A (1.8C, SOC 5 % → 96 % in 30 min, 35 kW): the cells (equivalent circuit with R0 4 mΩ and two RC pairs of 2 and 1.6 mΩ per cell, pack DC resistance 0.365 Ω) dissipate I²·R_dc ≈ 3.0 kW through the heat interface of the battery into the pack node, which the loop removes: reservoir, centrifugal pump (3000 rpm, shut-off head 12 m, free delivery 80 L/min), cold plate under the pack (bench: UA = 500 W/K and 10 kPa at 20 L/min, UA ~ flow^0.8), wax thermostat (starts to open at 35 C, fully open at 41 C, 2 K hysteresis) that sends the flow through the radiator (UA = 900 W/K at 0.8 kg/s of 25 C air, 80 % of the resistance on the air side) or through the bypass to the reservoir. The pack starts at 25 C; the cell heat rises with the polarization (τ = 30 s and 320 s) from 1.6 kW to 3.0 kW, so the pack warms a little slower than under a constant 3 kW. Checks that hold by the model's balances: (1) pump operating point: the pump head H(Q) at the pump speed equals the head the line needs, Pump | pressure rise = the sum of the pressure drops of the cold plate, thermostat (valve) and radiator or bypass; (2) energy of the loop at steady state: Radiator | heat from side 1 to side 2 = pack heat (PackCells | heat generation, 3000 W at the end) + Pump | shaft power (the loss heat of the pump enters the liquid), and the temperature rise across the plate is dT = Q / (m_dot c_p) with m_dot = rho Q_pump (e.g. 51.7 L/min of water: 3565 W/K, 0.84 K for 3.0 kW), ColdPlate | heat to the liquid = PackCells | heat generation; (3) the thermostat regulates the coolant: its opening settles where the radiator removes the heat, Thermostat | opening = (T_common - 35 C)/6 K on the opening branch (about 0.12 with a coolant at 35.7 C for the values above, Thermostat | common temperature); (4) the pack temperature settles at the coolant temperature plus Q/UA(flow): about 38 C (ColdPlate | wall temperature). Run: flow 51.7 L/min, head 7.0 m, pump shaft power 98 W, thermostat opening 0.11 at 35.7 C, pack temperature 38.2 C at 30 min (peak 38.18 C); the circuit-thermal energy error of the coupling is below 0.02 %.",
    );
    // ---------------------------------------------------------------- coolant loop (left to right), thermal side below
    let res = b.add("hyd_tank", "Reservoir", 0.0, 0.0, &[("T0", n(298.15)), ("v_tank", n(2.0)), ("fluid", ch("Water"))]);
    let pump = b.add("hyd_pump", "Pump", 200.0, 0.0, &[("speed", f(FnSpec::Const { v: 3000.0 })), ("h0", n(12.0)), ("q_max", n(80.0)), ("q_bep", n(40.0)), ("eta_peak", n(0.65))]);
    let plate = b.add("hyd_cold_plate", "ColdPlate", 450.0, 0.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(500.0)), ("q_rated", n(20.0)), ("dp_rated", n(10.0))]);
    let thermostat = b.add("hyd_thermostat", "Thermostat", 700.0, 0.0, &[("T_open", n(308.15)), ("dT_full", n(6.0)), ("hyst", n(2.0)), ("tau_wax", n(20.0)), ("kvs", n(8.0))]);
    let rad = b.add(
        "hyd_hx",
        "Radiator",
        950.0,
        -60.0,
        &[("secondary", ch("Air stream")), ("ua", n(900.0)), ("share", n(0.2)), ("q_rated", n(20.0)), ("dp_rated", n(8.0)), ("T_air", f(FnSpec::Const { v: 298.15 })), ("air_flow", f(FnSpec::Const { v: 0.8 })), ("air_rated", n(0.8))],
    );
    let ret = b.add("hyd_junction", "Return", 1200.0, 0.0, &[("vol", n(0.05))]);
    let pack = b.add("th_mass", "Pack", 450.0, 220.0, &[("c", n(1.0e5)), ("T0", n(298.15))]);
    // Charging pack: 96 series x 2 parallel cells of 25 A h (pack R0 = 0.192 Ohm, R1 = 0.096 Ohm, R2 = 0.077 Ohm, tau = 30 s and 320 s),
    // fed by a 90.7 A current source (charge current flows into the positive pole); its heat interface feeds the pack node
    let cells = b.add(
        "el_battery",
        "PackCells",
        250.0,
        220.0,
        &[
            ("capacity", n(25.0)),
            ("r0", n(4e-3)),
            ("n_rc", ch("2 RC pairs")),
            ("r1", n(2e-3)),
            ("c1", n(15000.0)),
            ("r2", n(1.6e-3)),
            ("c2", n(200000.0)),
            ("ns", n(96.0)),
            ("np", n(2.0)),
            ("soc0", n(5.0)),
        ],
    );
    let charger = b.add("el_isource", "Charger", 100.0, 220.0, &[("dc", n(90.7))]);
    let gnd = b.add("el_ground", "GND", 100.0, 320.0, &[]);
    b.con(res, "node", pump, "in");
    b.con(pump, "out", plate, "in");
    b.con(plate, "out", thermostat, "common");
    b.con(thermostat, "rad", rad, "in");
    b.con(thermostat, "byp", ret, "node");
    b.con(rad, "out", ret, "node");
    b.con(ret, "node", res, "node");
    b.con(plate, "heat", pack, "node");
    b.con(charger, "p", cells, "p");
    b.con(charger, "n", gnd, "p");
    b.con(cells, "n", gnd, "p");
    b.con(cells, "heat", pack, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 1.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

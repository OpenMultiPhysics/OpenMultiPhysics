use crate::prelude::*;

/// Liquid cooling loop of an EV battery pack: pump, cold plate, thermostat, radiator and reservoir around a
/// battery pack whose equivalent-circuit cells (`el_battery`, heat interface) are fast charged (144 A, then a
/// taper; up to 2.9 kW of cell heat) on a 25 C and on a 43 C day.
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery liquid cooling loop - pump, cold plate, thermostat and radiator",
        "Can this cooling loop keep a battery pack cool during a fast charge, and what changes on a hot day? The plots show cell voltage and heat, coolant flow, thermostat opening, radiator heat and pack temperature for radiator air at 25 C and at 43 C. A PHEV-size pack (96s2p of 25 A·h cells, 17.7 kWh, 1.0e5 J/K) is charged at 144 A (2.9C) for 900 s and then with a falling current that keeps the cells near 4.2 V (SOC 5 % to 96 % in 30 min). The equivalent-circuit cells (R0 1.5 mΩ and RC pairs of 0.8 and 0.7 mΩ with 30 s and 320 s per cell) turn their losses into heat in the pack node. Loop with 50 % ethylene glycol: reservoir, centrifugal pump (3000 rpm, shut-off head 12 m, free delivery 80 L/min), cold plate (500 W/K and 10 kPa rated at 20 L/min, UA ~ flow^0.8), wax thermostat (opens from 35 C, full at 41 C, 2 K hysteresis), radiator (900 W/K at 0.8 kg/s of air, 80 % of the resistance on the air side) or bypass. Run, design day: cell voltage at most 401 V (4.18 V per cell), heat peak 2.90 kW, pump 52.5 L/min against 6.8 m (shaft power 105 W), thermostat opening at most 0.12, pack peak 38.1 C. Hot day: the air is warmer than the thermostat set point, the thermostat opens fully and the pack reaches 48.3 C, so this loop needs a chiller or a lower charge rate there. Checks at 900 s: the pump pressure rise equals the sum of the drops of the loop; radiator heat = cell heat + pump shaft power - pack heat storage (2905 + 105 - 75 = 2935 W, run 2934 W); across the plate dT = Q / (m_dot c_p) = 0.93 K (run 0.92 K); the thermostat opening equals (T_common - 35 C) / 6 K = 0.12 at 35.7 C. Coupling energy error below 0.1 %.",
    );
    // ---------------------------------------------------------------- coolant loop (left to right), thermal side below
    let res = b.add("hyd_tank", "Reservoir", 0.0, 0.0, &[("T0", n(298.15)), ("v_tank", n(2.0)), ("fluid", ch("Ethylene glycol 50 %"))]);
    let pump = b.add("hyd_pump", "Pump", 200.0, 0.0, &[("speed", f(FnSpec::Const { v: 3000.0 })), ("h0", n(12.0)), ("q_max", n(80.0)), ("q_bep", n(40.0)), ("eta_peak", n(0.65))]);
    let plate = b.add("hyd_cold_plate", "ColdPlate", 450.0, 0.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(500.0)), ("q_rated", n(20.0)), ("dp_rated", n(10.0))]);
    let thermostat = b.add("hyd_thermostat", "Thermostat", 700.0, 0.0, &[("T_open", n(308.15)), ("dT_full", n(6.0)), ("hyst", n(2.0)), ("tau_wax", n(20.0)), ("kvs", n(8.0))]);
    let rad = b.add(
        "hyd_hx",
        "Radiator",
        950.0,
        -60.0,
        &[("secondary", ch("Air stream")), ("ua", n(900.0)), ("share", n(0.2)), ("q_rated", n(20.0)), ("dp_rated", n(8.0)), ("T_air", Value::Param("T_air".into())), ("air_flow", f(FnSpec::Const { v: 0.8 })), ("air_rated", n(0.8))],
    );
    let ret = b.add("hyd_junction", "Return", 1200.0, 0.0, &[("vol", n(0.05))]);
    let pack = b.add("th_mass", "Pack", 450.0, 220.0, &[("c", n(1.0e5)), ("T0", n(298.15))]);
    // Charging pack: 96 series x 2 parallel cells of 25 A h (pack R0 = 0.072 Ohm, R1 = 0.038 Ohm, R2 = 0.034 Ohm, tau = 30 s
    // and 320 s), fed by a current source with a tapered charge profile (charge current flows into the positive pole); its
    // heat interface feeds the pack node
    let cells = b.add(
        "el_battery",
        "PackCells",
        250.0,
        220.0,
        &[
            ("capacity", n(25.0)),
            ("r0", n(1.5e-3)),
            ("n_rc", ch("2 RC pairs")),
            ("r1", n(0.8e-3)),
            ("c1", n(37500.0)),
            ("r2", n(0.7e-3)),
            ("c2", n(457000.0)),
            ("ns", n(96.0)),
            ("np", n(2.0)),
            ("soc0", n(5.0)),
        ],
    );
    // constant current, then tapered so that the cell voltage stays near 4.2 V
    let taper = vec![[0.0, 144.0], [900.0, 144.0], [1100.0, 50.0], [1500.0, 10.0], [1800.0, 5.0]];
    let charger = b.add("el_isource", "Charger", 100.0, 220.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: taper }))]);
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
    b.p.cases.cases = vec![Case::new("Design day (25 C air)"), Case::new("Hot day (43 C air)")];
    b.p.cases.params = vec![CaseParam {
        name: "T_air".into(),
        unit: "K".into(),
        description: "radiator inlet air temperature".into(),
        values: vec![298.15, 316.15],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 1.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

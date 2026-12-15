#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Liquid cooling loop of an EV battery pack: pump, cold plate, thermostat, radiator and reservoir around a
/// thermal mass that is heated at 3 kW (fast charging).
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery liquid cooling loop - pump, cold plate, thermostat and radiator",
        "Water loop of a 100 kg battery pack (1.0e5 J/K) that dissipates 3 kW while fast charging: reservoir, centrifugal pump (3000 rpm, shut-off head 12 m, free delivery 80 L/min), cold plate under the pack (bench: UA = 500 W/K and 10 kPa at 20 L/min, UA ~ flow^0.8), wax thermostat (starts to open at 35 C, fully open at 41 C, 2 K hysteresis) that sends the flow through the radiator (UA = 900 W/K at 0.8 kg/s of 25 C air, 80 % of the resistance on the air side) or through the bypass to the reservoir. The pack starts at 25 C. Checks that hold by the model's balances: (1) pump operating point: the pump head H(Q) at the pump speed equals the head the line needs, Pump | pressure rise = the sum of the pressure drops of the cold plate, thermostat (valve) and radiator or bypass; (2) energy of the loop at steady state: Radiator | heat from side 1 to side 2 = pack heat 3000 W + Pump | shaft power (the loss heat of the pump enters the liquid), and the temperature rise across the plate is dT = Q / (m_dot c_p) with m_dot = rho Q_pump (e.g. 51.7 L/min of water: 3565 W/K, 0.85 K for 3 kW), ColdPlate | heat to the liquid = 3000 W; (3) the thermostat regulates the coolant: its opening settles where the radiator removes the heat, Thermostat | opening = (T_common - 35 C)/6 K on the opening branch (about 0.12 with a coolant at 35.7 C for the values above, Thermostat | common temperature); (4) the pack temperature settles at the coolant temperature plus Q/UA(flow): about 38 C (ColdPlate | wall temperature). Design estimates from the loop model, to be confirmed by the first run: flow 52 L/min, head 7.0 m, pump shaft power 98 W, steady pack temperature 38.2 C after about 15 min.",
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
    let heat = b.add("th_heat_source", "ChargeHeat", 250.0, 220.0, &[("P", f(FnSpec::Const { v: 3000.0 }))]);
    b.con(res, "node", pump, "in");
    b.con(pump, "out", plate, "in");
    b.con(plate, "out", thermostat, "common");
    b.con(thermostat, "rad", rad, "in");
    b.con(thermostat, "byp", ret, "node");
    b.con(rad, "out", ret, "node");
    b.con(ret, "node", res, "node");
    b.con(plate, "heat", pack, "node");
    b.con(heat, "node", pack, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3600.0;
    s.dt = 1.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

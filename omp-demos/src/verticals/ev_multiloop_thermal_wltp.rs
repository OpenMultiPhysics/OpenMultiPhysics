use crate::prelude::*;

/// EV multi-loop thermal management over a 30-minute winter drive duty (a generic urban / highway current profile,
/// not a regulatory cycle):
/// 1) battery pack (96s3p) on an ethylene-glycol 50 % loop with wax thermostat, radiator, PID pump and a
///    liquid-to-liquid exchanger (`DriveToBattHX`) that warms the pack with drive-unit heat;
/// 2) SiC inverter and traction motor on a second glycol loop with a radiator behind a nearly closed shutter;
/// 3) R-1234yf cabin heat pump with PID compressor, outdoor moist-air coil, a chiller on the drive loop and a two-zone
///    cabin;
/// 4) capacity-fade monitor of the pack.
///
/// Reference checks:
/// - Cabin in the steady state: front zone at 21 °C, rear zone 80 (21 - T_r) = 35 (T_r - 5), so T_r = 16.1 °C, and the
///   heat pump delivers 45 * 16 + 35 * 11.1 = 1110 W.
/// - Pack resistance: 1 mOhm (R0) + 0.5 mOhm (RC) per 55 Ah cell, 96s3p: 48 mOhm, about 0.8 kW at 130 A.
pub fn build() -> Project {
    let mut b = B::new(
        "EV multi-loop thermal management - battery, drive unit and cabin heat pump in winter",
        "Can the waste heat of the drive unit warm the battery and feed the cabin heat pump on a winter day, and what \
does the heat pump draw? Three coupled loops of a battery-electric vehicle over 1800 s at 5 °C and 80 % humidity, \
cold-soaked at 10 °C coolant and 5 °C cabin; the plots show pack, drive-unit and cabin temperatures, exchanger heat \
flows and the heat-pump cycle.\n\n\
Model: (1) a 96s3p pack of 55 Ah cells (about 60 kWh) under a repeated urban / highway / regeneration current profile, \
on a glycol loop with PID pump, cold plate, 30 °C wax thermostat, radiator and the exchanger DriveToBattHX to the \
drive loop; (2) SiC inverter and traction motor on a second glycol loop, their losses fitted to the pack current, with \
a chiller for the heat pump and a radiator behind a nearly closed shutter; (3) an R-1234yf heat pump that holds the \
front cabin zone at 21 °C, with an outdoor moist-air coil and two cabin zones (shell and fresh-air losses 45 and \
35 W/K, 80 W/K mixing).\n\n\
Results: the pack sags to 371 V at 130 A and makes at most 1.1 kW of heat. About 1.1 MJ of drive heat goes to the \
pack, which warms from 10 to 15 °C. The front zone reaches 21 °C, the rear zone 16.1 °C, and the heat pump ends at \
1.13 kW of heating with about 0.21 kW electric (COP 5.4, condensing at 42 °C); the steady cabin load is 1.11 kW. At \
5 °C the pack stays far below the thermostat temperature, so its radiator stays idle and the pump at minimum speed, \
and the outdoor coil collects no frost. The pack current is prescribed, so pump and compressor draws are not part of \
the pack energy balance, and the loss fit is not a motor or inverter model.",
    );

    let t_amb = 278.15; // 5 °C winter ambient
    let t_init_cool = 283.15; // 10 °C cold-soaked coolant/pack

    // 300 s urban / highway pattern, repeated (6 repeats = 1800 s)
    let curr_pat: [[f64; 2]; 13] = [
        [0.0, 5.0], [20.0, 65.0], [50.0, 35.0], [70.0, -30.0], [90.0, 10.0], [115.0, 95.0],
        [150.0, 55.0], [175.0, -40.0], [195.0, 15.0], [220.0, 130.0], [260.0, 80.0], [285.0, -45.0], [300.0, 5.0],
    ];
    let tile = |pat: &[[f64; 2]; 13]| -> Vec<[f64; 2]> {
        let mut pts = Vec::new();
        for k in 0..6 {
            for p in pat.iter().skip(usize::from(k > 0)) {
                pts.push([p[0] + 300.0 * k as f64, p[1]]);
            }
        }
        pts
    };

    // ------------------------------------------------------------------ 1. Battery pack + liquid loop
    let gnd = b.add("el_ground", "GND", 60.0, 170.0, &[]);
    let drive_i = b.add("el_isource", "Drive_Current", 0.0, 40.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: tile(&curr_pat) }))]);
    let pack = b.add(
        "el_battery",
        "BatteryPack",
        160.0,
        40.0,
        &[
            ("capacity", n(55.0)),
            ("r0", n(0.001)),
            ("n_rc", ch("1 RC pair")),
            ("r1", n(0.0005)),
            ("c1", n(60000.0)),
            ("ns", n(96.0)),
            ("np", n(3.0)),
            ("soc0", n(85.0)),
            ("alpha_r", n(-0.015)),
            ("T_ref", n(25.0)),
            ("dudt", n(-0.1)),
        ],
    );
    b.con(drive_i, "n", pack, "p");
    b.con(drive_i, "p", gnd, "p");
    b.con(pack, "n", gnd, "p");

    let pack_mass = b.add("th_mass", "PackMass", 340.0, 40.0, &[("c", n(3.2e5)), ("T0", n(t_init_cool))]);
    b.con(pack, "heat", pack_mass, "node");

    let b_tank = b.add("hyd_tank", "BattTank", 180.0, 220.0, &[("fluid", ch("Ethylene glycol 50 %")), ("T0", n(t_init_cool)), ("v_tank", n(3.0))]);
    let b_pump = b.add("hyd_pump", "BattPump", 360.0, 220.0, &[("speed", fc(2000.0)), ("h0", n(10.0)), ("q_max", n(60.0)), ("q_bep", n(30.0)), ("eta_peak", n(0.65))]);
    let b_plate = b.add("hyd_cold_plate", "BattColdPlate", 540.0, 220.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(800.0)), ("q_rated", n(15.0)), ("dp_rated", n(12.0))]);
    let hx_rec = b.add(
        "hyd_hx",
        "DriveToBattHX",
        740.0,
        330.0,
        &[
            ("secondary", ch("Liquid (in2 → out2)")),
            ("arrangement", ch("Counter flow")),
            ("ua", n(550.0)),
            ("share", n(0.5)),
            ("q_rated", n(15.0)),
            ("dp_rated", n(8.0)),
            ("q_rated2", n(12.0)),
            ("dp_rated2", n(8.0)),
        ],
    );
    let b_tstat = b.add("hyd_thermostat", "BattThermostat", 920.0, 220.0, &[("T_open", n(303.15)), ("dT_full", n(6.0)), ("hyst", n(2.0)), ("tau_wax", n(20.0)), ("kvs", n(6.0))]);
    let b_rad = b.add(
        "hyd_hx",
        "BattRadiator",
        1100.0,
        140.0,
        &[("secondary", ch("Air stream")), ("ua", n(900.0)), ("share", n(0.2)), ("q_rated", n(15.0)), ("dp_rated", n(8.0)), ("T_air", fc(t_amb)), ("air_flow", fc(0.7)), ("air_rated", n(0.7))],
    );
    let b_ret = b.add("hyd_junction", "BattReturn", 1260.0, 220.0, &[("vol", n(0.05))]);

    b.con(b_tank, "node", b_pump, "in");
    b.con(b_pump, "out", b_plate, "in");
    b.con(b_plate, "out", hx_rec, "in");
    b.con(hx_rec, "out", b_tstat, "common");
    b.con(b_tstat, "rad", b_rad, "in");
    b.con(b_tstat, "byp", b_ret, "node");
    b.con(b_rad, "out", b_ret, "node");
    b.con(b_ret, "node", b_tank, "node");
    b.con(b_plate, "heat", pack_mass, "node");

    b.add(
        "ctl_pid",
        "BattPumpPID",
        560.0,
        40.0,
        &[
            ("meas", txt("PackMass | temperature")),
            ("sp", fc(303.15)),
            ("target", txt("BattPump | speed")),
            ("action", ch(omp_core::control::ACTIONS[1])),
            ("kp", n(250.0)),
            ("ki", n(3.0)),
            ("u_min", n(900.0)),
            ("u_max", n(3600.0)),
        ],
    );
    b.add(
        "ctl_life_battery",
        "PackFadeMonitor",
        780.0,
        40.0,
        &[
            ("meas", txt("BatteryPack | current (discharge +)")),
            ("t_meas", txt("PackMass | temperature")),
            ("cap_ah", n(165.0)),
            ("eol", n(20.0)),
            ("calendar", yes()),
            ("v_cal", n(3.7)),
        ],
    );

    // ------------------------------------------------------------------ 2. SiC inverter + traction motor loop
    let d_tank = b.add("hyd_tank", "DriveTank", 180.0, 480.0, &[("fluid", ch("Ethylene glycol 50 %")), ("T0", n(t_init_cool)), ("v_tank", n(2.5))]);
    let d_pump = b.add("hyd_pump", "DrivePump", 360.0, 480.0, &[("speed", fc(2800.0)), ("h0", n(12.0)), ("q_max", n(50.0)), ("q_bep", n(25.0)), ("eta_peak", n(0.65))]);
    let inv_plate = b.add("hyd_cold_plate", "InverterPlate", 540.0, 480.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(450.0)), ("q_rated", n(12.0)), ("dp_rated", n(10.0))]);
    let mot_plate = b.add("hyd_cold_plate", "MotorJacket", 740.0, 480.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(600.0)), ("q_rated", n(12.0)), ("dp_rated", n(14.0))]);
    let d_chiller = b.add("hyd_cold_plate", "DriveChiller", 920.0, 480.0, &[("mode", ch("Bench (rated conductance)")), ("ua", n(450.0)), ("q_rated", n(12.0)), ("dp_rated", n(6.0))]);
    let d_rad = b.add(
        "hyd_hx",
        "DriveRadiator",
        1100.0,
        480.0,
        &[("secondary", ch("Air stream")), ("ua", n(1100.0)), ("share", n(0.2)), ("q_rated", n(12.0)), ("dp_rated", n(9.0)), ("T_air", fc(t_amb)), ("air_flow", fc(0.05)), ("air_rated", n(0.9))],
    );
    let d_ret = b.add("hyd_junction", "DriveReturn", 1280.0, 480.0, &[("vol", n(0.05))]);

    let inv_mass = b.add("th_mass", "InverterMass", 540.0, 620.0, &[("c", n(6.0e3)), ("T0", n(t_init_cool))]);
    // Drive-unit losses are derived from the wired pack current (BatteryPack | current): a quasi-static
    // loss map P = c0 + a|I| + b I^2 (idle/gate-drive + switching/iron + conduction/copper terms of a ~96s 355 V
    // pack) is evaluated by ctl_math and written into the heat sources by ctl_actuator each step.
    let inv_loss = b.add("th_heat_source", "InverterLoss", 380.0, 620.0, &[("P", fc(0.0))]);
    let mot_mass = b.add("th_mass", "MotorMass", 740.0, 620.0, &[("c", n(2.8e4)), ("T0", n(t_init_cool))]);
    let mot_loss = b.add("th_heat_source", "MotorLoss", 900.0, 620.0, &[("P", fc(0.0))]);
    let cur_sens = b.add("ctl_sensor", "PackCurrentSense", 60.0, 700.0, &[("meas", txt("BatteryPack | current (discharge +)"))]);
    let inv_map = b.add(
        "ctl_math",
        "InverterLossMap",
        220.0,
        660.0,
        &[("op", ch("CustomExpr")), ("expr", txt("150 + 14 * abs(u1) + 0.022 * u1 * u1"))],
    );
    let inv_act = b.add("ctl_actuator", "InverterLossCmd", 380.0, 700.0, &[("target", txt("InverterLoss | P")), ("u_min", n(0.0)), ("u_max", n(1.0e5))]);
    let mot_map = b.add(
        "ctl_math",
        "MotorLossMap",
        220.0,
        760.0,
        &[("op", ch("CustomExpr")), ("expr", txt("170 + 26.85 * abs(u1) + 0.1148 * u1 * u1"))],
    );
    let mot_act = b.add("ctl_actuator", "MotorLossCmd", 540.0, 700.0, &[("target", txt("MotorLoss | P")), ("u_min", n(0.0)), ("u_max", n(1.0e5))]);
    b.con(cur_sens, "out", inv_map, "in1");
    b.con(cur_sens, "out", mot_map, "in1");
    b.con(inv_map, "out", inv_act, "in");
    b.con(mot_map, "out", mot_act, "in");

    b.con(d_tank, "node", d_pump, "in");
    b.con(d_pump, "out", inv_plate, "in");
    b.con(inv_plate, "out", mot_plate, "in");
    b.con(mot_plate, "out", hx_rec, "in2");
    b.con(hx_rec, "out2", d_chiller, "in");
    b.con(d_chiller, "out", d_rad, "in");
    b.con(d_rad, "out", d_ret, "node");
    b.con(d_ret, "node", d_tank, "node");
    b.con(inv_plate, "heat", inv_mass, "node");
    b.con(inv_loss, "node", inv_mass, "node");
    b.con(mot_plate, "heat", mot_mass, "node");
    b.con(mot_loss, "node", mot_mass, "node");

    // ------------------------------------------------------------------ 3. Cabin R-1234yf heat-pump HVAC + frost coil + 2-zone cabin
    let hp_comp = b.add(
        "ref_compressor",
        "CabinHPComp",
        180.0,
        800.0,
        &[
            ("fluid", ch("R-1234yf")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(28.0)),
            ("eta_is", n(0.70)),
            ("eta_motor", n(0.90)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(4.0)),
            ("drive", ch("Speed over time")),
            ("rpm", fc(2500.0)),
        ],
    );
    let hp_cond = b.add(
        "ref_condenser",
        "CabinCondenser",
        420.0,
        800.0,
        &[("secondary", ch(omp_core::refrig::SECONDARY[1])), ("ua", n(60.0)), ("ua1", n(0.45)), ("vol", n(0.4))],
    );
    let hp_txv = b.add("ref_valve", "CabinTXV", 680.0, 800.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
    let hp_evap = b.add(
        "ref_evaporator",
        "AmbientEvap",
        940.0,
        800.0,
        &[("ua", n(280.0)), ("ua1", n(0.4)), ("vol", n(0.6)), ("flow", n(0.45)), ("cp", n(1006.0))],
    );
    b.con(hp_comp, "out", hp_cond, "in");
    b.con(hp_cond, "out", hp_txv, "in");
    b.con(hp_txv, "out", hp_evap, "in");
    b.con(hp_evap, "out", hp_comp, "in");

    let cabin_front = b.add("th_mass", "FrontCabinZone", 420.0, 960.0, &[("c", n(3.5e4)), ("T0", n(t_amb))]);
    let cabin_mix = b.add("th_conduction", "CabinAirMix", 580.0, 960.0, &[("mode", ch("Thermal conductance")), ("g", n(80.0))]);
    let cabin_rear = b.add("th_mass", "RearCabinZone", 740.0, 960.0, &[("c", n(2.5e4)), ("T0", n(t_amb))]);
    let shell_f = b.add("th_conduction", "FrontShellLoss", 580.0, 1080.0, &[("mode", ch("Thermal conductance")), ("g", n(45.0))]);
    let shell_r = b.add("th_conduction", "RearShellLoss", 860.0, 1080.0, &[("mode", ch("Thermal conductance")), ("g", n(35.0))]);
    let outdoor = b.add("th_temperature", "OutdoorAmbient", 1040.0, 1020.0, &[("T", fc(t_amb))]);
    let evap_node = b.add("th_mass", "EvapChillerNode", 1040.0, 660.0, &[("c", n(1.5e4)), ("T0", n(t_init_cool))]);
    let amb_link = b.add("th_conduction", "AmbientAirCoupling", 1180.0, 880.0, &[("mode", ch("Thermal conductance")), ("g", n(120.0))]);
    let frost = b.add(
        "th_moist_coil",
        "OutdoorFrostCoil",
        1220.0,
        740.0,
        &[
            ("rh", fc(0.80)),
            ("area", n(8.0)),
            ("gap", n(2.0)),
            ("defrost", ch(omp_core::thermal_net::DEFROST[2])),
            ("flow_min", n(0.75)),
            ("p_heater", n(1500.0)),
            ("eta_heater", n(0.70)),
            ("t_max", n(360.0)),
        ],
    );

    b.con(hp_cond, "heat", cabin_front, "node");
    b.con(cabin_front, "node", cabin_mix, "a");
    b.con(cabin_mix, "b", cabin_rear, "node");
    b.con(shell_f, "a", cabin_front, "node");
    b.con(shell_f, "b", outdoor, "node");
    b.con(shell_r, "a", cabin_rear, "node");
    b.con(shell_r, "b", outdoor, "node");
    b.con(d_chiller, "heat", evap_node, "node");
    b.con(hp_evap, "heat", evap_node, "node");
    b.con(frost, "air", evap_node, "node");
    b.con(amb_link, "a", evap_node, "node");
    b.con(amb_link, "b", outdoor, "node");

    b.add(
        "ctl_pid",
        "CabinPID",
        180.0,
        960.0,
        &[
            ("meas", txt("FrontCabinZone | temperature")),
            ("sp", fc(294.15)),
            ("target", txt("CabinHPComp | rpm")),
            ("action", ch(omp_core::control::ACTIONS[0])),
            ("kp", n(450.0)),
            ("ki", n(3.0)),
            ("u_min", n(800.0)),
            ("u_max", n(5000.0)),
            ("below_min", ch("Switch off")),
            ("off_value", n(0.0)),
            ("off_margin", n(100.0)),
            ("on_margin", n(100.0)),
        ],
    );

    b.note(120.0, -30.0, "Three thermal loops of an EV in winter: Battery + E-Drive Waste-Heat Recovery + 2-Zone R-1234yf Heat Pump");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 0.25;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

use crate::prelude::*;

/// EV multi-loop thermal management over a 30-minute WLTP-style winter drive duty:
/// 1) Battery pack (96s3p) + ethylene-glycol 50 % liquid loop with wax thermostat, radiator, PID pump,
///    and a liquid-to-liquid heat-recovery exchanger (`DriveToBattHX`) harvesting e-drive waste heat;
/// 2) SiC inverter + traction motor ethylene-glycol 50 % liquid loop with heat-recovery HX & radiator;
/// 3) Cabin R-1234yf heat-pump HVAC loop with variable-speed PID compressor, outdoor moist-air frost/
///    condensation coil (`th_moist_coil`), drive-loop waste-heat chiller (`DriveChiller` -> `EvapChillerNode`),
///    and dual-zone (`FrontCabinZone` + `RearCabinZone`) cabin;
/// 4) Li-ion cycle + calendar capacity-fade monitor (`ctl_life_battery`) across the WLTP drive duty.
///
/// Analytic / balance checks:
/// - Battery pack heat balance: ∫ P_loss(t) dt + ∫ Q_recover dt = C_pack ΔT + ∫ Q_coolant dt (the pump electrical
///   draw is not on the prescribed-current pack bus and is not included).
/// - Dual-zone cabin steady heat loss at 21 °C in 5 °C ambient:
///   Q_loss = (G_front + G_rear) * (21 - 5) = (20 + 15) * 16 = 560 W; at steady state the R-1234yf
///   heat-pump condenser delivers ~560 W at COP_h ~ 3.5–4.5 (electrical draw ~140 W) while its
///   evaporator harvests e-drive coolant waste heat via `DriveChiller` + `EvapChillerNode` and
///   supplemental outdoor air via `AmbientAirCoupling`.
/// - Drive loop steady-state rejection: DriveRadiator heat + DriveToBattHX heat + DriveChiller heat
///   equals the mean Inverter + Motor loss (c0 + a|I| + b I^2 of the pack current) plus the DrivePump hydraulic heat.
pub fn build() -> Project {
    let mut b = B::new(
        "EV multi-loop thermal management - battery, drive unit and cabin heat pump (WLTP)",
        "Three coupled thermal-management loops of a battery-electric vehicle over an 1800 s WLTP-style \
winter drive cycle (ambient 5 °C = 278.15 K, 80 % RH, cold start at 10 °C coolant / 5 °C cabin). \
(1) Battery loop: 96s3p 55 Ah NMC pack (165 Ah, ~60 kWh) driven by a repeated urban/highway/regen current profile, cooled \
or warmed by an Ethylene glycol 50 % loop (BattTank, PID-controlled BattPump, BattColdPlate, liquid-to-liquid \
DriveToBattHX recovering e-drive waste heat in winter, 30 °C wax thermostat BattThermostat, and air-cooled \
BattRadiator) with a Li-ion cycle+calendar aging monitor (PackFadeMonitor, ctl_life_battery). \
(2) Electric drive loop: SiC Inverter and traction Motor dissipating losses derived from the wired pack current \
(PackCurrentSense -> InverterLossMap / MotorLossMap, P = c0 + a|I| + b I^2 -> loss commands) into an \
Ethylene glycol 50 % loop (DriveTank, DrivePump, InverterPlate, MotorJacket, secondary side of DriveToBattHX, \
DriveChiller supplying waste heat to the cabin heat pump, and DriveRadiator). \
(3) Cabin heat-pump HVAC: R-1234yf vapor-compression heat pump (CabinHPComp modulated by CabinPID to \
hold FrontCabinZone at 21 °C = 294.15 K, CabinCondenser, CabinTXV, AmbientEvap with OutdoorFrostCoil \
th_moist_coil at 80 % RH) whose evaporator heat interface connects through EvapChillerNode to DriveChiller \
(closing all three thermal loops) with supplemental outdoor ambient air coupling (AmbientAirCoupling), \
heating a two-zone cabin (FrontCabinZone + RearCabinZone linked by 80 W/K air mixing). Analytic checks: \
steady dual-zone cabin shell loss is (20 + 15) W/K × 16 K = 560 W; each hydraulic loop conserves mass \
and thermal energy across DriveToBattHX, DriveChiller, and both radiators. Scope: the pack current is \
prescribed (WLTP_Current), so the pump and heat-pump compressor electrical draws are not added to the pack bus \
and are not part of the pack energy balance; the drive losses are a quasi-static fit of the pack current, not a \
motor / inverter model.",
    );

    let t_amb = 278.15; // 5 °C winter ambient
    let t_init_cool = 283.15; // 10 °C cold-soaked coolant/pack

    // WLTP-style 300 s repeated drive pattern (6 repeats = 1800 s)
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
    let drive_i = b.add("el_isource", "WLTP_Current", 0.0, 40.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: tile(&curr_pat) }))]);
    let pack = b.add(
        "el_battery",
        "BatteryPack",
        160.0,
        40.0,
        &[
            ("capacity", n(55.0)),
            ("r0", n(0.018)),
            ("n_rc", ch("1 RC pair")),
            ("r1", n(0.012)),
            ("c1", n(2500.0)),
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
        &[("secondary", ch("Air stream")), ("ua", n(1100.0)), ("share", n(0.2)), ("q_rated", n(12.0)), ("dp_rated", n(9.0)), ("T_air", fc(t_amb)), ("air_flow", fc(0.9)), ("air_rated", n(0.9))],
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
        &[("secondary", ch(omp_core::refrig::SECONDARY[1])), ("ua", n(350.0)), ("ua1", n(0.45)), ("vol", n(0.4))],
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
    let shell_f = b.add("th_conduction", "FrontShellLoss", 580.0, 1080.0, &[("mode", ch("Thermal conductance")), ("g", n(20.0))]);
    let shell_r = b.add("th_conduction", "RearShellLoss", 860.0, 1080.0, &[("mode", ch("Thermal conductance")), ("g", n(15.0))]);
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

    b.note(120.0, -30.0, "3-Loop EV WLTP Thermal Architecture: Battery + E-Drive Waste-Heat Recovery + 2-Zone R-1234yf Heat Pump");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 1.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}

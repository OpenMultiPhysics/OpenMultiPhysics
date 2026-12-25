use crate::prelude::*;

/// R-290 (propane) variable-speed monobloc air-to-water heat pump: AHRI 540 ten-coefficient compressor map,
/// tube-and-fin outdoor coil, frost growth and demand defrost (`th_moist_coil`), brazed-plate condenser on a water
/// floor-heating loop, electronic expansion valve, and a PID that holds the supply temperature by the compressor speed,
/// at four outdoor temperatures `T_out` with the supply setpoint `T_sup` falling as it gets warmer.
///
/// Reference checks:
/// - R-290 properties come from the multiparameter Helmholtz equation of state (Lemmon et al. 2009).
/// - The compressor map of a 35 cm3 compressor at 3600 rpm and 11.1 K superheat gives 17.9 g/s and 1212 W at 0 °C
///   evaporating and 40 °C condensing temperature.
/// - Building load 220 W/K: at 20 °C indoors 5.9 kW at -7 °C, 4.0 kW at +2 °C, 2.9 kW at +7 °C, 1.8 kW at +12 °C.
pub fn build() -> Project {
    let mut b = B::new(
        "R-290 monobloc heat pump - compressor map, defrost and part load at four outdoor temperatures",
        "How do the speed, the efficiency and the frost of a propane heat pump change from a cold to a mild winter day? \
A variable-speed air-to-water R-290 heat pump heats a house through a water floor-heating loop at four outdoor \
temperatures; the plots show compressor speed and power, supply and room temperature, frost and defrost.\n\n\
Model: compressor as an AHRI 540 ten-coefficient map (35 cm³ at 3600 rpm; 17.9 g/s and 1212 W at 0 / 40 °C), \
brazed-plate condenser (1200 W/K) into a water loop with a 150 L buffer, floor-heating emitter (515 W/K) and a \
house with 220 W/K envelope loss, electronic expansion valve (5 K superheat), 5 mm tube-and-fin outdoor coil with \
frost at 85 % humidity and demand defrost, and a PID that sets the compressor speed (900 to 4800 rpm) to hold the \
condenser water outlet.\n\n\
Cases (2 h each): -7, +2, +7, +12 °C outdoor with supply setpoints 34, 30, 27, 24 °C. Results: at -7 °C the \
compressor reaches its 4800 rpm limit, the water stays near 32 °C and the house sags to 18.8 °C; at +2 and +7 °C it \
runs at about 2500 and 1340 rpm and holds the house near 20 °C; at +12 °C the minimum speed of 900 rpm is still too \
much and the house drifts to 21 °C. COP over the 2 h (compressor only): 3.7, 4.9, 6.2, 7.1; with the defrost \
heater 3.4, 4.3, 6.2, 7.1. Frost forms and is defrosted at -7 and +2 °C only. The heat exchangers hold about 0.07 \
to 0.14 kg of propane (flammable, lower limit 0.038 kg/m³). A seasonal COP needs these points weighted with the \
hours of a climate, which the model does not do.",
    );

    // R-290 35 cm³ @ 3600 rpm, 11.1 K superheat AHRI 540 SI coefficients (°C -> kg/s, W)
    let r290_mdot = "1.950000e-02, 6.100000e-04, -4.000000e-05, 7.500000e-06, -1.200000e-06, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00";
    let r290_pow = "2.200000e+02, -1.800000e+01, 2.400000e+01, -3.000000e-01, 7.200000e-01, 2.000000e-02, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00";

    // ------------------------------------------------------------------ R-290 refrigerant loop
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        100.0,
        360.0,
        &[
            ("fluid", ch("R-290 (propane)")),
            ("model", ch("Quasi-steady cycle")),
            ("perf", ch(omp_core::refrig::PERF[1])),
            ("ahri_units", ch(omp_core::refrig::AHRI_UNITS[0])),
            ("ahri_m", txt(r290_mdot)),
            ("ahri_p", txt(r290_pow)),
            ("ahri_rpm", n(3600.0)),
            ("ahri_sh", n(11.1)),
            ("ahri_corr", yes()),
            ("ahri_scale", n(1.0)),
            ("disp", n(35.0)),
            ("eta_is", n(0.70)),
            ("eta_motor", n(0.90)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(4.0)),
            ("drive", ch("Speed over time")),
            ("rpm", fc(3200.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "BrazedPlateCond",
        380.0,
        260.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(1200.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.35)),
        ],
    );
    let eev = b.add(
        "ref_valve",
        "EEV",
        660.0,
        360.0,
        &[
            ("mode", ch(omp_core::refrig::VALVES[3])),
            ("sh_set", fc(5.0)),
            ("cda_max", n(0.8)),
            ("steps", n(500.0)),
            ("step_rate", n(60.0)),
        ],
    );
    let evap = b.add(
        "ref_evaporator",
        "OutdoorCoil",
        380.0,
        480.0,
        &[
            ("ua", n(650.0)),
            ("ua1", n(0.40)),
            ("flow", n(0.90)),
            ("cp", n(1006.0)),
            ("geometry", ch(omp_core::refrig::GEOMETRY[1])),
            ("circuits", i(4)),
            ("tube_len", n(6.0)),
            ("tube_id", n(5.0)),
            ("bends", n(8.0)),
            ("bend_k", n(0.9)),
            ("header_vol", n(0.15)),
        ],
    );

    b.con(comp, "out", cond, "in");
    b.con(cond, "out", eev, "in");
    b.con(eev, "out", evap, "in");
    b.con(evap, "out", comp, "in");

    // ------------------------------------------------------------------ Hydronic indoor water floor-heating loop & building load
    let cond_wall = b.add("th_mass", "CondWall", 380.0, 140.0, &[("c", n(8000.0)), ("T0", n(308.15))]);
    let hyd_tank = b.add(
        "hyd_tank",
        "HydronicBuffer",
        100.0,
        20.0,
        &[("fluid", ch("Water")), ("T0", n(300.15)), ("v_tank", n(150.0)), ("p", n(1.5))],
    );
    let circ_pump = b.add(
        "hyd_pump",
        "CirculatorPump",
        240.0,
        20.0,
        &[
            ("speed", fc(2400.0)),
            ("h0", n(6.0)),
            ("q_max", n(45.0)),
            ("q_bep", n(22.0)),
            ("eta_peak", n(0.65)),
            ("eta_motor", n(0.88)),
        ],
    );
    let cond_water = b.add(
        "hyd_cold_plate",
        "CondWaterSide",
        420.0,
        20.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(1800.0)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(12.0)),
            ("vol", n(1200.0)),
            ("T0", n(308.15)),
        ],
    );
    let floor_hx = b.add(
        "hyd_cold_plate",
        "FloorHeatingEmitter",
        640.0,
        20.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(515.0)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(18.0)),
            ("vol", n(8000.0)),
            ("T0", n(306.15)),
        ],
    );
    let hyd_ret = b.add("hyd_junction", "HydronicReturn", 840.0, 20.0, &[("vol", n(1.0)), ("T0", n(305.15))]);

    let bldg_mass = b.add("th_mass", "BuildingMass", 640.0, -120.0, &[("c", n(4.5e6)), ("T0", n(293.15))]);
    let bldg_loss = b.add("th_conduction", "BuildingLoad", 860.0, -120.0, &[("mode", ch("Thermal conductance")), ("g", n(220.0))]);
    let outdoor = b.add("th_temperature", "OutdoorAir", 640.0, 620.0, &[("T", Value::Param("T_out".into()))]);

    b.con(hyd_tank, "node", circ_pump, "in");
    b.con(circ_pump, "out", cond_water, "in");
    b.con(cond_water, "out", floor_hx, "in");
    b.con(floor_hx, "out", hyd_ret, "node");
    b.con(hyd_ret, "node", hyd_tank, "node");

    b.con(cond, "heat", cond_wall, "node");
    b.con(cond_water, "heat", cond_wall, "node");
    b.con(floor_hx, "heat", bldg_mass, "node");
    b.con(bldg_mass, "node", bldg_loss, "a");
    b.con(bldg_loss, "b", outdoor, "node");

    // ------------------------------------------------------------------ moist-air frost / defrost coil
    let frost = b.add(
        "th_moist_coil",
        "FrostCoil",
        380.0,
        620.0,
        &[
            ("rh", fc(0.85)),
            ("area", n(18.0)),
            ("gap", n(2.2)),
            ("defrost", ch(omp_core::thermal_net::DEFROST[2])),
            ("flow_min", n(0.78)),
            ("p_heater", n(2800.0)),
            ("eta_heater", n(0.70)),
            ("t_max", n(480.0)),
        ],
    );
    b.con(evap, "heat", outdoor, "node");
    b.con(frost, "air", outdoor, "node");

    // ------------------------------------------------------------------ variable-speed PID controller
    b.add(
        "ctl_pid",
        "SupplyPID",
        100.0,
        -120.0,
        &[
            ("meas", txt("CondWaterSide | outlet temperature")),
            ("sp", Value::Param("T_sup".into())),
            ("target", txt("Compressor | rpm")),
            ("action", ch(omp_core::control::ACTIONS[0])),
            ("kp", n(400.0)),
            ("ki", n(1.5)),
            ("u_min", n(900.0)),
            ("u_max", n(4800.0)),
        ],
    );

    // outdoor temperatures of the European seasonal rating points, with the supply temperature of a floor heating
    let temps_c = [-7.0, 2.0, 7.0, 12.0];
    let supply_c = [34.0, 30.0, 27.0, 24.0];
    b.p.cases.cases = temps_c
        .iter()
        .map(|tc| Case::new(format!("T_out = {tc:+.0} C")))
        .collect();
    b.p.cases.params = vec![
        CaseParam {
            name: "T_out".into(),
            unit: "K".into(),
            description: "outdoor dry-bulb temperature".into(),
            values: temps_c.iter().map(|tc| tc + 273.15).collect(),
        },
        CaseParam {
            name: "T_sup".into(),
            unit: "K".into(),
            description: "setpoint of the condenser water outlet temperature".into(),
            values: supply_c.iter().map(|tc| tc + 273.15).collect(),
        },
    ];

    b.note(100.0, -200.0, "R-290 Monobloc Heat Pump (AHRI 540 + EEV + FrostCoil) with a water floor-heating loop");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7200.0;
    s.dt = 10.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}

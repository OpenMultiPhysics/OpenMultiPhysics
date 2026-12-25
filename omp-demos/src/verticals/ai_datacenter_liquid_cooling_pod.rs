use crate::prelude::*;
use omp_core::apps::datacenter::{generate_ai_training_trace, workload_to_fnspec};
use omp_core::delphi_dc::DELPHI_MODES;

/// Multi-rack AI data-center liquid cooling pod (4 x 120 kW = 480 kW installed IT power):
/// - four parallel liquid-cooled racks with two-resistor (JEDEC) `th_delphi` GPU packages driven by synthetic
///   training workload traces, most heat into the cold plates, the rest into rack air;
/// - a 2 + 1 pump manifold (propylene glycol 30 %, 35 °C supply) with a state machine that starts the standby pump
///   when pump A loses flow;
/// - a heat-reuse exchanger with an R-1234ze(E) heat pump into a district-heating tank, followed by the dry cooler
///   (the reuse exchanger comes first, so that the heat pump takes its heat from the warmest coolant);
/// - package thermal-cycling monitor (`ctl_life_solder`) on the rack of highest pressure drop.
///
/// Cases: pump A trips; pumps A and B trip and the standby pump starts; pumps A and B trip and the standby fails.
/// Tripped pumps coast at 1 rpm instead of standing still, which keeps their pressure rise from being a negative
/// round-off number.
///
/// Balance check: dry cooler heat + reuse exchanger heat = cold-plate heat + pump losses in the steady state. The
/// compressor work of the heat pump is outside this balance (Q_cond = Q_evap + W into the district tank) and is not
/// drawn from a pod electrical bus, so the model gives no power usage effectiveness.
pub fn build() -> Project {
    let mut b = B::new(
        "AI data-center liquid cooling pod - 4x120 kW racks, coolant pump trips and heat reuse",
        "What happens to the GPU temperatures when coolant pumps of an AI rack row trip, and how much of the heat can \
a district-heating heat pump take back? The plots show pump flows, GPU temperatures of four racks and the heat of \
the reuse exchanger, the dry cooler and the heat pump.\n\n\
Model: four 120 kW racks, each a two-resistor GPU package (th_delphi) with a synthetic training workload, on \
parallel cold plates (60 to 69 kPa rated, flow splits with 1/sqrt of the rating) and rack air at 25 °C; propylene \
glycol 30 % at 35 °C supply (inside liquid-cooling class W4, up to 45 °C); pumps A and B with check valves and a \
standby pump that a state machine ramps to 3000 rpm in 15 s when pump A's flow drops below 80 L/min. The return \
coolant passes the reuse exchanger of an R-1234ze(E) heat pump and then the dry cooler.\n\n\
Cases (trip between 300 and 308 s): (1) pump A trips: the standby takes over and the GPUs stay at or below 82 °C. \
(2) A and B trip, standby starts: the single pump delivers about 365 L/min instead of 570 and the GPUs peak near \
102 °C before recovering. (3) A and B trip and the standby fails: 85 °C is passed within 10 s of the stop and the \
GPUs reach about 235 °C by 600 s. Before the trip the cold plates take about 330 kW, some three quarters of the IT \
power; the heat pump takes about 71 kW of it (about 16 % of the IT power) and delivers 86 kW to the district tank \
at a COP of about 5.2.",
    );

    let t_sup = 308.15; // 35 °C ASHRAE W4 supply
    let t_amb = 298.15; // 25 °C outdoor / CRAH air

    // Synthetic AI training workload per 120 kW rack (64 GPUs × 1875 W peak / 400 W idle)
    let trace = generate_ai_training_trace(64, 400.0, 1875.0, 60.0, 0.65, 600.0, 5.0);
    let rack_power_fn = workload_to_fnspec(&trace);

    // ------------------------------------------------------------------ N+1 CDU pumps & closed-loop failover FSM
    let tank = b.add(
        "hyd_tank",
        "CDU_Tank",
        0.0,
        300.0,
        &[("fluid", ch("Propylene glycol 30 %")), ("T0", n(t_sup)), ("v_tank", n(150.0)), ("p", n(2.0))],
    );
    let suction = b.add("hyd_junction", "SuctionHeader", 160.0, 300.0, &[("vol", n(20.0)), ("T0", n(t_sup))]);
    let supply = b.add("hyd_junction", "SupplyHeader", 540.0, 300.0, &[("vol", n(20.0)), ("T0", n(t_sup))]);
    let ret = b.add("hyd_junction", "ReturnHeader", 1060.0, 300.0, &[("vol", n(20.0)), ("T0", n(t_sup + 8.0))]);

    let trip_sched = FnSpec::Table {
        pts: vec![[0.0, 3000.0], [300.0, 3000.0], [308.0, 1.0], [600.0, 1.0]],
    };

    let pump_a = b.add(
        "hyd_pump",
        "CDU_Pump_A",
        350.0,
        160.0,
        &[
            ("speed", f(trip_sched)),
            ("h0", n(18.0)),
            ("q_max", n(420.0)),
            ("q_bep", n(220.0)),
            ("eta_peak", n(0.72)),
            ("eta_motor", n(0.92)),
            ("no_reverse", yes()),
        ],
    );
    let pump_b = b.add(
        "hyd_pump",
        "CDU_Pump_B",
        350.0,
        300.0,
        &[
            ("speed", f(FnSpec::Table { pts: vec![[0.0, 3000.0], [300.0, 3000.0], [308.0, 3000.0], [600.0, 3000.0]] })),
            ("h0", n(18.0)),
            ("q_max", n(420.0)),
            ("q_bep", n(220.0)),
            ("eta_peak", n(0.72)),
            ("eta_motor", n(0.92)),
            ("no_reverse", yes()),
        ],
    );
    // the case sets the speed that pump B falls to
    if let Some(c) = b.p.comp_mut(pump_b) {
        c.fn_exprs.insert("speed.table.2.y".into(), "rpm_b".into());
        c.fn_exprs.insert("speed.table.3.y".into(), "rpm_b".into());
    }
    let pump_s = b.add(
        "hyd_pump",
        "CDU_Pump_Standby",
        350.0,
        440.0,
        &[
            ("speed", fc(0.0)),
            ("h0", n(18.0)),
            ("q_max", n(420.0)),
            ("q_bep", n(220.0)),
            ("eta_peak", n(0.72)),
            ("eta_motor", n(0.92)),
            ("no_reverse", yes()),
        ],
    );

    // Closed-loop N+1 failover control chain: Pump A flow drop -> FSM -> 200 rpm/s rate limiter -> Standby speed
    let flow_sens = b.add(
        "ctl_sensor",
        "PumpAFlowSensor",
        40.0,
        620.0,
        &[("meas", txt("CDU_Pump_A | flow")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(200.0))],
    );
    let failover_fsm = b.add(
        "ctl_state_machine",
        "CDU_FailoverFSM",
        210.0,
        620.0,
        &[
            ("states", txt("standby=0; active=3000")),
            ("initial_state", txt("standby")),
            ("transitions", txt("standby -> active when u1 < 80.0 and t > 20.0")),
            ("min_dwell", n(2.0)),
        ],
    );
    let ramp = b.add(
        "ctl_rate_limit",
        "StandbyRamp",
        380.0,
        620.0,
        &[("du_pos", n(200.0)), ("du_neg", n(-300.0)), ("y0", n(0.0)), ("init_from_input", no())],
    );
    let act_s = b.add(
        "ctl_actuator",
        "StandbyActuator",
        550.0,
        620.0,
        &[
            ("target", txt("CDU_Pump_Standby | speed")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", Value::Param("rpm_s_max".into())),
        ],
    );
    b.con(flow_sens, "out", failover_fsm, "in1");
    b.con(failover_fsm, "out", ramp, "in");
    b.con(ramp, "out", act_s, "in");

    b.con(tank, "node", suction, "node");
    for p in [pump_a, pump_b, pump_s] {
        b.con(suction, "node", p, "in");
        b.con(p, "out", supply, "node");
    }

    // ------------------------------------------------------------------ 4 parallel 120 kW AI racks (th_delphi + cold plates)
    for k in 0..4usize {
        let y = 40.0 + 175.0 * k as f32;
        let dp_kpa = 60.0 + 3.0 * k as f64;
        let cp = b.add(
            "hyd_cold_plate",
            &format!("Rack{}_ColdPlate", k + 1),
            800.0,
            y,
            &[
                ("mode", ch("Bench (rated conductance)")),
                ("ua", n(12_000.0)),
                ("q_rated", n(140.0)),
                ("dp_rated", n(dp_kpa)),
                ("lam", n(0.8)),
                ("vol", n(2000.0)),
                ("T0", n(t_sup)),
            ],
        );
        let plate_m = b.add("th_mass", &format!("Rack{}_PlateMass", k + 1), 800.0, y - 70.0, &[("c", n(4000.0)), ("T0", n(t_sup + 4.0))]);
        let gpus = b.add(
            "th_delphi",
            &format!("Rack{}_GPUs", k + 1),
            660.0,
            y - 70.0,
            &[
                ("mode", ch(DELPHI_MODES[0])),
                ("p_diss", f(rack_power_fn.clone())),
                ("c_j", n(5000.0)),
                ("T0", n(325.15)),
                ("r_jc", n(0.00028)),
                ("r_jb", n(0.0012)),
            ],
        );
        let air = b.add(
            "th_convection",
            &format!("Rack{}_AirCool", k + 1),
            520.0,
            y - 70.0,
            &[("h", n(150.0)), ("area", n(10.0)), ("Tf", fc(t_amb))],
        );

        b.con(supply, "node", cp, "in");
        b.con(cp, "out", ret, "node");
        b.con(cp, "heat", plate_m, "node");
        b.con(gpus, "case", plate_m, "node");
        b.con(gpus, "board", air, "surface");
    }

    // SAC305 GPU package thermal-cycling fatigue monitor on highest-Δp downstream rack (Rack 4)
    b.add(
        "ctl_life_solder",
        "GPU_SolderLife",
        240.0,
        780.0,
        &[
            ("meas", txt("Rack4_GPUs | temperature")),
            ("preset", ch(omp_core::life::monitor::SOLDER_PRESETS[2])),
            ("n_ref", n(3000.0)),
            ("dt_ref", n(165.0)),
            ("f_ref", n(24.0)),
            ("tmax_ref", n(398.15)),
            ("gate", n(1.0)),
            ("cycles_per_day", n(144.0)),
        ],
    );

    // ------------------------------------------------------------------ Dry cooler + waste-heat-reuse heat pump & district tank
    let dry_cooler = b.add(
        "hyd_hx",
        "DryCooler",
        1060.0,
        520.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(25_000.0)),
            ("share", n(0.25)),
            ("q_rated", n(560.0)),
            ("dp_rated", n(20.0)),
            ("T_air", fc(t_amb)),
            ("air_flow", fc(25.0)),
            ("air_rated", n(25.0)),
            ("vol", n(5000.0)),
        ],
    );
    let reuse_hx = b.add(
        "hyd_cold_plate",
        "HeatReuseHX",
        800.0,
        740.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(20_000.0)),
            ("q_rated", n(560.0)),
            ("dp_rated", n(15.0)),
            ("vol", n(5000.0)),
            ("T0", n(t_sup + 4.0)),
        ],
    );
    let reuse_wall = b.add("th_mass", "ReuseWall", 800.0, 880.0, &[("c", n(50_000.0)), ("T0", n(313.15))]);

    b.con(ret, "node", reuse_hx, "in");
    b.con(reuse_hx, "out", dry_cooler, "in");
    b.con(dry_cooler, "out", tank, "node");
    b.con(reuse_hx, "heat", reuse_wall, "node");

    // R-1234ze(E) district-heating booster heat pump harvesting pod waste heat into DistrictHeatTank
    let hp_comp = b.add(
        "ref_compressor",
        "ReuseHeatPump",
        380.0,
        1040.0,
        &[
            ("fluid", ch("R-1234ze(E)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(400.0)),
            ("eta_is", n(0.72)),
            ("eta_motor", n(0.92)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(4.0)),
            ("drive", ch("Speed over time")),
            ("rpm", fc(3000.0)),
        ],
    );
    let hp_cond = b.add(
        "ref_condenser",
        "DistrictHeatingCond",
        640.0,
        1040.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(18_000.0)),
            ("ua1", n(0.45)),
            ("vol", n(8.0)),
        ],
    );
    let hp_txv = b.add("ref_valve", "ReuseTXV", 920.0, 1040.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
    let hp_evap = b.add(
        "ref_evaporator",
        "ReuseEvap",
        800.0,
        960.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(15_000.0)),
            ("ua1", n(0.45)),
            ("vol", n(8.0)),
        ],
    );
    let dist_tank = b.add("th_mass", "DistrictHeatTank", 640.0, 1180.0, &[("c", n(8.0e5)), ("T0", n(338.15))]);
    let dist_load = b.add("th_conduction", "DistrictGridLoad", 840.0, 1180.0, &[("mode", ch("Thermal conductance")), ("g", n(12_000.0))]);
    let dist_ret = b.add("th_temperature", "DistrictReturn", 1040.0, 1180.0, &[("T", fc(333.15))]); // 60 °C return water

    b.con(hp_comp, "out", hp_cond, "in");
    b.con(hp_cond, "out", hp_txv, "in");
    b.con(hp_txv, "out", hp_evap, "in");
    b.con(hp_evap, "out", hp_comp, "in");
    b.con(hp_evap, "heat", reuse_wall, "node");
    b.con(hp_cond, "heat", dist_tank, "node");
    b.con(dist_tank, "node", dist_load, "a");
    b.con(dist_load, "b", dist_ret, "node");

    b.p.cases.cases = vec![
        Case::new("Pump A trips"),
        Case::new("A and B trip, standby starts"),
        Case::new("A and B trip, standby fails"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "rpm_b".into(),
            unit: "rpm".into(),
            description: "speed of pump B after t = 308 s".into(),
            values: vec![3000.0, 1.0, 1.0],
        },
        CaseParam {
            name: "rpm_s_max".into(),
            unit: "rpm".into(),
            description: "highest speed that the standby pump reaches".into(),
            values: vec![3200.0, 3200.0, 1.0],
        },
    ];

    b.note(80.0, -50.0, "4x120 kW AI pod: coolant pump trips, package cycling life and district-heat reuse");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 600.0;
    s.dt = 1.0;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}

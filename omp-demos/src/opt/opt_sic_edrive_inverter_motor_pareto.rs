use crate::prelude::*;
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};

/// 800 V SiC traction drive: which switching frequency and cooling give the best trade between drive efficiency and
/// SiC junction temperature? (Pareto optimization, Gaussian-process Matern-5/2 expected hypervolume improvement.)
///
/// Architecture (switching transient over 0.06 s, evaluation window [0.03, 0.06] s):
/// - 800 V DC bus -> three-phase switching SiC MOSFET inverter (1200 V / 360 A class, SVPWM, 0.5 us dead time,
///   `f_sw` in [8, 28] kHz, Foster network with case-to-ambient resistance `6 * (r_tim_inv + 1 / coolant_ua)`).
/// - 8-pole interior permanent-magnet motor (`R_s = 45 mOhm`, `L_d = 0.65 mH`, `L_q = 1.75 mH`, `psi_f = 85 mWb`)
///   under MTPA and field-weakening current control at 3000 rpm and 160 N m (50.3 kW), 3:1 reducer and road load.
/// - One liquid cooling loop at 45 C takes the motor copper loss (`StatorCore`, `CoolantLoop`) and, in the
///   junction-temperature formula, the inverter loss. The motor itself is not a design variable.
///
/// Hand checks at nominal (16 kHz, 0.12 K/W interface, 300 W/K): the MTPA point for 160 N m is 169 A peak
/// (120 A rms), copper loss `3 I^2 R_s` = 2.09 kW with the winding at 45 C, inverter loss 461 W (run),
/// `T_j = 45 + (461 + 2090) / 300 + 461 * (0.0097 + 0.12) = 113 C`, net efficiency 94.8 %.
///
/// The run (60 ms) is far shorter than the thermal time constants, so `T_j` is computed from the window-averaged
/// losses with the formula above; the inverter heat interface is left unwired.
pub fn build() -> Project {
    let mut b = B::new(
        "800 V SiC drive - switching frequency and cooling: efficiency versus junction temperature",
        "How high should an 800 V SiC traction inverter switch, and how much coolant does it need? A 50 kW drive \
(160 N·m at 3000 rpm): DC bus, switching three-phase SiC MOSFET inverter (SVPWM, 0.5 µs dead time), 8-pole \
interior permanent-magnet motor under MTPA and field-weakening control, 3:1 reducer and road load; a 45 °C liquid \
loop cools motor and inverter. Three design variables: switching frequency [f_sw] 8 to 28 kHz, module interface \
resistance [r_tim_inv] 0.05 to 0.35 K/W, coolant conductance [coolant_ua] 150 to 500 W/K. Objectives: net \
efficiency (pump power 30·(UA/150)^2.5 W included) and SiC junction temperature from the losses averaged over \
0.03 to 0.06 s; limits: T_j ≤ 135 °C, speed error ≤ 15 rpm, torque ripple ≤ 2 N·m rms (ripple falls as 1/f_sw).\n\n\
Nominal (16 kHz, 0.12 K/W, 300 W/K): 120 A rms, copper loss 2.09 kW, inverter loss 461 W, T_j 113 °C, \
efficiency 94.8 %. Optimum front (60 evaluations): switching frequency ends at the ripple limit (about 9 kHz) and \
the interface at its lower bound of 0.05 K/W, because both improve efficiency and temperature together; only the \
coolant flow is a trade, from 95.3 % at 84 °C (150 W/K) to 94.3 % at 73 °C (490 W/K). The motor is the same in \
every design, so this is inverter and cooling design, not motor design.\n\n\
The junction temperature is evaluated from the averaged losses with a steady-state formula: the 60 ms run is far \
shorter than the thermal time constants.",
    );

    b.note(
        40.0,
        -60.0,
        "800 V DC Bus -> SiC Switching Inverter (f_sw, R_tim) + MTPA FOC -> 8-pole IPM -> 3:1 Reducer & Load; shared liquid cooling below",
    );

    // ------------------------------------------------------------------ 800 V electrical & drive lane
    let vdc = b.add("el_vsource", "BatteryBus800V", 40.0, 140.0, &[("dc", n(800.0))]);
    let gnd = b.add("el_ground", "GND", 40.0, 290.0, &[]);
    let inv = b.add(
        "el_inverter3",
        "SiC_Inverter",
        240.0,
        140.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("MOSFET")),
            ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)")),
            ("fsw", Value::Param("f_sw".into())),
            ("dead", n(0.5e-6)),
            ("carrier", ch("Triangle (centre aligned)")),
            ("modulation", ch("SVPWM (min-max injection)")),
            ("vdc_nom", n(800.0)),
            ("thermal", yes()),
            ("r_ca", Value::Param("6.0 * (r_tim_inv + 1.0 / coolant_ua)".into())),
        ],
    );
    let motor = b.add(
        "el_pmsm",
        "IPM_Motor",
        460.0,
        140.0,
        &[
            ("preset", ch("Custom")),
            ("pp", i(4)),
            ("rs", n(0.045)),
            ("ld", n(0.65e-3)),
            ("lq", n(1.75e-3)),
            ("psif", n(0.085)),
            ("thermal", no()),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );
    let foc = b.add(
        "el_foc",
        "FOC_Drive",
        350.0,
        10.0,
        &[
            ("mode", ch("Speed")),
            (
                "ref",
                f(FnSpec::Table {
                    pts: vec![[0.0, 2600.0], [0.012, 3000.0], [0.06, 3000.0]],
                }),
            ),
            ("alpha_c", n(600.0)),
            ("alpha_s", n(80.0)),
            ("j_est", n(0.030)),
            ("i_max", n(280.0)),
            ("mtpa", yes()),
            ("fw", yes()),
        ],
    );

    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inv, "dcn", gnd, "p");
    b.con(inv, "a", motor, "a");
    b.con(inv, "b", motor, "b");
    b.con(inv, "c", motor, "c");
    b.con(foc, "meas", motor, "sense");
    b.con(foc, "cmd", inv, "cmd");

    // ------------------------------------------------------------------ 3:1 drivetrain & road-load lane
    let w0_motor = 2600.0 * std::f64::consts::PI / 30.0;
    let m_shaft = b.add(
        "shaft",
        "MotorShaft",
        650.0,
        140.0,
        &[("inertia", n(0.020)), ("speed0", n(w0_motor))],
    );
    let gear = b.add(
        "gear",
        "Reducer3to1",
        820.0,
        140.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Helical")),
            ("internal", no()),
            ("teeth_in", i(20)),
            ("teeth_out", i(60)),
            ("module_mm", n(2.5)),
            ("pressure_angle_deg", n(20.0)),
            ("helix_angle_deg", n(20.0)),
            ("face_width_mm", n(32.0)),
            ("backlash_mm", n(0.08)),
            ("tip_relief_um", n(12.0)),
            ("tip_relief_b_um", n(10.0)),
            ("profile_crowning_um", n(4.0)),
            ("lead_crowning_um", n(8.0)),
        ],
    );
    let w_shaft = b.add(
        "shaft",
        "OutputShaft",
        990.0,
        140.0,
        &[("inertia", n(0.090)), ("speed0", n(-w0_motor / 3.0))],
    );
    let load = b.add(
        "torque_source",
        "RoadLoad",
        1160.0,
        140.0,
        &[("torque", f(FnSpec::Step { t0: 0.005, y0: 0.0, t1: 0.015, y1: 480.0 }))],
    );

    b.con(motor, "shaft", m_shaft, "shaft");
    b.con(gear, "in", m_shaft, "shaft");
    b.con(gear, "out", w_shaft, "shaft");
    b.con(load, "out", w_shaft, "shaft");

    // ------------------------------------------------------------------ Shared liquid cooling thermal lane
    let t_cool = 318.15; // 45 C glycol coolant
    let stator = b.add(
        "th_mass",
        "StatorCore",
        460.0,
        320.0,
        &[("mode", ch("Heat capacity")), ("c", n(12000.0)), ("T0", n(t_cool))],
    );
    let cool = b.add(
        "th_convection",
        "CoolantLoop",
        680.0,
        320.0,
        &[("h", Value::Param("coolant_ua".into())), ("area", n(1.0)), ("Tf", fc(t_cool))],
    );
    b.con(motor, "heat", stator, "node");
    b.con(stator, "node", cool, "surface");

    // ------------------------------------------------------------------ Case Setup parameters & Bayesian Pareto optimization
    b.p.cases.cases = vec![Case::new("Nominal (16 kHz, 0.12 K/W TIM, 300 W/K coolant)")];
    b.p.cases.params = vec![
        CaseParam {
            name: "f_sw".into(),
            unit: "Hz".into(),
            description: "SiC inverter PWM switching frequency".into(),
            values: vec![16.0e3],
        },
        CaseParam {
            name: "r_tim_inv".into(),
            unit: "K/W".into(),
            description: "SiC power module TIM thermal resistance".into(),
            values: vec![0.12],
        },
        CaseParam {
            name: "coolant_ua".into(),
            unit: "W/K".into(),
            description: "shared liquid cooling loop thermal conductance".into(),
            values: vec![300.0],
        },
    ];

    // Windowed steady-state [0.03, 0.06] s DC bus power and inverter total loss (exact micro-step integral differences).
    // Converter switching losses are drawn from the DC link by `LossSum`, so `p_bus_win` already includes
    // motor electrical input + inverter conduction loss + inverter switching loss.
    let p_bus_win = "((at_time(\"BatteryBus800V.energy delivered\", 0.06) - at_time(\"BatteryBus800V.energy delivered\", 0.03)) / 0.03)";
    let p_inv_win = "((0.06 * at_time(\"SiC_Inverter.total total loss (average)\", 0.06) - 0.03 * at_time(\"SiC_Inverter.total total loss (average)\", 0.03)) / 0.03)";
    let p_pump_expr = "(30.0 * pow(coolant_ua / 150.0, 2.5))";

    let eff_expr = format!(
        "100.0 * mean(\"IPM_Motor.mechanical power\", 0.03, 0.06) / ({p_bus_win} + {p_pump_expr})"
    );
    let tj_ss_expr = format!(
        "45.0 + ({p_inv_win} + mean(\"IPM_Motor.copper loss\", 0.03, 0.06)) / coolant_ua + {p_inv_win} * (0.009722 + r_tim_inv)"
    );

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "f_sw".into(),
                kind: VarKind::Continuous { lo: 8.0e3, hi: 28.0e3, log_scale: false },
                unit: "Hz".into(),
                initial: Some(16.0e3),
            },
            DesignVar {
                param: "r_tim_inv".into(),
                kind: VarKind::Continuous { lo: 0.05, hi: 0.35, log_scale: false },
                unit: "K/W".into(),
                initial: Some(0.12),
            },
            DesignVar {
                param: "coolant_ua".into(),
                kind: VarKind::Continuous { lo: 150.0, hi: 500.0, log_scale: false },
                unit: "W/K".into(),
                initial: Some(300.0),
            },
        ],
        objectives: vec![
            Objective {
                name: "Net drive efficiency".into(),
                expr: eff_expr,
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "%".into(),
            },
            Objective {
                name: "Steady-state SiC junction temperature".into(),
                expr: tj_ss_expr.clone(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "°C".into(),
            },
        ],
        constraints: vec![
            Constraint {
                name: "SiC junction temperature <= 135 C".into(),
                expr: tj_ss_expr,
                op: CmpOp::Le,
                limit: 135.0,
                tol: 0.0,
            },
            Constraint {
                name: "Speed tracking error <= 15 rpm".into(),
                expr: "abs(mean(\"IPM_Motor.speed (rpm)\", 0.03, 0.06) - 3000.0)".into(),
                op: CmpOp::Le,
                limit: 15.0,
                tol: 0.0,
            },
            Constraint {
                name: "Torque ripple <= 2 N.m rms".into(),
                expr: "sqrt(max(0.0, pow(rms(\"IPM_Motor.electromagnetic torque\", 0.03, 0.06), 2) \
                       - pow(mean(\"IPM_Motor.electromagnetic torque\", 0.03, 0.06), 2)))"
                    .into(),
                op: CmpOp::Le,
                limit: 2.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 60,
            seed: 42,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.circuit.step = 2e-6;
    s.t_end = 0.06;
    s.dt = 2e-5;
    s.out_dt = 5e-6; // several samples per carrier period
    b.p
}

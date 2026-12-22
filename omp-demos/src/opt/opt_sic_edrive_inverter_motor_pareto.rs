use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// 800 V SiC electric traction drive electro-thermal co-design Pareto optimization:
/// net system efficiency versus steady-state SiC MOSFET junction temperature (GP Matern-5/2 EHVI).
///
/// Architecture (Transient switching study over 0.06 s, steady evaluation window [0.03, 0.06] s):
/// - 800 V DC traction bus -> 3-phase switching 1200 V / 360 A SiC MOSFET inverter (`SiC_Inverter`,
///   SVPWM, 0.5 us dead time, switching frequency `f_sw` in [8, 28] kHz, per-device Foster thermal network
///   with case-to-ambient resistance `r_ca = 6 * (r_tim_inv + 1 / coolant_ua)`).
/// - 8-pole interior permanent-magnet synchronous traction motor (`IPM_Motor`, p = 4, R_s = 45 mOhm,
///   L_d = 0.65 mH, L_q = 1.75 mH, psi_f = 85 mWb) controlled by MTPA + field-weakening FOC (`FOC_Drive`)
///   tracking 3000 rpm against a 3:1 gear reducer and -480 N*m wheel load (-160 N*m at motor shaft ->
///   P_mech = 160 * 314.16 = 50.27 kW).
/// - Shared liquid cooling loop: motor stator losses heat `StatorCore` cooled by `CoolantLoop`
///   (`h = coolant_ua`, `area = 1.0 m^2`, `Tf = 45 C = 318.15 K`), while inverter module losses reject
///   through TIM resistance `r_tim_inv` [K/W] and `coolant_ua` [W/K].
///
/// Analytic checks at nominal (f_sw = 16 kHz, r_tim_inv = 0.12 K/W, coolant_ua = 300 W/K, T_cool = 45 C):
/// - Mechanical output power: P_mech = 160 N*m * (3000 * pi / 30) = 50.27 kW (I_rms ~ 134 A under MTPA).
/// - Motor stator copper loss: P_cu = 3 * I_rms^2 * R_s ~ 2.42 kW.
/// - SiC inverter losses (Generic 1200 V / 360 A module: R_ds,on = 6.67 mOhm @ 25 C, E_sw,ref = 7.44 mJ
///   at 240 A / 800 V): conduction P_cond ~ 3 * I_rms^2 * R_ds,on ~ 390 W, switching P_sw = E_sw * f_sw
///   scales linearly with f_sw (~84 W at 8 kHz, ~168 W at 16 kHz, ~294 W at 28 kHz), giving P_inv ~ 560 W.
/// - Steady-state SiC junction temperature:
///   T_j = T_cool + (P_inv + P_cu) / coolant_ua + P_inv * (R_jc / 6 + r_tim_inv)
///   with R_jc = 0.0583 K/W per switch (0.00972 K/W module equivalent) -> T_j ~ 45 + 10 + 73 = 128 C <= 135 C.
/// - The run (60 ms) is far shorter than the thermal time constants, so T_j is evaluated from the window-averaged losses with the
///   formula above (the inverter heat interface is deliberately unwired); the circuit's own Foster model only supplies the
///   temperature feedback of R_ds,on.
/// - Coolant pump parasitic power scales as P_pump = 30 * (coolant_ua / 150)^2.5 W (30 W at 150 W/K up to
///   610 W at 500 W/K), creating a genuine Pareto trade-off between maximizing net drive efficiency (~93-94.5 %)
///   and minimizing SiC junction temperature (~79-135 C).
pub fn build() -> Project {
    let mut b = B::new(
        "800 V SiC electric drive co-design - efficiency versus junction temperature (Pareto)",
        "Electro-thermal co-design of a 50 kW, 800 V SiC electric traction drive: 800 V DC battery bus → \
switching 1200 V / 360 A three-phase SiC MOSFET inverter (SVPWM, 0.5 µs dead time, Foster junction thermal \
model) → 8-pole interior permanent-magnet (IPM) traction motor (p = 4, R_s = 45 mΩ, L_d = 0.65 mH, \
L_q = 1.75 mH, ψ_f = 85 mWb) under MTPA + field-weakening FOC → 3:1 gear reducer → 480 N·m road load \
(160 N·m at the motor shaft, 50.27 kW at 3000 rpm). Stator winding copper losses heat StatorCore, which \
shares a 45 °C liquid cooling loop (conductance [coolant_ua]) with the SiC module TIM ([r_tim_inv]).\n\n\
Bayesian multi-objective optimization (GP Matérn-5/2 EHVI, 24 evaluations) sweeps inverter switching frequency \
[f_sw] in [8, 28] kHz, module TIM thermal resistance [r_tim_inv] in [0.05, 0.35] K/W, and shared liquid-cooling \
conductance [coolant_ua] in [150, 500] W/K to trace the Pareto front between maximizing net drive efficiency \
(including coolant pumping parasitic power P_pump = 30·(UA/150)^2.5 W) and minimizing steady-state SiC junction \
temperature over the [0.03, 0.06] s steady-state window, subject to T_j ≤ 135.0 °C (derated below the 175 °C SiC \
limit) and speed tracking error ≤ 15 rpm.\n\n\
Analytic check: switching loss scales linearly with switching frequency (P_sw = E_sw·f_sw, ≈ 84 W at 8 kHz to \
≈ 294 W at 28 kHz), conduction loss is P_cond ≈ 3·I_rms²·R_ds,on(T_j) ≈ 390 W at I_rms ≈ 134 A, motor copper loss \
is P_cu = 3·I_rms²·R_s ≈ 2.42 kW, and steady-state junction temperature follows \
T_j = T_cool + (P_inv + P_cu)/UA + P_inv·(R_jc/6 + R_tim). At nominal (16 kHz, 0.12 K/W TIM, 300 W/K coolant): \
P_mech = 50.27 kW, P_inv ≈ 560 W, T_j ≈ 128 °C (≤ 135 °C), and net drive efficiency ≈ 93.8 %.\n\n\
Thermal modelling choice: the run is an electrical-time-scale study (60 ms), much shorter than the thermal time constants of the \
module and the stator (the 12 kJ/K StatorCore with 300 W/K has τ ≈ 40 s), so the junction temperature is not read from the \
simulated thermal states. The inverter heat interface is left unwired: the switching model keeps its own Foster junction model on \
the equivalent case-to-ambient resistance r_ca = 6·(r_tim_inv + 1/coolant_ua) (a screening value), the inverter losses are the \
run-averaged 'total loss (average)' of the converter, and the steady-state T_j above is evaluated from those losses and the \
motor copper loss with the given thermal resistances. Wire the inverter heat interface to a thermal network for a transient \
thermal study.",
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
        &[("ratio", n(-1.0 / 3.0)), ("teeth_in", i(20)), ("teeth_out", i(60))],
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
    b.p.cases.cases = vec![Case { name: "Nominal (16 kHz, 0.12 K/W TIM, 300 W/K coolant)".into(), active: true }];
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
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 24,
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
    s.out_dt = 2e-5;
    b.p
}

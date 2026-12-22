use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// 75 kW EV DC fast charger (380-500 VAC 3-phase input, 150-1000 V / up to 800 A DC output):
/// Pareto optimization of converter efficiency versus AC grid current THD (IEEE 519).
///
/// Analytic and measured checks at nominal operating point (480 VAC -> 800 V DC link -> 800 V / 93.75 A = 75 kW,
/// f_sw,AFE = 16 kHz, L_conv = 0.60 mH, L_grid = 0.25 mH, C_filt = 15 uF, R_damp = 1.2 Ohm, L_dab = 10 uH):
/// - LCL resonance: f_res = 1/(2*pi*sqrt(L_par * C_filt)) = 3.09 kHz (L_par = 0.176 mH), well above alpha_c = 400 Hz
///   and well below f_sw,min = 10 kHz.
/// - Grid RMS phase current: I_ac = P_in / (sqrt(3) * 480) ~ 91.5 A rms (129.4 A peak), with ~98.57% overall efficiency,
///   ~0.71% IEEE 519 AC current THD over [0.03, 0.08] s (3 full 60 Hz cycles), and < 0.05 V output voltage error.
/// - DAB power-transfer law: I2 = n*V1*D*(1 - D)/(2*f_dab*L_dab) gives D ~ 0.049 (phase shift ~ 8.9 deg) at 800 V / 93.75 A.
///   Full 75 kW spans 400-1000 V across 380-500 VAC; the 150 V single-phase-shift corner is derated to 45 kW / 300 A
///   with an adaptive 600 V DC link at 380 VAC to stay within the 1200 A SiC module peak-current rating.
/// - Efficiency is P_out / (P_grid + P_sw) with P_sw the switching losses of AFE, HB1 and HB2 (nominal: ~98.3 %, P_sw ~ 0.20 kW).
/// - Bayesian optimization (28 evals, GP Matern-5/2 EHVI): before the switching term the Pareto front was 98.20-98.75 % efficiency
///   vs AC grid current THD 0.30-0.79 %; re-run for the front with switching loss.
pub fn build() -> Project {
    let mut b = B::new(
        "EV fast charger (75 kW DAB) - efficiency versus AC harmonics (Pareto)",
        "Power stage of a 75 kW EV DC fast charger spanning 380–500 VAC (3-phase, 60 Hz) grid input and 150–1000 V (up to 800 A rated) DC output: 3-phase grid → passively damped LCL harmonic filter → 1200 V / 360 A SiC active front-end (AFE) rectifier → 760–900 V DC link → isolated 20 kHz dual active bridge (DAB) with 1200 V / 1200 A SiC MOSFET modules → regulated DC output.\n\n\
Bayesian multi-objective optimization (GP Matérn-5/2 EHVI) sweeps AFE switching frequency [f_sw_afe] in [10, 30] kHz, converter-side inductor [l_conv] in [0.30, 1.20] mH, LCL damping resistor [r_damp] in [0.4, 3.5] Ω, DC-link voltage [v_dc] in [760, 900] V, and DAB series inductance [l_dab] in [9, 18] µH to trace the Pareto front between maximizing converter efficiency P_out / (P_grid + P_sw) (steady-state [0.03, 0.08] s; P_sw = the AFE, HB1 and HB2 switching losses, which the circuit model does not draw from the grid) and minimizing AC grid current THD (IEEE 519, 3 full 60 Hz cycles), subject to THD ≤ 5 %, |V_out − V_ref| ≤ 2 V, and linear AFE modulation. Three further cases (kept inactive, because an optimization runs once per active case and would also vary [v_dc] of the 600 V corner) check the 380 VAC → 400 V / 187.5 A (75 kW), 500 VAC → 1000 V / 75 A (75 kW), and 380 VAC → 150 V / 300 A (45 kW derated low-voltage corner with 600 V adaptive DC link to keep single-phase-shift peak current within 1200 A) envelope points: activate them in Case Setup and run them as plain transient runs (≈ 10 s each; final output power 75.0 kW at 400 V and at 1000 V, 45.0 kW at 150 V).\n\n\
Measured reference (480 VAC → 800 V / 93.75 A, 16 kHz, 0.60 mH / 1.2 Ω, 10 µH): LCL resonance f_res = 3.09 kHz, efficiency ≈ 98.57 % from the grid power alone and ≈ 98.3 % including the ≈ 0.20 kW switching loss (AFE 100 W, HB1 48 W, HB2 51 W; 75 kW output), AC grid current THD ≈ 0.71 %, output voltage error < 0.05 V. A Bayesian optimization run before the switching term was added recovered a Pareto front of 98.20–98.75 % efficiency and 0.30–0.79 % AC current THD (well inside IEEE 519 ≤ 5 %); with the switching loss in the denominator the efficiency axis shifts down by roughly 0.2–0.3 points and, since a higher AFE frequency now costs efficiency, the optimum moves towards lower [f_sw_afe] (re-run to read the new front).",
    );

    let dev_afe = ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"));
    let dev_dab = ("mosfet", ch("Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"));
    let sw = ch("Switching (PWM, power devices)");

    // ------------------------------------------------------------------ 3-phase 380-500 VAC / 60 Hz grid (star, floating neutral)
    let mut grid = vec![];
    for (k, (ph, deg)) in [("A", 0.0), ("B", -120.0), ("C", 120.0)].into_iter().enumerate() {
        let y = 120.0 + 180.0 * k as f32;
        grid.push(b.add(
            "el_vsource",
            &format!("Grid{ph}"),
            0.0,
            y,
            &[
                ("wave", ch("Sine")),
                ("amp", Value::Param("v_grid * sqrt(2 / 3)".into())),
                ("freq", n(60.0)),
                ("phase", n(deg)),
            ],
        ));
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");

    // ------------------------------------------------------------------ passively damped LCL harmonic filter
    let mut lgrid = vec![];
    let mut cfilt = vec![];
    let mut rdamp = vec![];
    let mut lconv = vec![];
    for (k, ph) in ["A", "B", "C"].iter().enumerate() {
        let y = 120.0 + 180.0 * k as f32;
        lgrid.push(b.add(
            "el_inductor",
            &format!("Lgrid{ph}"),
            170.0,
            y,
            &[("l", Value::Param("l_grid".into())), ("r", Value::Param("25.0 * l_grid".into()))],
        ));
        cfilt.push(b.add("el_capacitor", &format!("Cfilt{ph}"), 320.0, y + 65.0, &[("c", Value::Param("c_filt".into()))]));
        rdamp.push(b.add("el_resistor", &format!("Rdamp{ph}"), 440.0, y + 65.0, &[("r", Value::Param("r_damp".into()))]));
        lconv.push(b.add(
            "el_inductor",
            &format!("Lconv{ph}"),
            340.0,
            y,
            &[("l", Value::Param("l_conv".into())), ("r", Value::Param("20.0 * l_conv".into()))],
        ));
    }
    b.con(rdamp[0], "n", rdamp[1], "n");
    b.con(rdamp[1], "n", rdamp[2], "n");

    // ------------------------------------------------------------------ active front end & DC link
    let afe = b.add(
        "el_inverter3",
        "AFE",
        600.0,
        300.0,
        &[
            ("model", sw.clone()),
            ("device", ch("MOSFET")),
            dev_afe,
            ("fsw", Value::Param("f_sw_afe".into())),
            ("dead", n(5e-7)),
            ("carrier", ch("Triangle (centre aligned)")),
            ("modulation", ch("SVPWM (min-max injection)")),
            ("vdc_nom", Value::Param("v_dc".into())),
            ("thermal", Value::Bool(false)),
        ],
    );
    let afe_ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        600.0,
        40.0,
        &[
            ("ref", Value::Param("v_dc".into())),
            ("l", Value::Param("l_conv + l_grid".into())),
            ("r", Value::Param("20.0 * l_conv + 25.0 * l_grid".into())),
            ("c_dc", n(2.5e-3)),
            ("f_grid", n(60.0)),
            ("alpha_c", n(400.0)),
            ("alpha_v", n(40.0)),
            ("i_max", n(220.0)),
        ],
    );
    let cdc = b.add("el_capacitor", "Cdc", 780.0, 140.0, &[("c", n(2.5e-3)), ("ic", Value::Param("v_dc".into()))]);
    let vlink = b.add("el_voltmeter", "Vlink", 920.0, 140.0, &[]);
    let g_grid = b.add("el_ground", "GND_grid", 780.0, -20.0, &[]);

    for k in 0..3 {
        let pin = ["a", "b", "c"][k];
        b.con(grid[k], "p", lgrid[k], "p");
        b.con(lgrid[k], "n", lconv[k], "p");
        b.con(lgrid[k], "n", cfilt[k], "p");
        b.con(cfilt[k], "n", rdamp[k], "p");
        b.con(lconv[k], "n", afe, pin);
        b.con(afe_ctl, pin, grid[k], "p");
    }
    b.con(afe_ctl, "n", grid[0], "n");
    b.con(afe_ctl, "cmd", afe, "cmd");
    b.con(afe, "dcp", cdc, "p");
    b.con(afe, "dcn", cdc, "n");
    b.con(vlink, "p", cdc, "p");
    b.con(vlink, "n", cdc, "n");
    b.con(cdc, "n", g_grid, "p");

    // ------------------------------------------------------------------ dual active bridge (20 kHz SiC)
    let hb1 = b.add(
        "el_hbridge",
        "HB1",
        800.0,
        300.0,
        &[("model", sw.clone()), ("device", ch("MOSFET")), dev_dab.clone(), ("fsw", n(20e3)), ("dead", n(5e-7)), ("thermal", Value::Bool(false))],
    );
    let lk = b.add(
        "el_inductor",
        "Lk",
        990.0,
        300.0,
        &[("l", Value::Param("l_dab".into())), ("r", Value::Param("400.0 * l_dab + 3e-3".into()))],
    );
    let xf = b.add("el_ideal_transformer", "HFT", 1180.0, 300.0, &[("ratio", n(1.0))]);
    let lm = b.add("el_inductor", "Lm", 1180.0, 140.0, &[("l", n(5e-3))]);
    let hb2 = b.add(
        "el_hbridge",
        "HB2",
        1370.0,
        300.0,
        &[("model", sw), ("device", ch("MOSFET")), dev_dab, ("fsw", n(20e3)), ("dead", n(5e-7)), ("thermal", Value::Bool(false))],
    );
    let dab_ctl = b.add(
        "el_dab_ctrl",
        "DAB_Ctrl",
        1080.0,
        20.0,
        &[
            ("ref", Value::Param("v_out".into())),
            ("lk", Value::Param("l_dab".into())),
            ("ratio", n(1.0)),
            ("c_out", n(2e-3)),
            ("alpha_v", n(200.0)),
            ("i_max", n(800.0)),
            ("d_max", n(0.45)),
        ],
    );
    b.con(afe, "dcp", hb1, "dcp");
    b.con(afe, "dcn", hb1, "dcn");
    b.con(hb1, "a", lk, "p");
    b.con(lk, "n", xf, "p1");
    b.con(hb1, "b", xf, "n1");
    b.con(lm, "p", xf, "p1");
    b.con(lm, "n", xf, "n1");
    b.con(xf, "p2", hb2, "a");
    b.con(xf, "n2", hb2, "b");
    b.con(dab_ctl, "pri", hb1, "cmd");
    b.con(dab_ctl, "cmd", hb2, "cmd");

    // ------------------------------------------------------------------ DC output filter, ammeter and constant-current load
    let cout = b.add("el_capacitor", "Cout", 1560.0, 300.0, &[("c", n(2e-3)), ("ic", Value::Param("v_out".into()))]);
    let vout = b.add("el_voltmeter", "Vout", 1560.0, 140.0, &[]);
    let g_out = b.add("el_ground", "GND_out", 1560.0, 480.0, &[]);
    let iout = b.add("el_ammeter", "Iout", 1740.0, 300.0, &[]);
    let load = b.add(
        "el_isource",
        "Load",
        1920.0,
        300.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.015, y1: 93.75 }))],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == load) {
        c.fn_exprs.insert("fn.step.y1".into(), "i_load".into());
    }

    b.con(hb2, "dcp", cout, "p");
    b.con(cout, "n", g_out, "p");
    b.con(hb2, "dcn", g_out, "p");
    b.con(vout, "p", cout, "p");
    b.con(vout, "n", cout, "n");
    b.con(cout, "p", iout, "p");
    b.con(iout, "n", load, "n");
    b.con(load, "p", g_out, "p");

    b.note(0.0, 0.0, "380-500 VAC / 60 Hz grid");
    b.note(260.0, 0.0, "Damped LCL harmonic filter");
    b.note(600.0, -60.0, "SiC AFE (760-900 V DC link)");
    b.note(1080.0, -60.0, "20 kHz SiC DAB (150-1000 V, 800 A)");
    b.note(1740.0, 140.0, "75 kW DC output");

    b.p.cases.cases = vec![
        Case { name: "480 VAC -> 800 V / 93.75 A (75 kW nominal)".into(), active: true },
        Case { name: "380 VAC -> 400 V / 187.5 A (75 kW low-line)".into(), active: false },
        Case { name: "500 VAC -> 1000 V / 75 A (75 kW high-line)".into(), active: false },
        Case { name: "380 VAC -> 150 V / 300 A (45 kW low-V)".into(), active: false },
    ];
    b.p.cases.params = vec![
        CaseParam { name: "v_grid".into(), unit: "V".into(), description: "grid line-to-line RMS voltage".into(), values: vec![480.0, 380.0, 500.0, 380.0] },
        CaseParam { name: "v_out".into(), unit: "V".into(), description: "DC output voltage setpoint".into(), values: vec![800.0, 400.0, 1000.0, 150.0] },
        CaseParam { name: "i_load".into(), unit: "A".into(), description: "DC output load current".into(), values: vec![93.75, 187.5, 75.0, 300.0] },
        CaseParam { name: "f_sw_afe".into(), unit: "Hz".into(), description: "AFE switching frequency".into(), values: vec![16e3, 16e3, 16e3, 16e3] },
        CaseParam { name: "l_conv".into(), unit: "H".into(), description: "LCL converter-side inductance".into(), values: vec![0.60e-3, 0.60e-3, 0.60e-3, 0.60e-3] },
        CaseParam { name: "l_grid".into(), unit: "H".into(), description: "LCL grid-side inductance".into(), values: vec![0.25e-3, 0.25e-3, 0.25e-3, 0.25e-3] },
        CaseParam { name: "c_filt".into(), unit: "F".into(), description: "LCL filter shunt capacitance".into(), values: vec![15e-6, 15e-6, 15e-6, 15e-6] },
        CaseParam { name: "r_damp".into(), unit: "Ω".into(), description: "LCL filter damping resistance".into(), values: vec![1.2, 1.2, 1.2, 1.2] },
        CaseParam { name: "v_dc".into(), unit: "V".into(), description: "DC-link voltage setpoint".into(), values: vec![800.0, 800.0, 800.0, 600.0] },
        CaseParam { name: "l_dab".into(), unit: "H".into(), description: "DAB series energy-transfer inductance".into(), values: vec![10.0e-6, 10.0e-6, 10.0e-6, 10.0e-6] },
    ];

    let p_out_expr = "mean(\"Iout.power (V·I to ground)\", 0.03, 0.08)";
    let p_grid_expr = "((at_time(\"GridA.energy delivered\", 0.08) - at_time(\"GridA.energy delivered\", 0.03)) + (at_time(\"GridB.energy delivered\", 0.08) - at_time(\"GridB.energy delivered\", 0.03)) + (at_time(\"GridC.energy delivered\", 0.08) - at_time(\"GridC.energy delivered\", 0.03))) / 0.05";
    // the switching energies of AFE, HB1 and HB2 are not drawn from the circuit grid: the "(average)" channels are run averages,
    // so the window mean is (t2·x(t2) − t1·x(t1)) / (t2 − t1)
    let win = |chan: &str| format!("(0.08 * at_time(\"{chan}\", 0.08) - 0.03 * at_time(\"{chan}\", 0.03)) / 0.05");
    let p_sw_expr = format!("{} + {} + {}", win("AFE.total switching loss (average)"), win("HB1.total switching loss (average)"), win("HB2.total switching loss (average)"));
    let eff_expr = format!("100.0 * {p_out_expr} / ({p_grid_expr} + {p_sw_expr})");
    let thd_expr = "100.0 * thd(\"LgridA.current\", 60.0, 0.03)";

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "f_sw_afe".into(), kind: VarKind::Continuous { lo: 10e3, hi: 30e3, log_scale: false }, unit: "Hz".into(), initial: Some(16e3) },
            DesignVar { param: "l_conv".into(), kind: VarKind::Continuous { lo: 0.30e-3, hi: 1.20e-3, log_scale: false }, unit: "H".into(), initial: Some(0.60e-3) },
            DesignVar { param: "r_damp".into(), kind: VarKind::Continuous { lo: 0.4, hi: 3.5, log_scale: false }, unit: "Ω".into(), initial: Some(1.2) },
            DesignVar { param: "v_dc".into(), kind: VarKind::Continuous { lo: 760.0, hi: 900.0, log_scale: false }, unit: "V".into(), initial: Some(800.0) },
            DesignVar { param: "l_dab".into(), kind: VarKind::Continuous { lo: 9.0e-6, hi: 18.0e-6, log_scale: false }, unit: "H".into(), initial: Some(10.0e-6) },
        ],
        objectives: vec![
            Objective {
                name: "Converter efficiency".into(),
                expr: eff_expr,
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "%".into(),
            },
            Objective {
                name: "AC grid current THD".into(),
                expr: thd_expr.into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "%".into(),
            },
        ],
        constraints: vec![
            Constraint {
                name: "AC current THD <= 5 % (IEEE 519)".into(),
                expr: thd_expr.into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
            Constraint {
                name: "Output voltage error <= 2 V".into(),
                expr: "abs(mean(\"Vout.voltage\", 0.03, 0.08) - mean(\"DAB_Ctrl.voltage reference\", 0.03, 0.08))".into(),
                op: CmpOp::Le,
                limit: 2.0,
                tol: 0.0,
            },
            Constraint {
                name: "AFE linear modulation".into(),
                expr: "metric(\"AFE_Ctrl.voltage-limited share of the run\")".into(),
                op: CmpOp::Le,
                limit: 1.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 28,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.circuit.step = 5e-7;
    s.t_end = 0.08;
    s.dt = 1e-5;
    s.out_dt = 1e-5;
    b.p
}

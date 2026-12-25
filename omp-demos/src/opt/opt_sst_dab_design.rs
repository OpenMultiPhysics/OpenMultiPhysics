use crate::circuit::el_sst_ev_dcfc::{sst_cell, Cell, Load};
use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// DAB stage of the 4.16 kV SST charger cell (9 cells, 462 V line-line per cell, 800 V DC link) charging a 400 V pack at
/// 50 A per cell: Bayesian optimization of the HF-transformer turns ratio, the series inductance and the DAB switching
/// frequency for the best converter efficiency.
///
/// Theory for the optimum: the circulating (reactive) current of a dual active bridge vanishes when the bridge voltages
/// match, n·V₂ = V₁, i.e. n = 800 V / 410 V ≈ 1.95 at the 400 V operating point (the fixed n = 0.8 of the 150-1000 V
/// cases is matched at 1000 V only, V₂' = 328 V against 800 V at 410 V). Power law I₂ = n·V₁·D·(1 − D)/(2·f·L): at
/// n = 1.95, f = 20 kHz, L = 50 µH, I₂ = 50 A gives D·(1 − D) = 0.064 (D = 0.068, 12°). The Lk current is then
/// ≈ 28 A rms against ≈ 86 A rms at n = 0.8, and the efficiency 98.0 % against 96.4 %. f and L enter the power law
/// only as f·L; a smaller f·L lowers D and the peak of the Lk current, a higher f raises the switching loss.
///
/// The circuit model draws the switching energies of the bridges from their DC links, so they are part of the grid
/// power and the efficiency is P_out / P_grid. The window [50, 66.7] ms is one 60 Hz cycle after the DC-link recovery,
/// where the energy stored in the link changes by less than 0.2 % of P_out.
pub fn build() -> Project {
    let mut p = sst_cell(
        "SST EV DC fast charger - DAB turns ratio, inductance and frequency optimization (400 V pack)",
        "Which transformer ratio, series inductance and switching frequency give the isolated DC-DC stage of a solid-state transformer (SST) EV charger its best efficiency at a 400 V battery? The map shows one of the nine series cells per phase fed from a 4.16 kV grid; Bayesian optimization (GP Matérn-5/2, 18 evaluations) varies the three values and keeps the runs that hold the output voltage, the inductor current and the phase shift.\n\n\
Model: 462 V line-line per cell → 1 mH boost inductors → 1200 V IGBT active front end (10 kHz) → 800 V DC link → dual active bridge (1200 V SiC MOSFET bridges, dead time 1 µs, series inductor Lk with 400 Ω/H · L + 3 mΩ, 5 mH magnetizing inductance) → 1 mF output capacitor → 400 V battery (pack resistance 22.2 mΩ), regulated to 410 V, i.e. 50 A and 20.5 kW per cell (185 kW per cabinet).\n\n\
Design variables: turns ratio [n_hft] in [0.8, 2.4], series inductance [l_dab] in [30, 160] µH, switching frequency [f_dab] in [12, 40] kHz. Objective: efficiency P_out / P_grid over one 60 Hz cycle [50, 66.7] ms (the switching losses are drawn from the DC links, so they are part of P_grid). Constraints: |V_out − V_ref| ≤ 2 V, Lk RMS current ≤ 60 A, phase-shift limit (D ≤ 0.45) active for at most 1 % of the run.\n\n\
Checks: the circulating current vanishes when the bridge voltages match, n ≈ 800 / 410 = 1.95. Baseline (n = 0.8, 50 µH, 20 kHz): 96.4 %, Lk 86 A RMS (violates the current limit). n = 1.95 with the same L and f: 98.0 %, 28 A RMS. An 18-evaluation run ends near n = 1.7, L = 30 µH (the lower bound), f = 18 kHz at 98.3 %.",
        Cell {
            amp: Value::Param("v_mv * sqrt(2 / 3) / n_cell".into()),
            l_boost: n(1e-3),
            r_boost: n(10e-3),
            f_afe: n(10e3),
            ratio: Value::Param("n_hft".into()),
            lk: Value::Param("l_dab".into()),
            lk_r: Value::Param("400.0 * l_dab + 3e-3".into()),
            f_dab: Value::Param("f_dab".into()),
            vset: Value::Param("vset".into()),
            v_init: Value::Param("vbat".into()),
            load: Load::Battery { vbat: Value::Param("vbat".into()), r: Value::Param("r_pack * n_cell".into()) },
            grid_label: "4.16 kV MV grid, one of 9 series cells (462 V L-L)".into(),
            out_label: "400 V battery, 20.5 kW per cell".into(),
            t_end: 0.066667,
        },
    );

    p.cases.cases = vec![Case::new("400 V pack, 50 A per cell (185 kW cabinet), baseline DAB")];
    p.cases.params = vec![
        CaseParam { name: "v_mv".into(), unit: "V".into(), description: "medium-voltage grid, line-line RMS".into(), values: vec![4160.0] },
        CaseParam { name: "n_cell".into(), unit: "-".into(), description: "series cells per phase".into(), values: vec![9.0] },
        CaseParam { name: "vbat".into(), unit: "V".into(), description: "battery EMF".into(), values: vec![400.0] },
        CaseParam { name: "vset".into(), unit: "V".into(), description: "DAB output voltage setpoint".into(), values: vec![410.0] },
        CaseParam { name: "r_pack".into(), unit: "Ω".into(), description: "battery pack internal resistance".into(), values: vec![0.2 / 9.0] },
        CaseParam { name: "n_hft".into(), unit: "-".into(), description: "HF transformer turns ratio N1/N2".into(), values: vec![0.8] },
        CaseParam { name: "l_dab".into(), unit: "H".into(), description: "DAB series inductance (primary referred)".into(), values: vec![50e-6] },
        CaseParam { name: "f_dab".into(), unit: "Hz".into(), description: "DAB switching frequency".into(), values: vec![20e3] },
    ];

    // window 50-66.7 ms (one 60 Hz cycle); the grid power is the exact micro-step energy difference over 0.016667 s
    let p_out = "mean(\"Iout.power (V·I to ground)\", 0.05, 0.066667)";
    let eg = |g: &str| format!("(at_time(\"{g}.energy delivered\", 0.066667) - at_time(\"{g}.energy delivered\", 0.05))");
    let p_grid = format!("({} + {} + {}) / 0.016667", eg("GridA"), eg("GridB"), eg("GridC"));
    let eff_expr = format!("100.0 * {p_out} / ({p_grid})");

    p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "n_hft".into(), kind: VarKind::Continuous { lo: 0.8, hi: 2.4, log_scale: false }, unit: "-".into(), initial: Some(0.8) },
            DesignVar { param: "l_dab".into(), kind: VarKind::Continuous { lo: 30e-6, hi: 160e-6, log_scale: false }, unit: "H".into(), initial: Some(50e-6) },
            DesignVar { param: "f_dab".into(), kind: VarKind::Continuous { lo: 12e3, hi: 40e3, log_scale: false }, unit: "Hz".into(), initial: Some(20e3) },
        ],
        objectives: vec![Objective { name: "Converter efficiency".into(), expr: eff_expr, goal: OptGoal::Maximize, weight: 1.0, unit: "%".into() }],
        constraints: vec![
            Constraint {
                name: "Output voltage error <= 2 V".into(),
                expr: "abs(mean(\"Vout.voltage\", 0.05, 0.066667) - mean(\"DAB_Ctrl.voltage reference\", 0.05, 0.066667))".into(),
                op: CmpOp::Le,
                limit: 2.0,
                tol: 0.0,
            },
            Constraint {
                name: "Lk RMS current <= 60 A".into(),
                expr: "rms(\"Lk.current\", 0.05, 0.066667)".into(),
                op: CmpOp::Le,
                limit: 60.0,
                tol: 0.0,
            },
            Constraint {
                name: "Phase-shift limit active <= 1 % of the run".into(),
                expr: "metric(\"DAB_Ctrl.phase-shift-limited share of the run\")".into(),
                op: CmpOp::Le,
                limit: 1.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 18,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    p
}

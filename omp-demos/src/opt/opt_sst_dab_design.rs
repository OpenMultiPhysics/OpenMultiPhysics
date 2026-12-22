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
/// n = 1.95, f = 20 kHz, L = 50 µH, I₂ = 50 A gives D·(1 − D) = 0.064 (D = 0.068, 12°); the Lk current is then ≈ 26 A rms
/// against ≈ 74 A rms at n = 0.8.
pub fn build() -> Project {
    let mut p = sst_cell(
        "SST EV DC fast charger - DAB turns ratio, inductance and frequency optimization (400 V pack)",
        "Design of the isolated DC-DC stage of a solid-state transformer (SST) EV DC fast charger: Bayesian optimization (GP Matérn-5/2) of the DAB high-frequency transformer turns ratio [n_hft] in [0.8, 2.4], the series (leakage) inductance [l_dab] in [30, 160] µH and the DAB switching frequency [f_dab] in [12, 40] kHz for the best converter efficiency at a 400 V battery. \
The model is one cell-equivalent of a 4.16 kV (line-line RMS, 60 Hz) modular SST with nine series cells per phase (462 V line-line per cell): 1 mH boost inductors → 1200 V IGBT active front end (10 kHz) → 800 V DC link → dual active bridge (1200 V SiC MOSFET bridges, dead time 1 µs, Lk winding resistance 400 Ω/H · L + 3 mΩ, 5 mH magnetizing inductance) → 1 mF output capacitor → 400 V battery (EMF 400 V, pack resistance 22.2 mΩ = 0.2 Ω per cell), regulated to 410 V, i.e. 50 A and 20.5 kW per cell (185 kW per cabinet of nine cells). The operating point is the first (and only) case; the objective is the efficiency P_out / (P_grid + P_sw) over the steady-state window [30, 46.7] ms (one full 60 Hz cycle, so the grid power is not biased by a partial cycle) (P_out at the output capacitor, P_grid the sum of the three grid phases, P_sw the switching energies of the AFE, HB1 and HB2, which the circuit model does not draw from the grid; conduction losses are part of P_grid − P_out). \
Constraints: output voltage error |V_out − V_ref| ≤ 2 V, Lk RMS current ≤ 60 A (device and magnetics stress; the 20.5 kW cell has ≈ 74 A at the 150-1000 V examples' n = 0.8), and the DAB phase-shift limit (D ≤ 0.45) active for at most 1 % of the run. \
Analytic check: the circulating current of a dual active bridge vanishes when the bridge voltages match, n·V₂ = V₁, i.e. n = 800 V / 410 V ≈ 1.95: the optimizer should end at n ≈ 1.8-2.2 (the trade of L and f is flat around it: P = n·V₁·V₂·4D(1 − D)/(8·f·L) fixes D for any f·L, a smaller f·L lowers D and the peak current of the triangular Lk current, but a higher f raises the switching loss). At n = 1.95, f = 20 kHz, L = 50 µH the power law I₂ = n·V₁·D·(1 − D)/(2·f·L) gives D·(1 − D) = 0.064 for 50 A (D = 0.068, phase shift 12°) and the Lk current is ≈ 26 A RMS instead of ≈ 74 A RMS at n = 0.8; the baseline (n = 0.8) run has P_out ≈ 19.8 kW and P_sw ≈ 0.31 kW (AFE 207 W, HB1 79 W, HB2 27 W run averages), i.e. an efficiency near 94 % with the switching loss in the denominator (≈ 95.5 % from the grid power alone); the optimized design should rise towards ≈ 96-97 % (estimate, to be read from the run). \
Each evaluation is a 46.7 ms transient run with 0.5 µs steps; 18 evaluations (8 space-filling samples, then Bayesian steps). Run the optimization from the Optimization panel (or run_optimization); Case Setup parameters [n_hft], [l_dab], [f_dab] hold the baseline design (n = 0.8, 50 µH, 20 kHz).",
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
            t_end: 0.046667,
        },
    );

    p.cases.cases = vec![Case { name: "400 V pack, 50 A per cell (185 kW cabinet), baseline DAB".into(), active: true }];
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

    // steady-state window 30-46.7 ms (one 60 Hz cycle); grid power and switching losses use exact micro-step integral differences over 0.016667 s
    let p_out = "mean(\"Iout.power (V·I to ground)\", 0.03, 0.046667)";
    let eg = |g: &str| format!("(at_time(\"{g}.energy delivered\", 0.046667) - at_time(\"{g}.energy delivered\", 0.03))");
    let p_grid = format!("({} + {} + {}) / 0.016667", eg("GridA"), eg("GridB"), eg("GridC"));
    // the switching energies are not drawn from the circuit grid: the "(average)" channels are run averages, so the window mean is (t2·x(t2) − t1·x(t1)) / (t2 − t1)
    let win = |chan: &str| format!("(0.046667 * at_time(\"{chan}\", 0.046667) - 0.03 * at_time(\"{chan}\", 0.03)) / 0.016667");
    let p_sw = format!("{} + {} + {}", win("AFE.total switching loss (average)"), win("HB1.total switching loss (average)"), win("HB2.total switching loss (average)"));
    let eff_expr = format!("100.0 * {p_out} / ({p_grid} + {p_sw})");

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
                expr: "abs(mean(\"Vout.voltage\", 0.03, 0.046667) - mean(\"DAB_Ctrl.voltage reference\", 0.03, 0.046667))".into(),
                op: CmpOp::Le,
                limit: 2.0,
                tol: 0.0,
            },
            Constraint {
                name: "Lk RMS current <= 60 A".into(),
                expr: "rms(\"Lk.current\", 0.03, 0.046667)".into(),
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

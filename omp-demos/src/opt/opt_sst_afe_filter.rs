use crate::circuit::el_sst_ev_dcfc::{sst_cell, Cell, Load};
use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Active front end of the 13.8 kV SST charger cell (30 cells, 460 V line-line per cell, 800 V DC link) at full power,
/// 33.3 kW per cell (1 MW cabinet at 1000 V): Pareto optimization of the boost inductance and the AFE switching
/// frequency, loss against grid-current THD.
///
/// Theory: P = 1.5·e_d·i_d with e_d = 376 V gives i_d ≈ 60 A peak (43 A rms) at 34 kW; the PWM ripple of the boost
/// current scales with V_dc/(f_sw·L) (peak-to-peak ≈ V_dc/(8·f_sw·L) at the worst point: 10 A for 1 mH / 10 kHz), so the
/// THD falls as f_sw·L grows, while the switching loss grows with f_sw and the copper loss with L (10 mΩ per mH).
pub fn build() -> Project {
    let mut p = sst_cell(
        "SST EV DC fast charger - AFE boost inductor and switching frequency (13.8 kV, Pareto)",
        "Which switching frequency and boost inductance give the grid-side converter the least loss for a given current distortion? The result is the Pareto front of loss against THD; the model and its checks follow.\n\nDesign of the grid-side active front end (AFE) of a solid-state transformer (SST) EV DC fast charger: Bayesian multi-objective optimization (GP Matérn-5/2, EHVI) of the AFE switching frequency [f_afe] in [8, 20] kHz and the boost inductance [l_boost] in [0.5, 2] mH (winding resistance 10 mΩ per mH) for the Pareto front between the AFE and boost-inductor loss (minimize) and the grid-current THD (minimize). \
The model is one cell-equivalent of a 13.8 kV (line-line RMS, 60 Hz) modular SST with N = 30 series cells per phase (460 V line-line, 376 V phase peak per cell) at full power: 1000 V output, 33.3 A per cell, 33.3 kW (1 MW per cabinet). Stages: boost inductors → 1200 V / 150 A IGBT AFE (centre-aligned SVPWM, dead time 1 µs, PLL + DC-link PI + dq current loops tuned from the inductance in the case parameters) → 800 V DC link (2 mF) → dual active bridge (20 kHz, 50 µH, N1/N2 = 0.8) → 1 mF output capacitor → constant-current load. \
Objectives over the steady-state window [30, 50] ms: (1) loss of the AFE devices (conduction and switching energy, from the run averages of AFE: (t₂·x(t₂) − t₁·x(t₁)) / (t₂ − t₁)) plus the copper loss 3·R·I_rms² of the boost inductors; (2) THD of the boost-inductor current at 60 Hz (IEEE 519, over the last whole 60 Hz cycle of the run). Constraints: THD ≤ 5 % (IEEE 519 limit for a stiff MV bus), AFE controller voltage-limited for at most 1 % of the run (linear modulation), and the DC link within ±3 V of 800 V. \
Analytic check: the cell takes ≈ 34 kW (98 % efficiency) = 1.5·e_d·i_d with e_d = 376 V, so i_d ≈ 60 A peak (43 A RMS per MV line, I = 1.02 MW / (√3 · 13.8 kV) = 43 A). The switching ripple of the boost current is ≈ V_dc/(8·f_sw·L) peak-to-peak at its worst point (10 A for 1 mH at 10 kHz, ≈ 3 A RMS), so the THD is a few percent at the baseline (1 mH, 10 kHz) and falls roughly with 1/(f_sw·L), while the switching loss grows with f_sw and the copper loss with L and I² = (43 A)²: 3 · 10 mΩ · (43 A)² ≈ 55 W at 1 mH. Expected Pareto front (estimate, to be read from the run): from the lowest-loss corner (low f_sw·L, THD near the 5 % limit) to the lowest-THD corner (high f_sw·L), with the loss rising by some tens of percent. \
Each evaluation is a 50 ms transient run with 0.5 µs steps; 18 evaluations (8 space-filling samples, then Bayesian steps). The baseline design (1 mH, 10 kHz) is in Case Setup.",
        Cell {
            amp: Value::Param("v_mv * sqrt(2 / 3) / n_cell".into()),
            l_boost: Value::Param("l_boost".into()),
            r_boost: Value::Param("10.0 * l_boost".into()),
            f_afe: Value::Param("f_afe".into()),
            ratio: n(0.8),
            lk: n(50e-6),
            lk_r: n(20e-3),
            f_dab: n(20e3),
            vset: n(1000.0),
            v_init: n(1000.0),
            load: Load::SinkDc { amps: Value::Param("i_load".into()) },
            grid_label: "13.8 kV MV grid, one of 30 series cells (460 V L-L)".into(),
            out_label: "1000 V, 33.3 A per cell (1 MW cabinet)".into(),
            t_end: 0.05,
        },
    );

    p.cases.cases = vec![Case::new("13.8 kV, 1 MW at 1000 V (33.3 A per cell), baseline AFE")];
    p.cases.params = vec![
        CaseParam { name: "v_mv".into(), unit: "V".into(), description: "medium-voltage grid, line-line RMS".into(), values: vec![13800.0] },
        CaseParam { name: "n_cell".into(), unit: "-".into(), description: "series cells per phase".into(), values: vec![30.0] },
        CaseParam { name: "i_load".into(), unit: "A".into(), description: "output current of one cell".into(), values: vec![1.0e6 / 30.0 / 1000.0] },
        CaseParam { name: "f_afe".into(), unit: "Hz".into(), description: "AFE switching frequency".into(), values: vec![10e3] },
        CaseParam { name: "l_boost".into(), unit: "H".into(), description: "boost inductance per phase".into(), values: vec![1e-3] },
    ];

    // steady-state window 30-50 ms; the loss channels are run averages, so their window mean is (t2·x(t2) − t1·x(t1)) / (t2 − t1)
    let win = |chan: &str| format!("(0.05 * at_time(\"{chan}\", 0.05) - 0.03 * at_time(\"{chan}\", 0.03)) / 0.02");
    let p_afe = format!("({} + {})", win("AFE.total conduction loss (average)"), win("AFE.total switching loss (average)"));
    let p_cu = "3.0 * 10.0 * l_boost * pow(rms(\"LboostA.current\", 0.03, 0.05), 2)";
    let loss_expr = format!("{p_afe} + {p_cu}");
    let thd_expr = "100.0 * thd(\"LboostA.current\", 60.0, 0.03)";

    p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "f_afe".into(), kind: VarKind::Continuous { lo: 8e3, hi: 20e3, log_scale: false }, unit: "Hz".into(), initial: Some(10e3) },
            DesignVar { param: "l_boost".into(), kind: VarKind::Continuous { lo: 0.5e-3, hi: 2.0e-3, log_scale: false }, unit: "H".into(), initial: Some(1e-3) },
        ],
        objectives: vec![
            Objective { name: "AFE and boost-inductor loss".into(), expr: loss_expr, goal: OptGoal::Minimize, weight: 1.0, unit: "W".into() },
            Objective { name: "Grid current THD".into(), expr: thd_expr.into(), goal: OptGoal::Minimize, weight: 1.0, unit: "%".into() },
        ],
        constraints: vec![
            Constraint { name: "Grid current THD <= 5 % (IEEE 519)".into(), expr: thd_expr.into(), op: CmpOp::Le, limit: 5.0, tol: 0.0 },
            Constraint {
                name: "AFE linear modulation".into(),
                expr: "metric(\"AFE_Ctrl.voltage-limited share of the run\")".into(),
                op: CmpOp::Le,
                limit: 1.0,
                tol: 0.0,
            },
            Constraint {
                name: "DC link within 3 V of 800 V".into(),
                expr: "abs(mean(\"Vlink.voltage\", 0.03, 0.05) - 800.0)".into(),
                op: CmpOp::Le,
                limit: 3.0,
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

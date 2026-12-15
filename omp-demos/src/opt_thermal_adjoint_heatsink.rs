#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, GradMode, Objective, OptGoal, OptMethod, OptSettings, OptSetup,
    VarKind,
};

/// Multi-path power-electronics heatsink optimization using Tier-A exact discrete adjoint gradients
/// (`OptMethod::LbfgsB` + `GradMode::Auto` -> `LbfgsB (Adjoint: Thermal)`).
///
/// Thermal network (Static study, `Q = 120 W` chip dissipation, `T_amb = 25 °C = 298.15 K`):
/// - Primary cooling path: `Chip` -> `TIM` (`r_tim` [K/W]) -> `Heatsink` -> `FinConv`
///   (`h_conv = 40 W/(m²·K)`, fin area `a_hs` [m²]) -> `Ambient` (`25 °C`), with resistance
///   `R_pri(r_tim, a_hs) = r_tim + 1 / (h_conv · a_hs)`.
/// - Parallel secondary path: `Chip` -> `PcbPath` (`R_pcb = 5.5 K/W`) -> `Ambient` (`25 °C`).
/// - Equivalent resistance `R_eq = (1 / R_pri + 1 / R_pcb)⁻¹` and steady chip temperature
///   `T_chip = T_amb + Q · R_eq`.
///
/// Optimization problem:
///   minimize  J(r_tim, a_hs) = c_A · a_hs + c_tim / r_tim    (c_A = 160, c_tim = 0.25)
///   subject to  T_chip(r_tim, a_hs) <= T_max = 80.0 °C       (ΔT_max = 55.0 K)
///               r_tim ∈ [0.03, 0.35] K/W (log-scaled),  a_hs ∈ [0.025, 0.20] m².
///
/// Analytic thermal-resistance balance and exact closed-form KKT optimum:
/// - At the active constraint `T_chip = 80.0 °C` (`ΔT_max = 55.0 K`):
///   `Q_pcb = ΔT_max / R_pcb = 55 / 5.5 = 10.0 W`, so the primary path carries `Q_pri = Q − Q_pcb = 110.0 W`
///   and must satisfy `R_pri = r_tim + 1 / (h_conv · a_hs) <= R_pri,max = 55 / 110 = 0.50 K/W`.
/// - Equating Lagrange multipliers `c_tim / r_tim² = c_A · h_conv · a_hs²` gives the resistance split
///   `r_tim* / R_conv* = γ = sqrt(c_tim · h_conv / c_A) = sqrt(0.25 × 40 / 160) = 0.25`.
/// - Exact unique global KKT solution:
///   - `r_tim* = (γ / (1 + γ)) · R_pri,max = 0.1000 K/W`
///   - `R_conv* = (1 / (1 + γ)) · R_pri,max = 0.4000 K/W`  ->  `a_hs* = 1 / (h_conv · R_conv*) = 0.0625 m²`
///   - `T_hs* = 25 + 110 × 0.40 = 69.0 °C`, `T_chip* = 80.0 °C`
///   - `J* = 160 × 0.0625 + 0.25 / 0.10 = 10.00 + 2.50 = 12.50`
///     (vs. nominal `r_tim = 0.20 K/W`, `a_hs = 0.12 m²`: `T_chip = 70.61 °C`, `T_hs = 48.27 °C`,
///     `Q_pri = 111.71 W`, `Q_pcb = 8.29 W`, `J_0 = 20.45`, a 38.9 % cost reduction).
pub fn build() -> Project {
    let mut b = B::new(
        "Thermal heatsink sizing with exact adjoint L-BFGS-B",
        "Steady-state sizing of a multi-path power-electronics cooling network showcasing Tier-A exact discrete adjoint gradients (OptMethod::LbfgsB with GradMode::Auto dispatches 'LbfgsB (Adjoint: Thermal)'). A 120 W power chip rejects heat to 25 °C ambient through two parallel paths: the primary TIM + aluminium heatsink + forced-air convection path (r_tim, fin area a_hs, h_conv = 40 W/(m²·K)) and a parallel PCB/chassis conduction path (R_pcb = 5.5 K/W).\n\n\
Optimization minimizes the strictly convex cost J = 160·a_hs + 0.25/r_tim (heatsink area + TIM conductance cost) over r_tim ∈ [0.03, 0.35] K/W and a_hs ∈ [0.025, 0.20] m² subject to T_chip ≤ 80.0 °C.\n\n\
Analytic thermal-resistance balance and exact closed-form KKT optimum: at T_chip = 80.0 °C (ΔT = 55 K), the PCB path carries Q_pcb = 55/5.5 = 10.0 W, leaving Q_pri = 110.0 W and R_pri,max = 55/110 = 0.50 K/W for the primary path. Balancing marginal costs gives r_tim*/R_conv* = γ = √(0.25·40/160) = 0.25, yielding r_tim* = 0.1000 K/W, R_conv* = 0.4000 K/W, a_hs* = 0.0625 m², T_hs* = 69.0 °C, T_chip* = 80.0 °C, and J* = 12.50 (down 38.9 % from nominal r_tim = 0.20 K/W, a_hs = 0.12 m², T_chip = 70.61 °C, J_0 = 20.45).",
    );

    let heat = b.add("th_heat_source", "HeatLoss", 60.0, 220.0, &[("P", fc(120.0))]);
    let chip = b.add(
        "th_mass",
        "Chip",
        220.0,
        220.0,
        &[("mode", ch("Heat capacity")), ("c", n(50.0)), ("T0", n(298.15))],
    );
    let tim = b.add(
        "th_conduction",
        "TIM",
        380.0,
        140.0,
        &[("mode", ch("Thermal resistance")), ("r", Value::Param("r_tim".into()))],
    );
    let hs = b.add(
        "th_mass",
        "Heatsink",
        540.0,
        140.0,
        &[
            ("mode", ch("Mass × specific heat")),
            ("m", n(0.35)),
            ("cp", n(900.0)),
            ("T0", n(298.15)),
        ],
    );
    let conv = b.add(
        "th_convection",
        "FinConv",
        700.0,
        140.0,
        &[
            ("h", Value::Param("h_conv".into())),
            ("area", Value::Param("a_hs".into())),
            ("Tf", fc(298.15)),
        ],
    );
    let pcb = b.add(
        "th_conduction",
        "PcbPath",
        460.0,
        320.0,
        &[("mode", ch("Thermal resistance")), ("r", n(5.5))],
    );
    let amb = b.add("th_temperature", "Ambient", 860.0, 220.0, &[("T", fc(298.15))]);

    b.con(heat, "node", chip, "node");
    b.con(chip, "node", tim, "a");
    b.con(tim, "b", hs, "node");
    b.con(hs, "node", conv, "surface");
    b.con(conv, "fluid", amb, "node");
    b.con(chip, "node", pcb, "a");
    b.con(pcb, "b", amb, "node");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam {
            name: "r_tim".into(),
            unit: "K/W".into(),
            description: "thermal interface material resistance".into(),
            values: vec![0.20],
        },
        CaseParam {
            name: "a_hs".into(),
            unit: "m²".into(),
            description: "heatsink convective fin surface area".into(),
            values: vec![0.12],
        },
        CaseParam {
            name: "h_conv".into(),
            unit: "W/(m²·K)".into(),
            description: "forced-air convective film coefficient".into(),
            values: vec![40.0],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "r_tim".into(),
                kind: VarKind::Continuous { lo: 0.03, hi: 0.35, log_scale: true },
                unit: "K/W".into(),
                initial: Some(0.20),
            },
            DesignVar {
                param: "a_hs".into(),
                kind: VarKind::Continuous { lo: 0.025, hi: 0.20, log_scale: false },
                unit: "m²".into(),
                initial: Some(0.12),
            },
        ],
        objectives: vec![Objective {
            name: "Total thermal cost".into(),
            expr: "160.0 * a_hs + 0.25 / r_tim".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![Constraint {
            name: "Chip temperature <= 80 C".into(),
            expr: "final(\"Chip.temperature (°C)\")".into(),
            op: CmpOp::Le,
            limit: 80.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::LbfgsB,
            use_gradients: GradMode::Auto,
            max_evals: 80,
            seed: 1,
            ..OptSettings::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

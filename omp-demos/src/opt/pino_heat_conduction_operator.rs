use crate::prelude::*;
use omp_core::model::WorkflowKind;
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig,
    SurrogateKind, VarKind,
};

/// Parametric 2D steady heat conduction benchmark for PINO neural operator ROM training,
/// zero-shot super-resolution, and physics-informed surrogate exploration.
///
/// Governing PDE on `[0, L_x] × [0, L_y]` (`L_x = 1.0 m`, `L_y = 0.4 m`, out-of-plane depth `1.0 m`,
/// `pde_field_2d`, Heat conduction, quadratic `P2 (Tri6)` triangles with `h = 0.05 m`):
/// ```text
///   -div(k(x) grad T) = q_vol,    k(x) = k_0 + alpha * sin(pi * x),   k_0 = 10 W/(m·K)
/// ```
/// with fixed end temperatures `T(0, y) = T(L_x, y) = 300 K` and insulated top/bottom edges
/// (`Zero flux`). Six active parametric cases sweep `(alpha, q_vol)` across `alpha ∈ [-4, +8] W/(m·K)`
/// and `q_vol ∈ [6, 14] kW/m^3` to generate a ready-to-train parametric field snapshot dataset for
/// `omp-cli rom train <saved.ompr> --field pde:HeatedPlate --kind pino --pino-nx 32 --pino-ny 16` or the GUI
/// **ROM / PINN -> PINO operator** tab, alongside a multi-fidelity `MlpPinn` optimization setup.
///
/// Analytic verification (Incropera et al., *Fundamentals of Heat and Mass Transfer*, §3.5):
/// - Symmetry about `x = L_x / 2 = 0.5 m` gives `-k(x) T'(x) = q_vol (x - L_x/2)`, so for any
///   `(alpha, q_vol)` the peak temperature is
///   `T_max = T(L_x/2) = 300 + q_vol * integral_0^{1/2} (0.5 - x) / (10 + alpha * sin(pi*x)) dx`,
///   and the left/right boundary heat inflows satisfy global energy conservation
///   `Q_left = Q_right = -0.5 * q_vol * L_x * L_y * d`.
/// - Baseline case 1 (`alpha = 0`, `q_vol = 10000 W/m^3`): exact parabola
///   `T(x) = 300 + (q_vol / (2 k_0)) * x * (L_x - x) = 300 + 500 x (1 - x)` [K],
///   giving `T probe = T max = 425.000 K`, `T mean = 383.333 K`, `Q_left = Q_right = -2000.0 W`.
/// - Modulated cases (exact quadrature):
///   - Case 2 (`alpha = -4`, `q_vol =  8000`): `T_max = 425.326 K`, `T_mean = 379.167 K`, `Q_edge = -1600 W`
///   - Case 3 (`alpha = +4`, `q_vol = 10000`): `T_max = 406.482 K`, `T_mean = 373.361 K`, `Q_edge = -2000 W`
///   - Case 4 (`alpha = +8`, `q_vol = 12000`): `T_max = 412.667 K`, `T_mean = 379.438 K`, `Q_edge = -2400 W`
///   - Case 5 (`alpha = -3`, `q_vol = 14000`): `T_max = 505.331 K`, `T_mean = 431.897 K`, `Q_edge = -2800 W`
///   - Case 6 (`alpha = +6`, `q_vol =  6000`): `T_max = 359.795 K`, `T_mean = 341.712 K`, `Q_edge = -1200 W`
pub fn build() -> Project {
    let mut b = B::new(
        "Parametric heat conduction - PINO neural operator ROM and super-resolution",
        "Parametric 2D steady heat conduction in a 1.0 m × 0.4 m heated plate with spatially varying thermal \
conductivity k(x) = 10 + [alpha]·sin(πx) [W/(m·K)] and uniform volumetric heat generation f = [q_vol] [W/m³] \
(PDE Field 2D, Heat conduction, quadratic P2 triangles, h = 0.05 m, Static study). Both left and right edges are \
held at 300 K while top and bottom edges are insulated.\n\n\
Six parametric cases sweep (alpha, q_vol) across conductivity modulation alpha ∈ [−4, +8] W/(m·K) and heat source \
q_vol ∈ [6, 14] kW/m³, producing a multi-case field snapshot dataset ready for Physics-Informed Neural Operator \
(PINO; Li et al. 2021/2024) training and zero-shot super-resolution via `omp-cli rom train <run.ompr> --field \
pde:HeatedPlate --kind pino --pino-nx 32 --pino-ny 16` (automatically resampled onto a structured 2D grid) or the GUI ROM / PINN → PINO operator tab. An MlpPinn multi-fidelity DOE / optimization \
setup is also preconfigured to explore the Pareto trade-off between heat load q_vol and peak temperature T_max ≤ 450 K.\n\n\
Analytic verification (-d/dx(k(x) dT/dx) = q_vol, symmetric about x = 0.5 m): for baseline case 1 (alpha = 0, \
q_vol = 10 000 W/m³), the exact 1D parabola is T(x) = 300 + (q_vol/(2 k_0))·x·(L − x) = 300 + 500 x(1 − x) [K], \
yielding peak/probe temperature T_max = 300 + q_vol·L²/(8 k_0) = 425.00 K, spatial mean T_mean = 383.33 K, and \
boundary heat outflows Q_left = Q_right = −0.5·q_vol·L_x·L_y = −2000.0 W (exact on P2 elements). Modulated cases \
follow T_max = 300 + q_vol ∫_0^{0.5} (0.5 − x)/(10 + alpha·sin(πx)) dx: 425.33 K (case 2), 406.48 K (case 3), \
412.67 K (case 4), 505.33 K (case 5), and 359.80 K (case 6).",
    );

    let part = b.add(
        "fe_solid",
        "PlateDomain",
        140.0,
        180.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", Value::Param("10 + 0.6366197724 * alpha".into())),
            ("rho", n(7850.0)),
            ("cp", n(500.0)),
        ],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [1.0, 0.4, 0.02], vec![all_iface("domain")], 0.05),
        ElemShape::Tet4,
        0.05,
        0.05,
        1.3,
    );

    let sink = b.add("th_temperature", "EdgeSink", 260.0, 340.0, &[("T", fc(300.0))]);
    let qsrc = b.add("th_heat_source", "VolumetricHeat", 500.0, 340.0, &[("P", fc(4000.0))]);

    let pde = b.add(
        "pde_field_2d",
        "HeatedPlate",
        380.0,
        180.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(1.0)),
            ("ly", n(0.4)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.05)),
            ("depth", n(1.0)),
            ("physics", ch("Heat conduction")),
            ("c", txt("10 + [alpha] * sin(pi * x)")),
            ("da", txt("7850 * 500")),
            ("f", txt("[q_vol]")),
            ("u0", txt("300")),
            ("probe", v3(0.5, 0.2, 0.0)),
            ("bc_left", ch("Dirichlet")),
            ("left_val", txt("300")),
            ("bc_right", ch("Dirichlet")),
            ("right_val", txt("300")),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
        ],
    );

    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", sink, "node");
    b.con(pde, "thermal", qsrc, "node");

    b.note(
        60.0,
        40.0,
        "Parametric PINO operator benchmark: k(x) = 10 + [alpha] sin(pi x), source f = [q_vol], T(0) = T(1) = 300 K. Baseline (alpha = 0, q = 10 kW/m^3): T_max = 425.0 K, T_mean = 383.33 K.",
    );
    b.note(
        60.0,
        90.0,
        "Run all 6 cases, then train a PINO neural operator ROM on field pde:HeatedPlate (CLI: rom train --kind pino, or GUI ROM / PINN -> PINO operator tab) for fast parametric & super-resolved prediction.",
    );

    let sweep: [(&str, f64, f64); 6] = [
        ("Uniform baseline (alpha=0, q=10 kW/m3)", 0.0, 10000.0),
        ("Low-k core (alpha=-4, q=8 kW/m3)", -4.0, 8000.0),
        ("High-k core (alpha=+4, q=10 kW/m3)", 4.0, 10000.0),
        ("Strong high-k (alpha=+8, q=12 kW/m3)", 8.0, 12000.0),
        ("Hot low-k core (alpha=-3, q=14 kW/m3)", -3.0, 14000.0),
        ("Cool high-k core (alpha=+6, q=6 kW/m3)", 6.0, 6000.0),
    ];
    b.p.cases.cases = sweep.iter().map(|(name, _, _)| Case::new(*name)).collect();
    b.p.cases.params = vec![
        CaseParam {
            name: "alpha".into(),
            unit: "W/(m·K)".into(),
            description: "sinusoidal thermal conductivity modulation amplitude in k(x) = 10 + alpha·sin(pi·x)".into(),
            values: sweep.iter().map(|(_, a, _)| *a).collect(),
        },
        CaseParam {
            name: "q_vol".into(),
            unit: "W/m^3".into(),
            description: "uniform volumetric heat generation rate".into(),
            values: sweep.iter().map(|(_, _, q)| *q).collect(),
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "alpha".into(),
                kind: VarKind::Continuous { lo: -4.0, hi: 8.0, log_scale: false },
                unit: "W/(m·K)".into(),
                initial: Some(0.0),
            },
            DesignVar {
                param: "q_vol".into(),
                kind: VarKind::Continuous { lo: 5000.0, hi: 15000.0, log_scale: false },
                unit: "W/m^3".into(),
                initial: Some(10000.0),
            },
        ],
        objectives: vec![
            Objective {
                name: "Peak plate temperature".into(),
                expr: "final(\"HeatedPlate.T max\")".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "K".into(),
            },
            Objective {
                name: "Volumetric heat dissipation".into(),
                expr: "q_vol".into(),
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "W/m^3".into(),
            },
        ],
        constraints: vec![Constraint {
            name: "Peak temperature <= 450 K".into(),
            expr: "final(\"HeatedPlate.T max\")".into(),
            op: CmpOp::Le,
            limit: 450.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::MultiFidelity,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 20,
            seed: 42,
            surrogate: SurrogateConfig { kind: SurrogateKind::MlpPinn, verify_top_k: 4, ..Default::default() },
            ..Default::default()
        },
    });

    b.p.workflow = Some(WorkflowKind::Rom);
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

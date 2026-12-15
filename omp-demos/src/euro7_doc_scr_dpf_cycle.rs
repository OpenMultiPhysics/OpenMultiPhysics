#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Euro-7 exhaust aftertreatment monolith train (`echem_catalyst_brick`): DOC oxidation,
/// NH3-SCR deNOx, and wall-flow DPF soot-cake pressure drop across an inlet light-off sweep.
///
/// Analytic / literature checks:
/// - Voltz et al. (1973) Langmuir–Hinshelwood CO oxidation lights off steeply around $T_{50,\text{CO}} \approx 440\text{–}490\,\text{K}$
///   and approaches complete CO conversion ($> 95\%$) above $550\,\text{K}$.
/// - Standard + fast $\text{NH}_3$-SCR (Nova & Tronconi 2014) achieves peak $\text{NO}_x$ reduction at
///   $520\text{–}680\,\text{K}$ with near-stoichiometric $\text{NH}_3/\text{NO}_x = 1.0$.
/// - Konstandopoulos & Johnson (1989) Darcy wall + soot-cake model scales $\Delta p_{\text{DPF}}$ linearly
///   with exhaust dynamic viscosity $\mu(T)$ and soot-cake thickness $w_{\text{cake}}$: increasing initial
///   DPF soot loading from $2\,\text{g}$ to $12\,\text{g}$ sharply increases backpressure at $T_{\max} = 760\,\text{K}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Exhaust aftertreatment train - DOC exotherm, SCR monolith and DPF pressure drop",
        "1D Euro-7 exhaust aftertreatment light-off study (`echem_catalyst_brick`, mode = DOC + SCR + DPF Train): \
         an integrated Diesel Oxidation Catalyst (Voltz 1973 Langmuir–Hinshelwood CO/HC oxidation), \
         NH3-SCR monolith (standard, fast, and NO2-SCR kinetics with Temkin NH3 surface storage), and \
         downstream wall-flow Diesel Particulate Filter (Konstandopoulos & Johnson 1989 Darcy wall + \
         soot-cake pressure drop). Exhaust flow is 0.08 kg/s (1500 ppm CO, 400 ppm NO, 50 ppm NO2, \
         450 ppm NH3 dosing) through 0.15 m × 0.015 m² monolith bricks swept from T_min = 380 K to \
         T_max = 760 K (25 temperature points, 14 axial cells). Parametric cases compare a clean DPF \
         (2 g soot loading) against a soot-loaded DPF (12 g soot loading). Analytic checks: CO lights \
         off sharply above T50_CO ≈ 450–500 K (> 95% conversion at high temperature), NH3-SCR reaches \
         strong deNOx conversion across 520–700 K, and Darcy DPF backpressure Δp_DPF increases \
         monotonically with both temperature (gas viscosity/velocity) and soot-cake mass (12 g vs 2 g).",
    );

    b.note(
        60.0,
        35.0,
        "Euro-7 DOC + NH3-SCR + DPF sweep (380–760 K, 0.08 kg/s): ExhaustInlet -> ExhaustManifold -> Euro7Aftertreatment <- ThermalSweepMax (2 g vs 12 g soot).",
    );

    let exh_in = b.add(
        "gas_ambient",
        "ExhaustInlet",
        100.0,
        200.0,
        &[("p", fc(101_325.0)), ("T", fc(380.0))],
    );
    let plenum = b.add(
        "gas_volume",
        "ExhaustManifold",
        250.0,
        200.0,
        &[("v", n(0.00225)), ("p0", n(101_325.0)), ("T0", n(380.0))],
    );
    let t_sweep = b.add(
        "th_temperature",
        "ThermalSweepMax",
        440.0,
        335.0,
        &[("T", fc(760.0))],
    );

    let brick = b.add(
        "echem_catalyst_brick",
        "Euro7Aftertreatment",
        440.0,
        200.0,
        &[
            ("mode", ch("DOC + SCR + DPF Train")),
            ("length", n(0.15)),
            ("frontal_area", n(0.015)),
            ("mass_flow", n(0.08)),
            ("t_min", n(380.0)),
            ("t_max", n(760.0)),
            ("n_temps", i(25)),
            ("y_co_ppm", n(1500.0)),
            ("y_no_ppm", n(400.0)),
            ("y_no2_ppm", n(50.0)),
            ("y_nh3_ppm", n(450.0)),
            ("initial_soot", Value::Param("soot_kg".into())),
            ("n_cells", i(14)),
        ],
    );
    if let Some(c) = b.p.comp_mut(brick) {
        c.size = Some([144.0, 78.0]);
    }
    b.con(exh_in, "node", plenum, "a");
    b.con(plenum, "b", brick, "gas");
    b.con(t_sweep, "node", brick, "thermal");

    b.p.cases.cases = vec![
        Case { name: "Clean DPF (2 g soot)".into(), active: true },
        Case { name: "Loaded DPF (12 g soot)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "soot_kg".into(),
        unit: "kg".into(),
        description: "initial wall-flow DPF soot mass loading".into(),
        values: vec![0.002, 0.012],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

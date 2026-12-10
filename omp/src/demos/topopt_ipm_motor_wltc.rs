//! Multi-physics EV IPM traction motor rotor topology optimization (Implicit MMV + Batch cEHVI BO).
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Cascaded multi-physics Interior Permanent Magnet (IPM) traction motor rotor topology optimization
/// (`topopt_ipm_motor`) using smooth Moving Morphable Voids (Mode A: implicit capsule flux barriers
/// with $C^2$ fillet blends) and feasibility-first Batch cEHVI Bayesian Optimization across a fixed
/// cached 1-pole (`[0, pi/p]`) slotted stator mesh.
///
/// Pipeline stages (cheapest gate first):
/// - **Stage 0 (DFM & Magnet Mass gate):** Smooth multi-region SDF stamping, radial iron bridge
///   thickness (`>= 1.0 mm`), center-post / web clearance, magnet containment, and exact closed-form
///   buried V-magnet mass $m_{\mathrm{PM}} = 4 p \, L_m \, t_m \, L_z \, \rho_{\mathrm{PM}}$.
/// - **Stage 1 (10% Overspeed Centrifugal Stress gate):** Static $k=0$ cyclic-symmetry rotor FEA
///   at $1.10\,\omega_{\max}$ with no-tension radial magnet load transfer enforcing
///   $\max \sigma_{\mathrm{vM}} < 320\text{ MPa}$.
/// - **Stage 2 (Torque-Speed Envelope & Hot Demagnetization gate):** Nonlinear 2D sliding-band
///   magnetostatic FEA checking peak MTPA torque, high-speed field-weakening torque within inverter
///   voltage limits, and hot demagnetization margin at $T_{\mathrm{PM}} = 150\,^\circ\text{C}$
///   (`100 * (1 + H_par / HcJ(T)) > 0%`).
/// - **Stage 3 (WLTC Class 3b Efficiency objective):** Adaptive $(I_d, I_q)$ flux-linkage LUT,
///   Arkkio torque, Bertotti lamination core loss, and Dowell AC hairpin copper loss evaluated over
///   energy-weighted WLTC Class 3b representative operating points.
///
/// Analytic & benchmark checks (Burress et al. ORNL/TM-2011/267; UN GTR No. 15; Pyrhönen et al.
/// 2014; Bertotti 1988; Dowell 1966; Arkkio 1987; Choi & Yoo 2009):
/// - **Case 0 (`EV 150kW Hairpin IPM`):** 8-pole/48-slot hairpin traction motor ($L_z = 140\text{ mm}$,
///   $V_{\mathrm{dc}} = 360\text{ V}$, $I_{\max} = 480\text{ A}$, $\omega_{\max} = 12\,000\text{ rpm}$,
///   overspeed $13\,200\text{ rpm}$). Closed-form baseline magnet mass is
///   $m_{\mathrm{PM},0} = 16 \times 0.022 \times 0.0065 \times 0.140 \times 7500 = 2.402\text{ kg}$.
/// - **Case 1 (`ORNL 2010 Prius IPM`):** 8-pole/48-slot open benchmark ($L_z = 50.8\text{ mm}$,
///   $V_{\mathrm{dc}} = 650\text{ V}$, $I_{\max} = 210\text{ A}$, $\omega_{\max} = 13\,500\text{ rpm}$,
///   overspeed $14\,850\text{ rpm}$). Closed-form baseline magnet mass is
///   $m_{\mathrm{PM},0} = 16 \times 0.01788 \times 0.00716 \times 0.0508 \times 7500 = 0.780\text{ kg}$
///   (matching ORNL/TM-2011/267).
/// - Feasible Pareto candidates reduce rare-earth magnet mass and/or raise WLTC Class 3b cycle
///   efficiency while strictly holding $\max \sigma_{\mathrm{vM}} < 320\text{ MPa}$,
///   hot $150\,^\circ\text{C}$ demagnetization margin $> 0\%$, and radial bridge $\ge 1.0\text{ mm}$.
pub fn build() -> Project {
    let mut b = B::new(
        "EV IPM traction motor rotor topology optimization - WLTC efficiency vs magnet mass",
        "Cascaded multi-physics rotor topology optimization of an 8-pole/48-slot Interior Permanent \
Magnet (IPM) traction motor using smooth implicit Moving Morphable Voids (MMV capsules) and \
feasibility-first Batch cEHVI Bayesian Optimization (14 evaluations, 6 initial DOE). Each candidate \
passes four cascaded stages on a fixed cached 1-pole slotted stator mesh: (0) implicit SDF stamping \
with >= 1.0 mm radial bridge DFM and exact closed-form magnet mass m_PM = 4 p L_m t_m L_z rho_PM, \
(1) 10% overspeed centrifugal cyclic-symmetry von Mises stress (< 320 MPa) with no-tension radial \
magnet load transfer, (2) peak MTPA / field-weakening torque and hot 150 C demagnetization margin \
(> 0%), and (3) WLTC Class 3b drive-cycle efficiency combining Arkkio torque, Bertotti core loss, \
and Dowell AC hairpin copper loss. Cases compare: (1) EV 150 kW hairpin IPM rotor (baseline \
m_PM = 2.402 kg, 13 200 rpm overspeed) and (2) ORNL 2010 Prius IPM open benchmark (baseline \
m_PM = 0.780 kg, 14 850 rpm overspeed; Burress et al. ORNL/TM-2011/267). Analytic checks: exact \
closed-form magnet mass reduction, WLTC Class 3b efficiency gain, overspeed von Mises stress \
< 320 MPa, hot 150 C demagnetization margin > 0%, and stamping bridge >= 1.0 mm.",
    );

    b.add(
        "topopt_ipm_motor",
        "IPM_Motor_TopOpt",
        280.0,
        180.0,
        &[
            ("preset", Value::Param("preset".into())),
            ("param_mode", ch("Implicit MMV (Capsules)")),
            ("search_method", ch("Batch cEHVI BO")),
            ("max_evals", i(14)),
            ("init_doe", i(6)),
            ("overspeed_factor", n(1.10)),
            ("pm_temp_c", n(150.0)),
            ("min_bridge_mm", n(1.0)),
            ("sigma_allow_mpa", n(320.0)),
            ("run_uq", i(0)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "IPM Motor TopOpt (Implicit MMV + cEHVI BO, 14 evals): min magnet mass & max WLTC eff; checks 1.1x overspeed < 320 MPa, 150 C demag > 0%, bridge >= 1.0 mm.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "EV 150 kW hairpin IPM rotor (Implicit MMV + cEHVI BO)".into(),
            active: true,
        },
        Case {
            name: "ORNL 2010 Prius IPM baseline (Implicit MMV + cEHVI BO)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "preset".into(),
        description: "IPM traction motor benchmark preset".into(),
        options: vec![
            "EV 150kW Hairpin IPM".into(),
            "ORNL 2010 Prius IPM".into(),
        ],
        values: vec![
            "EV 150kW Hairpin IPM".into(),
            "ORNL 2010 Prius IPM".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

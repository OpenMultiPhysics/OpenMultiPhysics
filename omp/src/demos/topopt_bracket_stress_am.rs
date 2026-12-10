//! Advanced 2D solid & thermal topology optimization: Langelaar AM overhang, stress, modal, heat spreader.
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Multi-physics unstructured 2D continuum topology optimization (`topopt_solid_adv`) on a `24 x 12`
/// design domain ($V_f = 0.45$, filter radius $r_{\min} = 1.6$ elements, allowable von Mises stress
/// $\sigma_{\mathrm{allow}} = 220\text{ MPa}$, 30 MMA iterations) using exact discrete adjoints
/// and multi-constraint Svanberg MMA.
///
/// Analytic & benchmark checks (Langelaar 2017; Le et al. 2010; Bruggi 2008; Pedersen 2000;
/// Stolpe & Svanberg 2001; Svanberg 1987):
/// - **Case 0 (`AM Overhang Bracket (Langelaar)`):** Differentiable layer-by-layer smooth-minimum
///   additive manufacturing filter enforces a $45^\circ$ self-supporting overhang angle along the
///   vertical build direction, removing unsupported horizontal overhangs while cutting compliance
///   substantially below the uniform-density baseline at $V_f \le 0.45$.
/// - **Case 1 (`Stress-Constrained Bracket 2D`):** $qp$-relaxed Kreisselmeier–Steinhauser (KS)
///   von Mises stress aggregation avoids the continuum stress singularity and rounds sharp inner
///   fillets to satisfy $\sigma_{\mathrm{vM}} \le 220\text{ MPa}$ while minimizing structural mass
///   and compliance.
/// - **Case 2 (`Modal Frequency Cantilever 2D`):** RAMP stiffness vs linear mass interpolation
///   suppresses spurious low-density localized modes and monotonically raises the fundamental natural
///   frequency $f_1$ (via soft-min KS eigenvalue aggregation) above the uniform initial cantilever.
/// - **Case 3 (`Thermal Heat Spreader 2D`):** Steady conductive heat transfer adjoint optimization
///   grows branching conductive tree paths from the heat sink boundary, cutting thermal compliance
///   and peak temperature relative to uniform conductivity distribution at $V_f \le 0.45$.
pub fn build() -> Project {
    let mut b = B::new(
        "Advanced solid and thermal topology optimization 2D - AM overhang, stress, modal and heat spreader",
        "Continuum 2D multi-physics topology optimization on a 24x12 design domain (V_f = 0.45, \
filter radius r_min = 1.6 elements, sigma_allow = 220 MPa, 30 MMA iterations) with exact discrete \
adjoints. Cases compare four classic industrial physics and manufacturing constraints: (1) Langelaar \
45 deg AM self-supporting overhang bracket eliminating unprintable downward faces, (2) qp-relaxed \
KS stress-constrained bracket enforcing von Mises stress <= 220 MPa, (3) RAMP fundamental modal \
eigenfrequency maximization cantilever free of localized void modes, and (4) conductive thermal \
heat spreader forming dendritic high-conductivity ribs. Analytic checks (Langelaar 2017; Le et al. \
2010; Pedersen 2000; Stolpe & Svanberg 2001): self-supporting overhang feasibility, von Mises \
stress reduction below 220 MPa, monotonic fundamental frequency f_1 gain over the uniform baseline, \
and > 40% thermal compliance reduction at V_f = 0.45.",
    );

    b.add(
        "topopt_solid_adv",
        "Solid_Adv_Bracket",
        280.0,
        180.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(24)),
            ("ny", i(12)),
            ("vol_frac", n(0.45)),
            ("r_min", n(1.6)),
            ("sigma_allow_mpa", n(220.0)),
            ("max_iter", i(30)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "2D Solid/Thermal TopOpt (24x12, Vf = 0.45, 30 MMA iters): Langelaar 45 deg AM overhang, qp-KS stress <= 220 MPa, RAMP modal f1, thermal spreader.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Langelaar 45 deg AM self-supporting bracket".into(),
            active: true,
        },
        Case {
            name: "Stress-constrained bracket (qp-KS, <= 220 MPa)".into(),
            active: true,
        },
        Case {
            name: "Fundamental eigenfrequency maximization cantilever".into(),
            active: true,
        },
        Case {
            name: "Thermal heat spreader (conductive compliance)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "advanced solid/thermal topology optimization formulation".into(),
        options: vec![
            "AM Overhang Bracket (Langelaar)".into(),
            "Stress-Constrained Bracket 2D".into(),
            "Modal Frequency Cantilever 2D".into(),
            "Thermal Heat Spreader 2D".into(),
        ],
        values: vec![
            "AM Overhang Bracket (Langelaar)".into(),
            "Stress-Constrained Bracket 2D".into(),
            "Modal Frequency Cantilever 2D".into(),
            "Thermal Heat Spreader 2D".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

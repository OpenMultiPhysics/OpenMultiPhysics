//! 2D high-frequency electromagnetic waves: Bloch-Floquet periodic FEM Brewster-angle slab,
//! Salisbury screen thin-sheet resistive TBC absorber, and explicit LSERK4 DG-TD 2D cavity.
use crate::prelude::*;

/// 2D periodic Bloch–Floquet FEM, Salisbury screen resistive Transition Boundary Condition (TBC),
/// and time-explicit LSERK4 Discontinuous Galerkin (DG-TD) electromagnetic showcase (`rf_em_2d`),
/// wired to a wave excitation source (`el_vsource` + `el_ground`) on `port`.
///
/// Analytic & textbook checks (Pozar 2011; Jin 2014, §8.2 & Ch. 9; Hesthaven & Warburton 2008):
/// - **Case 0 — Oblique TM Brewster-angle slab (`f = 10 GHz`, `eps_r = 4.0`, `d = 7.5 mm`,
///   `P_y = 15 mm = 0.5 lambda`, `theta_inc = arctan(sqrt(4)) = 63.435 deg`, `TM (Hz)`):**
///   exact Fresnel Brewster condition yields zero specular reflection $|R_0| \to 0$, unity
///   transmission $|T_0| \to 1$, and lossless power balance $|R_0|^2 + |T_0|^2 = 1.0$.
/// - **Case 1 — Salisbury screen resistive TBC absorber (`f = 10 GHz`, normal incidence
///   `theta_inc = 0 deg`, `TE (Ez)`, resistive sheet `R_s = eta_0 = 376.73 Ohm/sq` placed
///   `d = lambda / 4 = 7.5 mm` ahead of a PEC backing):** quarter-wave shorted air stub presents
///   an open circuit in parallel with $R_s = \eta_0$, yielding $|R_0| \to 0$ and absorption
///   $A = 1 - |R_0|^2 > 99\%$.
/// - **Case 2 — Time-explicit LSERK4 DG-TD (`P2` nodal triangles, `0.040 m x 0.030 m` PEC
///   cavity):** fundamental $\text{TM}_{110}$ cavity resonance
///   $f_{110} = \frac{c_0}{2}\sqrt{0.040^{-2} + 0.030^{-2}} = 6.2457\text{ GHz}$ with minimal
///   discrete electromagnetic energy drift under 5-stage 4th-order LSERK4 time stepping.
pub fn build() -> Project {
    let mut b = B::new(
        "RF 2D electromagnetic waves - Floquet Brewster slab, Salisbury absorber and DG-TD cavity",
        "2D high-frequency electromagnetic wave suite combining Bloch-Floquet periodic FEM with \
UPML absorbing boundaries, thin-sheet resistive Transition Boundary Conditions (TBC), and \
5-stage 4th-order explicit LSERK4 Discontinuous Galerkin (DG-TD) time stepping. Compares three \
classic textbook benchmarks: (0) oblique TM (Hz) plane wave at the exact Brewster angle \
theta_B = arctan(sqrt(4)) = 63.435 deg incident on a lossless eps_r = 4.0 dielectric slab at \
10 GHz (P_y = 15 mm, no grating lobes); (1) a 10 GHz Salisbury screen absorber with a thin \
resistive TBC sheet R_s = 376.73 Ohm/sq positioned lambda/4 = 7.5 mm in front of a PEC backing; \
and (2) time-explicit P2 LSERK4 DG-TD resonance in a 40 mm x 30 mm 2D PEC cavity. Analytic checks \
(Pozar 2011; Jin 2014; Hesthaven & Warburton 2008): Case 0 Brewster transmission |R0| -> 0 and \
|T0| -> 1; Case 1 Salisbury absorption A > 99% (|R0| < 0.1); Case 2 2D cavity fundamental \
TM110 resonance f_110 = 6.246 GHz with tight energy conservation.",
    );

    let vsrc = b.add(
        "el_vsource",
        "WaveSource",
        150.0,
        200.0,
        &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(10.0e9)), ("ac_mag", n(1.0))],
    );
    let em2d = b.add(
        "rf_em_2d",
        "EMWave2D",
        390.0,
        200.0,
        &[
            ("solver", Value::Param("solver".into())),
            ("polarization", Value::Param("polarization".into())),
            ("structure", Value::Param("structure".into())),
            ("freq_hz", n(10.0e9)),
            ("theta_inc_deg", Value::Param("theta_inc_deg".into())),
            ("period_y", Value::Param("period_y".into())),
            ("length_x", n(0.040)),
            ("slab_thick", n(0.0075)),
            ("eps_r", n(4.0)),
            ("tan_delta", n(0.0)),
            ("sheet_rs_ohm", n(376.73)),
            ("nx", Value::Param("nx".into())),
            ("ny", Value::Param("ny".into())),
            ("dg_order", i(2)),
        ],
    );
    if let Some(c) = b.p.comp_mut(em2d) {
        c.size = Some([150.0, 82.0]);
    }
    let gnd = b.add("el_ground", "RefGnd", 390.0, 340.0, &[]);

    b.con(vsrc, "p", em2d, "port");
    b.con(gnd, "p", em2d, "port");

    b.note(
        60.0,
        35.0,
        "2D EM Suite: Case 0 TM Brewster slab (theta_B = 63.435 deg, |R0|->0, |T0|->1); Case 1 Salisbury TBC (R_s = 376.73 Ohm/sq, A > 99%); Case 2 DG-TD cavity (6.246 GHz).",
    );

    b.p.cases.cases = vec![
        Case::new("TM Brewster-angle slab (theta_B = 63.435 deg, eps_r = 4)"),
        Case::new("Salisbury screen TBC absorber (R_s = 376.73 Ohm/sq, lambda/4)"),
        Case::new("Time-explicit DG-TD (LSERK4, P2) 2D cavity resonance"),
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "solver".into(),
            description: "2D EM numerical solver".into(),
            options: vec![
                "Floquet Periodic FEM".into(),
                "Scattered-Field RCS (FEM)".into(),
                "Boundary Mode Analysis (2.5D)".into(),
                "Time-Explicit DG-TD (LSERK4)".into(),
            ],
            values: vec![
                "Floquet Periodic FEM".into(),
                "Floquet Periodic FEM".into(),
                "Time-Explicit DG-TD (LSERK4)".into(),
            ],
        },
        ChoiceCaseParam {
            name: "polarization".into(),
            description: "2D scalar wave polarization".into(),
            options: vec!["TE (Ez)".into(), "TM (Hz)".into()],
            values: vec!["TM (Hz)".into(), "TE (Ez)".into(), "TE (Ez)".into()],
        },
        ChoiceCaseParam {
            name: "structure".into(),
            description: "periodic unit cell or cavity geometry".into(),
            options: vec![
                "Dielectric Slab".into(),
                "Salisbury / Resistive Sheet (TBC)".into(),
                "PEC Cylinder".into(),
                "Coaxial Cross-Section".into(),
                "Rectangular Cross-Section".into(),
            ],
            values: vec![
                "Dielectric Slab".into(),
                "Salisbury / Resistive Sheet (TBC)".into(),
                "Rectangular Cross-Section".into(),
            ],
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "theta_inc_deg".into(),
            unit: "deg".into(),
            description: "oblique plane-wave incidence angle".into(),
            values: vec![63.435, 0.0, 0.0],
        },
        CaseParam {
            name: "period_y".into(),
            unit: "m".into(),
            description: "unit-cell pitch P_y or 2D cavity height".into(),
            values: vec![0.015, 0.015, 0.030],
        },
        CaseParam {
            name: "nx".into(),
            unit: "-".into(),
            description: "mesh subdivisions along x".into(),
            values: vec![32.0, 32.0, 6.0],
        },
        CaseParam {
            name: "ny".into(),
            unit: "-".into(),
            description: "mesh subdivisions along y".into(),
            values: vec![10.0, 10.0, 6.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

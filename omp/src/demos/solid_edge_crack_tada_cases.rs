#![allow(unused_imports)]
use super::*;
use crate::model::{Case, CaseParam, Project, StudyKind, Value};

/// Single-edge crack in a finite panel under remote tension (`solid_crack_2d`, config 'Edge crack (tension)', half model, Q8 spider mesh with
/// quarter-point tip elements): K_I from the interaction integral and from the J integral for the crack lengths a = 20, 40 and 60 mm in a panel of width
/// b = 0.1 m and height 2h = 0.4 m.
///
/// Analytic reference: Tada, Paris & Irwin (2000), The Stress Analysis of Cracks Handbook, p. 2.10: K_I = sigma sqrt(pi a) F(lambda),
/// F = 1.122 - 0.231 lambda + 10.55 lambda^2 - 21.71 lambda^3 + 30.382 lambda^4, lambda = a / b (0.5 % for lambda <= 0.6):
/// 34.41, 74.65 and 174.95 MPa sqrt(m) for sigma = 100 MPa.
pub fn build() -> Project {
    let mut b = B::new(
        "Single-edge cracked panel - K_I against the Tada handbook for three crack lengths (cases)",
        "Aluminium panel 0.1 m wide and 0.4 m high (E = 70 GPa, nu = 0.33, plane strain, 10 mm thick) with an edge crack of length a under 100 MPa remote tension (Crack 2D, \
'Edge crack (tension)', half model with symmetry on the ligament, Q8 spider mesh with quarter-point elements at the tip). The case parameter [a] sets the crack length to 20, 40 and 60 mm \
(a/b = 0.2, 0.4, 0.6). Analytic check (Tada, Paris & Irwin 2000, p. 2.10): K_I = sigma sqrt(pi a) (1.122 - 0.231 lambda + 10.55 lambda^2 - 21.71 lambda^3 + 30.382 lambda^4) = 34.41, 74.65 and \
174.95 MPa sqrt(m). The 'K_I (interaction integral)' is 34.21 (-0.6 %), 74.84 (+0.25 %) and 175.06 MPa sqrt(m) (+0.07 %); the J-integral value 'K from J' agrees with it within 0.03 %, K_II is zero by \
symmetry, and the three J domains agree within 0.04 %.",
    );
    b.add(
        "solid_crack_2d",
        "Edge-cracked panel",
        200.0,
        160.0,
        &[
            ("config", ch("Edge crack (tension)")),
            ("b", n(0.1)),
            ("h", n(0.2)),
            ("a", Value::Param("a".into())),
            ("sigma", n(100.0e6)),
            ("e", n(70.0e9)),
            ("nu", n(0.33)),
            ("plane", ch("Plane strain")),
            ("thickness", n(0.01)),
            ("n_rings", i(22)),
            ("n_rays", i(14)),
            ("r_domain", n(0.6)),
        ],
    );
    b.note(200.0, 60.0, "Edge crack a = 20 / 40 / 60 mm in a 0.1 m panel, 100 MPa: K_I = 34.41, 74.65, 174.95 MPa sqrt(m) (Tada).");
    let a = [0.02, 0.04, 0.06];
    b.p.cases.cases = a.iter().map(|v| Case { name: format!("a = {} mm", v * 1e3), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "a".into(), unit: "m".into(), description: "edge crack length".into(), values: a.to_vec() }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

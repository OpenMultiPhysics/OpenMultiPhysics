#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind, Value};

/// Centre crack in a finite panel: K_I from the J and interaction integrals.
///
/// Tada et al. (2000): K_I = 47.01 MPa√m; FE −0.04 % (interaction), −0.05 % (J).
pub fn build() -> Project {
    let mut b = B::new(
        "Centre-cracked panel - J integral and K_I against the Tada handbook (LEFM)",
        "Aluminium panel 0.2 m wide and 0.6 m high (E = 70 GPa, nu = 0.33, plane strain) with a central crack 2a = 0.1 m under 100 MPa tension (Crack 2D, quarter model, Q8 spider mesh with quarter-point tip elements). Analytic check (Tada, Paris & Irwin 2000, p. 2.2, a/b = 0.5): K_I = sigma sqrt(pi a) (1 - 0.025 lambda^2 + 0.06 lambda^4) sqrt(sec(pi lambda / 2)) = 47.01 MPa sqrt(m). The interaction integral gives 47.00 MPa sqrt(m) (-0.04 %), the J integral 28.11 kJ/m^2, i.e. K = sqrt(E' J) = 46.99 MPa sqrt(m) (-0.05 %), with E' = E / (1 - nu^2); K_II = 0 by symmetry. The three integration domains agree to 1e-4 (path independence). Curve: crack opening profile.",
    );
    b.add(
        "solid_crack_2d",
        "Cracked panel",
        200.0,
        160.0,
        &[
            ("config", ch("Centre crack (tension)")),
            ("b", n(0.1)),
            ("h", n(0.3)),
            ("a", n(0.05)),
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
    b.note(200.0, 60.0, "2a = 100 mm crack in a 200 mm panel, 100 MPa. K_I: FE 47.00, Tada 47.01 MPa sqrt(m).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

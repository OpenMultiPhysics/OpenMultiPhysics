//! 2D Darcy-Brinkman fluid flow and Conjugate Heat Transfer (CHT) cold-plate topology optimization.
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// 2D Darcy–Brinkman incompressible Navier–Stokes and Conjugate Heat Transfer (CHT) topology
/// optimization (`topopt_fluid_cht`) on a `20 x 12` inf-sup-stable Marker-and-Cell (MAC) staggered
/// finite-volume grid ($Re = 20$, fluid volume fraction $V_f = 0.45$, 25 MMA iterations) with exact
/// coupled discrete adjoints.
///
/// Analytic & benchmark checks (Borrvall & Petersson 2003; Alexandersen et al. 2014; Harlow & Welch
/// 1965; Patankar 1980; Svanberg 1987):
/// - **Exact discrete conservation:** MAC staggered velocity-pressure coupling guarantees cell-wise
///   divergence-free continuity $\|\nabla_h \cdot \mathbf{u}\|_\infty < 10^{-12}$ and global thermal
///   energy conservation (outlet advective enthalpy rise equals total heat input) at every iteration.
/// - **Case 0 (`Cold Plate CHT 2D`):** Coupled fluid–solid heat transfer minimizing weighted pressure
///   drop ($w_{\Delta P} = 0.5$) and peak solid temperature $T_{\max}$ (KS aggregation) subject to
///   fluid volume fraction $V_f \le 0.45$; branching liquid cooling channels reduce the composite
///   pressure-drop + temperature objective significantly below the uniform porous initial design.
/// - **Case 1 (`Pipe Bend 90 deg`):** Classic Borrvall–Petersson $90^\circ$ bend benchmark; forms a
///   smooth curved inner/outer radius turning channel minimizing total viscous power dissipation
///   relative to a sharp corner channel at identical fluid volume fraction.
/// - **Case 2 (`Diffuser 2D`):** Laminar diffuser benchmark at $Re = 20$; shapes a smooth gradual
///   conduit connecting inlet and outlet ports to minimize hydraulic pressure loss.
pub fn build() -> Project {
    let mut b = B::new(
        "Fluid and CHT topology optimization 2D - cold plate, 90 deg pipe bend and diffuser",
        "2D Darcy-Brinkman Navier-Stokes and Conjugate Heat Transfer (CHT) topology optimization on \
a 20x12 Marker-and-Cell (MAC) staggered finite-volume grid (Re = 20, fluid volume fraction \
V_f = 0.45, pressure weight = 0.5, 25 MMA iterations) driven by exact coupled fluid-thermal \
discrete adjoints. Cases compare: (1) Liquid Cold Plate CHT (jointly minimizing pressure drop dP \
and peak heated-plate temperature T_max), (2) Borrvall-Petersson 90 deg Pipe Bend (minimizing \
hydraulic power dissipation around a right-angle turn), and (3) Laminar Diffuser 2D (minimizing \
pressure loss across an expanding/contracting port pair). Analytic checks (Borrvall & Petersson \
2003; Alexandersen et al. 2014; Harlow & Welch 1965; Patankar 1980): cell-wise discrete continuity \
|div(u)| < 1e-12, global energy balance matching total heat input, strict fluid volume compliance \
V_f <= 0.45, and monotonic objective reduction below the uniform porous baseline.",
    );

    b.add(
        "topopt_fluid_cht",
        "Fluid_CHT_TopOpt",
        280.0,
        180.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(20)),
            ("ny", i(12)),
            ("vol_frac", n(0.45)),
            ("reynolds", n(20.0)),
            ("weight_pressure", n(0.5)),
            ("max_iter", i(25)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "2D Darcy-Brinkman Fluid/CHT TopOpt (20x12 MAC, Re = 20, Vf = 0.45, 25 MMA iters): Cold Plate CHT, 90 deg Pipe Bend, Diffuser.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Liquid Cold Plate CHT (min dP + T_max)".into(),
            active: true,
        },
        Case {
            name: "Borrvall-Petersson 90 deg Pipe Bend".into(),
            active: true,
        },
        Case {
            name: "Laminar Diffuser 2D".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "2D Darcy-Brinkman fluid or CHT benchmark problem".into(),
        options: vec![
            "Cold Plate CHT 2D".into(),
            "Pipe Bend 90 deg".into(),
            "Diffuser 2D".into(),
        ],
        values: vec![
            "Cold Plate CHT 2D".into(),
            "Pipe Bend 90 deg".into(),
            "Diffuser 2D".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

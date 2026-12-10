//! 2D SIMP structural compliance topology optimization (MBB beam and cantilever bracket, OC vs MMA).
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// 2D plane-stress SIMP continuum compliance minimization (`topopt_simp_2d`) on a `36 x 12` structured
/// Q4 steel design domain (`0.36 x 0.12 x 0.01 m`, `E_0 = 210 GPa`, `nu = 0.30`, `F = 1000 N`,
/// target volume fraction `V_f = 0.50`, SIMP penalty `p = 3.0`, filter radius `r_min = 1.6` elements).
///
/// Analytic & benchmark checks (Sigmund 2001; Andreassen et al. 2011; Lazarov & Sigmund 2011; Svanberg 1987):
/// - Uniform initial design `x_e = V_f = 0.50` has penalized modulus `E_init = V_f^p E_0 = 26.25 GPa`
///   and Timoshenko beam compliance `C_init ~ 0.44 J` for the half-MBB span (`L = 0.36 m, H = 0.12 m`).
/// - Redistributing the same `50%` solid volume into discrete `0/1` truss ribs and top/bottom flanges
///   monotonically reduces structural compliance by `> 60%` (`C_final / C_init < 0.40`) while meeting
///   the exact volume constraint `V_f = 0.500 +/- 0.005`.
/// - Cases compare: (1) half-MBB beam with Helmholtz PDE density filter and Optimality Criteria (OC),
///   (2) half-MBB beam with radial cone density filter and Svanberg MMA, and (3) cantilever bracket
///   with Helmholtz PDE density filter and OC.
pub fn build() -> Project {
    let mut b = B::new(
        "SIMP topology optimization 2D - MBB beam and cantilever bracket (OC vs MMA)",
        "2D continuum compliance topology optimization (SIMP, p = 3.0, target volume fraction V_f = 0.50) \
on a 36x12 structured Q4 steel design domain (0.36 x 0.12 x 0.01 m, E_0 = 210 GPa, nu = 0.30, F = 1000 N, \
filter radius r_min = 1.6 elements, 45 iterations). Exact self-adjoint sensitivities dC/dx_e drive density \
updates to a crisp black-and-white truss topology without checkerboard instabilities. Cases compare \
(1) half-MBB beam using a Helmholtz PDE density filter and Optimality Criteria (OC), (2) half-MBB beam \
using a radial cone density filter and Svanberg MMA, and (3) cantilever bracket using Helmholtz PDE \
filtering and OC. Analytic check (Sigmund 2001; Andreassen et al. 2011): uniform initial density x_e = 0.50 \
has penalized stiffness E_init = 0.5^3 E_0 = 26.25 GPa; optimal redistribution into tension/compression \
flanges and ~45 deg diagonal web struts cuts compliance by > 60% while holding final volume fraction at \
V_f = 0.500 +/- 0.005. Inspect the compliance convergence curves and 2D physical density field.",
    );

    b.add(
        "topopt_simp_2d",
        "SIMP_MBB_Bracket",
        280.0,
        180.0,
        &[
            ("load_case", Value::Param("load_case".into())),
            ("nx", i(36)),
            ("ny", i(12)),
            ("hx", n(0.01)),
            ("hy", n(0.01)),
            ("thickness", n(0.01)),
            ("e0", n(210.0e9)),
            ("nu", n(0.30)),
            ("load_mag", n(1000.0)),
            ("vol_frac", n(0.50)),
            ("penal", n(3.0)),
            ("r_min", n(1.6)),
            ("filter", Value::Param("filter".into())),
            ("updater", Value::Param("updater".into())),
            ("max_iter", i(45)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "2D SIMP (36x12 Q4, Vf = 0.50, p = 3): Helmholtz/Cone filtering + OC vs MMA cuts compliance by > 60%.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "MBB half-beam (Helmholtz PDE, OC)".into(),
            active: true,
        },
        Case {
            name: "MBB half-beam (Cone density, MMA)".into(),
            active: true,
        },
        Case {
            name: "Cantilever bracket (Helmholtz PDE, OC)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "load_case".into(),
            description: "benchmark structural load case".into(),
            options: vec!["MBB Beam (half)".into(), "Cantilever".into()],
            values: vec![
                "MBB Beam (half)".into(),
                "MBB Beam (half)".into(),
                "Cantilever".into(),
            ],
        },
        ChoiceCaseParam {
            name: "filter".into(),
            description: "density regularization filter".into(),
            options: vec![
                "Cone density".into(),
                "Cone sensitivity".into(),
                "Helmholtz PDE density".into(),
            ],
            values: vec![
                "Helmholtz PDE density".into(),
                "Cone density".into(),
                "Helmholtz PDE density".into(),
            ],
        },
        ChoiceCaseParam {
            name: "updater".into(),
            description: "design variable optimizer".into(),
            options: vec!["OC (Optimality Criteria)".into(), "MMA".into()],
            values: vec![
                "OC (Optimality Criteria)".into(),
                "MMA".into(),
                "OC (Optimality Criteria)".into(),
            ],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}

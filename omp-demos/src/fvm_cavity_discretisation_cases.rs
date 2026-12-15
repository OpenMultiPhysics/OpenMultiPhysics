#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Lid-driven cavity at Re = 100 on a coarse 32 x 32 mesh solved with five combinations of the steady
/// pressure-velocity coupling (SIMPLEC, SIMPLE), the convection scheme (linear upwind, central, first-order
/// upwind) and the pressure solver (DIC-PCG, CG + AMG, sparse direct LU): `fvm_flow_2d`, Static study.
///
/// Reference: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48:387, Tables I and II (u on the vertical and v on
/// the horizontal centreline at Re = 100). Prototype runs (32 x 32, tolerance 1e-7, alpha_u = 0.9):
/// max |u/U - Ghia| = 0.0026 / 0.0028 / 0.0227 / 0.0029 / 0.0029 and max |v/U - Ghia| = 0.0062 / 0.0076 /
/// 0.0213 / 0.0084 / 0.0073 for the five cases in the order below.
pub fn build() -> Project {
    let mut b = B::new(
        "Lid-driven cavity at Re = 100 - convection scheme, SIMPLE / SIMPLEC and pressure solver (cases)",
        "Square cavity 0.1 m x 0.1 m of a viscous oil (rho = 1000 kg/m^3, mu = 1 Pa s) whose lid slides at 1 m/s (Re = 100), solved on 32 x 32 \
finite volumes (Flow 2D, Static study) in five cases that change the numerics through the case parameters [algorithm], [scheme] and [p_solver]: \
(1) SIMPLEC with linear upwind and DIC-PCG (the reference setup), (2) SIMPLEC with central differences, (3) SIMPLEC with first-order upwind, \
(4) SIMPLE (pressure under-relaxation 0.3) with central differences and a CG + AMG pressure solver, (5) SIMPLE with linear upwind and the \
direct sparse LU pressure solver. Check against Ghia, Ghia & Shin (1982), the Re = 100 centreline tables: the metrics 'max |u/U - Ghia 1982|' \
and 'max |v/U - Ghia 1982|' are about 0.003 / 0.007 for the second-order schemes (cases 1, 2, 4, 5) and about 0.023 / 0.021 for the numerically \
diffusive first-order upwind scheme (case 3); the minimum centreline u/U is -0.211 (Ghia -0.2109) for linear upwind and -0.188 for first-order \
upwind. Every case conserves mass to 1e-11 of its throughput. SIMPLE needs about 138 iterations against 141 for SIMPLEC at alpha_u = 0.9 here; the \
pressure solvers give the same flow to round-off of the solver tolerance (they differ only in cost and, in SIMPLE, in the arbitrary pressure level).",
    );
    let probe = b.add("cfd_probe", "CenterProbe", 100.0, 160.0, &[("pos", v3(0.05, 0.05, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "CavityFluid",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1e-3)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("CavityFluid", [0.05, 0.05], [0.1, 0.1], 0.0));
    b.con(probe, "domain", dom, "objects");
    let fvm = b.add(
        "fvm_flow_2d",
        "Cavity",
        500.0,
        160.0,
        &[
            ("shape", ch("Lid-driven cavity")),
            ("length", n(0.1)),
            ("height", n(0.1)),
            ("nx", i(32)),
            ("ny", i(32)),
            ("grading", n(1.0)),
            ("rho", n(1000.0)),
            ("mu", n(1.0)),
            ("u_wall", v3(1.0, 0.0, 0.0)),
            ("turbulence", ch("Laminar")),
            ("algorithm", Value::Param("algorithm".into())),
            ("scheme", Value::Param("scheme".into())),
            ("p_solver", Value::Param("p_solver".into())),
            ("alpha_u", n(0.9)),
            ("max_iter", i(5000)),
            ("tol", n(1e-7)),
            ("probe", v3(0.05, 0.05, 0.0)),
            ("profile_x", n(0.05)),
        ],
    );
    b.con(fvm, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Re = 100 lid-driven cavity, five numerics. Compare 'max |u/U - Ghia 1982|' across the cases.");
    let combos: [(&str, &str, &str, &str); 5] = [
        ("SIMPLEC, linear upwind, DIC-PCG", "SIMPLEC", "Linear upwind (2nd order)", "DIC-PCG"),
        ("SIMPLEC, central, DIC-PCG", "SIMPLEC", "Central (2nd order)", "DIC-PCG"),
        ("SIMPLEC, upwind (1st order), DIC-PCG", "SIMPLEC", "Upwind (1st order)", "DIC-PCG"),
        ("SIMPLE, central, CG + AMG", "SIMPLE", "Central (2nd order)", "CG + AMG"),
        ("SIMPLE, linear upwind, direct LU", "SIMPLE", "Linear upwind (2nd order)", "Direct (sparse LU)"),
    ];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "algorithm".into(),
            description: "pressure-velocity coupling of the steady solver".into(),
            options: vec!["SIMPLEC".into(), "SIMPLE".into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "scheme".into(),
            description: "convection scheme of the momentum equations".into(),
            options: vec!["Linear upwind (2nd order)".into(), "Bounded central (Gamma)".into(), "Central (2nd order)".into(), "Upwind (1st order)".into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
        ChoiceCaseParam {
            name: "p_solver".into(),
            description: "linear solver of the pressure correction".into(),
            options: vec!["DIC-PCG".into(), "CG + AMG".into(), "Direct (sparse LU)".into()],
            values: combos.iter().map(|c| c.3.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}

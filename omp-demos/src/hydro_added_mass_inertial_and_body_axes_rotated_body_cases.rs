#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Added mass of a body in an ideal fluid: the force F = (M + A) a with a symmetric added-mass matrix A; a diagonal matrix given in the body axes becomes R A R^T in the inertial axes after a rotation R (Newman, Marine Hydrodynamics, ch. 4; Fossen, Handbook of Marine Craft Hydrodynamics, ch. 6).
pub fn build() -> Project {
    let mut b = B::new(
        "Added mass in inertial and body axes of a rotated body (cases)",
        concat!(
            "Two bodies of 10 kg float in a fluid in zero gravity, each with the same anisotropic added mass of 30 kg along x, 10 kg along y and 10 kg along z ('Hydrodynamic Added Mass', diagonal block) and each pushed by a constant 10 N force along the inertial x axis for 2 s. Body A is aligned with the inertial axes; body B is turned by 90 degrees about z, so its x axis points along the inertial y axis. The case parameter sets the coefficient axes of both added masses to 'Inertial (absolute)' or 'Body'.
",
            "Analytic check: a = F/(M + A_xx), x = a t^2/2, v = a t. Inertial axes: A_xx = 30 kg for both bodies, a = 10/40 = 0.25 m/s^2, so x(2 s) = 0.5 m and v = 0.5 m/s. Body axes: body A is unchanged, 0.25 m/s^2; for body B the inertial x axis is its y axis, A = 10 kg, a = 10/20 = 0.5 m/s^2, x(2 s) = 1.0 m and v = 1.0 m/s. Simulated (time step 1 ms): v = 0.5000 m/s and x = 0.50025 m (the Euler integration of the position, +0.05 %) for both bodies with the inertial axes and for body A with the body axes; v = 1.0000 m/s and x = 1.0005 m for body B with the body axes; no sideways motion (below 1e-13 m).",
        ),
    );
    let body_a = b.add(
        "body",
        "Body A",
        300.0,
        100.0,
        &[
            ("mass_mode", ch("Point mass")),
            ("mass", n(10.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 0.0)),
        ],
    );
    let push_a = b.add(
        "force",
        "Push A",
        60.0,
        100.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(10.0, 0.0, 0.0)),
            ("fn", fc(1.0)),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", no()),
        ],
    );
    let added_mass_a = b.add(
        "hydro_added_mass",
        "Added mass A",
        540.0,
        100.0,
        &[
            ("m", v3(30.0, 10.0, 10.0)),
            ("j", v3(0.0, 0.0, 0.0)),
            ("frame", Value::Param("frame".into())),
        ],
    );
    let body_b = b.add(
        "body",
        "Body B",
        300.0,
        320.0,
        &[
            ("mass_mode", ch("Point mass")),
            ("mass", n(10.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("rot", v3(0.0, 0.0, 90.0)),
        ],
    );
    let push_b = b.add(
        "force",
        "Push B",
        60.0,
        320.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(10.0, 0.0, 0.0)),
            ("fn", fc(1.0)),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", no()),
        ],
    );
    let added_mass_b = b.add(
        "hydro_added_mass",
        "Added mass B",
        540.0,
        320.0,
        &[
            ("m", v3(30.0, 10.0, 10.0)),
            ("j", v3(0.0, 0.0, 0.0)),
            ("frame", Value::Param("frame".into())),
        ],
    );
    b.con(push_a, "to", body_a, "frame");
    b.con(added_mass_a, "body", body_a, "frame");
    b.con(push_b, "to", body_b, "frame");
    b.con(added_mass_b, "body", body_b, "frame");
    b.p.cases.cases = vec![Case { name: "Inertial axes".into(), active: true }, Case { name: "Body axes".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "frame".into(), description: String::new(), options: vec!["Inertial (absolute)".into(), "Body".into()], values: vec!["Inertial (absolute)".into(), "Body".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 2.0;
s.dt = 0.001;
s.out_dt = 0.01;
    b.p
}

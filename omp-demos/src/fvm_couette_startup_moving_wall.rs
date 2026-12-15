#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Start-up of plane Couette flow between a plate that moves at U = 1 m/s from t = 0 and a fixed plate, in a gap
/// H = 10 mm of a bound 2D rectangle (`fvm_flow_2d`, shape Geometry, triangle mesh): bottom side 'Moving wall',
/// top side 'Wall', left and right sides 'Pressure outlet' at the same pressure (no streamwise pressure gradient),
/// Transient study with first-order Euler and second-order BDF2 time stepping.
///
/// Analytic solution (Bird, Stewart & Lightfoot, Transport Phenomena, start-up of Couette flow): with
/// y measured from the moving plate,
/// u(y, t) / U = (1 - y/H) - sum_{n >= 1} 2 / (n pi) sin(n pi y/H) exp(-n^2 pi^2 nu t / H^2).
/// With nu = mu / rho = 1e-3 m^2/s the diffusion time is H^2 / nu = 0.1 s; at mid-gap and t = 0.02 s (nu t / H^2 = 0.2):
/// u / U = 0.5 - (2/pi) e^{-0.2 pi^2} + (2 / 3 pi) e^{-1.8 pi^2} - ... = 0.4116. Prototype runs (mesh size 1 mm, 1 801 cells,
/// dt = 0.5 ms): 0.3958 (Euler) and 0.4008 (BDF2); with dt = 0.125 ms both reach 0.4070. The steady state is u = 0.5 U.
pub fn build() -> Project {
    let mut b = B::new(
        "Couette flow start-up - moving wall, pressure outlets and Euler vs. BDF2 time stepping (cases)",
        "A 20 mm long, 10 mm high gap of a liquid (rho = 1000 kg/m^3, mu = 1 Pa s, nu = 1e-3 m^2/s) is initially at rest. At t = 0 the bottom \
wall (side 'Moving wall') starts to slide at 1 m/s while the top wall is fixed; the left and right sides are 'Pressure outlet' at the same \
pressure, so the flow has no streamwise pressure gradient and stays a pure shear flow u(y, t). Flow 2D on a bound 2D rectangle (triangle mesh, \
1 mm), Transient PISO to t = 0.02 s with dt = 0.5 ms; the case parameter [time_scheme] runs it with first-order Euler and with second-order \
BDF2. Check against the closed-form start-up series of Couette flow (Bird, Stewart & Lightfoot, Transport Phenomena): u/U = (1 - y/H) - sum \
2/(n pi) sin(n pi y/H) exp(-n^2 pi^2 nu t / H^2), which gives u = 0.4116 m/s at mid-gap at t = 0.02 s (nu t / H^2 = 0.2). The 'u probe' at \
the gap centre is about 0.396 m/s with Euler and 0.401 m/s with BDF2 (the remaining -2.6 to -3.8 % is mostly the time-stepping error of the \
impulsive start: with dt = 0.125 ms both approach 0.407 m/s); the steady state is the linear profile u = 0.5 m/s at mid-gap. Mass is conserved \
in every cell to round-off.",
    );
    let probe = b.add("cfd_probe", "GapProbe", 100.0, 160.0, &[("pos", v3(0.01, 0.005, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "ShearGap",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1e-3)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("ShearGap", [0.01, 0.005], [0.02, 0.01], 0.0));
    b.con(probe, "domain", dom, "objects");
    let flow = b.add(
        "fvm_flow_2d",
        "Couette",
        500.0,
        160.0,
        &[
            ("shape", ch("Geometry")),
            ("mesh_h", n(0.001)),
            ("depth", n(1.0)),
            ("rho", n(1000.0)),
            ("mu", n(1.0)),
            ("turbulence", ch("Laminar")),
            ("bc_left", ch("Pressure outlet")),
            ("bc_right", ch("Pressure outlet")),
            ("bc_bottom", ch("Moving wall")),
            ("bc_top", ch("Wall")),
            ("u_wall", v3(1.0, 0.0, 0.0)),
            ("p_out", n(0.0)),
            ("time_scheme", Value::Param("time_scheme".into())),
            ("n_corr", i(2)),
            ("init_rest", Value::Bool(true)),
            ("probe", v3(0.01, 0.005, 0.0)),
            ("profile_x", n(0.01)),
        ],
    );
    b.set_geom(flow, rect_asset("Gap", [0.01, 0.005], [0.02, 0.01], 0.0));
    b.con(flow, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Bottom wall moves at 1 m/s from t = 0. At t = 0.02 s: u(mid-gap) = 0.4116 m/s (series solution).");
    b.p.cases.cases = vec![Case { name: "Euler (1st order)".into(), active: true }, Case { name: "BDF2 (2nd order)".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "time_scheme".into(),
        description: "time discretisation of the transient PISO solver".into(),
        options: vec!["Euler (1st order)".into(), "BDF2 (2nd order)".into()],
        values: vec!["Euler (1st order)".into(), "BDF2 (2nd order)".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 0.02;
    s.dt = 0.0005;
    s.out_dt = 0.005;
    b.p
}

//! Low-speed steady flow through a straight pipe (L/D = 50, constant Darcy factor f = 0.02) from a reservoir 1 kPa
//! above the ambient: lossless (isentropic) inflow, wall friction and the loss of the exit velocity head give
//! Δp = (f·L/D + 1)·½ρu² (nearly incompressible: Mach ≈ 0.09).

use crate::common::*;

#[test]
fn pipe_flow_with_friction_and_exit_loss() {
    let (l, d, fd, p_amb, dp) = (2.0, 0.04, 0.02, 1.0e5, 1000.0);
    let mut b = B::new("pipe friction", "");
    let src = b.add(
        "gas_ambient",
        "Reservoir",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_amb + dp })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let pipe = b.add(
        "gas_pipe",
        "Pipe",
        200.0,
        0.0,
        &[
            ("length", n(l)),
            ("d_a", n(d)),
            ("d_b", n(d)),
            ("ncells", i(40)),
            ("friction", ch("Constant Darcy factor")),
            ("f_d", n(fd)),
            ("p0", n(p_amb)),
            ("T0", n(300.0)),
        ],
    );
    let out = b.add(
        "gas_ambient",
        "Ambient",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_amb })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(src, "node", pipe, "a");
    b.con(pipe, "b", out, "node");
    b.add(
        "gas_setup",
        "GasSetup",
        0.0,
        200.0,
        &[("species_out", Value::Text(String::new())), ("p_amb", n(p_amb)), ("T_amb", n(300.0))],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 1e-2;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let rho = (p_amb + 0.5 * dp) / (mix.r * 300.0);
    let u = (dp / ((fd * l / d + 1.0) * 0.5 * rho)).sqrt();
    let area = 0.25 * std::f64::consts::PI * d * d;
    let md = last(&r, "Pipe", "mass flow a");
    assert_rel_below(md, rho * u * area, 0.03, &format!("mass flow vs ρ·u·A [kg/s] (u = {u} m/s)"));
    // steady: the same flow leaves at end b
    assert_rel_below(last(&r, "Pipe", "mass flow b"), md, 0.005, "mass flow at end b vs end a [kg/s]");
}

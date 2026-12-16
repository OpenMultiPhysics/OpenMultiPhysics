//! User-code friction factor of a pipe (`corr` = "User code (omp_friction)" with the module `builtin:physics`, which returns
//! the Darcy factor 64/Re for Re <= 2300 and Blasius 0.3164 Re^-0.25 above) in a water line: flow source -> pipe -> pressure
//! reservoir, quasi-steady, 20 C, no rise and no minor losses.
//!
//! * Laminar, D = 10 mm, L = 2 m, Q = 0.6 L/min (Re = 1270): the module's 64/Re is the built-in laminar law, so the pressure
//!   drop equals the Hagen-Poiseuille value 128 mu L Q / (pi D^4) = 81.65 Pa for mu = 1.002 mPa s (table, 20 C) within 1 %
//!   (the liquid model's Vogel viscosity differs from the table by a few 0.1 %; the built-in run gave 81.63 Pa) and the
//!   built-in run within 1e-9 (the same law, 64/Re, in a different code path).
//! * Turbulent, D = 20 mm, L = 2 m, Q = 50 L/min (Re = 5.3e4, inside the Blasius range 4e3 ... 1e5): dp = 0.3164 Re^-0.25
//!   (L/D) rho v^2 / 2. The fluid properties cancel out of the ratio to the built-in (Colebrook, epsilon = 15 um) run at the
//!   same flow and the same Reynolds number: dp_user / dp_builtin = f_Blasius(Re) / f_Colebrook(Re, epsilon/D), checked
//!   within 1e-5 (the two runs differ in pressure by 0.8 kPa, i.e. in density by 4e-7, which moves f by 1e-7). The absolute value is checked with the table density 998.2 kg/m3 within 1 % (7.33 kPa expected, the
//!   built-in run gives 8.12 kPa, so the module is demonstrably in use).
//!
//! Needs a build with the user-code friction hook of `hyd_pipe` (`omp/src/hyd/friction.rs`).

use crate::common::*;
use omp::hyd::friction::{Corr, darcy};
use std::f64::consts::PI;

/// Water line with a pipe of diameter `d_mm` [mm] and length 2 m at `q_lpm` [L/min]; `user` selects the module friction factor.
fn line(d_mm: f64, q_lpm: f64, user: bool) -> CaseResult {
    let mut b = B::new("pipe", "user-code friction");
    let src = b.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let mut prm: Vec<(&str, Value)> = vec![("len", n(2.0)), ("d", n(d_mm)), ("rough", n(15.0))];
    if user {
        prm.push(("corr", ch("User code (omp_friction)")));
        prm.push(("friction_module", Value::Text("builtin:physics".into())));
    }
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &prm);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: 293.15 }))]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    run(&b.p, 0)
}

#[test]
fn pipe_user_friction_laminar_turbulent() {
    // laminar: Hagen-Poiseuille
    let (d, len, q): (f64, f64, f64) = (0.010, 2.0, 0.6 / 60000.0);
    let hp = 128.0 * 1.002e-3 * len * q / (PI * d.powi(4));
    let user = line(10.0, 0.6, true);
    let built = line(10.0, 0.6, false);
    let (dp_u, dp_b) = (last(&user, "Pipe", "pressure drop"), last(&built, "Pipe", "pressure drop"));
    let re = last(&user, "Pipe", "Reynolds number");
    assert!(re > 1000.0 && re < 1500.0, "laminar case Re {re}");
    assert!(rel(dp_u, hp) < 0.01, "laminar dp {dp_u} Pa vs Hagen-Poiseuille {hp} Pa");
    assert!(rel(dp_u, dp_b) < 1e-9, "laminar dp: user code {dp_u} Pa vs built-in {dp_b} Pa");

    // turbulent: Blasius
    let (d, q) = (0.020, 50.0 / 60000.0);
    let user = line(20.0, 50.0, true);
    let built = line(20.0, 50.0, false);
    let (dp_u, dp_b) = (last(&user, "Pipe", "pressure drop"), last(&built, "Pipe", "pressure drop"));
    let re = last(&built, "Pipe", "Reynolds number");
    assert!(re > 4.0e4 && re < 7.0e4, "turbulent case Re {re}");
    let f_blasius = 0.3164 * re.powf(-0.25);
    let ratio = f_blasius / darcy(Corr::Colebrook, re, 15e-6 / d);
    assert!(
        rel(dp_u / dp_b, ratio) < 1e-5,
        "dp user / built-in = {} vs f_Blasius / f_Colebrook = {ratio}",
        dp_u / dp_b
    );
    let v = q / (PI * d * d / 4.0);
    let blasius_dp = f_blasius * (2.0 / d) * 998.2 * v * v / 2.0;
    assert!(rel(dp_u, blasius_dp) < 0.01, "turbulent dp {dp_u} Pa vs Blasius {blasius_dp} Pa (Re {re:.0})");
}

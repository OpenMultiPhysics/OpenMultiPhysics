#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "ANCF cables: clamped versus pinned",
        "After demo_FEA_cables / demo_FEA_beams_constr: two ANCF cables hang under gravity. One end of the first is clamped (Fixed Support + Slope Clamp, ChLinkNodeSlopeFrame keeps its slope horizontal); the second is only pinned and swings down. Checks: the clamped cable (d = 20 mm, E = 200 MPa, EI = 1.57 N m^2, rho A = 0.314 kg/m) sags statically by w L^4 / (8 EI) = 0.245 m under its weight, so it swings to about twice that, with first period 2 pi / (3.516 / L^2 sqrt(EI / (rho A))) = 0.80 s (run: tip -0.451 m at 0.39 s, period 0.78 s; large deflections stiffen it slightly and shorten the reach); the pinned cable whips past the rigid-rod tip speed sqrt(3 g L) = 5.42 m/s (run: 5.66 m/s).",
    );
    let mk = |b: &mut B, name: &str, x: f32, y: f64| {
        let c = b.add(
            "fe_line",
            name,
            x,
            200.0,
            &[("element", ch("ANCF cable")), ("size", n(0.05)), ("min_size", n(0.05)), ("d", n(0.02)), ("E", n(2e8)), ("rho", n(1000.0)), ("beta", n(1e-3))],
        );
        b.set_fe(c, line(vec![[0.0, y, 0.0], [1.0, y, 0.0]], vec![]));
        c
    };
    let clamped = mk(&mut b, "Clamped", 260.0, 0.0);
    let pin = |b: &mut B, c: u32, x: f32, name: &str| {
        let f = b.add("fixed_support", name, x, 120.0, &[("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))]);
        b.con(f, "to", c, "end A");
    };
    pin(&mut b, clamped, 80.0, "Pin 1");
    let sc = b.add("slope_clamp", "Slope clamp", 80.0, 300.0, &[]);
    b.con(sc, "to", clamped, "end A");
    let pinned = mk(&mut b, "Pinned", 520.0, 0.3);
    pin(&mut b, pinned, 640.0, "Pin 2");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}

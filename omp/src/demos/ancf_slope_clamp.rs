#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "ANCF cables: clamped versus pinned",
        "After demo_FEA_cables / demo_FEA_beams_constr: two ANCF cables hang under gravity. One end of the first is clamped (Fixed Support + Slope Clamp, ChLinkNodeSlopeFrame keeps its slope horizontal); the second is only pinned and swings down.",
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

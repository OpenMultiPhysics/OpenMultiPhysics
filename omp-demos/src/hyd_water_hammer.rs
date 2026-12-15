#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Classical water hammer: a valve at the end of a 100 m steel pipe closes in 10 ms.
pub fn build() -> Project {
    let mut b = B::new(
        "Water hammer - fast valve closure in a 100 m steel pipe",
        "Reservoir (30 bar) feeding a 100 m long steel pipe (100 mm inner diameter, 5 mm wall, E = 200 GPa, anchored) that ends in a valve; the valve closes from fully open to closed between t = 0.10 s and 0.11 s against a 29.8 bar outlet. Method of characteristics (reach length = wave speed x step 1 ms, 74 reaches). Analytic check (Joukowsky): the wave speed of the pipe is a = sqrt(K/rho / (1 + (1 - nu^2) K D/(E e))) = 1349 m/s (the model adjusts it to 1351 m/s to make the reaches an integer number, Pipe | wave speed); the initial flow is 507 L/min (1.08 m/s); a closure that is fast against 2L/a = 0.148 s raises the pressure at the valve by dp = rho a v = 14.5 bar, from 29.9 to 44.4 bar (compare Pipe | maximum pressure, Pipe | outlet pressure); the pressure at the valve stays high for 2L/a and then the reflection from the reservoir lowers it by the same amount, and the oscillation repeats with the period 4L/a = 0.296 s between about 44.5 and 15.5 bar (square wave, decaying through the wall friction of the flow reversal). The mass balance of the network closes to 1e-8 kg/s (liquid network | largest mass residual).",
    );
    let up = b.add("hyd_ambient", "Reservoir", 0.0, 0.0, &[("p", f(FnSpec::Const { v: 30.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    let pipe = b.add(
        "hyd_pipe",
        "Pipe",
        250.0,
        0.0,
        &[("mode", ch("Wave (method of characteristics)")), ("len", n(100.0)), ("d", n(100.0)), ("rough", n(15.0)), ("E_wall", n(200.0)), ("t_wall", n(5.0)), ("poisson", n(0.3)), ("nseg", i(10))],
    );
    let valve = b.add(
        "hyd_valve_2way",
        "Valve",
        500.0,
        0.0,
        &[("kvs", n(100.0)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.1, 1.0], [0.11, 0.0], [10.0, 0.0]] }))],
    );
    let dn = b.add("hyd_ambient", "Outlet", 700.0, 0.0, &[("p", f(FnSpec::Const { v: 29.8 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    b.con(up, "node", pipe, "in");
    b.con(pipe, "out", valve, "in");
    b.con(valve, "out", dn, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}

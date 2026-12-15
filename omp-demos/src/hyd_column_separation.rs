#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Water hammer with column separation: the rarefaction wave of the closure falls below the vapour pressure.
pub fn build() -> Project {
    let mut b = B::new(
        "Column separation - vapour cavities after a fast valve closure",
        "The pipe of the water hammer example (100 m, 100 mm, steel, 1.08 m/s) fed from a 3 bar reservoir. The Joukowsky rise rho a v = 14.5 bar is larger than the pressure (3 bar), so after the closure at t = 0.10 s the pressure at the valve would have to fall to about -11 bar: the liquid cannot take tension and the pressure stays at the vapour pressure of water at 20 C, 2.34 kPa (0.023 bar), while vapour cavities (discrete vapour cavity model, Hydraulic Settings | Vapour cavities) grow in the pipe reaches and at the valve node. Checks: the lowest pressure of the run is the vapour pressure, 0.0233 bar (Pipe | minimum pressure, Pipe | lowest pressure metric; the unclamped linear wave would give about -11 bar); the cavities fill with the flow imbalance: their volume is the integral of the net inflow (a reservoir and the reflected waves feed them; the largest cavity is a few tenths of a litre in the pipe and about a litre at the valve node, Pipe | cavity volume, Valve node | vapour volume, of the 785 L of the pipe); when the cavities collapse the re-joining liquid columns hit the valve and give a pressure peak that is higher than the Joukowsky value of the initial flow (Pipe | peak pressure metric, about 18 bar here, further up in the first cavity collapse of a lower reservoir pressure).",
    );
    b.add("hyd_setup", "Settings", 0.0, 220.0, &[("cavitation", yes())]);
    let up = b.add("hyd_ambient", "Reservoir", 0.0, 0.0, &[("p", f(FnSpec::Const { v: 3.0 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    let pipe = b.add(
        "hyd_pipe",
        "Pipe",
        250.0,
        0.0,
        &[("mode", ch("Wave (method of characteristics)")), ("len", n(100.0)), ("d", n(100.0)), ("rough", n(15.0)), ("E_wall", n(200.0)), ("t_wall", n(5.0)), ("nseg", i(10))],
    );
    let node = b.add("hyd_junction", "Valve node", 500.0, 0.0, &[("vol", n(0.01))]);
    let valve = b.add(
        "hyd_valve_2way",
        "Valve",
        700.0,
        0.0,
        &[("kvs", n(100.0)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.1, 1.0], [0.11, 0.0], [10.0, 0.0]] }))],
    );
    let dn = b.add("hyd_ambient", "Outlet", 900.0, 0.0, &[("p", f(FnSpec::Const { v: 2.8 })), ("T", f(FnSpec::Const { v: 293.15 }))]);
    b.con(up, "node", pipe, "in");
    b.con(pipe, "out", node, "node");
    b.con(node, "node", valve, "in");
    b.con(valve, "out", dn, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}

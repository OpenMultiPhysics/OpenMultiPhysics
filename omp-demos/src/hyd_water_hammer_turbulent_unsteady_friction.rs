#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Two identical 100 m water lines closing a valve in 10 ms, one with quasi-steady Churchill friction and a pipe anchored at both ends, one with Haaland friction, Vardy-Brown unsteady friction and a pipe anchored at the upstream end only.
pub fn build() -> Project {
    let mut b = B::new(
        "Turbulent water hammer - Vardy-Brown unsteady friction, Churchill and Haaland friction and pipe anchoring",
        "A 100 m thin-walled steel pipe (d = 100 mm, wall 2 mm, E = 200 GPa, ν = 0.3, roughness 50 µm, solved by the method of characteristics, about 80 reaches chosen by the solver from the time step) carries water from a 30 bar reservoir at v = 1.05 m/s (Re about 1e5, turbulent) into a 29.8 bar outlet through a valve (Kvs = 100) that closes between 0.10 s and 0.11 s. Line 1: the all-regime Churchill friction correlation, no unsteady friction, pipe anchored against axial motion at both ends. Line 2: Haaland friction, the Vardy-Brown turbulent unsteady friction model and a pipe anchored at the upstream end only. Checks: (1) wave speed (Korteweg, a = √(K/ρ / (1 + c·K·D/(E·e))) with K = 2.18 GPa, ρ = 998 kg/m³ and c = 1 - ν² for both ends anchored or c = 1 - ν/2 for one end anchored): 1208 m/s and 1221 m/s, adjusted by the solver to a whole number of reaches: 1204.8 and 1219.5 m/s; (2) Joukowsky surge Δp = ρ·a·Δv = 12.7 bar above the 29.8 bar valve pressure, so the first high plateau at the valve is about 42.5 bar; (3) the period 4L/a = 0.332 s and 0.328 s; (4) friction damps the oscillation: the high plateau drops from cycle to cycle by 0.27 bar (quasi-steady friction: 42.56, 42.29, 42.03, 41.78 bar) and by 0.4-0.5 bar with the Vardy-Brown model (42.85, 42.35, 41.89, 41.45 bar), whose weighting-function convolution adds frequency dependent damping that quasi-steady friction cannot.",
    );
    let c1 = b.add("hyd_ambient", "Reservoir Baseline", 128.0, 110.0, &[("p", fc(30.0)), ("T", fc(293.15))]);
    let c2 = b.add(
        "hyd_pipe",
        "Pipe Baseline",
        310.0,
        110.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(100.0)),
            ("d", n(100.0)),
            ("rough", n(50.0)),
            ("E_wall", n(200.0)),
            ("t_wall", n(2.0)),
            ("poisson", n(0.3)),
            ("nseg", i(10)),
            ("corr", ch("Churchill (all regimes)")),
            ("unsteady", ch("Off")),
            ("anchoring", ch("Anchored (no axial motion)")),
        ],
    );
    let c3 = b.add("hyd_valve_2way", "Valve Baseline", 482.0, 110.0, &[("kvs", n(100.0)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.1, 1.0], [0.11, 0.0], [10.0, 0.0]] }))]);
    let c4 = b.add("hyd_ambient", "Outlet Baseline", 654.0, 110.0, &[("p", fc(29.8)), ("T", fc(293.15))]);
    let c5 = b.add("hyd_ambient", "Reservoir VardyBrown", 134.0, 230.0, &[("p", fc(30.0)), ("T", fc(293.15))]);
    let c6 = b.add(
        "hyd_pipe",
        "Pipe VardyBrown",
        322.0,
        230.0,
        &[
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(100.0)),
            ("d", n(100.0)),
            ("rough", n(50.0)),
            ("E_wall", n(200.0)),
            ("t_wall", n(2.0)),
            ("poisson", n(0.3)),
            ("nseg", i(10)),
            ("corr", ch("Haaland")),
            ("unsteady", ch("Vardy–Brown (turbulent)")),
            ("anchoring", ch("Anchored at the upstream end only")),
        ],
    );
    let c7 = b.add("hyd_valve_2way", "Valve VardyBrown", 498.0, 230.0, &[("kvs", n(100.0)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.1, 1.0], [0.11, 0.0], [10.0, 0.0]] }))]);
    let c8 = b.add("hyd_ambient", "Outlet VardyBrown", 680.0, 230.0, &[("p", fc(29.8)), ("T", fc(293.15))]);
    b.con(c1, "node", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "node");
    b.con(c5, "node", c6, "in");
    b.con(c6, "out", c7, "in");
    b.con(c7, "out", c8, "node");
    b.p.cases.cases = ["Case 1"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5;
    s.dt = 0.001;
    s.out_dt = 0.001;
    s.gravity = [0.0; 3];
    b.p
}

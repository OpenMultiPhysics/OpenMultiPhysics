#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Laminar water hammer in an oil line: quasi-steady friction against Zielke's frequency-dependent friction.
pub fn build() -> Project {
    let mut b = B::new(
        "Unsteady friction - laminar water hammer, quasi-steady against Zielke",
        "Three identical oil lines (ISO VG 46 at 40 °C: ρ = 858 kg/m³, ν = 46 mm²/s), each a 20 bar reservoir, a 20 m steel tube (10 mm bore, 1 mm wall) and a valve that closes in 2 ms at t = 20 ms. The initial velocity is about 0.1 m/s (Re ≈ 21, laminar). The tubes differ only in the friction model of the characteristics grid: quasi-steady (Darcy, 64/Re), Zielke's convolution with the exact laminar weighting function (20-term exponential fit, Vardy–Brown recursion), and Trikha's 3-term approximation. Analytic check: the transfer-matrix propagation constant of laminar flow, Γ(s) = (s/a)/√(1 − 2·I₁(z)/(z·I₀(z))), z = R·√(s/ν), gives for the reservoir – closed-valve line the fundamental Γ(s)·L = iπ/2. With the wave speed of the grid a = 1277 m/s (Pipe | wave speed; Korteweg 1269 m/s, adjusted to 47 reaches) its root is s = −10.6 ± i·90.8 1/s: the pressure oscillation at the valve decays as e^(−10.6·t) with the period 69.2 ms, while quasi-steady friction gives s = −7.36 ± i·100.0 1/s (decay 7.36 1/s, period 62.8 ms ≈ 4L/a). Expected: the decay rate of the fundamental at the valve (outlet pressure) is about 10.9 1/s with Zielke (+2 %), 7.5 1/s quasi-steady (+2 %) and 10.1 1/s with Trikha (−5 %), and the Zielke period is 69 ms (the unsteady wall shear also adds inertia, a 10 % longer period); Joukowsky: the first rise at the valve is ρ·a·v₀ ≈ 1.06 bar.",
    );
    let pipe_params = |model: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("mode", ch("Wave (method of characteristics)")),
            ("len", n(20.0)),
            ("d", n(10.0)),
            ("rough", n(1.5)),
            ("E_wall", n(200.0)),
            ("t_wall", n(1.0)),
            ("poisson", n(0.3)),
            ("nseg", i(40)),
            ("unsteady", ch(model)),
        ]
    };
    let lines = [("QuasiSteady", "Off"), ("Zielke", "Zielke (laminar)"), ("Trikha", "Zielke – Trikha 3-term approximation")];
    for (k, &(name, model)) in lines.iter().enumerate() {
        let y = 160.0 * k as f32;
        let up = b.add("hyd_ambient", &format!("Reservoir{name}"), 0.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: 20.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
        let pipe = b.add("hyd_pipe", name, 250.0, y, &pipe_params(model));
        let valve = b.add("hyd_valve_2way", &format!("Valve{name}"), 500.0, y, &[("kvs", n(0.05)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
        let dn = b.add("hyd_ambient", &format!("Outlet{name}"), 700.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: 19.5 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
        b.con(up, "node", pipe, "in");
        b.con(pipe, "out", valve, "in");
        b.con(valve, "out", dn, "node");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.6;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Pressure waves in a hydraulic hose: wave speed from the volumetric expansion, damping by Kelvin–Voigt creep.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic hose - wave speed from the volumetric expansion, viscoelastic creep",
        "Two oil lines (ISO VG 46 at 40 °C), each a 50 bar reservoir, a 10 m hose (10 mm bore, volumetric expansion 0.06 cm³/(m·bar)) and a valve that closes in 2 ms at t = 20 ms; the initial velocity is about 0.1 m/s (laminar). The first hose is purely elastic, the second has a Kelvin–Voigt creep element with r = J₁/J₀ = 0.3 and τ = 5 ms (rubber hoses creep by 20–50 % of their instantaneous expansion within milliseconds). Analytic checks: the wave speed of the hose is a = 1/√(ρ·(1/B + C'/A)) with C' = 0.06 cm³/(m·bar) = 6·10⁻¹³ m²/Pa over A = 78.5 mm², B = 1.505 GPa and ρ = 861 kg/m³ at 50 bar: a = 374 m/s (adjusted to 377 m/s for 53 reaches, Hose | wave speed; a steel tube would carry 1270 m/s). The line equations Γ² = s·(s + 32ν/D²)·(1/a² + ρ·r·χ/(1 + s·τ)), χ = C'/A, with Γ·L = iπ/2 for the reservoir – closed valve line give the fundamental: elastic s = −7.36 ± i·58.8 1/s (period 106.8 ms, laminar friction only), viscoelastic s = −8.90 ± i·52.0 1/s (period 120.9 ms). Expected: the pressure oscillation at the valve (outlet pressure) of the elastic hose has the period 107 ms and decays at 7.4 1/s; creep lengthens the period by 13 % to 121 ms and raises the decay rate to 8.9 1/s; the Joukowsky rise is ρ·a·v₀ ≈ 0.32 bar, and the creep volume of the viscoelastic hose follows the pressure with the lag τ.",
    );
    let hoses = [("ElasticHose", false), ("ViscoelasticHose", true)];
    for (k, &(name, visco)) in hoses.iter().enumerate() {
        let y = 160.0 * k as f32;
        let up = b.add("hyd_ambient", &format!("Reservoir{k}"), 0.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: 50.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
        let hose = b.add(
            "hyd_pipe",
            name,
            250.0,
            y,
            &[
                ("mode", ch("Wave (method of characteristics)")),
                ("len", n(10.0)),
                ("d", n(10.0)),
                ("rough", n(15.0)),
                ("wall", ch("Hose (volumetric expansion)")),
                ("vol_exp", n(0.06)),
                ("visco", Value::Bool(visco)),
                ("creep1", n(0.3)),
                ("tau1", n(5.0)),
                ("creep2", n(0.0)),
                ("nseg", i(40)),
            ],
        );
        let valve = b.add("hyd_valve_2way", &format!("Valve{k}"), 500.0, y, &[("kvs", n(0.05)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
        let dn = b.add("hyd_ambient", &format!("Outlet{k}"), 700.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: 49.6 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
        b.con(up, "node", hose, "in");
        b.con(hose, "out", valve, "in");
        b.con(valve, "out", dn, "node");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.8;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}

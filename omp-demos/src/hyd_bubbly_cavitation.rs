#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Aerated oil in wave pipes: Rayleigh–Plesset bubbles at every node, mixture wave speed and gaseous cavitation.
pub fn build() -> Project {
    let mut b = B::new(
        "Aerated oil - bubbly-mixture wave speed and gaseous cavitation",
        "Hydraulic oil (ISO VG 46 at 40 °C) with 0.2 % free air (normal volume at 1 atm) in 10¹¹ bubbles per m³, and dissolved air at saturation at 1 atm (Bunsen coefficient 0.09). The Hydraulic Settings use the bubbly-mixture model: every interior node of the wave pipes carries its bubbles, whose radius follows the Rayleigh–Plesset equation with the node pressure (isothermal gas, surface tension 0.03 N/m), and whose free air moves towards Henry's equilibrium with the release time 50 ms (supersaturated) and the absorption time 100 s (undersaturated). Line 1: a 10 bar reservoir, a 20 m steel tube (10 mm bore, 1 mm wall) and a valve closing at 20 ms (v₀ ≈ 0.1 m/s). Analytic check (Wood / Wylie & Streeter): at 10 bar the air takes the void fraction α = θ₀·p_atm/p_g = 2.0·10⁻⁴ (p_g = p + 2σ/R, R = 7.9 µm), and the mixture wave speed is a_m = a/√(1 + α·ρ·a²/K_g) with K_g = κ·p_g − 2σ/(3R) = 1.005 MPa and the liquid-and-wall wave speed of the grid a = 1277 m/s (Pipe | wave speed): a_m = 1128 m/s, 11.6 % below the bubble-free value. Expected: the pressure at the valve of Line 1 (outlet pressure) oscillates with the period 4L/a_m = 70.9 ms instead of 62.7 ms, the Joukowsky rise is ρ·a_m·v₀ ≈ 0.94 bar, and the gas volume of the tube (gas volume, 316 mm³ at rest) changes by −α·V·Δp/K_g ≈ −31 mm³ per bar of pressure rise. Line 2: a 2 bar reservoir, a 20 m tube of 20 mm bore at about 1 m/s (18.7 L/min); the pressure at the valve end is 1.37 bar before the closure, where the air has α = 1.4·10⁻³ and a_m ≈ 320 m/s. The closure first raises the pressure by about ρ·a_m·v₀ ≈ 2.8 bar; the compressed gas stiffens (a_m approaches 1000 m/s at 8 bar), the front steepens and the pressure at the valve reaches 8 bar; the reflected wave then pulls the line below the saturation pressure into gaseous cavitation (the pressure stays above the vapour pressure of the oil): the line sags to about 0.93 bar for 0.1 s, below the saturation pressure of the dissolved air (1.013 bar), and the bubbles grow to a void fraction of about 0.9 % (largest void fraction, 6 times the rest value; the Henry equilibrium at 0.93 bar, θ_eq = 0.092 − 0.09·p/p_atm, would allow 1.03 %, of which the 50 ms release time lets the bubbles take 87 %); the supersaturated liquid releases air into them (free gas content rises above its initial 0.002 during the low-pressure phases and is not reabsorbed within the run), and the oscillation is damped far faster than by friction.",
    );
    b.add(
        "hyd_setup",
        "HydraulicSettings",
        350.0,
        -160.0,
        &[
            ("air_model", ch("Bubbly mixture (Rayleigh–Plesset nuclei, gas release / absorption)")),
            ("air", n(0.002)),
            ("gamma", n(1.0)),
            ("bunsen", n(0.09)),
            ("p_sat", n(1.01325)),
            ("n_nuc", n(1e11)),
            ("r_nuc", n(2.0)),
            ("sigma", n(0.03)),
            ("tau_rel", n(0.05)),
            ("tau_abs", n(100.0)),
            ("cavitation", Value::Bool(true)),
        ],
    );
    // (name, reservoir [bar], outlet [bar], bore [mm], valve Kvs [m³/h])
    let lines = [("Line1", 10.0, 9.5, 10.0, 0.05), ("Line2", 2.0, 1.1, 20.0, 2.0)];
    for (k, &(name, p_up, p_dn, d, kvs)) in lines.iter().enumerate() {
        let y = 160.0 * k as f32;
        let up = b.add("hyd_ambient", &format!("Reservoir{name}"), 0.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: p_up })), ("T", f(FnSpec::Const { v: 313.15 }))]);
        let pipe = b.add(
            "hyd_pipe",
            name,
            250.0,
            y,
            &[("mode", ch("Wave (method of characteristics)")), ("len", n(20.0)), ("d", n(d)), ("rough", n(1.5)), ("E_wall", n(200.0)), ("t_wall", n(1.0)), ("poisson", n(0.3)), ("nseg", i(40))],
        );
        let valve = b.add("hyd_valve_2way", &format!("Valve{name}"), 500.0, y, &[("kvs", n(kvs)), ("position", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.02, 1.0], [0.022, 0.0], [10.0, 0.0]] }))]);
        let dn = b.add("hyd_ambient", &format!("Outlet{name}"), 700.0, y, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", f(FnSpec::Const { v: p_dn })), ("T", f(FnSpec::Const { v: 313.15 }))]);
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

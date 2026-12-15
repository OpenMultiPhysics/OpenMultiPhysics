#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Eddy-current loss of a 0D magnetic core heating a thermal mass.
/// Parameters: imposed 200 A*turn sine at 400 Hz, core l = 0.2 m, A = 4 cm^2, k_stack = 0.95, mu_r = 2000, 0.5 mm gap,
/// classical eddy coefficient k_c = 5 W s^2 / (m^3 T^2) (P = k_c (f B_pk)^2 per unit volume), C = 1 J/K, G = 0.5 W/K.
/// Analytic check: R_core = l / (mu0 mu_r A k_stack) = 2.09e5 1/H and R_gap = g / (mu0 A) = 9.95e5 1/H give a peak flux
/// F / (R_core + R_gap) = 0.166 mWb, B_pk = 0.437 T in the iron, P = k_c (f B_pk)^2 l A k_stack = 11.6 W, and the mass
/// warms as dT = (P / G) (1 - exp(-t G / C)): 22.1 K after 6 s (tau = 2 s).
pub fn build() -> Project {
    let mur = 2000.0;
    let mu0 = std::f64::consts::PI * 4e-7;
    let bh = FnSpec::Table {
        pts: vec![[0.0, 0.0], [500.0, mur * mu0 * 500.0], [1000.0, mur * mu0 * 1000.0], [1.0e5, mur * mu0 * 1000.0 + mu0 * 10.0 * 99000.0]],
    };
    let mut b = B::new(
        "Core eddy loss heating a thermal mass (0D magnetics + heat)",
        "A 200 A·turn, 400 Hz sinusoidal MMF drives flux through a linear core (μ_r = 2000, l = 0.2 m, A = 4 cm², k_stack = 0.95) in series with a 0.5 mm air gap (A = 4 cm²). The core's classical eddy-current loss P = k_c (f B_pk)² V with k_c = 5 W·s²/(m³·T²) goes through its 'heat' interface into a 1 J/K thermal mass that leaks 0.5 W/K to a 25 °C ambient. Analytic check: R_core = l / (μ₀ μ_r A k_stack) = 2.09·10⁵ 1/H and R_gap = g / (μ₀ A) = 9.95·10⁵ 1/H give a peak flux Φ = F / (R_core + R_gap) = 0.166 mWb and B_pk = Φ / (A k_stack) = 0.437 T in the iron, so P = k_c (f B_pk)² l A k_stack = 11.6 W and the mass warms as ΔT = (P / G)(1 − e^(−t G / C)): ΔT = 22.1 K after 6 s (τ = 2 s). Energy check: the heat that left the core equals the heat stored plus the heat leaked.",
    );

    let coil = b.add(
        "mag_mmf",
        "Coil",
        100.0,
        100.0,
        &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Sine { amp: 200.0, freq: 400.0, phase: 0.0, offset: 0.0 }))],
    );
    let core = b.add(
        "mag_core",
        "Core",
        300.0,
        100.0,
        &[
            ("length", n(0.2)),
            ("area", n(4.0e-4)),
            ("k_stack", n(0.95)),
            ("material", ch("Custom")),
            ("bh_curve", f(bh)),
            ("loss_model", ch("Bertotti")),
            ("kh", n(0.0)),
            ("kc", n(5.0)),
            ("ke", n(0.0)),
            ("alpha", n(2.0)),
        ],
    );
    let gap = b.add("mag_reluctance", "Gap", 500.0, 100.0, &[("gap", n(0.5e-3)), ("area", n(4.0e-4))]);
    let mref = b.add("mag_ground", "MagRef", 300.0, 260.0, &[]);
    let body = b.add("th_mass", "Body", 300.0, -60.0, &[("c", n(1.0)), ("T0", n(298.15))]);
    let leak = b.add("th_conduction", "Leak", 500.0, -60.0, &[("mode", ch("Thermal conductance")), ("g", n(0.5))]);
    let amb = b.add("th_temperature", "Ambient", 700.0, -60.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);

    b.con(mref, "m", coil, "a");
    b.con(coil, "b", core, "a");
    b.con(core, "b", gap, "a");
    b.con(gap, "b", mref, "m");
    b.con(core, "heat", body, "node");
    b.con(body, "node", leak, "a");
    b.con(leak, "b", amb, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6.0;
    s.dt = 2.5e-5;
    s.out_dt = 0.0101;
    s.gravity = [0.0; 3];
    s.circuit.t_amb = 25.0;
    b.p
}

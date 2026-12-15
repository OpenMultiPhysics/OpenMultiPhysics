#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Copper loss of a 0D magnetic winding heating a thermal mass whose resistance rises with temperature.
/// Parameters: I = 2 A, r = 5 Ohm at 25 C (copper alpha = 0.00393 1/K), C = 30 J/K, G = 1 W/K to a 25 C ambient.
/// Analytic check: P(T) = I^2 r0 (1 + alpha dT) = G dT gives dT_ss = P0 / (G - alpha P0) with P0 = 20 W, i.e.
/// 21.70 K, and the time constant tau = C / (G - alpha P0) = 32.56 s: dT(t) = dT_ss (1 - exp(-t / tau)).
pub fn build() -> Project {
    let mut b = B::new(
        "Winding copper loss heating a thermal mass (0D magnetics + heat)",
        "A 100-turn winding (r = 5 Ω at 25 °C, copper α = 0.00393 1/K) carries 2 A through a 1 mm air-gap reluctance. Its copper loss goes through the winding's 'heat' interface into a 30 J/K thermal mass that leaks 1 W/K to a 25 °C ambient, and the warmer winding has a larger resistance. Analytic check: the loss P = I² r₀ (1 + α ΔT) = 20 W (1 + α ΔT) balances G ΔT at ΔT_ss = P₀ / (G − α P₀) = 21.70 K, approached with τ = C / (G − α P₀) = 32.56 s. Energy check: the heat that left the winding equals the heat stored in the mass plus the heat leaked to the ambient.",
    );

    let coil = b.add(
        "mag_mmf",
        "Coil",
        120.0,
        100.0,
        &[
            ("N", n(100.0)),
            ("r", n(5.0)),
            ("alpha_r", n(0.00393)),
            ("T_ref", n(25.0)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
        ],
    );
    let gap = b.add("mag_reluctance", "Gap", 120.0, 260.0, &[("gap", n(1.0e-3)), ("area", n(4.0e-4))]);
    let mref = b.add("mag_ground", "MagRef", 20.0, 260.0, &[]);
    let body = b.add("th_mass", "Body", 340.0, 100.0, &[("c", n(30.0)), ("T0", n(298.15))]);
    let leak = b.add("th_conduction", "Leak", 520.0, 100.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
    let amb = b.add("th_temperature", "Ambient", 700.0, 100.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);

    b.con(mref, "m", coil, "a");
    b.con(coil, "b", gap, "a");
    b.con(gap, "b", mref, "m");
    b.con(coil, "heat", body, "node");
    b.con(body, "node", leak, "a");
    b.con(leak, "b", amb, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 200.0;
    s.dt = 0.5;
    s.out_dt = 0.5;
    s.gravity = [0.0; 3];
    s.circuit.t_amb = 25.0;
    b.p
}

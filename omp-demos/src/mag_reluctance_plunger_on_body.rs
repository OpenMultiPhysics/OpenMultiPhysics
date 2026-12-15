#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Variable air-gap reluctance pulling a 3D rigid plunger against a spring.
/// Parameters: V = 10 V on r = 10 Ohm, N = 100 turns (steady NI = 100 A), pole area A = 4 cm^2, gap
/// g(x) = g0 - x with g0 = 1 mm, plunger mass 0.1 kg on a z-prismatic joint, spring k = 2e4 N/m (rest length 0.05 m).
/// Analytic check: F = (1/2) mu0 A (N I)^2 / g^2 (2.513 N at x = 0); equilibrium where k*x = F(x):
/// x_eq = 0.19292 mm (g = 0.80708 mm, F = 3.858 N); steady current V/r = 1 A.
pub fn build() -> Project {
    let mut b = B::new(
        "Reluctance force on a spring-loaded plunger (0D + 3D mechanics)",
        "A 10 V DC supply drives a 100-turn winding (r = 10 Ω, steady 1 A, N·I = 100 A) on a 0D magnetic circuit whose only reluctance is a variable air gap g(x) = g₀ − x (g₀ = 1 mm, A = 4 cm²). The gap is wired through its 'mech' interface to a 0.1 kg plunger on a z-prismatic joint, held by a 2·10⁴ N/m damped spring (60 N·s/m). The virtual-work force is F = ½ μ₀ A (N I)² / g² = 2.513 N at x = 0, and the plunger settles where k x = F(x): x_eq = 0.1929 mm (g = 0.807 mm, F = 3.858 N). Energy check: the energy entering the winding minus the copper loss equals the stored magnetic energy plus the kinetic and spring energy plus the damper dissipation.",
    );

    let sup = b.add("el_vsource", "Supply", 60.0, 100.0, &[("wave", ch("DC")), ("dc", n(10.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 240.0, &[]);
    let coil = b.add(
        "mag_mmf",
        "Coil",
        260.0,
        100.0,
        &[("N", n(100.0)), ("r", n(10.0)), ("i_src", f(FnSpec::Const { v: 1.0 }))],
    );
    let gap = b.add(
        "mag_reluctance",
        "Gap",
        460.0,
        100.0,
        &[("gap", n(1.0e-3)), ("area", n(4.0e-4)), ("stroke_scale", n(-1.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    let mref = b.add("mag_ground", "MagRef", 360.0, 240.0, &[]);
    let plunger = b.add("body", "Plunger", 660.0, 100.0, &[("mass_mode", ch("Point mass")), ("mass", n(0.1)), ("pos", v3(0.0, 0.0, 0.0))]);
    let guide = b.add("prismatic", "Guide", 660.0, 240.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = b.add(
        "tsda",
        "Spring",
        820.0,
        100.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),   // anchor on the ground, above the plunger
            ("pb", v3(0.0, 0.0, -0.05)), // point on the plunger
            ("k", n(2.0e4)),
            ("c", n(60.0)),
            ("l0", n(0.05)),
        ],
    );
    let frame = b.add("ground", "Frame", 820.0, 240.0, &[]);

    b.con(sup, "p", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(mref, "m", coil, "a");
    b.con(coil, "b", gap, "a");
    b.con(gap, "b", mref, "m");
    b.con(gap, "mech", plunger, "frame");
    b.con(guide, "A", plunger, "frame");
    b.con(guide, "B", frame, "frame");
    b.con(spring, "A", frame, "frame");
    b.con(spring, "B", plunger, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.1;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}

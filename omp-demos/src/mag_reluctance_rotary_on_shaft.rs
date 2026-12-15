#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Variable air-gap reluctance driving a rotating shaft against a torsion spring.
/// Parameters: V = 10 V on r = 10 Ohm, N = 100 turns (steady NI = 100 A), pole area A = 4 cm^2, gap
/// g(theta) = g0 - s*theta with g0 = 1 mm and s = 0.05 m/rad, rotor inertia J = 2.5e-4 kg m^2, spring k = 50 N m/rad.
/// Analytic check: torque tau = (1/2) mu0 A (N I)^2 s / g^2 (0.1257 N m at theta = 0); equilibrium where
/// k*theta = tau(theta): theta_eq = 3.8584 mrad (g = 0.8071 mm, tau = 0.1929 N m); steady current V/r = 1 A.
pub fn build() -> Project {
    let mut b = B::new(
        "Reluctance torque on a spring-loaded shaft (0D + 1D shafts)",
        "A 10 V DC supply drives a 100-turn winding (r = 10 Ω, steady 1 A, N·I = 100 A) on a 0D magnetic circuit whose only reluctance is a variable air gap g(θ) = g₀ − s·θ (g₀ = 1 mm, A = 4 cm², s = 0.05 m/rad). The gap is wired through its 'shaft' interface to a 2.5·10⁻⁴ kg m² rotor held by a 50 N·m/rad damped torsion spring. The virtual-work torque is τ = ½ μ₀ A (N I)² s / g² = 0.1257 N·m at θ = 0 and the rotor settles where k θ = τ(θ): θ_eq = 3.858 mrad (g = 0.807 mm, τ = 0.1929 N·m). Energy check: the energy that enters the winding minus the copper loss equals the stored magnetic energy plus the kinetic and spring energy plus the damper dissipation.",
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
        &[("gap", n(1.0e-3)), ("area", n(4.0e-4)), ("stroke_scale", n(-0.05))],
    );
    let mref = b.add("mag_ground", "MagRef", 360.0, 240.0, &[]);
    let rotor = b.add("shaft", "Rotor", 660.0, 100.0, &[("inertia", n(2.5e-4)), ("angle0", n(0.0)), ("speed0", n(0.0))]);
    let spring = b.add("torsion_spring", "Spring", 660.0, 240.0, &[("k", n(50.0)), ("c", n(0.15)), ("phase", n(0.0))]);
    let frame = b.add("shaft_ground", "Frame", 820.0, 240.0, &[]);

    b.con(sup, "p", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(mref, "m", coil, "a");
    b.con(coil, "b", gap, "a");
    b.con(gap, "b", mref, "m");
    b.con(gap, "shaft", rotor, "shaft");
    b.con(spring, "A", rotor, "shaft");
    b.con(spring, "B", frame, "shaft");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.1;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}

#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A free body that takes the reaction of a machine: no joints, no gravity, mass and inertia given.
fn frame(b: &mut B, name: &str, x: f32, y: f32, mass: f64, j: f64) -> u32 {
    let id = b.add("body", name, x, y, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(j, j, j))]);
    b.set_geom(id, box_asset(name, [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    id
}

/// Reaction of electric machines on their housing: a permanent-magnet synchronous generator, an induction generator and a
/// solenoid, each mounted on a free body, with the shaft turning a flywheel (or the plunger). The machine force acts between the
/// rotor (plunger) and the stator, so the total momentum of every lane stays zero.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric machines on a free housing - momentum of the reaction (PMSM, induction machine, solenoid)",
        "Three independent lanes, no gravity, no joints. Each machine takes its shaft (or plunger) interface from a flywheel (a plunger mass) and its housing interface from a free body, so the reaction of the electromagnetic torque (force) acts on that body about the shaft axis (along the stroke axis) instead of on the ground. \
Lane 1: a PMSM (p = 3, R_s = 0.5 Ω, L_d = L_q = 5 mH, ψ_f = 0.1 Wb) turns a 0.05 kg·m² flywheel that starts at 100 rad/s and brakes it into three 2 Ω load resistors; the frame has 0.05 kg·m². \
Lane 2: a 2.2 kW induction machine on a stiff 400 V / 50 Hz sine supply; a 0.5 kg·m² flywheel starts at 164.9 rad/s, 5 % above the synchronous speed 157.1 rad/s of the two pole pairs, so the machine generates and brakes it; the frame has 0.5 kg·m². \
Lane 3: a solenoid on a 12 V supply pulls a 0.05 kg plunger (a translational Shaft) along the x axis of a 0.5 kg cart. \
Check (angular momentum about the shaft axis, linear momentum for the solenoid): J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every instant, and the frame turns against the flywheel (ω_b of the opposite sign of ω_f − ω_f0): after 0.3 s the PMSM frame turns at J_f·Δω/J_b ≈ 20.5 rad/s for Δω = −20.5 rad/s of the flywheel (the machine sees only the relative speed); the induction frame at 3.8 rad/s; for the solenoid m_c·v_c + m_p·v_p = 0, the cart moves opposite to the plunger.",
    );
    // lane 1: PMSM generator
    let f1 = frame(&mut b, "FramePmsm", 360.0, 40.0, 2.0, 0.05);
    let m1 = b.add("el_pmsm", "Pmsm", 200.0, 120.0, &[("preset", ch("Custom")), ("pp", i(3)), ("rs", n(0.5)), ("ld", n(5e-3)), ("lq", n(5e-3)), ("psif", n(0.1)), ("housing_axis", v3(0.0, 0.0, 1.0))]);
    let w1 = b.add("shaft", "FlyPmsm", 360.0, 200.0, &[("inertia", n(0.05)), ("speed0", n(100.0))]);
    let g1 = b.add("el_ground", "GndPmsm", 0.0, 240.0, &[]);
    b.con(m1, "housing", f1, "frame");
    b.con(m1, "shaft", w1, "shaft");
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        let r = b.add("el_resistor", &format!("Load{}", ph.to_uppercase()), 40.0, 40.0 + 80.0 * k as f32, &[("r", n(2.0))]);
        b.con(m1, ph, r, "p");
        b.con(r, "n", g1, "p");
    }
    // lane 2: induction generator on a sine supply
    let f2 = frame(&mut b, "FrameIm", 360.0, 400.0, 2.0, 0.5);
    let m2 = b.add("el_induction", "Induction", 200.0, 480.0, &[("housing_axis", v3(0.0, 0.0, 1.0))]);
    let w2 = b.add("shaft", "FlyIm", 360.0, 560.0, &[("inertia", n(0.5)), ("speed0", n(164.9))]);
    let g2 = b.add("el_ground", "GndIm", 0.0, 600.0, &[]);
    b.con(m2, "housing", f2, "frame");
    b.con(m2, "shaft", w2, "shaft");
    for (k, (ph, deg)) in [("a", 90.0), ("b", -30.0), ("c", 210.0)].iter().enumerate() {
        let v = b.add("el_vsource", &format!("Supply{}", ph.to_uppercase()), 40.0, 400.0 + 80.0 * k as f32, &[("wave", ch("Sine")), ("amp", n(326.6)), ("freq", n(50.0)), ("phase", n(*deg))]);
        b.con(v, "p", m2, ph);
        b.con(v, "n", g2, "p");
    }
    // lane 3: solenoid on a cart
    let cart = frame(&mut b, "Cart", 360.0, 760.0, 0.5, 0.01);
    let sol = b.add("el_solenoid", "Solenoid", 200.0, 840.0, &[("housing_axis", v3(1.0, 0.0, 0.0))]);
    let pl = b.add("shaft", "Plunger", 360.0, 920.0, &[("inertia", n(0.05))]);
    let vs = b.add("el_vsource", "Vs", 40.0, 800.0, &[("dc", n(12.0))]);
    let g3 = b.add("el_ground", "GndSol", 0.0, 960.0, &[]);
    b.con(sol, "housing", cart, "frame");
    b.con(sol, "shaft", pl, "shaft");
    b.con(vs, "p", sol, "p");
    b.con(vs, "n", g3, "p");
    b.con(sol, "n", g3, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}

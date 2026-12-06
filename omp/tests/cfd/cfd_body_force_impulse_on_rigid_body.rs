//! Force link of an immersed body with its rigid body (Newton's third law at the interface): a free cylinder (D = 10 mm,
//! mass 0.05 kg per 1 m of depth, no gravity, no joints) starts at rest in a stream of 0.06 m/s of air (Re = 40, 2D
//! lattice, 480 × 192 cells over 0.4 × 0.16 m, the setup of `cfd_moving_vs_fixed_cylinder` with a free body) and is
//! pushed downstream by the flow. The loads the lattice gives the body are exactly the 'force x' the body channel
//! reports (the resultant of the momentum exchange on the voxelized solid cells, positive downstream), so the impulse
//! the Chrono body receives is the time integral of that channel:
//!     m v_x(t) = ∫₀ᵗ F_x dt.
//! The drag at this Re is ≈ ½ ρ U² D C_d with C_d ≈ 1.5 (Tritton 1959), 3.3·10⁻⁵ N per metre of depth, so the cylinder
//! reaches ≈ 1.3·10⁻³ m/s in 2 s (2 % of the stream: its relative velocity, and the force, stay almost constant).
//! A missing or sign-flipped load (the 'loads' switch, a reaction applied to the wrong body or with the wrong sign)
//! shows up at once as v_x = 0 or v_x < 0.
//! Tolerance 3 % on the impulse: the load of a step acts on the body during the next one (0.25 % of the run by the
//! shifted sampling over 400 outputs, the force of a re-voxelized body jumps by a few percent from step to step, so every
//! step is sampled) and the trapezoid sum. Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

const U: f64 = 0.06;
const D: f64 = 0.01;
const M: f64 = 0.05;

#[test]
fn body_force_impulse_equals_body_momentum() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Body force impulse", "");
    let dom = b.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[("dim", ch("2D (D2Q9, x–y plane)")), ("cells", i(480)), ("u_inf", f(FnSpec::Const { v: U })), ("u_ref", n(U)), ("frame_px", i(16))],
    );
    b.set_geom(dom, rect_asset("Tunnel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let body = b.add("body", "Cylinder", 200.0, 200.0, &[("mass", n(M)), ("pos", v3(-0.1, 0.0, 0.0))]);
    b.set_geom(body, cyl_asset("Cylinder", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], 0.5 * D));
    let cfd = b.add("cfd_body", "Flow", 200.0, 100.0, &[("source", ch("Wired body"))]);
    b.con(cfd, "body", body, "frame");
    b.con(cfd, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.0;
    p.study.dt = 5e-3;
    p.study.out_dt = 5e-3;
    let r = run(&p, 0);
    let fx = channel(&r, "Flow", "force x");
    let vx = last(&r, "Cylinder", "velocity x");
    let dt = p.study.dt;
    let mean_f = fx[fx.len() / 2..].iter().sum::<f64>() / (fx.len() - fx.len() / 2) as f64;
    let f_drag = 0.5 * 1.204 * U * U * D * 1.5;
    assert!(mean_f > 0.5 * f_drag && mean_f < 2.0 * f_drag, "mean drag {mean_f} N/m vs ½ρU²D·C_d (C_d 1.5) = {f_drag} N/m");
    assert!(vx > 0.0, "the cylinder must be pushed downstream: v_x = {vx} m/s");
    // the load of every step acts on the body during the next one
    let impulse: f64 = fx[1..].iter().sum::<f64>() * dt;
    assert!(rel(M * vx, impulse) < 0.03, "m·v_x = {} N·s vs ∫F dt = {impulse} N·s", M * vx);
}

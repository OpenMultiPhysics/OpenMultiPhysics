//! Shaft–body translation coupling (ChShaftBodyTranslation): a 1D shaft used as a translational DOF
//! (inertia = mass in kg, coordinate = displacement along the coupling direction) rigidly follows a free 3D body.
//! A constant force F applied to the shaft (applied_torque) accelerates the shaft mass m_s and the body mass M together,
//! a = F / (M + m_s), along the (normalised) coupling direction d. The work of the force is stored as kinetic
//! energy of the body plus kinetic energy of the shaft: ∫ F·v dt = ½·(M + m_s)·v². Source: Newton's second law
//! for two rigidly coupled masses, work–energy theorem.
//!
//! M = 10 kg, m_s = 0.5 kg, F = 21 N, d = (3, 4, 0)/5 given unnormalised: a = 21/10.5 = 2 m/s², so at t = 1 s the
//! body moves at v = 2·(0.6, 0.8, 0) m/s and the energy is ½·10.5·2² = 21 J (20 J body, 1 J shaft).
//! Tolerances: implicit Euler (dt = 1 ms) is exact for the velocity under a constant force and overshoots the
//! displacement by a·t·dt/2 (0.1 % of ½·a·t² at t = 1 s), so the displacement is checked to 0.3 %.

use crate::common::*;

#[test]
fn shaft_body_trans_force_energy() {
    let (mass, ms, force) = (10.0f64, 0.5f64, 21.0f64);
    let a = force / (mass + ms);
    let d = [0.6, 0.8, 0.0];
    let mut bld = B::new("shaft-body translation", "");
    let cart = bld.add(
        "body",
        "Cart",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    let sh = bld.add("shaft", "Rod", 100.0, 0.0, &[("inertia", n(ms))]);
    let link =
        bld.add("shaft_body_trans", "Link", 50.0, 0.0, &[("axis", v3(3.0, 4.0, 0.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let drive = bld.add("applied_torque", "Drive", 150.0, 0.0, &[("torque", f(FnSpec::Const { v: force }))]);
    bld.add("energy_probe", "Energy", 0.0, 100.0, &[]);
    bld.con(link, "shaft", sh, "shaft");
    bld.con(link, "body", cart, "frame");
    bld.con(drive, "shaft", sh, "shaft");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);

    let t_end = *r.time.last().unwrap();
    let v_exact = a * t_end;
    for (k, ax) in ["x", "y", "z"].iter().enumerate() {
        let v = last(&r, "Cart", &format!("velocity {ax}"));
        assert!((v - d[k] * v_exact).abs() < 1e-3, "body velocity {ax}: {v} vs {}", d[k] * v_exact);
        let x = last(&r, "Cart", &format!("position {ax}"));
        let x_exact = d[k] * 0.5 * a * t_end * t_end;
        assert!((x - x_exact).abs() < 3e-3 * 0.5 * a * t_end * t_end, "body position {ax}: {x} vs {x_exact}");
    }
    // the shaft coordinate rate is the speed along d
    let w = last(&r, "Rod", "speed");
    assert!((w - v_exact).abs() < 1e-3, "shaft speed {w} vs body speed along d {v_exact}");

    // work of the force = kinetic energy of body + shaft (trapezoid of the power channel)
    let pw = channel(&r, "Drive", "power");
    let work: f64 = pw.windows(2).zip(r.time.windows(2)).map(|(w, t)| 0.5 * (w[0] + w[1]) * (t[1] - t[0])).sum();
    let ke_b = last(&r, "Energy", "kinetic energy (bodies)");
    let ke_s = last(&r, "Energy", "kinetic energy (shafts)");
    let e_exact = 0.5 * (mass + ms) * v_exact * v_exact;
    assert!(
        rel(ke_b, 0.5 * mass * v_exact * v_exact) < 1e-3,
        "body kinetic energy {ke_b} vs {}",
        0.5 * mass * v_exact * v_exact
    );
    assert!(
        rel(ke_s, 0.5 * ms * v_exact * v_exact) < 1e-3,
        "shaft kinetic energy {ke_s} vs {}",
        0.5 * ms * v_exact * v_exact
    );
    assert!(rel(work, e_exact) < 1e-3, "work of the force {work} J vs total kinetic energy {e_exact} J");
}

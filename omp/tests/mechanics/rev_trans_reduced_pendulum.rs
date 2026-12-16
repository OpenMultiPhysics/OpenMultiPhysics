//! Revolute-translational link (ChLinkRevoluteTranslational, example `rev_trans`): a pendulum hinged to a massless
//! link whose other end slides without friction along a horizontal line. No horizontal force can act on the pendulum
//! (the slider transmits only forces normal to its line), so its centre of mass moves only vertically (x stays at
//! −0.15 m), and the hinge point keeps its height. With the hinge point on the line's level the pendulum angle φ
//! (from the vertical) obeys the reduced Lagrange equation of a pendulum with a horizontally free pivot, r = L/2 the
//! hinge–centre distance and I the inertia about the centre of mass:
//!   (I + m·r²·sin²φ)·φ̈ + m·r²·sinφ·cosφ·φ̇² + m·g·r·sinφ = 0,   z_cm = −r·cosφ,   F_z = m·(g + z̈_cm).
//! Source: Lagrange's equation for the generalised coordinate φ (centre-of-mass x conserved by the cyclic coordinate).
//!
//! Box pendulum 0.04 × 0.04 × 0.6 m, m = 1 kg (I = m·(0.04² + 0.6²)/12 = 0.030133 kg·m²), r = 0.3 m, released at rest
//! at φ₀ = 30°. The reduction is integrated with RK4 (dt = 1 ms). Numerics: HHT with dt = 0.5 ms (second order); the angle
//! agrees with the reference within 0.1° (0.2 % of the swing, the run gives 0.015° at t = 1.2 s), z_cm within 1e-4 m,
//! x_cm within 1e-6 m, the hinge force on the second part (ground) F_z = −m·(g + z̈_cm) within 0.3 N (HHT
//! acceleration, 2 % of the peak 17.7 N).

use crate::common::*;

fn reduced_pendulum(t_end: f64, dt: f64, m: f64, i_cm: f64, r: f64, g: f64, phi0: f64) -> Vec<(f64, f64)> {
    let f = |s: [f64; 2]| -> [f64; 2] {
        let (ph, om) = (s[0], s[1]);
        let acc =
            -(m * r * r * ph.sin() * ph.cos() * om * om + m * g * r * ph.sin()) / (i_cm + m * r * r * ph.sin().powi(2));
        [om, acc]
    };
    let mut s = [phi0, 0.0];
    let mut out = vec![(0.0, phi0)];
    let steps = (t_end / dt).round() as usize;
    for k in 1..=steps {
        let k1 = f(s);
        let k2 = f([s[0] + 0.5 * dt * k1[0], s[1] + 0.5 * dt * k1[1]]);
        let k3 = f([s[0] + 0.5 * dt * k2[0], s[1] + 0.5 * dt * k2[1]]);
        let k4 = f([s[0] + dt * k3[0], s[1] + dt * k3[1]]);
        for j in 0..2 {
            s[j] += dt / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        out.push((k as f64 * dt, s[0]));
    }
    out
}

#[test]
fn rev_trans_reduced_pendulum() {
    let (m, len, w, g) = (1.0f64, 0.6f64, 0.04f64, 9.81f64);
    let (r_cm, i_cm) = (len / 2.0, m * (w * w + len * len) / 12.0);
    let mut p = demo_id("rev_trans");
    p.study.integrator = Integrator::Hht;
    p.study.dt = 5e-4;
    p.study.t_end = 1.2;
    p.study.out_dt = 0.01;
    let res = run(&p, 0);
    let reference = reduced_pendulum(1.2, 1e-3, m, i_cm, r_cm, g, 30f64.to_radians());
    let pitch = channel(&res, "Pendulum", "orientation pitch (Y)");
    let (x, z) = (channel(&res, "Pendulum", "position x"), channel(&res, "Pendulum", "position z"));
    let az = channel(&res, "Pendulum", "acceleration z");
    let fz = channel(&res, "RevTrans", "reaction Fz");
    let mut swing = 0.0f64;
    for k in 0..res.time.len() {
        let t = res.time[k];
        let idx = (t / 1e-3).round() as usize;
        let phi_ref = reference[idx].1.to_degrees();
        assert!((pitch[k] - phi_ref).abs() < 0.1, "t = {t}: pendulum angle {}° vs reduced model {phi_ref}°", pitch[k]);
        assert!((x[k] + 0.15).abs() < 1e-6, "t = {t}: centre of mass moved horizontally, x = {}", x[k]);
        let z_exact = -r_cm * pitch[k].to_radians().cos();
        assert!((z[k] - z_exact).abs() < 1e-4, "t = {t}: z = {} vs −r·cosφ = {z_exact}", z[k]);
        // the reaction is a result of the solves: from the first step on
        if k > 0 {
            let f_exact = -m * (g + az[k]);
            assert!((fz[k] - f_exact).abs() < 0.3, "t = {t}: hinge force {} N vs −m·(g + z̈) = {f_exact}", fz[k]);
        }
        swing = swing.max(pitch[k].abs());
    }
    assert!(swing > 29.0, "the pendulum did not swing: max |φ| = {swing}°");
}

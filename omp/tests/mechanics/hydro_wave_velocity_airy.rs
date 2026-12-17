//! Water particle velocity of the undisturbed Airy wave at a floating sphere (`hydro_body` channels `wave velocity x/y/z`,
//! example hydro_sphere_regular_waves with the water depth set to 100 m): regular wave of height H = 5 m (amplitude
//! A = 2.5 m), period T = 5 s, travelling along +x, sphere centre at z = -2 m (+ heave).
//!
//! Linear (Airy) theory, with eta = A cos(theta), theta = kx - omega t:
//!   u_x = omega A cosh(k(z + h)) / sinh(k h) cos(theta),   w = omega A sinh(k(z + h)) / sinh(k h) sin(theta),
//!   omega^2 = g k tanh(k h)   (k = 0.1610 1/m for T = 5 s, h = 100 m; kh = 16.1, almost deep water: cosh/sinh -> exp(k z)).
//! At the sphere (z = -2 m) the nominal amplitude factor is e^(kz) = 0.72, so |u| is about 2.3 m/s of the 3.14 m/s at the surface.
//! Source: Dean & Dalrymple (1984), Water Wave Mechanics for Engineers and Scientists, sec. 3.3.
//!
//! SEA-Stack (the wave field of Chrono::FSI-TDPF) evaluates the kinematics at the Wheeler-stretched position
//! z' = h (z - eta) / (h + eta) (wave stretching is on by default in `WaveBase`, which `GetWaveVelocity(pos)` uses), the
//! standard way of defining the field above the mean level, so z in the formulas is replaced by z'. Two checks:
//!  1. horizontal velocity: at every sample after the ramp, u_x = omega eta cosh(k(z' + h))/sinh(k h) with eta the
//!     `wave elevation` channel of the same sample (cos(theta) = eta/A) and z the body height; tolerance 1 % of omega A
//!     (0.03 m/s): the identity is exact in the formulas, the margin covers the dispersion root (k from omega^2 = g k tanh(kh)
//!     with the g of the study) and the quadrature of the stored samples. Vertical velocity u_z against finite-difference
//!     (d eta / dt) * sinh(k(z'+h))/sinh(kh): tolerance 1 % of omega A (measured 0.06 %).
//!  2. phase and fundamental amplitude at the wave frequency (Fourier projection over the three whole periods 25 s ... 40 s):
//!     u_x in phase with eta (0 deg) and w 90 deg ahead of eta (tolerance 2 deg; measured 0.2 deg), fundamental amplitude
//!     within 3 % of deep-water Airy omega A cosh(k(h+z_0))/sinh(kh) = 2.276 m/s (measured 0.73 %), and u_x vs w
//!     within 3 % (measured 1.0 %; margin covers Wheeler stretching and heave-excursion modulation).
//! Skipped when Chrono was built without Chrono::FSI-TDPF. Needs a build with the `wave velocity` channels
//! (`omp/src/hydro/link.rs`).

use crate::common::*;
use std::f64::consts::PI;

/// Wavenumber of the finite-depth dispersion relation omega^2 = g k tanh(k h) (Newton iteration).
fn wavenumber(omega: f64, g: f64, h: f64) -> f64 {
    let mut k = omega * omega / g;
    for _ in 0..50 {
        let t = (k * h).tanh();
        let f = g * k * t - omega * omega;
        let df = g * (t + k * h * (1.0 - t * t));
        k -= f / df;
    }
    k
}

/// Complex amplitude (cos, sin parts) of `y` at `omega` over the samples with t0 <= t < t1.
fn project(t: &[f64], y: &[f64], omega: f64, t0: f64, t1: f64) -> (f64, f64) {
    let (mut c, mut s, mut n) = (0.0, 0.0, 0.0);
    for (ti, yi) in t.iter().zip(y) {
        if *ti >= t0 && *ti < t1 {
            c += yi * (omega * ti).cos();
            s += yi * (omega * ti).sin();
            n += 1.0;
        }
    }
    (2.0 * c / n, 2.0 * s / n)
}

/// Phase [deg] of y(t) = a cos(omega t + phi) from its projections.
fn phase_deg(c: f64, s: f64) -> f64 {
    (-s).atan2(c).to_degrees()
}

#[test]
fn hydro_wave_velocity_airy() {
    if !omp::chrono::tdpf_available() {
        eprintln!(
            "skipped: Chrono was built without Chrono::FSI-TDPF (reconfigure Chrono with -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON)"
        );
        return;
    }
    let (a, period, depth) = (2.5, 5.0, 100.0);
    let mut p = demo_id("hydro_sphere_regular_waves");
    p.components
        .iter_mut()
        .find(|c| c.name == "Waves")
        .expect("hydro_body Waves")
        .params
        .insert("depth".into(), Value::Num(depth));
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    let g = p.study.gravity.iter().map(|x| x * x).sum::<f64>().sqrt();
    let r = run(&p, 0);
    let (t, eta) = (&r.time, channel(&r, "Waves", "wave elevation"));
    let (ux, uy, uz) = (
        channel(&r, "Waves", "wave velocity x"),
        channel(&r, "Waves", "wave velocity y"),
        channel(&r, "Waves", "wave velocity z"),
    );
    let heave = channel(&r, "Waves", "heave");
    let omega = 2.0 * PI / period;
    let k = wavenumber(omega, g, depth);

    // 1. horizontal and vertical velocities against Airy at the Wheeler-stretched body position:
    //    u_x = omega * eta * cosh(k(z'+h))/sinh(kh),
    //    u_z = (d eta / dt) * sinh(k(z'+h))/sinh(kh) (since the sphere is guided strictly in heave, x is fixed, so d eta/dt = omega A sin(theta))
    let mut worst = 0.0f64;
    let mut worst_z = 0.0f64;
    for i in 0..t.len() {
        if t[i] < 25.0 {
            continue;
        }
        let z = -2.0 + heave[i];
        let zs = depth * (z - eta[i]) / (depth + eta[i]);
        let exact = omega * eta[i] * (k * (zs + depth)).cosh() / (k * depth).sinh();
        worst = worst.max((ux[i] - exact).abs());
        if i + 1 < t.len() {
            let deta_dt = (eta[i + 1] - eta[i - 1]) / (t[i + 1] - t[i - 1]);
            let exact_z = deta_dt * (k * (zs + depth)).sinh() / (k * depth).sinh();
            worst_z = worst_z.max((uz[i] - exact_z).abs());
        }
        assert!(uy[i].abs() < 1e-6 * omega * a, "wave along +x has no y velocity: {} m/s at t = {}", uy[i], t[i]);
    }
    assert!(
        worst < 0.01 * omega * a,
        "horizontal wave velocity: worst deviation {worst} m/s from Airy (limit {} m/s)",
        0.01 * omega * a
    );
    assert!(
        worst_z < 0.01 * omega * a,
        "vertical wave velocity: worst deviation {worst_z} m/s from Wheeler-stretched Airy (limit {} m/s)",
        0.01 * omega * a
    );

    // 2. phase and fundamental amplitude of u_x and w relative to linear Airy wave
    let (ce, se) = project(t, &eta, omega, 25.0, 40.0);
    let (cu, su) = project(t, &ux, omega, 25.0, 40.0);
    let (cw, sw) = project(t, &uz, omega, 25.0, 40.0);
    let wrap = |d: f64| (d + 180.0).rem_euclid(360.0) - 180.0;
    let (phi_e, phi_u, phi_w) = (phase_deg(ce, se), phase_deg(cu, su), phase_deg(cw, sw));
    assert!(
        wrap(phi_u - phi_e).abs() < 2.0,
        "u_x phase relative to the elevation {} deg (expected 0)",
        wrap(phi_u - phi_e)
    );
    assert!(
        (wrap(phi_w - phi_e) - 90.0).abs() < 2.0,
        "w phase relative to the elevation {} deg (expected +90)",
        wrap(phi_w - phi_e)
    );
    let amp_u = (cu * cu + su * su).sqrt();
    let amp_w = (cw * cw + sw * sw).sqrt();
    // Deep-water Airy amplitude at mean sphere depth z_0 = -2 m: omega A cosh(k(h + z_0))/sinh(kh) = 2.276 m/s.
    // 3% tolerance covers Wheeler-stretching and heave-excursion modulation of the fundamental (measured 0.73% / 1.0%).
    let airy_amp = omega * a * (k * (depth - 2.0)).cosh() / (k * depth).sinh();
    assert!(
        rel(amp_u, airy_amp) < 0.03,
        "horizontal velocity amplitude {amp_u:.4} m/s vs linear Airy {airy_amp:.4} m/s"
    );
    assert!(rel(amp_w, amp_u) < 0.03, "vertical amplitude {amp_w:.4} m/s vs horizontal {amp_u:.4} m/s (deep water: equal)");
}

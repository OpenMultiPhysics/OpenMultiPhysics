//! Smooth-contact (SMC) Flores model: rebound speed of a sphere against its impact speed.
//!
//! The Flores model is a Hertz spring with a hysteresis damping factor that is set from the coefficient of restitution
//! `e0` and a fixed characteristic impact velocity `v0` (1 m/s), not from the actual impact speed `v`:
//!   F_n = K delta^(3/2) (1 + chi d(delta)/dt),   K = (4/3) E* sqrt(R),   chi = 8 (1 - e0) / (5 e0 v0)
//! (Flores, Machado, Silva and Martins, "On the continuous contact force models for soft materials in multibody
//! dynamics", Multibody System Dynamics 25, 2011), the force clamped at zero when the bracket turns negative (the
//! bodies separate). The loss per impact grows with the speed, so the coefficient observed is not `e0` except near
//! `v = v0`: to first order e = 1 - (2/3) chi v, so a slow impact rebounds almost elastically and a fast one loses
//! much more.
//!
//! Reference: the one-degree-of-freedom contact equation `m delta'' = -F_n(delta, delta')` integrated from `delta = 0`,
//! `delta' = v` with RK4 (step 0.2 microsecond, thousands of steps per contact) up to the instant `delta` returns to zero;
//! the rebound speed is `delta'` there, e = |delta'| / v. Sphere r = 0.1 m of 1000 kg/m^3 (m = 4.19 kg) against a fixed
//! floor (R = r), Young's modulus 2e7 Pa on both bodies (the model default) and Poisson ratio 0.3 (the contact solver's
//! default), so E* = 1 / (2 (1 - 0.3^2) / 2e7) = 1.099e7 Pa. The floor has restitution 1, so a contact pair takes the
//! ball's value. Gravity is off and the sphere starts 1e-6 m above the floor, so the speed is the impact speed.
//!
//! The step of 0.1 ms resolves the contact (about 60 steps in 6 ms) and the 1 ms sampling only reads the last frame, so
//! the tolerance is 1 % of the rebound speed (the run agrees with the contact equation to 1e-4). The coefficients
//! e0 = 0.5, 0.7 and 0.9 at the speeds 0.25, 0.5, 1 and 2 m/s span e from 0.29 to 0.97.

use crate::common::*;
use omp::model::ContactModel;

const R: f64 = 0.1;
const RHO: f64 = 1000.0;
const YOUNG: f64 = 2e7;
const POISSON: f64 = 0.3;
const V0: f64 = 1.0;

/// Rebound speed ratio of the Flores contact equation (see the module documentation).
fn flores_rebound(e0: f64, v: f64) -> f64 {
    let m = 4.0 / 3.0 * std::f64::consts::PI * R.powi(3) * RHO;
    let e_star = 1.0 / (2.0 * (1.0 - POISSON * POISSON) / YOUNG);
    let k = 4.0 / 3.0 * e_star * R.sqrt();
    let chi = 8.0 * (1.0 - e0) / (5.0 * e0 * V0);
    let acc = |d: f64, w: f64| if d <= 0.0 { 0.0 } else { -(k * d.powf(1.5) * (1.0 + chi * w)).max(0.0) / m };
    let (mut d, mut w, h) = (0.0f64, v, 2e-7);
    for step in 0..2_000_000 {
        let (k1d, k1w) = (w, acc(d, w));
        let (k2d, k2w) = (w + 0.5 * h * k1w, acc(d + 0.5 * h * k1d, w + 0.5 * h * k1w));
        let (k3d, k3w) = (w + 0.5 * h * k2w, acc(d + 0.5 * h * k2d, w + 0.5 * h * k2w));
        let (k4d, k4w) = (w + h * k3w, acc(d + h * k3d, w + h * k3w));
        let dn = d + h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        let wn = w + h / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
        if step > 1 && dn <= 0.0 {
            // linear interpolation of the exit speed
            let s = d / (d - dn);
            return -(w + (wn - w) * s) / v;
        }
        d = dn;
        w = wn;
    }
    panic!("the contact equation did not separate (e0 = {e0}, v = {v})");
}

#[test]
fn smc_restitution_flores() {
    let balls = [("Rubber", -1.0, 0.5), ("Clay", 0.0, 0.7), ("Spinning", 1.0, 0.9)];
    let mut previous = [f64::INFINITY; 3];
    for v in [0.25, 0.5, 1.0, 2.0] {
        let mut p = demo_id("contact_flores_drop");
        assert_eq!(p.study.contact_model, ContactModel::Flores, "the example runs the Flores model");
        for (name, x, e0) in balls {
            let c = p.components.iter_mut().find(|c| c.name == name).unwrap_or_else(|| panic!("ball {name}"));
            c.params.insert("pos".into(), v3(x, 0.0, R + 1e-6));
            c.params.insert("vel".into(), v3(0.0, 0.0, -v));
            c.params.insert("angvel".into(), v3(0.0, 0.0, 0.0));
            c.params.insert("restitution".into(), n(e0));
        }
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.06;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-3;
        let r = run(&p, 0);
        for (k, (name, _, e0)) in balls.iter().enumerate() {
            let e = last(&r, name, "velocity z") / v;
            let e_ref = flores_rebound(*e0, v);
            println!("e0 = {e0}, v = {v} m/s: restitution {e:.4}, contact equation {e_ref:.4}");
            assert!(
                rel(e, e_ref) < 0.01,
                "{name} (e0 = {e0}) at {v} m/s: rebound ratio {e:.4} vs the contact equation {e_ref:.4}"
            );
            assert!(
                e < previous[k],
                "{name}: the restitution must fall with the impact speed ({e:.4} at {v} m/s, {:.4} before)",
                previous[k]
            );
            previous[k] = e;
        }
    }
}

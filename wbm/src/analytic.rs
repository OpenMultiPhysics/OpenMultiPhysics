//! Exact solutions used to validate the wave based models (classical modal series).

use crate::geom::V3;
use crate::model::{Analytic, PlaneWave};
use crate::special::{Legendre, bessel_jy, hankel2_with_deriv, sph_hankel2_with_deriv, sph_j_with_deriv};
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

const J: C64 = C64 { re: 0.0, im: 1.0 };

fn neg_j_pow(n: usize) -> C64 {
    // (−j)^n
    match n % 4 {
        0 => C64::new(1.0, 0.0),
        1 => C64::new(0.0, -1.0),
        2 => C64::new(-1.0, 0.0),
        _ => C64::new(0.0, 1.0),
    }
}

/// Plane wave amplitude referred to the scatterer centre and the unit direction.
fn pw_at(pw: &PlaneWave, centre: V3, k: f64) -> (C64, V3) {
    let d = V3::from_arr(pw.dir).normalized();
    (pw.amp * (-J * k * d.dot(centre)).exp(), d)
}

/// Scattering coefficients `B_n` of a sphere: total field `Σ (2n+1)(−j)^n [j_n + B_n h_n] P_n`.
/// `beta = −jρc/Z` (0: rigid, ∞: soft).
fn sphere_coefs(nmax: usize, ka: f64, beta: Option<C64>) -> Vec<C64> {
    let (ja, jda) = sph_j_with_deriv(nmax, ka);
    let (ha, hda) = sph_hankel2_with_deriv(nmax, ka);
    (0..=nmax)
        .map(|n| match beta {
            None => -C64::new(ja[n], 0.0) / ha[n],
            Some(b) => -(jda[n] + b * ja[n]) / (hda[n] + b * ha[n]),
        })
        .collect()
}

fn sphere_beta(an: &Analytic, rho: f64, c: f64) -> Option<C64> {
    match an {
        Analytic::SoftSphere { .. } => None,
        Analytic::ImpedanceSphere { z, .. } => Some(-J * rho * c / *z),
        _ => Some(C64::new(0.0, 0.0)),
    }
}

/// Scattered pressure of a sphere for one plane wave (amplitude at the centre `amp`, direction `d`).
fn sphere_scattered(cen: V3, a: f64, beta: Option<C64>, amp: C64, d: V3, x: V3, k: f64) -> Option<C64> {
    let rv = x - cen;
    let r = rv.norm();
    if r < a * (1.0 - 1e-12) {
        return None;
    }
    let cos_t = (rv.dot(d) / r).clamp(-1.0, 1.0);
    let nmax = (k * a).ceil() as usize + 30;
    let leg = Legendre::new(nmax, cos_t, (1.0 - cos_t * cos_t).sqrt());
    let b = sphere_coefs(nmax, k * a, beta);
    let (hr, _) = sph_hankel2_with_deriv(nmax, k * r);
    let mut ps = C64::new(0.0, 0.0);
    for n in 0..=nmax {
        ps += (2 * n + 1) as f64 * neg_j_pow(n) * b[n] * hr[n] * leg.p(n, 0);
    }
    Some(amp * ps)
}

fn sphere_far(a: f64, beta: Option<C64>, amp: C64, d: V3, dir: V3, k: f64) -> C64 {
    let cos_t = dir.dot(d).clamp(-1.0, 1.0);
    let nmax = (k * a).ceil() as usize + 30;
    let leg = Legendre::new(nmax, cos_t, (1.0 - cos_t * cos_t).sqrt());
    let b = sphere_coefs(nmax, k * a, beta);
    let mut f = C64::new(0.0, 0.0);
    for n in 0..=nmax {
        f += (2 * n + 1) as f64 * neg_j_pow(n) * b[n] * J.powu(n as u32 + 1) / k * leg.p(n, 0);
    }
    amp * f
}

/// Incident plane wave and its mirror image in the plane `z = cz` (as plane waves: amplitude at `cen`, direction).
fn mirrored_waves(pw: &PlaneWave, cen: V3, k: f64) -> [(C64, V3); 2] {
    let d = V3::from_arr(pw.dir).normalized();
    let dm = V3::new(d.x, d.y, -d.z);
    // p_r(x) = p_i(Rx), R: z → 2cz − z  ⇒ p_r = A e^{−jk(dm·x + 2 d_z cz)}
    let am = pw.amp * (-J * k * 2.0 * d.z * cen.z).exp();
    [(pw.amp * (-J * k * d.dot(cen)).exp(), d), (am * (-J * k * dm.dot(cen)).exp(), dm)]
}

/// Total pressure at `x` (or `None` inside the obstacle).
pub fn pressure(an: &Analytic, x: V3, k: f64, rho: f64, c: f64, inc: Option<&PlaneWave>) -> Option<C64> {
    match an {
        Analytic::RigidCylinder { center, a } | Analytic::SoftCylinder { center, a } => {
            let soft = matches!(an, Analytic::SoftCylinder { .. });
            let cen = V3::from2(*center);
            let pw = inc?;
            let (amp, d) = pw_at(pw, cen, k);
            let rv = V3::xy(x.x - cen.x, x.y - cen.y);
            let r = rv.norm();
            if r < *a {
                return None;
            }
            let cos_t = if r > 0.0 { rv.dot(d) / r } else { 1.0 };
            let th = cos_t.clamp(-1.0, 1.0).acos();
            let nmax = (k * a).ceil() as usize + 30;
            let (ja, _) = bessel_jy(nmax + 1, k * a);
            let (_, hda) = hankel2_with_deriv(nmax, k * a);
            let (ha, _) = hankel2_with_deriv(nmax, k * a);
            let (hr, _) = hankel2_with_deriv(nmax, k * r);
            let mut ps = C64::new(0.0, 0.0);
            for n in 0..=nmax {
                let eps = if n == 0 { 1.0 } else { 2.0 };
                let coef = if soft {
                    C64::new(ja[n], 0.0) / ha[n]
                } else {
                    let jd = if n == 0 { -ja[1] } else { ja[n - 1] - n as f64 / (k * a) * ja[n] };
                    C64::new(jd, 0.0) / hda[n]
                };
                ps -= eps * neg_j_pow(n) * coef * hr[n] * (n as f64 * th).cos();
            }
            let pinc = pw.amp * (-J * k * d.dot(V3::xy(x.x, x.y))).exp();
            Some(pinc + amp * ps)
        }
        Analytic::PulsatingCylinder { center, a, vn } => {
            let cen = V3::from2(*center);
            let r = V3::xy(x.x - cen.x, x.y - cen.y).norm();
            if r < *a {
                return None;
            }
            let (_, hda) = hankel2_with_deriv(0, k * a);
            let (hr, _) = hankel2_with_deriv(0, k * r);
            Some(-J * rho * c * vn * hr[0] / hda[0])
        }
        Analytic::RigidSphere { center, a }
        | Analytic::SoftSphere { center, a }
        | Analytic::ImpedanceSphere { center, a, .. } => {
            let cen = V3::from_arr(*center);
            let pw = inc?;
            let (amp, d) = pw_at(pw, cen, k);
            let ps = sphere_scattered(cen, *a, sphere_beta(an, rho, c), amp, d, x, k)?;
            Some(pw.amp * (-J * k * d.dot(x)).exp() + ps)
        }
        Analytic::RigidHemisphere { center, a } => {
            let cen = V3::from_arr(*center);
            if x.z < cen.z {
                return None;
            }
            let pw = inc?;
            let mut p = C64::new(0.0, 0.0);
            for (amp, d) in mirrored_waves(pw, cen, k) {
                p += amp * (-J * k * d.dot(x - cen)).exp()
                    + sphere_scattered(cen, *a, Some(C64::new(0.0, 0.0)), amp, d, x, k)?;
            }
            Some(p)
        }
        Analytic::BaffledPiston2D { x0, x1, y0, vn } => {
            if x.y < *y0 {
                return None;
            }
            // Rayleigh integral p = (ρω/2) ∫ v_n H0(k|x − x_s|) ds  (ω = k c)
            let mut p = C64::new(0.0, 0.0);
            for (s, w) in crate::geom::composite_gl(400, *x0, *x1) {
                let d = ((x.x - s).powi(2) + (x.y - y0).powi(2)).sqrt().max(1e-9);
                let (h, _) = hankel2_with_deriv(0, k * d);
                p += h[0] * w;
            }
            Some(p * (rho * k * c / 2.0 * vn))
        }
        Analytic::Monopole { pos, amp } => {
            let r = x.dist(V3::from_arr(*pos)).max(1e-9);
            Some(*amp * (-J * k * r).exp() / r)
        }
        Analytic::PulsatingSphere { center, a, vn } => {
            let r = (x - V3::from_arr(*center)).norm();
            if r < *a {
                return None;
            }
            let ka = k * a;
            Some(rho * c * vn * (J * ka / (1.0 + J * ka)) * (a / r) * (-J * k * (r - a)).exp())
        }
        Analytic::PlaneWaveDuct { x0, vn } => Some(rho * c * vn * (-J * k * (x.x - x0)).exp()),
    }
}

/// Far-field pattern `F(r̂)` of the scattered/radiated field (same normalisation as
/// [`crate::solver::Solution::far_field`]), relative to the scatterer centre.
pub fn far_field(an: &Analytic, dir: V3, k: f64, rho: f64, c: f64, inc: Option<&PlaneWave>) -> Option<C64> {
    let dir = dir.normalized();
    match an {
        Analytic::RigidCylinder { center, a } | Analytic::SoftCylinder { center, a } => {
            let soft = matches!(an, Analytic::SoftCylinder { .. });
            let (amp, d) = pw_at(inc?, V3::from2(*center), k);
            let th = dir.dot(d).clamp(-1.0, 1.0).acos();
            let nmax = (k * a).ceil() as usize + 30;
            let (ja, _) = bessel_jy(nmax + 1, k * a);
            let (ha, hda) = hankel2_with_deriv(nmax, k * a);
            let base = (2.0 / (PI * k)).sqrt();
            let mut f = C64::new(0.0, 0.0);
            for n in 0..=nmax {
                let eps = if n == 0 { 1.0 } else { 2.0 };
                let coef = if soft {
                    C64::new(ja[n], 0.0) / ha[n]
                } else {
                    let jd = if n == 0 { -ja[1] } else { ja[n - 1] - n as f64 / (k * a) * ja[n] };
                    C64::new(jd, 0.0) / hda[n]
                };
                let asym = C64::from_polar(base, n as f64 * PI / 2.0 + PI / 4.0);
                f -= eps * neg_j_pow(n) * coef * asym * (n as f64 * th).cos();
            }
            Some(amp * f)
        }
        Analytic::RigidSphere { center, a }
        | Analytic::SoftSphere { center, a }
        | Analytic::ImpedanceSphere { center, a, .. } => {
            let (amp, d) = pw_at(inc?, V3::from_arr(*center), k);
            Some(sphere_far(*a, sphere_beta(an, rho, c), amp, d, dir, k))
        }
        Analytic::RigidHemisphere { center, a } => {
            if dir.z < 0.0 {
                return Some(C64::new(0.0, 0.0));
            }
            let cen = V3::from_arr(*center);
            let mut f = C64::new(0.0, 0.0);
            for (amp, d) in mirrored_waves(inc?, cen, k) {
                f += sphere_far(*a, Some(C64::new(0.0, 0.0)), amp, d, dir, k);
            }
            Some(f)
        }
        Analytic::BaffledPiston2D { x0, x1, vn, .. } => {
            if dir.y < 0.0 {
                return Some(C64::new(0.0, 0.0));
            }
            let xc = 0.5 * (x0 + x1);
            let mut f = C64::new(0.0, 0.0);
            for (s, w) in crate::geom::composite_gl(400, *x0, *x1) {
                f += C64::from_polar(w, k * dir.x * (s - xc));
            }
            Some(f * (rho * k * c / 2.0 * vn) * C64::from_polar((2.0 / (PI * k)).sqrt(), PI / 4.0))
        }
        Analytic::Monopole { pos, amp } => Some(*amp * C64::from_polar(1.0, k * dir.dot(V3::from_arr(*pos)))),
        Analytic::PulsatingCylinder { a, vn, .. } => {
            let (_, hda) = hankel2_with_deriv(0, k * a);
            Some(-J * rho * c * vn / hda[0] * C64::from_polar((2.0 / (PI * k)).sqrt(), PI / 4.0))
        }
        Analytic::PulsatingSphere { a, vn, .. } => {
            let ka = k * a;
            Some(rho * c * vn * (J * ka / (1.0 + J * ka)) * a * (J * ka).exp())
        }
        Analytic::PlaneWaveDuct { .. } => None,
    }
}

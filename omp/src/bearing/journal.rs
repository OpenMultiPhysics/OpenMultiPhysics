//! Hydrodynamic journal bearing: fluid-film force of a plain cylindrical bearing from the
//! Reynolds equation, for the dynamic (translating, whirling) journal.
//!
//! # Equations
//! Film thickness of the journal displaced by $\mathbf e = (x, y)$ in the bearing frame (z = axis):
//! $h(\Theta) = c - x\cos\Theta - y\sin\Theta$ (radial clearance c). Reynolds equation for an
//! incompressible, isoviscous film with the journal surface speed $U = \omega R$ (ω the spin of the
//! journal relative to the bearing):
//! $$\frac{\partial}{\partial s}\Big(h^3 \frac{\partial p}{\partial s}\Big) + \frac{\partial}{\partial z}\Big(h^3\frac{\partial p}{\partial z}\Big)
//!   = 6\mu U \frac{\partial h}{\partial s} + 12 \mu \frac{\partial h}{\partial t}, \quad s = R\Theta.$$
//!
//! * **Short bearing** (Ocvirk & DuBois 1953, the dynamic form of e.g. Childs, *Turbomachinery
//!   Rotordynamics*, ch. 3): the circumferential flow term is dropped, so with $p(\pm L/2) = 0$
//!   $\int p\,dz = -\mu L^3 G(\Theta)/h^3$ with $G = \tfrac{\omega}{2}(x\sin\Theta - y\cos\Theta) - \dot x\cos\Theta - \dot y\sin\Theta$.
//!   The film ruptures where the pressure would be negative (Gümbel / π-film): since G is a pure
//!   sinusoid, the pressurized region is exactly the half circle where G < 0, integrated here by
//!   Gauss–Legendre quadrature. Steady load capacity
//!   $W = \frac{\mu U L^3}{4c^2}\frac{\varepsilon}{(1-\varepsilon^2)^2}\sqrt{\pi^2(1-\varepsilon^2) + 16\varepsilon^2}$,
//!   attitude angle $\tan\phi = \pi\sqrt{1-\varepsilon^2}/(4\varepsilon)$ and Sommerfeld number
//!   $S = \frac{\mu N L D}{W}\big(\frac{R}{c}\big)^2$, $S (L/D)^2 = \frac{(1-\varepsilon^2)^2}{\pi\varepsilon\sqrt{\pi^2(1-\varepsilon^2)+16\varepsilon^2}}$.
//!   Valid for L/D ≲ 0.5.
//! * **Finite length**: the full equation by second-order finite differences on an
//!   $n_\Theta \times n_z$ grid, solved by projected SOR with $p \ge 0$ (Christopherson; the
//!   Reynolds / Swift–Stieber cavitation condition), warm started from the previous solution.
//!
//! Force on the journal $\mathbf F = -R\iint p\,(\cos\Theta, \sin\Theta)\,d\Theta\,dz$. Friction torque on the
//! journal (Couette shear of the full film plus the pressure term): $T = 2\pi\mu\omega R^3 L/(c\sqrt{1-\varepsilon^2}) + \tfrac{e}{2} W\sin\phi$,
//! opposing the spin. Beyond the clearance a penalty spring models metal contact.
//!
//! The bearing carries radial loads only: give an axial and a tilt stiffness, or support the shaft
//! axially and by a second bearing.

use super::law::{BodyLaw, RelState};
use std::f64::consts::PI;
use std::sync::Mutex;

/// Film model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Film {
    /// Ocvirk short bearing, π-film
    Short,
    /// finite-difference Reynolds solution with the Reynolds cavitation condition
    Finite { n_theta: usize, n_z: usize },
}

/// Plain journal bearing.
#[derive(Debug)]
pub struct JournalBearing {
    /// journal radius R [m]
    pub r: f64,
    /// bearing length L [m]
    pub l: f64,
    /// radial clearance c [m]
    pub c: f64,
    /// dynamic viscosity μ [Pa s]
    pub mu: f64,
    pub film: Film,
    /// contact stiffness beyond the clearance [N/m]
    pub k_contact: f64,
    /// axial stiffness [N/m] and tilt stiffness [N m/rad] (thrust and moment support, 0: none)
    pub k_axial: f64,
    pub k_tilt: f64,
    /// apply the viscous friction torque
    pub friction: bool,
    gl: Vec<(f64, f64)>,
    warm: Mutex<Vec<f64>>,
}

/// Largest eccentricity ratio used by the film model (the penalty contact takes over beyond c).
const EPS_MAX: f64 = 0.99;

/// Gauss–Legendre nodes and weights on [-1, 1].
pub fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0f64, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 0 { 1.0 } else { p1 };
            let pm = if n <= 1 { 1.0 } else { p0 };
            dp = n as f64 * (x * pn - pm) / (x * x - 1.0);
            let dx = pn / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

/// Steady short-bearing film force components [N]: along the line of centres (toward the bearing
/// centre, positive) and perpendicular to it (in the direction of rotation).
pub fn ocvirk_load(mu: f64, omega: f64, r: f64, l: f64, c: f64, eps: f64) -> (f64, f64) {
    let a = mu * omega.abs() * r * l.powi(3) / (c * c);
    let e2 = 1.0 - eps * eps;
    (a * eps * eps / (e2 * e2), PI * a * eps / (4.0 * e2.powf(1.5)))
}

/// Short-bearing attitude angle [rad].
pub fn ocvirk_attitude(eps: f64) -> f64 {
    (PI * (1.0 - eps * eps).sqrt() / (4.0 * eps)).atan()
}

/// Short-bearing Sommerfeld number $S = \mu N L D / W (R/c)^2$ at the eccentricity ratio `eps`.
pub fn sommerfeld_short(eps: f64, l_over_d: f64) -> f64 {
    let e2 = 1.0 - eps * eps;
    e2 * e2 / (PI * eps * (PI * PI * e2 + 16.0 * eps * eps).sqrt()) / (l_over_d * l_over_d)
}

/// Eccentricity ratio of the short bearing at the Sommerfeld number `s` (bisection; S decreases
/// monotonically with ε).
pub fn eccentricity_from_sommerfeld(s: f64, l_over_d: f64) -> f64 {
    let (mut lo, mut hi) = (1e-9f64, 1.0 - 1e-12);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if sommerfeld_short(mid, l_over_d) > s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

impl JournalBearing {
    pub fn new(r: f64, l: f64, c: f64, mu: f64, film: Film) -> JournalBearing {
        JournalBearing { r, l, c, mu, film, k_contact: 0.0, k_axial: 0.0, k_tilt: 0.0, friction: false, gl: gauss_legendre(48), warm: Mutex::new(vec![]) }
    }

    /// Short-bearing film force on the journal [N] (|e| < c).
    pub fn short_force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        let a = -0.5 * omega * e[1] - v[0];
        let b = 0.5 * omega * e[0] - v[1];
        if a == 0.0 && b == 0.0 {
            return [0.0; 2];
        }
        // G = a cos Θ + b sin Θ = M cos(Θ - t0) < 0 on (t0 + π/2, t0 + 3π/2)
        let t0 = b.atan2(a);
        let (lo, hi) = (t0 + 0.5 * PI, t0 + 1.5 * PI);
        let (half, mid) = (0.5 * (hi - lo), 0.5 * (hi + lo));
        let l3 = self.l.powi(3);
        let (mut fx, mut fy) = (0.0, 0.0);
        for &(xg, wg) in &self.gl {
            let t = mid + half * xg;
            let (s, c) = t.sin_cos();
            let g = a * c + b * s;
            let h = self.c - e[0] * c - e[1] * s;
            let p = -self.mu * g * l3 / (h * h * h);
            fx += wg * p * c;
            fy += wg * p * s;
        }
        [-self.r * half * fx, -self.r * half * fy]
    }

    /// Finite-length film force on the journal [N] (|e| < c).
    pub fn finite_force(&self, e: [f64; 2], v: [f64; 2], omega: f64, n_theta: usize, n_z: usize) -> [f64; 2] {
        let (nt, nz) = (n_theta.max(8), n_z.max(2));
        let dt = 2.0 * PI / nt as f64;
        let dz = self.l / nz as f64;
        let mut h = vec![0.0f64; nt];
        let mut rhs = vec![0.0f64; nt];
        for i in 0..nt {
            let (s, c) = (i as f64 * dt).sin_cos();
            h[i] = self.c - e[0] * c - e[1] * s;
            let dhdt_theta = e[0] * s - e[1] * c;
            let dhdt = -v[0] * c - v[1] * s;
            rhs[i] = 6.0 * self.mu * omega * dhdt_theta + 12.0 * self.mu * dhdt;
        }
        let rd2 = (self.r * dt).powi(2);
        let mut ap = vec![0.0f64; nt];
        let mut am = vec![0.0f64; nt];
        let mut az = vec![0.0f64; nt];
        let mut dg = vec![0.0f64; nt];
        for i in 0..nt {
            let (ip, im) = ((i + 1) % nt, (i + nt - 1) % nt);
            ap[i] = (0.5 * (h[i] + h[ip])).powi(3) / rd2;
            am[i] = (0.5 * (h[i] + h[im])).powi(3) / rd2;
            az[i] = h[i].powi(3) / (dz * dz);
            dg[i] = ap[i] + am[i] + 2.0 * az[i];
        }
        let ncol = nz + 1;
        let mut p = {
            let w = self.warm.lock().map(|g| g.clone()).unwrap_or_default();
            if w.len() == nt * ncol { w } else { vec![0.0f64; nt * ncol] }
        };
        let idx = |i: usize, j: usize| i * ncol + j;
        let omega_sor = 1.7;
        for _ in 0..20000 {
            let (mut maxd, mut pmax) = (0.0f64, 0.0f64);
            for j in 1..nz {
                for i in 0..nt {
                    let (ip, im) = ((i + 1) % nt, (i + nt - 1) % nt);
                    let gs = (ap[i] * p[idx(ip, j)] + am[i] * p[idx(im, j)] + az[i] * (p[idx(i, j + 1)] + p[idx(i, j - 1)]) - rhs[i]) / dg[i];
                    let old = p[idx(i, j)];
                    let pn = (old + omega_sor * (gs - old)).max(0.0);
                    maxd = maxd.max((pn - old).abs());
                    pmax = pmax.max(pn);
                    p[idx(i, j)] = pn;
                }
            }
            if maxd <= 1e-11 * pmax || pmax == 0.0 {
                break;
            }
        }
        let (mut fx, mut fy) = (0.0, 0.0);
        for i in 0..nt {
            // trapezoid rule in z (p = 0 at both ends)
            let pz: f64 = (1..nz).map(|j| p[idx(i, j)]).sum::<f64>() * dz;
            let (s, c) = (i as f64 * dt).sin_cos();
            fx += pz * c;
            fy += pz * s;
        }
        if let Ok(mut g) = self.warm.lock() {
            *g = p;
        }
        [-self.r * fx * dt, -self.r * fy * dt]
    }

    /// Film force on the journal with the eccentricity limited to `EPS_MAX` c [N].
    pub fn film_force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        let en = e[0].hypot(e[1]);
        let e = if en > EPS_MAX * self.c { [e[0] * EPS_MAX * self.c / en, e[1] * EPS_MAX * self.c / en] } else { e };
        match self.film {
            Film::Short => self.short_force(e, v, omega),
            Film::Finite { n_theta, n_z } => self.finite_force(e, v, omega, n_theta, n_z),
        }
    }

    /// Film force plus the contact penalty beyond the clearance [N].
    pub fn force(&self, e: [f64; 2], v: [f64; 2], omega: f64) -> [f64; 2] {
        let mut f = self.film_force(e, v, omega);
        let en = e[0].hypot(e[1]);
        if en > self.c && self.k_contact > 0.0 {
            let pen = self.k_contact * (en - self.c);
            f[0] -= pen * e[0] / en;
            f[1] -= pen * e[1] / en;
        }
        f
    }

    /// Viscous friction torque magnitude on the journal [N m] for the film force `w` [N] and the
    /// attitude angle `phi` [rad].
    pub fn friction_torque(&self, eps: f64, omega: f64, w: f64, phi: f64) -> f64 {
        let eps = eps.min(EPS_MAX);
        2.0 * PI * self.mu * omega.abs() * self.r.powi(3) * self.l / (self.c * (1.0 - eps * eps).sqrt()) + 0.5 * eps * self.c * w * phi.sin().abs()
    }

    /// Stiffness $K_{ij} = -\partial F_i/\partial x_j$ [N/m] and damping $C_{ij} = -\partial F_i/\partial \dot x_j$
    /// [N s/m] at the static position `e` (central differences).
    pub fn coefficients(&self, e: [f64; 2], omega: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        let h = 1e-5 * self.c;
        let hv = 1e-5 * self.c * omega.abs().max(1.0);
        let (mut k, mut cc) = ([[0.0f64; 2]; 2], [[0.0f64; 2]; 2]);
        for j in 0..2 {
            let (mut ep, mut em) = (e, e);
            ep[j] += h;
            em[j] -= h;
            let (fp, fm) = (self.film_force(ep, [0.0; 2], omega), self.film_force(em, [0.0; 2], omega));
            let mut vp = [0.0f64; 2];
            vp[j] = hv;
            let vm = [-vp[0], -vp[1]];
            let (gp, gm) = (self.film_force(e, vp, omega), self.film_force(e, vm, omega));
            for i in 0..2 {
                k[i][j] = -(fp[i] - fm[i]) / (2.0 * h);
                cc[i][j] = -(gp[i] - gm[i]) / (2.0 * hv);
            }
        }
        (k, cc)
    }
}

/// Names and units of the diagnostic channels of [`JournalBearing`] as a [`BodyLaw`].
pub const CHANNELS: &[(&str, &str)] = &[
    ("radial force Fr", "N"),
    ("force x (bearing frame)", "N"),
    ("force y (bearing frame)", "N"),
    ("eccentricity ratio", "-"),
    ("attitude angle", "deg"),
    ("min film thickness", "m"),
    ("Sommerfeld number", "-"),
    ("friction torque", "N·m"),
    ("power loss", "W"),
    ("speed (rpm)", "rpm"),
];

impl BodyLaw for JournalBearing {
    fn wrench(&self, s: &RelState) -> [f64; 6] {
        let e = [s.pos[0], s.pos[1]];
        let omega = s.angvel[2];
        let f = self.force(e, [s.vel[0], s.vel[1]], omega);
        let mut w = [f[0], f[1], -self.k_axial * s.pos[2], -self.k_tilt * s.rot[0], -self.k_tilt * s.rot[1], 0.0];
        if self.friction && omega != 0.0 {
            let fm = f[0].hypot(f[1]);
            let en = e[0].hypot(e[1]);
            let phi = if fm > 0.0 && en > 0.0 { attitude(e, f) } else { 0.0 };
            w[5] = -omega.signum() * self.friction_torque(en / self.c, omega, fm, phi);
        }
        w
    }

    fn channels(&self) -> Vec<(&'static str, &'static str)> {
        CHANNELS.to_vec()
    }

    fn diagnostics(&self, s: &RelState, out: &mut [f64]) {
        let e = [s.pos[0], s.pos[1]];
        let omega = s.angvel[2];
        let f = self.force(e, [s.vel[0], s.vel[1]], omega);
        let fm = f[0].hypot(f[1]);
        let en = e[0].hypot(e[1]);
        let eps = en / self.c;
        let phi = if fm > 0.0 && en > 0.0 { attitude(e, f) } else { 0.0 };
        // S = μ N L D / W (R/c)², N in rev/s
        let n = omega.abs() / (2.0 * PI);
        let som = if fm > 0.0 { self.mu * n * self.l * 2.0 * self.r / fm * (self.r / self.c).powi(2) } else { 0.0 };
        let t = if omega != 0.0 { self.friction_torque(eps, omega, fm, phi) } else { 0.0 };
        let vals = [fm, f[0], f[1], eps, phi.to_degrees(), (self.c - en).max(0.0), som, t, t * omega.abs(), omega * 60.0 / (2.0 * PI)];
        for (o, v) in out.iter_mut().zip(vals.iter()) {
            *o = *v;
        }
    }
}

/// Angle between the load line (the external load on the journal, opposite to the film force `f`)
/// and the line of centres `e` [rad].
fn attitude(e: [f64; 2], f: [f64; 2]) -> f64 {
    let (lx, ly) = (-f[0], -f[1]);
    (e[0] * ly - e[1] * lx).abs().atan2(e[0] * lx + e[1] * ly)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 50 mm journal, 12.5 mm long (L/D = 0.25), 50 µm radial clearance, μ = 0.01 Pa s, 300 rad/s
    const R: f64 = 0.025;
    const L: f64 = 0.0125;
    const C: f64 = 50e-6;
    const MU: f64 = 0.01;
    const W: f64 = 300.0;

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let g = gauss_legendre(48);
        let s: f64 = g.iter().map(|(_, w)| w).sum();
        assert!((s - 2.0).abs() < 1e-13);
        let x8: f64 = g.iter().map(|(x, w)| w * x.powi(8)).sum();
        assert!((x8 - 2.0 / 9.0).abs() < 1e-13);
    }

    #[test]
    fn short_bearing_matches_ocvirk() {
        let b = JournalBearing::new(R, L, C, MU, Film::Short);
        let eps = 0.5;
        let f = b.short_force([eps * C, 0.0], [0.0; 2], W);
        let (wr, wt) = ocvirk_load(MU, W, R, L, C, eps);
        // radial component pushes back toward the centre, the tangential one leads in the direction of rotation
        assert!((f[0] + wr).abs() < 1e-10 * wr, "{} vs {}", f[0], -wr);
        assert!((f[1] - wt).abs() < 1e-10 * wt, "{} vs {wt}", f[1]);
        let w_total = MU * W * R * L.powi(3) / (4.0 * C * C) * eps / (1.0 - eps * eps).powi(2) * (PI * PI * (1.0 - eps * eps) + 16.0 * eps * eps).sqrt();
        assert!((f[0].hypot(f[1]) / w_total - 1.0).abs() < 1e-10);
        assert!((attitude([eps * C, 0.0], f) - ocvirk_attitude(eps)).abs() < 1e-10);
        assert!((ocvirk_attitude(0.5).to_degrees() - 53.680).abs() < 1e-3);
        // Sommerfeld number of the computed load and its inversion
        let s = MU * (W / (2.0 * PI)) * L * 2.0 * R / w_total * (R / C).powi(2);
        assert!((s / sommerfeld_short(eps, L / (2.0 * R)) - 1.0).abs() < 1e-10);
        for e in [0.1, 0.5, 0.8, 0.95] {
            assert!((eccentricity_from_sommerfeld(sommerfeld_short(e, 0.5), 0.5) - e).abs() < 1e-9);
        }
    }

    #[test]
    fn short_bearing_whirl_and_coefficients() {
        let b = JournalBearing::new(R, L, C, MU, Film::Short);
        let e = 0.5 * C;
        // a tangential velocity v_t acts like the spin ω - 2 v_t / e: no load at the half-frequency whirl
        let vt = 0.3 * W * e;
        let f1 = b.short_force([e, 0.0], [0.0, vt], W);
        let f2 = b.short_force([e, 0.0], [0.0, 0.0], W - 2.0 * vt / e);
        assert!((f1[0] - f2[0]).abs() < 1e-10 * f2[0].abs() && (f1[1] - f2[1]).abs() < 1e-10 * f2[1].abs());
        let fw = b.short_force([e, 0.0], [0.0, 0.5 * W * e], W);
        assert!(fw[0].abs() < 1e-12 && fw[1].abs() < 1e-12, "{fw:?}");
        // stiffness against the derivatives of the closed form: K_xx = -dF_r/de, K_yx = -dF_t/de,
        // K_xy = F_t/e, K_yy = -F_r/e (rotation of the force with the line of centres)
        let (k, c) = b.coefficients([e, 0.0], W);
        let fr = |eps: f64| -ocvirk_load(MU, W, R, L, C, eps).0;
        let ft = |eps: f64| ocvirk_load(MU, W, R, L, C, eps).1;
        let d = 1e-6;
        let kxx = -(fr(0.5 + d) - fr(0.5 - d)) / (2.0 * d * C);
        let kyx = -(ft(0.5 + d) - ft(0.5 - d)) / (2.0 * d * C);
        let (kxy, kyy) = (ft(0.5) / e, -fr(0.5) / e);
        for (got, exp) in [(k[0][0], kxx), (k[1][0], kyx), (k[0][1], kxy), (k[1][1], kyy)] {
            assert!((got / exp - 1.0).abs() < 1e-5, "{got} vs {exp}");
        }
        // the short-bearing damping matrix is symmetric and positive definite
        assert!((c[0][1] - c[1][0]).abs() < 1e-5 * c[0][0]);
        assert!(c[0][0] > 0.0 && c[1][1] > 0.0 && c[0][0] * c[1][1] > c[0][1] * c[1][0]);
    }

    #[test]
    fn finite_length_tends_to_short_bearing() {
        // L/D = 0.1: the finite-difference Reynolds solution approaches the short bearing from below
        // (0.987 on the 72 × 16 grid, 0.989 on 144 × 32); at L/D = 0.25 it is 0.943
        let eps = 0.5;
        for (ld, lo, hi) in [(0.1f64, 0.975f64, 0.995f64), (0.25, 0.93, 0.955)] {
            let l = ld * 2.0 * R;
            let b = JournalBearing::new(R, l, C, MU, Film::Finite { n_theta: 72, n_z: 16 });
            let s = JournalBearing::new(R, l, C, MU, Film::Short);
            let ff = b.film_force([eps * C, 0.0], [0.0; 2], W);
            let fs = s.film_force([eps * C, 0.0], [0.0; 2], W);
            let ratio = ff[0].hypot(ff[1]) / fs[0].hypot(fs[1]);
            assert!(ratio > lo && ratio < hi, "L/D = {ld}: finite / short = {ratio}");
            // warm start: the second solve gives the same force
            let ff2 = b.film_force([eps * C, 0.0], [0.0; 2], W);
            assert!((ff2[0] - ff[0]).abs() < 1e-6 * ff[0].abs());
        }
    }

    #[test]
    fn law_wrench_contact_and_friction() {
        let mut b = JournalBearing::new(R, L, C, MU, Film::Short);
        b.k_contact = 1e9;
        b.k_axial = 1e6;
        b.friction = true;
        let s = RelState { pos: [0.5 * C, 0.0, 1e-5], angvel: [0.0, 0.0, W], ..Default::default() };
        let w = b.wrench(&s);
        assert!(w[0] < 0.0 && w[1] > 0.0);
        assert!((w[2] + 10.0).abs() < 1e-9);
        // friction opposes the spin; Petroff torque 2π μ ω R³ L / c at ε → 0 is the lower bound
        let petroff = 2.0 * PI * MU * W * R.powi(3) * L / C;
        assert!(w[5] < -petroff);
        // beyond the clearance the contact spring adds k (|e| - c)
        let wc = b.wrench(&RelState { pos: [1.1 * C, 0.0, 0.0], ..Default::default() });
        assert!((wc[0] + 1e9 * 0.1 * C).abs() < 1e-6, "{}", wc[0]);
        let mut d = vec![0.0f64; CHANNELS.len()];
        b.diagnostics(&s, &mut d);
        assert!((d[3] - 0.5).abs() < 1e-12 && (d[4] - ocvirk_attitude(0.5).to_degrees()).abs() < 1e-8);
        assert!((d[6] - sommerfeld_short(0.5, L / (2.0 * R))).abs() < 1e-9 * d[6]);
    }
}

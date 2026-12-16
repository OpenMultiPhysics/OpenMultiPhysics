//! Cam profiles of the valvetrain components: generated lobes (polynomial, polydyne, cycloidal, harmonic, with
//! clearance ramps) and measured lift tables (periodic cubic spline, optional smoothing), tabulated once per cam
//! revolution together with their derivatives, plus the geometric checks of the cam–follower contact (radius of
//! curvature, undercut, pressure angle) and the Hertz contact stress.
//!
//! Notation: φ is the cam shaft angle [rad], h(φ) the follower lift above the base circle [m], and
//! v = dh/dφ [m/rad], a = d²h/dφ² [m/rad²], j = d³h/dφ³ [m/rad³] its derivatives. With the cam turning at ω [rad/s]
//! the lift rate is v·ω, the acceleration a·ω² + v·dω/dt.
//!
//! Generated lobe. The nose (maximum lift H) sits at the angle φ_n. Seen from the nose, each flank is described by a
//! lift fraction f(x), x = θ/D_m from 0 (nose, f = 1) to 1 (end of the main flank, f = 0), where θ is the angle from the
//! nose and D_m = D − θ_r the duration of the main flank (D: whole flank incl. ramp, θ_r: ramp duration):
//!   * Poly345:   f = 1 − 10x³ + 15x⁴ − 6x⁵
//!   * Poly4567:  f = 1 − 35x⁴ + 84x⁵ − 70x⁶ + 20x⁷ (zero jerk at both ends)
//!   * Polydyne:  f = 1 + c₂x² + c₄x⁴ + c₆x⁶ + c₈x⁸ with f(1) = f′(1) = f″(1) = 0 and f″(0) = 2c₂ = −k_n, so that the
//!                acceleration at the nose is −k_n·(H − h_r)/D_m² (k_n sets the spring demand against the cam load)
//!   * Cycloidal: f = 1 − x + sin(2πx)/(2π)
//!   * Harmonic:  f = (1 + cos πx)/2
//!
//! Clearance ramps. The ramp of height h_r rises from the base circle (zero velocity and acceleration) to the lift h_r
//! with the velocity v_r = h_r/θ_r and zero acceleration (a quintic), where the main flank takes over:
//!   h = h_r + (H − h_r)·f(x) + V₀·g(s),  s = 1 − x,  V₀ = v_r·D_m,  g(s) = s − 6s³ + 8s⁴ − 3s⁵
//! (g carries the velocity v_r at the ramp end and has zero value, slope and curvature at the nose). Lift, velocity
//! and acceleration are continuous at the junction.
//!
//! Geometry of the contact. Flat or crowned tappet on the cam centre line: the radius of curvature of the cam profile
//! at the contact is ρ = r_b + h + h″ (r_b: base circle radius) and must stay positive; the contact point lies at the
//! distance h′ from the follower axis. Roller follower: the pitch curve r(φ) = r_b + r_r + h has the curvature
//! κ_p = (r² + 2r′² − r·r″)/(r² + r′²)^{3/2}; the cam profile is its offset by the roller radius r_r, undercut where
//! κ_p·r_r ≥ 1; the pressure angle is atan(|h′|/r). Hertz line contact of width b with the effective radius ρ_e
//! (1/ρ_e = 1/ρ_cam + 1/ρ_follower, for the roller ρ_e = r_r·(1 − κ_p·r_r)):
//! σ_H = sqrt(F·E*/(π·b·ρ_e)) with 1/E* = (1 − ν₁²)/E₁ + (1 − ν₂²)/E₂.

use crate::model::FnSpec;
use std::f64::consts::PI;

/// Samples of the tabulated profile per cam revolution (0.025° resolution).
pub const N_GRID: usize = 14400;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Poly345,
    Poly4567,
    Polydyne,
    Cycloidal,
    Harmonic,
}

impl Family {
    /// Family of a profile choice of the Cam component (None: the lift table).
    pub fn of(choice: &str) -> Option<Family> {
        match choice {
            s if s.starts_with("Polynomial 3-4-5") => Some(Family::Poly345),
            s if s.starts_with("Polynomial 4-5-6-7") => Some(Family::Poly4567),
            s if s.starts_with("Polydyne") => Some(Family::Polydyne),
            s if s.starts_with("Cycloidal") => Some(Family::Cycloidal),
            s if s.starts_with("Harmonic") => Some(Family::Harmonic),
            _ => None,
        }
    }
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for i in 0..3 {
        let mut p = i;
        for r in i + 1..3 {
            if a[r][i].abs() > a[p][i].abs() {
                p = r;
            }
        }
        a.swap(i, p);
        b.swap(i, p);
        for r in i + 1..3 {
            let f = a[r][i] / a[i][i];
            for c in i..3 {
                let t = a[i][c];
                a[r][c] -= f * t;
            }
            let t = b[i];
            b[r] -= f * t;
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for c in i + 1..3 {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    x
}

/// Coefficients c₄, c₆, c₈ of the polydyne polynomial for the nose curvature k_n = −f″(0) = −2c₂.
fn polydyne_coeffs(kn: f64) -> (f64, [f64; 3]) {
    let c2 = -0.5 * kn;
    let ex = [4.0, 6.0, 8.0];
    let a =
        [[1.0, 1.0, 1.0], [ex[0], ex[1], ex[2]], [ex[0] * (ex[0] - 1.0), ex[1] * (ex[1] - 1.0), ex[2] * (ex[2] - 1.0)]];
    let b = [-(1.0 + c2), -2.0 * c2, -2.0 * c2];
    (c2, solve3(a, b))
}

/// Lift fraction f of a flank and its first three derivatives with respect to x (nose x = 0, end of the main flank x = 1).
fn family(fam: Family, x: f64, kn: f64) -> [f64; 4] {
    match fam {
        Family::Harmonic => {
            let (s, c) = (PI * x).sin_cos();
            [0.5 * (1.0 + c), -0.5 * PI * s, -0.5 * PI * PI * c, 0.5 * PI * PI * PI * s]
        }
        Family::Cycloidal => {
            let t = 2.0 * PI * x;
            let (s, c) = t.sin_cos();
            [1.0 - x + s / (2.0 * PI), -1.0 + c, -2.0 * PI * s, -4.0 * PI * PI * c]
        }
        Family::Poly345 => {
            let (x2, x3, x4, x5) = (x * x, x * x * x, x.powi(4), x.powi(5));
            [
                1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5,
                -30.0 * x2 + 60.0 * x3 - 30.0 * x4,
                -60.0 * x + 180.0 * x2 - 120.0 * x3,
                -60.0 + 360.0 * x - 360.0 * x2,
            ]
        }
        Family::Poly4567 => {
            let (x2, x3, x4, x5, x6, x7) = (x * x, x.powi(3), x.powi(4), x.powi(5), x.powi(6), x.powi(7));
            [
                1.0 - 35.0 * x4 + 84.0 * x5 - 70.0 * x6 + 20.0 * x7,
                -140.0 * x3 + 420.0 * x4 - 420.0 * x5 + 140.0 * x6,
                -420.0 * x2 + 1680.0 * x3 - 2100.0 * x4 + 840.0 * x5,
                -840.0 * x + 5040.0 * x2 - 8400.0 * x3 + 4200.0 * x4,
            ]
        }
        Family::Polydyne => {
            let (c2, c) = polydyne_coeffs(kn);
            let ex = [4.0, 6.0, 8.0];
            let mut o = [1.0 + c2 * x * x, 2.0 * c2 * x, 2.0 * c2, 0.0];
            for k in 0..3 {
                let e = ex[k];
                o[0] += c[k] * x.powf(e);
                o[1] += c[k] * e * x.powf(e - 1.0);
                o[2] += c[k] * e * (e - 1.0) * x.powf(e - 2.0);
                o[3] += c[k] * e * (e - 1.0) * (e - 2.0) * x.powf(e - 3.0);
            }
            o
        }
    }
}

/// A generated lobe: the nose at `nose` [rad], flanks of the durations `dur_open` (before the nose) and `dur_close`
/// (after it), both seat to seat including the ramps, repeated `n` times per revolution.
#[derive(Clone, Debug)]
pub struct Lobe {
    pub family: Family,
    pub lift: f64,
    pub nose: f64,
    pub dur_open: f64,
    pub dur_close: f64,
    pub ramp_h: f64,
    pub ramp_dur: f64,
    pub nose_acc: f64,
    pub n: usize,
}

impl Lobe {
    /// Reasons the lobe cannot be built, empty when it is valid.
    pub fn problems(&self) -> Vec<String> {
        let mut v = vec![];
        let half = PI / self.n.max(1) as f64;
        if !(self.lift > 0.0) {
            v.push("the maximum lift must be positive".to_string());
        }
        if !(self.dur_open > 0.0 && self.dur_close > 0.0) {
            v.push("the flank durations must be positive".to_string());
        }
        if self.dur_open > half + 1e-12 || self.dur_close > half + 1e-12 {
            v.push(format!("a flank is longer than {:.1}° (half the angle between lobes)", half.to_degrees()));
        }
        if self.ramp_h < 0.0 || self.ramp_dur < 0.0 {
            v.push("the ramp height and duration must not be negative".to_string());
        }
        if self.ramp_h > 0.0 && self.ramp_dur > 0.0 {
            if self.ramp_dur >= self.dur_open.min(self.dur_close) {
                v.push("the ramp must be shorter than the flanks".to_string());
            }
            if self.ramp_h >= self.lift {
                v.push("the ramp height must be below the maximum lift".to_string());
            }
        }
        v
    }

    /// Lift, first, second and third derivative with respect to the cam angle.
    pub fn eval(&self, phi: f64) -> [f64; 4] {
        let n = self.n.max(1) as f64;
        let per = 2.0 * PI / n;
        let rel = (phi - self.nose + 0.5 * per).rem_euclid(per) - 0.5 * per;
        let th = rel.abs();
        let df = if rel < 0.0 { self.dur_open } else { self.dur_close };
        let o = flank(self.family, th, self.lift, df, self.ramp_h, self.ramp_dur, self.nose_acc);
        // odd derivatives change sign on the rising flank (θ = −rel)
        let s = if rel < 0.0 { -1.0 } else { 1.0 };
        [o[0], s * o[1], o[2], s * o[3]]
    }
}

/// One flank: lift and its derivatives with respect to θ, the angle from the nose.
fn flank(fam: Family, th: f64, lift: f64, df: f64, hr: f64, thr: f64, kn: f64) -> [f64; 4] {
    if th >= df {
        return [0.0; 4];
    }
    let ramp = hr > 0.0 && thr > 0.0;
    let (hr, thr) = if ramp { (hr, thr) } else { (0.0, 0.0) };
    let dm = df - thr;
    if th <= dm {
        let x = th / dm;
        let f = family(fam, x, kn);
        let r = lift - hr;
        let mut h = hr + r * f[0];
        let mut v = r * f[1] / dm;
        let mut a = r * f[2] / (dm * dm);
        let mut j = r * f[3] / (dm * dm * dm);
        if ramp {
            // carries the ramp velocity v_r = h_r/θ_r into the main flank
            let v0 = hr / thr * dm;
            let s = 1.0 - x;
            let g = s - 6.0 * s.powi(3) + 8.0 * s.powi(4) - 3.0 * s.powi(5);
            let g1 = 1.0 - 18.0 * s * s + 32.0 * s.powi(3) - 15.0 * s.powi(4);
            let g2 = -36.0 * s + 96.0 * s * s - 60.0 * s.powi(3);
            let g3 = -36.0 + 192.0 * s - 180.0 * s * s;
            h += v0 * g;
            v -= v0 * g1 / dm;
            a += v0 * g2 / (dm * dm);
            j -= v0 * g3 / (dm * dm * dm);
        }
        return [h, v, a, j];
    }
    // ramp: quintic from the seat (0, 0, 0) to (h_r, v_r, 0) in u = (D − θ)/θ_r
    let u = (df - th) / thr;
    let (a_, b_) = (hr, hr);
    let a3 = 10.0 * a_ - 4.0 * b_;
    let a4 = 7.0 * b_ - 15.0 * a_;
    let a5 = 6.0 * a_ - 3.0 * b_;
    let h = a3 * u.powi(3) + a4 * u.powi(4) + a5 * u.powi(5);
    let hu = 3.0 * a3 * u * u + 4.0 * a4 * u.powi(3) + 5.0 * a5 * u.powi(4);
    let huu = 6.0 * a3 * u + 12.0 * a4 * u * u + 20.0 * a5 * u.powi(3);
    let huuu = 6.0 * a3 + 24.0 * a4 * u + 60.0 * a5 * u * u;
    [h, -hu / thr, huu / (thr * thr), -huuu / (thr * thr * thr)]
}

/// Periodic cubic spline through points (x_i, y_i) of one period.
struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    m: Vec<f64>,
    per: f64,
}

impl Spline {
    fn new(x: Vec<f64>, y: Vec<f64>, per: f64) -> Spline {
        let n = x.len();
        let hh: Vec<f64> = (0..n).map(|i| if i + 1 < n { x[i + 1] - x[i] } else { x[0] + per - x[n - 1] }).collect();
        let mut m = vec![0.0; n];
        let rhs: Vec<f64> = (0..n)
            .map(|i| {
                let (ip, inx) = ((i + n - 1) % n, (i + 1) % n);
                (y[inx] - y[i]) / hh[i] - (y[i] - y[ip]) / hh[ip]
            })
            .collect();
        let scale = y.iter().fold(0.0_f64, |a, b| a.max(b.abs())).max(1e-30);
        for _ in 0..2000 {
            let mut dmax: f64 = 0.0;
            for i in 0..n {
                let (ip, inx) = ((i + n - 1) % n, (i + 1) % n);
                let hp = hh[ip];
                let hn = hh[i];
                let new = (rhs[i] - hp / 6.0 * m[ip] - hn / 6.0 * m[inx]) / ((hp + hn) / 3.0);
                dmax = dmax.max((new - m[i]).abs());
                m[i] = new;
            }
            let ref_m = scale / (per * per / (n * n) as f64).max(1e-30);
            if dmax < 1e-13 * ref_m {
                break;
            }
        }
        Spline { x, y, m, per }
    }

    /// Value and the first three derivatives at the position `p`.
    fn eval(&self, p: f64) -> [f64; 4] {
        let n = self.x.len();
        let mut p = p.rem_euclid(self.per);
        if p < self.x[0] {
            p += self.per;
        }
        let k = self.x.partition_point(|&xi| xi <= p);
        let i = if k == 0 { n - 1 } else { k - 1 };
        let j = (i + 1) % n;
        let xi = self.x[i];
        let xj = if j == 0 { self.x[0] + self.per } else { self.x[j] };
        let h = xj - xi;
        let a = (xj - p) / h;
        let b = (p - xi) / h;
        let (yi, yj, mi, mj) = (self.y[i], self.y[j], self.m[i], self.m[j]);
        [
            a * yi + b * yj + ((a * a * a - a) * mi + (b * b * b - b) * mj) * h * h / 6.0,
            (yj - yi) / h - (3.0 * a * a - 1.0) / 6.0 * h * mi + (3.0 * b * b - 1.0) / 6.0 * h * mj,
            a * mi + b * mj,
            (mj - mi) / h,
        ]
    }
}

/// Cam profile tabulated over one revolution: lift and derivatives at `N_GRID` equally spaced angles.
#[derive(Clone, Debug)]
pub struct Profile {
    d: f64,
    pub h: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub j: Vec<f64>,
}

fn herm(f: f64, d: f64, y0: f64, m0: f64, y1: f64, m1: f64) -> f64 {
    let f2 = f * f;
    let f3 = f2 * f;
    (2.0 * f3 - 3.0 * f2 + 1.0) * y0 + (f3 - 2.0 * f2 + f) * d * m0 + (-2.0 * f3 + 3.0 * f2) * y1 + (f3 - f2) * d * m1
}

impl Profile {
    fn from_fn(f: &dyn Fn(f64) -> [f64; 4]) -> Profile {
        let d = 2.0 * PI / N_GRID as f64;
        let (mut h, mut v, mut a, mut j) = (
            Vec::with_capacity(N_GRID),
            Vec::with_capacity(N_GRID),
            Vec::with_capacity(N_GRID),
            Vec::with_capacity(N_GRID),
        );
        for i in 0..N_GRID {
            let o = f(i as f64 * d);
            h.push(o[0]);
            v.push(o[1]);
            a.push(o[2]);
            j.push(o[3]);
        }
        Profile { d, h, v, a, j }
    }

    pub fn from_lobe(l: &Lobe) -> Profile {
        Profile::from_fn(&|phi| l.eval(phi))
    }

    /// Profile through a lift table (cam angle [deg], lift [m]) by a periodic cubic spline; `smooth_deg` > 0 averages it
    /// with a Hann window of that width (measured or coarse data: smooth velocity, acceleration and jerk).
    pub fn from_table(f: &FnSpec, smooth_deg: f64) -> Result<Profile, String> {
        let per = 2.0 * PI;
        let mut pts: Vec<[f64; 2]> = match f {
            FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
                pts.iter().map(|p| [p[0].rem_euclid(360.0).to_radians(), p[1]]).collect()
            }
            other => (0..720).map(|i| [(i as f64 * 0.5).to_radians(), other.eval(i as f64 * 0.5)]).collect(),
        };
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9);
        if pts.len() < 4 {
            return Err("the lift table needs at least 4 points over the cam angle 0…360°".into());
        }
        let sp = Spline::new(pts.iter().map(|p| p[0]).collect(), pts.iter().map(|p| p[1]).collect(), per);
        let mut p = Profile::from_fn(&|phi| sp.eval(phi));
        if smooth_deg > 0.0 {
            p.smooth(smooth_deg.to_radians());
        }
        Ok(p)
    }

    fn smooth(&mut self, width: f64) {
        let k = ((0.5 * width / self.d).round() as i64).max(1);
        let w: Vec<f64> = (-k..=k).map(|i| 0.5 * (1.0 + (PI * i as f64 / (k as f64 + 1.0)).cos())).collect();
        let sum: f64 = w.iter().sum();
        let n = N_GRID as i64;
        let conv = |src: &Vec<f64>| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let mut s = 0.0;
                    for (q, wq) in w.iter().enumerate() {
                        let idx = (i + q as i64 - k).rem_euclid(n) as usize;
                        s += wq * src[idx];
                    }
                    s / sum
                })
                .collect()
        };
        let (h, v, a, j) = (conv(&self.h), conv(&self.v), conv(&self.a), conv(&self.j));
        self.h = h;
        self.v = v;
        self.a = a;
        self.j = j;
    }

    /// Lift, dh/dφ and d²h/dφ² at the cam angle `phi` [rad] (cubic Hermite interpolation between the samples).
    pub fn eval(&self, phi: f64) -> [f64; 3] {
        let n = self.h.len();
        let u = phi.rem_euclid(2.0 * PI) / self.d;
        let i = (u.floor() as usize).min(n - 1);
        let f = u - i as f64;
        let i1 = (i + 1) % n;
        [
            herm(f, self.d, self.h[i], self.v[i], self.h[i1], self.v[i1]),
            herm(f, self.d, self.v[i], self.a[i], self.v[i1], self.a[i1]),
            herm(f, self.d, self.a[i], self.j[i], self.a[i1], self.j[i1]),
        ]
    }

    /// Cam angle [rad] of sample `i`.
    pub fn angle(&self, i: usize) -> f64 {
        i as f64 * self.d
    }

    pub fn len(&self) -> usize {
        self.h.len()
    }

    pub fn is_empty(&self) -> bool {
        self.h.is_empty()
    }

    /// Sample index of the cam angle `phi` [rad].
    pub fn index(&self, phi: f64) -> usize {
        ((phi.rem_euclid(2.0 * PI) / self.d) as usize).min(self.h.len() - 1)
    }

    pub fn stats(&self) -> Stats {
        let mut s = Stats {
            h_max: f64::NEG_INFINITY,
            h_min: f64::INFINITY,
            v_max: 0.0,
            a_max: f64::NEG_INFINITY,
            a_min: f64::INFINITY,
            j_max: 0.0,
            phi_h_max: 0.0,
            phi_a_min: 0.0,
        };
        for i in 0..self.h.len() {
            if self.h[i] > s.h_max {
                s.h_max = self.h[i];
                s.phi_h_max = self.angle(i);
            }
            s.h_min = s.h_min.min(self.h[i]);
            s.v_max = s.v_max.max(self.v[i].abs());
            s.a_max = s.a_max.max(self.a[i]);
            if self.a[i] < s.a_min {
                s.a_min = self.a[i];
                s.phi_a_min = self.angle(i);
            }
            s.j_max = s.j_max.max(self.j[i].abs());
        }
        s
    }

    /// Cam angle [rad] over which the lift exceeds `level`.
    pub fn duration_above(&self, level: f64) -> f64 {
        self.h.iter().filter(|h| **h > level).count() as f64 * self.d
    }
}

/// Extremes of a profile (angles in rad, lift in m, derivatives with respect to the cam angle).
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub h_max: f64,
    pub h_min: f64,
    pub v_max: f64,
    pub a_max: f64,
    pub a_min: f64,
    pub j_max: f64,
    pub phi_h_max: f64,
    pub phi_a_min: f64,
}

/// Follower geometry for the contact checks.
#[derive(Clone, Copy, Debug)]
pub enum Follower {
    /// flat tappet face, radius of the face
    Flat { r_face: f64 },
    /// roller of the radius r
    Roller { r: f64 },
    /// crowned (spherical) tappet: crown radius and face radius
    Mushroom { r_crown: f64, r_face: f64 },
}

/// Contact geometry along the profile.
#[derive(Clone, Debug)]
pub struct Geometry {
    /// effective radius of curvature of the contact [m] (Hertz line contact), per sample
    pub rho_eff: Vec<f64>,
    /// smallest radius of curvature of the cam profile [m] (flat / crowned: r_b + h + h″; roller: of the cam surface)
    pub min_rho: f64,
    pub phi_min_rho: f64,
    /// the profile is undercut (the follower cannot follow it)
    pub undercut: bool,
    /// largest pressure angle [deg] (roller), 0 for flat tappets
    pub max_pressure_deg: f64,
    /// largest distance of the contact point from the follower axis [m] (flat / crowned tappets)
    pub max_offset: f64,
    /// face radius of the follower (0: roller)
    pub r_face: f64,
}

impl Profile {
    /// Contact geometry for the follower type on the base circle radius `r_b`.
    pub fn geometry(&self, r_b: f64, fol: &Follower) -> Geometry {
        let n = self.h.len();
        let mut g = Geometry {
            rho_eff: Vec::with_capacity(n),
            min_rho: f64::INFINITY,
            phi_min_rho: 0.0,
            undercut: false,
            max_pressure_deg: 0.0,
            max_offset: 0.0,
            r_face: 0.0,
        };
        for i in 0..n {
            let (h, v, a) = (self.h[i], self.v[i], self.a[i]);
            let (rho_cam, rho_eff) = match fol {
                Follower::Flat { r_face } => {
                    g.r_face = *r_face;
                    g.max_offset = g.max_offset.max(v.abs());
                    let rho = r_b + h + a;
                    (rho, rho)
                }
                Follower::Mushroom { r_crown, r_face } => {
                    g.r_face = *r_face;
                    g.max_offset = g.max_offset.max(v.abs());
                    let rho = r_b + h + a;
                    (rho, if rho > 0.0 { 1.0 / (1.0 / rho + 1.0 / r_crown.max(1e-6)) } else { rho })
                }
                Follower::Roller { r } => {
                    let rr = r_b + r + h;
                    let kappa = (rr * rr + 2.0 * v * v - rr * a) / (rr * rr + v * v).powf(1.5);
                    let den = 1.0 - kappa * r;
                    if kappa > 0.0 && den <= 1e-9 {
                        g.undercut = true;
                    }
                    g.max_pressure_deg = g.max_pressure_deg.max((v.abs() / rr).atan().to_degrees());
                    let rho_cam = if den > 1e-9 { 1.0 / kappa.max(1e-12) - r } else { -1.0 };
                    (if kappa > 0.0 { rho_cam } else { f64::INFINITY }, r * den.max(1e-3))
                }
            };
            if rho_cam < g.min_rho {
                g.min_rho = rho_cam;
                g.phi_min_rho = self.angle(i);
            }
            g.rho_eff.push(rho_eff.max(1e-5));
        }
        if matches!(fol, Follower::Flat { .. } | Follower::Mushroom { .. }) && g.min_rho <= 0.0 {
            g.undercut = true;
        }
        g
    }
}

/// Hertz line contact stress [Pa] of the force `f` [N] on the width `b` [m] with the effective radius `rho` [m] and the
/// effective modulus `e_star` [Pa].
pub fn hertz(f: f64, b: f64, e_star: f64, rho: f64) -> f64 {
    if f <= 0.0 || b <= 0.0 || rho <= 0.0 {
        return 0.0;
    }
    (f * e_star / (PI * b * rho)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lobe(family: Family) -> Lobe {
        Lobe {
            family,
            lift: 0.008,
            nose: PI,
            dur_open: 1.0,
            dur_close: 1.0,
            ramp_h: 0.0002,
            ramp_dur: 0.2,
            nose_acc: 4.0,
            n: 1,
        }
    }

    #[test]
    fn peak_and_zero_outside() {
        for fam in [Family::Poly345, Family::Poly4567, Family::Polydyne, Family::Cycloidal, Family::Harmonic] {
            let l = lobe(fam);
            assert!((l.eval(PI)[0] - 0.008).abs() < 1e-12);
            assert!(l.eval(0.5)[0].abs() < 1e-15);
        }
    }

    #[test]
    fn derivatives_match_differences() {
        let l = lobe(Family::Polydyne);
        let d = 1e-5;
        for phi in [2.3, 2.6, 3.0, 3.3, 3.8, 3.9] {
            let (a, b) = (l.eval(phi - d), l.eval(phi + d));
            assert!(((b[0] - a[0]) / (2.0 * d) - l.eval(phi)[1]).abs() < 1e-5);
            assert!(((b[1] - a[1]) / (2.0 * d) - l.eval(phi)[2]).abs() < 1e-4);
        }
    }
}

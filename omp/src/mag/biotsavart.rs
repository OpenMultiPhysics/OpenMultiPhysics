//! Analytic and semi-analytic Biot–Savart source field evaluation $\mathbf{H}_s(\mathbf{x})$ [A/m].
//!
//! Used by 3D reduced scalar potential ($\phi_r$) and two-potential ($\phi_m$–$\phi_r$) solvers
//! (`fem3d_scalar`) as well as field probes and coil characterization.
//!
//! Primitives supported:
//! * Straight current-carrying segments: cancellation-free closed-form Hanson–Hirshman (2002)
//!   expression with smooth filament-core regularization.
//! * Circular filament loops: exact complete elliptic integrals $K(m), E(m)$ evaluated via
//!   arithmetic–geometric mean (AGM), with 2-term axial Taylor expansion near $\rho \to 0$ and
//!   segment-polygon fallback.
//! * Multi-turn coaxial solenoids (thin or thick radial build): sub-filament loop discretization.
//! * Rectangular-section straight coil blocks and rectangular loops: uniform sub-filament
//!   segment discretization.
//!
//! All quantities are in SI units: coordinates [m], current [A], magnetic field $\mathbf{H}_s$ [A/m].

use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI};

/// 3D vector helper: subtraction `a - b`.
#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3D vector helper: addition `a + b`.
#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3D vector helper: scale `s * a`.
#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// 3D dot product.
#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D cross product.
#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean norm.
#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Normalize vector; returns `Err` if zero length.
fn unit3(a: [f64; 3]) -> Result<[f64; 3], String> {
    let n = norm3(a);
    if n <= 1e-30 {
        Err("zero-length direction vector in Biot–Savart source".into())
    } else {
        Ok(scale3(a, 1.0 / n))
    }
}

/// Build an orthonormal right-handed basis `(u, v, n)` from unit axis `n`.
fn orthonormal_basis(axis: [f64; 3]) -> Result<([f64; 3], [f64; 3], [f64; 3]), String> {
    let n = unit3(axis)?;
    let hint = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = unit3(cross3(hint, n))?;
    let v = cross3(n, u);
    Ok((u, v, n))
}

/// Complete elliptic integrals $(K(m), E(m))$ for parameter $m = k^2 \in [0, 1)$ via the
/// arithmetic–geometric mean (AGM), taking $b_0 = \sqrt{1 - m} \in (0, 1]$.
///
/// Passing $b_0 = \alpha / \beta$ directly avoids $1 - m$ cancellation near the filament
/// singularity $m \to 1$. Reference: Abramowitz & Stegun (1964), eqs. 17.6.1, 17.6.3.
#[inline]
pub fn complete_elliptic_ke_agm(b0: f64) -> (f64, f64) {
    if b0 <= 0.0 {
        return (f64::INFINITY, 1.0);
    }
    if b0 >= 1.0 - 1e-16 {
        return (FRAC_PI_2, FRAC_PI_2);
    }
    let mut a = 1.0;
    let mut b = b0;
    let c0_sq = (1.0 - b0) * (1.0 + b0); // 1 - b0^2 = m, cancellation-free
    let mut sum_c = c0_sq;
    let mut pow2 = 1.0;
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        let c = 0.5 * (a - b);
        pow2 *= 2.0;
        sum_c += pow2 * c * c;
        a = an;
        b = bn;
        if (a - b).abs() <= 1e-15 * a {
            break;
        }
    }
    let k_val = FRAC_PI_2 / a;
    let e_val = k_val * (1.0 - 0.5 * sum_c);
    (k_val, e_val)
}

/// Complete elliptic integrals $(K(m), E(m))$ as a function of $m = k^2 \in [0, 1)$.
#[inline]
pub fn complete_elliptic_ke(m: f64) -> (f64, f64) {
    let mc = m.clamp(0.0, 1.0);
    complete_elliptic_ke_agm((1.0 - mc).max(0.0).sqrt())
}

/// Straight finite current-carrying filament segment from `p0` to `p1` carrying `current` [A].
///
/// Uses the cancellation-free Hanson & Hirshman (2002) algebraic reformulation of Biot–Savart
/// with smooth core regularization `radius` [m] (clamped below at $10^{-12} L$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StraightSegment {
    pub p0: [f64; 3],
    pub p1: [f64; 3],
    /// Current flowing from `p0` toward `p1` [A].
    pub current: f64,
    /// Regularization / wire core radius [m] (0 for ideal thin filament with tiny geometric floor).
    pub radius: f64,
}

impl StraightSegment {
    pub fn new(p0: [f64; 3], p1: [f64; 3], current: f64, radius: f64) -> Self {
        Self { p0, p1, current, radius }
    }

    /// Evaluate $\mathbf{H}_s(\mathbf{x})$ [A/m] at point `x`.
    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        if self.current == 0.0 {
            return [0.0; 3];
        }
        let l_vec = sub3(self.p1, self.p0);
        let len = norm3(l_vec);
        if len <= 1e-30 {
            return [0.0; 3];
        }
        let l_hat = scale3(l_vec, 1.0 / len);
        let a = sub3(x, self.p0);
        let b = sub3(x, self.p1);
        let ca = dot3(l_hat, a);
        let cb = dot3(l_hat, b);
        let lx = cross3(l_hat, a);
        let d2 = dot3(lx, lx);
        let eff_eps = self.radius.abs().max(1e-12 * len);
        let de2 = d2 + eff_eps * eff_eps;
        let ra = (ca * ca + de2).sqrt();
        let rb = (cb * cb + de2).sqrt();

        // When ca and cb have opposite signs, ca/ra - cb/rb = ca/ra + |cb|/rb is additive (no cancellation).
        // When ca and cb share the same sign, factor out de2 identically to prevent both far-field
        // cancellation and 0/0 on collinear extensions.
        let factor = if ca * cb < 0.0 {
            (ca / ra - cb / rb) / de2
        } else {
            let den = if ca >= 0.0 {
                ra * rb * (ca * rb + cb * ra)
            } else {
                ra * rb * ((-cb) * ra + (-ca) * rb)
            };
            if den > 0.0 {
                len * (ca.abs() + cb.abs()) / den
            } else {
                0.0
            }
        };
        scale3(lx, (self.current / (4.0 * PI)) * factor)
    }
}

/// Circular filament loop in 3D carrying `current` [A] (right-hand rule around `axis`).
///
/// Reference: Smythe (1968), *Static and Dynamic Electricity*, §7.10;
/// Simpson et al. (2001), NASA/TP-2001-210118.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularLoop {
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub radius: f64,
    pub current: f64,
    /// Softening core radius [m] to regularize evaluations on or very near the filament wire.
    pub core_radius: f64,
}

impl CircularLoop {
    pub fn new(
        center: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        current: f64,
        core_radius: f64,
    ) -> Result<Self, String> {
        if !(radius > 0.0) {
            return Err(format!("circular loop radius must be positive, got {radius}"));
        }
        let axis = unit3(axis)?;
        Ok(Self {
            center,
            axis,
            radius,
            current,
            core_radius: core_radius.abs(),
        })
    }

    /// Evaluate $\mathbf{H}_s(\mathbf{x})$ [A/m] via AGM complete elliptic integrals.
    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        if self.current == 0.0 {
            return [0.0; 3];
        }
        let n_norm = norm3(self.axis);
        if n_norm <= 1e-30 {
            return [0.0; 3];
        }
        let n = scale3(self.axis, 1.0 / n_norm);
        let r = sub3(x, self.center);
        let z = dot3(r, n);
        let r_perp = sub3(r, scale3(n, z));
        let rho = norm3(r_perp);
        let a = self.radius;

        // Near the symmetry axis (rho / a <= 1e-4), H_rho in the elliptic formula cancels O(1/rho).
        // Use the exact 2-term radial Taylor expansion derived from the axisymmetric Laplace potential
        // around H_0(z) = I a^2 / (2 (a^2 + z^2)^(3/2)), accurate to O((rho/a)^4) ~ 1e-16.
        if rho <= 1e-4 * a {
            let s2 = a * a + z * z;
            let s = s2.sqrt();
            let pref = 0.5 * self.current * a * a;
            let h0 = pref / (s2 * s);
            let h0_p = pref * (-3.0 * z / (s2 * s2 * s));
            let h0_pp = pref * (3.0 * (4.0 * z * z - a * a) / (s2 * s2 * s2 * s));
            let h0_ppp = pref * (-15.0 * z * (4.0 * z * z - 3.0 * a * a) / (s2 * s2 * s2 * s2 * s));
            let hz = h0 - 0.25 * rho * rho * h0_pp;
            if rho > 0.0 {
                let hrho = -0.5 * rho * h0_p + (rho * rho * rho / 16.0) * h0_ppp;
                let rho_hat = scale3(r_perp, 1.0 / rho);
                return add3(scale3(n, hz), scale3(rho_hat, hrho));
            }
            return scale3(n, hz);
        }

        let eff_eps = self.core_radius.max(1e-12 * a);
        let dr = a - rho;
        let sr = a + rho;
        let alpha2 = dr * dr + z * z + eff_eps * eff_eps;
        let beta2 = sr * sr + z * z + eff_eps * eff_eps;
        let alpha = alpha2.sqrt();
        let beta = beta2.sqrt();
        let b0 = alpha / beta;
        let (k_val, e_val) = complete_elliptic_ke_agm(b0);

        let c = self.current / (2.0 * PI * beta);
        let a2 = a * a;
        let rho2 = rho * rho;
        let z2 = z * z;
        let hz = c * (k_val + ((a2 - rho2 - z2) / alpha2) * e_val);
        let hrho = (c * z / rho) * (-k_val + ((a2 + rho2 + z2) / alpha2) * e_val);
        let rho_hat = scale3(r_perp, 1.0 / rho);
        add3(scale3(n, hz), scale3(rho_hat, hrho))
    }

    /// Fine polygonal segment fallback for `CircularLoop` (discretized into `n_segments` chords).
    pub fn eval_segments(&self, x: [f64; 3], n_segments: usize) -> [f64; 3] {
        let n_seg = n_segments.max(8);
        let Ok((u, v, _)) = orthonormal_basis(self.axis) else {
            return [0.0; 3];
        };
        let mut h = [0.0; 3];
        let dtheta = 2.0 * PI / (n_seg as f64);
        let pt = |k: usize| {
            let th = (k as f64) * dtheta;
            let (s, c) = th.sin_cos();
            add3(
                self.center,
                add3(scale3(u, self.radius * c), scale3(v, self.radius * s)),
            )
        };
        let mut p_prev = pt(0);
        for k in 1..=n_seg {
            let p_next = if k == n_seg { pt(0) } else { pt(k) };
            let seg = StraightSegment::new(p_prev, p_next, self.current, self.core_radius);
            h = add3(h, seg.eval(x));
            p_prev = p_next;
        }
        h
    }
}

/// Multi-turn coaxial solenoid (thin cylindrical sheet or thick annular winding block).
#[derive(Clone, Debug, PartialEq)]
pub struct CoaxialSolenoid {
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub inner_radius: f64,
    pub outer_radius: f64,
    pub length: f64,
    pub turns: f64,
    pub current: f64,
    pub n_radial: usize,
    pub n_axial: usize,
    loops: Vec<CircularLoop>,
}

impl CoaxialSolenoid {
    /// Thin cylindrical solenoid at radius `radius` discretized into `n_axial` equal loops.
    pub fn thin(
        center: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        length: f64,
        turns: f64,
        current: f64,
        n_axial: usize,
    ) -> Result<Self, String> {
        Self::thick(center, axis, radius, radius, length, turns, current, 1, n_axial)
    }

    /// Thick annular rectangular-cross-section solenoid discretized into `n_radial * n_axial` loops.
    #[allow(clippy::too_many_arguments)]
    pub fn thick(
        center: [f64; 3],
        axis: [f64; 3],
        inner_radius: f64,
        outer_radius: f64,
        length: f64,
        turns: f64,
        current: f64,
        n_radial: usize,
        n_axial: usize,
    ) -> Result<Self, String> {
        if !(inner_radius > 0.0 && outer_radius >= inner_radius) {
            return Err("solenoid requires 0 < inner_radius <= outer_radius".into());
        }
        if !(length > 0.0) {
            return Err(format!("solenoid length must be positive, got {length}"));
        }
        let axis = unit3(axis)?;
        let nr = if (outer_radius - inner_radius).abs() <= 1e-12 * outer_radius {
            1
        } else {
            n_radial.max(1)
        };
        let nz = n_axial.max(1);
        let dr = (outer_radius - inner_radius) / (nr as f64);
        let dz = length / (nz as f64);
        let core_r = if nr > 1 {
            0.25 * dr.min(dz)
        } else {
            1e-6 * outer_radius
        };
        let i_sub = turns * current / ((nr * nz) as f64);
        let mut loops = Vec::with_capacity(nr * nz);
        for ir in 0..nr {
            let r = if nr == 1 {
                0.5 * (inner_radius + outer_radius)
            } else {
                inner_radius + (ir as f64 + 0.5) * dr
            };
            for iz in 0..nz {
                let z_off = -0.5 * length + (iz as f64 + 0.5) * dz;
                let c = add3(center, scale3(axis, z_off));
                loops.push(CircularLoop {
                    center: c,
                    axis,
                    radius: r,
                    current: i_sub,
                    core_radius: core_r,
                });
            }
        }
        Ok(Self {
            center,
            axis,
            inner_radius,
            outer_radius,
            length,
            turns,
            current,
            n_radial: nr,
            n_axial: nz,
            loops,
        })
    }

    pub fn sub_loops(&self) -> &[CircularLoop] {
        &self.loops
    }

    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        let mut h = [0.0; 3];
        for lp in &self.loops {
            h = add3(h, lp.eval(x));
        }
        h
    }
}

/// Rectangular-section straight current block discretized into uniform sub-filaments.
#[derive(Clone, Debug, PartialEq)]
pub struct RectCoilBlock {
    pub center: [f64; 3],
    pub u_dir: [f64; 3],
    pub v_dir: [f64; 3],
    pub t_dir: [f64; 3],
    pub width: f64,
    pub height: f64,
    pub length: f64,
    pub current: f64,
    pub n_u: usize,
    pub n_v: usize,
    segments: Vec<StraightSegment>,
}

impl RectCoilBlock {
    /// Construct a straight rectangular current-carrying block along `p0 -> p1`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_endpoints(
        p0: [f64; 3],
        p1: [f64; 3],
        u_hint: [f64; 3],
        width: f64,
        height: f64,
        current: f64,
        n_u: usize,
        n_v: usize,
    ) -> Result<Self, String> {
        if !(width > 0.0 && height > 0.0) {
            return Err("rectangular coil block width and height must be positive".into());
        }
        let d = sub3(p1, p0);
        let length = norm3(d);
        if !(length > 1e-15) {
            return Err("rectangular coil block endpoints must be distinct".into());
        }
        let t_dir = scale3(d, 1.0 / length);
        let u_proj = sub3(u_hint, scale3(t_dir, dot3(u_hint, t_dir)));
        let u_dir = if norm3(u_proj) > 1e-12 {
            unit3(u_proj)?
        } else {
            orthonormal_basis(t_dir)?.0
        };
        let v_dir = cross3(t_dir, u_dir);
        let center = scale3(add3(p0, p1), 0.5);
        Self::new(center, u_dir, v_dir, t_dir, width, height, length, current, n_u, n_v)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        center: [f64; 3],
        u_dir: [f64; 3],
        v_dir: [f64; 3],
        t_dir: [f64; 3],
        width: f64,
        height: f64,
        length: f64,
        current: f64,
        n_u: usize,
        n_v: usize,
    ) -> Result<Self, String> {
        if !(width > 0.0 && height > 0.0 && length > 0.0) {
            return Err("rectangular coil block dimensions must be positive".into());
        }
        let t_dir = unit3(t_dir)?;
        let u_dir = unit3(u_dir)?;
        let v_dir = unit3(v_dir)?;
        let nu = n_u.max(1);
        let nv = n_v.max(1);
        let du = width / (nu as f64);
        let dv = height / (nv as f64);
        let core_r = 0.5 * (du * dv).sqrt();
        let i_sub = current / ((nu * nv) as f64);
        let half_t = scale3(t_dir, 0.5 * length);
        let mut segments = Vec::with_capacity(nu * nv);
        for iu in 0..nu {
            let u_off = -0.5 * width + (iu as f64 + 0.5) * du;
            for iv in 0..nv {
                let v_off = -0.5 * height + (iv as f64 + 0.5) * dv;
                let mid = add3(center, add3(scale3(u_dir, u_off), scale3(v_dir, v_off)));
                segments.push(StraightSegment::new(
                    sub3(mid, half_t),
                    add3(mid, half_t),
                    i_sub,
                    core_r,
                ));
            }
        }
        Ok(Self {
            center,
            u_dir,
            v_dir,
            t_dir,
            width,
            height,
            length,
            current,
            n_u: nu,
            n_v: nv,
            segments,
        })
    }

    pub fn sub_segments(&self) -> &[StraightSegment] {
        &self.segments
    }

    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        let mut h = [0.0; 3];
        for seg in &self.segments {
            h = add3(h, seg.eval(x));
        }
        h
    }
}

/// Closed 4-sided rectangular-section coil frame (e.g. square/rectangular winding pancake).
#[derive(Clone, Debug, PartialEq)]
pub struct RectCoilLoop {
    pub blocks: [RectCoilBlock; 4],
}

impl RectCoilLoop {
    /// Build a closed rectangular loop centered at `center` with loop normal `normal`,
    /// inner-to-outer span `(span_u, span_v)` (centerline rectangle), cross-section `(cross_w, cross_h)`
    /// (in-plane radial thickness `cross_w`, axial height `cross_h`), carrying `ampere_turns` [A·turns].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        center: [f64; 3],
        normal: [f64; 3],
        u_axis_hint: [f64; 3],
        span_u: f64,
        span_v: f64,
        cross_w: f64,
        cross_h: f64,
        ampere_turns: f64,
        n_sub_w: usize,
        n_sub_h: usize,
    ) -> Result<Self, String> {
        if !(span_u > 0.0 && span_v > 0.0 && cross_w > 0.0 && cross_h > 0.0) {
            return Err("rectangular coil loop dimensions must be positive".into());
        }
        let n_dir = unit3(normal)?;
        let u_proj = sub3(u_axis_hint, scale3(n_dir, dot3(u_axis_hint, n_dir)));
        let u_dir = if norm3(u_proj) > 1e-12 {
            unit3(u_proj)?
        } else {
            orthonormal_basis(n_dir)?.0
        };
        let v_dir = cross3(n_dir, u_dir);
        let hu = 0.5 * span_u;
        let hv = 0.5 * span_v;
        // Sides traversed CCW around n_dir: +u bottom, +v right, -u top, -v left.
        let b0 = RectCoilBlock::new(
            add3(center, scale3(v_dir, -hv)),
            scale3(v_dir, -1.0),
            n_dir,
            u_dir,
            cross_w,
            cross_h,
            span_u,
            ampere_turns,
            n_sub_w,
            n_sub_h,
        )?;
        let b1 = RectCoilBlock::new(
            add3(center, scale3(u_dir, hu)),
            u_dir,
            n_dir,
            v_dir,
            cross_w,
            cross_h,
            span_v,
            ampere_turns,
            n_sub_w,
            n_sub_h,
        )?;
        let b2 = RectCoilBlock::new(
            add3(center, scale3(v_dir, hv)),
            v_dir,
            n_dir,
            scale3(u_dir, -1.0),
            cross_w,
            cross_h,
            span_u,
            ampere_turns,
            n_sub_w,
            n_sub_h,
        )?;
        let b3 = RectCoilBlock::new(
            add3(center, scale3(u_dir, -hu)),
            scale3(u_dir, -1.0),
            n_dir,
            scale3(v_dir, -1.0),
            cross_w,
            cross_h,
            span_v,
            ampere_turns,
            n_sub_w,
            n_sub_h,
        )?;
        Ok(Self {
            blocks: [b0, b1, b2, b3],
        })
    }

    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        let mut h = [0.0; 3];
        for b in &self.blocks {
            h = add3(h, b.eval(x));
        }
        h
    }
}

/// Polymorphic Biot–Savart current source element.
#[derive(Clone, Debug, PartialEq)]
pub enum BiotSavartSource {
    Segment(StraightSegment),
    Loop(CircularLoop),
    Solenoid(CoaxialSolenoid),
    RectBlock(RectCoilBlock),
    RectLoop(RectCoilLoop),
    Polyline {
        points: Vec<[f64; 3]>,
        current: f64,
        radius: f64,
        closed: bool,
    },
}

impl BiotSavartSource {
    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        match self {
            BiotSavartSource::Segment(s) => s.eval(x),
            BiotSavartSource::Loop(l) => l.eval(x),
            BiotSavartSource::Solenoid(s) => s.eval(x),
            BiotSavartSource::RectBlock(b) => b.eval(x),
            BiotSavartSource::RectLoop(l) => l.eval(x),
            BiotSavartSource::Polyline {
                points,
                current,
                radius,
                closed,
            } => {
                if points.len() < 2 || *current == 0.0 {
                    return [0.0; 3];
                }
                let mut h = [0.0; 3];
                for w in points.windows(2) {
                    h = add3(h, StraightSegment::new(w[0], w[1], *current, *radius).eval(x));
                }
                if *closed && points.len() >= 3 {
                    h = add3(
                        h,
                        StraightSegment::new(*points.last().unwrap(), points[0], *current, *radius)
                            .eval(x),
                    );
                }
                h
            }
        }
    }
}

/// Superposition of analytic Biot–Savart coil sources.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BiotSavartField {
    pub sources: Vec<BiotSavartSource>,
}

impl BiotSavartField {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, source: BiotSavartSource) {
        self.sources.push(source);
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Evaluate total $\mathbf{H}_s(\mathbf{x})$ [A/m] at a single 3D point.
    #[inline]
    pub fn eval(&self, x: [f64; 3]) -> [f64; 3] {
        let mut h = [0.0; 3];
        for s in &self.sources {
            h = add3(h, s.eval(x));
        }
        h
    }

    /// Evaluate $\mathbf{H}_s$ at a slice of 3D points (parallelized with `rayon` for large batches).
    pub fn eval_batch(&self, pts: &[[f64; 3]]) -> Vec<[f64; 3]> {
        if self.sources.is_empty() {
            return vec![[0.0; 3]; pts.len()];
        }
        if pts.len() >= 128 {
            pts.par_iter().map(|&p| self.eval(p)).collect()
        } else {
            pts.iter().map(|&p| self.eval(p)).collect()
        }
    }
}

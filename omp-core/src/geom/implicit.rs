//! Differentiable 2D and 3D Implicit / Signed Distance Function (SDF) intermediate representation
//! for topology and shape optimization.
//!
//! # Conventions
//! - **Units**: SI meters `[m]` for lengths and coordinates; radians `[rad]` for angles.
//! - **Sign convention**: $\phi(\mathbf{x}) < 0$ inside the solid, $\phi(\mathbf{x}) = 0$ on the
//!   material boundary $\partial\Omega$, and $\phi(\mathbf{x}) > 0$ outside the solid.
//! - **Smooth booleans**: Quilez $C^2$ cubic polynomial smooth minimum:
//!   $$h = \frac{\max(k - |a - b|,\, 0)}{k}, \qquad \mathrm{smin}_k(a, b) = \min(a, b) - \frac{k}{6} h^3$$
//!   which is $C^2$-continuous everywhere (including across $a = b$ and $|a - b| = k$) and exact
//!   outside the blending band $|a - b| \ge k$.
//! - **Adjoint shape velocity**: Differentiating $\phi(\mathbf{x}(\theta), \theta) = 0$ with
//!   respect to design parameter $\theta$ gives the boundary normal velocity:
//!   $$V_n = \hat{\mathbf{n}} \cdot \frac{\partial \mathbf{x}}{\partial \theta} = -\frac{\partial\phi / \partial\theta}{\max(\|\nabla\phi\|,\, 10^{-12})}$$
//! - **TPMS lattices**: Implicit surfaces from Schoen (1970, NASA TN D-5541) and Maskery et al.
//!   (2018), normalized to physical sheet thickness via first-order Taubin gradient normalization
//!   $\phi(\mathbf{x}) = |F(\mathbf{x})| / \|\nabla F(\mathbf{x})\| - t(\mathbf{x}) / 2$.

use crate::fe::geom::{V2, V3};
use crate::opt::ad::Dual64;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{LN_2, PI, TAU};
use std::fmt;
use std::sync::{Arc, OnceLock};

// ============================================================================
// Smooth boolean & Dual64 differentiable helpers
// ============================================================================

/// Quilez $C^2$ cubic polynomial smooth minimum (`k > 0`).
///
/// Falls back to exact `a.min(b)` when `k <= 0.0`.
#[inline]
pub fn smin_cubic(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - k * h * h * h / 6.0
}

/// Quilez $C^2$ cubic polynomial smooth maximum (`k > 0`), defined as `-smin_cubic(-a, -b, k)`.
#[inline]
pub fn smax_cubic(a: f64, b: f64, k: f64) -> f64 {
    -smin_cubic(-a, -b, k)
}

/// Forward-mode AD (`Dual64`) Quilez $C^2$ cubic polynomial smooth minimum (`k > 0`).
///
/// Exact first derivatives are preserved everywhere, including at `a.val == b.val` and
/// `|a.val - b.val| == k`.
#[inline]
pub fn smin_dual<const N: usize>(a: Dual64<N>, b: Dual64<N>, k: f64) -> Dual64<N> {
    if k <= 0.0 {
        return a.min(b);
    }
    let d = (a - b).abs();
    let zero = Dual64::constant(0.0);
    let h = (Dual64::constant(k) - d).max(zero) / k;
    a.min(b) - (h * h * h) * (k / 6.0)
}

/// Forward-mode AD (`Dual64`) Quilez $C^2$ cubic polynomial smooth maximum (`k > 0`).
#[inline]
pub fn smax_dual<const N: usize>(a: Dual64<N>, b: Dual64<N>, k: f64) -> Dual64<N> {
    -smin_dual(-a, -b, k)
}

/// Associative, permutation-invariant $C^\infty$ log-sum-exp N-ary smooth minimum (`k > 0`).
///
/// Uses temperature scale $s = k / (6 \ln 2)$ so that for two equal inputs $a = b$,
/// $\mathrm{smin}_{\mathrm{lse}}(a, a; k) = a - k/6$, matching [`smin_cubic`] at the tie while
/// remaining strictly associative and order-independent for arbitrary $n \ge 2$:
/// $$\mathrm{smin}_{\mathrm{lse}}(v_1, \dots, v_n; k)
///   = m - s \ln\!\left(\sum_{i=1}^{n} \exp\!\left(-\frac{v_i - m}{s}\right)\right),
///   \qquad m = \min_i v_i.$$
/// Reduces to exact $\min_i v_i$ when `k <= 0.0` or `n <= 1`, and returns `+inf` for empty input.
#[inline]
pub fn smin_lse_iter<I: IntoIterator<Item = f64>>(vals: I, k: f64) -> f64 {
    if k <= 0.0 {
        let mut m = f64::INFINITY;
        for v in vals {
            if v.is_nan() {
                return f64::NAN;
            }
            if v < m {
                m = v;
            }
        }
        return m;
    }
    let s = k / (6.0 * LN_2);
    let inv_s = 1.0 / s;
    const EXP_CUTOFF: f64 = 37.0;
    let mut m = f64::INFINITY;
    let mut sum_exp = 0.0;
    let mut count = 0usize;
    for v in vals {
        count += 1;
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() && v > 0.0 {
            continue;
        }
        if !m.is_finite() {
            m = v;
            sum_exp = 1.0;
        } else if v < m {
            let d = (m - v) * inv_s;
            sum_exp = if d <= EXP_CUTOFF {
                sum_exp * (-d).exp() + 1.0
            } else {
                1.0
            };
            m = v;
        } else {
            let d = (v - m) * inv_s;
            if d <= EXP_CUTOFF {
                sum_exp += (-d).exp();
            }
        }
    }
    if count <= 1 || !m.is_finite() || sum_exp <= 1.0 {
        m
    } else {
        m - s * sum_exp.ln()
    }
}

/// Associative, permutation-invariant $C^\infty$ log-sum-exp N-ary smooth minimum over a slice.
#[inline]
pub fn smin_lse_slice(vals: &[f64], k: f64) -> f64 {
    smin_lse_iter(vals.iter().copied(), k)
}

/// Forward-mode AD (`Dual64`) associative, permutation-invariant $C^\infty$ log-sum-exp N-ary
/// smooth minimum (`k > 0`) with scale $s = k / (6 \ln 2)$.
///
/// Exact first derivatives follow the softmax weights
/// $w_i = \exp(-(v_i - m)/s) / \sum_j \exp(-(v_j - m)/s)$, matching [`smin_lse_slice`]
/// everywhere and reducing to exact `min` when `k <= 0.0`.
#[inline]
pub fn smin_lse_dual<const N: usize>(vals: &[Dual64<N>], k: f64) -> Dual64<N> {
    if vals.is_empty() {
        return Dual64::constant(f64::INFINITY);
    }
    if vals.len() == 1 {
        return vals[0];
    }
    if k <= 0.0 {
        let mut best = vals[0];
        for &v in &vals[1..] {
            best = best.min(v);
        }
        return best;
    }
    let mut m = f64::INFINITY;
    for &v in vals {
        if v.val.is_nan() {
            return Dual64::constant(f64::NAN);
        }
        if v.val < m {
            m = v.val;
        }
    }
    if !m.is_finite() {
        return Dual64::constant(m);
    }
    let s = k / (6.0 * LN_2);
    let inv_s = 1.0 / s;
    let mut sum_w = 0.0;
    let mut grad = [0.0; N];
    for &v in vals {
        if v.val.is_infinite() && v.val > 0.0 {
            continue;
        }
        let w = (-(v.val - m) * inv_s).exp();
        sum_w += w;
        for d in 0..N {
            grad[d] += w * v.grad[d];
        }
    }
    let inv_sum = 1.0 / sum_w;
    for g in &mut grad {
        *g *= inv_sum;
    }
    Dual64 {
        val: m - s * sum_w.ln(),
        grad,
    }
}

/// Forward-mode AD (`Dual64`) exact 2D capsule signed distance from point `p` to segment `a..b`
/// with radius `r` [m].
#[inline]
pub fn sd_capsule_dual<const N: usize>(
    p: [Dual64<N>; 2],
    a: [Dual64<N>; 2],
    b: [Dual64<N>; 2],
    r: Dual64<N>,
) -> Dual64<N> {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let l2 = bax * bax + bay * bay;
    if l2.val < 1e-30 {
        return pax.hypot(pay) - r;
    }
    let t = ((pax * bax + pay * bay) / l2).clamp(0.0, 1.0);
    let dx = pax - bax * t;
    let dy = pay - bay * t;
    dx.hypot(dy) - r
}

/// Forward-mode AD (`Dual64`) exact 3D capsule signed distance from point `p` to segment `a..b`
/// with radius `r` [m].
#[inline]
pub fn sd_capsule_3d_dual<const N: usize>(
    p: [Dual64<N>; 3],
    a: [Dual64<N>; 3],
    b: [Dual64<N>; 3],
    r: Dual64<N>,
) -> Dual64<N> {
    let pa = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    if l2.val < 1e-30 {
        let d2 = pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2];
        let dist = if d2.val > 0.0 { d2.sqrt() } else { Dual64::constant(0.0) };
        return dist - r;
    }
    let t = ((pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2]) / l2).clamp(0.0, 1.0);
    let d0 = pa[0] - ba[0] * t;
    let d1 = pa[1] - ba[1] * t;
    let d2 = pa[2] - ba[2] * t;
    let s2 = d0 * d0 + d1 * d1 + d2 * d2;
    let dist = if s2.val > 0.0 { s2.sqrt() } else { Dual64::constant(0.0) };
    dist - r
}

/// Forward-mode AD (`Dual64`) exact 2D axis-aligned rounded rectangle signed distance [m].
#[inline]
pub fn sd_rounded_box_dual<const N: usize>(
    p: [Dual64<N>; 2],
    center: [Dual64<N>; 2],
    half_extents: [Dual64<N>; 2],
    radius: Dual64<N>,
) -> Dual64<N> {
    let zero = Dual64::constant(0.0);
    let r = radius.min(half_extents[0].min(half_extents[1])).max(zero);
    let qx = (p[0] - center[0]).abs() - (half_extents[0] - r);
    let qy = (p[1] - center[1]).abs() - (half_extents[1] - r);
    let ox = qx.max(zero);
    let oy = qy.max(zero);
    let outside = ox.hypot(oy);
    let inside = qx.max(qy).min(zero);
    outside + inside - r
}

/// Forward-mode AD (`Dual64`) exact 3D axis-aligned rounded box signed distance [m].
#[inline]
pub fn sd_rounded_box_3d_dual<const N: usize>(
    p: [Dual64<N>; 3],
    center: [Dual64<N>; 3],
    half_extents: [Dual64<N>; 3],
    radius: Dual64<N>,
) -> Dual64<N> {
    let zero = Dual64::constant(0.0);
    let min_h = half_extents[0].min(half_extents[1]).min(half_extents[2]);
    let r = radius.min(min_h).max(zero);
    let qx = (p[0] - center[0]).abs() - (half_extents[0] - r);
    let qy = (p[1] - center[1]).abs() - (half_extents[1] - r);
    let qz = (p[2] - center[2]).abs() - (half_extents[2] - r);
    let ox = qx.max(zero);
    let oy = qy.max(zero);
    let oz = qz.max(zero);
    let s2 = ox * ox + oy * oy + oz * oz;
    let outside = if s2.val > 0.0 { s2.sqrt() } else { zero };
    let inside = qx.max(qy).max(qz).min(zero);
    outside + inside - r
}

/// Boundary normal shape velocity `V_n = -(dphi/dtheta) / max(|grad_phi|, 1e-12)` [m / unit_theta].
#[inline]
pub fn shape_velocity(dphi_dtheta: f64, grad_norm: f64) -> f64 {
    -dphi_dtheta / grad_norm.max(1e-12)
}

/// 2D boundary normal shape velocity `V_n = -(dphi/dtheta) / max(|grad_phi|, 1e-12)`.
#[inline]
pub fn shape_velocity_2d(dphi_dtheta: f64, grad_phi: V2) -> f64 {
    let gnorm = (grad_phi[0] * grad_phi[0] + grad_phi[1] * grad_phi[1]).sqrt();
    shape_velocity(dphi_dtheta, gnorm)
}

/// 3D boundary normal shape velocity `V_n = -(dphi/dtheta) / max(|grad_phi|, 1e-12)`.
#[inline]
pub fn shape_velocity_3d(dphi_dtheta: f64, grad_phi: V3) -> f64 {
    let gnorm =
        (grad_phi[0] * grad_phi[0] + grad_phi[1] * grad_phi[1] + grad_phi[2] * grad_phi[2]).sqrt();
    shape_velocity(dphi_dtheta, gnorm)
}

/// Evaluates boundary normal shape velocities `V_n[k]` at boundary point `p` with respect to each
/// parameter in `theta` using central finite differences of a parameterized 2D implicit builder.
pub fn parameterized_shape_velocity_2d<F>(
    builder: F,
    theta: &[f64],
    p: V2,
    grad_eps: f64,
    param_eps: f64,
) -> Vec<f64>
where
    F: Fn(&[f64]) -> Implicit2D,
{
    let base = builder(theta);
    let grad = base.grad(p, grad_eps);
    let h = param_eps.max(1e-9);
    let mut work = theta.to_vec();
    let mut out = Vec::with_capacity(theta.len());
    for i in 0..theta.len() {
        let orig = work[i];
        let step = h * orig.abs().max(1.0);
        work[i] = orig + step;
        let fp = builder(&work).eval(p);
        work[i] = orig - step;
        let fm = builder(&work).eval(p);
        work[i] = orig;
        let dphi = (fp - fm) / (2.0 * step);
        out.push(shape_velocity_2d(dphi, grad));
    }
    out
}

/// Evaluates boundary normal shape velocities `V_n[k]` at boundary point `p` with respect to each
/// parameter in `theta` using central finite differences of a parameterized 3D implicit builder.
pub fn parameterized_shape_velocity_3d<F>(
    builder: F,
    theta: &[f64],
    p: V3,
    grad_eps: f64,
    param_eps: f64,
) -> Vec<f64>
where
    F: Fn(&[f64]) -> Implicit3D,
{
    let base = builder(theta);
    let grad = base.grad(p, grad_eps);
    let h = param_eps.max(1e-9);
    let mut work = theta.to_vec();
    let mut out = Vec::with_capacity(theta.len());
    for i in 0..theta.len() {
        let orig = work[i];
        let step = h * orig.abs().max(1.0);
        work[i] = orig + step;
        let fp = builder(&work).eval(p);
        work[i] = orig - step;
        let fm = builder(&work).eval(p);
        work[i] = orig;
        let dphi = (fp - fm) / (2.0 * step);
        out.push(shape_velocity_3d(dphi, grad));
    }
    out
}

// ============================================================================
// Auxiliary enums for fields & TPMS
// ============================================================================

/// Coordinate domain for [`Implicit2D::BSplineField2D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum BSplineDomain2D {
    /// Cartesian rectangle `[x_min, x_max] x [y_min, y_max]` [m].
    Cartesian {
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    },
    /// Polar sector `[r_min, r_max]` [m] x `[theta_min, theta_max]` [rad].
    Polar {
        r_min: f64,
        r_max: f64,
        theta_min: f64,
        theta_max: f64,
    },
}

/// Radial basis function kernel for [`Implicit2D::RbfField2D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RbfKernel {
    /// Multiquadric $\psi(r) = \sqrt{1 + r^2}$.
    #[default]
    Multiquadric,
    /// Gaussian $\psi(r) = \exp(-r^2)$.
    Gaussian,
    /// Thin-plate spline $\psi(r) = r^2 \ln(r)$ for $r > 0$.
    ThinPlateSpline,
    /// Wendland compactly supported $C^2$ kernel $\psi(r) = (1 - r)_+^4 (4 r + 1)$.
    CompactC2,
}

impl RbfKernel {
    #[inline]
    pub fn eval(self, r: f64) -> f64 {
        match self {
            RbfKernel::Multiquadric => (1.0 + r * r).sqrt(),
            RbfKernel::Gaussian => (-r * r).exp(),
            RbfKernel::ThinPlateSpline => {
                if r <= 1e-15 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            RbfKernel::CompactC2 => {
                if r >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - r;
                    let t2 = t * t;
                    t2 * t2 * (4.0 * r + 1.0)
                }
            }
        }
    }

    /// Analytical radial derivative $\psi'(r)$.
    #[inline]
    pub fn deriv(self, r: f64) -> f64 {
        r * self.deriv_over_r(r)
    }

    /// Singularity-free ratio $\psi'(r) / r$ for analytical spatial gradient
    /// $\nabla_p \psi(\|p - c\| / R) = (\psi'(r) / r) \cdot (p - c) / R^2$.
    #[inline]
    pub fn deriv_over_r(self, r: f64) -> f64 {
        match self {
            RbfKernel::Multiquadric => 1.0 / (1.0 + r * r).sqrt(),
            RbfKernel::Gaussian => -2.0 * (-r * r).exp(),
            RbfKernel::ThinPlateSpline => {
                if r <= 1e-15 {
                    0.0
                } else {
                    2.0 * r.ln() + 1.0
                }
            }
            RbfKernel::CompactC2 => {
                if r >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - r;
                    -20.0 * t * t * t
                }
            }
        }
    }
}

/// Triply Periodic Minimal Surface (TPMS) family for [`Implicit3D::Tpms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TpmsKind {
    /// Gyroid: $\sin X \cos Y + \sin Y \cos Z + \sin Z \cos X = 0$.
    #[default]
    Gyroid,
    /// Schwarz Primitive: $\cos X + \cos Y + \cos Z = 0$.
    SchwarzP,
    /// Schwarz Diamond: $\sin X \sin Y \sin Z + \sin X \cos Y \cos Z + \cos X \sin Y \cos Z + \cos X \cos Y \sin Z = 0$.
    Diamond,
    /// Lidinoid: $\frac{1}{2}(\sin 2X \cos Y \sin Z + \sin 2Y \cos Z \sin X + \sin 2Z \cos X \sin Y) - \frac{1}{2}(\cos 2X \cos 2Y + \cos 2Y \cos 2Z + \cos 2Z \cos 2X) + 0.15 = 0$.
    Lidinoid,
}

fn default_iso() -> f64 {
    0.5
}

// ============================================================================
// 2D Implicit / SDF DAG
// ============================================================================

/// Serde-serializable differentiable 2D Signed Distance Function DAG (`phi < 0` inside, `[m]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Implicit2D {
    /// Solid disk centered at `center` with `radius` [m].
    Circle { center: V2, radius: f64 },
    /// Concentric ring `inner_radius <= ||p - center|| <= outer_radius` [m].
    Annulus {
        center: V2,
        inner_radius: f64,
        outer_radius: f64,
    },
    /// Oriented rectangle centered at `center` with `half_extents` [m] rotated by `angle_rad` [rad].
    OrientedRect {
        center: V2,
        half_extents: V2,
        #[serde(default)]
        angle_rad: f64,
    },
    /// Oriented rounded rectangle with corner fillet `radius` [m].
    RoundedRect {
        center: V2,
        half_extents: V2,
        radius: f64,
        #[serde(default)]
        angle_rad: f64,
    },
    /// 2D capsule (stadium) swept along segment `a..b` with `radius` [m].
    Capsule { a: V2, b: V2, radius: f64 },
    /// Circular arc slot centered at `center` with centerline `radius` [m], angular half-span
    /// `half_angle_rad` [rad] around orientation `angle_rad` [rad], and `half_width` [m].
    ArcSlot {
        center: V2,
        radius: f64,
        half_angle_rad: f64,
        half_width: f64,
        #[serde(default)]
        angle_rad: f64,
    },
    /// Simple closed 2D polygon defined by ordered vertices [m].
    Polygon { vertices: Vec<V2> },
    /// Half-plane `(p - point) · unit(normal) <= 0` (`normal` points outward).
    HalfPlane { point: V2, normal: V2 },
    /// Uniform tensor-product cubic B-spline level-set field on a Cartesian or Polar domain.
    /// Control weights `coeffs` are indexed row-major `i * nv + j` (`0 <= i < nu`, `0 <= j < nv`).
    BSplineField2D {
        domain: BSplineDomain2D,
        nu: usize,
        nv: usize,
        coeffs: Vec<f64>,
    },
    /// Radial Basis Function level-set field `sum_i w_i * kernel(||p - c_i|| / radius) + a0 + ax*x + ay*y`.
    RbfField2D {
        centers: Vec<V2>,
        weights: Vec<f64>,
        radius: f64,
        #[serde(default)]
        kernel: RbfKernel,
        #[serde(default)]
        poly: [f64; 3],
    },
    /// Bilinear density grid iso-contour `iso - rho(p)` (default `iso = 0.5`; negative where `rho > iso`).
    /// `rho` is indexed `i * ny + j` (`0 <= i < nx` along X, `0 <= j < ny` along Y).
    DensityGrid2D {
        origin: V2,
        dx: f64,
        dy: f64,
        nx: usize,
        ny: usize,
        rho: Vec<f64>,
        #[serde(default = "default_iso")]
        iso: f64,
    },

    // ---- Boolean & smooth compositional ops ----
    /// Sharp set union `min(a, b)`.
    Union {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
    },
    /// Sharp set intersection `max(a, b)`.
    Intersect {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
    },
    /// Sharp set difference `a \ b = max(a, -b)`.
    Subtract {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
    },
    /// $C^2$ cubic smooth union `smin_cubic(a, b, k)`.
    SmoothUnion {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
        k: f64,
    },
    /// $C^2$ cubic smooth intersection `smax_cubic(a, b, k)`.
    SmoothIntersect {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
        k: f64,
    },
    /// $C^2$ cubic smooth difference `smax_cubic(a, -b, k)`.
    SmoothSubtract {
        a: Box<Implicit2D>,
        b: Box<Implicit2D>,
        k: f64,
    },
    /// $C^2$ cubic smooth union over a list of shapes.
    SmoothUnionAll { items: Vec<Implicit2D>, k: f64 },

    // ---- Morphological & spatial transforms ----
    /// Dilate (`d > 0`) or erode (`d < 0`): `inner(p) - d`.
    Offset { inner: Box<Implicit2D>, d: f64 },
    /// Hollow shell of wall thickness `thickness` centered on the boundary: `|inner(p)| - thickness/2`.
    Shell {
        inner: Box<Implicit2D>,
        thickness: f64,
    },
    /// Rigid translation by `offset` [m].
    Translate {
        inner: Box<Implicit2D>,
        offset: V2,
    },
    /// Counter-clockwise rigid rotation about the origin by `angle_rad` [rad].
    Rotate {
        inner: Box<Implicit2D>,
        angle_rad: f64,
    },
    /// Uniform positive isotropic scaling by `factor > 0` (exact SDF preservation).
    Scale { inner: Box<Implicit2D>, factor: f64 },
    /// Mirror positive side of line `p · unit(normal) = offset` onto the negative side.
    Mirror {
        inner: Box<Implicit2D>,
        normal: V2,
        #[serde(default)]
        offset: f64,
    },
    /// Rotational periodicity repeating `inner` `n` times around the origin (`theta in [-pi/n, pi/n]`).
    PolarArray { inner: Box<Implicit2D>, n: usize },
    /// Rotational periodicity (`n_sectors`) combined with bilateral mirror across the sector
    /// d-axis (`theta = 0`), folding any point into `[0, pi / n_sectors]`.
    DihedralFold {
        inner: Box<Implicit2D>,
        n_sectors: usize,
    },
}

#[inline]
fn rot2_inv(p: V2, angle_rad: f64) -> V2 {
    if angle_rad == 0.0 {
        return p;
    }
    let (s, c) = angle_rad.sin_cos();
    [c * p[0] + s * p[1], -s * p[0] + c * p[1]]
}

#[inline]
fn sd_box_2d(q: V2, h: V2) -> f64 {
    let dx = q[0].abs() - h[0];
    let dy = q[1].abs() - h[1];
    let ox = dx.max(0.0);
    let oy = dy.max(0.0);
    (ox * ox + oy * oy).sqrt() + dx.max(dy).min(0.0)
}

#[inline]
fn seg_dist2_2d(p: V2, a: V2, b: V2) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let apx = p[0] - a[0];
    let apy = p[1] - a[1];
    let l2 = abx * abx + aby * aby;
    let t = if l2 > 1e-30 {
        ((apx * abx + apy * aby) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = apx - t * abx;
    let dy = apy - t * aby;
    dx * dx + dy * dy
}

/// Uniform cubic B-spline basis values `[B0(t), B1(t), B2(t), B3(t)]` for `t in [0, 1]`.
#[inline]
pub fn cubic_bspline_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let omt = 1.0 - t;
    [
        omt * omt * omt / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ]
}

/// Analytical first derivatives `[B0'(t), B1'(t), B2'(t), B3'(t)]` of uniform cubic B-spline
/// basis functions for `t in [0, 1]`.
#[inline]
pub fn cubic_bspline_derivs(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let omt = 1.0 - t;
    [
        -0.5 * omt * omt,
        0.5 * (3.0 * t2 - 4.0 * t),
        0.5 * (-3.0 * t2 + 2.0 * t + 1.0),
        0.5 * t2,
    ]
}

/// Evaluates a 3D uniform cubic B-spline tensor-product field at normalized coordinates
/// `(u, v, w) in [0, 1]^3`, with control weights indexed `(i * nv + j) * nw + k`.
pub fn eval_bspline_tensor_3d(
    nu: usize,
    nv: usize,
    nw: usize,
    coeffs: &[f64],
    u: f64,
    v: f64,
    w: f64,
) -> f64 {
    if nu == 0 || nv == 0 || nw == 0 || coeffs.len() < nu * nv * nw {
        return f64::INFINITY;
    }
    if nu == 1 && nv == 1 && nw == 1 {
        return coeffs[0];
    }
    let su = u.clamp(0.0, 1.0) * (nu.saturating_sub(1)) as f64;
    let sv = v.clamp(0.0, 1.0) * (nv.saturating_sub(1)) as f64;
    let sw = w.clamp(0.0, 1.0) * (nw.saturating_sub(1)) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let iw = (sw.floor() as isize).min(nw.saturating_sub(2) as isize).max(0);
    let tu = (su - iu as f64).clamp(0.0, 1.0);
    let tv = (sv - iv as f64).clamp(0.0, 1.0);
    let tw = (sw - iw as f64).clamp(0.0, 1.0);
    let wu = cubic_bspline_weights(tu);
    let wv = cubic_bspline_weights(tv);
    let ww = cubic_bspline_weights(tw);
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    let max_w = (nw - 1) as isize;
    let mut val = 0.0;
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        let mut plane = 0.0;
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            let wb = wv[b as usize];
            let base = (ci * nv + cj) * nw;
            let mut line = 0.0;
            for c in 0..4isize {
                let ck = (iw + c - 1).clamp(0, max_w) as usize;
                line += ww[c as usize] * coeffs[base + ck];
            }
            plane += wb * line;
        }
        val += wa * plane;
    }
    val
}

/// Evaluates a 3D uniform cubic B-spline scalar field and its exact analytical spatial gradient
/// `(\phi(p), \nabla\phi(p))` on box `[min, max]` [m].
pub fn eval_bspline_tensor_3d_grad(
    nu: usize,
    nv: usize,
    nw: usize,
    coeffs: &[f64],
    min: V3,
    max: V3,
    p: V3,
) -> (f64, V3) {
    if nu == 0 || nv == 0 || nw == 0 || coeffs.len() < nu * nv * nw {
        return (f64::INFINITY, [0.0, 0.0, 0.0]);
    }
    if nu == 1 && nv == 1 && nw == 1 {
        return (coeffs[0], [0.0, 0.0, 0.0]);
    }
    let lx = (max[0] - min[0]).max(1e-30);
    let ly = (max[1] - min[1]).max(1e-30);
    let lz = (max[2] - min[2]).max(1e-30);
    let u_raw = (p[0] - min[0]) / lx;
    let v_raw = (p[1] - min[1]) / ly;
    let w_raw = (p[2] - min[2]) / lz;
    let su = u_raw.clamp(0.0, 1.0) * (nu.saturating_sub(1)) as f64;
    let sv = v_raw.clamp(0.0, 1.0) * (nv.saturating_sub(1)) as f64;
    let sw = w_raw.clamp(0.0, 1.0) * (nw.saturating_sub(1)) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let iw = (sw.floor() as isize).min(nw.saturating_sub(2) as isize).max(0);
    let tu = (su - iu as f64).clamp(0.0, 1.0);
    let tv = (sv - iv as f64).clamp(0.0, 1.0);
    let tw = (sw - iw as f64).clamp(0.0, 1.0);
    let wu = cubic_bspline_weights(tu);
    let wv = cubic_bspline_weights(tv);
    let ww = cubic_bspline_weights(tw);
    let du = cubic_bspline_derivs(tu);
    let dv = cubic_bspline_derivs(tv);
    let dw = cubic_bspline_derivs(tw);
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    let max_w = (nw - 1) as isize;

    let mut val = 0.0;
    let mut g_u = 0.0;
    let mut g_v = 0.0;
    let mut g_w = 0.0;
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        let dwa = du[a as usize];
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            let wb = wv[b as usize];
            let dwb = dv[b as usize];
            let base = (ci * nv + cj) * nw;
            let mut line_val = 0.0;
            let mut line_dw = 0.0;
            for c in 0..4isize {
                let ck = (iw + c - 1).clamp(0, max_w) as usize;
                let coeff = coeffs[base + ck];
                line_val += ww[c as usize] * coeff;
                line_dw += dw[c as usize] * coeff;
            }
            val += wa * wb * line_val;
            g_u += dwa * wb * line_val;
            g_v += wa * dwb * line_val;
            g_w += wa * wb * line_dw;
        }
    }

    let scale_x = if nu > 1 && (0.0..=1.0).contains(&u_raw) {
        (nu - 1) as f64 / lx
    } else {
        0.0
    };
    let scale_y = if nv > 1 && (0.0..=1.0).contains(&v_raw) {
        (nv - 1) as f64 / ly
    } else {
        0.0
    };
    let scale_z = if nw > 1 && (0.0..=1.0).contains(&w_raw) {
        (nw - 1) as f64 / lz
    } else {
        0.0
    };
    (val, [g_u * scale_x, g_v * scale_y, g_w * scale_z])
}

/// Returns the sparse non-zero control-point sensitivities `(flat_idx, dphi / d(coeffs[flat_idx]))`
/// of a 3D uniform cubic B-spline scalar field at `p` on `[min, max]` [m] (up to 64 active basis
/// functions, deduplicated when boundary control indices clamp).
pub fn bspline_tensor_3d_sensitivities(
    nu: usize,
    nv: usize,
    nw: usize,
    min: V3,
    max: V3,
    p: V3,
) -> Vec<(usize, f64)> {
    if nu == 0 || nv == 0 || nw == 0 {
        return Vec::new();
    }
    if nu == 1 && nv == 1 && nw == 1 {
        return vec![(0, 1.0)];
    }
    let lx = (max[0] - min[0]).max(1e-30);
    let ly = (max[1] - min[1]).max(1e-30);
    let lz = (max[2] - min[2]).max(1e-30);
    let su = ((p[0] - min[0]) / lx).clamp(0.0, 1.0) * (nu.saturating_sub(1)) as f64;
    let sv = ((p[1] - min[1]) / ly).clamp(0.0, 1.0) * (nv.saturating_sub(1)) as f64;
    let sw = ((p[2] - min[2]) / lz).clamp(0.0, 1.0) * (nw.saturating_sub(1)) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let iw = (sw.floor() as isize).min(nw.saturating_sub(2) as isize).max(0);
    let wu = cubic_bspline_weights((su - iu as f64).clamp(0.0, 1.0));
    let wv = cubic_bspline_weights((sv - iv as f64).clamp(0.0, 1.0));
    let ww = cubic_bspline_weights((sw - iw as f64).clamp(0.0, 1.0));
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    let max_w = (nw - 1) as isize;

    let mut acc: Vec<(usize, f64)> = Vec::with_capacity(64);
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            let wab = wa * wv[b as usize];
            let base = (ci * nv + cj) * nw;
            for c in 0..4isize {
                let ck = (iw + c - 1).clamp(0, max_w) as usize;
                let w_tot = wab * ww[c as usize];
                if w_tot == 0.0 {
                    continue;
                }
                let idx = base + ck;
                if let Some(entry) = acc.iter_mut().find(|e| e.0 == idx) {
                    entry.1 += w_tot;
                } else {
                    acc.push((idx, w_tot));
                }
            }
        }
    }
    acc.sort_unstable_by_key(|e| e.0);
    acc
}

/// Evaluates a 3D Radial Basis Function scalar field and its exact analytical spatial gradient
/// `(\phi(p), \nabla\phi(p))`:
/// $$\phi(\mathbf{p}) = \sum_k w_k\,\psi(\|\mathbf{p} - \mathbf{c}_k\| / R) + a_0 + a_x x + a_y y + a_z z.$$
pub fn eval_rbf_3d_grad(
    centers: &[V3],
    weights: &[f64],
    radius: f64,
    kernel: RbfKernel,
    poly: [f64; 4],
    p: V3,
) -> (f64, V3) {
    let inv_r = 1.0 / radius.abs().max(1e-12);
    let inv_r2 = inv_r * inv_r;
    let mut val = poly[0] + poly[1] * p[0] + poly[2] * p[1] + poly[3] * p[2];
    let mut grad = [poly[1], poly[2], poly[3]];
    for (c, &w) in centers.iter().zip(weights.iter()) {
        let dx = p[0] - c[0];
        let dy = p[1] - c[1];
        let dz = p[2] - c[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt() * inv_r;
        val += w * kernel.eval(r);
        let fac = w * kernel.deriv_over_r(r) * inv_r2;
        grad[0] += fac * dx;
        grad[1] += fac * dy;
        grad[2] += fac * dz;
    }
    (val, grad)
}

/// Evaluates the exact weight sensitivities `dphi / d(w_k) = kernel(||p - c_k|| / radius)`
/// of a 3D RBF field at point `p` [m].
pub fn rbf_3d_weight_sensitivities(
    centers: &[V3],
    radius: f64,
    kernel: RbfKernel,
    p: V3,
) -> Vec<f64> {
    let inv_r = 1.0 / radius.abs().max(1e-12);
    centers
        .iter()
        .map(|c| {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt() * inv_r;
            kernel.eval(r)
        })
        .collect()
}

/// Evaluates a 2D uniform cubic B-spline tensor-product field at normalized coordinates `(u, v) in [0, 1]^2`.
pub fn eval_bspline_tensor_2d(nu: usize, nv: usize, coeffs: &[f64], u: f64, v: f64) -> f64 {
    if nu == 0 || nv == 0 || coeffs.len() < nu * nv {
        return f64::INFINITY;
    }
    if nu == 1 && nv == 1 {
        return coeffs[0];
    }
    let su = u.clamp(0.0, 1.0) * (nu.saturating_sub(1)) as f64;
    let sv = v.clamp(0.0, 1.0) * (nv.saturating_sub(1)) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let tu = (su - iu as f64).clamp(0.0, 1.0);
    let tv = (sv - iv as f64).clamp(0.0, 1.0);
    let wu = cubic_bspline_weights(tu);
    let wv = cubic_bspline_weights(tv);
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    let mut val = 0.0;
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        let mut row = 0.0;
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            row += wv[b as usize] * coeffs[ci * nv + cj];
        }
        val += wa * row;
    }
    val
}

impl Implicit2D {
    /// Evaluates the signed distance $\phi(p)$ [m] (`< 0` inside, `= 0` boundary, `> 0` outside).
    pub fn eval(&self, p: V2) -> f64 {
        match self {
            Implicit2D::Circle { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                (dx * dx + dy * dy).sqrt() - radius
            }
            Implicit2D::Annulus {
                center,
                inner_radius,
                outer_radius,
            } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let r = (dx * dx + dy * dy).sqrt();
                let (ri, ro) = if inner_radius <= outer_radius {
                    (*inner_radius, *outer_radius)
                } else {
                    (*outer_radius, *inner_radius)
                };
                (r - ro).max(ri - r)
            }
            Implicit2D::OrientedRect {
                center,
                half_extents,
                angle_rad,
            } => {
                let q = rot2_inv([p[0] - center[0], p[1] - center[1]], *angle_rad);
                sd_box_2d(q, *half_extents)
            }
            Implicit2D::RoundedRect {
                center,
                half_extents,
                radius,
                angle_rad,
            } => {
                let q = rot2_inv([p[0] - center[0], p[1] - center[1]], *angle_rad);
                let r = radius.clamp(0.0, half_extents[0].min(half_extents[1]).max(0.0));
                sd_box_2d(q, [half_extents[0] - r, half_extents[1] - r]) - r
            }
            Implicit2D::Capsule { a, b, radius } => seg_dist2_2d(p, *a, *b).sqrt() - radius,
            Implicit2D::ArcSlot {
                center,
                radius,
                half_angle_rad,
                half_width,
                angle_rad,
            } => {
                let q0 = rot2_inv([p[0] - center[0], p[1] - center[1]], *angle_rad);
                let q = [q0[0], q0[1].abs()];
                let alpha = half_angle_rad.clamp(0.0, PI);
                if alpha <= 1e-12 {
                    let ex = q[0] - *radius;
                    let ey = q[1];
                    return (ex * ex + ey * ey).sqrt() - half_width;
                }
                let (sa, ca) = alpha.sin_cos();
                let dist = if q[0] * sa >= q[1] * ca {
                    ((q[0] * q[0] + q[1] * q[1]).sqrt() - *radius).abs()
                } else {
                    let ex = q[0] - radius * ca;
                    let ey = q[1] - radius * sa;
                    (ex * ex + ey * ey).sqrt()
                };
                dist - half_width
            }
            Implicit2D::Polygon { vertices } => {
                let n = vertices.len();
                if n < 3 {
                    return f64::INFINITY;
                }
                let mut d2 = f64::INFINITY;
                let mut inside = false;
                for i in 0..n {
                    let a = vertices[i];
                    let b = vertices[(i + 1) % n];
                    d2 = d2.min(seg_dist2_2d(p, a, b));
                    if (a[1] > p[1]) != (b[1] > p[1])
                        && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
                    {
                        inside = !inside;
                    }
                }
                if inside { -d2.sqrt() } else { d2.sqrt() }
            }
            Implicit2D::HalfPlane { point, normal } => {
                let len = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                if len < 1e-30 {
                    return 0.0;
                }
                ((p[0] - point[0]) * normal[0] + (p[1] - point[1]) * normal[1]) / len
            }
            Implicit2D::BSplineField2D {
                domain,
                nu,
                nv,
                coeffs,
            } => {
                let (u, v) = match *domain {
                    BSplineDomain2D::Cartesian {
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                    } => {
                        let dx = (x_max - x_min).max(1e-30);
                        let dy = (y_max - y_min).max(1e-30);
                        ((p[0] - x_min) / dx, (p[1] - y_min) / dy)
                    }
                    BSplineDomain2D::Polar {
                        r_min,
                        r_max,
                        theta_min,
                        theta_max,
                    } => {
                        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                        let theta = p[1].atan2(p[0]);
                        let dr = (r_max - r_min).max(1e-30);
                        let dt = (theta_max - theta_min).max(1e-30);
                        ((r - r_min) / dr, (theta - theta_min) / dt)
                    }
                };
                eval_bspline_tensor_2d(*nu, *nv, coeffs, u, v)
            }
            Implicit2D::RbfField2D {
                centers,
                weights,
                radius,
                kernel,
                poly,
            } => {
                let inv_r = 1.0 / radius.abs().max(1e-12);
                let mut sum = poly[0] + poly[1] * p[0] + poly[2] * p[1];
                for (c, &w) in centers.iter().zip(weights.iter()) {
                    let dx = p[0] - c[0];
                    let dy = p[1] - c[1];
                    let r = (dx * dx + dy * dy).sqrt() * inv_r;
                    sum += w * kernel.eval(r);
                }
                sum
            }
            Implicit2D::DensityGrid2D {
                origin,
                dx,
                dy,
                nx,
                ny,
                rho,
                iso,
            } => {
                if *nx < 2 || *ny < 2 || rho.len() < nx * ny || *dx <= 0.0 || *dy <= 0.0 {
                    return f64::INFINITY;
                }
                let max_x = origin[0] + (*nx - 1) as f64 * dx;
                let max_y = origin[1] + (*ny - 1) as f64 * dy;
                let box_sdf = sd_box_2d(
                    [p[0] - 0.5 * (origin[0] + max_x), p[1] - 0.5 * (origin[1] + max_y)],
                    [0.5 * (max_x - origin[0]), 0.5 * (max_y - origin[1])],
                );

                let fx = ((p[0] - origin[0]) / dx).clamp(0.0, (*nx - 1) as f64);
                let fy = ((p[1] - origin[1]) / dy).clamp(0.0, (*ny - 1) as f64);
                let ix = (fx.floor() as usize).min(nx - 2);
                let iy = (fy.floor() as usize).min(ny - 2);
                let tx = fx - ix as f64;
                let ty = fy - iy as f64;

                let r00 = rho[ix * ny + iy];
                let r10 = rho[(ix + 1) * ny + iy];
                let r01 = rho[ix * ny + iy + 1];
                let r11 = rho[(ix + 1) * ny + iy + 1];
                let r0 = r00 + tx * (r10 - r00);
                let r1 = r01 + tx * (r11 - r01);
                let r_val = r0 + ty * (r1 - r0);
                let val = iso - r_val;
                if box_sdf > 0.0 {
                    val.max(0.0) + box_sdf
                } else {
                    val.max(box_sdf)
                }
            }
            Implicit2D::Union { a, b } => a.eval(p).min(b.eval(p)),
            Implicit2D::Intersect { a, b } => a.eval(p).max(b.eval(p)),
            Implicit2D::Subtract { a, b } => a.eval(p).max(-b.eval(p)),
            Implicit2D::SmoothUnion { a, b, k } => smin_cubic(a.eval(p), b.eval(p), *k),
            Implicit2D::SmoothIntersect { a, b, k } => smax_cubic(a.eval(p), b.eval(p), *k),
            Implicit2D::SmoothSubtract { a, b, k } => smax_cubic(a.eval(p), -b.eval(p), *k),
            Implicit2D::SmoothUnionAll { items, k } => {
                smin_lse_iter(items.iter().map(|item| item.eval(p)), *k)
            }
            Implicit2D::Offset { inner, d } => inner.eval(p) - d,
            Implicit2D::Shell { inner, thickness } => inner.eval(p).abs() - 0.5 * thickness.abs(),
            Implicit2D::Translate { inner, offset } => {
                inner.eval([p[0] - offset[0], p[1] - offset[1]])
            }
            Implicit2D::Rotate { inner, angle_rad } => inner.eval(rot2_inv(p, *angle_rad)),
            Implicit2D::Scale { inner, factor } => {
                let s = factor.abs().max(1e-12);
                inner.eval([p[0] / s, p[1] / s]) * s
            }
            Implicit2D::Mirror {
                inner,
                normal,
                offset,
            } => {
                let len = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                if len < 1e-30 {
                    return inner.eval(p);
                }
                let nx = normal[0] / len;
                let ny = normal[1] / len;
                let d = p[0] * nx + p[1] * ny - offset;
                let q = if d < 0.0 {
                    [p[0] - 2.0 * d * nx, p[1] - 2.0 * d * ny]
                } else {
                    p
                };
                inner.eval(q)
            }
            Implicit2D::PolarArray { inner, n } => {
                let count = (*n).max(1) as f64;
                let sector = TAU / count;
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = p[1].atan2(p[0]);
                let folded = (theta + 0.5 * sector).rem_euclid(sector) - 0.5 * sector;
                let (s, c) = folded.sin_cos();
                inner.eval([r * c, r * s])
            }
            Implicit2D::DihedralFold { inner, n_sectors } => {
                let count = (*n_sectors).max(1) as f64;
                let sector = TAU / count;
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = p[1].atan2(p[0]);
                let sec = (theta + 0.5 * sector).rem_euclid(sector) - 0.5 * sector;
                let folded = sec.abs();
                let (s, c) = folded.sin_cos();
                inner.eval([r * c, r * s])
            }
        }
    }

    /// Central finite-difference gradient $\nabla\phi(p)$ with step `eps` [m].
    #[inline]
    pub fn grad(&self, p: V2, eps: f64) -> V2 {
        let h = eps.abs().max(1e-12);
        let inv = 0.5 / h;
        [
            (self.eval([p[0] + h, p[1]]) - self.eval([p[0] - h, p[1]])) * inv,
            (self.eval([p[0], p[1] + h]) - self.eval([p[0], p[1] - h])) * inv,
        ]
    }

    /// Outward unit normal $\hat{\mathbf{n}} = \nabla\phi / \|\nabla\phi\|$.
    #[inline]
    pub fn unit_normal(&self, p: V2, eps: f64) -> V2 {
        let g = self.grad(p, eps);
        let len = (g[0] * g[0] + g[1] * g[1]).sqrt();
        if len < 1e-30 {
            [1.0, 0.0]
        } else {
            [g[0] / len, g[1] / len]
        }
    }

    /// Signed 2D boundary curvature $\kappa = \nabla \cdot (\nabla\phi / \|\nabla\phi\|)$ [1/m].
    ///
    /// Positive for convex solid boundaries (e.g. $+1/R$ on a circle of radius $R$); negative for
    /// concave cutouts (e.g. $-1/R$ on a circular hole).
    pub fn curvature_2d(&self, p: V2, eps: f64) -> f64 {
        let h = eps.abs().max(1e-9);
        let f0 = self.eval(p);
        let fxp = self.eval([p[0] + h, p[1]]);
        let fxm = self.eval([p[0] - h, p[1]]);
        let fyp = self.eval([p[0], p[1] + h]);
        let fym = self.eval([p[0], p[1] - h]);
        let fpp = self.eval([p[0] + h, p[1] + h]);
        let fpm = self.eval([p[0] + h, p[1] - h]);
        let fmp = self.eval([p[0] - h, p[1] + h]);
        let fmm = self.eval([p[0] - h, p[1] - h]);

        let fx = (fxp - fxm) / (2.0 * h);
        let fy = (fyp - fym) / (2.0 * h);
        let fxx = (fxp - 2.0 * f0 + fxm) / (h * h);
        let fyy = (fyp - 2.0 * f0 + fym) / (h * h);
        let fxy = (fpp - fpm - fmp + fmm) / (4.0 * h * h);

        let g2 = fx * fx + fy * fy;
        let denom = g2 * g2.sqrt();
        if denom < 1e-24 {
            0.0
        } else {
            (fxx * fy * fy - 2.0 * fx * fy * fxy + fyy * fx * fx) / denom
        }
    }

    /// Projects `p` onto the `iso` level-set using up to `iters` damped Newton steps,
    /// clamping total displacement to `max_shift`.
    pub fn project_to_iso(&self, p: V2, iso: f64, eps: f64, iters: usize, max_shift: f64) -> V2 {
        let mut x = p;
        for _ in 0..iters {
            let f = self.eval(x) - iso;
            if f.abs() < 1e-12 {
                break;
            }
            let g = self.grad(x, eps);
            let g2 = g[0] * g[0] + g[1] * g[1];
            if g2 < 1e-24 {
                break;
            }
            let cand = [x[0] - f * g[0] / g2, x[1] - f * g[1] / g2];
            let dx = cand[0] - p[0];
            let dy = cand[1] - p[1];
            let shift = (dx * dx + dy * dy).sqrt();
            if shift > max_shift && shift > 1e-30 {
                let s = max_shift / shift;
                x = [p[0] + dx * s, p[1] + dy * s];
                break;
            }
            x = cand;
        }
        x
    }

    /// Convenience constructor for sharp union.
    pub fn union(self, other: Self) -> Self {
        Implicit2D::Union {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for sharp intersection.
    pub fn intersect(self, other: Self) -> Self {
        Implicit2D::Intersect {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for sharp subtraction (`self \ other`).
    pub fn subtract(self, other: Self) -> Self {
        Implicit2D::Subtract {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth union.
    pub fn smooth_union(self, other: Self, k: f64) -> Self {
        Implicit2D::SmoothUnion {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth intersection.
    pub fn smooth_intersect(self, other: Self, k: f64) -> Self {
        Implicit2D::SmoothIntersect {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth subtraction.
    pub fn smooth_subtract(self, other: Self, k: f64) -> Self {
        Implicit2D::SmoothSubtract {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }
}

// ============================================================================
// 3D Exact Triangle-Surface SDF BVH Cache (Angle-Weighted Pseudonormals)
// ============================================================================

#[derive(Clone, Copy)]
struct TriSdfPrim {
    a: V3,
    b: V3,
    c: V3,
    face_normal: V3,
    /// Angle-weighted outward unit pseudonormals at vertices `(a, b, c)`.
    vert_normals: [V3; 3],
    /// Outward unit pseudonormals along edges `(AB, BC, CA)`.
    edge_normals: [V3; 3],
    centroid: V3,
    bmin: V3,
    bmax: V3,
}

struct TriSdfBvhNode {
    bmin: V3,
    bmax: V3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct TriSdfBvh {
    prims: Vec<TriSdfPrim>,
    nodes: Vec<TriSdfBvhNode>,
}

#[inline]
fn cross3_v(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3_v(a: V3, fallback: V3) -> V3 {
    let l = norm3(a);
    if l.is_finite() && l > 1e-24 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}

impl TriSdfBvh {
    /// Builds an AABB BVH with Bærentzen & Aanæs (2005) angle-weighted vertex and edge
    /// pseudonormals for exact signed distance evaluation on a closed triangle mesh.
    fn build(verts: &[V3], tris: &[[u32; 3]]) -> Self {
        if verts.is_empty() || tris.is_empty() {
            return Self {
                prims: Vec::new(),
                nodes: Vec::new(),
            };
        }

        // Detect global orientation via signed volume; flip face normals if closed mesh is inward.
        let mut vol6 = 0.0;
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                continue;
            }
            vol6 += dot3(verts[i0], cross3_v(verts[i1], verts[i2]));
        }
        let orient_sign = if vol6 < -1e-24 { -1.0 } else { 1.0 };

        let mut face_normals: Vec<Option<V3>> = Vec::with_capacity(tris.len());
        let mut vert_accum = vec![[0.0; 3]; verts.len()];
        let mut edge_accum: HashMap<(u32, u32), V3> = HashMap::with_capacity(tris.len() * 3 / 2);

        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                face_normals.push(None);
                continue;
            }
            let a = verts[i0];
            let b = verts[i1];
            let c = verts[i2];
            let ab = sub3(b, a);
            let ac = sub3(c, a);
            let cr = cross3_v(ab, ac);
            let l = norm3(cr);
            if !l.is_finite() || l <= 1e-24 {
                face_normals.push(None);
                continue;
            }
            let fn_u = [
                orient_sign * cr[0] / l,
                orient_sign * cr[1] / l,
                orient_sign * cr[2] / l,
            ];
            face_normals.push(Some(fn_u));

            // Angle-weighted vertex pseudonormals (Bærentzen & Aanæs 2005).
            let bc = sub3(c, b);
            let ca = sub3(a, c);
            let u_ab = normalize3_v(ab, [1.0, 0.0, 0.0]);
            let u_ac = normalize3_v(ac, [0.0, 1.0, 0.0]);
            let u_bc = normalize3_v(bc, [0.0, 1.0, 0.0]);
            let u_ba = [-u_ab[0], -u_ab[1], -u_ab[2]];
            let u_ca = normalize3_v(ca, [0.0, 0.0, 1.0]);
            let u_cb = [-u_bc[0], -u_bc[1], -u_bc[2]];

            let ang0 = dot3(u_ab, u_ac).clamp(-1.0, 1.0).acos();
            let ang1 = dot3(u_bc, u_ba).clamp(-1.0, 1.0).acos();
            let ang2 = dot3(u_ca, u_cb).clamp(-1.0, 1.0).acos();

            for &(vi, ang) in &[(i0, ang0), (i1, ang1), (i2, ang2)] {
                vert_accum[vi][0] += ang * fn_u[0];
                vert_accum[vi][1] += ang * fn_u[1];
                vert_accum[vi][2] += ang * fn_u[2];
            }

            // Edge pseudonormals (equal-weight sum of adjacent face unit normals).
            for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let key = (u.min(v), u.max(v));
                let entry = edge_accum.entry(key).or_insert([0.0; 3]);
                entry[0] += fn_u[0];
                entry[1] += fn_u[1];
                entry[2] += fn_u[2];
            }
        }

        let vert_unit: Vec<V3> = vert_accum
            .into_iter()
            .map(|n| normalize3_v(n, [0.0, 0.0, 1.0]))
            .collect();
        let edge_unit: HashMap<(u32, u32), V3> = edge_accum
            .into_iter()
            .map(|(k, n)| (k, normalize3_v(n, [0.0, 0.0, 1.0])))
            .collect();

        let mut prims = Vec::with_capacity(tris.len());
        for (ti, t) in tris.iter().enumerate() {
            let Some(fn_u) = face_normals[ti] else {
                continue;
            };
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let a = verts[i0];
            let b = verts[i1];
            let c = verts[i2];
            let bmin = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let bmax = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let e_ab = (t[0].min(t[1]), t[0].max(t[1]));
            let e_bc = (t[1].min(t[2]), t[1].max(t[2]));
            let e_ca = (t[2].min(t[0]), t[2].max(t[0]));
            prims.push(TriSdfPrim {
                a,
                b,
                c,
                face_normal: fn_u,
                vert_normals: [vert_unit[i0], vert_unit[i1], vert_unit[i2]],
                edge_normals: [
                    edge_unit.get(&e_ab).copied().unwrap_or(fn_u),
                    edge_unit.get(&e_bc).copied().unwrap_or(fn_u),
                    edge_unit.get(&e_ca).copied().unwrap_or(fn_u),
                ],
                centroid,
                bmin,
                bmax,
            });
        }

        let n = prims.len();
        let mut nodes = Vec::with_capacity((2 * n).max(1));
        if n > 0 {
            Self::build_node(&mut prims, &mut nodes, 0, n);
        }
        Self { prims, nodes }
    }

    fn build_node(
        prims: &mut [TriSdfPrim],
        nodes: &mut Vec<TriSdfBvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for p in &prims[start..end] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p.bmin[k]);
                bmax[k] = bmax[k].max(p.bmax[k]);
                cmin[k] = cmin[k].min(p.centroid[k]);
                cmax[k] = cmax[k].max(p.centroid[k]);
            }
        }
        let count = end - start;
        let idx = nodes.len() as u32;
        if count <= 4 {
            nodes.push(TriSdfBvhNode {
                bmin,
                bmax,
                left: 0,
                right: 0,
                start: start as u32,
                count: count as u32,
            });
            return idx;
        }
        let ex = cmax[0] - cmin[0];
        let ey = cmax[1] - cmin[1];
        let ez = cmax[2] - cmin[2];
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        prims[start..end].select_nth_unstable_by(mid - start, |u, v| {
            u.centroid[axis].total_cmp(&v.centroid[axis])
        });
        nodes.push(TriSdfBvhNode {
            bmin,
            bmax,
            left: 0,
            right: 0,
            start: 0,
            count: 0,
        });
        let left = Self::build_node(prims, nodes, start, mid);
        let right = Self::build_node(prims, nodes, mid, end);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    #[inline]
    fn aabb_dist2(p: V3, bmin: V3, bmax: V3) -> f64 {
        let mut d2 = 0.0;
        for k in 0..3 {
            let v = if p[k] < bmin[k] {
                bmin[k] - p[k]
            } else if p[k] > bmax[k] {
                p[k] - bmax[k]
            } else {
                0.0
            };
            d2 += v * v;
        }
        d2
    }

    /// Exact Voronoi closest-point query returning `(dist2, closest_point, feature_pseudonormal)`.
    #[inline]
    fn closest_on_prim(p: V3, prim: &TriSdfPrim) -> (f64, V3, V3) {
        let a = prim.a;
        let b = prim.b;
        let c = prim.c;
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let ap = sub3(p, a);
        let d1 = dot3(ab, ap);
        let d2 = dot3(ac, ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return (dot3(ap, ap), a, prim.vert_normals[0]);
        }

        let bp = sub3(p, b);
        let d3 = dot3(ab, bp);
        let d4 = dot3(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            return (dot3(bp, bp), b, prim.vert_normals[1]);
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let denom = d1 - d3;
            let v = if denom.abs() > 1e-30 { d1 / denom } else { 0.0 };
            let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
            let d = sub3(p, q);
            return (dot3(d, d), q, prim.edge_normals[0]);
        }

        let cp = sub3(p, c);
        let d5 = dot3(ab, cp);
        let d6 = dot3(ac, cp);
        if d6 >= 0.0 && d5 <= d6 {
            return (dot3(cp, cp), c, prim.vert_normals[2]);
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let denom = d2 - d6;
            let w = if denom.abs() > 1e-30 { d2 / denom } else { 0.0 };
            let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
            let d = sub3(p, q);
            return (dot3(d, d), q, prim.edge_normals[2]);
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let denom = (d4 - d3) + (d5 - d6);
            let w = if denom.abs() > 1e-30 {
                (d4 - d3) / denom
            } else {
                0.0
            };
            let bc = sub3(c, b);
            let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
            let d = sub3(p, q);
            return (dot3(d, d), q, prim.edge_normals[1]);
        }

        let sum = va + vb + vc;
        let denom = if sum.abs() > 1e-30 { 1.0 / sum } else { 0.0 };
        let v = vb * denom;
        let w = vc * denom;
        let q = [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ];
        let d = sub3(p, q);
        (dot3(d, d), q, prim.face_normal)
    }

    /// Evaluates exact signed distance `phi(p)` [m] and outward unit gradient `grad_phi(p)`
    /// using AABB BVH traversal and angle-weighted pseudonormal sign testing.
    fn eval_and_grad(&self, p: V3) -> (f64, V3) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, [0.0, 0.0, 1.0]);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_q = [0.0; 3];
        let mut best_n = [0.0, 0.0, 1.0];
        let mut stack = [(0u32, Self::aabb_dist2(p, self.nodes[0].bmin, self.nodes[0].bmax)); 96];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (ni, nd2) = stack[sp];
            if nd2 >= best_d2 {
                continue;
            }
            let node = &self.nodes[ni as usize];
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for prim in &self.prims[s..e] {
                    let (d2, q, n) = Self::closest_on_prim(p, prim);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_q = q;
                        best_n = n;
                    }
                }
            } else {
                let dl = Self::aabb_dist2(
                    p,
                    self.nodes[node.left as usize].bmin,
                    self.nodes[node.left as usize].bmax,
                );
                let dr = Self::aabb_dist2(
                    p,
                    self.nodes[node.right as usize].bmin,
                    self.nodes[node.right as usize].bmax,
                );
                if dl <= dr {
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (node.right, dr);
                        sp += 1;
                    }
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (node.left, dl);
                        sp += 1;
                    }
                } else {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (node.left, dl);
                        sp += 1;
                    }
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (node.right, dr);
                        sp += 1;
                    }
                }
            }
        }

        if !best_d2.is_finite() {
            return (f64::INFINITY, [0.0, 0.0, 1.0]);
        }
        let dist = best_d2.sqrt();
        let r = sub3(p, best_q);
        let inside = dot3(r, best_n) < 0.0;
        let phi = if inside { -dist } else { dist };
        let grad = if dist > 1e-12 {
            let s = if inside { -1.0 / dist } else { 1.0 / dist };
            [r[0] * s, r[1] * s, r[2] * s]
        } else {
            best_n
        };
        (phi, grad)
    }
}

/// Lazily initialized, `Clone`/`Send`/`Sync`-safe BVH cache for [`Implicit3D::TriSurfaceSdf`].
///
/// Skipped during serde serialization (`#[serde(skip)]`) and transparently rebuilt on first
/// evaluation after deserialization.
#[derive(Clone, Default)]
pub struct TriSdfCache(Arc<OnceLock<TriSdfBvh>>);

impl TriSdfCache {
    fn get_or_build(&self, verts: &[V3], tris: &[[u32; 3]]) -> &TriSdfBvh {
        self.0.get_or_init(|| TriSdfBvh::build(verts, tris))
    }

    fn prebuilt(verts: &[V3], tris: &[[u32; 3]]) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(TriSdfBvh::build(verts, tris));
        Self(Arc::new(cell))
    }
}

impl fmt::Debug for TriSdfCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TriSdfCache")
            .field("initialized", &self.0.get().is_some())
            .finish()
    }
}

impl PartialEq for TriSdfCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

// ============================================================================
// 3D Implicit / SDF DAG
// ============================================================================

/// Serde-serializable differentiable 3D Signed Distance Function DAG (`phi < 0` inside, `[m]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Implicit3D {
    /// Axis-aligned box centered at `center` with `half_extents` [m].
    Box { center: V3, half_extents: V3 },
    /// Axis-aligned rounded box with edge/corner fillet `radius` [m].
    RoundedBox {
        center: V3,
        half_extents: V3,
        radius: f64,
    },
    /// Sphere centered at `center` with `radius` [m].
    Sphere { center: V3, radius: f64 },
    /// Capped circular cylinder along segment `a..b` with `radius` [m].
    Cylinder { a: V3, b: V3, radius: f64 },
    /// 3D capsule along segment `a..b` with `radius` [m].
    Capsule3D { a: V3, b: V3, radius: f64 },
    /// Capped circular frustum/cone along `a..b` with end radii `ra`, `rb` [m].
    Cone {
        a: V3,
        b: V3,
        ra: f64,
        rb: f64,
    },
    /// Torus centered at `center` with symmetry `axis`, `major_radius`, and `minor_radius` [m].
    Torus {
        center: V3,
        axis: V3,
        major_radius: f64,
        minor_radius: f64,
    },
    /// Extrusion of a 2D implicit profile along Z over `[z0, z1]` [m].
    ExtrudeZ {
        profile: Box<Implicit2D>,
        z0: f64,
        z1: f64,
    },
    /// Axisymmetric revolution of a 2D `(r, y)` profile around the Y axis (`r = hypot(x, z) - offset_r`).
    RevolveY {
        profile: Box<Implicit2D>,
        #[serde(default)]
        offset_r: f64,
    },
    /// Axisymmetric revolution of a 2D `(r, z)` profile around the Z axis (`r = hypot(x, y) - offset_r`).
    RevolveZ {
        profile: Box<Implicit2D>,
        #[serde(default)]
        offset_r: f64,
    },
    /// Sheet-type Triply Periodic Minimal Surface (TPMS) lattice with optional spatial thickness
    /// grading `t(p) = max(thickness + c0*x + c1*y + c2*z + c3*x^2 + c4*y^2 + c5*z^2 + c6*r, 1e-6)`.
    Tpms {
        #[serde(rename = "tpms_kind")]
        kind: TpmsKind,
        cell_size: [f64; 3],
        thickness: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grade_coeffs: Option<Vec<f64>>,
    },
    /// Trilinear density grid iso-contour `iso - rho(p)` (default `iso = 0.5`; negative where `rho > iso`).
    /// `rho` is indexed `(i * ny + j) * nz + k`.
    DensityGrid3D {
        origin: V3,
        dx: f64,
        dy: f64,
        dz: f64,
        nx: usize,
        ny: usize,
        nz: usize,
        rho: Vec<f64>,
        #[serde(default = "default_iso")]
        iso: f64,
    },
    /// Mode B tensor-product uniform cubic B-spline level-set field on 3D Cartesian box `[min, max]` [m].
    /// Control weights `coeffs` are indexed `(i * nv + j) * nw + k` (`0 <= i < nu`, `0 <= j < nv`, `0 <= k < nw`).
    BSplineField3D {
        min: V3,
        max: V3,
        nu: usize,
        nv: usize,
        nw: usize,
        coeffs: Vec<f64>,
    },
    /// Mode B 3D Radial Basis Function level-set field:
    /// `sum_k w_k * kernel(||p - c_k|| / radius) + poly[0] + poly[1]*x + poly[2]*y + poly[3]*z`.
    RbfField3D {
        centers: Vec<V3>,
        weights: Vec<f64>,
        radius: f64,
        #[serde(default)]
        kernel: RbfKernel,
        #[serde(default)]
        poly: [f64; 4],
    },
    /// Exact BVH-accelerated signed distance field to a closed 3D triangle mesh using angle-weighted
    /// vertex and edge pseudonormals (Bærentzen & Aanæs 2005), eliminating coarse voxel blurring
    /// when wrapping CAD meshes into [`Implicit3D`].
    TriSurfaceSdf {
        verts: Vec<V3>,
        tris: Vec<[u32; 3]>,
        #[serde(skip)]
        cache: TriSdfCache,
    },

    // ---- Boolean & smooth compositional ops ----
    /// Sharp set union `min(a, b)`.
    Union {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
    },
    /// Sharp set intersection `max(a, b)`.
    Intersect {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
    },
    /// Sharp set difference `a \ b = max(a, -b)`.
    Subtract {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
    },
    /// $C^2$ cubic smooth union `smin_cubic(a, b, k)`.
    SmoothUnion {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
        k: f64,
    },
    /// $C^2$ cubic smooth intersection `smax_cubic(a, b, k)`.
    SmoothIntersect {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
        k: f64,
    },
    /// $C^2$ cubic smooth difference `smax_cubic(a, -b, k)`.
    SmoothSubtract {
        a: Box<Implicit3D>,
        b: Box<Implicit3D>,
        k: f64,
    },
    /// $C^2$ cubic smooth union over a list of shapes.
    SmoothUnionAll { items: Vec<Implicit3D>, k: f64 },

    // ---- Morphological & spatial transforms ----
    /// Dilate (`d > 0`) or erode (`d < 0`): `inner(p) - d`.
    Offset { inner: Box<Implicit3D>, d: f64 },
    /// Hollow shell of wall thickness `thickness`: `|inner(p)| - thickness/2`.
    Shell {
        inner: Box<Implicit3D>,
        thickness: f64,
    },
    /// Rigid translation by `offset` [m].
    Translate {
        inner: Box<Implicit3D>,
        offset: V3,
    },
    /// Rigid rotation by XYZ intrinsic/extrinsic Euler angles `euler_rad` [rad] (`R = Rz * Ry * Rx`).
    Rotate {
        inner: Box<Implicit3D>,
        euler_rad: V3,
    },
    /// Uniform positive isotropic scaling by `factor > 0` (exact SDF preservation).
    Scale { inner: Box<Implicit3D>, factor: f64 },
    /// Mirror positive half-space of plane `p · unit(normal) = offset` onto negative side.
    Mirror {
        inner: Box<Implicit3D>,
        normal: V3,
        #[serde(default)]
        offset: f64,
    },
    /// Rotational periodicity repeating `inner` `n` times around the Z axis.
    PolarArray { inner: Box<Implicit3D>, n: usize },
    /// Rotational periodicity (`n_sectors`) around Z plus bilateral mirror across the sector
    /// d-axis (`y = 0`), folding XY angle into `[0, pi / n_sectors]`.
    DihedralFold {
        inner: Box<Implicit3D>,
        n_sectors: usize,
    },
}

#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn sd_box_3d(q: V3, h: V3) -> f64 {
    let dx = q[0].abs() - h[0];
    let dy = q[1].abs() - h[1];
    let dz = q[2].abs() - h[2];
    let ox = dx.max(0.0);
    let oy = dy.max(0.0);
    let oz = dz.max(0.0);
    (ox * ox + oy * oy + oz * oz).sqrt() + dx.max(dy).max(dz).min(0.0)
}

#[inline]
fn rot3_inv(p: V3, euler_rad: V3) -> V3 {
    // R = Rz * Ry * Rx => R^T = Rx^T * Ry^T * Rz^T
    let (sz, cz) = euler_rad[2].sin_cos();
    let p1 = [cz * p[0] + sz * p[1], -sz * p[0] + cz * p[1], p[2]];
    let (sy, cy) = euler_rad[1].sin_cos();
    let p2 = [cy * p1[0] - sy * p1[2], p1[1], sy * p1[0] + cy * p1[2]];
    let (sx, cx) = euler_rad[0].sin_cos();
    [p2[0], cx * p2[1] + sx * p2[2], -sx * p2[1] + cx * p2[2]]
}

fn eval_tpms(
    kind: TpmsKind,
    cell_size: [f64; 3],
    thickness: f64,
    grade_coeffs: Option<&[f64]>,
    p: V3,
) -> f64 {
    let kx = TAU / cell_size[0].abs().max(1e-9);
    let ky = TAU / cell_size[1].abs().max(1e-9);
    let kz = TAU / cell_size[2].abs().max(1e-9);
    let x = kx * p[0];
    let y = ky * p[1];
    let z = kz * p[2];

    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();

    let (f, dfdx, dfdy, dfdz) = match kind {
        TpmsKind::Gyroid => {
            let f = sx * cy + sy * cz + sz * cx;
            let gx = (cx * cy - sz * sx) * kx;
            let gy = (-sx * sy + cy * cz) * ky;
            let gz = (-sy * sz + cz * cx) * kz;
            (f, gx, gy, gz)
        }
        TpmsKind::SchwarzP => {
            let f = cx + cy + cz;
            (f, -sx * kx, -sy * ky, -sz * kz)
        }
        TpmsKind::Diamond => {
            let f = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz;
            let gx = (cx * sy * sz + cx * cy * cz - sx * sy * cz - sx * cy * sz) * kx;
            let gy = (sx * cy * sz - sx * sy * cz + cx * cy * cz - cx * sy * sz) * ky;
            let gz = (sx * sy * cz - sx * cy * sz - cx * sy * sz + cx * cy * cz) * kz;
            (f, gx, gy, gz)
        }
        TpmsKind::Lidinoid => {
            let (s2x, c2x) = (2.0 * x).sin_cos();
            let (s2y, c2y) = (2.0 * y).sin_cos();
            let (s2z, c2z) = (2.0 * z).sin_cos();
            let f = 0.5 * (s2x * cy * sz + s2y * cz * sx + s2z * cx * sy)
                - 0.5 * (c2x * c2y + c2y * c2z + c2z * c2x)
                + 0.15;
            let gx = (c2x * cy * sz + 0.5 * s2y * cz * cx - 0.5 * s2z * sx * sy
                + s2x * (c2y + c2z))
                * kx;
            let gy = (-0.5 * s2x * sy * sz + c2y * cz * sx + 0.5 * s2z * cx * cy
                + s2y * (c2x + c2z))
                * ky;
            let gz = (0.5 * s2x * cy * cz - 0.5 * s2y * sz * sx + c2z * cx * sy
                + s2z * (c2x + c2y))
                * kz;
            (f, gx, gy, gz)
        }
    };

    let mut t = thickness;
    if let Some(c) = grade_coeffs {
        if let Some(&v) = c.first() {
            t += v * p[0];
        }
        if let Some(&v) = c.get(1) {
            t += v * p[1];
        }
        if let Some(&v) = c.get(2) {
            t += v * p[2];
        }
        if let Some(&v) = c.get(3) {
            t += v * p[0] * p[0];
        }
        if let Some(&v) = c.get(4) {
            t += v * p[1] * p[1];
        }
        if let Some(&v) = c.get(5) {
            t += v * p[2] * p[2];
        }
        if let Some(&v) = c.get(6) {
            t += v * norm3(p);
        }
    }
    let t = t.max(1e-6);
    let k_min = kx.min(ky).min(kz);
    let gnorm = (dfdx * dfdx + dfdy * dfdy + dfdz * dfdz)
        .sqrt()
        .max(1e-3 * k_min);
    f.abs() / gnorm - 0.5 * t
}

impl Implicit3D {
    /// Evaluates the signed distance $\phi(p)$ [m] (`< 0` inside, `= 0` boundary, `> 0` outside).
    pub fn eval(&self, p: V3) -> f64 {
        match self {
            Implicit3D::Box {
                center,
                half_extents,
            } => sd_box_3d(sub3(p, *center), *half_extents),
            Implicit3D::RoundedBox {
                center,
                half_extents,
                radius,
            } => {
                let min_h = half_extents[0]
                    .min(half_extents[1])
                    .min(half_extents[2])
                    .max(0.0);
                let r = radius.clamp(0.0, min_h);
                sd_box_3d(
                    sub3(p, *center),
                    [
                        half_extents[0] - r,
                        half_extents[1] - r,
                        half_extents[2] - r,
                    ],
                ) - r
            }
            Implicit3D::Sphere { center, radius } => norm3(sub3(p, *center)) - radius,
            Implicit3D::Cylinder { a, b, radius } => {
                let ba = sub3(*b, *a);
                let pa = sub3(p, *a);
                let baba = dot3(ba, ba);
                if baba < 1e-30 {
                    return norm3(pa) - radius;
                }
                let paba = dot3(pa, ba);
                let proj = [
                    pa[0] * baba - ba[0] * paba,
                    pa[1] * baba - ba[1] * paba,
                    pa[2] * baba - ba[2] * paba,
                ];
                let x = norm3(proj) - radius * baba;
                let y = (paba - 0.5 * baba).abs() - 0.5 * baba;
                let x2 = x * x;
                let y2 = y * y * baba;
                let d = if x.max(y) < 0.0 {
                    -x2.min(y2)
                } else {
                    (if x > 0.0 { x2 } else { 0.0 }) + (if y > 0.0 { y2 } else { 0.0 })
                };
                d.signum() * d.abs().sqrt() / baba
            }
            Implicit3D::Capsule3D { a, b, radius } => {
                let pa = sub3(p, *a);
                let ba = sub3(*b, *a);
                let baba = dot3(ba, ba);
                let t = if baba > 1e-30 {
                    (dot3(pa, ba) / baba).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d = [pa[0] - t * ba[0], pa[1] - t * ba[1], pa[2] - t * ba[2]];
                norm3(d) - radius
            }
            Implicit3D::Cone { a, b, ra, rb } => {
                let ba = sub3(*b, *a);
                let pa = sub3(p, *a);
                let baba = dot3(ba, ba);
                if baba < 1e-30 {
                    return norm3(pa) - ra.max(*rb);
                }
                let rba = rb - ra;
                let papa = dot3(pa, pa);
                let paba = dot3(pa, ba) / baba;
                let x = (papa - paba * paba * baba).max(0.0).sqrt();
                let cax = (x - if paba < 0.5 { *ra } else { *rb }).max(0.0);
                let cay = (paba - 0.5).abs() - 0.5;
                let k = rba * rba + baba;
                let f = ((rba * (x - ra) + paba * baba) / k).clamp(0.0, 1.0);
                let cbx = x - ra - f * rba;
                let cby = paba - f;
                let s = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                s * (cax * cax + cay * cay * baba)
                    .min(cbx * cbx + cby * cby * baba)
                    .sqrt()
            }
            Implicit3D::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            } => {
                let alen = norm3(*axis);
                let az = if alen < 1e-30 {
                    [0.0, 0.0, 1.0]
                } else {
                    [axis[0] / alen, axis[1] / alen, axis[2] / alen]
                };
                let d = sub3(p, *center);
                let z = dot3(d, az);
                let radial_sq = (dot3(d, d) - z * z).max(0.0);
                let qx = radial_sq.sqrt() - major_radius;
                (qx * qx + z * z).sqrt() - minor_radius
            }
            Implicit3D::ExtrudeZ { profile, z0, z1 } => {
                let d2 = profile.eval([p[0], p[1]]);
                let zc = 0.5 * (z0 + z1);
                let hz = 0.5 * (z1 - z0).abs();
                let wz = (p[2] - zc).abs() - hz;
                let ox = d2.max(0.0);
                let oy = wz.max(0.0);
                (ox * ox + oy * oy).sqrt() + d2.max(wz).min(0.0)
            }
            Implicit3D::RevolveY { profile, offset_r } => {
                let r = (p[0] * p[0] + p[2] * p[2]).sqrt() - offset_r;
                profile.eval([r, p[1]])
            }
            Implicit3D::RevolveZ { profile, offset_r } => {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt() - offset_r;
                profile.eval([r, p[2]])
            }
            Implicit3D::Tpms {
                kind,
                cell_size,
                thickness,
                grade_coeffs,
            } => eval_tpms(
                *kind,
                *cell_size,
                *thickness,
                grade_coeffs.as_deref(),
                p,
            ),
            Implicit3D::DensityGrid3D {
                origin,
                dx,
                dy,
                dz,
                nx,
                ny,
                nz,
                rho,
                iso,
            } => {
                if *nx < 2
                    || *ny < 2
                    || *nz < 2
                    || rho.len() < nx * ny * nz
                    || *dx <= 0.0
                    || *dy <= 0.0
                    || *dz <= 0.0
                {
                    return f64::INFINITY;
                }
                let max_x = origin[0] + (*nx - 1) as f64 * dx;
                let max_y = origin[1] + (*ny - 1) as f64 * dy;
                let max_z = origin[2] + (*nz - 1) as f64 * dz;
                let box_sdf = sd_box_3d(
                    [
                        p[0] - 0.5 * (origin[0] + max_x),
                        p[1] - 0.5 * (origin[1] + max_y),
                        p[2] - 0.5 * (origin[2] + max_z),
                    ],
                    [
                        0.5 * (max_x - origin[0]),
                        0.5 * (max_y - origin[1]),
                        0.5 * (max_z - origin[2]),
                    ],
                );

                let fx = ((p[0] - origin[0]) / dx).clamp(0.0, (*nx - 1) as f64);
                let fy = ((p[1] - origin[1]) / dy).clamp(0.0, (*ny - 1) as f64);
                let fz = ((p[2] - origin[2]) / dz).clamp(0.0, (*nz - 1) as f64);
                let ix = (fx.floor() as usize).min(nx - 2);
                let iy = (fy.floor() as usize).min(ny - 2);
                let iz = (fz.floor() as usize).min(nz - 2);
                let tx = fx - ix as f64;
                let ty = fy - iy as f64;
                let tz = fz - iz as f64;

                let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
                let c00 = rho[idx(ix, iy, iz)] * (1.0 - tx) + rho[idx(ix + 1, iy, iz)] * tx;
                let c10 =
                    rho[idx(ix, iy + 1, iz)] * (1.0 - tx) + rho[idx(ix + 1, iy + 1, iz)] * tx;
                let c01 =
                    rho[idx(ix, iy, iz + 1)] * (1.0 - tx) + rho[idx(ix + 1, iy, iz + 1)] * tx;
                let c11 = rho[idx(ix, iy + 1, iz + 1)] * (1.0 - tx)
                    + rho[idx(ix + 1, iy + 1, iz + 1)] * tx;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                let r_val = c0 * (1.0 - tz) + c1 * tz;
                let val = iso - r_val;
                if box_sdf > 0.0 {
                    val.max(0.0) + box_sdf
                } else {
                    val.max(box_sdf)
                }
            }
            Implicit3D::BSplineField3D {
                min,
                max,
                nu,
                nv,
                nw,
                coeffs,
            } => {
                let lx = (max[0] - min[0]).max(1e-30);
                let ly = (max[1] - min[1]).max(1e-30);
                let lz = (max[2] - min[2]).max(1e-30);
                let u = (p[0] - min[0]) / lx;
                let v = (p[1] - min[1]) / ly;
                let w = (p[2] - min[2]) / lz;
                eval_bspline_tensor_3d(*nu, *nv, *nw, coeffs, u, v, w)
            }
            Implicit3D::RbfField3D {
                centers,
                weights,
                radius,
                kernel,
                poly,
            } => {
                let inv_r = 1.0 / radius.abs().max(1e-12);
                let mut sum = poly[0] + poly[1] * p[0] + poly[2] * p[1] + poly[3] * p[2];
                for (c, &w) in centers.iter().zip(weights.iter()) {
                    let dx = p[0] - c[0];
                    let dy = p[1] - c[1];
                    let dz = p[2] - c[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt() * inv_r;
                    sum += w * kernel.eval(r);
                }
                sum
            }
            Implicit3D::TriSurfaceSdf { verts, tris, cache } => {
                cache.get_or_build(verts, tris).eval_and_grad(p).0
            }
            Implicit3D::Union { a, b } => a.eval(p).min(b.eval(p)),
            Implicit3D::Intersect { a, b } => a.eval(p).max(b.eval(p)),
            Implicit3D::Subtract { a, b } => a.eval(p).max(-b.eval(p)),
            Implicit3D::SmoothUnion { a, b, k } => smin_cubic(a.eval(p), b.eval(p), *k),
            Implicit3D::SmoothIntersect { a, b, k } => smax_cubic(a.eval(p), b.eval(p), *k),
            Implicit3D::SmoothSubtract { a, b, k } => smax_cubic(a.eval(p), -b.eval(p), *k),
            Implicit3D::SmoothUnionAll { items, k } => {
                smin_lse_iter(items.iter().map(|item| item.eval(p)), *k)
            }
            Implicit3D::Offset { inner, d } => inner.eval(p) - d,
            Implicit3D::Shell { inner, thickness } => inner.eval(p).abs() - 0.5 * thickness.abs(),
            Implicit3D::Translate { inner, offset } => inner.eval(sub3(p, *offset)),
            Implicit3D::Rotate { inner, euler_rad } => inner.eval(rot3_inv(p, *euler_rad)),
            Implicit3D::Scale { inner, factor } => {
                let s = factor.abs().max(1e-12);
                inner.eval([p[0] / s, p[1] / s, p[2] / s]) * s
            }
            Implicit3D::Mirror {
                inner,
                normal,
                offset,
            } => {
                let len = norm3(*normal);
                if len < 1e-30 {
                    return inner.eval(p);
                }
                let n = [normal[0] / len, normal[1] / len, normal[2] / len];
                let d = dot3(p, n) - offset;
                let q = if d < 0.0 {
                    [
                        p[0] - 2.0 * d * n[0],
                        p[1] - 2.0 * d * n[1],
                        p[2] - 2.0 * d * n[2],
                    ]
                } else {
                    p
                };
                inner.eval(q)
            }
            Implicit3D::PolarArray { inner, n } => {
                let count = (*n).max(1) as f64;
                let sector = TAU / count;
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = p[1].atan2(p[0]);
                let folded = (theta + 0.5 * sector).rem_euclid(sector) - 0.5 * sector;
                let (s, c) = folded.sin_cos();
                inner.eval([r * c, r * s, p[2]])
            }
            Implicit3D::DihedralFold { inner, n_sectors } => {
                let count = (*n_sectors).max(1) as f64;
                let sector = TAU / count;
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = p[1].atan2(p[0]);
                let sec = (theta + 0.5 * sector).rem_euclid(sector) - 0.5 * sector;
                let folded = sec.abs();
                let (s, c) = folded.sin_cos();
                inner.eval([r * c, r * s, p[2]])
            }
        }
    }

    /// Spatial gradient $\nabla\phi(p)$ (exact analytical for [`Implicit3D::BSplineField3D`],
    /// [`Implicit3D::RbfField3D`], and [`Implicit3D::TriSurfaceSdf`]; central finite difference
    /// with step `eps` [m] for general composite DAGs).
    #[inline]
    pub fn grad(&self, p: V3, eps: f64) -> V3 {
        match self {
            Implicit3D::BSplineField3D {
                min,
                max,
                nu,
                nv,
                nw,
                coeffs,
            } => eval_bspline_tensor_3d_grad(*nu, *nv, *nw, coeffs, *min, *max, p).1,
            Implicit3D::RbfField3D {
                centers,
                weights,
                radius,
                kernel,
                poly,
            } => eval_rbf_3d_grad(centers, weights, *radius, *kernel, *poly, p).1,
            Implicit3D::TriSurfaceSdf { verts, tris, cache } => {
                cache.get_or_build(verts, tris).eval_and_grad(p).1
            }
            _ => {
                let h = eps.abs().max(1e-12);
                let inv = 0.5 / h;
                [
                    (self.eval([p[0] + h, p[1], p[2]]) - self.eval([p[0] - h, p[1], p[2]])) * inv,
                    (self.eval([p[0], p[1] + h, p[2]]) - self.eval([p[0], p[1] - h, p[2]])) * inv,
                    (self.eval([p[0], p[1], p[2] + h]) - self.eval([p[0], p[1], p[2] - h])) * inv,
                ]
            }
        }
    }

    /// Constructs a BVH-prewarmed [`Implicit3D::TriSurfaceSdf`] from a closed 3D triangle mesh
    /// `(verts, tris)`.
    pub fn from_tri_surface(verts: Vec<V3>, tris: Vec<[u32; 3]>) -> Self {
        let cache = TriSdfCache::prebuilt(&verts, &tris);
        Implicit3D::TriSurfaceSdf { verts, tris, cache }
    }

    /// Outward unit normal $\hat{\mathbf{n}} = \nabla\phi / \|\nabla\phi\|$.
    #[inline]
    pub fn unit_normal(&self, p: V3, eps: f64) -> V3 {
        let g = self.grad(p, eps);
        let len = norm3(g);
        if len < 1e-30 {
            [0.0, 0.0, 1.0]
        } else {
            [g[0] / len, g[1] / len, g[2] / len]
        }
    }

    /// Principal curvatures `(\kappa_1, \kappa_2)` [1/m] of the level-set surface at `p` via the
    /// shape operator $S = \|\nabla\phi\|^{-1} P_T (\nabla^2\phi) P_T$ where $P_T = I - \hat{n}\hat{n}^T$.
    ///
    /// Returns `(k_max, k_min)` sorted with `k_max >= k_min`. For a sphere of radius $R$, both
    /// equal $+1/R$; for a cylinder of radius $R$, `(1/R, 0)`.
    pub fn principal_curvatures_3d(&self, p: V3, eps: f64) -> (f64, f64) {
        let h = eps.abs().max(1e-9);
        let f0 = self.eval(p);
        let mut g = [0.0; 3];
        let mut hess = [[0.0; 3]; 3];
        for i in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[i] += h;
            pm[i] -= h;
            let fp = self.eval(pp);
            let fm = self.eval(pm);
            g[i] = (fp - fm) / (2.0 * h);
            hess[i][i] = (fp - 2.0 * f0 + fm) / (h * h);
        }
        let inv4h2 = 0.25 / (h * h);
        for i in 0..3 {
            for j in (i + 1)..3 {
                let mut pp = p;
                pp[i] += h;
                pp[j] += h;
                let mut pm = p;
                pm[i] += h;
                pm[j] -= h;
                let mut mp = p;
                mp[i] -= h;
                mp[j] += h;
                let mut mm = p;
                mm[i] -= h;
                mm[j] -= h;
                let hij = (self.eval(pp) - self.eval(pm) - self.eval(mp) + self.eval(mm)) * inv4h2;
                hess[i][j] = hij;
                hess[j][i] = hij;
            }
        }
        let gnorm = norm3(g);
        if gnorm < 1e-18 {
            return (0.0, 0.0);
        }
        let n = [g[0] / gnorm, g[1] / gnorm, g[2] / gnorm];
        // P_T = I - n n^T
        let mut pt = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                pt[i][j] = (if i == j { 1.0 } else { 0.0 }) - n[i] * n[j];
            }
        }
        // tmp = H * P_T, S = (1/gnorm) * P_T * tmp
        let mut tmp = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                tmp[i][j] = hess[i][0] * pt[0][j] + hess[i][1] * pt[1][j] + hess[i][2] * pt[2][j];
            }
        }
        let mut s = [[0.0; 3]; 3];
        let inv_g = 1.0 / gnorm;
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] =
                    (pt[i][0] * tmp[0][j] + pt[i][1] * tmp[1][j] + pt[i][2] * tmp[2][j]) * inv_g;
            }
        }
        let tr = s[0][0] + s[1][1] + s[2][2];
        let mut frob2 = 0.0;
        for row in &s {
            for &v in row {
                frob2 += v * v;
            }
        }
        let disc = (2.0 * frob2 - tr * tr).max(0.0).sqrt();
        (0.5 * (tr + disc), 0.5 * (tr - disc))
    }

    /// Projects `p` onto the `iso` level-set using up to `iters` damped Newton steps,
    /// clamping total displacement to `max_shift`.
    pub fn project_to_iso(&self, p: V3, iso: f64, eps: f64, iters: usize, max_shift: f64) -> V3 {
        let mut x = p;
        for _ in 0..iters {
            let f = self.eval(x) - iso;
            if f.abs() < 1e-12 {
                break;
            }
            let g = self.grad(x, eps);
            let g2 = dot3(g, g);
            if g2 < 1e-24 {
                break;
            }
            let cand = [
                x[0] - f * g[0] / g2,
                x[1] - f * g[1] / g2,
                x[2] - f * g[2] / g2,
            ];
            let diff = sub3(cand, p);
            let shift = norm3(diff);
            if shift > max_shift && shift > 1e-30 {
                let sc = max_shift / shift;
                x = [p[0] + diff[0] * sc, p[1] + diff[1] * sc, p[2] + diff[2] * sc];
                break;
            }
            x = cand;
        }
        x
    }

    /// Convenience constructor for sharp union.
    pub fn union(self, other: Self) -> Self {
        Implicit3D::Union {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for sharp intersection.
    pub fn intersect(self, other: Self) -> Self {
        Implicit3D::Intersect {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for sharp subtraction (`self \ other`).
    pub fn subtract(self, other: Self) -> Self {
        Implicit3D::Subtract {
            a: Box::new(self),
            b: Box::new(other),
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth union.
    pub fn smooth_union(self, other: Self, k: f64) -> Self {
        Implicit3D::SmoothUnion {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth intersection.
    pub fn smooth_intersect(self, other: Self, k: f64) -> Self {
        Implicit3D::SmoothIntersect {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }

    /// Convenience constructor for $C^2$ cubic smooth subtraction.
    pub fn smooth_subtract(self, other: Self, k: f64) -> Self {
        Implicit3D::SmoothSubtract {
            a: Box::new(self),
            b: Box::new(other),
            k,
        }
    }
}

// ============================================================================
// Multi-region painter's-order implicit stacks
// ============================================================================

/// Semantic optimization role of a region in a multi-region implicit stack.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "role", content = "material")]
pub enum DomainRole {
    /// Optimizable design region.
    DesignZone,
    /// Non-design solid keep-in region (e.g. bearing seat, mounting boss).
    PassiveSolid,
    /// Keep-out void / cavity / cutout region (subtracted in painter's order).
    PassiveVoid,
    /// Frozen non-optimizable subdomain with fixed geometry.
    FrozenSubdomain,
    /// Named active material subdomain (e.g. `"NdFeB"`, `"Copper"`).
    ActiveMaterial(String),
}

/// One labeled 2D region in a [`MultiRegionImplicit2D`] painter's-order stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImplicitRegion2D {
    pub id: u32,
    pub name: String,
    pub role: DomainRole,
    pub sdf: Implicit2D,
    /// Conservative `[min, max]` bounding box [m].
    pub bbox: [V2; 2],
}

/// Painter's-order multi-region 2D implicit stack (later regions override earlier ones).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiRegionImplicit2D {
    pub regions: Vec<ImplicitRegion2D>,
}

/// Deterministic Halton radical-inverse sequence in `base` for low-discrepancy integration.
#[inline]
fn halton(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    let bf = base as f64;
    while index > 0 {
        f /= bf;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

impl MultiRegionImplicit2D {
    pub fn new(regions: Vec<ImplicitRegion2D>) -> Self {
        Self { regions }
    }

    /// Returns the `id` of the top-most (last) region containing `p` (`sdf.eval(p) <= 0.0`).
    pub fn label(&self, p: V2) -> Option<u32> {
        self.label_region(p).map(|r| r.id)
    }

    /// Returns a reference to the top-most (last) region containing `p`.
    pub fn label_region(&self, p: V2) -> Option<&ImplicitRegion2D> {
        self.regions.iter().rev().find(|r| r.sdf.eval(p) <= 0.0)
    }

    /// Evaluates the painter's-order effective solid SDF with $C^2$ smooth blending `k` [m].
    ///
    /// Non-void regions are smooth-unioned (`smin_cubic`) and `PassiveVoid` regions are
    /// smooth-subtracted (`smax_cubic(acc, -d, k)`) in stack order. When `k <= 0.0`, reduces
    /// identically to [`Self::union_sdf`].
    pub fn effective_sdf(&self, k: f64, p: V2) -> f64 {
        let mut acc = f64::INFINITY;
        for r in &self.regions {
            let d = r.sdf.eval(p);
            match r.role {
                DomainRole::PassiveVoid => {
                    if acc.is_finite() {
                        acc = smax_cubic(acc, -d, k);
                    }
                }
                _ => {
                    acc = if acc.is_infinite() {
                        d
                    } else {
                        smin_cubic(acc, d, k)
                    };
                }
            }
        }
        acc
    }

    /// Sharp painter's-order solid SDF (`effective_sdf(0.0, p)`).
    pub fn union_sdf(&self, p: V2) -> f64 {
        self.effective_sdf(0.0, p)
    }

    /// Compiles the painter's-order stack into a single [`Implicit2D`] DAG with blend radius `k`.
    pub fn to_effective_implicit(&self, k: f64) -> Option<Implicit2D> {
        let mut acc: Option<Implicit2D> = None;
        for r in &self.regions {
            match r.role {
                DomainRole::PassiveVoid => {
                    if let Some(cur) = acc {
                        acc = Some(if k > 0.0 {
                            cur.smooth_subtract(r.sdf.clone(), k)
                        } else {
                            cur.subtract(r.sdf.clone())
                        });
                    }
                }
                _ => {
                    acc = Some(match acc {
                        None => r.sdf.clone(),
                        Some(cur) => {
                            if k > 0.0 {
                                cur.smooth_union(r.sdf.clone(), k)
                            } else {
                                cur.union(r.sdf.clone())
                            }
                        }
                    });
                }
            }
        }
        acc
    }

    /// Overall bounding box enclosing all regions.
    pub fn bbox(&self) -> Option<[V2; 2]> {
        if self.regions.is_empty() {
            return None;
        }
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for r in &self.regions {
            for k in 0..2 {
                lo[k] = lo[k].min(r.bbox[0][k]);
                hi[k] = hi[k].max(r.bbox[1][k]);
            }
        }
        Some([lo, hi])
    }

    /// Integrates per-region areas [m^2] in painter's order on a uniform `nx x ny` midpoint grid.
    pub fn region_areas_grid(&self, bbox: [V2; 2], nx: usize, ny: usize) -> BTreeMap<u32, f64> {
        let mut areas = BTreeMap::new();
        if nx == 0 || ny == 0 {
            return areas;
        }
        let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
        let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
        let cell_area = (dx * dy).abs();
        for i in 0..nx {
            let x = bbox[0][0] + (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let y = bbox[0][1] + (j as f64 + 0.5) * dy;
                if let Some(id) = self.label([x, y]) {
                    *areas.entry(id).or_insert(0.0) += cell_area;
                }
            }
        }
        areas
    }

    /// Integrates per-region areas [m^2] via quasi-Monte Carlo Halton sampling over `bbox`.
    pub fn region_areas_mc(
        &self,
        bbox: [V2; 2],
        n_samples: usize,
        seed: u64,
    ) -> BTreeMap<u32, f64> {
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        if n_samples == 0 {
            return BTreeMap::new();
        }
        let sx = bbox[1][0] - bbox[0][0];
        let sy = bbox[1][1] - bbox[0][1];
        let total_area = (sx * sy).abs();
        let offset = (seed % 10_000) as usize + 1;
        for k in 0..n_samples {
            let u = halton(k + offset, 2);
            let v = halton(k + offset, 3);
            let p = [bbox[0][0] + u * sx, bbox[0][1] + v * sy];
            if let Some(id) = self.label(p) {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        let inv = total_area / n_samples as f64;
        counts
            .into_iter()
            .map(|(id, c)| (id, c as f64 * inv))
            .collect()
    }
}

/// One labeled 3D region in a [`MultiRegionImplicit3D`] painter's-order stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImplicitRegion3D {
    pub id: u32,
    pub name: String,
    pub role: DomainRole,
    pub sdf: Implicit3D,
    /// Conservative `[min, max]` bounding box [m].
    pub bbox: [V3; 2],
}

/// Painter's-order multi-region 3D implicit stack (later regions override earlier ones).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiRegionImplicit3D {
    pub regions: Vec<ImplicitRegion3D>,
}

impl MultiRegionImplicit3D {
    pub fn new(regions: Vec<ImplicitRegion3D>) -> Self {
        Self { regions }
    }

    /// Returns the `id` of the top-most (last) region containing `p` (`sdf.eval(p) <= 0.0`).
    pub fn label(&self, p: V3) -> Option<u32> {
        self.label_region(p).map(|r| r.id)
    }

    /// Returns a reference to the top-most (last) region containing `p`.
    pub fn label_region(&self, p: V3) -> Option<&ImplicitRegion3D> {
        self.regions.iter().rev().find(|r| r.sdf.eval(p) <= 0.0)
    }

    /// Evaluates the painter's-order effective solid SDF with $C^2$ smooth blending `k` [m].
    pub fn effective_sdf(&self, k: f64, p: V3) -> f64 {
        let mut acc = f64::INFINITY;
        for r in &self.regions {
            let d = r.sdf.eval(p);
            match r.role {
                DomainRole::PassiveVoid => {
                    if acc.is_finite() {
                        acc = smax_cubic(acc, -d, k);
                    }
                }
                _ => {
                    acc = if acc.is_infinite() {
                        d
                    } else {
                        smin_cubic(acc, d, k)
                    };
                }
            }
        }
        acc
    }

    /// Sharp painter's-order solid SDF (`effective_sdf(0.0, p)`).
    pub fn union_sdf(&self, p: V3) -> f64 {
        self.effective_sdf(0.0, p)
    }

    /// Compiles the painter's-order stack into a single [`Implicit3D`] DAG with blend radius `k`.
    pub fn to_effective_implicit(&self, k: f64) -> Option<Implicit3D> {
        let mut acc: Option<Implicit3D> = None;
        for r in &self.regions {
            match r.role {
                DomainRole::PassiveVoid => {
                    if let Some(cur) = acc {
                        acc = Some(if k > 0.0 {
                            cur.smooth_subtract(r.sdf.clone(), k)
                        } else {
                            cur.subtract(r.sdf.clone())
                        });
                    }
                }
                _ => {
                    acc = Some(match acc {
                        None => r.sdf.clone(),
                        Some(cur) => {
                            if k > 0.0 {
                                cur.smooth_union(r.sdf.clone(), k)
                            } else {
                                cur.union(r.sdf.clone())
                            }
                        }
                    });
                }
            }
        }
        acc
    }

    /// Overall bounding box enclosing all regions.
    pub fn bbox(&self) -> Option<[V3; 2]> {
        if self.regions.is_empty() {
            return None;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for r in &self.regions {
            for k in 0..3 {
                lo[k] = lo[k].min(r.bbox[0][k]);
                hi[k] = hi[k].max(r.bbox[1][k]);
            }
        }
        Some([lo, hi])
    }

    /// Integrates per-region volumes [m^3] in painter's order on a uniform `nx x ny x nz` midpoint grid.
    pub fn region_volumes_grid(
        &self,
        bbox: [V3; 2],
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> BTreeMap<u32, f64> {
        let mut vols = BTreeMap::new();
        if nx == 0 || ny == 0 || nz == 0 {
            return vols;
        }
        let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
        let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
        let dz = (bbox[1][2] - bbox[0][2]) / nz as f64;
        let cell_vol = (dx * dy * dz).abs();
        for i in 0..nx {
            let x = bbox[0][0] + (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let y = bbox[0][1] + (j as f64 + 0.5) * dy;
                for k in 0..nz {
                    let z = bbox[0][2] + (k as f64 + 0.5) * dz;
                    if let Some(id) = self.label([x, y, z]) {
                        *vols.entry(id).or_insert(0.0) += cell_vol;
                    }
                }
            }
        }
        vols
    }

    /// Integrates per-region volumes [m^3] via quasi-Monte Carlo Halton sampling over `bbox`.
    pub fn region_volumes_mc(
        &self,
        bbox: [V3; 2],
        n_samples: usize,
        seed: u64,
    ) -> BTreeMap<u32, f64> {
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        if n_samples == 0 {
            return BTreeMap::new();
        }
        let sx = bbox[1][0] - bbox[0][0];
        let sy = bbox[1][1] - bbox[0][1];
        let sz = bbox[1][2] - bbox[0][2];
        let total_vol = (sx * sy * sz).abs();
        let offset = (seed % 10_000) as usize + 1;
        for k in 0..n_samples {
            let u = halton(k + offset, 2);
            let v = halton(k + offset, 3);
            let w = halton(k + offset, 5);
            let p = [bbox[0][0] + u * sx, bbox[0][1] + v * sy, bbox[0][2] + w * sz];
            if let Some(id) = self.label(p) {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        let inv = total_vol / n_samples as f64;
        counts
            .into_iter()
            .map(|(id, c)| (id, c as f64 * inv))
            .collect()
    }
}

// ============================================================================
// Ready-to-use parametric builder helpers
// ============================================================================

/// Single Moving Morphable Void (MMV) 2D capsule inside a half-pole sector [m].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MmvCapsule2D {
    pub a: V2,
    pub b: V2,
    pub radius: f64,
}

/// Rectangular permanent magnet specification inside one half-pole sector `[0, pi / n_poles]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IpmMagnetSpec {
    /// Radial distance of magnet center from rotor axis [m].
    pub center_r: f64,
    /// Angular coordinate of magnet center in the half-sector `[0, pi/n_poles]` [rad].
    pub center_theta_rad: f64,
    /// Magnet width (long dimension) [m].
    pub length: f64,
    /// Magnet magnetization-axis thickness [m].
    pub thickness: f64,
    /// Magnet orientation angle in the rotor frame [rad].
    pub tilt_rad: f64,
    /// Air clearance offset around the magnet pocket [m] (e.g. `0.0002` m).
    pub clearance: f64,
}

/// Flux-barrier parameterization mode for [`ipm_rotor_sector_implicit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode")]
pub enum IpmBarrierMode {
    /// Mode A: Moving Morphable Voids — smooth-unioned capsules in the half-pole sector.
    MmvCapsules {
        capsules: Vec<MmvCapsule2D>,
        /// Smooth union blending radius `k` [m].
        blend_k: f64,
    },
    /// Mode B: Polar cubic B-spline level-set pocket in the half-pole sector.
    BSplinePocket {
        nu: usize,
        nv: usize,
        coeffs: Vec<f64>,
        /// Angular margin from the q-axis / d-axis sector edges [rad].
        theta_margin_rad: f64,
        /// Smooth intersection blending radius with the radial safe zone [m].
        blend_k: f64,
    },
}

/// Parameters for an N-pole Interior Permanent Magnet (IPM) rotor sector / full lamination.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IpmRotorParams {
    /// Number of magnetic poles (e.g. 8).
    pub n_poles: usize,
    /// Shaft bore inner radius [m].
    pub r_inner: f64,
    /// Rotor lamination outer radius [m].
    pub r_outer: f64,
    /// Minimum outer radial iron bridge thickness protecting barriers from the airgap [m].
    pub outer_bridge_min: f64,
    /// Minimum inner radial iron margin from the shaft bore [m].
    pub inner_bridge_min: f64,
    /// Permanent magnet blocks placed in the half-sector (automatically mirrored across the d-axis).
    pub magnets: Vec<IpmMagnetSpec>,
    /// Air-pocket / flux-barrier representation (Mode A MMV capsules or Mode B B-spline).
    pub barrier_mode: IpmBarrierMode,
    /// If `true`, builds the full 360° rotor lamination; if `false`, clips to one pole sector
    /// `[-pi / n_poles, +pi / n_poles]`.
    pub full_rotor: bool,
}

impl IpmRotorParams {
    /// Realistic 8-pole V-shaped IPM traction rotor with Mode A MMV smooth capsule barriers.
    pub fn default_8pole_mmv() -> Self {
        let half_sector = PI / 8.0; // 22.5 deg
        Self {
            n_poles: 8,
            r_inner: 0.026,
            r_outer: 0.080,
            outer_bridge_min: 0.0014,
            inner_bridge_min: 0.006,
            magnets: vec![IpmMagnetSpec {
                center_r: 0.060,
                center_theta_rad: 0.42 * half_sector,
                length: 0.020,
                thickness: 0.006,
                tilt_rad: 1.15,
                clearance: 0.0003,
            }],
            barrier_mode: IpmBarrierMode::MmvCapsules {
                capsules: vec![
                    MmvCapsule2D {
                        a: [0.056, 0.005],
                        b: [0.072, 0.022],
                        radius: 0.0032,
                    },
                    MmvCapsule2D {
                        a: [0.068, 0.017],
                        b: [0.074, 0.024],
                        radius: 0.0024,
                    },
                ],
                blend_k: 0.002,
            },
            full_rotor: false,
        }
    }

    /// Realistic 8-pole V-shaped IPM rotor with Mode B polar B-spline air-pocket level-set.
    pub fn default_8pole_bspline() -> Self {
        let half_sector = PI / 8.0;
        // 5x5 control grid: negative values carve an outer flux barrier near the magnet tip
        let coeffs = vec![
            0.004, 0.004, 0.003, 0.003, 0.004,
            0.003, 0.002, -0.002, -0.001, 0.003,
            0.003, -0.001, -0.004, -0.003, 0.002,
            0.004, 0.001, -0.002, -0.004, 0.002,
            0.005, 0.004, 0.002, 0.002, 0.005,
        ];
        Self {
            n_poles: 8,
            r_inner: 0.026,
            r_outer: 0.080,
            outer_bridge_min: 0.0014,
            inner_bridge_min: 0.006,
            magnets: vec![IpmMagnetSpec {
                center_r: 0.060,
                center_theta_rad: 0.42 * half_sector,
                length: 0.018,
                thickness: 0.006,
                tilt_rad: 1.15,
                clearance: 0.0003,
            }],
            barrier_mode: IpmBarrierMode::BSplinePocket {
                nu: 5,
                nv: 5,
                coeffs,
                theta_margin_rad: 0.03,
                blend_k: 0.0015,
            },
            full_rotor: false,
        }
    }
}

/// Builds a 100% rebuild-safe multi-region 2D implicit model of an N-pole IPM electric motor rotor
/// with dihedral rotational + d-axis bilateral symmetry.
///
/// Returned painter's-order regions:
/// - `id = 1` (`"rotor_iron"`, [`DomainRole::DesignZone`]): electrical steel lamination annulus/sector
/// - `id = 2` (`"flux_barriers"`, [`DomainRole::PassiveVoid`]): smooth flux barriers + magnet clearance pockets
/// - `id = 3` (`"magnets"`, [`DomainRole::ActiveMaterial`] `"NdFeB"`): permanent magnet blocks
pub fn ipm_rotor_sector_implicit(params: &IpmRotorParams) -> MultiRegionImplicit2D {
    let n_poles = params.n_poles.max(2);
    let r_out = params.r_outer.abs().max(0.005);
    let r_in = params.r_inner.abs().clamp(0.001, r_out * 0.85);
    let bridge_out = params
        .outer_bridge_min
        .abs()
        .min(0.25 * (r_out - r_in));
    let bridge_in = params
        .inner_bridge_min
        .abs()
        .min(0.4 * (r_out - r_in - bridge_out).max(0.0));
    let r_safe_in = r_in + bridge_in;
    let r_safe_out = (r_out - bridge_out).max(r_safe_in + 1e-4);

    let half_sector = PI / n_poles as f64;
    let base_annulus = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: r_in,
        outer_radius: r_out,
    };

    let iron_sdf = if params.full_rotor || n_poles <= 2 {
        base_annulus
    } else {
        let (sa, ca) = half_sector.sin_cos();
        let top_cut = Implicit2D::HalfPlane {
            point: [0.0, 0.0],
            normal: [-sa, ca],
        };
        let bot_cut = Implicit2D::HalfPlane {
            point: [0.0, 0.0],
            normal: [-sa, -ca],
        };
        base_annulus.intersect(top_cut).intersect(bot_cut)
    };

    // Magnet blocks and clearance pockets inside the half-sector [0, half_sector]
    let mut mag_items = Vec::with_capacity(params.magnets.len());
    let mut pocket_items = Vec::with_capacity(params.magnets.len());
    for m in &params.magnets {
        let r_c = m.center_r.clamp(r_safe_in + 1e-4, r_safe_out - 1e-4);
        let th = m.center_theta_rad.clamp(0.0, half_sector);
        let (st, ct) = th.sin_cos();
        let center = [r_c * ct, r_c * st];
        let hx = (0.5 * m.length.abs()).max(1e-4);
        let hy = (0.5 * m.thickness.abs()).max(1e-4);
        let clr = m.clearance.abs();
        mag_items.push(Implicit2D::OrientedRect {
            center,
            half_extents: [hx, hy],
            angle_rad: m.tilt_rad,
        });
        pocket_items.push(Implicit2D::RoundedRect {
            center,
            half_extents: [hx + clr, hy + clr],
            radius: clr.min(hy * 0.5),
            angle_rad: m.tilt_rad,
        });
    }

    let safe_annulus = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: r_safe_in,
        outer_radius: r_safe_out,
    };

    let barrier_half = match &params.barrier_mode {
        IpmBarrierMode::MmvCapsules { capsules, blend_k } => {
            let k = blend_k.abs();
            let items: Vec<Implicit2D> = capsules
                .iter()
                .map(|c| Implicit2D::Capsule {
                    a: c.a,
                    b: c.b,
                    radius: c.radius.abs().max(1e-4),
                })
                .collect();
            let raw = if items.is_empty() {
                Implicit2D::Circle {
                    center: [r_out * 10.0, 0.0],
                    radius: 1e-6,
                }
            } else {
                Implicit2D::SmoothUnionAll { items, k }
            };
            if k > 0.0 {
                raw.smooth_intersect(safe_annulus, k)
            } else {
                raw.intersect(safe_annulus)
            }
        }
        IpmBarrierMode::BSplinePocket {
            nu,
            nv,
            coeffs,
            theta_margin_rad,
            blend_k,
        } => {
            let margin = theta_margin_rad.abs().min(0.4 * half_sector);
            let t0 = margin;
            let t1 = (half_sector - margin).max(t0 + 1e-4);
            let bsp = Implicit2D::BSplineField2D {
                domain: BSplineDomain2D::Polar {
                    r_min: r_safe_in,
                    r_max: r_safe_out,
                    theta_min: t0,
                    theta_max: t1,
                },
                nu: (*nu).max(2),
                nv: (*nv).max(2),
                coeffs: coeffs.clone(),
            };
            let (s0, c0) = t0.sin_cos();
            let (s1, c1) = t1.sin_cos();
            let lo_plane = Implicit2D::HalfPlane {
                point: [0.0, 0.0],
                normal: [s0, -c0],
            };
            let hi_plane = Implicit2D::HalfPlane {
                point: [0.0, 0.0],
                normal: [-s1, c1],
            };
            let sector_mask = safe_annulus.intersect(lo_plane).intersect(hi_plane);
            let k = blend_k.abs();
            if k > 0.0 {
                bsp.smooth_intersect(sector_mask, k)
            } else {
                bsp.intersect(sector_mask)
            }
        }
    };

    // Combine barriers with magnet clearance pockets inside the safe annulus, then dihedral-fold
    let combined_void_half = if pocket_items.is_empty() {
        barrier_half
    } else {
        let pockets = Implicit2D::SmoothUnionAll {
            items: pocket_items,
            k: 0.0,
        };
        barrier_half.union(pockets)
    };
    let folded_barriers = Implicit2D::DihedralFold {
        inner: Box::new(combined_void_half),
        n_sectors: n_poles,
    };

    let bbox = if params.full_rotor || n_poles <= 2 {
        [[-r_out, -r_out], [r_out, r_out]]
    } else {
        let y_max = r_out * half_sector.sin();
        let x_min = (r_in * half_sector.cos()).min(r_out * half_sector.cos()).min(0.0);
        [[x_min, -y_max], [r_out, y_max]]
    };

    let mut regions = vec![
        ImplicitRegion2D {
            id: 1,
            name: "rotor_iron".to_string(),
            role: DomainRole::DesignZone,
            sdf: iron_sdf,
            bbox,
        },
        ImplicitRegion2D {
            id: 2,
            name: "flux_barriers".to_string(),
            role: DomainRole::PassiveVoid,
            sdf: folded_barriers,
            bbox,
        },
    ];

    if !mag_items.is_empty() {
        let mag_half = Implicit2D::SmoothUnionAll {
            items: mag_items,
            k: 0.0,
        };
        let folded_magnets = Implicit2D::DihedralFold {
            inner: Box::new(mag_half),
            n_sectors: n_poles,
        };
        regions.push(ImplicitRegion2D {
            id: 3,
            name: "magnets".to_string(),
            role: DomainRole::ActiveMaterial("NdFeB".to_string()),
            sdf: folded_magnets,
            bbox,
        });
    }

    MultiRegionImplicit2D::new(regions)
}

/// Computes safe circular axial cooling / lightening duct placement `(r_duct_center, r_duct_radius)`
/// [m] along each pole d-axis (`theta = 0` in the unrotated [`ipm_rotor_sector_implicit`] frame),
/// or returns `None` if the inner rotor yoke lacks full structural margin.
///
/// Guards against overlaps with the shaft bore, keyway notch, permanent magnets, Mode A MMV
/// capsules, and Mode B [`IpmBarrierMode::BSplinePocket`] level-set pockets (by sampling the
/// compiled barrier SDF across the expanded safety disk `r_duct + safe_margin`).
pub fn ipm_rotor_cooling_duct_circle(params: &IpmRotorParams) -> Option<(f64, f64)> {
    let n_poles = params.n_poles.max(2);
    let r_out = params.r_outer.abs().max(0.005);
    let r_in = params.r_inner.abs().clamp(0.001, r_out * 0.85);
    let half_sector = PI / n_poles as f64;
    let key_depth = (0.065 * r_in).clamp(0.0012, 0.0042).min(0.18 * (r_out - r_in));

    let mut r_mag_min = r_out;
    for m in &params.magnets {
        let (st, ct) = m.center_theta_rad.clamp(0.0, half_sector).sin_cos();
        let c = [m.center_r * ct, m.center_r * st];
        let (su, cu) = m.tilt_rad.sin_cos();
        let hx = 0.5 * m.length.abs() + m.clearance.abs();
        let hy = 0.5 * m.thickness.abs() + m.clearance.abs();
        for &sx in &[-1.0, 1.0] {
            for &sy in &[-1.0, 1.0] {
                let px = c[0] + sx * hx * cu - sy * hy * su;
                let py = c[1] + sx * hx * su + sy * hy * cu;
                r_mag_min = r_mag_min.min(px.hypot(py));
            }
        }
    }
    if let IpmBarrierMode::MmvCapsules { capsules, .. } = &params.barrier_mode {
        for cap in capsules {
            let rc = cap.radius.abs();
            for pt in [cap.a, cap.b] {
                r_mag_min = r_mag_min.min((pt[0].hypot(pt[1]) - rc).max(r_in));
            }
        }
    }

    let safe_margin = params
        .inner_bridge_min
        .abs()
        .max(0.0032)
        .max(key_depth + 0.0015);
    let yoke_span = r_mag_min - r_in - 2.0 * safe_margin;
    if yoke_span <= 0.0045 {
        return None;
    }

    let r_duct_center = r_in + safe_margin + 0.48 * yoke_span;
    let max_circ_r = 0.30 * r_duct_center * half_sector;
    let r_duct = (0.42 * yoke_span).min(max_circ_r).clamp(0.0018, 0.0068);

    // For free-form B-spline barrier pockets, verify Euclidean clearance >= safe_margin around
    // the candidate cooling duct by sampling the compiled barrier SDF across the expanded disk
    // `r_duct + safe_margin` (independent of B-spline gradient scaling).
    if matches!(params.barrier_mode, IpmBarrierMode::BSplinePocket { .. }) {
        let multi = ipm_rotor_sector_implicit(params);
        if let Some(bar_reg) = multi.regions.get(1) {
            let bar_sdf = &bar_reg.sdf;
            if bar_sdf.eval([r_duct_center, 0.0]) <= 0.0 {
                return None;
            }
            let r_check = r_duct + safe_margin;
            for &frac in &[0.5_f64, 1.0_f64] {
                let rr = frac * r_check;
                const N_RING: usize = 16;
                for k in 0..N_RING {
                    let ang = TAU * (k as f64) / (N_RING as f64);
                    let pt = [r_duct_center + rr * ang.cos(), rr * ang.sin()];
                    if bar_sdf.eval(pt) <= 0.0 {
                        return None;
                    }
                }
            }
        }
    }

    Some((r_duct_center, r_duct))
}

/// Builds realistic non-magnetic rotor lamination engineering cutouts (shaft keyway notch and
/// safe per-pole axial cooling / lightening ducts) as a 2D [`Implicit2D`] void SDF (`phi < 0`
/// inside cutout) in the same unrotated rotor frame as [`ipm_rotor_sector_implicit`].
///
/// Cutout sizing is conservatively bounded against the shaft bore and innermost magnet/barrier
/// envelope so structural web and bridge margins (`min_bridge`, `min_web`) are never compromised.
/// If the inner rotor yoke is too narrow (or a B-spline barrier pocket encroaches within
/// `safe_margin`), only the shaft keyway notch is emitted.
pub fn ipm_rotor_engineering_cutouts_2d(params: &IpmRotorParams) -> Implicit2D {
    let n_poles = params.n_poles.max(2);
    let r_out = params.r_outer.abs().max(0.005);
    let r_in = params.r_inner.abs().clamp(0.001, r_out * 0.85);

    // 1. DIN/ISO-style rectangular shaft keyway notch at the inner bore (theta = 0 in unrotated frame)
    //    with gently filleted corners to avoid sharp stress risers.
    let key_half_w = (0.095 * r_in).clamp(0.0018, 0.0065);
    let key_depth = (0.065 * r_in).clamp(0.0012, 0.0042).min(0.18 * (r_out - r_in));
    let key_fillet = (0.28 * key_depth).min(0.45 * key_half_w);
    let keyway = Implicit2D::RoundedRect {
        center: [r_in + 0.35 * key_depth, 0.0],
        half_extents: [0.65 * key_depth, key_half_w],
        radius: key_fillet,
        angle_rad: 0.0,
    };

    // 2. Per-pole axial cooling / lightening ducts when full radial & barrier clearance holds.
    if let Some((r_duct_center, r_duct)) = ipm_rotor_cooling_duct_circle(params) {
        let single_duct = Implicit2D::Circle {
            center: [r_duct_center, 0.0],
            radius: r_duct,
        };
        let ducts = Implicit2D::PolarArray {
            inner: Box::new(single_duct),
            n: n_poles,
        };
        keyway.union(ducts)
    } else {
        keyway
    }
}

/// Parametric specification for a 3D cast/machined ribbed gearbox housing (SI meters `[m]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearboxHousingParams {
    /// Outer housing envelope `[length_x, width_y, height_z]` [m].
    pub outer_size: [f64; 3],
    /// Outer box fillet radius [m].
    pub outer_fillet: f64,
    /// Nominal housing wall thickness [m].
    pub wall_thickness: f64,
    /// Number of vertical stiffening ribs on the `+/-Y` side walls along X.
    pub rib_count_x: usize,
    /// Number of stiffening ribs on the top wall along Y.
    pub rib_count_y: usize,
    /// Rib protrusion height beyond outer wall [m].
    pub rib_height: f64,
    /// Rib thickness [m].
    pub rib_thickness: f64,
    /// Smooth fillet blending radius `k` between ribs and outer shell [m].
    pub rib_blend_k: f64,
    /// Y coordinates of the two parallel shaft bearing axes (running along X at `z = 0`) [m].
    pub bearing_offsets_y: [f64; 2],
    /// Sharp machined bearing bore radius [m].
    pub bearing_bore_radius: f64,
    /// Outer bearing boss radius [m].
    pub bearing_boss_radius: f64,
    /// Bearing boss axial protrusion past the `+/-X` end walls [m].
    pub bearing_boss_protrusion: f64,
    /// Smooth fillet blending radius `k` between bearing bosses and housing [m].
    pub boss_blend_k: f64,
    /// Mounting flange outward width past the outer shell in X and Y [m].
    pub flange_width: f64,
    /// Bottom mounting flange thickness along Z [m].
    pub flange_thickness: f64,
    /// Bolt hole radius on the mounting flange [m].
    pub bolt_hole_radius: f64,
    /// Number of bolt holes along each `+/-Y` flange edge.
    pub bolt_count_per_side: usize,
}

impl Default for GearboxHousingParams {
    fn default() -> Self {
        Self {
            outer_size: [0.24, 0.18, 0.16],
            outer_fillet: 0.014,
            wall_thickness: 0.008,
            rib_count_x: 3,
            rib_count_y: 2,
            rib_height: 0.010,
            rib_thickness: 0.006,
            rib_blend_k: 0.004,
            bearing_offsets_y: [-0.036, 0.036],
            bearing_bore_radius: 0.020,
            bearing_boss_radius: 0.032,
            bearing_boss_protrusion: 0.012,
            boss_blend_k: 0.005,
            flange_width: 0.022,
            flange_thickness: 0.010,
            bolt_hole_radius: 0.005,
            bolt_count_per_side: 3,
        }
    }
}

/// Builds a 100% rebuild-safe 3D cast/machined ribbed EV reduction gearbox housing multi-region
/// implicit model.
///
/// Features:
/// - **Gear-contour-hugging dual intersecting cylindrical gear domes** around the input (`y0`) and
///   larger output bull-gear (`y1`) axes blended smoothly via $C^2$ cubic `smin_cubic` with a
///   draft-tapered upper crown arch and lower oil sump cradle (~2.5° cast draft silhouette).
/// - **Matching contoured dual-gear interior cavity + lower oil sump pocket** with uniform wall
///   thickness and direct opening through the bearing bores (zero trapped cavities).
/// - **Split-case mid-plane (`z = 0`) horizontal mating flange** with cast bolt bosses.
/// - **Contour-hugging external stiffening ribs** (`rib_count_x`, `rib_count_y`) and **diagonal
///   gusset ribs** radiating from the bearing bosses down to the base mounting flange.
/// - **Stepped bearing bore bosses** (outer structural collar, shoulder reinforcement ring, and
///   optional outer seal counterbore shoulder) preserving exact bearing bore centers and radii.
/// - **Bottom-front oil sump drain boss** and **bottom mounting flange** with sharp bolt holes.
pub fn ribbed_gearbox_housing_3d(params: &GearboxHousingParams) -> MultiRegionImplicit3D {
    let lx = params.outer_size[0].abs().max(0.04);
    let ly = params.outer_size[1].abs().max(0.04);
    let lz = params.outer_size[2].abs().max(0.04);
    let hx = 0.5 * lx;
    let hy = 0.5 * ly;
    let hz = 0.5 * lz;

    let min_h = hx.min(hy).min(hz);
    let wall = params.wall_thickness.abs().clamp(0.001, 0.4 * min_h);
    let fillet = params.outer_fillet.abs().clamp(0.0, 0.45 * min_h);

    let bore_r = params.bearing_bore_radius.abs().clamp(0.002, 0.45 * hy.min(hz));
    let boss_r = params
        .bearing_boss_radius
        .abs()
        .max(bore_r + 0.002)
        .min(0.8 * hy.min(hz));
    let boss_ext = params.bearing_boss_protrusion.abs().clamp(0.0, 0.5 * hx);
    let boss_k = params.boss_blend_k.abs().clamp(0.0, 0.5 * min_h);

    let y_lim = (hy - boss_r * 0.5).max(0.0);
    let y0 = params.bearing_offsets_y[0].clamp(-y_lim, y_lim);
    let y1 = params.bearing_offsets_y[1].clamp(-y_lim, y_lim);

    // Helper: X-aligned capped cylinder with exact C1-smooth circular end-edge fillet `edge_r`.
    let rounded_x_cyl = |hx_len: f64, yc: f64, zc: f64, rad: f64, edge_r: f64| -> Implicit3D {
        let r_safe = rad.max(0.002);
        let h_safe = hx_len.max(0.002);
        let e = edge_r.clamp(0.0, (r_safe - 0.001).min(h_safe - 0.001).max(0.0));
        if e > 1e-5 {
            Implicit3D::Offset {
                inner: Box::new(Implicit3D::Cylinder {
                    a: [-(h_safe - e), yc, zc],
                    b: [h_safe - e, yc, zc],
                    radius: r_safe - e,
                }),
                d: e,
            }
        } else {
            Implicit3D::Cylinder {
                a: [-h_safe, yc, zc],
                b: [h_safe, yc, zc],
                radius: r_safe,
            }
        }
    };

    // 1. Gear-contour-hugging outer shell: smaller input pinion dome (y0) + larger output
    //    bull-gear dome (y1) blended smoothly with a draft-tapered upper crown & lower oil sump.
    let r_out_0 = (0.62 * hz)
        .min(hy - y0.abs() + 0.04 * hy)
        .max(boss_r + 0.5 * wall)
        .min(0.90 * hz);
    let r_out_1 = (0.84 * hz)
        .min(hy - y1.abs() + 0.14 * hy)
        .max(boss_r + 0.8 * wall)
        .min(0.95 * hz);
    let dome_edge = fillet.min(0.32 * r_out_0).min(0.35 * hx);
    let shell_k = (0.85 * fillet).clamp(0.004, 0.018).min(0.35 * min_h);

    let pinion_dome = rounded_x_cyl(hx, y0, 0.0, r_out_0, dome_edge);
    let bull_dome = rounded_x_cyl(hx, y1, 0.0, r_out_1, dome_edge);

    // Subtle ~2.5-deg cast draft taper: upper structural crown is narrower in Y than the lower
    // oil sump cradle, sculpting an organic cast aluminum silhouette while preserving the top wall
    // at `z = +hz` and sump base at `z = -hz`.
    let draft_inset = (2.5_f64).to_radians().tan() * hz;
    let crown_hy = (0.50 * hy - 0.5 * draft_inset)
        .max(wall + 0.010)
        .min(0.72 * hy);
    let sump_hy = (0.82 * hy + 0.35 * draft_inset)
        .max(crown_hy + 0.004)
        .min(0.94 * hy);
    let crown_hz = 0.65 * hz;
    let sump_hz = 0.55 * hz;
    let crown_fillet = fillet.min(0.42 * hx.min(crown_hy).min(crown_hz));
    let sump_fillet = fillet.min(0.42 * hx.min(sump_hy).min(sump_hz));

    let upper_crown = Implicit3D::RoundedBox {
        center: [0.0, 0.0, hz - crown_hz],
        half_extents: [hx, crown_hy, crown_hz],
        radius: crown_fillet,
    };
    let sump_outer = Implicit3D::RoundedBox {
        center: [0.0, 0.0, -hz + sump_hz],
        half_extents: [hx, sump_hy, sump_hz],
        radius: sump_fillet,
    };

    let domes_outer = pinion_dome.smooth_union(bull_dome, shell_k);
    let core_spine = upper_crown.smooth_union(sump_outer, shell_k);
    let shell_core = domes_outer.smooth_union(core_spine, shell_k);

    // 2. Matching gear-contour-hugging interior cavity + lower oil sump pocket (inset by `wall`
    //    on every primitive with `cav_k <= shell_k` so uniform cast wall thickness is preserved).
    let inner_hx = (hx - wall).max(0.002);
    let r_in_0 = (r_out_0 - wall).max(bore_r + 0.001).max(0.004);
    let r_in_1 = (r_out_1 - wall).max(bore_r + 0.001).max(0.004);
    let inner_dome_edge = (dome_edge - wall).max(0.0);
    // Bound `cav_k <= 1.5 * wall` so cubic smin expansion (`<= cav_k / 6 <= 0.25 * wall`)
    // can never erode the nominal cast wall below 75% of `wall` even for large outer fillets.
    let cav_k = (shell_k - 0.35 * wall).min(1.5 * wall).clamp(0.0012, shell_k);

    let pinion_cav = rounded_x_cyl(inner_hx, y0, 0.0, r_in_0, inner_dome_edge);
    let bull_cav = rounded_x_cyl(inner_hx, y1, 0.0, r_in_1, inner_dome_edge);

    let crown_in_hy = (crown_hy - wall).max(0.002);
    let crown_in_hz = (crown_hz - 0.5 * wall).max(0.002);
    let crown_in_fillet =
        (crown_fillet - wall).max(0.0).min(0.42 * inner_hx.min(crown_in_hy).min(crown_in_hz));
    let crown_cav = Implicit3D::RoundedBox {
        center: [0.0, 0.0, (hz - wall) - crown_in_hz],
        half_extents: [inner_hx, crown_in_hy, crown_in_hz],
        radius: crown_in_fillet,
    };

    let sump_in_hy = (sump_hy - wall).max(0.002);
    let sump_in_hz = (sump_hz - 0.5 * wall).max(0.002);
    let sump_in_fillet =
        (sump_fillet - wall).max(0.0).min(0.42 * inner_hx.min(sump_in_hy).min(sump_in_hz));
    let sump_cav = Implicit3D::RoundedBox {
        center: [0.0, 0.0, (-hz + wall) + sump_in_hz],
        half_extents: [inner_hx, sump_in_hy, sump_in_hz],
        radius: sump_in_fillet,
    };

    let cavity = pinion_cav
        .smooth_union(bull_cav, cav_k)
        .smooth_union(crown_cav.smooth_union(sump_cav, cav_k), cav_k);

    // 3. Bottom mounting flange parameters (needed for gussets and split-case sizing).
    let fl_w = params.flange_width.abs().clamp(0.002, 0.6 * min_h);
    let fl_t = params.flange_thickness.abs().clamp(0.002, 0.45 * hz);

    // 4. Split-case mid-plane (`z = 0`) horizontal mating flange with cast perimeter bolt bosses.
    let split_t = (1.15 * wall).clamp(0.0065, 0.016).min(0.28 * hz);
    let split_w = (0.50 * fl_w).clamp(0.006, 0.014);
    let y_env_min = (y0 - r_out_0).min(-sump_hy);
    let y_env_max = (y1 + r_out_1).max(sump_hy);
    let split_y_min = y_env_min - split_w;
    let split_y_max = y_env_max + split_w;
    let split_yc = 0.5 * (split_y_min + split_y_max);
    let split_hy = 0.5 * (split_y_max - split_y_min);
    let split_hx = hx + 0.42 * split_w;

    let mut housing = shell_core.clone();
    let split_flange = Implicit3D::RoundedBox {
        center: [0.0, split_yc, 0.0],
        half_extents: [split_hx, split_hy, 0.5 * split_t],
        radius: (0.28 * split_t).min(0.45 * split_w),
    };
    let sb_r = (0.60 * split_w).clamp(0.005, 0.0095);
    let sb_hz = 0.5 * split_t + 0.0015;
    let mut split_bosses = Vec::with_capacity(6);
    for &fx in &[-0.68, 0.0, 0.68] {
        let bx = fx * hx;
        for by in [split_y_min + 0.35 * split_w, split_y_max - 0.35 * split_w] {
            split_bosses.push(Implicit3D::Cylinder {
                a: [bx, by, -sb_hz],
                b: [bx, by, sb_hz],
                radius: sb_r,
            });
        }
    }
    let split_asm = split_flange.union(Implicit3D::SmoothUnionAll {
        items: split_bosses,
        k: 0.0,
    });
    let split_k = (0.45 * split_t).min(boss_k).min(0.006);
    housing = if split_k > 0.0 {
        housing.smooth_union(split_asm, split_k)
    } else {
        housing.union(split_asm)
    };

    // 5. Contour-hugging external stiffening ribs (`rib_count_x`, `rib_count_y`) and diagonal
    //    gusset ribs radiating from bearing bosses down to the base mounting flange.
    let rib_t = params.rib_thickness.abs().clamp(0.001, 0.25 * min_h);
    let rib_h = params.rib_height.abs().clamp(0.0, 0.5 * min_h);
    let rib_k = params.rib_blend_k.abs().clamp(0.0, 0.5 * min_h);
    let rib_fillet = (0.25 * rib_t).min(0.4 * rib_h.max(0.001));
    let max_dome_y = y_env_min.abs().max(y_env_max.abs()).max(hy);

    if rib_h > 1e-5 && (params.rib_count_x > 0 || params.rib_count_y > 0) {
        let rib_envelope = Implicit3D::Offset {
            inner: Box::new(shell_core),
            d: rib_h,
        };
        if params.rib_count_x > 0 {
            let nx = params.rib_count_x.min(16);
            let span_x = (lx - 2.0 * fillet - 2.0 * rib_t).max(0.0);
            let mut ribs = Vec::with_capacity(nx);
            for i in 0..nx {
                let u = if nx == 1 {
                    0.5
                } else {
                    i as f64 / (nx - 1) as f64
                };
                let rx = (u - 0.5) * span_x;
                ribs.push(Implicit3D::RoundedBox {
                    center: [rx, 0.0, 0.5 * fl_t],
                    half_extents: [0.5 * rib_t, max_dome_y + rib_h + 0.01, hz - 0.5 * fl_t + rib_h],
                    radius: rib_fillet,
                });
            }
            let rib_union = Implicit3D::SmoothUnionAll { items: ribs, k: 0.0 }
                .intersect(rib_envelope.clone());
            housing = if rib_k > 0.0 {
                housing.smooth_union(rib_union, rib_k)
            } else {
                housing.union(rib_union)
            };
        }
        if params.rib_count_y > 0 {
            let ny = params.rib_count_y.min(16);
            let span_y = (2.0 * crown_hy - 2.0 * rib_t).max(0.0);
            let mut ribs = Vec::with_capacity(ny);
            for j in 0..ny {
                let v = if ny == 1 {
                    0.5
                } else {
                    j as f64 / (ny - 1) as f64
                };
                let ry = (v - 0.5) * span_y;
                ribs.push(Implicit3D::RoundedBox {
                    center: [0.0, ry, 0.52 * hz + 0.5 * rib_h],
                    half_extents: [
                        (hx - 0.45 * fillet).max(0.005),
                        0.5 * rib_t,
                        0.48 * hz + 0.5 * rib_h,
                    ],
                    radius: rib_fillet,
                });
            }
            let rib_union =
                Implicit3D::SmoothUnionAll { items: ribs, k: 0.0 }.intersect(rib_envelope);
            housing = if rib_k > 0.0 {
                housing.smooth_union(rib_union, rib_k)
            } else {
                housing.union(rib_union)
            };
        }
    }

    let fl_hx = hx + fl_w;
    let fl_hy = (hy + fl_w).max(split_y_max.abs().max(split_y_min.abs()) + 0.25 * fl_w);

    // Diagonal cast gusset ribs from bearing bosses down to base mounting flange on +/-X end walls.
    let gusset_r = (0.55 * rib_t).max(0.0032).min(0.32 * boss_r);
    let z_flange_top = -hz + fl_t;
    let mut gusset_items = Vec::with_capacity(8);
    for &sx in &[-1.0_f64, 1.0_f64] {
        for (shaft_idx, &yc) in [y0, y1].iter().enumerate() {
            let dir_y = if shaft_idx == 0 { -1.0 } else { 1.0 };
            let y_out_foot = (yc + dir_y * (0.28 * hy)).clamp(-(fl_hy - 0.5 * fl_w), fl_hy - 0.5 * fl_w);
            let y_in_foot = 0.22 * yc;
            gusset_items.push(Implicit3D::Capsule3D {
                a: [sx * (hx + 0.28 * boss_ext), yc + dir_y * 0.25 * boss_r, -0.35 * boss_r],
                b: [sx * (hx + 0.35 * fl_w), y_out_foot, z_flange_top],
                radius: gusset_r,
            });
            gusset_items.push(Implicit3D::Capsule3D {
                a: [sx * (hx + 0.22 * boss_ext), yc - dir_y * 0.20 * boss_r, -0.45 * boss_r],
                b: [sx * (hx + 0.18 * fl_w), y_in_foot, z_flange_top],
                radius: gusset_r,
            });
        }
    }
    let gussets = Implicit3D::SmoothUnionAll {
        items: gusset_items,
        k: 0.0,
    };
    let gusset_k = rib_k.max(0.0025).min(0.006);
    housing = housing.smooth_union(gussets, gusset_k);

    // 6. Stepped bearing bore bosses (outer collar + shoulder step + exact machined bearing bore
    //    + optional outer bearing-seat seal recess when boss radial wall allows).
    let mut boss_items = Vec::with_capacity(4);
    let mut bore_items = Vec::with_capacity(6);
    let shoulder_r = (boss_r + 0.25 * wall).min(0.84 * hy.min(hz));
    let radial_wall = boss_r - bore_r;
    let add_seal_recess = radial_wall >= 0.0085 && boss_ext >= 0.006;
    let recess_r = bore_r + (0.22 * radial_wall).min((radial_wall - 0.0055).max(0.0));

    for &yc in &[y0, y1] {
        // Outer structural bearing collar
        boss_items.push(Implicit3D::Cylinder {
            a: [-(hx + boss_ext), yc, 0.0],
            b: [hx + boss_ext, yc, 0.0],
            radius: boss_r,
        });
        // Stepped root reinforcement shoulder collar near end walls
        boss_items.push(Implicit3D::Cylinder {
            a: [-(hx + 0.42 * boss_ext), yc, 0.0],
            b: [hx + 0.42 * boss_ext, yc, 0.0],
            radius: shoulder_r,
        });
        // Exact machined through-bore
        bore_items.push(Implicit3D::Cylinder {
            a: [-(hx + boss_ext + 0.02), yc, 0.0],
            b: [hx + boss_ext + 0.02, yc, 0.0],
            radius: bore_r,
        });
        // Recessed outer bearing seat / lip-seal shoulder on outer 30% of boss protrusion
        if add_seal_recess && recess_r > bore_r + 0.0005 {
            let x_step = hx + 0.70 * boss_ext;
            bore_items.push(Implicit3D::Cylinder {
                a: [x_step, yc, 0.0],
                b: [hx + boss_ext + 0.02, yc, 0.0],
                radius: recess_r,
            });
            bore_items.push(Implicit3D::Cylinder {
                a: [-(hx + boss_ext + 0.02), yc, 0.0],
                b: [-x_step, yc, 0.0],
                radius: recess_r,
            });
        }
    }
    let bosses = Implicit3D::SmoothUnionAll {
        items: boss_items,
        k: 0.0,
    };
    housing = if boss_k > 0.0 {
        housing.smooth_union(bosses, boss_k)
    } else {
        housing.union(bosses)
    };

    // 7. Bottom-front oil sump drain plug boss (+X lower sump wall).
    let z_drain = (z_flange_top + (0.20 * hz).max(0.010)).min(-0.14 * hz);
    let r_drain = (0.0105_f64).min(0.16 * hz).min(0.26 * sump_hy).max(0.005);
    let drain_ext = (0.55 * boss_ext).clamp(0.005, 0.011);
    let drain_boss = Implicit3D::Cylinder {
        a: [hx - 0.004, 0.0, z_drain],
        b: [hx + drain_ext, 0.0, z_drain],
        radius: r_drain,
    };
    housing = housing.smooth_union(drain_boss, (0.45 * boss_k).clamp(0.0015, 0.004));

    // 8. Bottom mounting flange + sharp bolt holes.
    let fl_center_z = -hz + 0.5 * fl_t;
    let flange = Implicit3D::RoundedBox {
        center: [0.0, 0.0, fl_center_z],
        half_extents: [fl_hx, fl_hy, 0.5 * fl_t],
        radius: (0.25 * fl_t).min(0.5 * fl_w),
    };
    let fl_k = (0.5 * boss_k).min(0.5 * fl_t);
    housing = if fl_k > 0.0 {
        housing.smooth_union(flange, fl_k)
    } else {
        housing.union(flange)
    };

    let bolt_r = params.bolt_hole_radius.abs().clamp(0.001, 0.35 * fl_w);
    let n_bolts = params.bolt_count_per_side.clamp(1, 12);
    let mut bolt_items = Vec::with_capacity(2 * n_bolts);
    let bolt_y = (fl_hy - 0.5 * fl_w).max(sump_hy + 0.25 * fl_w);
    let bolt_span_x = (2.0 * hx).max(0.01);
    for i in 0..n_bolts {
        let u = if n_bolts == 1 {
            0.5
        } else {
            i as f64 / (n_bolts - 1) as f64
        };
        let bx = (u - 0.5) * bolt_span_x;
        for &sy in &[-1.0, 1.0] {
            bolt_items.push(Implicit3D::Cylinder {
                a: [bx, sy * bolt_y, -hz - 0.01],
                b: [bx, sy * bolt_y, -hz + fl_t + 0.01],
                radius: bolt_r,
            });
        }
    }

    let max_x = (hx + boss_ext)
        .max(hx + drain_ext)
        .max(fl_hx)
        .max(split_hx + sb_r)
        + rib_h;
    let max_y = (max_dome_y + rib_h)
        .max(fl_hy)
        .max(split_y_max.abs().max(split_y_min.abs()) + sb_r);
    let max_z = hz + rib_h;
    let bbox = [[-max_x, -max_y, -hz], [max_x, max_y, max_z]];

    MultiRegionImplicit3D::new(vec![
        ImplicitRegion3D {
            id: 1,
            name: "housing_body".to_string(),
            role: DomainRole::DesignZone,
            sdf: housing,
            bbox,
        },
        ImplicitRegion3D {
            id: 2,
            name: "interior_cavity".to_string(),
            role: DomainRole::PassiveVoid,
            sdf: cavity,
            bbox,
        },
        ImplicitRegion3D {
            id: 3,
            name: "bearing_bores".to_string(),
            role: DomainRole::PassiveVoid,
            sdf: Implicit3D::SmoothUnionAll {
                items: bore_items,
                k: 0.0,
            },
            bbox,
        },
        ImplicitRegion3D {
            id: 4,
            name: "bolt_holes".to_string(),
            role: DomainRole::PassiveVoid,
            sdf: Implicit3D::SmoothUnionAll {
                items: bolt_items,
                k: 0.0,
            },
            bbox,
        },
    ])
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smin_cubic_is_c2_continuous() {
        let k = 0.02;
        // For cubic smin, f'''(0^+) = +1/k^2 and f'''(0^-) = -1/k^2, so the centered 2nd
        // difference at d = 0 has exact truncation error eps / (3 k^2). With eps = 1e-6 and
        // k = 0.02, eps / (3 k^2) = 8.33e-4 < 1e-3 (relative error 1.67e-5) while f64 rounding
        // error stays ~3e-6.
        let eps = 1e-6;
        // Verify C0, C1, C2 continuity across d = 0 and d = k
        let eval_d = |d: f64| smin_cubic(d, 0.0, k);
        let d1 = |x: f64| (eval_d(x + eps) - eval_d(x - eps)) / (2.0 * eps);
        let d2 = |x: f64| (eval_d(x + eps) - 2.0 * eval_d(x) + eval_d(x - eps)) / (eps * eps);

        // At d = 0: f'(0) = 0.5, f''(0) = -1/k (exact analytical)
        assert!((d1(0.0) - 0.5).abs() < 1e-7);
        assert!((d2(0.0) - (-1.0 / k)).abs() < 1e-3);
        assert!((d2(0.0) - (-1.0 / k)).abs() / (1.0 / k) < 1e-4);
        assert!((d2(1e-4) - d2(-1e-4)).abs() < 1e-2);

        // At d = k: f'(k) = 0, f''(k) = 0
        assert!(d1(k).abs() < 1e-6);
        assert!(d2(k - 2.0 * eps).abs() < 0.02 / k);
        assert!(d2(k + 2.0 * eps).abs() < 1e-6);
    }

    #[test]
    fn dual64_helpers_match_finite_differences() {
        // Test smin_dual, smax_dual, sd_capsule_dual, sd_rounded_box_dual against central FD
        let h = 1e-7;
        // 1. smin_dual & smax_dual (including tie a == b)
        for &(a0, b0) in &[(0.015, 0.010), (0.010, 0.010), (-0.005, 0.002)] {
            let k = 0.02;
            let [da, db] = Dual64::<2>::vars([a0, b0]);
            let sm = smin_dual(da, db, k);
            let sx = smax_dual(da, db, k);
            let fd_a = (smin_cubic(a0 + h, b0, k) - smin_cubic(a0 - h, b0, k)) / (2.0 * h);
            let fd_b = (smin_cubic(a0, b0 + h, k) - smin_cubic(a0, b0 - h, k)) / (2.0 * h);
            assert!((sm.val - smin_cubic(a0, b0, k)).abs() < 1e-12);
            assert!((sm.grad[0] - fd_a).abs() < 1e-7);
            assert!((sm.grad[1] - fd_b).abs() < 1e-7);

            let fd_xa = (smax_cubic(a0 + h, b0, k) - smax_cubic(a0 - h, b0, k)) / (2.0 * h);
            let fd_xb = (smax_cubic(a0, b0 + h, k) - smax_cubic(a0, b0 - h, k)) / (2.0 * h);
            assert!((sx.grad[0] - fd_xa).abs() < 1e-7);
            assert!((sx.grad[1] - fd_xb).abs() < 1e-7);
        }

        // 2. sd_capsule_dual w.r.t. endpoint and radius
        let p = [0.025, 0.018];
        let a = [0.010, 0.005];
        let b = [0.040, 0.012];
        let r = 0.004;
        let [dbx, dby, dr] = Dual64::<3>::vars([b[0], b[1], r]);
        let res = sd_capsule_dual(
            [Dual64::constant(p[0]), Dual64::constant(p[1])],
            [Dual64::constant(a[0]), Dual64::constant(a[1])],
            [dbx, dby],
            dr,
        );
        let cap = |bx: f64, by: f64, rr: f64| {
            Implicit2D::Capsule {
                a,
                b: [bx, by],
                radius: rr,
            }
            .eval(p)
        };
        assert!((res.val - cap(b[0], b[1], r)).abs() < 1e-12);
        let fd_bx = (cap(b[0] + h, b[1], r) - cap(b[0] - h, b[1], r)) / (2.0 * h);
        let fd_by = (cap(b[0], b[1] + h, r) - cap(b[0], b[1] - h, r)) / (2.0 * h);
        let fd_r = (cap(b[0], b[1], r + h) - cap(b[0], b[1], r - h)) / (2.0 * h);
        assert!((res.grad[0] - fd_bx).abs() < 1e-7);
        assert!((res.grad[1] - fd_by).abs() < 1e-7);
        assert!((res.grad[2] - fd_r).abs() < 1e-7);

        // 3. sd_rounded_box_dual (corner region & interior region)
        for &pt in &[[0.032, 0.026], [0.005, 0.002], [0.028, 0.003]] {
            let c = [0.0, 0.0];
            let he = [0.020, 0.015];
            let rad = 0.004;
            let [dhx, dhy, drad] = Dual64::<3>::vars([he[0], he[1], rad]);
            let d = sd_rounded_box_dual(
                [Dual64::constant(pt[0]), Dual64::constant(pt[1])],
                [Dual64::constant(c[0]), Dual64::constant(c[1])],
                [dhx, dhy],
                drad,
            );
            let rbox = |hx: f64, hy: f64, rr: f64| {
                Implicit2D::RoundedRect {
                    center: c,
                    half_extents: [hx, hy],
                    radius: rr,
                    angle_rad: 0.0,
                }
                .eval(pt)
            };
            assert!((d.val - rbox(he[0], he[1], rad)).abs() < 1e-12);
            let fd_hx = (rbox(he[0] + h, he[1], rad) - rbox(he[0] - h, he[1], rad)) / (2.0 * h);
            let fd_hy = (rbox(he[0], he[1] + h, rad) - rbox(he[0], he[1] - h, rad)) / (2.0 * h);
            let fd_rad = (rbox(he[0], he[1], rad + h) - rbox(he[0], he[1], rad - h)) / (2.0 * h);
            assert!((d.grad[0] - fd_hx).abs() < 1e-7);
            assert!((d.grad[1] - fd_hy).abs() < 1e-7);
            assert!((d.grad[2] - fd_rad).abs() < 1e-7);
        }
    }

    #[test]
    fn primitives_curvature_and_dihedral_symmetry() {
        // Circle curvature == 1/R
        let r = 0.025;
        let circ = Implicit2D::Circle {
            center: [0.0, 0.0],
            radius: r,
        };
        let kappa = circ.curvature_2d([r, 0.0], 1e-5);
        assert!((kappa - 1.0 / r).abs() < 1e-4);

        // Sphere principal curvatures == (1/R, 1/R)
        let sph = Implicit3D::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: r,
        };
        let (k1, k2) = sph.principal_curvatures_3d([r, 0.0, 0.0], 1e-5);
        assert!((k1 - 1.0 / r).abs() < 1e-3);
        assert!((k2 - 1.0 / r).abs() < 1e-3);

        // DihedralFold symmetry check (8 sectors): p(r, theta) == p(r, -theta) == p(r, theta + pi/4)
        let folded = Implicit2D::DihedralFold {
            inner: Box::new(Implicit2D::Circle {
                center: [0.05, 0.01],
                radius: 0.005,
            }),
            n_sectors: 8,
        };
        let r0 = 0.052;
        let th: f64 = 0.17;
        let v0 = folded.eval([r0 * th.cos(), r0 * th.sin()]);
        let v_mir = folded.eval([r0 * (-th).cos(), r0 * (-th).sin()]);
        let v_rot = folded.eval([r0 * (th + PI / 4.0).cos(), r0 * (th + PI / 4.0).sin()]);
        assert!((v0 - v_mir).abs() < 1e-12);
        assert!((v0 - v_rot).abs() < 1e-12);

        // TPMS Gyroid thickness check at origin (F(0,0,0) = 0 -> phi(0) == -t/2)
        let tpms = Implicit3D::Tpms {
            kind: TpmsKind::Gyroid,
            cell_size: [0.01, 0.01, 0.01],
            thickness: 0.002,
            grade_coeffs: None,
        };
        assert!((tpms.eval([0.0, 0.0, 0.0]) - (-0.001)).abs() < 1e-12);

        // Serde round-trip
        let json = serde_json::to_string(&folded).expect("serialize Implicit2D");
        let back: Implicit2D = serde_json::from_str(&json).expect("deserialize Implicit2D");
        assert_eq!(folded, back);

        // SmoothUnionAll permutation invariance, associativity, k/6 tie match, and Dual64 AD match
        let k = 0.012;
        let vals = [0.005, -0.002, 0.001, 0.009];
        let perm1 = [0.009, 0.001, 0.005, -0.002];
        let perm2 = [-0.002, 0.009, 0.001, 0.005];
        let v0_lse = smin_lse_slice(&vals, k);
        assert!((v0_lse - smin_lse_slice(&perm1, k)).abs() < 1e-14);
        assert!((v0_lse - smin_lse_slice(&perm2, k)).abs() < 1e-14);
        assert!((smin_lse_slice(&[0.01, 0.01], k) - (0.01 - k / 6.0)).abs() < 1e-15);
        assert!((smin_lse_slice(&vals, 0.0) - (-0.002)).abs() < 1e-15);
        let dvars = Dual64::<4>::vars(vals);
        let dlse = smin_lse_dual(&dvars, k);
        assert!((dlse.val - v0_lse).abs() < 1e-14);
        let h_fd = 1e-7;
        for ax in 0..4 {
            let mut vp = vals;
            let mut vm = vals;
            vp[ax] += h_fd;
            vm[ax] -= h_fd;
            let fd = (smin_lse_slice(&vp, k) - smin_lse_slice(&vm, k)) / (2.0 * h_fd);
            assert!((dlse.grad[ax] - fd).abs() < 1e-7);
        }

        // DensityGrid2D continuity across bbox boundary when solid touches face
        let grid2 = Implicit2D::DensityGrid2D {
            origin: [0.0, 0.0],
            dx: 0.01,
            dy: 0.01,
            nx: 3,
            ny: 3,
            rho: vec![1.0; 9],
            iso: 0.5,
        };
        let eps_b = 1e-6;
        let f_in = grid2.eval([0.02 - eps_b, 0.01]);
        let f_on = grid2.eval([0.02, 0.01]);
        let f_out = grid2.eval([0.02 + eps_b, 0.01]);
        assert!((f_in - (-eps_b)).abs() < 1e-12);
        assert!(f_on.abs() < 1e-12);
        assert!((f_out - eps_b).abs() < 1e-12);

        // ArcSlot degenerate zero half_angle_rad returns exact distance to [r, 0] minus half_width
        let slot = Implicit2D::ArcSlot {
            center: [0.0, 0.0],
            radius: 0.02,
            half_angle_rad: 0.0,
            half_width: 0.002,
            angle_rad: 0.0,
        };
        assert!((slot.eval([-0.02, 0.0]) - (0.04 - 0.002)).abs() < 1e-12);
        assert!((slot.eval([0.02, 0.0]) - (-0.002)).abs() < 1e-12);
    }

    #[test]
    fn randomized_100_sample_rebuild_sanity_ipm_and_gearbox() {
        // Deterministic xorshift64 PRNG for 100-sample randomized rebuild checks
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next_u = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / ((1u64 << 53) as f64)
        };

        for sample in 0..100 {
            // --- IPM Rotor (alternating Mode A MMV capsules and Mode B B-spline) ---
            let n_poles = [4usize, 6, 8, 10, 12][sample % 5];
            let r_outer = 0.05 + 0.06 * next_u();
            let r_inner = r_outer * (0.25 + 0.30 * next_u());
            let half_sec = PI / n_poles as f64;
            let mode = if sample % 2 == 0 {
                let r1 = r_inner + (r_outer - r_inner) * (0.35 + 0.35 * next_u());
                let r2 = r_inner + (r_outer - r_inner) * (0.55 + 0.35 * next_u());
                let th1 = half_sec * (0.15 + 0.4 * next_u());
                let th2 = half_sec * (0.45 + 0.4 * next_u());
                IpmBarrierMode::MmvCapsules {
                    capsules: vec![MmvCapsule2D {
                        a: [r1 * th1.cos(), r1 * th1.sin()],
                        b: [r2 * th2.cos(), r2 * th2.sin()],
                        radius: 0.0015 + 0.003 * next_u(),
                    }],
                    blend_k: 0.0005 + 0.003 * next_u(),
                }
            } else {
                let mut coeffs = Vec::with_capacity(16);
                for _ in 0..16 {
                    coeffs.push(-0.004 + 0.008 * next_u());
                }
                IpmBarrierMode::BSplinePocket {
                    nu: 4,
                    nv: 4,
                    coeffs,
                    theta_margin_rad: 0.01 + 0.03 * next_u(),
                    blend_k: 0.0005 + 0.002 * next_u(),
                }
            };
            let rotor_params = IpmRotorParams {
                n_poles,
                r_inner,
                r_outer,
                outer_bridge_min: 0.0008 + 0.0015 * next_u(),
                inner_bridge_min: 0.002 + 0.004 * next_u(),
                magnets: vec![IpmMagnetSpec {
                    center_r: r_inner + (r_outer - r_inner) * (0.45 + 0.30 * next_u()),
                    center_theta_rad: half_sec * (0.2 + 0.5 * next_u()),
                    length: 0.008 + 0.015 * next_u(),
                    thickness: 0.002 + 0.005 * next_u(),
                    tilt_rad: 0.3 + 1.2 * next_u(),
                    clearance: 0.0001 + 0.0004 * next_u(),
                }],
                barrier_mode: mode,
                full_rotor: sample % 3 == 0,
            };
            let rotor = ipm_rotor_sector_implicit(&rotor_params);
            let r_mid = 0.5 * (r_inner + r_outer);
            for k in 0..8 {
                let ang = -half_sec + (2.0 * half_sec) * (k as f64 / 7.0);
                let p = [r_mid * ang.cos(), r_mid * ang.sin()];
                let val = rotor.effective_sdf(0.001, p);
                assert!(val.is_finite(), "rotor sample {sample} non-finite SDF");
            }
            // Bore center must be outside solid
            assert!(rotor.union_sdf([0.0, 0.0]) > 0.0);

            // --- 3D Ribbed Gearbox Housing ---
            let lx = 0.14 + 0.20 * next_u();
            let ly = 0.12 + 0.16 * next_u();
            let lz = 0.10 + 0.14 * next_u();
            let gb_params = GearboxHousingParams {
                outer_size: [lx, ly, lz],
                outer_fillet: 0.004 + 0.016 * next_u(),
                wall_thickness: 0.004 + 0.010 * next_u(),
                rib_count_x: 1 + (sample % 4),
                rib_count_y: 1 + (sample % 3),
                rib_height: 0.004 + 0.012 * next_u(),
                rib_thickness: 0.003 + 0.006 * next_u(),
                rib_blend_k: 0.001 + 0.006 * next_u(),
                bearing_offsets_y: [-0.22 * ly * (0.5 + 0.5 * next_u()), 0.22 * ly * (0.5 + 0.5 * next_u())],
                bearing_bore_radius: 0.010 + 0.015 * next_u(),
                bearing_boss_radius: 0.020 + 0.020 * next_u(),
                bearing_boss_protrusion: 0.005 + 0.015 * next_u(),
                boss_blend_k: 0.002 + 0.006 * next_u(),
                flange_width: 0.010 + 0.020 * next_u(),
                flange_thickness: 0.005 + 0.010 * next_u(),
                bolt_hole_radius: 0.002 + 0.004 * next_u(),
                bolt_count_per_side: 2 + (sample % 3),
            };
            let gb = ribbed_gearbox_housing_3d(&gb_params);
            // Center of interior cavity must be void (> 0)
            let c_val = gb.union_sdf([0.0, 0.0, 0.0]);
            assert!(c_val.is_finite() && c_val > 0.0, "gearbox sample {sample} center not void");
            // Far outside must be void (> 0)
            let far_val = gb.union_sdf([lx, ly, lz]);
            assert!(far_val.is_finite() && far_val > 0.0);
            // Inside housing top wall midpoint must be solid (< 0)
            let wall_pt = [0.0, 0.0, 0.5 * lz - 0.5 * gb_params.wall_thickness];
            let w_val = gb.union_sdf(wall_pt);
            assert!(w_val.is_finite() && w_val < 0.0, "gearbox sample {sample} wall not solid");
        }
    }

    #[test]
    fn bspline_3d_rbf_3d_and_tri_surface_sdf_analytic_grads_and_serde() {
        // 1. BSplineField3D analytical gradient & control-point sensitivities vs FD
        let (nu, nv, nw) = (4, 3, 3);
        let coeffs: Vec<f64> = (0..nu * nv * nw)
            .map(|i| -0.01 + 0.002 * (i as f64).sin() + 0.001 * (i as f64))
            .collect();
        let min = [0.0, 0.0, 0.0];
        let max = [0.08, 0.06, 0.04];
        let bsp = Implicit3D::BSplineField3D {
            min,
            max,
            nu,
            nv,
            nw,
            coeffs: coeffs.clone(),
        };
        let p = [0.031, 0.027, 0.019];
        let (val, g_ana) = eval_bspline_tensor_3d_grad(nu, nv, nw, &coeffs, min, max, p);
        assert!((val - bsp.eval(p)).abs() < 1e-14);
        let h = 1e-7;
        for ax in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[ax] += h;
            pm[ax] -= h;
            let fd = (bsp.eval(pp) - bsp.eval(pm)) / (2.0 * h);
            assert!((g_ana[ax] - fd).abs() < 1e-7, "bspline3d grad[{ax}]: {} vs {fd}", g_ana[ax]);
        }
        let sens = bspline_tensor_3d_sensitivities(nu, nv, nw, min, max, p);
        let sum_w: f64 = sens.iter().map(|&(_, w)| w).sum();
        assert!((sum_w - 1.0).abs() < 1e-12, "B-spline partition of unity failed: {sum_w}");
        for &(ci, dw) in &sens {
            let mut cp = coeffs.clone();
            cp[ci] += h;
            let mut cm = coeffs.clone();
            cm[ci] -= h;
            let vp = eval_bspline_tensor_3d(nu, nv, nw, &cp, (p[0] - min[0]) / (max[0] - min[0]), (p[1] - min[1]) / (max[1] - min[1]), (p[2] - min[2]) / (max[2] - min[2]));
            let vm = eval_bspline_tensor_3d(nu, nv, nw, &cm, (p[0] - min[0]) / (max[0] - min[0]), (p[1] - min[1]) / (max[1] - min[1]), (p[2] - min[2]) / (max[2] - min[2]));
            let fd = (vp - vm) / (2.0 * h);
            assert!((dw - fd).abs() < 1e-8);
        }

        // 2. RbfField3D analytical gradient & weight sensitivities (CompactC2 & Gaussian)
        let centers = vec![[0.01, 0.01, 0.01], [0.05, 0.03, 0.02], [0.02, 0.04, 0.03]];
        let weights = vec![-0.02, 0.015, -0.01];
        let poly = [0.005, 0.1, -0.05, 0.02];
        for kernel in [RbfKernel::CompactC2, RbfKernel::Gaussian, RbfKernel::Multiquadric] {
            let rbf = Implicit3D::RbfField3D {
                centers: centers.clone(),
                weights: weights.clone(),
                radius: 0.05,
                kernel,
                poly,
            };
            let g_ana = rbf.grad(p, 1e-6);
            for ax in 0..3 {
                let mut pp = p;
                let mut pm = p;
                pp[ax] += h;
                pm[ax] -= h;
                let fd = (rbf.eval(pp) - rbf.eval(pm)) / (2.0 * h);
                assert!((g_ana[ax] - fd).abs() < 1e-6, "rbf3d {kernel:?} grad[{ax}]");
            }
            let w_sens = rbf_3d_weight_sensitivities(&centers, 0.05, kernel, p);
            assert_eq!(w_sens.len(), centers.len());
            for k in 0..centers.len() {
                let mut wp = weights.clone();
                wp[k] += h;
                let mut wm = weights.clone();
                wm[k] -= h;
                let vp = eval_rbf_3d_grad(&centers, &wp, 0.05, kernel, poly, p).0;
                let vm = eval_rbf_3d_grad(&centers, &wm, 0.05, kernel, poly, p).0;
                assert!((w_sens[k] - (vp - vm) / (2.0 * h)).abs() < 1e-8);
            }
        }

        // 3. TriSurfaceSdf exact signed distance on unit cube [0, 0.04]^3 + serde roundtrip
        let verts = vec![
            [0.0, 0.0, 0.0],
            [0.04, 0.0, 0.0],
            [0.04, 0.04, 0.0],
            [0.0, 0.04, 0.0],
            [0.0, 0.0, 0.04],
            [0.04, 0.0, 0.04],
            [0.04, 0.04, 0.04],
            [0.0, 0.04, 0.04],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // -Z
            [4, 5, 6], [4, 6, 7], // +Z
            [0, 1, 5], [0, 5, 4], // -Y
            [2, 3, 7], [2, 7, 6], // +Y
            [0, 4, 7], [0, 7, 3], // -X
            [1, 2, 6], [1, 6, 5], // +X
        ];
        let tri_sdf = Implicit3D::from_tri_surface(verts, tris);
        assert!((tri_sdf.eval([0.02, 0.02, 0.02]) - (-0.02)).abs() < 1e-12);
        assert!((tri_sdf.eval([0.05, 0.02, 0.02]) - 0.01).abs() < 1e-12);
        assert!((tri_sdf.eval([-0.02, -0.02, -0.02]) - (3.0_f64).sqrt() * 0.02).abs() < 1e-12);

        // Serde JSON roundtrip skips BVH cache and lazily rebuilds on eval
        let json = serde_json::to_string(&tri_sdf).expect("serialize TriSurfaceSdf");
        let rt: Implicit3D = serde_json::from_str(&json).expect("deserialize TriSurfaceSdf");
        assert_eq!(tri_sdf, rt);
        assert!((rt.eval([0.02, 0.02, 0.02]) - (-0.02)).abs() < 1e-12);
    }
}

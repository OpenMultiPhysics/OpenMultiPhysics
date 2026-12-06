//! Stack-allocated forward-mode automatic differentiation (`Dual64<N>`, `DualC64<N>`) and
//! the `GradProvider` trait for analytical, adjoint, and AD sensitivity evaluation.

use num_complex::Complex64;
use std::f64::consts::LN_10;
use std::iter::{Product, Sum};
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};

/// Stack-allocated real forward-mode dual number tracking `val` and `N` partial derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual64<const N: usize> {
    pub val: f64,
    pub grad: [f64; N],
}

impl<const N: usize> Default for Dual64<N> {
    fn default() -> Self {
        Self::constant(0.0)
    }
}

impl<const N: usize> From<f64> for Dual64<N> {
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl<const N: usize> Dual64<N> {
    /// Creates a constant dual number with zero derivatives.
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, grad: [0.0; N] }
    }

    /// Creates an independent variable with unit derivative in lane `idx`.
    #[inline]
    pub fn from_var(val: f64, idx: usize) -> Self {
        assert!(idx < N, "Dual64 variable index {idx} out of bounds for N = {N}");
        let mut grad = [0.0; N];
        grad[idx] = 1.0;
        Self { val, grad }
    }

    /// Creates an array of `N` independent variables `[x_0, ..., x_{N-1}]`.
    #[inline]
    pub fn vars(vals: [f64; N]) -> [Self; N] {
        let mut out = [Self::constant(0.0); N];
        for i in 0..N {
            out[i] = Self::from_var(vals[i], i);
        }
        out
    }

    #[inline]
    fn chain(self, val: f64, deriv: f64) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            let g = self.grad[i];
            grad[i] = if g == 0.0 { 0.0 } else { deriv * g };
        }
        Self { val, grad }
    }

    #[inline]
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain(inv, -inv * inv)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let deriv = if s > 0.0 {
            0.5 / s
        } else if self.val == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        self.chain(s, deriv)
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain(e, e)
    }

    #[inline]
    pub fn ln(self) -> Self {
        self.chain(self.val.ln(), 1.0 / self.val)
    }

    #[inline]
    pub fn log10(self) -> Self {
        self.chain(self.val.log10(), 1.0 / (self.val * LN_10))
    }

    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.val.sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }

    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(s, c)
    }

    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(c, -s)
    }

    #[inline]
    pub fn tan(self) -> Self {
        let t = self.val.tan();
        let c = self.val.cos();
        self.chain(t, 1.0 / (c * c))
    }

    #[inline]
    pub fn asin(self) -> Self {
        self.chain(self.val.asin(), 1.0 / (1.0 - self.val * self.val).sqrt())
    }

    #[inline]
    pub fn acos(self) -> Self {
        self.chain(self.val.acos(), -1.0 / (1.0 - self.val * self.val).sqrt())
    }

    #[inline]
    pub fn atan(self) -> Self {
        self.chain(self.val.atan(), 1.0 / (1.0 + self.val * self.val))
    }

    #[inline]
    pub fn sinh(self) -> Self {
        self.chain(self.val.sinh(), self.val.cosh())
    }

    #[inline]
    pub fn cosh(self) -> Self {
        self.chain(self.val.cosh(), self.val.sinh())
    }

    #[inline]
    pub fn tanh(self) -> Self {
        let th = self.val.tanh();
        self.chain(th, 1.0 - th * th)
    }

    #[inline]
    pub fn powf(self, n: f64) -> Self {
        if n == 0.0 {
            return Self::constant(1.0);
        }
        if (n - 1.0).abs() == 0.0 {
            return self;
        }
        let val = self.val.powf(n);
        let deriv = n * self.val.powf(n - 1.0);
        self.chain(val, deriv)
    }

    #[inline]
    pub fn pow_dual(self, p: Self) -> Self {
        if p.grad.iter().all(|&g| g == 0.0) {
            return self.powf(p.val);
        }
        let val = self.val.powf(p.val);
        let d_base = if p.val == 0.0 {
            0.0
        } else if p.val == 1.0 {
            1.0
        } else {
            p.val * self.val.powf(p.val - 1.0)
        };
        let ln_self = self.val.ln();
        let mut grad = [0.0; N];
        for i in 0..N {
            let gb = if self.grad[i] == 0.0 { 0.0 } else { d_base * self.grad[i] };
            let ge = if p.grad[i] == 0.0 || (self.val == 0.0 && p.val > 0.0) {
                0.0
            } else if self.val < 0.0 {
                f64::NAN
            } else {
                val * ln_self * p.grad[i]
            };
            grad[i] = gb + ge;
        }
        Self { val, grad }
    }

    #[inline]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        if n == 1 {
            return self;
        }
        let val = self.val.powi(n);
        let deriv = if n == i32::MIN {
            (n as f64) * (val / self.val)
        } else {
            (n as f64) * self.val.powi(n - 1)
        };
        self.chain(val, deriv)
    }

    #[inline]
    pub fn abs(self) -> Self {
        let sgn = if self.val > 0.0 {
            1.0
        } else if self.val < 0.0 {
            -1.0
        } else {
            0.0
        };
        self.chain(self.val.abs(), sgn)
    }

    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let r = self.val.hypot(other.val);
        if r == 0.0 {
            return Self::constant(0.0);
        }
        let dx = self.val / r;
        let dy = other.val / r;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = dx * self.grad[i] + dy * other.grad[i];
        }
        Self { val: r, grad }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        if other.val.is_nan() {
            return self;
        }
        if self.val.is_nan() {
            return other;
        }
        if self.val > other.val {
            self
        } else if other.val > self.val {
            other
        } else {
            let mut grad = [0.0; N];
            for i in 0..N {
                grad[i] = 0.5 * (self.grad[i] + other.grad[i]);
            }
            Self { val: self.val, grad }
        }
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        if other.val.is_nan() {
            return self;
        }
        if self.val.is_nan() {
            return other;
        }
        if self.val < other.val {
            self
        } else if other.val < self.val {
            other
        } else {
            let mut grad = [0.0; N];
            for i in 0..N {
                grad[i] = 0.5 * (self.grad[i] + other.grad[i]);
            }
            Self { val: self.val, grad }
        }
    }

    /// Computes `atan2(self, x)` (`atan2(y, x)`) with overflow-safe scaling.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let val = self.val.atan2(x.val);
        let scale = self.val.abs().max(x.val.abs());
        if scale == 0.0 || !scale.is_finite() {
            return Self::constant(val);
        }
        let ys = self.val / scale;
        let xs = x.val / scale;
        let denom = scale * (xs * xs + ys * ys);
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = (xs * self.grad[i] - ys * x.grad[i]) / denom;
        }
        Self { val, grad }
    }

    #[inline]
    pub fn clamp(self, lo: f64, hi: f64) -> Self {
        if self.val <= lo {
            Self::constant(lo)
        } else if self.val >= hi {
            Self::constant(hi)
        } else {
            self
        }
    }
}

impl<const N: usize> Neg for Dual64<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = -self.grad[i];
        }
        Self { val: -self.val, grad }
    }
}

impl<const N: usize> Neg for &Dual64<N> {
    type Output = Dual64<N>;
    #[inline]
    fn neg(self) -> Dual64<N> {
        -(*self)
    }
}

impl<const N: usize> Add for Dual64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] + rhs.grad[i];
        }
        Self { val: self.val + rhs.val, grad }
    }
}

impl<const N: usize> Sub for Dual64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] - rhs.grad[i];
        }
        Self { val: self.val - rhs.val, grad }
    }
}

impl<const N: usize> Mul for Dual64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] * rhs.val + self.val * rhs.grad[i];
        }
        Self { val: self.val * rhs.val, grad }
    }
}

impl<const N: usize> Div for Dual64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.val;
        let val = self.val * inv;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = (self.grad[i] - val * rhs.grad[i]) * inv;
        }
        Self { val, grad }
    }
}

macro_rules! impl_dual64_ref_ops {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident) => {
        impl<const N: usize> $trait<&Dual64<N>> for Dual64<N> {
            type Output = Dual64<N>;
            #[inline]
            fn $method(self, rhs: &Dual64<N>) -> Dual64<N> {
                self.$method(*rhs)
            }
        }
        impl<const N: usize> $trait<Dual64<N>> for &Dual64<N> {
            type Output = Dual64<N>;
            #[inline]
            fn $method(self, rhs: Dual64<N>) -> Dual64<N> {
                (*self).$method(rhs)
            }
        }
        impl<const N: usize> $trait<&Dual64<N>> for &Dual64<N> {
            type Output = Dual64<N>;
            #[inline]
            fn $method(self, rhs: &Dual64<N>) -> Dual64<N> {
                (*self).$method(*rhs)
            }
        }
        impl<const N: usize> $assign_trait<Dual64<N>> for Dual64<N> {
            #[inline]
            fn $assign_method(&mut self, rhs: Dual64<N>) {
                *self = (*self).$method(rhs);
            }
        }
        impl<const N: usize> $assign_trait<&Dual64<N>> for Dual64<N> {
            #[inline]
            fn $assign_method(&mut self, rhs: &Dual64<N>) {
                *self = (*self).$method(*rhs);
            }
        }
    };
}

impl_dual64_ref_ops!(Add, add, AddAssign, add_assign);
impl_dual64_ref_ops!(Sub, sub, SubAssign, sub_assign);
impl_dual64_ref_ops!(Mul, mul, MulAssign, mul_assign);
impl_dual64_ref_ops!(Div, div, DivAssign, div_assign);

impl<const N: usize> Add<f64> for Dual64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self { val: self.val + rhs, grad: self.grad }
    }
}

impl<const N: usize> Add<Dual64<N>> for f64 {
    type Output = Dual64<N>;
    #[inline]
    fn add(self, rhs: Dual64<N>) -> Dual64<N> {
        Dual64 { val: self + rhs.val, grad: rhs.grad }
    }
}

impl<const N: usize> AddAssign<f64> for Dual64<N> {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl<const N: usize> Sub<f64> for Dual64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self { val: self.val - rhs, grad: self.grad }
    }
}

impl<const N: usize> Sub<Dual64<N>> for f64 {
    type Output = Dual64<N>;
    #[inline]
    fn sub(self, rhs: Dual64<N>) -> Dual64<N> {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = -rhs.grad[i];
        }
        Dual64 { val: self - rhs.val, grad }
    }
}

impl<const N: usize> SubAssign<f64> for Dual64<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl<const N: usize> Mul<f64> for Dual64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] * rhs;
        }
        Self { val: self.val * rhs, grad }
    }
}

impl<const N: usize> Mul<Dual64<N>> for f64 {
    type Output = Dual64<N>;
    #[inline]
    fn mul(self, rhs: Dual64<N>) -> Dual64<N> {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self * rhs.grad[i];
        }
        Dual64 { val: self * rhs.val, grad }
    }
}

impl<const N: usize> MulAssign<f64> for Dual64<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        for i in 0..N {
            self.grad[i] *= rhs;
        }
    }
}

impl<const N: usize> Div<f64> for Dual64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        let inv = 1.0 / rhs;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] * inv;
        }
        Self { val: self.val / rhs, grad }
    }
}

impl<const N: usize> Div<Dual64<N>> for f64 {
    type Output = Dual64<N>;
    #[inline]
    fn div(self, rhs: Dual64<N>) -> Dual64<N> {
        let inv = 1.0 / rhs.val;
        let val = self * inv;
        let factor = -val * inv;
        let mut grad = [0.0; N];
        for i in 0..N {
            let g = rhs.grad[i];
            grad[i] = if g == 0.0 { 0.0 } else { factor * g };
        }
        Dual64 { val, grad }
    }
}

impl<const N: usize> DivAssign<f64> for Dual64<N> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        let inv = 1.0 / rhs;
        self.val /= rhs;
        for i in 0..N {
            self.grad[i] *= inv;
        }
    }
}

macro_rules! impl_dual64_scalar_ref_ops {
    ($trait:ident, $method:ident) => {
        impl<const N: usize> $trait<f64> for &Dual64<N> {
            type Output = Dual64<N>;
            #[inline]
            fn $method(self, rhs: f64) -> Dual64<N> {
                (*self).$method(rhs)
            }
        }
        impl<const N: usize> $trait<&Dual64<N>> for f64 {
            type Output = Dual64<N>;
            #[inline]
            fn $method(self, rhs: &Dual64<N>) -> Dual64<N> {
                self.$method(*rhs)
            }
        }
    };
}

impl_dual64_scalar_ref_ops!(Add, add);
impl_dual64_scalar_ref_ops!(Sub, sub);
impl_dual64_scalar_ref_ops!(Mul, mul);
impl_dual64_scalar_ref_ops!(Div, div);

impl<const N: usize> Sum for Dual64<N> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(0.0), |acc, x| acc + x)
    }
}

impl<'a, const N: usize> Sum<&'a Dual64<N>> for Dual64<N> {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::constant(0.0), |acc, &x| acc + x)
    }
}

impl<const N: usize> Product for Dual64<N> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(1.0), |acc, x| acc * x)
    }
}

impl<'a, const N: usize> Product<&'a Dual64<N>> for Dual64<N> {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::constant(1.0), |acc, &x| acc * x)
    }
}

/// Stack-allocated complex forward-mode dual number for frequency-domain derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualC64<const N: usize> {
    pub re: Dual64<N>,
    pub im: Dual64<N>,
}

impl<const N: usize> Default for DualC64<N> {
    fn default() -> Self {
        Self::constant(0.0, 0.0)
    }
}

impl<const N: usize> From<f64> for DualC64<N> {
    fn from(re: f64) -> Self {
        Self::constant(re, 0.0)
    }
}

impl<const N: usize> From<Dual64<N>> for DualC64<N> {
    fn from(re: Dual64<N>) -> Self {
        Self::from_real(re)
    }
}

impl<const N: usize> From<Complex64> for DualC64<N> {
    fn from(c: Complex64) -> Self {
        Self::constant(c.re, c.im)
    }
}

impl<const N: usize> DualC64<N> {
    #[inline]
    pub const fn new(re: Dual64<N>, im: Dual64<N>) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn constant(re: f64, im: f64) -> Self {
        Self {
            re: Dual64::constant(re),
            im: Dual64::constant(im),
        }
    }

    #[inline]
    pub const fn from_real(re: Dual64<N>) -> Self {
        Self {
            re,
            im: Dual64::constant(0.0),
        }
    }

    #[inline]
    pub const fn i() -> Self {
        Self::constant(0.0, 1.0)
    }

    #[inline]
    pub fn from_polar(r: Dual64<N>, theta: Dual64<N>) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: r * c, im: r * s }
    }

    #[inline]
    pub fn value(&self) -> Complex64 {
        Complex64::new(self.re.val, self.im.val)
    }

    #[inline]
    pub fn norm_sq(self) -> Dual64<N> {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> Dual64<N> {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> Dual64<N> {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn inv(self) -> Self {
        1.0_f64 / self
    }

    #[inline]
    pub fn exp(self) -> Self {
        let ea = self.re.exp();
        let (sb, cb) = self.im.sin_cos();
        Self {
            re: ea * cb,
            im: ea * sb,
        }
    }

    #[inline]
    pub fn sin(self) -> Self {
        let (sa, ca) = self.re.sin_cos();
        Self {
            re: sa * self.im.cosh(),
            im: ca * self.im.sinh(),
        }
    }

    #[inline]
    pub fn cos(self) -> Self {
        let (sa, ca) = self.re.sin_cos();
        Self {
            re: ca * self.im.cosh(),
            im: -(sa * self.im.sinh()),
        }
    }
}

impl<const N: usize> Neg for DualC64<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<const N: usize> Neg for &DualC64<N> {
    type Output = DualC64<N>;
    #[inline]
    fn neg(self) -> DualC64<N> {
        -(*self)
    }
}

impl<const N: usize> Add for DualC64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<const N: usize> Sub for DualC64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<const N: usize> Mul for DualC64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<const N: usize> Div for DualC64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Overflow-safe Smith's formula lifted to Dual64<N>
        if rhs.re.val.abs() >= rhs.im.val.abs() {
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / den,
                im: (self.im - self.re * r) / den,
            }
        } else {
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / den,
                im: (self.im * r - self.re) / den,
            }
        }
    }
}

macro_rules! impl_dualc64_ref_ops {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident) => {
        impl<const N: usize> $trait<&DualC64<N>> for DualC64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: &DualC64<N>) -> DualC64<N> {
                self.$method(*rhs)
            }
        }
        impl<const N: usize> $trait<DualC64<N>> for &DualC64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: DualC64<N>) -> DualC64<N> {
                (*self).$method(rhs)
            }
        }
        impl<const N: usize> $trait<&DualC64<N>> for &DualC64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: &DualC64<N>) -> DualC64<N> {
                (*self).$method(*rhs)
            }
        }
        impl<const N: usize> $assign_trait<DualC64<N>> for DualC64<N> {
            #[inline]
            fn $assign_method(&mut self, rhs: DualC64<N>) {
                *self = (*self).$method(rhs);
            }
        }
        impl<const N: usize> $assign_trait<&DualC64<N>> for DualC64<N> {
            #[inline]
            fn $assign_method(&mut self, rhs: &DualC64<N>) {
                *self = (*self).$method(*rhs);
            }
        }
    };
}

impl_dualc64_ref_ops!(Add, add, AddAssign, add_assign);
impl_dualc64_ref_ops!(Sub, sub, SubAssign, sub_assign);
impl_dualc64_ref_ops!(Mul, mul, MulAssign, mul_assign);
impl_dualc64_ref_ops!(Div, div, DivAssign, div_assign);

// Dedicated DualC64<N> <-> f64 operators
impl<const N: usize> Add<f64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self { re: self.re + rhs, im: self.im }
    }
}

impl<const N: usize> Add<DualC64<N>> for f64 {
    type Output = DualC64<N>;
    #[inline]
    fn add(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self + rhs.re, im: rhs.im }
    }
}

impl<const N: usize> AddAssign<f64> for DualC64<N> {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.re += rhs;
    }
}

impl<const N: usize> Sub<f64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self { re: self.re - rhs, im: self.im }
    }
}

impl<const N: usize> Sub<DualC64<N>> for f64 {
    type Output = DualC64<N>;
    #[inline]
    fn sub(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self - rhs.re, im: -rhs.im }
    }
}

impl<const N: usize> SubAssign<f64> for DualC64<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.re -= rhs;
    }
}

impl<const N: usize> Mul<f64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self { re: self.re * rhs, im: self.im * rhs }
    }
}

impl<const N: usize> Mul<DualC64<N>> for f64 {
    type Output = DualC64<N>;
    #[inline]
    fn mul(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self * rhs.re, im: self * rhs.im }
    }
}

impl<const N: usize> MulAssign<f64> for DualC64<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

impl<const N: usize> Div<f64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self { re: self.re / rhs, im: self.im / rhs }
    }
}

impl<const N: usize> Div<DualC64<N>> for f64 {
    type Output = DualC64<N>;
    #[inline]
    fn div(self, rhs: DualC64<N>) -> DualC64<N> {
        if rhs.im.val == 0.0 && rhs.im.grad.iter().all(|&g| g == 0.0) {
            return DualC64::from_real(self / rhs.re);
        }
        if rhs.re.val.abs() >= rhs.im.val.abs() {
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            DualC64 {
                re: self / den,
                im: (-self * r) / den,
            }
        } else {
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            DualC64 {
                re: (self * r) / den,
                im: -self / den,
            }
        }
    }
}

impl<const N: usize> DivAssign<f64> for DualC64<N> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.re /= rhs;
        self.im /= rhs;
    }
}

// Dedicated DualC64<N> <-> Dual64<N> operators
impl<const N: usize> Add<Dual64<N>> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Dual64<N>) -> Self {
        Self { re: self.re + rhs, im: self.im }
    }
}

impl<const N: usize> Add<DualC64<N>> for Dual64<N> {
    type Output = DualC64<N>;
    #[inline]
    fn add(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self + rhs.re, im: rhs.im }
    }
}

impl<const N: usize> AddAssign<Dual64<N>> for DualC64<N> {
    #[inline]
    fn add_assign(&mut self, rhs: Dual64<N>) {
        self.re += rhs;
    }
}

impl<const N: usize> Sub<Dual64<N>> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Dual64<N>) -> Self {
        Self { re: self.re - rhs, im: self.im }
    }
}

impl<const N: usize> Sub<DualC64<N>> for Dual64<N> {
    type Output = DualC64<N>;
    #[inline]
    fn sub(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self - rhs.re, im: -rhs.im }
    }
}

impl<const N: usize> SubAssign<Dual64<N>> for DualC64<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Dual64<N>) {
        self.re -= rhs;
    }
}

impl<const N: usize> Mul<Dual64<N>> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Dual64<N>) -> Self {
        Self { re: self.re * rhs, im: self.im * rhs }
    }
}

impl<const N: usize> Mul<DualC64<N>> for Dual64<N> {
    type Output = DualC64<N>;
    #[inline]
    fn mul(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self * rhs.re, im: self * rhs.im }
    }
}

impl<const N: usize> MulAssign<Dual64<N>> for DualC64<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Dual64<N>) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

impl<const N: usize> Div<Dual64<N>> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Dual64<N>) -> Self {
        Self { re: self.re / rhs, im: self.im / rhs }
    }
}

impl<const N: usize> Div<DualC64<N>> for Dual64<N> {
    type Output = DualC64<N>;
    #[inline]
    fn div(self, rhs: DualC64<N>) -> DualC64<N> {
        if rhs.im.val == 0.0 && rhs.im.grad.iter().all(|&g| g == 0.0) {
            return DualC64::from_real(self / rhs.re);
        }
        if rhs.re.val.abs() >= rhs.im.val.abs() {
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            DualC64 {
                re: self / den,
                im: -(self * r) / den,
            }
        } else {
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            DualC64 {
                re: (self * r) / den,
                im: -self / den,
            }
        }
    }
}

impl<const N: usize> DivAssign<Dual64<N>> for DualC64<N> {
    #[inline]
    fn div_assign(&mut self, rhs: Dual64<N>) {
        self.re /= rhs;
        self.im /= rhs;
    }
}

// Dedicated DualC64<N> <-> Complex64 operators
impl<const N: usize> Add<Complex64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Complex64) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl<const N: usize> Add<DualC64<N>> for Complex64 {
    type Output = DualC64<N>;
    #[inline]
    fn add(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl<const N: usize> AddAssign<Complex64> for DualC64<N> {
    #[inline]
    fn add_assign(&mut self, rhs: Complex64) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<const N: usize> Sub<Complex64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Complex64) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl<const N: usize> Sub<DualC64<N>> for Complex64 {
    type Output = DualC64<N>;
    #[inline]
    fn sub(self, rhs: DualC64<N>) -> DualC64<N> {
        DualC64 { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl<const N: usize> SubAssign<Complex64> for DualC64<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Complex64) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<const N: usize> Mul<Complex64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Complex64) -> Self {
        if rhs.im == 0.0 {
            Self { re: self.re * rhs.re, im: self.im * rhs.re }
        } else if rhs.re == 0.0 {
            Self { re: -self.im * rhs.im, im: self.re * rhs.im }
        } else {
            Self {
                re: self.re * rhs.re - self.im * rhs.im,
                im: self.re * rhs.im + self.im * rhs.re,
            }
        }
    }
}

impl<const N: usize> Mul<DualC64<N>> for Complex64 {
    type Output = DualC64<N>;
    #[inline]
    fn mul(self, rhs: DualC64<N>) -> DualC64<N> {
        rhs * self
    }
}

impl<const N: usize> MulAssign<Complex64> for DualC64<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Complex64) {
        *self = *self * rhs;
    }
}

impl<const N: usize> Div<Complex64> for DualC64<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Complex64) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            if rhs.im == 0.0 {
                return Self { re: self.re / rhs.re, im: self.im / rhs.re };
            }
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / den,
                im: (self.im - self.re * r) / den,
            }
        } else {
            if rhs.re == 0.0 {
                return Self { re: self.im / rhs.im, im: -self.re / rhs.im };
            }
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / den,
                im: (self.im * r - self.re) / den,
            }
        }
    }
}

impl<const N: usize> Div<DualC64<N>> for Complex64 {
    type Output = DualC64<N>;
    #[inline]
    fn div(self, rhs: DualC64<N>) -> DualC64<N> {
        if self.im == 0.0 {
            return self.re / rhs;
        }
        if rhs.im.val == 0.0 && rhs.im.grad.iter().all(|&g| g == 0.0) {
            return DualC64 {
                re: self.re / rhs.re,
                im: self.im / rhs.re,
            };
        }
        if rhs.re.val.abs() >= rhs.im.val.abs() {
            let r = rhs.im / rhs.re;
            let den = rhs.re + rhs.im * r;
            if self.re == 0.0 {
                DualC64 {
                    re: (self.im * r) / den,
                    im: self.im / den,
                }
            } else {
                DualC64 {
                    re: (self.re + self.im * r) / den,
                    im: (self.im - self.re * r) / den,
                }
            }
        } else {
            let r = rhs.re / rhs.im;
            let den = rhs.im + rhs.re * r;
            if self.re == 0.0 {
                DualC64 {
                    re: self.im / den,
                    im: (self.im * r) / den,
                }
            } else {
                DualC64 {
                    re: (self.re * r + self.im) / den,
                    im: (self.im * r - self.re) / den,
                }
            }
        }
    }
}

impl<const N: usize> DivAssign<Complex64> for DualC64<N> {
    #[inline]
    fn div_assign(&mut self, rhs: Complex64) {
        *self = *self / rhs;
    }
}

macro_rules! impl_dualc64_scalar_ref_ops {
    ($trait:ident, $method:ident, $scalar:ty) => {
        impl<const N: usize> $trait<$scalar> for &DualC64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: $scalar) -> DualC64<N> {
                (*self).$method(rhs)
            }
        }
        impl<const N: usize> $trait<&DualC64<N>> for $scalar {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: &DualC64<N>) -> DualC64<N> {
                self.$method(*rhs)
            }
        }
    };
}

macro_rules! impl_dualc64_dual64_ref_ops {
    ($trait:ident, $method:ident) => {
        impl<const N: usize> $trait<Dual64<N>> for &DualC64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: Dual64<N>) -> DualC64<N> {
                (*self).$method(rhs)
            }
        }
        impl<const N: usize> $trait<&DualC64<N>> for Dual64<N> {
            type Output = DualC64<N>;
            #[inline]
            fn $method(self, rhs: &DualC64<N>) -> DualC64<N> {
                self.$method(*rhs)
            }
        }
    };
}

impl_dualc64_scalar_ref_ops!(Add, add, f64);
impl_dualc64_scalar_ref_ops!(Sub, sub, f64);
impl_dualc64_scalar_ref_ops!(Mul, mul, f64);
impl_dualc64_scalar_ref_ops!(Div, div, f64);
impl_dualc64_dual64_ref_ops!(Add, add);
impl_dualc64_dual64_ref_ops!(Sub, sub);
impl_dualc64_dual64_ref_ops!(Mul, mul);
impl_dualc64_dual64_ref_ops!(Div, div);
impl_dualc64_scalar_ref_ops!(Add, add, Complex64);
impl_dualc64_scalar_ref_ops!(Sub, sub, Complex64);
impl_dualc64_scalar_ref_ops!(Mul, mul, Complex64);
impl_dualc64_scalar_ref_ops!(Div, div, Complex64);

impl<const N: usize> Sum for DualC64<N> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(0.0, 0.0), |acc, x| acc + x)
    }
}

impl<const N: usize> Product for DualC64<N> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(1.0, 0.0), |acc, x| acc * x)
    }
}

/// Sensitivity provider returning `(f, grad_f, con_vals, jac_g)` at physical design point `x`.
pub trait GradProvider {
    fn eval_with_grad(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>), String>;
}

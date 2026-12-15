//! Weak-form description of scalar coefficient-form PDEs, their boundary conditions and the
//! scalar type of the assembly (plain `f64`, or `Dual64` for forward sensitivities).
//!
//! # Coefficient form (SI)
//!
//! For the unknown u(x, t) on Ω ⊂ R^d (d = 2 or 3):
//!
//! ```text
//!   d_a ∂u/∂t − ∇·(c ∇u) + β·∇u + a u = f                     in Ω
//!   u = r                                                     on Γ_D   (Dirichlet)
//!   n·(c ∇u) = g                                              on Γ_N   (Neumann: inward flux)
//!   n·(c ∇u) = q (u_∞ − u)   i.e.  n·(c∇u) + q u = q u_∞      on Γ_R   (Robin)
//! ```
//!
//! with n the outward unit normal. This is the coefficient form of a scalar convection–diffusion–reaction
//! problem, the standard elliptic form of Ern & Guermond (2004, "Theory and Practice of Finite
//! Elements", §3.1). The sign is chosen so that c > 0 and a ≥ 0 give a
//! coercive problem; a = −k² gives the Helmholtz equation −∇·(c∇u) − k²u = f. Unset boundaries are
//! natural (zero flux). Typical readings:
//!
//! | physics | u | c | a | f | d_a | g |
//! |---|---|---|---|---|---|---|
//! | heat conduction | T [K] | k [W/(m·K)] | 0 | q̇ [W/m³] | ρc_p [J/(m³·K)] | heat flux in [W/m²] |
//! | electrostatics | V [V] | ε [F/m] | 0 | ρ_free [C/m³] | – | surface charge [C/m²] |
//! | acoustics | p [Pa] | 1 | −(ω/c₀)² | source | 1/c₀² [s²/m²] | ρ₀ ∂v_n/∂t inward |
//!
//! Weak form (Galerkin, test function v vanishing on Γ_D):
//!
//! ```text
//!   ∫ d_a ∂u/∂t v + ∫ c ∇u·∇v + ∫ (β·∇u) v + ∫ a u v + ∫_ΓR q u v = ∫ f v + ∫_ΓN g v + ∫_ΓR q u_∞ v
//! ```
//!
//! Eigenproblems: −∇·(c∇u) + a u = λ d_a u with homogeneous boundary conditions (Dirichlet, zero
//! flux or Robin), i.e. K x = λ M x with K, M symmetric (β = 0).

use crate::opt::ad::Dual64;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};
use std::sync::Arc;

/// Scalar type of the assembly: `f64`, or `Dual64<N>` to carry derivatives of the coefficients with
/// respect to N parameters through the element matrices (forward-mode sensitivities).
pub trait FeScalar:
    Copy
    + Default
    + Send
    + Sync
    + From<f64>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + 'static
{
    /// The value (real part) of the number.
    fn re(self) -> f64;
    /// Derivative lane i (0 for plain numbers).
    fn lane(self, i: usize) -> f64;
    /// Number of derivative lanes.
    const LANES: usize;
    /// Elementary function of the number (derivatives by the chain rule for dual numbers), used by the
    /// expression weak forms of [`super::weakform_ast`].
    fn math(self, f: MathFn) -> Self;
}

/// Elementary functions available in weak-form expressions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MathFn {
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    Sqrt,
    Tanh,
    Abs,
    /// x^p with a constant real exponent
    Powf(f64),
}

impl FeScalar for f64 {
    #[inline]
    fn re(self) -> f64 {
        self
    }
    #[inline]
    fn lane(self, _i: usize) -> f64 {
        0.0
    }
    const LANES: usize = 0;
    fn math(self, f: MathFn) -> Self {
        match f {
            MathFn::Sin => f64::sin(self),
            MathFn::Cos => f64::cos(self),
            MathFn::Tan => f64::tan(self),
            MathFn::Exp => f64::exp(self),
            MathFn::Ln => f64::ln(self),
            MathFn::Sqrt => f64::sqrt(self),
            MathFn::Tanh => f64::tanh(self),
            MathFn::Abs => f64::abs(self),
            MathFn::Powf(p) => f64::powf(self, p),
        }
    }
}

impl<const N: usize> FeScalar for Dual64<N> {
    #[inline]
    fn re(self) -> f64 {
        self.val
    }
    #[inline]
    fn lane(self, i: usize) -> f64 {
        self.grad[i]
    }
    const LANES: usize = N;
    fn math(self, f: MathFn) -> Self {
        match f {
            MathFn::Sin => Dual64::sin(self),
            MathFn::Cos => Dual64::cos(self),
            MathFn::Tan => Dual64::tan(self),
            MathFn::Exp => Dual64::exp(self),
            MathFn::Ln => Dual64::ln(self),
            MathFn::Sqrt => Dual64::sqrt(self),
            MathFn::Tanh => Dual64::tanh(self),
            MathFn::Abs => Dual64::abs(self),
            MathFn::Powf(p) => Dual64::powf(self, p),
        }
    }
}

/// Point data for coefficient evaluation: position [m], cell region, time [s].
#[derive(Clone, Copy, Debug)]
pub struct At {
    pub x: [f64; 3],
    pub region: u32,
    pub t: f64,
}

/// Field function of a coefficient.
pub type CoefFn<T> = Arc<dyn Fn(&At) -> T + Send + Sync>;

/// A coefficient: constant, one value per region, or a function of position, region and time.
#[derive(Clone)]
pub enum Coef<T: FeScalar> {
    Const(T),
    Region(Vec<T>),
    Field(CoefFn<T>),
}

impl<T: FeScalar> Coef<T> {
    pub fn zero() -> Self {
        Coef::Const(T::from(0.0))
    }
    pub fn constant(v: f64) -> Self {
        Coef::Const(T::from(v))
    }
    pub fn field(f: impl Fn(&At) -> T + Send + Sync + 'static) -> Self {
        Coef::Field(Arc::new(f))
    }
    #[inline]
    pub fn at(&self, p: &At) -> T {
        match self {
            Coef::Const(v) => *v,
            Coef::Region(v) => v.get(p.region as usize).or(v.last()).copied().unwrap_or_default(),
            Coef::Field(f) => f(p),
        }
    }
    /// Whether the coefficient is identically zero (skips its assembly).
    pub fn is_zero(&self) -> bool {
        match self {
            Coef::Const(v) => v.re() == 0.0 && (0..T::LANES).all(|i| v.lane(i) == 0.0),
            Coef::Region(v) => v.iter().all(|x| x.re() == 0.0 && (0..T::LANES).all(|i| x.lane(i) == 0.0)),
            Coef::Field(_) => false,
        }
    }
    /// Whether the coefficient depends on time (fields are assumed to).
    pub fn time_dependent(&self) -> bool {
        matches!(self, Coef::Field(_))
    }
}

impl<T: FeScalar> std::fmt::Debug for Coef<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Coef::Const(v) => write!(f, "Const({})", v.re()),
            Coef::Region(v) => write!(f, "Region({:?})", v.iter().map(|x| x.re()).collect::<Vec<_>>()),
            Coef::Field(_) => write!(f, "Field(..)"),
        }
    }
}

/// Boundary condition on the facets of one boundary tag.
#[derive(Clone, Debug)]
pub enum Bc<T: FeScalar> {
    /// u = r
    Dirichlet(Coef<T>),
    /// n·(c∇u) = g (inward flux)
    Neumann(Coef<T>),
    /// n·(c∇u) = q (u_∞ − u)
    Robin { q: Coef<T>, u_inf: Coef<T> },
}

/// Scalar coefficient-form PDE (see the module documentation).
#[derive(Clone, Debug)]
pub struct ScalarPde<T: FeScalar> {
    pub c: Coef<T>,
    pub a: Coef<T>,
    /// convection velocity β (dimension of the mesh; `None` for none)
    pub beta: Option<[Coef<T>; 3]>,
    pub f: Coef<T>,
    pub da: Coef<T>,
    /// (boundary tag, condition); tags without an entry are zero-flux
    pub bcs: Vec<(u32, Bc<T>)>,
}

impl<T: FeScalar> ScalarPde<T> {
    /// −∇·(c∇u) = f with unit mass coefficient and no boundary conditions yet.
    pub fn poisson(c: Coef<T>, f: Coef<T>) -> Self {
        ScalarPde { c, a: Coef::zero(), beta: None, f, da: Coef::constant(1.0), bcs: vec![] }
    }
    /// −∇·(c∇u) − k² u = f.
    pub fn helmholtz(c: Coef<T>, k2: f64, f: Coef<T>) -> Self {
        ScalarPde { c, a: Coef::constant(-k2), beta: None, f, da: Coef::constant(1.0), bcs: vec![] }
    }
    pub fn with_bc(mut self, tag: u32, bc: Bc<T>) -> Self {
        self.bcs.retain(|(t, _)| *t != tag);
        self.bcs.push((tag, bc));
        self
    }
    /// Condition of boundary tag `tag` (`None`: zero flux).
    pub fn bc(&self, tag: u32) -> Option<&Bc<T>> {
        self.bcs.iter().find(|(t, _)| *t == tag).map(|(_, b)| b)
    }
    /// Boundary tags with a Dirichlet condition.
    pub fn dirichlet_tags(&self) -> Vec<u32> {
        self.bcs.iter().filter(|(_, b)| matches!(b, Bc::Dirichlet(_))).map(|(t, _)| *t).collect()
    }
    /// Whether the operator is symmetric (no convection term).
    pub fn symmetric(&self) -> bool {
        self.beta.is_none()
    }
}

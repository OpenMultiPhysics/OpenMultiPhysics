//! Pure-Rust Physics-Informed Neural Operator (PINO) reduced-order model engine.
//!
//! Implements the 1D and 2D Fourier Neural Operator (FNO) backbone with physics-informed
//! training residuals, multi-resolution coarse-data / fine-PDE coupling, zero-shot
//! super-resolution inference, single-instance test-time optimization (TTO), and adjoint-based
//! operator inversion.
//!
//! Layout convention: **point-major** `data[idx * C + c]`, where `idx = ix` (`0..n`) in 1D and
//! `idx = ix * ny + iy` (`0..nx`, `0..ny`) in 2D.
//!
//! References:
//! - Z. Li, H. Zheng, N. Kovachki, D. Jin, H. Chen, B. Liu, K. Azizzadenesheli, A. Anandkumar,
//!   "Physics-Informed Neural Operator for Learning Partial Differential Equations",
//!   arXiv:2111.03794 (2021) / *ACM-IMS J. Data Sci.* (2024).
//! - Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar,
//!   "Fourier Neural Operator for Parametric Partial Differential Equations", ICLR 2021.
//! - M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks",
//!   *J. Comput. Phys.* 378 (2019) 686–707.
//! - D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization", ICLR 2015.
//! - I. Loshchilov, F. Hutter, "Decoupled weight decay regularization", ICLR 2019.
//! - R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, "A limited memory algorithm for bound constrained
//!   optimization", *SIAM J. Sci. Comput.* 16 (1995) 1190–1208.
//! - J. W. Cooley, J. W. Tukey, *Math. Comp.* 19 (1965) 297–301; L. I. Bluestein,
//!   *IEEE Trans. Audio Electroacoust.* 18 (1970) 451–455.

use super::export_c::c_identifier;
use super::snapshots::{FieldMeta, SnapshotSet};
use crate::opt::lbfgsb::{LbfgsbConfig, minimize_box};
use crate::opt::schema::{SurrogateDiagnostics, SurrogateKind};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fmt::Write as FmtWrite;
use std::io::{Read, Write as IoWrite};
use std::path::Path;

/// Current `.omprom` schema version for [`PinoFile`].
pub const PINO_FORMAT: u32 = 1;

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_COEFF: f64 = 0.044_715;
const GRAD_CLIP_NORM: f64 = 10.0;

// =================================================================================================
// Public Configuration, Grid, PDE, Sample, and Result Types
// =================================================================================================

/// Smooth activation function used in Fourier layers and the projection MLP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PinoActivation {
    /// Smooth `tanh`-approximated GELU with exact closed-form derivative.
    #[default]
    Gelu,
    /// Sigmoid linear unit `x * sigmoid(x)`.
    Silu,
    /// Hyperbolic tangent.
    Tanh,
}

/// Spatial domain padding strategy applied to non-periodic axes around Fourier layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadMode {
    /// No padding (assumes domain periodicity or accepts boundary ringing).
    None,
    /// Right-side zero padding.
    Zero,
    /// Right-side vertex-reflection padding.
    #[default]
    Reflect,
}

/// Spatial/temporal differentiation operator used for PDE residuals and Neumann BCs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffMethod {
    /// Spectral Fourier differentiation (`i k`, `-k^2`; Nyquist zeroed for odd orders).
    Spectral,
    /// 2nd-order central interior / 2nd-order one-sided boundary finite differences.
    FiniteDiff,
    /// Spectral differentiation on periodic axes and finite differences on non-periodic axes.
    #[default]
    Hybrid,
}

/// Structured 1D or 2D computational grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PinoGrid {
    Grid1d {
        n: usize,
        domain: (f64, f64),
        periodic: bool,
    },
    Grid2d {
        nx: usize,
        ny: usize,
        domain_x: (f64, f64),
        domain_y: (f64, f64),
        periodic_x: bool,
        periodic_y: bool,
    },
}

impl PinoGrid {
    /// Total number of grid points.
    pub fn len(&self) -> usize {
        match *self {
            Self::Grid1d { n, .. } => n,
            Self::Grid2d { nx, ny, .. } => nx.saturating_mul(ny),
        }
    }

    /// True if the grid contains zero points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Spatial/space-time dimensionality (`1` or `2`).
    pub fn dim(&self) -> usize {
        match *self {
            Self::Grid1d { .. } => 1,
            Self::Grid2d { .. } => 2,
        }
    }

    /// Grid shape `(nx, ny)` where `ny = 1` for 1D grids.
    pub fn shape(&self) -> (usize, usize) {
        match *self {
            Self::Grid1d { n, .. } => (n, 1),
            Self::Grid2d { nx, ny, .. } => (nx, ny),
        }
    }

    /// Axis-0 coordinates (inclusive endpoints when non-periodic, half-open when periodic).
    pub fn coords_x(&self) -> Vec<f64> {
        match *self {
            Self::Grid1d { n, domain, periodic } => axis_coords(n, domain, periodic),
            Self::Grid2d { nx, domain_x, periodic_x, .. } => axis_coords(nx, domain_x, periodic_x),
        }
    }

    /// Axis-1 coordinates (empty for 1D grids).
    pub fn coords_y(&self) -> Vec<f64> {
        match *self {
            Self::Grid1d { .. } => Vec::new(),
            Self::Grid2d { ny, domain_y, periodic_y, .. } => axis_coords(ny, domain_y, periodic_y),
        }
    }

    fn domains(&self) -> ((f64, f64), (f64, f64)) {
        match *self {
            Self::Grid1d { domain, .. } => (domain, (0.0, 1.0)),
            Self::Grid2d { domain_x, domain_y, .. } => (domain_x, domain_y),
        }
    }

    fn periodicity(&self) -> (bool, bool) {
        match *self {
            Self::Grid1d { periodic, .. } => (periodic, false),
            Self::Grid2d { periodic_x, periodic_y, .. } => (periodic_x, periodic_y),
        }
    }

    fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Grid1d { n, domain: (a, b), .. } => {
                if n < 2 {
                    return Err(format!("1D PINO grid requires n >= 2 (got {n})"));
                }
                if !a.is_finite() || !b.is_finite() || b <= a {
                    return Err(format!("1D PINO domain must satisfy a < b and be finite (got ({a}, {b}))"));
                }
            }
            Self::Grid2d { nx, ny, domain_x: (x0, x1), domain_y: (y0, y1), .. } => {
                if nx < 2 || ny < 2 {
                    return Err(format!("2D PINO grid requires nx >= 2 and ny >= 2 (got {nx} x {ny})"));
                }
                if !x0.is_finite() || !x1.is_finite() || x1 <= x0 {
                    return Err(format!("2D PINO domain_x must satisfy x0 < x1 and be finite (got ({x0}, {x1}))"));
                }
                if !y0.is_finite() || !y1.is_finite() || y1 <= y0 {
                    return Err(format!("2D PINO domain_y must satisfy y0 < y1 and be finite (got ({y0}, {y1}))"));
                }
            }
        }
        Ok(())
    }
}

fn axis_coords(n: usize, domain: (f64, f64), periodic: bool) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let (a, b) = domain;
    if n == 1 {
        return vec![a];
    }
    let denom = if periodic { n as f64 } else { (n - 1) as f64 };
    let span = b - a;
    (0..n).map(|i| a + span * (i as f64 / denom)).collect()
}

/// Built-in PDE residual kernels (all symbols in SI units).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PinoPde {
    /// Pure data-driven Fourier Neural Operator (no PDE residual).
    #[default]
    None,
    /// 1D steady heat / diffusion: `-d/dx(k(x) du/dx) - q = 0` when `input_is_diffusivity` is
    /// true (`k` taken from input channel 0), else `-diffusivity * u_xx - source = 0`.
    SteadyHeat1d { diffusivity: f64, source: f64, input_is_diffusivity: bool },
    /// 1D transient heat on a 2D `(x, t)` grid (axis 0 = x, axis 1 = t): `u_t - alpha u_xx - source = 0`.
    TransientHeat1d { alpha: f64, source: f64 },
    /// 1D viscous Burgers equation on a 2D `(x, t)` grid: `u_t + u u_x - nu u_xx = 0`.
    Burgers1d { nu: f64 },
    /// 1D damped wave equation on a 2D `(x, t)` grid: `u_tt + damping u_t - c^2 u_xx = 0`.
    Wave1d { c: f64, damping: f64 },
    /// 2D Darcy flow: `-div(a(x,y) grad u) - forcing = 0`, permeability `a` in input channel 0.
    Darcy2d { forcing: f64 },
    /// 2D Poisson equation: `-diffusivity * (u_xx + u_yy) - source = 0`.
    Poisson2d { diffusivity: f64, source: f64 },
    /// 2D steady advection-diffusion-reaction: `vx u_x + vy u_y - alpha (u_xx + u_yy) + reaction u - source = 0`.
    AdvectionDiffusion2d { vx: f64, vy: f64, alpha: f64, reaction: f64, source: f64 },
    /// 2D periodic Kolmogorov Navier-Stokes vorticity form with forcing
    /// `f(y) = -forcing_amp * cos(forcing_k * 2*pi*(y - y0)/Ly)` and spectral streamfunction
    /// `psi = (-Delta)^(-1) omega`, `ux = d psi / dy`, `uy = -d psi / dx`.
    /// When `out_channels == 1`, enforces steady `u . grad(omega) - nu Delta omega - f = 0`.
    /// When `out_channels >= 2`, channels represent snapshots uniformly spaced on `t in [0, 1]`
    /// and `omega_t` is added via 2nd-order finite differences in channel index.
    NavierStokesVorticity2d { nu: f64, forcing_amp: f64, forcing_k: usize },
}

/// Parses a PDE specification string such as `"burgers_1d:nu=0.01"`, `"darcy_2d:forcing=1"`,
/// `"steady_heat_1d:input_k=true,source=2"`, or `"navier_stokes_vorticity_2d:nu=0.001,amp=4,k=4"`.
pub fn parse_pino_pde(s: &str) -> Result<PinoPde, String> {
    let trimmed = s.trim();
    let (head, tail) = match trimmed.split_once(':') {
        Some((h, t)) => (h, t),
        None => match trimmed.split_once('(') {
            Some((h, t)) => (h, t.trim_end_matches(')')),
            None => (trimmed, ""),
        },
    };
    let name = head.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let mut kvs: Vec<(String, String)> = Vec::new();
    for item in tail.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        let (k, v) = item.split_once('=').ok_or_else(|| format!("PDE option '{item}' must be key=value"))?;
        kvs.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let get_f64 = |keys: &[&str], default: f64| -> Result<f64, String> {
        for (k, v) in &kvs {
            if keys.contains(&k.as_str()) {
                let x: f64 = v.parse().map_err(|_| format!("invalid numeric value '{v}' for '{k}'"))?;
                if !x.is_finite() {
                    return Err(format!("non-finite value for '{k}'"));
                }
                return Ok(x);
            }
        }
        Ok(default)
    };
    let get_bool = |keys: &[&str], default: bool| -> Result<bool, String> {
        for (k, v) in &kvs {
            if keys.contains(&k.as_str()) {
                return match v.to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => Ok(true),
                    "false" | "0" | "no" | "off" => Ok(false),
                    _ => Err(format!("invalid boolean value '{v}' for '{k}'")),
                };
            }
        }
        Ok(default)
    };
    let get_usize = |keys: &[&str], default: usize| -> Result<usize, String> {
        for (k, v) in &kvs {
            if keys.contains(&k.as_str()) {
                return v.parse::<usize>().map_err(|_| format!("invalid integer value '{v}' for '{k}'"));
            }
        }
        Ok(default)
    };

    match name.as_str() {
        "" | "none" | "data" => Ok(PinoPde::None),
        "steady_heat_1d" | "steady_heat" | "heat_1d" | "heat1d" => Ok(PinoPde::SteadyHeat1d {
            diffusivity: get_f64(&["diffusivity", "k", "alpha"], 1.0)?,
            source: get_f64(&["source", "q", "f"], 0.0)?,
            input_is_diffusivity: get_bool(&["input_is_diffusivity", "input_k", "var_k"], false)?,
        }),
        "transient_heat_1d" | "heat_1d_transient" | "heat_transient" => Ok(PinoPde::TransientHeat1d {
            alpha: get_f64(&["alpha", "diffusivity", "k"], 0.1)?,
            source: get_f64(&["source", "q", "f"], 0.0)?,
        }),
        "burgers_1d" | "burgers" | "burgers1d" => Ok(PinoPde::Burgers1d { nu: get_f64(&["nu", "viscosity"], 0.01)? }),
        "wave_1d" | "wave" | "wave1d" => Ok(PinoPde::Wave1d {
            c: get_f64(&["c", "speed"], 1.0)?,
            damping: get_f64(&["damping", "gamma"], 0.0)?,
        }),
        "darcy_2d" | "darcy" | "darcy2d" => Ok(PinoPde::Darcy2d { forcing: get_f64(&["forcing", "f", "q"], 1.0)? }),
        "poisson_2d" | "poisson" | "poisson2d" => Ok(PinoPde::Poisson2d {
            diffusivity: get_f64(&["diffusivity", "k"], 1.0)?,
            source: get_f64(&["source", "q", "f"], 1.0)?,
        }),
        "advection_diffusion_2d" | "adv_diff_2d" | "advection_diffusion" | "adr_2d" => Ok(PinoPde::AdvectionDiffusion2d {
            vx: get_f64(&["vx", "ux"], 1.0)?,
            vy: get_f64(&["vy", "uy"], 0.0)?,
            alpha: get_f64(&["alpha", "diffusivity", "k", "nu"], 0.05)?,
            reaction: get_f64(&["reaction", "r", "lambda"], 0.0)?,
            source: get_f64(&["source", "q", "f"], 0.0)?,
        }),
        "navier_stokes_vorticity_2d" | "ns_vorticity_2d" | "navier_stokes" | "kolmogorov" | "vorticity_2d" => {
            Ok(PinoPde::NavierStokesVorticity2d {
                nu: get_f64(&["nu", "viscosity"], 0.01)?,
                forcing_amp: get_f64(&["forcing_amp", "amp", "f0"], 4.0)?,
                forcing_k: get_usize(&["forcing_k", "k", "kf"], 4)?,
            })
        }
        other => Err(format!(
            "unknown PINO PDE '{other}' (none, steady_heat_1d, transient_heat_1d, burgers_1d, wave_1d, darcy_2d, poisson_2d, advection_diffusion_2d, navier_stokes_vorticity_2d)"
        )),
    }
}

/// Pointwise Dirichlet or Neumann boundary constraint at flat grid point index `idx`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoBcPoint {
    pub idx: usize,
    pub channel: usize,
    pub value: f64,
    pub is_neumann: bool,
    pub axis: usize,
    pub sign: f64,
}

/// Architecture and training configuration for [`PinoModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoConfig {
    pub grid: PinoGrid,
    pub in_channels: usize,
    pub out_channels: usize,
    pub width: usize,
    pub proj_width: usize,
    pub n_layers: usize,
    pub modes_x: usize,
    pub modes_y: usize,
    pub pad: usize,
    pub pad_mode: PadMode,
    pub activation: PinoActivation,
    pub append_grid: bool,
    pub pde: PinoPde,
    pub diff_method: DiffMethod,
    pub epochs: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub lbfgs_iters: usize,
    pub lambda_data: f64,
    pub lambda_pde: f64,
    pub lambda_ic: f64,
    pub lambda_bc: f64,
    pub relative_l2_data: bool,
    pub seed: u64,
}

impl Default for PinoConfig {
    fn default() -> Self {
        Self {
            grid: PinoGrid::Grid1d { n: 32, domain: (0.0, 1.0), periodic: false },
            in_channels: 1,
            out_channels: 1,
            width: 16,
            proj_width: 32,
            n_layers: 3,
            modes_x: 8,
            modes_y: 8,
            pad: 4,
            pad_mode: PadMode::Reflect,
            activation: PinoActivation::Gelu,
            append_grid: true,
            pde: PinoPde::None,
            diff_method: DiffMethod::Hybrid,
            epochs: 300,
            lr: 5e-3,
            weight_decay: 1e-5,
            lbfgs_iters: 50,
            lambda_data: 1.0,
            lambda_pde: 0.0,
            lambda_ic: 10.0,
            lambda_bc: 10.0,
            relative_l2_data: true,
            seed: 42,
        }
    }
}

/// One input function sample with optional target field (possibly on a coarser `target_grid`),
/// initial-condition values, and boundary constraints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoSample {
    pub input: Vec<f64>,
    pub target: Option<Vec<f64>>,
    pub target_grid: Option<PinoGrid>,
    pub ic_values: Option<Vec<f64>>,
    pub bc_constraints: Vec<PinoBcPoint>,
}

/// Sparse pointwise observation used during operator inversion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoObservation {
    pub coords: Vec<f64>,
    pub channel: usize,
    pub value: f64,
    pub noise_std: f64,
}

/// Configuration for single-instance test-time optimization ([`PinoModel::test_time_optimize`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoTtoConfig {
    pub steps: usize,
    pub lr: f64,
    pub lbfgs_iters: usize,
    pub lambda_pde: f64,
    pub lambda_ic: f64,
    pub lambda_bc: f64,
    pub anchor_weight: f64,
}

impl Default for PinoTtoConfig {
    fn default() -> Self {
        Self {
            steps: 150,
            lr: 2e-3,
            lbfgs_iters: 30,
            lambda_pde: 1.0,
            lambda_ic: 10.0,
            lambda_bc: 10.0,
            anchor_weight: 0.05,
        }
    }
}

/// Result of [`PinoModel::test_time_optimize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoTtoResult {
    pub field: Vec<f64>,
    pub pde_rmse_before: f64,
    pub pde_rmse_after: f64,
    pub loss_history: Vec<f64>,
}

/// Configuration for adjoint-based operator inversion ([`PinoModel::invert_input`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoInverseConfig {
    pub steps: usize,
    pub lr: f64,
    pub lbfgs_iters: usize,
    pub lambda_obs: f64,
    pub lambda_pde: f64,
    pub lambda_l2: f64,
    pub lambda_h1: f64,
    pub prior_input: Option<Vec<f64>>,
    pub bounds: Option<(f64, f64)>,
    pub fourier_modes_keep: Option<usize>,
    pub active_mask: Option<Vec<bool>>,
    pub tto: Option<PinoTtoConfig>,
}

impl Default for PinoInverseConfig {
    fn default() -> Self {
        Self {
            steps: 200,
            lr: 2e-2,
            lbfgs_iters: 40,
            lambda_obs: 1.0,
            lambda_pde: 0.0,
            lambda_l2: 1e-2,
            lambda_h1: 1e-3,
            prior_input: None,
            bounds: None,
            fourier_modes_keep: None,
            active_mask: None,
            tto: None,
        }
    }
}

/// Result of [`PinoModel::invert_input`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoInverseResult {
    pub recovered_input: Vec<f64>,
    pub input_std: Vec<f64>,
    pub predicted_field: Vec<f64>,
    pub obs_rmse: f64,
    pub pde_rmse: f64,
    pub loss_history: Vec<f64>,
}

/// Serializable weights for one Fourier integral layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoLayerWeights {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub rp_re: Vec<f64>,
    pub rp_im: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rm_re: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rm_im: Vec<f64>,
}

/// Serializable representation of a trained [`PinoModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinoFile {
    pub format: u32,
    pub meta: FieldMeta,
    pub config: PinoConfig,
    #[serde(default)]
    pub param_names: Vec<String>,
    #[serde(default)]
    pub bounds: Vec<(f64, f64)>,
    pub p_w: Vec<f64>,
    pub p_b: Vec<f64>,
    pub layers: Vec<PinoLayerWeights>,
    pub q1_w: Vec<f64>,
    pub q1_b: Vec<f64>,
    pub q2_w: Vec<f64>,
    pub q2_b: Vec<f64>,
    pub in_mean: Vec<f64>,
    pub in_std: Vec<f64>,
    pub out_mean: Vec<f64>,
    pub out_std: Vec<f64>,
    pub train_rel_l2: f64,
    pub train_pde_rmse: f64,
    pub n_train: usize,
    #[serde(default)]
    pub loss_history: Vec<f64>,
}

#[derive(Serialize)]
struct TaggedPinoOut<'a> {
    rom: &'static str,
    #[serde(flatten)]
    file: &'a PinoFile,
}

#[derive(Deserialize)]
struct TaggedPinoIn {
    #[serde(default)]
    rom: Option<String>,
    #[serde(flatten)]
    file: PinoFile,
}

// =================================================================================================
// Cached Arbitrary-Length 1D / 2D FFT Plan (1/N Forward Scaling) and Exact Adjoints
// =================================================================================================

#[derive(Clone, Debug)]
struct FftPlan {
    n: usize,
    is_pow2: bool,
    bitrev: Vec<usize>,
    twiddles_fwd: Vec<Complex64>,
    twiddles_inv: Vec<Complex64>,
    // Bluestein fields (only used when !is_pow2)
    m: usize,
    chirp_fwd: Vec<Complex64>,
    chirp_inv: Vec<Complex64>,
    b_spec_fwd: Vec<Complex64>,
    b_spec_inv: Vec<Complex64>,
    inner: Option<Box<FftPlan>>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        let n = n.max(1);
        if n.is_power_of_two() {
            let log_n = n.trailing_zeros() as usize;
            let mut bitrev = vec![0usize; n];
            for (i, slot) in bitrev.iter_mut().enumerate() {
                let mut x = i;
                let mut r = 0usize;
                for _ in 0..log_n {
                    r = (r << 1) | (x & 1);
                    x >>= 1;
                }
                *slot = r;
            }
            let mut twiddles_fwd = Vec::with_capacity(n);
            let mut twiddles_inv = Vec::with_capacity(n);
            let mut len = 2usize;
            while len <= n {
                let half = len / 2;
                for k in 0..half {
                    let ang = 2.0 * PI * (k as f64) / (len as f64);
                    twiddles_fwd.push(Complex64::from_polar(1.0, -ang));
                    twiddles_inv.push(Complex64::from_polar(1.0, ang));
                }
                len <<= 1;
            }
            Self {
                n,
                is_pow2: true,
                bitrev,
                twiddles_fwd,
                twiddles_inv,
                m: n,
                chirp_fwd: Vec::new(),
                chirp_inv: Vec::new(),
                b_spec_fwd: Vec::new(),
                b_spec_inv: Vec::new(),
                inner: None,
            }
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let inner = FftPlan::new(m);
            let mut chirp_fwd = Vec::with_capacity(n);
            let mut chirp_inv = Vec::with_capacity(n);
            let two_n = (2 * n) as u128;
            for k in 0..n {
                let k2 = ((k as u128 * k as u128) % two_n) as f64;
                let phi = PI * k2 / (n as f64);
                chirp_fwd.push(Complex64::from_polar(1.0, -phi));
                chirp_inv.push(Complex64::from_polar(1.0, phi));
            }
            let mut b_fwd = vec![Complex64::new(0.0, 0.0); m];
            let mut b_inv = vec![Complex64::new(0.0, 0.0); m];
            b_fwd[0] = Complex64::new(1.0, 0.0);
            b_inv[0] = Complex64::new(1.0, 0.0);
            for k in 1..n {
                let cf = chirp_fwd[k].conj();
                let ci = chirp_inv[k].conj();
                b_fwd[k] = cf;
                b_fwd[m - k] = cf;
                b_inv[k] = ci;
                b_inv[m - k] = ci;
            }
            inner.radix2_inplace(&mut b_fwd, false);
            inner.radix2_inplace(&mut b_inv, false);
            Self {
                n,
                is_pow2: false,
                bitrev: Vec::new(),
                twiddles_fwd: Vec::new(),
                twiddles_inv: Vec::new(),
                m,
                chirp_fwd,
                chirp_inv,
                b_spec_fwd: b_fwd,
                b_spec_inv: b_inv,
                inner: Some(Box::new(inner)),
            }
        }
    }

    /// Unscaled radix-2 Cooley-Tukey butterfly.
    fn radix2_inplace(&self, buf: &mut [Complex64], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let tw = if inverse { &self.twiddles_inv } else { &self.twiddles_fwd };
        let mut tw_off = 0usize;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            for i in (0..n).step_by(len) {
                for k in 0..half {
                    let u = buf[i + k];
                    let v = buf[i + k + half] * tw[tw_off + k];
                    buf[i + k] = u + v;
                    buf[i + k + half] = u - v;
                }
            }
            tw_off += half;
            len <<= 1;
        }
    }

    /// Forward DFT with resolution-invariant `1/N` scaling.
    fn fft_fwd_inplace(&self, buf: &mut [Complex64]) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        let inv_n = 1.0 / (n as f64);
        if self.is_pow2 {
            self.radix2_inplace(buf, false);
            for c in buf.iter_mut() {
                *c *= inv_n;
            }
        } else {
            let inner = self.inner.as_ref().expect("Bluestein inner plan");
            let mut a = vec![Complex64::new(0.0, 0.0); self.m];
            for k in 0..n {
                a[k] = buf[k] * self.chirp_fwd[k];
            }
            inner.radix2_inplace(&mut a, false);
            for k in 0..self.m {
                a[k] *= self.b_spec_fwd[k];
            }
            inner.radix2_inplace(&mut a, true);
            let scale = inv_n / (self.m as f64);
            for k in 0..n {
                buf[k] = a[k] * self.chirp_fwd[k] * scale;
            }
        }
    }

    /// Inverse DFT (unscaled, exact inverse of [`Self::fft_fwd_inplace`]).
    fn fft_inv_inplace(&self, buf: &mut [Complex64]) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        if self.is_pow2 {
            self.radix2_inplace(buf, true);
        } else {
            let inner = self.inner.as_ref().expect("Bluestein inner plan");
            let mut a = vec![Complex64::new(0.0, 0.0); self.m];
            for k in 0..n {
                a[k] = buf[k] * self.chirp_inv[k];
            }
            inner.radix2_inplace(&mut a, false);
            for k in 0..self.m {
                a[k] *= self.b_spec_inv[k];
            }
            inner.radix2_inplace(&mut a, true);
            let scale = 1.0 / (self.m as f64);
            for k in 0..n {
                buf[k] = a[k] * self.chirp_inv[k] * scale;
            }
        }
    }

    /// Real-to-half-complex forward FFT (`1/N` forward scaling), length `n/2 + 1`.
    fn rfft(&self, x: &[f64]) -> Vec<Complex64> {
        let n = self.n;
        let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        self.fft_fwd_inplace(&mut buf);
        buf.truncate(n / 2 + 1);
        buf
    }

    /// Exact reverse-mode adjoint of [`Self::rfft`].
    fn rfft_adj(&self, g_xh: &[Complex64]) -> Vec<f64> {
        let n = self.n;
        let nh = n / 2 + 1;
        let mut s = vec![Complex64::new(0.0, 0.0); nh];
        if nh > 0 {
            s[0] = Complex64::new(g_xh[0].re, 0.0);
        }
        let end = (n + 1) / 2;
        for k in 1..end {
            s[k] = g_xh[k] * 0.5;
        }
        if n % 2 == 0 && nh > 1 {
            s[n / 2] = Complex64::new(g_xh[n / 2].re, 0.0);
        }
        let mut out = self.irfft(&s);
        let inv_n = 1.0 / (n as f64);
        for v in &mut out {
            *v *= inv_n;
        }
        out
    }

    /// Half-complex-to-real inverse FFT (unscaled).
    fn irfft(&self, xh: &[Complex64]) -> Vec<f64> {
        let n = self.n;
        let mut full = vec![Complex64::new(0.0, 0.0); n];
        let limit = (n / 2 + 1).min(xh.len());
        full[..limit].copy_from_slice(&xh[..limit]);
        full[0] = Complex64::new(full[0].re, 0.0);
        if n % 2 == 0 && n / 2 < full.len() {
            full[n / 2] = Complex64::new(full[n / 2].re, 0.0);
        }
        for k in 1..((n + 1) / 2) {
            if k < xh.len() {
                full[n - k] = xh[k].conj();
            }
        }
        self.fft_inv_inplace(&mut full);
        full.into_iter().map(|c| c.re).collect()
    }

    /// Exact reverse-mode adjoint of [`Self::irfft`].
    fn irfft_adj(&self, g_y: &[f64]) -> Vec<Complex64> {
        let n = self.n;
        let nh = n / 2 + 1;
        let mut y_hat = self.rfft(g_y);
        let nf = n as f64;
        for c in &mut y_hat {
            *c *= nf;
        }
        let mut g_xh = vec![Complex64::new(0.0, 0.0); nh];
        if nh > 0 {
            g_xh[0] = Complex64::new(y_hat[0].re, 0.0);
        }
        let end = (n + 1) / 2;
        for k in 1..end {
            g_xh[k] = y_hat[k] * 2.0;
        }
        if n % 2 == 0 && nh > 1 {
            g_xh[n / 2] = Complex64::new(y_hat[n / 2].re, 0.0);
        }
        g_xh
    }
}

/// 2D forward real FFT: row-wise `rfft` (axis 1, `1/ny`), then col-wise `fft` (axis 0, `1/nx`).
/// Output has shape `(nx, ny/2 + 1)` row-major.
fn rfft2(x: &[f64], nx: usize, ny: usize, px: &FftPlan, py: &FftPlan) -> Vec<Complex64> {
    let nyh = ny / 2 + 1;
    let mut out = vec![Complex64::new(0.0, 0.0); nx * nyh];
    for ix in 0..nx {
        let row = py.rfft(&x[ix * ny..(ix + 1) * ny]);
        out[ix * nyh..(ix + 1) * nyh].copy_from_slice(&row);
    }
    let mut col = vec![Complex64::new(0.0, 0.0); nx];
    for iy in 0..nyh {
        for ix in 0..nx {
            col[ix] = out[ix * nyh + iy];
        }
        px.fft_fwd_inplace(&mut col);
        for ix in 0..nx {
            out[ix * nyh + iy] = col[ix];
        }
    }
    out
}

/// Exact reverse-mode adjoint of [`rfft2`].
fn rfft2_adj(g_xh: &[Complex64], nx: usize, ny: usize, px: &FftPlan, py: &FftPlan) -> Vec<f64> {
    let nyh = ny / 2 + 1;
    let mut z = g_xh.to_vec();
    let inv_nx = 1.0 / (nx as f64);
    let mut col = vec![Complex64::new(0.0, 0.0); nx];
    for iy in 0..nyh {
        for ix in 0..nx {
            col[ix] = z[ix * nyh + iy];
        }
        px.fft_inv_inplace(&mut col);
        for ix in 0..nx {
            z[ix * nyh + iy] = col[ix] * inv_nx;
        }
    }
    let mut out = vec![0.0; nx * ny];
    for ix in 0..nx {
        let row = py.rfft_adj(&z[ix * nyh..(ix + 1) * nyh]);
        out[ix * ny..(ix + 1) * ny].copy_from_slice(&row);
    }
    out
}

/// 2D inverse real FFT (unscaled), inverse of [`rfft2`].
fn irfft2(xh: &[Complex64], nx: usize, ny: usize, px: &FftPlan, py: &FftPlan) -> Vec<f64> {
    let nyh = ny / 2 + 1;
    let mut z = xh.to_vec();
    let mut col = vec![Complex64::new(0.0, 0.0); nx];
    for iy in 0..nyh {
        for ix in 0..nx {
            col[ix] = z[ix * nyh + iy];
        }
        px.fft_inv_inplace(&mut col);
        for ix in 0..nx {
            z[ix * nyh + iy] = col[ix];
        }
    }
    let mut out = vec![0.0; nx * ny];
    for ix in 0..nx {
        let row = py.irfft(&z[ix * nyh..(ix + 1) * nyh]);
        out[ix * ny..(ix + 1) * ny].copy_from_slice(&row);
    }
    out
}

/// Exact reverse-mode adjoint of [`irfft2`].
fn irfft2_adj(g_y: &[f64], nx: usize, ny: usize, px: &FftPlan, py: &FftPlan) -> Vec<Complex64> {
    let nyh = ny / 2 + 1;
    let mut z_bar = vec![Complex64::new(0.0, 0.0); nx * nyh];
    for ix in 0..nx {
        let row = py.irfft_adj(&g_y[ix * ny..(ix + 1) * ny]);
        z_bar[ix * nyh..(ix + 1) * nyh].copy_from_slice(&row);
    }
    let nf = nx as f64;
    let mut col = vec![Complex64::new(0.0, 0.0); nx];
    for iy in 0..nyh {
        for ix in 0..nx {
            col[ix] = z_bar[ix * nyh + iy];
        }
        px.fft_fwd_inplace(&mut col);
        for ix in 0..nx {
            z_bar[ix * nyh + iy] = col[ix] * nf;
        }
    }
    z_bar
}

// =================================================================================================
// Activations, Padding, Interpolation, and Differentiation Stencils
// =================================================================================================

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn act_fwd(x: f64, kind: PinoActivation) -> f64 {
    match kind {
        PinoActivation::Gelu => {
            let u = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
            0.5 * x * (1.0 + u.tanh())
        }
        PinoActivation::Silu => x * sigmoid(x),
        PinoActivation::Tanh => x.tanh(),
    }
}

#[inline]
fn act_deriv(x: f64, kind: PinoActivation) -> f64 {
    match kind {
        PinoActivation::Gelu => {
            let x2 = x * x;
            let u = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x2);
            let t = u.tanh();
            let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * x2);
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
        }
        PinoActivation::Silu => {
            let s = sigmoid(x);
            s + x * s * (1.0 - s)
        }
        PinoActivation::Tanh => {
            let t = x.tanh();
            1.0 - t * t
        }
    }
}

#[inline]
fn reflect_src(idx: usize, n: usize) -> usize {
    if idx < n {
        return idx;
    }
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = idx % period;
    if m < n { m } else { period - m }
}

fn pad_field(x: &[f64], nx: usize, ny: usize, px: usize, py: usize, c: usize, mode: PadMode) -> Vec<f64> {
    if (px == 0 && py == 0) || mode == PadMode::None {
        return x.to_vec();
    }
    let nxp = nx + px;
    let nyp = ny + py;
    let mut out = vec![0.0; nxp * nyp * c];
    for ix in 0..nx {
        for iy in 0..ny {
            let dst = (ix * nyp + iy) * c;
            let src = (ix * ny + iy) * c;
            out[dst..dst + c].copy_from_slice(&x[src..src + c]);
        }
    }
    if mode == PadMode::Reflect {
        for ix in 0..nxp {
            let sx = reflect_src(ix, nx);
            for iy in 0..nyp {
                if ix < nx && iy < ny {
                    continue;
                }
                let sy = reflect_src(iy, ny);
                let dst = (ix * nyp + iy) * c;
                let src = (sx * ny + sy) * c;
                out[dst..dst + c].copy_from_slice(&x[src..src + c]);
            }
        }
    }
    out
}

fn pad_field_adj(g_out: &[f64], nx: usize, ny: usize, px: usize, py: usize, c: usize, mode: PadMode) -> Vec<f64> {
    if (px == 0 && py == 0) || mode == PadMode::None {
        return g_out.to_vec();
    }
    let nxp = nx + px;
    let nyp = ny + py;
    let mut g_x = vec![0.0; nx * ny * c];
    for ix in 0..nx {
        for iy in 0..ny {
            let src = (ix * nyp + iy) * c;
            let dst = (ix * ny + iy) * c;
            g_x[dst..dst + c].copy_from_slice(&g_out[src..src + c]);
        }
    }
    if mode == PadMode::Reflect {
        for ix in 0..nxp {
            let sx = reflect_src(ix, nx);
            for iy in 0..nyp {
                if ix < nx && iy < ny {
                    continue;
                }
                let sy = reflect_src(iy, ny);
                let src = (ix * nyp + iy) * c;
                let dst = (sx * ny + sy) * c;
                for ch in 0..c {
                    g_x[dst + ch] += g_out[src + ch];
                }
            }
        }
    }
    g_x
}

fn interp_axis(x: f64, n: usize, domain: (f64, f64), periodic: bool) -> ((usize, f64), (usize, f64)) {
    if n <= 1 {
        return ((0, 1.0), (0, 0.0));
    }
    let (a, b) = domain;
    let len = b - a;
    if periodic {
        let h = len / n as f64;
        let s = ((x - a) / h).rem_euclid(n as f64);
        let i0 = (s.floor() as usize) % n;
        let t = s - s.floor();
        let i1 = (i0 + 1) % n;
        ((i0, 1.0 - t), (i1, t))
    } else {
        let h = len / (n - 1) as f64;
        let s = ((x - a) / h).clamp(0.0, (n - 1) as f64);
        let i0 = (s.floor() as usize).min(n - 2);
        let t = s - i0 as f64;
        ((i0, 1.0 - t), (i0 + 1, t))
    }
}

fn interp_stencil(grid: &PinoGrid, coords: &[f64]) -> ([(usize, f64); 4], usize) {
    match *grid {
        PinoGrid::Grid1d { n, domain, periodic } => {
            let x = coords.first().copied().unwrap_or(domain.0);
            let ((i0, w0), (i1, w1)) = interp_axis(x, n, domain, periodic);
            ([(i0, w0), (i1, w1), (0, 0.0), (0, 0.0)], 2)
        }
        PinoGrid::Grid2d { nx, ny, domain_x, domain_y, periodic_x, periodic_y } => {
            let x = coords.first().copied().unwrap_or(domain_x.0);
            let y = coords.get(1).copied().unwrap_or(domain_y.0);
            let ((ix0, wx0), (ix1, wx1)) = interp_axis(x, nx, domain_x, periodic_x);
            let ((iy0, wy0), (iy1, wy1)) = interp_axis(y, ny, domain_y, periodic_y);
            (
                [
                    (ix0 * ny + iy0, wx0 * wy0),
                    (ix0 * ny + iy1, wx0 * wy1),
                    (ix1 * ny + iy0, wx1 * wy0),
                    (ix1 * ny + iy1, wx1 * wy1),
                ],
                4,
            )
        }
    }
}

/// Evaluates a point-major field on `grid` at continuous coordinates `coords` and channel
/// `channel` via linear (1D) or bilinear (2D) interpolation (periodic wrapping respected).
pub fn sample_grid_field(grid: &PinoGrid, field: &[f64], out_channels: usize, coords: &[f64], channel: usize) -> f64 {
    if out_channels == 0 || channel >= out_channels || field.len() < grid.len() * out_channels {
        return 0.0;
    }
    let (st, cnt) = interp_stencil(grid, coords);
    let mut val = 0.0;
    for &(idx, w) in &st[..cnt] {
        val += w * field[idx * out_channels + channel];
    }
    val
}

struct RestrictMap {
    stencils: Vec<([(usize, f64); 4], usize)>,
    n_fine: usize,
    n_coarse: usize,
}

impl RestrictMap {
    fn new(fine: &PinoGrid, coarse: &PinoGrid) -> Self {
        let mut stencils = Vec::with_capacity(coarse.len());
        match coarse {
            PinoGrid::Grid1d { .. } => {
                for x in coarse.coords_x() {
                    stencils.push(interp_stencil(fine, &[x]));
                }
            }
            PinoGrid::Grid2d { .. } => {
                let cx = coarse.coords_x();
                let cy = coarse.coords_y();
                for &x in &cx {
                    for &y in &cy {
                        stencils.push(interp_stencil(fine, &[x, y]));
                    }
                }
            }
        }
        Self { stencils, n_fine: fine.len(), n_coarse: coarse.len() }
    }

    fn apply(&self, fine: &[f64], c: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.n_coarse * c];
        for (j, (st, cnt)) in self.stencils.iter().enumerate() {
            for &(idx, w) in &st[..*cnt] {
                for ch in 0..c {
                    out[j * c + ch] += w * fine[idx * c + ch];
                }
            }
        }
        out
    }

    fn adj(&self, g_coarse: &[f64], c: usize) -> Vec<f64> {
        let mut g_fine = vec![0.0; self.n_fine * c];
        for (j, (st, cnt)) in self.stencils.iter().enumerate() {
            for &(idx, w) in &st[..*cnt] {
                for ch in 0..c {
                    g_fine[idx * c + ch] += w * g_coarse[j * c + ch];
                }
            }
        }
        g_fine
    }
}

#[inline]
fn use_spectral(method: DiffMethod, periodic: bool) -> bool {
    match method {
        DiffMethod::Spectral => true,
        DiffMethod::FiniteDiff => false,
        DiffMethod::Hybrid => periodic,
    }
}

/// 1D first and second derivatives along a slice of length `n`.
fn diff1(u: &[f64], length: f64, periodic: bool, method: DiffMethod, plan: &FftPlan) -> (Vec<f64>, Vec<f64>) {
    if use_spectral(method, periodic) {
        let n = u.len();
        let nh = n / 2 + 1;
        let uh = plan.rfft(u);
        let mut d1h = vec![Complex64::new(0.0, 0.0); nh];
        let mut d2h = vec![Complex64::new(0.0, 0.0); nh];
        let k0 = 2.0 * PI / length;
        for m in 0..nh {
            let k = k0 * m as f64;
            let k1 = if n % 2 == 0 && m == n / 2 { 0.0 } else { k };
            d1h[m] = Complex64::new(0.0, k1) * uh[m];
            d2h[m] = Complex64::new(-k * k, 0.0) * uh[m];
        }
        (plan.irfft(&d1h), plan.irfft(&d2h))
    } else {
        diff1_fd(u, length, periodic)
    }
}

/// Exact transpose adjoint of [`diff1`].
fn diff1_adj(g_du: &[f64], g_d2u: &[f64], length: f64, periodic: bool, method: DiffMethod, plan: &FftPlan) -> Vec<f64> {
    if use_spectral(method, periodic) {
        let n = g_du.len();
        let nh = n / 2 + 1;
        let g1h = plan.irfft_adj(g_du);
        let g2h = plan.irfft_adj(g_d2u);
        let mut g_uh = vec![Complex64::new(0.0, 0.0); nh];
        let k0 = 2.0 * PI / length;
        for m in 0..nh {
            let k = k0 * m as f64;
            let k1 = if n % 2 == 0 && m == n / 2 { 0.0 } else { k };
            g_uh[m] = Complex64::new(0.0, -k1) * g1h[m] + (-k * k) * g2h[m];
        }
        plan.rfft_adj(&g_uh)
    } else {
        diff1_fd_adj(g_du, g_d2u, length, periodic)
    }
}

fn diff1_fd(u: &[f64], length: f64, periodic: bool) -> (Vec<f64>, Vec<f64>) {
    let n = u.len();
    let mut du = vec![0.0; n];
    let mut d2u = vec![0.0; n];
    if n < 2 {
        return (du, d2u);
    }
    if periodic {
        let h = length / n as f64;
        let s1 = 1.0 / (2.0 * h);
        let s2 = 1.0 / (h * h);
        for i in 0..n {
            let ip = (i + 1) % n;
            let im = (i + n - 1) % n;
            du[i] = (u[ip] - u[im]) * s1;
            d2u[i] = (u[ip] - 2.0 * u[i] + u[im]) * s2;
        }
        return (du, d2u);
    }
    if n == 2 {
        let slope = (u[1] - u[0]) / length;
        du[0] = slope;
        du[1] = slope;
        return (du, d2u);
    }
    let h = length / (n - 1) as f64;
    let s1 = 1.0 / (2.0 * h);
    let s2 = 1.0 / (h * h);
    for i in 1..(n - 1) {
        du[i] = (u[i + 1] - u[i - 1]) * s1;
        d2u[i] = (u[i + 1] - 2.0 * u[i] + u[i - 1]) * s2;
    }
    du[0] = (-3.0 * u[0] + 4.0 * u[1] - u[2]) * s1;
    du[n - 1] = (3.0 * u[n - 1] - 4.0 * u[n - 2] + u[n - 3]) * s1;
    if n >= 4 {
        d2u[0] = (2.0 * u[0] - 5.0 * u[1] + 4.0 * u[2] - u[3]) * s2;
        d2u[n - 1] = (2.0 * u[n - 1] - 5.0 * u[n - 2] + 4.0 * u[n - 3] - u[n - 4]) * s2;
    } else {
        d2u[0] = (u[0] - 2.0 * u[1] + u[2]) * s2;
        d2u[n - 1] = (u[n - 1] - 2.0 * u[n - 2] + u[n - 3]) * s2;
    }
    (du, d2u)
}

fn diff1_fd_adj(g_du: &[f64], g_d2u: &[f64], length: f64, periodic: bool) -> Vec<f64> {
    let n = g_du.len();
    let mut gu = vec![0.0; n];
    if n < 2 {
        return gu;
    }
    if periodic {
        let h = length / n as f64;
        let s1 = 1.0 / (2.0 * h);
        let s2 = 1.0 / (h * h);
        for i in 0..n {
            let ip = (i + 1) % n;
            let im = (i + n - 1) % n;
            let g1 = g_du[i] * s1;
            gu[ip] += g1;
            gu[im] -= g1;
            let g2 = g_d2u[i] * s2;
            gu[ip] += g2;
            gu[i] -= 2.0 * g2;
            gu[im] += g2;
        }
        return gu;
    }
    if n == 2 {
        let g = (g_du[0] + g_du[1]) / length;
        gu[0] -= g;
        gu[1] += g;
        return gu;
    }
    let h = length / (n - 1) as f64;
    let s1 = 1.0 / (2.0 * h);
    let s2 = 1.0 / (h * h);
    for i in 1..(n - 1) {
        let g1 = g_du[i] * s1;
        gu[i + 1] += g1;
        gu[i - 1] -= g1;
        let g2 = g_d2u[i] * s2;
        gu[i + 1] += g2;
        gu[i] -= 2.0 * g2;
        gu[i - 1] += g2;
    }
    let g0 = g_du[0] * s1;
    gu[0] -= 3.0 * g0;
    gu[1] += 4.0 * g0;
    gu[2] -= g0;
    let gn = g_du[n - 1] * s1;
    gu[n - 1] += 3.0 * gn;
    gu[n - 2] -= 4.0 * gn;
    gu[n - 3] += gn;
    if n >= 4 {
        let b0 = g_d2u[0] * s2;
        gu[0] += 2.0 * b0;
        gu[1] -= 5.0 * b0;
        gu[2] += 4.0 * b0;
        gu[3] -= b0;
        let bn = g_d2u[n - 1] * s2;
        gu[n - 1] += 2.0 * bn;
        gu[n - 2] -= 5.0 * bn;
        gu[n - 3] += 4.0 * bn;
        gu[n - 4] -= bn;
    } else {
        let b0 = g_d2u[0] * s2;
        gu[0] += b0;
        gu[1] -= 2.0 * b0;
        gu[2] += b0;
        let bn = g_d2u[n - 1] * s2;
        gu[n - 1] += bn;
        gu[n - 2] -= 2.0 * bn;
        gu[n - 3] += bn;
    }
    gu
}

/// Computes `(ux, uxx)` along axis 0 (`nx` rows, `ny` cols) of a single-channel 2D field.
fn diff2d_axis0(
    u: &[f64],
    nx: usize,
    ny: usize,
    lx: f64,
    periodic_x: bool,
    method: DiffMethod,
    px: &FftPlan,
) -> (Vec<f64>, Vec<f64>) {
    let mut ux = vec![0.0; nx * ny];
    let mut uxx = vec![0.0; nx * ny];
    let mut col = vec![0.0; nx];
    for iy in 0..ny {
        for ix in 0..nx {
            col[ix] = u[ix * ny + iy];
        }
        let (d1, d2) = diff1(&col, lx, periodic_x, method, px);
        for ix in 0..nx {
            ux[ix * ny + iy] = d1[ix];
            uxx[ix * ny + iy] = d2[ix];
        }
    }
    (ux, uxx)
}

fn diff2d_axis0_adj(
    g_ux: &[f64],
    g_uxx: &[f64],
    nx: usize,
    ny: usize,
    lx: f64,
    periodic_x: bool,
    method: DiffMethod,
    px: &FftPlan,
) -> Vec<f64> {
    let mut g_u = vec![0.0; nx * ny];
    let mut c1 = vec![0.0; nx];
    let mut c2 = vec![0.0; nx];
    for iy in 0..ny {
        for ix in 0..nx {
            c1[ix] = g_ux[ix * ny + iy];
            c2[ix] = g_uxx[ix * ny + iy];
        }
        let gcol = diff1_adj(&c1, &c2, lx, periodic_x, method, px);
        for ix in 0..nx {
            g_u[ix * ny + iy] = gcol[ix];
        }
    }
    g_u
}

/// Computes `(uy, uyy)` along axis 1 (`nx` rows, `ny` cols) of a single-channel 2D field.
fn diff2d_axis1(
    u: &[f64],
    nx: usize,
    ny: usize,
    ly: f64,
    periodic_y: bool,
    method: DiffMethod,
    py: &FftPlan,
) -> (Vec<f64>, Vec<f64>) {
    let mut uy = vec![0.0; nx * ny];
    let mut uyy = vec![0.0; nx * ny];
    for ix in 0..nx {
        let off = ix * ny;
        let (d1, d2) = diff1(&u[off..off + ny], ly, periodic_y, method, py);
        uy[off..off + ny].copy_from_slice(&d1);
        uyy[off..off + ny].copy_from_slice(&d2);
    }
    (uy, uyy)
}

fn diff2d_axis1_adj(
    g_uy: &[f64],
    g_uyy: &[f64],
    nx: usize,
    ny: usize,
    ly: f64,
    periodic_y: bool,
    method: DiffMethod,
    py: &FftPlan,
) -> Vec<f64> {
    let mut g_u = vec![0.0; nx * ny];
    for ix in 0..nx {
        let off = ix * ny;
        let grow = diff1_adj(&g_uy[off..off + ny], &g_uyy[off..off + ny], ly, periodic_y, method, py);
        g_u[off..off + ny].copy_from_slice(&grow);
    }
    g_u
}

// =================================================================================================
// Built-in PDE Residual + Exact Reverse-Mode Adjoint Kernels
// =================================================================================================

/// Evaluates `0.5 * mean(r^2)` (returns `(mse, rmse, g_u, g_a)`) where `mse = mean(r^2)` is the
/// loss term used in training/TTO/inversion, `rmse = sqrt(mse)`, `g_u` is `d(mse)/du`, and `g_a`
/// is `d(mse)/da` (direct dependence on input field, nonzero for variable-coefficient PDEs).
fn pde_loss_and_grad(
    pde: &PinoPde,
    grid: &PinoGrid,
    method: DiffMethod,
    in_ch: usize,
    out_ch: usize,
    input: &[f64],
    output: &[f64],
    px: &FftPlan,
    py: &FftPlan,
    need_grad: bool,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let n_pts = grid.len();
    let mut g_out = if need_grad { vec![0.0; n_pts * out_ch] } else { Vec::new() };
    let mut g_in = if need_grad { vec![0.0; n_pts * in_ch] } else { Vec::new() };
    if matches!(pde, PinoPde::None) || out_ch == 0 {
        return (0.0, 0.0, g_out, g_in);
    }
    let ((x0, x1), (y0, y1)) = grid.domains();
    let (per_x, per_y) = grid.periodicity();
    let (nx, ny) = grid.shape();
    let lx = x1 - x0;
    let ly = y1 - y0;
    let u0: Vec<f64> = (0..n_pts).map(|i| output[i * out_ch]).collect();
    let a0: Vec<f64> = if in_ch > 0 { (0..n_pts).map(|i| input[i * in_ch]).collect() } else { vec![0.0; n_pts] };

    match *pde {
        PinoPde::None => (0.0, 0.0, g_out, g_in),
        PinoPde::SteadyHeat1d { diffusivity, source, input_is_diffusivity } => {
            if !input_is_diffusivity {
                let (_, uxx) = diff1(&u0, lx, per_x, method, px);
                let r: Vec<f64> = uxx.iter().map(|&v| -diffusivity * v - source).collect();
                let mse = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                if need_grad {
                    let g_uxx: Vec<f64> = r.iter().map(|&rv| 2.0 * rv * (-diffusivity) / r.len() as f64).collect();
                    let gu = diff1_adj(&vec![0.0; n_pts], &g_uxx, lx, per_x, method, px);
                    for i in 0..n_pts {
                        g_out[i * out_ch] = gu[i];
                    }
                }
                (mse, mse.sqrt(), g_out, g_in)
            } else if !use_spectral(method, per_x) && n_pts >= 3 {
                // Conservative arithmetic face-flux on interior nodes 1..n-1.
                let h = if per_x { lx / n_pts as f64 } else { lx / (n_pts - 1) as f64 };
                let n_int = n_pts - 2;
                let mut r = vec![0.0; n_int];
                for i in 1..(n_pts - 1) {
                    let kp = 0.5 * (a0[i] + a0[i + 1]);
                    let km = 0.5 * (a0[i - 1] + a0[i]);
                    let fp = kp * (u0[i + 1] - u0[i]) / h;
                    let fm = km * (u0[i] - u0[i - 1]) / h;
                    r[i - 1] = -((fp - fm) / h) - source;
                }
                let mse = r.iter().map(|v| v * v).sum::<f64>() / n_int as f64;
                if need_grad {
                    let scale = 2.0 / n_int as f64;
                    for i in 1..(n_pts - 1) {
                        let gr = scale * r[i - 1];
                        let g_fp = -gr / h;
                        let g_fm = gr / h;
                        let kp = 0.5 * (a0[i] + a0[i + 1]);
                        let km = 0.5 * (a0[i - 1] + a0[i]);
                        let dux_p = (u0[i + 1] - u0[i]) / h;
                        let dux_m = (u0[i] - u0[i - 1]) / h;
                        if in_ch > 0 {
                            let g_kp = g_fp * dux_p;
                            let g_km = g_fm * dux_m;
                            g_in[i * in_ch] += 0.5 * (g_kp + g_km);
                            g_in[(i + 1) * in_ch] += 0.5 * g_kp;
                            g_in[(i - 1) * in_ch] += 0.5 * g_km;
                        }
                        let gu_p = g_fp * kp / h;
                        let gu_m = g_fm * km / h;
                        g_out[(i + 1) * out_ch] += gu_p;
                        g_out[i * out_ch] -= gu_p;
                        g_out[i * out_ch] += gu_m;
                        g_out[(i - 1) * out_ch] -= gu_m;
                    }
                }
                (mse, mse.sqrt(), g_out, g_in)
            } else {
                let (ux, _) = diff1(&u0, lx, per_x, method, px);
                let flux: Vec<f64> = a0.iter().zip(&ux).map(|(&k, &du)| k * du).collect();
                let (dflux, _) = diff1(&flux, lx, per_x, method, px);
                let r: Vec<f64> = dflux.iter().map(|&v| -v - source).collect();
                let mse = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                if need_grad {
                    let g_dflux: Vec<f64> = r.iter().map(|&rv| -2.0 * rv / r.len() as f64).collect();
                    let g_flux = diff1_adj(&g_dflux, &vec![0.0; n_pts], lx, per_x, method, px);
                    let g_ux: Vec<f64> = g_flux.iter().zip(&a0).map(|(&gf, &k)| gf * k).collect();
                    if in_ch > 0 {
                        for i in 0..n_pts {
                            g_in[i * in_ch] += g_flux[i] * ux[i];
                        }
                    }
                    let gu = diff1_adj(&g_ux, &vec![0.0; n_pts], lx, per_x, method, px);
                    for i in 0..n_pts {
                        g_out[i * out_ch] = gu[i];
                    }
                }
                (mse, mse.sqrt(), g_out, g_in)
            }
        }
        PinoPde::TransientHeat1d { alpha, source } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let (_, uxx) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
            let (ut, _) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
            let r: Vec<f64> = (0..n_pts).map(|i| ut[i] - alpha * uxx[i] - source).collect();
            let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
            if need_grad {
                let s = 2.0 / n_pts as f64;
                let gr: Vec<f64> = r.iter().map(|&rv| s * rv).collect();
                let g_uxx: Vec<f64> = gr.iter().map(|&g| -alpha * g).collect();
                let zeros = vec![0.0; n_pts];
                let gu0 = diff2d_axis0_adj(&zeros, &g_uxx, nx, ny, lx, per_x, method, px);
                let gu1 = diff2d_axis1_adj(&gr, &zeros, nx, ny, ly, per_y, method, py);
                for i in 0..n_pts {
                    g_out[i * out_ch] = gu0[i] + gu1[i];
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
        PinoPde::Burgers1d { nu } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let (ux, uxx) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
            let (ut, _) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
            let r: Vec<f64> = (0..n_pts).map(|i| ut[i] + u0[i] * ux[i] - nu * uxx[i]).collect();
            let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
            if need_grad {
                let s = 2.0 / n_pts as f64;
                let gr: Vec<f64> = r.iter().map(|&rv| s * rv).collect();
                let g_ux: Vec<f64> = (0..n_pts).map(|i| gr[i] * u0[i]).collect();
                let g_uxx: Vec<f64> = gr.iter().map(|&g| -nu * g).collect();
                let zeros = vec![0.0; n_pts];
                let gu0 = diff2d_axis0_adj(&g_ux, &g_uxx, nx, ny, lx, per_x, method, px);
                let gu1 = diff2d_axis1_adj(&gr, &zeros, nx, ny, ly, per_y, method, py);
                for i in 0..n_pts {
                    g_out[i * out_ch] = gr[i] * ux[i] + gu0[i] + gu1[i];
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
        PinoPde::Wave1d { c, damping } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let c2 = c * c;
            let (_, uxx) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
            let (ut, utt) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
            let r: Vec<f64> = (0..n_pts).map(|i| utt[i] + damping * ut[i] - c2 * uxx[i]).collect();
            let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
            if need_grad {
                let s = 2.0 / n_pts as f64;
                let gr: Vec<f64> = r.iter().map(|&rv| s * rv).collect();
                let g_ut: Vec<f64> = gr.iter().map(|&g| damping * g).collect();
                let g_uxx: Vec<f64> = gr.iter().map(|&g| -c2 * g).collect();
                let zeros = vec![0.0; n_pts];
                let gu0 = diff2d_axis0_adj(&zeros, &g_uxx, nx, ny, lx, per_x, method, px);
                let gu1 = diff2d_axis1_adj(&g_ut, &gr, nx, ny, ly, per_y, method, py);
                for i in 0..n_pts {
                    g_out[i * out_ch] = gu0[i] + gu1[i];
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
        PinoPde::Darcy2d { forcing } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            if !use_spectral(method, per_x) && !use_spectral(method, per_y) && nx >= 3 && ny >= 3 {
                // Conservative face-flux divergence on interior nodes (1..nx-1, 1..ny-1).
                let hx = lx / (nx - 1) as f64;
                let hy = ly / (ny - 1) as f64;
                let n_int = (nx - 2) * (ny - 2);
                let mut sum_sq = 0.0;
                let mut r_int = vec![0.0; n_int];
                for ix in 1..(nx - 1) {
                    for iy in 1..(ny - 1) {
                        let c = ix * ny + iy;
                        let xp = (ix + 1) * ny + iy;
                        let xm = (ix - 1) * ny + iy;
                        let yp = ix * ny + (iy + 1);
                        let ym = ix * ny + (iy - 1);
                        let axp = 0.5 * (a0[c] + a0[xp]);
                        let axm = 0.5 * (a0[xm] + a0[c]);
                        let ayp = 0.5 * (a0[c] + a0[yp]);
                        let aym = 0.5 * (a0[ym] + a0[c]);
                        let fxp = axp * (u0[xp] - u0[c]) / hx;
                        let fxm = axm * (u0[c] - u0[xm]) / hx;
                        let fyp = ayp * (u0[yp] - u0[c]) / hy;
                        let fym = aym * (u0[c] - u0[ym]) / hy;
                        let rv = -((fxp - fxm) / hx + (fyp - fym) / hy) - forcing;
                        r_int[(ix - 1) * (ny - 2) + (iy - 1)] = rv;
                        sum_sq += rv * rv;
                    }
                }
                let mse = sum_sq / n_int as f64;
                if need_grad {
                    let scale = 2.0 / n_int as f64;
                    for ix in 1..(nx - 1) {
                        for iy in 1..(ny - 1) {
                            let c = ix * ny + iy;
                            let xp = (ix + 1) * ny + iy;
                            let xm = (ix - 1) * ny + iy;
                            let yp = ix * ny + (iy + 1);
                            let ym = ix * ny + (iy - 1);
                            let gr = scale * r_int[(ix - 1) * (ny - 2) + (iy - 1)];
                            let gfxp = -gr / hx;
                            let gfxm = gr / hx;
                            let gfyp = -gr / hy;
                            let gfym = gr / hy;
                            let axp = 0.5 * (a0[c] + a0[xp]);
                            let axm = 0.5 * (a0[xm] + a0[c]);
                            let ayp = 0.5 * (a0[c] + a0[yp]);
                            let aym = 0.5 * (a0[ym] + a0[c]);
                            if in_ch > 0 {
                                let gaxp = gfxp * (u0[xp] - u0[c]) / hx;
                                let gaxm = gfxm * (u0[c] - u0[xm]) / hx;
                                let gayp = gfyp * (u0[yp] - u0[c]) / hy;
                                let gaym = gfym * (u0[c] - u0[ym]) / hy;
                                g_in[c * in_ch] += 0.5 * (gaxp + gaxm + gayp + gaym);
                                g_in[xp * in_ch] += 0.5 * gaxp;
                                g_in[xm * in_ch] += 0.5 * gaxm;
                                g_in[yp * in_ch] += 0.5 * gayp;
                                g_in[ym * in_ch] += 0.5 * gaym;
                            }
                            let guxp = gfxp * axp / hx;
                            let guxm = gfxm * axm / hx;
                            let guyp = gfyp * ayp / hy;
                            let guym = gfym * aym / hy;
                            g_out[xp * out_ch] += guxp;
                            g_out[c * out_ch] -= guxp;
                            g_out[c * out_ch] += guxm;
                            g_out[xm * out_ch] -= guxm;
                            g_out[yp * out_ch] += guyp;
                            g_out[c * out_ch] -= guyp;
                            g_out[c * out_ch] += guym;
                            g_out[ym * out_ch] -= guym;
                        }
                    }
                }
                (mse, mse.sqrt(), g_out, g_in)
            } else {
                let (ux, _) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
                let (uy, _) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
                let fx: Vec<f64> = a0.iter().zip(&ux).map(|(&k, &d)| k * d).collect();
                let fy: Vec<f64> = a0.iter().zip(&uy).map(|(&k, &d)| k * d).collect();
                let (dfx, _) = diff2d_axis0(&fx, nx, ny, lx, per_x, method, px);
                let (dfy, _) = diff2d_axis1(&fy, nx, ny, ly, per_y, method, py);
                let r: Vec<f64> = (0..n_pts).map(|i| -(dfx[i] + dfy[i]) - forcing).collect();
                let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
                if need_grad {
                    let gr: Vec<f64> = r.iter().map(|&rv| -2.0 * rv / n_pts as f64).collect();
                    let zeros = vec![0.0; n_pts];
                    let g_fx = diff2d_axis0_adj(&gr, &zeros, nx, ny, lx, per_x, method, px);
                    let g_fy = diff2d_axis1_adj(&gr, &zeros, nx, ny, ly, per_y, method, py);
                    let g_ux: Vec<f64> = g_fx.iter().zip(&a0).map(|(&g, &k)| g * k).collect();
                    let g_uy: Vec<f64> = g_fy.iter().zip(&a0).map(|(&g, &k)| g * k).collect();
                    if in_ch > 0 {
                        for i in 0..n_pts {
                            g_in[i * in_ch] += g_fx[i] * ux[i] + g_fy[i] * uy[i];
                        }
                    }
                    let gu0 = diff2d_axis0_adj(&g_ux, &zeros, nx, ny, lx, per_x, method, px);
                    let gu1 = diff2d_axis1_adj(&g_uy, &zeros, nx, ny, ly, per_y, method, py);
                    for i in 0..n_pts {
                        g_out[i * out_ch] = gu0[i] + gu1[i];
                    }
                }
                (mse, mse.sqrt(), g_out, g_in)
            }
        }
        PinoPde::Poisson2d { diffusivity, source } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let (_, uxx) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
            let (_, uyy) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
            let r: Vec<f64> = (0..n_pts).map(|i| -diffusivity * (uxx[i] + uyy[i]) - source).collect();
            let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
            if need_grad {
                let s = 2.0 * (-diffusivity) / n_pts as f64;
                let gr: Vec<f64> = r.iter().map(|&rv| s * rv).collect();
                let zeros = vec![0.0; n_pts];
                let gu0 = diff2d_axis0_adj(&zeros, &gr, nx, ny, lx, per_x, method, px);
                let gu1 = diff2d_axis1_adj(&zeros, &gr, nx, ny, ly, per_y, method, py);
                for i in 0..n_pts {
                    g_out[i * out_ch] = gu0[i] + gu1[i];
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
        PinoPde::AdvectionDiffusion2d { vx, vy, alpha, reaction, source } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let (ux, uxx) = diff2d_axis0(&u0, nx, ny, lx, per_x, method, px);
            let (uy, uyy) = diff2d_axis1(&u0, nx, ny, ly, per_y, method, py);
            let r: Vec<f64> =
                (0..n_pts).map(|i| vx * ux[i] + vy * uy[i] - alpha * (uxx[i] + uyy[i]) + reaction * u0[i] - source).collect();
            let mse = r.iter().map(|v| v * v).sum::<f64>() / n_pts as f64;
            if need_grad {
                let s = 2.0 / n_pts as f64;
                let gr: Vec<f64> = r.iter().map(|&rv| s * rv).collect();
                let g_ux: Vec<f64> = gr.iter().map(|&g| vx * g).collect();
                let g_uy: Vec<f64> = gr.iter().map(|&g| vy * g).collect();
                let g_lap: Vec<f64> = gr.iter().map(|&g| -alpha * g).collect();
                let gu0 = diff2d_axis0_adj(&g_ux, &g_lap, nx, ny, lx, per_x, method, px);
                let gu1 = diff2d_axis1_adj(&g_uy, &g_lap, nx, ny, ly, per_y, method, py);
                for i in 0..n_pts {
                    g_out[i * out_ch] = reaction * gr[i] + gu0[i] + gu1[i];
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
        PinoPde::NavierStokesVorticity2d { nu, forcing_amp, forcing_k } => {
            if grid.dim() != 2 {
                return (0.0, 0.0, g_out, g_in);
            }
            let nyh = ny / 2 + 1;
            let k0x = 2.0 * PI / lx;
            let k0y = 2.0 * PI / ly;
            let mut kx1 = vec![0.0; nx];
            let mut kx = vec![0.0; nx];
            for ix in 0..nx {
                let m = if ix <= nx / 2 { ix as isize } else { ix as isize - nx as isize };
                kx[ix] = k0x * m as f64;
                kx1[ix] = if nx % 2 == 0 && ix == nx / 2 { 0.0 } else { kx[ix] };
            }
            let mut ky = vec![0.0; nyh];
            let mut ky1 = vec![0.0; nyh];
            for iy in 0..nyh {
                ky[iy] = k0y * iy as f64;
                ky1[iy] = if ny % 2 == 0 && iy == ny / 2 { 0.0 } else { ky[iy] };
            }
            let mut forcing = vec![0.0; ny];
            for (iy, fv) in forcing.iter_mut().enumerate() {
                let y_rel = (iy as f64) * (ly / ny as f64);
                *fv = -forcing_amp * ((forcing_k as f64) * k0y * y_rel).cos();
            }

            // Spatial residual per output channel c (steady for out_ch == 1, space-time snapshots on [0,1] for out_ch >= 2).
            let mut spatial_res = vec![vec![0.0; n_pts]; out_ch];
            let mut caches: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::with_capacity(out_ch);
            for ch in 0..out_ch {
                let w: Vec<f64> = (0..n_pts).map(|i| output[i * out_ch + ch]).collect();
                let wh = rfft2(&w, nx, ny, px, py);
                let mut uxh = vec![Complex64::new(0.0, 0.0); nx * nyh];
                let mut uyh = vec![Complex64::new(0.0, 0.0); nx * nyh];
                let mut wxh = vec![Complex64::new(0.0, 0.0); nx * nyh];
                let mut wyh = vec![Complex64::new(0.0, 0.0); nx * nyh];
                let mut laph = vec![Complex64::new(0.0, 0.0); nx * nyh];
                for ix in 0..nx {
                    for iy in 0..nyh {
                        let k2 = kx[ix] * kx[ix] + ky[iy] * ky[iy];
                        let inv_k2 = if k2 > 0.0 { 1.0 / k2 } else { 0.0 };
                        let p = ix * nyh + iy;
                        let wm = wh[p];
                        let psih = wm * inv_k2;
                        uxh[p] = Complex64::new(0.0, ky1[iy]) * psih;
                        uyh[p] = Complex64::new(0.0, -kx1[ix]) * psih;
                        wxh[p] = Complex64::new(0.0, kx1[ix]) * wm;
                        wyh[p] = Complex64::new(0.0, ky1[iy]) * wm;
                        laph[p] = Complex64::new(-k2, 0.0) * wm;
                    }
                }
                let ux = irfft2(&uxh, nx, ny, px, py);
                let uy = irfft2(&uyh, nx, ny, px, py);
                let wx = irfft2(&wxh, nx, ny, px, py);
                let wy = irfft2(&wyh, nx, ny, px, py);
                let lap_w = irfft2(&laph, nx, ny, px, py);
                for ix in 0..nx {
                    for iy in 0..ny {
                        let idx = ix * ny + iy;
                        spatial_res[ch][idx] = ux[idx] * wx[idx] + uy[idx] * wy[idx] - nu * lap_w[idx] - forcing[iy];
                    }
                }
                if need_grad {
                    caches.push((ux, uy, wx, wy));
                }
            }

            let mut wt_res = vec![vec![0.0; n_pts]; out_ch];
            if out_ch >= 2 {
                let mut w_t_buf = vec![0.0; out_ch];
                for idx in 0..n_pts {
                    for ch in 0..out_ch {
                        w_t_buf[ch] = output[idx * out_ch + ch];
                    }
                    let (dw, _) = diff1_fd(&w_t_buf, 1.0, false);
                    for ch in 0..out_ch {
                        wt_res[ch][idx] = dw[ch];
                    }
                }
            }

            let total = (out_ch * n_pts) as f64;
            let mut sum_sq = 0.0;
            for ch in 0..out_ch {
                for idx in 0..n_pts {
                    let rv = wt_res[ch][idx] + spatial_res[ch][idx];
                    sum_sq += rv * rv;
                }
            }
            let mse = sum_sq / total;
            if need_grad {
                let scale = 2.0 / total;
                for ch in 0..out_ch {
                    let (ref ux, ref uy, ref wx, ref wy) = caches[ch];
                    let mut g_ux = vec![0.0; n_pts];
                    let mut g_uy = vec![0.0; n_pts];
                    let mut g_wx = vec![0.0; n_pts];
                    let mut g_wy = vec![0.0; n_pts];
                    let mut g_lap = vec![0.0; n_pts];
                    for idx in 0..n_pts {
                        let gr = scale * (wt_res[ch][idx] + spatial_res[ch][idx]);
                        g_ux[idx] = gr * wx[idx];
                        g_wx[idx] = gr * ux[idx];
                        g_uy[idx] = gr * wy[idx];
                        g_wy[idx] = gr * uy[idx];
                        g_lap[idx] = -nu * gr;
                    }
                    let guxh = irfft2_adj(&g_ux, nx, ny, px, py);
                    let guyh = irfft2_adj(&g_uy, nx, ny, px, py);
                    let gwxh = irfft2_adj(&g_wx, nx, ny, px, py);
                    let gwyh = irfft2_adj(&g_wy, nx, ny, px, py);
                    let glaph = irfft2_adj(&g_lap, nx, ny, px, py);
                    let mut g_wh = vec![Complex64::new(0.0, 0.0); nx * nyh];
                    for ix in 0..nx {
                        for iy in 0..nyh {
                            let k2 = kx[ix] * kx[ix] + ky[iy] * ky[iy];
                            let inv_k2 = if k2 > 0.0 { 1.0 / k2 } else { 0.0 };
                            let p = ix * nyh + iy;
                            let g_psih = Complex64::new(0.0, -ky1[iy]) * guxh[p] + Complex64::new(0.0, kx1[ix]) * guyh[p];
                            g_wh[p] = g_psih * inv_k2
                                + Complex64::new(0.0, -kx1[ix]) * gwxh[p]
                                + Complex64::new(0.0, -ky1[iy]) * gwyh[p]
                                + (-k2) * glaph[p];
                        }
                    }
                    let gw = rfft2_adj(&g_wh, nx, ny, px, py);
                    for idx in 0..n_pts {
                        g_out[idx * out_ch + ch] += gw[idx];
                    }
                }
                if out_ch >= 2 {
                    let mut g_wt = vec![0.0; out_ch];
                    let zeros = vec![0.0; out_ch];
                    for idx in 0..n_pts {
                        for ch in 0..out_ch {
                            g_wt[ch] = scale * (wt_res[ch][idx] + spatial_res[ch][idx]);
                        }
                        let gcol = diff1_fd_adj(&g_wt, &zeros, 1.0, false);
                        for ch in 0..out_ch {
                            g_out[idx * out_ch + ch] += gcol[ch];
                        }
                    }
                }
            }
            (mse, mse.sqrt(), g_out, g_in)
        }
    }
}

/// Validates that an initial-condition array matches a supported shape for `grid` and `out_ch`.
fn validate_ic(grid: &PinoGrid, out_ch: usize, ic: &[f64]) -> Result<(), String> {
    let n_pts = grid.len();
    let (nx, _) = grid.shape();
    let valid_len = if grid.dim() == 2 {
        ic.len() == nx * out_ch || ic.len() == n_pts || ic.len() == nx || ic.len() == n_pts * out_ch
    } else {
        ic.len() == n_pts * out_ch
    };
    if !valid_len {
        return Err(format!(
            "IC length {} does not match grid {}x{} with {out_ch} output channel(s)",
            ic.len(),
            nx,
            grid.shape().1
        ));
    }
    if ic.iter().any(|v| !v.is_finite()) {
        return Err("IC contains non-finite values".into());
    }
    Ok(())
}

/// Validates boundary constraint indices, channels, axes, and numeric values.
fn validate_bcs(grid: &PinoGrid, out_ch: usize, bcs: &[PinoBcPoint]) -> Result<(), String> {
    let n_pts = grid.len();
    let dim = grid.dim();
    for (k, bc) in bcs.iter().enumerate() {
        if bc.idx >= n_pts {
            return Err(format!("BC {k}: idx {} >= grid length {n_pts}", bc.idx));
        }
        if bc.channel >= out_ch {
            return Err(format!("BC {k}: channel {} >= out_channels {out_ch}", bc.channel));
        }
        if bc.axis >= dim {
            return Err(format!("BC {k}: axis {} >= grid dim {dim}", bc.axis));
        }
        if !bc.value.is_finite() || !bc.sign.is_finite() {
            return Err(format!("BC {k}: value and sign must be finite"));
        }
    }
    Ok(())
}

/// Evaluates IC loss (MSE) and adds its gradient into `g_out`.
///
/// On 2D grids, prefers `ic.len() == nx * out_ch` (initial `t = t0` slice across all channels)
/// before `ic.len() == n_pts` (full-grid channel 0) so `ny == out_ch` never aliases.
fn ic_loss_and_grad(
    grid: &PinoGrid,
    out_ch: usize,
    output: &[f64],
    ic: &[f64],
    g_out: Option<&mut [f64]>,
) -> f64 {
    let n_pts = grid.len();
    let (nx, ny) = grid.shape();
    if grid.dim() == 2 && ic.len() == nx * out_ch {
        let mut sum_sq = 0.0;
        let scale = 2.0 / ic.len() as f64;
        if let Some(go) = g_out {
            for ix in 0..nx {
                let p = ix * ny;
                for ch in 0..out_ch {
                    let d = output[p * out_ch + ch] - ic[ix * out_ch + ch];
                    sum_sq += d * d;
                    go[p * out_ch + ch] += scale * d;
                }
            }
        } else {
            for ix in 0..nx {
                let p = ix * ny;
                for ch in 0..out_ch {
                    let d = output[p * out_ch + ch] - ic[ix * out_ch + ch];
                    sum_sq += d * d;
                }
            }
        }
        sum_sq / ic.len() as f64
    } else if grid.dim() == 2 && ic.len() == n_pts {
        // Full 2D IC on channel 0 (e.g. NavierStokesVorticity2d initial snapshot).
        let mut sum_sq = 0.0;
        let scale = 2.0 / n_pts as f64;
        if let Some(go) = g_out {
            for idx in 0..n_pts {
                let d = output[idx * out_ch] - ic[idx];
                sum_sq += d * d;
                go[idx * out_ch] += scale * d;
            }
        } else {
            for idx in 0..n_pts {
                let d = output[idx * out_ch] - ic[idx];
                sum_sq += d * d;
            }
        }
        sum_sq / n_pts as f64
    } else if grid.dim() == 2 && ic.len() == nx {
        let mut sum_sq = 0.0;
        let scale = 2.0 / nx as f64;
        if let Some(go) = g_out {
            for ix in 0..nx {
                let p = ix * ny;
                let d = output[p * out_ch] - ic[ix];
                sum_sq += d * d;
                go[p * out_ch] += scale * d;
            }
        } else {
            for ix in 0..nx {
                let p = ix * ny;
                let d = output[p * out_ch] - ic[ix];
                sum_sq += d * d;
            }
        }
        sum_sq / nx as f64
    } else if ic.len() == n_pts * out_ch {
        let mut sum_sq = 0.0;
        let scale = 2.0 / ic.len() as f64;
        if let Some(go) = g_out {
            for i in 0..ic.len() {
                let d = output[i] - ic[i];
                sum_sq += d * d;
                go[i] += scale * d;
            }
        } else {
            for i in 0..ic.len() {
                let d = output[i] - ic[i];
                sum_sq += d * d;
            }
        }
        sum_sq / ic.len() as f64
    } else {
        0.0
    }
}

/// Evaluates Dirichlet/Neumann BC loss (MSE) and adds its gradient into `g_out`.
fn bc_loss_and_grad(
    grid: &PinoGrid,
    out_ch: usize,
    method: DiffMethod,
    output: &[f64],
    bcs: &[PinoBcPoint],
    px: &FftPlan,
    py: &FftPlan,
    mut g_out: Option<&mut [f64]>,
) -> f64 {
    if bcs.is_empty() || out_ch == 0 {
        return 0.0;
    }
    let n_pts = grid.len();
    let (nx, ny) = grid.shape();
    let dim = grid.dim();
    let ((x0, x1), (y0, y1)) = grid.domains();
    let (per_x, per_y) = grid.periodicity();
    let lx = x1 - x0;
    let ly = y1 - y0;
    let valid_count = bcs
        .iter()
        .filter(|bc| bc.idx < n_pts && bc.channel < out_ch && (!bc.is_neumann || bc.axis < dim))
        .count();
    if valid_count == 0 {
        return 0.0;
    }
    let scale = 2.0 / valid_count as f64;
    let mut sum_sq = 0.0;

    // Collect Neumann derivatives lazily per (channel, axis).
    let mut need_neumann = false;
    for bc in bcs {
        if bc.is_neumann && bc.idx < n_pts && bc.channel < out_ch && bc.axis < dim {
            need_neumann = true;
            break;
        }
    }
    let mut g_du_x: Vec<Vec<f64>> = Vec::new();
    let mut g_du_y: Vec<Vec<f64>> = Vec::new();
    let mut du_x_cache: Vec<Option<Vec<f64>>> = vec![None; out_ch];
    let mut du_y_cache: Vec<Option<Vec<f64>>> = vec![None; out_ch];
    if need_neumann {
        if g_out.is_some() {
            g_du_x = vec![vec![0.0; n_pts]; out_ch];
            g_du_y = vec![vec![0.0; n_pts]; out_ch];
        }
        for bc in bcs {
            if !bc.is_neumann || bc.channel >= out_ch || bc.idx >= n_pts || bc.axis >= dim {
                continue;
            }
            if bc.axis == 0 && du_x_cache[bc.channel].is_none() {
                let u: Vec<f64> = (0..n_pts).map(|i| output[i * out_ch + bc.channel]).collect();
                let d = if dim == 1 {
                    diff1(&u, lx, per_x, method, px).0
                } else {
                    diff2d_axis0(&u, nx, ny, lx, per_x, method, px).0
                };
                du_x_cache[bc.channel] = Some(d);
            } else if bc.axis == 1 && dim == 2 && du_y_cache[bc.channel].is_none() {
                let u: Vec<f64> = (0..n_pts).map(|i| output[i * out_ch + bc.channel]).collect();
                let d = diff2d_axis1(&u, nx, ny, ly, per_y, method, py).0;
                du_y_cache[bc.channel] = Some(d);
            }
        }
    }

    for bc in bcs {
        if bc.channel >= out_ch || bc.idx >= n_pts {
            continue;
        }
        if !bc.is_neumann {
            let d = output[bc.idx * out_ch + bc.channel] - bc.value;
            sum_sq += d * d;
            if let Some(go) = g_out.as_deref_mut() {
                go[bc.idx * out_ch + bc.channel] += scale * d;
            }
        } else if bc.axis == 0 {
            if let Some(ref du) = du_x_cache[bc.channel] {
                let d = bc.sign * du[bc.idx] - bc.value;
                sum_sq += d * d;
                if g_out.is_some() {
                    g_du_x[bc.channel][bc.idx] += scale * d * bc.sign;
                }
            }
        } else if bc.axis == 1
            && dim == 2
            && let Some(ref du) = du_y_cache[bc.channel]
        {
            let d = bc.sign * du[bc.idx] - bc.value;
            sum_sq += d * d;
            if g_out.is_some() {
                g_du_y[bc.channel][bc.idx] += scale * d * bc.sign;
            }
        }
    }

    if let Some(go) = g_out.as_deref_mut()
        && need_neumann
    {
        let zeros = vec![0.0; n_pts];
        for ch in 0..out_ch {
            if du_x_cache[ch].is_some() {
                let gu = if dim == 1 {
                    diff1_adj(&g_du_x[ch], &zeros, lx, per_x, method, px)
                } else {
                    diff2d_axis0_adj(&g_du_x[ch], &zeros, nx, ny, lx, per_x, method, px)
                };
                for idx in 0..n_pts {
                    go[idx * out_ch + ch] += gu[idx];
                }
            }
            if du_y_cache[ch].is_some() {
                let gu = diff2d_axis1_adj(&g_du_y[ch], &zeros, nx, ny, ly, per_y, method, py);
                for idx in 0..n_pts {
                    go[idx * out_ch + ch] += gu[idx];
                }
            }
        }
    }

    sum_sq / valid_count as f64
}

// =================================================================================================
// FNO Internal Parameter Storage, Forward Cache, and Exact Backpropagation
// =================================================================================================

struct LayerCache {
    inp: Vec<f64>,
    x_ft: Vec<Complex64>,
    z: Vec<f64>,
}

struct FnoCache {
    nx: usize,
    ny: usize,
    nxp: usize,
    nyp: usize,
    pad_x: usize,
    pad_y: usize,
    kx_eff: usize,
    ky_eff: usize,
    use_neg: bool,
    is_2d: bool,
    per_x: bool,
    per_y: bool,
    x_in: Vec<f64>,
    v_crop: Vec<f64>,
    q1_z: Vec<f64>,
    q1_a: Vec<f64>,
    layers: Vec<LayerCache>,
    px: FftPlan,
    py: FftPlan,
}

#[derive(Clone, Debug)]
struct FnoParams {
    p_w: Vec<f64>,
    p_b: Vec<f64>,
    layers: Vec<PinoLayerWeights>,
    q1_w: Vec<f64>,
    q1_b: Vec<f64>,
    q2_w: Vec<f64>,
    q2_b: Vec<f64>,
}

impl FnoParams {
    fn init(cfg: &PinoConfig) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let dim = cfg.grid.dim();
        let d_in = cfg.in_channels + if cfg.append_grid { dim } else { 0 };
        let w = cfg.width;
        let pw = cfg.proj_width;
        let oc = cfg.out_channels;

        let mut sample_vec = |len: usize, scale: f64| -> Vec<f64> {
            (0..len).map(|_| rng.sample::<f64, _>(StandardNormal) * scale).collect()
        };

        let p_w = sample_vec(w * d_in, (1.0 / d_in as f64).sqrt());
        let p_b = vec![0.0; w];
        let s_spec = 1.0 / (2.0 * w as f64).sqrt();
        let n_modes = if dim == 2 { cfg.modes_x * cfg.modes_y } else { cfg.modes_x };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let lw = sample_vec(w * w, (1.0 / w as f64).sqrt());
            let lb = vec![0.0; w];
            let rp_re = sample_vec(n_modes * w * w, s_spec);
            let mut rp_im = sample_vec(n_modes * w * w, s_spec);
            if dim == 1 {
                // Keep 1D DC imaginary part at zero.
                rp_im[..w * w].fill(0.0);
            }
            let (rm_re, rm_im) = if dim == 2 {
                (sample_vec(n_modes * w * w, s_spec), sample_vec(n_modes * w * w, s_spec))
            } else {
                (Vec::new(), Vec::new())
            };
            layers.push(PinoLayerWeights { w: lw, b: lb, rp_re, rp_im, rm_re, rm_im });
        }
        let q1_w = sample_vec(pw * w, (1.0 / w as f64).sqrt());
        let q1_b = vec![0.0; pw];
        let q2_w = sample_vec(oc * pw, (1.0 / pw as f64).sqrt());
        let q2_b = vec![0.0; oc];
        Self { p_w, p_b, layers, q1_w, q1_b, q2_w, q2_b }
    }

    fn n_params(&self) -> usize {
        let mut n = self.p_w.len() + self.p_b.len() + self.q1_w.len() + self.q1_b.len() + self.q2_w.len() + self.q2_b.len();
        for l in &self.layers {
            n += l.w.len() + l.b.len() + l.rp_re.len() + l.rp_im.len() + l.rm_re.len() + l.rm_im.len();
        }
        n
    }

    fn pack(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n_params());
        out.extend_from_slice(&self.p_w);
        out.extend_from_slice(&self.p_b);
        for l in &self.layers {
            out.extend_from_slice(&l.w);
            out.extend_from_slice(&l.b);
            out.extend_from_slice(&l.rp_re);
            out.extend_from_slice(&l.rp_im);
            out.extend_from_slice(&l.rm_re);
            out.extend_from_slice(&l.rm_im);
        }
        out.extend_from_slice(&self.q1_w);
        out.extend_from_slice(&self.q1_b);
        out.extend_from_slice(&self.q2_w);
        out.extend_from_slice(&self.q2_b);
        out
    }

    fn is_weight_mask(&self) -> Vec<bool> {
        let mut m = Vec::with_capacity(self.n_params());
        m.extend(std::iter::repeat_n(true, self.p_w.len()));
        m.extend(std::iter::repeat_n(false, self.p_b.len()));
        for l in &self.layers {
            m.extend(std::iter::repeat_n(true, l.w.len()));
            m.extend(std::iter::repeat_n(false, l.b.len()));
            m.extend(std::iter::repeat_n(true, l.rp_re.len() + l.rp_im.len() + l.rm_re.len() + l.rm_im.len()));
        }
        m.extend(std::iter::repeat_n(true, self.q1_w.len()));
        m.extend(std::iter::repeat_n(false, self.q1_b.len()));
        m.extend(std::iter::repeat_n(true, self.q2_w.len()));
        m.extend(std::iter::repeat_n(false, self.q2_b.len()));
        m
    }

    fn unpack_from(&mut self, theta: &[f64]) {
        let mut off = 0usize;
        let mut copy = |dst: &mut [f64]| {
            dst.copy_from_slice(&theta[off..off + dst.len()]);
            off += dst.len();
        };
        copy(&mut self.p_w);
        copy(&mut self.p_b);
        for l in &mut self.layers {
            copy(&mut l.w);
            copy(&mut l.b);
            copy(&mut l.rp_re);
            copy(&mut l.rp_im);
            copy(&mut l.rm_re);
            copy(&mut l.rm_im);
        }
        copy(&mut self.q1_w);
        copy(&mut self.q1_b);
        copy(&mut self.q2_w);
        copy(&mut self.q2_b);
    }

    fn zeros_like(&self) -> Vec<f64> {
        vec![0.0; self.n_params()]
    }
}

/// Computes `y = x * W^T + b` pointwise for `n` points (`x`: `[n, c_in]`, `W`: `[c_out, c_in]`).
fn pointwise_affine_fwd(x: &[f64], w: &[f64], b: &[f64], n: usize, c_in: usize, c_out: usize) -> Vec<f64> {
    let mut y = vec![0.0; n * c_out];
    for p in 0..n {
        let xr = &x[p * c_in..(p + 1) * c_in];
        let yr = &mut y[p * c_out..(p + 1) * c_out];
        for o in 0..c_out {
            let wr = &w[o * c_in..(o + 1) * c_in];
            let mut acc = b[o];
            for i in 0..c_in {
                acc += wr[i] * xr[i];
            }
            yr[o] = acc;
        }
    }
    y
}

/// Exact adjoint of [`pointwise_affine_fwd`]: accumulates `g_w`, `g_b` and returns `g_x`.
fn pointwise_affine_adj(
    g_y: &[f64],
    x: &[f64],
    w: &[f64],
    n: usize,
    c_in: usize,
    c_out: usize,
    g_w: &mut [f64],
    g_b: &mut [f64],
) -> Vec<f64> {
    let mut g_x = vec![0.0; n * c_in];
    for p in 0..n {
        let gyr = &g_y[p * c_out..(p + 1) * c_out];
        let xr = &x[p * c_in..(p + 1) * c_in];
        let gxr = &mut g_x[p * c_in..(p + 1) * c_in];
        for o in 0..c_out {
            let gy = gyr[o];
            g_b[o] += gy;
            let wr = &w[o * c_in..(o + 1) * c_in];
            let gwr = &mut g_w[o * c_in..(o + 1) * c_in];
            for i in 0..c_in {
                gwr[i] += gy * xr[i];
                gxr[i] += gy * wr[i];
            }
        }
    }
    g_x
}

fn scaled_pad(pad: usize, pad_mode: PadMode, periodic: bool, n_target: usize, n_train: usize) -> usize {
    if periodic || pad == 0 || pad_mode == PadMode::None {
        return 0;
    }
    if n_target == n_train || n_train == 0 {
        return pad;
    }
    ((pad as f64 * n_target as f64 / n_train as f64).round() as usize).max(1)
}

#[allow(clippy::too_many_arguments)]
fn fno_forward(
    cfg: &PinoConfig,
    params: &FnoParams,
    in_mean: &[f64],
    in_std: &[f64],
    out_mean: &[f64],
    out_std: &[f64],
    input: &[f64],
    grid: &PinoGrid,
    need_cache: bool,
) -> (Vec<f64>, Option<FnoCache>) {
    let is_2d = grid.dim() == 2;
    let (nx, ny) = grid.shape();
    let (tnx, tny) = cfg.grid.shape();
    let n_pts = nx * ny;
    let (per_x, per_y) = grid.periodicity();
    let ((x0, x1), (y0, y1)) = grid.domains();
    let ic = cfg.in_channels;
    let oc = cfg.out_channels;
    let w = cfg.width;
    let pw = cfg.proj_width;
    let d_in = ic + if cfg.append_grid { grid.dim() } else { 0 };

    // Normalize input and optionally append coordinate channels mapped to [-1, 1].
    let mut x_in = vec![0.0; n_pts * d_in];
    let cx = if cfg.append_grid { grid.coords_x() } else { Vec::new() };
    let cy = if cfg.append_grid && is_2d { grid.coords_y() } else { Vec::new() };
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    for ix in 0..nx {
        for iy in 0..ny {
            let p = ix * ny + iy;
            for c in 0..ic {
                x_in[p * d_in + c] = (input[p * ic + c] - in_mean[c]) / in_std[c];
            }
            if cfg.append_grid {
                x_in[p * d_in + ic] = 2.0 * (cx[ix] - x0) / span_x - 1.0;
                if is_2d {
                    x_in[p * d_in + ic + 1] = 2.0 * (cy[iy] - y0) / span_y - 1.0;
                }
            }
        }
    }

    let v0 = pointwise_affine_fwd(&x_in, &params.p_w, &params.p_b, n_pts, d_in, w);
    let pad_x = scaled_pad(cfg.pad, cfg.pad_mode, per_x, nx, tnx);
    let pad_y = if is_2d { scaled_pad(cfg.pad, cfg.pad_mode, per_y, ny, tny) } else { 0 };
    let mut cur = pad_field(&v0, nx, ny, pad_x, pad_y, w, cfg.pad_mode);
    let nxp = nx + pad_x;
    let nyp = ny + pad_y;
    let n_pad = nxp * nyp;

    let px_plan = FftPlan::new(nxp);
    let py_plan = FftPlan::new(nyp);
    let n_freq = if is_2d { nxp * (nyp / 2 + 1) } else { nxp / 2 + 1 };
    let kx_eff = if is_2d {
        cfg.modes_x.min((nxp / 2).max(1))
    } else {
        cfg.modes_x.min(nxp / 2 + 1)
    };
    let ky_eff = if is_2d { cfg.modes_y.min(nyp / 2 + 1) } else { 1 };
    let use_neg = is_2d && nxp >= 2 && (nxp - kx_eff >= kx_eff);
    let nyh = nyp / 2 + 1;
    let ww = w * w;

    let mut layer_caches = if need_cache { Vec::with_capacity(cfg.n_layers) } else { Vec::new() };
    for lw in &params.layers {
        // Forward FFT per channel into layout x_ft[freq * w + ch].
        let mut x_ft = vec![Complex64::new(0.0, 0.0); n_freq * w];
        let mut out_ft = vec![Complex64::new(0.0, 0.0); n_freq * w];
        if !is_2d {
            let mut ch_buf = vec![0.0; nxp];
            for ch in 0..w {
                for ix in 0..nxp {
                    ch_buf[ix] = cur[ix * w + ch];
                }
                let sp = px_plan.rfft(&ch_buf);
                for (m, &val) in sp.iter().enumerate() {
                    x_ft[m * w + ch] = val;
                }
            }
            for m in 0..kx_eff {
                let w_off = m * ww;
                let xf = &x_ft[m * w..(m + 1) * w];
                let of = &mut out_ft[m * w..(m + 1) * w];
                for o in 0..w {
                    let row = o * w;
                    let mut sum = Complex64::new(0.0, 0.0);
                    for i in 0..w {
                        let r = Complex64::new(lw.rp_re[w_off + row + i], lw.rp_im[w_off + row + i]);
                        sum += r * xf[i];
                    }
                    of[o] = sum;
                }
            }
        } else {
            let mut ch_buf = vec![0.0; n_pad];
            for ch in 0..w {
                for p in 0..n_pad {
                    ch_buf[p] = cur[p * w + ch];
                }
                let sp = rfft2(&ch_buf, nxp, nyp, &px_plan, &py_plan);
                for (f, &val) in sp.iter().enumerate() {
                    x_ft[f * w + ch] = val;
                }
            }
            // Upper-left block (0..kx_eff, 0..ky_eff).
            for ix in 0..kx_eff {
                for iy in 0..ky_eff {
                    let f = ix * nyh + iy;
                    let w_off = (ix * cfg.modes_y + iy) * ww;
                    let xf = &x_ft[f * w..(f + 1) * w];
                    let of = &mut out_ft[f * w..(f + 1) * w];
                    for o in 0..w {
                        let row = o * w;
                        let mut sum = Complex64::new(0.0, 0.0);
                        for i in 0..w {
                            let r = Complex64::new(lw.rp_re[w_off + row + i], lw.rp_im[w_off + row + i]);
                            sum += r * xf[i];
                        }
                        of[o] = sum;
                    }
                }
            }
            // Lower-left negative-frequency block (nxp - kx_eff..nxp, 0..ky_eff).
            if use_neg {
                for j in 0..kx_eff {
                    let ix = nxp - kx_eff + j;
                    let rm_x = cfg.modes_x - kx_eff + j;
                    for iy in 0..ky_eff {
                        let f = ix * nyh + iy;
                        let w_off = (rm_x * cfg.modes_y + iy) * ww;
                        let xf = &x_ft[f * w..(f + 1) * w];
                        let of = &mut out_ft[f * w..(f + 1) * w];
                        for o in 0..w {
                            let row = o * w;
                            let mut sum = Complex64::new(0.0, 0.0);
                            for i in 0..w {
                                let r = Complex64::new(lw.rm_re[w_off + row + i], lw.rm_im[w_off + row + i]);
                                sum += r * xf[i];
                            }
                            of[o] = sum;
                        }
                    }
                }
            }
        }

        // Inverse FFT per channel.
        let mut z = pointwise_affine_fwd(&cur, &lw.w, &lw.b, n_pad, w, w);
        if !is_2d {
            let mut sp = vec![Complex64::new(0.0, 0.0); n_freq];
            for ch in 0..w {
                for m in 0..n_freq {
                    sp[m] = out_ft[m * w + ch];
                }
                let y = px_plan.irfft(&sp);
                for ix in 0..nxp {
                    z[ix * w + ch] += y[ix];
                }
            }
        } else {
            let mut sp = vec![Complex64::new(0.0, 0.0); n_freq];
            for ch in 0..w {
                for f in 0..n_freq {
                    sp[f] = out_ft[f * w + ch];
                }
                let y = irfft2(&sp, nxp, nyp, &px_plan, &py_plan);
                for p in 0..n_pad {
                    z[p * w + ch] += y[p];
                }
            }
        }
        let nxt: Vec<f64> = z.iter().map(|&zv| act_fwd(zv, cfg.activation)).collect();
        if need_cache {
            layer_caches.push(LayerCache { inp: cur, x_ft, z });
        }
        cur = nxt;
    }

    // Crop back to physical domain (nx, ny).
    let mut v_crop = vec![0.0; n_pts * w];
    for ix in 0..nx {
        for iy in 0..ny {
            let src = (ix * nyp + iy) * w;
            let dst = (ix * ny + iy) * w;
            v_crop[dst..dst + w].copy_from_slice(&cur[src..src + w]);
        }
    }

    let q1_z = pointwise_affine_fwd(&v_crop, &params.q1_w, &params.q1_b, n_pts, w, pw);
    let q1_a: Vec<f64> = q1_z.iter().map(|&zv| act_fwd(zv, cfg.activation)).collect();
    let q2 = pointwise_affine_fwd(&q1_a, &params.q2_w, &params.q2_b, n_pts, pw, oc);
    let mut y = vec![0.0; n_pts * oc];
    for p in 0..n_pts {
        for c in 0..oc {
            y[p * oc + c] = out_mean[c] + out_std[c] * q2[p * oc + c];
        }
    }

    let cache = if need_cache {
        Some(FnoCache {
            nx,
            ny,
            nxp,
            nyp,
            pad_x,
            pad_y,
            kx_eff,
            ky_eff,
            use_neg,
            is_2d,
            per_x,
            per_y,
            x_in,
            v_crop,
            q1_z,
            q1_a,
            layers: layer_caches,
            px: px_plan,
            py: py_plan,
        })
    } else {
        None
    };
    (y, cache)
}

/// Exact reverse-mode backpropagation through [`fno_forward`].
/// Accumulates `g_theta` (optional) and returns `g_input` (`dL/da`).
fn fno_backward(
    cfg: &PinoConfig,
    params: &FnoParams,
    in_std: &[f64],
    out_std: &[f64],
    g_y: &[f64],
    cache: &FnoCache,
    mut g_theta: Option<&mut [f64]>,
) -> Vec<f64> {
    let n_pts = cache.nx * cache.ny;
    let n_pad = cache.nxp * cache.nyp;
    let n_freq = if cache.is_2d { cache.nxp * (cache.nyp / 2 + 1) } else { cache.nxp / 2 + 1 };
    let nyh = cache.nyp / 2 + 1;
    let ic = cfg.in_channels;
    let oc = cfg.out_channels;
    let w = cfg.width;
    let pw = cfg.proj_width;
    let ww = w * w;
    let d_in = ic + if cfg.append_grid { if cache.is_2d { 2 } else { 1 } } else { 0 };

    // Parameter gradient offsets inside packed `theta`.
    let p_w_off = 0usize;
    let p_b_off = p_w_off + params.p_w.len();
    let mut layer_offs = Vec::with_capacity(params.layers.len());
    let mut cur_off = p_b_off + params.p_b.len();
    for l in &params.layers {
        let lw_off = cur_off;
        let lb_off = lw_off + l.w.len();
        let rp_re_off = lb_off + l.b.len();
        let rp_im_off = rp_re_off + l.rp_re.len();
        let rm_re_off = rp_im_off + l.rp_im.len();
        let rm_im_off = rm_re_off + l.rm_re.len();
        cur_off = rm_im_off + l.rm_im.len();
        layer_offs.push((lw_off, lb_off, rp_re_off, rp_im_off, rm_re_off, rm_im_off));
    }
    let q1_w_off = cur_off;
    let q1_b_off = q1_w_off + params.q1_w.len();
    let q2_w_off = q1_b_off + params.q1_b.len();

    let mut g_q2 = vec![0.0; n_pts * oc];
    for p in 0..n_pts {
        for c in 0..oc {
            g_q2[p * oc + c] = g_y[p * oc + c] * out_std[c];
        }
    }

    let mut dummy_q2w = Vec::new();
    let mut dummy_q2b = Vec::new();
    let g_q1_a = if let Some(gt) = g_theta.as_deref_mut() {
        let (gw, rest) = gt[q2_w_off..].split_at_mut(params.q2_w.len());
        let gb = &mut rest[..params.q2_b.len()];
        pointwise_affine_adj(&g_q2, &cache.q1_a, &params.q2_w, n_pts, pw, oc, gw, gb)
    } else {
        dummy_q2w.resize(params.q2_w.len(), 0.0);
        dummy_q2b.resize(params.q2_b.len(), 0.0);
        pointwise_affine_adj(&g_q2, &cache.q1_a, &params.q2_w, n_pts, pw, oc, &mut dummy_q2w, &mut dummy_q2b)
    };

    let g_q1_z: Vec<f64> = g_q1_a.iter().zip(&cache.q1_z).map(|(&ga, &zv)| ga * act_deriv(zv, cfg.activation)).collect();
    let g_v_crop = if let Some(gt) = g_theta.as_deref_mut() {
        let (gw, rest) = gt[q1_w_off..].split_at_mut(params.q1_w.len());
        let gb = &mut rest[..params.q1_b.len()];
        pointwise_affine_adj(&g_q1_z, &cache.v_crop, &params.q1_w, n_pts, w, pw, gw, gb)
    } else {
        let mut dw = vec![0.0; params.q1_w.len()];
        let mut db = vec![0.0; params.q1_b.len()];
        pointwise_affine_adj(&g_q1_z, &cache.v_crop, &params.q1_w, n_pts, w, pw, &mut dw, &mut db)
    };

    // Un-crop back into padded array.
    let mut g_cur = vec![0.0; n_pad * w];
    for ix in 0..cache.nx {
        for iy in 0..cache.ny {
            let src = (ix * cache.ny + iy) * w;
            let dst = (ix * cache.nyp + iy) * w;
            g_cur[dst..dst + w].copy_from_slice(&g_v_crop[src..src + w]);
        }
    }

    for l_idx in (0..params.layers.len()).rev() {
        let lw = &params.layers[l_idx];
        let lc = &cache.layers[l_idx];
        let (lw_off, _lb_off, rp_re_off, rp_im_off, rm_re_off, rm_im_off) = layer_offs[l_idx];
        let g_z: Vec<f64> = g_cur.iter().zip(&lc.z).map(|(&gc, &zv)| gc * act_deriv(zv, cfg.activation)).collect();

        // Pointwise skip branch W_l adjoint.
        let g_inp_skip = if let Some(gt) = g_theta.as_deref_mut() {
            let (gw, rest) = gt[lw_off..].split_at_mut(lw.w.len());
            let gb = &mut rest[..lw.b.len()];
            pointwise_affine_adj(&g_z, &lc.inp, &lw.w, n_pad, w, w, gw, gb)
        } else {
            let mut dw = vec![0.0; lw.w.len()];
            let mut db = vec![0.0; lw.b.len()];
            pointwise_affine_adj(&g_z, &lc.inp, &lw.w, n_pad, w, w, &mut dw, &mut db)
        };

        // Spectral branch adjoint: irfft -> mode matmul -> rfft.
        let mut g_out_ft = vec![Complex64::new(0.0, 0.0); n_freq * w];
        if !cache.is_2d {
            let mut ch_buf = vec![0.0; cache.nxp];
            for ch in 0..w {
                for ix in 0..cache.nxp {
                    ch_buf[ix] = g_z[ix * w + ch];
                }
                let gsp = cache.px.irfft_adj(&ch_buf);
                for (m, &val) in gsp.iter().enumerate() {
                    g_out_ft[m * w + ch] = val;
                }
            }
        } else {
            let mut ch_buf = vec![0.0; n_pad];
            for ch in 0..w {
                for p in 0..n_pad {
                    ch_buf[p] = g_z[p * w + ch];
                }
                let gsp = irfft2_adj(&ch_buf, cache.nxp, cache.nyp, &cache.px, &cache.py);
                for (f, &val) in gsp.iter().enumerate() {
                    g_out_ft[f * w + ch] = val;
                }
            }
        }

        let mut g_x_ft = vec![Complex64::new(0.0, 0.0); n_freq * w];
        if !cache.is_2d {
            for m in 0..cache.kx_eff {
                let w_off = m * ww;
                let xf = &lc.x_ft[m * w..(m + 1) * w];
                let gof = &g_out_ft[m * w..(m + 1) * w];
                let gxf = &mut g_x_ft[m * w..(m + 1) * w];
                for o in 0..w {
                    let row = o * w;
                    let go = gof[o];
                    for i in 0..w {
                        let r = Complex64::new(lw.rp_re[w_off + row + i], lw.rp_im[w_off + row + i]);
                        gxf[i] += r.conj() * go;
                        if let Some(gt) = g_theta.as_deref_mut() {
                            let gr = go * xf[i].conj();
                            gt[rp_re_off + w_off + row + i] += gr.re;
                            if m > 0 {
                                gt[rp_im_off + w_off + row + i] += gr.im;
                            }
                        }
                    }
                }
            }
        } else {
            for ix in 0..cache.kx_eff {
                for iy in 0..cache.ky_eff {
                    let f = ix * nyh + iy;
                    let w_off = (ix * cfg.modes_y + iy) * ww;
                    let xf = &lc.x_ft[f * w..(f + 1) * w];
                    let gof = &g_out_ft[f * w..(f + 1) * w];
                    let gxf = &mut g_x_ft[f * w..(f + 1) * w];
                    for o in 0..w {
                        let row = o * w;
                        let go = gof[o];
                        for i in 0..w {
                            let r = Complex64::new(lw.rp_re[w_off + row + i], lw.rp_im[w_off + row + i]);
                            gxf[i] += r.conj() * go;
                            if let Some(gt) = g_theta.as_deref_mut() {
                                let gr = go * xf[i].conj();
                                gt[rp_re_off + w_off + row + i] += gr.re;
                                gt[rp_im_off + w_off + row + i] += gr.im;
                            }
                        }
                    }
                }
            }
            if cache.use_neg {
                for j in 0..cache.kx_eff {
                    let ix = cache.nxp - cache.kx_eff + j;
                    let rm_x = cfg.modes_x - cache.kx_eff + j;
                    for iy in 0..cache.ky_eff {
                        let f = ix * nyh + iy;
                        let w_off = (rm_x * cfg.modes_y + iy) * ww;
                        let xf = &lc.x_ft[f * w..(f + 1) * w];
                        let gof = &g_out_ft[f * w..(f + 1) * w];
                        let gxf = &mut g_x_ft[f * w..(f + 1) * w];
                        for o in 0..w {
                            let row = o * w;
                            let go = gof[o];
                            for i in 0..w {
                                let r = Complex64::new(lw.rm_re[w_off + row + i], lw.rm_im[w_off + row + i]);
                                gxf[i] += r.conj() * go;
                                if let Some(gt) = g_theta.as_deref_mut() {
                                    let gr = go * xf[i].conj();
                                    gt[rm_re_off + w_off + row + i] += gr.re;
                                    gt[rm_im_off + w_off + row + i] += gr.im;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut g_inp = g_inp_skip;
        if !cache.is_2d {
            let mut sp = vec![Complex64::new(0.0, 0.0); n_freq];
            for ch in 0..w {
                for m in 0..n_freq {
                    sp[m] = g_x_ft[m * w + ch];
                }
                let gx = cache.px.rfft_adj(&sp);
                for ix in 0..cache.nxp {
                    g_inp[ix * w + ch] += gx[ix];
                }
            }
        } else {
            let mut sp = vec![Complex64::new(0.0, 0.0); n_freq];
            for ch in 0..w {
                for f in 0..n_freq {
                    sp[f] = g_x_ft[f * w + ch];
                }
                let gx = rfft2_adj(&sp, cache.nxp, cache.nyp, &cache.px, &cache.py);
                for p in 0..n_pad {
                    g_inp[p * w + ch] += gx[p];
                }
            }
        }
        g_cur = g_inp;
    }

    let g_v0 = pad_field_adj(&g_cur, cache.nx, cache.ny, cache.pad_x, cache.pad_y, w, cfg.pad_mode);
    let g_x_in = if let Some(gt) = g_theta.as_deref_mut() {
        let (gw, rest) = gt[p_w_off..].split_at_mut(params.p_w.len());
        let gb = &mut rest[..params.p_b.len()];
        pointwise_affine_adj(&g_v0, &cache.x_in, &params.p_w, n_pts, d_in, w, gw, gb)
    } else {
        let mut dw = vec![0.0; params.p_w.len()];
        let mut db = vec![0.0; params.p_b.len()];
        pointwise_affine_adj(&g_v0, &cache.x_in, &params.p_w, n_pts, d_in, w, &mut dw, &mut db)
    };

    let _ = (cache.per_x, cache.per_y);
    let mut g_a = vec![0.0; n_pts * ic];
    for p in 0..n_pts {
        for c in 0..ic {
            g_a[p * ic + c] = g_x_in[p * d_in + c] / in_std[c];
        }
    }
    g_a
}

// =================================================================================================
// Hybrid AdamW + L-BFGS-B Optimization Helper
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn adamw_optimize(
    x0: &[f64],
    steps: usize,
    lr: f64,
    weight_decay: f64,
    decay_mask: Option<&[bool]>,
    bounds: Option<(f64, f64)>,
    fixed_mask: Option<&[bool]>,
    eval_lg: &mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
) -> (Vec<f64>, f64, Vec<f64>) {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut m = vec![0.0; n];
    let mut v = vec![0.0; n];
    let b1 = 0.9_f64;
    let b2 = 0.999_f64;
    let eps = 1e-8_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_x = x.clone();
    let mut history = Vec::with_capacity(steps + 1);
    let mut adam_t = 0i32;
    let mut lr_eff = lr;
    let mut consec_nonfinite = 0usize;

    for step in 0..steps {
        let (loss, mut grad) = eval_lg(&x);
        if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            consec_nonfinite += 1;
            if consec_nonfinite >= 3 {
                break;
            }
            x.copy_from_slice(&best_x);
            lr_eff *= 0.5;
            m.fill(0.0);
            v.fill(0.0);
            adam_t = 0;
            continue;
        }
        consec_nonfinite = 0;
        history.push(loss);
        if loss < best_loss {
            best_loss = loss;
            best_x.copy_from_slice(&x);
        }
        let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gnorm > GRAD_CLIP_NORM {
            let s = GRAD_CLIP_NORM / gnorm;
            for g in &mut grad {
                *g *= s;
            }
        }
        adam_t += 1;
        let bc1 = 1.0 - b1.powi(adam_t);
        let bc2 = 1.0 - b2.powi(adam_t);
        let cos = 0.5 * (1.0 + (PI * step as f64 / steps.max(1) as f64).cos());
        let lr_t = lr_eff * (0.1 + 0.9 * cos);
        for i in 0..n {
            if fixed_mask.is_some_and(|fm| !fm[i]) {
                continue;
            }
            let gi = grad[i];
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let mh = m[i] / bc1;
            let vh = v[i] / bc2;
            let wd = if weight_decay > 0.0 && decay_mask.is_none_or(|dm| dm[i]) {
                1.0 - lr_t * weight_decay
            } else {
                1.0
            };
            let mut xn = x[i] * wd - lr_t * mh / (vh.sqrt() + eps);
            if let Some((lo, hi)) = bounds {
                xn = xn.clamp(lo, hi);
            }
            x[i] = xn;
        }
    }

    let (end_loss, _) = eval_lg(&x);
    if end_loss.is_finite() {
        history.push(end_loss);
        if end_loss < best_loss {
            best_loss = end_loss;
            best_x = x;
        }
    }
    (best_x, best_loss, history)
}

// =================================================================================================
// Low-Frequency Real Fourier Basis Parameterization for Operator Inversion
// =================================================================================================

struct FourierInputBasis {
    grid: PinoGrid,
    in_ch: usize,
    kx_keep: usize,
    ky_keep: usize,
    coeffs_per_ch: usize,
    px: FftPlan,
    py: FftPlan,
    // Layout index tuples per channel: (ix, iy, has_imag)
    modes: Vec<(usize, usize, bool)>,
}

impl FourierInputBasis {
    fn new(grid: &PinoGrid, in_ch: usize, keep: usize) -> Self {
        let (nx, ny) = grid.shape();
        let px = FftPlan::new(nx);
        let py = FftPlan::new(ny);
        let mut modes = Vec::new();
        let (kx_keep, ky_keep);
        if grid.dim() == 1 {
            kx_keep = keep.max(1).min(nx / 2 + 1);
            ky_keep = 1;
            for ix in 0..kx_keep {
                let has_im = ix > 0 && !(nx % 2 == 0 && ix == nx / 2);
                modes.push((ix, 0, has_im));
            }
        } else {
            kx_keep = keep.max(1).min((nx / 2).max(1));
            ky_keep = keep.max(1).min(ny / 2 + 1);
            for ix in 0..kx_keep {
                for iy in 0..ky_keep {
                    let has_im = !(ix == 0 && iy == 0);
                    modes.push((ix, iy, has_im));
                }
            }
            if nx >= 2 && nx - kx_keep >= kx_keep {
                for j in 0..kx_keep {
                    let ix = nx - kx_keep + j;
                    for iy in 0..ky_keep {
                        modes.push((ix, iy, true));
                    }
                }
            }
        }
        let coeffs_per_ch: usize = modes.iter().map(|&(_, _, hi)| if hi { 2 } else { 1 }).sum();
        Self { grid: grid.clone(), in_ch, kx_keep, ky_keep, coeffs_per_ch, px, py, modes }
    }

    fn encode(&self, field: &[f64]) -> Vec<f64> {
        let (nx, ny) = self.grid.shape();
        let n_pts = nx * ny;
        let nyh = ny / 2 + 1;
        let mut z = Vec::with_capacity(self.in_ch * self.coeffs_per_ch);
        for c in 0..self.in_ch {
            let ch_field: Vec<f64> = (0..n_pts).map(|i| field[i * self.in_ch + c]).collect();
            let sp = if self.grid.dim() == 1 {
                self.px.rfft(&ch_field)
            } else {
                rfft2(&ch_field, nx, ny, &self.px, &self.py)
            };
            for &(ix, iy, has_im) in &self.modes {
                let val = sp[ix * (if self.grid.dim() == 1 { 1 } else { nyh }) + iy];
                z.push(val.re);
                if has_im {
                    z.push(val.im);
                }
            }
        }
        let _ = (self.kx_keep, self.ky_keep);
        z
    }

    fn decode(&self, z: &[f64]) -> Vec<f64> {
        let (nx, ny) = self.grid.shape();
        let n_pts = nx * ny;
        let nyh = ny / 2 + 1;
        let stride = if self.grid.dim() == 1 { 1 } else { nyh };
        let n_freq = if self.grid.dim() == 1 { nx / 2 + 1 } else { nx * nyh };
        let mut out = vec![0.0; n_pts * self.in_ch];
        let mut off = 0usize;
        for c in 0..self.in_ch {
            let mut sp = vec![Complex64::new(0.0, 0.0); n_freq];
            for &(ix, iy, has_im) in &self.modes {
                let re = z[off];
                off += 1;
                let im = if has_im {
                    let v = z[off];
                    off += 1;
                    v
                } else {
                    0.0
                };
                sp[ix * stride + iy] = Complex64::new(re, im);
            }
            let ch_field = if self.grid.dim() == 1 {
                self.px.irfft(&sp)
            } else {
                irfft2(&sp, nx, ny, &self.px, &self.py)
            };
            for i in 0..n_pts {
                out[i * self.in_ch + c] = ch_field[i];
            }
        }
        out
    }

    fn decode_adj(&self, g_field: &[f64]) -> Vec<f64> {
        let (nx, ny) = self.grid.shape();
        let n_pts = nx * ny;
        let nyh = ny / 2 + 1;
        let stride = if self.grid.dim() == 1 { 1 } else { nyh };
        let mut g_z = Vec::with_capacity(self.in_ch * self.coeffs_per_ch);
        for c in 0..self.in_ch {
            let gc: Vec<f64> = (0..n_pts).map(|i| g_field[i * self.in_ch + c]).collect();
            let gsp = if self.grid.dim() == 1 {
                self.px.irfft_adj(&gc)
            } else {
                irfft2_adj(&gc, nx, ny, &self.px, &self.py)
            };
            for &(ix, iy, has_im) in &self.modes {
                let val = gsp[ix * stride + iy];
                g_z.push(val.re);
                if has_im {
                    g_z.push(val.im);
                }
            }
        }
        g_z
    }
}

// =================================================================================================
// Public PinoModel API
// =================================================================================================

/// Trained Physics-Informed Neural Operator model.
#[derive(Clone, Debug)]
pub struct PinoModel {
    meta: FieldMeta,
    config: PinoConfig,
    param_names: Vec<String>,
    bounds: Vec<(f64, f64)>,
    params: FnoParams,
    in_mean: Vec<f64>,
    in_std: Vec<f64>,
    out_mean: Vec<f64>,
    out_std: Vec<f64>,
    train_rel_l2: f64,
    train_pde_rmse: f64,
    n_train: usize,
    loss_history: Vec<f64>,
}

fn channel_stats(fields: &[&[f64]], n_ch: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; n_ch];
    let mut count = 0usize;
    for f in fields {
        let n_pts = f.len() / n_ch;
        for p in 0..n_pts {
            for c in 0..n_ch {
                mean[c] += f[p * n_ch + c];
            }
        }
        count += n_pts;
    }
    if count > 0 {
        for m in &mut mean {
            *m /= count as f64;
        }
    }
    let mut var = vec![0.0; n_ch];
    for f in fields {
        let n_pts = f.len() / n_ch;
        for p in 0..n_pts {
            for c in 0..n_ch {
                let d = f[p * n_ch + c] - mean[c];
                var[c] += d * d;
            }
        }
    }
    let std: Vec<f64> = var
        .into_iter()
        .map(|v| {
            if count > 0 {
                let s = (v / count as f64).sqrt();
                if s > 1e-12 && s.is_finite() { s } else { 1.0 }
            } else {
                1.0
            }
        })
        .collect();
    (mean, std)
}

fn relative_l2(pred: &[f64], target: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&p, &t) in pred.iter().zip(target) {
        let d = p - t;
        num += d * d;
        den += t * t;
    }
    (num / (den + 1e-24)).sqrt()
}

fn h1_smoothness_and_grad(grid: &PinoGrid, in_ch: usize, diff: &[f64]) -> (f64, Vec<f64>) {
    let (nx, ny) = grid.shape();
    let ((x0, x1), (y0, y1)) = grid.domains();
    let (per_x, per_y) = grid.periodicity();
    let hx = if per_x { (x1 - x0) / nx as f64 } else { (x1 - x0) / (nx - 1).max(1) as f64 };
    let hy = if grid.dim() == 2 {
        if per_y { (y1 - y0) / ny as f64 } else { (y1 - y0) / (ny - 1).max(1) as f64 }
    } else {
        1.0
    };
    let n_pts = grid.len();
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    let mut g = vec![0.0; n_pts * in_ch];

    // Forward difference pairs count.
    let nx_pairs = if per_x { nx } else { nx.saturating_sub(1) };
    let ny_pairs = if grid.dim() == 2 { if per_y { ny } else { ny.saturating_sub(1) } } else { 0 };
    count += nx_pairs * ny * in_ch;
    if grid.dim() == 2 {
        count += nx * ny_pairs * in_ch;
    }
    if count == 0 {
        return (0.0, g);
    }
    let scale = 2.0 / count as f64;
    let inv_hx = 1.0 / hx;
    let inv_hy = 1.0 / hy;

    for ix in 0..nx_pairs {
        let ixn = (ix + 1) % nx;
        for iy in 0..ny {
            let i0 = ix * ny + iy;
            let i1 = ixn * ny + iy;
            for c in 0..in_ch {
                let dv = (diff[i1 * in_ch + c] - diff[i0 * in_ch + c]) * inv_hx;
                sum_sq += dv * dv;
                let gd = scale * dv * inv_hx;
                g[i1 * in_ch + c] += gd;
                g[i0 * in_ch + c] -= gd;
            }
        }
    }
    if grid.dim() == 2 {
        for ix in 0..nx {
            for iy in 0..ny_pairs {
                let iyn = (iy + 1) % ny;
                let i0 = ix * ny + iy;
                let i1 = ix * ny + iyn;
                for c in 0..in_ch {
                    let dv = (diff[i1 * in_ch + c] - diff[i0 * in_ch + c]) * inv_hy;
                    sum_sq += dv * dv;
                    let gd = scale * dv * inv_hy;
                    g[i1 * in_ch + c] += gd;
                    g[i0 * in_ch + c] -= gd;
                }
            }
        }
    }
    (sum_sq / count as f64, g)
}

fn validate_config(cfg: &PinoConfig) -> Result<(), String> {
    cfg.grid.validate()?;
    if cfg.in_channels == 0 || cfg.out_channels == 0 {
        return Err("PINO requires in_channels >= 1 and out_channels >= 1".into());
    }
    if cfg.width == 0 || cfg.proj_width == 0 || cfg.n_layers == 0 {
        return Err("PINO requires width, proj_width, and n_layers >= 1".into());
    }
    if cfg.modes_x == 0 || (cfg.grid.dim() == 2 && cfg.modes_y == 0) {
        return Err("PINO requires modes_x >= 1 (and modes_y >= 1 in 2D)".into());
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err("PINO lr must be finite and > 0".into());
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 {
        return Err("PINO weight_decay must be finite and >= 0".into());
    }
    Ok(())
}

impl PinoModel {
    /// Trains a PINO model on `samples` using hybrid AdamW + optional L-BFGS-B polish.
    pub fn train(samples: &[PinoSample], config: PinoConfig, meta: FieldMeta) -> Result<Self, String> {
        validate_config(&config)?;
        if samples.is_empty() {
            return Err("PINO training requires at least one sample".into());
        }
        let n_pts = config.grid.len();
        let in_len = n_pts * config.in_channels;
        let out_len = n_pts * config.out_channels;
        for (j, s) in samples.iter().enumerate() {
            if s.input.len() != in_len || s.input.iter().any(|v| !v.is_finite()) {
                return Err(format!("sample {j}: expected {in_len} finite input values, got {}", s.input.len()));
            }
            if let Some(ref tg) = s.target_grid {
                tg.validate().map_err(|e| format!("sample {j} target_grid: {e}"))?;
                if tg.dim() != config.grid.dim() {
                    return Err(format!(
                        "sample {j}: target_grid dim ({}) does not match config grid dim ({})",
                        tg.dim(),
                        config.grid.dim()
                    ));
                }
            }
            if let Some(ref tgt) = s.target {
                let expected_n = s.target_grid.as_ref().map(PinoGrid::len).unwrap_or(n_pts);
                let expected = expected_n * config.out_channels;
                if tgt.len() != expected || tgt.iter().any(|v| !v.is_finite()) {
                    return Err(format!("sample {j}: expected {expected} finite target values, got {}", tgt.len()));
                }
            }
            if let Some(ref ic) = s.ic_values {
                validate_ic(&config.grid, config.out_channels, ic).map_err(|e| format!("sample {j}: {e}"))?;
            }
            validate_bcs(&config.grid, config.out_channels, &s.bc_constraints)
                .map_err(|e| format!("sample {j}: {e}"))?;
        }

        let in_refs: Vec<&[f64]> = samples.iter().map(|s| s.input.as_slice()).collect();
        let (in_mean, in_std) = channel_stats(&in_refs, config.in_channels);
        let tgt_refs: Vec<&[f64]> = samples.iter().filter_map(|s| s.target.as_deref()).collect();
        let (out_mean, out_std) = if !tgt_refs.is_empty() {
            channel_stats(&tgt_refs, config.out_channels)
        } else {
            (vec![0.0; config.out_channels], vec![1.0; config.out_channels])
        };

        let restrict_maps: Vec<Option<RestrictMap>> = samples
            .iter()
            .map(|s| match s.target_grid {
                Some(ref tg) if tg != &config.grid => Some(RestrictMap::new(&config.grid, tg)),
                _ => None,
            })
            .collect();

        let (nx, ny) = config.grid.shape();
        let px_pde = FftPlan::new(nx);
        let py_pde = FftPlan::new(ny);
        let mut params = FnoParams::init(&config);
        let decay_mask = params.is_weight_mask();
        let theta0 = params.pack();
        let n_samples = samples.len();
        let inv_n = 1.0 / n_samples as f64;

        let eval_sample = |p: &FnoParams, j: usize| -> (f64, Vec<f64>) {
            let s = &samples[j];
            let (pred, cache_opt) = fno_forward(&config, p, &in_mean, &in_std, &out_mean, &out_std, &s.input, &config.grid, true);
            let cache = cache_opt.expect("cache requested");
            let mut loss = 0.0;
            let mut g_pred = vec![0.0; out_len];

            if let Some(ref tgt) = s.target
                && config.lambda_data > 0.0
            {
                let (pred_eval, map_opt) = match restrict_maps[j] {
                    Some(ref rm) => (rm.apply(&pred, config.out_channels), Some(rm)),
                    None => (pred.clone(), None),
                };
                let mut g_eval = vec![0.0; tgt.len()];
                let l_data = if config.relative_l2_data {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for (&pv, &tv) in pred_eval.iter().zip(tgt) {
                        let d = pv - tv;
                        num += d * d;
                        den += tv * tv;
                    }
                    let denom = den + 1e-12;
                    for (g, (&pv, &tv)) in g_eval.iter_mut().zip(pred_eval.iter().zip(tgt)) {
                        *g = config.lambda_data * 2.0 * (pv - tv) / denom;
                    }
                    num / denom
                } else {
                    let scale = 2.0 / tgt.len() as f64;
                    let mut sum_sq = 0.0;
                    for (g, (&pv, &tv)) in g_eval.iter_mut().zip(pred_eval.iter().zip(tgt)) {
                        let d = pv - tv;
                        sum_sq += d * d;
                        *g = config.lambda_data * scale * d;
                    }
                    sum_sq / tgt.len() as f64
                };
                loss += config.lambda_data * l_data;
                match map_opt {
                    Some(rm) => {
                        let g_fine = rm.adj(&g_eval, config.out_channels);
                        for i in 0..out_len {
                            g_pred[i] += g_fine[i];
                        }
                    }
                    None => {
                        for i in 0..out_len {
                            g_pred[i] += g_eval[i];
                        }
                    }
                }
            }

            if config.lambda_pde > 0.0 && !matches!(config.pde, PinoPde::None) {
                let (mse, _, g_pde, _) = pde_loss_and_grad(
                    &config.pde,
                    &config.grid,
                    config.diff_method,
                    config.in_channels,
                    config.out_channels,
                    &s.input,
                    &pred,
                    &px_pde,
                    &py_pde,
                    true,
                );
                loss += config.lambda_pde * mse;
                for i in 0..out_len {
                    g_pred[i] += config.lambda_pde * g_pde[i];
                }
            }

            if let Some(ref ic) = s.ic_values
                && config.lambda_ic > 0.0
            {
                let mut g_ic = vec![0.0; out_len];
                let l_ic = ic_loss_and_grad(&config.grid, config.out_channels, &pred, ic, Some(&mut g_ic));
                loss += config.lambda_ic * l_ic;
                for i in 0..out_len {
                    g_pred[i] += config.lambda_ic * g_ic[i];
                }
            }

            if !s.bc_constraints.is_empty() && config.lambda_bc > 0.0 {
                let mut g_bc = vec![0.0; out_len];
                let l_bc = bc_loss_and_grad(
                    &config.grid,
                    config.out_channels,
                    config.diff_method,
                    &pred,
                    &s.bc_constraints,
                    &px_pde,
                    &py_pde,
                    Some(&mut g_bc),
                );
                loss += config.lambda_bc * l_bc;
                for i in 0..out_len {
                    g_pred[i] += config.lambda_bc * g_bc[i];
                }
            }

            let mut g_th = p.zeros_like();
            let _ = fno_backward(&config, p, &in_std, &out_std, &g_pred, &cache, Some(&mut g_th));
            (loss, g_th)
        };

        let mut eval_all = |th: &[f64]| -> (f64, Vec<f64>) {
            let mut p = params.clone();
            p.unpack_from(th);
            let partials: Vec<(f64, Vec<f64>)> = if n_samples >= 4 {
                (0..n_samples).into_par_iter().map(|j| eval_sample(&p, j)).collect()
            } else {
                (0..n_samples).map(|j| eval_sample(&p, j)).collect()
            };
            let mut tot_loss = 0.0;
            let mut tot_g = p.zeros_like();
            for (l, g) in partials {
                tot_loss += l * inv_n;
                for i in 0..tot_g.len() {
                    tot_g[i] += g[i] * inv_n;
                }
            }
            (tot_loss, tot_g)
        };

        let (mut best_theta, mut best_loss, mut loss_history) = adamw_optimize(
            &theta0,
            config.epochs,
            config.lr,
            config.weight_decay,
            Some(&decay_mask),
            None,
            None,
            &mut eval_all,
        );

        if config.lbfgs_iters > 0 && best_loss.is_finite() {
            let lo = vec![-1e4; best_theta.len()];
            let hi = vec![1e4; best_theta.len()];
            let lcfg = LbfgsbConfig {
                max_iter: config.lbfgs_iters,
                m: 10,
                gtol: 1e-8,
                ftol: 1e-12,
                max_evals: (config.lbfgs_iters * 3).max(20),
            };
            let res = minimize_box(&best_theta, &lo, &hi, &lcfg, &mut |th| eval_all(th));
            if res.f.is_finite() && res.f < best_loss {
                best_loss = res.f;
                best_theta = res.x;
                loss_history.push(best_loss);
            }
        }

        if !best_loss.is_finite() {
            return Err("PINO training failed: non-finite loss".into());
        }
        params.unpack_from(&best_theta);

        let mut model = Self {
            meta,
            config,
            param_names: Vec::new(),
            bounds: Vec::new(),
            params,
            in_mean,
            in_std,
            out_mean,
            out_std,
            train_rel_l2: 0.0,
            train_pde_rmse: 0.0,
            n_train: n_samples,
            loss_history,
        };

        // Compute training summary metrics.
        let mut sum_rel = 0.0;
        let mut n_rel = 0usize;
        let mut sum_pde = 0.0;
        for (j, s) in samples.iter().enumerate() {
            let pred = model.predict(&s.input);
            if let Some(ref tgt) = s.target {
                let pred_eval = match restrict_maps[j] {
                    Some(ref rm) => rm.apply(&pred, model.config.out_channels),
                    None => pred.clone(),
                };
                sum_rel += relative_l2(&pred_eval, tgt);
                n_rel += 1;
            }
            sum_pde += model.eval_pde_rmse(&s.input, &pred);
        }
        if n_rel > 0 {
            model.train_rel_l2 = sum_rel / n_rel as f64;
        }
        model.train_pde_rmse = sum_pde / n_samples as f64;
        Ok(model)
    }

    /// Trains a parametric PINO model from a [`SnapshotSet`] by broadcasting each sample's
    /// parameter vector as spatially constant input channels (with `append_grid = true`).
    pub fn from_snapshots(set: &SnapshotSet, grid: PinoGrid, mut config: PinoConfig) -> Result<Self, String> {
        if set.is_empty() {
            return Err("snapshot set is empty".into());
        }
        let n_pts = grid.len();
        if n_pts == 0 || set.n_dof % n_pts != 0 {
            return Err(format!("snapshot DOF ({}) is not a multiple of grid size ({n_pts})", set.n_dof));
        }
        let out_ch = set.n_dof / n_pts;
        let d_p = set.param_names.len().max(1);
        config.grid = grid;
        config.in_channels = d_p;
        config.out_channels = out_ch;
        config.append_grid = true;

        let samples: Vec<PinoSample> = set
            .snapshots
            .iter()
            .zip(&set.params)
            .map(|(snap, pv)| {
                let mut input = vec![0.0; n_pts * d_p];
                for p in 0..n_pts {
                    for c in 0..d_p {
                        input[p * d_p + c] = pv.get(c).copied().unwrap_or(0.0);
                    }
                }
                PinoSample {
                    input,
                    target: Some(snap.clone()),
                    target_grid: None,
                    ic_values: None,
                    bc_constraints: Vec::new(),
                }
            })
            .collect();

        let mut model = Self::train(&samples, config, set.meta.clone())?;
        model.param_names = set.param_names.clone();
        model.bounds = set.param_bounds();
        Ok(model)
    }

    /// Rebuilds a [`PinoModel`] from a deserialized [`PinoFile`].
    pub fn from_file(file: PinoFile) -> Result<Self, String> {
        if file.format != PINO_FORMAT {
            return Err(format!("unsupported PINO file format {} (expected {PINO_FORMAT})", file.format));
        }
        validate_config(&file.config)?;
        let cfg = &file.config;
        let dim = cfg.grid.dim();
        let d_in = cfg
            .in_channels
            .checked_add(if cfg.append_grid { dim } else { 0 })
            .ok_or("PINO file config input dimension overflow")?;
        let w = cfg.width;
        let pw = cfg.proj_width;
        let oc = cfg.out_channels;
        let ww = w.checked_mul(w).ok_or("PINO file config width overflow")?;
        let p_w_len = w.checked_mul(d_in).ok_or("PINO file config p_w overflow")?;
        let n_modes = if dim == 2 {
            cfg.modes_x.checked_mul(cfg.modes_y).ok_or("PINO file config modes overflow")?
        } else {
            cfg.modes_x
        };
        let r_len = n_modes.checked_mul(ww).ok_or("PINO file config spectral weight overflow")?;
        let rm_len = if dim == 2 { r_len } else { 0 };
        let q1_w_len = pw.checked_mul(w).ok_or("PINO file config q1_w overflow")?;
        let q2_w_len = oc.checked_mul(pw).ok_or("PINO file config q2_w overflow")?;

        if file.p_w.len() != p_w_len
            || file.p_b.len() != w
            || file.layers.len() != cfg.n_layers
            || file.q1_w.len() != q1_w_len
            || file.q1_b.len() != pw
            || file.q2_w.len() != q2_w_len
            || file.q2_b.len() != oc
        {
            return Err("PINO file weight shapes do not match config".into());
        }
        for l in &file.layers {
            if l.w.len() != ww
                || l.b.len() != w
                || l.rp_re.len() != r_len
                || l.rp_im.len() != r_len
                || l.rm_re.len() != rm_len
                || l.rm_im.len() != rm_len
            {
                return Err("PINO file layer weight shapes do not match config".into());
            }
            if l.w.iter()
                .chain(&l.b)
                .chain(&l.rp_re)
                .chain(&l.rp_im)
                .chain(&l.rm_re)
                .chain(&l.rm_im)
                .any(|v| !v.is_finite())
            {
                return Err("PINO file contains non-finite layer weights".into());
            }
        }
        if file
            .p_w
            .iter()
            .chain(&file.p_b)
            .chain(&file.q1_w)
            .chain(&file.q1_b)
            .chain(&file.q2_w)
            .chain(&file.q2_b)
            .any(|v| !v.is_finite())
        {
            return Err("PINO file contains non-finite lifting or projection weights".into());
        }
        if file.in_mean.len() != cfg.in_channels
            || file.in_std.len() != cfg.in_channels
            || file.out_mean.len() != cfg.out_channels
            || file.out_std.len() != cfg.out_channels
        {
            return Err("PINO file normalization lengths do not match channels".into());
        }
        if file.in_mean.iter().chain(&file.out_mean).any(|v| !v.is_finite()) {
            return Err("PINO file contains non-finite normalization mean".into());
        }
        if file.in_std.iter().chain(&file.out_std).any(|&s| !s.is_finite() || s <= 0.0) {
            return Err("PINO file normalization std values must be finite and > 0".into());
        }
        let params = FnoParams {
            p_w: file.p_w,
            p_b: file.p_b,
            layers: file.layers,
            q1_w: file.q1_w,
            q1_b: file.q1_b,
            q2_w: file.q2_w,
            q2_b: file.q2_b,
        };
        Ok(Self {
            meta: file.meta,
            config: file.config,
            param_names: file.param_names,
            bounds: file.bounds,
            params,
            in_mean: file.in_mean,
            in_std: file.in_std,
            out_mean: file.out_mean,
            out_std: file.out_std,
            train_rel_l2: file.train_rel_l2,
            train_pde_rmse: file.train_pde_rmse,
            n_train: file.n_train,
            loss_history: file.loss_history,
        })
    }

    /// Exports this model as a serializable [`PinoFile`].
    pub fn to_file(&self) -> PinoFile {
        PinoFile {
            format: PINO_FORMAT,
            meta: self.meta.clone(),
            config: self.config.clone(),
            param_names: self.param_names.clone(),
            bounds: self.bounds.clone(),
            p_w: self.params.p_w.clone(),
            p_b: self.params.p_b.clone(),
            layers: self.params.layers.clone(),
            q1_w: self.params.q1_w.clone(),
            q1_b: self.params.q1_b.clone(),
            q2_w: self.params.q2_w.clone(),
            q2_b: self.params.q2_b.clone(),
            in_mean: self.in_mean.clone(),
            in_std: self.in_std.clone(),
            out_mean: self.out_mean.clone(),
            out_std: self.out_std.clone(),
            train_rel_l2: self.train_rel_l2,
            train_pde_rmse: self.train_pde_rmse,
            n_train: self.n_train,
            loss_history: self.loss_history.clone(),
        }
    }

    /// Writes the model as gzip-compressed JSON (plain JSON for `.json` paths), tagged with
    /// `"rom": "pino"` for direct compatibility with `RomFile::Pino`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let pf = self.to_file();
        let tagged = TaggedPinoOut { rom: "pino", file: &pf };
        let json = serde_json::to_vec(&tagged).map_err(|e| format!("cannot serialize PINO ROM: {e}"))?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
            json
        } else {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&json).map_err(|e| format!("cannot compress PINO ROM: {e}"))?;
            enc.finish().map_err(|e| format!("cannot compress PINO ROM: {e}"))?
        };
        std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    /// Loads a model saved by [`Self::save`] (accepts gzip or plain JSON, tagged or bare [`PinoFile`]).
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let json = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut s = Vec::new();
            GzDecoder::new(raw.as_slice()).read_to_end(&mut s).map_err(|e| format!("invalid gzip PINO file: {e}"))?;
            s
        } else {
            raw
        };
        let parsed: TaggedPinoIn = serde_json::from_slice(&json).map_err(|e| format!("invalid PINO file: {e}"))?;
        if let Some(ref tag) = parsed.rom
            && tag != "pino"
        {
            return Err(format!("{} holds ROM kind '{tag}', not 'pino'", path.display()));
        }
        Self::from_file(parsed.file)
    }

    /// Evaluates the trained operator on `input` at the training grid resolution.
    pub fn predict(&self, input: &[f64]) -> Vec<f64> {
        fno_forward(
            &self.config,
            &self.params,
            &self.in_mean,
            &self.in_std,
            &self.out_mean,
            &self.out_std,
            input,
            &self.config.grid,
            false,
        )
        .0
    }

    /// Zero-shot evaluation at any compatible `target_grid` of the same dimensionality.
    pub fn predict_at_resolution(&self, input: &[f64], target_grid: &PinoGrid) -> Result<Vec<f64>, String> {
        target_grid.validate()?;
        if target_grid.dim() != self.config.grid.dim() {
            return Err(format!(
                "target grid dim ({}) does not match model dim ({})",
                target_grid.dim(),
                self.config.grid.dim()
            ));
        }
        let expected = target_grid.len() * self.config.in_channels;
        if input.len() != expected {
            return Err(format!("expected {expected} input values for target grid, got {}", input.len()));
        }
        Ok(fno_forward(
            &self.config,
            &self.params,
            &self.in_mean,
            &self.in_std,
            &self.out_mean,
            &self.out_std,
            input,
            target_grid,
            false,
        )
        .0)
    }

    /// Evaluates the forward field and returns the exact reverse-mode input gradient
    /// `dL/da = (du/da)^T * grad_out`.
    pub fn predict_with_input_grad(&self, input: &[f64], grad_out: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (y, cache_opt) = fno_forward(
            &self.config,
            &self.params,
            &self.in_mean,
            &self.in_std,
            &self.out_mean,
            &self.out_std,
            input,
            &self.config.grid,
            true,
        );
        let cache = cache_opt.expect("cache requested");
        let g_in = fno_backward(&self.config, &self.params, &self.in_std, &self.out_std, grad_out, &cache, None);
        (y, g_in)
    }

    /// Evaluates the field from a constant parameter vector (for models trained via [`Self::from_snapshots`]).
    pub fn predict_from_params(&self, params: &[f64]) -> (Vec<f64>, Option<Vec<f64>>) {
        let n_pts = self.config.grid.len();
        let ic = self.config.in_channels;
        let mut input = vec![0.0; n_pts * ic];
        for c in 0..ic {
            let default_v = self.bounds.get(c).map(|&(lo, hi)| 0.5 * (lo + hi)).unwrap_or(0.0);
            let val = params.get(c).copied().unwrap_or(default_v);
            for p in 0..n_pts {
                input[p * ic + c] = val;
            }
        }
        (self.predict(&input), None)
    }

    /// Evaluates the physical PDE residual RMSE on the training grid.
    pub fn eval_pde_rmse(&self, input: &[f64], field: &[f64]) -> f64 {
        self.eval_pde_rmse_at(&self.config.grid, input, field)
    }

    /// Evaluates the physical PDE residual RMSE on an arbitrary grid of matching dimension.
    pub fn eval_pde_rmse_at(&self, grid: &PinoGrid, input: &[f64], field: &[f64]) -> f64 {
        let (nx, ny) = grid.shape();
        let px = FftPlan::new(nx);
        let py = FftPlan::new(ny);
        pde_loss_and_grad(
            &self.config.pde,
            grid,
            self.config.diff_method,
            self.config.in_channels,
            self.config.out_channels,
            input,
            field,
            &px,
            &py,
            false,
        )
        .1
    }

    /// Performs single-instance test-time optimization (TTO), fine-tuning the trained operator
    /// weights on one sample to minimize PDE + IC + BC residuals plus a normalized anchor penalty
    /// keeping the prediction close to the pretrained operator output.
    pub fn test_time_optimize(&self, sample: &PinoSample, tto: &PinoTtoConfig) -> Result<PinoTtoResult, String> {
        let grid = sample.target_grid.as_ref().unwrap_or(&self.config.grid);
        grid.validate()?;
        if grid.dim() != self.config.grid.dim() {
            return Err("TTO sample grid dimension does not match model dimension".into());
        }
        let n_pts = grid.len();
        if sample.input.len() != n_pts * self.config.in_channels {
            return Err(format!(
                "TTO input length mismatch: expected {}, got {}",
                n_pts * self.config.in_channels,
                sample.input.len()
            ));
        }
        let oc = self.config.out_channels;
        if let Some(ref ic) = sample.ic_values {
            validate_ic(grid, oc, ic).map_err(|e| format!("TTO: {e}"))?;
        }
        validate_bcs(grid, oc, &sample.bc_constraints).map_err(|e| format!("TTO: {e}"))?;
        let out_len = n_pts * oc;
        let (nx, ny) = grid.shape();
        let px = FftPlan::new(nx);
        let py = FftPlan::new(ny);
        let anchor_field = self.predict_at_resolution(&sample.input, grid)?;
        let pde_rmse_before = self.eval_pde_rmse_at(grid, &sample.input, &anchor_field);

        let params_base = self.params.clone();
        let theta0 = params_base.pack();
        let mut eval_tto = |th: &[f64]| -> (f64, Vec<f64>) {
            let mut p = params_base.clone();
            p.unpack_from(th);
            let (pred, cache_opt) = fno_forward(
                &self.config,
                &p,
                &self.in_mean,
                &self.in_std,
                &self.out_mean,
                &self.out_std,
                &sample.input,
                grid,
                true,
            );
            let cache = cache_opt.expect("cache requested");
            let mut loss = 0.0;
            let mut g_pred = vec![0.0; out_len];

            if tto.lambda_pde > 0.0 && !matches!(self.config.pde, PinoPde::None) {
                let (mse, _, gp, _) = pde_loss_and_grad(
                    &self.config.pde,
                    grid,
                    self.config.diff_method,
                    self.config.in_channels,
                    oc,
                    &sample.input,
                    &pred,
                    &px,
                    &py,
                    true,
                );
                loss += tto.lambda_pde * mse;
                for i in 0..out_len {
                    g_pred[i] += tto.lambda_pde * gp[i];
                }
            }
            if let Some(ref ic) = sample.ic_values
                && tto.lambda_ic > 0.0
            {
                let mut g_ic = vec![0.0; out_len];
                let l_ic = ic_loss_and_grad(grid, oc, &pred, ic, Some(&mut g_ic));
                loss += tto.lambda_ic * l_ic;
                for i in 0..out_len {
                    g_pred[i] += tto.lambda_ic * g_ic[i];
                }
            }
            if !sample.bc_constraints.is_empty() && tto.lambda_bc > 0.0 {
                let mut g_bc = vec![0.0; out_len];
                let l_bc = bc_loss_and_grad(
                    grid,
                    oc,
                    self.config.diff_method,
                    &pred,
                    &sample.bc_constraints,
                    &px,
                    &py,
                    Some(&mut g_bc),
                );
                loss += tto.lambda_bc * l_bc;
                for i in 0..out_len {
                    g_pred[i] += tto.lambda_bc * g_bc[i];
                }
            }
            if tto.anchor_weight > 0.0 {
                let scale = 2.0 / out_len as f64;
                let mut sum_sq = 0.0;
                for idx in 0..n_pts {
                    for c in 0..oc {
                        let k = idx * oc + c;
                        let inv_s = 1.0 / self.out_std[c];
                        let d = (pred[k] - anchor_field[k]) * inv_s;
                        sum_sq += d * d;
                        g_pred[k] += tto.anchor_weight * scale * d * inv_s;
                    }
                }
                loss += tto.anchor_weight * sum_sq / out_len as f64;
            }
            let mut g_th = p.zeros_like();
            let _ = fno_backward(&self.config, &p, &self.in_std, &self.out_std, &g_pred, &cache, Some(&mut g_th));
            (loss, g_th)
        };

        let (mut best_th, mut best_loss, mut history) =
            adamw_optimize(&theta0, tto.steps, tto.lr, 0.0, None, None, None, &mut eval_tto);

        if tto.lbfgs_iters > 0 && best_loss.is_finite() {
            let lo = vec![-1e4; best_th.len()];
            let hi = vec![1e4; best_th.len()];
            let lcfg = LbfgsbConfig {
                max_iter: tto.lbfgs_iters,
                m: 10,
                gtol: 1e-8,
                ftol: 1e-12,
                max_evals: (tto.lbfgs_iters * 3).max(20),
            };
            let res = minimize_box(&best_th, &lo, &hi, &lcfg, &mut |th| eval_tto(th));
            if res.f.is_finite() && res.f < best_loss {
                best_loss = res.f;
                best_th = res.x;
                history.push(best_loss);
            }
        }

        let mut p_opt = params_base;
        p_opt.unpack_from(&best_th);
        let field = fno_forward(
            &self.config,
            &p_opt,
            &self.in_mean,
            &self.in_std,
            &self.out_mean,
            &self.out_std,
            &sample.input,
            grid,
            false,
        )
        .0;
        let pde_rmse_after = self.eval_pde_rmse_at(grid, &sample.input, &field);
        Ok(PinoTtoResult { field, pde_rmse_before, pde_rmse_after, loss_history: history })
    }

    /// Recovers an unknown input field `a` from sparse observations using exact reverse-mode
    /// gradients `dL/da` through the trained FNO, optional PDE residual, Tikhonov `L2` and
    /// Sobolev `H1` smoothness regularization, optional low-frequency Fourier parameterization,
    /// `active_mask`, diagonal Gauss-Newton/Laplace posterior uncertainty `input_std`, and
    /// optional post-inversion TTO.
    pub fn invert_input(
        &self,
        init_input: &[f64],
        observations: &[PinoObservation],
        inv: &PinoInverseConfig,
    ) -> Result<PinoInverseResult, String> {
        let grid = &self.config.grid;
        let n_pts = grid.len();
        let ic = self.config.in_channels;
        let oc = self.config.out_channels;
        let in_len = n_pts * ic;
        let out_len = n_pts * oc;
        if init_input.len() != in_len || init_input.iter().any(|v| !v.is_finite()) {
            return Err(format!("invert_input expects {in_len} finite values, got {}", init_input.len()));
        }
        let prior = match inv.prior_input {
            Some(ref p) if p.len() == in_len => p.clone(),
            Some(ref p) => return Err(format!("prior_input length {} != {in_len}", p.len())),
            None => init_input.to_vec(),
        };
        let active_mask = match inv.active_mask {
            Some(ref m) if m.len() == in_len => Some(m.clone()),
            Some(ref m) => return Err(format!("active_mask length {} != {in_len}", m.len())),
            None => None,
        };
        for (j, obs) in observations.iter().enumerate() {
            if obs.channel >= oc {
                return Err(format!("observation {j}: channel {} >= out_channels {oc}", obs.channel));
            }
            if !obs.value.is_finite() {
                return Err(format!("observation {j}: non-finite value"));
            }
            if !obs.noise_std.is_finite() || obs.noise_std <= 0.0 {
                return Err(format!(
                    "observation {j}: noise_std must be finite and > 0 (got {})",
                    obs.noise_std
                ));
            }
        }

        let obs_stencils: Vec<([(usize, f64); 4], usize)> =
            observations.iter().map(|o| interp_stencil(grid, &o.coords)).collect();
        let obs_sigmas: Vec<f64> = observations.iter().map(|o| o.noise_std).collect();
        let (nx, ny) = grid.shape();
        let px = FftPlan::new(nx);
        let py = FftPlan::new(ny);

        let eval_field_lg = |a: &[f64]| -> (f64, Vec<f64>) {
            let (pred, cache_opt) = fno_forward(
                &self.config,
                &self.params,
                &self.in_mean,
                &self.in_std,
                &self.out_mean,
                &self.out_std,
                a,
                grid,
                true,
            );
            let cache = cache_opt.expect("cache requested");
            let mut loss = 0.0;
            let mut g_pred = vec![0.0; out_len];
            let mut g_a_direct = vec![0.0; in_len];

            if !observations.is_empty() && inv.lambda_obs > 0.0 {
                let n_obs = observations.len() as f64;
                let mut sum_sq = 0.0;
                for (j, obs) in observations.iter().enumerate() {
                    let (ref st, cnt) = obs_stencils[j];
                    let mut y_hat = 0.0;
                    for &(idx, w) in &st[..cnt] {
                        y_hat += w * pred[idx * oc + obs.channel];
                    }
                    let inv_sig = 1.0 / obs_sigmas[j];
                    let r = (y_hat - obs.value) * inv_sig;
                    sum_sq += r * r;
                    let g_yh = inv.lambda_obs * (2.0 / n_obs) * r * inv_sig;
                    for &(idx, w) in &st[..cnt] {
                        g_pred[idx * oc + obs.channel] += g_yh * w;
                    }
                }
                loss += inv.lambda_obs * sum_sq / n_obs;
            }

            if inv.lambda_pde > 0.0 && !matches!(self.config.pde, PinoPde::None) {
                let (mse, _, g_pde_u, g_pde_a) = pde_loss_and_grad(
                    &self.config.pde,
                    grid,
                    self.config.diff_method,
                    ic,
                    oc,
                    a,
                    &pred,
                    &px,
                    &py,
                    true,
                );
                loss += inv.lambda_pde * mse;
                for i in 0..out_len {
                    g_pred[i] += inv.lambda_pde * g_pde_u[i];
                }
                for i in 0..in_len {
                    g_a_direct[i] += inv.lambda_pde * g_pde_a[i];
                }
            }

            let mut g_a = fno_backward(&self.config, &self.params, &self.in_std, &self.out_std, &g_pred, &cache, None);
            for i in 0..in_len {
                g_a[i] += g_a_direct[i];
            }

            let diff: Vec<f64> = a.iter().zip(&prior).map(|(&ai, &pi)| ai - pi).collect();
            if inv.lambda_l2 > 0.0 {
                let s = 2.0 * inv.lambda_l2 / in_len as f64;
                let sum_sq = diff.iter().map(|d| d * d).sum::<f64>();
                loss += inv.lambda_l2 * sum_sq / in_len as f64;
                for i in 0..in_len {
                    g_a[i] += s * diff[i];
                }
            }
            if inv.lambda_h1 > 0.0 {
                let (l_h1, g_h1) = h1_smoothness_and_grad(grid, ic, &diff);
                loss += inv.lambda_h1 * l_h1;
                for i in 0..in_len {
                    g_a[i] += inv.lambda_h1 * g_h1[i];
                }
            }
            if let Some((lo, hi)) = inv.bounds
                && inv.fourier_modes_keep.is_some()
            {
                // Scale-invariant soft penalty keeps Fourier-parameterized iterates within bounds.
                let span = (hi - lo).max(1e-12);
                let pen = 100.0 * inv.lambda_obs.max(1.0) / (in_len as f64 * span * span);
                for i in 0..in_len {
                    if a[i] < lo {
                        let d = a[i] - lo;
                        loss += pen * d * d;
                        g_a[i] += 2.0 * pen * d;
                    } else if a[i] > hi {
                        let d = a[i] - hi;
                        loss += pen * d * d;
                        g_a[i] += 2.0 * pen * d;
                    }
                }
            }
            (loss, g_a)
        };

        let max_abs_init = init_input.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let max_in_std = self.in_std.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let default_box_lim = max_abs_init.max(max_in_std).max(1.0) * 1e6;

        let (mut recovered_input, loss_history) = if let Some(k_keep) = inv.fourier_modes_keep {
            let basis = FourierInputBasis::new(grid, ic, k_keep);
            let z0 = basis.encode(init_input);
            let mask_ref = active_mask.as_deref();
            let mut eval_z = |z: &[f64]| -> (f64, Vec<f64>) {
                let mut a = basis.decode(z);
                if let Some(m) = mask_ref {
                    for i in 0..in_len {
                        if !m[i] {
                            a[i] = init_input[i];
                        }
                    }
                }
                let (loss, mut ga) = eval_field_lg(&a);
                if let Some(m) = mask_ref {
                    for i in 0..in_len {
                        if !m[i] {
                            ga[i] = 0.0;
                        }
                    }
                }
                (loss, basis.decode_adj(&ga))
            };
            let (mut best_z, mut best_l, mut hist) =
                adamw_optimize(&z0, inv.steps, inv.lr, 0.0, None, None, None, &mut eval_z);
            if inv.lbfgs_iters > 0 && best_l.is_finite() {
                let max_z0 = z0.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let z_lim = default_box_lim.max(max_z0 * 1e6);
                let lo = vec![-z_lim; best_z.len()];
                let hi = vec![z_lim; best_z.len()];
                let lcfg = LbfgsbConfig {
                    max_iter: inv.lbfgs_iters,
                    m: 10,
                    gtol: 1e-8,
                    ftol: 1e-12,
                    max_evals: (inv.lbfgs_iters * 3).max(20),
                };
                let res = minimize_box(&best_z, &lo, &hi, &lcfg, &mut |z| eval_z(z));
                if res.f.is_finite() && res.f < best_l {
                    best_l = res.f;
                    best_z = res.x;
                    hist.push(best_l);
                }
            }
            let mut rec = basis.decode(&best_z);
            for i in 0..in_len {
                if let Some(m) = mask_ref
                    && !m[i]
                {
                    rec[i] = init_input[i];
                    continue;
                }
                if let Some((lo, hi)) = inv.bounds {
                    rec[i] = rec[i].clamp(lo, hi);
                }
            }
            (rec, hist)
        } else {
            let mask_ref = active_mask.as_deref();
            let mut eval_a = |a: &[f64]| -> (f64, Vec<f64>) {
                let (loss, mut ga) = eval_field_lg(a);
                if let Some(m) = mask_ref {
                    for i in 0..in_len {
                        if !m[i] {
                            ga[i] = 0.0;
                        }
                    }
                }
                (loss, ga)
            };
            let (mut best_a, mut best_l, mut hist) =
                adamw_optimize(init_input, inv.steps, inv.lr, 0.0, None, inv.bounds, mask_ref, &mut eval_a);
            if inv.lbfgs_iters > 0 && best_l.is_finite() {
                let (base_lo, base_hi) = inv.bounds.unwrap_or((-default_box_lim, default_box_lim));
                let mut lo = vec![base_lo; in_len];
                let mut hi = vec![base_hi; in_len];
                if let Some(m) = mask_ref {
                    for i in 0..in_len {
                        if !m[i] {
                            lo[i] = init_input[i];
                            hi[i] = init_input[i];
                        }
                    }
                }
                let lcfg = LbfgsbConfig {
                    max_iter: inv.lbfgs_iters,
                    m: 10,
                    gtol: 1e-8,
                    ftol: 1e-12,
                    max_evals: (inv.lbfgs_iters * 3).max(20),
                };
                let res = minimize_box(&best_a, &lo, &hi, &lcfg, &mut |a| eval_a(a));
                if res.f.is_finite() && res.f < best_l {
                    best_l = res.f;
                    best_a = res.x;
                    hist.push(best_l);
                }
            }
            (best_a, hist)
        };

        if let Some(ref m) = active_mask {
            for i in 0..in_len {
                if !m[i] {
                    recovered_input[i] = init_input[i];
                }
            }
        }

        // Diagonal Gauss-Newton / Laplace posterior uncertainty on `recovered_input`.
        let mut h_diag = vec![0.0; in_len];
        if !observations.is_empty() && inv.lambda_obs > 0.0 {
            let (_, cache_opt) = fno_forward(
                &self.config,
                &self.params,
                &self.in_mean,
                &self.in_std,
                &self.out_mean,
                &self.out_std,
                &recovered_input,
                grid,
                true,
            );
            let cache = cache_opt.expect("cache requested");
            let n_obs = observations.len();
            if n_obs <= 128 {
                for (j, obs) in observations.iter().enumerate() {
                    let mut g_pred = vec![0.0; out_len];
                    let inv_sig = 1.0 / obs_sigmas[j];
                    let (ref st, cnt) = obs_stencils[j];
                    for &(idx, w) in &st[..cnt] {
                        g_pred[idx * oc + obs.channel] += w * inv_sig;
                    }
                    let j_row =
                        fno_backward(&self.config, &self.params, &self.in_std, &self.out_std, &g_pred, &cache, None);
                    for i in 0..in_len {
                        h_diag[i] += j_row[i] * j_row[i];
                    }
                }
            } else {
                // Deterministic Rademacher Hutchinson diagonal estimator of J^T J.
                let n_probes = 32usize;
                let mut rng = ChaCha8Rng::seed_from_u64(self.config.seed ^ 0x9e37_79b9_7f4a_7c15);
                for _ in 0..n_probes {
                    let mut g_pred = vec![0.0; out_len];
                    for (j, obs) in observations.iter().enumerate() {
                        let sgn = if rng.random::<bool>() { 1.0 } else { -1.0 };
                        let inv_sig = sgn / obs_sigmas[j];
                        let (ref st, cnt) = obs_stencils[j];
                        for &(idx, w) in &st[..cnt] {
                            g_pred[idx * oc + obs.channel] += w * inv_sig;
                        }
                    }
                    let v =
                        fno_backward(&self.config, &self.params, &self.in_std, &self.out_std, &g_pred, &cache, None);
                    for i in 0..in_len {
                        h_diag[i] += v[i] * v[i] / n_probes as f64;
                    }
                }
            }
        }
        let n_obs_eff = if inv.lambda_obs > 0.0 { observations.len().max(1) as f64 } else { 1.0 };
        let obs_w = if inv.lambda_obs > 0.0 { inv.lambda_obs } else { 1.0 };
        let ((x0, x1), (y0, y1)) = grid.domains();
        let (per_x, per_y) = grid.periodicity();
        let hx = if per_x { (x1 - x0) / nx as f64 } else { (x1 - x0) / (nx - 1).max(1) as f64 };
        let hy = if grid.dim() == 2 {
            if per_y { (y1 - y0) / ny as f64 } else { (y1 - y0) / (ny - 1).max(1) as f64 }
        } else {
            1.0
        };
        let nx_pairs = if per_x { nx } else { nx.saturating_sub(1) };
        let ny_pairs = if grid.dim() == 2 { if per_y { ny } else { ny.saturating_sub(1) } } else { 0 };
        let n_pairs = nx_pairs * ny + if grid.dim() == 2 { nx * ny_pairs } else { 0 };
        let count_h1 = n_pairs * ic;
        let prior_prec_l2 = inv.lambda_l2 * n_obs_eff / (obs_w * in_len as f64);
        let inv_hx2 = 1.0 / (hx * hx);
        let inv_hy2 = 1.0 / (hy * hy);
        let input_std: Vec<f64> = (0..in_len)
            .map(|i| {
                if active_mask.as_ref().is_some_and(|m| !m[i]) {
                    return 0.0;
                }
                let prior_prec_h1 = if count_h1 > 0 && inv.lambda_h1 > 0.0 {
                    let pt = i / ic;
                    let ix = pt / ny;
                    let iy = pt % ny;
                    let deg_x = if per_x {
                        2.0
                    } else if nx <= 1 {
                        0.0
                    } else if ix == 0 || ix == nx - 1 {
                        1.0
                    } else {
                        2.0
                    };
                    let deg_y = if grid.dim() != 2 || ny <= 1 {
                        0.0
                    } else if per_y || (iy > 0 && iy < ny - 1) {
                        2.0
                    } else {
                        1.0
                    };
                    let lap_diag_i = deg_x * inv_hx2 + deg_y * inv_hy2;
                    inv.lambda_h1 * lap_diag_i * n_obs_eff / (obs_w * count_h1 as f64)
                } else {
                    0.0
                };
                let prec = h_diag[i] + prior_prec_l2 + prior_prec_h1;
                if prec > 1e-30 && prec.is_finite() { 1.0 / prec.sqrt() } else { 0.0 }
            })
            .collect();

        // Final prediction (and optional post-inversion TTO).
        let mut predicted_field = self.predict(&recovered_input);
        if let Some(ref tto_cfg) = inv.tto {
            let sample = PinoSample {
                input: recovered_input.clone(),
                target: None,
                target_grid: None,
                ic_values: None,
                bc_constraints: Vec::new(),
            };
            if let Ok(tto_res) = self.test_time_optimize(&sample, tto_cfg) {
                predicted_field = tto_res.field;
            }
        }

        let obs_rmse = if observations.is_empty() {
            0.0
        } else {
            let mse = observations
                .iter()
                .map(|o| {
                    let y_hat = sample_grid_field(grid, &predicted_field, oc, &o.coords, o.channel);
                    let d = y_hat - o.value;
                    d * d
                })
                .sum::<f64>()
                / observations.len() as f64;
            mse.sqrt()
        };
        let pde_rmse = self.eval_pde_rmse(&recovered_input, &predicted_field);

        Ok(PinoInverseResult { recovered_input, input_std, predicted_field, obs_rmse, pde_rmse, loss_history })
    }

    /// Exports a self-contained C99 header implementing forward inference for the trained FNO
    /// using direct truncated DFT (no heap allocation, `<math.h>` only).
    pub fn export_c99(&self, prefix: &str) -> String {
        let p = c_identifier(prefix);
        let up = p.to_ascii_uppercase();
        let cfg = &self.config;
        let is_2d = cfg.grid.dim() == 2;
        let (nx, ny) = cfg.grid.shape();
        let (per_x, per_y) = cfg.grid.periodicity();
        let ((x0, x1), (y0, y1)) = cfg.grid.domains();
        let pad_x = scaled_pad(cfg.pad, cfg.pad_mode, per_x, nx, nx);
        let pad_y = if is_2d { scaled_pad(cfg.pad, cfg.pad_mode, per_y, ny, ny) } else { 0 };
        let nxp = nx + pad_x;
        let nyp = ny + pad_y;
        let n_pts = nx * ny;
        let n_pad = nxp * nyp;
        let d_in = cfg.in_channels + if cfg.append_grid { cfg.grid.dim() } else { 0 };
        let w = cfg.width;
        let pw = cfg.proj_width;
        let oc = cfg.out_channels;
        let kx_eff = if is_2d { cfg.modes_x.min((nxp / 2).max(1)) } else { cfg.modes_x.min(nxp / 2 + 1) };
        let ky_eff = if is_2d { cfg.modes_y.min(nyp / 2 + 1) } else { 1 };
        let use_neg = is_2d && nxp >= 2 && (nxp - kx_eff >= kx_eff);
        let act_id = match cfg.activation {
            PinoActivation::Gelu => 0,
            PinoActivation::Silu => 1,
            PinoActivation::Tanh => 2,
        };
        let pad_id = match cfg.pad_mode {
            PadMode::None => 0,
            PadMode::Zero => 1,
            PadMode::Reflect => 2,
        };

        let fmt_arr = |out: &mut String, name: &str, data: &[f64]| {
            let _ = write!(out, "static const double {name}[{}] = {{", data.len().max(1));
            if data.is_empty() {
                out.push_str("0.0");
            }
            for (k, v) in data.iter().enumerate() {
                if k % 6 == 0 {
                    out.push_str("\n    ");
                }
                let _ = write!(out, "{:e}", if v.is_finite() { *v } else { 0.0 });
                if k + 1 < data.len() {
                    out.push_str(", ");
                }
            }
            out.push_str("\n};\n");
        };

        let mut s = String::new();
        let _ = writeln!(s, "/* {p}.h: PINO/FNO inference header exported by OpenMultiPhysics {}. */", crate::VERSION);
        let _ = writeln!(s, "#ifndef {up}_H\n#define {up}_H\n#include <math.h>\n");
        let _ = writeln!(s, "#define {up}_DIM {}", cfg.grid.dim());
        let _ = writeln!(s, "#define {up}_NX {nx}\n#define {up}_NY {ny}");
        let _ = writeln!(s, "#define {up}_NXP {nxp}\n#define {up}_NYP {nyp}");
        let _ = writeln!(s, "#define {up}_N {n_pts}\n#define {up}_NPAD {n_pad}");
        let _ = writeln!(s, "#define {up}_CIN {}\n#define {up}_DIN {d_in}\n#define {up}_COUT {oc}", cfg.in_channels);
        let _ = writeln!(s, "#define {up}_W {w}\n#define {up}_PW {pw}\n#define {up}_LAYERS {}", cfg.n_layers);
        let _ = writeln!(s, "#define {up}_MX {}\n#define {up}_MY {}", cfg.modes_x, cfg.modes_y);
        let _ = writeln!(s, "#define {up}_KX_EFF {kx_eff}\n#define {up}_KY_EFF {ky_eff}");
        let _ = writeln!(s, "#define {up}_USE_NEG {}\n#define {up}_ACT {act_id}\n#define {up}_PAD_MODE {pad_id}", usize::from(use_neg));
        let _ = writeln!(s, "#define {up}_APPEND_GRID {}", usize::from(cfg.append_grid));
        let _ = writeln!(s, "#define {up}_PER_X {}\n#define {up}_PER_Y {}", usize::from(per_x), usize::from(per_y));
        let _ = writeln!(s, "#define {up}_X0 {:e}\n#define {up}_X1 {:e}", x0, x1);
        let _ = writeln!(s, "#define {up}_Y0 {:e}\n#define {up}_Y1 {:e}\n", y0, y1);

        fmt_arr(&mut s, &format!("{up}_IN_MEAN"), &self.in_mean);
        fmt_arr(&mut s, &format!("{up}_IN_STD"), &self.in_std);
        fmt_arr(&mut s, &format!("{up}_OUT_MEAN"), &self.out_mean);
        fmt_arr(&mut s, &format!("{up}_OUT_STD"), &self.out_std);
        fmt_arr(&mut s, &format!("{up}_P_W"), &self.params.p_w);
        fmt_arr(&mut s, &format!("{up}_P_B"), &self.params.p_b);
        for (l, lw) in self.params.layers.iter().enumerate() {
            fmt_arr(&mut s, &format!("{up}_L{l}_W"), &lw.w);
            fmt_arr(&mut s, &format!("{up}_L{l}_B"), &lw.b);
            fmt_arr(&mut s, &format!("{up}_L{l}_RP_RE"), &lw.rp_re);
            fmt_arr(&mut s, &format!("{up}_L{l}_RP_IM"), &lw.rp_im);
            if is_2d {
                fmt_arr(&mut s, &format!("{up}_L{l}_RM_RE"), &lw.rm_re);
                fmt_arr(&mut s, &format!("{up}_L{l}_RM_IM"), &lw.rm_im);
            }
        }
        fmt_arr(&mut s, &format!("{up}_Q1_W"), &self.params.q1_w);
        fmt_arr(&mut s, &format!("{up}_Q1_B"), &self.params.q1_b);
        fmt_arr(&mut s, &format!("{up}_Q2_W"), &self.params.q2_w);
        fmt_arr(&mut s, &format!("{up}_Q2_B"), &self.params.q2_b);

        let _ = writeln!(
            s,
            "\nstatic double {p}_act(double x) {{
#if {up}_ACT == 0
    double u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(u));
#elif {up}_ACT == 1
    double s = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
    return x * s;
#else
    return tanh(x);
#endif
}}

static int {p}_reflect(int i, int n) {{
    int period, m;
    if (i < n) return i;
    if (n <= 1) return 0;
    period = 2 * (n - 1);
    m = i % period;
    return m < n ? m : period - m;
}}

static void {p}_spectral_layer(
    const double cur[{up}_NPAD * {up}_W],
    const double lw[{up}_W * {up}_W],
    const double lb[{up}_W],
    const double rp_re[],
    const double rp_im[],
    const double rm_re[],
    const double rm_im[],
    double out[{up}_NPAD * {up}_W]
) {{
    const double two_pi = 6.28318530717958647692;
    const double inv_npad = 1.0 / (double){up}_NPAD;
    int p, o, i, ix, iy, kx, ky;
    (void)rm_re; (void)rm_im;
    for (p = 0; p < {up}_NPAD; ++p) {{
        for (o = 0; o < {up}_W; ++o) {{
            double acc = lb[o];
            for (i = 0; i < {up}_W; ++i) acc += lw[o * {up}_W + i] * cur[p * {up}_W + i];
            out[p * {up}_W + o] = acc;
        }}
    }}
#if {up}_DIM == 1
    for (kx = 0; kx < {up}_KX_EFF; ++kx) {{
        double xre[{up}_W], xim[{up}_W], yre[{up}_W], yim[{up}_W];
        double mult = (kx == 0 || ({up}_NXP % 2 == 0 && kx == {up}_NXP / 2)) ? 1.0 : 2.0;
        for (i = 0; i < {up}_W; ++i) {{
            double sr = 0.0, si = 0.0;
            for (ix = 0; ix < {up}_NXP; ++ix) {{
                double ang = two_pi * (double)kx * (double)ix / (double){up}_NXP;
                double v = cur[ix * {up}_W + i];
                sr += v * cos(ang);
                si -= v * sin(ang);
            }}
            xre[i] = sr * inv_npad;
            xim[i] = si * inv_npad;
        }}
        for (o = 0; o < {up}_W; ++o) {{
            double sr = 0.0, si = 0.0;
            int woff = (kx * {up}_W + o) * {up}_W;
            for (i = 0; i < {up}_W; ++i) {{
                double rr = rp_re[woff + i], ri = rp_im[woff + i];
                sr += rr * xre[i] - ri * xim[i];
                si += rr * xim[i] + ri * xre[i];
            }}
            yre[o] = sr;
            yim[o] = si;
        }}
        for (ix = 0; ix < {up}_NXP; ++ix) {{
            double ang = two_pi * (double)kx * (double)ix / (double){up}_NXP;
            double ca = cos(ang), sa = sin(ang);
            for (o = 0; o < {up}_W; ++o) {{
                out[ix * {up}_W + o] += mult * (yre[o] * ca - yim[o] * sa);
            }}
        }}
    }}
#else
    for (ky = 0; ky < {up}_KY_EFF; ++ky) {{
        double mult = (ky == 0 || ({up}_NYP % 2 == 0 && ky == {up}_NYP / 2)) ? 1.0 : 2.0;
        int pass;
        for (pass = 0; pass < ({up}_USE_NEG ? 2 : 1); ++pass) {{
            for (kx = 0; kx < {up}_KX_EFF; ++kx) {{
                int fx = pass == 0 ? kx : ({up}_NXP - {up}_KX_EFF + kx);
                int rmx = pass == 0 ? kx : ({up}_MX - {up}_KX_EFF + kx);
                const double *r_re = pass == 0 ? rp_re : rm_re;
                const double *r_im = pass == 0 ? rp_im : rm_im;
                double xre[{up}_W], xim[{up}_W], yre[{up}_W], yim[{up}_W];
                for (i = 0; i < {up}_W; ++i) {{
                    double sr = 0.0, si = 0.0;
                    for (ix = 0; ix < {up}_NXP; ++ix) {{
                        double ax = (double)fx * (double)ix / (double){up}_NXP;
                        for (iy = 0; iy < {up}_NYP; ++iy) {{
                            double ang = two_pi * (ax + (double)ky * (double)iy / (double){up}_NYP);
                            double v = cur[(ix * {up}_NYP + iy) * {up}_W + i];
                            sr += v * cos(ang);
                            si -= v * sin(ang);
                        }}
                    }}
                    xre[i] = sr * inv_npad;
                    xim[i] = si * inv_npad;
                }}
                for (o = 0; o < {up}_W; ++o) {{
                    double sr = 0.0, si = 0.0;
                    int woff = ((rmx * {up}_MY + ky) * {up}_W + o) * {up}_W;
                    for (i = 0; i < {up}_W; ++i) {{
                        double rr = r_re[woff + i], ri = r_im[woff + i];
                        sr += rr * xre[i] - ri * xim[i];
                        si += rr * xim[i] + ri * xre[i];
                    }}
                    yre[o] = sr;
                    yim[o] = si;
                }}
                for (ix = 0; ix < {up}_NXP; ++ix) {{
                    double ax = (double)fx * (double)ix / (double){up}_NXP;
                    for (iy = 0; iy < {up}_NYP; ++iy) {{
                        double ang = two_pi * (ax + (double)ky * (double)iy / (double){up}_NYP);
                        double ca = cos(ang), sa = sin(ang);
                        int pos = (ix * {up}_NYP + iy) * {up}_W;
                        for (o = 0; o < {up}_W; ++o) {{
                            out[pos + o] += mult * (yre[o] * ca - yim[o] * sa);
                        }}
                    }}
                }}
            }}
        }}
    }}
#endif
    for (p = 0; p < {up}_NPAD * {up}_W; ++p) out[p] = {p}_act(out[p]);
}}

static void {p}_predict(const double in[{up}_N * {up}_CIN], double out[{up}_N * {up}_COUT]) {{
    /* Static scratch buffers avoid large stack frames; non-reentrant / single-threaded. */
    static double buf_a[{up}_NPAD * {up}_W];
    static double buf_b[{up}_NPAD * {up}_W];
    static double xin[{up}_DIN];
    static double h[{up}_PW];
    int ix, iy, c, o, i;
    for (ix = 0; ix < {up}_NPAD * {up}_W; ++ix) buf_a[ix] = 0.0;
    for (ix = 0; ix < {up}_NX; ++ix) {{
        double cx = {up}_PER_X ? ({up}_X0 + ({up}_X1 - {up}_X0) * (double)ix / (double){up}_NX)
                               : ({up}_X0 + ({up}_X1 - {up}_X0) * (double)ix / (double)({up}_NX > 1 ? {up}_NX - 1 : 1));
        for (iy = 0; iy < {up}_NY; ++iy) {{
            int p = ix * {up}_NY + iy;
            int pp = ix * {up}_NYP + iy;
            for (c = 0; c < {up}_CIN; ++c)
                xin[c] = (in[p * {up}_CIN + c] - {up}_IN_MEAN[c]) / {up}_IN_STD[c];
#if {up}_APPEND_GRID
            xin[{up}_CIN] = 2.0 * (cx - {up}_X0) / ({up}_X1 - {up}_X0) - 1.0;
#if {up}_DIM == 2
            {{
                double cy = {up}_PER_Y ? ({up}_Y0 + ({up}_Y1 - {up}_Y0) * (double)iy / (double){up}_NY)
                                       : ({up}_Y0 + ({up}_Y1 - {up}_Y0) * (double)iy / (double)({up}_NY > 1 ? {up}_NY - 1 : 1));
                xin[{up}_CIN + 1] = 2.0 * (cy - {up}_Y0) / ({up}_Y1 - {up}_Y0) - 1.0;
            }}
#endif
#endif
            for (o = 0; o < {up}_W; ++o) {{
                double acc = {up}_P_B[o];
                for (i = 0; i < {up}_DIN; ++i) acc += {up}_P_W[o * {up}_DIN + i] * xin[i];
                buf_a[pp * {up}_W + o] = acc;
            }}
        }}
    }}
#if {up}_PAD_MODE == 2
    for (ix = 0; ix < {up}_NXP; ++ix) {{
        int sx = {p}_reflect(ix, {up}_NX);
        for (iy = 0; iy < {up}_NYP; ++iy) {{
            if (ix < {up}_NX && iy < {up}_NY) continue;
            int sy = {p}_reflect(iy, {up}_NY);
            int dst = (ix * {up}_NYP + iy) * {up}_W;
            int src = (sx * {up}_NYP + sy) * {up}_W;
            for (o = 0; o < {up}_W; ++o) buf_a[dst + o] = buf_a[src + o];
        }}
    }}
#endif"
        );

        for l in 0..cfg.n_layers {
            let (src, dst) = if l % 2 == 0 { ("buf_a", "buf_b") } else { ("buf_b", "buf_a") };
            let (rm_re, rm_im) = if is_2d {
                (format!("{up}_L{l}_RM_RE"), format!("{up}_L{l}_RM_IM"))
            } else {
                ("0".to_string(), "0".to_string())
            };
            let _ = writeln!(
                s,
                "    {p}_spectral_layer({src}, {up}_L{l}_W, {up}_L{l}_B, {up}_L{l}_RP_RE, {up}_L{l}_RP_IM, {rm_re}, {rm_im}, {dst});"
            );
        }
        let final_buf = if cfg.n_layers % 2 == 0 { "buf_a" } else { "buf_b" };
        let _ = writeln!(
            s,
            "    for (ix = 0; ix < {up}_NX; ++ix) {{
        for (iy = 0; iy < {up}_NY; ++iy) {{
            int p = ix * {up}_NY + iy;
            int pp = ix * {up}_NYP + iy;
            for (o = 0; o < {up}_PW; ++o) {{
                double acc = {up}_Q1_B[o];
                for (i = 0; i < {up}_W; ++i) acc += {up}_Q1_W[o * {up}_W + i] * {final_buf}[pp * {up}_W + i];
                h[o] = {p}_act(acc);
            }}
            for (o = 0; o < {up}_COUT; ++o) {{
                double acc = {up}_Q2_B[o];
                for (i = 0; i < {up}_PW; ++i) acc += {up}_Q2_W[o * {up}_PW + i] * h[i];
                out[p * {up}_COUT + o] = {up}_OUT_MEAN[o] + {up}_OUT_STD[o] * acc;
            }}
        }}
    }}
}}

#endif /* {up}_H */"
        );
        s
    }

    pub fn config(&self) -> &PinoConfig {
        &self.config
    }

    pub fn meta(&self) -> &FieldMeta {
        &self.meta
    }

    pub fn grid(&self) -> &PinoGrid {
        &self.config.grid
    }

    pub fn n_params(&self) -> usize {
        self.params.n_params()
    }

    pub fn train_rel_l2(&self) -> f64 {
        self.train_rel_l2
    }

    pub fn train_pde_rmse(&self) -> f64 {
        self.train_pde_rmse
    }

    pub fn loss_history(&self) -> &[f64] {
        &self.loss_history
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// Attaches scalar parameter names and bounds to a trained operator so GUI explorers can drive it via sliders.
    pub fn with_param_space(mut self, names: Vec<String>, bounds: Vec<(f64, f64)>) -> Self {
        let n = names.len().min(bounds.len()).min(self.config.in_channels);
        self.param_names = names.into_iter().take(n).collect();
        self.bounds = bounds
            .into_iter()
            .take(n)
            .map(|(a, b)| if a <= b { (a, b) } else { (b, a) })
            .collect();
        self
    }

    /// Human-readable one-block summary of architecture, PDE, and training accuracy.
    pub fn summary(&self) -> String {
        let (nx, ny) = self.config.grid.shape();
        format!(
            "PINO ROM '{}' [{}]: {}D grid {}x{}, {} -> {} ch, width {}, {} layers, modes {}x{}, PDE {:?}, {} params, {} sample(s), rel L2 = {:.4e}, PDE RMSE = {:.4e}",
            self.meta.name,
            self.meta.unit,
            self.config.grid.dim(),
            nx,
            ny,
            self.config.in_channels,
            self.config.out_channels,
            self.config.width,
            self.config.n_layers,
            self.config.modes_x,
            self.config.modes_y,
            self.config.pde,
            self.n_params(),
            self.n_train,
            self.train_rel_l2,
            self.train_pde_rmse,
        )
    }

    /// Diagnostics record compatible with surrogate reporting tools (in-sample training metrics).
    pub fn diagnostics(&self) -> SurrogateDiagnostics {
        SurrogateDiagnostics {
            output_name: self.meta.name.clone(),
            kind: SurrogateKind::MlpPinn,
            q2_loo: (1.0 - self.train_rel_l2 * self.train_rel_l2).clamp(-1.0, 1.0),
            nrmse: self.train_rel_l2,
            n_train: self.n_train,
            warning: Some("in-sample metric (1 - train_rel_l2^2), not leave-one-out CV".into()),
        }
    }
}

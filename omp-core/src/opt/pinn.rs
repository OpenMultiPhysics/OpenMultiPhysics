//! Pure-Rust Physics-Informed Neural Network (`MlpPinn`) with `Tanh` / `Silu` activations,
//! input/output normalization, exact forward 2-jet 1st/2nd input derivatives, exact
//! reverse-over-2-jet parameter gradients, and hybrid AdamW + L-BFGS-B training.
//!
//! References: the physics-informed loss (PDE residual and boundary terms at collocation points) follows M. Raissi,
//! P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward
//! and inverse problems involving nonlinear partial differential equations", J. Comput. Phys. 378 (2019) 686-707;
//! Adam: D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization", ICLR 2015; decoupled weight decay (AdamW):
//! I. Loshchilov, F. Hutter, "Decoupled weight decay regularization", ICLR 2019.

use crate::opt::lbfgsb::{minimize_box, LbfgsbConfig};
use crate::opt::onnx_npu::{CompiledPinnInference, InferenceBackend};
use crate::opt::schema::{SurrogateDiagnostics, SurrogateKind};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Smooth activation function for [`MlpPinn`] hidden layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Activation {
    #[default]
    Tanh,
    Silu,
}

/// Hyperparameters and composite loss weights for training [`MlpPinn`].
#[derive(Clone, Debug)]
pub struct PinnConfig {
    pub hidden: Vec<usize>,
    pub activation: Activation,
    pub epochs: usize,
    pub lr: f64,
    pub lbfgs_iters: usize,
    pub lambda_data: f64,
    pub lambda_pde: f64,
    pub lambda_bc: f64,
    pub lambda_cons: f64,
    pub seed: u64,
    /// Optional physical residual scale for nondimensionalizing PDE and custom conservation losses.
    /// When `None`, defaults to `y_std * max_alpha^2` (or `y_std * (alpha[0]^2 + 2|zeta||omega_n|alpha[0] + omega_n^2)` for `DampedOscillator`).
    pub residual_scale: Option<f64>,
}

impl Default for PinnConfig {
    fn default() -> Self {
        Self {
            hidden: vec![32, 32],
            activation: Activation::Tanh,
            epochs: 800,
            lr: 5e-3,
            lbfgs_iters: 150,
            lambda_data: 1.0,
            lambda_pde: 1.0,
            lambda_bc: 10.0,
            lambda_cons: 1.0,
            seed: 42,
            residual_scale: None,
        }
    }
}

/// Physics PDE residual specification evaluated at `(x, u, du_dx, diag_d2u_dx2)`.
#[derive(Clone)]
pub enum PdeResidual {
    /// Steady heat / Poisson equation `sum_j d2u/dx_j^2 + q_over_k = 0` (reduces to `u'' + q/k = 0` in 1D).
    SteadyHeat1D { q_over_k: f64 },
    /// Damped harmonic oscillator `u''(t) + 2 * zeta * omega_n * u'(t) + omega_n^2 * u(t) = 0` along coordinate 0.
    DampedOscillator { omega_n: f64, zeta: f64 },
    /// User-supplied residual `r(x, u, du_dx, diag_d2u_dx2) = 0`.
    Custom(Arc<dyn Fn(&[f64], f64, &[f64], &[f64]) -> f64 + Send + Sync>),
}

impl fmt::Debug for PdeResidual {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SteadyHeat1D { q_over_k } => f
                .debug_struct("SteadyHeat1D")
                .field("q_over_k", q_over_k)
                .finish(),
            Self::DampedOscillator { omega_n, zeta } => f
                .debug_struct("DampedOscillator")
                .field("omega_n", omega_n)
                .field("zeta", zeta)
                .finish(),
            Self::Custom(_) => f.write_str("PdeResidual::Custom(<fn>)"),
        }
    }
}

/// Optional conservation or flux constraint penalized with weight `lambda_cons`.
#[derive(Clone)]
pub enum ConservationSpec {
    /// Neumann / flux boundary conditions `grad u(x_k) . n_k = targets[k]`.
    NeumannBc {
        points: Vec<Vec<f64>>,
        normals: Vec<Vec<f64>>,
        targets: Vec<f64>,
    },
    /// Global integral balance `(sum_k weights[k] * u(points[k]) - target)^2`.
    IntegralSum {
        points: Vec<Vec<f64>>,
        weights: Vec<f64>,
        target: f64,
    },
    /// Pointwise custom conservation residual `r(x, u, du_dx, diag_d2u_dx2) = 0`.
    Residual {
        points: Vec<Vec<f64>>,
        eval: Arc<dyn Fn(&[f64], f64, &[f64], &[f64]) -> f64 + Send + Sync>,
    },
}

impl fmt::Debug for ConservationSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeumannBc { points, .. } => f
                .debug_struct("NeumannBc")
                .field("n_points", &points.len())
                .finish(),
            Self::IntegralSum { points, target, .. } => f
                .debug_struct("IntegralSum")
                .field("n_points", &points.len())
                .field("target", target)
                .finish(),
            Self::Residual { points, .. } => f
                .debug_struct("Residual")
                .field("n_points", &points.len())
                .finish(),
        }
    }
}

/// Pure-Rust Physics-Informed Multi-Layer Perceptron surrogate and PDE solver.
#[derive(Clone, Debug)]
pub struct MlpPinn {
    pub dim: usize,
    pub dims: Vec<usize>,
    pub activation: Activation,
    theta: Vec<f64>,
    layer_offsets: Vec<usize>,
    act_offsets: Vec<usize>,
    max_w: usize,
    pub x_lo: Vec<f64>,
    pub x_span: Vec<f64>,
    pub y_mean: f64,
    pub y_std: f64,
    pub final_loss: f64,
    pub q2_fit: f64,
    pub nrmse_fit: f64,
    pub n_train: usize,
    pub cv_folds: usize,
    pub nan_grad_epochs: usize,
    n_data: usize,
    inference_backend: InferenceBackend,
    compiled_cache: Arc<OnceLock<CompiledPinnInference>>,
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn act_val(z: f64, act: Activation) -> f64 {
    match act {
        Activation::Tanh => z.tanh(),
        Activation::Silu => z * sigmoid(z),
    }
}

#[inline]
fn act_val_deriv1(z: f64, act: Activation) -> (f64, f64) {
    match act {
        Activation::Tanh => {
            let t = z.tanh();
            (t, 1.0 - t * t)
        }
        Activation::Silu => {
            let s = sigmoid(z);
            (z * s, s + z * s * (1.0 - s))
        }
    }
}

#[inline]
fn act_derivs(z: f64, act: Activation) -> (f64, f64, f64, f64) {
    match act {
        Activation::Tanh => {
            let t = z.tanh();
            let s1 = 1.0 - t * t;
            let s2 = -2.0 * t * s1;
            let s3 = -2.0 * s1 * (1.0 - 3.0 * t * t);
            (t, s1, s2, s3)
        }
        Activation::Silu => {
            let s = sigmoid(z);
            let sp1 = s * (1.0 - s);
            let sp2 = sp1 * (1.0 - 2.0 * s);
            let sp3 = sp1 * (1.0 - 6.0 * s + 6.0 * s * s);
            (z * s, s + z * sp1, 2.0 * sp1 + z * sp2, 3.0 * sp2 + z * sp3)
        }
    }
}

fn compute_layout(dims: &[usize]) -> (Vec<usize>, Vec<usize>, usize, usize) {
    let n_layers = dims.len() - 1;
    let mut layer_offsets = Vec::with_capacity(n_layers);
    let mut cur_p = 0usize;
    for l in 0..n_layers {
        layer_offsets.push(cur_p);
        cur_p += dims[l + 1] * dims[l] + dims[l + 1];
    }
    let mut act_offsets = Vec::with_capacity(n_layers + 1);
    let mut cur_a = 0usize;
    for &w in dims {
        act_offsets.push(cur_a);
        cur_a += w;
    }
    let max_w = *dims.iter().max().unwrap_or(&1);
    (layer_offsets, act_offsets, cur_p, max_w)
}

struct Workspace0 {
    acts: Vec<f64>,
    s1: Vec<f64>,
    ba: Vec<f64>,
    next_ba: Vec<f64>,
    bz: Vec<f64>,
}

impl Workspace0 {
    fn new(dims: &[usize]) -> Self {
        let d0 = dims[0];
        let total_acts: usize = dims.iter().sum();
        let total_hidden = total_acts - d0 - dims[dims.len() - 1];
        let max_w = *dims.iter().max().unwrap_or(&1);
        Self {
            acts: vec![0.0; total_acts],
            s1: vec![0.0; total_hidden],
            ba: vec![0.0; max_w],
            next_ba: vec![0.0; max_w],
            bz: vec![0.0; max_w],
        }
    }
}

struct Workspace2 {
    acts: Vec<f64>,
    a1: Vec<f64>,
    a2: Vec<f64>,
    z0: Vec<f64>,
    z1: Vec<f64>,
    z2: Vec<f64>,
    s1: Vec<f64>,
    s2: Vec<f64>,
    s3: Vec<f64>,
    ba0: Vec<f64>,
    ba1: Vec<f64>,
    ba2: Vec<f64>,
    next_ba0: Vec<f64>,
    next_ba1: Vec<f64>,
    next_ba2: Vec<f64>,
    bz0: Vec<f64>,
    bz1: Vec<f64>,
    bz2: Vec<f64>,
    du: Vec<f64>,
    d2u: Vec<f64>,
    du_work: Vec<f64>,
    d2u_work: Vec<f64>,
    dr_du1: Vec<f64>,
    dr_du2: Vec<f64>,
    bu1: Vec<f64>,
    bu2: Vec<f64>,
}

impl Workspace2 {
    fn new(dims: &[usize]) -> Self {
        let d = dims[0];
        let total_acts: usize = dims.iter().sum();
        let total_out = total_acts - d;
        let total_hidden = total_out - dims[dims.len() - 1];
        let max_w = *dims.iter().max().unwrap_or(&1);
        Self {
            acts: vec![0.0; total_acts],
            a1: vec![0.0; d * total_out],
            a2: vec![0.0; d * total_out],
            z0: vec![0.0; max_w],
            z1: vec![0.0; d * total_hidden],
            z2: vec![0.0; d * total_hidden],
            s1: vec![0.0; total_hidden],
            s2: vec![0.0; total_hidden],
            s3: vec![0.0; total_hidden],
            ba0: vec![0.0; max_w],
            ba1: vec![0.0; d * max_w],
            ba2: vec![0.0; d * max_w],
            next_ba0: vec![0.0; max_w],
            next_ba1: vec![0.0; d * max_w],
            next_ba2: vec![0.0; d * max_w],
            bz0: vec![0.0; max_w],
            bz1: vec![0.0; d * max_w],
            bz2: vec![0.0; d * max_w],
            du: vec![0.0; d],
            d2u: vec![0.0; d],
            du_work: vec![0.0; d],
            d2u_work: vec![0.0; d],
            dr_du1: vec![0.0; d],
            dr_du2: vec![0.0; d],
            bu1: vec![0.0; d],
            bu2: vec![0.0; d],
        }
    }
}

fn forward_val_slice(
    dims: &[usize],
    offsets: &[usize],
    act: Activation,
    th: &[f64],
    buf_a: &mut [f64],
    buf_b: &mut [f64],
) -> f64 {
    let n_layers = dims.len() - 1;
    for l in 0..n_layers {
        let fin = dims[l];
        let fout = dims[l + 1];
        let w_off = offsets[l];
        let b_off = w_off + fout * fin;
        let (src, dst): (&[f64], &mut [f64]) = if l % 2 == 0 {
            (&*buf_a, &mut *buf_b)
        } else {
            (&*buf_b, &mut *buf_a)
        };
        for r in 0..fout {
            let mut z = th[b_off + r];
            let row = w_off + r * fin;
            for c in 0..fin {
                z += th[row + c] * src[c];
            }
            dst[r] = if l + 1 < n_layers {
                act_val(z, act)
            } else {
                z
            };
        }
    }
    if n_layers % 2 == 0 { buf_a[0] } else { buf_b[0] }
}

fn forward_0jet_ws(
    dims: &[usize],
    offsets: &[usize],
    act_offsets: &[usize],
    act: Activation,
    th: &[f64],
    x_hat: &[f64],
    ws: &mut Workspace0,
) -> f64 {
    let n_layers = dims.len() - 1;
    let d0 = dims[0];
    ws.acts[0..d0].copy_from_slice(x_hat);
    for l in 0..n_layers {
        let fin = dims[l];
        let fout = dims[l + 1];
        let w_off = offsets[l];
        let b_off = w_off + fout * fin;
        let in_off = act_offsets[l];
        let out_off = act_offsets[l + 1];
        for r in 0..fout {
            let mut z = th[b_off + r];
            let row = w_off + r * fin;
            for c in 0..fin {
                z += th[row + c] * ws.acts[in_off + c];
            }
            if l + 1 < n_layers {
                let (s0, d1) = act_val_deriv1(z, act);
                ws.acts[out_off + r] = s0;
                ws.s1[out_off - d0 + r] = d1;
            } else {
                ws.acts[out_off + r] = z;
            }
        }
    }
    ws.acts[act_offsets[n_layers]]
}

fn backward_0jet_ws(
    dims: &[usize],
    offsets: &[usize],
    act_offsets: &[usize],
    th: &[f64],
    ws: &mut Workspace0,
    bu0: f64,
    g_theta: &mut [f64],
) {
    let n_layers = dims.len() - 1;
    let d0 = dims[0];
    ws.ba[0] = bu0;
    for l in (0..n_layers).rev() {
        let fin = dims[l];
        let fout = dims[l + 1];
        let w_off = offsets[l];
        let b_off = w_off + fout * fin;
        let in_off = act_offsets[l];
        let out_off = act_offsets[l + 1];
        if l + 1 < n_layers {
            let s1_off = out_off - d0;
            for r in 0..fout {
                ws.bz[r] = ws.ba[r] * ws.s1[s1_off + r];
            }
        } else {
            ws.bz[..fout].copy_from_slice(&ws.ba[..fout]);
        }
        for r in 0..fout {
            let bzr = ws.bz[r];
            g_theta[b_off + r] += bzr;
            let g_row = w_off + r * fin;
            for c in 0..fin {
                g_theta[g_row + c] += bzr * ws.acts[in_off + c];
            }
        }
        if l > 0 {
            ws.next_ba[..fin].fill(0.0);
            for r in 0..fout {
                let w_row = w_off + r * fin;
                let bzr = ws.bz[r];
                for c in 0..fin {
                    ws.next_ba[c] += th[w_row + c] * bzr;
                }
            }
            ws.ba[..fin].copy_from_slice(&ws.next_ba[..fin]);
        }
    }
}

fn forward_2jet_ws(
    dims: &[usize],
    offsets: &[usize],
    act_offsets: &[usize],
    act: Activation,
    th: &[f64],
    x_hat: &[f64],
    ws: &mut Workspace2,
) {
    let d = dims[0];
    let n_layers = dims.len() - 1;
    ws.acts[..d].copy_from_slice(x_hat);

    for l in 0..n_layers {
        let fin = dims[l];
        let fout = dims[l + 1];
        let w_off = offsets[l];
        let b_off = w_off + fout * fin;
        let in_off = act_offsets[l];
        let out_off = act_offsets[l + 1];
        let h_off = out_off - d;
        let out_j_off = d * h_off;

        for r in 0..fout {
            let mut acc = th[b_off + r];
            let row = w_off + r * fin;
            for c in 0..fin {
                acc += th[row + c] * ws.acts[in_off + c];
            }
            ws.z0[r] = acc;
        }

        if l == 0 {
            // Identity-input shortcut: a1^(0) = I_d, a2^(0) = 0 -> z1[j, r] = W[r, j], z2 = 0.
            if l + 1 < n_layers {
                for r in 0..fout {
                    let (v0, v1, v2, v3) = act_derivs(ws.z0[r], act);
                    ws.acts[out_off + r] = v0;
                    ws.s1[h_off + r] = v1;
                    ws.s2[h_off + r] = v2;
                    ws.s3[h_off + r] = v3;
                }
                for j in 0..d {
                    let base = out_j_off + j * fout;
                    for r in 0..fout {
                        let w_rj = th[w_off + r * d + j];
                        let idx = base + r;
                        ws.z1[idx] = w_rj;
                        ws.z2[idx] = 0.0;
                        ws.a1[idx] = w_rj * ws.s1[h_off + r];
                        ws.a2[idx] = w_rj * w_rj * ws.s2[h_off + r];
                    }
                }
            } else {
                ws.acts[out_off] = ws.z0[0];
                for j in 0..d {
                    ws.a1[out_j_off + j] = th[w_off + j];
                    ws.a2[out_j_off + j] = 0.0;
                }
            }
        } else {
            let prev_j_off = d * (in_off - d);
            if l + 1 < n_layers {
                for r in 0..fout {
                    let (v0, v1, v2, v3) = act_derivs(ws.z0[r], act);
                    ws.acts[out_off + r] = v0;
                    ws.s1[h_off + r] = v1;
                    ws.s2[h_off + r] = v2;
                    ws.s3[h_off + r] = v3;
                }
                for j in 0..d {
                    let prev_base = prev_j_off + j * fin;
                    let out_base = out_j_off + j * fout;
                    for r in 0..fout {
                        let row = w_off + r * fin;
                        let mut acc1 = 0.0;
                        let mut acc2 = 0.0;
                        for c in 0..fin {
                            let wrc = th[row + c];
                            acc1 += wrc * ws.a1[prev_base + c];
                            acc2 += wrc * ws.a2[prev_base + c];
                        }
                        let idx = out_base + r;
                        ws.z1[idx] = acc1;
                        ws.z2[idx] = acc2;
                        ws.a1[idx] = acc1 * ws.s1[h_off + r];
                        ws.a2[idx] = acc2 * ws.s1[h_off + r] + acc1 * acc1 * ws.s2[h_off + r];
                    }
                }
            } else {
                ws.acts[out_off] = ws.z0[0];
                for j in 0..d {
                    let prev_base = prev_j_off + j * fin;
                    let mut acc1 = 0.0;
                    let mut acc2 = 0.0;
                    for c in 0..fin {
                        let wrc = th[w_off + c];
                        acc1 += wrc * ws.a1[prev_base + c];
                        acc2 += wrc * ws.a2[prev_base + c];
                    }
                    ws.a1[out_j_off + j] = acc1;
                    ws.a2[out_j_off + j] = acc2;
                }
            }
        }
    }
}

fn backward_2jet_ws(
    dims: &[usize],
    offsets: &[usize],
    act_offsets: &[usize],
    th: &[f64],
    ws: &mut Workspace2,
    bu0: f64,
    g_theta: &mut [f64],
) {
    let d = dims[0];
    let n_layers = dims.len() - 1;

    ws.ba0[0] = bu0;
    ws.ba1[..d].copy_from_slice(&ws.bu1[..d]);
    ws.ba2[..d].copy_from_slice(&ws.bu2[..d]);

    for l in (0..n_layers).rev() {
        let fin = dims[l];
        let fout = dims[l + 1];
        let w_off = offsets[l];
        let b_off = w_off + fout * fin;
        let in_off = act_offsets[l];
        let h_off = act_offsets[l + 1] - d;
        let j_off = d * h_off;

        if l + 1 < n_layers {
            for r in 0..fout {
                let s1r = ws.s1[h_off + r];
                let s2r = ws.s2[h_off + r];
                let s3r = ws.s3[h_off + r];
                let mut acc0 = ws.ba0[r] * s1r;
                for j in 0..d {
                    let idx = j * fout + r;
                    let z1jr = ws.z1[j_off + idx];
                    let z2jr = ws.z2[j_off + idx];
                    let ba1jr = ws.ba1[idx];
                    let ba2jr = ws.ba2[idx];
                    ws.bz2[idx] = ba2jr * s1r;
                    ws.bz1[idx] = ba1jr * s1r + 2.0 * ba2jr * s2r * z1jr;
                    acc0 += ba1jr * s2r * z1jr + ba2jr * (s2r * z2jr + s3r * z1jr * z1jr);
                }
                ws.bz0[r] = acc0;
            }
        } else {
            ws.bz0[0] = ws.ba0[0];
            ws.bz1[..d].copy_from_slice(&ws.ba1[..d]);
            ws.bz2[..d].copy_from_slice(&ws.ba2[..d]);
        }

        if l > 0 {
            let prev_j_off = d * (in_off - d);
            for r in 0..fout {
                let b0r = ws.bz0[r];
                g_theta[b_off + r] += b0r;
                let g_row = w_off + r * fin;
                for c in 0..fin {
                    let mut g = b0r * ws.acts[in_off + c];
                    for j in 0..d {
                        let b_idx = j * fout + r;
                        let a_idx = prev_j_off + j * fin + c;
                        g += ws.bz1[b_idx] * ws.a1[a_idx] + ws.bz2[b_idx] * ws.a2[a_idx];
                    }
                    g_theta[g_row + c] += g;
                }
            }

            ws.next_ba0[..fin].fill(0.0);
            ws.next_ba1[..d * fin].fill(0.0);
            ws.next_ba2[..d * fin].fill(0.0);
            for r in 0..fout {
                let w_row = w_off + r * fin;
                let b0r = ws.bz0[r];
                for c in 0..fin {
                    ws.next_ba0[c] += th[w_row + c] * b0r;
                }
            }
            for j in 0..d {
                let dst_j = j * fin;
                let src_j = j * fout;
                for r in 0..fout {
                    let w_row = w_off + r * fin;
                    let b1jr = ws.bz1[src_j + r];
                    let b2jr = ws.bz2[src_j + r];
                    for c in 0..fin {
                        let wrc = th[w_row + c];
                        ws.next_ba1[dst_j + c] += wrc * b1jr;
                        ws.next_ba2[dst_j + c] += wrc * b2jr;
                    }
                }
            }
            ws.ba0[..fin].copy_from_slice(&ws.next_ba0[..fin]);
            ws.ba1[..d * fin].copy_from_slice(&ws.next_ba1[..d * fin]);
            ws.ba2[..d * fin].copy_from_slice(&ws.next_ba2[..d * fin]);
        } else {
            // Layer-0 identity shortcut: a1^(0) = I_d, a2^(0) = 0.
            for r in 0..fout {
                let b0r = ws.bz0[r];
                g_theta[b_off + r] += b0r;
                let g_row = w_off + r * fin;
                for c in 0..fin {
                    g_theta[g_row + c] += b0r * ws.acts[in_off + c] + ws.bz1[c * fout + r];
                }
            }
        }
    }
}

#[inline]
fn fd_step(v: f64, scale: f64) -> f64 {
    1e-6 * v.abs().max(1e-3 * scale.abs()).max(1e-30)
}

#[allow(clippy::too_many_arguments)]
fn eval_custom_residual_with_sens(
    f: &(dyn Fn(&[f64], f64, &[f64], &[f64]) -> f64 + Send + Sync),
    x: &[f64],
    u: f64,
    du: &[f64],
    d2u: &[f64],
    y_std: f64,
    alpha: &[f64],
    du_work: &mut [f64],
    d2u_work: &mut [f64],
    dr_du1: &mut [f64],
    dr_du2: &mut [f64],
) -> (f64, f64) {
    let d = x.len();
    let r = f(x, u, du, d2u);
    let hu = fd_step(u, y_std);
    let dr_du = (f(x, u + hu, du, d2u) - f(x, u - hu, du, d2u)) / (2.0 * hu);
    du_work.copy_from_slice(du);
    for j in 0..d {
        let orig = du_work[j];
        let h = fd_step(orig, y_std * alpha[j]);
        du_work[j] = orig + h;
        let fp = f(x, u, du_work, d2u);
        du_work[j] = orig - h;
        let fm = f(x, u, du_work, d2u);
        du_work[j] = orig;
        dr_du1[j] = (fp - fm) / (2.0 * h);
    }
    d2u_work.copy_from_slice(d2u);
    for j in 0..d {
        let orig = d2u_work[j];
        let h = fd_step(orig, y_std * alpha[j] * alpha[j]);
        d2u_work[j] = orig + h;
        let fp = f(x, u, du, d2u_work);
        d2u_work[j] = orig - h;
        let fm = f(x, u, du, d2u_work);
        d2u_work[j] = orig;
        dr_du2[j] = (fp - fm) / (2.0 * h);
    }
    (r, dr_du)
}

#[allow(clippy::too_many_arguments)]
fn eval_pde_with_sens(
    pde: &PdeResidual,
    x: &[f64],
    u: f64,
    du: &[f64],
    d2u: &[f64],
    y_std: f64,
    alpha: &[f64],
    du_work: &mut [f64],
    d2u_work: &mut [f64],
    dr_du1: &mut [f64],
    dr_du2: &mut [f64],
) -> (f64, f64) {
    match pde {
        PdeResidual::SteadyHeat1D { q_over_k } => {
            let lap: f64 = d2u.iter().sum();
            dr_du1.fill(0.0);
            dr_du2.fill(1.0);
            (lap + *q_over_k, 0.0)
        }
        PdeResidual::DampedOscillator { omega_n, zeta } => {
            let w2 = omega_n * omega_n;
            let c1 = 2.0 * zeta * omega_n;
            let r = d2u[0] + c1 * du[0] + w2 * u;
            dr_du1.fill(0.0);
            dr_du1[0] = c1;
            dr_du2.fill(0.0);
            dr_du2[0] = 1.0;
            (r, w2)
        }
        PdeResidual::Custom(f) => eval_custom_residual_with_sens(
            f.as_ref(),
            x,
            u,
            du,
            d2u,
            y_std,
            alpha,
            du_work,
            d2u_work,
            dr_du1,
            dr_du2,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_collocation_point(
    dims: &[usize],
    layer_offsets: &[usize],
    act_offsets: &[usize],
    act: Activation,
    th: &[f64],
    x_phys: &[f64],
    xh: &[f64],
    pde_res: &PdeResidual,
    y_mean: f64,
    y_std: f64,
    alpha: &[f64],
    pde_scale: f64,
    w_inv: f64,
    ws2: &mut Workspace2,
    g_theta: &mut [f64],
) -> f64 {
    let dim = dims[0];
    let n_layers = dims.len() - 1;
    let out_act_off = act_offsets[n_layers];
    let out_j_off = dim * (out_act_off - dim);

    forward_2jet_ws(dims, layer_offsets, act_offsets, act, th, xh, ws2);
    let u0 = ws2.acts[out_act_off];
    let u = y_mean + y_std * u0;
    for j in 0..dim {
        ws2.du[j] = y_std * alpha[j] * ws2.a1[out_j_off + j];
        ws2.d2u[j] = y_std * alpha[j] * alpha[j] * ws2.a2[out_j_off + j];
    }
    let (r, dr_du) = eval_pde_with_sens(
        pde_res,
        x_phys,
        u,
        &ws2.du,
        &ws2.d2u,
        y_std,
        alpha,
        &mut ws2.du_work,
        &mut ws2.d2u_work,
        &mut ws2.dr_du1,
        &mut ws2.dr_du2,
    );
    let r_hat = r / pde_scale;
    let fac = 2.0 * w_inv * r_hat * (y_std / pde_scale);
    let bu0 = fac * dr_du;
    for j in 0..dim {
        ws2.bu1[j] = fac * alpha[j] * ws2.dr_du1[j];
        ws2.bu2[j] = fac * alpha[j] * alpha[j] * ws2.dr_du2[j];
    }
    backward_2jet_ws(dims, layer_offsets, act_offsets, th, ws2, bu0, g_theta);
    w_inv * r_hat * r_hat
}

impl MlpPinn {
    /// Trains a pure-data [`MlpPinn`] regression surrogate on `(x_data, y_data)`.
    pub fn fit_data(x_data: &[Vec<f64>], y_data: &[f64], cfg: &PinnConfig) -> Result<Self, String> {
        if x_data.is_empty() || x_data.len() != y_data.len() {
            return Err("MlpPinn::fit_data requires non-empty matching X and y".into());
        }
        let dim = x_data[0].len();
        if dim == 0 {
            return Err("MlpPinn::fit_data requires dimension >= 1".into());
        }
        Self::fit(dim, x_data, y_data, &[], &[], &[], None, None, cfg)
    }

    /// Trains a physics-informed neural network minimizing the composite data, PDE collocation,
    /// Dirichlet BC, and optional conservation losses via AdamW followed by L-BFGS-B polish.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        dim: usize,
        x_data: &[Vec<f64>],
        y_data: &[f64],
        collocation: &[Vec<f64>],
        bc_x: &[Vec<f64>],
        bc_y: &[f64],
        pde: Option<&PdeResidual>,
        cons: Option<&ConservationSpec>,
        cfg: &PinnConfig,
    ) -> Result<Self, String> {
        Self::fit_inner(
            dim,
            x_data,
            y_data,
            collocation,
            bc_x,
            bc_y,
            pde,
            cons,
            cfg,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_inner(
        dim: usize,
        x_data: &[Vec<f64>],
        y_data: &[f64],
        collocation: &[Vec<f64>],
        bc_x: &[Vec<f64>],
        bc_y: &[f64],
        pde: Option<&PdeResidual>,
        cons: Option<&ConservationSpec>,
        cfg: &PinnConfig,
        compute_cv: bool,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("MlpPinn requires dimension >= 1".into());
        }
        if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
            return Err("MlpPinn PinnConfig::lr must be finite and > 0".into());
        }
        if !cfg.lambda_data.is_finite() || cfg.lambda_data < 0.0 {
            return Err("MlpPinn PinnConfig::lambda_data must be finite and >= 0".into());
        }
        if !cfg.lambda_pde.is_finite() || cfg.lambda_pde < 0.0 {
            return Err("MlpPinn PinnConfig::lambda_pde must be finite and >= 0".into());
        }
        if !cfg.lambda_bc.is_finite() || cfg.lambda_bc < 0.0 {
            return Err("MlpPinn PinnConfig::lambda_bc must be finite and >= 0".into());
        }
        if !cfg.lambda_cons.is_finite() || cfg.lambda_cons < 0.0 {
            return Err("MlpPinn PinnConfig::lambda_cons must be finite and >= 0".into());
        }
        if let Some(rs) = cfg.residual_scale
            && (!rs.is_finite() || rs <= 0.0)
        {
            return Err("MlpPinn PinnConfig::residual_scale must be finite and > 0".into());
        }
        if let Some(pde_res) = pde {
            match pde_res {
                PdeResidual::SteadyHeat1D { q_over_k } => {
                    if !q_over_k.is_finite() {
                        return Err("SteadyHeat1D q_over_k must be finite".into());
                    }
                }
                PdeResidual::DampedOscillator { omega_n, zeta } => {
                    if !omega_n.is_finite() || !zeta.is_finite() {
                        return Err("DampedOscillator omega_n and zeta must be finite".into());
                    }
                }
                PdeResidual::Custom(_) => {}
            }
        }
        if x_data.len() != y_data.len() {
            return Err("MlpPinn x_data and y_data length mismatch".into());
        }
        if bc_x.len() != bc_y.len() {
            return Err("MlpPinn bc_x and bc_y length mismatch".into());
        }
        let mut all_x: Vec<&Vec<f64>> = Vec::new();
        all_x.extend(x_data.iter());
        all_x.extend(collocation.iter());
        all_x.extend(bc_x.iter());
        if let Some(c) = cons {
            match c {
                ConservationSpec::NeumannBc { points, normals, targets } => {
                    if points.len() != normals.len() || points.len() != targets.len() {
                        return Err("NeumannBc points/normals/targets length mismatch".into());
                    }
                    if normals
                        .iter()
                        .any(|n| n.len() != dim || n.iter().any(|v| !v.is_finite()))
                    {
                        return Err("NeumannBc normals must match dimension and be finite".into());
                    }
                    if targets.iter().any(|v| !v.is_finite()) {
                        return Err("NeumannBc targets must be finite".into());
                    }
                    all_x.extend(points.iter());
                }
                ConservationSpec::IntegralSum { points, weights, target } => {
                    if points.len() != weights.len() {
                        return Err("IntegralSum points/weights length mismatch".into());
                    }
                    if weights.iter().any(|v| !v.is_finite()) || !target.is_finite() {
                        return Err("IntegralSum weights and target must be finite".into());
                    }
                    all_x.extend(points.iter());
                }
                ConservationSpec::Residual { points, .. } => {
                    all_x.extend(points.iter());
                }
            }
        }
        if all_x.is_empty() {
            return Err("MlpPinn requires at least one training, BC, or collocation point".into());
        }
        if all_x.iter().any(|r| r.len() != dim || r.iter().any(|v| !v.is_finite()))
            || y_data.iter().any(|v| !v.is_finite())
            || bc_y.iter().any(|v| !v.is_finite())
        {
            return Err("MlpPinn received mismatched dimension or non-finite inputs".into());
        }

        // Input normalization [x_lo, x_hi] -> [-1, 1]
        let mut x_lo = vec![f64::INFINITY; dim];
        let mut x_hi = vec![f64::NEG_INFINITY; dim];
        for row in &all_x {
            for j in 0..dim {
                x_lo[j] = x_lo[j].min(row[j]);
                x_hi[j] = x_hi[j].max(row[j]);
            }
        }
        let mut x_span = vec![1.0; dim];
        for j in 0..dim {
            let sp = x_hi[j] - x_lo[j];
            if sp > 1e-12 {
                x_span[j] = sp;
            }
        }
        let alpha: Vec<f64> = x_span.iter().map(|&s| 2.0 / s).collect();

        // Output normalization
        let ref_y = if !y_data.is_empty() { y_data } else { bc_y };
        let (y_mean, y_std) = if !ref_y.is_empty() {
            let mut r_min = f64::INFINITY;
            let mut r_max = f64::NEG_INFINITY;
            let mut sum = 0.0;
            for &v in ref_y {
                r_min = r_min.min(v);
                r_max = r_max.max(v);
                sum += v;
            }
            let m = sum / ref_y.len() as f64;
            if ref_y.len() <= 1 || r_max - r_min <= 1e-14 * m.abs() {
                (if r_min == r_max { r_min } else { m }, 1.0)
            } else {
                let var = ref_y.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / ref_y.len() as f64;
                let s = var.sqrt();
                (m, if s > 1e-30 { s } else { 1.0 })
            }
        } else {
            (0.0, 1.0)
        };

        let mut dims = Vec::with_capacity(cfg.hidden.len() + 2);
        dims.push(dim);
        for &h in &cfg.hidden {
            dims.push(h.max(1));
        }
        dims.push(1);

        let n_layers = dims.len() - 1;
        let (layer_offsets, act_offsets, n_params, max_w) = compute_layout(&dims);

        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut theta = Vec::with_capacity(n_params);
        let mut is_weight = Vec::with_capacity(n_params);
        for l in 0..n_layers {
            let fin = dims[l];
            let fout = dims[l + 1];
            let scale = match cfg.activation {
                Activation::Tanh => (2.0 / (fin + fout) as f64).sqrt(),
                Activation::Silu => (2.0 / fin as f64).sqrt(),
            };
            for _ in 0..(fout * fin) {
                theta.push(rng.sample::<f64, _>(StandardNormal) * scale);
            }
            theta.extend(std::iter::repeat_n(0.0, fout));
            is_weight.extend(std::iter::repeat_n(true, fout * fin));
            is_weight.extend(std::iter::repeat_n(false, fout));
        }

        let to_hat = |x: &[f64]| -> Vec<f64> {
            (0..dim)
                .map(|j| alpha[j] * (x[j] - x_lo[j]) - 1.0)
                .collect()
        };
        let x_data_hat: Vec<Vec<f64>> = x_data.iter().map(|r| to_hat(r)).collect();
        let bc_x_hat: Vec<Vec<f64>> = bc_x.iter().map(|r| to_hat(r)).collect();
        let col_hat: Vec<Vec<f64>> = collocation.iter().map(|r| to_hat(r)).collect();
        let cons_x_hat: Vec<Vec<f64>> = match cons {
            Some(ConservationSpec::NeumannBc { points, .. })
            | Some(ConservationSpec::IntegralSum { points, .. })
            | Some(ConservationSpec::Residual { points, .. }) => {
                points.iter().map(|r| to_hat(r)).collect()
            }
            None => Vec::new(),
        };

        let y_data_hat: Vec<f64> = y_data.iter().map(|&y| (y - y_mean) / y_std).collect();
        let bc_y_hat: Vec<f64> = bc_y.iter().map(|&y| (y - y_mean) / y_std).collect();

        let neumann_flux_scales: Vec<f64> = match cons {
            Some(ConservationSpec::NeumannBc { normals, .. }) => normals
                .iter()
                .map(|nvec| {
                    let norm_sq: f64 = (0..dim)
                        .map(|j| {
                            let v = alpha[j] * nvec[j];
                            v * v
                        })
                        .sum();
                    (y_std * norm_sq.sqrt()).max(1e-30)
                })
                .collect(),
            _ => Vec::new(),
        };

        let integral_target_hat: f64 = match cons {
            Some(ConservationSpec::IntegralSum { weights, target, .. }) => {
                let sum_w: f64 = weights.iter().sum();
                (target - y_mean * sum_w) / y_std
            }
            _ => 0.0,
        };

        let max_alpha = alpha.iter().copied().fold(0.0f64, f64::max);
        let pde_scale = if let Some(rs) = cfg.residual_scale {
            rs
        } else if let Some(pde_res) = pde {
            match pde_res {
                PdeResidual::DampedOscillator { omega_n, zeta } => {
                    let a0 = alpha[0];
                    (y_std * (a0 * a0 + 2.0 * zeta.abs() * omega_n.abs() * a0 + omega_n * omega_n))
                        .max(1e-30)
                }
                PdeResidual::SteadyHeat1D { .. } | PdeResidual::Custom(_) => {
                    (y_std * max_alpha * max_alpha).max(1e-30)
                }
            }
        } else {
            (y_std * max_alpha * max_alpha).max(1e-30)
        };
        let cons_res_scale = cfg
            .residual_scale
            .unwrap_or_else(|| (y_std * max_alpha * max_alpha).max(1e-30));

        let mut ws0 = Workspace0::new(&dims);
        let mut ws2 = Workspace2::new(&dims);

        let mut eval_loss_grad = |th: &[f64]| -> (f64, Vec<f64>) {
            let mut g_theta = vec![0.0; n_params];
            let mut loss = 0.0;

            if !x_data_hat.is_empty() && cfg.lambda_data > 0.0 {
                let w_inv = cfg.lambda_data / x_data_hat.len() as f64;
                for (xh, &y_tgt_hat) in x_data_hat.iter().zip(y_data_hat.iter()) {
                    let u0 = forward_0jet_ws(
                        &dims,
                        &layer_offsets,
                        &act_offsets,
                        cfg.activation,
                        th,
                        xh,
                        &mut ws0,
                    );
                    let diff = u0 - y_tgt_hat;
                    loss += w_inv * diff * diff;
                    backward_0jet_ws(
                        &dims,
                        &layer_offsets,
                        &act_offsets,
                        th,
                        &mut ws0,
                        2.0 * w_inv * diff,
                        &mut g_theta,
                    );
                }
            }

            if !bc_x_hat.is_empty() && cfg.lambda_bc > 0.0 {
                let w_inv = cfg.lambda_bc / bc_x_hat.len() as f64;
                for (xh, &y_tgt_hat) in bc_x_hat.iter().zip(bc_y_hat.iter()) {
                    let u0 = forward_0jet_ws(
                        &dims,
                        &layer_offsets,
                        &act_offsets,
                        cfg.activation,
                        th,
                        xh,
                        &mut ws0,
                    );
                    let diff = u0 - y_tgt_hat;
                    loss += w_inv * diff * diff;
                    backward_0jet_ws(
                        &dims,
                        &layer_offsets,
                        &act_offsets,
                        th,
                        &mut ws0,
                        2.0 * w_inv * diff,
                        &mut g_theta,
                    );
                }
            }

            if let Some(pde_res) = pde
                && !col_hat.is_empty()
                && cfg.lambda_pde > 0.0
            {
                let n_col = col_hat.len();
                let w_inv = cfg.lambda_pde / n_col as f64;
                if n_col >= 32 {
                    let chunk_size = (n_col / 64).max(16);
                    let partials: Vec<(f64, Vec<f64>)> = crate::opt::opt_par_install(|| {
                        collocation
                            .par_chunks(chunk_size)
                            .zip(col_hat.par_chunks(chunk_size))
                            .map_init(
                                || Workspace2::new(&dims),
                                |ws2_p, (xp_chunk, xh_chunk)| {
                                    let mut local_loss = 0.0;
                                    let mut local_g = vec![0.0; n_params];
                                    for (x_phys, xh) in xp_chunk.iter().zip(xh_chunk.iter()) {
                                        local_loss += eval_collocation_point(
                                            &dims,
                                            &layer_offsets,
                                            &act_offsets,
                                            cfg.activation,
                                            th,
                                            x_phys,
                                            xh,
                                            pde_res,
                                            y_mean,
                                            y_std,
                                            &alpha,
                                            pde_scale,
                                            w_inv,
                                            ws2_p,
                                            &mut local_g,
                                        );
                                    }
                                    (local_loss, local_g)
                                },
                            )
                            .collect()
                    });
                    for (cl, cg) in partials {
                        loss += cl;
                        for i in 0..n_params {
                            g_theta[i] += cg[i];
                        }
                    }
                } else {
                    for (x_phys, xh) in collocation.iter().zip(col_hat.iter()) {
                        loss += eval_collocation_point(
                            &dims,
                            &layer_offsets,
                            &act_offsets,
                            cfg.activation,
                            th,
                            x_phys,
                            xh,
                            pde_res,
                            y_mean,
                            y_std,
                            &alpha,
                            pde_scale,
                            w_inv,
                            &mut ws2,
                            &mut g_theta,
                        );
                    }
                }
            }

            if let Some(cs) = cons
                && cfg.lambda_cons > 0.0
            {
                let out_act_off = act_offsets[n_layers];
                let out_j_off = dim * (out_act_off - dim);
                match cs {
                    ConservationSpec::NeumannBc { points, normals, targets }
                        if !points.is_empty() =>
                    {
                        let w_inv = cfg.lambda_cons / points.len() as f64;
                        for ((xh, nvec), (&tgt, &flux_scale_k)) in cons_x_hat
                            .iter()
                            .zip(normals.iter())
                            .zip(targets.iter().zip(neumann_flux_scales.iter()))
                        {
                            forward_2jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                cfg.activation,
                                th,
                                xh,
                                &mut ws2,
                            );
                            let mut flux = 0.0;
                            for j in 0..dim {
                                flux += y_std * alpha[j] * ws2.a1[out_j_off + j] * nvec[j];
                            }
                            let r_hat = (flux - tgt) / flux_scale_k;
                            loss += w_inv * r_hat * r_hat;
                            let fac = 2.0 * w_inv * r_hat * (y_std / flux_scale_k);
                            for j in 0..dim {
                                ws2.bu1[j] = fac * alpha[j] * nvec[j];
                            }
                            ws2.bu2.fill(0.0);
                            backward_2jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                th,
                                &mut ws2,
                                0.0,
                                &mut g_theta,
                            );
                        }
                    }
                    ConservationSpec::IntegralSum { points, weights: qw, .. }
                        if !points.is_empty() =>
                    {
                        // Pass 1: value-only forward to form normalized integral residual
                        let mut sum_u_hat = 0.0;
                        for (xh, &wt) in cons_x_hat.iter().zip(qw.iter()) {
                            ws0.ba[..dim].copy_from_slice(xh);
                            let u0 = forward_val_slice(
                                &dims,
                                &layer_offsets,
                                cfg.activation,
                                th,
                                &mut ws0.ba,
                                &mut ws0.next_ba,
                            );
                            sum_u_hat += wt * u0;
                        }
                        let diff_hat = sum_u_hat - integral_target_hat;
                        loss += cfg.lambda_cons * diff_hat * diff_hat;
                        let fac = 2.0 * cfg.lambda_cons * diff_hat;
                        // Pass 2: accumulate parameter gradients point by point in ws0
                        for (xh, &wt) in cons_x_hat.iter().zip(qw.iter()) {
                            if wt == 0.0 {
                                continue;
                            }
                            let _ = forward_0jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                cfg.activation,
                                th,
                                xh,
                                &mut ws0,
                            );
                            backward_0jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                th,
                                &mut ws0,
                                fac * wt,
                                &mut g_theta,
                            );
                        }
                    }
                    ConservationSpec::Residual { points, eval } if !points.is_empty() => {
                        let w_inv = cfg.lambda_cons / points.len() as f64;
                        for (xp, xh) in points.iter().zip(cons_x_hat.iter()) {
                            forward_2jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                cfg.activation,
                                th,
                                xh,
                                &mut ws2,
                            );
                            let u0 = ws2.acts[out_act_off];
                            let u = y_mean + y_std * u0;
                            for j in 0..dim {
                                ws2.du[j] = y_std * alpha[j] * ws2.a1[out_j_off + j];
                                ws2.d2u[j] = y_std * alpha[j] * alpha[j] * ws2.a2[out_j_off + j];
                            }
                            let (r, dr_du) = eval_custom_residual_with_sens(
                                eval.as_ref(),
                                xp,
                                u,
                                &ws2.du,
                                &ws2.d2u,
                                y_std,
                                &alpha,
                                &mut ws2.du_work,
                                &mut ws2.d2u_work,
                                &mut ws2.dr_du1,
                                &mut ws2.dr_du2,
                            );
                            let r_hat = r / cons_res_scale;
                            loss += w_inv * r_hat * r_hat;
                            let fac = 2.0 * w_inv * r_hat * (y_std / cons_res_scale);
                            let bu0 = fac * dr_du;
                            for j in 0..dim {
                                ws2.bu1[j] = fac * alpha[j] * ws2.dr_du1[j];
                                ws2.bu2[j] = fac * alpha[j] * alpha[j] * ws2.dr_du2[j];
                            }
                            backward_2jet_ws(
                                &dims,
                                &layer_offsets,
                                &act_offsets,
                                th,
                                &mut ws2,
                                bu0,
                                &mut g_theta,
                            );
                        }
                    }
                    _ => {}
                }
            }

            (loss, g_theta)
        };

        // Phase 1: AdamW (Loshchilov & Hutter 2019)
        let mut m_vec = vec![0.0; n_params];
        let mut v_vec = vec![0.0; n_params];
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8f64;
        let wd = 1e-6f64;
        let lr = cfg.lr.max(1e-6);

        let (mut best_loss, _) = eval_loss_grad(&theta);
        let mut best_theta = theta.clone();
        let mut nan_grad_epochs = 0usize;
        let mut adam_step = 0i32;

        for _ep in 1..=cfg.epochs {
            let (loss, grad) = eval_loss_grad(&theta);
            if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                nan_grad_epochs += 1;
                continue;
            }
            if !best_loss.is_finite() || loss < best_loss {
                best_loss = loss;
                best_theta.copy_from_slice(&theta);
            }
            adam_step += 1;
            let bc1 = 1.0 - b1.powi(adam_step);
            let bc2 = 1.0 - b2.powi(adam_step);
            for i in 0..n_params {
                let gi = grad[i];
                m_vec[i] = b1 * m_vec[i] + (1.0 - b1) * gi;
                v_vec[i] = b2 * v_vec[i] + (1.0 - b2) * gi * gi;
                let mh = m_vec[i] / bc1;
                let vh = v_vec[i] / bc2;
                let decay = if is_weight[i] { 1.0 - lr * wd } else { 1.0 };
                theta[i] = theta[i] * decay - lr * mh / (vh.sqrt() + eps);
            }
        }
        if compute_cv && nan_grad_epochs > 0 {
            eprintln!(
                "MlpPinn::fit warning: skipped {nan_grad_epochs}/{} AdamW epochs due to non-finite loss or gradient",
                cfg.epochs
            );
        }
        let (end_loss, _) = eval_loss_grad(&theta);
        if end_loss.is_finite() && (!best_loss.is_finite() || end_loss < best_loss) {
            best_loss = end_loss;
            best_theta.copy_from_slice(&theta);
        }

        // Phase 2: L-BFGS-B polish (no weight decay)
        if cfg.lbfgs_iters > 0 && best_loss.is_finite() {
            let lo = vec![-1e4; n_params];
            let hi = vec![1e4; n_params];
            let lcfg = LbfgsbConfig {
                max_iter: cfg.lbfgs_iters,
                m: 10,
                gtol: 1e-9,
                ftol: 1e-13,
                max_evals: (cfg.lbfgs_iters * 3).max(20),
            };
            let res = minimize_box(&best_theta, &lo, &hi, &lcfg, &mut |th| eval_loss_grad(th));
            if res.f.is_finite() && res.f < best_loss {
                best_loss = res.f;
                best_theta = res.x;
            }
        }

        if !best_loss.is_finite() {
            return Err(format!(
                "MlpPinn training failed: non-finite loss (skipped {nan_grad_epochs} AdamW epochs)"
            ));
        }

        let model = Self {
            dim,
            dims,
            activation: cfg.activation,
            theta: best_theta,
            layer_offsets,
            act_offsets,
            max_w,
            x_lo,
            x_span,
            y_mean,
            y_std,
            final_loss: best_loss,
            q2_fit: 1.0,
            nrmse_fit: 0.0,
            n_train: x_data.len().max(bc_x.len()),
            cv_folds: 0,
            nan_grad_epochs,
            n_data: x_data.len(),
            inference_backend: InferenceBackend::Auto,
            compiled_cache: Arc::new(OnceLock::new()),
        };

        let compute_data_metrics = |preds: &[f64]| -> (f64, f64) {
            let n = y_data.len();
            let ym = y_data.iter().sum::<f64>() / n as f64;
            let mut sse = 0.0;
            let mut sst = 0.0;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            for (i, &y) in y_data.iter().enumerate() {
                let err = y - preds[i];
                sse += err * err;
                sst += (y - ym).powi(2);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
            let raw_q2 = if sst > 1e-60 && (y_max - y_min) > 1e-14 * ym.abs() {
                1.0 - sse / sst
            } else {
                1.0
            };
            let q2 = if raw_q2.is_finite() { raw_q2 } else { -1.0 };
            let rmse = if sse.is_finite() {
                (sse / n as f64).sqrt()
            } else {
                y_std
            };
            let span = (y_max - y_min).max(y_std).max(1e-30);
            (q2, rmse / span)
        };

        let (q2_fit, nrmse_fit, cv_folds) = if !compute_cv {
            (1.0, 0.0, 0usize)
        } else if x_data.len() >= 5 {
            let n = x_data.len();
            let k = 5usize;
            let mut perm: Vec<usize> = (0..n).collect();
            let mut shuf_rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x4356_5f50_494e_4e35);
            for i in (1..n).rev() {
                let j = shuf_rng.random_range(0..=i);
                perm.swap(i, j);
            }
            let fold_res: Result<Vec<Vec<(usize, f64)>>, String> = crate::opt::opt_par_install(|| {
                (0..k)
                    .into_par_iter()
                    .map(|f| {
                        let val_start = f * n / k;
                        let val_end = (f + 1) * n / k;
                        let mut is_val = vec![false; n];
                        for &idx in &perm[val_start..val_end] {
                            is_val[idx] = true;
                        }
                        let n_tr = n - (val_end - val_start);
                        let mut tr_x = Vec::with_capacity(n_tr);
                        let mut tr_y = Vec::with_capacity(n_tr);
                        for i in 0..n {
                            if !is_val[i] {
                                tr_x.push(x_data[i].clone());
                                tr_y.push(y_data[i]);
                            }
                        }
                        let mut fold_cfg = cfg.clone();
                        fold_cfg.seed = cfg
                            .seed
                            .wrapping_add((f as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        let fold_model = Self::fit_inner(
                            dim,
                            &tr_x,
                            &tr_y,
                            collocation,
                            bc_x,
                            bc_y,
                            pde,
                            cons,
                            &fold_cfg,
                            false,
                        )?;
                        let mut preds = Vec::with_capacity(val_end - val_start);
                        for &idx in &perm[val_start..val_end] {
                            preds.push((idx, fold_model.predict(&x_data[idx])));
                        }
                        Ok(preds)
                    })
                    .collect()
            });
            match fold_res {
                Ok(folds) => {
                    let mut oof_preds = vec![0.0; n];
                    for chunk in folds {
                        for (idx, pred) in chunk {
                            oof_preds[idx] = pred;
                        }
                    }
                    let (q2, nrmse) = compute_data_metrics(&oof_preds);
                    (q2, nrmse, k)
                }
                Err(_) => {
                    let in_preds: Vec<f64> = x_data.iter().map(|x| model.predict(x)).collect();
                    let (q2, nrmse) = compute_data_metrics(&in_preds);
                    (q2, nrmse, 0usize)
                }
            }
        } else if x_data.len() >= 2 {
            let in_preds: Vec<f64> = x_data.iter().map(|x| model.predict(x)).collect();
            let (q2, nrmse) = compute_data_metrics(&in_preds);
            (q2, nrmse, 0usize)
        } else if let Some(pde_res) = pde
            && !collocation.is_empty()
        {
            let prmse = model.eval_pde_rmse(collocation, pde_res);
            let nrmse = if prmse.is_finite() {
                prmse
            } else {
                best_loss.max(0.0).sqrt()
            };
            ((1.0 - best_loss).clamp(-1.0, 1.0), nrmse, 0usize)
        } else {
            (
                (1.0 - best_loss).clamp(-1.0, 1.0),
                best_loss.max(0.0).sqrt(),
                0usize,
            )
        };

        Ok(Self {
            q2_fit,
            nrmse_fit,
            cv_folds,
            ..model
        })
    }

    #[inline]
    fn normalize_x_into(&self, x: &[f64], dst: &mut [f64]) {
        assert_eq!(
            x.len(),
            self.dim,
            "MlpPinn input dimension mismatch: expected {}, got {}",
            self.dim,
            x.len()
        );
        for j in 0..self.dim {
            dst[j] = 2.0 * ((x[j] - self.x_lo[j]) / self.x_span[j]) - 1.0;
        }
    }

    #[inline]
    fn predict_bufs(&self, x: &[f64], buf_a: &mut [f64], buf_b: &mut [f64]) -> f64 {
        self.normalize_x_into(x, &mut buf_a[..self.dim]);
        let u0 = forward_val_slice(
            &self.dims,
            &self.layer_offsets,
            self.activation,
            &self.theta,
            buf_a,
            buf_b,
        );
        self.y_mean + self.y_std * u0
    }

    /// Evaluates the network prediction `u(x)` in physical units.
    pub fn predict(&self, x: &[f64]) -> f64 {
        if self.max_w <= 64 {
            let mut buf_a = [0.0f64; 64];
            let mut buf_b = [0.0f64; 64];
            self.predict_bufs(x, &mut buf_a, &mut buf_b)
        } else {
            let mut buf_a = vec![0.0; self.max_w];
            let mut buf_b = vec![0.0; self.max_w];
            self.predict_bufs(x, &mut buf_a, &mut buf_b)
        }
    }

    /// Returns the flattened parameter vector (weights + biases across all layers).
    #[allow(dead_code)]
    pub(crate) fn theta(&self) -> &[f64] {
        &self.theta
    }

    /// Returns the starting offset of each layer inside [`Self::theta`].
    #[allow(dead_code)]
    pub(crate) fn layer_offsets(&self) -> &[usize] {
        &self.layer_offsets
    }

    /// Number of affine layers in this MLP (`dims.len() - 1`).
    pub fn num_layers(&self) -> usize {
        self.dims.len().saturating_sub(1)
    }

    /// Returns `(fin, fout, weights_row_major, bias)` for layer index `layer`.
    ///
    /// `weights_row_major` has length `fout * fin` (`W[r, c] = weights[r * fin + c]`) and
    /// `bias` has length `fout`.
    pub fn layer_weights_bias(&self, layer: usize) -> (usize, usize, &[f64], &[f64]) {
        let n_layers = self.num_layers();
        assert!(
            layer < n_layers,
            "MlpPinn layer index {layer} out of bounds (num_layers = {n_layers})"
        );
        let fin = self.dims[layer];
        let fout = self.dims[layer + 1];
        let w_off = self.layer_offsets[layer];
        let b_off = w_off + fout * fin;
        (
            fin,
            fout,
            &self.theta[w_off..b_off],
            &self.theta[b_off..b_off + fout],
        )
    }

    /// Preferred inference backend used by [`SurrogateModel::predict_batch`](crate::opt::surrogate::SurrogateModel::predict_batch).
    pub fn inference_backend(&self) -> InferenceBackend {
        self.inference_backend
    }

    /// Updates the preferred inference backend and invalidates any cached compiled session.
    pub fn set_inference_backend(&mut self, backend: InferenceBackend) {
        if self.inference_backend != backend {
            self.inference_backend = backend;
            self.compiled_cache = Arc::new(OnceLock::new());
        }
    }

    /// Builder-style setter for the preferred inference backend.
    pub fn with_inference_backend(mut self, backend: InferenceBackend) -> Self {
        self.set_inference_backend(backend);
        self
    }

    /// Evaluates a batch of inputs in physical units using pure-Rust `faer::Mat<f64>` GEMM
    /// (parallelized with `rayon` for large batches), matching [`Self::predict`] to machine
    /// precision.
    pub fn predict_batch(&self, xs: &[Vec<f64>]) -> Vec<f64> {
        crate::opt::onnx_npu::rust_predict_batch(self, xs)
    }

    /// Serializes this network to ONNX `ModelProto` bytes (IR version 8, opset 17, float32).
    pub fn to_onnx_bytes(&self) -> Vec<u8> {
        crate::opt::onnx_npu::encode_mlp_pinn_onnx(self)
    }

    /// Exports this network to an `.onnx` file on disk (IR version 8, opset 17, float32).
    pub fn export_onnx(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_onnx_bytes();
        std::fs::write(path, bytes)
            .map_err(|e| format!("failed to write ONNX model to '{}': {e}", path.display()))
    }

    /// Compiles a batched inference handle targeting `backend` (ONNX Runtime NPU/CPU when
    /// available, or pure-Rust `faer` fallback).
    pub fn compile_inference(&self, backend: InferenceBackend) -> CompiledPinnInference {
        CompiledPinnInference::compile(self, backend)
    }

    /// Returns a lazily compiled, cached [`CompiledPinnInference`] handle for this model's
    /// configured [`InferenceBackend`].
    pub(crate) fn compiled_inference(&self) -> &CompiledPinnInference {
        self.compiled_cache
            .get_or_init(|| self.compile_inference(self.inference_backend))
    }

    fn predict_with_grad_bufs(
        &self,
        x: &[f64],
        buf_a: &mut [f64],
        buf_b: &mut [f64],
        s1: &mut [f64],
    ) -> (f64, Vec<f64>) {
        let d = self.dim;
        let n_layers = self.dims.len() - 1;
        self.normalize_x_into(x, &mut buf_a[..d]);

        let mut u0 = 0.0;
        for l in 0..n_layers {
            let fin = self.dims[l];
            let fout = self.dims[l + 1];
            let w_off = self.layer_offsets[l];
            let b_off = w_off + fout * fin;
            let (src, dst): (&[f64], &mut [f64]) = if l % 2 == 0 {
                (&*buf_a, &mut *buf_b)
            } else {
                (&*buf_b, &mut *buf_a)
            };
            if l + 1 < n_layers {
                let s1_off = self.act_offsets[l + 1] - d;
                for r in 0..fout {
                    let mut z = self.theta[b_off + r];
                    let row = w_off + r * fin;
                    for c in 0..fin {
                        z += self.theta[row + c] * src[c];
                    }
                    let (v0, d1) = act_val_deriv1(z, self.activation);
                    dst[r] = v0;
                    s1[s1_off + r] = d1;
                }
            } else {
                let mut z = self.theta[b_off];
                for c in 0..fin {
                    z += self.theta[w_off + c] * src[c];
                }
                u0 = z;
            }
        }

        buf_a[0] = 1.0;
        for l in (0..n_layers).rev() {
            let fin = self.dims[l];
            let fout = self.dims[l + 1];
            let w_off = self.layer_offsets[l];
            if l + 1 < n_layers {
                let s1_off = self.act_offsets[l + 1] - d;
                for r in 0..fout {
                    buf_a[r] *= s1[s1_off + r];
                }
            }
            buf_b[..fin].fill(0.0);
            for r in 0..fout {
                let bzr = buf_a[r];
                let w_row = w_off + r * fin;
                for c in 0..fin {
                    buf_b[c] += self.theta[w_row + c] * bzr;
                }
            }
            buf_a[..fin].copy_from_slice(&buf_b[..fin]);
        }

        let u = self.y_mean + self.y_std * u0;
        let mut grad = Vec::with_capacity(d);
        for j in 0..d {
            grad.push(self.y_std * (2.0 / self.x_span[j]) * buf_a[j]);
        }
        (u, grad)
    }

    /// Evaluates exact `(u, grad_x)` in physical units using an `O(P)` reverse sweep.
    pub fn predict_with_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let n_layers = self.dims.len() - 1;
        let total_hidden = self.act_offsets[n_layers] - self.dim;
        if self.max_w <= 64 && total_hidden <= 256 {
            let mut buf_a = [0.0f64; 64];
            let mut buf_b = [0.0f64; 64];
            let mut s1 = [0.0f64; 256];
            self.predict_with_grad_bufs(x, &mut buf_a, &mut buf_b, &mut s1)
        } else {
            let mut buf_a = vec![0.0; self.max_w];
            let mut buf_b = vec![0.0; self.max_w];
            let mut s1 = vec![0.0; total_hidden];
            self.predict_with_grad_bufs(x, &mut buf_a, &mut buf_b, &mut s1)
        }
    }

    /// Evaluates exact spatial gradient `du/dx` in physical units via `O(P)` reverse sweep.
    pub fn predict_grad(&self, x: &[f64]) -> Vec<f64> {
        self.predict_with_grad(x).1
    }

    fn predict_derivs_into(&self, x: &[f64], ws2: &mut Workspace2) -> f64 {
        let d = self.dim;
        let n_layers = self.dims.len() - 1;
        let out_act_off = self.act_offsets[n_layers];
        let out_j_off = d * (out_act_off - d);

        let mut x_hat = vec![0.0; d];
        self.normalize_x_into(x, &mut x_hat);
        forward_2jet_ws(
            &self.dims,
            &self.layer_offsets,
            &self.act_offsets,
            self.activation,
            &self.theta,
            &x_hat,
            ws2,
        );
        let u = self.y_mean + self.y_std * ws2.acts[out_act_off];
        for j in 0..d {
            let a = 2.0 / self.x_span[j];
            ws2.du[j] = self.y_std * a * ws2.a1[out_j_off + j];
            ws2.d2u[j] = self.y_std * a * a * ws2.a2[out_j_off + j];
        }
        u
    }

    /// Evaluates exact `(u, grad_x, diag_hess_x)` in physical units.
    pub fn predict_derivs(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let mut ws2 = Workspace2::new(&self.dims);
        let u = self.predict_derivs_into(x, &mut ws2);
        (u, ws2.du, ws2.d2u)
    }

    /// Computes root-mean-square PDE residual in physical units over `collocation` points.
    pub fn eval_pde_rmse(&self, collocation: &[Vec<f64>], pde: &PdeResidual) -> f64 {
        if collocation.is_empty() {
            return 0.0;
        }
        let mut ws2 = Workspace2::new(&self.dims);
        let mut ss = 0.0;
        for x in collocation {
            let u = self.predict_derivs_into(x, &mut ws2);
            let r = match pde {
                PdeResidual::SteadyHeat1D { q_over_k } => ws2.d2u.iter().sum::<f64>() + *q_over_k,
                PdeResidual::DampedOscillator { omega_n, zeta } => {
                    ws2.d2u[0] + 2.0 * zeta * omega_n * ws2.du[0] + omega_n * omega_n * u
                }
                PdeResidual::Custom(f) => f(x, u, &ws2.du, &ws2.d2u),
            };
            ss += r * r;
        }
        (ss / collocation.len() as f64).sqrt()
    }

    /// Builds [`SurrogateDiagnostics`] from fit quality metrics.
    pub fn loo_diagnostics(&self, output_name: &str) -> SurrogateDiagnostics {
        let mut parts = Vec::new();
        if self.cv_folds == 0 {
            if self.n_data < 2 {
                parts.push(format!(
                    "PINN diagnostics for '{}' are PDE-only / in-sample (not cross-validated; loss-derived metric = {:.3}, n = {})",
                    output_name, self.q2_fit, self.n_train
                ));
            } else {
                parts.push(format!(
                    "PINN diagnostics for '{}' are in-sample only (not cross-validated, data count {} < 5; Q² = {:.3}{}, n = {})",
                    output_name,
                    self.n_data,
                    self.q2_fit,
                    if self.q2_fit < 0.95 { " < 0.95" } else { "" },
                    self.n_train
                ));
            }
        } else if self.q2_fit < 0.95 {
            parts.push(format!(
                "PINN {}-fold CV Q² = {:.3} < 0.95 for '{}' (n = {})",
                self.cv_folds, self.q2_fit, output_name, self.n_train
            ));
        }
        if self.nan_grad_epochs > 0 {
            parts.push(format!(
                "{} AdamW epochs skipped due to non-finite loss/gradient",
                self.nan_grad_epochs
            ));
        }
        let warning = if parts.is_empty() {
            None
        } else {
            Some(parts.join("; "))
        };
        SurrogateDiagnostics {
            output_name: output_name.to_string(),
            kind: SurrogateKind::MlpPinn,
            q2_loo: self.q2_fit,
            nrmse: self.nrmse_fit,
            n_train: self.n_train,
            warning,
        }
    }
}

//! Multi-core pure-Rust SPH solver (`rayon`) supporting:
//! - DFSPH (Bender & Koschier 2015, 2017): constant-density + divergence-free pressure solvers
//! - delta-WCSPH (Molteni & Colagrossi 2009; Antuono et al. 2010): Tait EOS + continuity with renormalized density diffusion
//! - Morris et al. (1997) / Cleary (1998) viscosity, Monaghan artificial viscosity, Carreau-Yasuda with Bonet & Lok (1999) gradient correction
//! - Continuum Surface Force (CSF) surface tension (Brackbill et al. 1992) with smoothed inward normals and Bonet & Lok (1999) curvature, Akinci et al. (2013) wall adhesion, and splash indicator
//! - Cleary & Monaghan (1999) thermal conduction, viscous heating, Boussinesq buoyancy, wall heat flux & linearized conductance
//! - Akinci et al. (2012) & Adami et al. (2012) two-way rigid-body FSI (force & torque feedback)

use rayon::prelude::*;
use std::sync::Mutex;

use crate::sph::grid::SpatialGrid;
use crate::sph::kernel::{Kernel, KernelKind};

/// Target fluid+boundary neighbor-pair interactions per CPU thread in SPH steps.
/// At ~36 neighbors/particle in 3D (~2,200 particles/thread) and ~20 in 2D (~4,000 particles/thread):
/// - ~800 3D particles -> 1 thread (zero Rayon dispatch/barrier overhead)
/// - ~4,000 3D particles -> 2 threads
/// - 20k–100k+ particles -> scales smoothly up to `performance_cores()` / active thread budget.
const SPH_PAIRS_PER_THREAD: usize = 80_000;
const SPH_EST_NBR_3D: usize = 36;
const SPH_EST_NBR_2D: usize = 20;

/// Minimum particle count for cheap elementwise (non-neighbor) DFSPH vector updates to use Rayon.
const DFSPH_PAR_MIN: usize = 4096;

/// Minimum wet boundary particle count for parallel Adami mirroring when `step_threads > 1`.
const PAR_MIN_WET: usize = 64;

/// Minimum output grid cells per CPU thread for `splat_plane` / `splat_volume`.
const PAR_SPLAT_CELLS_PER_THREAD: usize = 8192;

/// Fixed particle block size for thread-count-independent deterministic reductions.
/// Both serial (`n_threads == 1`) and parallel (`n_threads > 1`) paths reduce each fixed block
/// and then accumulate block results sequentially in ascending block order, guaranteeing
/// bit-identical floating-point results across any thread count.
const DET_REDUCE_BLOCK: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverMode {
    Dfsph,
    DeltaWcsph,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RheologyMode {
    Newtonian,
    CarreauYasuda { nu0: f64, nu_inf: f64, lambda: f64, n: f64, a: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallMode {
    ClosedBox,
    OpenTop,
    OpenAll,
    GeometryAsset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyHeatMode {
    Adiabatic,
    Resolved,
}

#[derive(Clone, Debug)]
pub struct SphParams {
    pub dim3: bool,
    pub solver: SolverMode,
    pub dx: f64,
    pub h_ratio: f64,
    pub dfsph_tol: f64,
    pub kernel: KernelKind,
    pub rho0: f64,
    pub nu: f64,
    pub k_th: f64,
    pub cp: f64,
    pub beta_th: f64,
    pub t0: f64,
    pub rheology: RheologyMode,
    pub surface_tension: f64,
    pub contact_angle_deg: f64,
    pub thermal: bool,
    pub buoyancy: bool,
    pub gravity: [f64; 3],
    pub c0: f64,
    pub delta_sph: f64,
    pub xsph: f64,
    pub alpha_visc: f64,
    pub cfl: f64,
    pub wall_mode: WallMode,
    pub max_particles: usize,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct SphBody {
    pub comp: String,
    pub is_static: bool,
    pub loads: bool,
    pub heat_mode: BodyHeatMode,
    pub t_wall: f64,
    pub h_wall: f64,
    pub adhesion: f64,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub omega: [f64; 3],
    pub b_start: usize,
    pub b_end: usize,
    pub force_avg: [f64; 3],
    pub torque_avg: [f64; 3],
    pub heat_to_fluid_avg: f64,
    pub wall_conductance_avg: f64,
    pub contact_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum EmitterShape {
    Rect { size_a: f64, size_b: f64 },
    Circle { radius: f64 },
}

#[derive(Clone, Debug)]
pub struct SphEmitter {
    pub comp: String,
    pub pos: [f64; 3],
    pub dir: [f64; 3],
    pub tan_u: [f64; 3],
    pub tan_v: [f64; 3],
    pub shape: EmitterShape,
    pub dx: f64,
    pub mass: f64,
    pub packing: u8,
    pub layer_spacing: f64,
    pub speed: f64,
    pub temp: f64,
    pub t_start: f64,
    pub t_end: f64,
    pub max_particles: usize,
    pub emitted: usize,
    pub phase: f64,
    pub layer_count: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeSample {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub pressure: f64,
    pub temp: f64,
    pub rho: f64,
    pub phi: f64,
}

#[derive(Default)]
struct CsrChunk {
    f_j: Vec<u32>,
    f_mgw_x: Vec<f32>,
    f_mgw_y: Vec<f32>,
    f_mgw_z: Vec<f32>,
    f_w: Vec<f32>,
    f_m_visc: Vec<f32>,
    b_jb: Vec<u32>,
    b_pgw_x: Vec<f32>,
    b_pgw_y: Vec<f32>,
    b_pgw_z: Vec<f32>,
    b_w: Vec<f32>,
    b_m_visc: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PlaneCacheKey {
    w: usize,
    h: usize,
    origin_bits: [u64; 2],
    cell_bits: [u64; 2],
    axes: [usize; 3],
    plane_bits: u64,
    r_sol_bits: u64,
    n_static_b: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VolCacheKey {
    n: [usize; 3],
    lo_bits: [u64; 3],
    hi_bits: [u64; 3],
    r_sol_bits: u64,
    n_static_b: usize,
}

#[derive(Debug, Default)]
struct SplatCache {
    plane_key: Option<PlaneCacheKey>,
    plane_static_solid: Vec<u8>,
    vol_key: Option<VolCacheKey>,
    vol_static_solid: Vec<u8>,
    w_acc: Vec<f32>,
    c0_acc: Vec<f32>,
    c1_acc: Vec<f32>,
    c2_acc: Vec<f32>,
    p_acc: Vec<f32>,
    t_acc: Vec<f32>,
}

pub struct SphSolver {
    pub p: SphParams,
    pub kern: Kernel,
    pub mass: f64,
    pub dx_min: f64,
    pub rho_ref: f64,
    pub grad_lat: f64,
    pub c0_eff: f64,
    pub tait_b: f64,
    pub time: f64,
    pub substeps_taken: usize,
    pub max_speed: f64,
    pub drained_particles: usize,
    pub drained_mass: f64,

    // Fluid particle SoA state (indices 0..nf)
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub p_mass: Vec<f64>,
    pub rho: Vec<f64>,
    pub pressure: Vec<f64>,
    pub temp: Vec<f64>,
    pub nu_eff: Vec<f64>,
    pub normal_in: Vec<[f64; 3]>,
    pub splash: Vec<f64>,
    kappa_rho: Vec<f64>,
    kappa_v: Vec<f64>,
    alpha: Vec<f64>,
    acc_np: Vec<[f64; 3]>,
    drho_wcsph: Vec<f64>,
    dtemp: Vec<f64>,
    xsph_dv: Vec<[f64; 3]>,

    // Boundary particle SoA state (0..n_static_b are static, n_static_b..nb are moving)
    pub b_local_pos: Vec<[f64; 3]>,
    pub b_pos: Vec<[f64; 3]>,
    pub b_vel: Vec<[f64; 3]>,
    pub b_psi: Vec<f64>,
    pub b_body: Vec<u32>,
    n_static_b: usize,
    b_kappa: Vec<f64>,
    b_rho: Vec<f64>,
    b_p_over_rho2: Vec<f64>,
    b_vel_extrap: Vec<[f64; 3]>,

    pub bodies: Vec<SphBody>,
    pub emitters: Vec<SphEmitter>,

    static_b_grid: SpatialGrid,
    dyn_b_grid: SpatialGrid,
    fluid_grid: SpatialGrid,

    // Flat SoA hot/cold CSR fluid-fluid neighbor lists (excludes j == i and r2 <= 1e-24)
    fnbr_off: Vec<u32>,
    fnbr_j: Vec<u32>,
    fnbr_mgw_x: Vec<f32>,
    fnbr_mgw_y: Vec<f32>,
    fnbr_mgw_z: Vec<f32>,
    fnbr_w: Vec<f32>,
    fnbr_m_visc: Vec<f32>,

    // Flat SoA hot/cold CSR fluid-boundary neighbor lists
    bnbr_off: Vec<u32>,
    bnbr_jb: Vec<u32>,
    bnbr_pgw_x: Vec<f32>,
    bnbr_pgw_y: Vec<f32>,
    bnbr_pgw_z: Vec<f32>,
    bnbr_w: Vec<f32>,
    bnbr_m_visc: Vec<f32>,

    // Contiguous SoA fluid velocity buffers used inside DFSPH pressure/divergence iteration loops
    vel_x: Vec<f64>,
    vel_y: Vec<f64>,
    vel_z: Vec<f64>,
    // Persistent chunked per-body FSI accumulators for zero-alloc deterministic parallel reduction
    ft_chunks: Vec<Vec<([f64; 3], [f64; 3])>>,
    ft_block_scratch: Vec<([f64; 3], [f64; 3])>,
    // Persistent chunked per-body thermal (heat, conductance) accumulators for deterministic reduction
    qg_chunks: Vec<Vec<(f64, f64)>>,
    qg_block_scratch: Vec<(f64, f64)>,
    // Persistent per-block `(sum, max)` scratch for deterministic DFSPH error reductions
    reduce_pair_buf: Vec<(f64, f64)>,
    // CPU thread count and coarse Rayon chunk length sized once per `step_outer`
    step_threads: usize,
    step_chunk_len: usize,
    // Optional persistent wgpu compute workspace for GPU-accelerated DFSPH solves (nf >= 1024)
    gpu_work: Option<super::gpu::SphGpuWork>,
    /// Latched `true` after a GPU DFSPH error so subsequent substeps stay on CPU without retrying.
    gpu_fallback_latched: bool,
    /// Cumulative wall time [s] spent in GPU DFSPH compute dispatches.
    pub gpu_busy_secs: f64,
    /// Number of successful GPU DFSPH dispatches executed.
    pub gpu_dispatches: u64,

    // Precomputed per-fluid boundary totals S_b[i] = sum_b psi_b * grad_i W_ib, C_b[i] = sum_b psi_b * (v_b . grad_i W_ib),
    // and instantaneous local discrete kernel-gradient quadrature factor
    // gamma_i = -(1 / (d * rho0)) * (sum_j (x_i - x_j) . (m_j grad_i W_ij) + sum_b (x_i - x_b) . (psi_b grad_i W_ib)).
    sb_vec: Vec<[f64; 3]>,
    cb_val: Vec<f64>,
    grad_gamma: Vec<f64>,

    // Inverted wetted boundary-to-fluid CSR for lock-free parallel Adami mirroring
    b_deg: Vec<u32>,
    b_wet_map: Vec<u32>,
    wet_b_list: Vec<u32>,
    adami_off: Vec<u32>,
    adami_i: Vec<u32>,
    adami_wnorm: Vec<f32>,
    b_wsum_wet: Vec<f64>,
    wet_bk_scratch: Vec<f64>,
    wet_bvel_scratch: Vec<[f64; 3]>,
    adami_bins: Vec<Vec<Vec<(u32, u32, f64)>>>,

    // Persistent scratch buffers (zero per-substep heap allocations after warmup)
    csr_chunks: Vec<CsrChunk>,
    rho_star_buf: Vec<f64>,
    drho_buf: Vec<f64>,
    dk_buf: Vec<f64>,
    dk_over_rho: Vec<f64>,
    b_dk_over_rho0: Vec<f64>,
    b_k_prev: Vec<f64>,
    p_over_rho2: Vec<f64>,
    grad_rho_buf: Vec<[f64; 3]>,
    csf_gc_s: Vec<[f64; 3]>,
    csf_gc_tmp: Vec<[f64; 3]>,
    csf_n: Vec<[f64; 3]>,
    csf_valid: Vec<u8>,
    csf_kap: Vec<f64>,
    csf_kap_s: Vec<f64>,
    csf_acc: Vec<[f64; 3]>,
    keep_buf: Vec<bool>,
    contact_last_seen: Vec<usize>,
    contact_counts: Vec<usize>,
    morton_keys: Vec<u64>,
    morton_order: Vec<u32>,
    tmp_vec3: Vec<[f64; 3]>,
    tmp_f64: Vec<f64>,
    step_ft_buf: Vec<([f64; 3], [f64; 3])>,
    step_heat_buf: Vec<f64>,
    step_g_wall_buf: Vec<f64>,
    sum_ft_buf: Vec<([f64; 3], [f64; 3])>,
    sum_heat_buf: Vec<f64>,
    sum_g_wall_buf: Vec<f64>,

    // Warm-start and dirty flags
    dt_prev_dfsph: f64,
    dt_prev_div: f64,
    // Body kinematic history for Adami (2012) rigid-body acceleration extrapolation
    body_prev_vel: Vec<[f64; 3]>,
    body_prev_omega: Vec<[f64; 3]>,
    body_acc_lin: Vec<[f64; 3]>,
    body_alpha_ang: Vec<[f64; 3]>,
    body_kin_dt_prev: f64,
    neighbors_dirty: bool,
    density_dirty: bool,
    fluid_grid_dirty: bool,

    // Cached visualization splatting workspace
    splat_cache: Mutex<SplatCache>,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn qrot3(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = cross3(qv, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let c = cross3(qv, t2);
    [v[0] + q[0] * t2[0] + c[0], v[1] + q[0] * t2[1] + c[1], v[2] + q[0] * t2[2] + c[2]]
}

/// Exact world-frame exponential map rotation `q(t + dt) = exp(0.5 * omega * dt) * q(t)`.
#[inline]
fn q_advance_world(q: [f64; 4], omega: [f64; 3], dt: f64) -> [f64; 4] {
    let w2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    if w2 <= 0.0 || dt == 0.0 {
        return q;
    }
    let w = w2.sqrt();
    let phi = w * dt;
    let half = 0.5 * phi;
    let s_over_w = if phi < 1e-6 { (0.5 - phi * phi / 48.0) * dt } else { half.sin() / w };
    let q_inc = [half.cos(), omega[0] * s_over_w, omega[1] * s_over_w, omega[2] * s_over_w];
    let nq = qmul(q_inc, q);
    let qn = (nq[0] * nq[0] + nq[1] * nq[1] + nq[2] * nq[2] + nq[3] * nq[3]).sqrt().max(1e-12);
    [nq[0] / qn, nq[1] / qn, nq[2] / qn, nq[3] / qn]
}

pub fn ortho_basis(n_in: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let len = dot3(n_in, n_in).sqrt();
    let d = if len > 1e-12 { [n_in[0] / len, n_in[1] / len, n_in[2] / len] } else { [1.0, 0.0, 0.0] };
    let up = if d[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let u = cross3(up, d);
    let ul = dot3(u, u).sqrt().max(1e-12);
    let u = [u[0] / ul, u[1] / ul, u[2] / ul];
    let v = cross3(d, u);
    (d, u, v)
}

#[inline]
fn split_by_2_3d(a: u64) -> u64 {
    let mut x = a & 0x001f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

#[inline]
fn split_by_1_2d(a: u64) -> u64 {
    let mut x = a & 0xffff_ffff;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

#[inline]
fn invert_2x2_spd(m00: f64, m01: f64, m11: f64) -> Option<[[f64; 2]; 2]> {
    let det = m00 * m11 - m01 * m01;
    let tr = m00 + m11;
    if det > 0.02 && tr > 0.05 {
        let inv_det = 1.0 / det;
        Some([[m11 * inv_det, -m01 * inv_det], [-m01 * inv_det, m00 * inv_det]])
    } else {
        None
    }
}

#[inline]
fn invert_3x3_sym(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let tr = m[0][0] + m[1][1] + m[2][2];
    if det > 1e-3 && tr > 0.1 {
        let inv_det = 1.0 / det;
        let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
        let c12 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
        let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        Some([
            [c00 * inv_det, c01 * inv_det, c02 * inv_det],
            [c01 * inv_det, c11 * inv_det, c12 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ])
    } else {
        None
    }
}

#[inline]
fn invert_2x2_gen(m: [[f64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let tr = m[0][0] + m[1][1];
    let avg = 0.5 * tr;
    if det.abs() > (0.02 * avg * avg).max(1e-4) {
        let inv_det = 1.0 / det;
        Some([[m[1][1] * inv_det, -m[0][1] * inv_det], [-m[1][0] * inv_det, m[0][0] * inv_det]])
    } else {
        None
    }
}

#[inline]
fn invert_3x3_gen(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let avg = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    if det.abs() > (0.01 * avg * avg * avg).abs().max(1e-4) {
        let inv_det = 1.0 / det;
        let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
        let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
        let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
        let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
        let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
        let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        Some([
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ])
    } else {
        None
    }
}

#[inline]
pub fn is_div_bilateral(
    nn: usize,
    rho_i: f64,
    rho_tgt: f64,
    min_sup: usize,
    has_st: bool,
    n_in: [f64; 3],
    h: f64,
) -> bool {
    if nn < min_sup {
        return false;
    }
    if has_st {
        // Keep the capillary free-surface shell unilateral (p >= 0) so high-curvature or
        // rebounding interface particles cannot trigger negative-kappa_v checkerboard dipoles.
        rho_i >= 0.995 * rho_tgt && dot3(n_in, n_in) * (h * h) < 0.02 * 0.02
    } else {
        rho_i >= 0.95 * rho_tgt
    }
}

#[inline]
fn permute_slice<T: Copy>(order: &[u32], src: &mut Vec<T>, scratch: &mut Vec<T>) {
    let n = order.len();
    if n == 0 || src.is_empty() {
        return;
    }
    scratch.resize(n, src[0]);
    for (dst_i, &src_i) in order.iter().enumerate() {
        scratch[dst_i] = src[src_i as usize];
    }
    std::mem::swap(src, scratch);
}

#[inline]
fn accumulate_ft(ft: &mut [([f64; 3], [f64; 3])], b_idx: usize, f_b: [f64; 3], xb: [f64; 3], body_pos: [f64; 3]) {
    let arm = [xb[0] - body_pos[0], xb[1] - body_pos[1], xb[2] - body_pos[2]];
    let t_b = cross3(arm, f_b);
    ft[b_idx].0[0] += f_b[0];
    ft[b_idx].0[1] += f_b[1];
    ft[b_idx].0[2] += f_b[2];
    ft[b_idx].1[0] += t_b[0];
    ft[b_idx].1[1] += t_b[1];
    ft[b_idx].1[2] += t_b[2];
}

/// Total acceleration `[m/s^2]` of boundary particle `bp` attached to rigid body `b_idx`:
/// `a_b = a_lin + alpha x r_b + omega x (omega x r_b)` (zero for static walls / `u32::MAX`).
#[inline]
fn body_point_accel(
    b_idx: usize,
    bp: [f64; 3],
    bodies: &[SphBody],
    body_acc_lin: &[[f64; 3]],
    body_alpha_ang: &[[f64; 3]],
    dim3: bool,
) -> [f64; 3] {
    if b_idx >= bodies.len() || bodies[b_idx].is_static {
        return [0.0; 3];
    }
    let b = &bodies[b_idx];
    let rb = [bp[0] - b.pos[0], bp[1] - b.pos[1], if dim3 { bp[2] - b.pos[2] } else { 0.0 }];
    let omega = if dim3 { b.omega } else { [0.0, 0.0, b.omega[2]] };
    let a_lin = body_acc_lin.get(b_idx).copied().unwrap_or([0.0; 3]);
    let alpha = body_alpha_ang.get(b_idx).copied().unwrap_or([0.0; 3]);
    let a_tan = cross3(alpha, rb);
    let a_cen = cross3(omega, cross3(omega, rb));
    [
        a_lin[0] + a_tan[0] + a_cen[0],
        a_lin[1] + a_tan[1] + a_cen[1],
        if dim3 { a_lin[2] + a_tan[2] + a_cen[2] } else { 0.0 },
    ]
}

impl SphSolver {
    pub fn new(mut p: SphParams, kind: KernelKind) -> Self {
        p.dx = p.dx.max(1e-6);
        p.h_ratio = if p.h_ratio.is_finite() && p.h_ratio > 0.0 { p.h_ratio.clamp(1.05, 2.0) } else { 1.3 };
        p.dfsph_tol = if p.dfsph_tol.is_finite() && p.dfsph_tol > 0.0 { p.dfsph_tol.clamp(1e-6, 1e-2) } else { 1e-4 };
        let h = p.h_ratio * p.dx;
        let kern = Kernel::new(kind, p.dim3, h);
        let mass = if p.dim3 { p.rho0 * p.dx * p.dx * p.dx } else { p.rho0 * p.dx * p.dx };
        let c_lat = kern.lattice_self_factor(p.dx);
        let grad_lat = kern.lattice_grad_factor(p.dx);
        let rho_ref = p.rho0 * c_lat;

        let mut max_span = 0.0f64;
        for a in 0..(if p.dim3 { 3 } else { 2 }) {
            max_span = max_span.max((p.bounds_max[a] - p.bounds_min[a]).abs());
        }
        let g_mag = dot3(p.gravity, p.gravity).sqrt();
        let c0_eff = if p.c0 > 0.0 { p.c0 } else { (15.0 * (g_mag * max_span.max(p.dx)).sqrt()).clamp(10.0, 1500.0) };
        let tait_b = p.rho0 * c0_eff * c0_eff / 7.0;
        let dx_min = p.dx;

        Self {
            p,
            kern,
            mass,
            dx_min,
            rho_ref,
            grad_lat,
            c0_eff,
            tait_b,
            time: 0.0,
            substeps_taken: 0,
            max_speed: 0.0,
            drained_particles: 0,
            drained_mass: 0.0,
            pos: Vec::new(),
            vel: Vec::new(),
            p_mass: Vec::new(),
            rho: Vec::new(),
            pressure: Vec::new(),
            temp: Vec::new(),
            nu_eff: Vec::new(),
            normal_in: Vec::new(),
            splash: Vec::new(),
            kappa_rho: Vec::new(),
            kappa_v: Vec::new(),
            alpha: Vec::new(),
            acc_np: Vec::new(),
            drho_wcsph: Vec::new(),
            dtemp: Vec::new(),
            xsph_dv: Vec::new(),
            b_local_pos: Vec::new(),
            b_pos: Vec::new(),
            b_vel: Vec::new(),
            b_psi: Vec::new(),
            b_body: Vec::new(),
            n_static_b: 0,
            b_kappa: Vec::new(),
            b_rho: Vec::new(),
            b_p_over_rho2: Vec::new(),
            b_vel_extrap: Vec::new(),
            bodies: Vec::new(),
            emitters: Vec::new(),
            static_b_grid: SpatialGrid::new(),
            dyn_b_grid: SpatialGrid::new(),
            fluid_grid: SpatialGrid::new(),
            fnbr_off: Vec::new(),
            fnbr_j: Vec::new(),
            fnbr_mgw_x: Vec::new(),
            fnbr_mgw_y: Vec::new(),
            fnbr_mgw_z: Vec::new(),
            fnbr_w: Vec::new(),
            fnbr_m_visc: Vec::new(),
            bnbr_off: Vec::new(),
            bnbr_jb: Vec::new(),
            bnbr_pgw_x: Vec::new(),
            bnbr_pgw_y: Vec::new(),
            bnbr_pgw_z: Vec::new(),
            bnbr_w: Vec::new(),
            bnbr_m_visc: Vec::new(),
            vel_x: Vec::new(),
            vel_y: Vec::new(),
            vel_z: Vec::new(),
            ft_chunks: Vec::new(),
            ft_block_scratch: Vec::new(),
            qg_chunks: Vec::new(),
            qg_block_scratch: Vec::new(),
            reduce_pair_buf: Vec::new(),
            step_threads: 1,
            step_chunk_len: DET_REDUCE_BLOCK,
            gpu_work: None,
            gpu_fallback_latched: false,
            gpu_busy_secs: 0.0,
            gpu_dispatches: 0,
            sb_vec: Vec::new(),
            cb_val: Vec::new(),
            grad_gamma: Vec::new(),
            b_deg: Vec::new(),
            b_wet_map: Vec::new(),
            wet_b_list: Vec::new(),
            adami_off: Vec::new(),
            adami_i: Vec::new(),
            adami_wnorm: Vec::new(),
            b_wsum_wet: Vec::new(),
            wet_bk_scratch: Vec::new(),
            wet_bvel_scratch: Vec::new(),
            adami_bins: Vec::new(),
            csr_chunks: Vec::new(),
            rho_star_buf: Vec::new(),
            drho_buf: Vec::new(),
            dk_buf: Vec::new(),
            dk_over_rho: Vec::new(),
            b_dk_over_rho0: Vec::new(),
            b_k_prev: Vec::new(),
            p_over_rho2: Vec::new(),
            grad_rho_buf: Vec::new(),
            csf_gc_s: Vec::new(),
            csf_gc_tmp: Vec::new(),
            csf_n: Vec::new(),
            csf_valid: Vec::new(),
            csf_kap: Vec::new(),
            csf_kap_s: Vec::new(),
            csf_acc: Vec::new(),
            keep_buf: Vec::new(),
            contact_last_seen: Vec::new(),
            contact_counts: Vec::new(),
            morton_keys: Vec::new(),
            morton_order: Vec::new(),
            tmp_vec3: Vec::new(),
            tmp_f64: Vec::new(),
            step_ft_buf: Vec::new(),
            step_heat_buf: Vec::new(),
            step_g_wall_buf: Vec::new(),
            sum_ft_buf: Vec::new(),
            sum_heat_buf: Vec::new(),
            sum_g_wall_buf: Vec::new(),
            dt_prev_dfsph: 0.0,
            dt_prev_div: 0.0,
            body_prev_vel: Vec::new(),
            body_prev_omega: Vec::new(),
            body_acc_lin: Vec::new(),
            body_alpha_ang: Vec::new(),
            body_kin_dt_prev: 0.0,
            neighbors_dirty: true,
            density_dirty: true,
            fluid_grid_dirty: true,
            splat_cache: Mutex::new(SplatCache::default()),
        }
    }

    /// Whether a GPU DFSPH failure latched CPU fallback for the remainder of this run.
    #[inline]
    pub fn gpu_fallback_latched(&self) -> bool {
        self.gpu_fallback_latched
    }

    #[inline]
    fn latch_gpu_fallback(&mut self, stage: &str, err: &str) {
        if !self.gpu_fallback_latched {
            eprintln!(
                "omp-sph: GPU DFSPH {stage} solve failed ({err}); latching CPU fallback for the remainder of the run"
            );
            self.gpu_fallback_latched = true;
            self.gpu_work = None;
        }
    }

    /// Ensure kernel smoothing length `h` covers the coarsest active particle spacing `max_dx`
    /// (`h = h_ratio * max(dx_domain, max_dx)`) before finalizing boundary grids and Akinci volumes.
    pub fn ensure_kernel_support(&mut self, max_dx: f64) {
        let eff_dx = max_dx.max(self.p.dx);
        let h_new = self.p.h_ratio.clamp(1.05, 2.0) * eff_dx;
        if h_new > self.kern.h * (1.0 + 1e-9) {
            self.kern = Kernel::new(self.kern.kind, self.p.dim3, h_new);
            self.rho_ref = self.p.rho0 * self.kern.lattice_self_factor(eff_dx);
            self.grad_lat = self.kern.lattice_grad_factor(eff_dx);
            self.neighbors_dirty = true;
            self.density_dirty = true;
            self.fluid_grid_dirty = true;
        }
    }

    pub fn push_fluid_particle(&mut self, pos: [f64; 3], vel: [f64; 3], temp: f64) {
        self.push_fluid_particle_with_mass(pos, vel, temp, self.mass);
    }

    /// Push a fluid particle with explicit Lagrangian mass `m = rho0 * dx_local^d` [kg] (3D) or [kg/m] (2D).
    pub fn push_fluid_particle_with_mass(&mut self, mut pos: [f64; 3], mut vel: [f64; 3], temp: f64, mass: f64) {
        if self.pos.len() >= self.p.max_particles {
            return;
        }
        if !self.p.dim3 {
            pos[2] = 0.0;
            vel[2] = 0.0;
        }
        let m_safe = mass.max(1e-18);
        let dx_i =
            if self.p.dim3 { (m_safe / self.p.rho0.max(1e-9)).cbrt() } else { (m_safe / self.p.rho0.max(1e-9)).sqrt() };
        if dx_i.is_finite() && dx_i > 1e-6 {
            self.dx_min = self.dx_min.min(dx_i);
        }
        let rho_init = if self.p.solver == SolverMode::DeltaWcsph { self.p.rho0 } else { self.rho_ref };
        self.pos.push(pos);
        self.vel.push(vel);
        self.p_mass.push(m_safe);
        self.rho.push(rho_init);
        self.pressure.push(0.0);
        self.temp.push(temp);
        self.nu_eff.push(self.p.nu);
        self.normal_in.push([0.0; 3]);
        self.splash.push(0.0);
        self.kappa_rho.push(0.0);
        self.kappa_v.push(0.0);
        self.alpha.push(0.0);
        self.neighbors_dirty = true;
        self.density_dirty = true;
        self.fluid_grid_dirty = true;
    }

    /// Add container / static boundary particles before adding moving bodies (`finalize_setup` must follow).
    pub fn push_static_boundary(&mut self, mut pos: [f64; 3], psi: f64, body_id: u32) {
        if !self.p.dim3 {
            pos[2] = 0.0;
        }
        self.b_local_pos.push(pos);
        self.b_pos.push(pos);
        self.b_vel.push([0.0; 3]);
        self.b_psi.push(psi);
        self.b_body.push(body_id);
        self.n_static_b = self.b_pos.len();
        self.neighbors_dirty = true;
    }

    /// Add a moving rigid-body boundary particle in body-local coordinates (must follow all static particles).
    pub fn push_moving_boundary(&mut self, mut local_pos: [f64; 3], psi: f64, body_idx: u32) {
        if !self.p.dim3 {
            local_pos[2] = 0.0;
        }
        self.b_local_pos.push(local_pos);
        self.b_pos.push(local_pos);
        self.b_vel.push([0.0; 3]);
        self.b_psi.push(psi);
        self.b_body.push(body_idx);
        self.neighbors_dirty = true;
    }

    /// Build static boundary and fluid spatial grids, refresh `c0_eff` from initial/emitter/body
    /// velocities, and resize auxiliary arrays once setup completes.
    pub fn finalize_setup(&mut self) {
        let nb = self.b_pos.len();
        self.b_kappa.resize(nb, 0.0);
        self.b_rho.resize(nb, self.p.rho0);
        self.b_p_over_rho2.resize(nb, 0.0);
        self.b_vel_extrap.resize(nb, [0.0; 3]);
        self.b_dk_over_rho0.resize(nb, 0.0);
        self.b_k_prev.resize(nb, 0.0);
        self.body_prev_vel = self.bodies.iter().map(|b| b.vel).collect();
        self.body_prev_omega = self.bodies.iter().map(|b| b.omega).collect();
        self.body_acc_lin.clear();
        self.body_acc_lin.resize(self.bodies.len(), [0.0; 3]);
        self.body_alpha_ang.clear();
        self.body_alpha_ang.resize(self.bodies.len(), [0.0; 3]);
        self.body_kin_dt_prev = 0.0;
        if self.n_static_b > 0 {
            self.static_b_grid.build(&self.b_pos[..self.n_static_b], self.kern.r_sup, self.p.dim3);
        }
        self.update_moving_bodies_world();

        if self.p.c0 <= 0.0 {
            let mut max_span = 0.0f64;
            for a in 0..(if self.p.dim3 { 3 } else { 2 }) {
                max_span = max_span.max((self.p.bounds_max[a] - self.p.bounds_min[a]).abs());
            }
            let g_mag = dot3(self.p.gravity, self.p.gravity).sqrt();
            let mut u_max = (2.0 * g_mag * max_span.max(self.p.dx)).sqrt();
            for v in &self.vel {
                u_max = u_max.max(dot3(*v, *v).sqrt());
            }
            for em in &self.emitters {
                u_max = u_max.max(em.speed.abs());
            }
            for jb in self.n_static_b..self.b_vel.len() {
                u_max = u_max.max(dot3(self.b_vel[jb], self.b_vel[jb]).sqrt());
            }
            self.c0_eff = (15.0 * (g_mag * max_span.max(self.p.dx)).sqrt()).max(10.0 * u_max).clamp(10.0, 1500.0);
            self.tait_b = self.p.rho0 * self.c0_eff * self.c0_eff / 7.0;
        }

        if self.p.solver == SolverMode::DeltaWcsph && !self.pos.is_empty() {
            self.initialize_hydrostatic_wcsph();
        }
        self.fluid_grid.build(&self.pos, self.kern.r_sup, self.p.dim3);
        self.fluid_grid_dirty = false;
        self.neighbors_dirty = true;
        self.density_dirty = true;
    }

    fn initialize_hydrostatic_wcsph(&mut self) {
        let g = self.p.gravity;
        let g_mag = dot3(g, g).sqrt();
        if g_mag < 1e-12 {
            for i in 0..self.pos.len() {
                self.pressure[i] = 0.0;
                self.rho[i] = self.p.rho0;
            }
            return;
        }
        let g_dir = [g[0] / g_mag, g[1] / g_mag, g[2] / g_mag];
        let mut min_proj = f64::INFINITY;
        for &p in &self.pos {
            min_proj = min_proj.min(dot3(p, g_dir));
        }
        for (i, &p) in self.pos.iter().enumerate() {
            let depth = (dot3(p, g_dir) - min_proj).max(0.0);
            let p_hyd = self.p.rho0 * g_mag * depth;
            self.pressure[i] = p_hyd;
            self.rho[i] = self.p.rho0 * (p_hyd / self.tait_b + 1.0).powf(1.0 / 7.0);
        }
    }

    /// Remove any fluid particle for which `predicate(pos_solver)` returns `true`
    /// (used to cull fluid strictly inside closed volumetric solid bodies regardless of shell thickness).
    pub fn remove_fluid_if<F: Fn([f64; 3]) -> bool>(&mut self, predicate: F) {
        if self.pos.is_empty() {
            return;
        }
        let nf = self.pos.len();
        self.keep_buf.resize(nf, true);
        let mut any_drop = false;
        for (i, &q) in self.pos.iter().enumerate() {
            let drop_i = predicate(q);
            self.keep_buf[i] = !drop_i;
            any_drop |= drop_i;
        }
        if any_drop {
            let keep = std::mem::take(&mut self.keep_buf);
            self.retain_fluid(&keep);
            self.keep_buf = keep;
            self.fluid_grid.build(&self.pos, self.kern.r_sup, self.p.dim3);
            self.fluid_grid_dirty = false;
        }
    }

    /// Remove any fluid particle within `min_dist` of boundary particles (used after body placement).
    pub fn remove_fluid_overlapping_boundaries(&mut self, min_dist: f64) {
        if self.b_pos.is_empty() || self.pos.is_empty() {
            return;
        }
        self.update_moving_bodies_world();
        let mut all_b_grid = SpatialGrid::new();
        all_b_grid.build(&self.b_pos, self.kern.r_sup, self.p.dim3);
        let d2 = min_dist * min_dist;
        let nf = self.pos.len();
        self.keep_buf.resize(nf, true);
        let mut any_drop = false;
        for (i, &q) in self.pos.iter().enumerate() {
            let hit = all_b_grid.any_neighbor_within(&self.b_pos, q, d2);
            self.keep_buf[i] = !hit;
            any_drop |= hit;
        }
        if any_drop {
            let keep = std::mem::take(&mut self.keep_buf);
            self.retain_fluid(&keep);
            self.keep_buf = keep;
        }
        self.fluid_grid.build(&self.pos, self.kern.r_sup, self.p.dim3);
        self.fluid_grid_dirty = false;
    }

    fn retain_fluid(&mut self, keep: &[bool]) {
        let mut w = 0;
        for r in 0..self.pos.len() {
            if keep[r] {
                if w != r {
                    self.pos[w] = self.pos[r];
                    self.vel[w] = self.vel[r];
                    self.p_mass[w] = self.p_mass[r];
                    self.rho[w] = self.rho[r];
                    self.pressure[w] = self.pressure[r];
                    self.temp[w] = self.temp[r];
                    self.nu_eff[w] = self.nu_eff[r];
                    self.normal_in[w] = self.normal_in[r];
                    self.splash[w] = self.splash[r];
                    self.kappa_rho[w] = self.kappa_rho[r];
                    self.kappa_v[w] = self.kappa_v[r];
                    self.alpha[w] = self.alpha[r];
                }
                w += 1;
            }
        }
        self.pos.truncate(w);
        self.vel.truncate(w);
        self.p_mass.truncate(w);
        self.rho.truncate(w);
        self.pressure.truncate(w);
        self.temp.truncate(w);
        self.nu_eff.truncate(w);
        self.normal_in.truncate(w);
        self.splash.truncate(w);
        self.kappa_rho.truncate(w);
        self.kappa_v.truncate(w);
        self.alpha.truncate(w);
        self.neighbors_dirty = true;
        self.density_dirty = true;
        self.fluid_grid_dirty = true;
    }

    pub fn update_body_kinematics(
        &mut self,
        body_idx: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        vel: [f64; 3],
        omega: [f64; 3],
    ) {
        if let Some(b) = self.bodies.get_mut(body_idx) {
            b.pos = pos;
            b.quat = quat;
            b.vel = vel;
            b.omega = omega;
            if !b.is_static && b.b_start < b.b_end {
                self.neighbors_dirty = true;
                self.density_dirty = true;
            }
        }
    }

    pub fn update_moving_bodies_world(&mut self) {
        if self.n_static_b >= self.b_pos.len() {
            return;
        }
        for b in &self.bodies {
            if b.is_static || b.b_start >= b.b_end {
                continue;
            }
            let start = b.b_start.max(self.n_static_b);
            let end = b.b_end.min(self.b_pos.len());
            for jb in start..end {
                let r_world = qrot3(b.quat, self.b_local_pos[jb]);
                let mut wp = [b.pos[0] + r_world[0], b.pos[1] + r_world[1], b.pos[2] + r_world[2]];
                let mut wv = cross3(b.omega, r_world);
                wv = [b.vel[0] + wv[0], b.vel[1] + wv[1], b.vel[2] + wv[2]];
                if !self.p.dim3 {
                    wp[2] = 0.0;
                    wv[2] = 0.0;
                }
                self.b_pos[jb] = wp;
                self.b_vel[jb] = wv;
            }
        }
        self.dyn_b_grid.build_with_threads(
            &self.b_pos[self.n_static_b..],
            self.kern.r_sup,
            self.p.dim3,
            self.step_threads,
        );
    }

    fn advance_dynamic_bodies(&mut self, dt: f64) {
        if self.n_static_b >= self.b_pos.len() {
            return;
        }
        let mut any_dyn = false;
        let dim3 = self.p.dim3;
        for b in &mut self.bodies {
            if !b.is_static && b.b_start < b.b_end {
                any_dyn = true;
                b.pos[0] += b.vel[0] * dt;
                b.pos[1] += b.vel[1] * dt;
                if dim3 {
                    b.pos[2] += b.vel[2] * dt;
                    b.quat = q_advance_world(b.quat, b.omega, dt);
                } else {
                    b.quat = q_advance_world(b.quat, [0.0, 0.0, b.omega[2]], dt);
                }
            }
        }
        if any_dyn {
            self.update_moving_bodies_world();
            self.neighbors_dirty = true;
            self.density_dirty = true;
        }
    }

    /// Size the CPU thread count once per `step_outer` from fluid+boundary neighbor-pair work.
    fn compute_step_threads(&self) -> usize {
        let nf = self.pos.len();
        if nf == 0 {
            return 1;
        }
        let est_nbr = if self.p.dim3 { SPH_EST_NBR_3D } else { SPH_EST_NBR_2D };
        let measured_pairs = self.fnbr_j.len() + self.bnbr_jb.len();
        let work_pairs = if measured_pairs > 0 { measured_pairs } else { nf.saturating_mul(est_nbr) };
        crate::exec::threads_for(work_pairs, SPH_PAIRS_PER_THREAD)
    }

    /// Coarse Rayon `with_min_len` chunk length (~2 tasks per thread) to avoid fine-grained
    /// work-stealing overhead while balancing interior vs free-surface neighbor work.
    #[inline]
    fn compute_chunk_len(n: usize, n_threads: usize) -> usize {
        if n_threads <= 1 {
            return n.max(1);
        }
        (n / (n_threads * 2)).clamp(64, 4096)
    }

    #[inline]
    fn compute_block_min_len(n_blocks: usize, n_threads: usize) -> usize {
        if n_threads <= 1 {
            return n_blocks.max(1);
        }
        (n_blocks / (n_threads * 2)).max(1)
    }

    #[inline]
    fn use_par_fluid(&self, nf: usize) -> bool {
        self.step_threads > 1 && nf >= 64
    }

    #[inline]
    fn use_par_wet(&self, n_wet: usize) -> bool {
        self.step_threads > 1 && n_wet >= PAR_MIN_WET
    }

    #[inline]
    fn use_par_simple(&self, nf: usize) -> bool {
        self.step_threads > 1 && nf >= DFSPH_PAR_MIN
    }

    fn rebuild_neighbors(&mut self) {
        let nf = self.pos.len();
        self.fluid_grid.build_with_threads(&self.pos, self.kern.r_sup, self.p.dim3, self.step_threads);
        self.fluid_grid_dirty = false;
        self.fnbr_off.resize(nf + 1, 0);
        self.bnbr_off.resize(nf + 1, 0);
        self.fnbr_off[0] = 0;
        self.bnbr_off[0] = 0;
        self.sb_vec.resize(nf, [0.0; 3]);
        self.cb_val.resize(nf, 0.0);
        self.grad_gamma.resize(nf, self.grad_lat);

        if nf == 0 {
            self.fnbr_j.clear();
            self.fnbr_mgw_x.clear();
            self.fnbr_mgw_y.clear();
            self.fnbr_mgw_z.clear();
            self.fnbr_w.clear();
            self.fnbr_m_visc.clear();
            self.bnbr_jb.clear();
            self.bnbr_pgw_x.clear();
            self.bnbr_pgw_y.clear();
            self.bnbr_pgw_z.clear();
            self.bnbr_w.clear();
            self.bnbr_m_visc.clear();
            self.wet_b_list.clear();
            self.adami_off.resize(1, 0);
            self.adami_off[0] = 0;
            self.adami_i.clear();
            self.adami_wnorm.clear();
            self.neighbors_dirty = false;
            return;
        }

        let use_par = self.use_par_fluid(nf);
        let n_threads = if use_par { self.step_threads } else { 1 };
        let n_chunks = if use_par { (n_threads * 2).min(nf.div_ceil(64)).max(1) } else { 1 };
        let chunk_sz = (nf + n_chunks - 1) / n_chunks;
        let actual_chunks = (nf + chunk_sz - 1) / chunk_sz;
        self.csr_chunks.resize_with(actual_chunks, CsrChunk::default);

        {
            let pos = &self.pos;
            let p_mass = &self.p_mass;
            let b_pos = &self.b_pos;
            let b_vel = &self.b_vel;
            let b_psi = &self.b_psi;
            let n_static = self.n_static_b;
            let kern = &self.kern;
            let r_sup2 = kern.r_sup2;
            let eta2 = 0.01 * kern.h * kern.h;
            let fgrid = &self.fluid_grid;
            let sbgrid = &self.static_b_grid;
            let dbgrid = &self.dyn_b_grid;
            let has_sb = !sbgrid.is_empty();
            let has_db = !dbgrid.is_empty();
            let inv_d_rho0 = 1.0 / ((if self.p.dim3 { 3.0 } else { 2.0 }) * self.p.rho0);

            let chunks_mut = &mut self.csr_chunks[..actual_chunks];

            let build_chunk = |(c_idx, (((((fn_l, bn_l), sb_c), cb_c), gg_c), chunk)): (
                usize,
                (((((&mut [u32], &mut [u32]), &mut [[f64; 3]]), &mut [f64]), &mut [f64]), &mut CsrChunk),
            )| {
                chunk.f_j.clear();
                chunk.f_mgw_x.clear();
                chunk.f_mgw_y.clear();
                chunk.f_mgw_z.clear();
                chunk.f_w.clear();
                chunk.f_m_visc.clear();
                chunk.b_jb.clear();
                chunk.b_pgw_x.clear();
                chunk.b_pgw_y.clear();
                chunk.b_pgw_z.clear();
                chunk.b_w.clear();
                chunk.b_m_visc.clear();
                let base_i = c_idx * chunk_sz;
                for local_i in 0..fn_l.len() {
                    let i = base_i + local_i;
                    let q = pos[i];
                    let f_start = chunk.f_j.len();
                    let mut g_dot = 0.0f64;
                    fgrid.for_each_neighbor(pos, q, r_sup2, |j, rv, r2| {
                        if j != i && r2 > 1e-24 {
                            let r = r2.sqrt();
                            let (w, gf) = kern.w_and_grad_factor_unchecked(r);
                            let mj = p_mass[j];
                            let mgf = mj * gf;
                            // rv = x_i - x_j, grad_i W_ij = gf * rv => (x_i - x_j) . (m_j grad_i W_ij) = mgf * r^2 <= 0
                            g_dot += mgf * r2;
                            chunk.f_j.push(j as u32);
                            chunk.f_mgw_x.push((mgf * rv[0]) as f32);
                            chunk.f_mgw_y.push((mgf * rv[1]) as f32);
                            chunk.f_mgw_z.push((mgf * rv[2]) as f32);
                            chunk.f_w.push(w as f32);
                            chunk.f_m_visc.push((mgf * r2 / (r2 + eta2)) as f32);
                        }
                    });
                    fn_l[local_i] = (chunk.f_j.len() - f_start) as u32;

                    let b_start = chunk.b_jb.len();
                    let mut sb = [0.0f64; 3];
                    let mut cb = 0.0f64;
                    if has_sb {
                        sbgrid.for_each_neighbor(b_pos, q, r_sup2, |jb, rv, r2| {
                            if r2 > 1e-24 {
                                let r = r2.sqrt();
                                let (w, gf) = kern.w_and_grad_factor_unchecked(r);
                                let psi = b_psi[jb];
                                let pgf = psi * gf;
                                g_dot += pgf * r2;
                                let gx = pgf * rv[0];
                                let gy = pgf * rv[1];
                                let gz = pgf * rv[2];
                                sb[0] += gx;
                                sb[1] += gy;
                                sb[2] += gz;
                                chunk.b_jb.push(jb as u32);
                                chunk.b_pgw_x.push(gx as f32);
                                chunk.b_pgw_y.push(gy as f32);
                                chunk.b_pgw_z.push(gz as f32);
                                chunk.b_w.push(w as f32);
                                chunk.b_m_visc.push((pgf * r2 / (r2 + eta2)) as f32);
                            }
                        });
                    }
                    if has_db {
                        dbgrid.for_each_neighbor(&b_pos[n_static..], q, r_sup2, |jb_rel, rv, r2| {
                            if r2 > 1e-24 {
                                let jb = n_static + jb_rel;
                                let r = r2.sqrt();
                                let (w, gf) = kern.w_and_grad_factor_unchecked(r);
                                let psi = b_psi[jb];
                                let pgf = psi * gf;
                                g_dot += pgf * r2;
                                let gx = pgf * rv[0];
                                let gy = pgf * rv[1];
                                let gz = pgf * rv[2];
                                let vb = b_vel[jb];
                                sb[0] += gx;
                                sb[1] += gy;
                                sb[2] += gz;
                                cb += vb[0] * gx + vb[1] * gy + vb[2] * gz;
                                chunk.b_jb.push(jb as u32);
                                chunk.b_pgw_x.push(gx as f32);
                                chunk.b_pgw_y.push(gy as f32);
                                chunk.b_pgw_z.push(gz as f32);
                                chunk.b_w.push(w as f32);
                                chunk.b_m_visc.push((pgf * r2 / (r2 + eta2)) as f32);
                            }
                        });
                    }
                    bn_l[local_i] = (chunk.b_jb.len() - b_start) as u32;
                    sb_c[local_i] = sb;
                    cb_c[local_i] = cb;
                    gg_c[local_i] = -g_dot * inv_d_rho0;
                }
            };

            if actual_chunks > 1 {
                self.fnbr_off[1..]
                    .par_chunks_mut(chunk_sz)
                    .zip(self.bnbr_off[1..].par_chunks_mut(chunk_sz))
                    .zip(self.sb_vec.par_chunks_mut(chunk_sz))
                    .zip(self.cb_val.par_chunks_mut(chunk_sz))
                    .zip(self.grad_gamma.par_chunks_mut(chunk_sz))
                    .zip(chunks_mut.par_iter_mut())
                    .enumerate()
                    .with_min_len(1)
                    .for_each(build_chunk);
            } else {
                self.fnbr_off[1..]
                    .chunks_mut(chunk_sz)
                    .zip(self.bnbr_off[1..].chunks_mut(chunk_sz))
                    .zip(self.sb_vec.chunks_mut(chunk_sz))
                    .zip(self.cb_val.chunks_mut(chunk_sz))
                    .zip(self.grad_gamma.chunks_mut(chunk_sz))
                    .zip(chunks_mut.iter_mut())
                    .enumerate()
                    .for_each(build_chunk);
            }
        }

        // Prefix sum offsets
        let mut f_acc = 0u32;
        let mut b_acc = 0u32;
        for i in 1..=nf {
            f_acc += self.fnbr_off[i];
            self.fnbr_off[i] = f_acc;
            b_acc += self.bnbr_off[i];
            self.bnbr_off[i] = b_acc;
        }
        let tot_f = f_acc as usize;
        let tot_b = b_acc as usize;
        self.fnbr_j.resize(tot_f, 0);
        self.fnbr_mgw_x.resize(tot_f, 0.0);
        self.fnbr_mgw_y.resize(tot_f, 0.0);
        self.fnbr_mgw_z.resize(tot_f, 0.0);
        self.fnbr_w.resize(tot_f, 0.0);
        self.fnbr_m_visc.resize(tot_f, 0.0);
        self.bnbr_jb.resize(tot_b, 0);
        self.bnbr_pgw_x.resize(tot_b, 0.0);
        self.bnbr_pgw_y.resize(tot_b, 0.0);
        self.bnbr_pgw_z.resize(tot_b, 0.0);
        self.bnbr_w.resize(tot_b, 0.0);
        self.bnbr_m_visc.resize(tot_b, 0.0);

        if actual_chunks == 1 {
            let c = &self.csr_chunks[0];
            self.fnbr_j.copy_from_slice(&c.f_j);
            self.fnbr_mgw_x.copy_from_slice(&c.f_mgw_x);
            self.fnbr_mgw_y.copy_from_slice(&c.f_mgw_y);
            self.fnbr_mgw_z.copy_from_slice(&c.f_mgw_z);
            self.fnbr_w.copy_from_slice(&c.f_w);
            self.fnbr_m_visc.copy_from_slice(&c.f_m_visc);
            self.bnbr_jb.copy_from_slice(&c.b_jb);
            self.bnbr_pgw_x.copy_from_slice(&c.b_pgw_x);
            self.bnbr_pgw_y.copy_from_slice(&c.b_pgw_y);
            self.bnbr_pgw_z.copy_from_slice(&c.b_pgw_z);
            self.bnbr_w.copy_from_slice(&c.b_w);
            self.bnbr_m_visc.copy_from_slice(&c.b_m_visc);
        } else {
            let mut f_dsts = Vec::with_capacity(actual_chunks);
            let mut b_dsts = Vec::with_capacity(actual_chunks);
            let mut r_fj = self.fnbr_j.as_mut_slice();
            let mut r_fmx = self.fnbr_mgw_x.as_mut_slice();
            let mut r_fmy = self.fnbr_mgw_y.as_mut_slice();
            let mut r_fmz = self.fnbr_mgw_z.as_mut_slice();
            let mut r_fw = self.fnbr_w.as_mut_slice();
            let mut r_fv = self.fnbr_m_visc.as_mut_slice();
            let mut r_bj = self.bnbr_jb.as_mut_slice();
            let mut r_bmx = self.bnbr_pgw_x.as_mut_slice();
            let mut r_bmy = self.bnbr_pgw_y.as_mut_slice();
            let mut r_bmz = self.bnbr_pgw_z.as_mut_slice();
            let mut r_bw = self.bnbr_w.as_mut_slice();
            let mut r_bv = self.bnbr_m_visc.as_mut_slice();
            for c in &self.csr_chunks[..actual_chunks] {
                let fl = c.f_j.len();
                let (aj, tj) = r_fj.split_at_mut(fl);
                r_fj = tj;
                let (amx, tmx) = r_fmx.split_at_mut(fl);
                r_fmx = tmx;
                let (amy, tmy) = r_fmy.split_at_mut(fl);
                r_fmy = tmy;
                let (amz, tmz) = r_fmz.split_at_mut(fl);
                r_fmz = tmz;
                let (aw, tw) = r_fw.split_at_mut(fl);
                r_fw = tw;
                let (av, tv) = r_fv.split_at_mut(fl);
                r_fv = tv;
                f_dsts.push((aj, amx, amy, amz, aw, av));

                let bl = c.b_jb.len();
                let (bj, tbj) = r_bj.split_at_mut(bl);
                r_bj = tbj;
                let (bmx, tbmx) = r_bmx.split_at_mut(bl);
                r_bmx = tbmx;
                let (bmy, tbmy) = r_bmy.split_at_mut(bl);
                r_bmy = tbmy;
                let (bmz, tbmz) = r_bmz.split_at_mut(bl);
                r_bmz = tbmz;
                let (bw, tbw) = r_bw.split_at_mut(bl);
                r_bw = tbw;
                let (bv, tbv) = r_bv.split_at_mut(bl);
                r_bv = tbv;
                b_dsts.push((bj, bmx, bmy, bmz, bw, bv));
            }
            let chunks_ref = &self.csr_chunks[..actual_chunks];
            f_dsts.into_par_iter().zip(b_dsts.into_par_iter()).zip(chunks_ref.par_iter()).with_min_len(1).for_each(
                |(((aj, amx, amy, amz, aw, av), (bj, bmx, bmy, bmz, bw, bv)), c)| {
                    aj.copy_from_slice(&c.f_j);
                    amx.copy_from_slice(&c.f_mgw_x);
                    amy.copy_from_slice(&c.f_mgw_y);
                    amz.copy_from_slice(&c.f_mgw_z);
                    aw.copy_from_slice(&c.f_w);
                    av.copy_from_slice(&c.f_m_visc);
                    bj.copy_from_slice(&c.b_jb);
                    bmx.copy_from_slice(&c.b_pgw_x);
                    bmy.copy_from_slice(&c.b_pgw_y);
                    bmz.copy_from_slice(&c.b_pgw_z);
                    bw.copy_from_slice(&c.b_w);
                    bv.copy_from_slice(&c.b_m_visc);
                },
            );
        }
        self.neighbors_dirty = false;
    }

    fn rebuild_adami_csr(&mut self) {
        let nb = self.b_pos.len();
        let nf = self.pos.len();
        if nb == 0 || nf == 0 || self.bnbr_jb.is_empty() {
            self.wet_b_list.clear();
            self.adami_off.resize(1, 0);
            self.adami_off[0] = 0;
            self.adami_i.clear();
            self.adami_wnorm.clear();
            return;
        }
        self.b_deg.resize(nb, 0);
        self.b_deg.fill(0);
        self.b_wet_map.resize(nb, u32::MAX);
        self.b_wet_map.fill(u32::MAX);

        for &jb in &self.bnbr_jb {
            self.b_deg[jb as usize] += 1;
        }
        self.wet_b_list.clear();
        self.adami_off.clear();
        self.adami_off.push(0);
        let mut acc = 0u32;
        for jb in 0..nb {
            let deg = self.b_deg[jb];
            if deg > 0 {
                self.b_wet_map[jb] = self.wet_b_list.len() as u32;
                self.wet_b_list.push(jb as u32);
                acc += deg;
                self.adami_off.push(acc);
            }
        }
        let n_wet = self.wet_b_list.len();
        let nnz = acc as usize;
        self.adami_i.resize(nnz, 0);
        self.adami_wnorm.resize(nnz, 0.0);
        self.b_wsum_wet.resize(n_wet, 0.0);
        self.b_wsum_wet.fill(0.0);
        self.b_deg[..n_wet].copy_from_slice(&self.adami_off[..n_wet]);

        let n_chunks = if self.use_par_fluid(nf) && n_wet >= PAR_MIN_WET {
            self.step_threads.min((nf / 128).max(1)).clamp(1, 16)
        } else {
            1
        };

        if n_chunks <= 1 {
            for i in 0..nf {
                let s = self.bnbr_off[i] as usize;
                let e = self.bnbr_off[i + 1] as usize;
                if s == e {
                    continue;
                }
                let vol_i = self.p_mass[i] / self.rho[i];
                for slot in s..e {
                    let jb = self.bnbr_jb[slot] as usize;
                    let k = self.b_wet_map[jb] as usize;
                    let dst = self.b_deg[k] as usize;
                    self.b_deg[k] = (dst + 1) as u32;
                    let vw = vol_i * (self.bnbr_w[slot] as f64);
                    self.adami_i[dst] = i as u32;
                    self.adami_wnorm[dst] = vw as f32;
                    self.b_wsum_wet[k] += vw;
                }
            }

            for k in 0..n_wet {
                let ws = self.b_wsum_wet[k];
                let inv = if ws > 1e-12 { (1.0 / ws) as f32 } else { 0.0 };
                let s = self.adami_off[k] as usize;
                let e = self.adami_off[k + 1] as usize;
                for v in &mut self.adami_wnorm[s..e] {
                    *v *= inv;
                }
            }
        } else {
            let n_parts_req = n_chunks.min(n_wet);
            let wets_per_part = n_wet.div_ceil(n_parts_req);
            let actual_parts = n_wet.div_ceil(wets_per_part);
            let chunk_sz = nf.div_ceil(n_chunks);
            let actual_chunks = nf.div_ceil(chunk_sz);

            if self.adami_bins.len() < actual_chunks {
                self.adami_bins.resize_with(actual_chunks, Vec::new);
            }
            for bins in &mut self.adami_bins[..actual_chunks] {
                if bins.len() < actual_parts {
                    bins.resize_with(actual_parts, Vec::new);
                }
                for bvec in &mut bins[..actual_parts] {
                    bvec.clear();
                }
            }

            // Stage 1: parallel per-fluid-chunk volume*weight computation & routing into wet-boundary partitions
            {
                let bnbr_off = &self.bnbr_off;
                let bnbr_jb = &self.bnbr_jb;
                let bnbr_w = &self.bnbr_w;
                let b_wet_map = &self.b_wet_map;
                let p_mass = &self.p_mass;
                let rho = &self.rho;
                self.adami_bins[..actual_chunks].par_iter_mut().enumerate().with_min_len(1).for_each(|(ci, bins)| {
                    let i0 = ci * chunk_sz;
                    let i1 = (i0 + chunk_sz).min(nf);
                    for i in i0..i1 {
                        let s = bnbr_off[i] as usize;
                        let e = bnbr_off[i + 1] as usize;
                        if s == e {
                            continue;
                        }
                        let vol_i = p_mass[i] / rho[i];
                        for slot in s..e {
                            let jb = bnbr_jb[slot] as usize;
                            let k = b_wet_map[jb] as usize;
                            let vw = vol_i * (bnbr_w[slot] as f64);
                            bins[k / wets_per_part].push((k as u32, i as u32, vw));
                        }
                    }
                });
            }

            // Stage 2: parallel deterministic scatter (chunk order 0..actual_chunks) + fused row normalization
            let bins_ref = &self.adami_bins[..actual_chunks];
            let adami_off = &self.adami_off;
            let mut deg_slices: Vec<&mut [u32]> = Vec::with_capacity(actual_parts);
            let mut wsum_slices: Vec<&mut [f64]> = Vec::with_capacity(actual_parts);
            let mut ai_slices: Vec<&mut [u32]> = Vec::with_capacity(actual_parts);
            let mut aw_slices: Vec<&mut [f32]> = Vec::with_capacity(actual_parts);
            let mut rem_deg = &mut self.b_deg[..n_wet];
            let mut rem_wsum = &mut self.b_wsum_wet[..n_wet];
            let mut rem_ai = &mut self.adami_i[..nnz];
            let mut rem_aw = &mut self.adami_wnorm[..nnz];
            for p in 0..actual_parts {
                let k0 = p * wets_per_part;
                let k1 = ((p + 1) * wets_per_part).min(n_wet);
                let (hd, td) = rem_deg.split_at_mut(k1 - k0);
                rem_deg = td;
                deg_slices.push(hd);
                let (hw, tw) = rem_wsum.split_at_mut(k1 - k0);
                rem_wsum = tw;
                wsum_slices.push(hw);
                let span = (adami_off[k1] - adami_off[k0]) as usize;
                let (hai, tai) = rem_ai.split_at_mut(span);
                rem_ai = tai;
                ai_slices.push(hai);
                let (haw, taw) = rem_aw.split_at_mut(span);
                rem_aw = taw;
                aw_slices.push(haw);
            }

            deg_slices
                .into_par_iter()
                .zip(wsum_slices.into_par_iter())
                .zip(ai_slices.into_par_iter())
                .zip(aw_slices.into_par_iter())
                .enumerate()
                .with_min_len(1)
                .for_each(|(p, (((deg_p, wsum_p), ai_p), aw_p))| {
                    let k0 = p * wets_per_part;
                    let k1 = ((p + 1) * wets_per_part).min(n_wet);
                    let off0 = adami_off[k0];
                    for c in 0..actual_chunks {
                        for &(k, i, vw) in &bins_ref[c][p] {
                            let lk = (k as usize) - k0;
                            let dst = (deg_p[lk] - off0) as usize;
                            deg_p[lk] += 1;
                            ai_p[dst] = i;
                            aw_p[dst] = vw as f32;
                            wsum_p[lk] += vw;
                        }
                    }
                    for lk in 0..(k1 - k0) {
                        let ws = wsum_p[lk];
                        let inv = if ws > 1e-12 { (1.0 / ws) as f32 } else { 0.0 };
                        let s = (adami_off[k0 + lk] - off0) as usize;
                        let e = (adami_off[k0 + lk + 1] - off0) as usize;
                        for v in &mut aw_p[s..e] {
                            *v *= inv;
                        }
                    }
                });
        }
    }

    fn compute_summation_density_alpha_normals(&mut self, compute_grad_c: bool) {
        let nf = self.pos.len();
        self.rho.resize(nf, self.rho_ref);
        self.alpha.resize(nf, 0.0);
        if compute_grad_c {
            self.normal_in.resize(nf, [0.0; 3]);
        }

        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let h = self.kern.h;
        let w0 = self.kern.w(0.0);
        let denom_floor = 0.05 * (rho0 / h) * (rho0 / h);
        // Reference kernel-scale mass m_kern = rho0 * (h / 1.3)^d guarantees spectral stability
        // (omega * rho(D^-1 A) < 2) for both locally refined regions and h_ratio > 1.3.
        let dx_kern_ref = h / 1.3;
        let m_kern =
            if self.p.dim3 { rho0 * dx_kern_ref * dx_kern_ref * dx_kern_ref } else { rho0 * dx_kern_ref * dx_kern_ref };
        let b_psi = &self.b_psi;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let fnbr_w = &self.fnbr_w;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_w = &self.bnbr_w;
        let sb_vec = &self.sb_vec;

        let pass1 = |(i, (rho_i, alpha_i)): (usize, (&mut f64, &mut f64))| {
            let mi = p_mass[i];
            let mut max_nbr_m = mi;
            let mut r_sum = mi * w0;
            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;

            // Boundary factor 1.0 * psi (Bender & Koschier 2017 Eq. 6) via precomputed S_b[i]
            let sb = sb_vec[i];
            let mut sx = sb[0];
            let mut sy = sb[1];
            let mut sz = sb[2];

            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                let mj = p_mass[j];
                if mj > max_nbr_m {
                    max_nbr_m = mj;
                }
                r_sum += mj * (fnbr_w[slot] as f64);
                sx += fnbr_mgw_x[slot] as f64;
                sy += fnbr_mgw_y[slot] as f64;
                sz += fnbr_mgw_z[slot] as f64;
            }
            let mi_diag = max_nbr_m.max(m_kern);
            let mut sum_grad2 = 0.0;
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                let mj = p_mass[j];
                let gx = fnbr_mgw_x[slot] as f64;
                let gy = fnbr_mgw_y[slot] as f64;
                let gz = fnbr_mgw_z[slot] as f64;
                let mg2 = gx * gx + gy * gy + gz * gz;
                sum_grad2 += (mi_diag / mj) * mg2;
            }
            for slot in bs..be {
                let jb = bnbr_jb[slot] as usize;
                r_sum += b_psi[jb] * (bnbr_w[slot] as f64);
            }
            let r_safe = r_sum.max(0.05 * rho0);
            *rho_i = r_safe;
            let denom = sx * sx + sy * sy + sz * sz + sum_grad2;
            *alpha_i = r_safe / denom.max(denom_floor);
        };

        if self.use_par_fluid(nf) {
            self.rho
                .par_iter_mut()
                .zip(self.alpha.par_iter_mut())
                .enumerate()
                .with_min_len(self.step_chunk_len)
                .for_each(pass1);
        } else {
            self.rho.iter_mut().zip(self.alpha.iter_mut()).enumerate().for_each(pass1);
        }

        if compute_grad_c {
            self.compute_grad_c_only();
        }
        self.density_dirty = false;
    }

    /// Compute inward volume-weighted color gradient `grad_c_i` [1/m] using constant particle
    /// volumes `m_j / rho0` and `psi_b / rho0` so normals never invert near free surfaces. Near
    /// walls, the Akinci boundary term is capped so `rho_f + s_cap * rho_b <= rho_ref`, preventing
    /// inflated `psi_b` on thin or curved shells from injecting spurious bulk CSF normals while
    /// keeping free-surface normals untouched.
    fn compute_grad_c_only(&mut self) {
        let nf = self.pos.len();
        self.normal_in.resize(nf, [0.0; 3]);
        let inv_rho0 = 1.0 / self.p.rho0;
        let rho_ref = self.rho_ref;
        let w0 = self.kern.w(0.0);
        let p_mass = &self.p_mass;
        let b_psi = &self.b_psi;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_w = &self.fnbr_w;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_w = &self.bnbr_w;
        let sb_vec = &self.sb_vec;

        let work = |(i, n_i): (usize, &mut [f64; 3])| {
            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            let mut gx = 0.0;
            let mut gy = 0.0;
            let mut gz = 0.0;
            if bs < be {
                let mut rho_f = p_mass[i] * w0;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    rho_f += p_mass[j] * (fnbr_w[slot] as f64);
                    gx += fnbr_mgw_x[slot] as f64;
                    gy += fnbr_mgw_y[slot] as f64;
                    gz += fnbr_mgw_z[slot] as f64;
                }
                let mut rho_b = 0.0;
                for slot in bs..be {
                    let jb = bnbr_jb[slot] as usize;
                    rho_b += b_psi[jb] * (bnbr_w[slot] as f64);
                }
                let s_cap = if rho_b > 1e-12 { ((rho_ref - rho_f).max(0.0) / rho_b).clamp(0.0, 1.0) } else { 0.0 };
                let sb = sb_vec[i];
                gx += s_cap * sb[0];
                gy += s_cap * sb[1];
                gz += s_cap * sb[2];
            } else {
                for slot in fs..fe {
                    gx += fnbr_mgw_x[slot] as f64;
                    gy += fnbr_mgw_y[slot] as f64;
                    gz += fnbr_mgw_z[slot] as f64;
                }
            }
            *n_i = [gx * inv_rho0, gy * inv_rho0, gz * inv_rho0];
        };

        if self.use_par_fluid(nf) {
            self.normal_in.par_iter_mut().enumerate().with_min_len(self.step_chunk_len).for_each(work);
        } else {
            self.normal_in.iter_mut().enumerate().for_each(work);
        }
    }

    /// Lazily compute per-particle free-surface / splash indicator in `[0, 1]` right before export.
    pub fn refresh_splash(&mut self) {
        let nf = self.pos.len();
        self.splash.resize(nf, 0.0);
        if nf == 0 {
            return;
        }
        let n_threads = self.compute_step_threads();
        if self.fluid_grid_dirty {
            self.fluid_grid.build_with_threads(&self.pos, self.kern.r_sup, self.p.dim3, n_threads);
            self.fluid_grid_dirty = false;
        }
        let pos = &self.pos;
        let p_mass = &self.p_mass;
        let b_pos = &self.b_pos;
        let b_psi = &self.b_psi;
        let n_static = self.n_static_b;
        let fgrid = &self.fluid_grid;
        let sbgrid = &self.static_b_grid;
        let dbgrid = &self.dyn_b_grid;
        let kern = &self.kern;
        let r_sup = kern.r_sup;
        let r_sup2 = kern.r_sup2;
        let w0 = kern.w(0.0);
        let rho0 = self.p.rho0;
        let inv_rho0 = 1.0 / rho0;
        let rho_ref = self.rho_ref;
        let has_sb = !sbgrid.is_empty();
        let has_db = !dbgrid.is_empty();

        let compute_one = |(i, sp_out): (usize, &mut f64)| {
            let q = pos[i];
            let mut r_sum = p_mass[i] * w0;
            let mut gc = [0.0f64; 3];
            fgrid.for_each_neighbor(pos, q, r_sup2, |j, rv, r2| {
                if j != i && r2 > 1e-24 {
                    let r = r2.sqrt();
                    let (w, gf) = kern.w_and_grad_factor(r);
                    let mj = p_mass[j];
                    r_sum += mj * w;
                    let c = mj * inv_rho0 * gf;
                    gc[0] += c * rv[0];
                    gc[1] += c * rv[1];
                    gc[2] += c * rv[2];
                }
            });
            if has_sb {
                sbgrid.for_each_neighbor(b_pos, q, r_sup2, |jb, rv, r2| {
                    if r2 > 1e-24 {
                        let r = r2.sqrt();
                        let (w, gf) = kern.w_and_grad_factor(r);
                        let psi = b_psi[jb];
                        r_sum += psi * w;
                        let c = psi * inv_rho0 * gf;
                        gc[0] += c * rv[0];
                        gc[1] += c * rv[1];
                        gc[2] += c * rv[2];
                    }
                });
            }
            if has_db {
                dbgrid.for_each_neighbor(&b_pos[n_static..], q, r_sup2, |jb_rel, rv, r2| {
                    if r2 > 1e-24 {
                        let r = r2.sqrt();
                        let (w, gf) = kern.w_and_grad_factor(r);
                        let psi = b_psi[n_static + jb_rel];
                        r_sum += psi * w;
                        let c = psi * inv_rho0 * gf;
                        gc[0] += c * rv[0];
                        gc[1] += c * rv[1];
                        gc[2] += c * rv[2];
                    }
                });
            }
            let r_safe = r_sum.max(0.05 * rho0);
            let n_mag = r_sup * dot3(gc, gc).sqrt();
            let def = ((rho_ref - r_safe) / rho_ref).clamp(0.0, 1.0);
            let norm_ind = ((n_mag - 0.55) / 0.55).clamp(0.0, 1.0);
            let def_ind = ((def - 0.30) / 0.45).clamp(0.0, 1.0);
            *sp_out = norm_ind.max(def_ind);
        };

        if n_threads > 1 {
            let chunk_len = Self::compute_chunk_len(nf, n_threads);
            let splash = &mut self.splash;
            crate::exec::run_with_threads(n_threads, || {
                splash.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(compute_one);
            });
        } else {
            self.splash.iter_mut().enumerate().for_each(compute_one);
        }
    }

    fn compute_adami_boundary_velocity(&mut self) {
        let nb = self.b_pos.len();
        if nb == 0 {
            return;
        }
        self.b_vel_extrap.resize(nb, [0.0; 3]);
        self.b_vel_extrap.copy_from_slice(&self.b_vel);
        let n_wet = self.wet_b_list.len();
        if n_wet == 0 {
            return;
        }
        self.wet_bvel_scratch.resize(n_wet, [0.0; 3]);
        let max_rel = self.c0_eff.max(20.0);
        let vel = &self.vel;
        let b_vel = &self.b_vel;
        let wet_b_list = &self.wet_b_list;
        let adami_off = &self.adami_off;
        let adami_i = &self.adami_i;
        let adami_wnorm = &self.adami_wnorm;

        let work = |(k, out): (usize, &mut [f64; 3])| {
            let jb = wet_b_list[k] as usize;
            let vb = b_vel[jb];
            let s = adami_off[k] as usize;
            let e = adami_off[k + 1] as usize;
            let mut vx = 0.0;
            let mut vy = 0.0;
            let mut vz = 0.0;
            for slot in s..e {
                let wn = adami_wnorm[slot] as f64;
                let vi = vel[adami_i[slot] as usize];
                vx += wn * vi[0];
                vy += wn * vi[1];
                vz += wn * vi[2];
            }
            let mut rel = [vb[0] - vx, vb[1] - vy, vb[2] - vz];
            let rmag = dot3(rel, rel).sqrt();
            if rmag > max_rel {
                let sc = max_rel / rmag;
                rel = [rel[0] * sc, rel[1] * sc, rel[2] * sc];
            }
            *out = [vb[0] + rel[0], vb[1] + rel[1], vb[2] + rel[2]];
        };

        if self.use_par_wet(n_wet) {
            let chunk_len = Self::compute_chunk_len(n_wet, self.step_threads);
            self.wet_bvel_scratch.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(work);
        } else {
            self.wet_bvel_scratch.iter_mut().enumerate().for_each(work);
        }
        for (k, &jb) in self.wet_b_list.iter().enumerate() {
            self.b_vel_extrap[jb as usize] = self.wet_bvel_scratch[k];
        }
    }

    fn compute_carreau_yasuda_viscosity(&mut self) {
        let RheologyMode::CarreauYasuda { nu0, nu_inf, lambda, n, a } = self.p.rheology else {
            return;
        };
        let nf = self.pos.len();
        self.nu_eff.resize(nf, self.p.nu);
        let pos = &self.pos;
        let vel = &self.vel;
        let rho = &self.rho;
        let rho0 = self.p.rho0;
        let inv_rho0 = 1.0 / rho0;
        let b_pos = &self.b_pos;
        let b_vel_extrap = &self.b_vel_extrap;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_pgw_x = &self.bnbr_pgw_x;
        let bnbr_pgw_y = &self.bnbr_pgw_y;
        let bnbr_pgw_z = &self.bnbr_pgw_z;
        let a_safe = a.max(1e-6);
        let dim3 = self.p.dim3;

        let work = |(i, nu_out): (usize, &mut f64)| {
            let pi = pos[i];
            let vi = vel[i];
            let mut l_raw = [[0.0f64; 3]; 3];
            let mut m_cor = [[0.0f64; 3]; 3];

            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                let inv_rj = 1.0 / rho[j];
                let gwx = (fnbr_mgw_x[slot] as f64) * inv_rj;
                let gwy = (fnbr_mgw_y[slot] as f64) * inv_rj;
                let gwz = (fnbr_mgw_z[slot] as f64) * inv_rj;
                let vj = vel[j];
                let pj = pos[j];
                let dv = [vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]];
                let dx_ji = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                for r in 0..3 {
                    l_raw[r][0] += dv[r] * gwx;
                    l_raw[r][1] += dv[r] * gwy;
                    l_raw[r][2] += dv[r] * gwz;
                }
                for k in 0..3 {
                    m_cor[k][0] += dx_ji[k] * gwx;
                    m_cor[k][1] += dx_ji[k] * gwy;
                    m_cor[k][2] += dx_ji[k] * gwz;
                }
            }

            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            for slot in bs..be {
                let jb = bnbr_jb[slot] as usize;
                let gwx = (bnbr_pgw_x[slot] as f64) * inv_rho0;
                let gwy = (bnbr_pgw_y[slot] as f64) * inv_rho0;
                let gwz = (bnbr_pgw_z[slot] as f64) * inv_rho0;
                let vb = b_vel_extrap[jb];
                let pb = b_pos[jb];
                let dv = [vb[0] - vi[0], vb[1] - vi[1], vb[2] - vi[2]];
                let dx_bi = [pb[0] - pi[0], pb[1] - pi[1], pb[2] - pi[2]];
                for r in 0..3 {
                    l_raw[r][0] += dv[r] * gwx;
                    l_raw[r][1] += dv[r] * gwy;
                    l_raw[r][2] += dv[r] * gwz;
                }
                for k in 0..3 {
                    m_cor[k][0] += dx_bi[k] * gwx;
                    m_cor[k][1] += dx_bi[k] * gwy;
                    m_cor[k][2] += dx_bi[k] * gwz;
                }
            }

            // Bonet & Lok (1999) kernel gradient renormalization: grad v = L_raw * M^{-1}
            let l_cor = if dim3 {
                if let Some(inv_m) = invert_3x3_sym(m_cor) {
                    let mut out = [[0.0f64; 3]; 3];
                    for r in 0..3 {
                        for c in 0..3 {
                            out[r][c] =
                                l_raw[r][0] * inv_m[0][c] + l_raw[r][1] * inv_m[1][c] + l_raw[r][2] * inv_m[2][c];
                        }
                    }
                    out
                } else {
                    l_raw
                }
            } else if let Some(inv_m) = invert_2x2_spd(m_cor[0][0], m_cor[0][1], m_cor[1][1]) {
                let mut out = [[0.0f64; 3]; 3];
                for r in 0..2 {
                    for c in 0..2 {
                        out[r][c] = l_raw[r][0] * inv_m[0][c] + l_raw[r][1] * inv_m[1][c];
                    }
                }
                out
            } else {
                l_raw
            };

            let mut dd = 0.0;
            let d_axes = if dim3 { 3 } else { 2 };
            for r in 0..d_axes {
                for c in 0..d_axes {
                    let d = 0.5 * (l_cor[r][c] + l_cor[c][r]);
                    dd += d * d;
                }
            }
            let gamma_dot = (2.0 * dd).sqrt();
            let factor = (1.0 + (lambda * gamma_dot).powf(a_safe)).powf((n - 1.0) / a_safe);
            *nu_out = (nu_inf + (nu0 - nu_inf) * factor).clamp(1e-9, 1e3);
        };

        if self.use_par_fluid(nf) {
            self.nu_eff.par_iter_mut().enumerate().with_min_len(self.step_chunk_len).for_each(work);
        } else {
            self.nu_eff.iter_mut().enumerate().for_each(work);
        }
    }

    /// Continuum Surface Force (CSF, Brackbill et al. 1992) acceleration with two-pass
    /// Shepard-smoothed inward normals, Bonet & Lok (1999) renormalized curvature
    /// `kappa = -tr(L . grad n)`, and one-pass gradient-weighted curvature smoothing:
    ///
    ///   a_csf,i = (2 * sigma / rho0) * kappa_i * |grad c_i| * n_i   [m/s^2]
    ///
    /// where `grad c_i` [1/m] is the inward volume-weighted color gradient (wall-capped by
    /// `compute_grad_c_only`). Because the single-phase free surface only spans the liquid
    /// half-space (`c` drops from 1 in the bulk to 0.5 at the surface, so
    /// `int_liquid |grad c| dn = 1/2`), the exact factor `2 * sigma` recovers the
    /// Young-Laplace jump `(d - 1) * sigma / R` in both 2D and 3D without tangential tensile
    /// pairing instability.
    fn prepare_csf_forces(&mut self) {
        let sigma = self.p.surface_tension;
        let nf = self.pos.len();
        if sigma <= 0.0 || nf == 0 {
            return;
        }
        if self.normal_in.len() < nf {
            self.compute_grad_c_only();
        }
        self.csf_gc_s.resize(nf, [0.0; 3]);
        self.csf_gc_tmp.resize(nf, [0.0; 3]);
        self.csf_n.resize(nf, [0.0; 3]);
        self.csf_valid.resize(nf, 0);
        self.csf_kap.resize(nf, 0.0);
        self.csf_kap_s.resize(nf, 0.0);
        self.csf_acc.resize(nf, [0.0; 3]);

        let use_par = self.use_par_fluid(nf);
        let chunk_len = self.step_chunk_len;
        let dim3 = self.p.dim3;
        let h = self.kern.h;
        let w0 = self.kern.w(0.0);
        let inv_rho0 = 1.0 / self.p.rho0;
        let n_thresh2 = (0.03 / h) * (0.03 / h);
        let gc_apply_thresh2 = (0.01 / h) * (0.01 / h);
        let kap_max = if dim3 { 2.0 / h } else { 1.5 / h };

        self.csf_gc_s.copy_from_slice(&self.normal_in[..nf]);

        // Two volume-weighted Shepard smoothing passes suppress discrete staircase normal noise.
        let p_mass = &self.p_mass;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_w = &self.fnbr_w;
        for _ in 0..2 {
            let src = &self.csf_gc_s;
            let smooth_work = |(i, out): (usize, &mut [f64; 3])| {
                let wi = p_mass[i] * w0;
                let mut sx = src[i][0] * wi;
                let mut sy = src[i][1] * wi;
                let mut sz = if dim3 { src[i][2] * wi } else { 0.0 };
                let mut ws = wi;
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    let wj = p_mass[j] * (fnbr_w[slot] as f64);
                    sx += src[j][0] * wj;
                    sy += src[j][1] * wj;
                    if dim3 {
                        sz += src[j][2] * wj;
                    }
                    ws += wj;
                }
                if ws > 1e-30 {
                    let inv_ws = 1.0 / ws;
                    *out = [sx * inv_ws, sy * inv_ws, if dim3 { sz * inv_ws } else { 0.0 }];
                } else {
                    *out = [0.0; 3];
                }
            };
            if use_par {
                self.csf_gc_tmp.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(smooth_work);
            } else {
                self.csf_gc_tmp.iter_mut().enumerate().for_each(smooth_work);
            }
            std::mem::swap(&mut self.csf_gc_s, &mut self.csf_gc_tmp);
        }

        // Normalize smoothed inward interface normals on particles with non-trivial color gradient.
        {
            let gc_s = &self.csf_gc_s;
            let norm_work = |(i, (n_out, v_out)): (usize, (&mut [f64; 3], &mut u8))| {
                let g = gc_s[i];
                let gz = if dim3 { g[2] } else { 0.0 };
                let gn2 = g[0] * g[0] + g[1] * g[1] + gz * gz;
                if gn2 > n_thresh2 {
                    let inv = 1.0 / gn2.sqrt();
                    *n_out = [g[0] * inv, g[1] * inv, gz * inv];
                    *v_out = 1;
                } else {
                    *n_out = [0.0; 3];
                    *v_out = 0;
                }
            };
            if use_par {
                self.csf_n
                    .par_iter_mut()
                    .zip(self.csf_valid.par_iter_mut())
                    .enumerate()
                    .with_min_len(chunk_len)
                    .for_each(norm_work);
            } else {
                self.csf_n.iter_mut().zip(self.csf_valid.iter_mut()).enumerate().for_each(norm_work);
            }
        }

        // Bonet & Lok (1999) renormalized normal divergence:
        //   G = sum_j (n_j - n_i) (x) (V_j grad_i W_ij),
        //   M = sum_j (x_j - x_i) (x) (V_j grad_i W_ij),
        //   kappa_i = -div(n_i) = -tr(G M^-1) = -sum_{a,b} G_ab (M^-1)_ba.
        {
            let pos = &self.pos;
            let csf_n = &self.csf_n;
            let csf_valid = &self.csf_valid;
            let fnbr_mgw_x = &self.fnbr_mgw_x;
            let fnbr_mgw_y = &self.fnbr_mgw_y;
            let fnbr_mgw_z = &self.fnbr_mgw_z;
            let kap_work = |(i, k_out): (usize, &mut f64)| {
                if csf_valid[i] == 0 {
                    *k_out = 0.0;
                    return;
                }
                let pi = pos[i];
                let ni = csf_n[i];
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                if dim3 {
                    let mut m_cor = [[0.0f64; 3]; 3];
                    let mut g_n = [[0.0f64; 3]; 3];
                    for slot in fs..fe {
                        let j = fnbr_j[slot] as usize;
                        if csf_valid[j] == 0 {
                            continue;
                        }
                        let pj = pos[j];
                        let nj = csf_n[j];
                        let gw = [
                            (fnbr_mgw_x[slot] as f64) * inv_rho0,
                            (fnbr_mgw_y[slot] as f64) * inv_rho0,
                            (fnbr_mgw_z[slot] as f64) * inv_rho0,
                        ];
                        let xji = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                        let dn = [nj[0] - ni[0], nj[1] - ni[1], nj[2] - ni[2]];
                        for a in 0..3 {
                            for b in 0..3 {
                                m_cor[a][b] += xji[a] * gw[b];
                                g_n[a][b] += dn[a] * gw[b];
                            }
                        }
                    }
                    if let Some(inv_m) = invert_3x3_gen(m_cor) {
                        let mut div_n = 0.0;
                        for a in 0..3 {
                            for b in 0..3 {
                                div_n += g_n[a][b] * inv_m[b][a];
                            }
                        }
                        *k_out = (-div_n).clamp(-kap_max, kap_max);
                    } else {
                        *k_out = 0.0;
                    }
                } else {
                    let mut m_cor = [[0.0f64; 2]; 2];
                    let mut g_n = [[0.0f64; 2]; 2];
                    for slot in fs..fe {
                        let j = fnbr_j[slot] as usize;
                        if csf_valid[j] == 0 {
                            continue;
                        }
                        let pj = pos[j];
                        let nj = csf_n[j];
                        let gwx = (fnbr_mgw_x[slot] as f64) * inv_rho0;
                        let gwy = (fnbr_mgw_y[slot] as f64) * inv_rho0;
                        let xji0 = pj[0] - pi[0];
                        let xji1 = pj[1] - pi[1];
                        let dn0 = nj[0] - ni[0];
                        let dn1 = nj[1] - ni[1];
                        m_cor[0][0] += xji0 * gwx;
                        m_cor[0][1] += xji0 * gwy;
                        m_cor[1][0] += xji1 * gwx;
                        m_cor[1][1] += xji1 * gwy;
                        g_n[0][0] += dn0 * gwx;
                        g_n[0][1] += dn0 * gwy;
                        g_n[1][0] += dn1 * gwx;
                        g_n[1][1] += dn1 * gwy;
                    }
                    if let Some(inv_m) = invert_2x2_gen(m_cor) {
                        let div_n = g_n[0][0] * inv_m[0][0]
                            + g_n[0][1] * inv_m[1][0]
                            + g_n[1][0] * inv_m[0][1]
                            + g_n[1][1] * inv_m[1][1];
                        *k_out = (-div_n).clamp(-kap_max, kap_max);
                    } else {
                        *k_out = 0.0;
                    }
                }
            };
            if use_par {
                self.csf_kap.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(kap_work);
            } else {
                self.csf_kap.iter_mut().enumerate().for_each(kap_work);
            }
        }

        // One |grad c|-weighted Shepard pass suppresses local curvature oscillations across the shell.
        {
            let normal_in = &self.normal_in;
            let csf_valid = &self.csf_valid;
            let csf_kap = &self.csf_kap;
            let ks_work = |(i, ks_out): (usize, &mut f64)| {
                if csf_valid[i] == 0 {
                    *ks_out = 0.0;
                    return;
                }
                let gi = normal_in[i];
                let gm_i = dot3(gi, gi).sqrt();
                let wi = gm_i * p_mass[i] * w0;
                let mut acc_k = csf_kap[i] * wi;
                let mut ws = wi;
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    if csf_valid[j] != 0 {
                        let gj = normal_in[j];
                        let wj = dot3(gj, gj).sqrt() * p_mass[j] * (fnbr_w[slot] as f64);
                        acc_k += csf_kap[j] * wj;
                        ws += wj;
                    }
                }
                *ks_out = if ws > 1e-30 { acc_k / ws } else { csf_kap[i] };
            };
            if use_par {
                self.csf_kap_s.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(ks_work);
            } else {
                self.csf_kap_s.iter_mut().enumerate().for_each(ks_work);
            }
        }

        // Assemble CSF acceleration a_csf,i = (2 * sigma / rho0) * kappa_i * |grad c_i| * n_i.
        {
            let normal_in = &self.normal_in;
            let csf_valid = &self.csf_valid;
            let csf_n = &self.csf_n;
            let csf_kap_s = &self.csf_kap_s;
            let c_st = 2.0 * sigma * inv_rho0;
            let acc_work = |(i, a_out): (usize, &mut [f64; 3])| {
                if csf_valid[i] == 0 {
                    *a_out = [0.0; 3];
                    return;
                }
                let gc = normal_in[i];
                let gn2 = gc[0] * gc[0] + gc[1] * gc[1] + if dim3 { gc[2] * gc[2] } else { 0.0 };
                if gn2 > gc_apply_thresh2 {
                    let fac = c_st * csf_kap_s[i] * gn2.sqrt();
                    let n = csf_n[i];
                    *a_out = [fac * n[0], fac * n[1], if dim3 { fac * n[2] } else { 0.0 }];
                } else {
                    *a_out = [0.0; 3];
                }
            };
            if use_par {
                self.csf_acc.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(acc_work);
            } else {
                self.csf_acc.iter_mut().enumerate().for_each(acc_work);
            }
        }
    }

    fn compute_non_pressure_forces(&mut self) {
        let nf = self.pos.len();
        self.acc_np.resize(nf, [0.0; 3]);
        self.compute_adami_boundary_velocity();
        self.compute_carreau_yasuda_viscosity();
        if self.p.surface_tension > 0.0 {
            self.prepare_csf_forces();
        }

        let nbodies = self.bodies.len();
        self.step_ft_buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
        self.step_ft_buf.fill(([0.0; 3], [0.0; 3]));

        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let h = self.kern.h;
        let r_sup = self.kern.r_sup;
        let eta2 = 0.01 * h * h;
        let g = self.p.gravity;
        let thermal_buoy = self.p.thermal && self.p.buoyancy && self.p.beta_th != 0.0;
        let beta_th = self.p.beta_th;
        let t0 = self.p.t0;
        let alpha_av = self.p.alpha_visc;
        let is_dfsph = self.p.solver == SolverMode::Dfsph;
        let c0 = self.c0_eff;
        let sigma = self.p.surface_tension;
        let cos_theta = (self.p.contact_angle_deg.to_radians()).cos();
        let st_base = sigma / (rho0 * r_sup * r_sup);
        let is_newtonian = matches!(self.p.rheology, RheologyMode::Newtonian);
        let nu_const = self.p.nu;

        let pos = &self.pos;
        let vel = &self.vel;
        let rho = &self.rho;
        let temp = &self.temp;
        let nu_eff = &self.nu_eff;
        let csf_acc = &self.csf_acc;
        let b_pos = &self.b_pos;
        let b_psi = &self.b_psi;
        let b_vel_extrap = &self.b_vel_extrap;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let kern = &self.kern;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let fnbr_m_visc = &self.fnbr_m_visc;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_m_visc = &self.bnbr_m_visc;

        let calc_i = |i: usize, loc_ft: Option<&mut [([f64; 3], [f64; 3])]>| -> [f64; 3] {
            let mut ax = g[0];
            let mut ay = g[1];
            let mut az = g[2];
            if thermal_buoy {
                let fac = -beta_th * (temp[i] - t0);
                ax += fac * g[0];
                ay += fac * g[1];
                az += fac * g[2];
            }
            if sigma > 0.0 {
                let a_st = csf_acc[i];
                ax += a_st[0];
                ay += a_st[1];
                az += a_st[2];
            }

            let mi = p_mass[i];
            let pi = pos[i];
            let vi = vel[i];
            let ri = rho[i];
            let nui = if is_newtonian { nu_const } else { nu_eff[i] };
            let mui = ri * nui;

            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                let rj = rho[j];
                let nuj = if is_newtonian { nu_const } else { nu_eff[j] };
                let muj = rj * nuj;
                let vj = vel[j];
                let dv = [vi[0] - vj[0], vi[1] - vj[1], vi[2] - vj[2]];

                // Morris / Cleary laminar viscosity
                let mu_sum = mui + muj;
                if mu_sum > 1e-24 {
                    let vfac = ((fnbr_m_visc[slot] as f64) / (ri * rj)) * (4.0 * mui * muj / mu_sum);
                    ax += vfac * dv[0];
                    ay += vfac * dv[1];
                    az += vfac * dv[2];
                }

                // Monaghan artificial viscosity (velocity-scaled in DFSPH, c0-scaled in WCSPH)
                if alpha_av > 0.0 {
                    let pj = pos[j];
                    let rv = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                    let vr = dot3(dv, rv);
                    if vr < 0.0 {
                        let r2 = dot3(rv, rv);
                        let c_sig = if is_dfsph { dot3(dv, dv).sqrt() } else { c0 };
                        let mu_ij = h * vr / (r2 + eta2);
                        let pi_ij = -alpha_av * c_sig * mu_ij / (0.5 * (ri + rj));
                        ax -= pi_ij * (fnbr_mgw_x[slot] as f64);
                        ay -= pi_ij * (fnbr_mgw_y[slot] as f64);
                        az -= pi_ij * (fnbr_mgw_z[slot] as f64);
                    }
                }
            }

            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            if let Some(ft_arr) = loc_ft {
                for slot in bs..be {
                    let jb = bnbr_jb[slot] as usize;
                    let psi = b_psi[jb];
                    let vb = b_vel_extrap[jb];
                    let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                    let vfac = ((bnbr_m_visc[slot] as f64) / (ri * rho0)) * (2.0 * mui);
                    let mut abx = vfac * dv[0];
                    let mut aby = vfac * dv[1];
                    let mut abz = vfac * dv[2];

                    let b_idx = b_body[jb] as usize;
                    if sigma > 0.0 && cos_theta.abs() > 1e-6 {
                        let adh_scale = bodies.get(b_idx).map_or(1.0, |b| b.adhesion);
                        if adh_scale > 0.0 {
                            let xb = b_pos[jb];
                            let rv = [pi[0] - xb[0], pi[1] - xb[1], pi[2] - xb[2]];
                            let r = dot3(rv, rv).sqrt();
                            let a_val = kern.adhesion(r);
                            if a_val > 0.0 && r > 1e-12 {
                                let beta = adh_scale * cos_theta;
                                let f_adh = -beta * st_base * (psi / rho0) * a_val / r;
                                abx += f_adh * rv[0];
                                aby += f_adh * rv[1];
                                abz += f_adh * rv[2];
                            }
                        }
                    }

                    ax += abx;
                    ay += aby;
                    az += abz;

                    if b_idx < nbodies {
                        let f_b = [-mi * abx, -mi * aby, -mi * abz];
                        accumulate_ft(ft_arr, b_idx, f_b, b_pos[jb], bodies[b_idx].pos);
                    }
                }
            } else {
                for slot in bs..be {
                    let jb = bnbr_jb[slot] as usize;
                    let vb = b_vel_extrap[jb];
                    let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                    let vfac = ((bnbr_m_visc[slot] as f64) / (ri * rho0)) * (2.0 * mui);
                    ax += vfac * dv[0];
                    ay += vfac * dv[1];
                    az += vfac * dv[2];
                    if sigma > 0.0 && cos_theta.abs() > 1e-6 {
                        let xb = b_pos[jb];
                        let rv = [pi[0] - xb[0], pi[1] - xb[1], pi[2] - xb[2]];
                        let r = dot3(rv, rv).sqrt();
                        let a_val = kern.adhesion(r);
                        if a_val > 0.0 && r > 1e-12 {
                            let f_adh = -cos_theta * st_base * (b_psi[jb] / rho0) * a_val / r;
                            ax += f_adh * rv[0];
                            ay += f_adh * rv[1];
                            az += f_adh * rv[2];
                        }
                    }
                }
            }
            [ax, ay, az]
        };

        let use_par = self.use_par_fluid(nf);
        let step_chunk_len = self.step_chunk_len;
        let step_threads = self.step_threads;
        if nbodies == 0 {
            if use_par {
                self.acc_np
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(step_chunk_len)
                    .for_each(|(i, a)| *a = calc_i(i, None));
            } else {
                self.acc_np.iter_mut().enumerate().for_each(|(i, a)| *a = calc_i(i, None));
            }
        } else if use_par {
            let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
            let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
            self.ft_chunks.resize_with(n_blocks, Vec::new);
            for buf in &mut self.ft_chunks[..n_blocks] {
                buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
                buf.fill(([0.0; 3], [0.0; 3]));
            }
            self.acc_np
                .par_chunks_mut(DET_REDUCE_BLOCK)
                .zip(self.ft_chunks[..n_blocks].par_iter_mut())
                .enumerate()
                .with_min_len(block_min_len)
                .for_each(|(b_idx, (acc_c, loc_ft))| {
                    let base = b_idx * DET_REDUCE_BLOCK;
                    for (local_i, acc_i) in acc_c.iter_mut().enumerate() {
                        *acc_i = calc_i(base + local_i, Some(loc_ft.as_mut_slice()));
                    }
                });
            for loc_ft in &self.ft_chunks[..n_blocks] {
                for k in 0..nbodies {
                    for c in 0..3 {
                        self.step_ft_buf[k].0[c] += loc_ft[k].0[c];
                        self.step_ft_buf[k].1[c] += loc_ft[k].1[c];
                    }
                }
            }
        } else {
            let block_ft = &mut self.ft_block_scratch;
            block_ft.resize(nbodies, ([0.0; 3], [0.0; 3]));
            let step_ft = &mut self.step_ft_buf;
            for (b_idx, acc_c) in self.acc_np.chunks_mut(DET_REDUCE_BLOCK).enumerate() {
                block_ft.fill(([0.0; 3], [0.0; 3]));
                let base = b_idx * DET_REDUCE_BLOCK;
                for (local_i, acc_i) in acc_c.iter_mut().enumerate() {
                    *acc_i = calc_i(base + local_i, Some(block_ft.as_mut_slice()));
                }
                for k in 0..nbodies {
                    for c in 0..3 {
                        step_ft[k].0[c] += block_ft[k].0[c];
                        step_ft[k].1[c] += block_ft[k].1[c];
                    }
                }
            }
        }
    }

    fn adami_mirror_kappa(&mut self, k_field: &[f64]) {
        let nb = self.b_pos.len();
        if nb == 0 {
            return;
        }
        self.b_kappa.resize(nb, 0.0);
        let n_wet = self.wet_b_list.len();
        if n_wet == 0 {
            return;
        }
        let use_par = self.use_par_wet(n_wet);
        let chunk_len = Self::compute_chunk_len(n_wet, self.step_threads);
        self.wet_bk_scratch.resize(n_wet, 0.0);
        let adami_off = &self.adami_off;
        let adami_i = &self.adami_i;
        let adami_wnorm = &self.adami_wnorm;

        let work = |(k, out): (usize, &mut f64)| {
            let s = adami_off[k] as usize;
            let e = adami_off[k + 1] as usize;
            let mut acc = 0.0f64;
            for slot in s..e {
                acc += (adami_wnorm[slot] as f64) * k_field[adami_i[slot] as usize];
            }
            *out = acc;
        };

        if use_par {
            self.wet_bk_scratch.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(work);
        } else {
            self.wet_bk_scratch.iter_mut().enumerate().for_each(work);
        }
        for (k, &jb) in self.wet_b_list.iter().enumerate() {
            self.b_kappa[jb as usize] = self.wet_bk_scratch[k];
        }
    }

    /// Total-pressure Adami (2012, *J. Comput. Phys.* 231:7057) mirroring for DFSPH constant-density
    /// solve including Boussinesq effective gravity `g_eff,i = g (1 - beta (T_i - T0))` and rigid-body
    /// boundary acceleration `a_b = a_lin + alpha x r_b + omega x (omega x r_b)` (applied only on
    /// compressed/pressurized fluid particles so free-falling surfaces do not experience pre-contact
    /// repulsion).
    fn adami_mirror_dfsph_hyd(&mut self, k_field: &[f64], rho_star: &[f64]) {
        let nb = self.b_pos.len();
        if nb == 0 {
            return;
        }
        self.b_kappa.resize(nb, 0.0);
        let n_wet = self.wet_b_list.len();
        if n_wet == 0 {
            return;
        }
        let use_par = self.use_par_wet(n_wet);
        let chunk_len = Self::compute_chunk_len(n_wet, self.step_threads);
        self.wet_bk_scratch.resize(n_wet, 0.0);
        let hyd_scale = (self.rho_ref / self.p.rho0) / self.grad_lat;
        let g = self.p.gravity;
        let thermal_buoy = self.p.thermal && self.p.buoyancy && self.p.beta_th != 0.0;
        let beta_th = self.p.beta_th;
        let t0 = self.p.t0;
        let dim3 = self.p.dim3;
        let rho_tgt = self.rho_ref;
        let pos = &self.pos;
        let temp = &self.temp;
        let b_pos = &self.b_pos;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let body_acc_lin = &self.body_acc_lin;
        let body_alpha_ang = &self.body_alpha_ang;
        let wet_b_list = &self.wet_b_list;
        let adami_off = &self.adami_off;
        let adami_i = &self.adami_i;
        let adami_wnorm = &self.adami_wnorm;

        let work = |(k, out): (usize, &mut f64)| {
            let jb = wet_b_list[k] as usize;
            let bp = b_pos[jb];
            let a_b = body_point_accel(b_body[jb] as usize, bp, bodies, body_acc_lin, body_alpha_ang, dim3);
            let s = adami_off[k] as usize;
            let e = adami_off[k + 1] as usize;
            let mut acc = 0.0f64;
            for slot in s..e {
                let i = adami_i[slot] as usize;
                let ki = k_field[i];
                let hyd = if ki > 0.0 || rho_star[i] > rho_tgt {
                    let fp = pos[i];
                    let fac = if thermal_buoy { 1.0 - beta_th * (temp[i] - t0) } else { 1.0 };
                    hyd_scale
                        * ((fac * g[0] - a_b[0]) * (bp[0] - fp[0])
                            + (fac * g[1] - a_b[1]) * (bp[1] - fp[1])
                            + (fac * g[2] - a_b[2]) * (bp[2] - fp[2]))
                } else {
                    0.0
                };
                acc += (adami_wnorm[slot] as f64) * (ki + hyd);
            }
            *out = acc.max(0.0);
        };

        if use_par {
            self.wet_bk_scratch.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(work);
        } else {
            self.wet_bk_scratch.iter_mut().enumerate().for_each(work);
        }
        for (k, &jb) in self.wet_b_list.iter().enumerate() {
            self.b_kappa[jb as usize] = self.wet_bk_scratch[k];
        }
    }

    /// Copies `self.vel` into contiguous SoA buffers `vel_x/y/z` before DFSPH inner loops.
    fn sync_vel_to_soa(&mut self) {
        let nf = self.vel.len();
        self.vel_x.resize(nf, 0.0);
        self.vel_y.resize(nf, 0.0);
        self.vel_z.resize(nf, 0.0);
        for i in 0..nf {
            let v = self.vel[i];
            self.vel_x[i] = v[0];
            self.vel_y[i] = v[1];
            self.vel_z[i] = v[2];
        }
    }

    /// Writes updated SoA `vel_x/y/z` back into `self.vel` after DFSPH inner loops converge.
    fn sync_soa_to_vel(&mut self) {
        let nf = self.vel.len();
        for i in 0..nf {
            self.vel[i] = [self.vel_x[i], self.vel_y[i], self.vel_z[i]];
        }
    }

    /// Velocity update using pre-scaled boundary values `self.b_dk_over_rho0[jb] = dk_bndry[jb] / rho0`
    /// populated for all wet boundary particles in `self.wet_b_list`, operating directly on SoA
    /// `vel_x/y/z` and SoA CSR gradients `fnbr_mgw_x/y/z` / `bnbr_pgw_x/y/z` for auto-vectorization.
    fn apply_kappa_velocity_update_scaled_soa(&mut self, dk_fluid: &[f64], dt: f64) {
        let nf = self.pos.len();
        let use_par = self.use_par_fluid(nf);
        let step_chunk_len = self.step_chunk_len;
        self.dk_over_rho.resize(nf, 0.0);
        if self.use_par_simple(nf) {
            let rho = &self.rho;
            self.dk_over_rho
                .par_iter_mut()
                .zip(dk_fluid.par_iter().zip(rho.par_iter()))
                .with_min_len(step_chunk_len)
                .for_each(|(dst, (&dk, &r))| *dst = dk / r);
        } else {
            for i in 0..nf {
                self.dk_over_rho[i] = dk_fluid[i] / self.rho[i];
            }
        }

        let dk_or = &self.dk_over_rho;
        let b_dk_or0 = &self.b_dk_over_rho0;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_pgw_x = &self.bnbr_pgw_x;
        let bnbr_pgw_y = &self.bnbr_pgw_y;
        let bnbr_pgw_z = &self.bnbr_pgw_z;

        let work = |(i, ((vx, vy), vz)): (usize, ((&mut f64, &mut f64), &mut f64))| {
            let ki_over_ri = dk_or[i];
            let mut ax = 0.0;
            let mut ay = 0.0;
            let mut az = 0.0;
            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            for slot in fs..fe {
                let c = ki_over_ri + dk_or[fnbr_j[slot] as usize];
                ax -= c * (fnbr_mgw_x[slot] as f64);
                ay -= c * (fnbr_mgw_y[slot] as f64);
                az -= c * (fnbr_mgw_z[slot] as f64);
            }
            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            for slot in bs..be {
                let c = ki_over_ri + b_dk_or0[bnbr_jb[slot] as usize];
                ax -= c * (bnbr_pgw_x[slot] as f64);
                ay -= c * (bnbr_pgw_y[slot] as f64);
                az -= c * (bnbr_pgw_z[slot] as f64);
            }
            *vx += dt * ax;
            *vy += dt * ay;
            *vz += dt * az;
        };

        if use_par {
            self.vel_x
                .par_iter_mut()
                .zip(self.vel_y.par_iter_mut())
                .zip(self.vel_z.par_iter_mut())
                .enumerate()
                .with_min_len(step_chunk_len)
                .for_each(work);
        } else {
            self.vel_x.iter_mut().zip(self.vel_y.iter_mut()).zip(self.vel_z.iter_mut()).enumerate().for_each(work);
        }
    }

    fn accumulate_dfsph_fsi(&mut self, k_fluid: &[f64]) {
        let nbodies = self.bodies.len();
        if nbodies == 0 || self.pos.is_empty() {
            return;
        }
        let nf = self.pos.len();
        let p_mass = &self.p_mass;
        let inv_rho_ref = 1.0 / self.rho_ref;
        let rho = &self.rho;
        let b_pos = &self.b_pos;
        let b_kappa = &self.b_kappa;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_pgw_x = &self.bnbr_pgw_x;
        let bnbr_pgw_y = &self.bnbr_pgw_y;
        let bnbr_pgw_z = &self.bnbr_pgw_z;

        let accum_i = |i: usize, loc: &mut [([f64; 3], [f64; 3])]| {
            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            if bs == be {
                return;
            }
            let mi = p_mass[i];
            let ki_over_ri = k_fluid[i] / rho[i];
            for slot in bs..be {
                let jb = bnbr_jb[slot] as usize;
                let b_idx = b_body[jb] as usize;
                if b_idx >= nbodies {
                    continue;
                }
                let c = mi * (ki_over_ri + b_kappa[jb] * inv_rho_ref);
                let f_b = [c * (bnbr_pgw_x[slot] as f64), c * (bnbr_pgw_y[slot] as f64), c * (bnbr_pgw_z[slot] as f64)];
                accumulate_ft(loc, b_idx, f_b, b_pos[jb], bodies[b_idx].pos);
            }
        };

        let use_par = self.use_par_fluid(nf);
        let step_threads = self.step_threads;
        let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
        if use_par {
            let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
            self.ft_chunks.resize_with(n_blocks, Vec::new);
            for buf in &mut self.ft_chunks[..n_blocks] {
                buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
                buf.fill(([0.0; 3], [0.0; 3]));
            }
            self.ft_chunks[..n_blocks]
                .par_iter_mut()
                .enumerate()
                .with_min_len(block_min_len)
                .for_each(|(b_idx, loc)| {
                    let start = b_idx * DET_REDUCE_BLOCK;
                    let end = (start + DET_REDUCE_BLOCK).min(nf);
                    for i in start..end {
                        accum_i(i, loc.as_mut_slice());
                    }
                });
            for loc in &self.ft_chunks[..n_blocks] {
                for k in 0..nbodies {
                    for c in 0..3 {
                        self.step_ft_buf[k].0[c] += loc[k].0[c];
                        self.step_ft_buf[k].1[c] += loc[k].1[c];
                    }
                }
            }
        } else {
            let block_ft = &mut self.ft_block_scratch;
            block_ft.resize(nbodies, ([0.0; 3], [0.0; 3]));
            let step_ft = &mut self.step_ft_buf;
            for b_idx in 0..n_blocks {
                block_ft.fill(([0.0; 3], [0.0; 3]));
                let start = b_idx * DET_REDUCE_BLOCK;
                let end = (start + DET_REDUCE_BLOCK).min(nf);
                for i in start..end {
                    accum_i(i, block_ft.as_mut_slice());
                }
                for k in 0..nbodies {
                    for c in 0..3 {
                        step_ft[k].0[c] += block_ft[k].0[c];
                        step_ft[k].1[c] += block_ft[k].1[c];
                    }
                }
            }
        }
    }

    fn step_thermal(&mut self, dt: f64) {
        let nbodies = self.bodies.len();
        self.step_heat_buf.resize(nbodies, 0.0);
        self.step_heat_buf.fill(0.0);
        self.step_g_wall_buf.resize(nbodies, 0.0);
        self.step_g_wall_buf.fill(0.0);

        if !self.p.thermal || self.pos.is_empty() {
            return;
        }
        let nf = self.pos.len();
        self.dtemp.resize(nf, 0.0);

        let p_mass = &self.p_mass;
        let rho0 = self.p.rho0;
        let rho_cond_floor = 0.5 * rho0;
        let k_th = self.p.k_th;
        let cp = self.p.cp.max(1e-6);
        let rho = &self.rho;
        let temp = &self.temp;
        let vel = &self.vel;
        let is_newtonian = matches!(self.p.rheology, RheologyMode::Newtonian);
        let nu_const = self.p.nu;
        let nu_eff = &self.nu_eff;
        let b_vel = &self.b_vel_extrap;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_m_visc = &self.fnbr_m_visc;
        let bnbr_off = &self.bnbr_off;
        let bnbr_jb = &self.bnbr_jb;
        let bnbr_m_visc = &self.bnbr_m_visc;

        let calc_i = |i: usize, mut loc_qg: Option<&mut [(f64, f64)]>| -> f64 {
            let mi = p_mass[i];
            let ti = temp[i];
            let ri = rho[i];
            let ri_c = ri.max(rho_cond_floor);
            let nui = if is_newtonian { nu_const } else { nu_eff[i] };
            let mui = ri * nui;
            let vi = vel[i];
            let mut cond = 0.0;
            let mut visc_heat = 0.0;

            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                let rj = rho[j];
                let rj_c = rj.max(rho_cond_floor);
                let mv = fnbr_m_visc[slot] as f64;
                // Cleary & Monaghan (1999) conduction (mv <= 0)
                cond += (mv / (ri_c * rj_c)) * (2.0 * k_th) * (ti - temp[j]);
                let nuj = if is_newtonian { nu_const } else { nu_eff[j] };
                let muj = rj * nuj;
                let mu_sum = mui + muj;
                if mu_sum > 1e-24 {
                    let vj = vel[j];
                    let dv = [vi[0] - vj[0], vi[1] - vj[1], vi[2] - vj[2]];
                    let dv2 = dot3(dv, dv);
                    let vfac = (mv / (ri * rj)) * (4.0 * mui * muj / mu_sum);
                    visc_heat += -0.5 * vfac * dv2;
                }
            }

            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            for slot in bs..be {
                let jb = bnbr_jb[slot] as usize;
                let mv_b = bnbr_m_visc[slot] as f64;
                let b_idx = b_body[jb] as usize;
                if let Some(body) = bodies.get(b_idx)
                    && body.heat_mode == BodyHeatMode::Resolved
                    && body.h_wall > 0.0
                {
                    let k_eff = k_th * body.h_wall;
                    // mv_b <= 0 => g_ij >= 0 [W/K in 3D, W/(K*m) in 2D]
                    let g_ij = mi * (mv_b / (ri_c * rho0)) * (-2.0 * k_eff);
                    let q_ij = g_ij * (body.t_wall - ti);
                    cond += q_ij / mi;
                    if let Some(ref mut lqg) = loc_qg {
                        lqg[b_idx].0 += q_ij;
                        lqg[b_idx].1 += g_ij;
                    }
                }
                let vb = b_vel[jb];
                let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                let vfac = (mv_b / (ri * rho0)) * (2.0 * mui);
                visc_heat += -0.5 * vfac * dot3(dv, dv);
            }
            (cond + visc_heat) / cp
        };

        let use_par = self.use_par_fluid(nf);
        let step_chunk_len = self.step_chunk_len;
        let step_threads = self.step_threads;
        if nbodies == 0 {
            if use_par {
                self.dtemp
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(step_chunk_len)
                    .for_each(|(i, d)| *d = calc_i(i, None));
            } else {
                self.dtemp.iter_mut().enumerate().for_each(|(i, d)| *d = calc_i(i, None));
            }
        } else if use_par {
            let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
            let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
            self.qg_chunks.resize_with(n_blocks, Vec::new);
            for buf in &mut self.qg_chunks[..n_blocks] {
                buf.resize(nbodies, (0.0, 0.0));
                buf.fill((0.0, 0.0));
            }
            self.dtemp
                .par_chunks_mut(DET_REDUCE_BLOCK)
                .zip(self.qg_chunks[..n_blocks].par_iter_mut())
                .enumerate()
                .with_min_len(block_min_len)
                .for_each(|(b_idx, (dt_c, loc_qg))| {
                    let base = b_idx * DET_REDUCE_BLOCK;
                    for (local_i, dt_out) in dt_c.iter_mut().enumerate() {
                        *dt_out = calc_i(base + local_i, Some(loc_qg.as_mut_slice()));
                    }
                });
            for loc_qg in &self.qg_chunks[..n_blocks] {
                for k in 0..nbodies {
                    self.step_heat_buf[k] += loc_qg[k].0;
                    self.step_g_wall_buf[k] += loc_qg[k].1;
                }
            }
        } else {
            let block_qg = &mut self.qg_block_scratch;
            block_qg.resize(nbodies, (0.0, 0.0));
            let sq = &mut self.step_heat_buf;
            let sg = &mut self.step_g_wall_buf;
            for (b_idx, dt_c) in self.dtemp.chunks_mut(DET_REDUCE_BLOCK).enumerate() {
                block_qg.fill((0.0, 0.0));
                let base = b_idx * DET_REDUCE_BLOCK;
                for (local_i, dt_out) in dt_c.iter_mut().enumerate() {
                    *dt_out = calc_i(base + local_i, Some(block_qg.as_mut_slice()));
                }
                for k in 0..nbodies {
                    sq[k] += block_qg[k].0;
                    sg[k] += block_qg[k].1;
                }
            }
        }

        for i in 0..nf {
            self.temp[i] = (self.temp[i] + dt * self.dtemp[i]).max(1.0);
        }
    }

    fn apply_xsph_and_drift(&mut self, dt: f64) {
        let nf = self.pos.len();
        self.xsph_dv.resize(nf, [0.0; 3]);
        let eps = self.p.xsph.clamp(0.0, 0.5);
        if eps > 0.0 {
            let p_mass = &self.p_mass;
            let rho = &self.rho;
            let rho0 = self.p.rho0;
            let vel = &self.vel;
            let b_psi = &self.b_psi;
            let b_vel = &self.b_vel;
            let fnbr_off = &self.fnbr_off;
            let fnbr_j = &self.fnbr_j;
            let fnbr_w = &self.fnbr_w;
            let bnbr_off = &self.bnbr_off;
            let bnbr_jb = &self.bnbr_jb;
            let bnbr_w = &self.bnbr_w;
            let bnbr_pgw_x = &self.bnbr_pgw_x;
            let bnbr_pgw_y = &self.bnbr_pgw_y;
            let bnbr_pgw_z = &self.bnbr_pgw_z;

            let work = |(i, dv_out): (usize, &mut [f64; 3])| {
                let mut sx = 0.0;
                let mut sy = 0.0;
                let mut sz = 0.0;
                let ri = rho[i];
                let vi = vel[i];
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    let wfac = p_mass[j] / (0.5 * (ri + rho[j])) * (fnbr_w[slot] as f64);
                    let vj = vel[j];
                    sx += wfac * (vj[0] - vi[0]);
                    sy += wfac * (vj[1] - vi[1]);
                    sz += wfac * (vj[2] - vi[2]);
                }

                // Include boundary velocities and project out any inward wall-normal XSPH drift
                // so XSPH smoothing never pushes fluid particles into solid walls.
                let bs = bnbr_off[i] as usize;
                let be = bnbr_off[i + 1] as usize;
                let mut nwx = 0.0;
                let mut nwy = 0.0;
                let mut nwz = 0.0;
                for slot in bs..be {
                    let jb = bnbr_jb[slot] as usize;
                    let wfac = b_psi[jb] / (0.5 * (ri + rho0)) * (bnbr_w[slot] as f64);
                    let vb = b_vel[jb];
                    sx += wfac * (vb[0] - vi[0]);
                    sy += wfac * (vb[1] - vi[1]);
                    sz += wfac * (vb[2] - vi[2]);
                    // gf < 0, rv = x_i - x_b => -pgw points from wall into fluid
                    nwx -= bnbr_pgw_x[slot] as f64;
                    nwy -= bnbr_pgw_y[slot] as f64;
                    nwz -= bnbr_pgw_z[slot] as f64;
                }
                let mut dxv = eps * sx;
                let mut dyv = eps * sy;
                let mut dzv = eps * sz;
                if bs < be {
                    let n2 = nwx * nwx + nwy * nwy + nwz * nwz;
                    if n2 > 1e-24 {
                        let inv_n = 1.0 / n2.sqrt();
                        let nhx = nwx * inv_n;
                        let nhy = nwy * inv_n;
                        let nhz = nwz * inv_n;
                        let vn = dxv * nhx + dyv * nhy + dzv * nhz;
                        if vn < 0.0 {
                            dxv -= vn * nhx;
                            dyv -= vn * nhy;
                            dzv -= vn * nhz;
                        }
                    }
                }
                *dv_out = [dxv, dyv, dzv];
            };

            if self.use_par_fluid(nf) {
                self.xsph_dv.par_iter_mut().enumerate().with_min_len(self.step_chunk_len).for_each(work);
            } else {
                self.xsph_dv.iter_mut().enumerate().for_each(work);
            }
        } else {
            self.xsph_dv.fill([0.0; 3]);
        }

        let bmin = self.p.bounds_min;
        let bmax = self.p.bounds_max;
        let dx = self.p.dx;
        let dim3 = self.p.dim3;
        let wall_mode = self.p.wall_mode;
        let (open_ax, open_pos) = {
            let mut best_a = if dim3 { 2 } else { 1 };
            let mut best_v = 0.0f64;
            let n_axes = if dim3 { 3 } else { 2 };
            for a in 0..n_axes {
                if self.p.gravity[a].abs() > best_v {
                    best_v = self.p.gravity[a].abs();
                    best_a = a;
                }
            }
            (best_a, self.p.gravity[best_a] <= 0.0)
        };

        let clamp_box = matches!(wall_mode, WallMode::ClosedBox | WallMode::OpenTop);
        let pad = 0.25 * self.dx_min.min(dx);
        let n_axes = if dim3 { 3 } else { 2 };

        for i in 0..nf {
            let vx = self.vel[i][0] + self.xsph_dv[i][0];
            let vy = self.vel[i][1] + self.xsph_dv[i][1];
            let vz = if dim3 { self.vel[i][2] + self.xsph_dv[i][2] } else { 0.0 };
            self.pos[i][0] += dt * vx;
            self.pos[i][1] += dt * vy;
            self.pos[i][2] += dt * vz;

            if clamp_box {
                for a in 0..n_axes {
                    let lo_open = wall_mode == WallMode::OpenTop && a == open_ax && !open_pos;
                    let hi_open = wall_mode == WallMode::OpenTop && a == open_ax && open_pos;
                    if !lo_open && self.pos[i][a] < bmin[a] + pad {
                        self.pos[i][a] = bmin[a] + pad;
                        if self.vel[i][a] < 0.0 {
                            self.vel[i][a] = 0.0;
                        }
                    } else if !hi_open && self.pos[i][a] > bmax[a] - pad {
                        self.pos[i][a] = bmax[a] - pad;
                        if self.vel[i][a] > 0.0 {
                            self.vel[i][a] = 0.0;
                        }
                    }
                }
            }
        }
        self.neighbors_dirty = true;
        self.density_dirty = true;
        self.fluid_grid_dirty = true;
    }

    fn drain_escaped_particles(&mut self) {
        if self.pos.is_empty() {
            return;
        }
        let check_bounds = !matches!(self.p.wall_mode, WallMode::ClosedBox);
        let margin = 6.0 * self.p.dx;
        let bmin = self.p.bounds_min;
        let bmax = self.p.bounds_max;
        let dim3 = self.p.dim3;
        let is_bad = |p: [f64; 3], v: [f64; 3]| -> bool {
            if !p[0].is_finite()
                || !p[1].is_finite()
                || !p[2].is_finite()
                || !v[0].is_finite()
                || !v[1].is_finite()
                || !v[2].is_finite()
            {
                return true;
            }
            if check_bounds {
                let out_xy = p[0] < bmin[0] - margin
                    || p[0] > bmax[0] + margin
                    || p[1] < bmin[1] - margin
                    || p[1] > bmax[1] + margin;
                let out_z = dim3 && (p[2] < bmin[2] - margin || p[2] > bmax[2] + margin);
                return out_xy || out_z;
            }
            false
        };

        // Read-only fast check avoids buffer work when nothing escaped or went non-finite
        if !self.pos.iter().zip(self.vel.iter()).any(|(&p, &v)| is_bad(p, v)) {
            return;
        }

        let nf = self.pos.len();
        self.keep_buf.resize(nf, true);
        for i in 0..nf {
            let bad = is_bad(self.pos[i], self.vel[i]);
            self.keep_buf[i] = !bad;
            if bad {
                self.drained_particles += 1;
                self.drained_mass += self.p_mass[i];
            }
        }
        let keep = std::mem::take(&mut self.keep_buf);
        self.retain_fluid(&keep);
        self.keep_buf = keep;
    }

    #[inline]
    fn emitter_hash_unit(layer: u64, ia: isize, ib: isize, salt: u64) -> f64 {
        let mut x = layer.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (ia as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (ib as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ salt;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x >> 11) as f64) / ((1u64 << 52) as f64) - 1.0
    }

    fn step_emitters(&mut self, dt: f64) {
        if self.emitters.is_empty() {
            return;
        }
        let dim3 = self.p.dim3;
        let max_total = self.p.max_particles;
        let t_now = self.time;
        let rho0 = self.p.rho0;

        // Ensure fluid_grid reflects current positions before clearance checks (e.g. post-WCSPH drift)
        if self.fluid_grid_dirty && !self.pos.is_empty() {
            let any_active = self.emitters.iter().any(|em| {
                let dx_e = if em.dx.is_finite() && em.dx > 1e-6 { em.dx } else { self.p.dx };
                t_now >= em.t_start
                    && t_now <= em.t_end
                    && em.speed > 0.0
                    && em.emitted < em.max_particles
                    && em.phase + em.speed * dt >= dx_e * em.layer_spacing.clamp(0.6, 1.5)
            });
            if any_active {
                self.fluid_grid.build_with_threads(&self.pos, self.kern.r_sup, dim3, self.step_threads);
                self.fluid_grid_dirty = false;
            }
        }

        let mut to_spawn: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
        for em in &mut self.emitters {
            if t_now < em.t_start || t_now > em.t_end || em.speed <= 0.0 || em.emitted >= em.max_particles {
                continue;
            }
            let dx_e = if em.dx.is_finite() && em.dx > 1e-6 { em.dx } else { self.p.dx };
            let step_d = dx_e * em.layer_spacing.clamp(0.6, 1.5);
            let r_clear2 = (0.55 * dx_e.min(step_d)) * (0.55 * dx_e.min(step_d));

            em.phase += em.speed * dt;
            if em.phase < step_d {
                continue;
            }

            let vel = [em.speed * em.dir[0], em.speed * em.dir[1], if dim3 { em.speed * em.dir[2] } else { 0.0 }];
            let pack = em.packing;

            while em.phase >= step_d && em.emitted < em.max_particles && self.pos.len() + to_spawn.len() < max_total {
                em.phase -= step_d;
                let offset = em.phase + 0.5 * step_d;
                let base = [
                    em.pos[0] + offset * em.dir[0],
                    em.pos[1] + offset * em.dir[1],
                    if dim3 { em.pos[2] + offset * em.dir[2] } else { 0.0 },
                ];
                let layer = em.layer_count;
                em.layer_count = em.layer_count.wrapping_add(1);

                match em.shape {
                    EmitterShape::Rect { size_a, size_b } => {
                        let na = (size_a / dx_e).round().max(1.0) as isize;
                        let nb = if dim3 { (size_b / dx_e).round().max(1.0) as isize } else { 1 };
                        let a_nozzle = if dim3 { size_a * size_b } else { size_a };
                        let n_layer = (na * nb) as f64;
                        let mass_e = rho0 * a_nozzle * step_d / n_layer;
                        let half_a = 0.5 * size_a;
                        let half_b = 0.5 * size_b;
                        'rect_loop: for ia in 0..na {
                            let ua0 = (ia as f64 + 0.5 - 0.5 * na as f64) * dx_e;
                            for ib in 0..nb {
                                if em.emitted >= em.max_particles || self.pos.len() + to_spawn.len() >= max_total {
                                    break 'rect_loop;
                                }
                                let vb0 = if dim3 { (ib as f64 + 0.5 - 0.5 * nb as f64) * dx_e } else { 0.0 };
                                let (du, dv) = match pack {
                                    1 => {
                                        let s_u = if ((layer as isize + ib) & 1) == 0 { -0.25 } else { 0.25 } * dx_e;
                                        let s_v = if dim3 {
                                            (if ((layer as isize) & 1) == 0 { -0.25 } else { 0.25 }) * dx_e
                                        } else {
                                            0.0
                                        };
                                        (s_u, s_v)
                                    }
                                    2 => {
                                        let j_u = 0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x1111_2222);
                                        let j_v = if dim3 {
                                            0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x3333_4444)
                                        } else {
                                            0.0
                                        };
                                        (j_u, j_v)
                                    }
                                    _ => (0.0, 0.0),
                                };
                                let ua = (ua0 + du).clamp(-half_a, half_a);
                                let vb = if dim3 { (vb0 + dv).clamp(-half_b, half_b) } else { 0.0 };
                                let p = [
                                    base[0] + ua * em.tan_u[0] + vb * em.tan_v[0],
                                    base[1] + ua * em.tan_u[1] + vb * em.tan_v[1],
                                    if dim3 { base[2] + ua * em.tan_u[2] + vb * em.tan_v[2] } else { 0.0 },
                                ];
                                if !self.fluid_grid.any_neighbor_within(&self.pos, p, r_clear2) {
                                    to_spawn.push((p, vel, em.temp, mass_e));
                                    em.emitted += 1;
                                }
                            }
                        }
                    }
                    EmitterShape::Circle { radius } => {
                        let n_rad = (radius / dx_e).ceil() as isize;
                        let nb_range = if dim3 { -n_rad..=n_rad } else { 0..=0 };
                        let mut slots = Vec::new();
                        for ib in nb_range {
                            let vb0 = ib as f64 * dx_e;
                            for ia in -n_rad..=n_rad {
                                let ua0 = ia as f64 * dx_e;
                                let (du, dv) = match pack {
                                    1 => {
                                        let s_u = if ((layer as isize + ib) & 1) == 0 { -0.25 } else { 0.25 } * dx_e;
                                        let s_v = if dim3 {
                                            (if ((layer as isize) & 1) == 0 { -0.25 } else { 0.25 }) * dx_e
                                        } else {
                                            0.0
                                        };
                                        (s_u, s_v)
                                    }
                                    2 => {
                                        let j_u = 0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x5555_6666);
                                        let j_v = if dim3 {
                                            0.15 * dx_e * Self::emitter_hash_unit(layer, ia, ib, 0x7777_8888)
                                        } else {
                                            0.0
                                        };
                                        (j_u, j_v)
                                    }
                                    _ => (0.0, 0.0),
                                };
                                let ua = ua0 + du;
                                let vb = if dim3 { vb0 + dv } else { 0.0 };
                                if ua * ua + vb * vb <= radius * radius {
                                    slots.push([
                                        base[0] + ua * em.tan_u[0] + vb * em.tan_v[0],
                                        base[1] + ua * em.tan_u[1] + vb * em.tan_v[1],
                                        if dim3 { base[2] + ua * em.tan_u[2] + vb * em.tan_v[2] } else { 0.0 },
                                    ]);
                                }
                            }
                        }
                        if !slots.is_empty() {
                            let a_nozzle = if dim3 { std::f64::consts::PI * radius * radius } else { 2.0 * radius };
                            let mass_e = rho0 * a_nozzle * step_d / (slots.len() as f64);
                            for p in slots {
                                if em.emitted >= em.max_particles || self.pos.len() + to_spawn.len() >= max_total {
                                    break;
                                }
                                if !self.fluid_grid.any_neighbor_within(&self.pos, p, r_clear2) {
                                    to_spawn.push((p, vel, em.temp, mass_e));
                                    em.emitted += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        if !to_spawn.is_empty() {
            for (p, v, t, m) in to_spawn {
                self.push_fluid_particle_with_mass(p, v, t, m);
            }
        }
    }

    fn empty_domain_dt(&self, remaining: f64) -> f64 {
        let t_now = self.time;
        let mut dt_e = remaining;
        for em in &self.emitters {
            if em.emitted >= em.max_particles || t_now > em.t_end {
                continue;
            }
            if t_now < em.t_start {
                dt_e = dt_e.min((em.t_start - t_now).max(1e-10f64.min(remaining)));
            } else if em.speed > 0.0 {
                let dx_e = if em.dx.is_finite() && em.dx > 1e-6 { em.dx } else { self.p.dx };
                let step_d = dx_e * em.layer_spacing.clamp(0.6, 1.5);
                dt_e = dt_e.min((step_d / em.speed).max(1e-10f64.min(remaining)));
            }
        }
        dt_e.clamp(1e-10f64.min(remaining), remaining.max(1e-15))
    }

    fn compute_adaptive_dt(&self, remaining: f64) -> f64 {
        let mut vmax2 = 0.0f64;
        for v in &self.vel {
            vmax2 = vmax2.max(dot3(*v, *v));
        }
        for jb in self.n_static_b..self.b_vel.len() {
            vmax2 = vmax2.max(dot3(self.b_vel[jb], self.b_vel[jb]));
        }
        let vmax = vmax2.sqrt();
        let mut amax2 = 0.0f64;
        for a in &self.acc_np {
            amax2 = amax2.max(dot3(*a, *a));
        }
        let amax = amax2.sqrt().max(1e-6);

        let numax = if matches!(self.p.rheology, RheologyMode::Newtonian) {
            self.p.nu
        } else {
            let mut m = self.p.nu;
            for &nu in &self.nu_eff {
                m = m.max(nu);
            }
            m
        };

        let mut min_rho = self.p.rho0;
        for &r in &self.rho {
            min_rho = min_rho.min(r);
        }
        let min_rho_ratio = (min_rho / self.p.rho0.max(1e-9)).clamp(0.05, 1.0);
        let min_rho_th = min_rho_ratio.max(0.5);

        let h = self.kern.h;
        let dx_cfl = self.dx_min.min(self.p.dx).max(1e-6);
        let l_scale = (self.p.h_ratio * dx_cfl).min(h);
        let has_gravity = dot3(self.p.gravity, self.p.gravity) > 1e-12;
        let v_cfl_floor = if !has_gravity && self.p.surface_tension > 0.0 { 0.05 } else { 0.5 };
        let dt_cfl = self.p.cfl * dx_cfl / vmax.max(v_cfl_floor);
        let dt_acc = 0.25 * (l_scale / amax).sqrt();
        let dt_visc = if numax > 1e-12 { (0.125 * l_scale * l_scale / numax) * min_rho_ratio } else { 1.0 };
        let dt_st = if self.p.surface_tension > 0.0 {
            0.25 * (self.p.rho0 * l_scale * l_scale * l_scale / (2.0 * self.p.surface_tension)).sqrt()
        } else {
            1.0
        };
        let dt_th = if self.p.thermal && self.p.k_th > 0.0 {
            let max_hw = self.bodies.iter().map(|b| b.h_wall).fold(1.0, f64::max);
            let alpha_th = (self.p.k_th * max_hw) / (self.p.rho0 * self.p.cp.max(1e-6));
            if alpha_th > 1e-12 { (0.18 * l_scale * l_scale / alpha_th) * (min_rho_th * min_rho_th) } else { 1.0 }
        } else {
            1.0
        };

        let mut dt_lim = dt_cfl.min(dt_acc).min(dt_visc).min(dt_st).min(dt_th);
        if self.p.solver == SolverMode::DeltaWcsph {
            let dt_ac = self.p.cfl * 0.6 * l_scale / (self.c0_eff + vmax);
            dt_lim = dt_lim.min(dt_ac);
        }
        let dt_lim = dt_lim.max(1e-10);
        let dt = if dt_lim < remaining {
            let n_sub = (remaining / dt_lim).ceil().max(1.0);
            remaining / n_sub
        } else {
            remaining
        };
        dt.clamp(1e-10f64.min(remaining), remaining.max(1e-15))
    }

    fn morton_sort_fluid(&mut self) {
        let nf = self.pos.len();
        if nf < 256 {
            return;
        }
        let mut pmin = [f64::INFINITY; 3];
        let mut pmax = [f64::NEG_INFINITY; 3];
        let dim3 = self.p.dim3;
        for &p in &self.pos {
            if !p[0].is_finite() || !p[1].is_finite() || (dim3 && !p[2].is_finite()) {
                return;
            }
            pmin[0] = pmin[0].min(p[0]);
            pmax[0] = pmax[0].max(p[0]);
            pmin[1] = pmin[1].min(p[1]);
            pmax[1] = pmax[1].max(p[1]);
            if dim3 {
                pmin[2] = pmin[2].min(p[2]);
                pmax[2] = pmax[2].max(p[2]);
            }
        }
        let inv_x = 1.0 / (pmax[0] - pmin[0]).max(1e-12);
        let inv_y = 1.0 / (pmax[1] - pmin[1]).max(1e-12);
        let inv_z = if dim3 { 1.0 / (pmax[2] - pmin[2]).max(1e-12) } else { 1.0 };

        self.morton_keys.resize(nf, 0);
        self.morton_order.resize(nf, 0);
        for (i, &p) in self.pos.iter().enumerate() {
            self.morton_order[i] = i as u32;
            self.morton_keys[i] = if dim3 {
                let qx = ((p[0] - pmin[0]) * inv_x * 1_048_575.0).clamp(0.0, 1_048_575.0) as u64;
                let qy = ((p[1] - pmin[1]) * inv_y * 1_048_575.0).clamp(0.0, 1_048_575.0) as u64;
                let qz = ((p[2] - pmin[2]) * inv_z * 1_048_575.0).clamp(0.0, 1_048_575.0) as u64;
                split_by_2_3d(qx) | (split_by_2_3d(qy) << 1) | (split_by_2_3d(qz) << 2)
            } else {
                let qx = ((p[0] - pmin[0]) * inv_x * 65_535.0).clamp(0.0, 65_535.0) as u64;
                let qy = ((p[1] - pmin[1]) * inv_y * 65_535.0).clamp(0.0, 65_535.0) as u64;
                split_by_1_2d(qx) | (split_by_1_2d(qy) << 1)
            };
        }

        let use_par_sort = self.use_par_simple(nf);
        let keys = &self.morton_keys;
        if use_par_sort {
            self.morton_order.par_sort_unstable_by_key(|&i| (keys[i as usize], i));
        } else {
            self.morton_order.sort_unstable_by_key(|&i| (keys[i as usize], i));
        }

        let order = &self.morton_order;
        permute_slice(order, &mut self.pos, &mut self.tmp_vec3);
        permute_slice(order, &mut self.vel, &mut self.tmp_vec3);
        permute_slice(order, &mut self.p_mass, &mut self.tmp_f64);
        permute_slice(order, &mut self.rho, &mut self.tmp_f64);
        permute_slice(order, &mut self.pressure, &mut self.tmp_f64);
        permute_slice(order, &mut self.temp, &mut self.tmp_f64);
        permute_slice(order, &mut self.nu_eff, &mut self.tmp_f64);
        permute_slice(order, &mut self.normal_in, &mut self.tmp_vec3);
        permute_slice(order, &mut self.splash, &mut self.tmp_f64);
        permute_slice(order, &mut self.kappa_rho, &mut self.tmp_f64);
        permute_slice(order, &mut self.kappa_v, &mut self.tmp_f64);
        permute_slice(order, &mut self.alpha, &mut self.tmp_f64);

        self.neighbors_dirty = true;
        self.density_dirty = true;
        self.fluid_grid_dirty = true;
    }

    fn update_contact_counts_from_bnbr(&mut self) {
        let nbodies = self.bodies.len();
        if nbodies == 0 {
            return;
        }
        self.contact_counts.resize(nbodies, 0);
        self.contact_counts.fill(0);
        self.contact_last_seen.resize(nbodies, usize::MAX);
        self.contact_last_seen.fill(usize::MAX);

        let nf_safe = self.pos.len().min(self.bnbr_off.len().saturating_sub(1));
        for i in 0..nf_safe {
            let s = self.bnbr_off[i] as usize;
            let e = self.bnbr_off[i + 1] as usize;
            for slot in s..e {
                let jb = self.bnbr_jb[slot] as usize;
                let b_idx = self.b_body[jb] as usize;
                if b_idx < nbodies && self.contact_last_seen[b_idx] != i {
                    self.contact_last_seen[b_idx] = i;
                    self.contact_counts[b_idx] += 1;
                }
            }
        }
    }

    /// Advance the SPH fluid and accumulate step-averaged FSI forces, torques, heat transfer,
    /// and linearized wall conductance for all coupled bodies over `[time, time + dt_outer]`.
    pub fn step_outer(&mut self, dt_outer: f64) {
        if dt_outer <= 0.0 {
            return;
        }
        let n_threads = self.compute_step_threads();
        self.step_outer_with_threads(dt_outer, n_threads);
    }

    /// Execute one outer step using an explicit CPU thread count (`1` skips Rayon completely;
    /// `> 1` installs the step on a bounded Rayon pool via [`crate::exec::run_with_threads`]).
    fn step_outer_with_threads(&mut self, dt_outer: f64, n_threads: usize) {
        if dt_outer <= 0.0 {
            return;
        }
        let n_threads = n_threads.max(1);
        self.step_threads = n_threads;
        self.step_chunk_len = Self::compute_chunk_len(self.pos.len(), n_threads);
        if n_threads <= 1 {
            self.step_outer_inner(dt_outer);
        } else {
            crate::exec::run_with_threads(n_threads, || self.step_outer_inner(dt_outer));
        }
        self.step_threads = 1;
        self.step_chunk_len = DET_REDUCE_BLOCK;
    }

    /// Estimate smoothed, clamped rigid-body linear and angular accelerations from outer-step
    /// velocity deltas so impulse impacts do not destabilize Adami hydrostatic extrapolation.
    fn update_body_accelerations(&mut self, dt_outer: f64) {
        let nbodies = self.bodies.len();
        if self.body_prev_vel.len() != nbodies || self.body_kin_dt_prev <= 0.0 {
            self.body_prev_vel = self.bodies.iter().map(|b| b.vel).collect();
            self.body_prev_omega = self.bodies.iter().map(|b| b.omega).collect();
            self.body_acc_lin.clear();
            self.body_acc_lin.resize(nbodies, [0.0; 3]);
            self.body_alpha_ang.clear();
            self.body_alpha_ang.resize(nbodies, [0.0; 3]);
            self.body_kin_dt_prev = dt_outer;
            return;
        }
        let dt_fd = self.body_kin_dt_prev.max(1e-12);
        let g_mag = dot3(self.p.gravity, self.p.gravity).sqrt();
        let mut a_max = (20.0 * g_mag).max(200.0);
        if self.p.solver == SolverMode::DeltaWcsph {
            let a_wcsph = 0.05 * self.c0_eff * self.c0_eff / self.p.dx.max(1e-6);
            if a_wcsph.is_finite() && a_wcsph > g_mag {
                a_max = a_max.min(a_wcsph);
            }
        }
        let alpha_max = a_max / self.p.dx.max(1e-3);
        let clamp_vec = |v: [f64; 3], lim: f64| -> [f64; 3] {
            let m = dot3(v, v).sqrt();
            if m > lim && m > 0.0 {
                let s = lim / m;
                [v[0] * s, v[1] * s, v[2] * s]
            } else {
                v
            }
        };
        let dim3 = self.p.dim3;
        for (k, b) in self.bodies.iter().enumerate() {
            if b.is_static {
                self.body_acc_lin[k] = [0.0; 3];
                self.body_alpha_ang[k] = [0.0; 3];
            } else {
                let a_raw = [
                    (b.vel[0] - self.body_prev_vel[k][0]) / dt_fd,
                    (b.vel[1] - self.body_prev_vel[k][1]) / dt_fd,
                    if dim3 { (b.vel[2] - self.body_prev_vel[k][2]) / dt_fd } else { 0.0 },
                ];
                let al_raw = [
                    if dim3 { (b.omega[0] - self.body_prev_omega[k][0]) / dt_fd } else { 0.0 },
                    if dim3 { (b.omega[1] - self.body_prev_omega[k][1]) / dt_fd } else { 0.0 },
                    (b.omega[2] - self.body_prev_omega[k][2]) / dt_fd,
                ];
                let a_cl = clamp_vec(a_raw, a_max);
                let al_cl = clamp_vec(al_raw, alpha_max);
                for c in 0..3 {
                    self.body_acc_lin[k][c] = 0.5 * self.body_acc_lin[k][c] + 0.5 * a_cl[c];
                    self.body_alpha_ang[k][c] = 0.5 * self.body_alpha_ang[k][c] + 0.5 * al_cl[c];
                }
            }
            self.body_prev_vel[k] = b.vel;
            self.body_prev_omega[k] = b.omega;
        }
        self.body_kin_dt_prev = dt_outer;
    }

    fn step_outer_inner(&mut self, dt_outer: f64) {
        let nbodies = self.bodies.len();
        self.update_body_accelerations(dt_outer);
        self.sum_ft_buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
        self.sum_ft_buf.fill(([0.0; 3], [0.0; 3]));
        self.sum_heat_buf.resize(nbodies, 0.0);
        self.sum_heat_buf.fill(0.0);
        self.sum_g_wall_buf.resize(nbodies, 0.0);
        self.sum_g_wall_buf.fill(0.0);
        self.contact_counts.resize(nbodies, 0);
        self.contact_counts.fill(0);

        self.update_moving_bodies_world();
        if self.n_static_b < self.b_pos.len() {
            self.neighbors_dirty = true;
            self.density_dirty = true;
        }

        let mut t_acc = 0.0;
        while t_acc < dt_outer - 1e-12 {
            let rem = dt_outer - t_acc;
            if self.pos.is_empty() {
                self.step_emitters(0.0);
            }
            if self.pos.is_empty() {
                let dt_empty = self.empty_domain_dt(rem);
                self.step_emitters(dt_empty);
                self.time += dt_empty;
                t_acc += dt_empty;
                self.substeps_taken += 1;
                continue;
            }

            let dt = match self.p.solver {
                SolverMode::Dfsph => self.substep_dfsph(rem),
                SolverMode::DeltaWcsph => self.substep_wcsph(rem),
            };
            for k in 0..nbodies {
                for c in 0..3 {
                    self.sum_ft_buf[k].0[c] += self.step_ft_buf[k].0[c] * dt;
                    self.sum_ft_buf[k].1[c] += self.step_ft_buf[k].1[c] * dt;
                }
                self.sum_heat_buf[k] += self.step_heat_buf[k] * dt;
                self.sum_g_wall_buf[k] += self.step_g_wall_buf[k] * dt;
            }

            // Capture body contact counts before post-step emission/drain/Morton reorder invalidates bnbr
            if nbodies > 0 && t_acc + dt >= dt_outer - 1e-12 {
                self.update_contact_counts_from_bnbr();
            }

            self.step_emitters(dt);
            self.drain_escaped_particles();
            self.time += dt;
            t_acc += dt;
            self.substeps_taken += 1;
            // For DFSPH, Morton sorting runs inside substep_dfsph right before rebuild_neighbors()
            // so the neighbor lists and Adami CSR are built once instead of twice every 16 substeps.
            if self.p.solver != SolverMode::Dfsph && (self.substeps_taken & 15) == 0 {
                self.morton_sort_fluid();
            }
        }

        if self.fluid_grid_dirty {
            self.fluid_grid.build_with_threads(&self.pos, self.kern.r_sup, self.p.dim3, self.step_threads);
            self.fluid_grid_dirty = false;
        }
        if nbodies > 0 && !self.neighbors_dirty {
            self.update_contact_counts_from_bnbr();
        }

        let inv_t = 1.0 / dt_outer;
        let mut vmax2 = 0.0f64;
        for v in &self.vel {
            vmax2 = vmax2.max(dot3(*v, *v));
        }
        self.max_speed = vmax2.sqrt();

        for (k, b) in self.bodies.iter_mut().enumerate() {
            b.force_avg =
                [self.sum_ft_buf[k].0[0] * inv_t, self.sum_ft_buf[k].0[1] * inv_t, self.sum_ft_buf[k].0[2] * inv_t];
            b.torque_avg =
                [self.sum_ft_buf[k].1[0] * inv_t, self.sum_ft_buf[k].1[1] * inv_t, self.sum_ft_buf[k].1[2] * inv_t];
            b.heat_to_fluid_avg = self.sum_heat_buf[k] * inv_t;
            b.wall_conductance_avg = self.sum_g_wall_buf[k] * inv_t;
            b.contact_count = self.contact_counts[k];
        }
    }

    fn eval_rho_star_soa(&mut self, dt: f64) -> (f64, f64) {
        let nf = self.pos.len();
        self.rho_star_buf.resize(nf, 0.0);
        let rho_tgt = self.rho_ref;
        let rho = &self.rho;
        let vel_x = &self.vel_x;
        let vel_y = &self.vel_y;
        let vel_z = &self.vel_z;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let sb_vec = &self.sb_vec;
        let cb_val = &self.cb_val;

        let work = |(i, rs_i): (usize, &mut f64)| -> (f64, f64) {
            let vix = vel_x[i];
            let viy = vel_y[i];
            let viz = vel_z[i];
            let sb = sb_vec[i];
            let mut sum = vix * sb[0] + viy * sb[1] + viz * sb[2] - cb_val[i];
            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                sum += (vix - vel_x[j]) * (fnbr_mgw_x[slot] as f64)
                    + (viy - vel_y[j]) * (fnbr_mgw_y[slot] as f64)
                    + (viz - vel_z[j]) * (fnbr_mgw_z[slot] as f64);
            }
            let s = rho[i] + dt * sum;
            *rs_i = s.max(rho_tgt);
            if s > rho_tgt {
                let e = (s - rho_tgt) / rho_tgt;
                (e, e)
            } else {
                (0.0, 0.0)
            }
        };

        let use_par = self.use_par_fluid(nf);
        let step_threads = self.step_threads;
        let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
        let (sum_e, max_e) = if use_par {
            let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
            self.reduce_pair_buf.resize(n_blocks, (0.0, 0.0));
            self.rho_star_buf
                .par_chunks_mut(DET_REDUCE_BLOCK)
                .zip(self.reduce_pair_buf[..n_blocks].par_iter_mut())
                .enumerate()
                .with_min_len(block_min_len)
                .for_each(|(b_idx, (chunk, out))| {
                    let base = b_idx * DET_REDUCE_BLOCK;
                    let mut b_sum = 0.0;
                    let mut b_max = 0.0f64;
                    for (local_i, rs_i) in chunk.iter_mut().enumerate() {
                        let (e, em) = work((base + local_i, rs_i));
                        b_sum += e;
                        b_max = b_max.max(em);
                    }
                    *out = (b_sum, b_max);
                });
            let mut se = 0.0;
            let mut me = 0.0f64;
            for &(b_sum, b_max) in &self.reduce_pair_buf[..n_blocks] {
                se += b_sum;
                me = me.max(b_max);
            }
            (se, me)
        } else {
            let mut se = 0.0;
            let mut me = 0.0f64;
            for (b_idx, chunk) in self.rho_star_buf.chunks_mut(DET_REDUCE_BLOCK).enumerate() {
                let base = b_idx * DET_REDUCE_BLOCK;
                let mut b_sum = 0.0;
                let mut b_max = 0.0f64;
                for (local_i, rs_i) in chunk.iter_mut().enumerate() {
                    let (e, em) = work((base + local_i, rs_i));
                    b_sum += e;
                    b_max = b_max.max(em);
                }
                se += b_sum;
                me = me.max(b_max);
            }
            (se, me)
        };
        (sum_e / (nf.max(1) as f64), max_e)
    }

    fn eval_drho_soa(&mut self, dt: f64, min_sup: usize) -> (f64, f64) {
        let nf = self.pos.len();
        self.drho_buf.resize(nf, 0.0);
        let rho_tgt = self.rho_ref;
        let rho = &self.rho;
        let vel_x = &self.vel_x;
        let vel_y = &self.vel_y;
        let vel_z = &self.vel_z;
        let fnbr_off = &self.fnbr_off;
        let fnbr_j = &self.fnbr_j;
        let fnbr_mgw_x = &self.fnbr_mgw_x;
        let fnbr_mgw_y = &self.fnbr_mgw_y;
        let fnbr_mgw_z = &self.fnbr_mgw_z;
        let bnbr_off = &self.bnbr_off;
        let sb_vec = &self.sb_vec;
        let cb_val = &self.cb_val;
        let has_st = self.p.surface_tension > 0.0;
        let h = self.kern.h;
        let normal_in = &self.normal_in;

        let work = |(i, dr_i): (usize, &mut f64)| -> (f64, f64) {
            let fs = fnbr_off[i] as usize;
            let fe = fnbr_off[i + 1] as usize;
            let bs = bnbr_off[i] as usize;
            let be = bnbr_off[i + 1] as usize;
            let nn = (fe - fs) + (be - bs);
            if nn < 2 {
                *dr_i = 0.0;
                return (0.0, 0.0);
            }
            let vix = vel_x[i];
            let viy = vel_y[i];
            let viz = vel_z[i];
            let sb = sb_vec[i];
            let mut s = vix * sb[0] + viy * sb[1] + viz * sb[2] - cb_val[i];
            for slot in fs..fe {
                let j = fnbr_j[slot] as usize;
                s += (vix - vel_x[j]) * (fnbr_mgw_x[slot] as f64)
                    + (viy - vel_y[j]) * (fnbr_mgw_y[slot] as f64)
                    + (viz - vel_z[j]) * (fnbr_mgw_z[slot] as f64);
            }
            *dr_i = s;
            let n_in = if has_st { normal_in.get(i).copied().unwrap_or([0.0; 3]) } else { [0.0; 3] };
            let e = if is_div_bilateral(nn, rho[i], rho_tgt, min_sup, has_st, n_in, h) {
                s.abs() / rho_tgt * dt
            } else if s > 0.0 {
                s / rho_tgt * dt
            } else {
                0.0
            };
            (e, e)
        };

        let use_par = self.use_par_fluid(nf);
        let step_threads = self.step_threads;
        let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
        let (sum_e, max_e) = if use_par {
            let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
            self.reduce_pair_buf.resize(n_blocks, (0.0, 0.0));
            self.drho_buf
                .par_chunks_mut(DET_REDUCE_BLOCK)
                .zip(self.reduce_pair_buf[..n_blocks].par_iter_mut())
                .enumerate()
                .with_min_len(block_min_len)
                .for_each(|(b_idx, (chunk, out))| {
                    let base = b_idx * DET_REDUCE_BLOCK;
                    let mut b_sum = 0.0;
                    let mut b_max = 0.0f64;
                    for (local_i, dr_i) in chunk.iter_mut().enumerate() {
                        let (e, em) = work((base + local_i, dr_i));
                        b_sum += e;
                        b_max = b_max.max(em);
                    }
                    *out = (b_sum, b_max);
                });
            let mut se = 0.0;
            let mut me = 0.0f64;
            for &(b_sum, b_max) in &self.reduce_pair_buf[..n_blocks] {
                se += b_sum;
                me = me.max(b_max);
            }
            (se, me)
        } else {
            let mut se = 0.0;
            let mut me = 0.0f64;
            for (b_idx, chunk) in self.drho_buf.chunks_mut(DET_REDUCE_BLOCK).enumerate() {
                let base = b_idx * DET_REDUCE_BLOCK;
                let mut b_sum = 0.0;
                let mut b_max = 0.0f64;
                for (local_i, dr_i) in chunk.iter_mut().enumerate() {
                    let (e, em) = work((base + local_i, dr_i));
                    b_sum += e;
                    b_max = b_max.max(em);
                }
                se += b_sum;
                me = me.max(b_max);
            }
            (se, me)
        };
        (sum_e / (nf.max(1) as f64), max_e)
    }

    fn substep_dfsph(&mut self, remaining: f64) -> f64 {
        let nf = self.pos.len();
        let nb = self.b_pos.len();
        let want_grad_c = self.p.surface_tension > 0.0;

        if self.neighbors_dirty {
            self.rebuild_neighbors();
        }
        if self.density_dirty {
            self.compute_summation_density_alpha_normals(want_grad_c);
            self.rebuild_adami_csr();
        }
        self.compute_non_pressure_forces();

        let dt = self.compute_adaptive_dt(remaining);
        let dt2 = dt * dt;

        // Predict v* = v + dt * a_np in-place on self.vel
        if self.use_par_simple(nf) {
            let acc_np = &self.acc_np;
            self.vel.par_iter_mut().zip(acc_np.par_iter()).with_min_len(self.step_chunk_len).for_each(|(v, a)| {
                v[0] += dt * a[0];
                v[1] += dt * a[1];
                v[2] += dt * a[2];
            });
        } else {
            for i in 0..nf {
                self.vel[i][0] += dt * self.acc_np[i][0];
                self.vel[i][1] += dt * self.acc_np[i][1];
                self.vel[i][2] += dt * self.acc_np[i][2];
            }
        }

        // Constant-density DFSPH solve (Bender & Koschier 2017) with warm-start & Adami hydrostatic offset
        self.kappa_rho.resize(nf, 0.0);
        self.dk_buf.resize(nf, 0.0);
        self.b_k_prev.resize(nb, 0.0);
        self.b_kappa.resize(nb, 0.0);
        self.b_dk_over_rho0.resize(nb, 0.0);
        for &jb_u32 in &self.wet_b_list {
            let jb = jb_u32 as usize;
            self.b_k_prev[jb] = 0.0;
            self.b_kappa[jb] = 0.0;
        }

        let rho_tgt = self.rho_ref;
        let inv_rho_ref = 1.0 / self.rho_ref;
        let hyd_scale = (self.rho_ref / self.p.rho0) / self.grad_lat;
        let gravity_hyd = [self.p.gravity[0] * hyd_scale, self.p.gravity[1] * hyd_scale, self.p.gravity[2] * hyd_scale];
        let mut omega_rho = 0.50;
        let base_tol = self.p.dfsph_tol.clamp(1e-6, 1e-2);
        // In capillary-dominated regimes, tighten the DFSPH tolerance when dt^2 / (rho * h^2)
        // would otherwise make the Laplace pressure invisible to the default density threshold
        // (preventing skip-then-spike sawtooth pressure at small timesteps).
        let dfsph_tol = if self.p.surface_tension > 0.0 {
            let h = self.kern.h.max(1e-6);
            let l_cap = 6.0 * h;
            let p_cap_est = self.p.surface_tension / l_cap;
            let p_grav_est = self.p.rho0 * dot3(self.p.gravity, self.p.gravity).sqrt() * l_cap;
            if p_cap_est > p_grav_est {
                let tol_cap = (0.05 * p_cap_est * dt2 / (self.p.rho0 * h * h)).max(1e-6);
                base_tol.min(tol_cap)
            } else {
                base_tol
            }
        } else {
            base_tol
        };
        let max_guard = (25.0 * dfsph_tol).max(2.5e-3);
        let warm_scale_rho =
            if self.dt_prev_dfsph > 0.0 { (self.dt_prev_dfsph / dt).clamp(0.25, 1.5) * 0.75 } else { 0.0 };

        let mut kr = std::mem::take(&mut self.kappa_rho);
        kr.resize(nf, 0.0);

        let mut gpu_density_ok = false;
        if !self.gpu_fallback_latched && super::gpu::should_use_gpu(nf) {
            let inp = super::gpu::DfsphGpuInput {
                nf,
                nb,
                fnbr_off: &self.fnbr_off,
                fnbr_j: &self.fnbr_j,
                fnbr_mgw_x: &self.fnbr_mgw_x,
                fnbr_mgw_y: &self.fnbr_mgw_y,
                fnbr_mgw_z: &self.fnbr_mgw_z,
                bnbr_off: &self.bnbr_off,
                bnbr_jb: &self.bnbr_jb,
                bnbr_pgw_x: &self.bnbr_pgw_x,
                bnbr_pgw_y: &self.bnbr_pgw_y,
                bnbr_pgw_z: &self.bnbr_pgw_z,
                wet_b_list: &self.wet_b_list,
                adami_off: &self.adami_off,
                adami_i: &self.adami_i,
                adami_wnorm: &self.adami_wnorm,
                sb_vec: &self.sb_vec,
                cb_val: &self.cb_val,
                pos: &self.pos,
                b_pos: &self.b_pos,
                rho: &self.rho,
                alpha: &self.alpha,
                normal_in: &self.normal_in,
                has_st: self.p.surface_tension > 0.0,
                h: self.kern.h,
                gravity: gravity_hyd,
                rho_tgt,
                inv_rho_ref,
                dt,
                warm_scale: warm_scale_rho,
                tol: dfsph_tol,
                max_guard,
                min_sup: if self.p.dim3 { 16 } else { 8 },
                max_iters: 120,
            };
            let t_gpu = std::time::Instant::now();
            match super::gpu::solve_dfsph_density_gpu(&mut self.gpu_work, &inp, &mut self.vel, &mut kr, &mut self.b_kappa)
            {
                Ok(()) => {
                    self.gpu_busy_secs += t_gpu.elapsed().as_secs_f64();
                    self.gpu_dispatches += 1;
                    for &jb_u32 in &self.wet_b_list {
                        let jb = jb_u32 as usize;
                        self.b_k_prev[jb] = self.b_kappa[jb];
                    }
                    gpu_density_ok = true;
                }
                Err(err) => {
                    self.latch_gpu_fallback("density", &err);
                }
            }
        }

        if !gpu_density_ok {
            self.sync_vel_to_soa();
            let (mut avg_e, mut max_e) = self.eval_rho_star_soa(dt);

            if (avg_e >= dfsph_tol || max_e >= max_guard) && self.dt_prev_dfsph > 0.0 {
                self.xsph_dv.resize(nf, [0.0; 3]);
                self.xsph_dv.copy_from_slice(&self.vel);
                let sc = (self.dt_prev_dfsph / dt).clamp(0.25, 1.5) * 0.75;
                if self.use_par_simple(nf) {
                    self.dk_buf.par_iter_mut().zip(kr.par_iter()).with_min_len(self.step_chunk_len).for_each(
                        |(dk, &k)| {
                            let w = k * sc;
                            *dk = if w.is_finite() && w > 0.0 { w } else { 0.0 };
                        },
                    );
                } else {
                    for i in 0..nf {
                        let w = kr[i] * sc;
                        self.dk_buf[i] = if w.is_finite() && w > 0.0 { w } else { 0.0 };
                    }
                }
                let dk_warm = std::mem::take(&mut self.dk_buf);
                let rs_snap = std::mem::take(&mut self.rho_star_buf);
                self.adami_mirror_dfsph_hyd(&dk_warm, &rs_snap);
                self.rho_star_buf = rs_snap;
                for &jb_u32 in &self.wet_b_list {
                    let jb = jb_u32 as usize;
                    self.b_dk_over_rho0[jb] = self.b_kappa[jb] * inv_rho_ref;
                }
                self.apply_kappa_velocity_update_scaled_soa(&dk_warm, dt);
                let (avg_w, max_w) = self.eval_rho_star_soa(dt);
                if avg_w.is_finite() && max_w.is_finite() && avg_w < avg_e {
                    kr.copy_from_slice(&dk_warm);
                    for &jb_u32 in &self.wet_b_list {
                        let jb = jb_u32 as usize;
                        self.b_k_prev[jb] = self.b_kappa[jb];
                    }
                    avg_e = avg_w;
                    max_e = max_w;
                } else {
                    std::mem::swap(&mut self.vel, &mut self.xsph_dv);
                    self.sync_vel_to_soa();
                    kr.fill(0.0);
                    for &jb_u32 in &self.wet_b_list {
                        self.b_k_prev[jb_u32 as usize] = 0.0;
                    }
                    let (ar, mr) = self.eval_rho_star_soa(dt);
                    avg_e = ar;
                    max_e = mr;
                }
                self.dk_buf = dk_warm;
            } else {
                kr.fill(0.0);
            }

            let mut prev_max_e = max_e;
            for it in 0..120 {
                if avg_e < dfsph_tol
                    && (max_e < max_guard || (it >= 12 && avg_e < 0.5 * dfsph_tol && max_e > 0.98 * prev_max_e))
                {
                    break;
                }
                if self.use_par_simple(nf) {
                    let rho_star = &self.rho_star_buf;
                    let alpha = &self.alpha;
                    self.dk_buf
                        .par_iter_mut()
                        .zip(kr.par_iter_mut())
                        .zip(rho_star.par_iter().zip(alpha.par_iter()))
                        .with_min_len(self.step_chunk_len)
                        .for_each(|((dk, k), (&rs, &al))| {
                            if rs > rho_tgt || *k > 0.0 {
                                let d_raw = omega_rho * (rs - rho_tgt) / dt2 * al;
                                let k_new = (*k + d_raw).max(0.0);
                                *dk = k_new - *k;
                                *k = k_new;
                            } else {
                                *dk = 0.0;
                            }
                        });
                } else {
                    for i in 0..nf {
                        if self.rho_star_buf[i] > rho_tgt || kr[i] > 0.0 {
                            let d_raw = omega_rho * (self.rho_star_buf[i] - rho_tgt) / dt2 * self.alpha[i];
                            let k_new = (kr[i] + d_raw).max(0.0);
                            self.dk_buf[i] = k_new - kr[i];
                            kr[i] = k_new;
                        } else {
                            self.dk_buf[i] = 0.0;
                        }
                    }
                }
                let rs_snap = std::mem::take(&mut self.rho_star_buf);
                self.adami_mirror_dfsph_hyd(&kr, &rs_snap);
                self.rho_star_buf = rs_snap;

                // Incremental boundary pressure update db_kappa / rho_ref over wet boundary particles only
                for &jb_u32 in &self.wet_b_list {
                    let jb = jb_u32 as usize;
                    let bk = self.b_kappa[jb];
                    self.b_dk_over_rho0[jb] = (bk - self.b_k_prev[jb]) * inv_rho_ref;
                    self.b_k_prev[jb] = bk;
                }
                let dk = std::mem::take(&mut self.dk_buf);
                self.apply_kappa_velocity_update_scaled_soa(&dk, dt);
                self.dk_buf = dk;

                let (ae, me) = self.eval_rho_star_soa(dt);
                if ae > avg_e * 1.02 && omega_rho > 0.45 {
                    omega_rho = 0.45;
                }
                prev_max_e = max_e;
                avg_e = ae;
                max_e = me;
            }
            self.sync_soa_to_vel();
        }
        self.dt_prev_dfsph = dt;

        // Accumulate FSI pressure forces from constant-density step (b_kappa holds total mirrored kappa)
        for &jb_u32 in &self.wet_b_list {
            let jb = jb_u32 as usize;
            self.b_kappa[jb] = self.b_k_prev[jb];
        }
        self.accumulate_dfsph_fsi(&kr);
        self.kappa_rho = kr;

        // Drift fluid positions AND advance moving bodies synchronously to t_{n+1}.
        // Run periodic Morton sort BEFORE rebuild_neighbors so neighbor lists and Adami CSR
        // are built once (instead of twice every 16 substeps).
        self.apply_xsph_and_drift(dt);
        self.advance_dynamic_bodies(dt);

        if ((self.substeps_taken + 1) & 15) == 0 {
            self.morton_sort_fluid();
        }
        self.rebuild_neighbors();
        self.compute_summation_density_alpha_normals(want_grad_c);
        self.rebuild_adami_csr();

        // Divergence-free velocity solve (Drho/Dt = 0)
        self.kappa_v.resize(nf, 0.0);
        self.b_kappa.resize(nb, 0.0);
        self.b_dk_over_rho0.resize(nb, 0.0);
        let min_sup = if self.p.dim3 { 16 } else { 8 };
        let mut omega_v = 0.50;
        let mut kv = std::mem::take(&mut self.kappa_v);
        kv.resize(nf, 0.0);

        let warm_scale_div = if self.dt_prev_div > 0.0 { (self.dt_prev_div / dt).clamp(0.25, 1.5) * 0.75 } else { 0.0 };
        let mut gpu_div_ok = false;
        if !self.gpu_fallback_latched && super::gpu::should_use_gpu(nf) {
            let inp = super::gpu::DfsphGpuInput {
                nf,
                nb,
                fnbr_off: &self.fnbr_off,
                fnbr_j: &self.fnbr_j,
                fnbr_mgw_x: &self.fnbr_mgw_x,
                fnbr_mgw_y: &self.fnbr_mgw_y,
                fnbr_mgw_z: &self.fnbr_mgw_z,
                bnbr_off: &self.bnbr_off,
                bnbr_jb: &self.bnbr_jb,
                bnbr_pgw_x: &self.bnbr_pgw_x,
                bnbr_pgw_y: &self.bnbr_pgw_y,
                bnbr_pgw_z: &self.bnbr_pgw_z,
                wet_b_list: &self.wet_b_list,
                adami_off: &self.adami_off,
                adami_i: &self.adami_i,
                adami_wnorm: &self.adami_wnorm,
                sb_vec: &self.sb_vec,
                cb_val: &self.cb_val,
                pos: &self.pos,
                b_pos: &self.b_pos,
                rho: &self.rho,
                alpha: &self.alpha,
                normal_in: &self.normal_in,
                has_st: self.p.surface_tension > 0.0,
                h: self.kern.h,
                gravity: gravity_hyd,
                rho_tgt,
                inv_rho_ref,
                dt,
                warm_scale: warm_scale_div,
                tol: dfsph_tol,
                max_guard,
                min_sup,
                max_iters: 60,
            };
            let t_gpu = std::time::Instant::now();
            match super::gpu::solve_dfsph_divergence_gpu(&mut self.gpu_work, &inp, &mut self.vel, &mut kv) {
                Ok(()) => {
                    self.gpu_busy_secs += t_gpu.elapsed().as_secs_f64();
                    self.gpu_dispatches += 1;
                    gpu_div_ok = true;
                }
                Err(err) => {
                    self.latch_gpu_fallback("divergence", &err);
                }
            }
        }

        if !gpu_div_ok {
            self.sync_vel_to_soa();
            let (mut davg, mut dmax) = self.eval_drho_soa(dt, min_sup);

            if (davg >= dfsph_tol || dmax >= max_guard) && self.dt_prev_div > 0.0 {
                self.xsph_dv.resize(nf, [0.0; 3]);
                self.xsph_dv.copy_from_slice(&self.vel);
                let sc = (self.dt_prev_div / dt).clamp(0.25, 1.5) * 0.75;
                if self.use_par_simple(nf) {
                    let fnbr_off = &self.fnbr_off;
                    let bnbr_off = &self.bnbr_off;
                    self.dk_buf
                        .par_iter_mut()
                        .zip(kv.par_iter())
                        .enumerate()
                        .with_min_len(self.step_chunk_len)
                        .for_each(|(i, (dk, &k))| {
                        let nn = (fnbr_off[i + 1] - fnbr_off[i]) + (bnbr_off[i + 1] - bnbr_off[i]);
                        let w = k * sc;
                        *dk = if nn >= 2 && w.is_finite() && w > 0.0 { w } else { 0.0 };
                    });
                } else {
                    for i in 0..nf {
                        let nn = (self.fnbr_off[i + 1] - self.fnbr_off[i]) + (self.bnbr_off[i + 1] - self.bnbr_off[i]);
                        let w = kv[i] * sc;
                        self.dk_buf[i] = if nn >= 2 && w.is_finite() && w > 0.0 { w } else { 0.0 };
                    }
                }
                let dk_warm = std::mem::take(&mut self.dk_buf);
                self.adami_mirror_kappa(&dk_warm);
                for &jb_u32 in &self.wet_b_list {
                    let jb = jb_u32 as usize;
                    self.b_dk_over_rho0[jb] = self.b_kappa[jb] * inv_rho_ref;
                }
                self.apply_kappa_velocity_update_scaled_soa(&dk_warm, dt);
                let (davg_w, dmax_w) = self.eval_drho_soa(dt, min_sup);
                if davg_w.is_finite() && dmax_w.is_finite() && davg_w < davg {
                    kv.copy_from_slice(&dk_warm);
                    davg = davg_w;
                    dmax = dmax_w;
                } else {
                    std::mem::swap(&mut self.vel, &mut self.xsph_dv);
                    self.sync_vel_to_soa();
                    kv.fill(0.0);
                    let (ad, md) = self.eval_drho_soa(dt, min_sup);
                    davg = ad;
                    dmax = md;
                }
                self.dk_buf = dk_warm;
            } else {
                kv.fill(0.0);
            }

            let mut prev_dmax = dmax;
            for itv in 0..60 {
                if davg < dfsph_tol
                    && (dmax < max_guard || (itv >= 10 && davg < 0.5 * dfsph_tol && dmax > 0.98 * prev_dmax))
                {
                    break;
                }
                if self.use_par_simple(nf) {
                    let fnbr_off = &self.fnbr_off;
                    let bnbr_off = &self.bnbr_off;
                    let rho = &self.rho;
                    let drho = &self.drho_buf;
                    let alpha = &self.alpha;
                    let normal_in = &self.normal_in;
                    let h = self.kern.h;
                    self.dk_buf
                        .par_iter_mut()
                        .zip(kv.par_iter_mut())
                        .enumerate()
                        .with_min_len(self.step_chunk_len)
                        .for_each(|(i, (dk, k))| {
                        let nn = ((fnbr_off[i + 1] - fnbr_off[i]) + (bnbr_off[i + 1] - bnbr_off[i])) as usize;
                        let n_in = if want_grad_c { normal_in.get(i).copied().unwrap_or([0.0; 3]) } else { [0.0; 3] };
                        if is_div_bilateral(nn, rho[i], rho_tgt, min_sup, want_grad_c, n_in, h) {
                            // Bilateral constraint for well-supported interior particles (prevents wake cavitation)
                            let d = omega_v * drho[i] / dt * alpha[i];
                            *dk = d;
                            *k += d;
                        } else if nn >= 2 && (drho[i] > 0.0 || *k > 0.0) {
                            // Unilateral compression-only constraint on near-surface layers (>= 2 neighbors)
                            let d_raw = omega_v * drho[i] / dt * alpha[i];
                            let k_new = (*k + d_raw).max(0.0);
                            *dk = k_new - *k;
                            *k = k_new;
                        } else {
                            *dk = 0.0;
                        }
                    });
                } else {
                    let h = self.kern.h;
                    for i in 0..nf {
                        let nn = ((self.fnbr_off[i + 1] - self.fnbr_off[i]) + (self.bnbr_off[i + 1] - self.bnbr_off[i]))
                            as usize;
                        let n_in =
                            if want_grad_c { self.normal_in.get(i).copied().unwrap_or([0.0; 3]) } else { [0.0; 3] };
                        if is_div_bilateral(nn, self.rho[i], rho_tgt, min_sup, want_grad_c, n_in, h) {
                            // Bilateral constraint for well-supported interior particles (prevents wake cavitation)
                            let d = omega_v * self.drho_buf[i] / dt * self.alpha[i];
                            self.dk_buf[i] = d;
                            kv[i] += d;
                        } else if nn >= 2 && (self.drho_buf[i] > 0.0 || kv[i] > 0.0) {
                            // Unilateral compression-only constraint on near-surface layers (>= 2 neighbors)
                            let d_raw = omega_v * self.drho_buf[i] / dt * self.alpha[i];
                            let k_new = (kv[i] + d_raw).max(0.0);
                            self.dk_buf[i] = k_new - kv[i];
                            kv[i] = k_new;
                        } else {
                            self.dk_buf[i] = 0.0;
                        }
                    }
                }
                let dk = std::mem::take(&mut self.dk_buf);
                self.adami_mirror_kappa(&dk);
                for &jb_u32 in &self.wet_b_list {
                    let jb = jb_u32 as usize;
                    self.b_dk_over_rho0[jb] = self.b_kappa[jb] * inv_rho_ref;
                }
                self.apply_kappa_velocity_update_scaled_soa(&dk, dt);
                self.dk_buf = dk;

                let (ad, md) = self.eval_drho_soa(dt, min_sup);
                if ad > davg * 1.02 && omega_v > 0.45 {
                    omega_v = 0.45;
                }
                prev_dmax = dmax;
                davg = ad;
                dmax = md;
            }
            self.sync_soa_to_vel();
        }
        self.dt_prev_div = dt;

        // Physical DFSPH pressure field calibrated with each particle's instantaneous discrete
        // kernel-gradient quadrature factor `gamma_i` and local density ratio `c_i = rho_i / rho0`:
        //   a_p,i = -rho0 * gamma_i * grad(kappa / rho) = -(1 / rho0) * grad(p)
        //   => p_i = gamma_i * rho0^2 * (kappa_i / rho_i) = (gamma_i / c_i^2) * rho_i * kappa_i.
        // Using instantaneous `gamma_i` eliminates the ~1.5-2.0% under-prediction once particles
        // relax off a cold Cartesian grid into quasi-hexagonal (2D) or FCC-like (3D) packing,
        // while reducing identically to `grad_lat / c_lat^2` on a Cartesian lattice and blending
        // smoothly back to `grad_lat / c_lat^2` across under-supported free-surface layers.
        let c_lat = self.rho_ref / self.p.rho0;
        let p_scale_lat = self.grad_lat / (c_lat * c_lat);
        let inv_rho0 = 1.0 / self.p.rho0;
        let inv_rho_ref = 1.0 / self.rho_ref;
        let gamma_lo = 0.5 * self.grad_lat;
        let gamma_hi = 1.5 * self.grad_lat;
        let local_p_scale = |r: f64, g_raw: f64| -> f64 {
            let s = r * inv_rho_ref;
            if s > 0.80 {
                let g_loc = g_raw.clamp(gamma_lo, gamma_hi);
                let c_i = (r * inv_rho0).max(0.5);
                let ps_loc = g_loc / (c_i * c_i);
                if s >= 0.95 {
                    ps_loc
                } else {
                    let w = (s - 0.80) / 0.15;
                    p_scale_lat + w * (ps_loc - p_scale_lat)
                }
            } else {
                p_scale_lat
            }
        };
        self.pressure.resize(nf, 0.0);
        if self.use_par_simple(nf) {
            let rho = &self.rho;
            let grad_gamma = &self.grad_gamma;
            let kappa_rho = &self.kappa_rho;
            self.pressure
                .par_iter_mut()
                .zip(rho.par_iter().zip(grad_gamma.par_iter()))
                .zip(kappa_rho.par_iter().zip(kv.par_iter()))
                .with_min_len(self.step_chunk_len)
                .for_each(|((p, (&r, &g_raw)), (&kr_i, &kv_i))| {
                    *p = (local_p_scale(r, g_raw) * r * (kr_i + kv_i)).max(0.0);
                });
        } else {
            for i in 0..nf {
                let ps = local_p_scale(self.rho[i], self.grad_gamma[i]);
                self.pressure[i] = (ps * self.rho[i] * (self.kappa_rho[i] + kv[i])).max(0.0);
            }
        }
        self.adami_mirror_kappa(&kv);
        self.accumulate_dfsph_fsi(&kv);
        self.kappa_v = kv;

        self.step_thermal(dt);
        dt
    }

    fn adami_mirror_wcsph(&mut self) {
        let nb = self.b_pos.len();
        let rho0 = self.p.rho0;
        let tait_b = self.tait_b;
        self.b_kappa.resize(nb, 0.0);
        self.b_kappa.fill(0.0);
        self.b_rho.resize(nb, rho0);
        self.b_rho.fill(rho0);
        self.b_p_over_rho2.resize(nb, 0.0);
        self.b_p_over_rho2.fill(0.0);

        let n_wet = self.wet_b_list.len();
        if n_wet == 0 {
            return;
        }
        self.wet_bk_scratch.resize(n_wet, 0.0);
        let g = self.p.gravity;
        let thermal_buoy = self.p.thermal && self.p.buoyancy && self.p.beta_th != 0.0;
        let beta_th = self.p.beta_th;
        let t0 = self.p.t0;
        let dim3 = self.p.dim3;
        let pos = &self.pos;
        let rho = &self.rho;
        let pressure = &self.pressure;
        let temp = &self.temp;
        let b_pos = &self.b_pos;
        let b_body = &self.b_body;
        let bodies = &self.bodies;
        let body_acc_lin = &self.body_acc_lin;
        let body_alpha_ang = &self.body_alpha_ang;
        let wet_b_list = &self.wet_b_list;
        let adami_off = &self.adami_off;
        let adami_i = &self.adami_i;
        let adami_wnorm = &self.adami_wnorm;

        let work = |(k, out): (usize, &mut f64)| {
            let jb = wet_b_list[k] as usize;
            let bp = b_pos[jb];
            let a_b = body_point_accel(b_body[jb] as usize, bp, bodies, body_acc_lin, body_alpha_ang, dim3);
            let s = adami_off[k] as usize;
            let e = adami_off[k + 1] as usize;
            let mut acc = 0.0f64;
            for slot in s..e {
                let i = adami_i[slot] as usize;
                let fp = pos[i];
                let fac = if thermal_buoy { 1.0 - beta_th * (temp[i] - t0) } else { 1.0 };
                let hyd = rho[i]
                    * ((fac * g[0] - a_b[0]) * (bp[0] - fp[0])
                        + (fac * g[1] - a_b[1]) * (bp[1] - fp[1])
                        + (fac * g[2] - a_b[2]) * (bp[2] - fp[2]));
                acc += (adami_wnorm[slot] as f64) * (pressure[i] + hyd);
            }
            *out = acc.max(0.0);
        };

        if self.use_par_wet(n_wet) {
            let chunk_len = Self::compute_chunk_len(n_wet, self.step_threads);
            self.wet_bk_scratch.par_iter_mut().enumerate().with_min_len(chunk_len).for_each(work);
        } else {
            self.wet_bk_scratch.iter_mut().enumerate().for_each(work);
        }
        for (k, &jb_u32) in self.wet_b_list.iter().enumerate() {
            let jb = jb_u32 as usize;
            let pb = self.wet_bk_scratch[k];
            let rb = rho0 * (pb / tait_b + 1.0).powf(1.0 / 7.0);
            self.b_kappa[jb] = pb;
            self.b_rho[jb] = rb;
            self.b_p_over_rho2[jb] = pb / (rb * rb);
        }
    }

    fn substep_wcsph(&mut self, remaining: f64) -> f64 {
        let nf = self.pos.len();
        let nbodies = self.bodies.len();
        if self.neighbors_dirty {
            self.rebuild_neighbors();
            self.rebuild_adami_csr();
        }
        if self.p.surface_tension > 0.0 {
            self.compute_grad_c_only();
            self.prepare_csf_forces();
        }

        self.compute_adami_boundary_velocity();
        self.compute_carreau_yasuda_viscosity();

        // Tait EOS pressure p = max(B * ((rho/rho0)^7 - 1), 0) and precomputed p / rho^2
        let rho0 = self.p.rho0;
        let tait_b = self.tait_b;
        self.pressure.resize(nf, 0.0);
        self.p_over_rho2.resize(nf, 0.0);
        for i in 0..nf {
            let ri = self.rho[i];
            let ratio = (ri / rho0).max(0.5);
            let pi = (tait_b * (ratio.powi(7) - 1.0)).max(0.0);
            self.pressure[i] = pi;
            self.p_over_rho2[i] = pi / (ri * ri);
        }
        self.adami_mirror_wcsph();

        // Fused pass: gravity + buoyancy + viscosity + AV + CSF + Tait pressure gradient + FSI
        self.acc_np.resize(nf, [0.0; 3]);
        self.step_ft_buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
        self.step_ft_buf.fill(([0.0; 3], [0.0; 3]));

        {
            let p_mass = &self.p_mass;
            let h = self.kern.h;
            let r_sup = self.kern.r_sup;
            let eta2 = 0.01 * h * h;
            let g = self.p.gravity;
            let thermal_buoy = self.p.thermal && self.p.buoyancy && self.p.beta_th != 0.0;
            let beta_th = self.p.beta_th;
            let t0 = self.p.t0;
            let alpha_av = self.p.alpha_visc;
            let c0 = self.c0_eff;
            let sigma = self.p.surface_tension;
            let cos_theta = (self.p.contact_angle_deg.to_radians()).cos();
            let st_base = sigma / (rho0 * r_sup * r_sup);
            let is_newtonian = matches!(self.p.rheology, RheologyMode::Newtonian);
            let nu_const = self.p.nu;

            let pos = &self.pos;
            let vel = &self.vel;
            let rho = &self.rho;
            let pr = &self.p_over_rho2;
            let temp = &self.temp;
            let nu_eff = &self.nu_eff;
            let csf_acc = &self.csf_acc;
            let b_pos = &self.b_pos;
            let b_psi = &self.b_psi;
            let b_vel_extrap = &self.b_vel_extrap;
            let b_pr = &self.b_p_over_rho2;
            let b_body = &self.b_body;
            let bodies = &self.bodies;
            let kern = &self.kern;
            let fnbr_off = &self.fnbr_off;
            let fnbr_j = &self.fnbr_j;
            let fnbr_mgw_x = &self.fnbr_mgw_x;
            let fnbr_mgw_y = &self.fnbr_mgw_y;
            let fnbr_mgw_z = &self.fnbr_mgw_z;
            let fnbr_m_visc = &self.fnbr_m_visc;
            let bnbr_off = &self.bnbr_off;
            let bnbr_jb = &self.bnbr_jb;
            let bnbr_pgw_x = &self.bnbr_pgw_x;
            let bnbr_pgw_y = &self.bnbr_pgw_y;
            let bnbr_pgw_z = &self.bnbr_pgw_z;
            let bnbr_m_visc = &self.bnbr_m_visc;

            let calc_i = |i: usize, loc_ft: Option<&mut [([f64; 3], [f64; 3])]>| -> [f64; 3] {
                let mut ax = g[0];
                let mut ay = g[1];
                let mut az = g[2];
                if thermal_buoy {
                    let fac = -beta_th * (temp[i] - t0);
                    ax += fac * g[0];
                    ay += fac * g[1];
                    az += fac * g[2];
                }
                if sigma > 0.0 {
                    let a_st = csf_acc[i];
                    ax += a_st[0];
                    ay += a_st[1];
                    az += a_st[2];
                }

                let mi = p_mass[i];
                let pi = pos[i];
                let vi = vel[i];
                let ri = rho[i];
                let pr_i = pr[i];
                let nui = if is_newtonian { nu_const } else { nu_eff[i] };
                let mui = ri * nui;

                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    let rj = rho[j];
                    let gx = fnbr_mgw_x[slot] as f64;
                    let gy = fnbr_mgw_y[slot] as f64;
                    let gz = fnbr_mgw_z[slot] as f64;

                    // Tait pressure gradient
                    let pc = pr_i + pr[j];
                    ax -= pc * gx;
                    ay -= pc * gy;
                    az -= pc * gz;

                    // Morris viscosity
                    let nuj = if is_newtonian { nu_const } else { nu_eff[j] };
                    let muj = rj * nuj;
                    let vj = vel[j];
                    let dv = [vi[0] - vj[0], vi[1] - vj[1], vi[2] - vj[2]];
                    let mu_sum = mui + muj;
                    if mu_sum > 1e-24 {
                        let vfac = ((fnbr_m_visc[slot] as f64) / (ri * rj)) * (4.0 * mui * muj / mu_sum);
                        ax += vfac * dv[0];
                        ay += vfac * dv[1];
                        az += vfac * dv[2];
                    }

                    // Monaghan artificial viscosity
                    if alpha_av > 0.0 {
                        let pj = pos[j];
                        let rv = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                        let vr = dot3(dv, rv);
                        if vr < 0.0 {
                            let r2 = dot3(rv, rv);
                            let mu_ij = h * vr / (r2 + eta2);
                            let pi_ij = -alpha_av * c0 * mu_ij / (0.5 * (ri + rj));
                            ax -= pi_ij * gx;
                            ay -= pi_ij * gy;
                            az -= pi_ij * gz;
                        }
                    }
                }

                let bs = bnbr_off[i] as usize;
                let be = bnbr_off[i + 1] as usize;
                if let Some(ft_arr) = loc_ft {
                    for slot in bs..be {
                        let jb = bnbr_jb[slot] as usize;
                        let pc = pr_i + b_pr[jb];
                        let mut abx = -pc * (bnbr_pgw_x[slot] as f64);
                        let mut aby = -pc * (bnbr_pgw_y[slot] as f64);
                        let mut abz = -pc * (bnbr_pgw_z[slot] as f64);

                        let vb = b_vel_extrap[jb];
                        let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                        let vfac = ((bnbr_m_visc[slot] as f64) / (ri * rho0)) * (2.0 * mui);
                        abx += vfac * dv[0];
                        aby += vfac * dv[1];
                        abz += vfac * dv[2];

                        let b_idx = b_body[jb] as usize;
                        if sigma > 0.0 && cos_theta.abs() > 1e-6 {
                            let adh_scale = bodies.get(b_idx).map_or(1.0, |b| b.adhesion);
                            if adh_scale > 0.0 {
                                let xb = b_pos[jb];
                                let rv = [pi[0] - xb[0], pi[1] - xb[1], pi[2] - xb[2]];
                                let r = dot3(rv, rv).sqrt();
                                let a_val = kern.adhesion(r);
                                if a_val > 0.0 && r > 1e-12 {
                                    let beta = adh_scale * cos_theta;
                                    let f_adh = -beta * st_base * (b_psi[jb] / rho0) * a_val / r;
                                    abx += f_adh * rv[0];
                                    aby += f_adh * rv[1];
                                    abz += f_adh * rv[2];
                                }
                            }
                        }

                        ax += abx;
                        ay += aby;
                        az += abz;

                        if b_idx < nbodies {
                            let f_b = [-mi * abx, -mi * aby, -mi * abz];
                            accumulate_ft(ft_arr, b_idx, f_b, b_pos[jb], bodies[b_idx].pos);
                        }
                    }
                } else {
                    for slot in bs..be {
                        let jb = bnbr_jb[slot] as usize;
                        let pc = pr_i + b_pr[jb];
                        ax -= pc * (bnbr_pgw_x[slot] as f64);
                        ay -= pc * (bnbr_pgw_y[slot] as f64);
                        az -= pc * (bnbr_pgw_z[slot] as f64);

                        let vb = b_vel_extrap[jb];
                        let dv = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                        let vfac = ((bnbr_m_visc[slot] as f64) / (ri * rho0)) * (2.0 * mui);
                        ax += vfac * dv[0];
                        ay += vfac * dv[1];
                        az += vfac * dv[2];

                        if sigma > 0.0 && cos_theta.abs() > 1e-6 {
                            let xb = b_pos[jb];
                            let rv = [pi[0] - xb[0], pi[1] - xb[1], pi[2] - xb[2]];
                            let r = dot3(rv, rv).sqrt();
                            let a_val = kern.adhesion(r);
                            if a_val > 0.0 && r > 1e-12 {
                                let f_adh = -cos_theta * st_base * (b_psi[jb] / rho0) * a_val / r;
                                ax += f_adh * rv[0];
                                ay += f_adh * rv[1];
                                az += f_adh * rv[2];
                            }
                        }
                    }
                }
                [ax, ay, az]
            };

            let use_par = self.use_par_fluid(nf);
            let step_chunk_len = self.step_chunk_len;
            let step_threads = self.step_threads;
            if nbodies == 0 {
                if use_par {
                    self.acc_np
                        .par_iter_mut()
                        .enumerate()
                        .with_min_len(step_chunk_len)
                        .for_each(|(i, a)| *a = calc_i(i, None));
                } else {
                    self.acc_np.iter_mut().enumerate().for_each(|(i, a)| *a = calc_i(i, None));
                }
            } else if use_par {
                let n_blocks = nf.div_ceil(DET_REDUCE_BLOCK);
                let block_min_len = Self::compute_block_min_len(n_blocks, step_threads);
                self.ft_chunks.resize_with(n_blocks, Vec::new);
                for buf in &mut self.ft_chunks[..n_blocks] {
                    buf.resize(nbodies, ([0.0; 3], [0.0; 3]));
                    buf.fill(([0.0; 3], [0.0; 3]));
                }
                self.acc_np
                    .par_chunks_mut(DET_REDUCE_BLOCK)
                    .zip(self.ft_chunks[..n_blocks].par_iter_mut())
                    .enumerate()
                    .with_min_len(block_min_len)
                    .for_each(|(b_idx, (acc_c, loc_ft))| {
                        let base = b_idx * DET_REDUCE_BLOCK;
                        for (local_i, acc_i) in acc_c.iter_mut().enumerate() {
                            *acc_i = calc_i(base + local_i, Some(loc_ft.as_mut_slice()));
                        }
                    });
                for loc_ft in &self.ft_chunks[..n_blocks] {
                    for k in 0..nbodies {
                        for c in 0..3 {
                            self.step_ft_buf[k].0[c] += loc_ft[k].0[c];
                            self.step_ft_buf[k].1[c] += loc_ft[k].1[c];
                        }
                    }
                }
            } else {
                let block_ft = &mut self.ft_block_scratch;
                block_ft.resize(nbodies, ([0.0; 3], [0.0; 3]));
                let step_ft = &mut self.step_ft_buf;
                for (b_idx, acc_c) in self.acc_np.chunks_mut(DET_REDUCE_BLOCK).enumerate() {
                    block_ft.fill(([0.0; 3], [0.0; 3]));
                    let base = b_idx * DET_REDUCE_BLOCK;
                    for (local_i, acc_i) in acc_c.iter_mut().enumerate() {
                        *acc_i = calc_i(base + local_i, Some(block_ft.as_mut_slice()));
                    }
                    for k in 0..nbodies {
                        for c in 0..3 {
                            step_ft[k].0[c] += block_ft[k].0[c];
                            step_ft[k].1[c] += block_ft[k].1[c];
                        }
                    }
                }
            }
        }

        let dt = self.compute_adaptive_dt(remaining);

        // Symplectic Euler: kick velocity FIRST so continuity uses updated vel_{n+1}
        for i in 0..nf {
            self.vel[i][0] += dt * self.acc_np[i][0];
            self.vel[i][1] += dt * self.acc_np[i][1];
            self.vel[i][2] += dt * self.acc_np[i][2];
        }

        let delta = self.p.delta_sph.max(0.0);
        if delta > 0.0 {
            self.grad_rho_buf.resize(nf, [0.0; 3]);
            let pos = &self.pos;
            let rho = &self.rho;
            let fnbr_off = &self.fnbr_off;
            let fnbr_j = &self.fnbr_j;
            let fnbr_mgw_x = &self.fnbr_mgw_x;
            let fnbr_mgw_y = &self.fnbr_mgw_y;
            let fnbr_mgw_z = &self.fnbr_mgw_z;
            let dim3 = self.p.dim3;

            let work_grad = |(i, gr_out): (usize, &mut [f64; 3])| {
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                let min_n = if dim3 { 4 } else { 3 };
                if fe - fs < min_n {
                    *gr_out = [0.0; 3];
                    return;
                }
                let pi = pos[i];
                let ri = rho[i];
                let mut m_cor = [[0.0f64; 3]; 3];
                let mut gr = [0.0f64; 3];
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    let rj = rho[j];
                    let inv_rj = 1.0 / rj;
                    let gwx = (fnbr_mgw_x[slot] as f64) * inv_rj;
                    let gwy = (fnbr_mgw_y[slot] as f64) * inv_rj;
                    let gwz = (fnbr_mgw_z[slot] as f64) * inv_rj;
                    let pj = pos[j];
                    let dx_ji = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                    let dr = rj - ri;
                    gr[0] += dr * gwx;
                    gr[1] += dr * gwy;
                    gr[2] += dr * gwz;
                    for k in 0..3 {
                        m_cor[k][0] += dx_ji[k] * gwx;
                        m_cor[k][1] += dx_ji[k] * gwy;
                        m_cor[k][2] += dx_ji[k] * gwz;
                    }
                }
                *gr_out = if dim3 {
                    if let Some(inv_m) = invert_3x3_sym(m_cor) {
                        [
                            inv_m[0][0] * gr[0] + inv_m[0][1] * gr[1] + inv_m[0][2] * gr[2],
                            inv_m[1][0] * gr[0] + inv_m[1][1] * gr[1] + inv_m[1][2] * gr[2],
                            inv_m[2][0] * gr[0] + inv_m[2][1] * gr[1] + inv_m[2][2] * gr[2],
                        ]
                    } else {
                        [0.0; 3]
                    }
                } else if let Some(inv_m) = invert_2x2_spd(m_cor[0][0], m_cor[0][1], m_cor[1][1]) {
                    [inv_m[0][0] * gr[0] + inv_m[0][1] * gr[1], inv_m[1][0] * gr[0] + inv_m[1][1] * gr[1], 0.0]
                } else {
                    [0.0; 3]
                };
            };

            if self.use_par_fluid(nf) {
                self.grad_rho_buf.par_iter_mut().enumerate().with_min_len(self.step_chunk_len).for_each(work_grad);
            } else {
                self.grad_rho_buf.iter_mut().enumerate().for_each(work_grad);
            }
        }

        // Continuity equation + Antuono et al. (2010) renormalized density diffusion
        self.drho_wcsph.resize(nf, 0.0);
        {
            let h = self.kern.h;
            let c0 = self.c0_eff;
            let pos = &self.pos;
            let rho = &self.rho;
            let vel = &self.vel;
            let grad_rho = &self.grad_rho_buf;
            let sb_vec = &self.sb_vec;
            let cb_val = &self.cb_val;
            let fnbr_off = &self.fnbr_off;
            let fnbr_j = &self.fnbr_j;
            let fnbr_mgw_x = &self.fnbr_mgw_x;
            let fnbr_mgw_y = &self.fnbr_mgw_y;
            let fnbr_mgw_z = &self.fnbr_mgw_z;
            let fnbr_m_visc = &self.fnbr_m_visc;
            let inv_rho0 = 1.0 / rho0;
            let diff_fac = 2.0 * delta * h * c0;

            let work_drho = |(i, dr_out): (usize, &mut f64)| {
                let pi = pos[i];
                let vi = vel[i];
                let ri = rho[i];
                let gi = if delta > 0.0 { grad_rho[i] } else { [0.0; 3] };
                let sb = sb_vec[i];
                let mut s = ri * inv_rho0 * (vi[0] * sb[0] + vi[1] * sb[1] + vi[2] * sb[2] - cb_val[i]);
                let fs = fnbr_off[i] as usize;
                let fe = fnbr_off[i + 1] as usize;
                for slot in fs..fe {
                    let j = fnbr_j[slot] as usize;
                    let rj = rho[j];
                    let vj = vel[j];
                    let dv_dot_mgw = (vi[0] - vj[0]) * (fnbr_mgw_x[slot] as f64)
                        + (vi[1] - vj[1]) * (fnbr_mgw_y[slot] as f64)
                        + (vi[2] - vj[2]) * (fnbr_mgw_z[slot] as f64);
                    s += (ri / rj) * dv_dot_mgw;
                    if delta > 0.0 {
                        let pj = pos[j];
                        let gj = grad_rho[j];
                        let corr = 0.5
                            * ((gi[0] + gj[0]) * (pi[0] - pj[0])
                                + (gi[1] + gj[1]) * (pi[1] - pj[1])
                                + (gi[2] + gj[2]) * (pi[2] - pj[2]));
                        s += diff_fac * ((fnbr_m_visc[slot] as f64) / rj) * ((ri - rj) - corr);
                    }
                }
                *dr_out = s;
            };

            if self.use_par_fluid(nf) {
                self.drho_wcsph.par_iter_mut().enumerate().with_min_len(self.step_chunk_len).for_each(work_drho);
            } else {
                self.drho_wcsph.iter_mut().enumerate().for_each(work_drho);
            }
        }

        for i in 0..nf {
            self.rho[i] = (self.rho[i] + dt * self.drho_wcsph[i]).clamp(0.5 * rho0, 1.5 * rho0);
        }
        self.apply_xsph_and_drift(dt);
        self.advance_dynamic_bodies(dt);
        self.step_thermal(dt);
        dt
    }

    /// Shepard-normalized SPH interpolation at an arbitrary probe location `q` using the domain smoothing length `h`.
    pub fn sample_probe(&self, q: [f64; 3]) -> ProbeSample {
        self.sample_probe_scaled(q, 1.0)
    }

    /// Shepard-normalized SPH interpolation at `q` with an adjustable kernel smoothing scale `radius_scale * h`
    /// (clamped to `[0.5, 3.0]`). Values `< 1` sharpen local peaks; values `> 1` smooth noisy splashes.
    pub fn sample_probe_scaled(&self, q: [f64; 3], radius_scale: f64) -> ProbeSample {
        let mut s = ProbeSample { pos: q, temp: self.p.t0, ..Default::default() };
        if self.pos.is_empty() {
            return s;
        }
        let scale = if radius_scale.is_finite() { radius_scale.clamp(0.5, 3.0) } else { 1.0 };
        let q = if self.p.dim3 { q } else { [q[0], q[1], 0.0] };
        let mut w_tot = 0.0;
        let mut vw_sum = 0.0;
        let mut v_acc = [0.0f64; 3];
        let mut p_acc = 0.0;
        let mut t_acc = 0.0;
        let mut r_acc = 0.0;

        let pkern = if (scale - 1.0).abs() < 1e-3 {
            self.kern
        } else {
            Kernel::new(self.kern.kind, self.p.dim3, self.kern.h * scale)
        };

        let mut accum = |j: usize, r2: f64| {
            let w = pkern.w(r2.sqrt());
            if w > 0.0 {
                let vw = (self.p_mass[j] / self.rho[j]) * w;
                vw_sum += vw;
                w_tot += w;
                v_acc[0] += vw * self.vel[j][0];
                v_acc[1] += vw * self.vel[j][1];
                v_acc[2] += vw * self.vel[j][2];
                p_acc += vw * self.pressure[j];
                t_acc += vw * self.temp[j];
                r_acc += vw * self.rho[j];
            }
        };

        if pkern.r_sup <= self.kern.r_sup * (1.0 + 1e-9) {
            self.fluid_grid.for_each_neighbor(&self.pos, q, pkern.r_sup2, |j, _, r2| accum(j, r2));
        } else {
            self.fluid_grid.for_each_neighbor_radius(&self.pos, q, pkern.r_sup, |j, _, r2| accum(j, r2));
        }
        if vw_sum > 1e-12 && w_tot > 0.0 {
            let inv = 1.0 / vw_sum;
            s.vel = [v_acc[0] * inv, v_acc[1] * inv, v_acc[2] * inv];
            s.pressure = p_acc * inv;
            s.temp = t_acc * inv;
            s.rho = r_acc * inv;
            s.phi = vw_sum.clamp(0.0, 1.0);
        }
        s
    }

    pub fn total_mass(&self) -> f64 {
        self.p_mass.iter().sum()
    }

    pub fn total_volume(&self) -> f64 {
        self.total_mass() / self.p.rho0.max(1e-9)
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.p_mass.iter().zip(self.vel.iter()).map(|(&m, v)| m * dot3(*v, *v)).sum::<f64>()
    }

    /// Mean positive relative density error `mean(max(0, (rho_i - rho0) / rho0))` [-].
    pub fn density_error(&self) -> f64 {
        let nf = self.rho.len();
        if nf == 0 || self.p.rho0 <= 0.0 {
            return 0.0;
        }
        let inv_rho0 = 1.0 / self.p.rho0;
        let sum: f64 = self.rho.iter().map(|&r| ((r - self.p.rho0) * inv_rho0).max(0.0)).sum();
        sum / (nf as f64)
    }

    /// Mass-weighted center of mass `(sum m_i x_i) / (sum m_i)` [m] in solver coordinates.
    pub fn center_of_mass(&self) -> [f64; 3] {
        let mut m_tot = 0.0_f64;
        let mut s = [0.0_f64; 3];
        for (&m, p) in self.p_mass.iter().zip(self.pos.iter()) {
            m_tot += m;
            s[0] += m * p[0];
            s[1] += m * p[1];
            s[2] += m * p[2];
        }
        if m_tot > 0.0 {
            let inv = 1.0 / m_tot;
            [s[0] * inv, s[1] * inv, s[2] * inv]
        } else {
            [0.0; 3]
        }
    }

    /// Splat fluid & solid fields onto a regular 2D slice (`w x h`) using Shepard-normalized SPH kernels.
    pub fn splat_plane(
        &self,
        w: usize,
        h: usize,
        origin_ab: [f64; 2],
        cell_ab: [f64; 2],
        axes: [usize; 3],
        plane_at: f64,
        want_thermal: bool,
        ua: &mut [f32],
        ub: &mut [f32],
        un: &mut [f32],
        p_out: &mut [f32],
        t_out: &mut [f32],
        solid: &mut [u8],
        phi_out: &mut [f32],
    ) {
        let len = w * h;
        let use_thermal = want_thermal && t_out.len() >= len;
        ua.fill(0.0);
        ub.fill(0.0);
        un.fill(0.0);
        p_out.fill(0.0);
        if use_thermal {
            t_out.fill(self.p.t0 as f32);
        }
        solid.fill(0);
        phi_out.fill(0.0);
        if len == 0 || (self.pos.is_empty() && self.b_pos.is_empty()) {
            return;
        }

        let mut cache = self.splat_cache.lock().unwrap_or_else(|e| e.into_inner());
        let SplatCache { plane_key, plane_static_solid, w_acc, c0_acc, c1_acc, c2_acc, p_acc, t_acc, .. } = &mut *cache;

        w_acc.resize(len, 0.0);
        w_acc.fill(0.0);
        c0_acc.resize(len, 0.0);
        c0_acc.fill(0.0);
        c1_acc.resize(len, 0.0);
        c1_acc.fill(0.0);
        c2_acc.resize(len, 0.0);
        c2_acc.fill(0.0);
        p_acc.resize(len, 0.0);
        p_acc.fill(0.0);
        if use_thermal {
            t_acc.resize(len, 0.0);
            t_acc.fill(0.0);
        }

        let r_splat = self.kern.r_sup.max(1.2 * cell_ab[0].max(cell_ab[1]));
        let skern = Kernel::new(self.kern.kind, self.p.dim3, 0.5 * r_splat);
        let r_sup2 = skern.r_sup2;
        let inv_dx = 1.0 / cell_ab[0].max(1e-12);
        let inv_dy = 1.0 / cell_ab[1].max(1e-12);
        let slice_half_thick = if self.p.dim3 { r_splat } else { 1.0 };
        let dim3 = self.p.dim3;

        let splat_threads = crate::exec::threads_for(len, PAR_SPLAT_CELLS_PER_THREAD);
        let n_bands = if splat_threads > 1 { splat_threads.min(h.max(1)) } else { 1 };
        let band_h = (h + n_bands - 1) / n_bands.max(1);
        let actual_bands = (h + band_h - 1) / band_h.max(1);

        struct PlaneBand<'a> {
            j0: usize,
            j1: usize,
            w_acc: &'a mut [f32],
            ua_acc: &'a mut [f32],
            ub_acc: &'a mut [f32],
            un_acc: &'a mut [f32],
            p_acc: &'a mut [f32],
            t_acc: Option<&'a mut [f32]>,
            ua: &'a mut [f32],
            ub: &'a mut [f32],
            un: &'a mut [f32],
            p_out: &'a mut [f32],
            t_out: Option<&'a mut [f32]>,
            phi_out: &'a mut [f32],
        }

        let mut bands = Vec::with_capacity(actual_bands);
        let mut empty_ta: [f32; 0] = [];
        let mut empty_to: [f32; 0] = [];
        let mut r_wa = w_acc.as_mut_slice();
        let mut r_c0 = c0_acc.as_mut_slice();
        let mut r_c1 = c1_acc.as_mut_slice();
        let mut r_c2 = c2_acc.as_mut_slice();
        let mut r_pa = p_acc.as_mut_slice();
        let mut r_ta = if use_thermal { t_acc.as_mut_slice() } else { &mut empty_ta[..] };
        let mut r_ua = ua;
        let mut r_ub = ub;
        let mut r_un = un;
        let mut r_po = p_out;
        let mut r_to = if use_thermal { t_out } else { &mut empty_to[..] };
        let mut r_ph = phi_out;

        for b_idx in 0..actual_bands {
            let j0 = b_idx * band_h;
            let j1 = (j0 + band_h).min(h);
            let cnt = (j1 - j0) * w;
            let (swa, nwa) = r_wa.split_at_mut(cnt);
            r_wa = nwa;
            let (sc0, nc0) = r_c0.split_at_mut(cnt);
            r_c0 = nc0;
            let (sc1, nc1) = r_c1.split_at_mut(cnt);
            r_c1 = nc1;
            let (sc2, nc2) = r_c2.split_at_mut(cnt);
            r_c2 = nc2;
            let (spa, npa) = r_pa.split_at_mut(cnt);
            r_pa = npa;
            let sta = if use_thermal {
                let (s, n) = r_ta.split_at_mut(cnt);
                r_ta = n;
                Some(s)
            } else {
                None
            };
            let (sua, nua) = r_ua.split_at_mut(cnt);
            r_ua = nua;
            let (sub, nub) = r_ub.split_at_mut(cnt);
            r_ub = nub;
            let (sun, nun) = r_un.split_at_mut(cnt);
            r_un = nun;
            let (spo, npo) = r_po.split_at_mut(cnt);
            r_po = npo;
            let sto = if use_thermal {
                let (s, n) = r_to.split_at_mut(cnt);
                r_to = n;
                Some(s)
            } else {
                None
            };
            let (sph, nph) = r_ph.split_at_mut(cnt);
            r_ph = nph;
            bands.push(PlaneBand {
                j0,
                j1,
                w_acc: swa,
                ua_acc: sc0,
                ub_acc: sc1,
                un_acc: sc2,
                p_acc: spa,
                t_acc: sta,
                ua: sua,
                ub: sub,
                un: sun,
                p_out: spo,
                t_out: sto,
                phi_out: sph,
            });
        }

        let pos_arr = &self.pos;
        let p_mass = &self.p_mass;
        let rho = &self.rho;
        let vel = &self.vel;
        let pressure = &self.pressure;
        let temp = &self.temp;

        let run_band = |mut band: PlaneBand<'_>| {
            let y_band_lo = origin_ab[1] + (band.j0 as f64) * cell_ab[1] - r_splat;
            let y_band_hi = origin_ab[1] + (band.j1 as f64) * cell_ab[1] + r_splat;

            for (k, &pos) in pos_arr.iter().enumerate() {
                let pb = if dim3 { pos[axes[1]] } else { pos[1] };
                if pb < y_band_lo || pb > y_band_hi {
                    continue;
                }
                let dn = if dim3 { (pos[axes[2]] - plane_at).abs() } else { 0.0 };
                if dn >= slice_half_thick {
                    continue;
                }
                let dn2 = dn * dn;
                if dn2 >= r_sup2 {
                    continue;
                }
                let r_ab = (r_sup2 - dn2).sqrt();
                let ib0 = ((pb - r_ab - origin_ab[1]) * inv_dy).floor().max(band.j0 as f64) as usize;
                let ib1 = ((pb + r_ab - origin_ab[1]) * inv_dy).ceil().min((band.j1 - 1) as f64) as isize;
                if ib1 < ib0 as isize {
                    continue;
                }

                let pa = if dim3 { pos[axes[0]] } else { pos[0] };
                let vol_k = p_mass[k] / rho[k];
                let vk = vel[k];
                let (va, vb, vn) = if dim3 {
                    (vk[axes[0]] as f32, vk[axes[1]] as f32, vk[axes[2]] as f32)
                } else {
                    (vk[0] as f32, vk[1] as f32, 0.0f32)
                };
                let pk = pressure[k] as f32;
                let tk = temp[k] as f32;

                for j in ib0..=(ib1 as usize) {
                    let y = origin_ab[1] + (j as f64 + 0.5) * cell_ab[1];
                    let dy = y - pb;
                    let dy2_dn2 = dy * dy + dn2;
                    if dy2_dn2 >= r_sup2 {
                        continue;
                    }
                    let rx_max = (r_sup2 - dy2_dn2).sqrt();
                    let ia0 = ((pa - rx_max - origin_ab[0]) * inv_dx).floor().max(0.0) as usize;
                    let ia1 = ((pa + rx_max - origin_ab[0]) * inv_dx).ceil().min((w - 1) as f64) as isize;
                    if ia1 < ia0 as isize {
                        continue;
                    }
                    let row = (j - band.j0) * w;
                    for i in ia0..=(ia1 as usize) {
                        let x = origin_ab[0] + (i as f64 + 0.5) * cell_ab[0];
                        let dx = x - pa;
                        let r2 = dx * dx + dy2_dn2;
                        if r2 < r_sup2 {
                            let vw = (vol_k * skern.w(r2.sqrt())) as f32;
                            if vw > 0.0 {
                                let idx = row + i;
                                band.w_acc[idx] += vw;
                                band.ua_acc[idx] += vw * va;
                                band.ub_acc[idx] += vw * vb;
                                band.un_acc[idx] += vw * vn;
                                band.p_acc[idx] += vw * pk;
                                if let Some(ref mut ta) = band.t_acc {
                                    ta[idx] += vw * tk;
                                }
                            }
                        }
                    }
                }
            }

            for idx in 0..band.w_acc.len() {
                let wt = band.w_acc[idx];
                if wt > 1e-6 {
                    let inv = 1.0 / wt;
                    band.ua[idx] = band.ua_acc[idx] * inv;
                    band.ub[idx] = band.ub_acc[idx] * inv;
                    band.un[idx] = band.un_acc[idx] * inv;
                    band.p_out[idx] = band.p_acc[idx] * inv;
                    if let (Some(ta), Some(to)) = (&band.t_acc, &mut band.t_out) {
                        to[idx] = ta[idx] * inv;
                    }
                    band.phi_out[idx] = wt.clamp(0.0, 1.0);
                }
            }
        };

        if actual_bands > 1 {
            crate::exec::run_with_threads(splat_threads, || {
                bands.into_par_iter().with_min_len(1).for_each(run_band);
            });
        } else if let Some(b) = bands.into_iter().next() {
            run_band(b);
        }

        // Rasterize static solid mask once per (dims, bounds, n_static_b), then dynamic bodies
        let r_sol = 0.75 * self.p.dx.max(cell_ab[0].max(cell_ab[1]));
        let r_sol2 = r_sol * r_sol;
        let b_body = &self.b_body;
        let b_pos = &self.b_pos;
        let raster_solid_range = |start: usize, end: usize, dst: &mut [u8]| {
            for jb in start..end {
                if b_body[jb] == u32::MAX {
                    continue;
                }
                let pos = b_pos[jb];
                let pa = if dim3 { pos[axes[0]] } else { pos[0] };
                let pb = if dim3 { pos[axes[1]] } else { pos[1] };
                let dn = if dim3 { (pos[axes[2]] - plane_at).abs() } else { 0.0 };
                let dn2 = dn * dn;
                if dn2 > r_sol2 {
                    continue;
                }
                let r_ab = (r_sol2 - dn2).sqrt();
                let ib0 = ((pb - r_ab - origin_ab[1]) * inv_dy).floor().max(0.0) as usize;
                let ib1 = ((pb + r_ab - origin_ab[1]) * inv_dy).ceil().min((h - 1) as f64) as isize;
                if ib1 < ib0 as isize {
                    continue;
                }
                for j in ib0..=(ib1 as usize) {
                    let y = origin_ab[1] + (j as f64 + 0.5) * cell_ab[1];
                    let dy = y - pb;
                    let dy2_dn2 = dy * dy + dn2;
                    if dy2_dn2 > r_sol2 {
                        continue;
                    }
                    let rx = (r_sol2 - dy2_dn2).sqrt();
                    let ia0 = ((pa - rx - origin_ab[0]) * inv_dx).floor().max(0.0) as usize;
                    let ia1 = ((pa + rx - origin_ab[0]) * inv_dx).ceil().min((w - 1) as f64) as isize;
                    if ia1 < ia0 as isize {
                        continue;
                    }
                    for i in ia0..=(ia1 as usize) {
                        let x = origin_ab[0] + (i as f64 + 0.5) * cell_ab[0];
                        let dx = x - pa;
                        if dx * dx + dy2_dn2 <= r_sol2 {
                            dst[j * w + i] = 255;
                        }
                    }
                }
            }
        };

        let key = PlaneCacheKey {
            w,
            h,
            origin_bits: [origin_ab[0].to_bits(), origin_ab[1].to_bits()],
            cell_bits: [cell_ab[0].to_bits(), cell_ab[1].to_bits()],
            axes,
            plane_bits: plane_at.to_bits(),
            r_sol_bits: r_sol.to_bits(),
            n_static_b: self.n_static_b,
        };
        if plane_key.as_ref() != Some(&key) || plane_static_solid.len() != len {
            plane_static_solid.resize(len, 0);
            plane_static_solid.fill(0);
            raster_solid_range(0, self.n_static_b.min(self.b_pos.len()), plane_static_solid);
            *plane_key = Some(key);
        }
        solid.copy_from_slice(plane_static_solid);
        if self.n_static_b < self.b_pos.len() {
            raster_solid_range(self.n_static_b, self.b_pos.len(), solid);
        }
    }

    /// Splat 3D fluid & solid fields onto a uniform voxel grid `n = [nx, ny, nz]`.
    pub fn splat_volume(
        &self,
        n: [usize; 3],
        lo: [f64; 3],
        hi: [f64; 3],
        want_thermal: bool,
        ux: &mut [f32],
        uy: &mut [f32],
        uz: &mut [f32],
        p_out: &mut [f32],
        t_out: &mut [f32],
        solid: &mut [u8],
        phi_out: &mut [f32],
    ) {
        let len = n[0] * n[1] * n[2];
        let use_thermal = want_thermal && t_out.len() >= len;
        ux.fill(0.0);
        uy.fill(0.0);
        uz.fill(0.0);
        p_out.fill(0.0);
        if use_thermal {
            t_out.fill(self.p.t0 as f32);
        }
        solid.fill(0);
        phi_out.fill(0.0);
        if len == 0 || !self.p.dim3 {
            return;
        }
        let hx = (hi[0] - lo[0]) / n[0].max(1) as f64;
        let hy = (hi[1] - lo[1]) / n[1].max(1) as f64;
        let hz = (hi[2] - lo[2]) / n[2].max(1) as f64;
        let inv = [1.0 / hx.max(1e-12), 1.0 / hy.max(1e-12), 1.0 / hz.max(1e-12)];
        let r_splat = self.kern.r_sup.max(1.25 * hx.max(hy).max(hz));
        let skern = Kernel::new(self.kern.kind, true, 0.5 * r_splat);
        let r_sup2 = skern.r_sup2;

        let mut cache = self.splat_cache.lock().unwrap_or_else(|e| e.into_inner());
        let SplatCache { vol_key, vol_static_solid, w_acc, c0_acc, c1_acc, c2_acc, p_acc, t_acc, .. } = &mut *cache;

        w_acc.resize(len, 0.0);
        w_acc.fill(0.0);
        c0_acc.resize(len, 0.0);
        c0_acc.fill(0.0);
        c1_acc.resize(len, 0.0);
        c1_acc.fill(0.0);
        c2_acc.resize(len, 0.0);
        c2_acc.fill(0.0);
        p_acc.resize(len, 0.0);
        p_acc.fill(0.0);
        if use_thermal {
            t_acc.resize(len, 0.0);
            t_acc.fill(0.0);
        }

        let nxy = n[0] * n[1];
        let splat_threads = crate::exec::threads_for(len, PAR_SPLAT_CELLS_PER_THREAD);
        let n_slabs = if splat_threads > 1 { splat_threads.min(n[2].max(1)) } else { 1 };
        let slab_z = (n[2] + n_slabs - 1) / n_slabs.max(1);
        let actual_slabs = (n[2] + slab_z - 1) / slab_z.max(1);

        struct VolSlab<'a> {
            k0: usize,
            k1: usize,
            w_acc: &'a mut [f32],
            ux_acc: &'a mut [f32],
            uy_acc: &'a mut [f32],
            uz_acc: &'a mut [f32],
            p_acc: &'a mut [f32],
            t_acc: Option<&'a mut [f32]>,
            ux: &'a mut [f32],
            uy: &'a mut [f32],
            uz: &'a mut [f32],
            p_out: &'a mut [f32],
            t_out: Option<&'a mut [f32]>,
            phi_out: &'a mut [f32],
        }

        let mut slabs = Vec::with_capacity(actual_slabs);
        let mut empty_ta: [f32; 0] = [];
        let mut empty_to: [f32; 0] = [];
        let mut r_wa = w_acc.as_mut_slice();
        let mut r_c0 = c0_acc.as_mut_slice();
        let mut r_c1 = c1_acc.as_mut_slice();
        let mut r_c2 = c2_acc.as_mut_slice();
        let mut r_pa = p_acc.as_mut_slice();
        let mut r_ta = if use_thermal { t_acc.as_mut_slice() } else { &mut empty_ta[..] };
        let mut r_ux = ux;
        let mut r_uy = uy;
        let mut r_uz = uz;
        let mut r_po = p_out;
        let mut r_to = if use_thermal { t_out } else { &mut empty_to[..] };
        let mut r_ph = phi_out;

        for s_idx in 0..actual_slabs {
            let k0 = s_idx * slab_z;
            let k1 = (k0 + slab_z).min(n[2]);
            let cnt = (k1 - k0) * nxy;
            let (swa, nwa) = r_wa.split_at_mut(cnt);
            r_wa = nwa;
            let (sc0, nc0) = r_c0.split_at_mut(cnt);
            r_c0 = nc0;
            let (sc1, nc1) = r_c1.split_at_mut(cnt);
            r_c1 = nc1;
            let (sc2, nc2) = r_c2.split_at_mut(cnt);
            r_c2 = nc2;
            let (spa, npa) = r_pa.split_at_mut(cnt);
            r_pa = npa;
            let sta = if use_thermal {
                let (s, m) = r_ta.split_at_mut(cnt);
                r_ta = m;
                Some(s)
            } else {
                None
            };
            let (sux, nux) = r_ux.split_at_mut(cnt);
            r_ux = nux;
            let (suy, nuy) = r_uy.split_at_mut(cnt);
            r_uy = nuy;
            let (suz, nuz) = r_uz.split_at_mut(cnt);
            r_uz = nuz;
            let (spo, npo) = r_po.split_at_mut(cnt);
            r_po = npo;
            let sto = if use_thermal {
                let (s, m) = r_to.split_at_mut(cnt);
                r_to = m;
                Some(s)
            } else {
                None
            };
            let (sph, nph) = r_ph.split_at_mut(cnt);
            r_ph = nph;
            slabs.push(VolSlab {
                k0,
                k1,
                w_acc: swa,
                ux_acc: sc0,
                uy_acc: sc1,
                uz_acc: sc2,
                p_acc: spa,
                t_acc: sta,
                ux: sux,
                uy: suy,
                uz: suz,
                p_out: spo,
                t_out: sto,
                phi_out: sph,
            });
        }

        let pos_arr = &self.pos;
        let p_mass = &self.p_mass;
        let rho = &self.rho;
        let vel = &self.vel;
        let pressure = &self.pressure;
        let temp = &self.temp;

        let run_slab = |mut slab: VolSlab<'_>| {
            let z_slab_lo = lo[2] + (slab.k0 as f64) * hz - r_splat;
            let z_slab_hi = lo[2] + (slab.k1 as f64) * hz + r_splat;

            for (p_idx, &pos) in pos_arr.iter().enumerate() {
                if pos[2] < z_slab_lo || pos[2] > z_slab_hi {
                    continue;
                }
                let iz0 = ((pos[2] - r_splat - lo[2]) * inv[2]).floor().max(slab.k0 as f64) as usize;
                let iz1 = ((pos[2] + r_splat - lo[2]) * inv[2]).ceil().min((slab.k1 - 1) as f64) as isize;
                if iz1 < iz0 as isize {
                    continue;
                }
                let vol_k = p_mass[p_idx] / rho[p_idx];
                let vk = vel[p_idx];
                let v0 = vk[0] as f32;
                let v1 = vk[1] as f32;
                let v2 = vk[2] as f32;
                let pk = pressure[p_idx] as f32;
                let tk = temp[p_idx] as f32;

                for k in iz0..=(iz1 as usize) {
                    let z = lo[2] + (k as f64 + 0.5) * hz;
                    let dz = z - pos[2];
                    let dz2 = dz * dz;
                    if dz2 >= r_sup2 {
                        continue;
                    }
                    let r_yz = (r_sup2 - dz2).sqrt();
                    let iy0 = ((pos[1] - r_yz - lo[1]) * inv[1]).floor().max(0.0) as usize;
                    let iy1 = ((pos[1] + r_yz - lo[1]) * inv[1]).ceil().min((n[1] - 1) as f64) as isize;
                    if iy1 < iy0 as isize {
                        continue;
                    }
                    let z_off = (k - slab.k0) * nxy;
                    for j in iy0..=(iy1 as usize) {
                        let y = lo[1] + (j as f64 + 0.5) * hy;
                        let dy = y - pos[1];
                        let dy2_dz2 = dy * dy + dz2;
                        if dy2_dz2 >= r_sup2 {
                            continue;
                        }
                        let rx_max = (r_sup2 - dy2_dz2).sqrt();
                        let ix0 = ((pos[0] - rx_max - lo[0]) * inv[0]).floor().max(0.0) as usize;
                        let ix1 = ((pos[0] + rx_max - lo[0]) * inv[0]).ceil().min((n[0] - 1) as f64) as isize;
                        if ix1 < ix0 as isize {
                            continue;
                        }
                        let row = z_off + j * n[0];
                        for i in ix0..=(ix1 as usize) {
                            let x = lo[0] + (i as f64 + 0.5) * hx;
                            let dx = x - pos[0];
                            let r2 = dx * dx + dy2_dz2;
                            if r2 < r_sup2 {
                                let vw = (vol_k * skern.w(r2.sqrt())) as f32;
                                if vw > 0.0 {
                                    let idx = row + i;
                                    slab.w_acc[idx] += vw;
                                    slab.ux_acc[idx] += vw * v0;
                                    slab.uy_acc[idx] += vw * v1;
                                    slab.uz_acc[idx] += vw * v2;
                                    slab.p_acc[idx] += vw * pk;
                                    if let Some(ref mut ta) = slab.t_acc {
                                        ta[idx] += vw * tk;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for idx in 0..slab.w_acc.len() {
                let wt = slab.w_acc[idx];
                if wt > 1e-6 {
                    let inv_w = 1.0 / wt;
                    slab.ux[idx] = slab.ux_acc[idx] * inv_w;
                    slab.uy[idx] = slab.uy_acc[idx] * inv_w;
                    slab.uz[idx] = slab.uz_acc[idx] * inv_w;
                    slab.p_out[idx] = slab.p_acc[idx] * inv_w;
                    if let (Some(ta), Some(to)) = (&slab.t_acc, &mut slab.t_out) {
                        to[idx] = ta[idx] * inv_w;
                    }
                    slab.phi_out[idx] = wt.clamp(0.0, 1.0);
                }
            }
        };

        if actual_slabs > 1 {
            crate::exec::run_with_threads(splat_threads, || {
                slabs.into_par_iter().with_min_len(1).for_each(run_slab);
            });
        } else if let Some(s) = slabs.into_iter().next() {
            run_slab(s);
        }

        let r_sol = 0.75 * self.p.dx.max(hx.max(hy).max(hz));
        let r_sol2 = r_sol * r_sol;
        let b_body = &self.b_body;
        let b_pos = &self.b_pos;
        let raster_solid_range = |start: usize, end: usize, dst: &mut [u8]| {
            for jb in start..end {
                if b_body[jb] == u32::MAX {
                    continue;
                }
                let pos = b_pos[jb];
                let iz0 = ((pos[2] - r_sol - lo[2]) * inv[2]).floor().max(0.0) as usize;
                let iz1 = ((pos[2] + r_sol - lo[2]) * inv[2]).ceil().min((n[2] - 1) as f64) as isize;
                if iz1 < iz0 as isize {
                    continue;
                }
                for k in iz0..=(iz1 as usize) {
                    let z = lo[2] + (k as f64 + 0.5) * hz;
                    let dz = z - pos[2];
                    let dz2 = dz * dz;
                    if dz2 > r_sol2 {
                        continue;
                    }
                    let r_yz = (r_sol2 - dz2).sqrt();
                    let iy0 = ((pos[1] - r_yz - lo[1]) * inv[1]).floor().max(0.0) as usize;
                    let iy1 = ((pos[1] + r_yz - lo[1]) * inv[1]).ceil().min((n[1] - 1) as f64) as isize;
                    if iy1 < iy0 as isize {
                        continue;
                    }
                    for j in iy0..=(iy1 as usize) {
                        let y = lo[1] + (j as f64 + 0.5) * hy;
                        let dy = y - pos[1];
                        let dy2_dz2 = dy * dy + dz2;
                        if dy2_dz2 > r_sol2 {
                            continue;
                        }
                        let rx_max = (r_sol2 - dy2_dz2).sqrt();
                        let ix0 = ((pos[0] - rx_max - lo[0]) * inv[0]).floor().max(0.0) as usize;
                        let ix1 = ((pos[0] + rx_max - lo[0]) * inv[0]).ceil().min((n[0] - 1) as f64) as isize;
                        if ix1 < ix0 as isize {
                            continue;
                        }
                        let row = (k * n[1] + j) * n[0];
                        for i in ix0..=(ix1 as usize) {
                            let x = lo[0] + (i as f64 + 0.5) * hx;
                            let dx = x - pos[0];
                            if dx * dx + dy2_dz2 <= r_sol2 {
                                dst[row + i] = 255;
                            }
                        }
                    }
                }
            }
        };

        let key = VolCacheKey {
            n,
            lo_bits: [lo[0].to_bits(), lo[1].to_bits(), lo[2].to_bits()],
            hi_bits: [hi[0].to_bits(), hi[1].to_bits(), hi[2].to_bits()],
            r_sol_bits: r_sol.to_bits(),
            n_static_b: self.n_static_b,
        };
        if vol_key.as_ref() != Some(&key) || vol_static_solid.len() != len {
            vol_static_solid.resize(len, 0);
            vol_static_solid.fill(0);
            raster_solid_range(0, self.n_static_b.min(self.b_pos.len()), vol_static_solid);
            *vol_key = Some(key);
        }
        solid.copy_from_slice(vol_static_solid);
        if self.n_static_b < self.b_pos.len() {
            raster_solid_range(self.n_static_b, self.b_pos.len(), solid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_params(dx: f64, width: f64, height: f64) -> SphParams {
        SphParams {
            dim3: false,
            solver: SolverMode::Dfsph,
            dx,
            h_ratio: 1.3,
            dfsph_tol: 1e-4,
            kernel: KernelKind::WendlandC2,
            rho0: 1000.0,
            nu: 1e-3,
            k_th: 0.6,
            cp: 4184.0,
            beta_th: 2e-4,
            t0: 293.15,
            rheology: RheologyMode::Newtonian,
            surface_tension: 0.0,
            contact_angle_deg: 90.0,
            thermal: false,
            buoyancy: false,
            gravity: [0.0, -9.81, 0.0],
            c0: 0.0,
            delta_sph: 0.1,
            xsph: 0.05,
            alpha_visc: 0.0,
            cfl: 0.4,
            wall_mode: WallMode::OpenTop,
            max_particles: 50_000,
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [width, height + 0.2, 0.0],
        }
    }

    fn mk_body(comp: &str, pos: [f64; 3], loads: bool, heat_mode: BodyHeatMode, t_wall: f64) -> SphBody {
        SphBody {
            comp: comp.into(),
            is_static: true,
            loads,
            heat_mode,
            t_wall,
            h_wall: 1.0,
            adhesion: 0.0,
            pos,
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            omega: [0.0; 3],
            b_start: 0,
            b_end: 0,
            force_avg: [0.0; 3],
            torque_avg: [0.0; 3],
            heat_to_fluid_avg: 0.0,
            wall_conductance_avg: 0.0,
            contact_count: 0,
        }
    }

    #[test]
    fn dfsph_hydrostatic_column_and_mass_conservation() {
        let dx = 0.05;
        let width = 0.30;
        let height = 0.60;
        let p = base_params(dx, width, height);
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        let nx = (width / dx).round() as isize;
        let ny = (height / dx).round() as isize;

        for ix in 0..nx {
            for iy in 0..ny {
                s.push_fluid_particle([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], [0.0; 3], 293.15);
            }
        }
        // Bottom wall body 0 with loads=false still reports real hydrodynamic load
        s.bodies.push(mk_body("floor", [0.5 * width, 0.0, 0.0], false, BodyHeatMode::Adiabatic, 293.15));
        for ix in -3..nx + 3 {
            for iy in -3..ny + 4 {
                if iy < 0 {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, 0);
                } else if ix < 0 || ix >= nx {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, u32::MAX);
                }
            }
        }
        s.finalize_setup();
        // Verify t = 0 probe query works cleanly after finalize_setup
        let p0 = s.sample_probe([0.5 * width, 0.5 * height, 0.0]);
        assert!(p0.phi > 0.5, "t=0 probe should see fluid: phi={}", p0.phi);

        let m0 = s.total_mass();
        for _ in 0..20 {
            s.step_outer(0.025);
        }
        let m1 = s.total_mass();
        assert!((m1 - m0).abs() / m0 < 1e-12, "mass not conserved: {m0} -> {m1}");

        let weight = m0 * 9.81;
        let fy_floor = -s.bodies[0].force_avg[1];
        assert!((fy_floor - weight).abs() / weight < 0.08, "floor reaction {fy_floor} vs weight {weight}");
        let mid_p: Vec<f64> = s
            .pos
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1] >= 0.25 && p[1] <= 0.35)
            .map(|(i, _)| s.pressure[i])
            .collect();
        let p_mid_avg = mid_p.iter().sum::<f64>() / mid_p.len() as f64;
        let p_mid_exact = 1000.0 * 9.81 * 0.30;
        assert!((p_mid_avg - p_mid_exact).abs() / p_mid_exact < 0.08, "mid pressure {p_mid_avg} vs {p_mid_exact}");
    }

    #[test]
    fn submerged_cylinder_archimedes_buoyancy() {
        let dx = 0.03;
        let width = 0.36;
        let height = 0.45;
        let rc = 0.09;
        let center = [0.18, 0.225, 0.0];
        let mut p = base_params(dx, width, height);
        p.nu = 2e-3;
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);

        let nx = (width / dx).round() as isize;
        let ny = (height / dx).round() as isize;
        s.bodies.push(mk_body("cyl", center, true, BodyHeatMode::Adiabatic, 293.15));
        let mut nc = 0usize;
        for ix in -3..nx + 3 {
            for iy in -3..ny + 4 {
                let x = (ix as f64 + 0.5) * dx;
                let y = (iy as f64 + 0.5) * dx;
                if ix < 0 || ix >= nx || iy < 0 {
                    s.push_static_boundary([x, y, 0.0], s.mass, u32::MAX);
                } else if iy < ny {
                    let d = ((x - center[0]).powi(2) + (y - center[1]).powi(2)).sqrt();
                    if d <= rc {
                        s.push_static_boundary([x, y, 0.0], s.mass, 0);
                        nc += 1;
                    } else {
                        s.push_fluid_particle([x, y, 0.0], [0.0; 3], 293.15);
                    }
                }
            }
        }
        s.finalize_setup();
        for _ in 0..16 {
            s.step_outer(0.025);
        }
        let v_disc = nc as f64 * dx * dx;
        let f_arch = 1000.0 * v_disc * 9.81;
        let f_meas = s.bodies[0].force_avg[1];
        assert!((f_meas - f_arch).abs() / f_arch < 0.08, "Archimedes force {f_meas} vs displaced weight {f_arch}");
    }

    #[test]
    fn thermal_conduction_wall_heat_exchange_and_buoyancy() {
        let dx = 0.05;
        let mut p = base_params(dx, 0.25, 0.25);
        p.thermal = true;
        p.buoyancy = true;
        p.k_th = 50.0;
        p.cp = 500.0;
        p.wall_mode = WallMode::ClosedBox;
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        s.bodies.push(mk_body("heater", [0.125, -0.05, 0.0], false, BodyHeatMode::Resolved, 350.0));
        let nx = 5;
        let ny = 5;
        for ix in 0..nx {
            for iy in 0..ny {
                s.push_fluid_particle([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], [0.0; 3], 293.15);
            }
        }
        for ix in -3..nx + 3 {
            for iy in -3..ny + 3 {
                let bid = if iy < 0 { 0 } else { u32::MAX };
                if ix < 0 || ix >= nx || iy < 0 || iy >= ny {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, bid);
                }
            }
        }
        s.finalize_setup();
        let t_init = s.temp.iter().sum::<f64>() / s.temp.len() as f64;
        for _ in 0..10 {
            s.step_outer(0.5);
        }
        let t_final = s.temp.iter().sum::<f64>() / s.temp.len() as f64;
        assert!(t_final > t_init + 1.0, "fluid should heat up: {t_init} -> {t_final}");
        assert!(s.bodies[0].heat_to_fluid_avg > 0.0, "heater should transfer positive heat into fluid");
        assert!(s.bodies[0].wall_conductance_avg > 0.0, "wall conductance must be positive");
    }

    #[test]
    fn emitter_spawns_within_budget_and_wcsph_hydrostatic() {
        let dx = 0.04;
        let mut p = base_params(dx, 0.4, 0.4);
        p.solver = SolverMode::DeltaWcsph;
        p.max_particles = 500;
        let mut s = SphSolver::new(p, KernelKind::CubicSpline);
        for ix in -3..13 {
            for iy in -3..12 {
                if ix < 0 || ix >= 10 || iy < 0 {
                    s.push_static_boundary([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], s.mass, u32::MAX);
                }
            }
        }
        let (dir, tan_u, tan_v) = ortho_basis([1.0, 0.0, 0.0]);
        s.emitters.push(SphEmitter {
            comp: "nozzle".into(),
            pos: [0.04, 0.25, 0.0],
            dir,
            tan_u,
            tan_v,
            shape: EmitterShape::Rect { size_a: 0.08, size_b: 0.08 },
            dx,
            mass: s.mass,
            packing: 0,
            layer_spacing: 1.0,
            speed: 1.0,
            temp: 300.0,
            t_start: 0.0,
            t_end: 0.5,
            max_particles: 40,
            emitted: 0,
            phase: dx,
            layer_count: 0,
        });
        s.finalize_setup();
        for _ in 0..10 {
            s.step_outer(0.05);
        }
        assert!(s.emitters[0].emitted > 0 && s.emitters[0].emitted <= 40);
        assert!(s.pos.len() <= 40);
    }

    #[test]
    fn world_frame_quaternion_integration_rotates_about_world_axis() {
        let ang_x = 0.7_f64;
        let q0 = [(0.5 * ang_x).cos(), (0.5 * ang_x).sin(), 0.0, 0.0];
        let omega_world = [0.0, 2.0, 0.0];
        let dt = 0.25;
        let q1 = q_advance_world(q0, omega_world, dt);
        let r_local = [1.0, 0.0, 0.0];
        let v0 = qrot3(q0, r_local);
        let v1 = qrot3(q1, r_local);
        // Rotation about world Y by phi = 0.5 rad leaves y unchanged and rotates (x, z)
        let phi = 2.0 * dt;
        let exp_v1 = [v0[0] * phi.cos() + v0[2] * phi.sin(), v0[1], -v0[0] * phi.sin() + v0[2] * phi.cos()];
        for a in 0..3 {
            assert!((v1[a] - exp_v1[a]).abs() < 1e-12, "axis {a}: {v1:?} vs {exp_v1:?}");
        }
    }

    #[test]
    fn bonet_lok_carreau_yasuda_recovers_exact_linear_shear() {
        let dx = 0.02;
        let mut p = base_params(dx, 0.2, 0.2);
        p.gravity = [0.0; 3];
        p.rheology = RheologyMode::CarreauYasuda { nu0: 1.0e-2, nu_inf: 1.0e-4, lambda: 0.5, n: 0.5, a: 2.0 };
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        let gamma = 10.0;
        for ix in 0..8 {
            for iy in 0..8 {
                let x = (ix as f64 + 0.5) * dx;
                let y = (iy as f64 + 0.5) * dx;
                s.push_fluid_particle([x, y, 0.0], [gamma * y, 0.0, 0.0], 293.15);
            }
        }
        s.finalize_setup();
        s.rebuild_neighbors();
        s.compute_summation_density_alpha_normals(false);
        s.compute_carreau_yasuda_viscosity();
        let nu_exact = 1.0e-4 + (1.0e-2 - 1.0e-4) * (1.0 + (0.5 * gamma).powi(2)).powf(-0.25);
        for (i, &nu_i) in s.nu_eff.iter().enumerate() {
            assert!((nu_i - nu_exact).abs() / nu_exact < 1e-4, "particle {i}: {nu_i} vs {nu_exact}");
        }
    }

    #[test]
    fn closed_box_filters_non_finite_particles_and_refresh_splash() {
        let dx = 0.05;
        let mut p = base_params(dx, 0.2, 0.2);
        p.wall_mode = WallMode::ClosedBox;
        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        for ix in 0..4 {
            for iy in 0..4 {
                s.push_fluid_particle([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.0], [0.0; 3], 293.15);
            }
        }
        s.push_fluid_particle([f64::NAN, 0.1, 0.0], [0.0; 3], 293.15);
        s.finalize_setup();
        s.drain_escaped_particles();
        assert_eq!(s.pos.len(), 16);
        assert_eq!(s.drained_particles, 1);
        s.refresh_splash();
        assert_eq!(s.splash.len(), 16);
        assert!(s.splash[0] > 0.2, "boundary/corner particle should register surface splash");
    }

    #[test]
    fn local_grad_gamma_matches_cartesian_lattice_factor_2d_and_3d() {
        for dim3 in [false, true] {
            let dx = 0.02;
            let mut p = base_params(dx, 0.2, 0.2);
            p.dim3 = dim3;
            p.bounds_max = [0.2, 0.2, if dim3 { 0.2 } else { 0.0 }];
            let mut s = SphSolver::new(p, KernelKind::WendlandC2);
            // 7x7 (2D) or 7x7x7 (3D) Cartesian block; center particle at (3, 3[, 3]) has full
            // kernel support (R = 2 * 1.3 * dx = 2.6 * dx < 3 * dx).
            let z_range = if dim3 { 0..7 } else { 0..1 };
            let mut center_idx = usize::MAX;
            for ix in 0..7 {
                for iy in 0..7 {
                    for iz in z_range.clone() {
                        if ix == 3 && iy == 3 && (!dim3 || iz == 3) {
                            center_idx = s.pos.len();
                        }
                        s.push_fluid_particle(
                            [
                                (ix as f64 + 0.5) * dx,
                                (iy as f64 + 0.5) * dx,
                                if dim3 { (iz as f64 + 0.5) * dx } else { 0.0 },
                            ],
                            [0.0; 3],
                            293.15,
                        );
                    }
                }
            }
            s.finalize_setup();
            s.rebuild_neighbors();
            let g_loc = s.grad_gamma[center_idx];
            assert!(
                (g_loc - s.grad_lat).abs() < 1e-12,
                "dim3={dim3}: local grad_gamma {g_loc:.15} vs grad_lat {:.15}",
                s.grad_lat
            );
        }
    }

    fn build_3d_determinism_solver(mode: SolverMode) -> SphSolver {
        let dx = 0.04;
        let (nx, ny, nz) = (8isize, 10isize, 10isize); // 800 3D particles -> 4 fixed blocks of 256
        let width = nx as f64 * dx;
        let height = ny as f64 * dx;
        let depth = nz as f64 * dx;
        let mut p = base_params(dx, width, height);
        p.dim3 = true;
        p.solver = mode;
        p.nu = 2e-3;
        p.thermal = true;
        p.buoyancy = true;
        p.k_th = 20.0;
        p.cp = 1000.0;
        p.surface_tension = 0.05;
        p.bounds_max = [width, height + 0.2, depth];

        let mut s = SphSolver::new(p, KernelKind::WendlandC2);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let pos = [(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, (iz as f64 + 0.5) * dx];
                    let vel = [0.05 * (iy as f64 / ny as f64), 0.0, -0.02 * (ix as f64 / nx as f64)];
                    s.push_fluid_particle(pos, vel, 293.15 + 0.5 * iy as f64);
                }
            }
        }

        // Body 0: static heated floor (exercises static FSI + thermal wall heat/conductance reductions)
        s.bodies.push(mk_body("floor", [0.5 * width, -0.5 * dx, 0.5 * depth], true, BodyHeatMode::Resolved, 330.0));
        // Body 1: moving heated side plate (exercises dynamic boundary grid + FSI force/torque + heat)
        let plate_pos = [width + 0.5 * dx, 0.5 * height, 0.5 * depth];
        let mut plate = mk_body("plate", plate_pos, true, BodyHeatMode::Resolved, 350.0);
        plate.is_static = false;
        plate.vel = [0.0, 0.05, 0.0];
        plate.omega = [0.0, 0.2, 0.0];
        s.bodies.push(plate);

        for ix in -1..=nx {
            for iy in -2..ny {
                for iz in -1..=nz {
                    let x = (ix as f64 + 0.5) * dx;
                    let y = (iy as f64 + 0.5) * dx;
                    let z = (iz as f64 + 0.5) * dx;
                    if iy < 0 && ix >= 0 && ix < nx && iz >= 0 && iz < nz {
                        s.push_static_boundary([x, y, z], s.mass, 0);
                    } else if iy >= 0 && (ix < 0 || iz < 0 || iz >= nz) {
                        s.push_static_boundary([x, y, z], s.mass, u32::MAX);
                    }
                }
            }
        }

        let b_start = s.b_pos.len();
        for iy in 0..ny {
            for iz in 0..nz {
                let ly = (iy as f64 + 0.5) * dx - plate_pos[1];
                let lz = (iz as f64 + 0.5) * dx - plate_pos[2];
                s.push_moving_boundary([0.0, ly, lz], s.mass, 1);
            }
        }
        let b_end = s.b_pos.len();
        s.bodies[1].b_start = b_start;
        s.bodies[1].b_end = b_end;

        s.finalize_setup();
        s
    }

    #[test]
    fn sph_3d_one_thread_vs_four_threads_bit_identical() {
        for (mode, dt, n_steps) in [(SolverMode::Dfsph, 0.005, 2), (SolverMode::DeltaWcsph, 0.001, 1)] {
            let mut s1 = build_3d_determinism_solver(mode);
            let mut s4 = build_3d_determinism_solver(mode);

            // ~800 3D particles must size cleanly to 1 thread (avoiding Rayon kernel thrash).
            assert_eq!(s1.compute_step_threads(), 1, "{mode:?}: 800 3D particles should select 1 thread");

            for _ in 0..n_steps {
                s1.step_outer_with_threads(dt, 1);
                s4.step_outer_with_threads(dt, 4);
            }

            assert_eq!(s1.compute_step_threads(), 1, "{mode:?}: measured neighbor pairs for 800 3D particles -> 1 thread");
            assert_eq!(s1.substeps_taken, s4.substeps_taken, "{mode:?}: substep count mismatch");
            assert_eq!(s1.pos.len(), s4.pos.len(), "{mode:?}: particle count mismatch");

            for i in 0..s1.pos.len() {
                for a in 0..3 {
                    assert_eq!(
                        s1.pos[i][a].to_bits(),
                        s4.pos[i][a].to_bits(),
                        "{mode:?}: pos[{i}][{a}] differs: {} vs {}",
                        s1.pos[i][a],
                        s4.pos[i][a]
                    );
                    assert_eq!(
                        s1.vel[i][a].to_bits(),
                        s4.vel[i][a].to_bits(),
                        "{mode:?}: vel[{i}][{a}] differs: {} vs {}",
                        s1.vel[i][a],
                        s4.vel[i][a]
                    );
                }
                assert_eq!(s1.rho[i].to_bits(), s4.rho[i].to_bits(), "{mode:?}: rho[{i}] differs");
                assert_eq!(s1.pressure[i].to_bits(), s4.pressure[i].to_bits(), "{mode:?}: pressure[{i}] differs");
                assert_eq!(s1.temp[i].to_bits(), s4.temp[i].to_bits(), "{mode:?}: temp[{i}] differs");
            }

            assert!(s1.bodies[0].force_avg[1].abs() > 0.0, "{mode:?}: floor FSI force should be non-zero");
            assert!(s1.bodies[0].heat_to_fluid_avg > 0.0, "{mode:?}: floor wall heat should be positive");
            for (k, (b1, b4)) in s1.bodies.iter().zip(s4.bodies.iter()).enumerate() {
                for a in 0..3 {
                    assert_eq!(b1.force_avg[a].to_bits(), b4.force_avg[a].to_bits(), "{mode:?}: body {k} force[{a}]");
                    assert_eq!(b1.torque_avg[a].to_bits(), b4.torque_avg[a].to_bits(), "{mode:?}: body {k} torque[{a}]");
                }
                assert_eq!(
                    b1.heat_to_fluid_avg.to_bits(),
                    b4.heat_to_fluid_avg.to_bits(),
                    "{mode:?}: body {k} heat_to_fluid_avg"
                );
                assert_eq!(
                    b1.wall_conductance_avg.to_bits(),
                    b4.wall_conductance_avg.to_bits(),
                    "{mode:?}: body {k} wall_conductance_avg"
                );
            }

            if mode == SolverMode::Dfsph {
                s1.sync_vel_to_soa();
                s4.sync_vel_to_soa();
                s1.step_threads = 1;
                let (rs_avg_1, rs_max_1) = s1.eval_rho_star_soa(dt);
                let (dr_avg_1, dr_max_1) = s1.eval_drho_soa(dt, 16);

                s4.step_threads = 4;
                let ((rs_avg_4, rs_max_4), (dr_avg_4, dr_max_4)) = crate::exec::run_with_threads(4, || {
                    let rs = s4.eval_rho_star_soa(dt);
                    let dr = s4.eval_drho_soa(dt, 16);
                    (rs, dr)
                });
                s4.step_threads = 1;

                assert_eq!(rs_avg_1.to_bits(), rs_avg_4.to_bits(), "DFSPH rho_star avg error differs");
                assert_eq!(rs_max_1.to_bits(), rs_max_4.to_bits(), "DFSPH rho_star max error differs");
                assert_eq!(dr_avg_1.to_bits(), dr_avg_4.to_bits(), "DFSPH drho avg error differs");
                assert_eq!(dr_max_1.to_bits(), dr_max_4.to_bits(), "DFSPH drho max error differs");
            }
        }
    }

    #[test]
    fn gpu_fallback_latches_once() {
        let p = SphParams {
            dim3: false,
            solver: SolverMode::Dfsph,
            dx: 0.05,
            h_ratio: 1.3,
            dfsph_tol: 1e-4,
            kernel: KernelKind::WendlandC2,
            rho0: 1000.0,
            nu: 1e-6,
            k_th: 0.6,
            cp: 4184.0,
            beta_th: 0.0,
            t0: 300.0,
            rheology: RheologyMode::Newtonian,
            surface_tension: 0.0,
            contact_angle_deg: 90.0,
            thermal: false,
            buoyancy: false,
            gravity: [0.0, -9.81, 0.0],
            c0: 0.0,
            delta_sph: 0.1,
            xsph: 0.0,
            alpha_visc: 0.0,
            cfl: 0.4,
            wall_mode: WallMode::ClosedBox,
            max_particles: 128,
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [1.0, 1.0, 0.1],
        };
        let mut solver = SphSolver::new(p, KernelKind::WendlandC2);
        assert!(!solver.gpu_fallback_latched());
        solver.latch_gpu_fallback("density", "simulated device lost");
        assert!(solver.gpu_fallback_latched());
        assert!(solver.gpu_work.is_none());
        // Calling a second time is idempotent and keeps the latch active.
        solver.latch_gpu_fallback("divergence", "ignored second call");
        assert!(solver.gpu_fallback_latched());
    }
}

//! GPU halo exchange kernels for Cartesian multi-GPU / intra-GPU sub-domain
//! decomposition.
//!
//! Supported transfers:
//! - Bitwise-exact Esoteric Pull crossing DDF face transfers (`FP32` and `FP16S` via `<F: Float>`
//!   for `D2Q9`, `D3Q19`, `D3Q27`, `D2Q5`, and `D3Q7`):
//!   - [`launch_pack_ddf_face`] / [`launch_unpack_ddf_face`] (contiguous host-stageable slabs)
//!   - [`launch_copy_ddf_face_direct`] (same-client GPU-to-GPU direct face copy)
//! - Generic width-`W` (`1` or `2` halo layers), component-`C` SoA slab transfers for scalar and
//!   auxiliary buffers:
//!   - `u32` (`flags`, `owner`): [`launch_pack_u32_slab`], [`launch_unpack_u32_slab`],
//!     [`launch_copy_u32_slab_direct`]
//!   - `f32` (`rho`, `T`, `u`, `f_field`, `phi`, `sc`): [`launch_pack_f32_slab`],
//!     [`launch_unpack_f32_slab`], [`launch_copy_f32_slab_direct`]
//!   - Additive force-halo merge (`+=` into receiver interior while zeroing sender halo):
//!     [`launch_pack_zero_f32_slab`], [`launch_unpack_add_f32_slab`],
//!     [`launch_copy_add_f32_slab_direct`]
//!
//! Crossing slot schedule (`t -> t+1`, `p_next = ((t + 1) & 1) != 0`, face normal `d in {-1, +1}`):
//! For each odd direction `k in 1, 3, ...` with velocity component `c_{k,a}` along axis `a`:
//! - `-c_{k,a} == d`: sender halo (`s_halo`) -> receiver interior boundary (`r_in`), slot
//!   `esoteric_slot(k, p_next)`.
//! - `+c_{k,a} == d`: sender interior boundary (`s_in`) -> receiver halo (`r_halo`), slot
//!   `esoteric_slot(k + 1, p_next)`.
//! Sequential `X -> Y [-> Z]` sweeps over full padded transverse cross-sections transfer diagonal
//! edge and corner DDFs/forces automatically without extra corner messages.

use cubecl::features::TypeUsage;
use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{CELL_FLUID, MASK_BOUNDARY, CELL_SOLID, CELL_TEMP_FIXED};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, enqueue_max_speed_sq_sub, esoteric_slot, launch_seed_equilibrium,
    launch_collide_and_stream_ext, launch_collide_and_stream_ext_sub, launch_macroscopic_update_ext,
    launch_macroscopic_update_ext_sub,
};
use crate::kernels::thermal::{
    ThermalLaunchCfg, launch_collide_and_stream_thermal, launch_collide_and_stream_thermal_sub,
    launch_thermal_init_equil, launch_thermal_update_t, launch_thermal_update_t_sub,
};
use crate::lattice::{LatticeKind, ThermalLatticeKind};

const HALO_WORKGROUP: u32 = 128;
const HALO_MAX_GROUPS: u32 = 32768;

/// Packed crossing DDF descriptor for one sub-domain face transfer along `(axis, d_pos, next_parity)`.
///
/// Up to `9` entries (`D3Q27`) are packed into `u32` bitfields for universal WGSL/Metal/CUDA
/// compatibility without `u64`:
/// - `slots_lo`: 5-bit slot indices `0..6` at offsets `c * 5`
/// - `slots_hi`: 5-bit slot indices `6..9` at offsets `(c - 6) * 5`
/// - `in_to_halo_mask`: bit `c` is `1` for `s_in -> r_halo`, `0` for `s_halo -> r_in`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DdfCrossingPlan {
    pub n_cross: usize,
    pub slots_lo: u32,
    pub slots_hi: u32,
    pub in_to_halo_mask: u32,
}

impl DdfCrossingPlan {
    /// Decodes `(slot, in_to_halo)` for crossing index `c in 0..self.n_cross`.
    #[inline]
    pub const fn entry(&self, c: usize) -> (usize, bool) {
        let slot = if c < 6 {
            ((self.slots_lo >> ((c * 5) as u32)) & 31) as usize
        } else {
            ((self.slots_hi >> (((c - 6) * 5) as u32)) & 31) as usize
        };
        let to_halo = (self.in_to_halo_mask & (1u32 << (c as u32))) != 0;
        (slot, to_halo)
    }
}

const fn build_crossing_plan(
    vels: &[[i32; 3]],
    axis: usize,
    d_pos: bool,
    next_parity: bool,
) -> DdfCrossingPlan {
    let d = if d_pos { 1_i32 } else { -1_i32 };
    let q = vels.len();
    let mut n_cross = 0_usize;
    let mut slots_lo = 0_u32;
    let mut slots_hi = 0_u32;
    let mut mask = 0_u32;

    let mut k = 1_usize;
    while k < q {
        let ca = vels[k][axis];
        if ca == -d || ca == d {
            let to_halo = ca == d;
            let slot = if to_halo {
                esoteric_slot(k + 1, next_parity) as u32
            } else {
                esoteric_slot(k, next_parity) as u32
            };
            if n_cross < 6 {
                slots_lo |= slot << ((n_cross * 5) as u32);
            } else {
                slots_hi |= slot << (((n_cross - 6) * 5) as u32);
            }
            if to_halo {
                mask |= 1u32 << (n_cross as u32);
            }
            n_cross += 1;
        }
        k += 2;
    }

    DdfCrossingPlan {
        n_cross,
        slots_lo,
        slots_hi,
        in_to_halo_mask: mask,
    }
}

/// Computes the exact crossing DDF slot schedule for a hydrodynamic lattice along `axis in 0..3`.
#[inline]
pub const fn hydro_crossing_plan(
    kind: LatticeKind,
    axis: usize,
    d_pos: bool,
    next_parity: bool,
) -> DdfCrossingPlan {
    build_crossing_plan(kind.velocities(), axis, d_pos, next_parity)
}

/// Computes the exact crossing DDF slot schedule for a thermal lattice along `axis in 0..3`.
#[inline]
pub const fn thermal_crossing_plan(
    kind: ThermalLatticeKind,
    axis: usize,
    d_pos: bool,
    next_parity: bool,
) -> DdfCrossingPlan {
    build_crossing_plan(kind.velocities(), axis, d_pos, next_parity)
}

/// Transverse strides and plane step for indexing an axis-aligned cross-section `[0..dim_u) x [0..dim_v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceStride {
    pub dim_u: u32,
    pub dim_v: u32,
    pub stride_u: u32,
    pub stride_v: u32,
    pub stride_plane: u32,
}

impl FaceStride {
    /// Number of cells in one transverse plane `dim_u * dim_v`.
    #[inline]
    pub const fn face_cells(&self) -> usize {
        (self.dim_u as usize) * (self.dim_v as usize)
    }

    /// Linear index offset of plane `plane` along the swept axis.
    #[inline]
    pub const fn plane_base(&self, plane: u32) -> u32 {
        plane * self.stride_plane
    }
}

/// Computes `(dim_u, dim_v, stride_u, stride_v, stride_plane)` for a padded 3D grid `dims = [nx, ny, nz]`
/// sliced orthogonal to `axis in 0..3`.
#[inline]
pub const fn face_stride(dims: [u32; 3], axis: usize) -> FaceStride {
    let nx = dims[0];
    let ny = dims[1];
    let nz = dims[2];
    match axis {
        0 => FaceStride {
            dim_u: ny,
            dim_v: nz,
            stride_u: nx,
            stride_v: nx * ny,
            stride_plane: 1,
        },
        1 => FaceStride {
            dim_u: nx,
            dim_v: nz,
            stride_u: 1,
            stride_v: nx * ny,
            stride_plane: nx,
        },
        2 => FaceStride {
            dim_u: nx,
            dim_v: ny,
            stride_u: 1,
            stride_v: nx,
            stride_plane: nx * ny,
        },
        _ => panic!("invalid Cartesian axis for halo stride"),
    }
}

#[inline]
fn halo_dispatch_1d(n_face: usize) -> (CubeCount, CubeDim) {
    let n_groups = (n_face as u32)
        .div_ceil(HALO_WORKGROUP)
        .clamp(1, HALO_MAX_GROUPS);
    (
        CubeCount::Static(n_groups, 1, 1),
        CubeDim::new_1d(HALO_WORKGROUP),
    )
}

#[cube]
fn crossing_slot_at(#[comptime] c: usize, slots_lo: u32, slots_hi: u32) -> usize {
    if comptime!(c < 6) {
        ((slots_lo >> comptime!((c * 5) as u32)) & 31u32) as usize
    } else {
        ((slots_hi >> comptime!(((c - 6) * 5) as u32)) & 31u32) as usize
    }
}

#[cube]
fn crossing_to_halo_at(#[comptime] c: usize, halo_mask: u32) -> bool {
    (halo_mask & comptime!(1u32 << (c as u32))) != 0u32
}

// ============================================================================
// Esoteric Pull Crossing DDF Face Kernels (FP32 / FP16S)
// ============================================================================

/// Packs `n_cross` Esoteric Pull crossing DDF face slots into a contiguous slot-major staging slab.
#[cube(launch_unchecked)]
pub fn pack_ddf_face_kernel<F: Float>(
    fi_src: &[F],
    slab_out: &mut [F],
    n_cells_src: u32,
    base_halo: u32,
    base_in: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    slots_lo: u32,
    slots_hi: u32,
    halo_mask: u32,
    #[comptime] n_cross: usize,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let b_halo = base_halo as usize;
    let b_in = base_in as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let off = u * su + v * sv;
        let cell_halo = b_halo + off;
        let cell_in = b_in + off;

        #[unroll]
        for c in 0usize..n_cross {
            let slot = crossing_slot_at(c, slots_lo, slots_hi);
            let to_halo = crossing_to_halo_at(c, halo_mask);
            let src_cell = if to_halo { cell_in } else { cell_halo };
            slab_out[c * n_face + tid] = fi_src[slot * nc_src + src_cell];
        }

        tid += stride;
    }
}

/// Unpacks `n_cross` Esoteric Pull crossing DDF face slots from a contiguous slab into `fi_dst`.
#[cube(launch_unchecked)]
pub fn unpack_ddf_face_kernel<F: Float>(
    slab_in: &[F],
    fi_dst: &mut [F],
    n_cells_dst: u32,
    base_in: u32,
    base_halo: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    slots_lo: u32,
    slots_hi: u32,
    halo_mask: u32,
    #[comptime] n_cross: usize,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_dst = n_cells_dst as usize;
    let b_in = base_in as usize;
    let b_halo = base_halo as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let off = u * su + v * sv;
        let cell_in = b_in + off;
        let cell_halo = b_halo + off;

        #[unroll]
        for c in 0usize..n_cross {
            let slot = crossing_slot_at(c, slots_lo, slots_hi);
            let to_halo = crossing_to_halo_at(c, halo_mask);
            let dst_cell = if to_halo { cell_halo } else { cell_in };
            fi_dst[slot * nc_dst + dst_cell] = slab_in[c * n_face + tid];
        }

        tid += stride;
    }
}

/// Directly copies `n_cross` Esoteric Pull crossing DDF face slots from `fi_src` to `fi_dst`
/// on the same `Client` without host staging.
#[cube(launch_unchecked)]
pub fn copy_ddf_face_direct_kernel<F: Float>(
    fi_src: &[F],
    fi_dst: &mut [F],
    n_cells_src: u32,
    n_cells_dst: u32,
    s_base_halo: u32,
    s_base_in: u32,
    r_base_in: u32,
    r_base_halo: u32,
    dim_u: u32,
    dim_v: u32,
    s_su: u32,
    s_sv: u32,
    r_su: u32,
    r_sv: u32,
    slots_lo: u32,
    slots_hi: u32,
    halo_mask: u32,
    #[comptime] n_cross: usize,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let nc_dst = n_cells_dst as usize;
    let sb_halo = s_base_halo as usize;
    let sb_in = s_base_in as usize;
    let rb_in = r_base_in as usize;
    let rb_halo = r_base_halo as usize;
    let s_su_u = s_su as usize;
    let s_sv_u = s_sv as usize;
    let r_su_u = r_su as usize;
    let r_sv_u = r_sv as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let off_src = u * s_su_u + v * s_sv_u;
        let off_dst = u * r_su_u + v * r_sv_u;
        let s_halo = sb_halo + off_src;
        let s_in = sb_in + off_src;
        let r_in = rb_in + off_dst;
        let r_halo = rb_halo + off_dst;

        #[unroll]
        for c in 0usize..n_cross {
            let slot = crossing_slot_at(c, slots_lo, slots_hi);
            let to_halo = crossing_to_halo_at(c, halo_mask);
            let src_cell = if to_halo { s_in } else { s_halo };
            let dst_cell = if to_halo { r_halo } else { r_in };
            fi_dst[slot * nc_dst + dst_cell] = fi_src[slot * nc_src + src_cell];
        }

        tid += stride;
    }
}

// ============================================================================
// Width-W / Multi-Component Field Slab Kernels (u32, f32, and Additive f32)
// ============================================================================

/// Packs `n_comp` SoA components across `width` halo planes into a contiguous `u32` slab.
#[cube(launch_unchecked)]
pub fn pack_u32_slab_kernel(
    src: &[u32],
    slab_out: &mut [u32],
    n_cells_src: u32,
    base: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    stride_plane: u32,
    width: u32,
    n_comp: u32,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let b_u = base as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let sp = stride_plane as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let cell_base = b_u + u * su + v * sv;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = comp * nc_src + cell_base + layer * sp;
                let dst_idx = (comp * w_u + layer) * n_face + tid;
                slab_out[dst_idx] = src[s_idx];
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

/// Unpacks `n_comp` SoA components across `width` halo planes from a contiguous `u32` slab.
#[cube(launch_unchecked)]
pub fn unpack_u32_slab_kernel(
    slab_in: &[u32],
    dst: &mut [u32],
    n_cells_dst: u32,
    base: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    stride_plane: u32,
    width: u32,
    n_comp: u32,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_dst = n_cells_dst as usize;
    let b_u = base as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let sp = stride_plane as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let cell_base = b_u + u * su + v * sv;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = (comp * w_u + layer) * n_face + tid;
                let d_idx = comp * nc_dst + cell_base + layer * sp;
                dst[d_idx] = slab_in[s_idx];
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

/// Directly copies `n_comp` SoA components across `width` halo planes of `u32` buffers on one `Client`.
#[cube(launch_unchecked)]
pub fn copy_u32_slab_direct_kernel(
    src: &[u32],
    dst: &mut [u32],
    n_cells_src: u32,
    n_cells_dst: u32,
    s_base: u32,
    r_base: u32,
    dim_u: u32,
    dim_v: u32,
    s_su: u32,
    s_sv: u32,
    s_sp: u32,
    r_su: u32,
    r_sv: u32,
    r_sp: u32,
    width: u32,
    n_comp: u32,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let nc_dst = n_cells_dst as usize;
    let sb = s_base as usize;
    let rb = r_base as usize;
    let s_su_u = s_su as usize;
    let s_sv_u = s_sv as usize;
    let s_sp_u = s_sp as usize;
    let r_su_u = r_su as usize;
    let r_sv_u = r_sv as usize;
    let r_sp_u = r_sp as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let s_cell_base = sb + u * s_su_u + v * s_sv_u;
        let r_cell_base = rb + u * r_su_u + v * r_sv_u;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = comp * nc_src + s_cell_base + layer * s_sp_u;
                let d_idx = comp * nc_dst + r_cell_base + layer * r_sp_u;
                dst[d_idx] = src[s_idx];
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

/// Packs `n_comp` SoA components across `width` halo planes into a contiguous `f32` slab,
/// optionally zeroing `src` in-place when `zero_src` is true (for cross-device force merges).
#[cube(launch_unchecked)]
pub fn pack_f32_slab_kernel(
    src: &mut [f32],
    slab_out: &mut [f32],
    n_cells_src: u32,
    base: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    stride_plane: u32,
    width: u32,
    n_comp: u32,
    #[comptime] zero_src: bool,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let b_u = base as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let sp = stride_plane as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let cell_base = b_u + u * su + v * sv;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = comp * nc_src + cell_base + layer * sp;
                let dst_idx = (comp * w_u + layer) * n_face + tid;
                slab_out[dst_idx] = src[s_idx];
                if comptime!(zero_src) {
                    src[s_idx] = 0.0_f32;
                }
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

/// Unpacks `n_comp` SoA components across `width` halo planes from a contiguous `f32` slab,
/// either assigning (`additive = false`) or accumulating `+=` (`additive = true`).
#[cube(launch_unchecked)]
pub fn unpack_f32_slab_kernel(
    slab_in: &[f32],
    dst: &mut [f32],
    n_cells_dst: u32,
    base: u32,
    dim_u: u32,
    dim_v: u32,
    stride_u: u32,
    stride_v: u32,
    stride_plane: u32,
    width: u32,
    n_comp: u32,
    #[comptime] additive: bool,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_dst = n_cells_dst as usize;
    let b_u = base as usize;
    let su = stride_u as usize;
    let sv = stride_v as usize;
    let sp = stride_plane as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let cell_base = b_u + u * su + v * sv;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = (comp * w_u + layer) * n_face + tid;
                let d_idx = comp * nc_dst + cell_base + layer * sp;
                if comptime!(additive) {
                    dst[d_idx] += slab_in[s_idx];
                } else {
                    dst[d_idx] = slab_in[s_idx];
                }
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

/// Directly copies or additively merges (`dst += src`, zeroing `src`) `n_comp` SoA components
/// across `width` halo planes of `f32` buffers on one `Client`.
#[cube(launch_unchecked)]
pub fn copy_f32_slab_direct_kernel(
    src: &mut [f32],
    dst: &mut [f32],
    n_cells_src: u32,
    n_cells_dst: u32,
    s_base: u32,
    r_base: u32,
    dim_u: u32,
    dim_v: u32,
    s_su: u32,
    s_sv: u32,
    s_sp: u32,
    r_su: u32,
    r_sv: u32,
    r_sp: u32,
    width: u32,
    n_comp: u32,
    #[comptime] additive_and_zero_src: bool,
) {
    let dim_u_u = dim_u as usize;
    let n_face = dim_u_u * (dim_v as usize);
    let nc_src = n_cells_src as usize;
    let nc_dst = n_cells_dst as usize;
    let sb = s_base as usize;
    let rb = r_base as usize;
    let s_su_u = s_su as usize;
    let s_sv_u = s_sv as usize;
    let s_sp_u = s_sp as usize;
    let r_su_u = r_su as usize;
    let r_sv_u = r_sv as usize;
    let r_sp_u = r_sp as usize;
    let w_u = width as usize;
    let nc_u = n_comp as usize;
    let stride = CUBE_COUNT * comptime!(HALO_WORKGROUP as usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_face {
        let u = tid % dim_u_u;
        let v = tid / dim_u_u;
        let s_cell_base = sb + u * s_su_u + v * s_sv_u;
        let r_cell_base = rb + u * r_su_u + v * r_sv_u;
        let mut comp = 0usize;
        while comp < nc_u {
            let mut layer = 0usize;
            while layer < w_u {
                let s_idx = comp * nc_src + s_cell_base + layer * s_sp_u;
                let d_idx = comp * nc_dst + r_cell_base + layer * r_sp_u;
                if comptime!(additive_and_zero_src) {
                    dst[d_idx] += src[s_idx];
                    src[s_idx] = 0.0_f32;
                } else {
                    dst[d_idx] = src[s_idx];
                }
                layer += 1usize;
            }
            comp += 1usize;
        }
        tid += stride;
    }
}

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

/// Packs `plan.n_cross` Esoteric Pull crossing DDF face slots from `fi_src` into `slab_out`.
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_ddf_face(
    client: &Client,
    fp16s: bool,
    plan: DdfCrossingPlan,
    fi_src: &Handle,
    q_src: usize,
    dims_src: [u32; 3],
    axis: usize,
    s_halo_plane: u32,
    s_in_plane: u32,
    slab_out: &Handle,
) {
    if plan.n_cross == 0 {
        return;
    }
    let fs = face_stride(dims_src, axis);
    let n_face = fs.face_cells();
    let n_cells_src = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    if n_face == 0 || n_cells_src == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let base_halo = fs.plane_base(s_halo_plane);
    let base_in = fs.plane_base(s_in_plane);
    unsafe {
        if fp16s {
            pack_ddf_face_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi_src.clone(), q_src * n_cells_src),
                BufferArg::from_raw_parts(slab_out.clone(), plan.n_cross * n_face),
                n_cells_src as u32,
                base_halo,
                base_in,
                fs.dim_u,
                fs.dim_v,
                fs.stride_u,
                fs.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        } else {
            pack_ddf_face_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi_src.clone(), q_src * n_cells_src),
                BufferArg::from_raw_parts(slab_out.clone(), plan.n_cross * n_face),
                n_cells_src as u32,
                base_halo,
                base_in,
                fs.dim_u,
                fs.dim_v,
                fs.stride_u,
                fs.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        }
    }
}

/// Unpacks `plan.n_cross` Esoteric Pull crossing DDF face slots from `slab_in` into `fi_dst`.
#[allow(clippy::too_many_arguments)]
pub fn launch_unpack_ddf_face(
    client: &Client,
    fp16s: bool,
    plan: DdfCrossingPlan,
    slab_in: &Handle,
    fi_dst: &Handle,
    q_dst: usize,
    dims_dst: [u32; 3],
    axis: usize,
    r_in_plane: u32,
    r_halo_plane: u32,
) {
    if plan.n_cross == 0 {
        return;
    }
    let fs = face_stride(dims_dst, axis);
    let n_face = fs.face_cells();
    let n_cells_dst = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || n_cells_dst == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let base_in = fs.plane_base(r_in_plane);
    let base_halo = fs.plane_base(r_halo_plane);
    unsafe {
        if fp16s {
            unpack_ddf_face_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(slab_in.clone(), plan.n_cross * n_face),
                BufferArg::from_raw_parts(fi_dst.clone(), q_dst * n_cells_dst),
                n_cells_dst as u32,
                base_in,
                base_halo,
                fs.dim_u,
                fs.dim_v,
                fs.stride_u,
                fs.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        } else {
            unpack_ddf_face_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(slab_in.clone(), plan.n_cross * n_face),
                BufferArg::from_raw_parts(fi_dst.clone(), q_dst * n_cells_dst),
                n_cells_dst as u32,
                base_in,
                base_halo,
                fs.dim_u,
                fs.dim_v,
                fs.stride_u,
                fs.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        }
    }
}

/// Directly copies `plan.n_cross` Esoteric Pull crossing DDF face slots from `fi_src` into `fi_dst`
/// on the same `Client` (`fi_src != fi_dst`).
#[allow(clippy::too_many_arguments)]
pub fn launch_copy_ddf_face_direct(
    client: &Client,
    fp16s: bool,
    plan: DdfCrossingPlan,
    fi_src: &Handle,
    q_src: usize,
    dims_src: [u32; 3],
    s_halo_plane: u32,
    s_in_plane: u32,
    fi_dst: &Handle,
    q_dst: usize,
    dims_dst: [u32; 3],
    axis: usize,
    r_in_plane: u32,
    r_halo_plane: u32,
) {
    if plan.n_cross == 0 {
        return;
    }
    let fs_src = face_stride(dims_src, axis);
    let fs_dst = face_stride(dims_dst, axis);
    debug_assert_eq!(fs_src.dim_u, fs_dst.dim_u);
    debug_assert_eq!(fs_src.dim_v, fs_dst.dim_v);
    let n_face = fs_src.face_cells();
    let n_cells_src = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    let n_cells_dst = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || n_cells_src == 0 || n_cells_dst == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    unsafe {
        if fp16s {
            copy_ddf_face_direct_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi_src.clone(), q_src * n_cells_src),
                BufferArg::from_raw_parts(fi_dst.clone(), q_dst * n_cells_dst),
                n_cells_src as u32,
                n_cells_dst as u32,
                fs_src.plane_base(s_halo_plane),
                fs_src.plane_base(s_in_plane),
                fs_dst.plane_base(r_in_plane),
                fs_dst.plane_base(r_halo_plane),
                fs_src.dim_u,
                fs_src.dim_v,
                fs_src.stride_u,
                fs_src.stride_v,
                fs_dst.stride_u,
                fs_dst.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        } else {
            copy_ddf_face_direct_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi_src.clone(), q_src * n_cells_src),
                BufferArg::from_raw_parts(fi_dst.clone(), q_dst * n_cells_dst),
                n_cells_src as u32,
                n_cells_dst as u32,
                fs_src.plane_base(s_halo_plane),
                fs_src.plane_base(s_in_plane),
                fs_dst.plane_base(r_in_plane),
                fs_dst.plane_base(r_halo_plane),
                fs_src.dim_u,
                fs_src.dim_v,
                fs_src.stride_u,
                fs_src.stride_v,
                fs_dst.stride_u,
                fs_dst.stride_v,
                plan.slots_lo,
                plan.slots_hi,
                plan.in_to_halo_mask,
                plan.n_cross,
            );
        }
    }
}

/// Packs `n_comp` SoA components over `width` consecutive planes starting at `plane0` from `u32` buffer `src`.
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_u32_slab(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
    slab_out: &Handle,
) {
    let fs = face_stride(dims_src, axis);
    let n_face = fs.face_cells();
    let n_cells = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    if n_face == 0 || n_cells == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let slab_len = (n_comp as usize) * (width as usize) * n_face;
    unsafe {
        pack_u32_slab_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(src.clone(), (n_comp as usize) * n_cells),
            BufferArg::from_raw_parts(slab_out.clone(), slab_len),
            n_cells as u32,
            fs.plane_base(plane0),
            fs.dim_u,
            fs.dim_v,
            fs.stride_u,
            fs.stride_v,
            fs.stride_plane,
            width,
            n_comp,
        );
    }
}

/// Unpacks `n_comp` SoA components over `width` consecutive planes starting at `plane0` into `u32` buffer `dst`.
#[allow(clippy::too_many_arguments)]
pub fn launch_unpack_u32_slab(
    client: &Client,
    slab_in: &Handle,
    dst: &Handle,
    dims_dst: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
) {
    let fs = face_stride(dims_dst, axis);
    let n_face = fs.face_cells();
    let n_cells = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || n_cells == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let slab_len = (n_comp as usize) * (width as usize) * n_face;
    unsafe {
        unpack_u32_slab_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(slab_in.clone(), slab_len),
            BufferArg::from_raw_parts(dst.clone(), (n_comp as usize) * n_cells),
            n_cells as u32,
            fs.plane_base(plane0),
            fs.dim_u,
            fs.dim_v,
            fs.stride_u,
            fs.stride_v,
            fs.stride_plane,
            width,
            n_comp,
        );
    }
}

/// Directly copies `n_comp` SoA components over `width` consecutive planes between `u32` buffers on one `Client`.
#[allow(clippy::too_many_arguments)]
pub fn launch_copy_u32_slab_direct(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    s_plane0: u32,
    dst: &Handle,
    dims_dst: [u32; 3],
    r_plane0: u32,
    axis: usize,
    width: u32,
    n_comp: u32,
) {
    let fs_src = face_stride(dims_src, axis);
    let fs_dst = face_stride(dims_dst, axis);
    debug_assert_eq!(fs_src.dim_u, fs_dst.dim_u);
    debug_assert_eq!(fs_src.dim_v, fs_dst.dim_v);
    let n_face = fs_src.face_cells();
    let nc_src = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    let nc_dst = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || nc_src == 0 || nc_dst == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    unsafe {
        copy_u32_slab_direct_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(src.clone(), (n_comp as usize) * nc_src),
            BufferArg::from_raw_parts(dst.clone(), (n_comp as usize) * nc_dst),
            nc_src as u32,
            nc_dst as u32,
            fs_src.plane_base(s_plane0),
            fs_dst.plane_base(r_plane0),
            fs_src.dim_u,
            fs_src.dim_v,
            fs_src.stride_u,
            fs_src.stride_v,
            fs_src.stride_plane,
            fs_dst.stride_u,
            fs_dst.stride_v,
            fs_dst.stride_plane,
            width,
            n_comp,
        );
    }
}

/// Packs `n_comp` SoA components over `width` planes from `f32` buffer `src` into `slab_out`.
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_f32_slab(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
    slab_out: &Handle,
) {
    launch_pack_f32_slab_impl(client, src, dims_src, axis, plane0, width, n_comp, slab_out, false);
}

/// Packs `n_comp` SoA components over `width` planes from `f32` buffer `src` into `slab_out` and
/// zeroes those packed elements in `src` (for cross-device `f_field` halo merges).
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_zero_f32_slab(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
    slab_out: &Handle,
) {
    launch_pack_f32_slab_impl(client, src, dims_src, axis, plane0, width, n_comp, slab_out, true);
}

#[allow(clippy::too_many_arguments)]
fn launch_pack_f32_slab_impl(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
    slab_out: &Handle,
    zero_src: bool,
) {
    let fs = face_stride(dims_src, axis);
    let n_face = fs.face_cells();
    let n_cells = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    if n_face == 0 || n_cells == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let slab_len = (n_comp as usize) * (width as usize) * n_face;
    unsafe {
        pack_f32_slab_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(src.clone(), (n_comp as usize) * n_cells),
            BufferArg::from_raw_parts(slab_out.clone(), slab_len),
            n_cells as u32,
            fs.plane_base(plane0),
            fs.dim_u,
            fs.dim_v,
            fs.stride_u,
            fs.stride_v,
            fs.stride_plane,
            width,
            n_comp,
            zero_src,
        );
    }
}

/// Unpacks `n_comp` SoA components over `width` planes from `slab_in` into `f32` buffer `dst`.
#[allow(clippy::too_many_arguments)]
pub fn launch_unpack_f32_slab(
    client: &Client,
    slab_in: &Handle,
    dst: &Handle,
    dims_dst: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
) {
    launch_unpack_f32_slab_impl(client, slab_in, dst, dims_dst, axis, plane0, width, n_comp, false);
}

/// Additively unpacks (`dst += slab_in`) `n_comp` SoA components over `width` planes into `f32` buffer `dst`.
#[allow(clippy::too_many_arguments)]
pub fn launch_unpack_add_f32_slab(
    client: &Client,
    slab_in: &Handle,
    dst: &Handle,
    dims_dst: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
) {
    launch_unpack_f32_slab_impl(client, slab_in, dst, dims_dst, axis, plane0, width, n_comp, true);
}

#[allow(clippy::too_many_arguments)]
fn launch_unpack_f32_slab_impl(
    client: &Client,
    slab_in: &Handle,
    dst: &Handle,
    dims_dst: [u32; 3],
    axis: usize,
    plane0: u32,
    width: u32,
    n_comp: u32,
    additive: bool,
) {
    let fs = face_stride(dims_dst, axis);
    let n_face = fs.face_cells();
    let n_cells = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || n_cells == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    let slab_len = (n_comp as usize) * (width as usize) * n_face;
    unsafe {
        unpack_f32_slab_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(slab_in.clone(), slab_len),
            BufferArg::from_raw_parts(dst.clone(), (n_comp as usize) * n_cells),
            n_cells as u32,
            fs.plane_base(plane0),
            fs.dim_u,
            fs.dim_v,
            fs.stride_u,
            fs.stride_v,
            fs.stride_plane,
            width,
            n_comp,
            additive,
        );
    }
}

/// Directly copies `n_comp` SoA components over `width` planes between `f32` buffers on one `Client`.
#[allow(clippy::too_many_arguments)]
pub fn launch_copy_f32_slab_direct(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    s_plane0: u32,
    dst: &Handle,
    dims_dst: [u32; 3],
    r_plane0: u32,
    axis: usize,
    width: u32,
    n_comp: u32,
) {
    launch_copy_f32_slab_direct_impl(
        client, src, dims_src, s_plane0, dst, dims_dst, r_plane0, axis, width, n_comp, false,
    );
}

/// Directly adds (`dst += src`) `n_comp` SoA components over `width` planes and zeroes `src`
/// (for intra-GPU `f_field` halo merges).
#[allow(clippy::too_many_arguments)]
pub fn launch_copy_add_f32_slab_direct(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    s_plane0: u32,
    dst: &Handle,
    dims_dst: [u32; 3],
    r_plane0: u32,
    axis: usize,
    width: u32,
    n_comp: u32,
) {
    launch_copy_f32_slab_direct_impl(
        client, src, dims_src, s_plane0, dst, dims_dst, r_plane0, axis, width, n_comp, true,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_copy_f32_slab_direct_impl(
    client: &Client,
    src: &Handle,
    dims_src: [u32; 3],
    s_plane0: u32,
    dst: &Handle,
    dims_dst: [u32; 3],
    r_plane0: u32,
    axis: usize,
    width: u32,
    n_comp: u32,
    additive_and_zero_src: bool,
) {
    let fs_src = face_stride(dims_src, axis);
    let fs_dst = face_stride(dims_dst, axis);
    debug_assert_eq!(fs_src.dim_u, fs_dst.dim_u);
    debug_assert_eq!(fs_src.dim_v, fs_dst.dim_v);
    let n_face = fs_src.face_cells();
    let nc_src = (dims_src[0] as usize) * (dims_src[1] as usize) * (dims_src[2] as usize);
    let nc_dst = (dims_dst[0] as usize) * (dims_dst[1] as usize) * (dims_dst[2] as usize);
    if n_face == 0 || nc_src == 0 || nc_dst == 0 || width == 0 || n_comp == 0 {
        return;
    }
    let (cube_count, cube_dim) = halo_dispatch_1d(n_face);
    unsafe {
        copy_f32_slab_direct_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(src.clone(), (n_comp as usize) * nc_src),
            BufferArg::from_raw_parts(dst.clone(), (n_comp as usize) * nc_dst),
            nc_src as u32,
            nc_dst as u32,
            fs_src.plane_base(s_plane0),
            fs_dst.plane_base(r_plane0),
            fs_src.dim_u,
            fs_src.dim_v,
            fs_src.stride_u,
            fs_src.stride_v,
            fs_src.stride_plane,
            fs_dst.stride_u,
            fs_dst.stride_v,
            fs_dst.stride_plane,
            width,
            n_comp,
            additive_and_zero_src,
        );
    }
}

// ============================================================================
// GPU Bitwise Parity & Halo Self-Test (`--selftest`)
// ============================================================================

struct SubTestDom {
    origin: [u32; 3],
    dims: [u32; 3],
    halo: [u32; 3],
    ibox: InteriorBox,
    ccfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    fi: Handle,
    gi: Option<Handle>,
    flags: Handle,
    rho: Handle,
    u: Handle,
    f_field: Handle,
    t_buf: Option<Handle>,
}

/// Runs sequential `X -> Y -> Z` crossing DDF halo exchange between padded sub-domains (`Da` split
/// periodic grid) for step `next_t` parity, using either direct GPU copies or host pack/unpack
/// staging to exercise both kernel paths.
#[allow(clippy::too_many_arguments)]
fn sweep_ddf_halos_test(
    client: &Client,
    doms: &[SubTestDom],
    split: [u32; 3],
    next_t: u64,
    use_staging: bool,
    thermal: bool,
) -> Result<(), String> {
    let next_parity = (next_t & 1) != 0;
    let dx = split[0] as usize;
    let dy = split[1] as usize;
    let dz = split[2] as usize;
    let sid_of = |x: usize, y: usize, z: usize| -> usize { (z * dy + y) * dx + x };

    for axis in 0..3_usize {
        if split[axis] <= 1 {
            continue;
        }
        // Snapshot pending crossing transfers across all sub-domains along `axis`.
        let mut staged_hydro: Vec<(usize, u32, u32, DdfCrossingPlan, Handle)> = Vec::new();
        let mut staged_therm: Vec<(usize, u32, u32, DdfCrossingPlan, Handle)> = Vec::new();

        for z in 0..dz {
            for y in 0..dy {
                for x in 0..dx {
                    let r_sid = sid_of(x, y, z);
                    let r = &doms[r_sid];
                    for &d_pos in &[false, true] {
                        let s_coords = match axis {
                            0 => [
                                if d_pos { (x + 1) % dx } else { (x + dx - 1) % dx },
                                y,
                                z,
                            ],
                            1 => [
                                x,
                                if d_pos { (y + 1) % dy } else { (y + dy - 1) % dy },
                                z,
                            ],
                            _ => [
                                x,
                                y,
                                if d_pos { (z + 1) % dz } else { (z + dz - 1) % dz },
                            ],
                        };
                        let s_sid = sid_of(s_coords[0], s_coords[1], s_coords[2]);
                        let s = &doms[s_sid];

                        let (s_halo, s_in, r_in, r_halo) = if d_pos {
                            // Receiver `+axis` face <- Sender `-axis` face.
                            (
                                s.halo[axis] - 1,
                                s.halo[axis],
                                r.halo[axis] + r.ibox_dim(axis) - 1,
                                r.halo[axis] + r.ibox_dim(axis),
                            )
                        } else {
                            // Receiver `-axis` face <- Sender `+axis` face.
                            (
                                s.halo[axis] + s.ibox_dim(axis),
                                s.halo[axis] + s.ibox_dim(axis) - 1,
                                r.halo[axis],
                                r.halo[axis] - 1,
                            )
                        };

                        let plan =
                            hydro_crossing_plan(s.ccfg.lattice, axis, d_pos, next_parity);
                        if use_staging {
                            let n_face = face_stride(s.dims, axis).face_cells();
                            let elem_bytes = if s.ccfg.fp16s { 2 } else { 4 };
                            let slab_s = client.empty(plan.n_cross * n_face * elem_bytes);
                            launch_pack_ddf_face(
                                client,
                                s.ccfg.fp16s,
                                plan,
                                &s.fi,
                                s.ccfg.q(),
                                s.dims,
                                axis,
                                s_halo,
                                s_in,
                                &slab_s,
                            );
                            // Round-trip through host staging to verify packed slab portability.
                            HostStaging::sync(client)?;
                            let slab_r = if s.ccfg.fp16s {
                                let host: Vec<u16> = HostStaging::read_typed(client, slab_s)?;
                                HostStaging::upload_slice(client, &host)
                            } else {
                                let host: Vec<f32> = HostStaging::read_typed(client, slab_s)?;
                                HostStaging::upload_slice(client, &host)
                            };
                            staged_hydro.push((r_sid, r_in, r_halo, plan, slab_r));
                        } else {
                            launch_copy_ddf_face_direct(
                                client,
                                s.ccfg.fp16s,
                                plan,
                                &s.fi,
                                s.ccfg.q(),
                                s.dims,
                                s_halo,
                                s_in,
                                &r.fi,
                                r.ccfg.q(),
                                r.dims,
                                axis,
                                r_in,
                                r_halo,
                            );
                        }

                        if thermal {
                            let tplan = thermal_crossing_plan(
                                s.tcfg.lattice,
                                axis,
                                d_pos,
                                next_parity,
                            );
                            let s_gi = s.gi.as_ref().unwrap();
                            let r_gi = r.gi.as_ref().unwrap();
                            if use_staging {
                                let n_face = face_stride(s.dims, axis).face_cells();
                                let slab_s = client.empty(tplan.n_cross * n_face * 4);
                                launch_pack_ddf_face(
                                    client,
                                    false,
                                    tplan,
                                    s_gi,
                                    s.tcfg.q(),
                                    s.dims,
                                    axis,
                                    s_halo,
                                    s_in,
                                    &slab_s,
                                );
                                HostStaging::sync(client)?;
                                let host: Vec<f32> = HostStaging::read_typed(client, slab_s)?;
                                let slab_r = HostStaging::upload_slice(client, &host);
                                staged_therm.push((r_sid, r_in, r_halo, tplan, slab_r));
                            } else {
                                launch_copy_ddf_face_direct(
                                    client,
                                    false,
                                    tplan,
                                    s_gi,
                                    s.tcfg.q(),
                                    s.dims,
                                    s_halo,
                                    s_in,
                                    r_gi,
                                    r.tcfg.q(),
                                    r.dims,
                                    axis,
                                    r_in,
                                    r_halo,
                                );
                            }
                        }
                    }
                }
            }
        }

        for (r_sid, r_in, r_halo, plan, slab_r) in staged_hydro {
            let r = &doms[r_sid];
            launch_unpack_ddf_face(
                client,
                r.ccfg.fp16s,
                plan,
                &slab_r,
                &r.fi,
                r.ccfg.q(),
                r.dims,
                axis,
                r_in,
                r_halo,
            );
        }
        for (r_sid, r_in, r_halo, tplan, slab_r) in staged_therm {
            let r = &doms[r_sid];
            launch_unpack_ddf_face(
                client,
                false,
                tplan,
                &slab_r,
                r.gi.as_ref().unwrap(),
                r.tcfg.q(),
                r.dims,
                axis,
                r_in,
                r_halo,
            );
        }
    }
    Ok(())
}

impl SubTestDom {
    #[inline]
    fn ibox_dim(&self, axis: usize) -> u32 {
        match axis {
            0 => self.ibox.inx,
            1 => self.ibox.iny,
            _ => self.ibox.inz,
        }
    }
}

fn verify_split_bitwise(
    client: &Client,
    lattice: LatticeKind,
    fp16s: bool,
    les: bool,
    thermal: bool,
    global: [u32; 3],
    split: [u32; 3],
    use_staging: bool,
    label: &str,
) -> Result<(), String> {
    let steps = 16_u64;
    let halo_w = 1_u32;
    let gx_n = global[0];
    let gy_n = global[1];
    let gz_n = global[2];
    let n_glob = (gx_n as usize) * (gy_n as usize) * (gz_n as usize);
    let beta = if thermal { 0.8_f32 } else { 0.0_f32 };
    let f_vol = [1.0e-4_f32, -2.5e-4_f32, 0.0_f32];
    let tau0 = 0.78_f32;
    let alpha_arg = 0.22_f32;

    let mut flags_g = vec![CELL_FLUID; n_glob];
    let mut rho_g = vec![1.0_f32; n_glob];
    let mut u_g = vec![0.0_f32; 3 * n_glob];
    let f_g = vec![0.0_f32; 3 * n_glob];
    let mut t_g = vec![1.0_f32; n_glob];

    let idx_g = |x: u32, y: u32, z: u32| -> usize { ((z * gy_n + y) * gx_n + x) as usize };
    for z in 0..gz_n {
        for y in 0..gy_n {
            for x in 0..gx_n {
                let n = idx_g(x, y, z);
                let fx = (x as f32) / (gx_n as f32);
                let fy = (y as f32) / (gy_n as f32);
                let fz = (z as f32) / (gz_n as f32);
                let phase = 2.0_f32 * std::f32::consts::PI * (fx + fy + fz);
                rho_g[n] = 1.0_f32 + 0.015_f32 * phase.sin();
                u_g[n] = 0.025_f32 * phase.cos();
                u_g[n_glob + n] = -0.018_f32 * phase.sin();
                if gz_n > 1 {
                    u_g[2 * n_glob + n] = 0.012_f32 * (2.0_f32 * std::f32::consts::PI * fz).cos();
                }
                if thermal {
                    t_g[n] = 1.0_f32 + 0.15_f32 * (phase + 0.4_f32).sin();
                }
            }
        }
    }

    // Place a solid cell on the split seam (`x = gx_n / 2 - 1`) + fixed-T cell across the seam.
    if gx_n >= 8 && gy_n >= 8 {
        let sx = gx_n / 2 - 1;
        let sy = gy_n / 2 - 1;
        let sz = gz_n / 2;
        let s_idx = idx_g(sx, sy, sz);
        flags_g[s_idx] = CELL_SOLID;
        u_g[s_idx] = 0.0;
        u_g[n_glob + s_idx] = 0.0;
        u_g[2 * n_glob + s_idx] = 0.0;
        if thermal {
            let t_idx = idx_g(sx + 1, sy, sz);
            flags_g[t_idx] = CELL_FLUID | CELL_TEMP_FIXED;
            t_g[t_idx] = 1.25_f32;
        }
    }

    // 1. Single-domain reference (`split = 1,1,1`).
    let ref_cfg = CoreLaunchCfg {
        lattice,
        fp16s,
        les,
        nx: gx_n,
        ny: gy_n,
        nz: gz_n,
        tau0,
        f_vol,
    };
    let ref_tcfg = ThermalLaunchCfg::from_core(ref_cfg, alpha_arg);
    let elem_bytes = if fp16s { 2 } else { 4 };
    let fi_ref = client.empty(ref_cfg.q() * n_glob * elem_bytes);
    let flags_ref = HostStaging::upload_slice(client, &flags_g);
    let rho_ref = HostStaging::upload_slice(client, &rho_g);
    let u_ref = HostStaging::upload_slice(client, &u_g);
    let f_ref = HostStaging::upload_slice(client, &f_g);
    let gi_ref = if thermal {
        Some(client.empty(ref_tcfg.q() * n_glob * 4))
    } else {
        None
    };
    let t_ref = if thermal {
        Some(HostStaging::upload_slice(client, &t_g))
    } else {
        None
    };

    launch_seed_equilibrium(client, ref_cfg, &fi_ref, &flags_ref, &rho_ref, &u_ref);
    if let (Some(gi), Some(tb)) = (&gi_ref, &t_ref) {
        launch_thermal_init_equil(client, ref_tcfg, gi, tb, &u_ref);
        for step in 0..steps {
            launch_collide_and_stream_thermal(
                client, ref_cfg, ref_tcfg, step, &fi_ref, gi, &flags_ref, &rho_ref, tb, None,
                &u_ref, &f_ref, beta,
            );
        }
        launch_thermal_update_t(client, ref_tcfg, steps, gi, &flags_ref, tb, None, &u_ref);
        launch_macroscopic_update_ext(
            client,
            ref_cfg,
            steps,
            &fi_ref,
            &flags_ref,
            &rho_ref,
            &u_ref,
            &f_ref,
            Some((tb, beta)),
        );
    } else {
        for step in 0..steps {
            launch_collide_and_stream_ext(
                client, ref_cfg, step, &fi_ref, &flags_ref, &rho_ref, &u_ref, &f_ref, None,
            );
        }
        launch_macroscopic_update_ext(
            client, ref_cfg, steps, &fi_ref, &flags_ref, &rho_ref, &u_ref, &f_ref, None,
        );
    }

    // 2. Decomposed multi-subdomain run.
    let dx = split[0];
    let dy = split[1];
    let dz = split[2];
    let sub_w = [gx_n / dx, gy_n / dy, gz_n / dz];
    assert_eq!(sub_w[0] * dx, gx_n);
    assert_eq!(sub_w[1] * dy, gy_n);
    assert_eq!(sub_w[2] * dz, gz_n);

    let halo = [
        if dx > 1 { halo_w } else { 0 },
        if dy > 1 { halo_w } else { 0 },
        if dz > 1 { halo_w } else { 0 },
    ];
    let dims = [
        sub_w[0] + 2 * halo[0],
        sub_w[1] + 2 * halo[1],
        sub_w[2] + 2 * halo[2],
    ];
    let n_sub = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);

    let mut doms = Vec::with_capacity((dx * dy * dz) as usize);
    for sz in 0..dz {
        for sy in 0..dy {
            for sx in 0..dx {
                let origin = [sx * sub_w[0], sy * sub_w[1], sz * sub_w[2]];
                let mut f_loc = vec![CELL_FLUID; n_sub];
                let mut r_loc = vec![1.0_f32; n_sub];
                let mut u_loc = vec![0.0_f32; 3 * n_sub];
                let mut t_loc = vec![1.0_f32; n_sub];
                for lz in 0..dims[2] {
                    let gz_i = ((origin[2] as i32 + lz as i32 - halo[2] as i32)
                        .rem_euclid(gz_n as i32)) as u32;
                    for ly in 0..dims[1] {
                        let gy_i = ((origin[1] as i32 + ly as i32 - halo[1] as i32)
                            .rem_euclid(gy_n as i32)) as u32;
                        for lx in 0..dims[0] {
                            let gx_i = ((origin[0] as i32 + lx as i32 - halo[0] as i32)
                                .rem_euclid(gx_n as i32)) as u32;
                            let nl = ((lz * dims[1] + ly) * dims[0] + lx) as usize;
                            let ng = idx_g(gx_i, gy_i, gz_i);
                            f_loc[nl] = flags_g[ng];
                            r_loc[nl] = rho_g[ng];
                            u_loc[nl] = u_g[ng];
                            u_loc[n_sub + nl] = u_g[n_glob + ng];
                            u_loc[2 * n_sub + nl] = u_g[2 * n_glob + ng];
                            t_loc[nl] = t_g[ng];
                        }
                    }
                }
                let ccfg = CoreLaunchCfg {
                    lattice,
                    fp16s,
                    les,
                    nx: dims[0],
                    ny: dims[1],
                    nz: dims[2],
                    tau0,
                    f_vol,
                };
                let tcfg = ThermalLaunchCfg::from_core(ccfg, alpha_arg);
                let ibox = InteriorBox {
                    hx: halo[0],
                    hy: halo[1],
                    hz: halo[2],
                    inx: sub_w[0],
                    iny: sub_w[1],
                    inz: sub_w[2],
                };
                let fi = client.empty(ccfg.q() * n_sub * elem_bytes);
                let gi = if thermal {
                    Some(client.empty(tcfg.q() * n_sub * 4))
                } else {
                    None
                };
                let flags = HostStaging::upload_slice(client, &f_loc);
                let rho = HostStaging::upload_slice(client, &r_loc);
                let u = HostStaging::upload_slice(client, &u_loc);
                let f_field = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_sub]);
                let t_buf = if thermal {
                    Some(HostStaging::upload_slice(client, &t_loc))
                } else {
                    None
                };
                launch_seed_equilibrium(client, ccfg, &fi, &flags, &rho, &u);
                if let (Some(gh), Some(th)) = (&gi, &t_buf) {
                    launch_thermal_init_equil(client, tcfg, gh, th, &u);
                }
                doms.push(SubTestDom {
                    origin,
                    dims,
                    halo,
                    ibox,
                    ccfg,
                    tcfg,
                    fi,
                    gi,
                    flags,
                    rho,
                    u,
                    f_field,
                    t_buf,
                });
            }
        }
    }
    // Synchronize t=0 crossing DDF halos cleanly across split boundaries before step 0.
    sweep_ddf_halos_test(client, &doms, split, 0, use_staging, thermal)?;

    for step in 0..steps {
        for d in &doms {
            if thermal {
                launch_collide_and_stream_thermal_sub(
                    client,
                    d.ccfg,
                    d.tcfg,
                    step,
                    &d.fi,
                    d.gi.as_ref().unwrap(),
                    &d.flags,
                    &d.rho,
                    d.t_buf.as_ref().unwrap(),
                    None,
                    &d.u,
                    &d.f_field,
                    beta,
                    d.ibox,
                );
            } else {
                launch_collide_and_stream_ext_sub(
                    client, d.ccfg, step, &d.fi, &d.flags, &d.rho, &d.u, &d.f_field, None, d.ibox,
                );
            }
        }
        sweep_ddf_halos_test(client, &doms, split, step + 1, use_staging, thermal)?;
    }

    for d in &doms {
        if thermal {
            launch_thermal_update_t_sub(
                client,
                d.tcfg,
                steps,
                d.gi.as_ref().unwrap(),
                &d.flags,
                d.t_buf.as_ref().unwrap(),
                None,
                &d.u,
                d.ibox,
            );
            launch_macroscopic_update_ext_sub(
                client,
                d.ccfg,
                steps,
                &d.fi,
                &d.flags,
                &d.rho,
                &d.u,
                &d.f_field,
                Some((d.t_buf.as_ref().unwrap(), beta)),
                d.ibox,
            );
        } else {
            launch_macroscopic_update_ext_sub(
                client, d.ccfg, steps, &d.fi, &d.flags, &d.rho, &d.u, &d.f_field, None, d.ibox,
            );
        }
    }

    // Verify subgrid max_speed_sq matches single-domain max_speed_sq bitwise.
    let ref_max_h = HostStaging::upload_slice(client, &[0_u32]);
    enqueue_max_speed_sq_sub(
        client,
        ref_cfg,
        &flags_ref,
        &u_ref,
        &ref_max_h,
        InteriorBox::full(gx_n, gy_n, gz_n),
    );
    let mut sub_max_hs = Vec::with_capacity(doms.len());
    for d in &doms {
        let mh = HostStaging::upload_slice(client, &[0_u32]);
        enqueue_max_speed_sq_sub(client, d.ccfg, &d.flags, &d.u, &mh, d.ibox);
        sub_max_hs.push(mh);
    }

    HostStaging::sync(client)?;
    let rho_ref_h: Vec<f32> = HostStaging::read_typed(client, rho_ref)?;
    let u_ref_h: Vec<f32> = HostStaging::read_typed(client, u_ref)?;
    let t_ref_h: Option<Vec<f32>> = match t_ref {
        Some(th) => Some(HostStaging::read_typed(client, th)?),
        None => None,
    };
    let ref_max_bits: Vec<u32> = HostStaging::read_typed(client, ref_max_h)?;
    let mut sub_max_bits = 0_u32;
    for mh in sub_max_hs {
        let v: Vec<u32> = HostStaging::read_typed(client, mh)?;
        if v[0] > sub_max_bits {
            sub_max_bits = v[0];
        }
    }
    if sub_max_bits != ref_max_bits[0] {
        return Err(format!(
            "{label}: max_speed_sq bits mismatch (split=0x{:08x} vs ref=0x{:08x})",
            sub_max_bits, ref_max_bits[0]
        ));
    }

    for d in &doms {
        let r_h: Vec<f32> = HostStaging::read_typed(client, d.rho.clone())?;
        let u_h: Vec<f32> = HostStaging::read_typed(client, d.u.clone())?;
        let t_h: Option<Vec<f32>> = match &d.t_buf {
            Some(th) => Some(HostStaging::read_typed(client, th.clone())?),
            None => None,
        };
        for lz in 0..d.ibox.inz {
            let gz_i = d.origin[2] + lz;
            let pz = d.halo[2] + lz;
            for ly in 0..d.ibox.iny {
                let gy_i = d.origin[1] + ly;
                let py = d.halo[1] + ly;
                for lx in 0..d.ibox.inx {
                    let gx_i = d.origin[0] + lx;
                    let px = d.halo[0] + lx;
                    let nl = ((pz * d.dims[1] + py) * d.dims[0] + px) as usize;
                    let ng = idx_g(gx_i, gy_i, gz_i);
                    if (flags_g[ng] & MASK_BOUNDARY) == CELL_SOLID {
                        continue;
                    }
                    if r_h[nl].to_bits() != rho_ref_h[ng].to_bits() {
                        return Err(format!(
                            "{label}: rho mismatch at ({gx_i},{gy_i},{gz_i}): sub={:?} vs ref={:?}",
                            r_h[nl], rho_ref_h[ng]
                        ));
                    }
                    for comp in 0..3 {
                        let a = u_h[comp * n_sub + nl];
                        let b = u_ref_h[comp * n_glob + ng];
                        if a.to_bits() != b.to_bits() {
                            return Err(format!(
                                "{label}: u[{comp}] mismatch at ({gx_i},{gy_i},{gz_i}): sub={a:?} vs ref={b:?}"
                            ));
                        }
                    }
                    if let (Some(th), Some(tr)) = (&t_h, &t_ref_h) {
                        if th[nl].to_bits() != tr[ng].to_bits() {
                            return Err(format!(
                                "{label}: T mismatch at ({gx_i},{gy_i},{gz_i}): sub={:?} vs ref={:?}",
                                th[nl], tr[ng]
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Verifies Phase 6a slab pack/unpack/direct kernels (`u32`, `f32`, additive force halo merge)
/// and bitwise-exact `split=2,1,1`, `2,2,1`, `2,2,2` parity after 16 steps across `D2Q9`,
/// `D3Q19`, `D3Q27`, `FP32`/`FP16S`, Smagorinsky LES, and coupled thermal `D2Q5`/`D3Q7`.
pub fn check_halo_phase6(client: &Client) -> Result<String, String> {
    let f16_usage = client
        .properties()
        .features
        .type_usage(f16::elem_type_native().into());
    let has_f16 =
        f16_usage.contains(TypeUsage::Buffer) && f16_usage.contains(TypeUsage::Arithmetic);

    // 1. Check width-2 u32 slab (`flags`/`SCALARS`), width-2 f32 multi-component slab, and
    //    additive force-halo corner merge (`X -> Y` direct & staged).
    {
        let dims = [8u32, 8u32, 1u32]; // padded 4x4 interior with H=2 halos on X,Y
        let n = 64usize;
        let idx = |x: u32, y: u32| -> usize { (y * 8 + x) as usize };
        let mut flags_src = vec![0u32; n];
        for y in 0..8 {
            for x in 0..8 {
                flags_src[idx(x, y)] = y * 100 + x + 1;
            }
        }
        let d_src = HostStaging::upload_slice(client, &flags_src);
        let d_dst = HostStaging::upload_slice(client, &vec![0u32; n]);
        let d_dst_dir = HostStaging::upload_slice(client, &vec![0u32; n]);
        let d_slab = client.empty(2 * 8 * 4);
        // Copy 2 layers x=[6..8) of `src` to x=[0..2) of `dst` via pack+unpack, and Y layers [4..6) -> [6..8) directly into `d_dst_dir`.
        launch_pack_u32_slab(client, &d_src, dims, 0, 6, 2, 1, &d_slab);
        launch_unpack_u32_slab(client, &d_slab, &d_dst, dims, 0, 0, 2, 1);
        launch_copy_u32_slab_direct(client, &d_src, dims, 4, &d_dst_dir, dims, 6, 1, 2, 1);

        // Force halo additive merge across X->Y corner AND non-additive f32 width-2 slab check:
        let mut f_src = vec![0.0_f32; 3 * n];
        let corner = idx(6, 6);
        f_src[corner] = 1.5;
        f_src[n + corner] = -2.25;
        f_src[2 * n + corner] = 0.75;
        let d_fsrc = HostStaging::upload_slice(client, &f_src);
        let d_fdst = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n]);
        let d_fdst_plain = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n]);
        let d_fslab = client.empty(3 * 2 * 8 * 4);
        // Non-additive pack/unpack + direct f32 width-2 slab check (`n_comp=3, width=2`).
        launch_pack_f32_slab(client, &d_fsrc, dims, 0, 5, 2, 3, &d_fslab);
        launch_unpack_f32_slab(client, &d_fslab, &d_fdst_plain, dims, 0, 1, 2, 3);
        launch_copy_f32_slab_direct(client, &d_fsrc, dims, 5, &d_fdst_plain, dims, 3, 1, 2, 3);
        // X-sweep additive: move f_src[x=6..7] into f_dst[x=2..3] via direct additive copy.
        launch_copy_add_f32_slab_direct(client, &d_fsrc, dims, 6, &d_fdst, dims, 2, 0, 1, 3);
        // Y-sweep additive: move f_dst[y=6..7] (now holding corner at (2,6)) via pack_zero + unpack_add into y=2..3.
        launch_pack_zero_f32_slab(client, &d_fdst, dims, 1, 6, 1, 3, &d_fslab);
        launch_unpack_add_f32_slab(client, &d_fslab, &d_fdst, dims, 1, 2, 1, 3);

        HostStaging::sync(client)?;
        let out_fplain: Vec<f32> = HostStaging::read_typed(client, d_fdst_plain)?;
        if out_fplain[idx(2, 6)] != 1.5
            || out_fplain[n + idx(2, 6)] != -2.25
            || out_fplain[idx(6, 4)] != 1.5
            || out_fplain[2 * n + idx(6, 4)] != 0.75
        {
            return Err("non-additive f32 width-2 pack/unpack/direct mismatch".to_string());
        }
        let out_u32: Vec<u32> = HostStaging::read_typed(client, d_dst)?;
        let out_u32_dir: Vec<u32> = HostStaging::read_typed(client, d_dst_dir)?;
        for y in 0..8u32 {
            for x in 0..2u32 {
                if out_u32[idx(x, y)] != flags_src[idx(x + 6, y)] {
                    return Err(format!("u32 width-2 pack/unpack mismatch at ({x},{y})"));
                }
            }
        }
        for y in 6..8u32 {
            for x in 0..8u32 {
                if out_u32_dir[idx(x, y)] != flags_src[idx(x, y - 2)] {
                    return Err(format!("u32 width-2 direct copy mismatch at ({x},{y})"));
                }
            }
        }
        let out_fsrc: Vec<f32> = HostStaging::read_typed(client, d_fsrc)?;
        let out_fdst: Vec<f32> = HostStaging::read_typed(client, d_fdst)?;
        let target = idx(2, 2);
        if (out_fdst[target] - 1.5).abs() > 1e-6
            || (out_fdst[n + target] + 2.25).abs() > 1e-6
            || (out_fdst[2 * n + target] - 0.75).abs() > 1e-6
            || out_fsrc[corner] != 0.0
            || out_fdst[idx(2, 6)] != 0.0
        {
            return Err("additive f32 X->Y corner force merge or zeroing failed".to_string());
        }
    }

    // 2. Bitwise-exact 16-step decomposed LBM checks.
    verify_split_bitwise(
        client,
        LatticeKind::D2Q9,
        false,
        false,
        false,
        [12, 12, 1],
        [2, 1, 1],
        false,
        "D2Q9 FP32 split=2,1,1 direct",
    )?;
    verify_split_bitwise(
        client,
        LatticeKind::D2Q9,
        false,
        true,
        false,
        [12, 12, 1],
        [2, 2, 1],
        true,
        "D2Q9 LES FP32 split=2,2,1 staged",
    )?;
    verify_split_bitwise(
        client,
        LatticeKind::D2Q9,
        false,
        false,
        true,
        [12, 12, 1],
        [2, 2, 1],
        false,
        "D2Q9+D2Q5 thermal split=2,2,1 direct",
    )?;
    verify_split_bitwise(
        client,
        LatticeKind::D3Q19,
        false,
        false,
        false,
        [8, 8, 8],
        [2, 2, 2],
        false,
        "D3Q19 FP32 split=2,2,2 direct",
    )?;
    verify_split_bitwise(
        client,
        LatticeKind::D3Q27,
        false,
        false,
        false,
        [8, 8, 8],
        [2, 2, 2],
        true,
        "D3Q27 FP32 split=2,2,2 staged",
    )?;
    verify_split_bitwise(
        client,
        LatticeKind::D3Q19,
        false,
        false,
        true,
        [8, 8, 8],
        [2, 2, 2],
        false,
        "D3Q19+D3Q7 thermal split=2,2,2 direct",
    )?;

    if has_f16 {
        verify_split_bitwise(
            client,
            LatticeKind::D2Q9,
            true,
            false,
            false,
            [12, 12, 1],
            [2, 2, 1],
            true,
            "D2Q9 FP16S split=2,2,1 staged",
        )?;
        verify_split_bitwise(
            client,
            LatticeKind::D3Q19,
            true,
            false,
            false,
            [8, 8, 8],
            [2, 2, 2],
            false,
            "D3Q19 FP16S split=2,2,2 direct",
        )?;
    }

    Ok(format!(
        "D2Q9/D3Q19/D3Q27 + D2Q5/D3Q7{} split=[2,1,1]/[2,2,1]/[2,2,2] bitwise identical (0 ULPs)",
        if has_f16 { " + FP16S" } else { "" }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_counts_and_slots_match_esoteric_pull_spec() {
        for &(kind, expected) in &[
            (LatticeKind::D2Q9, 3_usize),
            (LatticeKind::D3Q19, 5_usize),
            (LatticeKind::D3Q27, 9_usize),
        ] {
            for axis in 0..kind.dim() {
                for d_pos in [false, true] {
                    for next_parity in [false, true] {
                        let plan = hydro_crossing_plan(kind, axis, d_pos, next_parity);
                        assert_eq!(plan.n_cross, expected);
                        let mut seen = std::collections::HashSet::new();
                        for c in 0..plan.n_cross {
                            let (slot, _to_halo) = plan.entry(c);
                            assert!(slot >= 1 && slot < kind.q());
                            assert!(seen.insert(slot));
                        }
                    }
                }
            }
        }

        for kind in [ThermalLatticeKind::D2Q5, ThermalLatticeKind::D3Q7] {
            for axis in 0..kind.dim() {
                for d_pos in [false, true] {
                    for next_parity in [false, true] {
                        let plan = thermal_crossing_plan(kind, axis, d_pos, next_parity);
                        assert_eq!(plan.n_cross, 1);
                        let (slot, _) = plan.entry(0);
                        assert!(slot >= 1 && slot < kind.q());
                    }
                }
            }
        }
    }
}

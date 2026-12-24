//! GPU voxelization, moving-boundary flagging, Galilean-invariant Wen (2014)
//! momentum exchange, conservative cell-pool accounting, velocity-shift (`wall_dv`), refill,
//! and mass-settlement kernels.
//!
//! Coordinate convention (`lbm/PROTOCOL.md`):
//! - Global box cell `(x, y, z)` spans `[x, x + 1) × [y, y + 1) × [z, z + 1)` with center
//!   `(x + 0.5, y + 0.5, z + 0.5)` (`z = 0.5` in 2D).
//! - Triangles (`tris_xyz`) and polygon vertices (`verts_xy`) arrive already transformed
//!   and jittered in global box cell coordinates (matching host bounding boxes) for one periodic
//!   image.
//!
//! References:
//! - M. Schwarz, H.-P. Seidel, "Fast parallel surface and solid voxelization on GPUs,"
//!   ACM Trans. Graph. 29(6), 179, 2010 (tiled column ray-parity, top-left edge inclusion).
//! - B. Wen, C. Zhang, Y. Tu, C. Wang, H. Fang, "Galilean invariant fluid-solid interfacial
//!   dynamics in lattice Boltzmann simulations," J. Comput. Phys. 266, 161–170, 2014.
//! - A. J. C. Ladd, "Numerical simulations of particulate suspensions via a discretized Boltzmann
//!   equation. Part 1. Theoretical foundation," J. Fluid Mech. 271, 285–309, 1994.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SLIP_LAYER, CELL_SOLID, FS_FLUID, FS_GAS, FS_INTERFACE, FS_MASK,
    MASK_BOUNDARY,
};
use crate::kernels::compressible::{comp_speed2, comp_w_theta};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, box_dispatch, calc_feq_shifted, decode_ddf_elem, encode_ddf_elem, esoteric_slot,
    lattice_cx, lattice_cy, lattice_cz, lattice_neighbor_indices, lattice_neighbor_indices_linear, lattice_q,
    lattice_w, load_neighbor_idx, store_neighbor_idx,
};
use crate::lattice::opposite;
use crate::lattice::opposite_u32;

const TILE_DIM: u32 = 16;
const TRI_BATCH: usize = 256;
const POLY_WORKGROUP: u32 = 64;
const CELL_WORKGROUP: u32 = 128;
const CELL_MAX_GROUPS: u32 = 32768;

/// Lower clamp of the curved-wall distance `q` (fraction of the link from the fluid cell to the wall).
pub const IBB_Q_MIN: f32 = 1.0e-3;

#[inline]
fn cell_list_dispatch(n_cells: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_cells.div_ceil(CELL_WORKGROUP).clamp(1, CELL_MAX_GROUPS);
    (CubeCount::Static(n_groups, 1, 1), CubeDim::new_1d(CELL_WORKGROUP))
}

/// 3D tiled column ray-parity kernel (16×16 tiles, 256-triangle shared-memory batches,
/// 64-cell Z-slabs with `parity_init` carry, Schwarz & Seidel 2010 top-left CCW edge inclusion).
#[cube(launch_unchecked)]
pub fn rasterize_mesh_to_cells_kernel(
    tris_xyz: &[f32],
    inside_mask: &mut [u32],
    x0: u32,
    y0: u32,
    z0: u32,
    bx: u32,
    by: u32,
    bz: u32,
    n_tris: u32,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let active = lx < bx && ly < by;

    let px = (x0 + lx) as f32 + 0.5_f32;
    let py = (y0 + ly) as f32 + 0.5_f32;
    let lid = (UNIT_POS_Y * comptime!(TILE_DIM) + UNIT_POS_X) as usize;

    comptime!(assert_eq!(TRI_BATCH, 256));
    let mut tri_smem = Shared::<[f32]>::new_slice(2304usize);

    let mut carry_parity = 0u32;
    let mut slab_offset = 0u32;

    while slab_offset < bz {
        let slab_z0 = z0 + slab_offset;
        let slab_f = slab_z0 as f32;
        let first_slab = slab_offset == 0u32;

        let mut parity_init = if first_slab { 0u32 } else { carry_parity };
        let mut mask_lo = 0u32;
        let mut mask_hi = 0u32;

        let mut t_base = 0u32;
        while t_base < n_tris {
            let rem = n_tris - t_base;
            let batch_len = if rem < 256u32 { rem } else { 256u32 };

            if (lid as u32) < batch_len {
                let base = ((t_base + lid as u32) as usize) * 9usize;
                let sbase = lid * 9usize;
                tri_smem[sbase] = tris_xyz[base];
                tri_smem[sbase + 1usize] = tris_xyz[base + 1usize];
                tri_smem[sbase + 2usize] = tris_xyz[base + 2usize];
                tri_smem[sbase + 3usize] = tris_xyz[base + 3usize];
                tri_smem[sbase + 4usize] = tris_xyz[base + 4usize];
                tri_smem[sbase + 5usize] = tris_xyz[base + 5usize];
                tri_smem[sbase + 6usize] = tris_xyz[base + 6usize];
                tri_smem[sbase + 7usize] = tris_xyz[base + 7usize];
                tri_smem[sbase + 8usize] = tris_xyz[base + 8usize];
            }
            sync_cube();

            if active {
                let mut ti = 0u32;
                while ti < batch_len {
                    let sb = (ti as usize) * 9usize;
                    let x0v = tri_smem[sb];
                    let y0v = tri_smem[sb + 1usize];
                    let z0v = tri_smem[sb + 2usize];
                    let mut x1v = tri_smem[sb + 3usize];
                    let mut y1v = tri_smem[sb + 4usize];
                    let mut z1v = tri_smem[sb + 5usize];
                    let mut x2v = tri_smem[sb + 6usize];
                    let mut y2v = tri_smem[sb + 7usize];
                    let mut z2v = tri_smem[sb + 8usize];

                    let min_x = x0v.min(x1v).min(x2v);
                    let max_x = x0v.max(x1v).max(x2v);
                    let min_y = y0v.min(y1v).min(y2v);
                    let max_y = y0v.max(y1v).max(y2v);

                    if px >= min_x && px <= max_x && py >= min_y && py <= max_y {
                        let mut det = (x1v - x0v) * (y2v - y0v) - (y1v - y0v) * (x2v - x0v);
                        if det != 0.0_f32 {
                            if det < 0.0_f32 {
                                let tx = x1v;
                                let ty = y1v;
                                let tz = z1v;
                                x1v = x2v;
                                y1v = y2v;
                                z1v = z2v;
                                x2v = tx;
                                y2v = ty;
                                z2v = tz;
                                det = -det;
                            }

                            let dx01 = x1v - x0v;
                            let dy01 = y1v - y0v;
                            let dx12 = x2v - x1v;
                            let dy12 = y2v - y1v;
                            let dx20 = x0v - x2v;
                            let dy20 = y0v - y2v;

                            let e01 = dx01 * (py - y0v) - dy01 * (px - x0v);
                            let e12 = dx12 * (py - y1v) - dy12 * (px - x1v);
                            let e20 = dx20 * (py - y2v) - dy20 * (px - x2v);

                            let tl01 = (dy01 < 0.0_f32) || (dy01 == 0.0_f32 && dx01 < 0.0_f32);
                            let tl12 = (dy12 < 0.0_f32) || (dy12 == 0.0_f32 && dx12 < 0.0_f32);
                            let tl20 = (dy20 < 0.0_f32) || (dy20 == 0.0_f32 && dx20 < 0.0_f32);

                            let in01 = e01 > 0.0_f32 || (tl01 && e01 == 0.0_f32);
                            let in12 = e12 > 0.0_f32 || (tl12 && e12 == 0.0_f32);
                            let in20 = e20 > 0.0_f32 || (tl20 && e20 == 0.0_f32);

                            if in01 && in12 && in20 {
                                let z_hit = z0v + (e20 * (z1v - z0v) + e01 * (z2v - z0v)) / det;
                                if z_hit <= slab_f - 0.5_f32 {
                                    if first_slab {
                                        parity_init ^= 1u32;
                                    }
                                } else if z_hit <= slab_f + 63.5_f32 {
                                    let mut rel = (z_hit - 0.5_f32 - slab_f).ceil() as i32;
                                    if rel < 0_i32 {
                                        rel = 0_i32;
                                    }
                                    if rel > 63_i32 {
                                        rel = 63_i32;
                                    }
                                    let r_u = rel as u32;
                                    if r_u < 32u32 {
                                        mask_lo ^= 1u32 << r_u;
                                    } else {
                                        mask_hi ^= 1u32 << (r_u - 32u32);
                                    }
                                }
                            }
                        }
                    }
                    ti += 1u32;
                }
            }
            sync_cube();
            t_base += 256u32;
        }

        if active {
            let rem_z = bz - slab_offset;
            let slab_len = if rem_z < 64u32 { rem_z } else { 64u32 };
            let mut p = parity_init;
            let mut bit_idx = 0u32;
            while bit_idx < slab_len {
                let b =
                    if bit_idx < 32u32 { (mask_lo >> bit_idx) & 1u32 } else { (mask_hi >> (bit_idx - 32u32)) & 1u32 };
                p ^= b;
                if (p & 1u32) != 0u32 {
                    let lz = slab_offset + bit_idx;
                    let out_idx = ((lz * by + ly) * bx + lx) as usize;
                    inside_mask[out_idx] = 1u32;
                }
                bit_idx += 1u32;
            }
            carry_parity = p;
        }

        slab_offset += 64u32;
    }
}

/// 2D column ray-parity kernel using half-open `[x_min, x_max)` segment inclusion and 64-cell Y-slabs.
#[cube(launch_unchecked)]
pub fn rasterize_poly_to_cells_kernel(
    verts_xy: &[f32],
    inside_mask: &mut [u32],
    x0: u32,
    y0: u32,
    bx: u32,
    by: u32,
    n_verts: u32,
) {
    let lx = ABSOLUTE_POS_X;
    if lx >= bx {
        terminate!();
    }

    let px = (x0 + lx) as f32 + 0.5_f32;
    let mut carry_parity = 0u32;
    let mut slab_offset = 0u32;

    while slab_offset < by {
        let slab_y0 = y0 + slab_offset;
        let slab_f = slab_y0 as f32;
        let first_slab = slab_offset == 0u32;

        let mut parity_init = if first_slab { 0u32 } else { carry_parity };
        let mut mask_lo = 0u32;
        let mut mask_hi = 0u32;

        let mut k = 0u32;
        while k < n_verts {
            let k_next = if k + 1u32 == n_verts { 0u32 } else { k + 1u32 };
            let i0 = (k as usize) * 2usize;
            let i1 = (k_next as usize) * 2usize;
            let ax = verts_xy[i0];
            let ay = verts_xy[i0 + 1usize];
            let bx_v = verts_xy[i1];
            let by_v = verts_xy[i1 + 1usize];

            let x_min = if ax < bx_v { ax } else { bx_v };
            let x_max = if ax > bx_v { ax } else { bx_v };

            if px >= x_min && px < x_max {
                let y_hit = ay + ((px - ax) / (bx_v - ax)) * (by_v - ay);
                if y_hit <= slab_f - 0.5_f32 {
                    if first_slab {
                        parity_init ^= 1u32;
                    }
                } else if y_hit <= slab_f + 63.5_f32 {
                    let mut rel = (y_hit - 0.5_f32 - slab_f).ceil() as i32;
                    if rel < 0_i32 {
                        rel = 0_i32;
                    }
                    if rel > 63_i32 {
                        rel = 63_i32;
                    }
                    let r_u = rel as u32;
                    if r_u < 32u32 {
                        mask_lo ^= 1u32 << r_u;
                    } else {
                        mask_hi ^= 1u32 << (r_u - 32u32);
                    }
                }
            }
            k += 1u32;
        }

        let rem_y = by - slab_offset;
        let slab_len = if rem_y < 64u32 { rem_y } else { 64u32 };
        let mut p = parity_init;
        let mut bit_idx = 0u32;
        while bit_idx < slab_len {
            let b = if bit_idx < 32u32 { (mask_lo >> bit_idx) & 1u32 } else { (mask_hi >> (bit_idx - 32u32)) & 1u32 };
            p ^= b;
            if (p & 1u32) != 0u32 {
                let ly = slab_offset + bit_idx;
                let out_idx = (ly * bx + lx) as usize;
                inside_mask[out_idx] = 1u32;
            }
            bit_idx += 1u32;
        }
        carry_parity = p;
        slab_offset += 64u32;
    }
}

/// Scans all cells and sets `CELL_MOVING` on fluid cells adjacent to at least one `CELL_SOLID` neighbor
/// with nonzero wall speed `|u_w|^2 > 0`, clearing back to `CELL_FLUID` otherwise while
/// preserving higher flag bits (`CELL_TEMP_FIXED`, `FS_*`).
#[cube(launch_unchecked)]
pub fn classify_moving_cells_kernel(
    flags: &mut [u32],
    u: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let old_flag = flags[n];
    let bo = old_flag & comptime!(MASK_BOUNDARY);
    if bo != comptime!(CELL_FLUID) && bo != comptime!(CELL_MOVING) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut has_moving = false;

    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(&j, i);
        if (flags[nb] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
            let ux = u[nb];
            let uy = u[n_cells + nb];
            let uz = u[2usize * n_cells + nb];
            if ux * ux + uy * uy + uz * uz > 0.0_f32 {
                has_moving = true;
            }
        }
    }

    let new_bo = if has_moving { comptime!(CELL_MOVING) } else { comptime!(CELL_FLUID) };
    if new_bo != bo {
        flags[n] = (old_flag & comptime!(!MASK_BOUNDARY)) | new_bo;
    }
}

/// Galilean-invariant Wen et al. (2014) momentum exchange over listed `CELL_SOLID` cells.
///
/// Storage buffers: **9** (`fi, flags, u, phi_or_rho, t_buf, cells, out_fx, out_fy, out_fz`).
/// When `comp == false`, `t_buf` aliases `phi_or_rho` and is unused; when `comp == true`,
/// `phi_or_rho` holds `rho` and `t_buf` holds normalized temperature `T_tilde = theta / theta0`,
/// keeping `fs` and `comp` mutually exclusive at 9 bindings total.
#[cube(launch_unchecked)]
pub fn force_cells_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    u: &[f32],
    phi: &[f32],
    t_buf: &[f32],
    cells: &[u32],
    out_fx: &mut [f32],
    out_fy: &mut [f32],
    out_fz: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    theta0: f32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] accumulate: bool,
    #[comptime] fs: bool,
    #[comptime] comp: bool,
    #[comptime] ibb: bool,
    #[comptime] owned: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
        let uwx = u[cn];
        let uwy = u[n_cells_tot + cn];
        let uwz = u[2usize * n_cells_tot + cn];

        let mut fx = 0.0_f32;
        let mut fy = 0.0_f32;
        let mut fz = 0.0_f32;

        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
            let f_nb = flags[nb];
            let wetted = if comptime!(fs) {
                let phase = f_nb & comptime!(FS_MASK);
                (f_nb & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
                    && (phase == comptime!(FS_FLUID) || (phase == comptime!(FS_INTERFACE) && phi[nb] > 0.0_f32))
            } else {
                (f_nb & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
            };
            if wetted {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                let f_in = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells_tot], fp16s);

                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let cu = cx * uwx + cy * uwy + cz * uwz;
                if comptime!(comp) {
                    let sp2 = comptime!(comp_speed2(lattice, i));
                    let rho_nb = phi[nb].max(0.02_f32);
                    let th_nb = (t_buf[nb].max(0.05_f32) * theta0).max(1.0e-5_f32);
                    let w_th = comp_w_theta(lattice, sp2, th_nb);
                    let w_th0 = comp_w_theta(lattice, sp2, theta0);
                    let d = 2.0_f32 * rho_nb * (w_th / th_nb) * cu;
                    let s_val = 2.0_f32 * f_in + 2.0_f32 * (w - w_th0) - d;
                    fx += cx * s_val - uwx * d;
                    fy += cy * s_val - uwy * d;
                    fz += cz * s_val - uwz * d;
                } else {
                    let d = comptime!(6.0_f32 * w) * cu;
                    if comptime!(ibb && !fs) {
                        let nb_bo = f_nb & comptime!(MASK_BOUNDARY);
                        // `owned`: count only links whose fluid cell lies in this sub-domain's interior
                        // (each link is evaluated once, by the sub-domain that also corrects it).
                        let mut in_box = true;
                        if comptime!(owned) {
                            let nbx = (nb % (nx as usize)) as u32;
                            let nby = ((nb / (nx as usize)) % (ny as usize)) as u32;
                            let nbz = (nb / ((nx as usize) * (ny as usize))) as u32;
                            in_box = nbx >= hx
                                && nbx < hx + inx
                                && nby >= hy
                                && nby < hy + iny
                                && nbz >= hz
                                && nbz < hz + inz;
                        }
                        if !in_box {
                            // Link owned by the neighboring sub-domain.
                        } else if nb_bo == comptime!(CELL_FLUID) || nb_bo == comptime!(CELL_MOVING) {
                            let slot_opp = comptime!(esoteric_slot(opposite(i), parity));
                            let f_stored = decode_ddf_elem::<F>(fi[src_cell + slot_opp * n_cells_tot], fp16s);
                            let f_refl = if nb_bo == comptime!(CELL_MOVING) { f_stored - d } else { f_stored };
                            let s_val = f_in + f_refl;
                            let diff_val = f_in - f_refl;
                            fx += cx * s_val - uwx * diff_val;
                            fy += cy * s_val - uwy * diff_val;
                            fz += cz * s_val - uwz * diff_val;
                        } else {
                            let s_val = 2.0_f32 * f_in - d;
                            fx += cx * s_val - uwx * d;
                            fy += cy * s_val - uwy * d;
                            fz += cz * s_val - uwz * d;
                        }
                    } else {
                        let s_val = 2.0_f32 * f_in - d;
                        fx += cx * s_val - uwx * d;
                        fy += cy * s_val - uwy * d;
                        fz += cz * s_val - uwz * d;
                    }
                }
            }
        }

        if comptime!(accumulate) {
            out_fx[k] += fx;
            out_fy[k] += fy;
            out_fz[k] += fz;
        } else {
            out_fx[k] = fx;
            out_fy[k] = fy;
            out_fz[k] = fz;
        }

        k += stride;
    }
}

/// Conservative cell-pool kernel computing `(mass, px, py, pz)`
/// per listed cell into `out_pool` (`4 * n_cells`).
///
/// Without `fs`, populations are read at the core-kernel addresses and the momentum includes the
/// reference density (`f = f_sh + w`). With `fs` (free surface), only wetted links count:
/// - fluid cells ignore incoming populations from gas neighbors (reconstructed by the free-surface
///   kernel, not stored), and read incoming populations from `CELL_SOLID` neighbors at the address the
///   free-surface kernel uses for bounce-back (`store_neighbor_idx(opposite(i))`);
/// - `CELL_SOLID` cells count only links to fluid cells or interface cells with `phi > 0`;
/// - the momentum uses the shifted populations (`f_sh`), so the reference pressure never produces
///   an impulse on partially wetted cells. The mass stays absolute.
///
/// A `CELL_SOLID` cell counts the populations its fluid neighbors sent into it, as the bounce-back
/// they turn into at the next-but-one step (the in-place streaming leaves them in the solid cell for
/// one step). Without `transit` it counts nothing: on curved-wall links the populations sent into the
/// wall are reflected within the same step (the fluid cell already holds the reflection), so the copy
/// left in the solid cell is never read again. The layer cells of a free-slip face (`CELL_SLIP_LAYER`) count
/// nothing either: the slip exchange (`crate::kernels::slip`) has delivered what was sent into them.
#[cube(launch_unchecked)]
pub fn pool_cells_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    u: &[f32],
    phi: &[f32],
    cells: &[u32],
    out_pool: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] fs: bool,
    #[comptime] transit: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let bo = flags[cn] & comptime!(MASK_BOUNDARY);
        let mut m = 0.0_f32;
        let mut px = 0.0_f32;
        let mut py = 0.0_f32;
        let mut pz = 0.0_f32;

        if bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING) {
            let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
            #[unroll]
            for i in 0usize..q {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                let mut f_sh = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells_tot], fp16s);
                let mut f_wall = 0.0_f32;

                if comptime!(i > 0) {
                    let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    let fs_nb = flags[s];
                    if (fs_nb & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        if comptime!(fs) {
                            let opp = comptime!(opposite(i));
                            let g_out_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(opp)));
                            let g_out_slot = comptime!(esoteric_slot(opp, parity));
                            f_sh = decode_ddf_elem::<F>(fi[g_out_cell + g_out_slot * n_cells_tot], fp16s);
                        }
                        let cx = comptime!(lattice_cx(lattice, i) as f32);
                        let cy = comptime!(lattice_cy(lattice, i) as f32);
                        let cz = comptime!(lattice_cz(lattice, i) as f32);
                        let w = comptime!(lattice_w(lattice, i));
                        let uwx = u[s];
                        let uwy = u[n_cells_tot + s];
                        let uwz = u[2usize * n_cells_tot + s];
                        f_wall = comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                    } else {
                        if comptime!(fs) {
                            let nb_bo = fs_nb & comptime!(MASK_BOUNDARY);
                            if (nb_bo == comptime!(CELL_FLUID) || nb_bo == comptime!(CELL_MOVING))
                                && (fs_nb & comptime!(FS_MASK)) == comptime!(FS_GAS)
                            {
                                f_sh = 0.0_f32;
                            }
                        }
                    }
                }

                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let f = f_sh + w + f_wall;
                let f_mom = if comptime!(fs) { f_sh + f_wall } else { f };
                m += f;
                px += cx * f_mom;
                py += cy * f_mom;
                pz += cz * f_mom;
            }
        } else if comptime!(transit)
            && bo == comptime!(CELL_SOLID)
            && (flags[cn] & comptime!(CELL_SLIP_LAYER)) == 0u32
        {
            let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
            let uwx = u[cn];
            let uwy = u[n_cells_tot + cn];
            let uwz = u[2usize * n_cells_tot + cn];

            #[unroll]
            for i in 1usize..q {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                let fs_nb = flags[s];
                let s_bo = fs_nb & comptime!(MASK_BOUNDARY);
                let phase = fs_nb & comptime!(FS_MASK);
                let wetted = if comptime!(fs) {
                    phase == comptime!(FS_FLUID) || (phase == comptime!(FS_INTERFACE) && phi[s] > 0.0_f32)
                } else {
                    s_bo != comptime!(CELL_SOLID)
                };
                if (s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(CELL_MOVING)) && wetted {
                    let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    let f_sh = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells_tot], fp16s);

                    let cx = comptime!(lattice_cx(lattice, i) as f32);
                    let cy = comptime!(lattice_cy(lattice, i) as f32);
                    let cz = comptime!(lattice_cz(lattice, i) as f32);
                    let w = comptime!(lattice_w(lattice, i));
                    let f_wall = comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                    let fo = f_sh + w - f_wall;
                    let fo_mom = if comptime!(fs) { f_sh - f_wall } else { fo };
                    m += fo;
                    px -= cx * fo_mom;
                    py -= cy * fo_mom;
                    pz -= cz * fo_mom;
                }
            }
        }

        let ob = k * 4usize;
        out_pool[ob] = m;
        out_pool[ob + 1usize] = px;
        out_pool[ob + 2usize] = py;
        out_pool[ob + 3usize] = pz;

        k += stride;
    }
}

/// Velocity-change DDF adjustment for persistent `CELL_SOLID` cells
/// whose wall velocity shifted by `du = u_new - u_old` (`du_xyz`).
#[cube(launch_unchecked)]
pub fn wall_dv_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    cells: &[u32],
    du_xyz: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let dux = du_xyz[k * 3usize];
        let duy = du_xyz[k * 3usize + 1usize];
        let duz = du_xyz[k * 3usize + 2usize];

        if dux != 0.0_f32 || duy != 0.0_f32 || duz != 0.0_f32 {
            let cn = cells[k] as usize;
            let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);

            #[unroll]
            for i in 1usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let d = comptime!(6.0_f32 * w) * (cx * dux + cy * duy + cz * duz);

                if d != 0.0_f32 {
                    let slot = comptime!(esoteric_slot(i, parity));

                    // Gen A: DDF entering solid `cn` along `c_i` from fluid neighbor `s = cn - c_i`.
                    let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    let s_bo = flags[s] & comptime!(MASK_BOUNDARY);
                    if s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(CELL_MOVING) {
                        let cell_a = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                        let idx_a = cell_a + slot * n_cells_tot;
                        let f_a = decode_ddf_elem::<F>(fi[idx_a], fp16s);
                        fi[idx_a] = encode_ddf_elem::<F>(f_a + d, fp16s);
                    }

                    // Gen B: DDF entering fluid neighbor `x = cn + c_i` along `c_i` from `cn`.
                    let x = *Sequence::<usize>::index(&j, i);
                    let x_bo = flags[x] & comptime!(MASK_BOUNDARY);
                    if x_bo == comptime!(CELL_FLUID) || x_bo == comptime!(CELL_MOVING) {
                        // Since `x - c_i = cn`, even `i` maps `x + c_{i-1} = cn` without extra neighbor lookup.
                        let cell_b = if comptime!(i % 2 == 1) { x } else { cn };
                        let idx_b = cell_b + slot * n_cells_tot;
                        let f_b = decode_ddf_elem::<F>(fi[idx_b], fp16s);
                        fi[idx_b] = encode_ddf_elem::<F>(f_b - d, fp16s);
                    }
                }
            }
        }

        k += stride;
    }
}

/// Refills newly uncovered fluid cells: sets `rho[cn] = refill_rho[k]`,
/// `u[cn] = u_old`, and writes shifted equilibrium at outgoing slots (`store_ddf(..., t)`) and
/// `CELL_SOLID`-adjacent incoming slots (`store_in_ddf(..., t)`).
///
/// With `wall_term`, the incoming slot from a still-solid neighbor `s` stores
/// `f_eq,i - 6 w_i (c_i · u_s)`: the collision kernel adds the moving-wall bounce-back term
/// `6 w_i (c_i · u_s)` to every population read from a `CELL_SOLID` neighbor of a `CELL_MOVING`
/// cell, so the population then read is the equilibrium itself, which is the bounce-back value
/// `f_ī^* + 6 w_i (c_i · u_s)` of a cell at rest relative to the wall (Ladd 1994). Without it, a
/// moving wall adds that term a second time on every such link of every refilled cell.
#[cube(launch_unchecked)]
pub fn refill_apply_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    rho: &mut [f32],
    u: &mut [f32],
    cells: &[u32],
    refill_rho: &[f32],
    u_old_xyz: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] wall_term: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
        let r_bar = refill_rho[k];
        let r_bar_m1 = r_bar - 1.0_f32;
        let uox = u_old_xyz[k * 3usize];
        let uoy = u_old_xyz[k * 3usize + 1usize];
        let uoz = u_old_xyz[k * 3usize + 2usize];
        let u2 = uox * uox + uoy * uoy + uoz * uoz;

        rho[cn] = r_bar;
        u[cn] = uox;
        u[n_cells_tot + cn] = uoy;
        u[2usize * n_cells_tot + cn] = uoz;

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(r_bar_m1, r_bar, uox, uoy, uoz, u2, w, cx, cy, cz);
            let encoded = encode_ddf_elem::<F>(feq_i, fp16s);
            let slot = comptime!(esoteric_slot(i, parity));

            // Outgoing DDF read by neighbors at step `t`.
            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            fi[dst_out + slot * n_cells_tot] = encoded;

            // Incoming DDF from still-solid `CELL_SOLID` neighbors (stale bounce-back slots).
            if comptime!(i > 0) {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    if comptime!(wall_term) {
                        let cu = cx * u[s] + cy * u[n_cells_tot + s] + cz * u[2usize * n_cells_tot + s];
                        let f_in = feq_i - comptime!(6.0_f32 * w) * cu;
                        fi[dst_in + slot * n_cells_tot] = encode_ddf_elem::<F>(f_in, fp16s);
                    } else {
                        fi[dst_in + slot * n_cells_tot] = encoded;
                    }
                }
            }
        }

        k += stride;
    }
}

/// Bounce-back on the links of newly covered cells (fluid cells that became `CELL_SOLID` when
/// an object moved), applied once at the placement.
///
/// The in-place streaming keeps, in the slot that a fluid neighbor `x = cn + c_i` reads along
/// `c_i`, the population that `cn` sent while it was still fluid. Read at the next step as the
/// bounce-back population of a now solid (and possibly moving) neighbor, that value is a fluid
/// population that already carries the momentum of the flow at `cn`, and the moving-wall term is
/// added on top of it. This kernel replaces it with the population `x` sent toward `cn` (stored in
/// the slot `cn` would have read along `c_ī`), which is the halfway bounce-back value the in-place
/// scheme gives on every later step.
///
/// Storage buffers: **3** (`fi`, `flags`, `cells`).
#[cube(launch_unchecked)]
pub fn cover_bounce_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    cells: &[u32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        if (flags[cn] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
            let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
            #[unroll]
            for i in 1usize..q {
                let x = *Sequence::<usize>::index(&j, i);
                let x_bo = flags[x] & comptime!(MASK_BOUNDARY);
                if x_bo == comptime!(CELL_FLUID) || x_bo == comptime!(CELL_MOVING) {
                    // Slot read by `x` along `c_i` (from `cn`); since `x - c_i = cn`, odd `i` lives at `x`.
                    let cell_a = if comptime!(i % 2 == 1) { x } else { cn };
                    let idx_a = cell_a + comptime!(esoteric_slot(i, parity)) * n_cells_tot;
                    // Slot `cn` reads along `c_ī` (from `x`): the population `x` sent toward `cn`.
                    let ib = comptime!(opposite(i));
                    let cell_b = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(opposite(i))));
                    let idx_b = cell_b + comptime!(esoteric_slot(ib, parity)) * n_cells_tot;
                    fi[idx_a] = fi[idx_b];
                }
            }
        }
        k += stride;
    }
}

/// Applies [`cover_bounce_kernel`] at step `t` on the listed newly covered cells.
pub fn launch_cover_bounce(client: &Client, cfg: CoreLaunchCfg, t: u64, fi: &Handle, flags: &Handle, cells: &Handle, n_cells: u32) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F| {
            cover_bounce_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(flags.clone(), n_tot),
                BufferArg::from_raw_parts(cells.clone(), n_cells as usize),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                parity,
            );
        });
    }
}

/// Rest-equilibrium mass addition into incoming slots at step `t`.
#[cube(launch_unchecked)]
pub fn add_mass_kernel<F: Float>(
    fi: &mut [F],
    cells: &[u32],
    dm: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_cells_tot = nx_u * ny_u * nz_u;
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let d = dm[k];
        if d != 0.0_f32 {
            let cn = cells[k] as usize;
            let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
            #[unroll]
            for i in 0usize..q {
                let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                let idx = dst_in + slot * n_cells_tot;
                let cur = decode_ddf_elem::<F>(fi[idx], fp16s);
                let w = comptime!(lattice_w(lattice, i));
                fi[idx] = encode_ddf_elem::<F>(cur + d * w, fp16s);
            }
        }
        k += stride;
    }
}

/// Scatter-writes SoA velocity `u` for a cell index list.
#[cube(launch_unchecked)]
pub fn set_u_cells_kernel(u: &mut [f32], cells: &[u32], u_xyz: &[f32], n_cells_tot: u32) {
    let n_listed = cells.len();
    let n_tot = n_cells_tot as usize;
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        u[cn] = u_xyz[k * 3usize];
        u[n_tot + cn] = u_xyz[k * 3usize + 1usize];
        u[2usize * n_tot + cn] = u_xyz[k * 3usize + 2usize];
        k += stride;
    }
}

/// Writes uniform far-field velocity `(ux, uy, uz)` into SoA `u` on all `CELL_EQUIL` cells
/// belonging to the active boundary faces in `face_mask` (bits `0..6` = `x0, x1, y0, y1, z0, z1`)
/// of interior box `ibox` inside a padded lattice of extent `(pnx, pny, *)` (`n_pad` cells per
/// component). Face rectangles are partitioned disjointly so edge/corner cells are visited once.
#[cube(launch_unchecked)]
pub fn set_farfield_u_kernel(
    u: &mut [f32],
    flags: &[u32],
    ux: f32,
    uy: f32,
    uz: f32,
    pnx: u32,
    pny: u32,
    n_pad: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    face_mask: u32,
) {
    let n_tot = n_pad as usize;
    let pnx_u = pnx as usize;
    let pny_u = pny as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let inz_u = inz as usize;

    let m0 = (face_mask & 1u32) != 0u32;
    let m1 = (face_mask & 2u32) != 0u32 && (!m0 || inx > 1u32);
    let x_lo = if m0 { 1usize } else { 0usize };
    let x_hi = if m1 { inx_u - 1usize } else { inx_u };
    let x_span = if x_hi > x_lo { x_hi - x_lo } else { 0usize };

    let m2 = (face_mask & 4u32) != 0u32 && x_span > 0usize;
    let m3 = (face_mask & 8u32) != 0u32 && x_span > 0usize && (!m2 || iny > 1u32);
    let y_lo = if m2 { 1usize } else { 0usize };
    let y_hi = if m3 { iny_u - 1usize } else { iny_u };
    let y_span = if y_hi > y_lo { y_hi - y_lo } else { 0usize };

    let m4 = (face_mask & 16u32) != 0u32 && x_span > 0usize && y_span > 0usize;
    let m5 = (face_mask & 32u32) != 0u32 && x_span > 0usize && y_span > 0usize && (!m4 || inz > 1u32);

    let n0 = if m0 { iny_u * inz_u } else { 0usize };
    let n1 = if m1 { iny_u * inz_u } else { 0usize };
    let n2 = if m2 { x_span * inz_u } else { 0usize };
    let n3 = if m3 { x_span * inz_u } else { 0usize };
    let n4 = if m4 { x_span * y_span } else { 0usize };
    let n5 = if m5 { x_span * y_span } else { 0usize };

    let e0 = n0;
    let e1 = e0 + n1;
    let e2 = e1 + n2;
    let e3 = e2 + n3;
    let e4 = e3 + n4;
    let total = e4 + n5;

    let x_div = if x_span > 0usize { x_span } else { 1usize };
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let mut k = ABSOLUTE_POS;
    while k < total {
        let mut lx = 0usize;
        let mut ly = 0usize;
        let mut lz = 0usize;
        if k < e0 {
            ly = k % iny_u;
            lz = k / iny_u;
        } else if k < e1 {
            let idx = k - e0;
            lx = inx_u - 1usize;
            ly = idx % iny_u;
            lz = idx / iny_u;
        } else if k < e2 {
            let idx = k - e1;
            lx = x_lo + (idx % x_div);
            lz = idx / x_div;
        } else if k < e3 {
            let idx = k - e2;
            lx = x_lo + (idx % x_div);
            ly = iny_u - 1usize;
            lz = idx / x_div;
        } else if k < e4 {
            let idx = k - e3;
            lx = x_lo + (idx % x_div);
            ly = y_lo + (idx / x_div);
        } else {
            let idx = k - e4;
            lx = x_lo + (idx % x_div);
            ly = y_lo + (idx / x_div);
            lz = inz_u - 1usize;
        }
        let n = ((lz + hz as usize) * pny_u + (ly + hy as usize)) * pnx_u + (lx + hx as usize);
        if (flags[n] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_EQUIL) {
            u[n] = ux;
            u[n_tot + n] = uy;
            u[2usize * n_tot + n] = uz;
        }
        k += stride;
    }
}

/// Adds the uniform force density `(dfx, dfy, dfz)` to the interior cells `ibox` of the padded SoA `f_field`
/// (`pnx × pny` per layer, `n_pad` cells per component; frame acceleration of the startup ramp). Halo layers stay
/// untouched: they hold no force of their own, and the halo merge would add it to the neighbor's interior again.
/// Other contributions such as `VFORCE`, particles and IBM stay untouched.
#[cube(launch_unchecked)]
pub fn add_uniform_force_kernel(
    f_field: &mut [f32],
    dfx: f32,
    dfy: f32,
    dfz: f32,
    pnx: u32,
    pny: u32,
    n_pad: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
) {
    let n_tot = n_pad as usize;
    let pnx_u = pnx as usize;
    let pny_u = pny as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_int = inx_u * iny_u * (inz as usize);
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);

    let mut k = ABSOLUTE_POS;
    while k < n_int {
        let lx = k % inx_u;
        let rem = k / inx_u;
        let ly = rem % iny_u;
        let lz = rem / iny_u;
        let n = ((lz + hz as usize) * pny_u + ly + hy as usize) * pnx_u + lx + hx as usize;
        f_field[n] += dfx;
        f_field[n_tot + n] += dfy;
        f_field[2usize * n_tot + n] += dfz;
        k += stride;
    }
}

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

/// Voxelizes a 3D triangle mesh over clamped box `[box_min..box_max)` into `inside_mask`,
/// OR-accumulating `1` for inside cells across periodic image calls.
pub fn launch_rasterize_mesh_to_cells(
    client: &Client,
    nx: u32,
    ny: u32,
    nz: u32,
    box_min: [u32; 3],
    box_max: [u32; 3],
    tris_xyz: &Handle,
    n_tris: u32,
    inside_mask: &Handle,
) {
    let x0 = box_min[0].min(nx);
    let y0 = box_min[1].min(ny);
    let z0 = box_min[2].min(nz);
    let x1 = box_max[0].min(nx).max(x0);
    let y1 = box_max[1].min(ny).max(y0);
    let z1 = box_max[2].min(nz).max(z0);
    let bx = x1 - x0;
    let by = y1 - y0;
    let bz = z1 - z0;
    if bx == 0 || by == 0 || bz == 0 || n_tris == 0 {
        return;
    }

    let mask_len = (bx as usize) * (by as usize) * (bz as usize);
    let tris_len = (n_tris as usize) * 9;
    let cube_dim = CubeDim::new_3d(TILE_DIM, TILE_DIM, 1);
    let cube_count = CubeCount::Static(bx.div_ceil(TILE_DIM), by.div_ceil(TILE_DIM), 1);

    unsafe {
        rasterize_mesh_to_cells_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(tris_xyz.clone(), tris_len),
            BufferArg::from_raw_parts(inside_mask.clone(), mask_len),
            x0,
            y0,
            z0,
            bx,
            by,
            bz,
            n_tris,
        );
    }
}

/// Voxelizes a 2D closed polygon over clamped box `[box_min..box_max)` into `inside_mask`,
/// OR-accumulating `1` for inside cells across periodic image calls.
pub fn launch_rasterize_poly_to_cells(
    client: &Client,
    nx: u32,
    ny: u32,
    box_min: [u32; 2],
    box_max: [u32; 2],
    verts_xy: &Handle,
    n_verts: u32,
    inside_mask: &Handle,
) {
    let x0 = box_min[0].min(nx);
    let y0 = box_min[1].min(ny);
    let x1 = box_max[0].min(nx).max(x0);
    let y1 = box_max[1].min(ny).max(y0);
    let bx = x1 - x0;
    let by = y1 - y0;
    if bx == 0 || by == 0 || n_verts < 2 {
        return;
    }

    let mask_len = (bx as usize) * (by as usize);
    let verts_len = (n_verts as usize) * 2;
    let cube_dim = CubeDim::new_1d(POLY_WORKGROUP);
    let cube_count = CubeCount::Static(bx.div_ceil(POLY_WORKGROUP), 1, 1);

    unsafe {
        rasterize_poly_to_cells_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(verts_xy.clone(), verts_len),
            BufferArg::from_raw_parts(inside_mask.clone(), mask_len),
            x0,
            y0,
            bx,
            by,
            n_verts,
        );
    }
}

/// Updates `CELL_MOVING` flags inside `ibox` for fluid cells adjacent to moving `CELL_SOLID` neighbors.
pub fn launch_classify_moving_cells_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    u: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let lattice = cfg.lattice_code();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        classify_moving_cells_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            lattice,
        );
    }
}

/// Updates `CELL_MOVING` flags across the entire grid for fluid cells adjacent to moving `CELL_SOLID` neighbors.
pub fn launch_classify_moving_cells(client: &Client, cfg: CoreLaunchCfg, flags: &Handle, u: &Handle) {
    launch_classify_moving_cells_sub(client, cfg, flags, u, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Computes Wen et al. (2014) Galilean-invariant momentum exchange over `cells[0..n_cells]`.
pub fn launch_force_cells_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    fs_phi: Option<&Handle>,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
) {
    launch_force_cells_inner(
        client,
        cfg,
        t,
        fi,
        flags,
        u,
        fs_phi,
        None,
        1.0_f32 / 3.0_f32,
        cells,
        n_cells,
        out_fx,
        out_fy,
        out_fz,
        accumulate,
        false,
        false,
        None,
    );
}

/// Curved-wall IBB variant of [`launch_force_cells_ext`] using force-consistent reflected momentum
/// exchange (`f_in + f_refl`, Mei, Yu, Shyy & Luo 2002 Eq. 29 / Wen et al. 2014) on non-FS links.
#[allow(clippy::too_many_arguments)]
pub fn launch_force_cells_ibb(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
    ibb: bool,
) {
    launch_force_cells_inner(
        client,
        cfg,
        t,
        fi,
        flags,
        u,
        None,
        None,
        1.0_f32 / 3.0_f32,
        cells,
        n_cells,
        out_fx,
        out_fy,
        out_fz,
        accumulate,
        false,
        ibb,
        None,
    );
}

/// Like [`launch_force_cells_ibb`] on a padded sub-domain: `cells` may include solid cells of the
/// halo, and only links whose fluid cell lies in `owned` (the sub-domain interior) are counted, so
/// every link is evaluated by the sub-domain that owns and corrects it.
#[allow(clippy::too_many_arguments)]
pub fn launch_force_cells_ibb_owned(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
    owned: InteriorBox,
) {
    launch_force_cells_inner(
        client,
        cfg,
        t,
        fi,
        flags,
        u,
        None,
        None,
        1.0_f32 / 3.0_f32,
        cells,
        n_cells,
        out_fx,
        out_fy,
        out_fz,
        accumulate,
        false,
        true,
        Some(owned),
    );
}

/// Compressible ideal-gas variant of [`launch_force_cells_ext`] (reuses the `phi` slot for `rho`,
/// keeping 9 storage buffers total; adds `2 * (w_i - w_i(theta0))` and scales moving-wall terms
/// by `rho_nb * w_i(theta) / max(theta, 1e-5)`).
#[allow(clippy::too_many_arguments)]
pub fn launch_force_cells_comp(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    rho: &Handle,
    t_buf: &Handle,
    theta0: f32,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
) {
    launch_force_cells_inner(
        client,
        cfg,
        t,
        fi,
        flags,
        u,
        Some(rho),
        Some(t_buf),
        theta0,
        cells,
        n_cells,
        out_fx,
        out_fy,
        out_fz,
        accumulate,
        true,
        false,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_force_cells_inner(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    phi_or_rho: Option<&Handle>,
    t_buf: Option<&Handle>,
    theta0: f32,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
    comp: bool,
    ibb: bool,
    owned_box: Option<InteriorBox>,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let ob = owned_box.unwrap_or(InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
    let (phi_handle, fs_on) = match phi_or_rho {
        Some(h) => (h, !comp),
        None => (u, false),
    };
    let t_handle = t_buf.unwrap_or(phi_handle);
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            force_cells_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(flags.clone(), n_tot),
                BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
                BufferArg::from_raw_parts(phi_handle.clone(), n_tot),
                BufferArg::from_raw_parts(t_handle.clone(), n_tot),
                BufferArg::from_raw_parts(cells.clone(), listed),
                BufferArg::from_raw_parts(out_fx.clone(), listed),
                BufferArg::from_raw_parts(out_fy.clone(), listed),
                BufferArg::from_raw_parts(out_fz.clone(), listed),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                theta0,
                ob.hx,
                ob.hy,
                ob.hz,
                ob.inx,
                ob.iny,
                ob.inz,
                lattice,
                fp16s_flag,
                parity,
                accumulate,
                fs_on,
                comp,
                ibb,
                owned_box.is_some(),
            );
        });
    }
}

pub fn launch_force_cells(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_fx: &Handle,
    out_fy: &Handle,
    out_fz: &Handle,
    accumulate: bool,
) {
    launch_force_cells_ext(client, cfg, t, fi, flags, u, None, cells, n_cells, out_fx, out_fy, out_fz, accumulate);
}

/// Computes per-cell pool `(mass, px, py, pz)` into `out_pool` (`4 * n_cells` floats).
pub fn launch_pool_cells(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_pool: &Handle,
) {
    launch_pool_cells_ext(client, cfg, t, fi, flags, u, None, cells, n_cells, out_pool, true);
}

/// Like [`launch_pool_cells`]; with `fs_phi` set, only wetted free-surface links contribute. Without
/// `transit`, solid cells count nothing (curved-wall links, see [`pool_cells_kernel`]).
#[allow(clippy::too_many_arguments)]
pub fn launch_pool_cells_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    fs_phi: Option<&Handle>,
    cells: &Handle,
    n_cells: u32,
    out_pool: &Handle,
    transit: bool,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (phi_handle, fs_on) = match fs_phi {
        Some(h) => (h, true),
        None => (u, false),
    };
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            pool_cells_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(flags.clone(), n_tot),
                BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
                BufferArg::from_raw_parts(phi_handle.clone(), n_tot),
                BufferArg::from_raw_parts(cells.clone(), listed),
                BufferArg::from_raw_parts(out_pool.clone(), 4 * listed),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
                fs_on,
                transit,
            );
        });
    }
}

/// Adjusts bounce-back DDFs in transit through persistent `CELL_SOLID` cells after velocity change `du_xyz`.
pub fn launch_wall_dv(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    cells: &Handle,
    du_xyz: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            wall_dv_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(flags.clone(), n_tot),
                BufferArg::from_raw_parts(cells.clone(), listed),
                BufferArg::from_raw_parts(du_xyz.clone(), 3 * listed),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
            );
        });
    }
}

/// Refills newly uncovered fluid cells with equilibrium at supplied `refill_rho` and `u_old`.
pub fn launch_refill(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    cells: &Handle,
    refill_rho: &Handle,
    u_old_xyz: &Handle,
    n_cells: u32,
) {
    launch_refill_opts(client, cfg, t, fi, flags, rho, u, cells, refill_rho, u_old_xyz, n_cells, false);
}

/// Like [`launch_refill`]; `wall_term` stores the incoming populations from solid neighbors
/// net of the moving-wall term that the collision kernel adds (see [`refill_apply_kernel`]).
#[allow(clippy::too_many_arguments)]
pub fn launch_refill_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    cells: &Handle,
    refill_rho: &Handle,
    u_old_xyz: &Handle,
    n_cells: u32,
    wall_term: bool,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            refill_apply_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(flags.clone(), n_tot),
                BufferArg::from_raw_parts(rho.clone(), n_tot),
                BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
                BufferArg::from_raw_parts(cells.clone(), listed),
                BufferArg::from_raw_parts(refill_rho.clone(), listed),
                BufferArg::from_raw_parts(u_old_xyz.clone(), 3 * listed),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
                wall_term,
            );
        });
    }
}

/// Adds rest-equilibrium mass `dm[k]` to incoming DDF slots of fluid cells `cells[k]`.
pub fn launch_add_mass(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    cells: &Handle,
    dm: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            add_mass_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_tot),
                BufferArg::from_raw_parts(cells.clone(), listed),
                BufferArg::from_raw_parts(dm.clone(), listed),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
            );
        });
    }
}

/// Writes SoA velocity `u` for a sparse list of cells `cells[0..n_cells]`.
pub fn launch_set_u_cells(
    client: &Client,
    cfg: CoreLaunchCfg,
    u: &Handle,
    cells: &Handle,
    u_xyz: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = cell_list_dispatch(n_cells);

    unsafe {
        set_u_cells_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(u_xyz.clone(), 3 * listed),
            n_tot as u32,
        );
    }
}

/// Total number of disjoint cells on the active boundary faces in `face_mask`
/// (bits `0..6` = `x0, x1, y0, y1, z0, z1`) of interior box `ibox`.
#[inline]
pub fn farfield_face_cell_count(ibox: InteriorBox, face_mask: u32) -> u32 {
    if ibox.inx == 0 || ibox.iny == 0 || ibox.inz == 0 || (face_mask & 0x3F) == 0 {
        return 0;
    }
    let m0 = (face_mask & 1) != 0;
    let m1 = (face_mask & 2) != 0 && (!m0 || ibox.inx > 1);
    let x_lo = u32::from(m0);
    let x_hi = if m1 { ibox.inx - 1 } else { ibox.inx };
    let x_span = x_hi.saturating_sub(x_lo);

    let m2 = (face_mask & 4) != 0 && x_span > 0;
    let m3 = (face_mask & 8) != 0 && x_span > 0 && (!m2 || ibox.iny > 1);
    let y_lo = u32::from(m2);
    let y_hi = if m3 { ibox.iny - 1 } else { ibox.iny };
    let y_span = y_hi.saturating_sub(y_lo);

    let m4 = (face_mask & 16) != 0 && x_span > 0 && y_span > 0;
    let m5 = (face_mask & 32) != 0 && x_span > 0 && y_span > 0 && (!m4 || ibox.inz > 1);

    let mut total = 0_u64;
    if m0 {
        total += (ibox.iny as u64) * (ibox.inz as u64);
    }
    if m1 {
        total += (ibox.iny as u64) * (ibox.inz as u64);
    }
    if m2 {
        total += (x_span as u64) * (ibox.inz as u64);
    }
    if m3 {
        total += (x_span as u64) * (ibox.inz as u64);
    }
    if m4 {
        total += (x_span as u64) * (y_span as u64);
    }
    if m5 {
        total += (x_span as u64) * (y_span as u64);
    }
    total as u32
}

/// Writes uniform far-field velocity `u_ff` directly into SoA `u` on the GPU for all
/// `CELL_EQUIL` cells on the boundary faces enabled in `face_mask` (bits `0..6` = `x0, x1, y0, y1, z0, z1`)
/// of interior box `ibox` inside a padded lattice of extent `padded` (`3 × padded cells` floats).
/// Unsplit lattice: `InteriorBox::full`.
pub fn launch_set_farfield_u(
    client: &Client,
    padded: [u32; 3],
    ibox: InteriorBox,
    u: &Handle,
    flags: &Handle,
    u_ff: [f32; 3],
    face_mask: u32,
) {
    let masked = face_mask & 0x3F;
    let total = farfield_face_cell_count(ibox, masked);
    if total == 0 {
        return;
    }
    let n_pad = (padded[0] as usize) * (padded[1] as usize) * (padded[2] as usize);
    if n_pad == 0 {
        return;
    }
    let (cube_count, cube_dim) = cell_list_dispatch(total);

    unsafe {
        set_farfield_u_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(u.clone(), 3 * n_pad),
            BufferArg::from_raw_parts(flags.clone(), n_pad),
            u_ff[0],
            u_ff[1],
            u_ff[2],
            padded[0],
            padded[1],
            n_pad as u32,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            masked,
        );
    }
}

/// Adds the uniform force density `df` to the interior cells `ibox` of the SoA `f_field` of a lattice of padded
/// extent `padded` (`3 × padded cells` floats). Unsplit lattice: `InteriorBox::full`.
pub fn launch_add_uniform_force(client: &Client, padded: [u32; 3], ibox: InteriorBox, f_field: &Handle, df: [f32; 3]) {
    let n_int = ibox.cells();
    if n_int == 0 || (df[0] == 0.0 && df[1] == 0.0 && df[2] == 0.0) {
        return;
    }
    let n_pad = (padded[0] as usize) * (padded[1] as usize) * (padded[2] as usize);
    let (cube_count, cube_dim) = cell_list_dispatch(n_int as u32);

    unsafe {
        add_uniform_force_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(f_field.clone(), 3 * n_pad),
            df[0],
            df[1],
            df[2],
            padded[0],
            padded[1],
            n_pad as u32,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
        );
    }
}

const FORCE_REDUCE_WORKGROUP: u32 = 128;

/// Reduces per-cell accumulated hydrodynamic forces `(fx, fy, fz)` for `n_objs` objects into
/// `out[obj * 6 .. +6] = [sum_fx, sum_fy, sum_fz, sum_tx, sum_ty, sum_tz]` on the GPU
/// (1 workgroup per object). When `zero_after != 0`, clears `fx`, `fy`, `fz` in place after
/// reading so resting-object accumulators need no host zero upload.
#[cube(launch_unchecked)]
pub fn force_reduce_objects_kernel(
    cells: &[u32],
    fx: &mut [f32],
    fy: &mut [f32],
    fz: &mut [f32],
    obj_ranges: &[u32],
    obj_centers: &[f32],
    out: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    periodic_mask: u32,
    zero_after: u32,
) {
    let obj_idx = CUBE_POS_X as usize;
    let lid = UNIT_POS as usize;
    let start = obj_ranges[obj_idx * 2usize] as usize;
    let len = obj_ranges[obj_idx * 2usize + 1usize] as usize;
    let end = start + len;

    let c_ref_x = obj_centers[obj_idx * 3usize];
    let c_ref_y = obj_centers[obj_idx * 3usize + 1usize];
    let c_ref_z = obj_centers[obj_idx * 3usize + 2usize];

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nxy_u = nx_u * ny_u;
    let nx_f = nx as f32;
    let ny_f = ny as f32;
    let nz_f = nz as f32;
    let half_x = 0.5_f32 * nx_f;
    let half_y = 0.5_f32 * ny_f;
    let half_z = 0.5_f32 * nz_f;

    let mut sfx = 0.0_f32;
    let mut sfy = 0.0_f32;
    let mut sfz = 0.0_f32;
    let mut stx = 0.0_f32;
    let mut sty = 0.0_f32;
    let mut stz = 0.0_f32;

    let mut k = start + lid;
    while k < end {
        let cell = cells[k] as usize;
        let cz = cell / nxy_u;
        let rem = cell - cz * nxy_u;
        let cy = rem / nx_u;
        let cx = rem - cy * nx_u;

        let mut rx = (cx as f32) + 0.5_f32 - c_ref_x;
        let mut ry = (cy as f32) + 0.5_f32 - c_ref_y;
        let z_pos = if nz == 1u32 { 0.5_f32 } else { (cz as f32) + 0.5_f32 };
        let mut rz = z_pos - c_ref_z;

        if (periodic_mask & 1u32) != 0u32 {
            while rx > half_x {
                rx -= nx_f;
            }
            while rx < -half_x {
                rx += nx_f;
            }
        }
        if (periodic_mask & 2u32) != 0u32 {
            while ry > half_y {
                ry -= ny_f;
            }
            while ry < -half_y {
                ry += ny_f;
            }
        }
        if nz > 1u32 && (periodic_mask & 4u32) != 0u32 {
            while rz > half_z {
                rz -= nz_f;
            }
            while rz < -half_z {
                rz += nz_f;
            }
        }

        let fxk = fx[k];
        let fyk = fy[k];
        let fzk = fz[k];
        if zero_after != 0u32 {
            fx[k] = 0.0_f32;
            fy[k] = 0.0_f32;
            fz[k] = 0.0_f32;
        }

        sfx += fxk;
        sfy += fyk;
        sfz += fzk;
        stx += ry * fzk - rz * fyk;
        sty += rz * fxk - rx * fzk;
        stz += rx * fyk - ry * fxk;

        k += comptime!(FORCE_REDUCE_WORKGROUP as usize);
    }

    comptime!(assert_eq!(FORCE_REDUCE_WORKGROUP, 128));
    let mut red = Shared::<[f32]>::new_slice(768usize);
    let base = lid * 6usize;
    red[base] = sfx;
    red[base + 1usize] = sfy;
    red[base + 2usize] = sfz;
    red[base + 3usize] = stx;
    red[base + 4usize] = sty;
    red[base + 5usize] = stz;
    sync_cube();

    let mut s = 64usize;
    while s > 0usize {
        if lid < s {
            let ob = (lid + s) * 6usize;
            red[base] += red[ob];
            red[base + 1usize] += red[ob + 1usize];
            red[base + 2usize] += red[ob + 2usize];
            red[base + 3usize] += red[ob + 3usize];
            red[base + 4usize] += red[ob + 4usize];
            red[base + 5usize] += red[ob + 5usize];
        }
        sync_cube();
        s /= 2usize;
    }

    if lid == 0usize {
        let out_b = obj_idx * 6usize;
        out[out_b] = red[0usize];
        out[out_b + 1usize] = red[1usize];
        out[out_b + 2usize] = red[2usize];
        out[out_b + 3usize] = red[3usize];
        out[out_b + 4usize] = red[4usize];
        out[out_b + 5usize] = red[5usize];
    }
}

/// Dispatches `force_reduce_objects_kernel` for `n_objs` objects into `out` (`6 * n_objs` floats).
pub fn launch_force_reduce_objects(
    client: &Client,
    cfg: CoreLaunchCfg,
    cells: &Handle,
    fx: &Handle,
    fy: &Handle,
    fz: &Handle,
    buf_cap: usize,
    obj_ranges: &Handle,
    obj_centers: &Handle,
    n_objs: u32,
    out: &Handle,
    periodic_mask: u32,
    zero_after: bool,
) {
    if n_objs == 0 || buf_cap == 0 {
        return;
    }
    let no = n_objs as usize;
    let cube_count = CubeCount::Static(n_objs, 1, 1);
    let cube_dim = CubeDim::new_1d(FORCE_REDUCE_WORKGROUP);
    unsafe {
        force_reduce_objects_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(cells.clone(), buf_cap),
            BufferArg::from_raw_parts(fx.clone(), buf_cap),
            BufferArg::from_raw_parts(fy.clone(), buf_cap),
            BufferArg::from_raw_parts(fz.clone(), buf_cap),
            BufferArg::from_raw_parts(obj_ranges.clone(), 2 * no),
            BufferArg::from_raw_parts(obj_centers.clone(), 3 * no),
            BufferArg::from_raw_parts(out.clone(), 6 * no),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            periodic_mask,
            u32::from(zero_after),
        );
    }
}

#[cube]
fn esoteric_slot_u32(i: u32, #[comptime] parity: bool) -> u32 {
    if i == 0u32 {
        0u32
    } else if (i & 1u32) == 1u32 {
        if comptime!(parity) { i } else { i + 1u32 }
    } else if comptime!(parity) {
        i
    } else {
        i - 1u32
    }
}

/// Sparse post-collide-stream curved-wall interpolated bounce-back correction (Bouzidi, Firdaouss
/// & Lallemand, Phys. Fluids 13:3452, 2001; Yu, Mei, Luo & Shyy, Prog. Aerosp. Sci. 39:329, 2003).
///
/// Each packed 4-word entry in `links` stores `[fluid_cell, solid_cell, dir_and_flag, q_bits]`,
/// where `dir = dir_and_flag & 0xFF` points from `fluid_cell` toward `solid_cell`, bit `0x100`
/// flags an active geometric ray-surface intersection, and `q in [IBB_Q_MIN, 1]` is the normalized
/// wall distance along `fluid_cell -> solid_cell`.
///
/// `q < 1/2` interpolates between the post-collision populations of `fluid_cell` and of the next
/// fluid cell `fluid_cell - c` (no division by `q`, so the lower clamp only keeps `q > 0`);
/// `q >= 1/2` interpolates between the two post-collision populations of `fluid_cell` and needs no
/// second node. When `q < 1/2` and the second node is not fluid (a gap of one cell, a sharp edge),
/// the link falls back to halfway bounce-back, which places the wall `1/2 - q` too far from the
/// fluid cell on that link only. A second node in the layer of a free-slip face counts as fluid: the population it
/// sends toward `fluid_cell` is the mirror image that the slip exchange (`crate::kernels::slip`), run before this
/// kernel, has already placed in that slot.
///
/// Runs at `parity = (t_cur + 1) & 1` right after `collide_and_stream_kernel(t_cur)` so all reads
/// hit fluid-originating post-collision slots while writes hit only the solid-to-fluid incoming
/// slot read by `fluid_cell` at `t_cur + 1` (race-free in place across all links). The Ladd
/// moving-wall term `Delta_u = 6 * w * (c_opp · u_w)` is pre-subtracted so the subsequent
/// `collide_and_stream_kernel` read recovers the exact interpolated bounce-back value without
/// modifying the core kernel or adding any binding to it.
///
/// With `track`, `defect[k]` receives the mass link `k` added against halfway bounce-back (the stored incoming
/// population minus the outgoing one it replaces; zero for inactive and halfway links), the input of the mass
/// correction (`launch_ibb_mass_fix`).
///
/// Storage buffers: **5** (`fi`, `flags`, `u`, `links`, `defect`).
#[cube(launch_unchecked)]
pub fn curved_wall_ibb_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    u: &[f32],
    links: &[u32],
    defect: &mut [f32],
    n_links: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] track: bool,
) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let q_lat = comptime!(lattice_q(lattice));
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);

    let mut k = ABSOLUTE_POS;
    while k < (n_links as usize) {
        let base = k * 4usize;
        let xf = links[base] as usize;
        let s = links[base + 1usize] as usize;
        let dir_flag = links[base + 2usize];
        let q = f32::reinterpret(links[base + 3usize]).clamp(0.001_f32, 1.0_f32); // IBB_Q_MIN
        let dir = dir_flag & 0xFF_u32;
        let mut dm = 0.0_f32;

        if (dir_flag & 0x100_u32) != 0u32 && dir >= 1u32 && dir < (q_lat as u32) {
            let xf_bo = flags[xf] & comptime!(MASK_BOUNDARY);
            let s_bo = flags[s] & comptime!(MASK_BOUNDARY);
            if (xf_bo == comptime!(CELL_FLUID) || xf_bo == comptime!(CELL_MOVING))
                && s_bo == comptime!(CELL_SOLID)
            {
                let mut cx_i = 0_i32;
                let mut cy_i = 0_i32;
                let mut cz_i = 0_i32;
                let mut w_d = 0.0_f32;
                #[unroll]
                for idx in 1usize..q_lat {
                    if (idx as u32) == dir {
                        cx_i = comptime!(lattice_cx(lattice, idx));
                        cy_i = comptime!(lattice_cy(lattice, idx));
                        cz_i = comptime!(lattice_cz(lattice, idx));
                        w_d = comptime!(lattice_w(lattice, idx));
                    }
                }

                let fx_c = (xf % nx_u) as i32;
                let fy_c = ((xf / nx_u) % ny_u) as i32;
                let fz_c = (xf / (nx_u * ny_u)) as i32;
                let mut bx = fx_c - cx_i;
                if bx < 0_i32 {
                    bx += nx_i;
                } else if bx >= nx_i {
                    bx -= nx_i;
                }
                let mut by = fy_c - cy_i;
                if by < 0_i32 {
                    by += ny_i;
                } else if by >= ny_i {
                    by -= ny_i;
                }
                let mut bz = fz_c - cz_i;
                if bz < 0_i32 {
                    bz += nz_i;
                } else if bz >= nz_i {
                    bz -= nz_i;
                }
                let opp = opposite_u32(dir);
                let slot_dir = (esoteric_slot_u32(dir, parity) as usize) * n_cells;
                let slot_opp = (esoteric_slot_u32(opp, parity) as usize) * n_cells;
                let dir_odd = (dir & 1u32) == 1u32;
                let idx_out_xf = if dir_odd { s + slot_dir } else { xf + slot_dir };
                let idx_dst = if dir_odd { s + slot_opp } else { xf + slot_opp };

                let xff = ((bz as usize) * ny_u + (by as usize)) * nx_u + (bx as usize);
                let xff_bo = flags[xff] & comptime!(MASK_BOUNDARY);
                let xff_fluid = xff_bo == comptime!(CELL_FLUID)
                    || xff_bo == comptime!(CELL_MOVING)
                    || (flags[xff] & comptime!(CELL_SLIP_LAYER)) != 0u32;
                if q >= 0.5_f32 {
                    // Single-node branch: both populations live at `fluid_cell`.
                    let idx_in_xf_opp = if dir_odd { xf + slot_opp } else { xff + slot_opp };
                    let f_out_xf = decode_ddf_elem::<F>(fi[idx_out_xf], fp16s);
                    let f_in_xf_opp = decode_ddf_elem::<F>(fi[idx_in_xf_opp], fp16s);

                    let mut delta_u = 0.0_f32;
                    if xf_bo == comptime!(CELL_MOVING) {
                        let uwx = u[s];
                        let uwy = u[n_cells + s];
                        let uwz = u[2usize * n_cells + s];
                        let cu = (cx_i as f32) * uwx + (cy_i as f32) * uwy + (cz_i as f32) * uwz;
                        delta_u = -6.0_f32 * w_d * cu;
                    }
                    let inv_2q = 0.5_f32 / q;
                    let f_corr =
                        inv_2q * f_out_xf + (1.0_f32 - inv_2q) * f_in_xf_opp + (inv_2q - 1.0_f32) * delta_u;
                    if (u32::reinterpret(f_corr) & 0x7FFF_FFFF_u32) < 0x7F80_0000_u32 {
                        let e = encode_ddf_elem::<F>(f_corr, fp16s);
                        fi[idx_dst] = e;
                        dm = decode_ddf_elem::<F>(e, fp16s) - f_out_xf;
                    }
                } else if xff_fluid {
                    let idx_out_xff = if dir_odd { xf + slot_dir } else { xff + slot_dir };
                    let f_out_xf = decode_ddf_elem::<F>(fi[idx_out_xf], fp16s);
                    let f_out_xff = decode_ddf_elem::<F>(fi[idx_out_xff], fp16s);
                    let two_q = 2.0_f32 * q;
                    let f_corr = two_q * f_out_xf + (1.0_f32 - two_q) * f_out_xff;
                    if (u32::reinterpret(f_corr) & 0x7FFF_FFFF_u32) < 0x7F80_0000_u32 {
                        let e = encode_ddf_elem::<F>(f_corr, fp16s);
                        fi[idx_dst] = e;
                        dm = decode_ddf_elem::<F>(e, fp16s) - f_out_xf;
                    }
                } else {
                    fi[idx_dst] = fi[idx_out_xf];
                }
            }
        }
        if comptime!(track) {
            defect[k] = dm;
        }

        k += stride;
    }
}

/// Dispatches `curved_wall_ibb_kernel` at `t_next = t_cur + 1` over `n_links` packed 4-word
/// curved-wall boundary links (`[fluid_cell, solid_cell, dir_and_flag, q_bits]`). With `fix`, the links record the
/// mass they add against halfway bounce-back for `launch_ibb_mass_fix`.
#[allow(clippy::too_many_arguments)]
pub fn launch_curved_wall_ibb(
    client: &Client,
    cfg: CoreLaunchCfg,
    t_next: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    links: &Handle,
    n_links: u32,
    fix: Option<&IbbMassFix>,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || n_links == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t_next & 1) != 0;
    let (cube_count, cube_dim) = cell_list_dispatch(n_links);
    let fix = fix.filter(|f| f.n_links == n_links && f.n_nodes > 0);
    // without tracking the kernel never touches the defect buffer
    let dummy;
    let (defect, len) = match fix {
        Some(f) => (&f.defect, n_links as usize),
        None => {
            dummy = crate::gpu::staging::HostStaging::upload_slice(client, &[0.0_f32]);
            (&dummy, 1)
        }
    };
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            curved_wall_ibb_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(links.clone(), 4 * (n_links as usize)),
                BufferArg::from_raw_parts(defect.clone(), len),
                n_links,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
                fix.is_some(),
            );
        });
    }
}

/// Takes the mass the curved-wall links added in the step (`launch_curved_wall_ibb` with the same `fix`) out of
/// their fluid cells, at `t_next` like the links ([`launch_ibb_defect_total`], then [`launch_ibb_node_fix`]);
/// launched after the force evaluation, which must see the populations the links set.
pub fn launch_ibb_mass_fix(
    client: &Client,
    cfg: CoreLaunchCfg,
    t_next: u64,
    fi: &Handle,
    n_links: u32,
    f: &IbbMassFix,
) {
    if n_links == 0 || f.n_links != n_links || f.n_nodes == 0 {
        return;
    }
    launch_ibb_defect_total(client, n_links, f);
    launch_ibb_node_fix(client, cfg, t_next, fi, f, f.n_nodes);
}

/// `f.tot[0]` = net mass change of the links in the last step (sum of `f.defect`).
pub fn launch_ibb_defect_total(client: &Client, n_links: u32, f: &IbbMassFix) {
    if n_links == 0 || f.n_links != n_links {
        return;
    }
    unsafe {
        ibb_defect_sum_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(f.defect.clone(), n_links as usize),
            BufferArg::from_raw_parts(f.tot.clone(), 2),
            n_links,
        );
    }
}

/// Sums the defects of the links into `f.tot` and adds `scale` times the sum to `dst[0]`, without correcting the
/// link nodes: the change of mass the links make where the correction does not run.
pub fn launch_ibb_defect_add(client: &Client, n_links: u32, f: &IbbMassFix, dst: &Handle, scale: f32) {
    if n_links == 0 || f.n_links != n_links {
        return;
    }
    launch_ibb_defect_total(client, n_links, f);
    unsafe {
        ibb_defect_add_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(f.tot.clone(), 2),
            BufferArg::from_raw_parts(dst.clone(), 1),
            scale,
        );
    }
}

/// Takes the defect sum `f.tot` out of the link nodes in shares of `f.tot / n_share` (`n_share`: the link nodes of
/// the whole lattice, `f.n_nodes` on a single lattice) and adds what was taken to the running sum `f.removed`.
pub fn launch_ibb_node_fix(
    client: &Client,
    cfg: CoreLaunchCfg,
    t_next: u64,
    fi: &Handle,
    f: &IbbMassFix,
    n_share: u32,
) {
    if f.n_nodes == 0 {
        return;
    }
    let (q, n_cells, lattice, parity) = (cfg.q(), cfg.cells(), cfg.lattice_code(), (t_next & 1) != 0);
    let (count, dim) = cell_list_dispatch(f.n_nodes);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            ibb_node_mass_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(f.nodes.clone(), f.n_nodes as usize),
                BufferArg::from_raw_parts(f.carry.clone(), f.n_nodes as usize),
                BufferArg::from_raw_parts(f.app.clone(), f.n_nodes as usize),
                BufferArg::from_raw_parts(f.tot.clone(), 2),
                f.n_nodes,
                n_share,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
            );
        });
        ibb_mass_sum_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(f.app.clone(), f.n_nodes as usize),
            BufferArg::from_raw_parts(f.removed.clone(), 1),
            f.n_nodes,
            true,
        );
    }
}

/// Mass correction of curved-wall links: the mass `tot` (fixed point, see [`ibb_defect_sum_kernel`]) the links added
/// in the step against halfway bounce-back leaves their fluid cells (`nodes[0..n_nodes)`) in equal shares of
/// `tot / n_share` (`n_share`: the link cells of all sub-domains), each with the cell's velocity, as
/// `f_i -= w_i m (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)` on its pre-collision populations (load parity `parity`),
/// which keeps the cell's velocity and non-equilibrium part (Galilean invariant). `m` adds what rounding kept from
/// the previous correction (`carry[r]`); `app[r]` receives the mass removed after rounding, `carry[r]` the rest.
/// Removing the net defect only leaves the distribution of the interpolated reflections over the links unchanged.
#[cube(launch_unchecked)]
pub fn ibb_node_mass_kernel<F: Float>(
    fi: &mut [F],
    nodes: &[u32],
    carry: &mut [f32],
    app: &mut [f32],
    tot: &[u32],
    n_nodes: u32,
    n_share: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let q = comptime!(lattice_q(lattice));
    let n = n_nodes as usize;
    let share = ibb_fixed_to_f32(tot[0usize], tot[1usize]) / (n_share as f32);
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let stride = CUBE_COUNT * comptime!(CELL_WORKGROUP as usize);
    let mut r = ABSOLUTE_POS;
    while r < n {
        let m = carry[r] + share;
        let c = nodes[r] as usize;
        let x = (c % nx_u) as u32;
        let y = ((c / nx_u) % ny_u) as u32;
        let z = (c / (nx_u * ny_u)) as u32;
        let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
        // velocity of the cell: the mass leaves with it (Galilean invariant)
        let mut rho = 1.0_f32;
        let mut jx = 0.0_f32;
        let mut jy = 0.0_f32;
        let mut jz = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let v = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
            rho += v;
            jx += comptime!(lattice_cx(lattice, i) as f32) * v;
            jy += comptime!(lattice_cy(lattice, i) as f32) * v;
            jz += comptime!(lattice_cz(lattice, i) as f32) * v;
        }
        let ux = jx / rho;
        let uy = jy / rho;
        let uz = jz / rho;
        let u2 = ux * ux + uy * uy + uz * uz;
        let mut got = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let at = src_cell + slot * n_cells;
            let cu = comptime!(lattice_cx(lattice, i) as f32) * ux
                + comptime!(lattice_cy(lattice, i) as f32) * uy
                + comptime!(lattice_cz(lattice, i) as f32) * uz;
            let shape = 1.0_f32 + 3.0_f32 * cu + 4.5_f32 * cu * cu - 1.5_f32 * u2;
            let v = decode_ddf_elem::<F>(fi[at], fp16s);
            let e = encode_ddf_elem::<F>(v - comptime!(lattice_w(lattice, i)) * m * shape, fp16s);
            fi[at] = e;
            got += v - decode_ddf_elem::<F>(e, fp16s);
        }
        app[r] = got;
        carry[r] = m - got;
        r += stride;
    }
}

/// Fixed-point scale of the defect sum: a value `v` is the 64-bit two's complement integer `round(v 2^48)`, held as
/// `(hi, lo)` words. Integer addition is associative, so the sum of the defects of all links is the same for any
/// summation order and any split of the links over sub-domains; FP32 sums of the many small defects of both signs
/// are not (their total is a small difference of large terms).
#[cube]
fn ibb_f32_to_fixed(v: f32) -> (u32, u32) {
    let s = v * 65536.0_f32;
    let h = s.floor();
    // s - h is exact in [0, 1) for |s| < 2^24; the low word keeps its first 32 bits
    let l = (s - h) * 4294967296.0_f32;
    (u32::cast_from(i32::cast_from(h)), u32::cast_from(l))
}

/// Value of the fixed-point pair `(hi, lo)` (see [`ibb_f32_to_fixed`]).
#[cube]
pub fn ibb_fixed_to_f32(hi: u32, lo: u32) -> f32 {
    f32::cast_from(i32::cast_from(hi)) * comptime!(1.0_f32 / 65536.0_f32)
        + f32::cast_from(lo) * comptime!(1.0_f32 / 281474976710656.0_f32)
}

/// `dst[0] += scale * tot` for the fixed-point defect sum `tot` (one unit).
#[cube(launch_unchecked)]
pub fn ibb_defect_add_kernel(tot: &[u32], dst: &mut [f32], scale: f32) {
    if UNIT_POS == 0 {
        dst[0] += ibb_fixed_to_f32(tot[0], tot[1]) * scale;
    }
}

/// `tot[0..2) = sum(defect[0..n))` in fixed point (one cube of 256), exact and independent of the order.
#[cube(launch_unchecked)]
pub fn ibb_defect_sum_kernel(defect: &[f32], tot: &mut [u32], n: u32) {
    let upos = UNIT_POS as usize;
    let mut hi = 0u32;
    let mut lo = 0u32;
    let mut ii = upos;
    while ii < n as usize {
        let (h, l) = ibb_f32_to_fixed(defect[ii]);
        let s = lo + l;
        let c = if s < lo { 1u32 } else { 0u32 };
        hi = hi + h + c;
        lo = s;
        ii += 256usize;
    }
    let mut sh_hi = Shared::<[u32]>::new_slice(256usize);
    let mut sh_lo = Shared::<[u32]>::new_slice(256usize);
    sh_hi[upos] = hi;
    sh_lo[upos] = lo;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let a = sh_lo[upos];
            let s = a + sh_lo[upos + stride];
            let c = if s < a { 1u32 } else { 0u32 };
            sh_hi[upos] = sh_hi[upos] + sh_hi[upos + stride] + c;
            sh_lo[upos] = s;
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        tot[0usize] = sh_hi[0usize];
        tot[1usize] = sh_lo[0usize];
    }
}

/// `out[0] += sum(a[0..n))` with `acc`, else `out[0] = sum(a[0..n))` (one cube of 256).
#[cube(launch_unchecked)]
pub fn ibb_mass_sum_kernel(app: &[f32], removed: &mut [f32], n: u32, #[comptime] acc: bool) {
    let upos = UNIT_POS as usize;
    let mut part = 0.0_f32;
    let mut ii = upos;
    while ii < n as usize {
        part += app[ii];
        ii += 256usize;
    }
    let mut sh = Shared::<[f32]>::new_slice(256usize);
    sh[upos] = part;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let other = sh[upos + stride];
            sh[upos] += other;
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        if comptime!(acc) {
            let prev = removed[0usize];
            removed[0usize] = prev + sh[0usize];
        } else {
            removed[0usize] = sh[0usize];
        }
    }
}

/// Buffers of the mass correction of curved-wall links: the per-link defect against halfway bounce-back, the fluid
/// cells of the links (each once), the rounding remainder and the mass removed per cell in the last step, the
/// defect of the step, and the mass removed since `START`.
pub struct IbbMassFix {
    pub defect: Handle,
    pub nodes: Handle,
    pub carry: Handle,
    pub app: Handle,
    pub removed: Handle,
    pub tot: Handle,
    pub n_links: u32,
    pub n_nodes: u32,
}

impl IbbMassFix {
    /// Buffers for the packed links `packed` (4 words each). `prev` (the buffers of the previous link set) carries
    /// the running sum on; `state` (from [`Self::state`] at `SAVE`) restores it and the remainders when the cells
    /// are the same.
    pub fn new(client: &Client, packed: &[u32], prev: Option<Self>, state: Option<&[f32]>) -> Self {
        use crate::gpu::staging::HostStaging;
        let n_links = (packed.len() / 4) as u32;
        // fluid cells of the links with a surface crossing, each once
        let mut cells: Vec<u32> = packed.chunks_exact(4).filter(|l| l[2] & 0x100 != 0).map(|l| l[0]).collect();
        cells.sort_unstable();
        cells.dedup();
        let n_nodes = cells.len() as u32;
        if cells.is_empty() {
            cells.push(0);
        }
        let zeros = vec![0.0_f32; (n_nodes as usize).max(1)];
        let carry = match state {
            Some(v) if v.len() == 1 + n_nodes as usize && n_nodes > 0 => v[1..].to_vec(),
            _ => zeros.clone(),
        };
        let removed = match (state, prev) {
            (Some(v), _) if !v.is_empty() => HostStaging::upload_slice(client, &v[..1]),
            (_, Some(p)) => p.removed,
            _ => HostStaging::upload_slice(client, &[0.0_f32]),
        };
        Self {
            defect: HostStaging::upload_slice(client, &vec![0.0_f32; (n_links as usize).max(1)]),
            nodes: HostStaging::upload_slice(client, &cells),
            carry: HostStaging::upload_slice(client, &carry),
            app: HostStaging::upload_slice(client, &zeros),
            removed,
            tot: HostStaging::upload_slice(client, &[0_u32; 2]),
            n_links,
            n_nodes,
        }
    }

    /// `[removed, carry...]` for `new` (small read-backs).
    pub fn state(&self, client: &Client) -> Result<Vec<f32>, String> {
        use crate::gpu::staging::HostStaging;
        let mut v = HostStaging::read_typed::<f32>(client, self.removed.clone())?;
        v.truncate(1);
        let carry = HostStaging::read_typed::<f32>(client, self.carry.clone())?;
        v.extend_from_slice(&carry[..self.n_nodes as usize]);
        Ok(v)
    }

    /// Mass removed since `START` (one read-back).
    pub fn removed(&self, client: &Client) -> Result<f64, String> {
        Ok(f64::from(crate::gpu::staging::HostStaging::read_typed::<f32>(client, self.removed.clone())?[0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farfield_face_cell_count_matches_unique_boundary_cells() {
        let cases: &[([u32; 3], u32)] = &[
            ([64, 32, 1], 0x0F),
            ([64, 32, 1], 0x03),
            ([64, 32, 1], 0x05),
            ([64, 48, 32], 0x3F),
            ([64, 48, 32], 0x25),
            ([1, 1, 1], 0x3F),
            ([2, 2, 2], 0x3F),
            ([1, 4, 1], 0x0C),
            ([5, 1, 3], 0x33),
            ([8, 6, 4], 0),
        ];
        for &([nx, ny, nz], mask) in cases {
            let ibox = InteriorBox::full(nx, ny, nz);
            let mut expected = 0_u32;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let on = ((mask & 1) != 0 && x == 0)
                            || ((mask & 2) != 0 && x == nx - 1)
                            || ((mask & 4) != 0 && y == 0)
                            || ((mask & 8) != 0 && y == ny - 1)
                            || ((mask & 16) != 0 && z == 0)
                            || ((mask & 32) != 0 && z == nz - 1);
                        if on {
                            expected += 1;
                        }
                    }
                }
            }
            assert_eq!(
                farfield_face_cell_count(ibox, mask),
                expected,
                "mismatch for dims=({nx},{ny},{nz}), mask=0x{mask:02x}"
            );
        }
    }
}

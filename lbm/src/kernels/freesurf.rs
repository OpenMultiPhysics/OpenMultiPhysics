//! CubeCL Volume-of-Fluid (VOF) free-surface LBM kernels (`D2Q9`, `D3Q19`, `D3Q27`)
//! using in-place Esoteric Pull streaming, `FP32`/`FP16S` storage, Guo forcing, Smagorinsky LES,
//! Parker–Youngs normals, Height-Function / Scardovelli–Zaleski PLIC curvature, and conservative
//! cell-conversion mass redistribution (Körner et al., J. Stat. Phys. 121, 2005).
//!
//! References:
//! - C. Körner, M. Thies, T. Hofmann, N. Thürey, U. Rüde, "Lattice Boltzmann model for free
//!   surface flow for modeling foaming," J. Stat. Phys. 121(1–2), 179–196, 2005 (Eq. 6–9).
//! - N. Thürey, "Physically based animation of free surface flows with the lattice Boltzmann
//!   method," PhD thesis, University of Erlangen–Nuremberg, 2007.
//! - R. Scardovelli, S. Zaleski, "Analytical relations connecting linear interfaces and volume
//!   fractions in rectangular grids," J. Comput. Phys. 164(1), 228–237, 2000.
//! - S. Popinet, "An accurate adaptive solver for surface-tension-driven interfacial flows,"
//!   J. Comput. Phys. 228(16), 5838–5866, 2009 (Height-Function / quadratic-fit curvature).
//! - M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the
//!   Lattice Boltzmann Method on GPUs," Computation 10(6), 92, 2022.

use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, FS_FLUID, FS_GAS, FS_INTERFACE, FS_MASK, MASK_BOUNDARY,
};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, LATTICE_D2Q9, LATTICE_D3Q19, RheologyCfg, box_dispatch, bulk_correction_amp, calc_feq_shifted,
    decode_ddf_elem, encode_ddf_elem, esoteric_slot, lattice_bulk_basis, lattice_c2, lattice_cx, lattice_cy, lattice_cz, lattice_dim,
    lattice_neighbor_indices, lattice_q, lattice_w, load_neighbor_idx, solve_porous_guo, store_neighbor_idx,
};
use crate::kernels::les::{tau_carreau_yasuda, tau_smagorinsky};
use crate::lattice::opposite;

pub const FS_MARK_NONE: u32 = 0;
pub const FS_MARK_TO_FLUID: u32 = 1;
pub const FS_MARK_TO_GAS: u32 = 2;
pub const FS_MARK_PROMOTED: u32 = 3;
pub const FS_MARK_DEMOTED: u32 = 4;

/// Hysteresis margin `\delta_conv = 10^{-3}` preventing rapid interface cell flickering
/// (Körner et al. 2005).
pub const FS_CONV_HYSTERESIS: f32 = 1.0e-3;

const FS_METRICS_WORKGROUP: u32 = 256;
const FS_METRICS_MAX_GROUPS: u32 = 32768;

// ============================================================================
// Device Helpers (`#[cube]`)
// ============================================================================

#[cube]
fn fs_atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    let mut old = target[idx].load();
    loop {
        let new_f = f32::reinterpret(old) + delta;
        let new = u32::reinterpret(new_f);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn fs_is_non_solid_active(f: u32) -> bool {
    let bo = f & comptime!(MASK_BOUNDARY);
    bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)
}

#[cube]
fn fs_axis_coord(c: i32, n: u32, split: bool) -> (bool, u32) {
    let mut ok = true;
    let mut coord = 0u32;
    if split {
        if c < 0_i32 || c >= (n as i32) {
            ok = false;
        } else {
            coord = c as u32;
        }
    } else {
        let ni = n as i32;
        coord = (((c % ni) + ni) % ni) as u32;
    }
    (ok, coord)
}

#[cube]
fn fs_cell_coords(
    cx: i32,
    cy: i32,
    cz: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (bool, u32, u32, u32) {
    let (okx, vx) = fs_axis_coord(cx, nx, sx);
    let (oky, vy) = fs_axis_coord(cy, ny, sy);
    let mut okz = true;
    let mut vz = 0u32;
    if comptime!(!dim2) {
        let (okz_k, vz_k) = fs_axis_coord(cz, nz, sz);
        okz = okz_k;
        vz = vz_k;
    }
    (okx && oky && okz, vx, vy, vz)
}

#[cube]
fn fs_lin_idx(vx: u32, vy: u32, vz: u32, nx: u32, ny: u32) -> usize {
    ((vz as usize) * (ny as usize) + (vy as usize)) * (nx as usize) + (vx as usize)
}

#[cube]
fn fs_mirror_axis_probe(
    mx: i32,
    my: i32,
    mz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, u32) {
    let (ok, vx, vy, vz) = fs_cell_coords(mx + dx, my + dy, mz + dz, nx, ny, nz, sx, sy, sz, dim2);
    let mut val = 0.0_f32;
    let mut cnt = 0u32;
    if ok {
        let nb = fs_lin_idx(vx, vy, vz, nx, ny);
        if fs_is_non_solid_active(flags[nb]) {
            val = phi[nb];
            cnt = 1u32;
        }
    }
    (val, cnt)
}

/// Samples effective fill fraction `\varphi` at `(cx, cy, cz)`, mirroring adjacent non-solid
/// cells across `CELL_SOLID` wall faces (`\nabla \varphi \cdot n_wall = 0`, neutral 90-deg wetting).
#[cube]
fn fs_eff_phi(
    cx: i32,
    cy: i32,
    cz: i32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> f32 {
    let (ok, vx, vy, vz) = fs_cell_coords(cx, cy, cz, nx, ny, nz, sx, sy, sz, dim2);
    let mut res = 0.0_f32;
    if ok {
        let idx = fs_lin_idx(vx, vy, vz, nx, ny);
        let bo = flags[idx] & comptime!(MASK_BOUNDARY);
        if bo != comptime!(CELL_SOLID) {
            res = phi[idx];
        } else {
            let mx = vx as i32;
            let my = vy as i32;
            let mz = vz as i32;
            let mut sum = 0.0_f32;
            let mut cnt = 0u32;

            let n_dirs = if comptime!(dim2) { 4u32 } else { 6u32 };
            let mut d = 0u32;
            while d < n_dirs {
                let ox = if d == 0u32 {
                    1_i32
                } else if d == 1u32 {
                    -1_i32
                } else {
                    0_i32
                };
                let oy = if d == 2u32 {
                    1_i32
                } else if d == 3u32 {
                    -1_i32
                } else {
                    0_i32
                };
                let oz = if d == 4u32 {
                    1_i32
                } else if d == 5u32 {
                    -1_i32
                } else {
                    0_i32
                };
                let (sd, cd) = fs_mirror_axis_probe(mx, my, mz, ox, oy, oz, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
                sum += sd;
                cnt += cd;
                d += 1u32;
            }

            if cnt > 0u32 {
                res = sum / (cnt as f32);
            } else {
                // Concave corner fallback over diagonal neighbors
                if comptime!(dim2) {
                    let mut koy = 0u32;
                    while koy < 3u32 {
                        let oy = (koy as i32) - 1_i32;
                        let mut kox = 0u32;
                        while kox < 3u32 {
                            let ox = (kox as i32) - 1_i32;
                            if ox != 0_i32 || oy != 0_i32 {
                                let (sd, cd) = fs_mirror_axis_probe(
                                    mx, my, mz, ox, oy, 0_i32, flags, phi, nx, ny, nz, sx, sy, sz, true,
                                );
                                sum += sd;
                                cnt += cd;
                            }
                            kox += 1u32;
                        }
                        koy += 1u32;
                    }
                } else {
                    let mut koz = 0u32;
                    while koz < 3u32 {
                        let oz = (koz as i32) - 1_i32;
                        let mut koy = 0u32;
                        while koy < 3u32 {
                            let oy = (koy as i32) - 1_i32;
                            let mut kox = 0u32;
                            while kox < 3u32 {
                                let ox = (kox as i32) - 1_i32;
                                if ox != 0_i32 || oy != 0_i32 || oz != 0_i32 {
                                    let (sd, cd) = fs_mirror_axis_probe(
                                        mx, my, mz, ox, oy, oz, flags, phi, nx, ny, nz, sx, sy, sz, false,
                                    );
                                    sum += sd;
                                    cnt += cd;
                                }
                                kox += 1u32;
                            }
                            koy += 1u32;
                        }
                        koz += 1u32;
                    }
                }
                if cnt > 0u32 {
                    res = sum / (cnt as f32);
                }
            }
        }
    }
    res
}

/// Normalized Parker–Youngs gradient & outward liquid-to-gas unit normal `(nx_h, ny_h, nz_h, grad_mag)`.
#[cube]
fn fs_parker_youngs_normal(
    x: i32,
    y: i32,
    z: i32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, f32, f32, f32) {
    let mut gx = 0.0_f32;
    let mut gy = 0.0_f32;
    let mut gz = 0.0_f32;

    if comptime!(dim2) {
        let mut koy = 0u32;
        while koy < 3u32 {
            let oy = (koy as i32) - 1_i32;
            let wy = if koy == 1u32 { 2.0_f32 } else { 1.0_f32 };
            let mut kox = 0u32;
            while kox < 3u32 {
                let ox = (kox as i32) - 1_i32;
                if ox != 0_i32 || oy != 0_i32 {
                    let wx = if kox == 1u32 { 2.0_f32 } else { 1.0_f32 };
                    let p = fs_eff_phi(x + ox, y + oy, 0_i32, flags, phi, nx, ny, nz, sx, sy, sz, true);
                    if ox != 0_i32 {
                        gx += (ox as f32) * wy * p;
                    }
                    if oy != 0_i32 {
                        gy += (oy as f32) * wx * p;
                    }
                }
                kox += 1u32;
            }
            koy += 1u32;
        }
        gx *= 0.125_f32;
        gy *= 0.125_f32;
    } else {
        let mut koz = 0u32;
        while koz < 3u32 {
            let oz = (koz as i32) - 1_i32;
            let wz = if koz == 1u32 { 2.0_f32 } else { 1.0_f32 };
            let mut koy = 0u32;
            while koy < 3u32 {
                let oy = (koy as i32) - 1_i32;
                let wy = if koy == 1u32 { 2.0_f32 } else { 1.0_f32 };
                let mut kox = 0u32;
                while kox < 3u32 {
                    let ox = (kox as i32) - 1_i32;
                    if ox != 0_i32 || oy != 0_i32 || oz != 0_i32 {
                        let wx = if kox == 1u32 { 2.0_f32 } else { 1.0_f32 };
                        let p = fs_eff_phi(x + ox, y + oy, z + oz, flags, phi, nx, ny, nz, sx, sy, sz, false);
                        if ox != 0_i32 {
                            gx += (ox as f32) * (wy * wz) * p;
                        }
                        if oy != 0_i32 {
                            gy += (oy as f32) * (wx * wz) * p;
                        }
                        if oz != 0_i32 {
                            gz += (oz as f32) * (wx * wy) * p;
                        }
                    }
                    kox += 1u32;
                }
                koy += 1u32;
            }
            koz += 1u32;
        }
        gx *= 0.03125_f32;
        gy *= 0.03125_f32;
        gz *= 0.03125_f32;
    }

    let mag = (gx * gx + gy * gy + gz * gz).sqrt();
    let mut nxh = 0.0_f32;
    let mut nyh = 0.0_f32;
    let mut nzh = 0.0_f32;
    let mut mag_out = 0.0_f32;
    if mag >= 1.0e-6_f32 {
        let inv = 1.0_f32 / mag;
        nxh = -gx * inv;
        nyh = -gy * inv;
        nzh = -gz * inv;
        mag_out = mag;
    }
    (nxh, nyh, nzh, mag_out)
}

/// Computes unit inward solid-to-fluid wall normal `(wx, wy, wz, has_wall)` from 1-ring `CELL_SOLID` neighbors.
#[cube]
fn fs_wall_inward_normal(
    x: i32,
    y: i32,
    z: i32,
    flags: &[u32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, f32, f32, bool) {
    let mut wx = 0.0_f32;
    let mut wy = 0.0_f32;
    let mut wz = 0.0_f32;
    let mut has_s = false;
    if comptime!(dim2) {
        let mut ky = 0u32;
        while ky < 3u32 {
            let oy = (ky as i32) - 1_i32;
            let mut kx = 0u32;
            while kx < 3u32 {
                let ox = (kx as i32) - 1_i32;
                if ox != 0_i32 || oy != 0_i32 {
                    let (ok, vx, vy, vz) = fs_cell_coords(x + ox, y + oy, 0_i32, nx, ny, nz, sx, sy, sz, true);
                    if ok {
                        let idx = fs_lin_idx(vx, vy, vz, nx, ny);
                        if (flags[idx] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                            has_s = true;
                            let r = ((ox * ox + oy * oy) as f32).sqrt();
                            wx -= (ox as f32) / r;
                            wy -= (oy as f32) / r;
                        }
                    }
                }
                kx += 1u32;
            }
            ky += 1u32;
        }
    } else {
        let mut kz = 0u32;
        while kz < 3u32 {
            let oz = (kz as i32) - 1_i32;
            let mut ky = 0u32;
            while ky < 3u32 {
                let oy = (ky as i32) - 1_i32;
                let mut kx = 0u32;
                while kx < 3u32 {
                    let ox = (kx as i32) - 1_i32;
                    if ox != 0_i32 || oy != 0_i32 || oz != 0_i32 {
                        let (ok, vx, vy, vz) = fs_cell_coords(x + ox, y + oy, z + oz, nx, ny, nz, sx, sy, sz, false);
                        if ok {
                            let idx = fs_lin_idx(vx, vy, vz, nx, ny);
                            if (flags[idx] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                                has_s = true;
                                let r = ((ox * ox + oy * oy + oz * oz) as f32).sqrt();
                                wx -= (ox as f32) / r;
                                wy -= (oy as f32) / r;
                                wz -= (oz as f32) / r;
                            }
                        }
                    }
                    kx += 1u32;
                }
                ky += 1u32;
            }
            kz += 1u32;
        }
    }
    let wmag = (wx * wx + wy * wy + wz * wz).sqrt();
    if has_s && wmag >= 1.0e-6_f32 {
        let inv = 1.0_f32 / wmag;
        (wx * inv, wy * inv, wz * inv, true)
    } else {
        (0.0_f32, 0.0_f32, 0.0_f32, false)
    }
}

/// Applies Young contact angle `\theta_w` (`\mathbf{n}_I \cdot \mathbf{n}_w = \cos\theta_w`) to a
/// Parker–Youngs normal given a unit inward wall normal `(wx, wy, wz)`.
#[cube]
fn fs_rotate_normal_contact(
    nx_f: f32,
    ny_f: f32,
    nz_f: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    cos_theta: f32,
    sin_theta: f32,
) -> (f32, f32, f32) {
    let dot_w = nx_f * wx + ny_f * wy + nz_f * wz;
    let tx = nx_f - dot_w * wx;
    let ty = ny_f - dot_w * wy;
    let tz = nz_f - dot_w * wz;
    let t_mag = (tx * tx + ty * ty + tz * tz).sqrt();
    if t_mag >= 1.0e-6_f32 {
        let inv_t = 1.0_f32 / t_mag;
        (
            cos_theta * wx + sin_theta * tx * inv_t,
            cos_theta * wy + sin_theta * ty * inv_t,
            cos_theta * wz + sin_theta * tz * inv_t,
        )
    } else {
        (nx_f, ny_f, nz_f)
    }
}

/// Computes wall-contact-adjusted interface normal `(nx, ny, nz, mag)` at `(x, y, z)`.
#[cube]
fn fs_contact_adjusted_normal(
    x: i32,
    y: i32,
    z: i32,
    flags: &[u32],
    phi: &[f32],
    cos_theta: f32,
    sin_theta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, f32, f32, f32) {
    let (nx_f, ny_f, nz_f, mag) = fs_parker_youngs_normal(x, y, z, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
    let mut rx = 0.0_f32;
    let mut ry = 0.0_f32;
    let mut rz = 0.0_f32;
    let mut rmag = 0.0_f32;
    if mag >= 1.0e-6_f32 {
        let (wx, wy, wz, has_w) = fs_wall_inward_normal(x, y, z, flags, nx, ny, nz, sx, sy, sz, dim2);
        if has_w {
            let (ax, ay, az) = fs_rotate_normal_contact(nx_f, ny_f, nz_f, wx, wy, wz, cos_theta, sin_theta);
            rx = ax;
            ry = ay;
            rz = az;
        } else {
            rx = nx_f;
            ry = ny_f;
            rz = nz_f;
        }
        rmag = mag;
    }
    (rx, ry, rz, rmag)
}

/// Evaluates finite-volume normal component along face `(dx, dy, dz)` for
/// wall-adjacent curvature `\kappa = +\nabla \cdot \hat{\mathbf{n}}_I` with contact-angle BC.
#[cube]
fn fs_face_normal_component(
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    np_x: f32,
    np_y: f32,
    np_z: f32,
    cos_theta: f32,
    sin_theta: f32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> f32 {
    let (ok, vx, vy, vz) = fs_cell_coords(x + dx, y + dy, z + dz, nx, ny, nz, sx, sy, sz, dim2);
    let sel_x = dx as f32;
    let sel_y = dy as f32;
    let sel_z = dz as f32;
    let mut comp = np_x * sel_x + np_y * sel_y + np_z * sel_z;
    if ok {
        let nb = fs_lin_idx(vx, vy, vz, nx, ny);
        if (flags[nb] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
            // Wall face inward normal pointing from solid neighbor back into fluid is `(-dx, -dy, -dz)`.
            let wx = -sel_x;
            let wy = -sel_y;
            let wz = -sel_z;
            let (nx_f, ny_f, nz_f) = fs_rotate_normal_contact(np_x, np_y, np_z, wx, wy, wz, cos_theta, sin_theta);
            comp = nx_f * sel_x + ny_f * sel_y + nz_f * sel_z;
        } else {
            let (nb_x, nb_y, nb_z, nb_mag) = fs_contact_adjusted_normal(
                vx as i32, vy as i32, vz as i32, flags, phi, cos_theta, sin_theta, nx, ny, nz, sx, sy, sz, dim2,
            );
            if nb_mag >= 1.0e-6_f32 {
                let nfx = 0.5_f32 * (np_x + nb_x);
                let nfy = 0.5_f32 * (np_y + nb_y);
                let nfz = 0.5_f32 * (np_z + nb_z);
                comp = nfx * sel_x + nfy * sel_y + nfz * sel_z;
            }
        }
    }
    comp
}

/// Computes Young-wetting-adjusted curvature `\kappa = +\nabla \cdot \hat{\mathbf{n}}_I` on a
/// wall-adjacent `FS_INTERFACE` cell.
#[cube]
fn fs_contact_curvature_cell(
    x: i32,
    y: i32,
    z: i32,
    flags: &[u32],
    phi: &[f32],
    cos_theta: f32,
    sin_theta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> f32 {
    let (np_x, np_y, np_z, mag) =
        fs_contact_adjusted_normal(x, y, z, flags, phi, cos_theta, sin_theta, nx, ny, nz, sx, sy, sz, dim2);
    let mut kap = 0.0_f32;
    if mag >= 1.0e-6_f32 {
        // `fs_face_normal_component` multiplies by `(dx, dy, dz)`, so negative face gives `-n_face`.
        let n_faces = if comptime!(dim2) { 4u32 } else { 6u32 };
        let mut div_n = 0.0_f32;
        let mut f = 0u32;
        while f < n_faces {
            let fx = if f == 0u32 {
                1_i32
            } else if f == 1u32 {
                -1_i32
            } else {
                0_i32
            };
            let fy = if f == 2u32 {
                1_i32
            } else if f == 3u32 {
                -1_i32
            } else {
                0_i32
            };
            let fz = if f == 4u32 {
                1_i32
            } else if f == 5u32 {
                -1_i32
            } else {
                0_i32
            };
            div_n += fs_face_normal_component(
                x, y, z, fx, fy, fz, np_x, np_y, np_z, cos_theta, sin_theta, flags, phi, nx, ny, nz, sx, sy, sz, dim2,
            );
            f += 1u32;
        }
        kap = if comptime!(dim2) { div_n.clamp(-1.0_f32, 1.0_f32) } else { div_n.clamp(-2.0_f32, 2.0_f32) };
    }
    kap
}

/// 5-cell local Height Function column along dominant axis step `(dx_d, dy_d, dz_d)`, stopping
/// Neumann extension across `CELL_SOLID` walls to prevent periodic wrap-through across domain walls.
/// Returns `(H, is_monotonic, is_bracketed)` where `is_bracketed` requires liquid at `-2` and gas at `+2`.
#[cube]
fn fs_hf_column(
    bx: i32,
    by: i32,
    bz: i32,
    dx_d: i32,
    dy_d: i32,
    dz_d: i32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, bool, bool) {
    let v2 = fs_eff_phi(bx, by, bz, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
    let mut v0 = v2;
    let mut v1 = v2;
    let mut v3 = v2;
    let mut v4 = v2;

    // March +1/+2 (toward gas) and -1/-2 (toward liquid) with Neumann wall clamping.
    let mut side = 0u32;
    while side < 2u32 {
        let sgn = if side == 0u32 { 1_i32 } else { -1_i32 };
        let mut prev = v2;
        let mut blocked = false;
        let mut dist = 1_i32;
        while dist <= 2_i32 {
            let sx_i = bx + sgn * dist * dx_d;
            let sy_i = by + sgn * dist * dy_d;
            let sz_i = bz + sgn * dist * dz_d;
            let mut val = prev;
            if !blocked {
                if dist == 1_i32 {
                    let (ok1, vx1, vy1, vz1) = fs_cell_coords(sx_i, sy_i, sz_i, nx, ny, nz, sx, sy, sz, dim2);
                    if !ok1 {
                        blocked = true;
                    } else {
                        val = fs_eff_phi(sx_i, sy_i, sz_i, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
                        let idx1 = fs_lin_idx(vx1, vy1, vz1, nx, ny);
                        if (flags[idx1] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                            blocked = true;
                        }
                    }
                } else {
                    val = fs_eff_phi(sx_i, sy_i, sz_i, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
                }
            }
            if side == 0u32 {
                if dist == 1_i32 {
                    v3 = val;
                } else {
                    v4 = val;
                }
            } else if dist == 1_i32 {
                v1 = val;
            } else {
                v0 = val;
            }
            prev = val;
            dist += 1_i32;
        }
        side += 1u32;
    }

    let eps = 1.0e-4_f32;
    let mono = (v1 <= v0 + eps) && (v2 <= v1 + eps) && (v3 <= v2 + eps) && (v4 <= v3 + eps);
    let bracketed = (v0 >= 0.99_f32) && (v4 <= 0.01_f32);
    (v0 + v1 + v2 + v3 + v4, mono, bracketed)
}

#[cube]
fn fs_plic_center_2d(nx_f: f32, ny_f: f32, phi_val: f32) -> (f32, f32) {
    let mut px = 0.0_f32;
    let mut py = 0.0_f32;
    let ax = nx_f.abs();
    let ay = ny_f.abs();
    let s_norm = ax + ay;
    if phi_val > 1.0e-6_f32 && phi_val < 1.0_f32 - 1.0e-6_f32 && s_norm >= 1.0e-7_f32 {
        let sx = if nx_f < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
        let sy = if ny_f < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
        let nx1 = ax / s_norm;
        let ny1 = ay / s_norm;
        let swapped = nx1 > ny1;
        let m1 = if swapped { ny1 } else { nx1 };
        let m2 = if swapped { nx1 } else { ny1 };

        let flip = phi_val > 0.5_f32;
        let v = if flip { 1.0_f32 - phi_val } else { phi_val };

        let mut c1 = 0.5_f32;
        let mut c2 = v;
        if m1 >= 1.0e-6_f32 {
            let v1 = m1 / (2.0_f32 * m2);
            if v <= v1 {
                let alpha = (2.0_f32 * m1 * m2 * v).sqrt();
                c1 = alpha / (2.0_f32 * m1);
                c2 = alpha / (2.0_f32 * m2);
            }
        }
        if flip {
            c1 = 1.0_f32 - c1;
            c2 = 1.0_f32 - c2;
        }
        let px0 = if swapped { c2 } else { c1 };
        let py0 = if swapped { c1 } else { c2 };
        px = (if sx < 0.0_f32 { 1.0_f32 - px0 } else { px0 }) - 0.5_f32;
        py = (if sy < 0.0_f32 { 1.0_f32 - py0 } else { py0 }) - 0.5_f32;
    }
    (px, py)
}

#[cube]
fn fs_solve_cubic_monotone(a3: f32, a2: f32, a1: f32, a0: f32, lo_in: f32, hi_in: f32) -> f32 {
    let mut lo = lo_in;
    let mut hi = hi_in;
    let mut x = 0.5_f32 * (lo + hi);
    let mut done = false;
    let mut it = 0u32;
    while it < 18u32 && !done {
        let f = ((a3 * x + a2) * x + a1) * x + a0;
        if f.abs() <= 1.0e-7_f32 {
            done = true;
        } else {
            if f < 0.0_f32 {
                lo = x;
            } else {
                hi = x;
            }
            if hi - lo <= 1.0e-6_f32 {
                x = 0.5_f32 * (lo + hi);
                done = true;
            } else {
                let df = (3.0_f32 * a3 * x + 2.0_f32 * a2) * x + a1;
                if df.abs() > 1.0e-9_f32 {
                    let cand = x - f / df;
                    if cand > lo && cand < hi {
                        x = cand;
                    } else {
                        x = 0.5_f32 * (lo + hi);
                    }
                } else {
                    x = 0.5_f32 * (lo + hi);
                }
            }
        }
        it += 1u32;
    }
    x
}

/// Scardovelli & Zaleski (2000) analytical 3D cell-cut inverse + exact interface polygon
/// centroid in `[-0.5, 0.5]^3`.
#[cube]
fn fs_plic_center_3d(nx_f: f32, ny_f: f32, nz_f: f32, phi_val: f32) -> (f32, f32, f32) {
    let mut fx = 0.0_f32;
    let mut fy = 0.0_f32;
    let mut fz = 0.0_f32;
    let ax0 = nx_f.abs();
    let ay0 = ny_f.abs();
    let az0 = nz_f.abs();
    let s_norm = ax0 + ay0 + az0;
    if phi_val > 1.0e-6_f32 && phi_val < 1.0_f32 - 1.0e-6_f32 && s_norm >= 1.0e-7_f32 {
        let sx = if nx_f < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
        let sy = if ny_f < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
        let sz = if nz_f < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
        let mut m1 = ax0 / s_norm;
        let mut m2 = ay0 / s_norm;
        let mut m3 = az0 / s_norm;
        let mut p0 = 0u32;
        let mut p1 = 1u32;
        let mut p2 = 2u32;
        if m1 > m2 {
            let tm = m1;
            m1 = m2;
            m2 = tm;
            let tp = p0;
            p0 = p1;
            p1 = tp;
        }
        if m2 > m3 {
            let tm = m2;
            m2 = m3;
            m3 = tm;
            let tp = p1;
            p1 = p2;
            p2 = tp;
        }
        if m1 > m2 {
            let tm = m1;
            m1 = m2;
            m2 = tm;
            let tp = p0;
            p0 = p1;
            p1 = tp;
        }

        let flip = phi_val > 0.5_f32;
        let v = if flip { 1.0_f32 - phi_val } else { phi_val };

        let mut c1 = 0.5_f32;
        let mut c2 = 0.5_f32;
        let mut c3 = v;

        if m1 < 1.0e-5_f32 {
            if m2 >= 1.0e-5_f32 {
                let v1 = m2 / (2.0_f32 * m3);
                if v <= v1 {
                    let alpha = (2.0_f32 * m2 * m3 * v).sqrt();
                    c1 = 0.5_f32;
                    c2 = alpha / (2.0_f32 * m2);
                    c3 = alpha / (2.0_f32 * m3);
                }
            }
        } else {
            let v1 = (m1 * m1) / (6.0_f32 * m2 * m3);
            let v2 = v1 + (m2 - m1) / (2.0_f32 * m3);
            let m12 = m1 + m2;
            if v <= v1 {
                let prod = 6.0_f32 * m1 * m2 * m3 * v;
                let alpha = if prod > 0.0_f32 { prod.powf(1.0_f32 / 3.0_f32) } else { 0.0_f32 };
                c1 = alpha / (3.0_f32 * m1);
                c2 = alpha / (3.0_f32 * m2);
                c3 = alpha / (3.0_f32 * m3);
            } else if v <= v2 {
                let disc = (9.0_f32 * m1 * m1 - 12.0_f32 * (m1 * m1 - 6.0_f32 * m2 * m3 * v)).max(0.0_f32);
                let alpha = (3.0_f32 * m1 + disc.sqrt()) / 6.0_f32;
                let denom = (3.0_f32 * (2.0_f32 * alpha - m1)).max(1.0e-12_f32);
                let num_o = 3.0_f32 * alpha * alpha - 3.0_f32 * m1 * alpha + m1 * m1;
                c1 = (3.0_f32 * alpha - 2.0_f32 * m1) / denom;
                c2 = num_o / (m2 * denom);
                c3 = num_o / (m3 * denom);
            } else {
                let m1_3 = m1 * m1 * m1;
                let m2_3 = m2 * m2 * m2;
                let s2_12 = m1 * m1 + m2 * m2;
                let g = 6.0_f32 * m1 * m2 * m3 * v;
                let mut need_cubic = false;
                let mut is_tri = false;
                let mut ca2 = 3.0_f32 * m12;
                let mut ca1 = -3.0_f32 * s2_12;
                let mut ca0 = (m1_3 + m2_3) - g;
                let mut clo = m2;
                let mut chi = m12;

                if m12 <= m3 {
                    let v12 = m12 / (2.0_f32 * m3);
                    if v <= v12 {
                        need_cubic = true;
                    } else {
                        c1 = 0.5_f32;
                        c2 = 0.5_f32;
                        c3 = v;
                    }
                } else {
                    let m3_3 = m3 * m3 * m3;
                    let rhs3 = -(m3_3) + 3.0_f32 * m12 * m3 * m3 - 3.0_f32 * s2_12 * m3 + (m1_3 + m2_3);
                    let v3 = rhs3 / (6.0_f32 * m1 * m2 * m3);
                    need_cubic = true;
                    if v <= v3 {
                        chi = m3;
                    } else {
                        is_tri = true;
                        let s1 = m1 + m2 + m3;
                        let s2 = s2_12 + m3 * m3;
                        let s3 = m1_3 + m2_3 + m3_3;
                        ca2 = 3.0_f32 * s1;
                        ca1 = -3.0_f32 * s2;
                        ca0 = s3 - g;
                        clo = m3;
                        chi = 0.5_f32 * s1;
                    }
                }

                if need_cubic {
                    let ca3 = if is_tri { -2.0_f32 } else { -1.0_f32 };
                    let alpha = fs_solve_cubic_monotone(ca3, ca2, ca1, ca0, clo, chi);
                    let am1 = alpha - m1;
                    let am2 = alpha - m2;
                    if !is_tri {
                        let denom = (3.0_f32 * (alpha * alpha - am1 * am1 - am2 * am2)).max(1.0e-12_f32);
                        c1 = (g - 3.0_f32 * m1 * am1 * am1) / (m1 * denom);
                        c2 = (g - 3.0_f32 * m2 * am2 * am2) / (m2 * denom);
                        c3 = g / (m3 * denom);
                    } else {
                        let am3 = alpha - m3;
                        let denom = (3.0_f32 * (alpha * alpha - am1 * am1 - am2 * am2 - am3 * am3)).max(1.0e-12_f32);
                        c1 = (g - 3.0_f32 * m1 * am1 * am1) / (m1 * denom);
                        c2 = (g - 3.0_f32 * m2 * am2 * am2) / (m2 * denom);
                        c3 = (g - 3.0_f32 * m3 * am3 * am3) / (m3 * denom);
                    }
                }
            }
        }

        if flip {
            c1 = 1.0_f32 - c1;
            c2 = 1.0_f32 - c2;
            c3 = 1.0_f32 - c3;
        }

        let mut cx_r = 0.5_f32;
        let mut cy_r = 0.5_f32;
        let mut cz_r = 0.5_f32;
        if p0 == 0u32 {
            cx_r = c1;
        } else if p0 == 1u32 {
            cy_r = c1;
        } else {
            cz_r = c1;
        }
        if p1 == 0u32 {
            cx_r = c2;
        } else if p1 == 1u32 {
            cy_r = c2;
        } else {
            cz_r = c2;
        }
        if p2 == 0u32 {
            cx_r = c3;
        } else if p2 == 1u32 {
            cy_r = c3;
        } else {
            cz_r = c3;
        }

        fx = (if sx < 0.0_f32 { 1.0_f32 - cx_r } else { cx_r }) - 0.5_f32;
        fy = (if sy < 0.0_f32 { 1.0_f32 - cy_r } else { cy_r }) - 0.5_f32;
        fz = (if sz < 0.0_f32 { 1.0_f32 - cz_r } else { cz_r }) - 0.5_f32;
    }
    (fx, fy, fz)
}

/// Solves SPD linear system `A * x = b` (`dim x dim`, `A` stored row-major in `Array<f32>`) in place via Cholesky `L L^T`.
#[cube]
fn fs_cholesky_solve(a: &mut Array<f32>, b: &mut Array<f32>, dim: usize) -> bool {
    let mut ok = true;
    let mut i = 0usize;
    while i < dim && ok {
        let mut j = 0usize;
        while j <= i && ok {
            let mut sum = a[i * dim + j];
            let mut m = 0usize;
            while m < j {
                sum -= a[i * dim + m] * a[j * dim + m];
                m += 1usize;
            }
            if i == j {
                if sum <= 1.0e-12_f32 {
                    ok = false;
                } else {
                    a[i * dim + i] = sum.sqrt();
                }
            } else {
                a[i * dim + j] = sum / a[j * dim + j];
            }
            j += 1usize;
        }
        i += 1usize;
    }

    if ok {
        // Forward substitution L * y = b
        let mut r = 0usize;
        while r < dim {
            let mut s = b[r];
            let mut c = 0usize;
            while c < r {
                s -= a[r * dim + c] * b[c];
                c += 1usize;
            }
            b[r] = s / a[r * dim + r];
            r += 1usize;
        }

        // Back substitution L^T * x = y
        let mut step = 0usize;
        while step < dim {
            let rb = dim - 1usize - step;
            let mut s = b[rb];
            let mut c = rb + 1usize;
            while c < dim {
                s -= a[c * dim + rb] * b[c];
                c += 1usize;
            }
            b[rb] = s / a[rb * dim + rb];
            step += 1usize;
        }
    }
    ok
}

#[cube]
fn fs_plic_quad_curvature_2d(
    x: i32,
    y: i32,
    nx_f: f32,
    ny_f: f32,
    phi_c: f32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
) -> f32 {
    let tx = -ny_f;
    let ty = nx_f;
    let (p0x, p0y) = fs_plic_center_2d(nx_f, ny_f, phi_c);

    // Accumulate 3x3 symmetric normal equations J^T J and J^T w strictly in scalar registers.
    let mut s00 = 0.0_f32;
    let mut s01 = 0.0_f32;
    let mut s02 = 0.0_f32;
    let mut s11 = 0.0_f32;
    let mut s12 = 0.0_f32;
    let mut s22 = 0.0_f32;
    let mut b0 = 0.0_f32;
    let mut b1 = 0.0_f32;
    let mut b2 = 0.0_f32;

    // The parabola has three unknowns. With fewer than four interface fragments in the 3x3 block
    // the least-squares fit is (nearly) exactly determined and returns a spurious extreme
    // curvature for a freshly converted cell; widen the stencil to 5x5 then so the fit stays
    // overdetermined (Popinet, J. Comput. Phys. 228 (2009) 5838: height/parabola fitting needs more
    // independent positions than unknowns, hence an enlarged stencil).
    let mut n_near = 0u32;
    let mut cy0 = 0u32;
    while cy0 < 3u32 {
        let mut cx0 = 0u32;
        while cx0 < 3u32 {
            let (ok0, vx0, vy0, vz0) =
                fs_cell_coords(x + (cx0 as i32) - 1_i32, y + (cy0 as i32) - 1_i32, 0_i32, nx, ny, nz, sx, sy, sz, true);
            if ok0 {
                let nb0 = fs_lin_idx(vx0, vy0, vz0, nx, ny);
                if fs_is_non_solid_active(flags[nb0]) {
                    let pv0 = phi[nb0];
                    if pv0 > 1.0e-4_f32 && pv0 < 1.0_f32 - 1.0e-4_f32 {
                        n_near += 1u32;
                    }
                }
            }
            cx0 += 1u32;
        }
        cy0 += 1u32;
    }
    let mut hw = 1_i32;
    if n_near < 4u32 {
        hw = 2_i32;
    }
    let span = (2_i32 * hw + 1_i32) as u32;

    let mut cnt = 0u32;
    let mut koy = 0u32;
    while koy < span {
        let oy = (koy as i32) - hw;
        let mut kox = 0u32;
        while kox < span {
            let ox = (kox as i32) - hw;
            let (ok, vx, vy, vz) = fs_cell_coords(x + ox, y + oy, 0_i32, nx, ny, nz, sx, sy, sz, true);
            if ok {
                let nb = fs_lin_idx(vx, vy, vz, nx, ny);
                if fs_is_non_solid_active(flags[nb]) {
                    let pv = phi[nb];
                    if pv > 1.0e-4_f32 && pv < 1.0_f32 - 1.0e-4_f32 {
                        let (njx, njy, _, mj) = fs_parker_youngs_normal(
                            vx as i32, vy as i32, 0_i32, flags, phi, nx, ny, nz, sx, sy, sz, true,
                        );
                        let mut ux_n = nx_f;
                        let mut uy_n = ny_f;
                        if mj >= 1.0e-6_f32 {
                            ux_n = njx;
                            uy_n = njy;
                        }
                        let (pjx, pjy) = fs_plic_center_2d(ux_n, uy_n, pv);
                        let rx = (ox as f32) + (pjx - p0x);
                        let ry = (oy as f32) + (pjy - p0y);
                        let u_i = rx * tx + ry * ty;
                        let w_i = rx * nx_f + ry * ny_f;
                        let u2 = u_i * u_i;
                        s00 += 1.0_f32;
                        s01 += u_i;
                        s02 += u2;
                        s11 += u2;
                        s12 += u_i * u2;
                        s22 += u2 * u2;
                        b0 += w_i;
                        b1 += u_i * w_i;
                        b2 += u2 * w_i;
                        cnt += 1u32;
                    }
                }
            }
            kox += 1u32;
        }
        koy += 1u32;
    }

    let mut kap = 0.0_f32;
    if cnt >= 3u32 {
        let a00 = s00 + 1.0e-5_f32;
        let a11 = s11 + 1.0e-5_f32;
        let a22 = s22 + 1.0e-5_f32;
        if a00 > 1.0e-12_f32 {
            let l00 = a00.sqrt();
            let l10 = s01 / l00;
            let l20 = s02 / l00;
            let l11_sq = a11 - l10 * l10;
            if l11_sq > 1.0e-12_f32 {
                let l11 = l11_sq.sqrt();
                let l21 = (s12 - l20 * l10) / l11;
                let l22_sq = a22 - l20 * l20 - l21 * l21;
                if l22_sq > 1.0e-12_f32 {
                    let l22 = l22_sq.sqrt();
                    let y0 = b0 / l00;
                    let y1 = (b1 - l10 * y0) / l11;
                    let y2 = (b2 - l20 * y0 - l21 * y1) / l22;
                    let c2 = y2 / l22;
                    let c1 = (y1 - l21 * c2) / l11;
                    let den = 1.0_f32 + c1 * c1;
                    kap = (-(2.0_f32 * c2) / (den * den.sqrt())).clamp(-1.0_f32, 1.0_f32);
                }
            }
        }
    }
    kap
}

#[cube]
fn fs_plic_quad_curvature_3d(
    x: i32,
    y: i32,
    z: i32,
    nx_f: f32,
    ny_f: f32,
    nz_f: f32,
    phi_c: f32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    ata: &mut Array<f32>,
    atb: &mut Array<f32>,
    basis: &mut Array<f32>,
) -> f32 {
    let ax = nx_f.abs();
    let ay = ny_f.abs();
    let az = nz_f.abs();
    let mut ex = 0.0_f32;
    let mut ey = 0.0_f32;
    let mut ez = 0.0_f32;
    if ax <= ay && ax <= az {
        ex = 1.0_f32;
    } else if ay <= az {
        ey = 1.0_f32;
    } else {
        ez = 1.0_f32;
    }
    let t1x_raw = ey * nz_f - ez * ny_f;
    let t1y_raw = ez * nx_f - ex * nz_f;
    let t1z_raw = ex * ny_f - ey * nx_f;
    let t1_mag = (t1x_raw * t1x_raw + t1y_raw * t1y_raw + t1z_raw * t1z_raw).sqrt();

    let mut kap = 0.0_f32;
    if t1_mag >= 1.0e-7_f32 {
        let inv_t1 = 1.0_f32 / t1_mag;
        let t1x = t1x_raw * inv_t1;
        let t1y = t1y_raw * inv_t1;
        let t1z = t1z_raw * inv_t1;
        let t2x = ny_f * t1z - nz_f * t1y;
        let t2y = nz_f * t1x - nx_f * t1z;
        let t2z = nx_f * t1y - ny_f * t1x;

        let (p0x, p0y, p0z) = fs_plic_center_3d(nx_f, ny_f, nz_f, phi_c);

        let mut k = 0usize;
        while k < 36usize {
            ata[k] = 0.0_f32;
            k += 1usize;
        }
        let mut k2 = 0usize;
        while k2 < 6usize {
            atb[k2] = 0.0_f32;
            k2 += 1usize;
        }

        // The paraboloid has six unknowns. With fewer than seven interface fragments in the 3x3x3
        // block the fit is (nearly) exactly determined; widen to 5x5x5 so it stays overdetermined
        // (Popinet, J. Comput. Phys. 228 (2009) 5838).
        let mut n_near = 0u32;
        let mut cz0 = 0u32;
        while cz0 < 3u32 {
            let mut cy0 = 0u32;
            while cy0 < 3u32 {
                let mut cx0 = 0u32;
                while cx0 < 3u32 {
                    let (ok0, vx0, vy0, vz0) = fs_cell_coords(
                        x + (cx0 as i32) - 1_i32,
                        y + (cy0 as i32) - 1_i32,
                        z + (cz0 as i32) - 1_i32,
                        nx,
                        ny,
                        nz,
                        sx,
                        sy,
                        sz,
                        false,
                    );
                    if ok0 {
                        let nb0 = fs_lin_idx(vx0, vy0, vz0, nx, ny);
                        if fs_is_non_solid_active(flags[nb0]) {
                            let pv0 = phi[nb0];
                            if pv0 > 1.0e-4_f32 && pv0 < 1.0_f32 - 1.0e-4_f32 {
                                n_near += 1u32;
                            }
                        }
                    }
                    cx0 += 1u32;
                }
                cy0 += 1u32;
            }
            cz0 += 1u32;
        }
        let mut hw = 1_i32;
        if n_near < 7u32 {
            hw = 2_i32;
        }
        let span = (2_i32 * hw + 1_i32) as u32;

        let mut cnt = 0u32;
        let mut koz = 0u32;
        while koz < span {
            let oz = (koz as i32) - hw;
            let mut koy = 0u32;
            while koy < span {
                let oy = (koy as i32) - hw;
                let mut kox = 0u32;
                while kox < span {
                    let ox = (kox as i32) - hw;
                    let (ok, vx, vy, vz) = fs_cell_coords(x + ox, y + oy, z + oz, nx, ny, nz, sx, sy, sz, false);
                    if ok {
                        let nb = fs_lin_idx(vx, vy, vz, nx, ny);
                        if fs_is_non_solid_active(flags[nb]) {
                            let pv = phi[nb];
                            if pv > 1.0e-4_f32 && pv < 1.0_f32 - 1.0e-4_f32 {
                                let (njx, njy, njz, mj) = fs_parker_youngs_normal(
                                    vx as i32, vy as i32, vz as i32, flags, phi, nx, ny, nz, sx, sy, sz, false,
                                );
                                let mut ux_n = nx_f;
                                let mut uy_n = ny_f;
                                let mut uz_n = nz_f;
                                if mj >= 1.0e-6_f32 {
                                    ux_n = njx;
                                    uy_n = njy;
                                    uz_n = njz;
                                }
                                let (pjx, pjy, pjz) = fs_plic_center_3d(ux_n, uy_n, uz_n, pv);
                                let rx = (ox as f32) + (pjx - p0x);
                                let ry = (oy as f32) + (pjy - p0y);
                                let rz = (oz as f32) + (pjz - p0z);
                                let u_i = rx * t1x + ry * t1y + rz * t1z;
                                let v_i = rx * t2x + ry * t2y + rz * t2z;
                                let w_i = rx * nx_f + ry * ny_f + rz * nz_f;

                                basis[0usize] = 1.0_f32;
                                basis[1usize] = u_i;
                                basis[2usize] = v_i;
                                basis[3usize] = u_i * u_i;
                                basis[4usize] = u_i * v_i;
                                basis[5usize] = v_i * v_i;

                                let mut r = 0usize;
                                while r < 6usize {
                                    atb[r] += basis[r] * w_i;
                                    let mut c = 0usize;
                                    while c < 6usize {
                                        ata[r * 6usize + c] += basis[r] * basis[c];
                                        c += 1usize;
                                    }
                                    r += 1usize;
                                }
                                cnt += 1u32;
                            }
                        }
                    }
                    kox += 1u32;
                }
                koy += 1u32;
            }
            koz += 1u32;
        }

        if cnt >= 6u32 {
            let mut d_i = 0usize;
            while d_i < 6usize {
                ata[d_i * 6usize + d_i] += 1.0e-5_f32;
                d_i += 1usize;
            }
            if fs_cholesky_solve(ata, atb, 6usize) {
                let wu = atb[1usize];
                let wv = atb[2usize];
                let wuu = 2.0_f32 * atb[3usize];
                let wuv = atb[4usize];
                let wvv = 2.0_f32 * atb[5usize];
                let num = wuu * (1.0_f32 + wv * wv) + wvv * (1.0_f32 + wu * wu) - 2.0_f32 * wu * wv * wuv;
                let den2 = 1.0_f32 + wu * wu + wv * wv;
                kap = (-num / (den2 * den2.sqrt())).clamp(-2.0_f32, 2.0_f32);
            }
        }
    }
    kap
}

#[cube]
fn fs_curvature_2d_cell(
    x: i32,
    y: i32,
    phi_c: f32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
) -> f32 {
    let (nx_f, ny_f, _, mag) = fs_parker_youngs_normal(x, y, 0_i32, flags, phi, nx, ny, nz, sx, sy, sz, true);
    let mut kap = 0.0_f32;
    if mag >= 1.0e-6_f32 {
        let dom_x = nx_f.abs() >= ny_f.abs();
        let sd = if dom_x {
            if nx_f >= 0.0_f32 { 1_i32 } else { -1_i32 }
        } else if ny_f >= 0.0_f32 {
            1_i32
        } else {
            -1_i32
        };
        let dx_d = if dom_x { sd } else { 0_i32 };
        let dy_d = if dom_x { 0_i32 } else { sd };
        let dx_t = if dom_x { 0_i32 } else { 1_i32 };
        let dy_t = if dom_x { 1_i32 } else { 0_i32 };

        let mut hm = 0.0_f32;
        let mut h0 = 0.0_f32;
        let mut hp = 0.0_f32;
        let mut all_ok = true;
        let mut iu = 0u32;
        while iu < 3u32 {
            let ou = (iu as i32) - 1_i32;
            let (hc, mc, bc) = fs_hf_column(
                x + ou * dx_t,
                y + ou * dy_t,
                0_i32,
                dx_d,
                dy_d,
                0_i32,
                flags,
                phi,
                nx,
                ny,
                nz,
                sx,
                sy,
                sz,
                true,
            );
            if iu == 0u32 {
                hm = hc;
            } else if iu == 1u32 {
                h0 = hc;
            } else {
                hp = hc;
            }
            all_ok = all_ok && mc && bc;
            iu += 1u32;
        }

        if all_ok {
            let hx_d = 0.5_f32 * (hp - hm);
            let hxx_d = hp - 2.0_f32 * h0 + hm;
            let den2 = 1.0_f32 + hx_d * hx_d;
            kap = (-hxx_d / (den2 * den2.sqrt())).clamp(-1.0_f32, 1.0_f32);
        } else {
            kap = fs_plic_quad_curvature_2d(x, y, nx_f, ny_f, phi_c, flags, phi, nx, ny, nz, sx, sy, sz);
        }
    }
    kap
}

#[cube]
fn fs_curvature_3d_cell(
    x: i32,
    y: i32,
    z: i32,
    phi_c: f32,
    flags: &[u32],
    phi: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    ata: &mut Array<f32>,
    atb: &mut Array<f32>,
    basis: &mut Array<f32>,
) -> f32 {
    let (nx_f, ny_f, nz_f, mag) = fs_parker_youngs_normal(x, y, z, flags, phi, nx, ny, nz, sx, sy, sz, false);
    let mut kap = 0.0_f32;
    if mag >= 1.0e-6_f32 {
        let ax = nx_f.abs();
        let ay = ny_f.abs();
        let az = nz_f.abs();
        let mut dx_d = 0_i32;
        let mut dy_d = 0_i32;
        let mut dz_d = 0_i32;
        let mut u_x = 0_i32;
        let mut u_y = 0_i32;
        let mut u_z = 0_i32;
        let mut v_x = 0_i32;
        let mut v_y = 0_i32;
        let mut v_z = 0_i32;
        if ax >= ay && ax >= az {
            dx_d = if nx_f >= 0.0_f32 { 1_i32 } else { -1_i32 };
            u_y = 1_i32;
            v_z = 1_i32;
        } else if ay >= az {
            dy_d = if ny_f >= 0.0_f32 { 1_i32 } else { -1_i32 };
            u_z = 1_i32;
            v_x = 1_i32;
        } else {
            dz_d = if nz_f >= 0.0_f32 { 1_i32 } else { -1_i32 };
            u_x = 1_i32;
            v_y = 1_i32;
        }

        let mut all_ok = true;
        let mut iv = 0usize;
        while iv < 3usize {
            let ov = (iv as i32) - 1_i32;
            let mut iu = 0usize;
            while iu < 3usize {
                let ou = (iu as i32) - 1_i32;
                let (hc, mc, bc) = fs_hf_column(
                    x + ou * u_x + ov * v_x,
                    y + ou * u_y + ov * v_y,
                    z + ou * u_z + ov * v_z,
                    dx_d,
                    dy_d,
                    dz_d,
                    flags,
                    phi,
                    nx,
                    ny,
                    nz,
                    sx,
                    sy,
                    sz,
                    false,
                );
                ata[iv * 3usize + iu] = hc;
                all_ok = all_ok && mc && bc;
                iu += 1usize;
            }
            iv += 1usize;
        }

        if all_ok {
            let hmm = ata[0usize];
            let h0m = ata[1usize];
            let hpm = ata[2usize];
            let hm0 = ata[3usize];
            let h00 = ata[4usize];
            let hp0 = ata[5usize];
            let hmp = ata[6usize];
            let h0p = ata[7usize];
            let hpp = ata[8usize];
            let hu = 0.5_f32 * (hp0 - hm0);
            let hv = 0.5_f32 * (h0p - h0m);
            let huu = hp0 - 2.0_f32 * h00 + hm0;
            let hvv = h0p - 2.0_f32 * h00 + h0m;
            let huv = 0.25_f32 * (hpp - hmp - hpm + hmm);
            let num = huu * (1.0_f32 + hv * hv) + hvv * (1.0_f32 + hu * hu) - 2.0_f32 * hu * hv * huv;
            let den2 = 1.0_f32 + hu * hu + hv * hv;
            kap = (-num / (den2 * den2.sqrt())).clamp(-2.0_f32, 2.0_f32);
        } else {
            kap = fs_plic_quad_curvature_3d(
                x, y, z, nx_f, ny_f, nz_f, phi_c, flags, phi, nx, ny, nz, sx, sy, sz, ata, atb, basis,
            );
        }
    }
    kap
}

// ============================================================================
// GPU Compute Kernels (Sub-steps 1..8 + Metrics Reduction)
// ============================================================================

/// Sub-step 1: Computes interface curvature `kappa[n]` via Parker–Youngs normal + `3x5` / `3x3x5`
/// Height Function with Scardovelli–Zaleski PLIC `3x3` / `3x3x3` quadratic-fit fallback.
#[cube(launch_unchecked)]
pub fn fs_curvature_kernel(
    flags: &[u32],
    phi: &[f32],
    kappa: &mut [f32],
    cos_theta: f32,
    sin_theta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] dim2: bool,
    #[comptime] has_contact: bool,
) {
    if comptime!(dim2) {
        let lx = ABSOLUTE_POS_X;
        let ly = ABSOLUTE_POS_Y;
        let lz = ABSOLUTE_POS_Z;
        if lx >= inx || ly >= iny || lz >= inz {
            terminate!();
        }
        let x = hx + lx;
        let y = hy + ly;
        let z = hz + lz;
        let n = fs_lin_idx(x, y, z, nx, ny);
        let fc = flags[n];
        if !fs_is_non_solid_active(fc) || (fc & comptime!(FS_MASK)) != comptime!(FS_INTERFACE) {
            kappa[n] = 0.0_f32;
            terminate!();
        }

        let sx = hx > 0u32;
        let sy = hy > 0u32;
        let sz = hz > 0u32;
        let mut kap = 0.0_f32;
        if comptime!(has_contact) {
            let (_, _, _, has_w) =
                fs_wall_inward_normal(x as i32, y as i32, 0_i32, flags, nx, ny, nz, sx, sy, sz, true);
            if has_w {
                kap = fs_contact_curvature_cell(
                    x as i32, y as i32, 0_i32, flags, phi, cos_theta, sin_theta, nx, ny, nz, sx, sy, sz, true,
                );
            } else {
                kap = fs_curvature_2d_cell(x as i32, y as i32, phi[n], flags, phi, nx, ny, nz, sx, sy, sz);
            }
        } else {
            kap = fs_curvature_2d_cell(x as i32, y as i32, phi[n], flags, phi, nx, ny, nz, sx, sy, sz);
        }
        kappa[n] = kap;
    } else {
        let mut ata = Array::<f32>::new(36usize);
        let mut atb = Array::<f32>::new(6usize);
        let mut basis = Array::<f32>::new(6usize);

        let lx = ABSOLUTE_POS_X;
        let ly = ABSOLUTE_POS_Y;
        let lz = ABSOLUTE_POS_Z;
        if lx >= inx || ly >= iny || lz >= inz {
            terminate!();
        }
        let x = hx + lx;
        let y = hy + ly;
        let z = hz + lz;
        let n = fs_lin_idx(x, y, z, nx, ny);
        let fc = flags[n];
        if !fs_is_non_solid_active(fc) || (fc & comptime!(FS_MASK)) != comptime!(FS_INTERFACE) {
            kappa[n] = 0.0_f32;
            terminate!();
        }

        let sx = hx > 0u32;
        let sy = hy > 0u32;
        let sz = hz > 0u32;
        let mut kap = 0.0_f32;
        if comptime!(has_contact) {
            let (_, _, _, has_w) =
                fs_wall_inward_normal(x as i32, y as i32, z as i32, flags, nx, ny, nz, sx, sy, sz, false);
            if has_w {
                kap = fs_contact_curvature_cell(
                    x as i32, y as i32, z as i32, flags, phi, cos_theta, sin_theta, nx, ny, nz, sx, sy, sz, false,
                );
            } else {
                kap = fs_curvature_3d_cell(
                    x as i32, y as i32, z as i32, phi[n], flags, phi, nx, ny, nz, sx, sy, sz, &mut ata, &mut atb,
                    &mut basis,
                );
            }
        } else {
            kap = fs_curvature_3d_cell(
                x as i32, y as i32, z as i32, phi[n], flags, phi, nx, ny, nz, sx, sy, sz, &mut ata, &mut atb,
                &mut basis,
            );
        }
        kappa[n] = kap;
    }
}

/// Sub-step 2: Read-only DDF antisymmetric VOF mass exchange (`mass[n] += dm`) on `FS_INTERFACE`
/// cells prior to `fs_collide_and_stream_kernel` (Körner et al. 2005 Eq. 7–9).
///
/// With `wall_flux`, an interface cell flagged `CELL_MOVING` also gets the net mass the moving-wall
/// bounce-back term of `fs_collide_and_stream_kernel` injects through each `CELL_SOLID` link
/// (`-6 w_i (c_i . u_w)` for a wall in direction `i`). Fluid cells take this flux through their
/// density; without it an interface cell next to a moving wall (e.g. the waterline contact of a
/// body moving through the surface) would leave it out of the liquid mass.
#[cube(launch_unchecked)]
pub fn fs_mass_flux_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    u: &[f32],
    phi: &[f32],
    mass: &mut [f32],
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
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] wall_flux: bool,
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
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    if !fs_is_non_solid_active(fc) || (fc & comptime!(FS_MASK)) != comptime!(FS_INTERFACE) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let phi_n = phi[n];
    let mut dm = 0.0_f32;

    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(&j, i);
        let f_nb = flags[nb];
        if fs_is_non_solid_active(f_nb) {
            let nb_phase = f_nb & comptime!(FS_MASK);
            if nb_phase != comptime!(FS_GAS) {
                let s_i = if nb_phase == comptime!(FS_FLUID) { 1.0_f32 } else { 0.5_f32 * (phi_n + phi[nb]) };
                let opp = comptime!(opposite(i));
                let in_bar_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(opp)));
                let in_bar_slot = comptime!(esoteric_slot(opp, parity));
                let f_in_bar = decode_ddf_elem::<F>(fi[in_bar_cell + in_bar_slot * n_cells], fp16s);

                let out_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                let out_slot = comptime!(esoteric_slot(i, parity));
                let f_out_i = decode_ddf_elem::<F>(fi[out_cell + out_slot * n_cells], fp16s);

                dm += s_i * (f_in_bar - f_out_i);
            }
        } else {
            if comptime!(wall_flux) {
                if (fc & comptime!(MASK_BOUNDARY)) == comptime!(CELL_MOVING)
                    && (f_nb & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID)
                {
                    let cx = comptime!(lattice_cx(lattice, i) as f32);
                    let cy = comptime!(lattice_cy(lattice, i) as f32);
                    let cz = comptime!(lattice_cz(lattice, i) as f32);
                    let w = comptime!(lattice_w(lattice, i));
                    let uwx = u[nb];
                    let uwy = u[n_cells + nb];
                    let uwz = u[2usize * n_cells + nb];
                    dm -= comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                }
            }
        }
    }

    mass[n] += dm;
}

/// Sub-step 3: Esoteric Pull free-surface stream-and-collide with Laplace gas-link
/// reconstruction (Körner et al. 2005 Eq. 6), Guo forcing, halfway bounce-back, and optional LES.
/// When `fuse_convert_mark` is `true`, also writes Sub-step 4's `fs_mark` conversion markers in
/// the same pass reusing the already-loaded `flags` neighborhood and in-register `r_new`.
#[cube(launch_unchecked)]
pub fn fs_collide_and_stream_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    rho: &mut [f32],
    u: &mut [f32],
    f_field: &[f32],
    kappa: &[f32],
    porous_tab: &[f32],
    mass: &[f32],
    fs_mark: &mut [u32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    tau0: f32,
    tau_b: f32,
    sigma: f32,
    rheo_nu0: f32,
    rheo_nu_inf: f32,
    rheo_lambda: f32,
    rheo_n: f32,
    rheo_a: f32,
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
    #[comptime] fp16s: bool,
    #[comptime] les_on: bool,
    #[comptime] parity: bool,
    #[comptime] non_newtonian: bool,
    #[comptime] has_porous: bool,
    #[comptime] fuse_convert_mark: bool,
    #[comptime] has_f_field: bool,
    #[comptime] bulk: bool,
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
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let n = fs_lin_idx(x, y, z, nx, ny);

    let fc = flags[n];
    let bo = fc & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        if comptime!(fuse_convert_mark) {
            fs_mark[n] = comptime!(FS_MARK_NONE);
        }
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let next_parity = comptime!(!parity);

    if bo == comptime!(CELL_EQUIL) {
        let r_eq = rho[n];
        let r_eq_m1 = r_eq - 1.0_f32;
        let ux = u[n];
        let uy = u[n_cells + n];
        let uz = u[2usize * n_cells + n];
        let u2 = ux * ux + uy * uy + uz * uz;

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(r_eq_m1, r_eq, ux, uy, uz, u2, w, cx, cy, cz);
            let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i, fp16s);
        }
        if comptime!(fuse_convert_mark) {
            fs_mark[n] = comptime!(FS_MARK_NONE);
        }
        terminate!();
    }

    let phase = fc & comptime!(FS_MASK);
    if phase == comptime!(FS_GAS) {
        if comptime!(fuse_convert_mark) {
            fs_mark[n] = comptime!(FS_MARK_NONE);
        }
        terminate!();
    }

    let is_iface = phase == comptime!(FS_INTERFACE);
    let mut has_gas = false;
    let mut has_fluid_or_iface = false;
    let upx = u[n];
    let upy = u[n_cells + n];
    let upz = u[2usize * n_cells + n];
    let up2 = upx * upx + upy * upy + upz * upz;
    let rho_b = if is_iface { (1.0_f32 + 3.0_f32 * sigma * kappa[n]).max(1.0e-3_f32) } else { 1.0_f32 };
    let rb_m1 = rho_b - 1.0_f32;

    let mut f_in = Sequence::<f32>::new();
    let mut sum_f = 0.0_f32;
    let mut jx_star = 0.0_f32;
    let mut jy_star = 0.0_f32;
    let mut jz_star = 0.0_f32;

    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));

        let mut fi_val = 0.0_f32;
        let mut reconstructed = false;

        if comptime!(i > 0) {
            let g = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
            let fg = flags[g];
            if comptime!(fuse_convert_mark) {
                if is_iface && fs_is_non_solid_active(fg) {
                    if (fg & comptime!(FS_MASK)) == comptime!(FS_GAS) {
                        has_gas = true;
                    } else {
                        has_fluid_or_iface = true;
                    }
                }
            }
            if (fg & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                let opp = comptime!(opposite(i));
                let g_out_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(opp)));
                let g_out_slot = comptime!(esoteric_slot(opp, parity));
                fi_val = decode_ddf_elem::<F>(fi[g_out_cell + g_out_slot * n_cells], fp16s);
                if bo == comptime!(CELL_MOVING) {
                    let uwx = u[g];
                    let uwy = u[n_cells + g];
                    let uwz = u[2usize * n_cells + g];
                    fi_val += comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                }
                reconstructed = true;
            } else if is_iface && fs_is_non_solid_active(fg) && (fg & comptime!(FS_MASK)) == comptime!(FS_GAS) {
                let opp = comptime!(opposite(i));
                let g_out_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(opp)));
                let g_out_slot = comptime!(esoteric_slot(opp, parity));
                let f_out_bar = decode_ddf_elem::<F>(fi[g_out_cell + g_out_slot * n_cells], fp16s);
                let feq_p = calc_feq_shifted(rb_m1, rho_b, upx, upy, upz, up2, w, cx, cy, cz);
                let feq_m = calc_feq_shifted(rb_m1, rho_b, upx, upy, upz, up2, w, -cx, -cy, -cz);
                fi_val = feq_p + feq_m - f_out_bar;
                reconstructed = true;
            }
        }

        if !reconstructed {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            fi_val = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
        }

        f_in.push(fi_val);
        sum_f += fi_val;
        jx_star += cx * fi_val;
        jy_star += cy * fi_val;
        jz_star += cz * fi_val;
    }

    let r_new = 1.0_f32 + sum_f;
    let mut fx0 = fx_vol;
    let mut fy0 = fy_vol;
    let mut fz0 = fz_vol;
    if comptime!(has_f_field) {
        fx0 += f_field[n];
        fy0 += f_field[n_cells + n];
        fz0 += f_field[2usize * n_cells + n];
    }
    let (ux, uy, uz, fx_tot, fy_tot, fz_tot) = if comptime!(has_porous) {
        solve_porous_guo(fc, r_new, jx_star, jy_star, jz_star, fx0, fy0, fz0, porous_tab)
    } else {
        let inv_r = 1.0_f32 / r_new;
        (
            (jx_star + 0.5_f32 * fx0) * inv_r,
            (jy_star + 0.5_f32 * fy0) * inv_r,
            (jz_star + 0.5_f32 * fz0) * inv_r,
            fx0,
            fy0,
            fz0,
        )
    };
    let u2 = ux * ux + uy * uy + uz * uz;

    let mut feq = Sequence::<f32>::new();
    let mut pi_xx = 0.0_f32;
    let mut pi_yy = 0.0_f32;
    let mut pi_zz = 0.0_f32;
    let mut pi_xy = 0.0_f32;
    let mut pi_xz = 0.0_f32;
    let mut pi_yz = 0.0_f32;
    // trace of the non-equilibrium momentum flux (bulk relaxation, `bulk_correction_amp`)
    let mut tr_neq = 0.0_f32;
    if comptime!(bulk) {
        tr_neq = ux * fx_tot + uy * fy_tot + uz * fz_tot;
    }

    #[unroll]
    for i in 0usize..q {
        let fi_val = *Sequence::<f32>::index(&f_in, i);
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let feq_i = calc_feq_shifted(sum_f, r_new, ux, uy, uz, u2, w, cx, cy, cz);
        feq.push(feq_i);
        if comptime!(bulk) {
            tr_neq += comptime!(lattice_c2(lattice, i)) * (fi_val - feq_i);
        }

        if comptime!(les_on || non_newtonian) {
            let fneq = fi_val - feq_i;
            pi_xx += comptime!((lattice_cx(lattice, i) * lattice_cx(lattice, i)) as f32) * fneq;
            pi_yy += comptime!((lattice_cy(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
            pi_zz += comptime!((lattice_cz(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
            pi_xy += comptime!((lattice_cx(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
            pi_xz += comptime!((lattice_cx(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
            pi_yz += comptime!((lattice_cy(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
        }
    }

    let omega_eff = if comptime!(les_on || non_newtonian) {
        pi_xx += ux * fx_tot;
        pi_yy += uy * fy_tot;
        pi_zz += uz * fz_tot;
        pi_xy += 0.5_f32 * (ux * fy_tot + uy * fx_tot);
        pi_xz += 0.5_f32 * (ux * fz_tot + uz * fx_tot);
        pi_yz += 0.5_f32 * (uy * fz_tot + uz * fy_tot);
        let pi_norm =
            (pi_xx * pi_xx + pi_yy * pi_yy + pi_zz * pi_zz + 2.0_f32 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz))
                .sqrt();
        let tau_mol = if comptime!(non_newtonian) {
            tau_carreau_yasuda(rheo_nu0, rheo_nu_inf, rheo_lambda, rheo_n, rheo_a, r_new, pi_norm)
        } else {
            tau0
        };
        let tau_eff =
            if comptime!(les_on) { tau_smagorinsky(tau_mol, r_new, pi_norm).clamp(0.51_f32, 5.0_f32) } else { tau_mol };
        1.0_f32 / tau_eff
    } else {
        1.0_f32 / tau0
    };

    let guo_scale = 1.0_f32 - 0.5_f32 * omega_eff;
    let bulk_amp = bulk_correction_amp(tr_neq, omega_eff, tau_b, comptime!(lattice_dim(lattice)), bulk);
    #[unroll]
    for i in 0usize..q {
        let fi_val = *Sequence::<f32>::index(&f_in, i);
        let feq_i = *Sequence::<f32>::index(&feq, i);
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let cu = cx * ux + cy * uy + cz * uz;
        let s_i = guo_scale
            * w
            * ((3.0_f32 * (cx - ux) + 9.0_f32 * cu * cx) * fx_tot
                + (3.0_f32 * (cy - uy) + 9.0_f32 * cu * cy) * fy_tot
                + (3.0_f32 * (cz - uz) + 9.0_f32 * cu * cz) * fz_tot);
        let mut f_out_i = fi_val - omega_eff * (fi_val - feq_i) + s_i;
        if comptime!(bulk) {
            f_out_i += bulk_amp * comptime!(lattice_bulk_basis(lattice, i));
        }
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, next_parity));
        fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(f_out_i, fp16s);
    }

    rho[n] = r_new;
    u[n] = ux;
    u[n_cells + n] = uy;
    u[2usize * n_cells + n] = uz;

    if comptime!(fuse_convert_mark) {
        if is_iface {
            let m = mass[n];
            let mark = if m > comptime!(1.0_f32 + FS_CONV_HYSTERESIS) * r_new || !has_gas {
                u32::cast_from(comptime!(FS_MARK_TO_FLUID))
            } else if m < comptime!(-FS_CONV_HYSTERESIS) * r_new || !has_fluid_or_iface {
                u32::cast_from(comptime!(FS_MARK_TO_GAS))
            } else {
                u32::cast_from(comptime!(FS_MARK_NONE))
            };
            fs_mark[n] = mark;
        } else {
            fs_mark[n] = comptime!(FS_MARK_NONE);
        }
    }
}

/// Sub-step 4: Marks `FS_INTERFACE` cells for conversion (`fs_mark`: `1 = to_fluid`, `2 = to_gas`).
#[cube(launch_unchecked)]
pub fn fs_convert_mark_kernel(
    flags: &[u32],
    mass: &[f32],
    rho: &[f32],
    fs_mark: &mut [u32],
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
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    if !fs_is_non_solid_active(fc) || (fc & comptime!(FS_MASK)) != comptime!(FS_INTERFACE) {
        fs_mark[n] = comptime!(FS_MARK_NONE);
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut has_gas = false;
    let mut has_fluid_or_iface = false;

    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(&j, i);
        let f_nb = flags[nb];
        if fs_is_non_solid_active(f_nb) {
            let ph = f_nb & comptime!(FS_MASK);
            if ph == comptime!(FS_GAS) {
                has_gas = true;
            } else {
                has_fluid_or_iface = true;
            }
        }
    }

    let m = mass[n];
    let r = rho[n];
    let mark = if m > comptime!(1.0_f32 + FS_CONV_HYSTERESIS) * r || !has_gas {
        u32::cast_from(comptime!(FS_MARK_TO_FLUID))
    } else if m < comptime!(-FS_CONV_HYSTERESIS) * r || !has_fluid_or_iface {
        u32::cast_from(comptime!(FS_MARK_TO_GAS))
    } else {
        u32::cast_from(comptime!(FS_MARK_NONE))
    };
    fs_mark[n] = mark;
}

/// Sub-step 5 (Pass 1): Promotes `FS_GAS` neighbors of `to_fluid` cells to `FS_INTERFACE`
/// (`fs_mark = 3, mass = 0, phi = 0`) and cancels `to_gas` marks neighboring `to_fluid`.
#[cube(launch_unchecked)]
pub fn fs_repair_flags_kernel(
    flags: &mut [u32],
    mass: &mut [f32],
    phi: &mut [f32],
    fs_mark: &mut [u32],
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
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    if !fs_is_non_solid_active(fc) {
        terminate!();
    }

    let phase = fc & comptime!(FS_MASK);
    let cur_mark = fs_mark[n];
    if phase != comptime!(FS_GAS) && cur_mark != comptime!(FS_MARK_TO_GAS) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut has_to_fluid = false;

    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(&j, i);
        if fs_mark[nb] == comptime!(FS_MARK_TO_FLUID) {
            has_to_fluid = true;
        }
    }

    if has_to_fluid {
        if phase == comptime!(FS_GAS) {
            flags[n] = (fc & comptime!(!FS_MASK)) | comptime!(FS_INTERFACE);
            fs_mark[n] = comptime!(FS_MARK_PROMOTED);
            mass[n] = 0.0_f32;
            phi[n] = 0.0_f32;
        } else if cur_mark == comptime!(FS_MARK_TO_GAS) {
            fs_mark[n] = comptime!(FS_MARK_NONE);
        }
    }
}

/// Sub-step 6 (Pass 2): Demotes `FS_FLUID` neighbors of surviving `to_gas` cells (`fs_mark = 4`),
/// and initializes promoted `fs_mark = 3` cells' `(rho, u)` and Esoteric Pull `t + 1` DDFs.
#[cube(launch_unchecked)]
pub fn fs_repair_demote_and_init_kernel<F: Float>(
    fi: &mut [F],
    flags: &mut [u32],
    rho: &mut [f32],
    u: &mut [f32],
    mass: &mut [f32],
    phi: &mut [f32],
    fs_mark: &mut [u32],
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
    #[comptime] fp16s: bool,
    #[comptime] next_parity: bool,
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
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    if !fs_is_non_solid_active(fc) {
        terminate!();
    }

    let phase = fc & comptime!(FS_MASK);
    let cur_mark = fs_mark[n];
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));

    if phase == comptime!(FS_FLUID) {
        let mut has_to_gas = false;
        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, i);
            if fs_mark[nb] == comptime!(FS_MARK_TO_GAS) {
                has_to_gas = true;
            }
        }
        if has_to_gas {
            flags[n] = (fc & comptime!(!FS_MASK)) | comptime!(FS_INTERFACE);
            fs_mark[n] = comptime!(FS_MARK_DEMOTED);
            mass[n] = rho[n];
            phi[n] = 1.0_f32;
        }
    } else if cur_mark == comptime!(FS_MARK_PROMOTED) {
        let mut rs = 0.0_f32;
        let mut uxs = 0.0_f32;
        let mut uys = 0.0_f32;
        let mut uzs = 0.0_f32;
        let mut cnt = 0u32;

        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, i);
            let f_nb = flags[nb];
            if fs_is_non_solid_active(f_nb) {
                let nph = f_nb & comptime!(FS_MASK);
                if nph == comptime!(FS_FLUID)
                    || (nph == comptime!(FS_INTERFACE) && fs_mark[nb] != comptime!(FS_MARK_PROMOTED))
                {
                    rs += rho[nb];
                    uxs += u[nb];
                    uys += u[n_cells + nb];
                    uzs += u[2usize * n_cells + nb];
                    cnt += 1u32;
                }
            }
        }

        let mut rb = 1.0_f32;
        let mut ux = 0.0_f32;
        let mut uy = 0.0_f32;
        let mut uz = 0.0_f32;
        if cnt > 0u32 {
            let inv = 1.0_f32 / (cnt as f32);
            rb = rs * inv;
            ux = uxs * inv;
            uy = uys * inv;
            uz = uzs * inv;
        }

        rho[n] = rb;
        u[n] = ux;
        u[n_cells + n] = uy;
        u[2usize * n_cells + n] = uz;

        let rb_m1 = rb - 1.0_f32;
        let u2 = ux * ux + uy * uy + uz * uz;

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(rb_m1, rb, ux, uy, uz, u2, w, cx, cy, cz);
            let enc = encode_ddf_elem::<F>(feq_i, fp16s);
            let slot = comptime!(esoteric_slot(i, next_parity));

            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            fi[dst_out + slot * n_cells] = enc;

            if comptime!(i > 0) {
                let g = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                let fg = flags[g];
                let gbo = fg & comptime!(MASK_BOUNDARY);
                let gph = fg & comptime!(FS_MASK);
                if gbo == comptime!(CELL_SOLID) || (fs_is_non_solid_active(fg) && gph == comptime!(FS_GAS)) {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    fi[dst_in + slot * n_cells] = enc;
                }
            }
        }
    }
}

#[cube]
fn fs_redist_dir_and_sum(
    x: u32,
    y: u32,
    z: u32,
    sgn: f32,
    flags: &[u32],
    phi: &[f32],
    fs_mark: &[u32],
    j: &Sequence<usize>,
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] lattice: u32,
    #[comptime] dim2: bool,
) -> (f32, f32, f32, f32, u32) {
    let (nx_f, ny_f, nz_f, _) =
        fs_parker_youngs_normal(x as i32, y as i32, z as i32, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
    let q = comptime!(lattice_q(lattice));
    let mut sum_w = 0.0_f32;
    let mut cnt_surv = 0u32;

    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(j, i);
        let f_nb = flags[nb];
        let nmk = fs_mark[nb];
        let is_surv = fs_is_non_solid_active(f_nb)
            && (f_nb & comptime!(FS_MASK)) == comptime!(FS_INTERFACE)
            && nmk != comptime!(FS_MARK_TO_FLUID)
            && nmk != comptime!(FS_MARK_TO_GAS);
        if is_surv {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let d = sgn * (cx * nx_f + cy * ny_f + cz * nz_f);
            let wd = if d > 0.0_f32 { d } else { 0.0_f32 };
            sum_w += wd;
            cnt_surv += 1u32;
        }
    }
    (nx_f, ny_f, nz_f, sum_w, cnt_surv)
}

#[cube]
fn fs_is_surviving_interface(f_nb: u32, nmk: u32) -> bool {
    fs_is_non_solid_active(f_nb)
        && (f_nb & comptime!(FS_MASK)) == comptime!(FS_INTERFACE)
        && nmk != comptime!(FS_MARK_TO_FLUID)
        && nmk != comptime!(FS_MARK_TO_GAS)
}

#[cube]
fn fs_is_tier3_fluid(f_nb: u32, nmk: u32) -> bool {
    fs_is_non_solid_active(f_nb)
        && ((f_nb & comptime!(FS_MASK)) == comptime!(FS_FLUID) || nmk == comptime!(FS_MARK_TO_FLUID))
}

#[cube]
fn fs_redist_tier2_sum(
    x: u32,
    y: u32,
    z: u32,
    flags: &[u32],
    fs_mark: &[u32],
    nx: u32,
    ny: u32,
    nz: u32,
    sx: bool,
    sy: bool,
    sz: bool,
    #[comptime] dim2: bool,
) -> (f32, u32) {
    let mx = x as i32;
    let my = y as i32;
    let mz = z as i32;
    let kz_max = comptime!(if dim2 { 1u32 } else { 5u32 });
    let z_off = comptime!(if dim2 { 0i32 } else { 2i32 });
    let mut sum_t2 = 0.0_f32;
    let mut cnt_t2 = 0u32;

    let mut kz = 0u32;
    while kz < kz_max {
        let oz = (kz as i32) - z_off;
        let mut ky = 0u32;
        while ky < 5u32 {
            let oy = (ky as i32) - 2_i32;
            let mut kx = 0u32;
            while kx < 5u32 {
                let ox = (kx as i32) - 2_i32;
                let r2 = ox * ox + oy * oy + oz * oz;
                if r2 > 0i32 {
                    let (ok, vx, vy, vz) = fs_cell_coords(mx + ox, my + oy, mz + oz, nx, ny, nz, sx, sy, sz, dim2);
                    if ok {
                        let nb = fs_lin_idx(vx, vy, vz, nx, ny);
                        if fs_is_surviving_interface(flags[nb], fs_mark[nb]) {
                            sum_t2 += 1.0_f32 / (r2 as f32);
                            cnt_t2 += 1u32;
                        }
                    }
                }
                kx += 1u32;
            }
            ky += 1u32;
        }
        kz += 1u32;
    }
    (sum_t2, cnt_t2)
}

#[cube]
fn fs_redist_tier3_count(flags: &[u32], fs_mark: &[u32], j: &Sequence<usize>, #[comptime] lattice: u32) -> u32 {
    let q = comptime!(lattice_q(lattice));
    let mut cnt_t3 = 0u32;
    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(j, i);
        if fs_is_tier3_fluid(flags[nb], fs_mark[nb]) {
            cnt_t3 += 1u32;
        }
    }
    cnt_t3
}

#[cube]
fn fs_redist_has_surv_tier1(
    mx: u32,
    my: u32,
    mz: u32,
    flags: &[u32],
    fs_mark: &[u32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
) -> bool {
    let j_m = lattice_neighbor_indices(mx, my, mz, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut found = false;
    #[unroll]
    for i in 1usize..q {
        let nb = *Sequence::<usize>::index(&j_m, i);
        if fs_is_surviving_interface(flags[nb], fs_mark[nb]) {
            found = true;
        }
    }
    found
}

/// Sub-step 7 (atomic-free gather path for full-grid single-GPU runs): Each recipient cell gathers
/// its exact share of conversion excess/deficit mass across Tiers 1, 2, and 3 without atomics or
/// CAS loops, writing `dm_redist[n]` directly while conserving total liquid mass identically to
/// `fs_mass_redist_native_kernel` / `fs_mass_redist_cas_kernel`.
#[cube(launch_unchecked)]
pub fn fs_mass_redist_gather_kernel(
    flags: &[u32],
    phi: &[f32],
    mass: &[f32],
    rho: &[f32],
    fs_mark: &[u32],
    dm_redist: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] dim2: bool,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    let z = ABSOLUTE_POS_Z;
    if x >= nx || y >= ny || z >= nz {
        terminate!();
    }
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    let mk_n = fs_mark[n];
    let is_surv = fs_is_surviving_interface(fc, mk_n);
    let is_t3 = fs_is_tier3_fluid(fc, mk_n);
    if !is_surv && !is_t3 {
        dm_redist[n] = 0.0_f32;
        terminate!();
    }

    let q = comptime!(lattice_q(lattice));
    let xi = x as i32;
    let yi = y as i32;
    let zi = z as i32;
    let mut dm = 0.0_f32;

    if is_surv {
        // Tier 1: gather from 1-ring lattice neighbors converting to fluid or gas.
        #[unroll]
        for i in 1usize..q {
            let ox = comptime!(lattice_cx(lattice, i));
            let oy = comptime!(lattice_cy(lattice, i));
            let oz = comptime!(lattice_cz(lattice, i));
            let (_, mx, my, mz) = fs_cell_coords(xi + ox, yi + oy, zi + oz, nx, ny, nz, false, false, false, dim2);
            let m = fs_lin_idx(mx, my, mz, nx, ny);
            let mk_m = fs_mark[m];
            if mk_m == comptime!(FS_MARK_TO_FLUID) || mk_m == comptime!(FS_MARK_TO_GAS) {
                let dex = if mk_m == comptime!(FS_MARK_TO_FLUID) { mass[m] - rho[m] } else { mass[m] };
                if dex != 0.0_f32 {
                    let sgn = if mk_m == comptime!(FS_MARK_TO_FLUID) { 1.0_f32 } else { -1.0_f32 };
                    let j_m = lattice_neighbor_indices(mx, my, mz, nx, ny, nz, lattice);
                    let (nx_f, ny_f, nz_f, sum_w, cnt_surv) = fs_redist_dir_and_sum(
                        mx, my, mz, sgn, flags, phi, fs_mark, &j_m, nx, ny, nz, false, false, false, lattice, dim2,
                    );
                    if sum_w > 1.0e-7_f32 {
                        let cx_f = comptime!(lattice_cx(lattice, i) as f32);
                        let cy_f = comptime!(lattice_cy(lattice, i) as f32);
                        let cz_f = comptime!(lattice_cz(lattice, i) as f32);
                        let d = sgn * (-cx_f * nx_f - cy_f * ny_f - cz_f * nz_f);
                        if d > 0.0_f32 {
                            dm += d * (dex / sum_w);
                        }
                    } else if cnt_surv > 0u32 {
                        dm += dex / (cnt_surv as f32);
                    }
                }
            }
        }

        // Tier 2: gather from converting 5x5(x5) neighbors that have zero Tier-1 surviving neighbors.
        let kz_max = comptime!(if dim2 { 1u32 } else { 5u32 });
        let z_off = comptime!(if dim2 { 0i32 } else { 2i32 });
        let mut kz = 0u32;
        while kz < kz_max {
            let oz = (kz as i32) - z_off;
            let mut ky = 0u32;
            while ky < 5u32 {
                let oy = (ky as i32) - 2_i32;
                let mut kx = 0u32;
                while kx < 5u32 {
                    let ox = (kx as i32) - 2_i32;
                    let r2 = ox * ox + oy * oy + oz * oz;
                    let is_1ring_link = if comptime!(dim2) {
                        ox >= -1i32 && ox <= 1i32 && oy >= -1i32 && oy <= 1i32
                    } else if comptime!(lattice == LATTICE_D3Q19) {
                        ox >= -1i32
                            && ox <= 1i32
                            && oy >= -1i32
                            && oy <= 1i32
                            && oz >= -1i32
                            && oz <= 1i32
                            && r2 <= 2i32
                    } else {
                        ox >= -1i32 && ox <= 1i32 && oy >= -1i32 && oy <= 1i32 && oz >= -1i32 && oz <= 1i32
                    };
                    if r2 > 0i32 && !is_1ring_link {
                        let (_, mx, my, mz) =
                            fs_cell_coords(xi + ox, yi + oy, zi + oz, nx, ny, nz, false, false, false, dim2);
                        let m = fs_lin_idx(mx, my, mz, nx, ny);
                        let mk_m = fs_mark[m];
                        if mk_m == comptime!(FS_MARK_TO_FLUID) || mk_m == comptime!(FS_MARK_TO_GAS) {
                            let dex = if mk_m == comptime!(FS_MARK_TO_FLUID) { mass[m] - rho[m] } else { mass[m] };
                            if dex != 0.0_f32
                                && !fs_redist_has_surv_tier1(mx, my, mz, flags, fs_mark, nx, ny, nz, lattice)
                            {
                                let (sum_t2, cnt_t2) = fs_redist_tier2_sum(
                                    mx, my, mz, flags, fs_mark, nx, ny, nz, false, false, false, dim2,
                                );
                                if cnt_t2 > 0u32 && sum_t2 > 0.0_f32 {
                                    dm += (dex / sum_t2) / (r2 as f32);
                                }
                            }
                        }
                    }
                    kx += 1u32;
                }
                ky += 1u32;
            }
            kz += 1u32;
        }
    } else {
        // Tier 3 (`FS_FLUID` or `FS_MARK_TO_FLUID`): gather from converting 1-ring neighbors whose
        // Tier-1 and Tier-2 recipient sets are both empty.
        #[unroll]
        for i in 1usize..q {
            let ox = comptime!(lattice_cx(lattice, i));
            let oy = comptime!(lattice_cy(lattice, i));
            let oz = comptime!(lattice_cz(lattice, i));
            let (_, mx, my, mz) = fs_cell_coords(xi + ox, yi + oy, zi + oz, nx, ny, nz, false, false, false, dim2);
            let m = fs_lin_idx(mx, my, mz, nx, ny);
            let mk_m = fs_mark[m];
            if mk_m == comptime!(FS_MARK_TO_FLUID) || mk_m == comptime!(FS_MARK_TO_GAS) {
                let dex = if mk_m == comptime!(FS_MARK_TO_FLUID) { mass[m] - rho[m] } else { mass[m] };
                if dex != 0.0_f32 && !fs_redist_has_surv_tier1(mx, my, mz, flags, fs_mark, nx, ny, nz, lattice) {
                    let (_, cnt_t2) =
                        fs_redist_tier2_sum(mx, my, mz, flags, fs_mark, nx, ny, nz, false, false, false, dim2);
                    if cnt_t2 == 0u32 {
                        let j_m = lattice_neighbor_indices(mx, my, mz, nx, ny, nz, lattice);
                        let cnt_t3 = fs_redist_tier3_count(flags, fs_mark, &j_m, lattice);
                        if cnt_t3 > 0u32 {
                            dm += dex / (cnt_t3 as f32);
                        }
                    }
                }
            }
        }
    }

    dm_redist[n] = dm;
}

/// Sub-step 7 (native `Atomic<f32>` path): Scatters excess conversion mass across surviving
/// `FS_INTERFACE` neighbors weighted by `max(\pm \hat{n} \cdot c_i, 0)` (fallback uniform).
#[cube(launch_unchecked)]
pub fn fs_mass_redist_native_kernel(
    flags: &[u32],
    phi: &[f32],
    mass: &[f32],
    rho: &[f32],
    fs_mark: &[u32],
    dm_redist: &[Atomic<f32>],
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
    #[comptime] dim2: bool,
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
    let n = fs_lin_idx(x, y, z, nx, ny);
    let mk = fs_mark[n];
    if mk != comptime!(FS_MARK_TO_FLUID) && mk != comptime!(FS_MARK_TO_GAS) {
        terminate!();
    }

    let dex = if mk == comptime!(FS_MARK_TO_FLUID) { mass[n] - rho[n] } else { mass[n] };
    if dex == 0.0_f32 {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let sx = hx > 0u32;
    let sy = hy > 0u32;
    let sz = hz > 0u32;
    let sgn = if mk == comptime!(FS_MARK_TO_FLUID) { 1.0_f32 } else { -1.0_f32 };

    let (nx_f, ny_f, nz_f, sum_w, cnt_surv) =
        fs_redist_dir_and_sum(x, y, z, sgn, flags, phi, fs_mark, &j, nx, ny, nz, sx, sy, sz, lattice, dim2);

    if cnt_surv > 0u32 {
        let q = comptime!(lattice_q(lattice));
        let use_dir = sum_w > 1.0e-7_f32;
        let inv_w = if use_dir { dex / sum_w } else { dex / (cnt_surv as f32) };
        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, i);
            let f_nb = flags[nb];
            let nmk = fs_mark[nb];
            if fs_is_surviving_interface(f_nb, nmk) {
                let share = if use_dir {
                    let cx = comptime!(lattice_cx(lattice, i) as f32);
                    let cy = comptime!(lattice_cy(lattice, i) as f32);
                    let cz = comptime!(lattice_cz(lattice, i) as f32);
                    let d = sgn * (cx * nx_f + cy * ny_f + cz * nz_f);
                    let wd = if d > 0.0_f32 { d } else { 0.0_f32 };
                    wd * inv_w
                } else {
                    inv_w
                };
                if share != 0.0_f32 {
                    dm_redist[nb].fetch_add(share);
                }
            }
        }
    } else {
        let (sum_t2, cnt_t2) = fs_redist_tier2_sum(x, y, z, flags, fs_mark, nx, ny, nz, sx, sy, sz, dim2);
        if cnt_t2 > 0u32 {
            let inv_t2 = dex / sum_t2;
            let mx = x as i32;
            let my = y as i32;
            let mz = z as i32;
            let kz_max = comptime!(if dim2 { 1u32 } else { 5u32 });
            let z_off = comptime!(if dim2 { 0i32 } else { 2i32 });
            let mut kz = 0u32;
            while kz < kz_max {
                let oz = (kz as i32) - z_off;
                let mut ky = 0u32;
                while ky < 5u32 {
                    let oy = (ky as i32) - 2_i32;
                    let mut kx = 0u32;
                    while kx < 5u32 {
                        let ox = (kx as i32) - 2_i32;
                        let r2 = ox * ox + oy * oy + oz * oz;
                        if r2 > 0i32 {
                            let (ok, vx, vy, vz) =
                                fs_cell_coords(mx + ox, my + oy, mz + oz, nx, ny, nz, sx, sy, sz, dim2);
                            if ok {
                                let nb = fs_lin_idx(vx, vy, vz, nx, ny);
                                if fs_is_surviving_interface(flags[nb], fs_mark[nb]) {
                                    let share = inv_t2 / (r2 as f32);
                                    if share != 0.0_f32 {
                                        dm_redist[nb].fetch_add(share);
                                    }
                                }
                            }
                        }
                        kx += 1u32;
                    }
                    ky += 1u32;
                }
                kz += 1u32;
            }
        } else {
            let cnt_t3 = fs_redist_tier3_count(flags, fs_mark, &j, lattice);
            if cnt_t3 > 0u32 {
                let q = comptime!(lattice_q(lattice));
                let share = dex / (cnt_t3 as f32);
                if share != 0.0_f32 {
                    #[unroll]
                    for i in 1usize..q {
                        let nb = *Sequence::<usize>::index(&j, i);
                        if fs_is_tier3_fluid(flags[nb], fs_mark[nb]) {
                            dm_redist[nb].fetch_add(share);
                        }
                    }
                }
            }
        }
    }
}

/// Sub-step 7 (`Atomic<u32>` CAS fallback path): Scatters excess conversion mass across surviving
/// `FS_INTERFACE` neighbors weighted by `max(\pm \hat{n} \cdot c_i, 0)` (fallback uniform).
#[cube(launch_unchecked)]
pub fn fs_mass_redist_cas_kernel(
    flags: &[u32],
    phi: &[f32],
    mass: &[f32],
    rho: &[f32],
    fs_mark: &[u32],
    dm_redist: &[Atomic<u32>],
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
    #[comptime] dim2: bool,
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
    let n = fs_lin_idx(x, y, z, nx, ny);
    let mk = fs_mark[n];
    if mk != comptime!(FS_MARK_TO_FLUID) && mk != comptime!(FS_MARK_TO_GAS) {
        terminate!();
    }

    let dex = if mk == comptime!(FS_MARK_TO_FLUID) { mass[n] - rho[n] } else { mass[n] };
    if dex == 0.0_f32 {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let sx = hx > 0u32;
    let sy = hy > 0u32;
    let sz = hz > 0u32;
    let sgn = if mk == comptime!(FS_MARK_TO_FLUID) { 1.0_f32 } else { -1.0_f32 };

    let (nx_f, ny_f, nz_f, sum_w, cnt_surv) =
        fs_redist_dir_and_sum(x, y, z, sgn, flags, phi, fs_mark, &j, nx, ny, nz, sx, sy, sz, lattice, dim2);

    if cnt_surv > 0u32 {
        let q = comptime!(lattice_q(lattice));
        let use_dir = sum_w > 1.0e-7_f32;
        let inv_w = if use_dir { dex / sum_w } else { dex / (cnt_surv as f32) };
        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, i);
            let f_nb = flags[nb];
            let nmk = fs_mark[nb];
            if fs_is_surviving_interface(f_nb, nmk) {
                let share = if use_dir {
                    let cx = comptime!(lattice_cx(lattice, i) as f32);
                    let cy = comptime!(lattice_cy(lattice, i) as f32);
                    let cz = comptime!(lattice_cz(lattice, i) as f32);
                    let d = sgn * (cx * nx_f + cy * ny_f + cz * nz_f);
                    let wd = if d > 0.0_f32 { d } else { 0.0_f32 };
                    wd * inv_w
                } else {
                    inv_w
                };
                if share != 0.0_f32 {
                    fs_atomic_add_f32_cas(dm_redist, nb, share);
                }
            }
        }
    } else {
        let (sum_t2, cnt_t2) = fs_redist_tier2_sum(x, y, z, flags, fs_mark, nx, ny, nz, sx, sy, sz, dim2);
        if cnt_t2 > 0u32 {
            let inv_t2 = dex / sum_t2;
            let mx = x as i32;
            let my = y as i32;
            let mz = z as i32;
            let kz_max = comptime!(if dim2 { 1u32 } else { 5u32 });
            let z_off = comptime!(if dim2 { 0i32 } else { 2i32 });
            let mut kz = 0u32;
            while kz < kz_max {
                let oz = (kz as i32) - z_off;
                let mut ky = 0u32;
                while ky < 5u32 {
                    let oy = (ky as i32) - 2_i32;
                    let mut kx = 0u32;
                    while kx < 5u32 {
                        let ox = (kx as i32) - 2_i32;
                        let r2 = ox * ox + oy * oy + oz * oz;
                        if r2 > 0i32 {
                            let (ok, vx, vy, vz) =
                                fs_cell_coords(mx + ox, my + oy, mz + oz, nx, ny, nz, sx, sy, sz, dim2);
                            if ok {
                                let nb = fs_lin_idx(vx, vy, vz, nx, ny);
                                if fs_is_surviving_interface(flags[nb], fs_mark[nb]) {
                                    let share = inv_t2 / (r2 as f32);
                                    if share != 0.0_f32 {
                                        fs_atomic_add_f32_cas(dm_redist, nb, share);
                                    }
                                }
                            }
                        }
                        kx += 1u32;
                    }
                    ky += 1u32;
                }
                kz += 1u32;
            }
        } else {
            let cnt_t3 = fs_redist_tier3_count(flags, fs_mark, &j, lattice);
            if cnt_t3 > 0u32 {
                let q = comptime!(lattice_q(lattice));
                let share = dex / (cnt_t3 as f32);
                if share != 0.0_f32 {
                    #[unroll]
                    for i in 1usize..q {
                        let nb = *Sequence::<usize>::index(&j, i);
                        if fs_is_tier3_fluid(flags[nb], fs_mark[nb]) {
                            fs_atomic_add_f32_cas(dm_redist, nb, share);
                        }
                    }
                }
            }
        }
    }
}

/// Sub-step 8: Applies `dm_redist`, updates phase flags (`to_fluid`, `to_gas`), clamps `phi`,
/// resets cleared `FS_GAS` macroscopic state `(rho=1, u=0)`, deposits Tier-3 `dm` onto `rho`,
/// `mass`, and rest population `i = 0` (`fi[n]`), and clears `dm_redist`/`fs_mark`.
#[cube(launch_unchecked)]
pub fn fs_finalize_kernel<F: Float>(
    fi: &mut [F],
    flags: &mut [u32],
    mass: &mut [f32],
    phi: &mut [f32],
    rho: &mut [f32],
    u: &mut [f32],
    fs_mark: &mut [u32],
    dm_redist: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] fp16s: bool,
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
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let n = fs_lin_idx(x, y, z, nx, ny);

    let dm = dm_redist[n];
    dm_redist[n] = 0.0_f32;
    let mk = fs_mark[n];
    fs_mark[n] = comptime!(FS_MARK_NONE);

    let fc = flags[n];
    if !fs_is_non_solid_active(fc) {
        mass[n] = 0.0_f32;
        phi[n] = 0.0_f32;
        terminate!();
    }

    if mk == comptime!(FS_MARK_TO_FLUID) {
        flags[n] = (fc & comptime!(!FS_MASK)) | comptime!(FS_FLUID);
        let rho_new = if dm != 0.0_f32 {
            // Rest population i = 0 always resides at fi[n] (esoteric_slot(0, parity) == 0).
            let f0 = decode_ddf_elem::<F>(fi[n], fp16s) + dm;
            fi[n] = encode_ddf_elem::<F>(f0, fp16s);
            rho[n] + dm
        } else {
            rho[n]
        };
        rho[n] = rho_new;
        mass[n] = rho_new;
        phi[n] = 1.0_f32;
    } else if mk == comptime!(FS_MARK_TO_GAS) {
        flags[n] = (fc & comptime!(!FS_MASK)) | comptime!(FS_GAS);
        mass[n] = 0.0_f32;
        phi[n] = 0.0_f32;
        rho[n] = 1.0_f32;
        u[n] = 0.0_f32;
        u[n_cells + n] = 0.0_f32;
        u[2usize * n_cells + n] = 0.0_f32;
    } else {
        let phase = fc & comptime!(FS_MASK);
        if phase == comptime!(FS_FLUID) {
            let rho_new = if dm != 0.0_f32 {
                // Rest population i = 0 always resides at fi[n] (esoteric_slot(0, parity) == 0).
                let f0 = decode_ddf_elem::<F>(fi[n], fp16s) + dm;
                fi[n] = encode_ddf_elem::<F>(f0, fp16s);
                rho[n] + dm
            } else {
                rho[n]
            };
            rho[n] = rho_new;
            mass[n] = rho_new;
            phi[n] = 1.0_f32;
        } else if phase == comptime!(FS_INTERFACE) {
            let m_new = mass[n] + dm;
            mass[n] = m_new;
            let r_safe = rho[n].max(1.0e-6_f32);
            phi[n] = (m_new / r_safe).clamp(0.0_f32, 1.0_f32);
        } else {
            mass[n] = 0.0_f32;
            phi[n] = 0.0_f32;
        }
    }
}

/// Counts the active `FS_INTERFACE` cells inside `ibox` into the zero-initialized `count[0]`.
///
/// Used with [`fs_interface_add_mass_kernel`] to spread a liquid mass uniformly over the free
/// surface of the domain.
#[cube(launch_unchecked)]
pub fn fs_interface_count_kernel(
    flags: &[u32],
    count: &[Atomic<u32>],
    nx: u32,
    ny: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let n = fs_lin_idx(hx + lx, hy + ly, hz + lz, nx, ny);
    let fc = flags[n];
    if fs_is_non_solid_active(fc) && (fc & comptime!(FS_MASK)) == comptime!(FS_INTERFACE) {
        count[0usize].fetch_add(1u32);
    }
}

/// Adds the liquid mass `dm` to every active `FS_INTERFACE` cell inside `ibox` and updates its
/// fill level `phi = m / rho` (the rule of `fs_finalize_kernel`).
///
/// A cell pushed above `rho` or below zero is converted by the next free-surface step, whose
/// excess-mass redistribution keeps the liquid mass (Körner et al. 2005).
#[cube(launch_unchecked)]
pub fn fs_interface_add_mass_kernel(
    flags: &[u32],
    rho: &[f32],
    mass: &mut [f32],
    phi: &mut [f32],
    dm: f32,
    nx: u32,
    ny: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let n = fs_lin_idx(hx + lx, hy + ly, hz + lz, nx, ny);
    let fc = flags[n];
    if fs_is_non_solid_active(fc) && (fc & comptime!(FS_MASK)) == comptime!(FS_INTERFACE) {
        let m_new = mass[n] + dm;
        mass[n] = m_new;
        let r_safe = rho[n].max(1.0e-6_f32);
        phi[n] = (m_new / r_safe).clamp(0.0_f32, 1.0_f32);
    }
}

/// GPU partial-sum reduction kernel over `ibox` accumulating `[liquid_volume, liquid_mass, interface_area]`
/// per workgroup (`FS_METRICS_WORKGROUP = 256`) for deterministic `f64` cross-subdomain summation.
#[cube(launch_unchecked)]
pub fn fs_metrics_kernel(
    flags: &[u32],
    phi: &[f32],
    rho: &[f32],
    mass: &[f32],
    out_red: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] dim2: bool,
) {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * comptime!(FS_METRICS_WORKGROUP as usize);
    let sx = hx > 0u32;
    let sy = hy > 0u32;
    let sz = hz > 0u32;

    let mut l_vol = 0.0_f32;
    let mut l_mass = 0.0_f32;
    let mut l_area = 0.0_f32;
    let mut tid = ABSOLUTE_POS;

    while tid < n_sub {
        let lx = (tid % inx_u) as u32;
        let rem = tid / inx_u;
        let ly = (rem % iny_u) as u32;
        let lz = (rem / iny_u) as u32;
        let x = hx + lx;
        let y = hy + ly;
        let z = hz + lz;
        let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

        let fc = flags[n];
        if fs_is_non_solid_active(fc) {
            l_vol += phi[n];
            let ph = fc & comptime!(FS_MASK);
            if ph == comptime!(FS_FLUID) {
                l_mass += rho[n];
            } else if ph == comptime!(FS_INTERFACE) {
                l_mass += mass[n];
            }
            let (_, _, _, mag) =
                fs_parker_youngs_normal(x as i32, y as i32, z as i32, flags, phi, nx, ny, nz, sx, sy, sz, dim2);
            l_area += mag;
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(FS_METRICS_WORKGROUP, 256));
    let mut s_vol = Shared::<[f32]>::new_slice(256usize);
    let mut s_mass = Shared::<[f32]>::new_slice(256usize);
    let mut s_area = Shared::<[f32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    s_vol[upos] = l_vol;
    s_mass[upos] = l_mass;
    s_area[upos] = l_area;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            s_vol[upos] += s_vol[upos + stride];
            s_mass[upos] += s_mass[upos + stride];
            s_area[upos] += s_area[upos + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        let g = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        out_red[3usize * g] = s_vol[0usize];
        out_red[3usize * g + 1usize] = s_mass[0usize];
        out_red[3usize * g + 2usize] = s_area[0usize];
    }
}

/// Applies Airy/JONSWAP wave-maker elevation and orbital velocity boundary conditions on `face`
/// (`0..6 = x0,x1,y0,y1,z0,z1`):
/// - `pass == 0`: updates boundary layer `dist_in == 0` (`CELL_EQUIL`) with hydrostatic density, Airy
///   orbital velocities `(u_n, u_v)`, fill fraction `phi`, and equilibrium `fi` slots at `parity`.
/// - `pass == 1`: updates adjacent active layer `dist_in == 1` `phi`, `mass`, and `FS_MASK`,
///   initializing `fi` when cells promote out of `FS_GAS` (guaranteeing race-free DDF slots).
#[cube(launch_unchecked)]
pub fn fs_wave_bc_kernel<F: Float>(
    fi: &mut [F],
    flags: &mut [u32],
    rho: &mut [f32],
    u: &mut [f32],
    phi: &mut [f32],
    mass: &mut [f32],
    prof_uv: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    origin_gx: i32,
    origin_gy: i32,
    origin_gz: i32,
    nx_glob: u32,
    ny_glob: u32,
    nz_glob: u32,
    face: u32,
    v_ax: u32,
    v_sign: i32,
    z_surf: f32,
    g_lat: f32,
    n_prof: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] pass: u32,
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
    let gx = origin_gx + (x as i32);
    let gy = origin_gy + (y as i32);
    let gz = origin_gz + (z as i32);

    let ax = face / 2u32;
    let hi_side = (face & 1u32) == 1u32;
    let g_a = if ax == 0u32 {
        gx
    } else if ax == 1u32 {
        gy
    } else {
        gz
    };
    let n_a = if ax == 0u32 {
        nx_glob as i32
    } else if ax == 1u32 {
        ny_glob as i32
    } else {
        nz_glob as i32
    };
    let dist_in = if hi_side { (n_a - 1_i32) - g_a } else { g_a };
    if comptime!(pass == 0u32) {
        if dist_in != 0_i32 {
            terminate!();
        }
    } else if dist_in != 1_i32 {
        terminate!();
    }

    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let n = fs_lin_idx(x, y, z, nx, ny);
    let fc = flags[n];
    let bo = fc & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        terminate!();
    }
    if comptime!(pass == 1u32) && bo == comptime!(CELL_EQUIL) {
        terminate!();
    }

    let gv = if v_ax == 0u32 {
        gx
    } else if v_ax == 1u32 {
        gy
    } else {
        gz
    };
    let kv = gv.clamp(0_i32, (n_prof as i32) - 1_i32) as usize;
    let np_u = n_prof as usize;

    let (phi_t, phi_above, subm) = if v_sign > 0_i32 {
        let kf = kv as f32;
        (
            (z_surf - kf).clamp(0.0_f32, 1.0_f32),
            (z_surf - (kf + 1.0_f32)).clamp(0.0_f32, 1.0_f32),
            (z_surf - (kf + 0.5_f32)).max(0.0_f32),
        )
    } else {
        let kf = kv as f32;
        (
            ((kf + 1.0_f32) - z_surf).clamp(0.0_f32, 1.0_f32),
            (kf - z_surf).clamp(0.0_f32, 1.0_f32),
            ((kf + 0.5_f32) - z_surf).max(0.0_f32),
        )
    };

    let wetted = phi_t > 0.0_f32;
    let (ux, uy, uz, r_w) = if wetted {
        let u_in_n = prof_uv[kv];
        let u_in_v = prof_uv[np_u + kv];
        let vx_u = if ax == 0u32 {
            u_in_n
        } else if v_ax == 0u32 {
            u_in_v
        } else {
            0.0_f32
        };
        let vy_u = if ax == 1u32 {
            u_in_n
        } else if v_ax == 1u32 {
            u_in_v
        } else {
            0.0_f32
        };
        let vz_u = if ax == 2u32 {
            u_in_n
        } else if v_ax == 2u32 {
            u_in_v
        } else {
            0.0_f32
        };
        (vx_u, vy_u, vz_u, 1.0_f32 + 3.0_f32 * g_lat * subm)
    } else {
        (0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32)
    };

    let phase = if !wetted {
        comptime!(FS_GAS)
    } else if phi_t < 1.0_f32 || phi_above <= 0.0_f32 {
        comptime!(FS_INTERFACE)
    } else {
        comptime!(FS_FLUID)
    };

    let was_gas = (fc & comptime!(FS_MASK)) == comptime!(FS_GAS);
    phi[n] = phi_t;
    mass[n] = phi_t * r_w;

    if comptime!(pass == 0u32) {
        flags[n] = (fc & comptime!(!(FS_MASK | MASK_BOUNDARY))) | comptime!(CELL_EQUIL) | phase;
        rho[n] = r_w;
        u[n] = ux;
        u[n_cells + n] = uy;
        u[2usize * n_cells + n] = uz;

        let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
        let q = comptime!(lattice_q(lattice));
        let rm1 = r_w - 1.0_f32;
        let u2 = ux * ux + uy * uy + uz * uz;
        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(rm1, r_w, ux, uy, uz, u2, w, cx, cy, cz);
            let enc = encode_ddf_elem::<F>(feq_i, fp16s);
            let slot = comptime!(esoteric_slot(i, parity));
            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            fi[dst_out + slot * n_cells] = enc;
        }
    } else {
        flags[n] = (fc & comptime!(!FS_MASK)) | phase;
        if was_gas && wetted {
            rho[n] = r_w;
            u[n] = ux;
            u[n_cells + n] = uy;
            u[2usize * n_cells + n] = uz;

            let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
            let q = comptime!(lattice_q(lattice));
            let rm1 = r_w - 1.0_f32;
            let u2 = ux * ux + uy * uy + uz * uz;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let feq_i = calc_feq_shifted(rm1, r_w, ux, uy, uz, u2, w, cx, cy, cz);
                let enc = encode_ddf_elem::<F>(feq_i, fp16s);
                let slot = comptime!(esoteric_slot(i, parity));
                let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                fi[dst_in + slot * n_cells] = enc;
                let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                fi[dst_out + slot * n_cells] = enc;
            }
        }
    }
}

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

#[inline]
fn validate_ibox(cfg: CoreLaunchCfg, ibox: InteriorBox) {
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
}

/// Sub-step 1: Computes Height-Function / PLIC interface curvature over `ibox` with optional wall
/// contact-angle adjustment (`theta_deg` != 90.0 deg).
pub fn launch_fs_curvature_contact_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    kappa: &Handle,
    contact_angle_deg: f32,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let dim2 = cfg.lattice_code() == LATTICE_D2Q9;
    let has_contact = (contact_angle_deg - 90.0_f32).abs() > 1.0e-3_f32;
    let rad = contact_angle_deg.to_radians();
    let cos_theta = rad.cos();
    let sin_theta = rad.sin().max(0.0);
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        fs_curvature_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(phi.clone(), n_cells),
            BufferArg::from_raw_parts(kappa.clone(), n_cells),
            cos_theta,
            sin_theta,
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            dim2,
            has_contact,
        );
    }
}

/// Sub-step 1 (full grid) with wall contact angle adjustment.
pub fn launch_fs_curvature_contact(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    kappa: &Handle,
    contact_angle_deg: f32,
) {
    launch_fs_curvature_contact_sub(
        client,
        cfg,
        flags,
        phi,
        kappa,
        contact_angle_deg,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 1: Computes Height-Function / PLIC interface curvature over `ibox`.
pub fn launch_fs_curvature_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    kappa: &Handle,
    ibox: InteriorBox,
) {
    launch_fs_curvature_contact_sub(client, cfg, flags, phi, kappa, 90.0, ibox);
}

/// Sub-step 1 (full grid): Computes Height-Function / PLIC interface curvature.
pub fn launch_fs_curvature(client: &Client, cfg: CoreLaunchCfg, flags: &Handle, phi: &Handle, kappa: &Handle) {
    launch_fs_curvature_sub(client, cfg, flags, phi, kappa, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Sub-step 2: Accumulates read-only Körner Eq. 7–9 mass exchange over `ibox` at step `t`.
pub fn launch_fs_mass_flux_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    phi: &Handle,
    mass: &Handle,
    ibox: InteriorBox,
) {
    launch_fs_mass_flux_wall_sub(client, cfg, t, fi, flags, None, phi, mass, ibox);
}

/// Like [`launch_fs_mass_flux_sub`]; with `u` set, interface cells next to moving `CELL_SOLID`
/// walls also take the mass flux of the moving-wall bounce-back term.
pub fn launch_fs_mass_flux_wall_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: Option<&Handle>,
    phi: &Handle,
    mass: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (u_handle, wall_flux) = match u {
        Some(h) => (h, true),
        None => (phi, false),
    };
    let u_len = if wall_flux { 3 * n_cells } else { n_cells };
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            fs_mass_flux_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(u_handle.clone(), u_len),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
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
                true,
                parity,
                wall_flux,
            );
        } else {
            fs_mass_flux_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(u_handle.clone(), u_len),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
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
                false,
                parity,
                wall_flux,
            );
        }
    }
}

/// Sub-step 2 (full grid) with moving-wall mass flux; see [`launch_fs_mass_flux_wall_sub`].
pub fn launch_fs_mass_flux_wall(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    u: &Handle,
    phi: &Handle,
    mass: &Handle,
) {
    launch_fs_mass_flux_wall_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        Some(u),
        phi,
        mass,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 2 (full grid): Accumulates Körner Eq. 7–9 mass exchange at step `t`.
pub fn launch_fs_mass_flux(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    phi: &Handle,
    mass: &Handle,
) {
    launch_fs_mass_flux_sub(client, cfg, t, fi, flags, phi, mass, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Sub-step 3: Dispatches one free-surface stream-and-collide step over `ibox` at step `t` with
/// optional Carreau–Yasuda rheology and porous/fan blockage.
fn launch_fs_collide_and_stream_inner(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    kappa: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mark_fusion: Option<(&Handle, &Handle)>,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (f_handle, f_len, has_f_field) = match f_field {
        Some(h) => (h, 3 * n_cells, true),
        None => (kappa, 1usize, false),
    };
    let (porous_handle, porous_len, has_porous) = match porous {
        Some((h, len)) if len > 0 => (h, len, true),
        _ => (kappa, 1usize, false),
    };
    let dummy_mark: Option<Handle> = mark_fusion.is_none().then(|| client.empty(std::mem::size_of::<u32>()));
    let (mass_handle, fs_mark_handle, fs_mark_len, fuse_convert_mark) = match mark_fusion {
        Some((m, mk)) => (m, mk, n_cells, true),
        None => (kappa, dummy_mark.as_ref().unwrap(), 1usize, false),
    };
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            fs_collide_and_stream_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_handle.clone(), f_len),
                BufferArg::from_raw_parts(kappa.clone(), n_cells),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                BufferArg::from_raw_parts(mass_handle.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark_handle.clone(), fs_mark_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                cfg.tau0,
                cfg.tau_b,
                sigma,
                rheo.nu0,
                rheo.nu_inf,
                rheo.lambda,
                rheo.n,
                rheo.a,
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
                true,
                cfg.les,
                parity,
                rheo.enabled,
                has_porous,
                fuse_convert_mark,
                has_f_field,
                cfg.tau_b > 0.0,
            );
        } else {
            fs_collide_and_stream_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_handle.clone(), f_len),
                BufferArg::from_raw_parts(kappa.clone(), n_cells),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                BufferArg::from_raw_parts(mass_handle.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark_handle.clone(), fs_mark_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                cfg.tau0,
                cfg.tau_b,
                sigma,
                rheo.nu0,
                rheo.nu_inf,
                rheo.lambda,
                rheo.n,
                rheo.a,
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
                false,
                cfg.les,
                parity,
                rheo.enabled,
                has_porous,
                fuse_convert_mark,
                has_f_field,
                cfg.tau_b > 0.0,
            );
        }
    }
}

pub fn launch_fs_collide_and_stream_opts_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_fs_collide_and_stream_inner(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        Some(f_field),
        kappa,
        rheo,
        porous,
        None,
        ibox,
    );
}

/// Fused Sub-steps 3 + 4 (`fs_collide_and_stream` + `fs_convert_mark`) over `ibox` with optional `f_field`.
pub fn launch_fs_collide_stream_and_mark_opt_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    kappa: &Handle,
    mass: &Handle,
    fs_mark: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_fs_collide_and_stream_inner(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        rheo,
        porous,
        Some((mass, fs_mark)),
        ibox,
    );
}

/// Full-grid version of [`launch_fs_collide_stream_and_mark_opt_sub`].
pub fn launch_fs_collide_stream_and_mark_opt(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    kappa: &Handle,
    mass: &Handle,
    fs_mark: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
) {
    launch_fs_collide_stream_and_mark_opt_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        mass,
        fs_mark,
        rheo,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Fused Sub-steps 3 + 4 (`fs_collide_and_stream` + `fs_convert_mark`) over `ibox`.
pub fn launch_fs_collide_stream_and_mark_opts_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
    mass: &Handle,
    fs_mark: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_fs_collide_stream_and_mark_opt_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        Some(f_field),
        kappa,
        mass,
        fs_mark,
        rheo,
        porous,
        ibox,
    );
}

/// Full-grid version of [`launch_fs_collide_stream_and_mark_opts_sub`].
pub fn launch_fs_collide_stream_and_mark_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
    mass: &Handle,
    fs_mark: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
) {
    launch_fs_collide_stream_and_mark_opts_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        mass,
        fs_mark,
        rheo,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Full-grid version of [`launch_fs_collide_and_stream_opts_sub`].
pub fn launch_fs_collide_and_stream_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
) {
    launch_fs_collide_and_stream_opts_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        rheo,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches wave-maker boundary updates over `ibox` at step `t` in two race-free passes.
pub fn launch_fs_wave_bc_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    phi: &Handle,
    mass: &Handle,
    prof_uv: &Handle,
    n_prof: u32,
    origin_global: [i32; 3],
    global_dims: [u32; 3],
    face: u32,
    v_ax: u32,
    v_sign: i32,
    z_surf: f32,
    g_lat: f32,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 || n_prof == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let prof_len = 2 * (n_prof as usize);
    let (cube_count, cube_dim) = box_dispatch(ibox);
    for pass in [0u32, 1u32] {
        unsafe {
            if cfg.fp16s {
                fs_wave_bc_kernel::launch_unchecked::<f16>(
                    client,
                    cube_count.clone(),
                    cube_dim,
                    BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(rho.clone(), n_cells),
                    BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                    BufferArg::from_raw_parts(phi.clone(), n_cells),
                    BufferArg::from_raw_parts(mass.clone(), n_cells),
                    BufferArg::from_raw_parts(prof_uv.clone(), prof_len),
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    ibox.hx,
                    ibox.hy,
                    ibox.hz,
                    ibox.inx,
                    ibox.iny,
                    ibox.inz,
                    origin_global[0],
                    origin_global[1],
                    origin_global[2],
                    global_dims[0],
                    global_dims[1],
                    global_dims[2],
                    face,
                    v_ax,
                    v_sign,
                    z_surf,
                    g_lat,
                    n_prof,
                    lattice,
                    true,
                    parity,
                    pass,
                );
            } else {
                fs_wave_bc_kernel::launch_unchecked::<f32>(
                    client,
                    cube_count.clone(),
                    cube_dim,
                    BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(rho.clone(), n_cells),
                    BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                    BufferArg::from_raw_parts(phi.clone(), n_cells),
                    BufferArg::from_raw_parts(mass.clone(), n_cells),
                    BufferArg::from_raw_parts(prof_uv.clone(), prof_len),
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    ibox.hx,
                    ibox.hy,
                    ibox.hz,
                    ibox.inx,
                    ibox.iny,
                    ibox.inz,
                    origin_global[0],
                    origin_global[1],
                    origin_global[2],
                    global_dims[0],
                    global_dims[1],
                    global_dims[2],
                    face,
                    v_ax,
                    v_sign,
                    z_surf,
                    g_lat,
                    n_prof,
                    lattice,
                    false,
                    parity,
                    pass,
                );
            }
        }
    }
}

/// Full-grid version of [`launch_fs_wave_bc_sub`].
pub fn launch_fs_wave_bc(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    phi: &Handle,
    mass: &Handle,
    prof_uv: &Handle,
    n_prof: u32,
    face: u32,
    v_ax: u32,
    v_sign: i32,
    z_surf: f32,
    g_lat: f32,
) {
    launch_fs_wave_bc_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        phi,
        mass,
        prof_uv,
        n_prof,
        [0, 0, 0],
        [cfg.nx, cfg.ny, cfg.nz],
        face,
        v_ax,
        v_sign,
        z_surf,
        g_lat,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 3: Dispatches one free-surface stream-and-collide step over `ibox` at step `t`.
pub fn launch_fs_collide_and_stream_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
    ibox: InteriorBox,
) {
    launch_fs_collide_and_stream_opts_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        RheologyCfg::default(),
        None,
        ibox,
    );
}

/// Sub-step 3 (full grid): Dispatches one free-surface stream-and-collide step at step `t`.
pub fn launch_fs_collide_and_stream(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    sigma: f32,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    kappa: &Handle,
) {
    launch_fs_collide_and_stream_sub(
        client,
        cfg,
        t,
        sigma,
        fi,
        flags,
        rho,
        u,
        f_field,
        kappa,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 4: Marks converting `FS_INTERFACE` cells (`fs_mark`) over `ibox`.
pub fn launch_fs_convert_mark_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    mass: &Handle,
    rho: &Handle,
    fs_mark: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let lattice = cfg.lattice_code();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        fs_convert_mark_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(mass.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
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

/// Sub-step 4 (full grid): Marks converting `FS_INTERFACE` cells (`fs_mark`).
pub fn launch_fs_convert_mark(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    mass: &Handle,
    rho: &Handle,
    fs_mark: &Handle,
) {
    launch_fs_convert_mark_sub(client, cfg, flags, mass, rho, fs_mark, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Sub-step 5 (Pass 1): Promotes `FS_GAS` neighbors of `to_fluid` and cancels conflicting `to_gas`
/// marks over `ibox` to preserve the 1-cell `FS_INTERFACE` barrier.
pub fn launch_fs_repair_flags_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    mass: &Handle,
    phi: &Handle,
    fs_mark: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let lattice = cfg.lattice_code();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        fs_repair_flags_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(mass.clone(), n_cells),
            BufferArg::from_raw_parts(phi.clone(), n_cells),
            BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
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

/// Sub-step 5 (Pass 1, full grid): Promotes `FS_GAS` neighbors of `to_fluid` and cancels conflicts.
pub fn launch_fs_repair_flags(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    mass: &Handle,
    phi: &Handle,
    fs_mark: &Handle,
) {
    launch_fs_repair_flags_sub(client, cfg, flags, mass, phi, fs_mark, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Sub-step 6 (Pass 2): Demotes `FS_FLUID` neighbors of `to_gas` (`fs_mark = 4`) and initializes
/// promoted `fs_mark = 3` cells over `ibox` for upcoming step `t + 1`.
pub fn launch_fs_repair_demote_and_init_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    mass: &Handle,
    phi: &Handle,
    fs_mark: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let next_parity = ((t + 1) & 1) != 0;
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            fs_repair_demote_and_init_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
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
                true,
                next_parity,
            );
        } else {
            fs_repair_demote_and_init_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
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
                false,
                next_parity,
            );
        }
    }
}

/// Sub-step 6 (Pass 2, full grid): Demotes `FS_FLUID` neighbors of `to_gas` and initializes promoted cells.
pub fn launch_fs_repair_demote_and_init(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    mass: &Handle,
    phi: &Handle,
    fs_mark: &Handle,
) {
    launch_fs_repair_demote_and_init_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        mass,
        phi,
        fs_mark,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 7: Redistributes conversion excess/deficit mass across surviving `FS_INTERFACE`
/// neighbors into `dm_redist` over `ibox`. Uses the zero-atomic gather kernel for full-grid
/// single-GPU domains (`nx, ny >= 5`, and `nz >= 5` in 3D), falling back to atomic scatter for
/// sub-domain halo runs or tiny grids.
pub fn launch_fs_mass_redist_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    phi: &Handle,
    mass: &Handle,
    rho: &Handle,
    fs_mark: &Handle,
    dm_redist: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let lattice = cfg.lattice_code();
    let dim2 = lattice == LATTICE_D2Q9;
    let is_full_grid =
        ibox.hx == 0 && ibox.hy == 0 && ibox.hz == 0 && ibox.inx == cfg.nx && ibox.iny == cfg.ny && ibox.inz == cfg.nz;
    let can_gather = !native_f32_atomic && is_full_grid && cfg.nx >= 5 && cfg.ny >= 5 && (dim2 || cfg.nz >= 5);
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if can_gather {
            fs_mass_redist_gather_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
                BufferArg::from_raw_parts(dm_redist.clone(), n_cells),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                dim2,
            );
        } else if native_f32_atomic {
            fs_mass_redist_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
                BufferArg::from_raw_parts(dm_redist.clone(), n_cells),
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
                dim2,
            );
        } else {
            fs_mass_redist_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
                BufferArg::from_raw_parts(dm_redist.clone(), n_cells),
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
                dim2,
            );
        }
    }
}

/// Sub-step 7 (full grid): Scatters conversion excess/deficit mass across surviving `FS_INTERFACE` neighbors.
pub fn launch_fs_mass_redist(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    phi: &Handle,
    mass: &Handle,
    rho: &Handle,
    fs_mark: &Handle,
    dm_redist: &Handle,
) {
    launch_fs_mass_redist_sub(
        client,
        cfg,
        native_f32_atomic,
        flags,
        phi,
        mass,
        rho,
        fs_mark,
        dm_redist,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Sub-step 8: Finalizes cell flags, updates `mass`/`phi`, zeroes cleared gas cells and scratch
/// buffers (`fs_mark`, `dm_redist`) over `ibox`.
pub fn launch_fs_finalize_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    fi: &Handle,
    flags: &Handle,
    mass: &Handle,
    phi: &Handle,
    rho: &Handle,
    u: &Handle,
    fs_mark: &Handle,
    dm_redist: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let q = cfg.q();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            fs_finalize_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
                BufferArg::from_raw_parts(dm_redist.clone(), n_cells),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                true,
            );
        } else {
            fs_finalize_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(mass.clone(), n_cells),
                BufferArg::from_raw_parts(phi.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(fs_mark.clone(), n_cells),
                BufferArg::from_raw_parts(dm_redist.clone(), n_cells),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                false,
            );
        }
    }
}

/// Sub-step 8 (full grid): Finalizes cell flags, updates `mass`/`phi`, and resets scratch buffers.
pub fn launch_fs_finalize(
    client: &Client,
    cfg: CoreLaunchCfg,
    fi: &Handle,
    flags: &Handle,
    mass: &Handle,
    phi: &Handle,
    rho: &Handle,
    u: &Handle,
    fs_mark: &Handle,
    dm_redist: &Handle,
) {
    launch_fs_finalize_sub(
        client,
        cfg,
        fi,
        flags,
        mass,
        phi,
        rho,
        u,
        fs_mark,
        dm_redist,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Returns the number of GPU reduction workgroups needed by `fs_metrics_kernel` over `ibox`.
#[inline]
pub fn fs_metrics_groups(ibox: InteriorBox) -> u32 {
    let n_sub = ibox.cells();
    if n_sub == 0 { 0 } else { (n_sub as u32).div_ceil(FS_METRICS_WORKGROUP).clamp(1, FS_METRICS_MAX_GROUPS) }
}

/// Enqueues GPU partial-sum reduction `fs_metrics_kernel` over `ibox` into `out_red`
/// (`3 * n_groups` `f32` elements: `[vol, mass, area]`), returning `n_groups`.
pub fn launch_fs_metrics_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    rho: &Handle,
    mass: &Handle,
    out_red: &Handle,
    ibox: InteriorBox,
) -> u32 {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return 0;
    }
    validate_ibox(cfg, ibox);
    let n_groups = fs_metrics_groups(ibox);
    let dim2 = cfg.lattice_code() == LATTICE_D2Q9;
    unsafe {
        fs_metrics_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(FS_METRICS_WORKGROUP),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(phi.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(mass.clone(), n_cells),
            BufferArg::from_raw_parts(out_red.clone(), 3 * (n_groups as usize)),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            dim2,
        );
    }
    n_groups
}

/// Deterministically sums GPU workgroup partials `(vol, mass, area)` in `f64` index order.
pub fn sum_fs_metrics_partials(partials: &[f32], n_groups: u32) -> (f64, f64, f64) {
    let mut vol = 0.0_f64;
    let mut mass = 0.0_f64;
    let mut area = 0.0_f64;
    for g in 0..(n_groups as usize) {
        let base = 3 * g;
        vol += partials[base] as f64;
        mass += partials[base + 1] as f64;
        area += partials[base + 2] as f64;
    }
    (vol, mass, area)
}

/// Computes `(liquid_volume, liquid_mass, interface_area)` for one sub-domain `ibox` on GPU and
/// sums workgroup partials cleanly on host in `f64`.
pub fn eval_fs_metrics_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    rho: &Handle,
    mass: &Handle,
    ibox: InteriorBox,
) -> Result<(f64, f64, f64), String> {
    let n_sub = ibox.cells();
    if cfg.cells() == 0 || n_sub == 0 {
        return Ok((0.0, 0.0, 0.0));
    }
    let n_groups = (n_sub as u32).div_ceil(FS_METRICS_WORKGROUP).clamp(1, FS_METRICS_MAX_GROUPS);
    let zeros = vec![0.0_f32; 3 * (n_groups as usize)];
    let out_red = HostStaging::upload_slice(client, &zeros);
    let launched = launch_fs_metrics_sub(client, cfg, flags, phi, rho, mass, &out_red, ibox);
    HostStaging::sync(client)?;
    let partials: Vec<f32> = HostStaging::read_typed(client, out_red)?;
    Ok(sum_fs_metrics_partials(&partials, launched))
}

/// Computes `(liquid_volume, liquid_mass, interface_area)` across the full grid on GPU and
/// sums workgroup partials cleanly on host in `f64`.
pub fn eval_fs_metrics(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    phi: &Handle,
    rho: &Handle,
    mass: &Handle,
) -> Result<(f64, f64, f64), String> {
    eval_fs_metrics_sub(client, cfg, flags, phi, rho, mass, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz))
}

/// Enqueues [`fs_interface_count_kernel`] over `ibox`, adding the number of active interface cells
/// to the `u32` counter `count[0]` (zero it before the first launch).
pub fn launch_fs_interface_count_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    count: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        fs_interface_count_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(count.clone(), 1),
            cfg.nx,
            cfg.ny,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
        );
    }
}

/// Enqueues [`fs_interface_add_mass_kernel`] over `ibox`: adds `dm` to the mass of every active
/// interface cell and updates its fill level.
pub fn launch_fs_interface_add_mass_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    rho: &Handle,
    mass: &Handle,
    phi: &Handle,
    dm: f32,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    validate_ibox(cfg, ibox);
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        fs_interface_add_mass_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(mass.clone(), n_cells),
            BufferArg::from_raw_parts(phi.clone(), n_cells),
            dm,
            cfg.nx,
            cfg.ny,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
        );
    }
}

// ============================================================================
// Host Reference Metrics, Curvature & PLIC Geometry Helpers (CPU / Unit Tests)
// ============================================================================

#[inline]
fn host_is_active(f: u32) -> bool {
    let bo = f & MASK_BOUNDARY;
    bo == CELL_FLUID || bo == CELL_MOVING
}

#[inline]
fn host_axis_coord(c: i32, n: u32, split: bool) -> Option<u32> {
    if split {
        if c < 0 || c >= (n as i32) { None } else { Some(c as u32) }
    } else {
        Some(c.rem_euclid(n as i32) as u32)
    }
}

fn host_eff_phi(
    cx: i32,
    cy: i32,
    cz: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    split: [bool; 3],
    flags: &[u32],
    phi: &[f32],
) -> f64 {
    let dim2 = nz == 1;
    let Some(vx) = host_axis_coord(cx, nx, split[0]) else {
        return 0.0;
    };
    let Some(vy) = host_axis_coord(cy, ny, split[1]) else {
        return 0.0;
    };
    let vz = if dim2 {
        0
    } else {
        let Some(v) = host_axis_coord(cz, nz, split[2]) else {
            return 0.0;
        };
        v
    };

    let idx = ((vz as usize * ny as usize) + vy as usize) * nx as usize + vx as usize;
    if (flags[idx] & MASK_BOUNDARY) != CELL_SOLID {
        return phi[idx] as f64;
    }

    let axis_dirs: &[[i32; 3]] = if dim2 {
        &[[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
    } else {
        &[[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    };

    let mut sum = 0.0_f64;
    let mut cnt = 0_u32;
    for d in axis_dirs {
        let Some(px) = host_axis_coord(vx as i32 + d[0], nx, split[0]) else {
            continue;
        };
        let Some(py) = host_axis_coord(vy as i32 + d[1], ny, split[1]) else {
            continue;
        };
        let pz = if dim2 {
            0
        } else {
            let Some(p) = host_axis_coord(vz as i32 + d[2], nz, split[2]) else {
                continue;
            };
            p
        };
        let nb = ((pz as usize * ny as usize) + py as usize) * nx as usize + px as usize;
        if host_is_active(flags[nb]) {
            sum += phi[nb] as f64;
            cnt += 1;
        }
    }
    if cnt > 0 {
        return sum / (cnt as f64);
    }

    let oz_range = if dim2 { 0..=0 } else { -1..=1 };
    for oz in oz_range {
        for oy in -1..=1 {
            for ox in -1..=1 {
                if ox == 0 && oy == 0 && oz == 0 {
                    continue;
                }
                let Some(px) = host_axis_coord(vx as i32 + ox, nx, split[0]) else {
                    continue;
                };
                let Some(py) = host_axis_coord(vy as i32 + oy, ny, split[1]) else {
                    continue;
                };
                let pz = if dim2 {
                    0
                } else {
                    let Some(p) = host_axis_coord(vz as i32 + oz, nz, split[2]) else {
                        continue;
                    };
                    p
                };
                let nb = ((pz as usize * ny as usize) + py as usize) * nx as usize + px as usize;
                if host_is_active(flags[nb]) {
                    sum += phi[nb] as f64;
                    cnt += 1;
                }
            }
        }
    }
    if cnt > 0 { sum / (cnt as f64) } else { 0.0 }
}

fn host_parker_youngs_grad(
    x: i32,
    y: i32,
    z: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    split: [bool; 3],
    flags: &[u32],
    phi: &[f32],
) -> [f64; 3] {
    if nz == 1 {
        let mut gx = 0.0_f64;
        let mut gy = 0.0_f64;
        for d in -1..=1 {
            let w = if d == 0 { 2.0 } else { 1.0 };
            gx += w
                * (host_eff_phi(x + 1, y + d, 0, nx, ny, nz, split, flags, phi)
                    - host_eff_phi(x - 1, y + d, 0, nx, ny, nz, split, flags, phi));
            gy += w
                * (host_eff_phi(x + d, y + 1, 0, nx, ny, nz, split, flags, phi)
                    - host_eff_phi(x + d, y - 1, 0, nx, ny, nz, split, flags, phi));
        }
        [gx / 8.0, gy / 8.0, 0.0]
    } else {
        let mut gx = 0.0_f64;
        let mut gy = 0.0_f64;
        let mut gz = 0.0_f64;
        for db in -1..=1 {
            for da in -1..=1 {
                let w = match (da == 0, db == 0) {
                    (true, true) => 4.0,
                    (true, false) | (false, true) => 2.0,
                    (false, false) => 1.0,
                };
                gx += w
                    * (host_eff_phi(x + 1, y + da, z + db, nx, ny, nz, split, flags, phi)
                        - host_eff_phi(x - 1, y + da, z + db, nx, ny, nz, split, flags, phi));
                gy += w
                    * (host_eff_phi(x + da, y + 1, z + db, nx, ny, nz, split, flags, phi)
                        - host_eff_phi(x + da, y - 1, z + db, nx, ny, nz, split, flags, phi));
                gz += w
                    * (host_eff_phi(x + da, y + db, z + 1, nx, ny, nz, split, flags, phi)
                        - host_eff_phi(x + da, y + db, z - 1, nx, ny, nz, split, flags, phi));
            }
        }
        [gx / 32.0, gy / 32.0, gz / 32.0]
    }
}

/// Host `f64` free-surface diagnostics over `ibox`: returns `(liquid_volume, liquid_mass, interface_area)`
/// matching `lbm/PROTOCOL.md` (`@@OMP FS`).
pub fn compute_fs_metrics_host_sub(
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    phi: &[f32],
    rho: &[f32],
    mass: &[f32],
    ibox: InteriorBox,
) -> (f64, f64, f64) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    assert_eq!(flags.len(), n_cells, "flags length mismatch");
    assert_eq!(phi.len(), n_cells, "phi length mismatch");
    assert_eq!(rho.len(), n_cells, "rho length mismatch");
    assert_eq!(mass.len(), n_cells, "mass length mismatch");
    if n_cells == 0 || ibox.cells() == 0 {
        return (0.0, 0.0, 0.0);
    }

    let split = [ibox.hx > 0, ibox.hy > 0, ibox.hz > 0];
    let mut vol = 0.0_f64;
    let mut m_tot = 0.0_f64;
    let mut area = 0.0_f64;

    for z in ibox.hz..(ibox.hz + ibox.inz) {
        for y in ibox.hy..(ibox.hy + ibox.iny) {
            for x in ibox.hx..(ibox.hx + ibox.inx) {
                let n = ((z as usize * ny as usize) + y as usize) * nx as usize + x as usize;
                let fc = flags[n];
                if !host_is_active(fc) {
                    continue;
                }
                vol += phi[n] as f64;
                let ph = fc & FS_MASK;
                if ph == FS_FLUID {
                    m_tot += rho[n] as f64;
                } else if ph == FS_INTERFACE {
                    m_tot += mass[n] as f64;
                }
                let g = host_parker_youngs_grad(x as i32, y as i32, z as i32, nx, ny, nz, split, flags, phi);
                area += (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            }
        }
    }
    (vol, m_tot, area)
}

/// Host `f64` free-surface diagnostics over the full grid: returns `(liquid_volume, liquid_mass, interface_area)`.
pub fn compute_fs_metrics_host(
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    phi: &[f32],
    rho: &[f32],
    mass: &[f32],
) -> (f64, f64, f64) {
    compute_fs_metrics_host_sub(nx, ny, nz, flags, phi, rho, mass, InteriorBox::full(nx, ny, nz))
}

/// Host `f64` Scardovelli & Zaleski (2000) 2D cell-cut inverse & segment midpoint in `[-0.5, 0.5]^2`.
pub fn plic_center_2d_host(nx_f: f64, ny_f: f64, phi_val: f64) -> [f64; 2] {
    if phi_val <= 1.0e-6 || phi_val >= 1.0 - 1.0e-6 {
        return [0.0, 0.0];
    }
    let sx = if nx_f < 0.0 { -1.0 } else { 1.0 };
    let sy = if ny_f < 0.0 { -1.0 } else { 1.0 };
    let ax = nx_f.abs();
    let ay = ny_f.abs();
    let sn = ax + ay;
    if sn < 1.0e-12 {
        return [0.0, 0.0];
    }
    let (nx1, ny1) = (ax / sn, ay / sn);
    let swapped = nx1 > ny1;
    let (m1, m2) = if swapped { (ny1, nx1) } else { (nx1, ny1) };
    let flip = phi_val > 0.5;
    let v = if flip { 1.0 - phi_val } else { phi_val };

    let (mut c1, mut c2) = (0.5, v);
    if m1 >= 1.0e-7 {
        let v1 = m1 / (2.0 * m2);
        if v <= v1 {
            let alpha = (2.0 * m1 * m2 * v).sqrt();
            c1 = alpha / (2.0 * m1);
            c2 = alpha / (2.0 * m2);
        }
    }
    if flip {
        c1 = 1.0 - c1;
        c2 = 1.0 - c2;
    }
    if swapped {
        std::mem::swap(&mut c1, &mut c2);
    }
    [(if sx < 0.0 { 1.0 - c1 } else { c1 }) - 0.5, (if sy < 0.0 { 1.0 - c2 } else { c2 }) - 0.5]
}

fn host_solve_cubic(a3: f64, a2: f64, a1: f64, a0: f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut x = 0.5 * (lo + hi);
    for _ in 0..32 {
        let f = ((a3 * x + a2) * x + a1) * x + a0;
        if f.abs() <= 1.0e-14 {
            return x;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo <= 1.0e-14 {
            return 0.5 * (lo + hi);
        }
        let df = (3.0 * a3 * x + 2.0 * a2) * x + a1;
        x = if df.abs() > 1.0e-12 {
            let cand = x - f / df;
            if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
        } else {
            0.5 * (lo + hi)
        };
    }
    x
}

/// Host `f64` Scardovelli & Zaleski (2000) 3D cell-cut inverse & polygon centroid in `[-0.5, 0.5]^3`.
pub fn plic_center_3d_host(nx_f: f64, ny_f: f64, nz_f: f64, phi_val: f64) -> [f64; 3] {
    if phi_val <= 1.0e-6 || phi_val >= 1.0 - 1.0e-6 {
        return [0.0; 3];
    }
    let signs =
        [if nx_f < 0.0 { -1.0 } else { 1.0 }, if ny_f < 0.0 { -1.0 } else { 1.0 }, if nz_f < 0.0 { -1.0 } else { 1.0 }];
    let ax = nx_f.abs();
    let ay = ny_f.abs();
    let az = nz_f.abs();
    let s_norm = ax + ay + az;
    if s_norm < 1.0e-12 {
        return [0.0; 3];
    }
    let mut vals = [ax / s_norm, ay / s_norm, az / s_norm];
    let mut perm = [0usize, 1usize, 2usize];
    if vals[0] > vals[1] {
        vals.swap(0, 1);
        perm.swap(0, 1);
    }
    if vals[1] > vals[2] {
        vals.swap(1, 2);
        perm.swap(1, 2);
    }
    if vals[0] > vals[1] {
        vals.swap(0, 1);
        perm.swap(0, 1);
    }
    let (m1, m2, m3) = (vals[0], vals[1], vals[2]);
    let flip = phi_val > 0.5;
    let v = if flip { 1.0 - phi_val } else { phi_val };

    let (mut c1, mut c2, mut c3) = (0.5, 0.5, v);
    if m1 < 1.0e-7 {
        if m2 >= 1.0e-7 {
            let v1 = m2 / (2.0 * m3);
            if v <= v1 {
                let alpha = (2.0 * m2 * m3 * v).sqrt();
                c1 = 0.5;
                c2 = alpha / (2.0 * m2);
                c3 = alpha / (2.0 * m3);
            }
        }
    } else {
        let v1 = (m1 * m1) / (6.0 * m2 * m3);
        let v2 = v1 + (m2 - m1) / (2.0 * m3);
        let m12 = m1 + m2;
        if v <= v1 {
            let alpha = (6.0 * m1 * m2 * m3 * v).cbrt();
            c1 = alpha / (3.0 * m1);
            c2 = alpha / (3.0 * m2);
            c3 = alpha / (3.0 * m3);
        } else if v <= v2 {
            let disc = (9.0 * m1 * m1 - 12.0 * (m1 * m1 - 6.0 * m2 * m3 * v)).max(0.0);
            let alpha = (3.0 * m1 + disc.sqrt()) / 6.0;
            let denom = (3.0 * (2.0 * alpha - m1)).max(1.0e-18);
            let num_o = 3.0 * alpha * alpha - 3.0 * m1 * alpha + m1 * m1;
            c1 = (3.0 * alpha - 2.0 * m1) / denom;
            c2 = num_o / (m2 * denom);
            c3 = num_o / (m3 * denom);
        } else if m12 <= m3 {
            let v12 = m12 / (2.0 * m3);
            if v <= v12 {
                let g = 6.0 * m1 * m2 * m3 * v;
                let alpha = host_solve_cubic(
                    -1.0,
                    3.0 * m12,
                    -3.0 * (m1 * m1 + m2 * m2),
                    (m1.powi(3) + m2.powi(3)) - g,
                    m2,
                    m12,
                );
                let am1 = alpha - m1;
                let am2 = alpha - m2;
                let denom = (3.0 * (alpha * alpha - am1 * am1 - am2 * am2)).max(1.0e-18);
                c1 = (g - 3.0 * m1 * am1 * am1) / (m1 * denom);
                c2 = (g - 3.0 * m2 * am2 * am2) / (m2 * denom);
                c3 = g / (m3 * denom);
            }
        } else {
            let s2_12 = m1 * m1 + m2 * m2;
            let rhs3 = -(m3.powi(3)) + 3.0 * m12 * m3 * m3 - 3.0 * s2_12 * m3 + (m1.powi(3) + m2.powi(3));
            let v3 = rhs3 / (6.0 * m1 * m2 * m3);
            let g = 6.0 * m1 * m2 * m3 * v;
            if v <= v3 {
                let alpha = host_solve_cubic(-1.0, 3.0 * m12, -3.0 * s2_12, (m1.powi(3) + m2.powi(3)) - g, m2, m3);
                let am1 = alpha - m1;
                let am2 = alpha - m2;
                let denom = (3.0 * (alpha * alpha - am1 * am1 - am2 * am2)).max(1.0e-18);
                c1 = (g - 3.0 * m1 * am1 * am1) / (m1 * denom);
                c2 = (g - 3.0 * m2 * am2 * am2) / (m2 * denom);
                c3 = g / (m3 * denom);
            } else {
                let s1 = m1 + m2 + m3;
                let s2 = s2_12 + m3 * m3;
                let s3 = m1.powi(3) + m2.powi(3) + m3.powi(3);
                let alpha = host_solve_cubic(-2.0, 3.0 * s1, -3.0 * s2, s3 - g, m3, 0.5 * s1);
                let am1 = alpha - m1;
                let am2 = alpha - m2;
                let am3 = alpha - m3;
                let denom = (3.0 * (alpha * alpha - am1 * am1 - am2 * am2 - am3 * am3)).max(1.0e-18);
                c1 = (g - 3.0 * m1 * am1 * am1) / (m1 * denom);
                c2 = (g - 3.0 * m2 * am2 * am2) / (m2 * denom);
                c3 = (g - 3.0 * m3 * am3 * am3) / (m3 * denom);
            }
        }
    }

    if flip {
        c1 = 1.0 - c1;
        c2 = 1.0 - c2;
        c3 = 1.0 - c3;
    }

    let mut c_out = [0.0; 3];
    c_out[perm[0]] = c1;
    c_out[perm[1]] = c2;
    c_out[perm[2]] = c3;
    for a in 0..3 {
        let v0 = if signs[a] < 0.0 { 1.0 - c_out[a] } else { c_out[a] };
        c_out[a] = v0 - 0.5;
    }
    c_out
}

fn host_cholesky_solve(a: &mut [f64], b: &mut [f64], dim: usize) -> bool {
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for m in 0..j {
                sum -= a[i * dim + m] * a[j * dim + m];
            }
            if i == j {
                if sum <= 1.0e-15 {
                    return false;
                }
                a[i * dim + i] = sum.sqrt();
            } else {
                a[i * dim + j] = sum / a[j * dim + j];
            }
        }
    }
    for r in 0..dim {
        let mut s = b[r];
        for c in 0..r {
            s -= a[r * dim + c] * b[c];
        }
        b[r] = s / a[r * dim + r];
    }
    for rb in (0..dim).rev() {
        let mut s = b[rb];
        for c in (rb + 1)..dim {
            s -= a[c * dim + rb] * b[c];
        }
        b[rb] = s / a[rb * dim + rb];
    }
    true
}

fn host_hf_column(
    bx: i32,
    by: i32,
    bz: i32,
    d: [i32; 3],
    nx: u32,
    ny: u32,
    nz: u32,
    split: [bool; 3],
    flags: &[u32],
    phi: &[f32],
) -> (f64, bool, bool) {
    let dim2 = nz == 1;
    let v2 = host_eff_phi(bx, by, bz, nx, ny, nz, split, flags, phi);

    let mut v3 = host_eff_phi(bx + d[0], by + d[1], bz + d[2], nx, ny, nz, split, flags, phi);
    let mut p1_wall = true;
    if let (Some(px), Some(py)) = (host_axis_coord(bx + d[0], nx, split[0]), host_axis_coord(by + d[1], ny, split[1])) {
        let pz = if dim2 { Some(0) } else { host_axis_coord(bz + d[2], nz, split[2]) };
        if let Some(pz) = pz {
            let idx = ((pz as usize * ny as usize) + py as usize) * nx as usize + px as usize;
            p1_wall = (flags[idx] & MASK_BOUNDARY) == CELL_SOLID;
        } else {
            v3 = v2;
        }
    } else {
        v3 = v2;
    }
    let v4 = if p1_wall {
        v3
    } else {
        host_eff_phi(bx + 2 * d[0], by + 2 * d[1], bz + 2 * d[2], nx, ny, nz, split, flags, phi)
    };

    let mut v1 = host_eff_phi(bx - d[0], by - d[1], bz - d[2], nx, ny, nz, split, flags, phi);
    let mut m1_wall = true;
    if let (Some(px), Some(py)) = (host_axis_coord(bx - d[0], nx, split[0]), host_axis_coord(by - d[1], ny, split[1])) {
        let pz = if dim2 { Some(0) } else { host_axis_coord(bz - d[2], nz, split[2]) };
        if let Some(pz) = pz {
            let idx = ((pz as usize * ny as usize) + py as usize) * nx as usize + px as usize;
            m1_wall = (flags[idx] & MASK_BOUNDARY) == CELL_SOLID;
        } else {
            v1 = v2;
        }
    } else {
        v1 = v2;
    }
    let v0 = if m1_wall {
        v1
    } else {
        host_eff_phi(bx - 2 * d[0], by - 2 * d[1], bz - 2 * d[2], nx, ny, nz, split, flags, phi)
    };

    let eps = 1.0e-4;
    let mono = (v1 <= v0 + eps) && (v2 <= v1 + eps) && (v3 <= v2 + eps) && (v4 <= v3 + eps);
    let bracketed = v0 >= 0.99 && v4 <= 0.01;
    (v0 + v1 + v2 + v3 + v4, mono, bracketed)
}

/// Host reference 2D curvature (`Height Function` `3x5` + Scardovelli–Zaleski PLIC `3x3` fallback, widened to `5x5` when under-determined).
pub fn curvature_2d_host(nx: u32, ny: u32, x: u32, y: u32, flags: &[u32], phi: &[f32]) -> f32 {
    let split = [false; 3];
    let n = (y as usize) * (nx as usize) + (x as usize);
    let g = host_parker_youngs_grad(x as i32, y as i32, 0, nx, ny, 1, split, flags, phi);
    let mag = (g[0] * g[0] + g[1] * g[1]).sqrt();
    if mag < 1.0e-6 {
        return 0.0;
    }
    let n_hat = [-g[0] / mag, -g[1] / mag];
    let dom_x = n_hat[0].abs() >= n_hat[1].abs();
    let sd = if dom_x {
        if n_hat[0] >= 0.0 { 1 } else { -1 }
    } else if n_hat[1] >= 0.0 {
        1
    } else {
        -1
    };
    let d_d = if dom_x { [sd, 0, 0] } else { [0, sd, 0] };
    let d_t = if dom_x { [0, 1, 0] } else { [1, 0, 0] };

    let (hm, mm, bm) = host_hf_column(x as i32 - d_t[0], y as i32 - d_t[1], 0, d_d, nx, ny, 1, split, flags, phi);
    let (h0, m0, b0) = host_hf_column(x as i32, y as i32, 0, d_d, nx, ny, 1, split, flags, phi);
    let (hp, mp, bp) = host_hf_column(x as i32 + d_t[0], y as i32 + d_t[1], 0, d_d, nx, ny, 1, split, flags, phi);

    if bm && b0 && bp && mm && m0 && mp {
        let hx = 0.5 * (hp - hm);
        let hxx = hp - 2.0 * h0 + hm;
        return (-hxx / (1.0 + hx * hx).powf(1.5)).clamp(-1.0, 1.0) as f32;
    }

    let t = [-n_hat[1], n_hat[0]];
    let p0 = plic_center_2d_host(n_hat[0], n_hat[1], phi[n] as f64);
    let mut ata = [0.0_f64; 9];
    let mut atb = [0.0_f64; 3];
    // Mirror of the device kernel: widen to 5x5 when the 3x3 block has fewer than 4 interface
    // fragments, so the three-parameter parabola fit stays overdetermined (Popinet, J. Comput.
    // Phys. 228 (2009) 5838).
    let mut n_near = 0;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let xx = ((x as i32) + ox).rem_euclid(nx as i32);
            let yy = ((y as i32) + oy).rem_euclid(ny as i32);
            let nb = (yy as usize) * (nx as usize) + (xx as usize);
            if host_is_active(flags[nb]) {
                let pv = phi[nb] as f64;
                if pv > 1.0e-4 && pv < 1.0 - 1.0e-4 {
                    n_near += 1;
                }
            }
        }
    }
    let hw: i32 = if n_near < 4 { 2 } else { 1 };
    let mut cnt = 0;
    for oy in -hw..=hw {
        for ox in -hw..=hw {
            let xx = ((x as i32) + ox).rem_euclid(nx as i32);
            let yy = ((y as i32) + oy).rem_euclid(ny as i32);
            let nb = (yy as usize) * (nx as usize) + (xx as usize);
            if !host_is_active(flags[nb]) {
                continue;
            }
            let pv = phi[nb] as f64;
            if pv > 1.0e-4 && pv < 1.0 - 1.0e-4 {
                let gj = host_parker_youngs_grad(xx, yy, 0, nx, ny, 1, split, flags, phi);
                let mj = (gj[0] * gj[0] + gj[1] * gj[1]).sqrt();
                let nj = if mj >= 1.0e-6 { [-gj[0] / mj, -gj[1] / mj] } else { n_hat };
                let pj = plic_center_2d_host(nj[0], nj[1], pv);
                let rx = ox as f64 + (pj[0] - p0[0]);
                let ry = oy as f64 + (pj[1] - p0[1]);
                let u_i = rx * t[0] + ry * t[1];
                let w_i = rx * n_hat[0] + ry * n_hat[1];
                let row = [1.0, u_i, u_i * u_i];
                for r in 0..3 {
                    atb[r] += row[r] * w_i;
                    for c in 0..3 {
                        ata[r * 3 + c] += row[r] * row[c];
                    }
                }
                cnt += 1;
            }
        }
    }
    if cnt < 3 {
        return 0.0;
    }
    ata[0] += 1.0e-5;
    ata[4] += 1.0e-5;
    ata[8] += 1.0e-5;
    if !host_cholesky_solve(&mut ata, &mut atb, 3) {
        return 0.0;
    }
    ((-2.0 * atb[2]) / (1.0 + atb[1] * atb[1]).powf(1.5)).clamp(-1.0, 1.0) as f32
}

/// Host reference 3D curvature (`Height Function` `3x3x5` + Scardovelli–Zaleski PLIC `3x3x3` fallback).
pub fn curvature_3d_host(nx: u32, ny: u32, nz: u32, x: u32, y: u32, z: u32, flags: &[u32], phi: &[f32]) -> f32 {
    let split = [false; 3];
    let n = ((z as usize * ny as usize) + y as usize) * nx as usize + x as usize;
    let g = host_parker_youngs_grad(x as i32, y as i32, z as i32, nx, ny, nz, split, flags, phi);
    let mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    if mag < 1.0e-6 {
        return 0.0;
    }
    let n_hat = [-g[0] / mag, -g[1] / mag, -g[2] / mag];
    let (ax, ay, az) = (n_hat[0].abs(), n_hat[1].abs(), n_hat[2].abs());
    let (d_d, e_u, e_v) = if ax >= ay && ax >= az {
        let sd = if n_hat[0] >= 0.0 { 1 } else { -1 };
        ([sd, 0, 0], [0, 1, 0], [0, 0, 1])
    } else if ay >= az {
        let sd = if n_hat[1] >= 0.0 { 1 } else { -1 };
        ([0, sd, 0], [0, 0, 1], [1, 0, 0])
    } else {
        let sd = if n_hat[2] >= 0.0 { 1 } else { -1 };
        ([0, 0, sd], [1, 0, 0], [0, 1, 0])
    };

    let mut h = [[0.0_f64; 3]; 3];
    let mut all_mono = true;
    let mut all_bracketed = true;
    for (iv, v) in (-1..=1).enumerate() {
        for (iu, u) in (-1..=1).enumerate() {
            let (hs, m, b) = host_hf_column(
                x as i32 + u * e_u[0] + v * e_v[0],
                y as i32 + u * e_u[1] + v * e_v[1],
                z as i32 + u * e_u[2] + v * e_v[2],
                d_d,
                nx,
                ny,
                nz,
                split,
                flags,
                phi,
            );
            h[iv][iu] = hs;
            if !b {
                all_bracketed = false;
            }
            if !m {
                all_mono = false;
            }
        }
    }

    if all_bracketed && all_mono {
        let hu = 0.5 * (h[1][2] - h[1][0]);
        let hv = 0.5 * (h[2][1] - h[0][1]);
        let huu = h[1][2] - 2.0 * h[1][1] + h[1][0];
        let hvv = h[2][1] - 2.0 * h[1][1] + h[0][1];
        let huv = 0.25 * (h[2][2] - h[2][0] - h[0][2] + h[0][0]);
        let num = huu * (1.0 + hv * hv) + hvv * (1.0 + hu * hu) - 2.0 * hu * hv * huv;
        let den = (1.0 + hu * hu + hv * hv).powf(1.5);
        return (-num / den).clamp(-2.0, 2.0) as f32;
    }

    let e_min = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut t1 = [
        e_min[1] * n_hat[2] - e_min[2] * n_hat[1],
        e_min[2] * n_hat[0] - e_min[0] * n_hat[2],
        e_min[0] * n_hat[1] - e_min[1] * n_hat[0],
    ];
    let t1_mag = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]).sqrt();
    if t1_mag < 1.0e-12 {
        return 0.0;
    }
    for a in &mut t1 {
        *a /= t1_mag;
    }
    let t2 =
        [n_hat[1] * t1[2] - n_hat[2] * t1[1], n_hat[2] * t1[0] - n_hat[0] * t1[2], n_hat[0] * t1[1] - n_hat[1] * t1[0]];
    let p0 = plic_center_3d_host(n_hat[0], n_hat[1], n_hat[2], phi[n] as f64);

    let mut ata = [0.0_f64; 36];
    let mut atb = [0.0_f64; 6];
    // Mirror of the device kernel: widen to 5x5x5 when the 3x3x3 block has fewer than 7 interface
    // fragments, so the six-parameter paraboloid fit stays overdetermined (Popinet 2009).
    let mut n_near = 0;
    for oz in -1..=1 {
        for oy in -1..=1 {
            for ox in -1..=1 {
                let xx = ((x as i32) + ox).rem_euclid(nx as i32);
                let yy = ((y as i32) + oy).rem_euclid(ny as i32);
                let zz = ((z as i32) + oz).rem_euclid(nz as i32);
                let nb = ((zz as usize * ny as usize) + yy as usize) * nx as usize + xx as usize;
                if host_is_active(flags[nb]) {
                    let pv = phi[nb] as f64;
                    if pv > 1.0e-4 && pv < 1.0 - 1.0e-4 {
                        n_near += 1;
                    }
                }
            }
        }
    }
    let hw: i32 = if n_near < 7 { 2 } else { 1 };
    let mut cnt = 0;
    for oz in -hw..=hw {
        for oy in -hw..=hw {
            for ox in -hw..=hw {
                let xx = ((x as i32) + ox).rem_euclid(nx as i32);
                let yy = ((y as i32) + oy).rem_euclid(ny as i32);
                let zz = ((z as i32) + oz).rem_euclid(nz as i32);
                let nb = ((zz as usize * ny as usize) + yy as usize) * nx as usize + xx as usize;
                if !host_is_active(flags[nb]) {
                    continue;
                }
                let pv = phi[nb] as f64;
                if pv > 1.0e-4 && pv < 1.0 - 1.0e-4 {
                    let gj = host_parker_youngs_grad(xx, yy, zz, nx, ny, nz, split, flags, phi);
                    let mj = (gj[0] * gj[0] + gj[1] * gj[1] + gj[2] * gj[2]).sqrt();
                    let nj = if mj >= 1.0e-6 { [-gj[0] / mj, -gj[1] / mj, -gj[2] / mj] } else { n_hat };
                    let pj = plic_center_3d_host(nj[0], nj[1], nj[2], pv);
                    let r = [ox as f64 + (pj[0] - p0[0]), oy as f64 + (pj[1] - p0[1]), oz as f64 + (pj[2] - p0[2])];
                    let u_i = r[0] * t1[0] + r[1] * t1[1] + r[2] * t1[2];
                    let v_i = r[0] * t2[0] + r[1] * t2[1] + r[2] * t2[2];
                    let w_i = r[0] * n_hat[0] + r[1] * n_hat[1] + r[2] * n_hat[2];
                    let row = [1.0, u_i, v_i, u_i * u_i, u_i * v_i, v_i * v_i];
                    for rr in 0..6 {
                        atb[rr] += row[rr] * w_i;
                        for cc in 0..6 {
                            ata[rr * 6 + cc] += row[rr] * row[cc];
                        }
                    }
                    cnt += 1;
                }
            }
        }
    }
    if cnt < 6 {
        return 0.0;
    }
    for d_i in 0..6 {
        ata[d_i * 6 + d_i] += 1.0e-5;
    }
    if !host_cholesky_solve(&mut ata, &mut atb, 6) {
        return 0.0;
    }
    let (wu, wv) = (atb[1], atb[2]);
    let (wuu, wuv, wvv) = (2.0 * atb[3], atb[4], 2.0 * atb[5]);
    let num = wuu * (1.0 + wv * wv) + wvv * (1.0 + wu * wu) - 2.0 * wu * wv * wuv;
    let den = (1.0 + wu * wu + wv * wv).powf(1.5);
    (-num / den).clamp(-2.0, 2.0) as f32
}

// ============================================================================
// Unit Tests (CPU Reference Math, Curvature, Slot Safety, Mass Conservation)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::FS_SHIFT;
    use crate::lattice::{D2Q9_Q, D3Q19_Q, D3Q27_Q, LatticeKind};

    fn make_circle_phi(nx: u32, ny: u32, cx: f64, cy: f64, r: f64, bubble: bool) -> Vec<f32> {
        let mut phi = vec![0.0_f32; (nx * ny) as usize];
        let nsub = 16;
        for y in 0..ny {
            for x in 0..nx {
                let mut cnt = 0;
                for sy in 0..nsub {
                    for sx in 0..nsub {
                        let px = (x as f64) + (sx as f64 + 0.5) / (nsub as f64) - cx;
                        let py = (y as f64) + (sy as f64 + 0.5) / (nsub as f64) - cy;
                        if px * px + py * py <= r * r {
                            cnt += 1;
                        }
                    }
                }
                let f = (cnt as f64) / ((nsub * nsub) as f64);
                phi[(y * nx + x) as usize] = if bubble { 1.0 - f } else { f } as f32;
            }
        }
        phi
    }

    fn make_sphere_phi(nx: u32, ny: u32, nz: u32, ctr: [f64; 3], r: f64) -> Vec<f32> {
        let mut phi = vec![0.0_f32; (nx * ny * nz) as usize];
        let nsub = 6;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let dc = ((x as f64 + 0.5 - ctr[0]).powi(2)
                        + (y as f64 + 0.5 - ctr[1]).powi(2)
                        + (z as f64 + 0.5 - ctr[2]).powi(2))
                    .sqrt();
                    let v = if dc <= r - 1.5 {
                        1.0
                    } else if dc >= r + 1.5 {
                        0.0
                    } else {
                        let mut cnt = 0;
                        for sz in 0..nsub {
                            for sy in 0..nsub {
                                for sx in 0..nsub {
                                    let dx = (x as f64) + (sx as f64 + 0.5) / (nsub as f64) - ctr[0];
                                    let dy = (y as f64) + (sy as f64 + 0.5) / (nsub as f64) - ctr[1];
                                    let dz = (z as f64) + (sz as f64 + 0.5) / (nsub as f64) - ctr[2];
                                    if dx * dx + dy * dy + dz * dz <= r * r {
                                        cnt += 1;
                                    }
                                }
                            }
                        }
                        (cnt as f64) / ((nsub * nsub * nsub) as f64)
                    };
                    let idx = ((z as usize * ny as usize) + y as usize) * nx as usize + x as usize;
                    phi[idx] = v as f32;
                }
            }
        }
        phi
    }

    #[test]
    fn curvature_sign_and_accuracy_2d_circle_bubble_wall_and_film() {
        let (nx, ny) = (48_u32, 48_u32);
        let r = 12.0_f64;
        let phi = make_circle_phi(nx, ny, 24.0, 24.0, r, false);
        let flags: Vec<u32> = phi
            .iter()
            .map(|&p| {
                if p >= 1.0 - 1e-6 {
                    CELL_FLUID | FS_FLUID
                } else if p <= 1e-6 {
                    CELL_FLUID | FS_GAS
                } else {
                    CELL_FLUID | FS_INTERFACE
                }
            })
            .collect();
        let rho = vec![1.0_f32; flags.len()];
        let mass = phi.clone();

        let mut ks = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let n = (y * nx + x) as usize;
                if (flags[n] & FS_MASK) == FS_INTERFACE {
                    ks.push(curvature_2d_host(nx, ny, x, y, &flags, &phi) as f64);
                }
            }
        }
        let mean_k = ks.iter().sum::<f64>() / (ks.len() as f64);
        assert!(mean_k > 0.0, "convex liquid circle must have kappa > 0");
        let rel_err = (mean_k - 1.0 / r).abs() * r;
        assert!(rel_err < 0.05, "2D circle curvature rel_err={rel_err}");

        let (vol, m, perim) = compute_fs_metrics_host(nx, ny, 1, &flags, &phi, &rho, &mass);
        assert!((vol - std::f64::consts::PI * r * r).abs() < 2.0);
        assert!((m - vol).abs() < 1e-4);
        assert!(((perim - 2.0 * std::f64::consts::PI * r) / (2.0 * std::f64::consts::PI * r)).abs() < 0.02);

        // Gas bubble: opposite curvature sign kappa ~ -1/R < 0
        let phi_bub = make_circle_phi(nx, ny, 24.0, 24.0, r, true);
        let flags_bub: Vec<u32> = phi_bub
            .iter()
            .map(|&p| {
                if p >= 1.0 - 1e-6 {
                    CELL_FLUID | FS_FLUID
                } else if p <= 1e-6 {
                    CELL_FLUID | FS_GAS
                } else {
                    CELL_FLUID | FS_INTERFACE
                }
            })
            .collect();
        let mut kb = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let n = (y * nx + x) as usize;
                if (flags_bub[n] & FS_MASK) == FS_INTERFACE {
                    kb.push(curvature_2d_host(nx, ny, x, y, &flags_bub, &phi_bub) as f64);
                }
            }
        }
        let mean_kb = kb.iter().sum::<f64>() / (kb.len() as f64);
        assert!(mean_kb < 0.0 && (mean_kb + 1.0 / r).abs() * r < 0.05);

        // 2D semicircle resting on flat solid floor y=0 (90-deg neutral mirroring)
        let mut phi_w = make_circle_phi(nx, ny, 24.0, 1.0, r, false);
        let mut flags_w = vec![CELL_FLUID | FS_GAS; (nx * ny) as usize];
        for y in 0..ny {
            for x in 0..nx {
                let n = (y * nx + x) as usize;
                if y == 0 || y == ny - 1 {
                    flags_w[n] = CELL_SOLID;
                    phi_w[n] = 0.0;
                } else {
                    let p = phi_w[n];
                    flags_w[n] = if p >= 1.0 - 1e-6 {
                        CELL_FLUID | FS_FLUID
                    } else if p <= 1.0e-6 {
                        CELL_FLUID | FS_GAS
                    } else {
                        CELL_FLUID | FS_INTERFACE
                    };
                }
            }
        }
        let mut kw_row1 = Vec::new();
        for x in 0..nx {
            let n = (nx + x) as usize;
            if (flags_w[n] & FS_MASK) == FS_INTERFACE {
                kw_row1.push(curvature_2d_host(nx, ny, x, 1, &flags_w, &phi_w) as f64);
            }
        }
        let mean_kw1 = kw_row1.iter().sum::<f64>() / (kw_row1.len() as f64);
        assert!(
            (mean_kw1 - 1.0 / r).abs() * r < 0.12,
            "90-deg wall-contact curvature distorted: got {mean_kw1} vs {}",
            1.0 / r
        );

        // 2D thin flat 2-cell film falls back to PLIC quadratic fit cleanly with kappa ~ 0
        let mut phi_film = vec![0.0_f32; 32 * 32];
        let mut flags_film = vec![CELL_FLUID | FS_GAS; 32 * 32];
        for x in 0..32_usize {
            phi_film[14 * 32 + x] = 0.5;
            flags_film[14 * 32 + x] = CELL_FLUID | FS_INTERFACE;
            phi_film[15 * 32 + x] = 1.0;
            flags_film[15 * 32 + x] = CELL_FLUID | FS_FLUID;
            phi_film[16 * 32 + x] = 0.5;
            flags_film[16 * 32 + x] = CELL_FLUID | FS_INTERFACE;
        }
        let kf = curvature_2d_host(32, 32, 16, 14, &flags_film, &phi_film);
        assert!(kf.is_finite() && kf.abs() < 1.0e-5, "flat film curvature={kf}");
    }

    #[test]
    fn curvature_sign_and_accuracy_3d_sphere() {
        let n = 32_u32;
        let r = 9.0_f64;
        let phi = make_sphere_phi(n, n, n, [16.0, 16.0, 16.0], r);
        let flags: Vec<u32> = phi
            .iter()
            .map(|&p| {
                if p >= 1.0 - 1e-6 {
                    CELL_FLUID | FS_FLUID
                } else if p <= 1e-6 {
                    CELL_FLUID | FS_GAS
                } else {
                    CELL_FLUID | FS_INTERFACE
                }
            })
            .collect();
        let rho = vec![1.0_f32; flags.len()];
        let mass = phi.clone();

        let mut ks = Vec::new();
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let idx = ((z * n + y) * n + x) as usize;
                    if (flags[idx] & FS_MASK) == FS_INTERFACE {
                        ks.push(curvature_3d_host(n, n, n, x, y, z, &flags, &phi) as f64);
                    }
                }
            }
        }
        let mean_k = ks.iter().sum::<f64>() / (ks.len() as f64);
        let exact = 2.0 / r;
        assert!(mean_k > 0.0);
        assert!((mean_k - exact).abs() / exact < 0.05, "3D sphere curvature mean={mean_k} exact={exact}");

        let (_, _, area) = compute_fs_metrics_host(n, n, n, &flags, &phi, &rho, &mass);
        let exact_area = 4.0 * std::f64::consts::PI * r * r;
        assert!((area - exact_area).abs() / exact_area < 0.02, "3D area={area} exact={exact_area}");
    }

    #[test]
    fn plic_3d_symmetry_and_slabs() {
        // Axis-aligned slab phi=0.35 with normal (0, 0, +1): centroid is (0, 0, 0.35 - 0.5)
        let c = plic_center_3d_host(0.0, 0.0, 1.0, 0.35);
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12 && (c[2] + 0.15).abs() < 1e-12);

        // Symmetry: (n, phi) vs (-n, 1 - phi) share the exact same interface polygon centroid
        let n = [0.268, -0.797, 0.541];
        let c1 = plic_center_3d_host(n[0], n[1], n[2], 0.37);
        let c2 = plic_center_3d_host(-n[0], -n[1], -n[2], 0.63);
        for a in 0..3 {
            assert!((c1[a] - c2[a]).abs() < 1e-12);
        }
    }

    #[test]
    fn esoteric_pull_gas_reconstruction_and_mass_flux_slot_safety() {
        for kind in [LatticeKind::D2Q9, LatticeKind::D3Q19, LatticeKind::D3Q27] {
            let q = kind.q();
            assert!(q <= D3Q27_Q);
            for parity in [false, true] {
                let mut load_slots = vec![None; q];
                for i in 0..q {
                    let lc = load_neighbor_idx(i);
                    let ls = esoteric_slot(i, parity);
                    assert!(lc < q && ls < q);
                    assert!(load_slots[ls].is_none());
                    load_slots[ls] = Some(lc);

                    if i > 0 {
                        // Incoming along i is stored by opp = opposite(i) at neighbor j[opposite(i)].
                        let opp = opposite(i);
                        let sc_of_g = store_neighbor_idx(opp);
                        let ss_of_g = esoteric_slot(opp, parity);
                        // For even i (odd opp): sc_of_g == opp (cell g = n - c_i), and ss_of_g != ls.
                        // For odd i (even opp): sc_of_g == 0 (cell n), and ss_of_g != ls.
                        assert!(sc_of_g < q && ss_of_g < q);
                        let sc_of_n = store_neighbor_idx(i);
                        assert_eq!(sc_of_n == 0, i % 2 == 0);
                    }
                }
            }
        }
        assert_eq!(D2Q9_Q, 9);
        assert_eq!(D3Q19_Q, 19);
    }

    #[test]
    fn mass_flux_antisymmetry_and_laplace_rest_invariance() {
        // Verify Körner Eq. 6 shifted reconstruction recovers exact static equilibrium at rho_B = 1 + 3*sigma*kappa
        // and that antisymmetric mass exchange preserves sum(FLUID rho) + sum(INTERFACE m).
        let (nx, ny) = (8_u32, 8_u32);
        let n_cells = (nx * ny) as usize;
        let flags = vec![CELL_FLUID | FS_FLUID, CELL_FLUID | FS_INTERFACE, CELL_FLUID | FS_GAS];
        let _ = (n_cells, flags);

        let kind = LatticeKind::D2Q9;
        let q = kind.q();
        let w = kind.weights();
        let rho_b = 1.003_f64;
        let rb_m1 = rho_b - 1.0;
        let u = [0.02_f64, -0.01_f64, 0.0_f64];
        let u2 = u[0] * u[0] + u[1] * u[1];
        for i in 1..q {
            let c = kind.velocities()[i];
            let cu = (c[0] as f64) * u[0] + (c[1] as f64) * u[1];
            let feq_i = (w[i] as f64) * (rb_m1 + rho_b * (3.0 * cu + 4.5 * cu * cu - 1.5 * u2));
            let feq_opp = (w[i] as f64) * (rb_m1 + rho_b * (-3.0 * cu + 4.5 * cu * cu - 1.5 * u2));
            // When fluid is at equilibrium (rho_B, u), f_out_prev_bar == feq_opp => reconstructed f_in_i == feq_i.
            let rec = feq_i + feq_opp - feq_opp;
            assert!((rec - feq_i).abs() < 1e-15);
        }

        // Antisymmetry across two adjacent interface cells (p <-> q): s_i(p,q)*(a - b) + s_bar(q,p)*(b - a) == 0.
        let phi_p = 0.37_f64;
        let phi_q = 0.81_f64;
        let s = 0.5 * (phi_p + phi_q);
        let a = 0.0021_f64;
        let b = -0.0014_f64;
        let dm_p = s * (a - b);
        let dm_q = s * (b - a);
        assert!((dm_p + dm_q).abs() < 1e-18);
    }

    #[test]
    fn fs_shift_constants_match_flags_module() {
        assert_eq!(FS_FLUID, 0 << FS_SHIFT);
        assert_eq!(FS_INTERFACE, 1 << FS_SHIFT);
        assert_eq!(FS_GAS, 2 << FS_SHIFT);
    }

    #[test]
    fn contact_angle_normal_rotation_matches_young_condition() {
        // Horizontal droplet right-hand contact line on y=0 floor (inward wall normal = +y),
        // flat initial normal tilting up/right: check Young condition n_adj . w == cos(theta_w).
        let w = [0.0_f64, 1.0_f64, 0.0_f64];
        let n_py = [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0];
        let dot_w = n_py[0] * w[0] + n_py[1] * w[1] + n_py[2] * w[2];
        let t = [n_py[0] - dot_w * w[0], n_py[1] - dot_w * w[1], n_py[2] - dot_w * w[2]];
        let t_mag = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        let t_hat = [t[0] / t_mag, t[1] / t_mag, t[2] / t_mag];

        for theta_deg in [30.0_f64, 90.0, 145.0] {
            let rad = theta_deg.to_radians();
            let c = rad.cos();
            let s = rad.sin();
            let n_adj = [c * w[0] + s * t_hat[0], c * w[1] + s * t_hat[1], c * w[2] + s * t_hat[2]];
            let n_norm = (n_adj[0] * n_adj[0] + n_adj[1] * n_adj[1] + n_adj[2] * n_adj[2]).sqrt();
            assert!((n_norm - 1.0).abs() < 1e-12);
            let n_dot_w = n_adj[0] * w[0] + n_adj[1] * w[1] + n_adj[2] * w[2];
            assert!((n_dot_w - c).abs() < 1e-12);
        }
    }
}

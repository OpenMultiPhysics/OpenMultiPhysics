//! Box-filtered 2D `SLICE` (`FIELD`) and 3D `VOLUME` output builders (`lbm/PROTOCOL.md`).

use crate::flags::is_solid;

/// Active `SLICE` plane configuration (`axis` in `{'x', 'y', 'z'}`).
#[derive(Clone, Copy, Debug)]
pub struct SliceConfig {
    pub axis: char,
    pub index: u32,
    pub w: u32,
    pub h: u32,
}

/// Active `VOLUME` output configuration.
#[derive(Clone, Copy, Debug)]
pub struct VolumeConfig {
    pub w: u32,
    pub h: u32,
    pub d: u32,
}

/// Returns `(pa, pb, pn)` for a slice normal to `axis`.
#[inline]
pub const fn plane_size(axis: char, nx: u32, ny: u32, nz: u32) -> (u32, u32, u32) {
    match axis {
        'z' => (nx, ny, nz),
        'y' => (nx, nz, ny),
        _ => (ny, nz, nx),
    }
}

#[inline]
fn cell_idx(x: u32, y: u32, z: u32, nx: u32, ny: u32) -> usize {
    ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize)
}

#[inline]
fn plane_cell(axis: char, k: u32, a: u32, b: u32, nx: u32, ny: u32) -> usize {
    match axis {
        'z' => cell_idx(a, b, k, nx, ny),
        'y' => cell_idx(a, k, b, nx, ny),
        _ => cell_idx(k, a, b, nx, ny),
    }
}

#[inline]
fn plane_velocity(axis: char, n: usize, n_cells: usize, u: &[f32]) -> (f32, f32, f32) {
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2 * n_cells + n];
    match axis {
        'z' => (ux, uy, uz),
        'y' => (ux, uz, uy),
        _ => (uy, uz, ux),
    }
}

/// Builds the 6-plane `FIELD` payload (`u_a, u_b, u_n, rho, T, solid`), each plane `w * h`
/// row-major (`j * w + i`), box-filtered identically to `omp/cfd/omp_fluidx3d.cpp:1972`.
pub fn build_field_payload(
    slice: &SliceConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
) -> Vec<f32> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (pa, pb, _) = plane_size(slice.axis, nx, ny, nz);
    let (k, w, h) = (slice.index, slice.w, slice.h);
    let np = (w as usize) * (h as usize);
    let mut out = vec![0.0_f32; 6 * np];

    for j in 0..h {
        let b0 = ((j as u64) * (pb as u64) / (h as u64)) as u32;
        let b1 = (((j + 1) as u64) * (pb as u64) / (h as u64)) as u32;
        for i in 0..w {
            let a0 = ((i as u64) * (pa as u64) / (w as u64)) as u32;
            let a1 = (((i + 1) as u64) * (pa as u64) / (w as u64)) as u32;

            let mut f = [0.0_f64; 5];
            let mut s = [0.0_f64; 3];
            let mut t_all = 0.0_f64;
            let mut nf = 0_u64;
            let mut ns = 0_u64;

            for b in b0..b1 {
                for a in a0..a1 {
                    let n = plane_cell(slice.axis, k, a, b, nx, ny);
                    let (ua, ub, un) = plane_velocity(slice.axis, n, n_cells, u);
                    let tn = 1.0_f64; // non-thermal Phase 2
                    t_all += tn;
                    if is_solid(flags[n]) {
                        ns += 1;
                        s[0] += ua as f64;
                        s[1] += ub as f64;
                        s[2] += un as f64;
                    } else {
                        nf += 1;
                        f[0] += ua as f64;
                        f[1] += ub as f64;
                        f[2] += un as f64;
                        f[3] += rho[n] as f64;
                        f[4] += tn;
                    }
                }
            }

            let o = (j as usize) * (w as usize) + (i as usize);
            let nc = nf + ns;
            if nf > 0 {
                let inv = 1.0 / (nf as f64);
                for c in 0..5 {
                    out[c * np + o] = (f[c] * inv) as f32;
                }
            } else if ns > 0 {
                let inv = 1.0 / (ns as f64);
                for c in 0..3 {
                    out[c * np + o] = (s[c] * inv) as f32;
                }
                out[3 * np + o] = 1.0_f32;
                out[4 * np + o] = (t_all * inv) as f32;
            }
            out[5 * np + o] = if nc > 0 { (ns as f64 / nc as f64) as f32 } else { 0.0_f32 };
        }
    }

    out
}

/// Computes the box-filtered non-solid mean fill fraction `\varphi` plane (`w * h` `f32`) for `FIELD`
/// when `fs=1` (`0.0` in blocks that are all solid).
pub fn build_field_phi_plane(
    slice: &SliceConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    phi: &[f32],
) -> Vec<f32> {
    let (pa, pb, _) = plane_size(slice.axis, nx, ny, nz);
    let (k, w, h) = (slice.index, slice.w, slice.h);
    let mut out = vec![0.0_f32; (w as usize) * (h as usize)];
    for j in 0..h {
        let b0 = ((j as u64) * (pb as u64) / (h as u64)) as u32;
        let b1 = (((j + 1) as u64) * (pb as u64) / (h as u64)) as u32;
        for i in 0..w {
            let a0 = ((i as u64) * (pa as u64) / (w as u64)) as u32;
            let a1 = (((i + 1) as u64) * (pa as u64) / (w as u64)) as u32;
            let mut sum = 0.0_f64;
            let mut nf = 0_u64;
            for b in b0..b1 {
                for a in a0..a1 {
                    let n = plane_cell(slice.axis, k, a, b, nx, ny);
                    if !is_solid(flags[n]) {
                        sum += phi[n] as f64;
                        nf += 1;
                    }
                }
            }
            out[(j as usize) * (w as usize) + (i as usize)] = if nf > 0 {
                (sum / (nf as f64)) as f32
            } else {
                0.0_f32
            };
        }
    }
    out
}

/// Builds `FIELD` payload (`6` standard planes, plus optional `phi` plane when `phi.is_some()`).
#[allow(clippy::too_many_arguments)]
pub fn build_field_payload_with_phi(
    slice: &SliceConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    phi: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = build_field_payload(slice, nx, ny, nz, flags, rho, u);
    if let Some(p) = phi {
        out.extend_from_slice(&build_field_phi_plane(slice, nx, ny, nz, flags, p));
    }
    out
}

/// Builds the 6-volume `VOLUME` payload (`u_x, u_y, u_z, rho, T, solid`), each volume `w * h * d`
/// (`x` fastest, then `y`, then `z`), box-filtered identically to `omp/cfd/omp_fluidx3d.cpp:2038`.
pub fn build_volume_payload(
    vol: &VolumeConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
) -> Vec<f32> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (w, h, d) = (vol.w, vol.h, vol.d);
    let np = (w as usize) * (h as usize) * (d as usize);
    let mut out = vec![0.0_f32; 6 * np];

    for k in 0..d {
        let z0 = ((k as u64) * (nz as u64) / (d as u64)) as u32;
        let z1 = (((k + 1) as u64) * (nz as u64) / (d as u64)) as u32;
        for j in 0..h {
            let y0 = ((j as u64) * (ny as u64) / (h as u64)) as u32;
            let y1 = (((j + 1) as u64) * (ny as u64) / (h as u64)) as u32;
            for i in 0..w {
                let x0 = ((i as u64) * (nx as u64) / (w as u64)) as u32;
                let x1 = (((i + 1) as u64) * (nx as u64) / (w as u64)) as u32;

                let mut f = [0.0_f64; 5];
                let mut s = [0.0_f64; 3];
                let mut t_all = 0.0_f64;
                let mut nf = 0_u64;
                let mut ns = 0_u64;

                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let n = cell_idx(x, y, z, nx, ny);
                            let tn = 1.0_f64;
                            t_all += tn;
                            if is_solid(flags[n]) {
                                ns += 1;
                                s[0] += u[n] as f64;
                                s[1] += u[n_cells + n] as f64;
                                s[2] += u[2 * n_cells + n] as f64;
                            } else {
                                nf += 1;
                                f[0] += u[n] as f64;
                                f[1] += u[n_cells + n] as f64;
                                f[2] += u[2 * n_cells + n] as f64;
                                f[3] += rho[n] as f64;
                                f[4] += tn;
                            }
                        }
                    }
                }

                let o = ((k as usize) * (h as usize) + (j as usize)) * (w as usize) + (i as usize);
                let nc = nf + ns;
                if nf > 0 {
                    let inv = 1.0 / (nf as f64);
                    for c in 0..5 {
                        out[c * np + o] = (f[c] * inv) as f32;
                    }
                } else if ns > 0 {
                    let inv = 1.0 / (ns as f64);
                    for c in 0..3 {
                        out[c * np + o] = (s[c] * inv) as f32;
                    }
                    out[3 * np + o] = 1.0_f32;
                    out[4 * np + o] = (t_all * inv) as f32;
                }
                out[5 * np + o] = if nc > 0 { (ns as f64 / nc as f64) as f32 } else { 0.0_f32 };
            }
        }
    }

    out
}

/// Computes the box-filtered non-solid mean fill fraction `\varphi` volume (`w * h * d` `f32`) for
/// `VOLUME` when `fs=1` (`0.0` in blocks that are all solid).
pub fn build_volume_phi_volume(
    vol: &VolumeConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    phi: &[f32],
) -> Vec<f32> {
    let (w, h, d) = (vol.w, vol.h, vol.d);
    let mut out = vec![0.0_f32; (w as usize) * (h as usize) * (d as usize)];
    for k in 0..d {
        let z0 = ((k as u64) * (nz as u64) / (d as u64)) as u32;
        let z1 = (((k + 1) as u64) * (nz as u64) / (d as u64)) as u32;
        for j in 0..h {
            let y0 = ((j as u64) * (ny as u64) / (h as u64)) as u32;
            let y1 = (((j + 1) as u64) * (ny as u64) / (h as u64)) as u32;
            for i in 0..w {
                let x0 = ((i as u64) * (nx as u64) / (w as u64)) as u32;
                let x1 = (((i + 1) as u64) * (nx as u64) / (w as u64)) as u32;
                let mut sum = 0.0_f64;
                let mut nf = 0_u64;
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let n = cell_idx(x, y, z, nx, ny);
                            if !is_solid(flags[n]) {
                                sum += phi[n] as f64;
                                nf += 1;
                            }
                        }
                    }
                }
                let o = ((k as usize) * (h as usize) + (j as usize)) * (w as usize) + (i as usize);
                out[o] = if nf > 0 {
                    (sum / (nf as f64)) as f32
                } else {
                    0.0_f32
                };
            }
        }
    }
    out
}

/// Builds `VOLUME` payload (`6` standard volumes, plus optional `phi` volume when `phi.is_some()`).
#[allow(clippy::too_many_arguments)]
pub fn build_volume_payload_with_phi(
    vol: &VolumeConfig,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    phi: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = build_volume_payload(vol, nx, ny, nz, flags, rho, u);
    if let Some(p) = phi {
        out.extend_from_slice(&build_volume_phi_volume(vol, nx, ny, nz, flags, p));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::{CELL_FLUID, TYPE_S};

    #[test]
    fn field_payload_box_filter_handles_mixed_and_all_solid_blocks() {
        let (nx, ny, nz) = (4, 2, 1);
        let n_cells = 8;
        let mut flags = vec![CELL_FLUID; n_cells];
        flags[0] = TYPE_S;
        flags[1] = TYPE_S;
        flags[4] = TYPE_S;
        flags[5] = TYPE_S; // left 2x2 block is all solid
        let rho = vec![1.05_f32; n_cells];
        let mut u = vec![0.0_f32; 3 * n_cells];
        for i in 0..n_cells {
            u[i] = 0.1;
        }
        let slice = SliceConfig {
            axis: 'z',
            index: 0,
            w: 2,
            h: 1,
        };
        let out = build_field_payload(&slice, nx, ny, nz, &flags, &rho, &u);
        assert_eq!(out.len(), 12);
        // left block: all solid -> rho=1.0, solid=1.0
        assert_eq!(out[3 * 2], 1.0);
        assert_eq!(out[5 * 2], 1.0);
        // right block: all fluid -> rho=1.05, solid=0.0, ua=0.1
        assert!((out[1] - 0.1).abs() < 1e-6);
        assert!((out[3 * 2 + 1] - 1.05).abs() < 1e-6);
        assert_eq!(out[5 * 2 + 1], 0.0);
    }

    #[test]
    fn field_and_volume_phi_append_non_solid_mean_and_zero_all_solid() {
        let (nx, ny, nz) = (4, 2, 1);
        let n_cells = 8;
        let mut flags = vec![CELL_FLUID; n_cells];
        flags[0] = TYPE_S;
        flags[1] = TYPE_S;
        flags[4] = TYPE_S;
        flags[5] = TYPE_S; // left 2x2 block all solid
        flags[2] = TYPE_S; // mixed right block: one solid, three fluid
        let rho = vec![1.0_f32; n_cells];
        let u = vec![0.0_f32; 3 * n_cells];
        let phi = vec![0.9, 0.9, 0.9, 0.8, 0.9, 0.9, 0.4, 0.6];

        let slice = SliceConfig {
            axis: 'z',
            index: 0,
            w: 2,
            h: 1,
        };
        let out = build_field_payload_with_phi(&slice, nx, ny, nz, &flags, &rho, &u, Some(&phi));
        assert_eq!(out.len(), 7 * 2);
        assert_eq!(out[6 * 2], 0.0); // all-solid block -> 0.0
        let expected_right = (0.8_f64 + 0.4 + 0.6) / 3.0;
        assert!((out[6 * 2 + 1] as f64 - expected_right).abs() < 1e-6);

        let vol = VolumeConfig { w: 2, h: 1, d: 1 };
        let vout = build_volume_payload_with_phi(&vol, nx, ny, nz, &flags, &rho, &u, Some(&phi));
        assert_eq!(vout.len(), 7 * 2);
        assert_eq!(vout[6 * 2], 0.0);
        assert!((vout[6 * 2 + 1] as f64 - expected_right).abs() < 1e-6);
    }
}

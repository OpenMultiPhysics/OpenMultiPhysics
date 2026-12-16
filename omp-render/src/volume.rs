//! Scalar volumes on a regular grid (CFD domain frames, magnetic fields resampled from the FE mesh) and their GPU
//! form: one `R32Float` 3D texture plus a min / max per brick of [`BRICK`]³ cells. The path tracer marches them
//! (emission-absorption, delta tracking); GPU marching cubes (`render::geom`) reads the same texture and skips the
//! bricks whose range does not contain the iso level.
//!
//! Layout (fixed, shared by every consumer):
//! * sample (i, j, k) sits at the center of cell (i, j, k): world position `lo + (i + ½, j + ½, k + ½)·h`;
//! * linear index `(k·n[1] + j)·n[0] + i` (x fastest), equal to the texel (i, j, k) of the texture;
//! * `NaN` marks a cell without data (inside a solid); `range` is the finite min / max;
//! * brick (bi, bj, bk) covers the cells `b·BRICK ..= b·BRICK + BRICK` per axis (one cell of overlap on the high
//!   side, clamped to the grid), so a marching-cubes cell whose 8 corners straddle two bricks is inside the range of
//!   the brick of its lowest corner; linear brick index `(bk·nb[1] + bj)·nb[0] + bi`, `nb = ceil(n / BRICK)`;
//!   a brick with no finite value stores `[+inf, -inf]`.
//!
//! `R32Float` is not filterable on every adapter: shaders read it with `textureLoad` and interpolate themselves.

use super::accel::RenderSpace;
use super::device::RenderDevice;
use super::pt_scene::srgb_to_linear;
use super::scene::apply_cmap;
use super::util::buffer_with;
use omp_core::cfd::viz::{DomainViz, LiquidAppearance};
use omp_core::mag::viz::Mag3dViz;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use wbm::render::Colormap;

/// Edge of a brick in cells.
pub const BRICK: u32 = 8;

/// A scalar field sampled at the cell centers of a regular grid, in world coordinates (meters, Z up).
#[derive(Clone, Debug, Default)]
pub struct VolumeGrid {
    /// what the values are (legend), e.g. "speed [m/s]"
    pub name: String,
    /// cells per axis
    pub n: [u32; 3],
    /// world position of the grid's lower corner, cell size [m]
    pub lo: [f64; 3],
    pub h: [f64; 3],
    /// one value per cell, x fastest; NaN: no data
    pub values: Vec<f32>,
    /// finite min / max of `values` (`[0, 0]` without any)
    pub range: [f32; 2],
    /// bricks per axis and their [min, max]
    pub nb: [u32; 3],
    pub brick_minmax: Vec<[f32; 2]>,
}

impl VolumeGrid {
    /// A grid from its values (length `n[0]·n[1]·n[2]`); computes the range and the brick ranges.
    pub fn new(name: impl Into<String>, n: [u32; 3], lo: [f64; 3], h: [f64; 3], values: Vec<f32>) -> VolumeGrid {
        assert_eq!(
            values.len(),
            (n[0] as usize) * (n[1] as usize) * (n[2] as usize),
            "volume values do not match the grid"
        );
        let mut g = VolumeGrid { name: name.into(), n, lo, h, values, ..Default::default() };
        g.update_ranges();
        g
    }

    /// A grid from its values (length `n[0]·n[1]·n[2]`) without computing `range` or `brick_minmax`
    /// (avoids redundant brick scans when only CPU marching tetrahedra or point sampling consumes the grid).
    pub fn new_without_ranges(
        name: impl Into<String>,
        n: [u32; 3],
        lo: [f64; 3],
        h: [f64; 3],
        values: Vec<f32>,
    ) -> VolumeGrid {
        assert_eq!(
            values.len(),
            (n[0] as usize) * (n[1] as usize) * (n[2] as usize),
            "volume values do not match the grid"
        );
        VolumeGrid { name: name.into(), n, lo, h, values, ..Default::default() }
    }

    /// Recomputes `range`, `nb` and `brick_minmax` after `values` changed (same grid), in parallel over bricks.
    pub fn update_ranges(&mut self) {
        let n = self.n.map(|x| x as usize);
        let b = BRICK as usize;
        self.nb = self.n.map(|x| x.div_ceil(BRICK).max(1));
        let nb = self.nb.map(|x| x as usize);
        let nb_total = nb[0] * nb[1] * nb[2];
        let vals = &self.values;
        let mut out = vec![[f32::INFINITY, f32::NEG_INFINITY]; nb_total];
        if !vals.is_empty() && vals.len() == n[0] * n[1] * n[2] && n[0] > 0 && n[1] > 0 && n[2] > 0 {
            let nb0 = nb[0];
            let nb01 = nb0 * nb[1];
            out.par_iter_mut().enumerate().for_each(|(bidx, slot)| {
                let bk = bidx / nb01;
                let rem = bidx - bk * nb01;
                let bj = rem / nb0;
                let bi = rem - bj * nb0;
                let mut r = [f32::INFINITY, f32::NEG_INFINITY];
                let k_end = (bk * b + b + 1).min(n[2]);
                let j_end = (bj * b + b + 1).min(n[1]);
                let i_end = (bi * b + b + 1).min(n[0]);
                for k in bk * b..k_end {
                    let k_off = k * n[1];
                    for j in bj * b..j_end {
                        let row = (k_off + j) * n[0];
                        for i in bi * b..i_end {
                            let v = vals[row + i];
                            if v.is_finite() {
                                r[0] = r[0].min(v);
                                r[1] = r[1].max(v);
                            }
                        }
                    }
                }
                *slot = r;
            });
        }
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for r in &out {
            if r[0].is_finite() {
                lo = lo.min(r[0]);
                hi = hi.max(r[1]);
            }
        }
        self.range = if lo.is_finite() { [lo, hi] } else { [0.0, 0.0] };
        self.brick_minmax = out;
    }

    /// Value of cell (i, j, k).
    pub fn at(&self, i: u32, j: u32, k: u32) -> f32 {
        self.values[((k * self.n[1] + j) * self.n[0] + i) as usize]
    }

    /// World bounds of the grid.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.lo, [0, 1, 2].map(|a| self.lo[a] + self.h[a] * self.n[a] as f64))
    }
}

/// GPU memory one volume field may take before it is downsampled ([`VolumeGrid::fit_budget`]): `OMP_RENDER_VOLUME_MB`
/// megabytes (fractions allowed), default 512 (a 256³ grid takes 64 MiB; the `omp-lbm` helper may share the GPU).
pub fn volume_budget_bytes() -> u64 {
    let mb = std::env::var("OMP_RENDER_VOLUME_MB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|m| m.is_finite() && *m > 0.0)
        .unwrap_or(512.0);
    (mb * 1_048_576.0) as u64
}

/// Largest 3D texture edge every wgpu backend supports (the WebGPU default limit `max_texture_dimension_3d`).
pub const VOLUME_MAX_DIM: u32 = 2048;

impl VolumeGrid {
    /// The grid at half the resolution: each cell is the mean of the (up to) 2 x 2 x 2 cells it covers, cells without data
    /// (`NaN`) left out (`NaN` when none has data). Cell size doubles; the lower corner stays, so an odd count grows the
    /// bounds by one fine cell on that axis.
    pub fn downsampled2(&self) -> VolumeGrid {
        let n = self.n.map(|x| x as usize);
        let m = self.n.map(|x| x.div_ceil(2).max(1));
        let mu = m.map(|x| x as usize);
        let mut out = vec![f32::NAN; mu[0] * mu[1] * mu[2]];
        let vals = &self.values;
        if !vals.is_empty() && vals.len() == n[0] * n[1] * n[2] {
            let mu0 = mu[0];
            let mu1 = mu[1];
            out.par_chunks_mut(mu0).enumerate().for_each(|(row_idx, row)| {
                let k = row_idx / mu1;
                let j = row_idx - k * mu1;
                let kk_end = (2 * k + 2).min(n[2]);
                let jj_end = (2 * j + 2).min(n[1]);
                for (i, dst) in row.iter_mut().enumerate() {
                    let ii_end = (2 * i + 2).min(n[0]);
                    let (mut sum, mut cnt) = (0f64, 0u32);
                    for kk in 2 * k..kk_end {
                        let k_off = kk * n[1];
                        for jj in 2 * j..jj_end {
                            let base = (k_off + jj) * n[0];
                            for ii in 2 * i..ii_end {
                                let v = vals[base + ii];
                                if v.is_finite() {
                                    sum += v as f64;
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    if cnt > 0 {
                        *dst = (sum / cnt as f64) as f32;
                    }
                }
            });
        }
        VolumeGrid::new(self.name.clone(), m, self.lo, self.h.map(|h| 2.0 * h), out)
    }

    /// When the field takes more than `max_bytes` on the GPU (4 bytes per cell) or an axis has more than `max_dim` cells:
    /// the grid halved ([`Self::downsampled2`]) until it fits, and the number of halvings. `None` when it fits as it is.
    pub fn fit_budget(&self, max_bytes: u64, max_dim: u32) -> Option<(VolumeGrid, u32)> {
        let fits =
            |g: &VolumeGrid| 4 * g.values.len() as u64 <= max_bytes.max(4) && g.n.iter().all(|&x| x <= max_dim.max(1));
        if fits(self) {
            return None;
        }
        let mut g = self.downsampled2();
        let mut levels = 1;
        while !fits(&g) && g.n.iter().any(|&x| x > 1) {
            g = g.downsampled2();
            levels += 1;
        }
        Some((g, levels))
    }
}

/// A [`VolumeGrid`] on the GPU.
pub struct VolumeGpu {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// `array<vec2<f32>>`, one [min, max] per brick (storage buffer)
    pub bricks: wgpu::Buffer,
    pub n: [u32; 3],
    pub nb: [u32; 3],
}

impl VolumeGpu {
    /// Uploads `g` (an `R32Float` 3D texture, `TEXTURE_BINDING | COPY_DST`, and the brick buffer, `STORAGE | COPY_DST`).
    pub fn upload(rd: &RenderDevice, g: &VolumeGrid) -> VolumeGpu {
        let size = wgpu::Extent3d { width: g.n[0].max(1), height: g.n[1].max(1), depth_or_array_layers: g.n[2].max(1) };
        let texture = rd.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("omp-render volume"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if !g.values.is_empty() {
            rd.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&g.values),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * g.n[0]),
                    rows_per_image: Some(g.n[1]),
                },
                size,
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bricks = buffer_with(
            rd,
            "omp-render volume bricks",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&g.brick_minmax),
        );
        VolumeGpu { texture, view, bricks, n: g.n, nb: g.nb }
    }
}

// ================================================================================================ sampling (CPU)

impl VolumeGrid {
    /// Total number of cells.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Trilinear interpolation of the cell-center values at the world point `p`, as the path tracer's shader does it
    /// (`shaders/vol_track.wgsl`): positions clamp to the outer cell centers, corners without data (`NaN`) are left out and
    /// the weights of the others renormalized. `None` when no corner has data (or the weight left is below 1e-6).
    pub fn sample(&self, p: [f64; 3]) -> Option<f32> {
        if self.values.is_empty() {
            return None;
        }
        let mut i0 = [0usize; 3];
        let mut f = [0f64; 3];
        for a in 0..3 {
            let n = self.n[a].max(1) as usize;
            let c = ((p[a] - self.lo[a]) / self.h[a] - 0.5).clamp(0.0, (n - 1) as f64);
            let i = (c.floor() as usize).min(n.saturating_sub(2));
            i0[a] = i;
            f[a] = c - i as f64;
        }
        let (mut acc, mut ws) = (0f64, 0f64);
        for k in 0..8usize {
            let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let mut idx = [0u32; 3];
            let mut w = 1.0;
            for a in 0..3 {
                idx[a] = ((i0[a] + o[a]) as u32).min(self.n[a].max(1) - 1);
                w *= if o[a] == 1 { f[a] } else { 1.0 - f[a] };
            }
            let v = self.at(idx[0], idx[1], idx[2]);
            if v.is_finite() {
                acc += w * v as f64;
                ws += w;
            }
        }
        (ws > 1e-6).then(|| (acc / ws) as f32)
    }

    /// Bracket of the values with the `lo_pct` / `hi_pct` percentiles of the finite values (0..=1), for color ranges that a
    /// few extreme cells (walls, corners) would otherwise stretch. `[0, 0]` without data.
    pub fn percentile_range(&self, lo_pct: f64, hi_pct: f64) -> [f32; 2] {
        let mut v: Vec<f32> = self.values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return [0.0, 0.0];
        }
        let pick = |v: &mut Vec<f32>, q: f64| -> f32 {
            let k = ((q.clamp(0.0, 1.0) * (v.len() - 1) as f64).round() as usize).min(v.len() - 1);
            *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
        };
        let a = pick(&mut v, lo_pct);
        let b = pick(&mut v, hi_pct);
        [a.min(b), a.max(b)]
    }
}

// ================================================================================================ transfer function

/// Number of entries of the transfer-function table the shader interpolates linearly.
pub const TF_LUT: usize = 256;

/// Maps a scalar to color and extinction: `u = (s - range[0]) / (range[1] - range[0])`, color
/// `C(u)` from the colormap (linear RGB, the same table as the surfaces), and an opacity curve `alpha(u)` meaning "opacity
/// of a layer of thickness `unit_distance`" (ParaView's scalar opacity unit distance), so the extinction coefficient is
/// `sigma_t(u) = -ln(1 - alpha(u)) / unit_distance * density_scale` [1/m]. Data-faithful default: albedo 0 (emission-absorption,
/// Max 1995), emission `C(u)` per unit optical depth, so an optically thick region shows the legend color exactly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransferFunction {
    /// colormap: `auto` (viridis for magnitudes, diverging for signed fields), `default` (the viewer's blue-red map),
    /// `viridis`, `turbo`, `diverging`, `phase`
    pub colormap: String,
    /// value range mapped to `u` in [0, 1]; None: chosen from the data (see [`TransferFunction::auto_range`])
    pub range: Option<[f32; 2]>,
    /// opacity curve: (u, alpha) control points sorted by u, piecewise linear, constant beyond the ends; alpha in [0, 0.999]
    pub opacity: Vec<[f32; 2]>,
    /// thickness the opacities refer to [m]; None: 1/20 of the volume's diagonal
    pub unit_distance: Option<f64>,
    /// factor on the extinction (`--volume-opacity`)
    pub density_scale: f32,
    /// single-scattering albedo sigma_s / sigma_t (0: emission-absorption only)
    pub albedo: f32,
    /// factor on the emitted color
    pub emission: f32,
    /// Henyey-Greenstein asymmetry g of the phase function (0: isotropic)
    pub anisotropy: f32,
}

impl Default for TransferFunction {
    fn default() -> Self {
        TransferFunction {
            colormap: "auto".into(),
            range: None,
            opacity: vec![[0.0, 0.0], [0.15, 0.0], [1.0, 0.35]],
            unit_distance: None,
            density_scale: 1.0,
            albedo: 0.0,
            emission: 1.0,
            anisotropy: 0.0,
        }
    }
}

/// Shape of the default opacity curve of a quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TfShape {
    /// non-negative magnitude (speed, |omega|, |B|): transparent at the low end, ramp to the top
    Magnitude,
    /// signed with a meaningful zero in the middle of a symmetric range (Q-criterion): only the positive half is opaque
    PositiveHalf,
    /// signed (pressure): opaque at both ends, transparent around zero
    Signed,
    /// a fraction 0..1 (VOF fill fraction)
    Fraction,
    /// a scalar on an offset scale (temperature in K): range from the 0.5th to the 99.5th percentile, ramp to the top
    Scalar,
}

impl TransferFunction {
    /// The default transfer function of a quantity of the given shape.
    pub fn default_for(shape: TfShape) -> Self {
        let opacity = match shape {
            TfShape::Magnitude | TfShape::Scalar => vec![[0.0, 0.0], [0.15, 0.0], [1.0, 0.35]],
            TfShape::PositiveHalf => vec![[0.0, 0.0], [0.55, 0.0], [1.0, 0.4]],
            TfShape::Signed => vec![[0.0, 0.35], [0.4, 0.0], [0.6, 0.0], [1.0, 0.35]],
            TfShape::Fraction => vec![[0.0, 0.0], [0.5, 0.15], [1.0, 0.3]],
        };
        TransferFunction { opacity, ..Default::default() }
    }

    /// The colormap of the table: None is the viewer's default blue-red map. `signed` decides `auto`.
    pub fn colormap(&self, signed: bool) -> Result<Option<Colormap>, String> {
        Ok(match self.colormap.to_ascii_lowercase().as_str() {
            "auto" | "" => Some(if signed { Colormap::Diverging } else { Colormap::Viridis }),
            "default" => None,
            "viridis" => Some(Colormap::Viridis),
            "turbo" => Some(Colormap::Turbo),
            "diverging" => Some(Colormap::Diverging),
            "phase" => Some(Colormap::Phase),
            c => return Err(format!("unknown colormap '{c}' (auto, default, viridis, turbo, diverging or phase)")),
        })
    }

    /// Opacity of the curve at `u` (piecewise linear between the control points, constant beyond them, clamped to [0, 0.999]).
    pub fn alpha(&self, u: f32) -> f32 {
        let p = &self.opacity;
        let a = match p.len() {
            0 => 0.0,
            1 => p[0][1],
            _ => {
                if u <= p[0][0] {
                    p[0][1]
                } else if u >= p[p.len() - 1][0] {
                    p[p.len() - 1][1]
                } else {
                    let k = p.windows(2).position(|w| u >= w[0][0] && u <= w[1][0]).unwrap_or(0);
                    let (a, b) = (p[k], p[k + 1]);
                    let span = b[0] - a[0];
                    if span > 0.0 { a[1] + (b[1] - a[1]) * (u - a[0]) / span } else { b[1] }
                }
            }
        };
        a.clamp(0.0, 0.999)
    }

    /// Value range: the given one, or from the data: magnitudes 0 .. 99.5th percentile, signed fields symmetric about zero up to
    /// the 99.5th percentile of |s|, fractions [0, 1]. A degenerate range is widened to a unit span about its value.
    pub fn auto_range(&self, g: &VolumeGrid, shape: TfShape) -> [f32; 2] {
        let r = self.range.unwrap_or_else(|| match shape {
            TfShape::Fraction => [0.0, 1.0],
            TfShape::Magnitude => [g.range[0].min(0.0), g.percentile_range(0.0, 0.995)[1]],
            TfShape::Scalar => g.percentile_range(0.005, 0.995),
            TfShape::PositiveHalf | TfShape::Signed => {
                let abs = VolumeGrid { values: g.values.iter().map(|v| v.abs()).collect(), ..VolumeGrid::default() };
                let m = abs.percentile_range(0.0, 0.995)[1];
                [-m, m]
            }
        });
        if r[1] > r[0] && r[0].is_finite() && r[1].is_finite() { r } else { [r[0] - 0.5, r[0] + 0.5] }
    }

    /// Thickness the opacities refer to [m]: the given one, or 1/20 of the diagonal of `g`.
    pub fn unit_distance_for(&self, g: &VolumeGrid) -> f64 {
        self.unit_distance.filter(|d| *d > 0.0).unwrap_or_else(|| {
            let e = [0, 1, 2].map(|a| g.h[a] * g.n[a] as f64);
            ((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt() / 20.0).max(1e-12)
        })
    }

    /// The table the shader interpolates: [`TF_LUT`] entries of (linear RGB color times the emission factor, extinction
    /// sigma_t [1/m]) at u = i / (TF_LUT - 1).
    pub fn lut(&self, cmap: Option<Colormap>, unit_distance: f64) -> Vec<[f32; 4]> {
        (0..TF_LUT)
            .map(|i| {
                let u = i as f32 / (TF_LUT - 1) as f32;
                let c = apply_cmap(cmap, u);
                let a = self.alpha(u) as f64;
                let sigma = -(1.0 - a).ln() / unit_distance * self.density_scale.max(0.0) as f64;
                let e = self.emission.max(0.0);
                [
                    srgb_to_linear(c.r() as f32 / 255.0) * e,
                    srgb_to_linear(c.g() as f32 / 255.0) * e,
                    srgb_to_linear(c.b() as f32 / 255.0) * e,
                    sigma as f32,
                ]
            })
            .collect()
    }
}

/// Largest value of the piecewise-linear table column `lut[..][3]` (nodes at u = i / (n - 1), linear in between, constant
/// beyond [0, 1]) over the interval [u0, u1].
pub fn lut_max_on(lut: &[[f32; 4]], u0: f32, u1: f32) -> f32 {
    let n = lut.len();
    if n == 0 {
        return 0.0;
    }
    let at = |u: f32| -> f32 {
        let x = u.clamp(0.0, 1.0) * (n - 1) as f32;
        let i = (x.floor() as usize).min(n.saturating_sub(2));
        let f = x - i as f32;
        if n == 1 { lut[0][3] } else { lut[i][3] * (1.0 - f) + lut[i + 1][3] * f }
    };
    let (u0, u1) = (u0.clamp(0.0, 1.0).min(u1.clamp(0.0, 1.0)), u1.clamp(0.0, 1.0).max(u0.clamp(0.0, 1.0)));
    let mut m = at(u0).max(at(u1));
    let (i0, i1) = ((u0 * (n - 1) as f32).ceil() as usize, (u1 * (n - 1) as f32).floor() as usize);
    for e in lut.iter().take(i1.min(n - 1) + 1).skip(i0) {
        m = m.max(e[3]);
    }
    m
}

/// Majorant of the extinction per brick, in the units of `lut[..][3]` times `scale`: for brick b the value
/// range of the bricks b - 1 ..= b along every axis (brick b covers the cells 8b ..= 8b + 8, so the union adds the cell 8b - 1
/// that the trilinear interpolation reads near the low face), mapped to u by `u = (v - v0) * inv_span`, and the maximum of
/// the table over that interval, slightly enlarged against rounding in `f32`. 0 for bricks without data (skipped by the
/// tracker). One value per brick, x fastest.
pub fn majorant_bricks(g: &VolumeGrid, lut: &[[f32; 4]], v0: f32, inv_span: f32, scale: f32) -> Vec<f32> {
    let nb = g.nb.map(|x| x as usize);
    let mut out = vec![0f32; nb[0] * nb[1] * nb[2]];
    if g.brick_minmax.len() != out.len() {
        return out;
    }
    for bk in 0..nb[2] {
        for bj in 0..nb[1] {
            for bi in 0..nb[0] {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for k in bk.saturating_sub(1)..=bk {
                    for j in bj.saturating_sub(1)..=bj {
                        for i in bi.saturating_sub(1)..=bi {
                            let r = g.brick_minmax[(k * nb[1] + j) * nb[0] + i];
                            lo = lo.min(r[0]);
                            hi = hi.max(r[1]);
                        }
                    }
                }
                if lo > hi {
                    continue;
                }
                let (u0, u1) = ((lo - v0) * inv_span, (hi - v0) * inv_span);
                let m = lut_max_on(lut, u0.min(u1), u0.max(u1)) * scale.max(1.0);
                out[(bk * nb[1] + bj) * nb[0] + bi] = if m > 0.0 { m * (1.0 + 1e-4) + 1e-30 } else { 0.0 };
            }
        }
    }
    out
}

// ================================================================================================ CFD builders

/// A scalar of the CFD volume output to render as a volume.
#[derive(Clone, Debug, PartialEq)]
pub enum CfdQuantity {
    /// |u| [m/s]
    Speed,
    /// |curl u| [1/s]
    Vorticity,
    /// Q = (|Omega|^2 - |S|^2) / 2 [1/s^2]
    QCriterion,
    /// [K]
    Temperature,
    /// gauge pressure [Pa]
    Pressure,
    /// an extra field of the domain (`DomainViz::extras`) by name; `phi` / `fill` / `vof` name the VOF fill fraction
    Extra(String),
}

impl CfdQuantity {
    /// `speed`, `vorticity`, `qcrit`, `temperature`, `pressure`, or the name of an extra field.
    pub fn parse(s: &str) -> CfdQuantity {
        match s.trim().to_ascii_lowercase().as_str() {
            "speed" | "velocity" | "u" | "umag" => CfdQuantity::Speed,
            "vorticity" | "vort" | "omega" => CfdQuantity::Vorticity,
            "qcrit" | "q" | "q-criterion" | "qcriterion" => CfdQuantity::QCriterion,
            "temperature" | "temp" | "t" => CfdQuantity::Temperature,
            "pressure" | "p" => CfdQuantity::Pressure,
            _ => CfdQuantity::Extra(s.trim().to_string()),
        }
    }

    pub fn shape(&self) -> TfShape {
        match self {
            CfdQuantity::Speed | CfdQuantity::Vorticity => TfShape::Magnitude,
            CfdQuantity::Temperature => TfShape::Scalar,
            CfdQuantity::QCriterion => TfShape::PositiveHalf,
            CfdQuantity::Pressure => TfShape::Signed,
            CfdQuantity::Extra(_) => TfShape::Magnitude,
        }
    }
}

/// The frame of a domain closest in time to `t` (the result viewer's choice).
pub fn cfd_frame_at(d: &DomainViz, t: f64) -> usize {
    let i = d.frames.partition_point(|f| f.t < t);
    if i == 0 {
        0
    } else if i >= d.frames.len() {
        d.frames.len().saturating_sub(1)
    } else if (d.frames[i].t - t).abs() < (t - d.frames[i - 1].t).abs() {
        i
    } else {
        i - 1
    }
}

/// World box of a domain in frame `fi` (it moves with a followed body), None for results without the 3D box size.
pub fn cfd_box(d: &DomainViz, fi: usize) -> Option<([f64; 3], [f64; 3])> {
    let fr = d.frames.get(fi)?;
    if !(d.size[0] > 0.0) {
        return None;
    }
    let lo = fr.lo(d.axes);
    Some((lo, [lo[0] + d.size[0], lo[1] + d.size[1], lo[2] + d.size[2]]))
}

/// Index of an extra field of `d` by name: exact (case-insensitive), then `phi` / `fill` / `vof` for the fill fraction of the
/// free surface, then the first name starting with `name`.
pub fn cfd_extra_index(d: &DomainViz, name: &str) -> Option<usize> {
    let lname = name.to_lowercase();
    if let Some(i) = d.extras.iter().position(|m| m.name.to_lowercase() == lname) {
        return Some(i);
    }
    if matches!(lname.as_str(), "phi" | "φ" | "fill" | "vof" | "fill_fraction" | "fill fraction") {
        return d.extras.iter().position(|m| m.group == "Free surface" || m.name.starts_with("fill fraction"));
    }
    d.extras.iter().position(|m| m.name.to_lowercase().starts_with(&lname))
}

/// Central difference of the velocity component `c` along axis `k` at cell (i, j, m) (one-sided at the border, 0 across a
/// one-cell axis), as the result viewer computes it.
fn du(n: [usize; 3], h: [f64; 3], u: &[Vec<f32>; 3], c: usize, k: usize, q: [usize; 3]) -> f64 {
    if n[k] < 2 {
        return 0.0;
    }
    let (mut a, mut b) = (q, q);
    a[k] = q[k].saturating_sub(1);
    b[k] = (q[k] + 1).min(n[k] - 1);
    let id = |p: [usize; 3]| (p[2] * n[1] + p[1]) * n[0] + p[0];
    let dist = ((b[k] - a[k]) as f64 * h[k]).max(1e-300);
    (u[c][id(b)] - u[c][id(a)]) as f64 / dist
}

/// |curl u| and Q-criterion of a velocity field on a grid (x fastest), in parallel over z layers.
fn velocity_invariants(n: [usize; 3], h: [f64; 3], u: &[Vec<f32>; 3], want_q: bool) -> Vec<f32> {
    let layer = n[0] * n[1];
    let mut out = vec![0f32; layer * n[2]];
    out.par_chunks_mut(layer.max(1)).enumerate().for_each(|(m, row)| {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let q = [i, j, m];
                let g = |c: usize, k: usize| du(n, h, u, c, k, q);
                let jm = [[g(0, 0), g(0, 1), g(0, 2)], [g(1, 0), g(1, 1), g(1, 2)], [g(2, 0), g(2, 1), g(2, 2)]];
                row[j * n[0] + i] = if want_q {
                    let (mut s2, mut w2) = (0.0, 0.0);
                    for a in 0..3 {
                        for b in 0..3 {
                            let s = 0.5 * (jm[a][b] + jm[b][a]);
                            let w = 0.5 * (jm[a][b] - jm[b][a]);
                            s2 += s * s;
                            w2 += w * w;
                        }
                    }
                    (0.5 * (w2 - s2)) as f32
                } else {
                    let (wx, wy, wz) = (jm[2][1] - jm[1][2], jm[0][2] - jm[2][0], jm[1][0] - jm[0][1]);
                    (wx * wx + wy * wy + wz * wz).sqrt() as f32
                };
            }
        }
    });
    out
}

/// A quantity of the volume output of domain `d` in frame `fi` as a [`VolumeGrid`] at the box's world position of that frame
/// (cell centers at `lo + (i + 1/2) size / n`, `VolFrame`'s layout). Blocks that are mostly solid (solid fraction >= 1/2)
/// get `NaN`; the velocity gradients use central differences as the result viewer does. Err when the frame has no volume
/// output or the quantity is not in the result.
pub fn cfd_volume(d: &DomainViz, fi: usize, q: &CfdQuantity) -> Result<VolumeGrid, String> {
    let fr = d.frames.get(fi).ok_or_else(|| format!("domain '{}' has no frame {fi}", d.comp))?;
    let v = fr.vol.as_ref().ok_or_else(|| {
        format!("domain '{}' has no volume output (3D domains store it with the volume output setting)", d.comp)
    })?;
    let n = v.n;
    let nn = n[0] * n[1] * n[2];
    if nn == 0 || !(d.size[0] > 0.0) {
        return Err(format!("domain '{}' has an empty volume", d.comp));
    }
    let h = [0, 1, 2].map(|k| d.size[k] / n[k].max(1) as f64);
    let lo = fr.lo(d.axes);
    let check = |x: &omp_core::cfd::viz::QField, what: &str| {
        if x.len() == nn { Ok(()) } else { Err(format!("domain '{}' stores no {what} in its volume output", d.comp)) }
    };
    let vel = || -> Result<[Vec<f32>; 3], String> {
        check(&v.ux, "velocity")?;
        let ((ux, uy), uz) = rayon::join(|| rayon::join(|| v.ux.decode(), || v.uy.decode()), || v.uz.decode());
        Ok([ux, uy, uz])
    };
    let (vals, label) = match q {
        CfdQuantity::Speed => {
            let u = vel()?;
            (
                (0..nn).map(|i| (u[0][i] * u[0][i] + u[1][i] * u[1][i] + u[2][i] * u[2][i]).sqrt()).collect(),
                "speed |u| [m/s]".to_string(),
            )
        }
        CfdQuantity::Vorticity => (velocity_invariants(n, h, &vel()?, false), "vorticity |ω| [1/s]".to_string()),
        CfdQuantity::QCriterion => (velocity_invariants(n, h, &vel()?, true), "Q-criterion [1/s²]".to_string()),
        CfdQuantity::Temperature => {
            check(&v.temp, "temperature")?;
            (v.temp.decode(), "temperature [K]".to_string())
        }
        CfdQuantity::Pressure => {
            check(&v.p, "pressure")?;
            (v.p.decode(), "gauge pressure [Pa]".to_string())
        }
        CfdQuantity::Extra(name) => {
            let k = cfd_extra_index(d, name).ok_or_else(|| {
                let known: Vec<&str> = d.extras.iter().map(|m| m.name.as_str()).collect();
                format!(
                    "domain '{}' has no field '{name}' (speed, vorticity, qcrit, temperature, pressure{}{})",
                    d.comp,
                    if known.is_empty() { "" } else { ", " },
                    known.join(", ")
                )
            })?;
            let qf = v
                .extra
                .get(k)
                .ok_or_else(|| format!("domain '{}' stores no volume of '{}'", d.comp, d.extras[k].name))?;
            check(qf, &d.extras[k].name)?;
            let m = &d.extras[k];
            (
                qf.decode(),
                if m.unit.is_empty() || m.unit == "-" { m.name.clone() } else { format!("{} [{}]", m.name, m.unit) },
            )
        }
    };
    let solid = |i: usize| v.solid.get(i).is_some_and(|s| *s >= 128);
    let vals: Vec<f32> =
        vals.into_iter().enumerate().map(|(i, x)| if solid(i) || !x.is_finite() { f32::NAN } else { x }).collect();
    Ok(VolumeGrid::new(label, n.map(|x| x as u32), lo, h, vals))
}

/// The VOF fill fraction (or SPH particle color-field) of a free-surface domain in frame `fi` (None without one).
pub fn cfd_fill_fraction(d: &DomainViz, fi: usize) -> Option<VolumeGrid> {
    if !d.free_surface && !d.is_sph {
        return None;
    }
    if let Ok(g) = cfd_volume(d, fi, &CfdQuantity::Extra("phi".into())) {
        return Some(g);
    }
    if d.is_sph || d.part_sets.iter().any(|p| p.is_liquid) {
        return sph_color_field(d, fi, 96).map(|(mut phi, _)| {
            phi.update_ranges();
            phi
        });
    }
    None
}

// ================================================================================================ SPH color-field reconstruction

/// Isotropic cubic B-spline SPH kernel `W_0(q)` without its dimensional normalization prefactor (Monaghan 1992).
#[inline]
fn sph_cubic_spline_f32(q: f32) -> f32 {
    if q < 1.0 {
        1.0 - 1.5 * q * q + 0.75 * q * q * q
    } else if q < 2.0 {
        let t = 2.0 - q;
        0.25 * t * t * t
    } else {
        0.0
    }
}

/// Reconstructs a scalar fill-fraction color field `phi ∈ [0, 1]` and a Shepard-normalized fluid speed grid `[m/s]`
/// from SPH liquid particle positions and velocities onto a regular 3D [`VolumeGrid`] (Müller et al. 2003; Monaghan 1992).
///
/// Governing equations:
/// * Particle effective volume `V_p = spacing³` (where `spacing` is the effective per-particle spacing `eff_dx` [m],
///   accounting for export striding/subsampling).
/// * Smoothing length `h_s = max(spacing, 0.85 · h)` ensures particles never fall between coarse voxel centers at any
///   voxel cap `max_cells`.
/// * Color field: `phi(x) = clamp( ((spacing / h_s)³ / π) Σ_p W_0(|x - x_p| / h_s), 0, 1 )`, so a uniform bulk lattice
///   yields `phi ≈ 1` and a planar free surface lies at `phi = 0.5` at any stride and any voxel cap.
/// * Surface speed: `|u|(x) = (Σ_p |v_p| W_0(|x - x_p| / h_s)) / (Σ_p W_0(|x - x_p| / h_s))`.
pub fn sph_color_field_from_particles(
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
    spacing: f64,
    max_cells: u32,
) -> Option<(VolumeGrid, VolumeGrid)> {
    let mut lo_p = [f64::INFINITY; 3];
    let mut hi_p = [f64::NEG_INFINITY; 3];
    let mut count = 0usize;
    for p in positions {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            for a in 0..3 {
                lo_p[a] = lo_p[a].min(p[a] as f64);
                hi_p[a] = hi_p[a].max(p[a] as f64);
            }
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let ext_p = [0, 1, 2].map(|a| (hi_p[a] - lo_p[a]).max(0.0));
    let max_ext_p = ext_p.iter().copied().fold(0.0f64, f64::max);
    let dx_p = if spacing.is_finite() && spacing > 1e-9 {
        spacing
    } else {
        let vol = (ext_p[0].max(1e-4) * ext_p[1].max(1e-4) * ext_p[2].max(1e-4)).max(1e-12);
        (vol / count as f64).cbrt().max(max_ext_p / 64.0).max(1e-4)
    };
    let cap = max_cells.clamp(8, 256);
    // Solve fixed-point grid spacing `h` and smoothing length `hs = max(dx_p, 0.85 * h)` so the
    // `2 * hs` support padding fits within `cap` cells without clipping even on coarse voxel caps.
    let h_fine = (0.75 * dx_p).max((max_ext_p + 4.0 * dx_p) / cap as f64);
    let (h, hs) = if 0.85 * h_fine > dx_p {
        let h_c = (max_ext_p / (cap as f64 - 3.4)).max(h_fine);
        (h_c, 0.85 * h_c)
    } else {
        (h_fine, dx_p)
    };
    let hs = hs.max(0.85 * h);
    let r_supp = 2.0 * hs;
    let lo = [0, 1, 2].map(|a| lo_p[a] - r_supp);
    let hi = [0, 1, 2].map(|a| hi_p[a] + r_supp);
    let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]).max(2.0 * hs));
    let n = ext.map(|e| ((e / h).ceil() as u32).clamp(2, cap));
    let nu = n.map(|x| x as usize);
    let (nx, ny, nz) = (nu[0], nu[1], nu[2]);
    let layer = nx * ny;
    let total = layer * nz;

    #[derive(Clone, Copy)]
    struct SplParticle {
        x: f32,
        y: f32,
        z: f32,
        spd: f32,
    }
    let mut pts: Vec<SplParticle> = Vec::with_capacity(count);
    for (pi, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        let spd = velocities
            .get(pi)
            .filter(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
            .map_or(0.0f32, |v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        pts.push(SplParticle {
            x: (p[0] as f64 - lo[0]) as f32,
            y: (p[1] as f64 - lo[1]) as f32,
            z: (p[2] as f64 - lo[2]) as f32,
            spd,
        });
    }

    let h_f = h as f32;
    let inv_h_f = (1.0 / h) as f32;
    let inv_hs_f = (1.0 / hs) as f32;
    let r_supp_f = r_supp as f32;
    let r_supp2_f = (r_supp * r_supp) as f32;
    let ratio = dx_p / hs;
    let norm_f32 = ((ratio * ratio * ratio) / std::f64::consts::PI) as f32;

    // Partition grid into Z-slabs and bin intersecting particle indices in deterministic order.
    let target_slabs = (rayon::current_num_threads() * 2).min(nz).max(1);
    let slab_z = nz.div_ceil(target_slabs);
    let n_slabs = nz.div_ceil(slab_z);
    let mut slab_bins: Vec<Vec<u32>> = vec![Vec::new(); n_slabs];
    for (idx, pt) in pts.iter().enumerate() {
        let k_lo = ((pt.z - r_supp_f) * inv_h_f - 0.5).ceil().max(0.0) as usize;
        let k_hi_f = ((pt.z + r_supp_f) * inv_h_f - 0.5).floor();
        if k_hi_f < 0.0 {
            continue;
        }
        let k_hi = (k_hi_f as usize).min(nz - 1);
        if k_lo > k_hi {
            continue;
        }
        let s0 = k_lo / slab_z;
        let s1 = (k_hi / slab_z).min(n_slabs - 1);
        for bin in &mut slab_bins[s0..=s1] {
            bin.push(idx as u32);
        }
    }

    let mut phi = vec![0.0f32; total];
    let mut speed = vec![0.0f32; total];
    let slab_cells = slab_z * layer;
    phi.par_chunks_mut(slab_cells).zip(speed.par_chunks_mut(slab_cells)).enumerate().for_each(
        |(s, (phi_slab, spd_slab))| {
            let k_start = s * slab_z;
            let k_end = (k_start + slab_z).min(nz);
            for &pi in &slab_bins[s] {
                let pt = pts[pi as usize];
                let k_lo = (((pt.z - r_supp_f) * inv_h_f - 0.5).ceil().max(k_start as f32) as usize).max(k_start);
                let k_hi_f = ((pt.z + r_supp_f) * inv_h_f - 0.5).floor();
                if k_hi_f < k_start as f32 {
                    continue;
                }
                let k_hi = (k_hi_f as usize).min(k_end - 1);
                if k_lo > k_hi {
                    continue;
                }
                for k in k_lo..=k_hi {
                    let dz = (k as f32 + 0.5) * h_f - pt.z;
                    let dz2 = dz * dz;
                    if dz2 >= r_supp2_f {
                        continue;
                    }
                    let ry = (r_supp2_f - dz2).sqrt();
                    let j_lo = ((pt.y - ry) * inv_h_f - 0.5).ceil().max(0.0) as usize;
                    let j_hi_f = ((pt.y + ry) * inv_h_f - 0.5).floor();
                    if j_hi_f < 0.0 {
                        continue;
                    }
                    let j_hi = (j_hi_f as usize).min(ny - 1);
                    if j_lo > j_hi {
                        continue;
                    }
                    let z_off = (k - k_start) * ny;
                    for j in j_lo..=j_hi {
                        let dy = (j as f32 + 0.5) * h_f - pt.y;
                        let dyz2 = dy * dy + dz2;
                        if dyz2 >= r_supp2_f {
                            continue;
                        }
                        let rx = (r_supp2_f - dyz2).sqrt();
                        let i_lo = ((pt.x - rx) * inv_h_f - 0.5).ceil().max(0.0) as usize;
                        let i_hi_f = ((pt.x + rx) * inv_h_f - 0.5).floor();
                        if i_hi_f < 0.0 {
                            continue;
                        }
                        let i_hi = (i_hi_f as usize).min(nx - 1);
                        if i_lo > i_hi {
                            continue;
                        }
                        let row = (z_off + j) * nx;
                        let mut dx = (i_lo as f32 + 0.5) * h_f - pt.x;
                        for i in i_lo..=i_hi {
                            let r2 = dx * dx + dyz2;
                            if r2 < r_supp2_f {
                                let w = sph_cubic_spline_f32(r2.sqrt() * inv_hs_f);
                                if w > 0.0 {
                                    let idx = row + i;
                                    phi_slab[idx] += w;
                                    spd_slab[idx] += w * pt.spd;
                                }
                            }
                            dx += h_f;
                        }
                    }
                }
            }
            for (p_val, u_val) in phi_slab.iter_mut().zip(spd_slab.iter_mut()) {
                let w = *p_val;
                *p_val = (w * norm_f32).clamp(0.0, 1.0);
                *u_val = if w > 1e-6 { *u_val / w } else { 0.0 };
            }
        },
    );

    Some((
        VolumeGrid::new_without_ranges("SPH fill fraction", n, lo, [h; 3], phi),
        VolumeGrid::new_without_ranges("speed |u| [m/s]", n, lo, [h; 3], speed),
    ))
}

/// Reconstructs `(phi, speed)` [`VolumeGrid`]s from the liquid SPH particle sets of domain `d` in frame `fi`.
/// Returns `None` when the frame has no liquid particles.
pub fn sph_color_field(d: &DomainViz, fi: usize, max_cells: u32) -> Option<(VolumeGrid, VolumeGrid)> {
    let fr = d.frames.get(fi)?;
    if fr.particles.is_empty() {
        return None;
    }
    let has_explicit_liquid = d.part_sets.iter().any(|ps| ps.is_liquid);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut velocities: Vec<[f32; 3]> = Vec::new();
    let mut spacing = 0.0f64;
    for pf in &fr.particles {
        let ps = d.part_sets.iter().find(|s| s.id == pf.set_id);
        let is_liq = match ps {
            Some(s) => s.is_liquid || (!has_explicit_liquid && d.is_sph),
            None => d.is_sph,
        };
        if !is_liq || pf.pos.is_empty() {
            continue;
        }
        if spacing <= 0.0 {
            if pf.eff_dx.is_finite() && pf.eff_dx > 0.0 {
                spacing = pf.eff_dx as f64;
            } else if let Some(s) = ps
                && s.diameter > 0.0
            {
                spacing = s.diameter;
            }
        }
        positions.extend_from_slice(&pf.pos);
        if pf.vel.len() == pf.pos.len() {
            velocities.extend_from_slice(&pf.vel);
        } else {
            velocities.resize(positions.len(), [0.0; 3]);
        }
    }
    if positions.is_empty() {
        return None;
    }
    if spacing <= 0.0 && d.dx > 0.0 {
        spacing = d.dx;
    }
    sph_color_field_from_particles(&positions, &velocities, spacing, max_cells)
}

/// Visual extrusion thickness [m] of a 2D free-surface domain rendered as a 3D translucent glass-tank liquid slab.
pub fn liquid_slab_thickness(d: &DomainViz) -> f64 {
    let max_ext = d.extent[0].max(d.extent[1]).max(1e-6);
    (0.15 * max_ext).max(d.size[d.axes[2]]).min(0.35 * max_ext)
}

/// Extrudes a 2D free-surface domain's fill fraction `phi` (or splatted 2D SPH particles) and flow speed into a
/// thin 3D [`VolumeGrid`] pair so [`liquid_surface_with`] generates a smooth closed 3D translucent slab with
/// curved meniscus edges and crest foam.
///
/// For 2D SPH particle sets, splatting uses the analytic 2D cubic B-spline normalization (Monaghan 1992):
/// `phi(x) = clamp( (V_p / A_kern) Σ_p W_0(|x - x_p| / h_s), 0, 1 )` where `V_p = dx_p²`,
/// `A_kern = (7 / 10) π h_s²`, `h_s = max(dx_p, 0.85 · h_max)`, and `dx_p` respects `PartFrame::eff_dx`
/// so bulk fluid yields `phi ≈ 1.0` and the free surface stays at `phi = 0.5` without droplet inflation.
pub fn build_2d_liquid_grids(d: &DomainViz, fi: usize, sph_surface_res: u32) -> Option<(VolumeGrid, VolumeGrid)> {
    let fr = d.frames.get(fi)?;
    if !(d.extent[0] > 0.0 && d.extent[1] > 0.0) {
        return None;
    }
    let [a0, a1, a2] = d.axes;
    let thick = liquid_slab_thickness(d);
    let n_norm = 4usize;

    let is_sph_dom = d.is_sph || d.part_sets.iter().any(|p| p.is_liquid);
    let has_explicit_liquid = d.part_sets.iter().any(|ps| ps.is_liquid);
    let is_liq_pf = |set_id: u16| -> bool {
        match d.part_sets.iter().find(|s| s.id == set_id) {
            Some(s) => s.is_liquid || (!has_explicit_liquid && d.is_sph),
            None => d.is_sph,
        }
    };
    let force_sph_particles =
        is_sph_dom && sph_surface_res > 0 && fr.particles.iter().any(|pf| !pf.pos.is_empty() && is_liq_pf(pf.set_id));

    // 1. Obtain 2D (phi, speed, solid) at moderate resolution (<= 140 on longer side)
    let (fw, fh, phi2, spd2, sol2): (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>) = if !force_sph_particles
        && fr.w >= 2
        && fr.h >= 2
        && let Some(phi_k) = cfd_extra_index(d, "phi")
        && let Some(ep) = fr.extra.get(phi_k)
        && ep.v.len() == fr.w * fr.h
    {
        let (w0, h0) = (fr.w, fr.h);
        let spd0 = fr.speed();
        let max_side = 140usize;
        if w0.max(h0) <= max_side {
            let sol0: Vec<f32> = if fr.solid.len() == w0 * h0 {
                fr.solid.iter().map(|&s| s as f32 / 255.0).collect()
            } else {
                vec![0.0; w0 * h0]
            };
            (w0, h0, ep.v.clone(), spd0, sol0)
        } else {
            let scale = max_side as f64 / w0.max(h0) as f64;
            let fw = ((w0 as f64 * scale).round() as usize).max(2);
            let fh = ((h0 as f64 * scale).round() as usize).max(2);
            let mut phi_ds = vec![0.0f32; fw * fh];
            let mut spd_ds = vec![0.0f32; fw * fh];
            let mut sol_ds = vec![0.0f32; fw * fh];
            for j in 0..fh {
                let y0 = j * h0 / fh;
                let y1 = ((j + 1) * h0 / fh).max(y0 + 1).min(h0);
                for i in 0..fw {
                    let x0 = i * w0 / fw;
                    let x1 = ((i + 1) * w0 / fw).max(x0 + 1).min(w0);
                    let (mut ps, mut ss, mut sls, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for yy in y0..y1 {
                        for xx in x0..x1 {
                            let idx = yy * w0 + xx;
                            let pv = ep.v[idx];
                            if pv.is_finite() {
                                ps += pv;
                            }
                            if let Some(&sv) = spd0.get(idx)
                                && sv.is_finite()
                            {
                                ss += sv;
                            }
                            if let Some(&sl) = fr.solid.get(idx) {
                                sls += sl as f32 / 255.0;
                            }
                            cnt += 1.0;
                        }
                    }
                    let inv = 1.0 / cnt.max(1.0);
                    phi_ds[j * fw + i] = ps * inv;
                    spd_ds[j * fw + i] = ss * inv;
                    sol_ds[j * fw + i] = sls * inv;
                }
            }
            (fw, fh, phi_ds, spd_ds, sol_ds)
        }
    } else if is_sph_dom && !fr.particles.is_empty() {
        // Splat 2D SPH liquid particles onto a 2D field grid using analytic 2D cubic B-spline normalization
        let max_side = if sph_surface_res > 0 { (sph_surface_res as usize).clamp(8, 256) } else { 72usize };
        let (fw, fh) = if d.extent[0] >= d.extent[1] {
            (max_side, ((max_side as f64 * d.extent[1] / d.extent[0]).round() as usize).clamp(8, max_side))
        } else {
            (((max_side as f64 * d.extent[0] / d.extent[1]).round() as usize).clamp(8, max_side), max_side)
        };
        let hx = d.extent[0] / fw as f64;
        let hy = d.extent[1] / fh as f64;
        let h_max = hx.max(hy);
        let hx_f = hx as f32;
        let hy_f = hy as f32;
        let inv_hx = (1.0 / hx) as f32;
        let inv_hy = (1.0 / hy) as f32;
        let lo = fr.lo(d.axes);
        let mut phi_acc = vec![0.0f32; fw * fh];
        let mut spd_acc = vec![0.0f32; fw * fh];
        let mut any = false;
        for pf in &fr.particles {
            if pf.pos.is_empty() || !is_liq_pf(pf.set_id) {
                continue;
            }
            let set_meta = d.part_sets.iter().find(|s| s.id == pf.set_id);
            let dx_p = if pf.eff_dx.is_finite() && pf.eff_dx > 0.0 {
                pf.eff_dx as f64
            } else if let Some(s) = set_meta
                && s.diameter > 0.0
            {
                s.diameter
            } else if d.dx > 0.0 {
                d.dx
            } else {
                h_max
            };
            let hs = dx_p.max(0.85 * h_max);
            let r_supp = 2.0 * hs;
            let r_supp_f = r_supp as f32;
            let r_supp2_f = (r_supp * r_supp) as f32;
            let inv_hs_f = (1.0 / hs) as f32;
            let ratio = dx_p / hs;
            // V_p / A_kern = dx_p^2 / ((7/10) * pi * hs^2)
            let weight_scale = ((10.0 / (7.0 * std::f64::consts::PI)) * ratio * ratio) as f32;
            for (k, pos) in pf.pos.iter().enumerate() {
                if !(pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite()) {
                    continue;
                }
                let u = (pos[a0] as f64 - lo[a0]) as f32;
                let v = (pos[a1] as f64 - lo[a1]) as f32;
                let sp = pf
                    .vel
                    .get(k)
                    .filter(|vv| vv[0].is_finite() && vv[1].is_finite() && vv[2].is_finite())
                    .map_or(0.0f32, |vv| (vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]).sqrt());
                let j_lo = ((v - r_supp_f) * inv_hy - 0.5).ceil().max(0.0) as usize;
                let j_hi_f = ((v + r_supp_f) * inv_hy - 0.5).floor();
                if j_hi_f < 0.0 {
                    continue;
                }
                let j_hi = (j_hi_f as usize).min(fh - 1);
                if j_lo > j_hi {
                    continue;
                }
                for jj in j_lo..=j_hi {
                    let dy = (jj as f32 + 0.5) * hy_f - v;
                    let dy2 = dy * dy;
                    if dy2 >= r_supp2_f {
                        continue;
                    }
                    let rx = (r_supp2_f - dy2).sqrt();
                    let i_lo = ((u - rx) * inv_hx - 0.5).ceil().max(0.0) as usize;
                    let i_hi_f = ((u + rx) * inv_hx - 0.5).floor();
                    if i_hi_f < 0.0 {
                        continue;
                    }
                    let i_hi = (i_hi_f as usize).min(fw - 1);
                    if i_lo > i_hi {
                        continue;
                    }
                    let row = jj * fw;
                    let mut dx = (i_lo as f32 + 0.5) * hx_f - u;
                    for ii in i_lo..=i_hi {
                        let r2 = dx * dx + dy2;
                        if r2 < r_supp2_f {
                            let w = sph_cubic_spline_f32(r2.sqrt() * inv_hs_f) * weight_scale;
                            if w > 0.0 {
                                let idx = row + ii;
                                phi_acc[idx] += w;
                                spd_acc[idx] += w * sp;
                                any = true;
                            }
                        }
                        dx += hx_f;
                    }
                }
            }
        }
        if !any || !phi_acc.iter().any(|&w| w > 1e-6) {
            return None;
        }
        let phi_s: Vec<f32> = phi_acc.iter().map(|&w| w.clamp(0.0, 1.0)).collect();
        let spd_s: Vec<f32> = phi_acc.iter().zip(&spd_acc).map(|(&w, &s)| if w > 1e-6 { s / w } else { 0.0 }).collect();
        // Resample solid mask from fr.solid onto (fw, fh) instead of discarding obstacle cells
        let mut sol_s = vec![0.0f32; fw * fh];
        if fr.w > 0 && fr.h > 0 && fr.solid.len() == fr.w * fr.h {
            let (w0, h0) = (fr.w, fr.h);
            if w0 == fw && h0 == fh {
                for (dst, &s) in sol_s.iter_mut().zip(&fr.solid) {
                    *dst = s as f32 / 255.0;
                }
            } else {
                for j in 0..fh {
                    let y0 = (j * h0 / fh).min(h0 - 1);
                    let y1 = ((j + 1) * h0 / fh).max(y0 + 1).min(h0);
                    for i in 0..fw {
                        let x0 = (i * w0 / fw).min(w0 - 1);
                        let x1 = ((i + 1) * w0 / fw).max(x0 + 1).min(w0);
                        let mut sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        for yy in y0..y1 {
                            for xx in x0..x1 {
                                sum += fr.solid[yy * w0 + xx] as f32 / 255.0;
                                cnt += 1.0;
                            }
                        }
                        sol_s[j * fw + i] = sum / cnt.max(1.0);
                    }
                }
            }
        }
        (fw, fh, phi_s, spd_s, sol_s)
    } else {
        return None;
    };

    // 2. Extrude 2D (fw, fh) into world-indexed 3D VolumeGrid along normal axis a2
    let mut n3 = [1usize; 3];
    n3[a0] = fw;
    n3[a1] = fh;
    n3[a2] = n_norm;
    let mut lo3 = fr.lo(d.axes);
    lo3[a2] = lo3[a2] + d.plane_at - 0.5 * thick;
    let mut h3 = [1.0f64; 3];
    h3[a0] = d.extent[0] / fw as f64;
    h3[a1] = d.extent[1] / fh as f64;
    h3[a2] = thick / n_norm as f64;

    let total = n3[0] * n3[1] * n3[2];
    let mut phi_vals = vec![0.0f32; total];
    let mut spd_vals = vec![0.0f32; total];
    for w_layer in 0..n_norm {
        let edge_layer = w_layer == 0 || w_layer + 1 == n_norm;
        for v in 0..fh {
            for u in 0..fw {
                let sidx = v * fw + u;
                let mut idx3 = [0usize; 3];
                idx3[a0] = u;
                idx3[a1] = v;
                idx3[a2] = w_layer;
                let dst = (idx3[2] * n3[1] + idx3[1]) * n3[0] + idx3[0];
                if sol2[sidx] > 0.5 {
                    phi_vals[dst] = f32::NAN;
                    spd_vals[dst] = f32::NAN;
                } else {
                    let mut pv = phi2[sidx].clamp(0.0, 1.0);
                    // Subtle meniscus rounding on front and back glass-tank walls
                    if edge_layer && pv > 0.05 && pv < 0.95 {
                        pv *= 0.94;
                    }
                    phi_vals[dst] = pv;
                    spd_vals[dst] = spd2.get(sidx).copied().unwrap_or(0.0);
                }
            }
        }
    }
    let n3_u32 = n3.map(|x| x as u32);
    Some((
        VolumeGrid::new_without_ranges("fill fraction φ", n3_u32, lo3, h3, phi_vals),
        VolumeGrid::new_without_ranges("speed |u| [m/s]", n3_u32, lo3, h3, spd_vals),
    ))
}

// ================================================================================================ liquid surface

/// A closed triangle mesh in world coordinates with unit vertex normals pointing out of the liquid,
/// optional per-vertex crest/velocity foam and fluid speed metadata, and optical appearance preset.
#[derive(Clone, Debug, Default)]
pub struct LiquidMesh {
    pub verts: Vec<[f64; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    /// Per-vertex crest/curvature/velocity foam factor in `[0, 1]` (empty when unused).
    pub foam: Vec<f32>,
    /// Per-vertex fluid speed [m/s] sampled from the velocity volume when provided (empty when unused).
    pub speed: Vec<f32>,
    /// Optical appearance preset for this liquid surface (defaults to [`LiquidAppearance::Water`]).
    pub style: LiquidAppearance,
}

/// Fast deterministic 64-bit multiplicative hasher for canonical integer grid-edge IDs,
/// avoiding SipHash overhead during marching-tetrahedra vertex deduplication.
#[derive(Default)]
struct FxU64Hasher(u64);

impl std::hash::Hasher for FxU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FxU64Hasher>>;

/// Compressed sparse row vertex-neighbor adjacency and topological boundary mask (`0b111` on vertices
/// belonging to any undirected edge whose triangle incidence count is not 2).
struct MeshAdjacency {
    offsets: Vec<usize>,
    neighbors: Vec<u32>,
    boundary_pin: Vec<u8>,
}

fn build_mesh_adjacency(nv: usize, tris: &[[u32; 3]]) -> MeshAdjacency {
    if nv == 0 || tris.is_empty() {
        return MeshAdjacency { offsets: vec![0; nv + 1], neighbors: Vec::new(), boundary_pin: vec![0; nv] };
    }
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a != b && (a as usize) < nv && (b as usize) < nv {
                edges.push(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    edges.par_sort_unstable();
    let mut deg = vec![0usize; nv];
    let mut boundary_pin = vec![0u8; nv];
    let mut unique: Vec<(u32, u32)> = Vec::with_capacity(edges.len() / 2 + 1);
    let mut i = 0;
    while i < edges.len() {
        let e = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == e {
            j += 1;
        }
        let cnt = j - i;
        unique.push(e);
        deg[e.0 as usize] += 1;
        deg[e.1 as usize] += 1;
        if cnt != 2 {
            boundary_pin[e.0 as usize] = 0b111;
            boundary_pin[e.1 as usize] = 0b111;
        }
        i = j;
    }
    let mut offsets = vec![0usize; nv + 1];
    for v in 0..nv {
        offsets[v + 1] = offsets[v] + deg[v];
    }
    let mut cursor = offsets[..nv].to_vec();
    let mut neighbors = vec![0u32; offsets[nv]];
    for (u, v) in unique {
        let pu = cursor[u as usize];
        neighbors[pu] = v;
        cursor[u as usize] += 1;
        let pv = cursor[v as usize];
        neighbors[pv] = u;
        cursor[v as usize] += 1;
    }
    MeshAdjacency { offsets, neighbors, boundary_pin }
}

/// Internal Taubin fairing driver with optional per-vertex per-axis pin mask (`bit a` pins axis `a`).
/// Uses ping-pong slice swaps (zero per-pass `copy_from_slice`) and shares one symmetric `max_disp`
/// bound computed from initial edge lengths across each `(λ, μ)` pair to preserve droplet volume.
fn taubin_smooth_pinned(verts: &mut [[f64; 3]], adj: &MeshAdjacency, iters: usize, extra_pin: Option<&[u8]>) {
    // Textbook Taubin (1995) shrinkage-free passband parameters stable on irregular marching-tetrahedra meshes.
    const LAMBDA: f64 = 0.33;
    const MU: f64 = -0.34;
    if iters == 0 || verts.is_empty() {
        return;
    }
    let nv = verts.len();
    let pin: Vec<u8> =
        (0..nv).map(|i| adj.boundary_pin[i] | extra_pin.and_then(|p| p.get(i).copied()).unwrap_or(0)).collect();
    let mut scratch = vec![[0.0f64; 3]; nv];
    let mut max_disp_pair = vec![0.0f64; nv];
    let mut cur: &mut [[f64; 3]] = verts;
    let mut nxt: &mut [[f64; 3]] = &mut scratch;
    for _ in 0..iters {
        // Pass 1 (shrink, λ): compute per-vertex mean initial edge length and displacement cap for the pair
        {
            let src: &[[f64; 3]] = cur;
            nxt.par_iter_mut().zip(max_disp_pair.par_iter_mut()).enumerate().for_each(|(i, (dst, md))| {
                let p = src[i];
                let m = pin[i];
                let start = adj.offsets[i];
                let end = adj.offsets[i + 1];
                if m == 0b111 || start == end {
                    *dst = p;
                    *md = 0.0;
                    return;
                }
                let mut sum = [0.0f64; 3];
                let mut edge_sum = 0.0f64;
                for &nb in &adj.neighbors[start..end] {
                    let q = src[nb as usize];
                    sum[0] += q[0];
                    sum[1] += q[1];
                    sum[2] += q[2];
                    let dx = q[0] - p[0];
                    let dy = q[1] - p[1];
                    let dz = q[2] - p[2];
                    edge_sum += (dx * dx + dy * dy + dz * dz).sqrt();
                }
                let inv = 1.0 / (end - start) as f64;
                let max_disp = 0.30 * (edge_sum * inv);
                *md = max_disp;
                let mut d = [
                    if (m & 1) != 0 { 0.0 } else { LAMBDA * (sum[0] * inv - p[0]) },
                    if (m & 2) != 0 { 0.0 } else { LAMBDA * (sum[1] * inv - p[1]) },
                    if (m & 4) != 0 { 0.0 } else { LAMBDA * (sum[2] * inv - p[2]) },
                ];
                let dlen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if dlen > max_disp && dlen > 1e-18 {
                    let s = max_disp / dlen;
                    d[0] *= s;
                    d[1] *= s;
                    d[2] *= s;
                }
                *dst = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
            });
        }
        std::mem::swap(&mut cur, &mut nxt);

        // Pass 2 (inflate, μ): reuse the pair's initial `max_disp` so shrink and inflate caps match symmetrically
        {
            let src: &[[f64; 3]] = cur;
            nxt.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let p = src[i];
                let m = pin[i];
                let start = adj.offsets[i];
                let end = adj.offsets[i + 1];
                if m == 0b111 || start == end {
                    *dst = p;
                    return;
                }
                let mut sum = [0.0f64; 3];
                for &nb in &adj.neighbors[start..end] {
                    let q = src[nb as usize];
                    sum[0] += q[0];
                    sum[1] += q[1];
                    sum[2] += q[2];
                }
                let inv = 1.0 / (end - start) as f64;
                let max_disp = max_disp_pair[i];
                let mut d = [
                    if (m & 1) != 0 { 0.0 } else { MU * (sum[0] * inv - p[0]) },
                    if (m & 2) != 0 { 0.0 } else { MU * (sum[1] * inv - p[1]) },
                    if (m & 4) != 0 { 0.0 } else { MU * (sum[2] * inv - p[2]) },
                ];
                let dlen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if dlen > max_disp && dlen > 1e-18 {
                    let s = max_disp / dlen;
                    d[0] *= s;
                    d[1] *= s;
                    d[2] *= s;
                }
                *dst = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
            });
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
}

/// Volume-preserving Taubin (1995) surface fairing with boundary-edge pinning.
///
/// Each iteration applies two umbrella-Laplacian passes:
/// * Shrink pass: `x' = x + λ Δx` with `λ = 0.33`,
/// * Inflate pass: `x'' = x' + μ Δx'` with `μ = -0.34`,
/// where `Δx_i = (1 / |N(i)|) Σ_{j ∈ N(i)} (x_j - x_i)`.
/// Vertices incident to any boundary or non-manifold edge (incidence count ≠ 2) are pinned in place
/// so flat interfaces and cut boundaries do not shrink away from container walls.
pub fn taubin_smooth_mesh(verts: &mut [[f64; 3]], tris: &[[u32; 3]], iters: usize) {
    if iters == 0 || verts.is_empty() || tris.is_empty() {
        return;
    }
    let adj = build_mesh_adjacency(verts.len(), tris);
    taubin_smooth_pinned(verts, &adj, iters, None);
}

/// Computes smooth area-weighted unit vertex normals for a triangle mesh (parallelized with Rayon).
///
/// Each triangle `(a, b, c)` accumulates its unnormalized cross product `(b - a) × (c - a)` (magnitude `2 · area`,
/// aligned with the outward right-hand face normal) onto its three corners, then normalizes per vertex.
pub fn recompute_normals(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let nv = verts.len();
    if nv == 0 {
        return Vec::new();
    }
    let accum_chunk = |chunk: &[[u32; 3]]| -> Vec<[f64; 3]> {
        let mut acc = vec![[0.0f64; 3]; nv];
        for t in chunk {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= nv || i1 >= nv || i2 >= nv {
                continue;
            }
            let (a, b, c) = (verts[i0], verts[i1], verts[i2]);
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            for idx in [i0, i1, i2] {
                acc[idx][0] += n[0];
                acc[idx][1] += n[1];
                acc[idx][2] += n[2];
            }
        }
        acc
    };
    let normalize = |g: [f64; 3]| -> [f32; 3] {
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if l > 1e-300 { [(g[0] / l) as f32, (g[1] / l) as f32, (g[2] / l) as f32] } else { [0.0, 0.0, 1.0] }
    };

    // Bounded-memory deterministic parallel chunked scatter + parallel vertex reduction
    let max_chunks_mem = (64 * 1024 * 1024) / (nv * std::mem::size_of::<[f64; 3]>()).max(1);
    let n_chunks = (tris.len() / 16_384).min(rayon::current_num_threads()).min(max_chunks_mem).max(1);
    if n_chunks <= 1 {
        let acc = accum_chunk(tris);
        acc.into_par_iter().map(normalize).collect()
    } else {
        let chunk_sz = tris.len().div_ceil(n_chunks);
        let partials: Vec<Vec<[f64; 3]>> = tris.par_chunks(chunk_sz).map(accum_chunk).collect();
        (0..nv)
            .into_par_iter()
            .map(|i| {
                let mut g = [0.0f64; 3];
                for p in &partials {
                    g[0] += p[i][0];
                    g[1] += p[i][1];
                    g[2] += p[i][2];
                }
                normalize(g)
            })
            .collect()
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-12)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The isosurface `phi = level` of a fill fraction (VOF or SPH color field), closed and faired:
/// * Single-cell conservative boundary fill for solid cells (`NaN`): solid cells immediately adjacent only to liquid
///   take their fluid neighbors' mean, while solid cells straddling liquid and air (e.g. thin baffles) stay `0` so liquid
///   never bleeds across thin walls; finite values are clamped to `[0, 1]` and padded with one ring of `0` so the liquid
///   is closed by faces on the box boundary where it touches it.
/// * Parallel Z-slab Marching Tetrahedra on the Kuhn subdivision of every cell (6 positively oriented tetrahedra about
///   the diagonal `0-7`, consistent across neighbors), one vertex per canonical grid edge, with exact topological
///   inside-to-outside winding per tetrahedron case yielding a closed, consistently oriented 2-manifold even on thin sheets
///   and splashes.
/// * Applies `smooth_iters` iterations of volume-preserving Taubin (1995) fairing (`λ = 0.33, μ = -0.34`) with axis pinning
///   on padded box faces so liquid caps stay flush against container walls while waterlines and free surfaces smooth cleanly.
/// * Recomputes smooth area-weighted outward unit normals ([`recompute_normals`]).
/// * Samples `speed` [m/s] onto each vertex when `speed` is provided, and computes per-vertex `foam ∈ [0, 1]` from dimensionless
///   outward crest curvature `κ = -(Δx · n) / l_mean` combined with normalized fluid speed (zero on calm pools and wall caps).
pub fn liquid_surface_with(
    phi: &VolumeGrid,
    level: f32,
    max_tris: usize,
    smooth_iters: usize,
    speed: Option<&VolumeGrid>,
    style: LiquidAppearance,
) -> LiquidMesh {
    // Six positively oriented Kuhn tetrahedra of the unit cube: det(v1 - v0, v2 - v0, v3 - v0) = +1.
    const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    // Topological triangle table for all 16 inside (phi >= level) bitmasks of a positively oriented tetrahedron
    // `(v0, v1, v2, v3)`. Each triangle corner is an edge `(a, b)` in local tet indices `0..4`, ordered so the
    // right-hand normal `(p1 - p0) × (p2 - p0)` points strictly from inside toward outside.
    const TET_CASES: [(usize, [[(usize, usize); 3]; 2]); 16] = [
        (0, [[(0, 0); 3]; 2]),                                     // 0:  0000
        (1, [[(0, 1), (0, 2), (0, 3)], [(0, 0); 3]]),              // 1:  0001 (in: 0)
        (1, [[(1, 0), (1, 3), (1, 2)], [(0, 0); 3]]),              // 2:  0010 (in: 1)
        (2, [[(0, 2), (0, 3), (1, 3)], [(0, 2), (1, 3), (1, 2)]]), // 3:  0011 (in: 0, 1)
        (1, [[(2, 0), (2, 1), (2, 3)], [(0, 0); 3]]),              // 4:  0100 (in: 2)
        (2, [[(0, 1), (2, 1), (2, 3)], [(0, 1), (2, 3), (0, 3)]]), // 5:  0101 (in: 0, 2)
        (2, [[(0, 1), (3, 2), (0, 2)], [(0, 1), (3, 1), (3, 2)]]), // 6:  0110 (in: 1, 2)
        (1, [[(3, 0), (3, 1), (3, 2)], [(0, 0); 3]]),              // 7:  0111 (out: 3)
        (1, [[(3, 0), (3, 2), (3, 1)], [(0, 0); 3]]),              // 8:  1000 (in: 3)
        (2, [[(0, 1), (0, 2), (3, 2)], [(0, 1), (3, 2), (3, 1)]]), // 9:  1001 (in: 0, 3)
        (2, [[(0, 1), (2, 3), (2, 1)], [(0, 1), (0, 3), (2, 3)]]), // 10: 1010 (in: 1, 3)
        (1, [[(2, 0), (2, 3), (2, 1)], [(0, 0); 3]]),              // 11: 1011 (out: 2)
        (2, [[(0, 2), (1, 3), (0, 3)], [(0, 2), (1, 2), (1, 3)]]), // 12: 1100 (in: 2, 3)
        (1, [[(1, 0), (1, 2), (1, 3)], [(0, 0); 3]]),              // 13: 1101 (out: 1)
        (1, [[(0, 1), (0, 3), (0, 2)], [(0, 0); 3]]),              // 14: 1110 (out: 0)
        (0, [[(0, 0); 3]; 2]),                                     // 15: 1111
    ];

    let n = phi.n.map(|x| x as usize);
    if n.iter().any(|x| *x == 0) || phi.values.len() != n[0] * n[1] * n[2] {
        return LiquidMesh { style, ..Default::default() };
    }

    // Single-cell conservative boundary fill directly into the 1-ring zero-padded grid `pv`:
    // solid cells (NaN) immediately adjacent only to liquid take their fluid neighbors' mean,
    // while solid cells straddling liquid and air (e.g. a 1-voxel thin baffle) stay 0 so liquid
    // never bleeds across thin walls onto the air side.
    let p = [n[0] + 2, n[1] + 2, n[2] + 2];
    let p_layer = p[0] * p[1];
    let mut pv = vec![0f32; p_layer * p[2]];
    let src_vals = &phi.values;
    pv[p_layer..p_layer * (n[2] + 1)].par_chunks_mut(p_layer).enumerate().for_each(|(k, plane)| {
        let k_off = k * n[1];
        for j in 0..n[1] {
            let row_src = (k_off + j) * n[0];
            let row_dst = (j + 1) * p[0];
            for i in 0..n[0] {
                let x = src_vals[row_src + i];
                let val = if x.is_finite() {
                    x.clamp(0.0, 1.0)
                } else {
                    let (mut sum, mut cnt) = (0.0f32, 0u32);
                    let (mut min_nb, mut max_nb) = (f32::INFINITY, f32::NEG_INFINITY);
                    let mut check = |ii: usize, jj: usize, kk: usize| {
                        let nb = src_vals[(kk * n[1] + jj) * n[0] + ii];
                        if nb.is_finite() {
                            let c = nb.clamp(0.0, 1.0);
                            sum += c;
                            cnt += 1;
                            min_nb = min_nb.min(c);
                            max_nb = max_nb.max(c);
                        }
                    };
                    if i > 0 {
                        check(i - 1, j, k);
                    }
                    if i + 1 < n[0] {
                        check(i + 1, j, k);
                    }
                    if j > 0 {
                        check(i, j - 1, k);
                    }
                    if j + 1 < n[1] {
                        check(i, j + 1, k);
                    }
                    if k > 0 {
                        check(i, j, k - 1);
                    }
                    if k + 1 < n[2] {
                        check(i, j, k + 1);
                    }
                    if cnt == 0 || (max_nb >= level && min_nb < level) {
                        0.0
                    } else {
                        (sum / cnt as f32).clamp(0.0, 1.0)
                    }
                };
                plane[row_dst + i + 1] = val;
            }
        }
    });

    // Parallel Z-slab Marching Tetrahedra with canonical 64-bit grid-edge IDs and fast non-SipHash deduplication.
    struct MtSlab {
        k_start: usize,
        k_end: usize,
        verts: Vec<[f64; 3]>,
        wall_pin: Vec<u8>,
        edge_keys: Vec<u64>,
        tris: Vec<[u32; 3]>,
    }

    let nz_cells = p[2] - 1;
    let target_slabs = (rayon::current_num_threads() * 4).min(nz_cells).max(1);
    let slab_z = nz_cells.div_ceil(target_slabs);
    let n_slabs = nz_cells.div_ceil(slab_z);
    let pv_ref: &[f32] = &pv;
    let phi_lo = phi.lo;
    let phi_h = phi.h;

    let slabs: Vec<MtSlab> = (0..n_slabs)
        .into_par_iter()
        .map(|s| {
            let k_start = s * slab_z;
            let k_end = (k_start + slab_z).min(nz_cells);
            let mut verts: Vec<[f64; 3]> = Vec::new();
            let mut wall_pin: Vec<u8> = Vec::new();
            let mut edge_keys: Vec<u64> = Vec::new();
            let mut tris: Vec<[u32; 3]> = Vec::new();
            let mut edges: FxMap<u64, u32> = FxMap::default();

            let mut vertex = |ca: usize, cb: usize, i: usize, j: usize, k: usize, ids: &[usize; 8]| -> u32 {
                let (ca, cb) = if ca < cb { (ca, cb) } else { (cb, ca) };
                // Every Kuhn edge satisfies `ca & cb == ca`, so `cb ^ ca ∈ 1..=7` encodes `(dx, dy, dz) ∈ {0,1}³ \ {0}`.
                let key = ((ids[ca] as u64) << 3) | ((cb ^ ca) as u64);
                *edges.entry(key).or_insert_with(|| {
                    let va = pv_ref[ids[ca]];
                    let vb = pv_ref[ids[cb]];
                    let t =
                        if (vb - va).abs() > 1e-30 { ((level - va) / (vb - va)).clamp(0.0, 1.0) as f64 } else { 0.5 };
                    let qa = [i + (ca & 1), j + ((ca >> 1) & 1), k + ((ca >> 2) & 1)];
                    let qb = [i + (cb & 1), j + ((cb >> 1) & 1), k + ((cb >> 2) & 1)];
                    let pa = [
                        phi_lo[0] + (qa[0] as f64 - 0.5) * phi_h[0],
                        phi_lo[1] + (qa[1] as f64 - 0.5) * phi_h[1],
                        phi_lo[2] + (qa[2] as f64 - 0.5) * phi_h[2],
                    ];
                    let pb = [
                        phi_lo[0] + (qb[0] as f64 - 0.5) * phi_h[0],
                        phi_lo[1] + (qb[1] as f64 - 0.5) * phi_h[1],
                        phi_lo[2] + (qb[2] as f64 - 0.5) * phi_h[2],
                    ];
                    verts.push([pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2])]);
                    let mut mask = 0u8;
                    for ax in 0..3 {
                        if qa[ax] == 0 || qb[ax] == 0 || qa[ax] == p[ax] - 1 || qb[ax] == p[ax] - 1 {
                            mask |= 1 << ax;
                        }
                    }
                    wall_pin.push(mask);
                    edge_keys.push(key);
                    verts.len() as u32 - 1
                })
            };

            'slab: for k in k_start..k_end {
                let z0 = k * p_layer;
                let z1 = z0 + p_layer;
                for j in 0..p[1] - 1 {
                    let r00 = z0 + j * p[0];
                    let r10 = r00 + p[0];
                    let r01 = z1 + j * p[0];
                    let r11 = r01 + p[0];
                    for i in 0..p[0] - 1 {
                        let ids =
                            [r00 + i, r00 + i + 1, r10 + i, r10 + i + 1, r01 + i, r01 + i + 1, r11 + i, r11 + i + 1];
                        let mut cell_mask = 0u8;
                        for b in 0..8 {
                            if pv_ref[ids[b]] >= level {
                                cell_mask |= 1 << b;
                            }
                        }
                        if cell_mask == 0 || cell_mask == 255 {
                            continue;
                        }
                        for t in TETS {
                            let tmask = (((cell_mask >> t[0]) & 1)
                                | (((cell_mask >> t[1]) & 1) << 1)
                                | (((cell_mask >> t[2]) & 1) << 2)
                                | (((cell_mask >> t[3]) & 1) << 3)) as usize;
                            let (ntri, tdef) = TET_CASES[tmask];
                            for ti in 0..ntri {
                                let e = tdef[ti];
                                let v0 = vertex(t[e[0].0], t[e[0].1], i, j, k, &ids);
                                let v1 = vertex(t[e[1].0], t[e[1].1], i, j, k, &ids);
                                let v2 = vertex(t[e[2].0], t[e[2].1], i, j, k, &ids);
                                tris.push([v0, v1, v2]);
                            }
                        }
                        if tris.len() > max_tris {
                            break 'slab;
                        }
                    }
                }
            }

            drop(vertex);
            MtSlab { k_start, k_end, verts, wall_pin, edge_keys, tris }
        })
        .collect();

    let total_verts_est: usize = slabs.iter().map(|s| s.verts.len()).sum();
    let total_tris_est: usize = slabs.iter().map(|s| s.tris.len()).sum::<usize>().min(max_tris.saturating_add(1024));
    let mut out = LiquidMesh {
        verts: Vec::with_capacity(total_verts_est),
        tris: Vec::with_capacity(total_tris_est),
        style,
        ..Default::default()
    };
    let mut wall_pin: Vec<u8> = Vec::with_capacity(total_verts_est);
    let mut prev_seam: FxMap<u64, u32> = FxMap::default();
    let mut remap: Vec<u32> = Vec::new();

    for (si, slab) in slabs.into_iter().enumerate() {
        if slab.tris.is_empty() {
            prev_seam.clear();
            continue;
        }
        let has_next = si + 1 < n_slabs;
        let mut next_seam: FxMap<u64, u32> = FxMap::default();
        remap.clear();
        remap.reserve(slab.verts.len());
        for lv in 0..slab.verts.len() {
            let key = slab.edge_keys[lv];
            let dir = key & 7;
            let a_z = ((key >> 3) as usize) / p_layer;
            let gid = if (dir & 4) == 0 && a_z == slab.k_start {
                if let Some(&existing) = prev_seam.get(&key) {
                    existing
                } else {
                    let id = out.verts.len() as u32;
                    out.verts.push(slab.verts[lv]);
                    wall_pin.push(slab.wall_pin[lv]);
                    id
                }
            } else if has_next && (dir & 4) == 0 && a_z == slab.k_end {
                let id = out.verts.len() as u32;
                out.verts.push(slab.verts[lv]);
                wall_pin.push(slab.wall_pin[lv]);
                next_seam.insert(key, id);
                id
            } else {
                let id = out.verts.len() as u32;
                out.verts.push(slab.verts[lv]);
                wall_pin.push(slab.wall_pin[lv]);
                id
            };
            remap.push(gid);
        }
        for t in slab.tris {
            out.tris.push([remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]);
        }
        prev_seam = next_seam;
        if out.tris.len() > max_tris {
            break;
        }
    }

    if out.tris.is_empty() || out.verts.is_empty() {
        return out;
    }

    let adj = build_mesh_adjacency(out.verts.len(), &out.tris);
    if smooth_iters > 0 {
        taubin_smooth_pinned(&mut out.verts, &adj, smooth_iters, Some(&wall_pin));
    }
    out.normals = recompute_normals(&out.verts, &out.tris);

    // Sample optional fluid speed [m/s] onto each surface vertex (nudging half a cell inward if right on a solid cell).
    let u_scale = if let Some(sg) = speed.filter(|g| !g.is_empty()) {
        let h_min = phi.h[0].min(phi.h[1]).min(phi.h[2]).max(1e-9);
        out.speed = out
            .verts
            .par_iter()
            .zip(out.normals.par_iter())
            .map(|(pt, nm)| {
                if let Some(u) = sg.sample(*pt) {
                    u.max(0.0)
                } else {
                    let inward = [
                        pt[0] - 0.5 * h_min * nm[0] as f64,
                        pt[1] - 0.5 * h_min * nm[1] as f64,
                        pt[2] - 0.5 * h_min * nm[2] as f64,
                    ];
                    sg.sample(inward).unwrap_or(0.0).max(0.0)
                }
            })
            .collect();
        sg.percentile_range(0.0, 0.99)[1].max(0.35)
    } else {
        1.0
    };

    // Per-vertex crest/curvature + velocity foam in [0, 1]; zero on container wall caps.
    let raw_foam: Vec<f32> = (0..out.verts.len())
        .into_par_iter()
        .map(|i| {
            if wall_pin[i] != 0 {
                return 0.0;
            }
            let start = adj.offsets[i];
            let end = adj.offsets[i + 1];
            let f_curv = if start < end {
                let p = out.verts[i];
                let n = out.normals[i];
                let mut lap = [0.0f64; 3];
                let mut len_sum = 0.0f64;
                for &nb in &adj.neighbors[start..end] {
                    let q = out.verts[nb as usize];
                    let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                    lap[0] += d[0];
                    lap[1] += d[1];
                    lap[2] += d[2];
                    len_sum += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                }
                let inv = 1.0 / (end - start) as f64;
                let mean_len = (len_sum * inv).max(1e-12);
                let l_dot_n =
                    (lap[0] * inv) * n[0] as f64 + (lap[1] * inv) * n[1] as f64 + (lap[2] * inv) * n[2] as f64;
                let kappa_crest = (-l_dot_n / mean_len) as f32;
                smoothstep_f32(0.10, 0.42, kappa_crest)
            } else {
                0.0
            };
            let f_speed = if !out.speed.is_empty() {
                let u_norm = (out.speed[i] / u_scale).clamp(0.0, 2.0);
                smoothstep_f32(0.45, 1.15, u_norm)
            } else {
                0.0
            };
            (1.0 - (1.0 - f_curv) * (1.0 - 0.65 * f_speed)).clamp(0.0, 1.0)
        })
        .collect();

    // One gentle diffusion pass on interior vertices removes single-vertex speckle while keeping crests crisp.
    out.foam = (0..out.verts.len())
        .into_par_iter()
        .map(|i| {
            if wall_pin[i] != 0 {
                return 0.0;
            }
            let start = adj.offsets[i];
            let end = adj.offsets[i + 1];
            if start == end {
                return raw_foam[i];
            }
            let mut s = 0.0f32;
            for &nb in &adj.neighbors[start..end] {
                s += raw_foam[nb as usize];
            }
            (0.6 * raw_foam[i] + 0.4 * (s / (end - start) as f32)).clamp(0.0, 1.0)
        })
        .collect();

    out
}

/// Backwards-compatible VOF liquid surface reconstruction: calls [`liquid_surface_with`] with 4 Taubin fairing
/// iterations, no speed volume, and [`LiquidAppearance::Water`].
pub fn liquid_surface(phi: &VolumeGrid, level: f32, max_tris: usize) -> LiquidMesh {
    liquid_surface_with(phi, level, max_tris, 4, None, LiquidAppearance::Water)
}

// ================================================================================================ magnetics

/// A per-element magnitude of the 3D magnetics domains to render as a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagQuantity {
    /// |B| [T]
    BMag,
    /// |H| [A/m]
    HMag,
    /// |J| [A/m²]
    JMag,
}

impl MagQuantity {
    pub fn parse(s: &str) -> Option<MagQuantity> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bmag" | "b" | "|b|" => Some(MagQuantity::BMag),
            "hmag" | "h" | "|h|" => Some(MagQuantity::HMag),
            "jmag" | "j" | "|j|" => Some(MagQuantity::JMag),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            MagQuantity::BMag => "|B| [T]",
            MagQuantity::HMag => "|H| [A/m]",
            MagQuantity::JMag => "|J| [A/m²]",
        }
    }
}

/// A per-element (tetrahedron) magnitude of the 3D magnetics domains of `viz` in frame `frame` (the last frame when the
/// domain has fewer), resampled onto a regular grid over the meshes' bounding box with cubic cells and at most `max_cells`
/// cells along the longest side: each cell center takes the value of the tetrahedron that contains it (piecewise constant,
/// as the FE solution is per element; the shader's trilinear interpolation then blends neighboring cells), cells outside every
/// mesh get `NaN`. None when no domain has the quantity.
pub fn mag_volume(viz: &Mag3dViz, frame: usize, q: MagQuantity, max_cells: u32) -> Option<VolumeGrid> {
    struct Dom<'a> {
        d: &'a omp_core::mag::viz::Mag3dDomainViz,
        vals: Vec<f32>,
    }
    let doms: Vec<Dom> = viz
        .domains
        .iter()
        .filter_map(|d| {
            let fr = d.frames.get(frame).or_else(|| d.frames.last())?;
            let qf = match q {
                MagQuantity::BMag => &fr.b_mag,
                MagQuantity::HMag => &fr.h_mag,
                MagQuantity::JMag => &fr.j_mag,
            };
            (qf.len() == d.tets.len() && !d.tets.is_empty() && !d.verts.is_empty())
                .then(|| Dom { d, vals: qf.decode() })
        })
        .collect();
    if doms.is_empty() {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in doms.iter().flat_map(|d| d.d.verts.iter()) {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a] as f64);
            hi[a] = hi[a].max(p[a] as f64);
        }
    }
    let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]).max(0.0));
    let emax = ext.iter().cloned().fold(0.0, f64::max).max(1e-9);
    let cells = max_cells.clamp(2, 512) as f64;
    let h = emax / cells;
    let n = ext.map(|e| ((e / h).ceil() as u32).clamp(1, max_cells.clamp(2, 512)));
    let hh = [h; 3];
    let nu = n.map(|x| x as usize);
    let layer = nu[0] * nu[1];
    let mut values = vec![f32::NAN; layer * nu[2]];
    // tetrahedra with the inverse of their edge matrix, bucketed by the z layers of cell centers they span
    struct Tet {
        a: [f64; 3],
        inv: [[f64; 3]; 3],
        lo: [f64; 3],
        hi: [f64; 3],
        v: f32,
    }
    let mut tets: Vec<Tet> = vec![];
    for dm in &doms {
        for (ti, t) in dm.d.tets.iter().enumerate() {
            let p = t.map(|i| dm.d.verts.get(i as usize).map_or([0.0; 3], |v| [v[0] as f64, v[1] as f64, v[2] as f64]));
            let e = [0, 1, 2].map(|k| [p[k + 1][0] - p[0][0], p[k + 1][1] - p[0][1], p[k + 1][2] - p[0][2]]);
            // columns e0 e1 e2: solve M x = r with M = [e0 e1 e2]
            let det = e[0][0] * (e[1][1] * e[2][2] - e[2][1] * e[1][2])
                - e[1][0] * (e[0][1] * e[2][2] - e[2][1] * e[0][2])
                + e[2][0] * (e[0][1] * e[1][2] - e[1][1] * e[0][2]);
            if det.abs() < 1e-300 || !dm.vals[ti].is_finite() {
                continue;
            }
            let m = |r: usize, c: usize| e[c][r];
            let inv = [
                [
                    (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) / det,
                    (m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2)) / det,
                    (m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1)) / det,
                ],
                [
                    (m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2)) / det,
                    (m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0)) / det,
                    (m(0, 2) * m(1, 0) - m(0, 0) * m(1, 2)) / det,
                ],
                [
                    (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0)) / det,
                    (m(0, 1) * m(2, 0) - m(0, 0) * m(2, 1)) / det,
                    (m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0)) / det,
                ],
            ];
            let tl = [0, 1, 2].map(|a| p.iter().map(|x| x[a]).fold(f64::INFINITY, f64::min));
            let th = [0, 1, 2].map(|a| p.iter().map(|x| x[a]).fold(f64::NEG_INFINITY, f64::max));
            tets.push(Tet { a: p[0], inv, lo: tl, hi: th, v: dm.vals[ti] });
        }
    }
    let cell_range = |a: usize, l: f64, u: f64| -> (usize, usize) {
        let i0 = ((l - lo[a]) / h - 0.5).ceil().max(0.0) as usize;
        let i1 = (((u - lo[a]) / h - 0.5).floor()).min(nu[a] as f64 - 1.0);
        if i1 < 0.0 { (1, 0) } else { (i0, i1 as usize) }
    };
    let mut by_layer: Vec<Vec<u32>> = vec![vec![]; nu[2]];
    for (ti, t) in tets.iter().enumerate() {
        let (k0, k1) = cell_range(2, t.lo[2], t.hi[2]);
        for b in by_layer.iter_mut().take(k1.min(nu[2].saturating_sub(1)) + 1).skip(k0) {
            b.push(ti as u32);
        }
    }
    const EPS: f64 = 1e-9;
    values.par_chunks_mut(layer.max(1)).enumerate().for_each(|(k, row)| {
        let z = lo[2] + (k as f64 + 0.5) * h;
        for &ti in &by_layer[k] {
            let t = &tets[ti as usize];
            let (i0, i1) = cell_range(0, t.lo[0], t.hi[0]);
            let (j0, j1) = cell_range(1, t.lo[1], t.hi[1]);
            for j in j0..=j1.min(nu[1].saturating_sub(1)) {
                if j1 < j0 {
                    break;
                }
                let y = lo[1] + (j as f64 + 0.5) * h;
                for i in i0..=i1.min(nu[0].saturating_sub(1)) {
                    if i1 < i0 {
                        break;
                    }
                    let x = lo[0] + (i as f64 + 0.5) * h;
                    let r = [x - t.a[0], y - t.a[1], z - t.a[2]];
                    let b = [0, 1, 2].map(|row| t.inv[row][0] * r[0] + t.inv[row][1] * r[1] + t.inv[row][2] * r[2]);
                    if b[0] >= -EPS && b[1] >= -EPS && b[2] >= -EPS && b[0] + b[1] + b[2] <= 1.0 + EPS {
                        row[j * nu[0] + i] = t.v;
                    }
                }
            }
        }
    });
    Some(VolumeGrid::new(q.label(), n, lo, hh, values))
}

// ================================================================================================ media of a scene

/// A scalar volume with its transfer function, ready for the path tracer.
#[derive(Clone, Debug)]
pub struct MediumVolume {
    pub grid: Arc<VolumeGrid>,
    pub tf: TransferFunction,
    /// value range of the colormap and the opacity curve
    pub range: [f32; 2],
    pub cmap: Option<Colormap>,
    /// the volume also attenuates secondary rays and the shadow rays of surfaces (off: it is seen along camera rays only)
    pub shadows: bool,
}

/// What the path tracer draws besides the surfaces of a [`super::scene::RenderScene`] (the raster ignores it): one scalar
/// volume and the liquid surfaces of VOF / SPH domains (each [`LiquidMesh`] carries its own [`LiquidAppearance`] preset;
/// `liquid_ior` / `liquid_absorption` act as fallback or custom override for `Water`, and `liquid_absorption_scale` scales
/// each dielectric preset's Beer-Lambert absorption).
#[derive(Clone, Debug)]
pub struct SceneMedia {
    pub volume: Option<MediumVolume>,
    pub liquids: Vec<LiquidMesh>,
    /// index of refraction of the liquid (water: 1.333)
    pub liquid_ior: f32,
    /// absorption coefficient of the liquid, linear sRGB primaries [1/m]
    pub liquid_absorption: [f32; 3],
    /// scalar multiplier on each dielectric liquid preset's Beer-Lambert absorption (default 1.0)
    pub liquid_absorption_scale: f32,
}

impl Default for SceneMedia {
    fn default() -> Self {
        SceneMedia {
            volume: None,
            liquids: Vec::new(),
            liquid_ior: 0.0,
            liquid_absorption: [0.0; 3],
            liquid_absorption_scale: 1.0,
        }
    }
}

/// Absorption coefficient of pure water at the sRGB primaries' dominant wavelengths (about 610 / 550 / 465 nm) [1/m]
/// (Pope & Fry 1997, Table 3: 0.2730 at 610 nm (rounded up for the red primary's spread toward 650 nm, 0.340),
/// 0.0565 at 550 nm, 0.0137 at 465 nm).
pub const WATER_ABSORPTION: [f32; 3] = [0.30, 0.0565, 0.0137];

/// Index of refraction of water at 20 °C, 589 nm.
pub const WATER_IOR: f32 = 1.333;

// ================================================================================================ GPU binding of the path tracer

/// Bytes of the uniform block of the volume (`VolU` in `shaders/vol_track.wgsl`): six `vec4` and the table.
pub const VOL_UNIFORM_BYTES: u64 = 96 + 16 * TF_LUT as u64;
/// `VolU.n.w` bit: there is a volume.
pub const VOL_FLAG_ON: u32 = 1;
/// `VolU.n.w` bit: the volume also acts on secondary and shadow rays.
pub const VOL_FLAG_SECONDARY: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolHeader {
    lo: [f32; 4],
    h: [f32; 4],
    n: [u32; 4],
    nb: [u32; 4],
    tf: [f32; 4],
    misc: [f32; 4],
}

/// A volume prepared for the path tracer: the grid, the transfer table in world units and the integrator settings.
#[derive(Clone, Debug)]
pub struct PtVolume {
    pub grid: Arc<VolumeGrid>,
    /// [`TF_LUT`] entries: linear RGB emission color, extinction sigma_t [1/m]
    pub lut: Vec<[f32; 4]>,
    /// value at u = 0 and at u = 1
    pub range: [f32; 2],
    /// single-scattering albedo, Henyey-Greenstein g
    pub albedo: f32,
    pub anisotropy: f32,
    /// the majorant is this many times the tight bound (>= 1; a larger value only adds null collisions, i.e. more lookups, and leaves the delta-tracking estimate unchanged in
    /// distribution; the checks use 2 to exercise them)
    pub majorant_scale: f32,
    pub shadows: bool,
}

impl PtVolume {
    /// The volume of `m` (table from its transfer function, the unit distance from the grid when not given).
    pub fn from_medium(m: &MediumVolume) -> PtVolume {
        let ud = m.tf.unit_distance_for(&m.grid);
        PtVolume {
            grid: m.grid.clone(),
            lut: m.tf.lut(m.cmap, ud),
            range: m.range,
            albedo: m.tf.albedo.clamp(0.0, 1.0),
            anisotropy: m.tf.anisotropy.clamp(-0.99, 0.99),
            majorant_scale: 1.0,
            shadows: m.shadows,
        }
    }

    /// `1 / (range[1] - range[0])`.
    pub fn inv_span(&self) -> f32 {
        let s = self.range[1] - self.range[0];
        if s.abs() > 1e-30 { 1.0 / s } else { 1.0 }
    }

    /// The brick majorants in render units (1 / render unit) for a render space of radius `radius` [m].
    pub fn majorants(&self, radius: f64) -> Vec<f32> {
        let lut_r: Vec<[f32; 4]> = self.lut.iter().map(|e| [e[0], e[1], e[2], (e[3] as f64 * radius) as f32]).collect();
        majorant_bricks(&self.grid, &lut_r, self.range[0], self.inv_span(), self.majorant_scale)
    }

    /// World bounds of the grid.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.grid.bounds()
    }
}

fn r32_texture_3d(rd: &RenderDevice, label: &str, n: [u32; 3], data: &[f32]) -> (wgpu::Texture, wgpu::TextureView) {
    let size = wgpu::Extent3d { width: n[0].max(1), height: n[1].max(1), depth_or_array_layers: n[2].max(1) };
    let texture = rd.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let full = (size.width * size.height * size.depth_or_array_layers) as usize;
    let zeros;
    let bytes: &[f32] = if data.len() == full {
        data
    } else {
        zeros = vec![0f32; full];
        &zeros
    };
    rd.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(bytes),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// The three bindings of the volume in the path tracer's bind group (`shaders/vol_track.wgsl`): the field (`R32Float` 3D
/// texture, `textureLoad` only), the brick majorants (`R32Float` 3D texture, one texel per brick, render units) and the
/// uniform block (grid placement in render space, transfer table, flags; it also carries the render-space radius that
/// converts the liquid's absorption from 1/m). Without a volume the textures are 1 x 1 x 1 and the flags 0.
pub struct VolumeBinding {
    _field: wgpu::Texture,
    field_view: wgpu::TextureView,
    _major: wgpu::Texture,
    major_view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    /// GPU bytes of the two textures
    pub bytes: u64,
}

impl VolumeBinding {
    /// Layout entries of the bindings `first`, `first + 1` (textures) and `first + 2` (uniform).
    pub fn layout_entries(first: u32) -> [wgpu::BindGroupLayoutEntry; 3] {
        let tex = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        [
            tex(first),
            tex(first + 1),
            wgpu::BindGroupLayoutEntry {
                binding: first + 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(VOL_UNIFORM_BYTES),
                },
                count: None,
            },
        ]
    }

    /// Uploads `vol` for the render space `space` (None: an empty binding).
    pub fn new(rd: &RenderDevice, vol: Option<&PtVolume>, space: &RenderSpace) -> VolumeBinding {
        let radius = space.radius.max(1e-300);
        let mut head = VolHeader {
            lo: [0.0; 4],
            h: [1.0, 1.0, 1.0, 0.0],
            n: [1, 1, 1, 0],
            nb: [1, 1, 1, BRICK],
            tf: [0.0, 1.0, 0.0, 0.0],
            misc: [radius as f32, 1.0, 0.0, 0.0],
        };
        let mut lut = vec![[0f32; 4]; TF_LUT];
        let (field, major, bytes) = match vol.filter(|v| !v.grid.is_empty() && v.lut.len() == TF_LUT) {
            Some(v) => {
                let g = &v.grid;
                head.lo = [
                    ((g.lo[0] - space.center[0]) / radius) as f32,
                    ((g.lo[1] - space.center[1]) / radius) as f32,
                    ((g.lo[2] - space.center[2]) / radius) as f32,
                    1.0,
                ];
                head.h = [(g.h[0] / radius) as f32, (g.h[1] / radius) as f32, (g.h[2] / radius) as f32, 0.0];
                let flags = VOL_FLAG_ON | if v.shadows { VOL_FLAG_SECONDARY } else { 0 };
                head.n = [g.n[0].max(1), g.n[1].max(1), g.n[2].max(1), flags];
                head.nb = [g.nb[0].max(1), g.nb[1].max(1), g.nb[2].max(1), BRICK];
                head.tf = [v.range[0], v.inv_span(), v.albedo, v.anisotropy];
                for (o, e) in lut.iter_mut().zip(&v.lut) {
                    *o = [e[0], e[1], e[2], (e[3] as f64 * radius) as f32];
                }
                let maj = v.majorants(radius);
                let f = r32_texture_3d(rd, "pt volume field", g.n, &g.values);
                let m = r32_texture_3d(rd, "pt volume majorants", g.nb, &maj);
                (f, m, 4 * (g.values.len() + maj.len()) as u64)
            }
            None => (
                r32_texture_3d(rd, "pt volume field (none)", [1; 3], &[0.0]),
                r32_texture_3d(rd, "pt volume majorants (none)", [1; 3], &[0.0]),
                8,
            ),
        };
        let mut bytes_u: Vec<u8> = bytemuck::bytes_of(&head).to_vec();
        bytes_u.extend_from_slice(bytemuck::cast_slice(&lut));
        let uniform = buffer_with(rd, "pt volume uniform", wgpu::BufferUsages::UNIFORM, &bytes_u);
        VolumeBinding { _field: field.0, field_view: field.1, _major: major.0, major_view: major.1, uniform, bytes }
    }

    /// Bind group entries for the bindings `first` .. `first + 2` (as in [`VolumeBinding::layout_entries`]).
    pub fn entries(&self, first: u32) -> [wgpu::BindGroupEntry<'_>; 3] {
        [
            wgpu::BindGroupEntry { binding: first, resource: wgpu::BindingResource::TextureView(&self.field_view) },
            wgpu::BindGroupEntry { binding: first + 1, resource: wgpu::BindingResource::TextureView(&self.major_view) },
            wgpu::BindGroupEntry { binding: first + 2, resource: self.uniform.as_entire_binding() },
        ]
    }
}

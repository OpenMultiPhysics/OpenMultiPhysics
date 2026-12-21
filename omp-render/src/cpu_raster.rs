//! Software rasterizer of the projected [`Scene`]: a z-buffer with perspective-correct depth, analytic spheres and
//! antialiased line segments, in parallel bands of rows. It needs no GPU or window (thumbnails, headless renders) and
//! is the fallback of the 3D viewer without wgpu.

use super::project::{Scene, Sphere};
use super::scene::{BG_ID, dot};
use ecolor::Color32;
use emath::Pos2;
use rayon::prelude::*;

/// The image of a rasterization and, when asked for, the component and depth of the surface at each pixel.
pub struct Raster {
    pub w: usize,
    pub h: usize,
    /// opaque pixels, row by row from the top left
    pub pixels: Vec<Color32>,
    pub pick: Option<PickBuffer>,
}

impl Raster {
    /// The pixels as RGBA bytes.
    pub fn rgba_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for c in &self.pixels {
            out.extend_from_slice(&c.to_array());
        }
        out
    }
}

/// Component and inverse depth per pixel of a software-rendered frame.
pub struct PickBuffer {
    pub w: usize,
    pub h: usize,
    /// pixels per point
    pub scale: f32,
    /// top-left corner of the view (points)
    pub origin: Pos2,
    /// component (pick id) per pixel, [`BG_ID`] where there is no surface
    pub ids: Vec<u32>,
    /// inverse camera depth per pixel (0: none)
    pub inv_z: Vec<f32>,
}

impl PickBuffer {
    /// Component and depth of the surface at the screen point `p`.
    pub fn lookup(&self, p: Pos2) -> Option<(u32, f32)> {
        let (x, y) = (((p.x - self.origin.x) * self.scale).floor(), ((p.y - self.origin.y) * self.scale).floor());
        if x < 0.0 || y < 0.0 || x as usize >= self.w || y as usize >= self.h {
            return None;
        }
        let k = y as usize * self.w + x as usize;
        let (id, iz) = (self.ids[k], self.inv_z[k]);
        (id != BG_ID && iz > 0.0).then(|| (id, 1.0 / iz))
    }
}

/// A line segment in pixels: ends, half width, inverse depths and color (0..255, alpha 0..1).
struct SegPx {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    r: f32,
    iza: f32,
    izb: f32,
    c: [f32; 4],
    id: u32,
}

/// Keeps the part of the interval [*lo, *hi] of u where lo_v ≤ k·u + c ≤ hi_v; false if none.
fn clip_linear(k: f32, c: f32, lo_v: f32, hi_v: f32, lo: &mut f32, hi: &mut f32) -> bool {
    if k.abs() < 1e-12 {
        return c >= lo_v && c <= hi_v;
    }
    let (u0, u1) = ((lo_v - c) / k, (hi_v - c) / k);
    *lo = lo.max(u0.min(u1));
    *hi = hi.min(u0.max(u1));
    true
}

/// x-interval of the row y = `py` covered by the capsule of `s` widened to radius `rr`.
fn capsule_span(s: &SegPx, py: f32, rr: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (cx, cy) in [(s.ax, s.ay), (s.bx, s.by)] {
        let dy = py - cy;
        if dy.abs() <= rr {
            let dx = (rr * rr - dy * dy).sqrt();
            lo = lo.min(cx - dx);
            hi = hi.max(cx + dx);
        }
    }
    let (dx, dy) = (s.bx - s.ax, s.by - s.ay);
    let l2 = dx * dx + dy * dy;
    if l2 > 1e-6 {
        let len = l2.sqrt();
        let ry = py - s.ay;
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::INFINITY);
        // along the segment: t = (u·dx + ry·dy) / l² in [0, 1]; across: (u·dy − ry·dx) / len in [−rr, rr]
        let along = clip_linear(dx / l2, ry * dy / l2, 0.0, 1.0, &mut a, &mut b);
        let across = clip_linear(dy / len, -ry * dx / len, -rr, rr, &mut a, &mut b);
        if along && across && a <= b {
            lo = lo.min(s.ax + a);
            hi = hi.max(s.ax + b);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Software rasterizer with a z-buffer: triangles (per-vertex colors, perspective-correct depth),
/// analytic spheres and depth-tested, antialiased line segments, in parallel row bands. `origin`
/// is the top-left corner of the view (points), `scale` pixels per point. With `pick`, also the
/// component and depth of each pixel's surface.
pub fn rasterize(sc: &Scene, origin: Pos2, w: usize, h: usize, scale: f32, bg: Color32, pick: bool) -> Raster {
    let (tris, spheres) = (&sc.tris, &sc.spheres);
    // view ray (x, y, 1) of a pixel, and the light in camera coordinates
    let center = sc.cam.c;
    let ortho = sc.cam.ortho;
    let ortho_scale = sc.cam.ortho_scale as f32;
    let ifocal = 1.0 / sc.cam.focal as f32;
    let light = [sc.cam.r, sc.cam.u, sc.cam.f].map(|a| dot(a, sc.light) as f32);
    const BAND: usize = 32;
    const EPS: f32 = 1e-5;
    let nb = h.div_ceil(BAND);
    let px = |p: Pos2| ((p.x - origin.x) * scale, (p.y - origin.y) * scale);
    let bin_rows = |bins: &mut Vec<Vec<u32>>, i: usize, ylo: f32, yhi: f32, xlo: f32, xhi: f32| {
        if yhi < 0.0 || ylo >= h as f32 || xhi < 0.0 || xlo >= w as f32 {
            return;
        }
        let (y0, y1) = (ylo.floor().max(0.0) as usize, (yhi.ceil().max(0.0) as usize).min(h - 1));
        for b in y0 / BAND..=y1 / BAND {
            bins[b].push(i as u32);
        }
    };
    // triangles, spheres and segments binned by row band
    let tri_px: Vec<[(f32, f32); 3]> = tris.par_iter().map(|t| t.p.map(px)).collect();
    let mut bins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, t) in tri_px.iter().enumerate() {
        let (ylo, yhi) = (t[0].1.min(t[1].1).min(t[2].1), t[0].1.max(t[1].1).max(t[2].1));
        let (xlo, xhi) = (t[0].0.min(t[1].0).min(t[2].0), t[0].0.max(t[1].0).max(t[2].0));
        bin_rows(&mut bins, i, ylo, yhi, xlo, xhi);
    }
    let mut sbins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, s) in spheres.iter().enumerate() {
        let (a, b) = (px(s.bounds.min), px(s.bounds.max));
        bin_rows(&mut sbins, i, a.1, b.1, a.0, b.0);
    }
    let segs: Vec<SegPx> = sc
        .segs
        .iter()
        .map(|s| {
            let (a, b) = (px(s.a), px(s.b));
            let c = [s.rgba[0] as f32, s.rgba[1] as f32, s.rgba[2] as f32, s.rgba[3] as f32 / 255.0];
            let (iza, izb) =
                if ortho { (s.za.max(1e-9), s.zb.max(1e-9)) } else { (1.0 / s.za.max(1e-9), 1.0 / s.zb.max(1e-9)) };
            SegPx { ax: a.0, ay: a.1, bx: b.0, by: b.1, r: (s.r * scale).max(0.5), iza, izb, c, id: s.id }
        })
        .collect();
    let mut lbins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, s) in segs.iter().enumerate() {
        let m = s.r + 1.0;
        bin_rows(&mut lbins, i, s.ay.min(s.by) - m, s.ay.max(s.by) + m, s.ax.min(s.bx) - m, s.ax.max(s.bx) + m);
    }
    let mut pixels = vec![bg; w * h];
    let mut ids = vec![BG_ID; if pick { w * h } else { 0 }];
    let mut inv_z = vec![0f32; if pick { w * h } else { 0 }];
    // with picking off, the pick buffers are empty: one empty chunk per band keeps the zip aligned
    let id_chunks: Vec<&mut [u32]> =
        if pick { ids.chunks_mut(w * BAND).collect() } else { (0..nb).map(|_| Default::default()).collect() };
    let iz_chunks: Vec<&mut [f32]> =
        if pick { inv_z.chunks_mut(w * BAND).collect() } else { (0..nb).map(|_| Default::default()).collect() };
    pixels
        .par_chunks_mut(w * BAND)
        .zip(id_chunks)
        .zip(iz_chunks)
        .zip(bins.par_iter())
        .zip(sbins.par_iter())
        .zip(lbins.par_iter())
        .enumerate()
        .for_each(|(band, (((((rows, idc), izc), bin), sbin), lbin))| {
            #[derive(Default)]
            struct BandScratch {
                zb: Vec<f32>,
                idb: Vec<u32>,
                col: Vec<[f32; 3]>,
                slot: Vec<u32>,
                edge_pixels: Vec<usize>,
                sz: Vec<[f32; 4]>,
                scol: Vec<[[f32; 3]; 4]>,
            }
            thread_local! {
                static SCRATCH: std::cell::RefCell<BandScratch> = std::cell::RefCell::new(BandScratch::default());
            }
            SCRATCH.with(|cell| {
            let mut sc_buf = cell.borrow_mut();
            let y_base = band * BAND;
            let nrows = rows.len() / w;
            let y_last = y_base + nrows - 1;
            let npix = rows.len();
            let bgc = [bg.r() as f32, bg.g() as f32, bg.b() as f32];
            // inverse depth (larger = nearer)
            sc_buf.zb.clear();
            sc_buf.zb.resize(npix, 0.0);
            // component per pixel (also kept without picking: edge detection for the antialiasing)
            sc_buf.idb.clear();
            sc_buf.idb.resize(npix, BG_ID);
            sc_buf.col.clear();
            sc_buf.col.resize(npix, bgc);
            let BandScratch { zb, idb, col, slot, edge_pixels, sz, scol } = &mut *sc_buf;
            // opaque triangles first, translucent ones after the spheres
            let tri_pass = |translucent: bool, zb: &mut [f32], col: &mut [[f32; 3]], idb: &mut [u32]| {
                for &ti in bin {
                    let t = &tris[ti as usize];
                    if t.blend != translucent {
                        continue;
                    }
                    let p = tri_px[ti as usize];
                    let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
                    if area.abs() < 1e-12 {
                        continue;
                    }
                    let x0 = p[0].0.min(p[1].0).min(p[2].0).floor().max(0.0) as usize;
                    let x1 = (p[0].0.max(p[1].0).max(p[2].0).ceil().max(0.0) as usize).min(w - 1);
                    let ty0 = p[0].1.min(p[1].1).min(p[2].1).floor().max(y_base as f32) as usize;
                    let ty1 = (p[0].1.max(p[1].1).max(p[2].1).ceil().max(0.0) as usize).min(y_last);
                    if x0 > x1 || ty0 > ty1 {
                        continue;
                    }
                    // barycentric weights as linear functions w = a·x + b·y + c
                    let inv = 1.0 / area;
                    let edge = |pa: (f32, f32), pb: (f32, f32)| {
                        ((pa.1 - pb.1) * inv, (pb.0 - pa.0) * inv, (pa.0 * pb.1 - pa.1 * pb.0) * inv)
                    };
                    let e0 = edge(p[1], p[2]);
                    let e1 = edge(p[2], p[0]);
                    let e2 = (-e0.0 - e1.0, -e0.1 - e1.1, 1.0 - e0.2 - e1.2);
                    let iz = t.d.map(|d| 1.0 / d.max(1e-9));
                    let cs = t.colors.map(|c| {
                        let [r, g, b, _] = c.to_srgba_unmultiplied();
                        [r as f32, g as f32, b as f32]
                    });
                    let alpha = t.colors.iter().map(|c| c.a() as f32).sum::<f32>() / 765.0;
                    for y in ty0..=ty1 {
                        let py = y as f32 + 0.5;
                        // pixel centers of the row inside all three edges
                        let (mut xl, mut xr) = (x0 as f32 + 0.5, x1 as f32 + 0.5);
                        let mut empty = false;
                        let rowc = [e0, e1, e2].map(|e| e.1 * py + e.2);
                        for (e, c) in [e0, e1, e2].iter().zip(rowc) {
                            if e.0 > 1e-12 {
                                xl = xl.max((-EPS - c) / e.0);
                            } else if e.0 < -1e-12 {
                                xr = xr.min((-EPS - c) / e.0);
                            } else if c < -EPS {
                                empty = true;
                            }
                        }
                        if empty || xl > xr {
                            continue;
                        }
                        let xs = ((xl - 0.5).ceil().max(x0 as f32)) as usize;
                        let xe = ((xr - 0.5).floor().min(x1 as f32)).max(-1.0);
                        if xe < xs as f32 {
                            continue;
                        }
                        for x in xs..=xe as usize {
                            let pxx = x as f32 + 0.5;
                            let w0 = e0.0 * pxx + rowc[0];
                            let w1 = e1.0 * pxx + rowc[1];
                            let w2 = e2.0 * pxx + rowc[2];
                            if w0 < -EPS || w1 < -EPS || w2 < -EPS {
                                continue;
                            }
                            let z = if ortho {
                                1.0 / (w0 * t.d[0] + w1 * t.d[1] + w2 * t.d[2]).max(1e-6)
                            } else {
                                w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
                            };
                            let k = (y - y_base) * w + x;
                            if z > zb[k] {
                                let c = [0, 1, 2].map(|j| w0 * cs[0][j] + w1 * cs[1][j] + w2 * cs[2][j]);
                                if translucent {
                                    // blended over what is behind, no depth write
                                    col[k] = [0, 1, 2].map(|j| col[k][j] * (1.0 - alpha) + c[j] * alpha);
                                } else {
                                    zb[k] = z;
                                    col[k] = c;
                                    idb[k] = t.comp;
                                }
                            }
                        }
                    }
                }
            };
            // lighting of a sphere pixel (same as shade_k, with n of length r)
            let sphere_col = |s: &Sphere, n: [f32; 3]| -> [f32; 3] {
                let d3 = |a: [f32; 3]| n[0] * a[0] + n[1] * a[1] + n[2] * a[2];
                let octant = s.axes.iter().fold(false, |odd, a| odd ^ (d3(*a) < 0.0));
                let d = (d3(light) / s.r).abs().min(1.0);
                let lum = 0.32 + 0.6 * d + 0.12 * d.powi(24);
                s.colors[octant as usize].map(|c| c * lum)
            };
            tri_pass(false, zb, col, idb);
            for &si in sbin {
                let s = &spheres[si as usize];
                let (a, b) = (px(s.bounds.min), px(s.bounds.max));
                let x0 = a.0.floor().max(0.0) as usize;
                let x1 = (b.0.ceil().max(0.0) as usize).min(w - 1);
                let y0 = a.1.floor().max(y_base as f32) as usize;
                let y1 = (b.1.ceil().max(0.0) as usize).min(y_last);
                if x0 > x1 || y0 > y1 {
                    continue;
                }
                for y in y0..=y1 {
                    let ry = (center.y - origin.y - (y as f32 + 0.5) / scale) * ifocal;
                    for x in x0..=x1 {
                        let rx = ((x as f32 + 0.5) / scale + origin.x - center.x) * ifocal;
                        let hit = if ortho {
                            s.hit_ortho(
                                ((x as f32 + 0.5) / scale + origin.x - center.x) / ortho_scale,
                                (center.y - origin.y - (y as f32 + 0.5) / scale) / ortho_scale,
                            )
                        } else {
                            s.hit(rx, ry)
                        };
                        let Some((depth, n)) = hit else { continue };
                        let z = 1.0 / depth;
                        let k = (y - y_base) * w + x;
                        if z <= zb[k] {
                            continue;
                        }
                        zb[k] = z;
                        col[k] = sphere_col(s, n);
                        idb[k] = s.comp;
                    }
                }
            }
            // Edge antialiasing: where the surface changes (component, depth or color jumps between
            // neighbors) the opaque triangles and spheres are sampled again at 2x2 positions inside the
            // pixel and the pixel gets the mean. Pixels elsewhere, the depth and component buffers
            // (picking), the translucent pass and the lines are untouched.
            {
                slot.clear();
                slot.resize(npix, u32::MAX);
                edge_pixels.clear();
                let mut row_lo = [usize::MAX; BAND];
                let mut row_hi = [0usize; BAND];
                let differs = |a: usize, b: usize| -> bool {
                    if idb[a] != idb[b] {
                        return true;
                    }
                    let (za, zc) = (zb[a], zb[b]);
                    if (za > 0.0) != (zc > 0.0) {
                        return true;
                    }
                    if za > 0.0 && (za - zc).abs() > 0.02 * za.max(zc) {
                        return true;
                    }
                    (0..3).map(|j| (col[a][j] - col[b][j]).abs()).sum::<f32>() > 60.0
                };
                for y in 0..nrows {
                    let row = y * w;
                    for x in 0..w {
                        let k = row + x;
                        let edge = (x + 1 < w && differs(k, k + 1))
                            || (x > 0 && differs(k, k - 1))
                            || (y + 1 < nrows && differs(k, k + w))
                            || (y > 0 && differs(k, k - w));
                        if edge {
                            slot[k] = edge_pixels.len() as u32;
                            edge_pixels.push(k);
                            row_lo[y] = row_lo[y].min(x);
                            row_hi[y] = row_hi[y].max(x);
                        }
                    }
                }
                let n_edge = edge_pixels.len();
                if n_edge > 0 {
                    const OFF: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
                    sz.clear();
                    sz.resize(n_edge, [0f32; 4]);
                    scol.clear();
                    scol.resize(n_edge, [bgc; 4]);
                    for &ti in bin {
                        let t = &tris[ti as usize];
                        if t.blend {
                            continue;
                        }
                        let p = tri_px[ti as usize];
                        let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
                        if area.abs() < 1e-12 {
                            continue;
                        }
                        let x0 = p[0].0.min(p[1].0).min(p[2].0).floor().max(0.0) as usize;
                        let x1 = (p[0].0.max(p[1].0).max(p[2].0).ceil().max(0.0) as usize).min(w - 1);
                        let ty0 = p[0].1.min(p[1].1).min(p[2].1).floor().max(y_base as f32) as usize;
                        let ty1 = (p[0].1.max(p[1].1).max(p[2].1).ceil().max(0.0) as usize).min(y_last);
                        if x0 > x1 || ty0 > ty1 {
                            continue;
                        }
                        let any_edge = (ty0 - y_base..=ty1 - y_base)
                            .any(|ry| row_lo[ry] != usize::MAX && row_lo[ry] <= x1 && row_hi[ry] >= x0);
                        if !any_edge {
                            continue;
                        }
                        let inv = 1.0 / area;
                        let edge = |pa: (f32, f32), pb: (f32, f32)| {
                            ((pa.1 - pb.1) * inv, (pb.0 - pa.0) * inv, (pa.0 * pb.1 - pa.1 * pb.0) * inv)
                        };
                        let e0 = edge(p[1], p[2]);
                        let e1 = edge(p[2], p[0]);
                        let e2 = (-e0.0 - e1.0, -e0.1 - e1.1, 1.0 - e0.2 - e1.2);
                        let iz = t.d.map(|d| 1.0 / d.max(1e-9));
                        let cs = t.colors.map(|c| {
                            let [r, g, b, _] = c.to_srgba_unmultiplied();
                            [r as f32, g as f32, b as f32]
                        });
                        for y in ty0..=ty1 {
                            let ry = y - y_base;
                            if row_lo[ry] == usize::MAX {
                                continue;
                            }
                            let xa = x0.max(row_lo[ry]);
                            let xb = x1.min(row_hi[ry]);
                            if xa > xb {
                                continue;
                            }
                            let row = ry * w;
                            for x in xa..=xb {
                                let sl = slot[row + x];
                                if sl == u32::MAX {
                                    continue;
                                }
                                for (si, (ox, oy)) in OFF.iter().enumerate() {
                                    let (sx, sy) = (x as f32 + ox, y as f32 + oy);
                                    let w0 = e0.0 * sx + e0.1 * sy + e0.2;
                                    let w1 = e1.0 * sx + e1.1 * sy + e1.2;
                                    let w2 = e2.0 * sx + e2.1 * sy + e2.2;
                                    if w0 < -EPS || w1 < -EPS || w2 < -EPS {
                                        continue;
                                    }
                                    let z = if ortho {
                                        1.0 / (w0 * t.d[0] + w1 * t.d[1] + w2 * t.d[2]).max(1e-6)
                                    } else {
                                        w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
                                    };
                                    if z > sz[sl as usize][si] {
                                        sz[sl as usize][si] = z;
                                        scol[sl as usize][si] =
                                            [0, 1, 2].map(|j| w0 * cs[0][j] + w1 * cs[1][j] + w2 * cs[2][j]);
                                    }
                                }
                            }
                        }
                    }
                    for &si in sbin {
                        let s = &spheres[si as usize];
                        let (a, b) = (px(s.bounds.min), px(s.bounds.max));
                        let x0 = a.0.floor().max(0.0) as usize;
                        let x1 = (b.0.ceil().max(0.0) as usize).min(w - 1);
                        let y0 = a.1.floor().max(y_base as f32) as usize;
                        let y1 = (b.1.ceil().max(0.0) as usize).min(y_last);
                        if x0 > x1 || y0 > y1 {
                            continue;
                        }
                        for y in y0..=y1 {
                            let ry = y - y_base;
                            if row_lo[ry] == usize::MAX {
                                continue;
                            }
                            let xa = x0.max(row_lo[ry]);
                            let xb = x1.min(row_hi[ry]);
                            if xa > xb {
                                continue;
                            }
                            let row = ry * w;
                            for x in xa..=xb {
                                let sl = slot[row + x];
                                if sl == u32::MAX {
                                    continue;
                                }
                                for (sj, (ox, oy)) in OFF.iter().enumerate() {
                                    let hit = if ortho {
                                        s.hit_ortho(
                                            ((x as f32 + ox) / scale + origin.x - center.x) / ortho_scale,
                                            (center.y - origin.y - (y as f32 + oy) / scale) / ortho_scale,
                                        )
                                    } else {
                                        let ry = (center.y - origin.y - (y as f32 + oy) / scale) * ifocal;
                                        let rx = ((x as f32 + ox) / scale + origin.x - center.x) * ifocal;
                                        s.hit(rx, ry)
                                    };
                                    let Some((depth, n)) = hit else { continue };
                                    let z = 1.0 / depth;
                                    if z > sz[sl as usize][sj] {
                                        sz[sl as usize][sj] = z;
                                        scol[sl as usize][sj] = sphere_col(s, n);
                                    }
                                }
                            }
                        }
                    }
                    for &k in edge_pixels.iter() {
                        let sl = slot[k] as usize;
                        let sc4 = &scol[sl];
                        col[k] = [0, 1, 2].map(|j| (sc4[0][j] + sc4[1][j] + sc4[2][j] + sc4[3][j]) * 0.25);
                    }
                }
            }
            tri_pass(true, zb, col, idb);
            if pick {
                idc.copy_from_slice(idb);
                izc.copy_from_slice(zb);
            }
            // lines: depth test against the surfaces (slightly biased towards the camera), blended
            for &li in lbin {
                let s = &segs[li as usize];
                let rr = s.r + 0.5;
                let (dx, dy) = (s.bx - s.ax, s.by - s.ay);
                let l2 = dx * dx + dy * dy;
                let ya = ((s.ay.min(s.by) - rr).floor().max(y_base as f32)) as usize;
                let yb = ((s.ay.max(s.by) + rr).ceil().max(0.0) as usize).min(y_last);
                if ya > yb {
                    continue;
                }
                for y in ya..=yb {
                    let py = y as f32 + 0.5;
                    let Some((lo, hi)) = capsule_span(s, py, rr) else { continue };
                    if hi < 0.0 || lo >= w as f32 {
                        continue;
                    }
                    let xa = (lo - 0.5).floor().max(0.0) as usize;
                    let xb = ((hi - 0.5).ceil().max(0.0) as usize).min(w - 1);
                    if xa > xb {
                        continue;
                    }
                    for x in xa..=xb {
                        let pxx = x as f32 + 0.5;
                        let t =
                            if l2 > 1e-6 { (((pxx - s.ax) * dx + (py - s.ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                        let (qx, qy) = (pxx - (s.ax + t * dx), py - (s.ay + t * dy));
                        let cov = (s.r + 0.5 - (qx * qx + qy * qy).sqrt()).clamp(0.0, 1.0);
                        if cov <= 0.0 {
                            continue;
                        }
                        let iz = if ortho {
                            1.0 / (s.iza + (s.izb - s.iza) * t).max(1e-6)
                        } else {
                            s.iza + (s.izb - s.iza) * t
                        };
                        let k = (y - y_base) * w + x;
                        if iz * 1.002 >= zb[k] {
                            let a = s.c[3] * cov;
                            for j in 0..3 {
                                col[k][j] = col[k][j] * (1.0 - a) + s.c[j] * a;
                            }
                            if a > 0.99 {
                                zb[k] = zb[k].max(iz);
                            }
                            if pick && s.id != u32::MAX && cov > 0.35 && iz * 1.003 >= izc[k] {
                                idc[k] = s.id;
                                izc[k] = iz;
                            }
                        }
                    }
                }
            }
            for (o, c) in rows.iter_mut().zip(col.iter()) {
                *o = Color32::from_rgb(
                    c[0].clamp(0.0, 255.0) as u8,
                    c[1].clamp(0.0, 255.0) as u8,
                    c[2].clamp(0.0, 255.0) as u8,
                );
            }
            });
        });
    Raster { w, h, pixels, pick: pick.then_some(PickBuffer { w, h, scale, origin, ids, inv_z }) }
}

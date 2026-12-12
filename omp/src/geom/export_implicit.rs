//! Smooth CAD and Additive Manufacturing (AM) exporters for [`Implicit2D`] and [`Implicit3D`].
//!
//! # Algorithms & Guarantees
//! - **2D Marching Squares** ([`extract_contours_2d`]): Asymptotic-decider saddle resolution with
//!   canonical grid-edge vertex deduplication, optional Newton iso-surface projection, and $O(E)$
//!   chaining into consistently oriented polylines (CCW outer boundaries, CW internal cutouts).
//! - **3D Marching Tetrahedra** ([`extract_surface_3d`]): Kuhn 6-tetrahedron cube decomposition
//!   along the main cube diagonal `(0,0,0) -> (1,1,1)` with canonical edge-key deduplication and
//!   consistent outward normal orientation computed prior to Newton projection — guaranteeing a
//!   watertight manifold triangle mesh for any field that is positive on the bounding-box faces.
//! - **Exporters**:
//!   - 2D: ASCII DXF (`LWPOLYLINE`, [`export_dxf_2d`] / [`export_dxf_multi_2d`]), SVG ([`export_svg_2d`]),
//!     and polyline CSV ([`export_polylines_csv`]).
//!   - 3D: Binary & ASCII STL ([`export_stl_3d`], [`export_stl_binary_3d`], [`export_stl_ascii_3d`]),
//!     3MF XML mesh payload ([`export_3mf_model_xml`]), and VTK XML Unstructured Grid scalar field
//!     ([`export_vtu_scalar_field_3d`], [`export_vtu_scalar_field_2d`], [`export_vtu_scalar_field`]).

use super::implicit::{Implicit2D, Implicit3D};
use crate::fe::geom::{V2, V3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as FmtWrite;

// ============================================================================
// 2D Marching Squares & Contour Extraction
// ============================================================================

/// Extracted 2D iso-contour polyline (CCW for outer solid boundaries, CW for internal holes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Contour2D {
    pub points: Vec<V2>,
    pub closed: bool,
}

impl Contour2D {
    /// Signed shoelace area [m^2] (positive for CCW outer loops, negative for CW holes; `0.0` if open).
    pub fn signed_area(&self) -> f64 {
        if !self.closed || self.points.len() < 3 {
            return 0.0;
        }
        let n = self.points.len();
        let mut s = 0.0;
        for i in 0..n {
            let a = self.points[i];
            let b = self.points[(i + 1) % n];
            s += a[0] * b[1] - b[0] * a[1];
        }
        0.5 * s
    }

    /// Total arc length / perimeter [m].
    pub fn perimeter(&self) -> f64 {
        if self.points.len() < 2 {
            return 0.0;
        }
        let n = self.points.len();
        let mut len = 0.0;
        let last = if self.closed { n } else { n - 1 };
        for i in 0..last {
            let a = self.points[i];
            let b = self.points[(i + 1) % n];
            len += ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        }
        len
    }
}

fn cut_edge_2d(
    gpos: &[V2],
    gf: &[f64],
    verts: &mut Vec<V2>,
    edge_map: &mut HashMap<(u32, u32), u32>,
    u: u32,
    v: u32,
) -> u32 {
    let key = (u.min(v), u.max(v));
    if let Some(&id) = edge_map.get(&key) {
        return id;
    }
    let pa = gpos[key.0 as usize];
    let pb = gpos[key.1 as usize];
    let fa = gf[key.0 as usize];
    let fb = gf[key.1 as usize];
    let denom = fa - fb;
    let t = if denom.abs() > 1e-30 {
        (fa / denom).clamp(1e-5, 1.0 - 1e-5)
    } else {
        0.5
    };
    let p = [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])];
    let id = verts.len() as u32;
    verts.push(p);
    edge_map.insert(key, id);
    id
}

/// Extracts smooth iso-contours `sdf(p) = iso` over `bbox = [min, max]` [m] using Marching Squares
/// with asymptotic-decider saddle disambiguation and optional Newton boundary projection.
pub fn extract_contours_2d(
    sdf: &Implicit2D,
    bbox: [V2; 2],
    nx: usize,
    ny: usize,
    iso: f64,
    project_iters: usize,
) -> Vec<Contour2D> {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
    if dx.abs() < 1e-15 || dy.abs() < 1e-15 {
        return Vec::new();
    }

    let vid = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
    let total = (nx + 1) * (ny + 1);
    let mut gpos = vec![[0.0; 2]; total];
    let mut gf = vec![0.0f64; total];
    for i in 0..=nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..=ny {
            let y = bbox[0][1] + j as f64 * dy;
            let id = vid(i, j) as usize;
            gpos[id] = [x, y];
            let v = sdf.eval([x, y]) - iso;
            // Avoid exact-zero tie degeneracy while preserving sign partition
            gf[id] = if v == 0.0 { -1e-15 } else { v };
        }
    }

    let mut verts: Vec<V2> = Vec::new();
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut next_of: HashMap<u32, u32> = HashMap::new();
    let mut has_pred: HashMap<u32, bool> = HashMap::new();

    for i in 0..nx {
        for j in 0..ny {
            let c0 = vid(i, j);
            let c1 = vid(i + 1, j);
            let c2 = vid(i + 1, j + 1);
            let c3 = vid(i, j + 1);

            let b0 = usize::from(gf[c0 as usize] <= 0.0);
            let b1 = usize::from(gf[c1 as usize] <= 0.0);
            let b2 = usize::from(gf[c2 as usize] <= 0.0);
            let b3 = usize::from(gf[c3 as usize] <= 0.0);
            let case = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            if case == 0 || case == 15 {
                continue;
            }

            let edge_endpoints = |e: u8| -> (u32, u32) {
                match e {
                    0 => (c0, c1),
                    1 => (c1, c2),
                    2 => (c2, c3),
                    _ => (c3, c0),
                }
            };

            let mut segs: [(u8, u8); 2] = [(0, 0); 2];
            let n_segs = match case {
                1 => {
                    segs[0] = (0, 3);
                    1
                }
                2 => {
                    segs[0] = (1, 0);
                    1
                }
                3 => {
                    segs[0] = (1, 3);
                    1
                }
                4 => {
                    segs[0] = (2, 1);
                    1
                }
                5 => {
                    let cx = bbox[0][0] + (i as f64 + 0.5) * dx;
                    let cy = bbox[0][1] + (j as f64 + 0.5) * dy;
                    if sdf.eval([cx, cy]) - iso <= 0.0 {
                        segs[0] = (0, 1);
                        segs[1] = (2, 3);
                    } else {
                        segs[0] = (0, 3);
                        segs[1] = (2, 1);
                    }
                    2
                }
                6 => {
                    segs[0] = (2, 0);
                    1
                }
                7 => {
                    segs[0] = (2, 3);
                    1
                }
                8 => {
                    segs[0] = (3, 2);
                    1
                }
                9 => {
                    segs[0] = (0, 2);
                    1
                }
                10 => {
                    let cx = bbox[0][0] + (i as f64 + 0.5) * dx;
                    let cy = bbox[0][1] + (j as f64 + 0.5) * dy;
                    if sdf.eval([cx, cy]) - iso <= 0.0 {
                        segs[0] = (3, 0);
                        segs[1] = (1, 2);
                    } else {
                        segs[0] = (1, 0);
                        segs[1] = (3, 2);
                    }
                    2
                }
                11 => {
                    segs[0] = (1, 2);
                    1
                }
                12 => {
                    segs[0] = (3, 1);
                    1
                }
                13 => {
                    segs[0] = (0, 1);
                    1
                }
                14 => {
                    segs[0] = (3, 0);
                    1
                }
                _ => 0,
            };

            for &(ea, eb) in segs.iter().take(n_segs) {
                let (ua, va_e) = edge_endpoints(ea);
                let (ub, vb_e) = edge_endpoints(eb);
                let va = cut_edge_2d(&gpos, &gf, &mut verts, &mut edge_map, ua, va_e);
                let vb = cut_edge_2d(&gpos, &gf, &mut verts, &mut edge_map, ub, vb_e);
                next_of.insert(va, vb);
                has_pred.insert(vb, true);
                has_pred.entry(va).or_insert(false);
            }
        }
    }

    // Optional Newton projection onto exact iso-contour (topology unchanged)
    if project_iters > 0 {
        let h_min = dx.abs().min(dy.abs());
        let eps = (0.05 * h_min).max(1e-8);
        let max_shift = 0.45 * h_min;
        for v in &mut verts {
            *v = sdf.project_to_iso(*v, iso, eps, project_iters, max_shift);
        }
    }

    // Chain directed segments: open chains first (starting from vertices with no predecessor),
    // then closed loops.
    let mut visited = vec![false; verts.len()];
    let mut contours = Vec::new();

    // Open polylines (clipped at bbox boundary)
    let mut starts: Vec<u32> = has_pred
        .iter()
        .filter_map(|(&v, &pred)| (!pred && next_of.contains_key(&v)).then_some(v))
        .collect();
    starts.sort_unstable();

    for start in starts {
        if visited[start as usize] {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = start;
        loop {
            visited[cur as usize] = true;
            pts.push(verts[cur as usize]);
            match next_of.get(&cur) {
                Some(&nxt) if !visited[nxt as usize] => cur = nxt,
                Some(&nxt) if nxt == start => {
                    contours.push(Contour2D {
                        points: pts,
                        closed: true,
                    });
                    break;
                }
                _ => {
                    if pts.len() >= 2 {
                        contours.push(Contour2D {
                            points: pts,
                            closed: false,
                        });
                    }
                    break;
                }
            }
        }
    }

    // Closed loops
    let mut all_keys: Vec<u32> = next_of.keys().copied().collect();
    all_keys.sort_unstable();
    for start in all_keys {
        if visited[start as usize] {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = start;
        let mut closed = false;
        loop {
            visited[cur as usize] = true;
            pts.push(verts[cur as usize]);
            match next_of.get(&cur) {
                Some(&nxt) if nxt == start => {
                    closed = true;
                    break;
                }
                Some(&nxt) if !visited[nxt as usize] => cur = nxt,
                _ => break,
            }
        }
        if pts.len() >= 3 && closed {
            contours.push(Contour2D {
                points: pts,
                closed: true,
            });
        } else if pts.len() >= 2 {
            contours.push(Contour2D {
                points: pts,
                closed: false,
            });
        }
    }

    contours
}

/// Applies non-shrinking Taubin smoothing (`lambda > 0`, `mu < -lambda`) to a 2D contour.
pub fn smooth_contour_taubin(contour: &mut Contour2D, iters: usize, lambda: f64, mu: f64) {
    let n = contour.points.len();
    if n < 3 {
        return;
    }
    let mut buf = vec![[0.0; 2]; n];
    for _ in 0..iters {
        for &w in &[lambda, mu] {
            for i in 0..n {
                if !contour.closed && (i == 0 || i + 1 == n) {
                    buf[i] = contour.points[i];
                    continue;
                }
                let prev = contour.points[(i + n - 1) % n];
                let cur = contour.points[i];
                let next = contour.points[(i + 1) % n];
                let avg = [0.5 * (prev[0] + next[0]), 0.5 * (prev[1] + next[1])];
                buf[i] = [cur[0] + w * (avg[0] - cur[0]), cur[1] + w * (avg[1] - cur[1])];
            }
            contour.points.copy_from_slice(&buf);
        }
    }
}

// ============================================================================
// 2D ASCII DXF, SVG & CSV Exporters
// ============================================================================

/// Exports 2D contours to an ASCII DXF string (`LWPOLYLINE` entities in SI meters, `$INSUNITS = 6`).
pub fn export_dxf_2d(contours: &[Contour2D], layer: &str) -> String {
    export_dxf_multi_2d(&[(layer, contours)], 1.0, 6)
}

/// Exports multiple named DXF layers with coordinate scaling (`scale = 1000.0, insunits = 4` for mm;
/// `scale = 1.0, insunits = 6` for meters).
pub fn export_dxf_multi_2d(
    layers: &[(&str, &[Contour2D])],
    scale: f64,
    insunits: u16,
) -> String {
    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "0\nSECTION\n2\nHEADER");
    let _ = writeln!(out, "9\n$ACADVER\n1\nAC1015");
    let _ = writeln!(out, "9\n$INSUNITS\n70\n{insunits}");
    let _ = writeln!(out, "0\nENDSEC");
    let _ = writeln!(out, "0\nSECTION\n2\nENTITIES");

    for &(layer, contours) in layers {
        let layer_name = if layer.trim().is_empty() { "0" } else { layer.trim() };
        for c in contours {
            if c.points.len() < 2 {
                continue;
            }
            let _ = writeln!(out, "0\nLWPOLYLINE");
            let _ = writeln!(out, "8\n{layer_name}");
            let _ = writeln!(out, "100\nAcDbEntity\n100\nAcDbPolyline");
            let _ = writeln!(out, "90\n{}", c.points.len());
            let _ = writeln!(out, "70\n{}", if c.closed { 1 } else { 0 });
            for p in &c.points {
                let _ = writeln!(out, "10\n{:.9}\n20\n{:.9}", p[0] * scale, p[1] * scale);
            }
        }
    }

    let _ = writeln!(out, "0\nENDSEC\n0\nEOF");
    out
}

/// Exports 2D contours to a standalone SVG string (`fill-rule="evenodd"` preserves internal holes).
pub fn export_svg_2d(contours: &[Contour2D], width_px: f64, stroke_width: f64) -> String {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for c in contours {
        for p in &c.points {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
    }
    if !lo[0].is_finite() {
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"></svg>\n"
            .to_string();
    }
    let sx = (hi[0] - lo[0]).max(1e-9);
    let sy = (hi[1] - lo[1]).max(1e-9);
    let pad = 0.05 * sx.max(sy);
    let vx = lo[0] - pad;
    let vy = -(hi[1] + pad);
    let vw = sx + 2.0 * pad;
    let vh = sy + 2.0 * pad;
    let width = width_px.max(64.0);
    let height = width * (vh / vw);
    let sw = stroke_width.max(1e-6) * (vw / width);

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width:.1}\" height=\"{height:.1}\" viewBox=\"{vx:.6} {vy:.6} {vw:.6} {vh:.6}\">"
    );
    let mut closed_d = String::new();
    let mut open_d = String::new();
    for c in contours {
        if c.points.len() < 2 {
            continue;
        }
        let target = if c.closed { &mut closed_d } else { &mut open_d };
        for (i, p) in c.points.iter().enumerate() {
            let cmd = if i == 0 { 'M' } else { 'L' };
            let _ = write!(target, "{cmd}{:.6} {:.6} ", p[0], -p[1]);
        }
        if c.closed {
            target.push_str("Z ");
        }
    }
    if !closed_d.is_empty() {
        let _ = writeln!(
            out,
            "  <path d=\"{}\" fill=\"#4a90d9\" fill-opacity=\"0.25\" fill-rule=\"evenodd\" stroke=\"#1f3b5c\" stroke-width=\"{sw:.6}\"/>",
            closed_d.trim_end()
        );
    }
    if !open_d.is_empty() {
        let _ = writeln!(
            out,
            "  <path d=\"{}\" fill=\"none\" stroke=\"#1f3b5c\" stroke-width=\"{sw:.6}\"/>",
            open_d.trim_end()
        );
    }
    let _ = writeln!(out, "</svg>");
    out
}

/// Exports 2D contours as `contour_id,closed,x_m,y_m` CSV text.
pub fn export_polylines_csv(contours: &[Contour2D]) -> String {
    let mut out = String::from("contour_id,closed,x_m,y_m\n");
    for (ci, c) in contours.iter().enumerate() {
        let cl = u8::from(c.closed);
        for p in &c.points {
            let _ = writeln!(out, "{ci},{cl},{:.9},{:.9}", p[0], p[1]);
        }
    }
    out
}

// ============================================================================
// 3D Marching Tetrahedra (Kuhn 6-tet watertight manifold extraction)
// ============================================================================

/// Watertight manifold triangle surface mesh extracted from an [`Implicit3D`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMesh3D {
    pub verts: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub normals: Vec<V3>,
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}

impl SurfaceMesh3D {
    /// Enclosed signed volume [m^3] via the divergence theorem (positive for outward normals).
    pub fn volume(&self) -> f64 {
        let mut s = 0.0;
        for t in &self.tris {
            let a = self.verts[t[0] as usize];
            let b = self.verts[t[1] as usize];
            let c = self.verts[t[2] as usize];
            s += dot3(a, cross3(b, c));
        }
        s / 6.0
    }

    /// Total triangle surface area [m^2].
    pub fn surface_area(&self) -> f64 {
        let mut area = 0.0;
        for t in &self.tris {
            let a = self.verts[t[0] as usize];
            let b = self.verts[t[1] as usize];
            let c = self.verts[t[2] as usize];
            area += 0.5 * norm3(cross3(sub3(b, a), sub3(c, a)));
        }
        area
    }

    /// Returns `true` iff the mesh is non-empty and every edge is shared by exactly two triangles
    /// with opposite half-edge orientations (closed, watertight, consistently oriented 2-manifold).
    pub fn is_watertight_manifold(&self) -> bool {
        if self.tris.is_empty() {
            return false;
        }
        let mut directed: HashMap<(u32, u32), u32> = HashMap::with_capacity(self.tris.len() * 3);
        for t in &self.tris {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                return false;
            }
            for k in 0..3 {
                let e = (t[k], t[(k + 1) % 3]);
                let cnt = directed.entry(e).or_insert(0);
                *cnt += 1;
                if *cnt > 1 {
                    return false;
                }
            }
        }
        directed
            .keys()
            .all(|&(u, v)| directed.get(&(v, u)).copied() == Some(1))
    }
}

/// Reusable regular 3D SDF sample grid shared across 3D DFM queries, volume integration,
/// island connectivity, and Kuhn Marching Tetrahedra surface extraction.
///
/// Stores `nx * ny * nz` node samples covering `bbox = [min, max]` [m] with spacings
/// `dx = (max[0] - min[0]) / (nx - 1)` (likewise `dy`, `dz`) in row-major `(i * ny + j) * nz + k`
/// layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdfGrid3D {
    pub bbox: [V3; 2],
    /// Grid node count along X (`>= 3`, corresponding to `nx - 1` cells).
    pub nx: usize,
    /// Grid node count along Y (`>= 3`, corresponding to `ny - 1` cells).
    pub ny: usize,
    /// Grid node count along Z (`>= 3`, corresponding to `nz - 1` cells).
    pub nz: usize,
    /// Node spacing along X [m].
    pub dx: f64,
    /// Node spacing along Y [m].
    pub dy: f64,
    /// Node spacing along Z [m].
    pub dz: f64,
    /// Flattened SDF values `phi[idx(i, j, k)]` [m] (`<= 0` inside solid, `> 0` outside).
    pub phi: Vec<f64>,
}

impl SdfGrid3D {
    /// Samples `sdf` onto an `nx x ny x nz` node grid over `bbox = [min, max]` [m].
    ///
    /// Uses `rayon` parallelism over X-slices when not already executing inside a rayon worker
    /// thread (`rayon::current_thread_index().is_none()`) and the grid has at least 4096 nodes.
    pub fn sample(
        sdf: &Implicit3D,
        bbox: [V3; 2],
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        let nx = nx.max(3);
        let ny = ny.max(3);
        let nz = nz.max(3);
        let dx = (bbox[1][0] - bbox[0][0]) / (nx - 1) as f64;
        let dy = (bbox[1][1] - bbox[0][1]) / (ny - 1) as f64;
        let dz = (bbox[1][2] - bbox[0][2]) / (nz - 1) as f64;
        let total = nx * ny * nz;
        let stride_i = ny * nz;
        let mut phi = vec![0.0f64; total];

        let fill_slice = |i: usize, slice: &mut [f64]| {
            let x = bbox[0][0] + i as f64 * dx;
            for j in 0..ny {
                let y = bbox[0][1] + j as f64 * dy;
                let base = j * nz;
                for k in 0..nz {
                    let z = bbox[0][2] + k as f64 * dz;
                    slice[base + k] = sdf.eval([x, y, z]);
                }
            }
        };

        if rayon::current_thread_index().is_none() && total >= 4096 {
            use rayon::prelude::*;
            phi.par_chunks_exact_mut(stride_i)
                .enumerate()
                .for_each(|(i, slice)| fill_slice(i, slice));
        } else {
            for (i, slice) in phi.chunks_exact_mut(stride_i).enumerate() {
                fill_slice(i, slice);
            }
        }

        Self {
            bbox,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            phi,
        }
    }

    /// Convenience constructor taking cell counts `(cells_x, cells_y, cells_z)` (`>= 2`),
    /// sampling `(cells_x + 1) x (cells_y + 1) x (cells_z + 1)` grid vertices.
    pub fn sample_cells(
        sdf: &Implicit3D,
        bbox: [V3; 2],
        cells_x: usize,
        cells_y: usize,
        cells_z: usize,
    ) -> Self {
        Self::sample(
            sdf,
            bbox,
            cells_x.max(2) + 1,
            cells_y.max(2) + 1,
            cells_z.max(2) + 1,
        )
    }

    /// Flat index for node `(i, j, k)`.
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    /// World-space coordinates [m] of grid node `(i, j, k)`.
    #[inline]
    pub fn pos(&self, i: usize, j: usize, k: usize) -> V3 {
        [
            self.bbox[0][0] + i as f64 * self.dx,
            self.bbox[0][1] + j as f64 * self.dy,
            self.bbox[0][2] + k as f64 * self.dz,
        ]
    }

    /// World-space coordinates [m] of flattened node index `id`.
    #[inline]
    pub fn pos_from_idx(&self, id: usize) -> V3 {
        let stride_i = self.ny * self.nz;
        let i = id / stride_i;
        let rem = id % stride_i;
        let j = rem / self.nz;
        let k = rem % self.nz;
        self.pos(i, j, k)
    }

    /// Estimates solid volume $\int_{\phi \le 0} dV$ [m^3] from the pre-sampled grid by evaluating
    /// trilinear cell-center values across all `(nx - 1) * (ny - 1) * (nz - 1)` cells without
    /// additional SDF evaluations.
    pub fn solid_volume(&self) -> f64 {
        if self.nx < 2 || self.ny < 2 || self.nz < 2 {
            return 0.0;
        }
        let cell_vol = (self.dx * self.dy * self.dz).abs();
        let mut inside = 0usize;
        for i in 0..(self.nx - 1) {
            for j in 0..(self.ny - 1) {
                for k in 0..(self.nz - 1) {
                    let sum = self.phi[self.idx(i, j, k)]
                        + self.phi[self.idx(i + 1, j, k)]
                        + self.phi[self.idx(i, j + 1, k)]
                        + self.phi[self.idx(i + 1, j + 1, k)]
                        + self.phi[self.idx(i, j, k + 1)]
                        + self.phi[self.idx(i + 1, j, k + 1)]
                        + self.phi[self.idx(i, j + 1, k + 1)]
                        + self.phi[self.idx(i + 1, j + 1, k + 1)];
                    if sum <= 0.0 {
                        inside += 1;
                    }
                }
            }
        }
        inside as f64 * cell_vol
    }

    /// Counts disconnected floating solid islands (`components.saturating_sub(1)`) on the
    /// pre-sampled grid using 6-connected BFS with morphological safety threshold
    /// `phi <= margin_factor * max(|dx|, |dy|, |dz|)` (e.g. `margin_factor = 0.45`).
    pub fn count_islands_subvoxel(&self, margin_factor: f64) -> usize {
        let total = self.nx * self.ny * self.nz;
        if total == 0 || self.phi.len() < total {
            return 0;
        }
        let h_max = self.dx.abs().max(self.dy.abs()).max(self.dz.abs());
        let thresh = margin_factor.max(0.0) * h_max;
        let stride_i = self.ny * self.nz;
        let mut visited = vec![false; total];
        let mut components = 0usize;
        let mut queue = VecDeque::new();

        for idx in 0..total {
            if self.phi[idx] > thresh || visited[idx] {
                continue;
            }
            components += 1;
            visited[idx] = true;
            queue.clear();
            queue.push_back(idx);
            while let Some(cur) = queue.pop_front() {
                let ci = cur / stride_i;
                let rem = cur % stride_i;
                let cj = rem / self.nz;
                let ck = rem % self.nz;
                let nbrs = [
                    (ci > 0).then(|| cur - stride_i),
                    (ci + 1 < self.nx).then(|| cur + stride_i),
                    (cj > 0).then(|| cur - self.nz),
                    (cj + 1 < self.ny).then(|| cur + self.nz),
                    (ck > 0).then(|| cur - 1),
                    (ck + 1 < self.nz).then(|| cur + 1),
                ];
                for n_idx in nbrs.into_iter().flatten() {
                    if self.phi[n_idx] <= thresh && !visited[n_idx] {
                        visited[n_idx] = true;
                        queue.push_back(n_idx);
                    }
                }
            }
        }
        components.saturating_sub(1)
    }
}

fn cut_edge_3d_grid(
    grid: &SdfGrid3D,
    gf: &[f64],
    verts: &mut Vec<V3>,
    edge_map: &mut HashMap<(u32, u32), u32>,
    u: u32,
    v: u32,
) -> u32 {
    let key = (u.min(v), u.max(v));
    if let Some(&id) = edge_map.get(&key) {
        return id;
    }
    let pa = grid.pos_from_idx(key.0 as usize);
    let pb = grid.pos_from_idx(key.1 as usize);
    let fa = gf[key.0 as usize];
    let fb = gf[key.1 as usize];
    let denom = fa - fb;
    let t = if denom.abs() > 1e-30 {
        (fa / denom).clamp(1e-5, 1.0 - 1e-5)
    } else {
        0.5
    };
    let p = [
        pa[0] + t * (pb[0] - pa[0]),
        pa[1] + t * (pb[1] - pa[1]),
        pa[2] + t * (pb[2] - pa[2]),
    ];
    let id = verts.len() as u32;
    verts.push(p);
    edge_map.insert(key, id);
    id
}

/// Extracts a watertight manifold triangle mesh of `phi = iso` from a pre-sampled [`SdfGrid3D`]
/// using Kuhn 6-tetrahedron Marching Tetrahedra.
///
/// When `project_iters > 0` and `sdf` is `Some(field)`, vertices are Newton-projected onto the
/// exact iso-surface with a local triangle-flip and minimum-area guard so adjacent triangles
/// never fold or degenerate.
pub fn extract_surface_3d_from_grid(
    grid: &SdfGrid3D,
    sdf: Option<&Implicit3D>,
    iso: f64,
    project_iters: usize,
) -> SurfaceMesh3D {
    if grid.nx < 3 || grid.ny < 3 || grid.nz < 3 {
        return SurfaceMesh3D::default();
    }
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;
    if dx.abs() < 1e-15 || dy.abs() < 1e-15 || dz.abs() < 1e-15 {
        return SurfaceMesh3D::default();
    }
    let cells_x = grid.nx - 1;
    let cells_y = grid.ny - 1;
    let cells_z = grid.nz - 1;
    let total = grid.nx * grid.ny * grid.nz;
    if grid.phi.len() < total {
        return SurfaceMesh3D::default();
    }

    let vid = |i: usize, j: usize, k: usize| grid.idx(i, j, k) as u32;
    let gf: Vec<f64> = grid.phi[..total]
        .iter()
        .map(|&raw| {
            let v = raw - iso;
            if v == 0.0 { -1e-15 } else { v }
        })
        .collect();

    let mut verts: Vec<V3> = Vec::new();
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();

    let emit_tri = |a: u32, b: u32, c: u32, out_ref: V3, verts: &[V3], tris: &mut Vec<[u32; 3]>| {
        let pa = verts[a as usize];
        let pb = verts[b as usize];
        let pc = verts[c as usize];
        let n = cross3(sub3(pb, pa), sub3(pc, pa));
        let cen = [
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        ];
        if dot3(n, sub3(out_ref, cen)) >= 0.0 {
            tris.push([a, b, c]);
        } else {
            tris.push([a, c, b]);
        }
    };

    // Kuhn 6-tetrahedron decomposition of the unit cube along body diagonal (0,0,0) -> (1,1,1)
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for i in 0..cells_x {
        for j in 0..cells_y {
            for k in 0..cells_z {
                for pm in perms {
                    let mut cur = [i, j, k];
                    let mut tet = [vid(i, j, k), 0, 0, 0];
                    for s in 0..3 {
                        cur[pm[s]] += 1;
                        tet[s + 1] = vid(cur[0], cur[1], cur[2]);
                    }
                    let mut ins = [0u32; 4];
                    let mut n_in = 0usize;
                    let mut outs = [0u32; 4];
                    let mut n_out = 0usize;
                    for v in tet {
                        if gf[v as usize] <= 0.0 {
                            ins[n_in] = v;
                            n_in += 1;
                        } else {
                            outs[n_out] = v;
                            n_out += 1;
                        }
                    }
                    match (n_in, n_out) {
                        (1, 3) => {
                            let u = ins[0];
                            let c0 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, u, outs[0]);
                            let c1 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, u, outs[1]);
                            let c2 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, u, outs[2]);
                            let po0 = grid.pos_from_idx(outs[0] as usize);
                            let po1 = grid.pos_from_idx(outs[1] as usize);
                            let po2 = grid.pos_from_idx(outs[2] as usize);
                            let out_ref = [
                                (po0[0] + po1[0] + po2[0]) / 3.0,
                                (po0[1] + po1[1] + po2[1]) / 3.0,
                                (po0[2] + po1[2] + po2[2]) / 3.0,
                            ];
                            emit_tri(c0, c1, c2, out_ref, &verts, &mut tris);
                        }
                        (3, 1) => {
                            let v = outs[0];
                            let c0 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, ins[0], v);
                            let c1 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, ins[1], v);
                            let c2 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, ins[2], v);
                            emit_tri(c0, c1, c2, grid.pos_from_idx(v as usize), &verts, &mut tris);
                        }
                        (2, 2) => {
                            let (i0, i1) = (ins[0], ins[1]);
                            let (o0, o1) = (outs[0], outs[1]);
                            let c00 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, i0, o0);
                            let c01 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, i0, o1);
                            let c10 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, i1, o0);
                            let c11 = cut_edge_3d_grid(grid, &gf, &mut verts, &mut edge_map, i1, o1);
                            // Orient both quad triangles consistently with the same flip decision
                            // so they always share the interior diagonal (c00, c11) oppositely.
                            let p00 = verts[c00 as usize];
                            let p01 = verts[c01 as usize];
                            let p10 = verts[c10 as usize];
                            let p11 = verts[c11 as usize];
                            let n1 = cross3(sub3(p01, p00), sub3(p11, p00));
                            let n2 = cross3(sub3(p11, p00), sub3(p10, p00));
                            let nsum = [n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]];
                            let pi0 = grid.pos_from_idx(i0 as usize);
                            let pi1 = grid.pos_from_idx(i1 as usize);
                            let po0 = grid.pos_from_idx(o0 as usize);
                            let po1 = grid.pos_from_idx(o1 as usize);
                            let out_dir = [
                                0.5 * (po0[0] + po1[0] - pi0[0] - pi1[0]),
                                0.5 * (po0[1] + po1[1] - pi0[1] - pi1[1]),
                                0.5 * (po0[2] + po1[2] - pi0[2] - pi1[2]),
                            ];
                            if dot3(nsum, out_dir) >= 0.0 {
                                tris.push([c00, c01, c11]);
                                tris.push([c00, c11, c10]);
                            } else {
                                tris.push([c00, c11, c01]);
                                tris.push([c00, c10, c11]);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Optional Newton projection onto exact iso-surface with local triangle-flip & area guard
    // so adjacent triangles never fold or collapse while preserving watertight manifold topology.
    if project_iters > 0
        && let Some(field) = sdf
        && !verts.is_empty()
    {
        let h_min = dx.abs().min(dy.abs()).min(dz.abs());
        let eps = (0.05 * h_min).max(1e-8);
        let max_shift = 0.45 * h_min;
        let min_area2 = 1e-8 * h_min * h_min;

        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
        let mut init_normals: Vec<(V3, f64)> = Vec::with_capacity(tris.len());
        for (ti, t) in tris.iter().enumerate() {
            v_tris[t[0] as usize].push(ti);
            v_tris[t[1] as usize].push(ti);
            v_tris[t[2] as usize].push(ti);
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            let n = cross3(sub3(b, a), sub3(c, a));
            let l = norm3(n);
            init_normals.push((n, l));
        }

        for vi in 0..verts.len() {
            let orig = verts[vi];
            let target = field.project_to_iso(orig, iso, eps, project_iters, max_shift);
            if !target[0].is_finite() || !target[1].is_finite() || !target[2].is_finite() {
                continue;
            }
            let dv = sub3(target, orig);
            if dot3(dv, dv) <= 1e-30 {
                continue;
            }
            let mut committed = false;
            for alpha in [1.0, 0.5, 0.25] {
                let cand = [
                    orig[0] + alpha * dv[0],
                    orig[1] + alpha * dv[1],
                    orig[2] + alpha * dv[2],
                ];
                verts[vi] = cand;
                let mut ok = true;
                for &ti in &v_tris[vi] {
                    let t = tris[ti];
                    let a = verts[t[0] as usize];
                    let b = verts[t[1] as usize];
                    let c = verts[t[2] as usize];
                    let n_new = cross3(sub3(b, a), sub3(c, a));
                    let l_new = norm3(n_new);
                    let (n_ref, l_ref) = init_normals[ti];
                    let area_floor = min_area2.min(0.1 * l_ref);
                    if !l_new.is_finite()
                        || l_new < area_floor
                        || (l_ref > 1e-30 && dot3(n_new, n_ref) <= 0.1 * l_new * l_ref)
                    {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    committed = true;
                    break;
                }
            }
            if !committed {
                verts[vi] = orig;
            }
        }
    }

    // Compute per-triangle outward unit normals
    let normals: Vec<V3> = tris
        .iter()
        .map(|t| {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            let n = cross3(sub3(b, a), sub3(c, a));
            let l = norm3(n);
            if l > 1e-30 {
                [n[0] / l, n[1] / l, n[2] / l]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    SurfaceMesh3D {
        verts,
        tris,
        normals,
    }
}

/// Extracts a watertight manifold triangle mesh of `sdf(p) = iso` over `bbox = [min, max]` [m]
/// using Kuhn 6-tetrahedron Marching Tetrahedra with optional Newton boundary projection.
pub fn extract_surface_3d(
    sdf: &Implicit3D,
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
    iso: f64,
    project_iters: usize,
) -> SurfaceMesh3D {
    let grid = SdfGrid3D::sample_cells(sdf, bbox, nx, ny, nz);
    extract_surface_3d_from_grid(&grid, Some(sdf), iso, project_iters)
}

// ============================================================================
// 3D STL, 3MF & VTU Exporters
// ============================================================================

/// Exports a [`SurfaceMesh3D`] to Binary (`binary = true`) or ASCII (`binary = false`) STL bytes.
pub fn export_stl_3d(mesh: &SurfaceMesh3D, solid_name: &str, binary: bool) -> Vec<u8> {
    if binary {
        export_stl_binary_3d(mesh, solid_name)
    } else {
        export_stl_ascii_3d(mesh, solid_name).into_bytes()
    }
}

/// Exports a [`SurfaceMesh3D`] to Binary STL (`84 + 50 * n_tris` bytes, SI meters).
pub fn export_stl_binary_3d(mesh: &SurfaceMesh3D, header_text: &str) -> Vec<u8> {
    let n_tris = mesh.tris.len();
    let mut out = Vec::with_capacity(84 + 50 * n_tris);

    let mut header = [0u8; 80];
    let label = if header_text.is_empty() {
        "OpenMultiPhysics Implicit3D STL"
    } else {
        header_text
    };
    let bytes = label.as_bytes();
    let copy_len = bytes.len().min(80);
    header[..copy_len].copy_from_slice(&bytes[..copy_len]);
    // Binary STL spec: header should not begin with "solid " to avoid confusing ASCII parsers
    if header.starts_with(b"solid ") {
        header[0] = b'S';
    }
    out.extend_from_slice(&header);
    out.extend_from_slice(&(n_tris as u32).to_le_bytes());

    for (ti, t) in mesh.tris.iter().enumerate() {
        let n = mesh.normals.get(ti).copied().unwrap_or([0.0, 0.0, 1.0]);
        for &c in &n {
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
        for &vi in t {
            let p = mesh.verts[vi as usize];
            for &c in &p {
                out.extend_from_slice(&(c as f32).to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

/// Exports a [`SurfaceMesh3D`] to ASCII STL format (SI meters).
pub fn export_stl_ascii_3d(mesh: &SurfaceMesh3D, solid_name: &str) -> String {
    let name = if solid_name.trim().is_empty() {
        "implicit_solid"
    } else {
        solid_name.trim()
    };
    let mut out = String::with_capacity(mesh.tris.len() * 180 + 64);
    let _ = writeln!(out, "solid {name}");
    for (ti, t) in mesh.tris.iter().enumerate() {
        let n = mesh.normals.get(ti).copied().unwrap_or([0.0, 0.0, 1.0]);
        let _ = writeln!(out, "  facet normal {:.8e} {:.8e} {:.8e}", n[0], n[1], n[2]);
        let _ = writeln!(out, "    outer loop");
        for &vi in t {
            let p = mesh.verts[vi as usize];
            let _ = writeln!(out, "      vertex {:.8e} {:.8e} {:.8e}", p[0], p[1], p[2]);
        }
        let _ = writeln!(out, "    endloop");
        let _ = writeln!(out, "  endfacet");
    }
    let _ = writeln!(out, "endsolid {name}");
    out
}

/// Unit system for 3MF XML model export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ThreeMfUnit {
    /// Millimeters (standard AM slicer convention; scales SI meters by `1000.0`).
    #[default]
    Millimeter,
    /// SI meters (scales by `1.0`).
    Meter,
}

/// Generates a 3MF Core Specification (`3D/3dmodel.model`) XML document for a [`SurfaceMesh3D`].
pub fn export_3mf_model_xml(mesh: &SurfaceMesh3D, object_name: &str, unit: ThreeMfUnit) -> String {
    let (unit_attr, scale) = match unit {
        ThreeMfUnit::Millimeter => ("millimeter", 1000.0),
        ThreeMfUnit::Meter => ("meter", 1.0),
    };
    let name = if object_name.trim().is_empty() {
        "implicit_part"
    } else {
        object_name.trim()
    };
    let mut out = String::with_capacity(mesh.verts.len() * 48 + mesh.tris.len() * 40 + 512);
    let _ = writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
    let _ = writeln!(
        out,
        "<model unit=\"{unit_attr}\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">"
    );
    let _ = writeln!(out, "  <resources>");
    let _ = writeln!(out, "    <object id=\"1\" name=\"{name}\" type=\"model\">");
    let _ = writeln!(out, "      <mesh>");
    let _ = writeln!(out, "        <vertices>");
    for p in &mesh.verts {
        let _ = writeln!(
            out,
            "          <vertex x=\"{:.7}\" y=\"{:.7}\" z=\"{:.7}\"/>",
            p[0] * scale,
            p[1] * scale,
            p[2] * scale
        );
    }
    let _ = writeln!(out, "        </vertices>");
    let _ = writeln!(out, "        <triangles>");
    for t in &mesh.tris {
        let _ = writeln!(
            out,
            "          <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>",
            t[0], t[1], t[2]
        );
    }
    let _ = writeln!(out, "        </triangles>");
    let _ = writeln!(out, "      </mesh>");
    let _ = writeln!(out, "    </object>");
    let _ = writeln!(out, "  </resources>");
    let _ = writeln!(out, "  <build>");
    let _ = writeln!(out, "    <item objectid=\"1\"/>");
    let _ = writeln!(out, "  </build>");
    let _ = writeln!(out, "</model>");
    out
}

/// Exports a 3D sampled scalar field (e.g. SDF `phi` or density `rho`) on an `(nx+1) x (ny+1) x (nz+1)`
/// hexahedral grid (`VTK_HEXAHEDRON = 12`) to VTK XML UnstructuredGrid (`.vtu`) text.
///
/// `extra_fields` attaches optional additional point-data arrays `(name, values)` of the same length.
pub fn export_vtu_scalar_field(
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
    field_name: &str,
    eval_fn: impl Fn(V3) -> f64,
    extra_fields: &[(&str, &[f64])],
) -> String {
    let nx = nx.max(1);
    let ny = ny.max(1);
    let nz = nz.max(1);
    let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
    let dz = (bbox[1][2] - bbox[0][2]) / nz as f64;

    let n_pts = (nx + 1) * (ny + 1) * (nz + 1);
    let n_cells = nx * ny * nz;
    let pid = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (nz + 1) + k;

    let mut values = Vec::with_capacity(n_pts);
    let mut coords = Vec::with_capacity(n_pts);
    for i in 0..=nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..=ny {
            let y = bbox[0][1] + j as f64 * dy;
            for k in 0..=nz {
                let z = bbox[0][2] + k as f64 * dz;
                coords.push([x, y, z]);
                values.push(eval_fn([x, y, z]));
            }
        }
    }

    let name = if field_name.trim().is_empty() {
        "phi"
    } else {
        field_name.trim()
    };

    let mut out = String::with_capacity(n_pts * 32 + n_cells * 36 + 512);
    let _ = writeln!(out, "<?xml version=\"1.0\"?>");
    let _ = writeln!(
        out,
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
    );
    let _ = writeln!(out, "  <UnstructuredGrid>");
    let _ = writeln!(
        out,
        "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">"
    );
    let _ = writeln!(out, "      <PointData Scalars=\"{name}\">");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">"
    );
    for v in &values {
        let _ = write!(out, "{v:.7e} ");
    }
    let _ = writeln!(out, "\n        </DataArray>");
    for &(ename, evals) in extra_fields {
        if evals.len() != n_pts {
            continue;
        }
        let _ = writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"{ename}\" format=\"ascii\">"
        );
        for v in evals {
            let _ = write!(out, "{v:.7e} ");
        }
        let _ = writeln!(out, "\n        </DataArray>");
    }
    let _ = writeln!(out, "      </PointData>");

    let _ = writeln!(out, "      <Points>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">"
    );
    for p in &coords {
        let _ = writeln!(out, "{:.7e} {:.7e} {:.7e}", p[0], p[1], p[2]);
    }
    let _ = writeln!(out, "        </DataArray>");
    let _ = writeln!(out, "      </Points>");

    let _ = writeln!(out, "      <Cells>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">"
    );
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let _ = writeln!(
                    out,
                    "{} {} {} {} {} {} {} {}",
                    pid(i, j, k),
                    pid(i + 1, j, k),
                    pid(i + 1, j + 1, k),
                    pid(i, j + 1, k),
                    pid(i, j, k + 1),
                    pid(i + 1, j, k + 1),
                    pid(i + 1, j + 1, k + 1),
                    pid(i, j + 1, k + 1)
                );
            }
        }
    }
    let _ = writeln!(out, "        </DataArray>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">"
    );
    for c in 1..=n_cells {
        let _ = write!(out, "{} ", c * 8);
    }
    let _ = writeln!(out, "\n        </DataArray>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
    );
    for _ in 0..n_cells {
        let _ = write!(out, "12 ");
    }
    let _ = writeln!(out, "\n        </DataArray>");
    let _ = writeln!(out, "      </Cells>");
    let _ = writeln!(out, "    </Piece>");
    let _ = writeln!(out, "  </UnstructuredGrid>");
    let _ = writeln!(out, "</VTKFile>");
    out
}

/// Convenience wrapper exporting an [`Implicit3D`] SDF field as a 3D VTU hexahedral grid.
pub fn export_vtu_scalar_field_3d(
    sdf: &Implicit3D,
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
    field_name: &str,
) -> String {
    export_vtu_scalar_field(bbox, nx, ny, nz, field_name, |p| sdf.eval(p), &[])
}

/// Exports a 2D [`Implicit2D`] SDF field on an `(nx+1) x (ny+1)` quad grid (`VTK_QUAD = 9`) in the
/// `z = 0` plane to VTK XML UnstructuredGrid (`.vtu`) text.
pub fn export_vtu_scalar_field_2d(
    sdf: &Implicit2D,
    bbox: [V2; 2],
    nx: usize,
    ny: usize,
    field_name: &str,
) -> String {
    let nx = nx.max(1);
    let ny = ny.max(1);
    let dx = (bbox[1][0] - bbox[0][0]) / nx as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / ny as f64;
    let n_pts = (nx + 1) * (ny + 1);
    let n_cells = nx * ny;
    let pid = |i: usize, j: usize| i * (ny + 1) + j;
    let name = if field_name.trim().is_empty() {
        "phi"
    } else {
        field_name.trim()
    };

    let mut out = String::with_capacity(n_pts * 32 + n_cells * 24 + 512);
    let _ = writeln!(out, "<?xml version=\"1.0\"?>");
    let _ = writeln!(
        out,
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
    );
    let _ = writeln!(out, "  <UnstructuredGrid>");
    let _ = writeln!(
        out,
        "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">"
    );
    let _ = writeln!(out, "      <PointData Scalars=\"{name}\">");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">"
    );
    for i in 0..=nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..=ny {
            let y = bbox[0][1] + j as f64 * dy;
            let _ = write!(out, "{:.7e} ", sdf.eval([x, y]));
        }
    }
    let _ = writeln!(out, "\n        </DataArray>");
    let _ = writeln!(out, "      </PointData>");
    let _ = writeln!(out, "      <Points>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">"
    );
    for i in 0..=nx {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..=ny {
            let y = bbox[0][1] + j as f64 * dy;
            let _ = writeln!(out, "{x:.7e} {y:.7e} 0.0");
        }
    }
    let _ = writeln!(out, "        </DataArray>");
    let _ = writeln!(out, "      </Points>");
    let _ = writeln!(out, "      <Cells>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">"
    );
    for i in 0..nx {
        for j in 0..ny {
            let _ = writeln!(
                out,
                "{} {} {} {}",
                pid(i, j),
                pid(i + 1, j),
                pid(i + 1, j + 1),
                pid(i, j + 1)
            );
        }
    }
    let _ = writeln!(out, "        </DataArray>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">"
    );
    for c in 1..=n_cells {
        let _ = write!(out, "{} ", c * 4);
    }
    let _ = writeln!(out, "\n        </DataArray>");
    let _ = writeln!(
        out,
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
    );
    for _ in 0..n_cells {
        let _ = write!(out, "9 ");
    }
    let _ = writeln!(out, "\n        </DataArray>");
    let _ = writeln!(out, "      </Cells>");
    let _ = writeln!(out, "    </Piece>");
    let _ = writeln!(out, "  </UnstructuredGrid>");
    let _ = writeln!(out, "</VTKFile>");
    out
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn marching_squares_annulus_contours_and_dxf_svg_valid() {
        // Annulus r_in = 0.015 m, r_out = 0.030 m -> two closed loops (CCW outer + CW inner)
        let ring = Implicit2D::Annulus {
            center: [0.0, 0.0],
            inner_radius: 0.015,
            outer_radius: 0.030,
        };
        let contours = extract_contours_2d(&ring, [[-0.04, -0.04], [0.04, 0.04]], 64, 64, 0.0, 3);
        assert_eq!(contours.len(), 2, "expected outer + inner loop");
        assert!(contours.iter().all(|c| c.closed));

        let total_area: f64 = contours.iter().map(|c| c.signed_area()).sum();
        let expected_area = PI * (0.030_f64.powi(2) - 0.015_f64.powi(2));
        assert!(
            (total_area - expected_area).abs() / expected_area < 0.01,
            "area {total_area} vs {expected_area}"
        );

        let dxf = export_dxf_2d(&contours, "ROTOR_IRON");
        assert!(dxf.contains("SECTION"));
        assert!(dxf.contains("ENTITIES"));
        assert!(dxf.contains("LWPOLYLINE"));
        assert!(dxf.contains("ROTOR_IRON"));
        assert!(dxf.trim_end().ends_with("EOF"));

        let svg = export_svg_2d(&contours, 400.0, 1.5);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("fill-rule=\"evenodd\""));
        assert!(svg.contains("</svg>"));

        // Open polyline emits separate `<path fill="none">` without chord-wedge fill
        let open_arc = Contour2D {
            points: vec![[0.0, 0.0], [0.01, 0.01], [0.02, 0.0]],
            closed: false,
        };
        let svg_open = export_svg_2d(&[open_arc], 200.0, 1.0);
        assert!(svg_open.contains("fill=\"none\""));
        assert!(!svg_open.contains("fill-rule=\"evenodd\""));
    }

    #[test]
    fn marching_tetrahedra_sphere_watertight_stl_3mf_vtu() {
        let r = 0.020;
        let sphere = Implicit3D::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: r,
        };
        let bbox = [[-0.03, -0.03, -0.03], [0.03, 0.03, 0.03]];
        let mesh = extract_surface_3d(&sphere, bbox, 18, 18, 18, 0.0, 3);
        assert!(mesh.is_watertight_manifold(), "sphere mesh must be watertight manifold");

        let vol = mesh.volume();
        let expected_vol = 4.0 / 3.0 * PI * r.powi(3);
        assert!(
            (vol - expected_vol).abs() / expected_vol < 0.03,
            "volume {vol} vs {expected_vol}"
        );

        let area = mesh.surface_area();
        let expected_area = 4.0 * PI * r * r;
        assert!(
            (area - expected_area).abs() / expected_area < 0.03,
            "area {area} vs {expected_area}"
        );

        // Binary STL byte-length check: 84 + 50 * n_tris
        let stl_bin = export_stl_3d(&mesh, "sphere", true);
        assert_eq!(stl_bin.len(), 84 + 50 * mesh.tris.len());
        let tri_count = u32::from_le_bytes([stl_bin[80], stl_bin[81], stl_bin[82], stl_bin[83]]);
        assert_eq!(tri_count as usize, mesh.tris.len());

        // ASCII STL check
        let stl_ascii = export_stl_ascii_3d(&mesh, "sphere");
        assert!(stl_ascii.starts_with("solid sphere\n"));
        assert!(stl_ascii.contains("facet normal"));
        assert!(stl_ascii.trim_end().ends_with("endsolid sphere"));

        // 3MF XML check
        let xml_3mf = export_3mf_model_xml(&mesh, "sphere", ThreeMfUnit::Millimeter);
        assert!(xml_3mf.contains("<model unit=\"millimeter\""));
        assert!(xml_3mf.contains("<vertex "));
        assert!(xml_3mf.contains("<triangle "));
        assert!(xml_3mf.contains("</model>"));

        // VTU scalar field check
        let vtu = export_vtu_scalar_field_3d(&sphere, bbox, 6, 6, 6, "phi");
        assert!(vtu.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(vtu.contains("Name=\"phi\""));
        assert!(vtu.contains("NumberOfCells=\"216\""));
        assert!(vtu.contains("</VTKFile>"));
    }
}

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
use crate::gltf_export::{
    Colormap, GlbMaterial, GlbMesh, GlbScene, sample_colormap_linear, srgb_to_linear, write_glb,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;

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

/// Applies non-shrinking Taubin smoothing (`lambda > 0`, `mu < -lambda`; Taubin 1995) to a 2D
/// contour while pinning vertices within `pin_tol` [m] of the bounding-box edges
/// `bbox[0][0]`, `bbox[1][0]`, `bbox[0][1]`, or `bbox[1][1]` along the pinned axis (and fixing
/// corner vertices in both axes).
///
/// Preserves crisp straight boundary-condition, support, and mounting faces instead of rounding
/// them off during smoothing.
pub fn smooth_contour_taubin_pinned(
    contour: &mut Contour2D,
    iters: usize,
    lambda: f64,
    mu: f64,
    bbox: [V2; 2],
    pin_tol: f64,
) {
    let n = contour.points.len();
    if n < 3 || iters == 0 {
        return;
    }
    let xmin = bbox[0][0].min(bbox[1][0]);
    let xmax = bbox[0][0].max(bbox[1][0]);
    let ymin = bbox[0][1].min(bbox[1][1]);
    let ymax = bbox[0][1].max(bbox[1][1]);
    let tol = pin_tol.abs();

    let mut pin_x = vec![false; n];
    let mut pin_y = vec![false; n];
    for i in 0..n {
        let p = contour.points[i];
        let is_end = !contour.closed && (i == 0 || i + 1 == n);
        pin_x[i] = is_end || (p[0] - xmin).abs() <= tol || (p[0] - xmax).abs() <= tol;
        pin_y[i] = is_end || (p[1] - ymin).abs() <= tol || (p[1] - ymax).abs() <= tol;
    }

    let mut buf = vec![[0.0; 2]; n];
    for _ in 0..iters {
        for &w in &[lambda, mu] {
            for i in 0..n {
                if pin_x[i] && pin_y[i] {
                    buf[i] = contour.points[i];
                    continue;
                }
                let prev = contour.points[(i + n - 1) % n];
                let cur = contour.points[i];
                let next = contour.points[(i + 1) % n];
                let avg = [0.5 * (prev[0] + next[0]), 0.5 * (prev[1] + next[1])];
                let nx = if pin_x[i] {
                    cur[0]
                } else {
                    (cur[0] + w * (avg[0] - cur[0])).clamp(xmin, xmax)
                };
                let ny = if pin_y[i] {
                    cur[1]
                } else {
                    (cur[1] + w * (avg[1] - cur[1])).clamp(ymin, ymax)
                };
                buf[i] = [nx, ny];
            }
            contour.points.copy_from_slice(&buf);
        }
    }
}

#[inline]
fn point_seg_dist2_2d(p: V2, a: V2, b: V2) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let apx = p[0] - a[0];
    let apy = p[1] - a[1];
    let l2 = abx * abx + aby * aby;
    let t = if l2 > 1e-30 {
        ((apx * abx + apy * aby) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = apx - t * abx;
    let dy = apy - t * aby;
    dx * dx + dy * dy
}

fn rdp_open_indices(pts: &[V2], eps2: f64) -> Vec<usize> {
    let n = pts.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((s, e)) = stack.pop() {
        if e <= s + 1 {
            continue;
        }
        let pa = pts[s];
        let pb = pts[e];
        let mut best_d2 = -1.0;
        let mut best_i = s;
        for (i, &p) in pts.iter().enumerate().take(e).skip(s + 1) {
            let d2 = point_seg_dist2_2d(p, pa, pb);
            if d2 > best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        if best_d2 > eps2 {
            keep[best_i] = true;
            stack.push((s, best_i));
            stack.push((best_i, e));
        }
    }
    keep.into_iter()
        .enumerate()
        .filter_map(|(i, k)| k.then_some(i))
        .collect()
}

/// Simplifies an open or closed 2D contour using the Ramer–Douglas–Peucker algorithm
/// (Douglas & Peucker 1973) with chord tolerance `eps` [m].
///
/// For closed contours, splits at two approximately diametral vertices so the start/end seam is
/// never arbitrarily pinched, guarantees at least 4 vertices on valid closed loops (when the
/// input has at least 4 vertices), and preserves non-zero signed area orientation.
pub fn simplify_contour_rdp(contour: &Contour2D, eps: f64) -> Contour2D {
    if !eps.is_finite() || eps <= 0.0 || contour.points.len() <= 2 {
        return contour.clone();
    }
    if !contour.closed {
        let idxs = rdp_open_indices(&contour.points, eps * eps);
        return Contour2D {
            points: idxs.into_iter().map(|i| contour.points[i]).collect(),
            closed: false,
        };
    }

    // Deduplicate trailing wrap-around vertex if present.
    let mut pts = contour.points.clone();
    while pts.len() > 1 {
        let a = pts[0];
        let b = pts[pts.len() - 1];
        if (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) < 1e-24 {
            pts.pop();
        } else {
            break;
        }
    }
    let n = pts.len();
    if n <= 4 {
        return Contour2D {
            points: pts,
            closed: true,
        };
    }

    let orig_area = Contour2D {
        points: pts.clone(),
        closed: true,
    }
    .signed_area();

    // Find approximately diametral pair (i0, i1) on the closed loop.
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in &pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut i0 = 0usize;
    let mut best_d2 = -1.0;
    for (i, p) in pts.iter().enumerate() {
        let d2 = (p[0] - cx).powi(2) + (p[1] - cy).powi(2);
        if d2 > best_d2 {
            best_d2 = d2;
            i0 = i;
        }
    }
    let mut i1 = i0;
    best_d2 = -1.0;
    for (i, p) in pts.iter().enumerate() {
        let d2 = (p[0] - pts[i0][0]).powi(2) + (p[1] - pts[i0][1]).powi(2);
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = i;
        }
    }
    if i1 == i0 {
        return Contour2D {
            points: pts,
            closed: true,
        };
    }

    // Build two open chains: i0 -> ... -> i1 and i1 -> ... -> i0.
    let mut chain_a = Vec::new();
    let mut cur = i0;
    loop {
        chain_a.push(pts[cur]);
        if cur == i1 {
            break;
        }
        cur = (cur + 1) % n;
    }
    let mut chain_b = Vec::new();
    let mut cur = i1;
    loop {
        chain_b.push(pts[cur]);
        if cur == i0 {
            break;
        }
        cur = (cur + 1) % n;
    }

    let mut cur_eps = eps;
    for _ in 0..12 {
        let eps2 = cur_eps * cur_eps;
        let ka = rdp_open_indices(&chain_a, eps2);
        let kb = rdp_open_indices(&chain_b, eps2);
        let mut out = Vec::with_capacity(ka.len() + kb.len());
        for &idx in &ka {
            out.push(chain_a[idx]);
        }
        // Skip first (== i1) and last (== i0) of chain_b to avoid duplicate seam vertices.
        for &idx in kb.iter().skip(1).take(kb.len().saturating_sub(2)) {
            out.push(chain_b[idx]);
        }
        if out.len() >= 4 {
            let cand = Contour2D {
                points: out,
                closed: true,
            };
            let new_area = cand.signed_area();
            if orig_area.abs() <= 1e-18 || new_area * orig_area > 0.0 {
                return cand;
            }
        }
        cur_eps *= 0.5;
    }

    Contour2D {
        points: pts,
        closed: true,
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
// 3D Hermite Dual Contouring (Ju et al. 2002 — Sharp-Feature QEF Extraction)
// ============================================================================

/// 3D iso-surface extraction algorithm for [`extract_surface_3d_with_method`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum IsoExtractMethod {
    /// Kuhn 6-tetrahedron Marching Tetrahedra (default watertight manifold fallback).
    #[default]
    MarchingTetrahedra,
    /// Hermite Dual Contouring (Ju et al. 2002) using grid edge zero-crossings, surface normals
    /// from [`Implicit3D::grad`], and regularized 3×3 QEF vertex placement clamped to each voxel
    /// cell to preserve sharp 90° creases, flanges, and bolt bosses.
    DualContouring,
}

#[derive(Clone, Copy, Default)]
struct CellQef {
    /// Upper triangle of symmetric 3×3 normal matrix `A = sum n_i n_i^T`: `[a00, a01, a02, a11, a12, a22]`.
    a: [f64; 6],
    /// Right-hand side `b_c = sum n_i (n_i · (p_i - c_cell))` in cell-centered coordinates.
    b: V3,
    /// Sum of cell-centered edge crossing positions `sum (p_i - c_cell)`.
    mass_sum: V3,
    count: u32,
}

impl CellQef {
    #[inline]
    fn add(&mut self, p_local: V3, n: V3) {
        self.a[0] += n[0] * n[0];
        self.a[1] += n[0] * n[1];
        self.a[2] += n[0] * n[2];
        self.a[3] += n[1] * n[1];
        self.a[4] += n[1] * n[2];
        self.a[5] += n[2] * n[2];
        let np = dot3(n, p_local);
        self.b[0] += n[0] * np;
        self.b[1] += n[1] * np;
        self.b[2] += n[2] * np;
        self.mass_sum[0] += p_local[0];
        self.mass_sum[1] += p_local[1];
        self.mass_sum[2] += p_local[2];
        self.count += 1;
    }

    /// Solves the regularized 3×3 QEF `min_x sum (n_i · (x - p_i))^2 + lambda ||x - p_bar||^2`
    /// in cell-centered coordinates via 3×3 symmetric Jacobi eigendecomposition with truncated
    /// singular-value regularization (`lambda_k > 0.01 * lambda_max`), clamping the resulting
    /// vertex cleanly inside `[-half_cell, +half_cell]`.
    fn solve_clamped(&self, half_cell: V3) -> V3 {
        if self.count == 0 {
            return [0.0, 0.0, 0.0];
        }
        let inv_n = 1.0 / self.count as f64;
        let p_bar = [
            self.mass_sum[0] * inv_n,
            self.mass_sum[1] * inv_n,
            self.mass_sum[2] * inv_n,
        ];

        // Shifted RHS `rhs = b - A * p_bar` so minimum-norm pseudoinverse biases toward `p_bar`.
        let ap = [
            self.a[0] * p_bar[0] + self.a[1] * p_bar[1] + self.a[2] * p_bar[2],
            self.a[1] * p_bar[0] + self.a[3] * p_bar[1] + self.a[4] * p_bar[2],
            self.a[2] * p_bar[0] + self.a[4] * p_bar[1] + self.a[5] * p_bar[2],
        ];
        let rhs = [self.b[0] - ap[0], self.b[1] - ap[1], self.b[2] - ap[2]];

        // 3×3 symmetric Jacobi eigendecomposition: A = V * diag(evals) * V^T.
        let mut m = [
            [self.a[0], self.a[1], self.a[2]],
            [self.a[1], self.a[3], self.a[4]],
            [self.a[2], self.a[4], self.a[5]],
        ];
        let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..10 {
            // Find largest off-diagonal element among (0,1), (0,2), (1,2).
            let (p, q) = {
                let a01 = m[0][1].abs();
                let a02 = m[0][2].abs();
                let a12 = m[1][2].abs();
                if a01 >= a02 && a01 >= a12 {
                    (0, 1)
                } else if a02 >= a12 {
                    (0, 2)
                } else {
                    (1, 2)
                }
            };
            let mpq = m[p][q];
            if mpq.abs() < 1e-14 {
                break;
            }
            let tau = (m[q][q] - m[p][p]) / (2.0 * mpq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let mpp = m[p][p];
            let mqq = m[q][q];
            m[p][p] = mpp - t * mpq;
            m[q][q] = mqq + t * mpq;
            m[p][q] = 0.0;
            m[q][p] = 0.0;
            let r = 3 - p - q;
            let mrp = m[r][p];
            let mrq = m[r][q];
            m[r][p] = c * mrp - s * mrq;
            m[p][r] = m[r][p];
            m[r][q] = s * mrp + c * mrq;
            m[q][r] = m[r][q];

            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }

        let evals = [m[0][0], m[1][1], m[2][2]];
        let l_max = evals[0].max(evals[1]).max(evals[2]);
        let mut d = [0.0; 3];
        if l_max > 1e-12 {
            // Truncated SVD threshold tau = 0.01 * l_max (singular-value cutoff ~ 0.1 * sigma_max).
            let cutoff = 0.01 * l_max;
            let reg = 1e-4 * l_max;
            for k in 0..3 {
                if evals[k] > cutoff {
                    let vk = [v[0][k], v[1][k], v[2][k]];
                    let proj = dot3(vk, rhs) / (evals[k] + reg);
                    d[0] += proj * vk[0];
                    d[1] += proj * vk[1];
                    d[2] += proj * vk[2];
                }
            }
        }

        let cand = [p_bar[0] + d[0], p_bar[1] + d[1], p_bar[2] + d[2]];
        let ok_finite = cand[0].is_finite() && cand[1].is_finite() && cand[2].is_finite();
        let raw = if ok_finite { cand } else { p_bar };
        [
            raw[0].clamp(-half_cell[0], half_cell[0]),
            raw[1].clamp(-half_cell[1], half_cell[1]),
            raw[2].clamp(-half_cell[2], half_cell[2]),
        ]
    }
}

/// Evaluates a finite-difference outward unit normal from a pre-sampled [`SdfGrid3D`] at world
/// point `p` [m] (fallback when `sdf` is `None`).
fn grid_unit_normal(grid: &SdfGrid3D, p: V3) -> V3 {
    let sample_trilinear = |q: V3| -> f64 {
        let fx = ((q[0] - grid.bbox[0][0]) / grid.dx).clamp(0.0, (grid.nx - 1) as f64);
        let fy = ((q[1] - grid.bbox[0][1]) / grid.dy).clamp(0.0, (grid.ny - 1) as f64);
        let fz = ((q[2] - grid.bbox[0][2]) / grid.dz).clamp(0.0, (grid.nz - 1) as f64);
        let ix = (fx.floor() as usize).min(grid.nx - 2);
        let iy = (fy.floor() as usize).min(grid.ny - 2);
        let iz = (fz.floor() as usize).min(grid.nz - 2);
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let tz = fz - iz as f64;
        let c00 = grid.phi[grid.idx(ix, iy, iz)] * (1.0 - tx)
            + grid.phi[grid.idx(ix + 1, iy, iz)] * tx;
        let c10 = grid.phi[grid.idx(ix, iy + 1, iz)] * (1.0 - tx)
            + grid.phi[grid.idx(ix + 1, iy + 1, iz)] * tx;
        let c01 = grid.phi[grid.idx(ix, iy, iz + 1)] * (1.0 - tx)
            + grid.phi[grid.idx(ix + 1, iy, iz + 1)] * tx;
        let c11 = grid.phi[grid.idx(ix, iy + 1, iz + 1)] * (1.0 - tx)
            + grid.phi[grid.idx(ix + 1, iy + 1, iz + 1)] * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    };
    let hx = 0.25 * grid.dx.abs().max(1e-9);
    let hy = 0.25 * grid.dy.abs().max(1e-9);
    let hz = 0.25 * grid.dz.abs().max(1e-9);
    let g = [
        (sample_trilinear([p[0] + hx, p[1], p[2]]) - sample_trilinear([p[0] - hx, p[1], p[2]]))
            / (2.0 * hx),
        (sample_trilinear([p[0], p[1] + hy, p[2]]) - sample_trilinear([p[0], p[1] - hy, p[2]]))
            / (2.0 * hy),
        (sample_trilinear([p[0], p[1], p[2] + hz]) - sample_trilinear([p[0], p[1], p[2] - hz]))
            / (2.0 * hz),
    ];
    let l = norm3(g);
    if l.is_finite() && l > 1e-24 {
        [g[0] / l, g[1] / l, g[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Extracts a sharp-feature 3D surface mesh of `phi = iso` from a pre-sampled [`SdfGrid3D`]
/// using Hermite Dual Contouring (Ju et al. 2002).
///
/// For every sign-changing grid edge, computes the zero-crossing position (refined by 4-step
/// bisection when `sdf` is `Some`) and outward unit surface normal (from [`Implicit3D::grad`] or
/// trilinear grid finite differences). Places one vertex per active voxel cell by minimizing the
/// regularized 3×3 Quadratic Error Function clamped to the cell bounds, preserving crisp 90°
/// keep-in flanges, ribs, and bolt bosses, and emits consistently outward-oriented triangulated
/// dual quads.
pub fn extract_surface_3d_dual_contouring_from_grid(
    grid: &SdfGrid3D,
    sdf: Option<&Implicit3D>,
    iso: f64,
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
    let total = grid.nx * grid.ny * grid.nz;
    if grid.phi.len() < total {
        return SurfaceMesh3D::default();
    }

    let cells_x = grid.nx - 1;
    let cells_y = grid.ny - 1;
    let cells_z = grid.nz - 1;
    let h_min = dx.abs().min(dy.abs()).min(dz.abs());
    let grad_eps = (0.04 * h_min).max(1e-7);
    let half_cell = [0.5 * dx.abs(), 0.5 * dy.abs(), 0.5 * dz.abs()];

    let gf: Vec<f64> = grid.phi[..total]
        .iter()
        .map(|&raw| {
            let v = raw - iso;
            if v == 0.0 { -1e-15 } else { v }
        })
        .collect();

    let cell_key = |ci: usize, cj: usize, ck: usize| -> usize { (ci * cells_y + cj) * cells_z + ck };
    let cell_center = |ci: usize, cj: usize, ck: usize| -> V3 {
        [
            grid.bbox[0][0] + (ci as f64 + 0.5) * dx,
            grid.bbox[0][1] + (cj as f64 + 0.5) * dy,
            grid.bbox[0][2] + (ck as f64 + 0.5) * dz,
        ]
    };

    let hermite_crossing = |pa: V3, fa: f64, pb: V3, fb: f64| -> (V3, V3) {
        let mut t = if (fa - fb).abs() > 1e-30 {
            (fa / (fa - fb)).clamp(1e-5, 1.0 - 1e-5)
        } else {
            0.5
        };
        if let Some(field) = sdf {
            let mut ta = 0.0;
            let mut tb = 1.0;
            let mut va = fa;
            // Refine crossing by 4 steps of bracketed bisection.
            for _ in 0..4 {
                let tm = 0.5 * (ta + tb);
                let pm = [
                    pa[0] + tm * (pb[0] - pa[0]),
                    pa[1] + tm * (pb[1] - pa[1]),
                    pa[2] + tm * (pb[2] - pa[2]),
                ];
                let vm = field.eval(pm) - iso;
                if (vm <= 0.0) == (va <= 0.0) {
                    ta = tm;
                    va = vm;
                } else {
                    tb = tm;
                }
            }
            let pb_b = [
                pa[0] + tb * (pb[0] - pa[0]),
                pa[1] + tb * (pb[1] - pa[1]),
                pa[2] + tb * (pb[2] - pa[2]),
            ];
            let vb = field.eval(pb_b) - iso;
            let s = if (va - vb).abs() > 1e-30 {
                (va / (va - vb)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            t = (ta + s * (tb - ta)).clamp(1e-6, 1.0 - 1e-6);
            let p = [
                pa[0] + t * (pb[0] - pa[0]),
                pa[1] + t * (pb[1] - pa[1]),
                pa[2] + t * (pb[2] - pa[2]),
            ];
            let n = field.unit_normal(p, grad_eps);
            (p, n)
        } else {
            let p = [
                pa[0] + t * (pb[0] - pa[0]),
                pa[1] + t * (pb[1] - pa[1]),
                pa[2] + t * (pb[2] - pa[2]),
            ];
            let n = grid_unit_normal(grid, p);
            (p, n)
        }
    };

    let mut qefs: HashMap<usize, CellQef> = HashMap::new();
    let mut quads: Vec<[usize; 4]> = Vec::new();

    // 1. X-edges: (i, j, k) -> (i+1, j, k)
    for i in 0..cells_x {
        for j in 0..grid.ny {
            for k in 0..grid.nz {
                let fa = gf[grid.idx(i, j, k)];
                let fb = gf[grid.idx(i + 1, j, k)];
                if (fa <= 0.0) == (fb <= 0.0) {
                    continue;
                }
                let (p, n) = hermite_crossing(grid.pos(i, j, k), fa, grid.pos(i + 1, j, k), fb);
                for dj in [0usize, 1] {
                    if j < dj || j - dj >= cells_y {
                        continue;
                    }
                    let cj = j - dj;
                    for dk in [0usize, 1] {
                        if k < dk || k - dk >= cells_z {
                            continue;
                        }
                        let ck = k - dk;
                        let cen = cell_center(i, cj, ck);
                        qefs.entry(cell_key(i, cj, ck))
                            .or_default()
                            .add(sub3(p, cen), n);
                    }
                }
                if j >= 1 && j < cells_y && k >= 1 && k < cells_z {
                    let c00 = cell_key(i, j - 1, k - 1);
                    let c10 = cell_key(i, j, k - 1);
                    let c11 = cell_key(i, j, k);
                    let c01 = cell_key(i, j - 1, k);
                    if fa <= 0.0 {
                        quads.push([c00, c10, c11, c01]);
                    } else {
                        quads.push([c00, c01, c11, c10]);
                    }
                }
            }
        }
    }

    // 2. Y-edges: (i, j, k) -> (i, j+1, k)
    for i in 0..grid.nx {
        for j in 0..cells_y {
            for k in 0..grid.nz {
                let fa = gf[grid.idx(i, j, k)];
                let fb = gf[grid.idx(i, j + 1, k)];
                if (fa <= 0.0) == (fb <= 0.0) {
                    continue;
                }
                let (p, n) = hermite_crossing(grid.pos(i, j, k), fa, grid.pos(i, j + 1, k), fb);
                for di in [0usize, 1] {
                    if i < di || i - di >= cells_x {
                        continue;
                    }
                    let ci = i - di;
                    for dk in [0usize, 1] {
                        if k < dk || k - dk >= cells_z {
                            continue;
                        }
                        let ck = k - dk;
                        let cen = cell_center(ci, j, ck);
                        qefs.entry(cell_key(ci, j, ck))
                            .or_default()
                            .add(sub3(p, cen), n);
                    }
                }
                if i >= 1 && i < cells_x && k >= 1 && k < cells_z {
                    let c00 = cell_key(i - 1, j, k - 1);
                    let c01 = cell_key(i - 1, j, k);
                    let c11 = cell_key(i, j, k);
                    let c10 = cell_key(i, j, k - 1);
                    if fa <= 0.0 {
                        quads.push([c00, c01, c11, c10]);
                    } else {
                        quads.push([c00, c10, c11, c01]);
                    }
                }
            }
        }
    }

    // 3. Z-edges: (i, j, k) -> (i, j, k+1)
    for i in 0..grid.nx {
        for j in 0..grid.ny {
            for k in 0..cells_z {
                let fa = gf[grid.idx(i, j, k)];
                let fb = gf[grid.idx(i, j, k + 1)];
                if (fa <= 0.0) == (fb <= 0.0) {
                    continue;
                }
                let (p, n) = hermite_crossing(grid.pos(i, j, k), fa, grid.pos(i, j, k + 1), fb);
                for di in [0usize, 1] {
                    if i < di || i - di >= cells_x {
                        continue;
                    }
                    let ci = i - di;
                    for dj in [0usize, 1] {
                        if j < dj || j - dj >= cells_y {
                            continue;
                        }
                        let cj = j - dj;
                        let cen = cell_center(ci, cj, k);
                        qefs.entry(cell_key(ci, cj, k))
                            .or_default()
                            .add(sub3(p, cen), n);
                    }
                }
                if i >= 1 && i < cells_x && j >= 1 && j < cells_y {
                    let c00 = cell_key(i - 1, j - 1, k);
                    let c10 = cell_key(i, j - 1, k);
                    let c11 = cell_key(i, j, k);
                    let c01 = cell_key(i - 1, j, k);
                    if fa <= 0.0 {
                        quads.push([c00, c10, c11, c01]);
                    } else {
                        quads.push([c00, c01, c11, c10]);
                    }
                }
            }
        }
    }

    if quads.is_empty() {
        return SurfaceMesh3D::default();
    }

    // Emit vertices in deterministic sorted cell-key order.
    let mut active_cells: Vec<usize> = qefs.keys().copied().collect();
    active_cells.sort_unstable();
    let stride_i = cells_y * cells_z;
    let mut cell_to_vid: HashMap<usize, u32> = HashMap::with_capacity(active_cells.len());
    let mut verts: Vec<V3> = Vec::with_capacity(active_cells.len());

    for ck_flat in active_cells {
        let qef = qefs[&ck_flat];
        let ci = ck_flat / stride_i;
        let rem = ck_flat % stride_i;
        let cj = rem / cells_z;
        let ck = rem % cells_z;
        let cen = cell_center(ci, cj, ck);
        let loc = qef.solve_clamped(half_cell);
        let vid = verts.len() as u32;
        verts.push([cen[0] + loc[0], cen[1] + loc[1], cen[2] + loc[2]]);
        cell_to_vid.insert(ck_flat, vid);
    }

    // Triangulate each dual quad along its shorter diagonal.
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(quads.len() * 2);
    for q in quads {
        let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
            cell_to_vid.get(&q[0]),
            cell_to_vid.get(&q[1]),
            cell_to_vid.get(&q[2]),
            cell_to_vid.get(&q[3]),
        ) else {
            continue;
        };
        if v0 == v1 || v1 == v2 || v2 == v3 || v3 == v0 || v0 == v2 || v1 == v3 {
            continue;
        }
        let d02 = sub3(verts[v2 as usize], verts[v0 as usize]);
        let d13 = sub3(verts[v3 as usize], verts[v1 as usize]);
        if dot3(d02, d02) <= dot3(d13, d13) {
            tris.push([v0, v1, v2]);
            tris.push([v0, v2, v3]);
        } else {
            tris.push([v0, v1, v3]);
            tris.push([v1, v2, v3]);
        }
    }

    let normals = recompute_face_normals(&verts, &tris);
    SurfaceMesh3D {
        verts,
        tris,
        normals,
    }
}

/// Extracts a sharp-feature 3D surface mesh of `sdf(p) = iso` over `bbox = [min, max]` [m]
/// using Hermite Dual Contouring ([`extract_surface_3d_dual_contouring_from_grid`]).
pub fn extract_surface_3d_dual_contouring(
    sdf: &Implicit3D,
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
    iso: f64,
) -> SurfaceMesh3D {
    let grid = SdfGrid3D::sample_cells(sdf, bbox, nx, ny, nz);
    extract_surface_3d_dual_contouring_from_grid(&grid, Some(sdf), iso)
}

/// Extracts a 3D surface mesh of `sdf(p) = iso` using the requested [`IsoExtractMethod`]
/// (`MarchingTetrahedra` or sharp-feature `DualContouring`).
pub fn extract_surface_3d_with_method(
    sdf: &Implicit3D,
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
    iso: f64,
    project_iters: usize,
    method: IsoExtractMethod,
) -> SurfaceMesh3D {
    match method {
        IsoExtractMethod::MarchingTetrahedra => {
            extract_surface_3d(sdf, bbox, nx, ny, nz, iso, project_iters)
        }
        IsoExtractMethod::DualContouring => {
            extract_surface_3d_dual_contouring(sdf, bbox, nx, ny, nz, iso)
        }
    }
}

// ============================================================================
// Smooth Normals, Taubin Surface Fairing & Watertight 2D-to-3D Extrusion
// ============================================================================

/// Computes area-weighted smooth unit vertex normals (`[f32; 3]`) from `verts` and `tris`.
///
/// Each triangle contributes its unnormalized cross product $(\mathbf{b}-\mathbf{a})\times(\mathbf{c}-\mathbf{a})
/// = 2 A\,\hat{\mathbf{n}}$ to its three vertices. Degenerate or isolated vertices fall back to
/// `[0.0, 0.0, 1.0]`.
pub fn compute_smooth_vertex_normals(verts: &[V3], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f64; 3]; verts.len()];
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let n = cross3(sub3(verts[i1], verts[i0]), sub3(verts[i2], verts[i0]));
        if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
            continue;
        }
        for &idx in &[i0, i1, i2] {
            acc[idx][0] += n[0];
            acc[idx][1] += n[1];
            acc[idx][2] += n[2];
        }
    }
    acc.into_iter()
        .map(|n| {
            let l = norm3(n);
            if l.is_finite() && l > 1e-15 {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn recompute_face_normals(verts: &[V3], tris: &[[u32; 3]]) -> Vec<V3> {
    tris.iter()
        .map(|t| {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                return [0.0, 0.0, 1.0];
            }
            let n = cross3(sub3(verts[i1], verts[i0]), sub3(verts[i2], verts[i0]));
            let l = norm3(n);
            if l.is_finite() && l > 1e-30 {
                [n[0] / l, n[1] / l, n[2] / l]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Applies non-shrinking Taubin surface fairing (`lambda > 0`, `mu < -lambda`; Taubin 1995) to a
/// [`SurfaceMesh3D`] while locking boundary vertices and sharp-crease vertices whose incident
/// faces satisfy $\hat{\mathbf{n}}_a \cdot \hat{\mathbf{n}}_b < \text{crease\_cos}$.
///
/// Each vertex displacement uses local backtracking (`alpha in [1.0, 0.5, 0.25]`) with a
/// triangle-flip and area-collapse guard so no triangles invert. Recomputes `mesh.normals`.
pub fn fair_surface_taubin(
    mesh: &mut SurfaceMesh3D,
    iters: usize,
    lambda: f64,
    mu: f64,
    crease_cos: f64,
) {
    let nv = mesh.verts.len();
    let nt = mesh.tris.len();
    if nv == 0 || nt == 0 || iters == 0 {
        if nt > 0 {
            mesh.normals = recompute_face_normals(&mesh.verts, &mesh.tris);
        }
        return;
    }

    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut v_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nt * 3 / 2);
    let mut face_unit = vec![[0.0, 0.0, 1.0]; nt];

    for (ti, t) in mesh.tris.iter().enumerate() {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        v_tris[i0].push(ti);
        v_tris[i1].push(ti);
        v_tris[i2].push(ti);

        let n = cross3(sub3(mesh.verts[i1], mesh.verts[i0]), sub3(mesh.verts[i2], mesh.verts[i0]));
        let l = norm3(n);
        if l.is_finite() && l > 1e-30 {
            face_unit[ti] = [n[0] / l, n[1] / l, n[2] / l];
        }

        let pairs = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        for (u, v) in pairs {
            v_nbrs[u as usize].push(v as usize);
            v_nbrs[v as usize].push(u as usize);
            let key = (u.min(v), u.max(v));
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    for nbrs in &mut v_nbrs {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut locked = vec![false; nv];
    for (vi, nbrs) in v_nbrs.iter().enumerate() {
        if nbrs.len() < 2 {
            locked[vi] = true;
        }
    }
    for (&(u, v), inc) in &edge_tris {
        let is_locked = if inc.len() != 2 {
            true
        } else {
            dot3(face_unit[inc[0]], face_unit[inc[1]]) < crease_cos
        };
        if is_locked {
            locked[u as usize] = true;
            locked[v as usize] = true;
        }
    }

    for _ in 0..iters {
        for &w in &[lambda, mu] {
            let snap_verts = mesh.verts.clone();
            let mut ref_normals: Vec<(V3, f64)> = Vec::with_capacity(nt);
            for t in &mesh.tris {
                let a = snap_verts[t[0] as usize];
                let b = snap_verts[t[1] as usize];
                let c = snap_verts[t[2] as usize];
                let n = cross3(sub3(b, a), sub3(c, a));
                ref_normals.push((n, norm3(n)));
            }

            for vi in 0..nv {
                if locked[vi] {
                    continue;
                }
                let nbrs = &v_nbrs[vi];
                let mut avg = [0.0; 3];
                for &nj in nbrs {
                    let p = snap_verts[nj];
                    avg[0] += p[0];
                    avg[1] += p[1];
                    avg[2] += p[2];
                }
                let inv = 1.0 / nbrs.len() as f64;
                avg[0] *= inv;
                avg[1] *= inv;
                avg[2] *= inv;

                let orig = mesh.verts[vi];
                let dv = [
                    w * (avg[0] - snap_verts[vi][0]),
                    w * (avg[1] - snap_verts[vi][1]),
                    w * (avg[2] - snap_verts[vi][2]),
                ];
                if !dv[0].is_finite() || !dv[1].is_finite() || !dv[2].is_finite() {
                    continue;
                }
                if dot3(dv, dv) <= 1e-30 {
                    continue;
                }

                let mut committed = false;
                for alpha in [1.0, 0.5, 0.25] {
                    mesh.verts[vi] = [
                        orig[0] + alpha * dv[0],
                        orig[1] + alpha * dv[1],
                        orig[2] + alpha * dv[2],
                    ];
                    let mut ok = true;
                    for &ti in &v_tris[vi] {
                        let t = mesh.tris[ti];
                        let a = mesh.verts[t[0] as usize];
                        let b = mesh.verts[t[1] as usize];
                        let c = mesh.verts[t[2] as usize];
                        let n_new = cross3(sub3(b, a), sub3(c, a));
                        let l_new = norm3(n_new);
                        let (n_ref, l_ref) = ref_normals[ti];
                        if !l_new.is_finite()
                            || (l_ref > 1e-24
                                && (l_new < 0.05 * l_ref
                                    || dot3(n_new, n_ref) <= 0.1 * l_new * l_ref))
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
                    mesh.verts[vi] = orig;
                }
            }
        }
    }

    mesh.normals = recompute_face_normals(&mesh.verts, &mesh.tris);
}

// ---- 2D polygon / hole-bridging / ear-clipping helpers for extrude_contours_2d_to_mesh ----

#[inline]
fn orient2(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_poly_2d(p: V2, poly: &[V2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_int = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn clean_closed_loop_2d(raw: &[V2]) -> Vec<V2> {
    let mut pts: Vec<V2> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if let Some(&last) = pts.last() {
            if (p[0] - last[0]).powi(2) + (p[1] - last[1]).powi(2) < 1e-24 {
                continue;
            }
        }
        pts.push(p);
    }
    while pts.len() > 1 {
        let a = pts[0];
        let b = pts[pts.len() - 1];
        if (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) < 1e-24 {
            pts.pop();
        } else {
            break;
        }
    }
    pts
}

fn loop_signed_area_2d(pts: &[V2]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let n = pts.len();
    let mut s = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// Returns `true` if segment `ab` and segment `cd` properly intersect (interior crossing).
fn segs_properly_intersect_2d(a: V2, b: V2, c: V2, d: V2) -> bool {
    let eps = 1e-12;
    let o1 = orient2(a, b, c);
    let o2 = orient2(a, b, d);
    let o3 = orient2(c, d, a);
    let o4 = orient2(c, d, b);
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
}

/// Returns `true` if point `q` lies inside or on the boundary of CCW triangle `(a, b, c)`.
#[inline]
fn point_in_tri_ccw_2d(q: V2, a: V2, b: V2, c: V2) -> bool {
    let eps = -1e-14;
    orient2(a, b, q) >= eps && orient2(b, c, q) >= eps && orient2(c, a, q) >= eps
}

/// Returns `true` if ray `cur -> target` lies inside the interior cone of CCW polygon vertex
/// `(prev, cur, next)`.
#[inline]
fn in_polygon_cone_ccw(prev: V2, cur: V2, next: V2, target: V2) -> bool {
    let eps = -1e-12;
    if orient2(prev, cur, next) >= 0.0 {
        // Convex vertex: target lies in the intersection of both left half-planes.
        orient2(prev, cur, target) >= eps && orient2(cur, next, target) >= eps
    } else {
        // Reflex vertex: target lies in the union of both left half-planes.
        orient2(prev, cur, target) >= eps || orient2(cur, next, target) >= eps
    }
}

/// Bridges a CW hole loop `hole` into a CCW outer loop `poly` (both storing `(point, local_id)`),
/// returning the spliced simple CCW polygon whose boundary preserves all outer and hole half-edges
/// plus one cancelling bridge pair `(pv -> hv)` / `(hv -> pv)`.
fn bridge_hole_into_poly(poly: &mut Vec<(V2, u32)>, hole: &[(V2, u32)]) {
    if poly.len() < 3 || hole.len() < 3 {
        return;
    }
    // 1. Pick rightmost vertex M of the hole (tie-break: max y).
    let mut h_idx = 0usize;
    for i in 1..hole.len() {
        let a = hole[i].0;
        let b = hole[h_idx].0;
        if a[0] > b[0] || ((a[0] - b[0]).abs() <= 1e-15 && a[1] > b[1]) {
            h_idx = i;
        }
    }
    let m = hole[h_idx].0;

    let pn = poly.len();
    // Helper checking visibility of segment (m -> poly[idx]) against all edges of `poly` and `hole`.
    let is_visible = |idx: usize| -> bool {
        let p_cand = poly[idx].0;
        let pid = poly[idx].1;
        let prev = poly[(idx + pn - 1) % pn].0;
        let next = poly[(idx + 1) % pn].0;
        if !in_polygon_cone_ccw(prev, p_cand, next, m) {
            return false;
        }
        for i in 0..pn {
            let j = (i + 1) % pn;
            if poly[i].1 == pid || poly[j].1 == pid {
                continue;
            }
            if segs_properly_intersect_2d(m, p_cand, poly[i].0, poly[j].0) {
                return false;
            }
        }
        let hn = hole.len();
        let hid = hole[h_idx].1;
        for i in 0..hn {
            let j = (i + 1) % hn;
            if hole[i].1 == hid || hole[j].1 == hid {
                continue;
            }
            if segs_properly_intersect_2d(m, p_cand, hole[i].0, hole[j].0) {
                return false;
            }
        }
        true
    };

    // 2. Eberly (2002) horizontal +X ray cast from M to find closest visible boundary point.
    let mut best_ix = f64::INFINITY;
    let mut hit_edge: Option<(usize, usize, bool)> = None; // (i, j, is_vertex_hit)
    for i in 0..pn {
        let j = (i + 1) % pn;
        let a = poly[i].0;
        let b = poly[j].0;
        let dy = b[1] - a[1];
        if dy.abs() < 1e-15 {
            if (a[1] - m[1]).abs() <= 1e-12 {
                for &(cand_idx, pt) in &[(i, a), (j, b)] {
                    if pt[0] >= m[0] - 1e-12 && pt[0] < best_ix {
                        best_ix = pt[0];
                        hit_edge = Some((cand_idx, cand_idx, true));
                    }
                }
            }
            continue;
        }
        // Restrict non-horizontal +X ray hits to upward-going edges (dy > 0) so the ray always
        // selects the front-facing half-edge of any existing zero-width bridge pair.
        if dy > 0.0 && a[1] <= m[1] && b[1] >= m[1] {
            let t = (m[1] - a[1]) / dy;
            let ix = a[0] + t * (b[0] - a[0]);
            if ix >= m[0] - 1e-12 && ix < best_ix - 1e-13 {
                let is_vert = t <= 1e-12 || t >= 1.0 - 1e-12;
                let v_idx = if t <= 1e-12 { i } else { j };
                best_ix = ix;
                hit_edge = Some(if is_vert {
                    (v_idx, v_idx, true)
                } else {
                    (i, j, false)
                });
            }
        }
    }

    let mut chosen_idx: Option<usize> = None;
    if let Some((ei, ej, is_vert)) = hit_edge {
        if is_vert {
            // If vertex appears multiple times (prior bridge), pick the copy whose cone contains M.
            let target_id = poly[ei].1;
            for k in 0..pn {
                if poly[k].1 == target_id && is_visible(k) {
                    chosen_idx = Some(k);
                    break;
                }
            }
        } else {
            let p_cand_idx = if poly[ei].0[0] >= poly[ej].0[0] { ei } else { ej };
            let p_cand = poly[p_cand_idx].0;
            let ix_pt = [best_ix, m[1]];

            // Search for reflex vertices of `poly` inside triangle (m, ix_pt, p_cand).
            let mut best_reflex: Option<(usize, f64, f64)> = None; // (idx, tan_angle, dist2)
            let area_tri = orient2(m, ix_pt, p_cand);
            for k in 0..pn {
                if poly[k].1 == poly[p_cand_idx].1 {
                    continue;
                }
                let prev = poly[(k + pn - 1) % pn].0;
                let cur = poly[k].0;
                let next = poly[(k + 1) % pn].0;
                if orient2(prev, cur, next) >= 0.0 {
                    continue; // not reflex
                }
                let in_tri = if area_tri >= 0.0 {
                    point_in_tri_ccw_2d(cur, m, ix_pt, p_cand)
                } else {
                    point_in_tri_ccw_2d(cur, m, p_cand, ix_pt)
                };
                if in_tri && is_visible(k) {
                    let dx = (cur[0] - m[0]).max(1e-15);
                    let ang = (cur[1] - m[1]).abs() / dx;
                    let d2 = (cur[0] - m[0]).powi(2) + (cur[1] - m[1]).powi(2);
                    let better = match best_reflex {
                        None => true,
                        Some((_, ba, bd)) => ang < ba - 1e-12 || ((ang - ba).abs() <= 1e-12 && d2 < bd),
                    };
                    if better {
                        best_reflex = Some((k, ang, d2));
                    }
                }
            }
            if let Some((rk, _, _)) = best_reflex {
                chosen_idx = Some(rk);
            } else {
                let target_id = poly[p_cand_idx].1;
                for k in 0..pn {
                    if poly[k].1 == target_id && is_visible(k) {
                        chosen_idx = Some(k);
                        break;
                    }
                }
            }
        }
    }

    // 3. Robust fallback: closest visible vertex of `poly` (guaranteed to exist for simple polygons).
    let pv_idx = chosen_idx.unwrap_or_else(|| {
        let mut order: Vec<(usize, f64)> = (0..pn)
            .map(|k| {
                let d2 = (poly[k].0[0] - m[0]).powi(2) + (poly[k].0[1] - m[1]).powi(2);
                (k, d2)
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        for &(k, _) in &order {
            if is_visible(k) {
                return k;
            }
        }
        order[0].0
    });

    // 4. Splice `hole` starting & ending at `h_idx` right after `pv_idx`, returning to `pv_idx`.
    let hn = hole.len();
    let mut spliced = Vec::with_capacity(pn + hn + 2);
    spliced.extend_from_slice(&poly[..=pv_idx]);
    for step in 0..=hn {
        spliced.push(hole[(h_idx + step) % hn]);
    }
    spliced.push(poly[pv_idx]);
    spliced.extend_from_slice(&poly[pv_idx + 1..]);
    *poly = spliced;
}

/// Ear-clipping triangulation of a simple (possibly hole-bridged) CCW 2D polygon storing
/// `(point, vertex_id)`. Returns CCW triangles `[i0, i1, i2]` in terms of `vertex_id`.
fn ear_clip_ccw(mut poly: Vec<(V2, u32)>) -> Vec<[u32; 3]> {
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    if poly.len() < 3 {
        return tris;
    }

    while poly.len() > 3 {
        let n = poly.len();
        let mut best_ear: Option<(usize, f64)> = None;

        // Pass 1: strict convex ears with empty interior and non-crossing diagonal, maximizing shape quality.
        for i in 0..n {
            let ip = (i + n - 1) % n;
            let inx = (i + 1) % n;
            let (pa, ia) = poly[ip];
            let (pb, ib) = poly[i];
            let (pc, ic) = poly[inx];
            if ia == ib || ib == ic || ic == ia {
                continue;
            }
            let area2 = orient2(pa, pb, pc);
            if area2 <= 1e-18 {
                continue;
            }
            let mut blocked = false;
            for &(q, qid) in &poly {
                if qid == ia || qid == ib || qid == ic {
                    continue;
                }
                if point_in_tri_ccw_2d(q, pa, pb, pc) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                // Ensure diagonal (pa, pc) does not cross any non-incident polygon edge (bridge safety).
                for e in 0..n {
                    let en = (e + 1) % n;
                    let ea = poly[e].1;
                    let eb = poly[en].1;
                    if ea == ia || ea == ic || eb == ia || eb == ic {
                        continue;
                    }
                    if segs_properly_intersect_2d(pa, pc, poly[e].0, poly[en].0) {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                let l0 = (pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2);
                let l1 = (pc[0] - pb[0]).powi(2) + (pc[1] - pb[1]).powi(2);
                let l2 = (pa[0] - pc[0]).powi(2) + (pa[1] - pc[1]).powi(2);
                let quality = area2 / (l0 + l1 + l2).max(1e-30);
                if best_ear.is_none_or(|(_, bq)| quality > bq) {
                    best_ear = Some((i, quality));
                }
            }
        }

        // Pass 2 (robust fallback for near-collinear / nearly degenerate corners):
        let clip_i = if let Some((idx, _)) = best_ear {
            idx
        } else {
            let mut fallback: Option<(usize, f64)> = None;
            for i in 0..n {
                let ip = (i + n - 1) % n;
                let inx = (i + 1) % n;
                let (pa, ia) = poly[ip];
                let (pb, ib) = poly[i];
                let (pc, ic) = poly[inx];
                if ia == ib || ib == ic || ic == ia {
                    continue;
                }
                let area2 = orient2(pa, pb, pc);
                if area2 >= -1e-14 {
                    let d2 = (pa[0] - pc[0]).powi(2) + (pa[1] - pc[1]).powi(2);
                    let score = area2.max(0.0) - 1e-6 * d2;
                    if fallback.is_none_or(|(_, bs)| score > bs) {
                        fallback = Some((i, score));
                    }
                }
            }
            fallback.map(|(idx, _)| idx).unwrap_or_else(|| {
                // Absolute termination guarantee: pick any vertex with distinct neighbors.
                (0..n)
                    .find(|&i| {
                        let ip = (i + n - 1) % n;
                        let inx = (i + 1) % n;
                        poly[ip].1 != poly[inx].1
                            && poly[ip].1 != poly[i].1
                            && poly[i].1 != poly[inx].1
                    })
                    .unwrap_or(0)
            })
        };

        let ip = (clip_i + n - 1) % n;
        let inx = (clip_i + 1) % n;
        let ia = poly[ip].1;
        let ib = poly[clip_i].1;
        let ic = poly[inx].1;
        if ia != ib && ib != ic && ic != ia {
            tris.push([ia, ib, ic]);
        }
        poly.remove(clip_i);
    }

    if poly.len() == 3 {
        let (ia, ib, ic) = (poly[0].1, poly[1].1, poly[2].1);
        if ia != ib && ib != ic && ic != ia {
            tris.push([ia, ib, ic]);
        }
    }
    tris
}

/// Extrudes closed 2D contours (CCW outer boundaries and nested CW hole cutouts) along the Z axis
/// from `z0` to `z1` [m] into an exact watertight manifold [`SurfaceMesh3D`].
///
/// # Algorithm & Guarantees
/// - Uses point-in-polygon nesting to pair each odd-depth hole loop (oriented CW) with its smallest
///   enclosing even-depth outer loop (oriented CCW), supporting nested islands inside holes.
/// - Bridges holes into their enclosing outer loop via closest-visible-vertex hole bridging
///   (Eberly 2002) and triangulates caps via ear clipping over shared canonical vertex indices,
///   so interior bridge half-edges cancel identically.
/// - Emits bottom cap at `min(z0, z1)` (normal `-Z`), top cap at `max(z0, z1)` (normal `+Z`), and
///   outward-oriented side wall quads (2 triangles per contour edge) on both outer and hole walls.
/// - Exact volume $V = \bigl(\sum A_{\text{outer}} - \sum A_{\text{hole}}\bigr)\,|z_1 - z_0|$ and
///   zero open edges (`is_watertight_manifold() == true`) for valid non-intersecting closed loops.
pub fn extrude_contours_2d_to_mesh(contours: &[Contour2D], z0: f64, z1: f64) -> SurfaceMesh3D {
    let z_lo = z0.min(z1);
    let z_hi = z0.max(z1);
    if !z_lo.is_finite() || !z_hi.is_finite() || (z_hi - z_lo) <= 1e-30 {
        return SurfaceMesh3D::default();
    }

    // Compute overall 2D bounding box across closed contours and normalize to [0, 1]^2 so
    // bridging and ear-clipping tolerances remain scale-invariant from micrometer photonics
    // waveguides to meter-scale structural components.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in contours {
        if !c.closed {
            continue;
        }
        for &p in &c.points {
            if p[0].is_finite() && p[1].is_finite() {
                min_x = min_x.min(p[0]);
                min_y = min_y.min(p[1]);
                max_x = max_x.max(p[0]);
                max_y = max_y.max(p[1]);
            }
        }
    }
    if !min_x.is_finite() {
        return SurfaceMesh3D::default();
    }
    let scale = (max_x - min_x).hypot(max_y - min_y);
    if !scale.is_finite() || scale <= 1e-30 {
        return SurfaceMesh3D::default();
    }
    let inv_scale = 1.0 / scale;

    // Clean valid closed loops in normalized [0, 1]^2 coordinates.
    let mut loops: Vec<(Vec<V2>, f64)> = Vec::new();
    for c in contours {
        if !c.closed {
            continue;
        }
        let norm_raw: Vec<V2> = c
            .points
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .map(|p| [(p[0] - min_x) * inv_scale, (p[1] - min_y) * inv_scale])
            .collect();
        let pts = clean_closed_loop_2d(&norm_raw);
        if pts.len() < 3 {
            continue;
        }
        let area = loop_signed_area_2d(&pts);
        if area.abs() <= 1e-18 {
            continue;
        }
        loops.push((pts, area));
    }
    if loops.is_empty() {
        return SurfaceMesh3D::default();
    }

    // Determine nesting depth and direct parent for each loop.
    let n_loops = loops.len();
    let mut depth = vec![0usize; n_loops];
    let mut parent: Vec<Option<usize>> = vec![None; n_loops];

    for i in 0..n_loops {
        let rep = loops[i].0[0];
        let area_i = loops[i].1.abs();
        let mut best_parent: Option<(usize, f64)> = None;
        let mut enc_count = 0usize;
        for j in 0..n_loops {
            if i == j {
                continue;
            }
            let area_j = loops[j].1.abs();
            if area_j <= area_i {
                continue;
            }
            if point_in_poly_2d(rep, &loops[j].0) {
                enc_count += 1;
                if best_parent.is_none_or(|(_, ba)| area_j < ba) {
                    best_parent = Some((j, area_j));
                }
            }
        }
        depth[i] = enc_count;
        parent[i] = best_parent.map(|(j, _)| j);
    }

    // Enforce CCW on even-depth outer loops and CW on odd-depth hole loops.
    for i in 0..n_loops {
        let want_ccw = depth[i] % 2 == 0;
        let is_ccw = loops[i].1 > 0.0;
        if want_ccw != is_ccw {
            loops[i].0.reverse();
            loops[i].1 = -loops[i].1;
        }
    }

    // Group odd-depth holes under their direct even-depth parent outer loop.
    let mut holes_of: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n_loops {
        if depth[i] % 2 == 1 {
            if let Some(p) = parent[i] {
                holes_of.entry(p).or_default().push(i);
            }
        }
    }

    let mut verts: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();

    for outer_i in 0..n_loops {
        if depth[outer_i] % 2 != 0 {
            continue;
        }
        let outer_pts = &loops[outer_i].0;
        let mut hole_indices = holes_of.remove(&outer_i).unwrap_or_default();

        // Sort holes by rightmost vertex x descending so bridges never cross unbridged holes.
        hole_indices.sort_by(|&a, &b| {
            let max_a = loops[a]
                .0
                .iter()
                .map(|p| p[0])
                .fold(f64::NEG_INFINITY, f64::max);
            let max_b = loops[b]
                .0
                .iter()
                .map(|p| p[0])
                .fold(f64::NEG_INFINITY, f64::max);
            max_b.total_cmp(&max_a)
        });

        // Allocate canonical bottom & top vertices in physical SI coordinates while tagging
        // normalized [0, 1]^2 coordinates for bridging and ear-clipping.
        let mut bot_ids: Vec<u32> = Vec::new();
        let mut top_ids: Vec<u32> = Vec::new();
        let mut alloc_loop = |pts: &[V2]| -> Vec<(V2, u32)> {
            let mut tagged = Vec::with_capacity(pts.len());
            for &p in pts {
                let x_si = min_x + p[0] * scale;
                let y_si = min_y + p[1] * scale;
                let lid = bot_ids.len() as u32;
                let bi = verts.len() as u32;
                verts.push([x_si, y_si, z_lo]);
                let ti = verts.len() as u32;
                verts.push([x_si, y_si, z_hi]);
                bot_ids.push(bi);
                top_ids.push(ti);
                tagged.push((p, lid));
            }
            tagged
        };

        let mut poly_tagged = alloc_loop(outer_pts);
        let outer_tagged_copy = poly_tagged.clone();

        let mut holes_tagged: Vec<Vec<(V2, u32)>> = Vec::with_capacity(hole_indices.len());
        for &hi in &hole_indices {
            let ht = alloc_loop(&loops[hi].0);
            holes_tagged.push(ht);
        }

        // Bridge each hole into the outer polygon.
        for ht in &holes_tagged {
            bridge_hole_into_poly(&mut poly_tagged, ht);
        }

        // Triangulate cap in local vertex indices (CCW -> +Z normal).
        let cap_tris = ear_clip_ccw(poly_tagged);
        for [a, b, c] in cap_tris {
            // Top cap (+Z normal)
            tris.push([top_ids[a as usize], top_ids[b as usize], top_ids[c as usize]]);
            // Bottom cap (-Z normal, reversed winding)
            tris.push([bot_ids[a as usize], bot_ids[c as usize], bot_ids[b as usize]]);
        }

        // Emit outward-oriented side wall quads for outer loop (CCW) and every hole loop (CW).
        let emit_walls = |loop_tagged: &[(V2, u32)], tris: &mut Vec<[u32; 3]>| {
            let m = loop_tagged.len();
            for i in 0..m {
                let u = loop_tagged[i].1 as usize;
                let v = loop_tagged[(i + 1) % m].1 as usize;
                let ub = bot_ids[u];
                let vb = bot_ids[v];
                let ut = top_ids[u];
                let vt = top_ids[v];
                tris.push([ub, vb, vt]);
                tris.push([ub, vt, ut]);
            }
        };
        emit_walls(&outer_tagged_copy, &mut tris);
        for ht in &holes_tagged {
            emit_walls(ht, &mut tris);
        }
    }

    let normals = recompute_face_normals(&verts, &tris);
    SurfaceMesh3D {
        verts,
        tris,
        normals,
    }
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

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Generates a 3MF Core Specification (`3D/3dmodel.model`) XML document for a [`SurfaceMesh3D`].
pub fn export_3mf_model_xml(mesh: &SurfaceMesh3D, object_name: &str, unit: ThreeMfUnit) -> String {
    let (unit_attr, scale) = match unit {
        ThreeMfUnit::Millimeter => ("millimeter", 1000.0),
        ThreeMfUnit::Meter => ("meter", 1.0),
    };
    let raw_name = if object_name.trim().is_empty() {
        "implicit_part"
    } else {
        object_name.trim()
    };
    let name = xml_escape_attr(raw_name);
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

/// Packages a [`SurfaceMesh3D`] into a valid OPC-ZIP `.3mf` archive byte buffer using pure-Rust
/// Deflate compression (`flate2`) and IEEE CRC-32.
///
/// Bundles `[Content_Types].xml`, `_rels/.rels`, and `3D/3dmodel.model` (generated by
/// [`export_3mf_model_xml`]), ready to write directly to a `.3mf` file for AM slicers or
/// re-import via `omp_cad::import_3mf`.
pub fn export_3mf_zip_bytes(mesh: &SurfaceMesh3D, unit: ThreeMfUnit, name: &str) -> Vec<u8> {
    const CONTENT_TYPES_XML: &str = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n",
        "  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n",
        "  <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n",
        "</Types>\n",
    );
    const RELS_XML: &str = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n",
        "  <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n",
        "</Relationships>\n",
    );

    let model_xml = export_3mf_model_xml(mesh, name, unit);
    let entries: [(&str, &[u8]); 3] = [
        ("[Content_Types].xml", CONTENT_TYPES_XML.as_bytes()),
        ("_rels/.rels", RELS_XML.as_bytes()),
        ("3D/3dmodel.model", model_xml.as_bytes()),
    ];

    struct CentralEntry<'a> {
        name: &'a [u8],
        crc: u32,
        comp_size: u32,
        uncomp_size: u32,
        local_offset: u32,
        method: u16,
    }

    let mut out = Vec::with_capacity(model_xml.len() / 2 + 1024);
    let mut central = Vec::with_capacity(entries.len());
    // Reproducible MS-DOS timestamp (1980-01-01 00:00:00).
    let dos_time: u16 = 0;
    let dos_date: u16 = (1 << 5) | 1;

    for (entry_name, data) in entries {
        let mut crc_hasher = flate2::Crc::new();
        crc_hasher.update(data);
        let crc = crc_hasher.sum();

        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        let deflated = if enc.write_all(data).is_ok() {
            enc.finish().ok()
        } else {
            None
        };
        let (method, payload): (u16, &[u8]) = match deflated.as_deref() {
            Some(c) if c.len() < data.len() => (8u16, c),
            _ => (0u16, data),
        };

        let name_bytes = entry_name.as_bytes();
        let local_offset = out.len() as u32;

        // Local file header (PK\x03\x04)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&dos_time.to_le_bytes());
        out.extend_from_slice(&dos_date.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(payload);

        central.push(CentralEntry {
            name: name_bytes,
            crc,
            comp_size: payload.len() as u32,
            uncomp_size: data.len() as u32,
            local_offset,
            method,
        });
    }

    let cd_offset = out.len() as u32;
    for c in &central {
        // Central directory file header (PK\x01\x02)
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&c.method.to_le_bytes());
        out.extend_from_slice(&dos_time.to_le_bytes());
        out.extend_from_slice(&dos_date.to_le_bytes());
        out.extend_from_slice(&c.crc.to_le_bytes());
        out.extend_from_slice(&c.comp_size.to_le_bytes());
        out.extend_from_slice(&c.uncomp_size.to_le_bytes());
        out.extend_from_slice(&(c.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal file attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external file attrs
        out.extend_from_slice(&c.local_offset.to_le_bytes());
        out.extend_from_slice(c.name);
    }
    let cd_size = (out.len() as u32).saturating_sub(cd_offset);

    // End of Central Directory record (PK\x05\x06)
    let count = central.len() as u16;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with central dir
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment length

    out
}

/// Exports a [`SurfaceMesh3D`] to Wavefront `.obj` text (SI meters) with `o <name>`, vertex
/// positions `v`, area-weighted smooth vertex normals `vn`, and indexed faces `f v//vn`.
pub fn export_obj_3d(mesh: &SurfaceMesh3D, name: &str) -> String {
    let obj_name: String = name
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let obj_name = if obj_name.is_empty() {
        "implicit_solid".to_string()
    } else {
        obj_name
    };
    let smooth_n = compute_smooth_vertex_normals(&mesh.verts, &mesh.tris);
    let mut out = String::with_capacity(mesh.verts.len() * 64 + mesh.tris.len() * 32 + 128);
    let _ = writeln!(out, "# OpenMultiPhysics 3D Surface Mesh (SI meters)");
    let _ = writeln!(out, "o {obj_name}");
    for p in &mesh.verts {
        let _ = writeln!(out, "v {:.8} {:.8} {:.8}", p[0], p[1], p[2]);
    }
    for n in &smooth_n {
        let _ = writeln!(out, "vn {:.7} {:.7} {:.7}", n[0], n[1], n[2]);
    }
    for t in &mesh.tris {
        let i0 = t[0] + 1;
        let i1 = t[1] + 1;
        let i2 = t[2] + 1;
        let _ = writeln!(out, "f {i0}//{i0} {i1}//{i1} {i2}//{i2}");
    }
    out
}

/// Exports a [`SurfaceMesh3D`] to a binary glTF 2.0 (`.glb`) archive with area-weighted smooth
/// vertex normals and optional linear-space Turbo colormap vertex colors when `vertex_scalars` is
/// supplied (`len == mesh.verts.len()`).
pub fn export_glb_3d(
    mesh: &SurfaceMesh3D,
    color: [u8; 4],
    vertex_scalars: Option<&[f32]>,
    name: &str,
) -> Vec<u8> {
    let mesh_name = if name.trim().is_empty() {
        "implicit_solid".to_string()
    } else {
        name.trim().to_string()
    };
    let positions: Vec<[f32; 3]> = mesh
        .verts
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let normals = compute_smooth_vertex_normals(&mesh.verts, &mesh.tris);
    let mut indices = Vec::with_capacity(mesh.tris.len() * 3);
    for t in &mesh.tris {
        indices.push(t[0]);
        indices.push(t[1]);
        indices.push(t[2]);
    }

    let alpha = (color[3] as f32) / 255.0;
    let mut colors = Vec::new();
    let mut scalar_range = None;
    let mut material = GlbMaterial {
        name: format!("{mesh_name}_mat"),
        base_color: [
            srgb_to_linear(color[0] as f32 / 255.0),
            srgb_to_linear(color[1] as f32 / 255.0),
            srgb_to_linear(color[2] as f32 / 255.0),
            alpha,
        ],
        alpha_blend: color[3] < 255,
        ..GlbMaterial::default()
    };

    if let Some(scalars) = vertex_scalars
        && scalars.len() == positions.len()
        && !scalars.is_empty()
    {
        let mut smin = f32::INFINITY;
        let mut smax = f32::NEG_INFINITY;
        for &s in scalars {
            if s.is_finite() {
                smin = smin.min(s);
                smax = smax.max(s);
            }
        }
        if smin.is_finite() && smax.is_finite() {
            let span = (smax - smin).max(1e-12);
            colors.reserve(scalars.len());
            for &s in scalars {
                let t = if s.is_finite() {
                    ((s - smin) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mut rgba = sample_colormap_linear(Colormap::Turbo, t);
                rgba[3] = alpha;
                colors.push(rgba);
            }
            material.base_color = [1.0, 1.0, 1.0, alpha];
            scalar_range = Some((smin, smax));
        }
    }

    let scene = GlbScene {
        name: mesh_name.clone(),
        meshes: vec![GlbMesh {
            name: mesh_name,
            positions,
            normals,
            colors,
            indices,
            uvs: Vec::new(),
            material,
            morph_frames: Vec::new(),
        }],
        frame_times: Vec::new(),
        scalar_label: None,
        scalar_range,
        colormap: Colormap::Turbo,
        warnings: Vec::new(),
    };
    write_glb(&scene).unwrap_or_default()
}

// ============================================================================
// BVH-Accelerated Triangle Mesh -> Exact Signed Distance Field Bridge
// ============================================================================

#[derive(Clone, Copy)]
struct TriPrim {
    a: V3,
    b: V3,
    c: V3,
    centroid: V3,
    bmin: V3,
    bmax: V3,
}

struct BvhNode {
    bmin: V3,
    bmax: V3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct MeshBvh {
    prims: Vec<TriPrim>,
    nodes: Vec<BvhNode>,
}

impl MeshBvh {
    fn build(verts: &[V3], tris: &[[u32; 3]]) -> Self {
        let mut prims = Vec::with_capacity(tris.len());
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                continue;
            }
            let a = verts[i0];
            let b = verts[i1];
            let c = verts[i2];
            let bmin = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let bmax = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            prims.push(TriPrim {
                a,
                b,
                c,
                centroid,
                bmin,
                bmax,
            });
        }
        let n = prims.len();
        let mut nodes = Vec::with_capacity((2 * n).max(1));
        if n > 0 {
            Self::build_node(&mut prims, &mut nodes, 0, n);
        }
        Self { prims, nodes }
    }

    fn build_node(prims: &mut [TriPrim], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> u32 {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for p in &prims[start..end] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p.bmin[k]);
                bmax[k] = bmax[k].max(p.bmax[k]);
                cmin[k] = cmin[k].min(p.centroid[k]);
                cmax[k] = cmax[k].max(p.centroid[k]);
            }
        }
        let count = end - start;
        let idx = nodes.len() as u32;
        if count <= 4 {
            nodes.push(BvhNode {
                bmin,
                bmax,
                left: 0,
                right: 0,
                start: start as u32,
                count: count as u32,
            });
            return idx;
        }
        let ex = cmax[0] - cmin[0];
        let ey = cmax[1] - cmin[1];
        let ez = cmax[2] - cmin[2];
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        prims[start..end].select_nth_unstable_by(mid - start, |u, v| {
            u.centroid[axis].total_cmp(&v.centroid[axis])
        });
        nodes.push(BvhNode {
            bmin,
            bmax,
            left: 0,
            right: 0,
            start: 0,
            count: 0,
        });
        let left = Self::build_node(prims, nodes, start, mid);
        let right = Self::build_node(prims, nodes, mid, end);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    #[inline]
    fn aabb_dist2(p: V3, bmin: V3, bmax: V3) -> f64 {
        let mut d2 = 0.0;
        for k in 0..3 {
            let v = if p[k] < bmin[k] {
                bmin[k] - p[k]
            } else if p[k] > bmax[k] {
                p[k] - bmax[k]
            } else {
                0.0
            };
            d2 += v * v;
        }
        d2
    }

    /// Exact squared distance from `p` to triangle `(a, b, c)` via Voronoi regions
    /// (Ericson, *Real-Time Collision Detection*, 2004, §5.1.5).
    #[inline]
    fn point_tri_dist2(p: V3, a: V3, b: V3, c: V3) -> f64 {
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let ap = sub3(p, a);
        let d1 = dot3(ab, ap);
        let d2 = dot3(ac, ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return dot3(ap, ap);
        }

        let bp = sub3(p, b);
        let d3 = dot3(ab, bp);
        let d4 = dot3(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            return dot3(bp, bp);
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let denom = d1 - d3;
            let v = if denom.abs() > 1e-30 { d1 / denom } else { 0.0 };
            let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
            let d = sub3(p, q);
            return dot3(d, d);
        }

        let cp = sub3(p, c);
        let d5 = dot3(ab, cp);
        let d6 = dot3(ac, cp);
        if d6 >= 0.0 && d5 <= d6 {
            return dot3(cp, cp);
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let denom = d2 - d6;
            let w = if denom.abs() > 1e-30 { d2 / denom } else { 0.0 };
            let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
            let d = sub3(p, q);
            return dot3(d, d);
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let denom = (d4 - d3) + (d5 - d6);
            let w = if denom.abs() > 1e-30 {
                (d4 - d3) / denom
            } else {
                0.0
            };
            let bc = sub3(c, b);
            let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
            let d = sub3(p, q);
            return dot3(d, d);
        }

        let sum = va + vb + vc;
        let denom = if sum.abs() > 1e-30 { 1.0 / sum } else { 0.0 };
        let v = vb * denom;
        let w = vc * denom;
        let q = [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ];
        let d = sub3(p, q);
        dot3(d, d)
    }

    fn nearest_dist(&self, p: V3) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best_d2 = f64::INFINITY;
        let mut stack = [(0u32, Self::aabb_dist2(p, self.nodes[0].bmin, self.nodes[0].bmax)); 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (ni, nd2) = stack[sp];
            if nd2 >= best_d2 {
                continue;
            }
            let node = &self.nodes[ni as usize];
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for prim in &self.prims[s..e] {
                    let d2 = Self::point_tri_dist2(p, prim.a, prim.b, prim.c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let dl = Self::aabb_dist2(p, self.nodes[node.left as usize].bmin, self.nodes[node.left as usize].bmax);
                let dr = Self::aabb_dist2(p, self.nodes[node.right as usize].bmin, self.nodes[node.right as usize].bmax);
                // Push farther child first so nearer child is popped first.
                if dl <= dr {
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (node.right, dr);
                        sp += 1;
                    }
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (node.left, dl);
                        sp += 1;
                    }
                } else {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (node.left, dl);
                        sp += 1;
                    }
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (node.right, dr);
                        sp += 1;
                    }
                }
            }
        }
        best_d2.sqrt()
    }

    #[inline]
    fn ray_hits_aabb(orig: V3, inv_dir: V3, bmin: V3, bmax: V3) -> bool {
        let mut tmin = 0.0f64;
        let mut tmax = f64::INFINITY;
        for k in 0..3 {
            let t0 = (bmin[k] - orig[k]) * inv_dir[k];
            let t1 = (bmax[k] - orig[k]) * inv_dir[k];
            let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmax < tmin {
                return false;
            }
        }
        tmax >= 0.0
    }

    /// Counts ray-mesh intersections along `dir` (returns `(hits, grazing_or_edge_hit)`).
    fn ray_parity(&self, orig: V3, dir: V3) -> (usize, bool) {
        if self.nodes.is_empty() {
            return (0, false);
        }
        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        if Self::ray_hits_aabb(orig, inv_dir, self.nodes[0].bmin, self.nodes[0].bmax) {
            stack[0] = 0;
            sp = 1;
        }
        let mut hits = 0usize;
        let mut ambiguous = false;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for prim in &self.prims[s..e] {
                    // Möller–Trumbore ray-triangle intersection
                    let e1 = sub3(prim.b, prim.a);
                    let e2 = sub3(prim.c, prim.a);
                    let h = cross3(dir, e2);
                    let det = dot3(e1, h);
                    if det.abs() < 1e-14 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let s_vec = sub3(orig, prim.a);
                    let u = inv_det * dot3(s_vec, h);
                    if !(-1e-12..=1.0 + 1e-12).contains(&u) {
                        continue;
                    }
                    let q = cross3(s_vec, e1);
                    let v = inv_det * dot3(dir, q);
                    if v < -1e-12 || u + v > 1.0 + 1e-12 {
                        continue;
                    }
                    let t = inv_det * dot3(e2, q);
                    if t > 1e-12 {
                        if u < 1e-8 || v < 1e-8 || (1.0 - u - v) < 1e-8 {
                            ambiguous = true;
                        }
                        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                            hits += 1;
                        }
                    }
                }
            } else {
                let l = node.left;
                let r = node.right;
                if Self::ray_hits_aabb(orig, inv_dir, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax)
                    && sp < stack.len()
                {
                    stack[sp] = l;
                    sp += 1;
                }
                if Self::ray_hits_aabb(orig, inv_dir, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax)
                    && sp < stack.len()
                {
                    stack[sp] = r;
                    sp += 1;
                }
            }
        }
        (hits, ambiguous)
    }

    fn is_inside(&self, p: V3) -> bool {
        // Fast AABB rejection outside mesh bounds.
        if self.nodes.is_empty() {
            return false;
        }
        let root = &self.nodes[0];
        if p[0] < root.bmin[0]
            || p[0] > root.bmax[0]
            || p[1] < root.bmin[1]
            || p[1] > root.bmax[1]
            || p[2] < root.bmin[2]
            || p[2] > root.bmax[2]
        {
            return false;
        }
        // Perturbed non-axis-aligned primary ray avoiding mesh edge/vertex alignments.
        const R0: V3 = [0.9731, 0.1637, 0.1619];
        let (h0, amb) = self.ray_parity(p, R0);
        let in0 = (h0 & 1) == 1;
        if !amb {
            return in0;
        }
        // On a near-edge hit, resolve cleanly by 3-ray majority vote.
        const R1: V3 = [-0.5173, 0.8129, 0.2671];
        const R2: V3 = [0.2317, -0.4913, 0.8397];
        let (h1, _) = self.ray_parity(p, R1);
        let (h2, _) = self.ray_parity(p, R2);
        let votes = usize::from(in0) + usize::from((h1 & 1) == 1) + usize::from((h2 & 1) == 1);
        votes >= 2
    }

    fn signed_distance(&self, p: V3) -> f64 {
        let d = self.nearest_dist(p);
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if self.is_inside(p) { -d } else { d }
    }
}

/// Computes a BVH-accelerated exact signed distance grid [`SdfGrid3D`] (`phi < 0` inside,
/// `phi > 0` outside, `[m]`) from any closed triangle mesh `(verts, tris)` over `bbox = [min, max]`.
///
/// Uses a median-split AABB BVH with exact Voronoi closest-point triangle distance (Ericson 2004)
/// and perturbed non-axis-aligned BVH ray parity (`[0.9731, 0.1637, 0.1619]`, with 3-ray majority
/// vote fallback on near-edge hits). Parallelized across X slices via `rayon`.
pub fn mesh_to_sdf_grid_3d(
    verts: &[V3],
    tris: &[[u32; 3]],
    bbox: [V3; 2],
    nx: usize,
    ny: usize,
    nz: usize,
) -> SdfGrid3D {
    let nx = nx.max(3);
    let ny = ny.max(3);
    let nz = nz.max(3);
    let dx = (bbox[1][0] - bbox[0][0]) / (nx - 1) as f64;
    let dy = (bbox[1][1] - bbox[0][1]) / (ny - 1) as f64;
    let dz = (bbox[1][2] - bbox[0][2]) / (nz - 1) as f64;
    let total = nx * ny * nz;

    if verts.is_empty() || tris.is_empty() {
        return SdfGrid3D {
            bbox,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            phi: vec![f64::INFINITY; total],
        };
    }

    let bvh = MeshBvh::build(verts, tris);
    let stride_i = ny * nz;
    let mut phi = vec![0.0f64; total];

    let fill_slice = |i: usize, slice: &mut [f64]| {
        let x = bbox[0][0] + i as f64 * dx;
        for j in 0..ny {
            let y = bbox[0][1] + j as f64 * dy;
            let base = j * nz;
            for k in 0..nz {
                let z = bbox[0][2] + k as f64 * dz;
                slice[base + k] = bvh.signed_distance([x, y, z]);
            }
        }
    };

    if rayon::current_thread_index().is_none() && total >= 512 {
        use rayon::prelude::*;
        phi.par_chunks_exact_mut(stride_i)
            .enumerate()
            .for_each(|(i, slice)| fill_slice(i, slice));
    } else {
        for (i, slice) in phi.chunks_exact_mut(stride_i).enumerate() {
            fill_slice(i, slice);
        }
    }

    SdfGrid3D {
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

/// Samples a closed triangle mesh `(verts, tris)` into an [`Implicit3D::DensityGrid3D`] signed
/// distance field over `bbox = [min, max]` [m] at node resolution `res = [nx, ny, nz]`.
///
/// Stores `rho = -phi` with `iso = 0.0` so [`Implicit3D::eval`] returns `iso - rho(p) = phi(p)`
/// directly (`< 0` inside solid, `> 0` outside).
pub fn mesh_to_implicit_3d(
    verts: &[V3],
    tris: &[[u32; 3]],
    bbox: [V3; 2],
    res: [usize; 3],
) -> Implicit3D {
    let grid = mesh_to_sdf_grid_3d(
        verts,
        tris,
        bbox,
        res[0].max(3),
        res[1].max(3),
        res[2].max(3),
    );
    Implicit3D::DensityGrid3D {
        origin: grid.bbox[0],
        dx: grid.dx,
        dy: grid.dy,
        dz: grid.dz,
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        rho: grid.phi.into_iter().map(|v| -v).collect(),
        iso: 0.0,
    }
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

    let raw_name = if field_name.trim().is_empty() {
        "phi"
    } else {
        field_name.trim()
    };
    let name = xml_escape_attr(raw_name);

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
        let esc_ename = xml_escape_attr(ename);
        let _ = writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"{esc_ename}\" format=\"ascii\">"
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
    let raw_name = if field_name.trim().is_empty() {
        "phi"
    } else {
        field_name.trim()
    };
    let name = xml_escape_attr(raw_name);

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

    #[test]
    fn extrude_2d_with_hole_watertight_exact_volume_and_exporters() {
        // 0.10 x 0.06 m CCW outer plate with 0.04 x 0.02 m CW centered hole, extruded 0.02 m.
        let outer = Contour2D {
            points: vec![[0.0, 0.0], [0.10, 0.0], [0.10, 0.06], [0.0, 0.06]],
            closed: true,
        };
        let hole = Contour2D {
            points: vec![[0.03, 0.02], [0.03, 0.04], [0.07, 0.04], [0.07, 0.02]],
            closed: true,
        };
        let mesh = extrude_contours_2d_to_mesh(&[outer, hole], 0.0, 0.02);
        assert!(
            mesh.is_watertight_manifold(),
            "extruded plate with hole must be watertight manifold"
        );
        let expected_vol = (0.10 * 0.06 - 0.04 * 0.02) * 0.02;
        let vol = mesh.volume();
        assert!(
            (vol - expected_vol).abs() < 1e-12,
            "volume {vol} vs expected {expected_vol}"
        );

        // OPC-ZIP 3MF check (local header PK\x03\x04, EOCD PK\x05\x06, and omp_cad::import_3mf round-trip)
        let zip_3mf = export_3mf_zip_bytes(&mesh, ThreeMfUnit::Millimeter, "plate_with_hole");
        assert!(zip_3mf.starts_with(b"PK\x03\x04"), "3MF must start with ZIP local header");
        assert!(
            zip_3mf.windows(4).any(|w| w == b"PK\x05\x06"),
            "3MF must contain ZIP EOCD record"
        );
        assert!(
            zip_3mf.windows(19).any(|w| w == b"[Content_Types].xml"),
            "3MF must contain [Content_Types].xml"
        );
        assert!(
            zip_3mf.windows(16).any(|w| w == b"3D/3dmodel.model"),
            "3MF must contain 3D/3dmodel.model"
        );
        let reimported = omp_cad::import_3mf(&zip_3mf).expect("omp_cad::import_3mf should parse exported 3MF");
        assert_eq!(reimported.parts.len(), 1);

        // Wavefront OBJ check
        let obj = export_obj_3d(&mesh, "plate_with_hole");
        assert!(obj.contains("o plate_with_hole"));
        assert!(obj.contains("\nv "));
        assert!(obj.contains("\nvn "));
        assert!(obj.contains("\nf "));

        // Binary glTF 2.0 GLB check (magic "glTF" = 0x46546C67, version 2)
        let scalars: Vec<f32> = mesh.verts.iter().map(|v| v[0] as f32).collect();
        let glb = export_glb_3d(&mesh, [70, 140, 210, 255], Some(&scalars), "plate_with_hole");
        assert!(glb.len() > 28);
        assert_eq!(&glb[0..4], b"glTF");
        let glb_ver = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
        assert_eq!(glb_ver, 2);
    }

    #[test]
    fn taubin_pinned_rdp_fairing_and_bvh_mesh_to_sdf() {
        // Boundary-pinned Taubin smoothing must keep boundary vertices flat on bbox edges.
        let bbox = [[0.0, 0.0], [0.10, 0.05]];
        let mut rect = Contour2D {
            points: vec![
                [0.0, 0.0],
                [0.05, 0.0],
                [0.10, 0.0],
                [0.10, 0.025],
                [0.10, 0.05],
                [0.05, 0.05],
                [0.0, 0.05],
                [0.0, 0.025],
            ],
            closed: true,
        };
        smooth_contour_taubin_pinned(&mut rect, 5, 0.35, -0.36, bbox, 1e-4);
        assert!((rect.points[1][1] - 0.0).abs() < 1e-12);
        assert!((rect.points[3][0] - 0.10).abs() < 1e-12);

        // RDP simplification on dense circle preserves closed loop with >= 4 vertices.
        let n = 64;
        let circle = Contour2D {
            points: (0..n)
                .map(|i| {
                    let a = 2.0 * PI * (i as f64) / (n as f64);
                    [0.02 * a.cos(), 0.02 * a.sin()]
                })
                .collect(),
            closed: true,
        };
        let simp = simplify_contour_rdp(&circle, 5e-4);
        assert!(simp.closed);
        assert!(simp.points.len() >= 4 && simp.points.len() < n);

        // BVH mesh_to_sdf_grid_3d & mesh_to_implicit_3d accuracy on an axis-aligned box [0,0.04] x [0,0.04] x [0,0.04]
        let box_c = Contour2D {
            points: vec![[0.0, 0.0], [0.04, 0.0], [0.04, 0.04], [0.0, 0.04]],
            closed: true,
        };
        let mut box_mesh = extrude_contours_2d_to_mesh(&[box_c], 0.0, 0.04);
        assert!(box_mesh.is_watertight_manifold());

        // Taubin surface fairing on sharp box must lock all 90-deg crease vertices and preserve volume.
        let vol_before = box_mesh.volume();
        fair_surface_taubin(&mut box_mesh, 4, 0.35, -0.36, 0.5);
        assert!((box_mesh.volume() - vol_before).abs() < 1e-12);

        let sdf_bbox = [[-0.02, -0.02, -0.02], [0.06, 0.06, 0.06]];
        let grid = mesh_to_sdf_grid_3d(&box_mesh.verts, &box_mesh.tris, sdf_bbox, 9, 9, 9);
        // Center node (4, 4, 4) is at [0.02, 0.02, 0.02] -> exact distance to box face is -0.02 m.
        let phi_center = grid.phi[grid.idx(4, 4, 4)];
        assert!(
            (phi_center - (-0.02)).abs() < 1e-9,
            "box center SDF {phi_center} vs -0.02"
        );
        // Corner node (0, 0, 0) is at [-0.02, -0.02, -0.02] -> exact distance to [0,0,0] is sqrt(3)*0.02.
        let phi_corner = grid.phi[grid.idx(0, 0, 0)];
        let expected_corner = (3.0_f64).sqrt() * 0.02;
        assert!(
            (phi_corner - expected_corner).abs() < 1e-9,
            "box corner SDF {phi_corner} vs {expected_corner}"
        );

        let imp = mesh_to_implicit_3d(&box_mesh.verts, &box_mesh.tris, sdf_bbox, [9, 9, 9]);
        assert!((imp.eval([0.02, 0.02, 0.02]) - (-0.02)).abs() < 1e-9);
        assert!(imp.eval([0.05, 0.02, 0.02]) > 0.009);
    }

    #[test]
    fn extrude_concave_c_shape_multi_holes_and_micrometer_photonics() {
        // Concave C-shaped CCW outer loop with two reflex corners at (0.04, 0.03) and (0.04, 0.07)
        // plus three CW holes (including one in the spine whose +X ray passes past the reflex notch).
        let outer = Contour2D {
            points: vec![
                [0.00, 0.00],
                [0.10, 0.00],
                [0.10, 0.03],
                [0.04, 0.03],
                [0.04, 0.07],
                [0.10, 0.07],
                [0.10, 0.10],
                [0.00, 0.10],
            ],
            closed: true,
        };
        let hole_spine = Contour2D {
            points: vec![[0.01, 0.04], [0.01, 0.06], [0.03, 0.06], [0.03, 0.04]],
            closed: true,
        };
        let hole_lower = Contour2D {
            points: vec![[0.06, 0.01], [0.06, 0.02], [0.08, 0.02], [0.08, 0.01]],
            closed: true,
        };
        let hole_upper = Contour2D {
            points: vec![[0.05, 0.08], [0.05, 0.09], [0.08, 0.09], [0.08, 0.08]],
            closed: true,
        };
        let height = 0.015;
        let mesh = extrude_contours_2d_to_mesh(
            &[outer.clone(), hole_spine.clone(), hole_lower.clone(), hole_upper.clone()],
            0.0,
            height,
        );
        assert!(
            mesh.is_watertight_manifold(),
            "concave C-shape with multiple holes must extrude watertightly"
        );
        // Area of C = 0.10*0.10 - 0.06*0.04 = 0.0076; holes = 0.0004 + 0.0002 + 0.0003 = 0.0009
        let expected_vol = (outer.signed_area().abs()
            - hole_spine.signed_area().abs()
            - hole_lower.signed_area().abs()
            - hole_upper.signed_area().abs())
            * height;
        assert!(
            (mesh.volume() - expected_vol).abs() < 1e-12,
            "concave C-shape volume {} vs expected {}",
            mesh.volume(),
            expected_vol
        );

        // Micrometer-scale photonic waveguide (4 um x 2 um with 1 um x 0.8 um cutout, 0.22 um slab)
        let wg_outer = Contour2D {
            points: vec![[0.0, 0.0], [4e-6, 0.0], [4e-6, 2e-6], [0.0, 2e-6]],
            closed: true,
        };
        let wg_hole = Contour2D {
            points: vec![[1.5e-6, 0.6e-6], [1.5e-6, 1.4e-6], [2.5e-6, 1.4e-6], [2.5e-6, 0.6e-6]],
            closed: true,
        };
        let wg_mesh = extrude_contours_2d_to_mesh(&[wg_outer, wg_hole], 0.0, 0.22e-6);
        assert!(
            wg_mesh.is_watertight_manifold(),
            "micrometer-scale photonic waveguide must extrude watertightly"
        );
        let wg_expected = (4e-6 * 2e-6 - 1e-6 * 0.8e-6) * 0.22e-6;
        assert!(
            (wg_mesh.volume() - wg_expected).abs() / wg_expected < 1e-10,
            "waveguide volume {:e} vs {:e}",
            wg_mesh.volume(),
            wg_expected
        );

        // XML attribute escaping in 3MF & VTU
        let xml = export_3mf_model_xml(&mesh, "Bracket <A&B> \"1\"", ThreeMfUnit::Millimeter);
        assert!(xml.contains("name=\"Bracket &lt;A&amp;B&gt; &quot;1&quot;\""));
    }

    #[test]
    fn dual_contouring_preserves_sharp_box_corners_and_volume() {
        // Sharp axis-aligned box [-0.02, 0.02]^3 inside off-grid bbox so faces cross interior cells.
        let bx = Implicit3D::Box {
            center: [0.0, 0.0, 0.0],
            half_extents: [0.02, 0.02, 0.02],
        };
        let bbox = [[-0.033, -0.033, -0.033], [0.033, 0.033, 0.033]];
        let dc = extract_surface_3d_with_method(
            &bx,
            bbox,
            12,
            12,
            12,
            0.0,
            0,
            IsoExtractMethod::DualContouring,
        );
        assert!(dc.is_watertight_manifold(), "dual contouring box must be watertight");
        let expected_vol = 0.04_f64.powi(3);
        let dc_vol = dc.volume();
        assert!(
            (dc_vol - expected_vol).abs() / expected_vol < 0.015,
            "dual contouring box volume {dc_vol} vs exact {expected_vol}"
        );
        // Verify sharp corner placement near (0.02, 0.02, 0.02): closest vertex within 0.5 mm!
        let min_corner_dist = dc
            .verts
            .iter()
            .map(|v| {
                ((v[0] - 0.02).powi(2) + (v[1] - 0.02).powi(2) + (v[2] - 0.02).powi(2)).sqrt()
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_corner_dist < 5e-4,
            "dual contouring should place vertex tightly on sharp 90-deg corner (got dist={min_corner_dist:.5} m)"
        );
    }
}

//! Geometry of CFD objects: closed triangle meshes (3D) and polygons (2D) in object-local
//! coordinates [m], from primitives, NACA airfoils, a parametric propeller or STL files.

use std::f64::consts::PI;
pub use crate::math::{
    qconj, qmul, v3_add as add, v3_cross as cross, v3_dot as dot, v3_norm as norm, v3_scale as scale, v3_sub as sub,
};

pub type V3 = [f64; 3];
pub type Tri = [V3; 3];

pub fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l > 1e-300 { scale(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}

/// Rotates `v` by the unit quaternion `q`.
pub fn qrot(q: [f64; 4], v: V3) -> V3 {
    let u = [q[1], q[2], q[3]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[0])), cross(u, t))
}
/// Rotation by `angle` about the unit axis `a`.
pub fn qaxis(a: V3, angle: f64) -> [f64; 4] {
    let (s, c) = (0.5 * angle).sin_cos();
    let a = unit(a);
    [c, a[0] * s, a[1] * s, a[2] * s]
}
/// Shortest rotation taking +z to the unit vector `d`.
pub fn q_from_z(d: V3) -> [f64; 4] {
    let d = unit(d);
    let c = d[2];
    if c > 1.0 - 1e-12 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if c < -1.0 + 1e-12 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let ax = cross([0.0, 0.0, 1.0], d);
    qaxis(ax, c.clamp(-1.0, 1.0).acos())
}

/// Axis-aligned bounds of a mesh.
pub fn bounds(m: &[Tri]) -> (V3, V3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for t in m {
        for p in t {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    (lo, hi)
}

/// Surface area of a mesh.
pub fn area(m: &[Tri]) -> f64 {
    m.iter().map(|t| 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0])))).sum()
}

/// Projected (frontal) area of a mesh seen along the unit direction `d`: half the sum of the
/// projected triangle areas (a closed surface covers its silhouette twice).
pub fn frontal_area(m: &[Tri], d: V3) -> f64 {
    0.5 * m.iter().map(|t| (0.5 * dot(cross(sub(t[1], t[0]), sub(t[2], t[0])), d)).abs()).sum::<f64>()
}

fn quad(m: &mut Vec<Tri>, a: V3, b: V3, c: V3, d: V3) {
    m.push([a, b, c]);
    m.push([a, c, d]);
}

pub fn box_mesh(s: V3) -> Vec<Tri> {
    let h = scale(s, 0.5);
    let p = |i: usize| {
        [
            if i & 1 != 0 { h[0] } else { -h[0] },
            if i & 2 != 0 { h[1] } else { -h[1] },
            if i & 4 != 0 { h[2] } else { -h[2] },
        ]
    };
    let mut m = vec![];
    for f in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
        quad(&mut m, p(f[0]), p(f[1]), p(f[2]), p(f[3]));
    }
    m
}

/// Largest chord sagitta of a round outline on the lattice, in cells.
pub const SAGITTA_CELLS: f64 = 0.005;
/// Fewest segments of a round outline built for a lattice, and most for a circle or cylinder / for a sphere.
pub const ROUND_SEGMENTS_MIN: usize = 96;
pub const ROUND_SEGMENTS_MAX: usize = 4096;
pub const SPHERE_SEGMENTS_MAX: usize = 512;

/// Segments `n` of a regular polygon of radius `r` [m] whose chord sagitta `r·(1 − cos(π/n))` is at most
/// `SAGITTA_CELLS` cells of size `dx` [m], within `[ROUND_SEGMENTS_MIN, cap]`. A coarser polygon (48 segments)
/// scatters the drag of a cylinder by up to ±0.7 % with the resolution and the orientation of its facets once the
/// walls are interpolated; from 96 segments on the scatter is 0.02 %. For a sphere the segments are those around the
/// equator (`sphere_mesh` takes half of them as its `n`; it has about `n²` triangles at this count).
pub fn round_segments(r: f64, dx: f64, cap: usize) -> usize {
    let cap = cap.max(ROUND_SEGMENTS_MIN);
    if !(r > 0.0 && dx > 0.0) {
        return ROUND_SEGMENTS_MIN;
    }
    let x = (SAGITTA_CELLS * dx / r).min(1.0);
    let n = (PI / (1.0 - x).acos()).ceil();
    (n as usize).clamp(ROUND_SEGMENTS_MIN, cap)
}

/// Sphere of `n` rings between the poles and `2n` segments around the equator.
pub fn sphere_mesh(r: f64, n: usize) -> Vec<Tri> {
    let (nt, np) = (n.max(6), 2 * n.max(6));
    let pt = |i: usize, j: usize| {
        let th = PI * i as f64 / nt as f64;
        let ph = 2.0 * PI * j as f64 / np as f64;
        [r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]
    };
    let mut m = vec![];
    for i in 0..nt {
        for j in 0..np {
            let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
            if i > 0 {
                m.push([a, b, d]);
            }
            if i + 1 < nt {
                m.push([b, c, d]);
            }
        }
    }
    m
}

/// Closed prism of a polygon (x, y) extruded over z ∈ [−l/2, l/2].
pub fn extrude(poly: &[[f64; 2]], l: f64) -> Vec<Tri> {
    let n = poly.len();
    let (z0, z1) = (-0.5 * l, 0.5 * l);
    let c = poly.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n as f64, a[1] + p[1] / n as f64]);
    let mut m = vec![];
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        quad(&mut m, [a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]);
        // caps as fans from the centroid (star-shaped outlines: circles, airfoils, convex polygons)
        m.push([[c[0], c[1], z0], [b[0], b[1], z0], [a[0], a[1], z0]]);
        m.push([[c[0], c[1], z1], [a[0], a[1], z1], [b[0], b[1], z1]]);
    }
    m
}

pub fn circle(r: f64, n: usize) -> Vec<[f64; 2]> {
    (0..n.max(8))
        .map(|i| {
            let a = 2.0 * PI * i as f64 / n.max(8) as f64;
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

pub fn rect(w: f64, h: f64) -> Vec<[f64; 2]> {
    vec![[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h], [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]]
}

pub fn cylinder_mesh(r: f64, l: f64, n: usize) -> Vec<Tri> {
    extrude(&circle(r, n), l)
}

/// NACA 4-digit airfoil of chord `c`: closed outline (x along the chord from the leading edge
/// at −c/4, y thickness), `n` points per side, cosine spacing.
pub use crate::geom::naca4;

/// Propeller of `blades` blades about +z, thrusting +z when it turns about +z (`ccw`; else the
/// mirror image, thrusting +z when turning about −z). Blades start at the hub radius.
/// `t_min`: smallest section thickness [m]: a lattice only resolves solids of at least a cell or two, so thinner
/// sections are thickened (the camber line and the chord stay).
pub fn propeller(
    blades: usize,
    d: f64,
    hub: f64,
    c_root: f64,
    c_tip: f64,
    pitch: f64,
    tc: f64,
    ccw: bool,
    t_min: f64,
) -> Vec<Tri> {
    propeller_on_lattice(blades, d, hub, c_root, c_tip, pitch, tc, ccw, t_min, None)
}

/// `propeller` with the segments of the hub cylinder chosen for a lattice of cell size `dx` [m] (`round_segments`;
/// `None`: 32).
pub fn propeller_on_lattice(
    blades: usize,
    d: f64,
    hub: f64,
    c_root: f64,
    c_tip: f64,
    pitch: f64,
    tc: f64,
    ccw: bool,
    t_min: f64,
    dx: Option<f64>,
) -> Vec<Tri> {
    let d = d.max(1e-9);
    let rt = 0.5 * d;
    let rh = (0.5 * hub).clamp(0.02 * rt, 0.6 * rt);
    let c_root = c_root.max(1e-4 * d);
    let c_tip = c_tip.max(1e-4 * d);
    let tc = tc.clamp(0.04, 0.3);
    let nr = 16;
    let ns = 12;
    let mut m: Vec<Tri> = vec![];
    // Unit NACA 0010 section (chord 1, quarter chord at the origin; symmetric y is linear in thickness,
    // so scaling by t_eff / 0.10 produces the exact NACA 00xx outline for any continuous `tc`)
    let sec = naca4("0010", 1.0, ns).unwrap_or_else(|_| rect(1.0, 0.1));
    let loop_at = |r: f64, on_hub: bool| -> Vec<V3> {
        let s = ((r - rh) / (rt - rh)).clamp(0.0, 1.0);
        // linear taper, rounded tip
        let c = (c_root + (c_tip - c_root) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3);
        let beta = (pitch / (2.0 * PI * r.max(1e-9))).atan();
        // chord direction leading → trailing edge in the (y, z) plane: the section at +x moves
        // towards +y (rotation about +z); a trailing edge below the leading edge pushes air to −z
        let dc = [0.0, -beta.cos(), -beta.sin()];
        let dn = [0.0, -beta.sin(), beta.cos()];
        let thick_scale = (tc * c).max(t_min) / 0.10;
        sec.iter()
            .map(|p| {
                let mut pt = add([r, 0.0, 0.0], add(scale(dc, c * p[0]), scale(dn, p[1] * thick_scale)));
                if on_hub {
                    // seat the root section flush against the cylindrical hub surface x² + y² = rh²
                    let yc = pt[1].clamp(-0.92 * rh, 0.92 * rh);
                    pt[0] = (rh * rh - yc * yc).max(0.0).sqrt();
                }
                pt
            })
            .collect()
    };
    // sections clustered towards the tip (where the chord rounds off)
    let radii: Vec<f64> = (0..=nr).map(|i| rh + (rt - rh) * (0.5 * PI * i as f64 / nr as f64).sin()).collect();
    let loops: Vec<Vec<V3>> = radii.iter().enumerate().map(|(i, r)| loop_at(*r, i == 0)).collect();
    let mut blade: Vec<Tri> = vec![];
    let k = loops[0].len();
    for w in loops.windows(2) {
        for i in 0..k {
            let j = (i + 1) % k;
            // outward-facing winding (consistent with cylinder_mesh hub)
            blade.push([w[0][i], w[1][j], w[0][j]]);
            blade.push([w[0][i], w[1][i], w[1][j]]);
        }
    }
    for (l, tip) in [(&loops[0], false), (&loops[nr], true)] {
        let c = l.iter().fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / k as f64)));
        for i in 0..k {
            let j = (i + 1) % k;
            blade.push(if tip { [c, l[j], l[i]] } else { [c, l[i], l[j]] });
        }
    }
    for b in 0..blades.max(1) {
        let q = qaxis([0.0, 0.0, 1.0], 2.0 * PI * b as f64 / blades.max(1) as f64);
        m.extend(blade.iter().map(|t| [qrot(q, t[0]), qrot(q, t[1]), qrot(q, t[2])]));
    }
    // hub: a cylinder spanning the root section's axial extent
    let beta_root = (pitch / (2.0 * PI * rh)).atan();
    let hz = (1.55 * c_root * beta_root.sin().abs() + (tc * c_root).max(t_min) * beta_root.cos())
        .max(0.5 * rh)
        .max(0.35 * c_root);
    m.extend(cylinder_mesh(rh, hz, dx.map_or(32, |dx| round_segments(rh, dx, ROUND_SEGMENTS_MAX))));
    if !ccw {
        m = m
            .into_iter()
            .map(|t| [[t[0][0], -t[0][1], t[0][2]], [t[2][0], -t[2][1], t[2][2]], [t[1][0], -t[1][1], t[1][2]]])
            .collect();
    }
    m
}

/// Triangles of an STL file (binary or ASCII) scaled by `s`.
pub fn read_stl(path: &str, s: f64) -> Result<Vec<Tri>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let ascii = data.starts_with(b"solid")
        && std::str::from_utf8(&data[..data.len().min(4096)]).map(|t| t.contains("facet")).unwrap_or(false);
    let mut m = vec![];
    if ascii {
        let text = String::from_utf8_lossy(&data);
        let mut cur: Vec<V3> = vec![];
        for line in text.lines() {
            let l = line.trim();
            if let Some(rest) = l.strip_prefix("vertex") {
                let v: Vec<f64> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                if v.len() == 3 {
                    cur.push([v[0] * s, v[1] * s, v[2] * s]);
                }
                if cur.len() == 3 {
                    m.push([cur[0], cur[1], cur[2]]);
                    cur.clear();
                }
            }
        }
    } else {
        if data.len() < 84 {
            return Err(format!("{path}: not an STL file"));
        }
        let n = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
        if data.len() < 84 + 50 * n {
            return Err(format!("{path}: truncated binary STL ({n} triangles announced)"));
        }
        let f = |o: usize| f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as f64 * s;
        for i in 0..n {
            let o = 84 + 50 * i + 12;
            let v = |k: usize| [f(o + 12 * k), f(o + 12 * k + 4), f(o + 12 * k + 8)];
            m.push([v(0), v(1), v(2)]);
        }
    }
    if m.is_empty() {
        return Err(format!("{path}: no triangles"));
    }
    Ok(m)
}

/// Polygon from text "x y; x y; …".
pub fn parse_poly(t: &str) -> Result<Vec<[f64; 2]>, String> {
    let mut v = vec![];
    for part in t.split([';', '\n']) {
        let n: Vec<f64> = part
            .split([' ', ',', '\t'])
            .filter(|x| !x.trim().is_empty())
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        match n.len() {
            0 => {}
            2 => v.push([n[0], n[1]]),
            _ => return Err(format!("polygon point '{}' needs two numbers", part.trim())),
        }
    }
    if v.len() < 3 {
        return Err("a polygon needs at least three points".into());
    }
    Ok(v)
}

/// Convex hull (counter-clockwise) of points in the plane.
pub fn convex_hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cr = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> =
            if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for q in it {
            while h.len() >= start + 2 && cr(h[h.len() - 2], h[h.len() - 1], *q) <= 0.0 {
                h.pop();
            }
            h.push(*q);
        }
        h.pop();
    }
    h
}

/// Area and perimeter of a polygon.
pub fn poly_area_perimeter(p: &[[f64; 2]]) -> (f64, f64) {
    let n = p.len();
    let (mut a, mut l) = (0.0, 0.0);
    for i in 0..n {
        let (u, v) = (p[i], p[(i + 1) % n]);
        a += u[0] * v[1] - v[0] * u[1];
        l += ((v[0] - u[0]).powi(2) + (v[1] - u[1]).powi(2)).sqrt();
    }
    (0.5 * a.abs(), l)
}

/// Volume and volume centroid of a closed triangle mesh (consistently oriented, either way).
pub fn volume_centroid(m: &[Tri]) -> (f64, V3) {
    // tetrahedra from a point of the mesh (round-off of meshes far from the origin)
    let o = m.first().map(|t| t[0]).unwrap_or([0.0; 3]);
    let (mut v, mut c) = (0.0, [0.0; 3]);
    for t in m {
        let (a, b, d) = (sub(t[0], o), sub(t[1], o), sub(t[2], o));
        let dv = dot(a, cross(b, d)) / 6.0;
        v += dv;
        c = add(c, scale(add(add(a, b), d), 0.25 * dv));
    }
    if v.abs() <= 1e-300 {
        return (0.0, [0.0; 3]);
    }
    (v.abs(), add(o, scale(c, 1.0 / v)))
}

/// Area and area centroid of a simple polygon (either orientation).
pub fn poly_area_centroid(p: &[[f64; 2]]) -> (f64, [f64; 2]) {
    let n = p.len();
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (u, v) = (p[i], p[(i + 1) % n]);
        let w = u[0] * v[1] - v[0] * u[1];
        a += 0.5 * w;
        cx += (u[0] + v[0]) * w / 6.0;
        cy += (u[1] + v[1]) * w / 6.0;
    }
    if a.abs() <= 1e-300 {
        return (0.0, [0.0; 2]);
    }
    (a.abs(), [cx / a, cy / a])
}

/// Width of a polygon seen along the unit direction (dx, dy): its extent perpendicular to it.
pub fn poly_width(p: &[[f64; 2]], d: [f64; 2]) -> f64 {
    let n = [-d[1], d[0]];
    let s: Vec<f64> = p.iter().map(|q| q[0] * n[0] + q[1] * n[1]).collect();
    s.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - s.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_segments_follow_the_sagitta() {
        // 24 cells per diameter: R = 12 dx, sagitta limit 0.005 dx
        let n = round_segments(12.0, 1.0, ROUND_SEGMENTS_MAX);
        assert!(12.0 * (1.0 - (PI / n as f64).cos()) <= SAGITTA_CELLS + 1e-12);
        assert!(12.0 * (1.0 - (PI / (n - 1) as f64).cos()) > SAGITTA_CELLS);
        assert!(n >= 109 && n <= 110, "{n}");
        // coarse cylinders keep the floor, huge ones the cap
        assert_eq!(round_segments(2.0, 1.0, ROUND_SEGMENTS_MAX), ROUND_SEGMENTS_MIN);
        assert_eq!(round_segments(1e6, 1.0, SPHERE_SEGMENTS_MAX), SPHERE_SEGMENTS_MAX);
        assert_eq!(round_segments(0.0, 1.0, ROUND_SEGMENTS_MAX), ROUND_SEGMENTS_MIN);
    }
    #[test]
    fn closed_meshes() {
        let b = box_mesh([1.0, 2.0, 3.0]);
        assert!((area(&b) - 22.0).abs() < 1e-9);
        assert!((frontal_area(&b, [1.0, 0.0, 0.0]) - 6.0).abs() < 1e-9);
        let p = propeller(2, 0.25, 0.03, 0.025, 0.012, 0.11, 0.1, true, 0.0);
        let (lo, hi) = bounds(&p);
        assert!(hi[0] > 0.12 && lo[0] < -0.12);
        let h = convex_hull(vec![[0.0, 0.0], [1.0, 0.0], [0.5, 0.2], [1.0, 1.0], [0.0, 1.0]]);
        assert_eq!(h.len(), 4);
    }
}

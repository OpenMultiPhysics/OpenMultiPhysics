//! Kinematic (fishnet) draping of woven / non-crimp fabrics on a triangulated surface.
//!
//! Pin-jointed net model (Mack & Taylor 1956, "The fitting of woven cloth to surfaces", J. Text. Inst.
//! 47; Van Der Weeën 1991, "Algorithms for draping fabrics on doubly-curved surfaces", IJNME 31,
//! 1415–1426): inextensible warp and weft threads of cell length d, free to shear at the crossings.
//! 1. Seed point P(0,0) and draping direction; the two generators (warp along ±i, weft along ±j) are
//!    marched as "straightest" lines: P(k+1) is the point of the surface at chord distance d from P(k)
//!    closest to the continuation P(k) + (P(k) − P(k−1)) (geodesics on smooth surfaces).
//! 2. Each remaining node P(i,j) is the point of the surface at distance d from both P(i−1,j) and
//!    P(i,j−1), on the far side of P(i−1,j−1) (intersection of two spheres with the surface), solved by
//!    Newton iterations in the tangent plane with closest-point projection.
//! 3. Shear angle γ = 90° − angle(warp, weft) at the nodes; draped fibre angles per structural element
//!    relative to a reference (rosette) direction; the ply thickness grows as t / cos γ (constant fabric
//!    volume).
//!
//! Continuum reference on a sphere: a Chebyshev net with thread arc lengths (u, v) satisfies
//! ω_uv = −K sin ω (Chebyshev 1878; Servant 1902). With generators along two orthogonal great circles
//! (ω = 90° on them by symmetry) the shear γ = 90° − ω depends only on s = K u v and solves
//! (s f′)′ = cos f, f(0) = 0, f′(0) = 1 ([`sphere_fishnet_shear`]).

use crate::comp::{AbdMatrix, LaminateLayup, compute_abd};
use std::collections::HashMap;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / norm(a).max(1e-300))
}

/// Closest point of triangle (a, b, c) to p (Ericson 2005, "Real-Time Collision Detection", §5.1.5).
fn closest_on_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, scale(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let den = 1.0 / (va + vb + vc);
    add(a, add(scale(ab, vb * den), scale(ac, vc * den)))
}

/// Triangulated surface with a uniform-grid acceleration structure for closest-point queries.
#[derive(Clone, Debug)]
pub struct TriSurface {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[usize; 3]>,
    lo: [f64; 3],
    cell: f64,
    dims: [usize; 3],
    grid: HashMap<(usize, usize, usize), Vec<usize>>,
}

impl TriSurface {
    pub fn new(verts: Vec<[f64; 3]>, tris: Vec<[usize; 3]>) -> TriSurface {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for v in &verts {
            for r in 0..3 {
                lo[r] = lo[r].min(v[r]);
                hi[r] = hi[r].max(v[r]);
            }
        }
        let mut el = 0.0f64;
        for t in &tris {
            el += norm(sub(verts[t[1]], verts[t[0]]));
        }
        let cell = (2.0 * el / tris.len().max(1) as f64).max(1e-12);
        let dims = [0, 1, 2].map(|r| (((hi[r] - lo[r]) / cell).floor() as usize) + 1);
        let mut grid: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            let mut a = [f64::MAX; 3];
            let mut b = [f64::MIN; 3];
            for &v in t {
                for r in 0..3 {
                    a[r] = a[r].min(verts[v][r]);
                    b[r] = b[r].max(verts[v][r]);
                }
            }
            let i0 = [0, 1, 2].map(|r| ((a[r] - lo[r]) / cell).floor().max(0.0) as usize);
            let i1 = [0, 1, 2].map(|r| (((b[r] - lo[r]) / cell).floor().max(0.0) as usize).min(dims[r] - 1));
            for x in i0[0]..=i1[0] {
                for y in i0[1]..=i1[1] {
                    for z in i0[2]..=i1[2] {
                        grid.entry((x, y, z)).or_default().push(ti);
                    }
                }
            }
        }
        TriSurface { verts, tris, lo, cell, dims, grid }
    }

    /// Upper hemisphere z ≥ 0 of radius r (pole at (0, 0, r)), `n_lat` rings, `n_lon` points per ring.
    pub fn hemisphere(r: f64, n_lat: usize, n_lon: usize) -> TriSurface {
        let mut verts = vec![[0.0, 0.0, r]];
        for k in 1..=n_lat {
            let th = std::f64::consts::FRAC_PI_2 * k as f64 / n_lat as f64;
            for l in 0..n_lon {
                let ph = 2.0 * std::f64::consts::PI * l as f64 / n_lon as f64;
                verts.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
            }
        }
        let id = |k: usize, l: usize| 1 + (k - 1) * n_lon + (l % n_lon);
        let mut tris = Vec::new();
        for l in 0..n_lon {
            tris.push([0, id(1, l), id(1, l + 1)]);
        }
        for k in 1..n_lat {
            for l in 0..n_lon {
                tris.push([id(k, l), id(k + 1, l), id(k + 1, l + 1)]);
                tris.push([id(k, l), id(k + 1, l + 1), id(k, l + 1)]);
            }
        }
        TriSurface::new(verts, tris)
    }

    /// Unit normal of triangle `t` (right-hand rule on its vertex order).
    pub fn tri_normal(&self, t: usize) -> [f64; 3] {
        let [a, b, c] = self.tris[t];
        unit(cross(sub(self.verts[b], self.verts[a]), sub(self.verts[c], self.verts[a])))
    }

    /// Centroid of triangle `t`.
    pub fn centroid(&self, t: usize) -> [f64; 3] {
        let [a, b, c] = self.tris[t];
        scale(add(add(self.verts[a], self.verts[b]), self.verts[c]), 1.0 / 3.0)
    }

    /// Closest surface point to `p`: (point, triangle, distance).
    pub fn closest(&self, p: [f64; 3]) -> ([f64; 3], usize, f64) {
        let ci =
            [0, 1, 2].map(|r| ((((p[r] - self.lo[r]) / self.cell).floor()).max(0.0) as usize).min(self.dims[r] - 1));
        let mut best = ([0.0f64; 3], usize::MAX, f64::MAX);
        let maxr = self.dims.iter().copied().max().unwrap_or(1);
        for ring in 0..=maxr {
            let r = ring as i64;
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        let (x, y, z) = (ci[0] as i64 + dx, ci[1] as i64 + dy, ci[2] as i64 + dz);
                        if x < 0 || y < 0 || z < 0 {
                            continue;
                        }
                        if let Some(list) = self.grid.get(&(x as usize, y as usize, z as usize)) {
                            for &t in list {
                                let [a, b, c] = self.tris[t];
                                let q = closest_on_triangle(p, self.verts[a], self.verts[b], self.verts[c]);
                                let d = norm(sub(p, q));
                                if d < best.2 {
                                    best = (q, t, d);
                                }
                            }
                        }
                    }
                }
            }
            if best.1 != usize::MAX && best.2 <= ring as f64 * self.cell {
                break;
            }
        }
        best
    }
}

/// Draping input.
#[derive(Clone, Copy, Debug)]
pub struct DrapeOptions {
    /// seed point (projected onto the surface)
    pub seed: [f64; 3],
    /// draping (warp) direction at the seed (projected onto the tangent plane)
    pub warp_dir: [f64; 3],
    /// fibre (cell) length d of the net (m)
    pub cell: f64,
    /// maximum number of cells from the seed along each generator
    pub max_cells: usize,
}

/// Draped net: nodes on the (2n + 1)² grid, index (i + n, j + n), `None` where the fabric left the
/// surface.
#[derive(Clone, Debug)]
pub struct DrapeNet {
    pub n: usize,
    pub cell: f64,
    pub nodes: Vec<Option<[f64; 3]>>,
}

impl DrapeNet {
    fn idx(&self, i: i64, j: i64) -> Option<usize> {
        let n = self.n as i64;
        (i.abs() <= n && j.abs() <= n).then(|| ((i + n) as usize) * (2 * self.n + 1) + (j + n) as usize)
    }

    /// Node (i, j) relative to the seed.
    pub fn node(&self, i: i64, j: i64) -> Option<[f64; 3]> {
        self.idx(i, j).and_then(|k| self.nodes[k])
    }

    /// Warp (+i) and weft (+j) thread tangents at node (i, j) (central differences where possible).
    pub fn tangents(&self, i: i64, j: i64) -> Option<([f64; 3], [f64; 3])> {
        let p = self.node(i, j)?;
        let diff = |a: Option<[f64; 3]>, b: Option<[f64; 3]>| -> Option<[f64; 3]> {
            match (a, b) {
                (Some(a), Some(b)) => Some(sub(a, b)),
                (Some(a), None) => Some(sub(a, p)),
                (None, Some(b)) => Some(sub(p, b)),
                (None, None) => None,
            }
        };
        let w = diff(self.node(i + 1, j), self.node(i - 1, j))?;
        let f = diff(self.node(i, j + 1), self.node(i, j - 1))?;
        Some((unit(w), unit(f)))
    }

    /// Shear angle γ = 90° − angle(warp, weft) at node (i, j), in radians.
    pub fn shear(&self, i: i64, j: i64) -> Option<f64> {
        let (w, f) = self.tangents(i, j)?;
        Some(std::f64::consts::FRAC_PI_2 - dot(w, f).clamp(-1.0, 1.0).acos())
    }

    /// Number of draped nodes.
    pub fn n_draped(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }
}

/// Point at chord distance `d` from `from`, on the surface, closest to the guess `g`.
fn step_on_surface(s: &TriSurface, from: [f64; 3], guess: [f64; 3], d: f64) -> Option<[f64; 3]> {
    let mut x = guess;
    for _ in 0..100 {
        let (q, _, _) = s.closest(x);
        let r = sub(q, from);
        let l = norm(r);
        if l < 1e-14 * d {
            return None;
        }
        let xn = add(from, scale(r, d / l));
        let dx = norm(sub(xn, x));
        x = xn;
        if dx < 1e-12 * d {
            let (q, _, dist) = s.closest(x);
            return (dist < 1e-6 * d && (norm(sub(q, from)) - d).abs() < 1e-6 * d).then_some(q);
        }
    }
    None
}

/// Point of the surface at distance `d` from `a` and from `b`, on the far side of `c`.
fn cell_node(s: &TriSurface, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: f64) -> Option<[f64; 3]> {
    let mut x = sub(add(a, b), c);
    for _ in 0..60 {
        let (q, t, _) = s.closest(x);
        x = q;
        let n = s.tri_normal(t);
        let t1 = unit(if n[0].abs() < 0.9 { cross(n, [1.0, 0.0, 0.0]) } else { cross(n, [0.0, 1.0, 0.0]) });
        let t2 = cross(n, t1);
        let (pa, pb) = (sub(x, a), sub(x, b));
        let r = [dot(pa, pa) - d * d, dot(pb, pb) - d * d];
        let j = [[2.0 * dot(pa, t1), 2.0 * dot(pa, t2)], [2.0 * dot(pb, t1), 2.0 * dot(pb, t2)]];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() < 1e-30 * d * d {
            return None;
        }
        let al = (-r[0] * j[1][1] + r[1] * j[0][1]) / det;
        let be = (-r[1] * j[0][0] + r[0] * j[1][0]) / det;
        let step = add(scale(t1, al), scale(t2, be));
        x = add(x, step);
        if norm(step) < 1e-12 * d && r[0].abs().max(r[1].abs()) < 1e-10 * d * d {
            break;
        }
    }
    let (q, _, dist) = s.closest(x);
    let ok = dist < 1e-6 * d
        && (norm(sub(q, a)) - d).abs() < 1e-6 * d
        && (norm(sub(q, b)) - d).abs() < 1e-6 * d
        && dot(sub(q, c), sub(add(a, b), scale(c, 2.0))) > 0.0;
    ok.then_some(q)
}

/// Drapes a pin-jointed net from the seed (see module docs).
pub fn drape(s: &TriSurface, opt: &DrapeOptions) -> Result<DrapeNet, String> {
    let n = opt.max_cells.max(1);
    let d = opt.cell;
    let mut net = DrapeNet { n, cell: d, nodes: vec![None; (2 * n + 1) * (2 * n + 1)] };
    let (p0, t0, _) = s.closest(opt.seed);
    let nrm = s.tri_normal(t0);
    let g = sub(opt.warp_dir, scale(nrm, dot(opt.warp_dir, nrm)));
    if norm(g) < 1e-12 {
        return Err("draping direction is normal to the surface at the seed".into());
    }
    let gw = unit(g);
    let gf = unit(cross(nrm, gw));
    let set = |net: &mut DrapeNet, i: i64, j: i64, p: Option<[f64; 3]>| {
        if let Some(k) = net.idx(i, j) {
            net.nodes[k] = p;
        }
    };
    set(&mut net, 0, 0, Some(p0));
    // generators
    for (di, dj, dir) in [(1i64, 0i64, gw), (-1, 0, scale(gw, -1.0)), (0, 1, gf), (0, -1, scale(gf, -1.0))] {
        let mut prev = p0;
        let mut cur = match step_on_surface(s, p0, add(p0, scale(dir, d)), d) {
            Some(p) => p,
            None => continue,
        };
        set(&mut net, di, dj, Some(cur));
        for k in 2..=n as i64 {
            let guess = sub(scale(cur, 2.0), prev);
            match step_on_surface(s, cur, guess, d) {
                Some(p) => {
                    prev = cur;
                    cur = p;
                    set(&mut net, di * k, dj * k, Some(cur));
                }
                None => break,
            }
        }
    }
    // quadrants
    for (si, sj) in [(1i64, 1i64), (-1, 1), (-1, -1), (1, -1)] {
        for a in 1..=n as i64 {
            for b in 1..=n as i64 {
                let (i, j) = (si * a, sj * b);
                let pa = net.node(i - si, j);
                let pb = net.node(i, j - sj);
                let pc = net.node(i - si, j - sj);
                let p = match (pa, pb, pc) {
                    (Some(pa), Some(pb), Some(pc)) => cell_node(s, pa, pb, pc, d),
                    _ => None,
                };
                set(&mut net, i, j, p);
            }
        }
    }
    Ok(net)
}

/// Draped fibre data of one structural element.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrapedElement {
    /// warp direction angle from the reference direction about the element normal (deg)
    pub warp_angle_deg: f64,
    /// weft direction angle (deg)
    pub weft_angle_deg: f64,
    /// shear angle γ (deg)
    pub shear_deg: f64,
    /// ply thickness factor 1 / cos γ
    pub thickness_factor: f64,
    /// false if no draped node was found near the element
    pub draped: bool,
}

/// Fibre angles per triangle of `s` from the nearest draped net node; `reference` is projected onto
/// each triangle plane as its local 0° direction (rosette).
pub fn map_to_elements(net: &DrapeNet, s: &TriSurface, reference: [f64; 3]) -> Vec<DrapedElement> {
    let n = net.n as i64;
    let mut pts: Vec<(i64, i64, [f64; 3])> = Vec::new();
    for i in -n..=n {
        for j in -n..=n {
            if let Some(p) = net.node(i, j) {
                pts.push((i, j, p));
            }
        }
    }
    (0..s.tris.len())
        .map(|t| {
            let c = s.centroid(t);
            let nrm = s.tri_normal(t);
            let best = pts
                .iter()
                .min_by(|a, b| norm(sub(a.2, c)).partial_cmp(&norm(sub(b.2, c))).unwrap_or(std::cmp::Ordering::Equal));
            let Some(&(i, j, p)) = best else { return DrapedElement::default() };
            if norm(sub(p, c)) > 1.5 * net.cell {
                return DrapedElement::default();
            }
            let Some((w, f)) = net.tangents(i, j) else { return DrapedElement::default() };
            let proj = |v: [f64; 3]| unit(sub(v, scale(nrm, dot(v, nrm))));
            let (r, w, f) = (proj(reference), proj(w), proj(f));
            let ang = |v: [f64; 3]| dot(cross(r, v), nrm).atan2(dot(r, v)).to_degrees();
            let gam = std::f64::consts::FRAC_PI_2 - dot(w, f).clamp(-1.0, 1.0).acos();
            DrapedElement {
                warp_angle_deg: ang(w),
                weft_angle_deg: ang(f),
                shear_deg: gam.to_degrees(),
                thickness_factor: 1.0 / gam.cos(),
                draped: true,
            }
        })
        .collect()
}

/// Layup of one element after draping: a nominal ply angle θ (deg, from the warp direction, in
/// [−90°, 90°]) maps to warp + θ Δ/90° with Δ = weft − warp (= ±(90° − |γ|)), so 0° plies follow the
/// warp and 90° plies the weft threads, and with `thickness_correction` the ply thickness becomes
/// t / cos γ.
pub fn draped_layup(layup: &LaminateLayup, el: &DrapedElement, thickness_correction: bool) -> LaminateLayup {
    let mut out = layup.clone();
    let mut delta = el.weft_angle_deg - el.warp_angle_deg;
    while delta > 180.0 {
        delta -= 360.0;
    }
    while delta <= -180.0 {
        delta += 360.0;
    }
    for l in out.layers.iter_mut() {
        l.angle_deg = el.warp_angle_deg + l.angle_deg * delta / 90.0;
        if thickness_correction {
            l.thickness *= el.thickness_factor;
        }
    }
    out
}

/// CLT ABD matrix of the draped layup of one element (`crate::comp::compute_abd`).
pub fn draped_abd(layup: &LaminateLayup, el: &DrapedElement, thickness_correction: bool) -> Result<AbdMatrix, String> {
    compute_abd(&draped_layup(layup, el, thickness_correction))
}

/// Continuum shear angle f(s) (rad) of a fishnet on a sphere at s = K u v (u, v thread arc lengths
/// from the seed, K = 1/R²): (s f′)′ = cos f, f(0) = 0, f′(0) = 1, integrated with RK4 from the series
/// start f = s − s³/18.
pub fn sphere_fishnet_shear(s: f64) -> f64 {
    if s <= 1e-4 {
        return s - s * s * s / 18.0;
    }
    let s0 = 1e-4f64;
    let mut f = s0 - s0 * s0 * s0 / 18.0;
    let mut g = s0 - s0 * s0 * s0 / 6.0; // g = s f′
    let n = 4000usize;
    let h = (s - s0) / n as f64;
    let rhs = |x: f64, f: f64, g: f64| (g / x, f.cos());
    let mut x = s0;
    for _ in 0..n {
        let (a1, b1) = rhs(x, f, g);
        let (a2, b2) = rhs(x + 0.5 * h, f + 0.5 * h * a1, g + 0.5 * h * b1);
        let (a3, b3) = rhs(x + 0.5 * h, f + 0.5 * h * a2, g + 0.5 * h * b2);
        let (a4, b4) = rhs(x + h, f + h * a3, g + h * b3);
        f += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        g += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        x += h;
    }
    f
}

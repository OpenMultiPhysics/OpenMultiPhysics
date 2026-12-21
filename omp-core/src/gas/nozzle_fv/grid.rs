//! Body-fitted grid of the multi-dimensional nozzle solver, generated from the wall contour r(x).
//!
//! Axial stations x_i (clustered towards the throat, spacing ∝ r(x)^½) and rings η_j R(x_i) (η uniform
//! from the axis to the wall). Axisymmetric (wedge): one cell per ring over a thin wedge of angle Δθ whose
//! two side faces carry only the pressure (the p/r source of the axisymmetric equations, exactly
//! balanced). 3D: a core cell on the axis (a polygonal prism) and rings of cells whose count doubles
//! outwards up to `ntheta`, so that the cells near the axis are not slivers (they would limit the time
//! step); a coarse cell then has two faces towards the finer ring. The radii of every circle are scaled
//! so that its polygon encloses the true circle area π r².
//!
//! An optional external region continues the grid downstream of the exit plane: the nozzle rings carry on at
//! the exit radius, and further rings reach out to the far-field radius. The exit-plane annulus outside the
//! exit radius is the engine base (a slip wall), the outer cylinder and the downstream end are far field.
//!
//! Cells are numbered slab by slab (station i), ring by ring (j), then by sector (k): cell(i, j, k) =
//! slab_off[i] + ring_off[j] + k (nozzle slabs have nj rings, external slabs nj + nj_ext). Faces are planar or bilinear polygons; the area vector is ½ Σ p_k × p_{k+1}
//! (exact for any closed vertex loop, so every cell is closed: Σ_f A_f = 0) and the cell volume and
//! centroid come from the tetrahedra between a cell point and the face fans.

use crate::gas::nozzle::Contour;
use std::f64::consts::PI;

/// Boundary condition of a boundary face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bc {
    /// subsonic inflow from the chamber (stagnation state)
    Inlet,
    /// inviscid slip wall
    Wall,
    /// exit plane: supersonic extrapolation, subsonic back pressure, backflow from the ambient
    Outlet,
    /// side face of the axisymmetric wedge (pressure only)
    Wedge,
    /// the annulus of the exit plane outside the exit radius (the engine base: a slip wall of the hardware)
    Base,
    /// far field of the external region: the ambient state with its flow velocity
    Far,
}

/// External region downstream of the exit plane: a cylinder of the given length and radius [m] with `nx`
/// axial cells and `nr` rings outside the exit radius (the nozzle rings continue inside it).
#[derive(Clone, Copy, Debug)]
pub struct Ext {
    pub nx: usize,
    pub nr: usize,
    pub len: f64,
    pub rad: f64,
}

pub type V3 = [f64; 3];

#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Polygon face: area vector (½ Σ (p_k − c) × (p_{k+1} − c), c the vertex mean), fan center and
/// area-weighted centroid.
struct Poly {
    a: V3,
    c0: V3,
    cen: V3,
    pts: Vec<V3>,
}

fn poly(pts: Vec<V3>) -> Poly {
    let n = pts.len() as f64;
    let c0 = scale(pts.iter().fold([0.0; 3], |s, p| add(s, *p)), 1.0 / n);
    let mut a = [0.0; 3];
    let mut cw = [0.0; 3];
    let mut wsum = 0.0;
    for k in 0..pts.len() {
        let (p, q) = (pts[k], pts[(k + 1) % pts.len()]);
        let t = scale(cross(sub(p, c0), sub(q, c0)), 0.5);
        a = add(a, t);
        let w = norm(t);
        cw = add(cw, scale(add(add(c0, p), q), w / 3.0));
        wsum += w;
    }
    let cen = if wsum > 0.0 { scale(cw, 1.0 / wsum) } else { c0 };
    Poly { a, c0, cen, pts }
}

impl Poly {
    /// Reverses the orientation when the area vector points against `dir`.
    fn orient(mut self, dir: V3) -> Poly {
        if dot(self.a, dir) < 0.0 {
            self.pts.reverse();
            self.a = scale(self.a, -1.0);
        }
        self
    }
    /// Signed volume and first moment of the tetrahedra (p0, c0, p_k, p_{k+1}) of the face fan
    /// (positive for a face oriented away from p0).
    fn tets(&self, p0: V3) -> (f64, V3) {
        let (mut v, mut m) = (0.0, [0.0; 3]);
        for k in 0..self.pts.len() {
            let (p, q) = (self.pts[k], self.pts[(k + 1) % self.pts.len()]);
            let vt = dot(sub(self.c0, p0), cross(sub(p, p0), sub(q, p0))) / 6.0;
            v += vt;
            m = add(m, scale(add(add(p0, self.c0), add(p, q)), 0.25 * vt));
        }
        (v, m)
    }
}

pub struct Grid {
    /// axisymmetric wedge (else full 3D)
    pub wedge: bool,
    /// wedge angle [rad]
    pub dtheta: f64,
    /// axial cells and rings of the nozzle, axial cells and outer rings of the external region (0 without)
    pub ni: usize,
    pub nj: usize,
    pub ni_ext: usize,
    pub nj_ext: usize,
    /// cells per ring (nj + nj_ext entries)
    pub nth: Vec<usize>,
    /// first cell of every ring within a slab (nj + nj_ext + 1 entries)
    pub ring_off: Vec<usize>,
    /// first cell of every slab (ni + ni_ext + 1 entries): nozzle slabs have nj rings, external slabs
    /// nj + nj_ext
    pub slab_off: Vec<usize>,
    /// axial stations (contour x) [m], wall radius at the stations (the exit radius in the external region)
    /// [m], ring boundaries η relative to it (0 … 1 in the nozzle, beyond 1 for the outer rings)
    pub xs: Vec<f64>,
    pub rw: Vec<f64>,
    pub eta: Vec<f64>,
    pub nc: usize,
    pub vol: Vec<f64>,
    pub cen: Vec<V3>,
    /// cell size 2V / Σ|A| over the flux faces [m]
    pub h: Vec<f64>,
    /// interior faces: owner, neighbour, area vector (owner → neighbour), centroid
    pub f_own: Vec<u32>,
    pub f_nb: Vec<u32>,
    pub f_a: Vec<V3>,
    pub f_c: Vec<V3>,
    /// axial interior faces at every station (empty at the inlet; at the exit station only with an external
    /// region, and then only the faces inside the exit radius)
    pub station: Vec<Vec<u32>>,
    /// boundary faces: owner, condition, outward area vector, centroid
    pub b_own: Vec<u32>,
    pub b_kind: Vec<Bc>,
    pub b_a: Vec<V3>,
    pub b_c: Vec<V3>,
    /// faces of every cell (CSR): interior face index, with [`BND`] set for a boundary face and
    /// [`NBR`] set when the cell is the neighbour of an interior face
    pub cf_ptr: Vec<u32>,
    pub cf: Vec<u32>,
    /// least-squares gradient: inverse of Σ w d dᵀ (xx, xy, xz, yy, yz, zz)
    pub lsq: Vec<[f64; 6]>,
    /// least-squares gradient inverse including virtual slip-wall mirror ghosts (`Bc::Wall | Bc::Base`)
    pub lsq_wall: Vec<[f64; 6]>,
    /// precomputed virtual slip-wall mirror ghosts per cell (CSR): weighted ghost offset `n / (2 d_n)`
    /// and outward unit normal `n`
    pub lsq_wptr: Vec<u32>,
    pub lsq_wwd: Vec<V3>,
    pub lsq_wn: Vec<V3>,
    /// 1 / vol[c]
    pub inv_vol: Vec<f64>,
    /// precomputed interior face magnitudes, unit normals (owner -> neighbour), and cell-to-face offsets
    pub f_area: Vec<f64>,
    pub f_n: Vec<V3>,
    pub f_do: Vec<V3>,
    pub f_dn: Vec<V3>,
    /// precomputed boundary face magnitudes, outward unit normals, and owner-to-face offsets
    pub b_area: Vec<f64>,
    pub b_n: Vec<V3>,
    pub b_do: Vec<V3>,
    /// precomputed interior LSQ neighbours per cell (CSR, capped at 24 per cell):
    /// neighbour index, weighted offset d/|d|², and face offset f_c - cen[c]
    pub lsq_ptr: Vec<u32>,
    pub lsq_nb: Vec<u32>,
    pub lsq_wd: Vec<V3>,
    pub lsq_df: Vec<V3>,
    /// precomputed non-wedge boundary face offsets per cell (CSR, limiter constraints in shock cells)
    pub lsq_bptr: Vec<u32>,
    pub lsq_bdf: Vec<V3>,
    /// ring id (slab, ring) of every cell (azimuthally uniform in 3D, 1:1 in 2D), total rings, and unique ring-adjacency edges
    pub cell_ring: Vec<u32>,
    pub n_rings: usize,
    pub ring_edges: Vec<(u32, u32)>,
}

pub const BND: u32 = 1 << 31;
pub const NBR: u32 = 1 << 30;
pub const IDX: u32 = NBR - 1;

/// Axial stations clustered towards the throat: spacing ∝ r(x)^β.
fn stations(wall: &Contour, n: usize, beta: f64) -> Vec<f64> {
    let m = 4000;
    let (x0, x1) = (wall.x0(), wall.x1());
    let mut cum = vec![0.0; m + 1];
    for k in 0..m {
        let xa = x0 + (x1 - x0) * k as f64 / m as f64;
        let xb = x0 + (x1 - x0) * (k + 1) as f64 / m as f64;
        let w = wall.r_at(0.5 * (xa + xb)).powf(-beta);
        cum[k + 1] = cum[k] + w * (xb - xa);
    }
    let tot = cum[m];
    let mut xs = Vec::with_capacity(n + 1);
    let mut k = 0;
    for i in 0..=n {
        let target = tot * i as f64 / n as f64;
        while k + 1 < m && cum[k + 1] < target {
            k += 1;
        }
        let s = if cum[k + 1] > cum[k] { ((target - cum[k]) / (cum[k + 1] - cum[k])).clamp(0.0, 1.0) } else { 0.0 };
        xs.push(x0 + (x1 - x0) * (k as f64 + s) / m as f64);
    }
    xs[0] = x0;
    xs[n] = x1;
    xs
}

/// Cells per ring for a 3D grid: one core cell, then the smallest count ntheta / 2^m whose cells are at
/// most 1.5 ring widths wide (never fewer than in the ring inside).
fn ring_counts(nj: usize, ntheta: usize) -> Vec<usize> {
    let mut v = vec![1usize];
    for j in 1..nj {
        let need = 2.0 * PI * (j as f64 + 0.5) / 1.5;
        let mut n = ntheta;
        while n % 2 == 0 && (n / 2) as f64 >= need && n / 2 >= 4 {
            n /= 2;
        }
        let prev = *v.last().unwrap();
        v.push(n.max(if prev > 1 { prev } else { 1 }));
    }
    v
}

/// Number of cells of a grid with these settings.
pub fn n_cells(ni: usize, nj: usize, ntheta: usize, wedge: bool, ext: Option<(usize, usize)>) -> usize {
    let nth: Vec<usize> = if wedge { vec![1; nj] } else { ring_counts(nj, ntheta) };
    let slab: usize = nth.iter().sum();
    let outer = nth.last().copied().unwrap_or(1);
    ni * slab + ext.map(|(nx, nr)| nx * (slab + nr * outer)).unwrap_or(0)
}

/// Polygon area correction of a circle drawn with n chords.
fn circ_scale(n: usize) -> f64 {
    let n = n as f64;
    (2.0 * PI / (n * (2.0 * PI / n).sin())).sqrt()
}

/// n intervals of total length `len` growing geometrically from `first` (uniform when that is not shorter).
fn graded(first: f64, len: f64, n: usize) -> Vec<f64> {
    let n = n.max(1);
    if first * n as f64 >= len {
        return (0..=n).map(|k| len * k as f64 / n as f64).collect();
    }
    let sum =
        |q: f64| if (q - 1.0).abs() < 1e-12 { first * n as f64 } else { first * (q.powi(n as i32) - 1.0) / (q - 1.0) };
    let (mut lo, mut hi) = (1.0, 2.0);
    while sum(hi) < len {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if sum(m) < len {
            lo = m;
        } else {
            hi = m;
        }
    }
    let q = 0.5 * (lo + hi);
    let mut v = vec![0.0];
    let mut d = first;
    for _ in 0..n {
        let last = *v.last().unwrap();
        v.push(last + d);
        d *= q;
    }
    let s = len / v[n];
    v.iter_mut().for_each(|x| *x *= s);
    v
}

impl Grid {
    /// Builds the grid. `wedge`: axisymmetric (ntheta ignored); `ext`: an external region downstream of the exit.
    pub fn new(wall: &Contour, ni: usize, nj: usize, ntheta: usize, wedge: bool, ext: Option<Ext>) -> Grid {
        let ni = ni.max(8);
        let nj = nj.max(3);
        let mut xs = stations(wall, ni, 0.5);
        let mut rw: Vec<f64> = xs.iter().map(|x| wall.r_at(*x)).collect();
        let mut eta: Vec<f64> = (0..=nj).map(|j| j as f64 / nj as f64).collect();
        let re = rw[ni];
        let (ni_ext, nj_ext) = match ext {
            Some(e) => {
                let (nx, nr) = (e.nx.max(2), e.nr.max(1));
                // stations: from the last nozzle spacing, growing; rings: from the wall ring width, growing
                let xe = xs[ni];
                for d in graded(xs[ni] - xs[ni - 1], e.len.max(2.0 * (xs[ni] - xs[ni - 1])), nx).iter().skip(1) {
                    xs.push(xe + d);
                    rw.push(re);
                }
                let rad = e.rad.max(1.05 * re);
                for d in graded(re / nj as f64, rad - re, nr).iter().skip(1) {
                    eta.push(1.0 + d / re);
                }
                (nx, nr)
            }
            None => (0, 0),
        };
        let ni_tot = ni + ni_ext;
        let nr_tot = nj + nj_ext;
        let dtheta = 0.01;
        let mut nth = if wedge { vec![1; nj] } else { ring_counts(nj, ntheta.max(8)) };
        let outer = nth[nj - 1];
        nth.extend(std::iter::repeat_n(outer, nj_ext));
        let mut ring_off = vec![0usize];
        for n in &nth {
            ring_off.push(ring_off.last().unwrap() + n);
        }
        let nrings = |i: usize| -> usize { if i < ni { nj } else { nr_tot } };
        let mut slab_off = vec![0usize];
        for i in 0..ni_tot {
            slab_off.push(slab_off.last().unwrap() + ring_off[nrings(i)]);
        }
        let nc = slab_off[ni_tot];
        // vertices on circle c (between rings c − 1 and c): count and angle of vertex m
        let nvert = |c: usize| -> usize {
            if wedge {
                1
            } else if c == 0 {
                0
            } else {
                nth[c.min(nr_tot - 1)]
            }
        };
        let theta =
            |c: usize, m: f64| -> f64 { if wedge { (m - 0.5) * dtheta } else { 2.0 * PI * m / nvert(c) as f64 } };
        let rad = |i: usize, c: usize| -> f64 {
            let f = if wedge || c == 0 { 1.0 } else { circ_scale(nvert(c)) };
            eta[c] * rw[i] * f
        };
        let vert = |i: usize, c: usize, th: f64| -> V3 {
            let r = rad(i, c);
            [xs[i], r * th.cos(), r * th.sin()]
        };
        let cell = |i: usize, j: usize, k: usize| -> u32 { (slab_off[i] + ring_off[j] + k) as u32 };
        // nominal interior point of every cell (for the tetrahedra)
        let p0 = |i: usize, j: usize, k: usize| -> V3 {
            let xm = 0.5 * (xs[i] + xs[i + 1]);
            let rm = 0.25 * (eta[j] + eta[j + 1]) * (rw[i] + rw[i + 1]);
            if !wedge && j == 0 {
                return [xm, 0.0, 0.0];
            }
            let th = if wedge { 0.0 } else { 2.0 * PI * (k as f64 + 0.5) / nth[j] as f64 };
            let r = if wedge && j == 0 { 0.6 * rm } else { rm };
            [xm, r * th.cos(), r * th.sin()]
        };
        let mut g = Grid {
            wedge,
            dtheta,
            ni,
            nj,
            ni_ext,
            nj_ext,
            nth: nth.clone(),
            ring_off: ring_off.clone(),
            slab_off: slab_off.clone(),
            xs: xs.clone(),
            rw: rw.clone(),
            eta: eta.clone(),
            nc,
            vol: vec![0.0; nc],
            cen: vec![[0.0; 3]; nc],
            h: vec![0.0; nc],
            f_own: vec![],
            f_nb: vec![],
            f_a: vec![],
            f_c: vec![],
            station: vec![vec![]; ni_tot + 1],
            b_own: vec![],
            b_kind: vec![],
            b_a: vec![],
            b_c: vec![],
            cf_ptr: vec![],
            cf: vec![],
            lsq: vec![],
            lsq_wall: vec![],
            lsq_wptr: vec![],
            lsq_wwd: vec![],
            lsq_wn: vec![],
            inv_vol: vec![],
            f_area: vec![],
            f_n: vec![],
            f_do: vec![],
            f_dn: vec![],
            b_area: vec![],
            b_n: vec![],
            b_do: vec![],
            lsq_ptr: vec![],
            lsq_nb: vec![],
            lsq_wd: vec![],
            lsq_df: vec![],
            lsq_bptr: vec![],
            lsq_bdf: vec![],
            cell_ring: vec![],
            n_rings: 0,
            ring_edges: vec![],
        };
        let mut mom = vec![[0.0; 3]; nc];
        let mut asum = vec![0.0; nc];
        let mut cell_faces: Vec<Vec<u32>> = vec![vec![]; nc];
        let mut p0s = vec![[0.0; 3]; nc];
        for i in 0..ni_tot {
            for j in 0..nrings(i) {
                for k in 0..nth[j] {
                    p0s[cell(i, j, k) as usize] = p0(i, j, k);
                }
            }
        }
        // ------------------------------------------------ face registration
        let mut add_face = |g: &mut Grid, pl: Poly, own: u32, nb: Option<u32>, bc: Option<Bc>| {
            let (v, m) = pl.tets(p0s[own as usize]);
            g.vol[own as usize] += v;
            mom[own as usize] = add(mom[own as usize], m);
            let an = norm(pl.a);
            if bc != Some(Bc::Wedge) {
                asum[own as usize] += an;
            }
            match (nb, bc) {
                (Some(nb), _) => {
                    let (v2, m2) = pl.tets(p0s[nb as usize]);
                    g.vol[nb as usize] -= v2;
                    mom[nb as usize] = sub(mom[nb as usize], m2);
                    asum[nb as usize] += an;
                    let f = g.f_own.len() as u32;
                    g.f_own.push(own);
                    g.f_nb.push(nb);
                    g.f_a.push(pl.a);
                    g.f_c.push(pl.cen);
                    cell_faces[own as usize].push(f);
                    cell_faces[nb as usize].push(f | NBR);
                    f
                }
                (None, Some(bc)) => {
                    let f = g.b_own.len() as u32;
                    g.b_own.push(own);
                    g.b_kind.push(bc);
                    g.b_a.push(pl.a);
                    g.b_c.push(pl.cen);
                    cell_faces[own as usize].push(f | BND);
                    f
                }
                _ => unreachable!(),
            }
        };
        let cell_range = |k: usize| -> (f64, f64) { if wedge { (0.0, 1.0) } else { (k as f64, (k + 1) as f64) } };
        for i in 0..ni_tot {
            let nr = nrings(i);
            for j in 0..nr {
                let n = nth[j];
                let n_out = nvert(j + 1);
                let q = if wedge { 1 } else { n_out / n };
                for k in 0..n {
                    let me = cell(i, j, k);
                    let (ka, kb) = cell_range(k);
                    // ---- axial face at station ii
                    let axial = |ii: usize| -> Poly {
                        let mut pts = vec![];
                        if j == 0 && !wedge {
                            for m in 0..nvert(1) {
                                pts.push(vert(ii, 1, theta(1, m as f64)));
                            }
                        } else {
                            if j == 0 {
                                pts.push([xs[ii], 0.0, 0.0]);
                            } else {
                                pts.push(vert(ii, j, theta(j, ka)));
                            }
                            for s in 0..=q {
                                let m = if wedge { s as f64 } else { (k * q + s) as f64 };
                                pts.push(vert(ii, j + 1, theta(j + 1, m)));
                            }
                            if j > 0 {
                                pts.push(vert(ii, j, theta(j, kb)));
                            }
                        }
                        poly(pts).orient([1.0, 0.0, 0.0])
                    };
                    // upstream side: inlet, shared with slab i − 1, or the engine base (outer rings at the exit)
                    if i == 0 {
                        let pl = axial(0).orient([-1.0, 0.0, 0.0]);
                        add_face(&mut g, pl, me, None, Some(Bc::Inlet));
                    } else if j < nrings(i - 1) {
                        let f = add_face(&mut g, axial(i), cell(i - 1, j, k), Some(me), None);
                        g.station[i].push(f);
                    } else {
                        let pl = axial(i).orient([-1.0, 0.0, 0.0]);
                        add_face(&mut g, pl, me, None, Some(Bc::Base));
                    }
                    // downstream end: the exit plane, or the far field of the external region
                    if i == ni_tot - 1 {
                        add_face(&mut g, axial(ni_tot), me, None, Some(if ni_ext > 0 { Bc::Far } else { Bc::Outlet }));
                    }
                    // ---- outer radial faces (to ring j + 1, the wall or the far field)
                    for s in 0..q {
                        let (ma, mb) = if wedge { (0.0, 1.0) } else { ((k * q + s) as f64, (k * q + s + 1) as f64) };
                        let (ta, tb) = (theta(j + 1, ma), theta(j + 1, mb));
                        let pts = vec![
                            vert(i, j + 1, ta),
                            vert(i + 1, j + 1, ta),
                            vert(i + 1, j + 1, tb),
                            vert(i, j + 1, tb),
                        ];
                        let tm = 0.5 * (ta + tb);
                        let pl = poly(pts).orient([0.0, tm.cos(), tm.sin()]);
                        if j + 1 == nr {
                            add_face(&mut g, pl, me, None, Some(if i < ni { Bc::Wall } else { Bc::Far }));
                        } else {
                            let nb = if wedge { cell(i, j + 1, 0) } else { cell(i, j + 1, k * q + s) };
                            add_face(&mut g, pl, me, Some(nb), None);
                        }
                    }
                    // ---- side faces
                    let side = |th: f64| -> Vec<V3> {
                        let inner = |ii: usize| if j == 0 { [xs[ii], 0.0, 0.0] } else { vert(ii, j, th) };
                        vec![inner(i), inner(i + 1), vert(i + 1, j + 1, th), vert(i, j + 1, th)]
                    };
                    if wedge {
                        for (th, sgn) in [(-0.5 * dtheta, -1.0), (0.5 * dtheta, 1.0)] {
                            let pl = poly(side(th)).orient([0.0, -sgn * th.sin(), sgn * th.cos()]);
                            add_face(&mut g, pl, me, None, Some(Bc::Wedge));
                        }
                    } else if j > 0 && n > 1 {
                        let tb = 2.0 * PI * kb / n as f64;
                        let pl = poly(side(tb)).orient([0.0, -tb.sin(), tb.cos()]);
                        add_face(&mut g, pl, me, Some(cell(i, j, (k + 1) % n)), None);
                    }
                }
            }
        }
        for c in 0..nc {
            g.cen[c] = scale(mom[c], 1.0 / g.vol[c]);
            g.h[c] = 2.0 * g.vol[c] / asum[c].max(1e-300);
        }
        g.cf_ptr = vec![0];
        for fl in &cell_faces {
            g.cf.extend_from_slice(fl);
            g.cf_ptr.push(g.cf.len() as u32);
        }
        // ------------------------------------------------ least squares & precomputed static geometry
        g.inv_vol = g.vol.iter().map(|&v| 1.0 / v).collect();
        let nf = g.f_own.len();
        g.f_area = Vec::with_capacity(nf);
        g.f_n = Vec::with_capacity(nf);
        g.f_do = Vec::with_capacity(nf);
        g.f_dn = Vec::with_capacity(nf);
        for f in 0..nf {
            let a = norm(g.f_a[f]);
            g.f_area.push(a);
            g.f_n.push(if a > 0.0 { scale(g.f_a[f], 1.0 / a) } else { [1.0, 0.0, 0.0] });
            g.f_do.push(sub(g.f_c[f], g.cen[g.f_own[f] as usize]));
            g.f_dn.push(sub(g.f_c[f], g.cen[g.f_nb[f] as usize]));
        }
        let nb = g.b_own.len();
        g.b_area = Vec::with_capacity(nb);
        g.b_n = Vec::with_capacity(nb);
        g.b_do = Vec::with_capacity(nb);
        for b in 0..nb {
            let a = norm(g.b_a[b]);
            g.b_area.push(a);
            g.b_n.push(if a > 0.0 { scale(g.b_a[b], 1.0 / a) } else { [1.0, 0.0, 0.0] });
            g.b_do.push(sub(g.b_c[b], g.cen[g.b_own[b] as usize]));
        }
        const MAX_LSQ_NB: usize = 24;
        g.lsq_ptr = Vec::with_capacity(nc + 1);
        g.lsq_ptr.push(0);
        g.lsq_bptr = Vec::with_capacity(nc + 1);
        g.lsq_bptr.push(0);
        g.lsq_wptr = Vec::with_capacity(nc + 1);
        g.lsq_wptr.push(0);
        g.lsq = Vec::with_capacity(nc);
        g.lsq_wall = Vec::with_capacity(nc);
        for c in 0..nc {
            let mut m = [0.0; 6];
            let mut n_int = 0usize;
            let faces = &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize];
            for &e in faces {
                if e & BND != 0 {
                    continue;
                }
                let f = (e & IDX) as usize;
                let o = if e & NBR != 0 { g.f_own[f] } else { g.f_nb[f] } as usize;
                let d = sub(g.cen[o], g.cen[c]);
                let dd = dot(d, d).max(1e-300);
                let w = 1.0 / dd;
                m[0] += w * d[0] * d[0];
                m[1] += w * d[0] * d[1];
                m[2] += w * d[0] * d[2];
                m[3] += w * d[1] * d[1];
                m[4] += w * d[1] * d[2];
                m[5] += w * d[2] * d[2];
                if n_int < MAX_LSQ_NB {
                    g.lsq_nb.push(o as u32);
                    g.lsq_wd.push(scale(d, w));
                    g.lsq_df.push(sub(g.f_c[f], g.cen[c]));
                    n_int += 1;
                }
            }
            g.lsq_ptr.push(g.lsq_nb.len() as u32);
            let mut mw = m;
            let mut n_tot = n_int;
            for &e in faces {
                if e & BND == 0 {
                    continue;
                }
                let f = (e & IDX) as usize;
                if matches!(g.b_kind[f], Bc::Wall | Bc::Base) {
                    let nn = g.b_n[f];
                    let dn = dot(g.b_do[f], nn);
                    if dn > 1e-30 {
                        // Ghost centroid x_g = x_c + 2 (d_f . n) n => d_g = 2 d_n n, w_g = 1/|d_g|^2,
                        // w_g d_g = n / (2 d_n), and w_g d_g d_g^T = n n^T (preserves SPD).
                        mw[0] += nn[0] * nn[0];
                        mw[1] += nn[0] * nn[1];
                        mw[2] += nn[0] * nn[2];
                        mw[3] += nn[1] * nn[1];
                        mw[4] += nn[1] * nn[2];
                        mw[5] += nn[2] * nn[2];
                        g.lsq_wwd.push(scale(nn, 0.5 / dn));
                        g.lsq_wn.push(nn);
                    }
                }
                if n_tot < MAX_LSQ_NB && g.b_kind[f] != Bc::Wedge {
                    g.lsq_bdf.push(sub(g.b_c[f], g.cen[c]));
                    n_tot += 1;
                }
            }
            g.lsq_bptr.push(g.lsq_bdf.len() as u32);
            g.lsq_wptr.push(g.lsq_wwd.len() as u32);
            let invert = |mat: [f64; 6]| -> [f64; 6] {
                if wedge {
                    // in-plane gradient (x, y); no variation across the wedge
                    let det = mat[0] * mat[3] - mat[1] * mat[1];
                    if det.abs() < 1e-30 {
                        [0.0; 6]
                    } else {
                        [mat[3] / det, -mat[1] / det, 0.0, mat[0] / det, 0.0, 0.0]
                    }
                } else {
                    inv_sym3(mat)
                }
            };
            g.lsq.push(invert(m));
            g.lsq_wall.push(invert(mw));
        }
        // ring topology for azimuthally symmetric local time stepping
        let mut cell_ring = vec![0u32; nc];
        let mut ring_id = 0u32;
        for i in 0..ni_tot {
            let nr = nrings(i);
            for j in 0..nr {
                for k in 0..nth[j] {
                    cell_ring[cell(i, j, k) as usize] = ring_id;
                }
                ring_id += 1;
            }
        }
        let mut ring_edges: Vec<(u32, u32)> = Vec::with_capacity(ring_id as usize * 3);
        for f in 0..nf {
            let ra = cell_ring[g.f_own[f] as usize];
            let rb = cell_ring[g.f_nb[f] as usize];
            if ra != rb {
                ring_edges.push(if ra < rb { (ra, rb) } else { (rb, ra) });
            }
        }
        ring_edges.sort_unstable();
        ring_edges.dedup();
        g.cell_ring = cell_ring;
        g.n_rings = ring_id as usize;
        g.ring_edges = ring_edges;
        g
    }

    /// Slabs of the grid (nozzle and external region).
    pub fn ni_tot(&self) -> usize {
        self.ni + self.ni_ext
    }

    /// Cell index of (slab, ring, sector).
    pub fn cell(&self, i: usize, j: usize, k: usize) -> usize {
        self.slab_off[i] + self.ring_off[j] + k
    }

    /// Whether the cell lies in the external region.
    pub fn external(&self, c: usize) -> bool {
        c >= self.slab_off[self.ni]
    }

    /// Station index nearest to x (nozzle stations).
    pub fn station_at(&self, x: f64) -> usize {
        (0..=self.ni).min_by(|a, b| (self.xs[*a] - x).abs().total_cmp(&(self.xs[*b] - x).abs())).unwrap_or(0)
    }
}

/// Inverse of a symmetric 3 × 3 matrix (xx, xy, xz, yy, yz, zz); zero when singular.
fn inv_sym3(m: [f64; 6]) -> [f64; 6] {
    let (a, b, c, d, e, f) = (m[0], m[1], m[2], m[3], m[4], m[5]);
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let det = a * c00 + b * c01 + c * c02;
    let tr = a + d + f;
    if det.abs() < 1e-12 * tr * tr * tr {
        return [0.0; 6];
    }
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    [c00 / det, c01 / det, c02 / det, c11 / det, c12 / det, c22 / det]
}

/// Gradient from the least-squares inverse `m` and the right-hand side b = Σ w d Δφ.
#[inline]
pub fn lsq_apply(m: &[f64; 6], b: V3) -> V3 {
    [
        m[0] * b[0] + m[1] * b[1] + m[2] * b[2],
        m[1] * b[0] + m[3] * b[1] + m[4] * b[2],
        m[2] * b[0] + m[4] * b[1] + m[5] * b[2],
    ]
}

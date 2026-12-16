//! Rayleigh integral for the sound radiated by a vibrating surface in an infinite rigid baffle.
//!
//! # Governing equations
//!
//! Harmonic time dependence `e^{jωt}`, peak amplitudes. A surface `S` in the plane of an infinite rigid baffle
//! with normal velocity `v_n(x')` [m/s] radiates into the half space the pressure (Rayleigh, 1877)
//!
//! ```text
//! p(x) = (jωρ / 2π) ∫_S v_n(x') e^{−jkR} / R dS',        R = |x − x'|,  k = ω/c.
//! ```
//!
//! The radiated sound power `W = ½ Re ∫ p v_n* dS` follows without the singular self term as the double
//! integral (the kernel `sin(kR)/R` is regular at `R = 0`)
//!
//! ```text
//! W = (ωρ / 4π) ∬ Re(v_n(x) v_n*(x')) sin(kR)/R dS dS' ,
//! ```
//!
//! the radiation efficiency is `σ = W / (½ ρ c ∫ |v_n|² dS)`. For a rigid circular piston of radius `a` with uniform
//! velocity, `W = ½ ρ c π a² |v|² R1(2ka)`, `R1(x) = 1 − 2 J1(x)/x`, and on the axis
//! `p(z) = ρ c v (e^{−jkz} − e^{−jk sqrt(z² + a²)})`.
//!
//! # Discretization
//!
//! The surface is a triangle mesh; `v_n` is constant per triangle (the mean of the vertex velocity vectors projected
//! on the triangle normal, an FE surface of a harmonic response gives the complex nodal velocities `jω U`). The
//! integrals use the three edge midpoints of each triangle (exact for linear integrands) or, for large meshes in
//! the power double sum, the centroid with the analytic self term `k A² (1 − k² ⟨R²⟩/6)`,
//! `⟨R²⟩ = (a² + b² + c²)/18` (mean square distance between two points of the triangle). Mesh sizes
//! of a sixth of the wavelength or less are needed, and the surface has to be (almost) planar: the integral is
//! the baffled-surface approximation applied to the triangles of a curved FE surface.
//!
//! # Fluid loading (two-way coupling)
//!
//! The same integral gives the surface pressure, so the force on panel `i`, `f_i = ∫_i p dS = Σ_j Z_ij v_j`, defines
//! the panel radiation impedance matrix (Fahy & Gardonio 2007, ch. 5)
//!
//! ```text
//! Z_ij = (jωρ / 2π) ∫_i ∫_j e^{−jkR} / R dS dS'      [N s/m],
//! ```
//!
//! symmetric, with a positive semi-definite real part (radiation damping) and, at low `kR`, a positive imaginary
//! part `ω m_added`. Off-diagonal pairs use the three interior points of the degree-2 Strang–Fix rule of each
//! triangle (distinct for neighbouring triangles). The singular self term is `∫∫ 1/R` in closed form,
//! `(4A²/3) Σ_i (1/l_i) ln((l_j + l_k + l_i)/(l_j + l_k − l_i))` for a triangle of area `A` and sides `l` (checked
//! against direct quadrature to 3·10⁻⁷), plus the regular remainder `∫∫ (cos kR − 1)/R` (interior points) and
//! `−j k A² (1 − k²⟨R²⟩/6)`. With modes `φ_n` of the structure (normal displacement per panel, positive toward the
//! radiating side, natural frequencies ω_n, modal masses m_n, loss factor η), the fluid-loaded response to the modal
//! forces `F_n` is
//!
//! ```text
//! [m_n (ω_n² (1 + jη) − ω²) δ_mn + jω Z^φ_mn] q_n = F_m,     Z^φ = Φᵀ Z Φ,
//! ```
//!
//! i.e. the radiated pressure acts back on the structure as an added mass and radiation damping (strong for light
//! structures in water). Prototype (numpy, the disc mesh below with 8 rings, 384 panels) for the baffled piston
//! against `Z = ρcS(R1(2ka) + jX1(2ka))`: R 0.0050 / 0.1196 / 0.4223 / 1.0320 vs 0.0050 / 0.1199 / 0.4233 / 1.0330
//! and X 0.0844 / 0.3959 / 0.6453 / 0.5340 vs 0.0847 / 0.3969 / 0.6468 / 0.5349 at ka = 0.1 / 0.5 / 1 / 2.
//!
//! # References
//!
//! Lord Rayleigh, *The Theory of Sound* Vol. II, §278. F. Fahy, P. Gardonio, *Sound and Structural Vibration*, 2nd ed.,
//! Academic Press 2007, ch. 5. A. D. Pierce, *Acoustics*, ch. 5.

use super::special::{j1, piston_impedance};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// One triangle of the radiating surface.
#[derive(Clone, Debug)]
pub struct Panel {
    /// vertex indices
    pub v: [usize; 3],
    /// edge midpoints [m]
    pub mid: [V3; 3],
    /// centroid [m]
    pub centroid: V3,
    /// unit normal (right-hand rule of the vertex order)
    pub n: V3,
    /// area [m²]
    pub area: f64,
    /// mean square distance between two points of the triangle [m²]
    pub msd: f64,
}

/// Panels of a triangle mesh (degenerate triangles are dropped).
pub fn panels(verts: &[V3], tris: &[[u32; 3]]) -> Vec<Panel> {
    let mut out = Vec::with_capacity(tris.len());
    for t in tris {
        let (i, j, k) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i >= verts.len() || j >= verts.len() || k >= verts.len() {
            continue;
        }
        let (a, b, c) = (verts[i], verts[j], verts[k]);
        let cr = cross(sub(b, a), sub(c, a));
        let area = 0.5 * norm(cr);
        if area < 1.0e-30 {
            continue;
        }
        let m = |p: V3, q: V3| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]), 0.5 * (p[2] + q[2])];
        let (e1, e2, e3) = (norm(sub(b, a)), norm(sub(c, b)), norm(sub(a, c)));
        out.push(Panel {
            v: [i, j, k],
            mid: [m(a, b), m(b, c), m(c, a)],
            centroid: [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0],
            n: [cr[0] / (2.0 * area), cr[1] / (2.0 * area), cr[2] / (2.0 * area)],
            area,
            msd: (e1 * e1 + e2 * e2 + e3 * e3) / 18.0,
        });
    }
    out
}

/// Which triangles of an FE surface radiate into the half space in front of the baffle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Faces {
    /// triangles whose outward normal points along the direction (one face of a solid)
    Facing,
    /// all triangles with their normals turned along the direction (a shell or plate)
    Turned,
}

/// Keeps the radiating triangles for the baffle normal `dir` (unit vector), turning normals for [`Faces::Turned`].
/// `cos_min` is the smallest `n · dir` of a radiating triangle.
pub fn select(panels: Vec<Panel>, dir: V3, faces: Faces, cos_min: f64) -> Vec<Panel> {
    let l = norm(dir).max(1e-300);
    let d = [dir[0] / l, dir[1] / l, dir[2] / l];
    panels
        .into_iter()
        .filter_map(|mut p| {
            let c = dot(p.n, d);
            match faces {
                Faces::Facing => (c >= cos_min).then_some(p),
                Faces::Turned => {
                    if c.abs() < cos_min {
                        return None;
                    }
                    if c < 0.0 {
                        p.n = [-p.n[0], -p.n[1], -p.n[2]];
                    }
                    Some(p)
                }
            }
        })
        .collect()
}

/// Normal velocity of every panel from complex vertex velocity vectors (mean of the three vertices · `n`).
pub fn normal_velocity(panels: &[Panel], vel: &[[C; 3]]) -> Vec<C> {
    panels
        .iter()
        .map(|p| {
            let mut s = C::new(0.0, 0.0);
            for &vi in &p.v {
                for (d, nd) in p.n.iter().enumerate() {
                    s += vel[vi][d] * *nd;
                }
            }
            s / 3.0
        })
        .collect()
}

/// Radiated pressure at the field point `x` (peak amplitude, `e^{jωt}`) by the Rayleigh integral.
pub fn pressure(panels: &[Panel], vn: &[C], w: f64, rho: f64, c: f64, x: V3) -> C {
    let k = w / c;
    let mut s = C::new(0.0, 0.0);
    for (p, v) in panels.iter().zip(vn) {
        for q in &p.mid {
            let r = norm(sub(*q, x)).max(1.0e-12);
            s += *v * C::from_polar(1.0, -k * r) * (p.area / (3.0 * r));
        }
    }
    C::new(0.0, w * rho / (2.0 * PI)) * s
}

/// Quadrature of the power double sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quad {
    /// three edge midpoints per triangle
    Mid3,
    /// centroid with the analytic self term
    Centroid,
}

struct Pt {
    x: V3,
    a: f64,
    v: C,
    msd: f64,
}

/// Radiated sound power `W` [W] of the panels with normal velocities `vn`.
pub fn power(panels: &[Panel], vn: &[C], w: f64, rho: f64, c: f64, quad: Quad) -> f64 {
    let k = w / c;
    let mut pts: Vec<Pt> = Vec::with_capacity(match quad {
        Quad::Mid3 => 3 * panels.len(),
        Quad::Centroid => panels.len(),
    });
    for (p, v) in panels.iter().zip(vn) {
        match quad {
            Quad::Mid3 => {
                for q in &p.mid {
                    pts.push(Pt { x: *q, a: p.area / 3.0, v: *v, msd: p.msd / 3.0 });
                }
            }
            Quad::Centroid => pts.push(Pt { x: p.centroid, a: p.area, v: *v, msd: p.msd }),
        }
    }
    let n = pts.len();
    if n == 0 {
        return 0.0;
    }
    // Exploit symmetry of Re(v_i v_j*) sin(k R_ij) / R_ij: compute diagonal + 2x upper triangle (j > i).
    let row = |i: usize| -> f64 {
        let pi = &pts[i];
        let (vir, vii) = (pi.v.re, pi.v.im);
        let (x0, y0, z0) = (pi.x[0], pi.x[1], pi.x[2]);
        let mut s_off = 0.0;
        for pj in &pts[i + 1..] {
            let re = vir * pj.v.re + vii * pj.v.im;
            let dx = x0 - pj.x[0];
            let dy = y0 - pj.x[1];
            let dz = z0 - pj.x[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let kern = if r < 1.0e-12 { k } else { (k * r).sin() / r };
            s_off += re * pj.a * kern;
        }
        let diag = (vir * vir + vii * vii) * pi.a * k * (1.0 - k * k * pi.msd / 6.0);
        (diag + 2.0 * s_off) * pi.a
    };
    let total: f64 = if n >= 64 { (0..n).into_par_iter().map(row).sum() } else { (0..n).map(row).sum() };
    w * rho / (4.0 * PI) * total
}

/// Radiation efficiency `σ = W / (½ ρ c ∫|v_n|² dS)`.
pub fn efficiency(panels: &[Panel], vn: &[C], w_power: f64, rho: f64, c: f64) -> f64 {
    let denom = 0.5 * rho * c * panels.iter().zip(vn).map(|(p, v)| p.area * v.norm_sqr()).sum::<f64>();
    if denom > 0.0 { w_power / denom } else { 0.0 }
}

/// Mean-square normal velocity `(1/2S) ∫|v_n|² dS` [m²/s²] and area `S` [m²].
pub fn mean_square_velocity(panels: &[Panel], vn: &[C]) -> (f64, f64) {
    let s: f64 = panels.iter().map(|p| p.area).sum();
    let v2: f64 = panels.iter().zip(vn).map(|(p, v)| p.area * v.norm_sqr()).sum();
    (if s > 0.0 { 0.5 * v2 / s } else { 0.0 }, s)
}

/// Sound power of a rigid baffled circular piston (closed form), radius `a`, velocity amplitude `v`.
pub fn piston_power(rho: f64, c: f64, a: f64, v: f64, k: f64) -> f64 {
    0.5 * rho * c * PI * a * a * v * v * piston_impedance(2.0 * k * a).0
}

/// Radiation efficiency `R1(2ka) = 1 − 2 J1(2ka)/(2ka)` of a baffled piston.
pub fn piston_efficiency(k: f64, a: f64) -> f64 {
    let x = 2.0 * k * a;
    if x < 2.0 { piston_impedance(x).0 } else { 1.0 - 2.0 * j1(x) / x }
}

/// On-axis pressure of a baffled piston (closed form), `e^{jωt}`.
pub fn piston_axis_pressure(rho: f64, c: f64, a: f64, v: f64, k: f64, z: f64) -> C {
    let r = (z * z + a * a).sqrt();
    (C::from_polar(1.0, -k * z) - C::from_polar(1.0, -k * r)) * (rho * c * v)
}

/// Triangulated disc of radius `a` in the plane z = 0 (normal +z) with `rings` rings of `6 i` vertices.
pub fn disc_mesh(a: f64, rings: usize) -> (Vec<V3>, Vec<[u32; 3]>) {
    let rings = rings.max(1);
    let mut verts: Vec<V3> = vec![[0.0, 0.0, 0.0]];
    let mut tris: Vec<[u32; 3]> = vec![];
    let mut inner: Vec<u32> = vec![0];
    for r in 1..=rings {
        let m = 6 * r;
        let rad = a * r as f64 / rings as f64;
        let outer: Vec<u32> = (0..m)
            .map(|j| {
                let th = 2.0 * PI * j as f64 / m as f64;
                verts.push([rad * th.cos(), rad * th.sin(), 0.0]);
                (verts.len() - 1) as u32
            })
            .collect();
        let (mi, mo) = (inner.len(), outer.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < mi || j < mo {
            let ai = (i + 1) as f64 / mi as f64;
            let aj = (j + 1) as f64 / mo as f64;
            if j >= mo || (i < mi && ai < aj) {
                tris.push([inner[i % mi], outer[j % mo], inner[(i + 1) % mi]]);
                i += 1;
            } else {
                tris.push([inner[i % mi], outer[j % mo], outer[(j + 1) % mo]]);
                j += 1;
            }
        }
        inner = outer;
    }
    (verts, tris)
}

/// Triangulated rectangle `[0, lx] × [0, ly]` in the plane z = 0 (normal +z) of `nx × ny` cells (two triangles each).
pub fn plate_mesh(lx: f64, ly: f64, nx: usize, ny: usize) -> (Vec<V3>, Vec<[u32; 3]>) {
    let (nx, ny) = (nx.max(1), ny.max(1));
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            verts.push([lx * i as f64 / nx as f64, ly * j as f64 / ny as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut tris = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    (verts, tris)
}

/// Mode shape `sin(mπx/Lx) sin(nπy/Ly)` of a simply supported rectangular plate at the centroids of the panels.
pub fn plate_mode_velocity(panels: &[Panel], lx: f64, ly: f64, m: usize, n: usize, v0: f64) -> Vec<C> {
    panels
        .iter()
        .map(|p| {
            C::new(v0 * (m as f64 * PI * p.centroid[0] / lx).sin() * (n as f64 * PI * p.centroid[1] / ly).sin(), 0.0)
        })
        .collect()
}

/// Interior points of the degree-2 Strang–Fix rule of a triangle (weights A/3 each).
fn interior_points(a: V3, b: V3, c: V3) -> [V3; 3] {
    let p = |s: f64, t: f64| {
        [
            a[0] + s * (b[0] - a[0]) + t * (c[0] - a[0]),
            a[1] + s * (b[1] - a[1]) + t * (c[1] - a[1]),
            a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]),
        ]
    };
    [p(1.0 / 6.0, 1.0 / 6.0), p(2.0 / 3.0, 1.0 / 6.0), p(1.0 / 6.0, 2.0 / 3.0)]
}

/// `∫_T ∫_T 1/|x − y| dS dS'` of a triangle with side lengths `l` and area `area` (closed form).
pub fn self_inverse_distance(l: [f64; 3], area: f64) -> f64 {
    let mut s = 0.0;
    for i in 0..3 {
        let (lj, lk) = (l[(i + 1) % 3], l[(i + 2) % 3]);
        s += ((lj + lk + l[i]) / (lj + lk - l[i])).ln() / l[i];
    }
    4.0 * area * area / 3.0 * s
}

/// Panel radiation impedance matrix `Z_ij` [N s/m] of a baffled surface (force on panel `i` per unit normal velocity
/// of panel `j`) at angular frequency `w` [rad/s]; `verts` are the vertices the panels refer to.
pub fn impedance_matrix(verts: &[V3], panels: &[Panel], w: f64, rho: f64, c: f64) -> Vec<Vec<C>> {
    let n = panels.len();
    let k = w / c;
    let pts: Vec<[V3; 3]> =
        panels.iter().map(|p| interior_points(verts[p.v[0]], verts[p.v[1]], verts[p.v[2]])).collect();
    let pre = C::new(0.0, w * rho / (2.0 * PI));
    // Exploit Z_ij = Z_ji symmetry: compute upper triangle (j >= i) in parallel and mirror.
    let upper: Vec<Vec<C>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let pi = &panels[i];
            let mut row = Vec::with_capacity(n - i);
            for j in i..n {
                let pj = &panels[j];
                let wgt = pi.area * pj.area / 9.0;
                let mut s = C::new(0.0, 0.0);
                if i == j {
                    let (a, b, cc) = (verts[pi.v[0]], verts[pi.v[1]], verts[pi.v[2]]);
                    let l = [norm(sub(b, a)), norm(sub(cc, b)), norm(sub(a, cc))];
                    let mut reg = 0.0;
                    for x in &pts[i] {
                        for y in &pts[i] {
                            let r = norm(sub(*x, *y));
                            if r > 0.0 {
                                reg += ((k * r).cos() - 1.0) / r;
                            }
                        }
                    }
                    s = C::new(
                        self_inverse_distance(l, pi.area) + reg * wgt,
                        -k * pi.area * pi.area * (1.0 - k * k * pi.msd / 6.0),
                    );
                } else {
                    for x in &pts[i] {
                        for y in &pts[j] {
                            let r = norm(sub(*x, *y)).max(1e-12);
                            let (sn, cs) = (-k * r).sin_cos();
                            let inv_r = 1.0 / r;
                            s += C::new(cs * inv_r, sn * inv_r);
                        }
                    }
                    s *= wgt;
                }
                row.push(pre * s);
            }
            row
        })
        .collect();
    let mut z = vec![vec![C::new(0.0, 0.0); n]; n];
    for i in 0..n {
        for (off, &val) in upper[i].iter().enumerate() {
            let j = i + off;
            z[i][j] = val;
            z[j][i] = val;
        }
    }
    z
}

/// Modal radiation impedance `Φᵀ Z Φ` for the panel values `phi[n][i]` of the modes (normal displacement per panel).
pub fn modal_impedance(z: &[Vec<C>], phi: &[Vec<f64>]) -> Vec<Vec<C>> {
    let zphi: Vec<Vec<C>> = phi
        .iter()
        .map(|pn| z.iter().map(|row| row.iter().zip(pn).map(|(a, b)| *a * *b).sum::<C>()).collect())
        .collect();
    phi.iter().map(|pm| zphi.iter().map(|zn| pm.iter().zip(zn).map(|(a, b)| *b * *a).sum::<C>()).collect()).collect()
}

/// Fluid-loaded (two-way coupled) modal response: solves `[m_n(ω_n²(1 + jη) − ω²)δ + jω Z^φ] q = F` for the
/// modal coordinates `q` at angular frequency `w`; `zmodal` from [`modal_impedance`] at the same frequency.
pub fn fluid_loaded_response(
    omega_n: &[f64],
    mass: &[f64],
    eta: f64,
    zmodal: &[Vec<C>],
    f: &[C],
    w: f64,
) -> Result<Vec<C>, String> {
    let n = omega_n.len();
    if mass.len() != n || zmodal.len() != n || f.len() != n || zmodal.iter().any(|r| r.len() != n) {
        return Err("fluid-loaded response: inconsistent numbers of modes".into());
    }
    let jw = C::new(0.0, w);
    let mut a: Vec<Vec<C>> = (0..n)
        .map(|m| {
            (0..n)
                .map(|k| {
                    let s = if m == k {
                        C::new(omega_n[m] * omega_n[m] - w * w, eta * omega_n[m] * omega_n[m]) * mass[m]
                    } else {
                        C::new(0.0, 0.0)
                    };
                    s + jw * zmodal[m][k]
                })
                .collect()
        })
        .collect();
    let mut x = f.to_vec();
    // Gaussian elimination with partial pivoting
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].norm().total_cmp(&a[j][col].norm())).unwrap_or(col);
        if !(a[piv][col].norm() > 0.0) {
            return Err("fluid-loaded response: singular modal system".into());
        }
        a.swap(col, piv);
        x.swap(col, piv);
        for r in col + 1..n {
            let fct = a[r][col] / a[col][col];
            if fct == C::new(0.0, 0.0) {
                continue;
            }
            for cc in col..n {
                let v = a[col][cc];
                a[r][cc] -= fct * v;
            }
            let v = x[col];
            x[r] -= fct * v;
        }
    }
    for r in (0..n).rev() {
        let mut s = x[r];
        for cc in r + 1..n {
            s -= a[r][cc] * x[cc];
        }
        x[r] = s / a[r][r];
    }
    Ok(x)
}

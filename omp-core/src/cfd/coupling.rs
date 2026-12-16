//! Fluid–structure coupling of the CFD domains with Chrono (added-mass instability of staggered schemes: Causin, Gerbeau & Nobile 2005, CMAME 194:4506; Aitken
//! relaxation: Küttler & Wall 2008, Comput. Mech. 43:61; IQN-ILS: Degroote, Bathe & Vierendeels 2009, Comput.
//! Struct. 87:793): the added-mass
//! estimates of the stability check of the staggered scheme, and the interface updates of the strongly coupled step
//! (Aitken relaxation for rigid objects, IQN-ILS for FE parts).
//!
//! Stability of the staggered scheme on the lattice (derived for the lattice kernel): with the load relaxation ω the coupling
//! is stable when ω·(1 + k₀/m_s) < 2, k₀ = κ·k_imp. k_imp is the impulse per unit velocity jump the fluid gives the
//! structure within one exchange of length Δt (a call of the lattice): the fluid the immersed-boundary forcing band
//! carries at once, the acoustic (piston) response of the weakly compressible lattice up to the time the wave has
//! passed the body, and the viscous layer,
//!   k_imp = ρ·(β·Δx·A_w + min(c_s·Δt·A_p, C·m_a/ρ) + A_w·√(ν·Δt)),
//! with A_w the wetted area (sheets and lines: both faces), A_p = ∮(n·e)² dA the projected wetted area along the motion
//! e, c_s = Δx/(√3·Δt_LBM), m_a the added mass along e. κ is the part of that impulse that acts as the one-exchange
//! feedback of the scheme. β, C and κ are calibrated against the LBM helper (`omp-lbm`; sudden start of a sphere and of a circular cylinder).

use super::geom::{Tri, V3, add, cross, dot, norm, scale, sub};
use std::f64::consts::PI;

/// Fluid the immersed-boundary forcing band (trilinear kernel, 2 forcing passes) carries at once, per unit wetted
/// area, in cells: 3D and 2D lattices (sudden start of a sphere / circular cylinder on the helper:
/// 0.6–0.85 and 0.45–0.5 after the acoustic part of the first LBM step).
pub const BAND_3D: f64 = 0.75;
pub const BAND_2D: f64 = 0.5;
/// The acoustic response stops growing once the wave has passed the body: bound C·m_a (3D bodies; plane flow, where
/// the 2D wave keeps a tail, and slender lines across it).
const CAP_3D: f64 = 4.0;
const CAP_2D: f64 = 2.0;
/// Part of the one-exchange impulse that acts as the feedback of the staggered scheme (light sphere on the helper:
/// unstable at k_imp/m_s ≈ 1.3–1.5 with relaxation 1, where the one-degree-of-freedom model has 1).
pub const KAPPA: f64 = 0.7;
/// Largest feedback ratio r₀ = κ·k_imp/m_s a free-surface (VOF) tank tolerates when a rigid body is re-voxelized at
/// every exchange (simplified coupling), whatever the load relaxation. The tank's walls and its free surface send the
/// pressure waves back to the body, and a lagged load (ω < 1) feeds them: the one-degree-of-freedom bound
/// ω·(1 + r₀) < 2 does not hold there. Floating cylinder (R = 35 mm, m_a/m = 1.33, 80 × 64 cells) and its 48 × 48 variant
/// (R = 30 mm): stable at r₀ = 1.1 and 1.2 (relaxation 0.4–0.7), unstable at r₀ = 2.0 (relaxation 0.15–1) and 4.2
/// (relaxation 0.4); there the loads grow as a sawtooth within a few tenths of a second.
pub const R0_VOF_BODY: f64 = 1.4;
/// Bound of the added-mass ratio of the first wet mode of an FE part over that of its rigid translation
/// (`flag_lowrank.py`).
const FE_MODE_FACTOR: f64 = 1.1;

/// Carlson's symmetric elliptic integral of the second kind R_D(x, y, z) = 3/2 ∫₀^∞ dt / ((t + z)·√((t + x)(t + y)(t + z)))
/// (Carlson 1995, duplication algorithm; x, y ≥ 0 and not both 0, z > 0).
pub fn carlson_rd(x: f64, y: f64, z: f64) -> f64 {
    const C1: f64 = 3.0 / 14.0;
    const C2: f64 = 1.0 / 6.0;
    const C3: f64 = 9.0 / 22.0;
    const C4: f64 = 3.0 / 26.0;
    const C5: f64 = 9.0 / 88.0;
    const C6: f64 = 9.0 / 52.0;
    let (mut x, mut y, mut z) = (x.max(0.0), y.max(0.0), z.max(1e-300));
    let (mut sum, mut fac) = (0.0, 1.0);
    for _ in 0..200 {
        let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
        let lam = sx * (sy + sz) + sy * sz;
        sum += fac / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
        let ave = 0.2 * (x + y + 3.0 * z);
        let (dx, dy, dz) = ((ave - x) / ave, (ave - y) / ave, (ave - z) / ave);
        if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-4 {
            let ea = dx * dy;
            let eb = dz * dz;
            let ec = ea - eb;
            let ed = ea - 6.0 * eb;
            let ee = ed + 2.0 * ec;
            let ser = 1.0 + ed * (-C1 + C5 * ed - C6 * dz * ee) + dz * (C2 * ee + dz * (-C3 * ec + dz * C4 * ea));
            return 3.0 * sum + fac * ser / (ave * ave.sqrt());
        }
    }
    f64::NAN
}

/// Added-mass coefficients k_i (added mass m_ii = ρ·V·k_i, V = 4/3·π·a₁a₂a₃) of an ellipsoid with semi-axes `a`
/// translating along its axes (Lamb 1932 §115): α_i = a₁a₂a₃ ∫₀^∞ dλ / ((a_i² + λ)·Δ) = (2/3)·a₁a₂a₃·R_D(a_j², a_k², a_i²),
/// k_i = α_i / (2 − α_i).
pub fn ellipsoid_coeffs(a: [f64; 3]) -> [f64; 3] {
    let p = a[0] * a[1] * a[2];
    let al: [f64; 3] = std::array::from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        2.0 / 3.0 * p * carlson_rd(a[j] * a[j], a[k] * a[k], a[i] * a[i])
    });
    std::array::from_fn(|i| al[i] / (2.0 - al[i]).max(1e-300))
}

/// Eigenvalues (ascending) and unit eigenvectors of a symmetric 3×3 matrix (cyclic Jacobi rotations).
pub fn sym_eig3(m: [[f64; 3]; 3]) -> ([f64; 3], [V3; 3]) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; // columns: eigenvectors
    for _ in 0..50 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let scale_a = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if off <= 1e-30 * scale_a.max(1e-300) {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let t = if th == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            // A ← Jᵀ A J with the rotation J in the (p, q) plane
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vals = idx.map(|i| a[i][i]);
    let vecs = idx.map(|i| [v[0][i], v[1][i], v[2][i]]);
    (vals, vecs)
}

/// Geometry of a coupled object for the added-mass estimate (object or reference frame; SI units).
pub enum Shape {
    /// closed 3D body: volume [m³], second moments ∫ r·rᵀ dV about the centroid [m⁵]
    Solid { v: f64, m2: [[f64; 3]; 3] },
    /// 2D section (lattice plane x–y) extruded over `span`: area [m²], second moments ∫ r·rᵀ dA about the centroid
    /// [m⁴] (z entries zero)
    Section { a: f64, m2: [[f64; 3]; 3], span: f64 },
    /// open 3D surface (shell, plate): area [m²], second moments of the area about its centroid [m⁴]
    Sheet { a: f64, m2: [[f64; 3]; 3] },
    /// 2D line (flag, plate edge-on) of length `l` [m] in the lattice plane, extruded over `span`, along `dir`
    Line2 { l: f64, dir: V3, span: f64 },
    /// 3D slender line (beam) of length `l` and section radius `r` [m] along `dir`
    Line3 { l: f64, r: f64, dir: V3 },
}

/// Translational added mass of a shape along three orthogonal directions and its projected wetted areas there.
#[derive(Clone, Debug)]
pub struct AddedMass {
    pub dirs: [V3; 3],
    /// added mass along `dirs` [kg] (potential flow, unbounded fluid)
    pub m: [f64; 3],
    /// projected wetted area A_p = ∮ (n·e)² dA along `dirs` [m²] (sheets: both faces)
    pub a_p: [f64; 3],
    /// wetted area A_w [m²] (sheets and lines: both faces)
    pub a_w: f64,
    /// plane flow around the shape (2D sections and lines, 3D slender lines): the acoustic bound C = 2, else 4
    pub plane: bool,
}

impl AddedMass {
    /// Largest added mass over the directions [kg].
    pub fn max(&self) -> f64 {
        self.m.iter().copied().fold(0.0, f64::max)
    }
    /// Impulse per unit velocity jump the lattice gives within one exchange, along every direction [kg] (eq. 4.2):
    /// ρ·(β·Δx·A_w + min(c_s·Δt·A_p, C·m_a/ρ) + A_w·√(ν·Δt)). `band`: β (immersed boundary; 0 for a voxelized wall),
    /// `nu`: kinematic viscosity [m²/s].
    pub fn k_imp(&self, rho: f64, nu: f64, dx: f64, c_s: f64, dt: f64, band: f64) -> [f64; 3] {
        let cap = if self.plane { CAP_2D } else { CAP_3D };
        let fixed = rho * self.a_w * (band * dx + (nu.max(0.0) * dt.max(0.0)).sqrt());
        std::array::from_fn(|i| fixed + (rho * c_s * dt * self.a_p[i]).min(cap * self.m[i]))
    }
}

/// Second moments ∫ r·rᵀ dV of a closed mesh about its centroid from the inertia tensor of `fsi::mass_props`.
pub fn second_moments_from_inertia(j: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let h = 0.5 * (j[0][0] + j[1][1] + j[2][2]);
    std::array::from_fn(|i| std::array::from_fn(|k| if i == k { h - j[i][i] } else { -j[i][k] }))
}

/// Area and second moments about the centroid of a closed 2D outline (x–y plane).
pub fn poly_moments(poly: &[[f64; 2]]) -> (f64, [[f64; 3]; 3]) {
    let n = poly.len();
    let (mut a, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let cr = p[0] * q[1] - q[0] * p[1];
        a += 0.5 * cr;
        sx += (p[0] + q[0]) * cr / 6.0;
        sy += (p[1] + q[1]) * cr / 6.0;
        sxx += (p[0] * p[0] + p[0] * q[0] + q[0] * q[0]) * cr / 12.0;
        syy += (p[1] * p[1] + p[1] * q[1] + q[1] * q[1]) * cr / 12.0;
        sxy += (p[0] * q[1] + 2.0 * p[0] * p[1] + 2.0 * q[0] * q[1] + q[0] * p[1]) * cr / 24.0;
    }
    if a.abs() < 1e-300 {
        return (0.0, [[0.0; 3]; 3]);
    }
    let (cx, cy) = (sx / a, sy / a);
    let s = a.signum();
    let aa = a.abs();
    let mut m = [[0.0; 3]; 3];
    m[0][0] = s * sxx - aa * cx * cx;
    m[1][1] = s * syy - aa * cy * cy;
    m[0][1] = s * sxy - aa * cx * cy;
    m[1][0] = m[0][1];
    (aa, m)
}

/// Area and second moments about the centroid of a set of triangles (open surfaces).
pub fn sheet_moments(tris: &[Tri]) -> (f64, [[f64; 3]; 3]) {
    let (mut a, mut c, mut s2) = (0.0, [0.0; 3], [[0.0; 3]; 3]);
    for t in tris {
        let ar = 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0])));
        let s = [t[0][0] + t[1][0] + t[2][0], t[0][1] + t[1][1] + t[2][1], t[0][2] + t[1][2] + t[2][2]];
        a += ar;
        for k in 0..3 {
            c[k] += ar * s[k] / 3.0;
        }
        // ∫_T x_i x_j dA = A/12·(Σ_a x_ai·x_aj + S_i·S_j)
        for i in 0..3 {
            for j in 0..3 {
                let own: f64 = t.iter().map(|p| p[i] * p[j]).sum();
                s2[i][j] += ar / 12.0 * (own + s[i] * s[j]);
            }
        }
    }
    if a <= 0.0 {
        return (0.0, [[0.0; 3]; 3]);
    }
    let c = scale(c, 1.0 / a);
    (a, std::array::from_fn(|i| std::array::from_fn(|j| s2[i][j] - a * c[i] * c[j])))
}

/// Projected wetted area Σ (a·n·e)²/|a·n| of oriented area elements (area × unit normal) along `e`.
fn projected(elems: &[V3], e: V3) -> f64 {
    elems
        .iter()
        .map(|an| {
            let a = norm(*an);
            if a > 0.0 { dot(*an, e).powi(2) / a } else { 0.0 }
        })
        .sum()
}

/// Wetted area Σ|a·n| of oriented area elements.
fn wetted(elems: &[V3]) -> f64 {
    elems.iter().map(|an| norm(*an)).sum()
}

/// Translational added mass of the equivalent ellipsoid (3D) or ellipse (2D) of a shape in a fluid of density
/// `rho`, along its principal axes (potential-flow added mass of an ellipsoid: Lamb 1932, Hydrodynamics §114–115; Newman
/// 1977, Marine Hydrodynamics §4.13). `elems`: oriented area elements of the wetted surface (area ×
/// outward normal, 2D: length × normal × span) for the projected areas; sheets and 2D lines count both faces.
pub fn estimate(shape: &Shape, rho: f64, elems: &[V3]) -> AddedMass {
    let z = [0.0, 0.0, 1.0];
    match *shape {
        Shape::Solid { v, m2 } => {
            let (ev, dirs) = sym_eig3(m2);
            // a_i = √(5⟨x_i²⟩) (an ellipsoid has ⟨x_i²⟩ = a_i²/5)
            let a = ev.map(|x| (5.0 * x.max(0.0) / v.max(1e-300)).sqrt().max(1e-12));
            let k = ellipsoid_coeffs(a);
            AddedMass {
                dirs,
                m: k.map(|ki| rho * v * ki),
                a_p: dirs.map(|e| projected(elems, e)),
                a_w: wetted(elems),
                plane: false,
            }
        }
        Shape::Sheet { a, m2 } => {
            let (ev, dirs) = sym_eig3(m2);
            // in-plane semi-axes a_i = √(4⟨x_i²⟩) (an ellipse has ⟨x_i²⟩ = a_i²/4); the flat ellipsoid's added mass is
            // finite as a₃ → 0 (V·k₃ → (4/3)π·a₁a₂·a₃·α₃/(α₁ + α₂))
            let s: [f64; 3] = ev.map(|x| (4.0 * x.max(0.0) / a.max(1e-300)).sqrt());
            let amax = s[1].max(s[2]).max(1e-12);
            let ax = [s[0].max(1e-6 * amax), s[1].max(1e-6 * amax), s[2].max(1e-6 * amax)];
            let k = ellipsoid_coeffs(ax);
            let vol = 4.0 / 3.0 * PI * ax[0] * ax[1] * ax[2];
            AddedMass {
                dirs,
                m: k.map(|ki| rho * vol * ki),
                a_p: dirs.map(|e| 2.0 * projected(elems, e)),
                a_w: 2.0 * wetted(elems).max(a),
                plane: false,
            }
        }
        Shape::Section { a, m2, span } => {
            let (ev, dirs) = sym_eig3(m2);
            // dirs[0] is z (zero moment); in-plane principal axes dirs[1], dirs[2] with semi-axes √(4⟨x²⟩)
            let s1 = (4.0 * ev[1].max(0.0) / a.max(1e-300)).sqrt();
            let s2 = (4.0 * ev[2].max(0.0) / a.max(1e-300)).sqrt();
            // an ellipse translating along one axis moves ρπ·(the other semi-axis)² per unit span
            let m = [0.0, rho * PI * s2 * s2 * span, rho * PI * s1 * s1 * span];
            AddedMass { dirs, m, a_p: dirs.map(|e| projected(elems, e)), a_w: wetted(elems), plane: true }
        }
        Shape::Line2 { l, dir, span } => {
            let t = {
                let n = norm([dir[0], dir[1], 0.0]);
                if n > 0.0 { [dir[0] / n, dir[1] / n, 0.0] } else { [1.0, 0.0, 0.0] }
            };
            let nrm = [-t[1], t[0], 0.0];
            // flat plate of half chord l/2: ρπ(l/2)² per unit span normal to it, none along it
            AddedMass {
                dirs: [nrm, t, z],
                m: [rho * PI * 0.25 * l * l * span, 0.0, 0.0],
                a_p: [2.0 * l * span, 0.0, 0.0],
                a_w: 2.0 * l * span,
                plane: true,
            }
        }
        Shape::Line3 { l, r, dir } => {
            let t = if norm(dir) > 0.0 { scale(dir, 1.0 / norm(dir)) } else { [1.0, 0.0, 0.0] };
            let e1 = if t[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let n1 = {
                let c = cross(t, e1);
                scale(c, 1.0 / norm(c))
            };
            let n2 = cross(t, n1);
            // circular cylinder: ρπr² per unit length across it; projected area πrL
            let mc = rho * PI * r * r * l;
            AddedMass {
                dirs: [n1, n2, t],
                m: [mc, mc, 0.0],
                a_p: [PI * r * l, PI * r * l, 0.0],
                a_w: 2.0 * PI * r * l,
                plane: true,
            }
        }
    }
}

/// Result of the stability check of one object.
#[derive(Clone, Debug)]
pub struct Stability {
    /// largest added mass [kg], ratio r = m_a/m_s, one-exchange impulse ratio r_imp = k_imp/m_s (the slope of the
    /// interface map of the strong coupling: its first relaxation 1/(1 + r_imp)) and the feedback ratio
    /// r₀ = κ·k_imp/m_s of the staggered scheme (worst direction)
    pub m_a: f64,
    pub r: f64,
    pub r_imp: f64,
    pub r0: f64,
    /// largest stable load relaxation 2/(1 + r₀) (capped at 1)
    pub omega_max: f64,
    /// the warning fires: ω·(1 + r₀) ≥ 1.6 (20 % margin)
    pub warn: bool,
}

/// Stability of the staggered coupling of an object of mass `m_s` [kg] with load relaxation `omega` (eq. 4.2).
/// `fe`: an FE part (its first wet mode carries up to 1.1 × the rigid share). `ibm`: immersed boundary (detailed
/// coupling, its forcing band counts); `dim3`: 3D lattice. `rho`, `nu`: fluid density [kg/m³] and kinematic viscosity
/// [m²/s]; `dx`, `dt_lbm`: cell size [m] and LBM step [s]; `dt`: study step [s].
pub fn stability(
    am: &AddedMass,
    m_s: f64,
    fe: bool,
    ibm: bool,
    dim3: bool,
    rho: f64,
    nu: f64,
    dx: f64,
    dt_lbm: f64,
    dt: f64,
    omega: f64,
) -> Stability {
    let c_s = dx / (3f64.sqrt() * dt_lbm);
    let f = if fe { FE_MODE_FACTOR } else { 1.0 };
    let band = if !ibm {
        0.0
    } else if dim3 {
        BAND_3D
    } else {
        BAND_2D
    };
    // a call spans whole LBM steps (at least one)
    let t_call = dt.max(dt_lbm);
    let k = am.k_imp(rho, nu, dx, c_s, t_call, band);
    let m_s = m_s.max(1e-300);
    let r = f * am.max() / m_s;
    let r_imp = f * k.iter().copied().fold(0.0, f64::max) / m_s;
    let r0 = KAPPA * r_imp;
    Stability { m_a: am.max(), r, r_imp, r0, omega_max: (2.0 / (1.0 + r0)).min(1.0), warn: omega * (1.0 + r0) >= 1.6 }
}

/// Largest study step [s], a whole number of LBM steps (at least one), at which the feedback ratio r₀ of the object stays
/// within `r0_max` (r₀ grows with the step, so this is a bisection), searched up to `dt_max`; the arguments are those of
/// [`stability`]. `None` when one LBM step already exceeds `r0_max`.
pub fn max_step(
    am: &AddedMass,
    m_s: f64,
    fe: bool,
    ibm: bool,
    dim3: bool,
    rho: f64,
    nu: f64,
    dx: f64,
    dt_lbm: f64,
    dt_max: f64,
    r0_max: f64,
) -> Option<f64> {
    let r0 = |n: u64| stability(am, m_s, fe, ibm, dim3, rho, nu, dx, dt_lbm, n as f64 * dt_lbm, 1.0).r0;
    if r0(1) > r0_max {
        return None;
    }
    let (mut lo, mut hi) = (1u64, ((dt_max / dt_lbm).ceil() as u64).max(1));
    if r0(hi) <= r0_max {
        return Some(hi as f64 * dt_lbm);
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if r0(mid) <= r0_max { lo = mid } else { hi = mid }
    }
    Some(lo as f64 * dt_lbm)
}

// ----------------------------------------------------------------------------------------- interface updates

/// Interface update of the strongly coupled step: the guess x (interface velocities held by the lattice during the
/// call) and the structure's answer x̃ = H(x) (the velocities at the end of the Chrono step) give the next guess.
pub enum Update {
    /// Aitken's dynamic relaxation (Küttler & Wall 2008): x_{k+1} = x_k + ω_k·r_k,
    /// ω_k = −ω_{k−1}·r_{k−1}ᵀ(r_k − r_{k−1}) / ‖r_k − r_{k−1}‖²
    Aitken { omega0: f64, omega: f64, r_prev: Option<Vec<f64>> },
    /// Interface quasi-Newton with an inverse Jacobian from a least-squares model (Degroote, Bathe & Vierendeels
    /// 2009): V = [Δr], W = [Δx̃] of the iterations of this step, c = argmin ‖V·c + r_k‖, x_{k+1} = x̃_k + W·c
    IqnIls { omega0: f64, r_hist: Vec<Vec<f64>>, xt_hist: Vec<Vec<f64>> },
}

impl Update {
    /// `fe`: interface of FE nodes (IQN-ILS), else Aitken. `omega0`: relaxation of the first iteration (the optimal
    /// constant relaxation 1/(1 + r₀) of the one-degree-of-freedom model is a good start).
    pub fn new(fe: bool, omega0: f64) -> Update {
        let omega0 = omega0.clamp(0.02, 1.0);
        if fe {
            Update::IqnIls { omega0, r_hist: vec![], xt_hist: vec![] }
        } else {
            Update::Aitken { omega0, omega: omega0, r_prev: None }
        }
    }

    /// Forgets the iterations of the previous step.
    pub fn reset(&mut self) {
        match self {
            Update::Aitken { omega0, omega, r_prev } => {
                *omega = *omega0;
                *r_prev = None;
            }
            Update::IqnIls { r_hist, xt_hist, .. } => {
                r_hist.clear();
                xt_hist.clear();
            }
        }
    }

    /// Next guess from the guess `x` and the structure's answer `xt`.
    pub fn next(&mut self, x: &[f64], xt: &[f64]) -> Vec<f64> {
        let r: Vec<f64> = xt.iter().zip(x).map(|(a, b)| a - b).collect();
        match self {
            Update::Aitken { omega, r_prev, .. } => {
                if let Some(rp) = r_prev.as_ref() {
                    let d: Vec<f64> = r.iter().zip(rp).map(|(a, b)| a - b).collect();
                    let dd: f64 = d.iter().map(|v| v * v).sum();
                    if dd > 0.0 {
                        let num: f64 = rp.iter().zip(&d).map(|(a, b)| a * b).sum();
                        let w = -*omega * num / dd;
                        // keep the sign and a sane size (a secant through two nearly equal residuals)
                        *omega = if w.is_finite() { w.clamp(-2.0, 2.0) } else { *omega };
                    }
                }
                *r_prev = Some(r.clone());
                x.iter().zip(&r).map(|(a, b)| a + *omega * b).collect()
            }
            Update::IqnIls { omega0, r_hist, xt_hist } => {
                r_hist.push(r.clone());
                xt_hist.push(xt.to_vec());
                let k = r_hist.len();
                if k < 2 {
                    return x.iter().zip(&r).map(|(a, b)| a + *omega0 * b).collect();
                }
                // differences to the newest iterate, newest first
                let cols: Vec<(Vec<f64>, Vec<f64>)> = (0..k - 1)
                    .rev()
                    .map(|i| {
                        let v: Vec<f64> = r_hist[k - 1].iter().zip(&r_hist[i]).map(|(a, b)| a - b).collect();
                        let w: Vec<f64> = xt_hist[k - 1].iter().zip(&xt_hist[i]).map(|(a, b)| a - b).collect();
                        (v, w)
                    })
                    .collect();
                let neg_r: Vec<f64> = r.iter().map(|v| -v).collect();
                let c = least_squares(&cols.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), &neg_r);
                let mut out = xt.to_vec();
                for (ci, (_, w)) in c.iter().zip(&cols) {
                    for (o, wi) in out.iter_mut().zip(w) {
                        *o += ci * wi;
                    }
                }
                out
            }
        }
    }
}

/// Momentum and angular-momentum impulse that the fluid enclosed by a closed immersed-boundary surface gives the
/// structure in one call of the lattice (momentum of the enclosed fluid measured on the lattice, as Kempe & Fröhlich 2012, JCP 231:3663 and Breugem 2012,
/// JCP 231:4469), lattice units in the box frame.
///
/// `ibmp`: the helper's `IBMP` values `[V, P₀, L₀, P₁, L₁]`, the enclosed volume and the momentum and angular momentum
/// of the enclosed fluid at the start and the end of the call (L about the moving reference point c₀ + v·k, k the LBM
/// steps since the upload); `c0`, `v`: reference point and its velocity of the upload; `n`: LBM steps of the call;
/// `prev`: (P₁, L₁ about the lattice origin) of the previous call that stepped the lattice, updated here.
///
/// Conserved is the momentum of the structure and the fluid outside it, Π = m_s·v + M − P_enc (M: all fluid,
/// including the enclosed fluid that the markers force to move with the structure). Per call the markers give the
/// lattice −F·n (F: the helper's `IBMT`, force on the structure) and the structure gets F·n + J. Π holds exactly
/// when J = P₁ − P₁' (P₁': end of the previous call): the J of successive calls telescope. J = P₁ − P₀ of the call alone
/// misses P₀ − P₁', the fluid the re-upload at the new pose takes into or gives out of the enclosed set between two
/// calls. Angular momentum: L_abs = L + c × P about the lattice origin, so that ΣJ_L telescopes too; the torque
/// impulse is returned about the reference point of the middle of the call, c_m = c₀ + v·n/2. With P₁' = P₀ this is
/// the rate form of Kempe & Fröhlich (2012) times n: (L₁ − L₀) + v·n × (P₀ + P₁)/2.
pub fn enclosed_impulse(prev: &mut Option<(V3, V3)>, ibmp: &[f64; 13], c0: V3, v: V3, n: f64) -> (V3, V3) {
    let e = ibmp;
    let (p0, l0, p1, l1) = ([e[1], e[2], e[3]], [e[4], e[5], e[6]], [e[7], e[8], e[9]], [e[10], e[11], e[12]]);
    let c1 = add(c0, scale(v, n));
    let cm = add(c0, scale(v, 0.5 * n));
    let l1_abs = add(l1, cross(c1, p1));
    let (pp, lp) = prev.unwrap_or((p0, add(l0, cross(c0, p0))));
    *prev = Some((p1, l1_abs));
    let jp = sub(p1, pp);
    (jp, sub(sub(l1_abs, lp), cross(cm, jp)))
}

/// Least-squares coefficients c minimizing ‖Σ c_j·a_j − b‖ (modified Gram–Schmidt QR; columns that are nearly
/// dependent on the previous ones get 0).
pub fn least_squares(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let m = a.len();
    let n0 = a.first().map(|c| l2(c)).unwrap_or(0.0);
    // kept columns: their index, orthonormal vector and column of R (entries 0 ..= t)
    let mut kept: Vec<(usize, Vec<f64>, Vec<f64>)> = vec![];
    for (j, col) in a.iter().enumerate() {
        let mut v = col.clone();
        let mut rcol = Vec::with_capacity(kept.len() + 1);
        for (_, qi, _) in &kept {
            let p: f64 = qi.iter().zip(&v).map(|(x, y)| x * y).sum();
            rcol.push(p);
            for (vv, qq) in v.iter_mut().zip(qi) {
                *vv -= p * qq;
            }
        }
        let nv = l2(&v);
        if nv > 1e-10 * n0.max(1e-300) {
            rcol.push(nv);
            kept.push((j, v.iter().map(|x| x / nv).collect(), rcol));
        }
    }
    // R·y = Qᵀb (R[t][u] = column u's entry t), back substitution
    let nk = kept.len();
    let qb: Vec<f64> = kept.iter().map(|(_, qi, _)| qi.iter().zip(b).map(|(x, y)| x * y).sum()).collect();
    let mut y = vec![0.0; nk];
    for t in (0..nk).rev() {
        let mut s = qb[t];
        for u in t + 1..nk {
            s -= kept[u].2[t] * y[u];
        }
        y[t] = s / kept[t].2[t];
    }
    let mut c = vec![0.0; m];
    for (t, (j, _, _)) in kept.iter().enumerate() {
        c[*j] = y[t];
    }
    c
}

/// Euclidean norm.
pub fn l2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Estimates the linearized aerodynamic drag impedance `d_imp` [N·s/m] for Robin-stabilized
/// explicit fluid–structure substepping of a rigid body of mass `m` [kg] over CFD exchange
/// interval `dt` [s]:
///
/// ```text
/// f_resist = max(0, −F_fluid · v_rel / ‖v_rel‖)
/// d_imp    = clamp(f_resist / ‖v_rel‖, 0, 2 m / dt)
/// ```
///
/// Active only when `‖v_rel‖ > 1e-4` m/s, `m > 0`, `dt > 0`, and the explicit drag stiffness
/// number `dt · d_imp / m > 0.25`; otherwise returns `0.0`.
pub fn drag_impedance(f_fluid: V3, v_rel: V3, m: f64, dt: f64) -> f64 {
    if !(m > 0.0 && dt > 0.0 && m.is_finite() && dt.is_finite()) {
        return 0.0;
    }
    let v_mag = norm(v_rel);
    if !(v_mag > 1e-4 && v_mag.is_finite()) {
        return 0.0;
    }
    let f_resist = -dot(f_fluid, v_rel) / v_mag;
    if !(f_resist > 0.0 && f_resist.is_finite()) {
        return 0.0;
    }
    let d_imp = (f_resist / v_mag).clamp(0.0, 2.0 * m / dt);
    if dt * d_imp / m > 0.25 { d_imp } else { 0.0 }
}

/// Evaluates the Robin-stabilized fluid force `F_apply = F_fluid + d_eff · (v_pred − v_cur)` [N]
/// during a mechanical substep `dt_sub` [s] on a rigid body of mass `m` [kg].
///
/// At `v_cur == v_pred`, `F_apply == F_fluid` identically. When the body accelerates away from
/// `v_pred`, the impedance term opposes velocity growth and uses the exact exponential substep
/// average `d_eff = (m / dt_sub)(1 − exp(−d_imp dt_sub / m))` whenever `d_imp dt_sub / m > 0.05`
/// so stiff drag substeps remain strictly passive without overshoot.
pub fn robin_drag_force(f_fluid: V3, v_pred: V3, v_cur: V3, d_imp: f64, m: f64, dt_sub: f64) -> V3 {
    if !(d_imp > 0.0 && d_imp.is_finite()) {
        return f_fluid;
    }
    let d_eff = if m > 0.0 && dt_sub > 0.0 {
        let ratio = (d_imp * dt_sub / m).min(50.0);
        if ratio > 0.05 { (m / dt_sub) * (1.0 - (-ratio).exp()) } else { d_imp }
    } else {
        d_imp
    };
    add(f_fluid, scale(sub(v_pred, v_cur), d_eff))
}

#[cfg(test)]
mod tests {
    #[test]
    fn enclosed_impulse_telescopes_and_reduces_to_the_rate_form() {
        use super::super::geom::{add, cross, scale, sub};
        let e = |p0: [f64; 3], l0: [f64; 3], p1: [f64; 3], l1: [f64; 3]| -> [f64; 13] {
            [9.0, p0[0], p0[1], p0[2], l0[0], l0[1], l0[2], p1[0], p1[1], p1[2], l1[0], l1[1], l1[2]]
        };
        let (c0, v, n) = ([10.0, 20.0, 30.0], [0.01, -0.02, 0.03], 4.0);
        let (p0, l0, p1, l1) = ([0.1, 0.2, -0.3], [1.0, -2.0, 0.5], [0.15, 0.1, -0.2], [0.7, -1.5, 0.9]);
        // first call: the rate form of Kempe & Fröhlich times n
        let mut prev = None;
        let (jp, jl) = super::enclosed_impulse(&mut prev, &e(p0, l0, p1, l1), c0, v, n);
        let want = add(sub(l1, l0), cross(scale(v, n), scale(add(p0, p1), 0.5)));
        for k in 0..3 {
            assert!(
                (jp[k] - (p1[k] - p0[k])).abs() < 1e-12 && (jl[k] - want[k]).abs() < 1e-12,
                "{jp:?} {jl:?} {want:?}"
            );
        }
        // second call from a shifted pose: the momentum impulses add up to P₁ − P₀ of the first call's start, and the
        // angular impulses (moved to the origin) to the change of the absolute angular momentum
        let c0b = add(c0, scale(v, n + 0.3));
        let (p0b, l0b, p1b, l1b) = ([0.17, 0.12, -0.25], [0.6, -1.4, 1.0], [0.2, 0.05, -0.1], [0.4, -1.0, 1.2]);
        let (jpb, jlb) = super::enclosed_impulse(&mut prev, &e(p0b, l0b, p1b, l1b), c0b, v, n);
        let cm = |c: [f64; 3]| add(c, scale(v, 0.5 * n));
        let tot_l = add(add(jl, cross(cm(c0), jp)), add(jlb, cross(cm(c0b), jpb)));
        let want_l = sub(add(l1b, cross(add(c0b, scale(v, n)), p1b)), add(l0, cross(c0, p0)));
        for k in 0..3 {
            assert!((jp[k] + jpb[k] - (p1b[k] - p0[k])).abs() < 1e-12, "momentum does not telescope");
            assert!((tot_l[k] - want_l[k]).abs() < 1e-12, "angular momentum does not telescope: {tot_l:?} {want_l:?}");
        }
    }

    use super::*;

    #[test]
    fn sphere_and_disk() {
        // sphere: k = 1/2
        let k = ellipsoid_coeffs([1.0, 1.0, 1.0]);
        assert!((k[0] - 0.5).abs() < 1e-9);
        // 5:1 prolate spheroid (Lamb): 0.0591 along the axis, 0.8943 across
        let k = ellipsoid_coeffs([5.0, 1.0, 1.0]);
        assert!((k[0] - 0.0591).abs() < 5e-4 && (k[1] - 0.8943).abs() < 5e-4, "{k:?}");
        // circular disk of radius R: 8/3·ρR³ normal to it
        let r = 1.0;
        let a = 1e-7;
        let k = ellipsoid_coeffs([r, r, a]);
        let m = 4.0 / 3.0 * PI * r * r * a * k[2];
        assert!((m - 8.0 / 3.0).abs() < 1e-4, "{m}");
    }

    #[test]
    fn one_exchange_impulse_of_a_sphere() {
        // sphere of radius 6 cells, lattice units (ρ = Δx = Δt_LBM = 1, ν = 0.01): k_imp/A_w = 0.75 + (1/√3)/3 + 0.1 =
        // 1.042 at one LBM step (helper: 0.91), 1.720 at four (helper: 1.76) (k0_impulse.py)
        let r = 6.0;
        let mesh = super::super::geom::sphere_mesh(r, 48);
        let elems: Vec<V3> = mesh.iter().map(|t| scale(cross(sub(t[1], t[0]), sub(t[2], t[0])), 0.5)).collect();
        let v = 4.0 / 3.0 * PI * r * r * r;
        let am = estimate(
            &Shape::Solid {
                v,
                m2: [[v * r * r / 5.0, 0.0, 0.0], [0.0, v * r * r / 5.0, 0.0], [0.0, 0.0, v * r * r / 5.0]],
            },
            1.0,
            &elems,
        );
        let aw = 4.0 * PI * r * r;
        for (n, want) in [(1.0, 1.042), (4.0, 1.720)] {
            let k = am.k_imp(1.0, 0.01, 1.0, 1.0 / 3f64.sqrt(), n, BAND_3D);
            assert!((k[0] / aw - want).abs() < 0.01, "n = {n}: {} vs {want}", k[0] / aw);
        }
        // staggered limit (relaxation 1) at one LBM step: m_s ≈ 0.36 ρV (helper: unstable at 0.3, stable at 0.5)
        let st = |ms: f64| stability(&am, ms * v, false, true, true, 1.0, 0.01, 1.0, 1.0, 1.0, 1.0);
        assert!((st(1.0).r0 - 0.364).abs() < 0.01, "{}", st(1.0).r0);
        assert!(st(0.2).warn && !st(1.0).warn);
    }

    #[test]
    fn floating_cylinder_step_limit() {
        // R = 35 mm cylinder (ρ_b = 750) in water on 5 mm cells, 8.834e-5 s per LBM step (cfd_floating_buoy_2d): r₀ is
        // 1.1 at 1 ms (stable on the helper) and 2.0 at 2 ms (unstable at every load relaxation)
        let (r, rho, nu, dx, dtl) = (0.035, 1000.0, 0.015, 0.005, 8.834e-5);
        let poly: Vec<[f64; 2]> = (0..64)
            .map(|i| {
                let a = 2.0 * PI * i as f64 / 64.0;
                [r * a.cos(), r * a.sin()]
            })
            .collect();
        let (a, m2) = poly_moments(&poly);
        let elems: Vec<V3> = (0..poly.len())
            .map(|i| {
                let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
                [q[1] - p[1], -(q[0] - p[0]), 0.0]
            })
            .collect();
        let am = estimate(&Shape::Section { a, m2, span: 1.0 }, rho, &elems);
        let ms = 750.0 * a;
        let r0 = |dt: f64| stability(&am, ms, false, false, false, rho, nu, dx, dtl, dt, 0.4).r0;
        assert!((r0(1e-3) - 1.1).abs() < 0.1 && (r0(2e-3) - 2.0).abs() < 0.15, "{} {}", r0(1e-3), r0(2e-3));
        let dt = max_step(&am, ms, false, false, false, rho, nu, dx, dtl, 0.01, R0_VOF_BODY).unwrap();
        assert!(dt > 1e-3 && dt < 2e-3 && r0(dt) <= R0_VOF_BODY && r0(dt + dtl) > R0_VOF_BODY, "{dt}");
        assert!(max_step(&am, ms, false, false, false, rho, nu, dx, dtl, 0.01, 0.0).is_none());
    }

    #[test]
    fn aitken_linear_one_dof() {
        // H(x) = 1 − 3x (k₀/m_s = 3): the plain fixed point diverges, Aitken converges to 0.25
        let h = |x: f64| 1.0 - 3.0 * x;
        let mut u = Update::new(false, 0.25);
        let mut x = vec![0.0];
        for _ in 0..4 {
            let xt = vec![h(x[0])];
            x = u.next(&x, &xt);
        }
        assert!((x[0] - 0.25).abs() < 1e-9, "{x:?}");
    }

    #[test]
    fn iqn_linear_system() {
        // x̃ = b − K·x with K symmetric positive (added mass of 3 modes): IQN-ILS solves it in ≤ n + 1 iterations
        let k = [[2.0, 0.5, 0.0], [0.5, 4.0, 1.0], [0.0, 1.0, 8.0]];
        let b = [1.0, 2.0, 3.0];
        let h =
            |x: &[f64]| -> Vec<f64> { (0..3).map(|i| b[i] - (0..3).map(|j| k[i][j] * x[j]).sum::<f64>()).collect() };
        let mut u = Update::new(true, 0.1);
        let mut x = vec![0.0; 3];
        let mut res = 1.0;
        for _ in 0..6 {
            let xt = h(&x);
            res = l2(&xt.iter().zip(&x).map(|(a, c)| a - c).collect::<Vec<_>>());
            if res < 1e-10 {
                break;
            }
            x = u.next(&x, &xt);
        }
        assert!(res < 1e-8, "{res}");
    }

    #[test]
    fn robin_drag_impedance_stabilizes_light_body() {
        // Light body m = 0.01 kg moving in still air at v = 2 m/s with drag F = -0.2 N (d = 0.1 N*s/m),
        // coarse CFD step dt = 0.05 s -> dt*d/m = 0.5 > 0.25.
        let m = 0.01;
        let dt = 0.05;
        let f_fluid = [-0.2, 0.0, 0.0];
        let v_pred = [2.0, 0.0, 0.0];
        let d_imp = drag_impedance(f_fluid, v_pred, m, dt);
        assert!((d_imp - 0.1).abs() < 1e-12, "d_imp = {d_imp}");
        // At v_cur == v_pred, Robin force matches exact F_fluid.
        let f_same = robin_drag_force(f_fluid, v_pred, v_pred, d_imp, m, 0.001);
        assert!((f_same[0] - f_fluid[0]).abs() < 1e-12);
        // As body slows to rest (v_cur = 0), Robin drag vanishes instead of reversing velocity.
        let f_rest = robin_drag_force(f_fluid, v_pred, [0.0, 0.0, 0.0], d_imp, m, 0.001);
        assert!(f_rest[0].abs() < 1e-12, "f_rest = {f_rest:?}");
        // Heavy body (dt*d/m = 0.05 <= 0.25) stays inactive.
        assert_eq!(drag_impedance(f_fluid, v_pred, 0.1, dt), 0.0);
        // Non-dissipative force aligned with v_rel stays inactive.
        assert_eq!(drag_impedance([0.2, 0.0, 0.0], v_pred, m, dt), 0.0);
    }

    #[test]
    fn robin_drag_exponential_limiter_is_passive_and_clamps_impedance() {
        // Upper clamp: huge drag force yields d_imp capped at 2*m/dt.
        let (m, dt) = (0.02, 0.01);
        let d_cap = drag_impedance([-500.0, 0.0, 0.0], [1.0, 0.0, 0.0], m, dt);
        assert!((d_cap - 2.0 * m / dt).abs() < 1e-12, "d_cap = {d_cap}");

        // Invalid / degenerate inputs safely return 0.
        assert_eq!(drag_impedance([-10.0, 0.0, 0.0], [1e-6, 0.0, 0.0], m, dt), 0.0);
        assert_eq!(drag_impedance([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, dt), 0.0);
        assert_eq!(drag_impedance([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], m, 0.0), 0.0);
        assert_eq!(drag_impedance([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], m, dt), 0.0);

        // Stiff substep: d_imp * dt_sub / m = 2.0 > 0.05 triggers exact exponential substep average
        // d_eff = (m / dt_sub) * (1 - exp(-2)), keeping one-step velocity update strictly passive
        // (no sign reversal when v_cur overshoots v_pred).
        let dt_sub = 0.01;
        let d_imp = 4.0; // ratio = 4 * 0.01 / 0.02 = 2.0
        let f_fluid = [-8.0, 0.0, 0.0];
        let v_pred = [2.0, 0.0, 0.0];
        let v_cur = [3.0, 0.0, 0.0];
        let d_eff_want = (m / dt_sub) * (1.0 - (-2.0_f64).exp());
        let f_got = robin_drag_force(f_fluid, v_pred, v_cur, d_imp, m, dt_sub);
        let f_want = f_fluid[0] + d_eff_want * (v_pred[0] - v_cur[0]);
        assert!((f_got[0] - f_want).abs() < 1e-12 && f_got[1] == 0.0 && f_got[2] == 0.0, "{f_got:?} vs {f_want}");
        // Exact single-substep passive decay check: with pure linear drag F_fluid = -d_imp * v_pred,
        // starting from v_cur = 0 yields dv = (dt_sub / m) * (F_fluid + d_eff * v_pred) opposing overshoots,
        // and starting from v_cur = 2 * v_pred gives |v_next - v_pred| <= |v_cur - v_pred|.
        let f_lin = [-d_imp * v_pred[0], 0.0, 0.0];
        let f_zero = robin_drag_force(f_lin, v_pred, [0.0, 0.0, 0.0], d_imp, m, dt_sub);
        assert!(f_zero[0] < 0.0 && f_zero[0] > f_lin[0], "exponential limiter softens stiff drag: {f_zero:?}");
        // Inactive impedance returns f_fluid untouched.
        assert_eq!(robin_drag_force(f_fluid, v_pred, v_cur, 0.0, m, dt_sub), f_fluid);
    }
}

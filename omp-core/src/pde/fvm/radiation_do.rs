//! Discrete-ordinates (DO) radiative transfer on unstructured finite-volume meshes (2D and 3D):
//! S_N quadratures, the step (upwind) spatial scheme, gray, weighted-sum-of-gray-gases and banded
//! non-gray media, diffuse gray walls, specular symmetry planes, and the radiative source of the
//! energy equation.
//!
//! # Equations
//!
//! Radiative transfer equation of band j along direction ŝ, isotropic scattering
//! (Modest 2013, *Radiative Heat Transfer*, 3rd ed., eq. 9.24):
//!
//! ```text
//!   ŝ·∇I_j + (κ_j + σ_s) I_j = κ_j a_j(T) σT⁴/π + σ_s G_j/(4π),    G_j = ∫ I_j dΩ
//! ```
//!
//! I [W/(m²·sr)], κ_j absorption coefficient [1/m], σ_s scattering coefficient [1/m], a_j(T) the
//! fraction of the blackbody emissive power σT⁴ carried by band j (1 for a gray medium).
//! The divergence of the radiative flux and the energy-equation source are
//!
//! ```text
//!   ∇·q_r = Σ_j κ_j (4 a_j σT⁴ − G_j)  [W/m³],    S_rad = −∇·q_r
//! ```
//!
//! # Angular discretisation
//!
//! * Level-symmetric S_N (N = 2, 4, 6, 8; N(N+2) directions in 3D): direction cosines and weights
//!   of Lathrop & Carlson (1965, LA-3186) as tabulated by Modest 2013, Table 16.1 (weights
//!   normalised to Σ w = 4π, which they satisfy to 4·10⁻⁷).
//! * Product quadrature: Gauss–Legendre in the polar cosine × uniform azimuth (any order, positive
//!   weights; reduces the ray effect of S_N on 2D problems).
//!
//! In 2D (cells extruded in z, infinite in z) only directions with s_z > 0 are kept and their
//! weights doubled: the intensity is symmetric in s_z.
//!
//! # Spatial discretisation
//!
//! Step scheme (Chai, Lee & Patankar 1994, J. Thermophys. Heat Transfer 8:419): the
//! face intensity is the upwind cell value,
//!
//! ```text
//!   Σ_{f out} (ŝ·S_f) I_P + Σ_{f in} (ŝ·S_f) I_up + (κ + σ_s) V I_P = (κ I_b + σ_s G/4π) V
//! ```
//!
//! positive and first-order accurate. Cells are swept in the order of ŝ·x_c (exact in one sweep on
//! meshes where that order is a valid upwind order, Gauss–Seidel otherwise); scattering and wall
//! reflection are converged by source iteration.
//!
//! # Boundaries
//!
//! * Diffuse gray wall of emissivity ε at T_w: leaving intensity I_w = (ε a_j(T_w) σT_w⁴ + (1−ε) q_in)/h
//!   with q_in = Σ_{ŝ·n>0} w ŝ·n I and h = Σ_{ŝ·n<0} w |ŝ·n| (= π to quadrature accuracy); the
//!   division by the discrete h makes the emitted plus reflected flux exact, so the energy balance
//!   of the discrete system closes to round-off (Σ ∇·q V = Σ q_wall A).
//! * Open boundary: black at the external temperature.
//! * Symmetry: specular reflection, I(ŝ) = I(ŝ − 2(ŝ·n)n) (exact for coordinate-aligned planes, the
//!   quadratures being symmetric about them; nearest direction otherwise).
//!
//! # Non-gray models
//!
//! * Weighted sum of gray gases (Hottel & Sarofim 1967; Smith, Shen & Friedman 1982, J. Heat
//!   Transfer 104:602, Table of coefficients): gray gases j with κ_j = k_j (p_w + p_c) and
//!   a_j(T) = Σ_k b_jk T^k plus a transparent gas with a₀ = 1 − Σ a_j. The RTE is solved per gas
//!   (Modest 2013, §20.9).
//! * Banded (box) model: constant κ in wavelength bands, a_j(T) = F(λ_{j+1}T) − F(λ_j T) with the
//!   blackbody fraction F of Chang & Rhee (1984, Int. Commun. Heat Mass Transfer 11:451),
//!   Modest 2013, eqs. 1.23 – 1.24.
//!
//! Walls are gray (the same ε in every band), the usual simplification of the WSGG model.

use super::mesh::{Mesh, V3, dot, norm, scale, sub};

/// Stefan–Boltzmann constant [W/(m²·K⁴)] (CODATA 2018).
pub const SIGMA_SB: f64 = 5.670374419e-8;
/// Second radiation constant c₂ = h c / k_B [m·K].
pub const C2: f64 = 1.438776877e-2;

/// Angular quadrature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quadrature {
    /// level-symmetric S_N, N ∈ {2, 4, 6, 8}
    LevelSymmetric(usize),
    /// Gauss–Legendre polar (n_polar, even in 2D) × uniform azimuth (n_azimuth)
    Product { n_polar: usize, n_azimuth: usize },
}

/// Discrete directions (unit vectors) and weights [sr].
#[derive(Clone, Debug)]
pub struct Directions {
    pub s: Vec<V3>,
    pub w: Vec<f64>,
}

/// Gauss–Legendre nodes and weights on [−1, 1] (Newton on P_n).
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 0 {
                1.0
            } else if n == 1 {
                z
            } else {
                p1
            };
            let pm = if n == 1 { 1.0 } else { p0 };
            dp = n as f64 * (z * pn - pm) / (z * z - 1.0);
            let dz = pn / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x[i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
    }
    (x, w)
}

fn permutations(c: [usize; 3]) -> Vec<[usize; 3]> {
    let p = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let mut out: Vec<[usize; 3]> = Vec::new();
    for q in p {
        let v = [c[q[0]], c[q[1]], c[q[2]]];
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Directions of a quadrature for a mesh of dimension `dim` (2D: s_z > 0 only, doubled weights).
pub fn directions(q: Quadrature, dim: usize) -> Result<Directions, String> {
    let mut s: Vec<V3> = Vec::new();
    let mut w: Vec<f64> = Vec::new();
    match q {
        Quadrature::LevelSymmetric(n) => {
            // octant points: classes of index triples into mu, with the class weight
            let (mu, cls): (Vec<f64>, Vec<([usize; 3], f64)>) = match n {
                2 => (vec![0.577_350_3], vec![([0, 0, 0], std::f64::consts::FRAC_PI_2)]),
                4 => (vec![0.295_875_9, 0.908_248_3], vec![([0, 0, 1], std::f64::consts::PI / 6.0)]),
                6 => (
                    vec![0.183_867_0, 0.695_051_4, 0.965_601_3],
                    vec![([0, 0, 2], 0.160_951_7), ([0, 1, 1], 0.362_646_9)],
                ),
                8 => (
                    vec![0.142_255_5, 0.577_350_3, 0.804_008_7, 0.979_554_3],
                    vec![([0, 0, 3], 0.171_235_9), ([0, 1, 2], 0.099_228_4), ([1, 1, 1], 0.461_717_9)],
                ),
                _ => return Err(format!("level-symmetric S{n} is not available (2, 4, 6, 8)")),
            };
            let mut oct: Vec<(V3, f64)> = Vec::new();
            for (c, wt) in cls {
                for p in permutations(c) {
                    let v = [mu[p[0]], mu[p[1]], mu[p[2]]];
                    let l = norm(v);
                    oct.push((scale(v, 1.0 / l), wt));
                }
            }
            for sx in [1.0, -1.0] {
                for sy in [1.0, -1.0] {
                    for sz in [1.0, -1.0] {
                        for (v, wt) in &oct {
                            s.push([sx * v[0], sy * v[1], sz * v[2]]);
                            w.push(*wt);
                        }
                    }
                }
            }
        }
        Quadrature::Product { n_polar, n_azimuth } => {
            if n_polar < 1 || n_azimuth < 1 {
                return Err("product quadrature needs at least one polar and one azimuthal angle".into());
            }
            if dim == 2 && n_polar % 2 == 1 {
                return Err("product quadrature in 2D needs an even number of polar angles".into());
            }
            let (xg, wg) = gauss_legendre(n_polar);
            for (x, wq) in xg.iter().zip(&wg) {
                let st = (1.0 - x * x).max(0.0).sqrt();
                for k in 0..n_azimuth {
                    let ph = 2.0 * std::f64::consts::PI * (k as f64 + 0.5) / n_azimuth as f64;
                    s.push([st * ph.cos(), st * ph.sin(), *x]);
                    w.push(wq * 2.0 * std::f64::consts::PI / n_azimuth as f64);
                }
            }
        }
    }
    let sum: f64 = w.iter().sum();
    let f = 4.0 * std::f64::consts::PI / sum;
    for x in w.iter_mut() {
        *x *= f;
    }
    if dim == 2 {
        let mut s2 = Vec::new();
        let mut w2 = Vec::new();
        for (v, wt) in s.iter().zip(&w) {
            if v[2] > 1e-12 {
                s2.push(*v);
                w2.push(2.0 * wt);
            }
        }
        s = s2;
        w = w2;
    }
    Ok(Directions { s, w })
}

/// Fraction of the blackbody emissive power below λT [m·K] (Chang & Rhee 1984; Modest 2013, eqs.
/// 1.23 – 1.24): series for ζ = c₂/(λT) ≥ 2, small-ζ expansion below.
pub fn blackbody_fraction(lambda_t: f64) -> f64 {
    if lambda_t <= 0.0 {
        return 0.0;
    }
    if !lambda_t.is_finite() {
        return 1.0;
    }
    let z = C2 / lambda_t;
    let c = 15.0 / std::f64::consts::PI.powi(4);
    if z >= 2.0 {
        let mut s = 0.0;
        for n in 1..=200 {
            let nf = n as f64;
            let t = (-nf * z).exp() / nf * (z * z * z + 3.0 * z * z / nf + 6.0 * z / (nf * nf) + 6.0 / (nf * nf * nf));
            s += t;
            if t < 1e-16 * s {
                break;
            }
        }
        (c * s).clamp(0.0, 1.0)
    } else {
        let z2 = z * z;
        let poly = 1.0 / 3.0 - z / 8.0 + z2 / 60.0 - z2 * z2 / 5040.0 + z2 * z2 * z2 / 272_160.0
            - z2 * z2 * z2 * z2 / 13_305_600.0;
        (1.0 - c * z * z2 * poly).clamp(0.0, 1.0)
    }
}

/// Spectral model of the participating medium.
#[derive(Clone, Debug)]
pub enum Spectral {
    /// gray medium with absorption coefficient κ [1/m]
    Gray { kappa: f64 },
    /// weighted sum of gray gases: κ_j [1/m] and a_j(T) = Σ_k b_jk T^k (T in K, clamped to
    /// `t_range`); a transparent gas carries 1 − Σ a_j
    Wsgg { kappa: Vec<f64>, b: Vec<[f64; 4]>, t_range: (f64, f64) },
    /// box model: wavelength band edges [m] (increasing, interior edges only; the first band starts at
    /// 0 and the last ends at ∞) and the absorption coefficient of every band [1/m]
    Bands { edges: Vec<f64>, kappa: Vec<f64> },
}

impl Spectral {
    /// Smith, Shen & Friedman (1982) WSGG coefficients for H₂O–CO₂ mixtures at 1 atm total pressure,
    /// selected by the molar ratio p_w/p_c as in their piecewise-constant implementation; `p_atm` =
    /// p_w + p_c [atm]. Valid 600 – 2400 K.
    pub fn smith_wsgg(pw_over_pc: f64, p_atm: f64, pw_atm: f64) -> Spectral {
        // (k_j [1/(atm m)], b_j1, b_j2 [1/K], b_j3 [1/K²], b_j4 [1/K³])
        let set: [(f64, [f64; 4]); 3] = if pw_over_pc <= 1.0 / 3.0 {
            // p_w → 0: CO₂ only
            [
                (0.3966, [0.4334e-1, 2.620e-4, -1.560e-7, 2.565e-11]),
                (15.64, [-0.4814e-1, 2.822e-4, -1.794e-7, 3.274e-11]),
                (394.3, [0.5492e-1, 0.1087e-4, -0.3500e-7, 0.9123e-11]),
            ]
        } else if pw_over_pc <= 1.4 {
            [
                (0.4303, [5.150e-1, -2.303e-4, 0.9779e-7, -1.494e-11]),
                (7.055, [0.7749e-1, 3.399e-4, -2.297e-7, 3.770e-11]),
                (178.1, [1.907e-1, -1.824e-4, 0.5608e-7, -0.5122e-11]),
            ]
        } else if pw_over_pc <= 5.0 {
            [
                (0.4201, [6.508e-1, -5.551e-4, 3.029e-7, -5.353e-11]),
                (6.516, [-0.2504e-1, 6.112e-4, -3.882e-7, 6.528e-11]),
                (131.9, [2.718e-1, -3.118e-4, 1.221e-7, -1.612e-11]),
            ]
        } else if pw_atm <= 0.5 {
            [
                (0.4098, [5.977e-1, -5.119e-4, 3.042e-7, -5.564e-11]),
                (6.325, [0.5677e-1, 3.333e-4, -1.967e-7, 2.718e-11]),
                (120.5, [1.800e-1, -2.334e-4, 1.008e-7, -1.454e-11]),
            ]
        } else {
            [
                (0.4496, [6.324e-1, -8.358e-4, 6.135e-7, -13.03e-11]),
                (7.113, [-0.2016e-1, 7.145e-4, -5.212e-7, 9.868e-11]),
                (119.7, [3.500e-1, -5.040e-4, 2.425e-7, -3.888e-11]),
            ]
        };
        Spectral::Wsgg {
            kappa: set.iter().map(|s| s.0 * p_atm).collect(),
            b: set.iter().map(|s| s.1).collect(),
            t_range: (600.0, 2400.0),
        }
    }

    /// Number of bands (gray gases including the transparent one).
    pub fn n_bands(&self) -> usize {
        match self {
            Spectral::Gray { .. } => 1,
            Spectral::Wsgg { kappa, .. } => kappa.len() + 1,
            Spectral::Bands { kappa, .. } => kappa.len(),
        }
    }

    /// Absorption coefficient of band j [1/m].
    pub fn kappa(&self, j: usize) -> f64 {
        match self {
            Spectral::Gray { kappa } => *kappa,
            Spectral::Wsgg { kappa, .. } => {
                if j == 0 {
                    0.0
                } else {
                    kappa[j - 1]
                }
            }
            Spectral::Bands { kappa, .. } => kappa[j],
        }
    }

    /// Fraction a_j(T) of σT⁴ emitted in band j.
    pub fn weight(&self, j: usize, t: f64) -> f64 {
        match self {
            Spectral::Gray { .. } => 1.0,
            Spectral::Wsgg { b, t_range, .. } => {
                let tt = t.clamp(t_range.0, t_range.1);
                let a = |k: usize| {
                    let c = &b[k];
                    (c[0] + tt * (c[1] + tt * (c[2] + tt * c[3]))).max(0.0)
                };
                if j == 0 {
                    let s: f64 = (0..b.len()).map(a).sum();
                    (1.0 - s).max(0.0)
                } else {
                    a(j - 1)
                }
            }
            Spectral::Bands { edges, .. } => {
                let lo = if j == 0 { 0.0 } else { blackbody_fraction(edges[j - 1] * t) };
                let hi = if j == edges.len() { 1.0 } else { blackbody_fraction(edges[j] * t) };
                (hi - lo).max(0.0)
            }
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Spectral::Gray { kappa } if *kappa < 0.0 => Err("absorption coefficient must not be negative".into()),
            Spectral::Wsgg { kappa, b, .. } if kappa.len() != b.len() || kappa.iter().any(|k| *k < 0.0) => {
                Err("WSGG: one non-negative κ per set of b coefficients".into())
            }
            Spectral::Bands { edges, kappa } => {
                if kappa.len() != edges.len() + 1 {
                    return Err("banded model: number of bands must be number of interior edges + 1".into());
                }
                if edges.windows(2).any(|e| e[1] <= e[0]) || edges.iter().any(|e| *e <= 0.0) {
                    return Err("banded model: band edges must be positive and increasing".into());
                }
                if kappa.iter().any(|k| *k < 0.0) {
                    return Err("banded model: absorption coefficients must not be negative".into());
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// Radiative boundary condition of one patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RadBc {
    /// opaque diffuse gray wall at temperature T [K] with emissivity ε ∈ (0, 1]
    Wall { t: f64, emissivity: f64 },
    /// specular reflection (symmetry plane)
    Symmetry,
    /// opening to black surroundings at temperature T [K]
    Open { t: f64 },
}

/// Result of a DO solve.
#[derive(Clone, Debug, Default)]
pub struct DoResult {
    /// incident radiation G = Σ_j G_j per cell [W/m²]
    pub g: Vec<f64>,
    /// ∇·q_r per cell [W/m³] (positive: the cell loses energy by radiation)
    pub div_q: Vec<f64>,
    /// energy-equation source S = −∇·q_r [W/m³]
    pub source: Vec<f64>,
    /// ∂S/∂T at fixed G [W/(m³·K)] (≤ 0, for an implicit source linearisation)
    pub source_dt: Vec<f64>,
    /// net radiative flux into each boundary face [W/m²] (incident − leaving; a wall heats up when
    /// positive), indexed by boundary face (face − n_internal)
    pub wall_flux: Vec<f64>,
    /// incident flux on each boundary face [W/m²]
    pub wall_incident: Vec<f64>,
    /// Σ ∇·q V [W]: net power emitted by the medium
    pub power_medium: f64,
    /// Σ q_wall A [W]: net power absorbed by the boundaries (equal to `power_medium` at convergence)
    pub power_boundary: f64,
    /// source iterations of the slowest band
    pub iterations: usize,
    pub converged: bool,
}

impl DoResult {
    /// Mean Radiant Temperature `T_MRT = (G / (4σ))^{1/4}` [K] in `cell` (`0.0` if out of bounds).
    #[inline]
    pub fn mean_radiant_temperature(&self, cell: usize) -> f64 {
        let g = self.g.get(cell).copied().unwrap_or(0.0).max(0.0);
        (g / (4.0 * SIGMA_SB)).powf(0.25)
    }
}

/// Discrete-ordinates solver on a fixed mesh.
pub struct DoSolver {
    pub dirs: Directions,
    pub spectral: Spectral,
    /// isotropic scattering coefficient σ_s [1/m]
    pub sigma_s: f64,
    /// boundary condition per patch
    pub bc: Vec<RadBc>,
    /// relative change of the intensity that ends the source iteration
    pub tol: f64,
    pub max_iter: usize,
    cell_center: Vec<V3>,
    cell_faces: Vec<Vec<(usize, f64)>>,
    order: Vec<Vec<usize>>,
    face_patch: Vec<usize>,
    /// Σ_{ŝ·n<0} w |ŝ·n| per boundary face
    half: Vec<f64>,
    /// mirrored direction per (symmetry face, direction); empty for other faces
    mirror: Vec<Vec<u32>>,
    /// intensities [band · n_dir + m][cell] (warm start of the next solve)
    pub intensity: Vec<Vec<f64>>,
    /// total incident radiation `G = Σ_j G_j` [W/m²] from the most recent [`DoSolver::solve`]
    last_g: Vec<f64>,
}

impl DoSolver {
    pub fn new(
        mesh: &Mesh,
        quadrature: Quadrature,
        spectral: Spectral,
        sigma_s: f64,
        bc: Vec<RadBc>,
    ) -> Result<Self, String> {
        if bc.len() != mesh.patches.len() {
            return Err(format!("radiation: {} boundary conditions for {} patches", bc.len(), mesh.patches.len()));
        }
        for b in &bc {
            if let RadBc::Wall { emissivity, t } = b
                && (!(*emissivity > 0.0 && *emissivity <= 1.0) || *t < 0.0)
            {
                return Err("radiation: wall emissivity must be in (0, 1] and temperature non-negative".into());
            }
        }
        if sigma_s < 0.0 {
            return Err("radiation: scattering coefficient must not be negative".into());
        }
        spectral.validate()?;
        let dirs = directions(quadrature, mesh.dim)?;
        let nc = mesh.n_cells();
        let ni = mesh.n_internal;
        let nb = mesh.n_boundary();
        let mut cell_faces = vec![Vec::new(); nc];
        for f in 0..mesh.n_faces() {
            cell_faces[mesh.owner[f]].push((f, 1.0));
            if f < ni {
                cell_faces[mesh.neighbour[f]].push((f, -1.0));
            }
        }
        let order: Vec<Vec<usize>> = dirs
            .s
            .iter()
            .map(|s| {
                let mut o: Vec<usize> = (0..nc).collect();
                o.sort_by(|&a, &b| {
                    dot(*s, mesh.cell_center[a])
                        .partial_cmp(&dot(*s, mesh.cell_center[b]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                o
            })
            .collect();
        let mut face_patch = vec![0usize; nb];
        for (pi, p) in mesh.patches.iter().enumerate() {
            for f in p.faces() {
                face_patch[f - ni] = pi;
            }
        }
        let mut half = vec![0.0; nb];
        let mut mirror = vec![Vec::new(); nb];
        for i in 0..nb {
            let f = ni + i;
            let n = mesh.normal(f);
            half[i] = dirs
                .s
                .iter()
                .zip(&dirs.w)
                .filter(|(s, _)| dot(**s, n) < 0.0)
                .map(|(s, w)| w * dot(*s, n).abs())
                .sum::<f64>()
                .max(1e-300);
            if bc[face_patch[i]] == RadBc::Symmetry {
                mirror[i] = dirs
                    .s
                    .iter()
                    .map(|s| {
                        let r = sub(*s, scale(n, 2.0 * dot(*s, n)));
                        let mut best = 0usize;
                        let mut bd = f64::INFINITY;
                        for (k, t) in dirs.s.iter().enumerate() {
                            let d = norm(sub(*t, r));
                            if d < bd {
                                bd = d;
                                best = k;
                            }
                        }
                        best as u32
                    })
                    .collect();
            }
        }
        let nbands = spectral.n_bands();
        let nd = dirs.s.len();
        Ok(DoSolver {
            dirs,
            spectral,
            sigma_s,
            bc,
            tol: 1e-8,
            max_iter: 500,
            cell_center: mesh.cell_center.clone(),
            cell_faces,
            order,
            face_patch,
            half,
            mirror,
            intensity: vec![vec![0.0; nc]; nbands * nd],
            last_g: vec![0.0; nc],
        })
    }

    pub fn n_directions(&self) -> usize {
        self.dirs.s.len()
    }

    /// Mean Radiant Temperature `T_MRT = (G[cell] / (4σ))^{1/4}` [K] in `cell` from the latest
    /// solved incident radiation field (`0.0` if `cell` is out of bounds or unsolved).
    ///
    /// Equivalent to the temperature of a uniform blackbody enclosure producing the same total
    /// incident irradiation `G = ∫_{4π} I dΩ = 4 σ T_MRT^4` on an infinitesimal black sphere.
    #[inline]
    pub fn mean_radiant_temperature(&self, cell: usize) -> f64 {
        let g = self.last_g.get(cell).copied().unwrap_or(0.0).max(0.0);
        (g / (4.0 * SIGMA_SB)).powf(0.25)
    }

    /// Mean Radiant Temperature `T_MRT = (G / (4σ))^{1/4}` [K] at spatial point `pt` [m],
    /// sampled at the nearest finite-volume cell center (`0.0` if the mesh has no cells).
    pub fn mean_radiant_temperature_at(&self, pt: [f64; 3]) -> f64 {
        if self.cell_center.is_empty() {
            return 0.0;
        }
        let mut best_cell = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (c, &cc) in self.cell_center.iter().enumerate() {
            let dx = pt[0] - cc[0];
            let dy = pt[1] - cc[1];
            let dz = pt[2] - cc[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_cell = c;
            }
        }
        self.mean_radiant_temperature(best_cell)
    }

    /// Leaving intensity of boundary face i (index from n_internal) in direction m of band j, given
    /// the current incident flux of that face.
    #[inline]
    fn boundary_intensity(&self, i: usize, j: usize, m: usize, owner: usize, q_in: f64, band_base: usize) -> f64 {
        match self.bc[self.face_patch[i]] {
            RadBc::Wall { t, emissivity } => {
                (emissivity * self.spectral.weight(j, t) * SIGMA_SB * t.powi(4) + (1.0 - emissivity) * q_in)
                    / self.half[i]
            }
            RadBc::Open { t } => self.spectral.weight(j, t) * SIGMA_SB * t.powi(4) / self.half[i],
            RadBc::Symmetry => self.intensity[band_base + self.mirror[i][m] as usize][owner],
        }
    }

    /// Solves all bands for the cell temperatures `t` [K].
    pub fn solve(&mut self, mesh: &Mesh, t: &[f64]) -> Result<DoResult, String> {
        let nc = mesh.n_cells();
        if t.len() != nc {
            return Err("radiation: one temperature per cell needed".into());
        }
        let ni = mesh.n_internal;
        let nb = mesh.n_boundary();
        let nd = self.dirs.s.len();
        let nbands = self.spectral.n_bands();
        let pi4 = 4.0 * std::f64::consts::PI;
        let mut res = DoResult {
            g: vec![0.0; nc],
            div_q: vec![0.0; nc],
            source: vec![0.0; nc],
            source_dt: vec![0.0; nc],
            wall_flux: vec![0.0; nb],
            wall_incident: vec![0.0; nb],
            converged: true,
            ..Default::default()
        };
        // s·S per (direction, face)
        let sdot: Vec<Vec<f64>> = self.dirs.s.iter().map(|s| mesh.sf.iter().map(|sf| dot(*s, *sf)).collect()).collect();
        for j in 0..nbands {
            let kappa = self.spectral.kappa(j);
            let beta = kappa + self.sigma_s;
            let base = j * nd;
            let ib: Vec<f64> = t
                .iter()
                .map(|&tc| self.spectral.weight(j, tc) * SIGMA_SB * tc.powi(4) / std::f64::consts::PI)
                .collect();
            let mut q_in = vec![0.0; nb];
            // incident flux from the warm start
            for (i, q) in q_in.iter_mut().enumerate() {
                let f = ni + i;
                let o = mesh.owner[f];
                for m in 0..nd {
                    if sdot[m][f] > 0.0 {
                        *q += self.dirs.w[m] * sdot[m][f] / mesh.mag_sf[f] * self.intensity[base + m][o];
                    }
                }
            }
            let mut g = vec![0.0; nc];
            let mut it = 0;
            let mut conv = false;
            while it < self.max_iter {
                it += 1;
                for c in 0..nc {
                    g[c] = (0..nd).map(|m| self.dirs.w[m] * self.intensity[base + m][c]).sum();
                }
                let mut dmax = 0.0f64;
                let mut imax = 0.0f64;
                for m in 0..nd {
                    for k in 0..nc {
                        let c = self.order[m][k];
                        let v = mesh.cell_volume[c];
                        let mut num = (kappa * ib[c] + self.sigma_s * g[c] / pi4) * v;
                        let mut den = beta * v;
                        for &(f, sg) in &self.cell_faces[c] {
                            let sn = sg * sdot[m][f];
                            if sn > 0.0 {
                                den += sn;
                            } else if sn < 0.0 {
                                let iup = if f < ni {
                                    let other = if sg > 0.0 { mesh.neighbour[f] } else { mesh.owner[f] };
                                    self.intensity[base + m][other]
                                } else {
                                    self.boundary_intensity(f - ni, j, m, c, q_in[f - ni], base)
                                };
                                num -= sn * iup;
                            }
                        }
                        let new = if den > 0.0 { num / den } else { 0.0 };
                        let old = self.intensity[base + m][c];
                        dmax = dmax.max((new - old).abs());
                        imax = imax.max(new.abs());
                        self.intensity[base + m][c] = new;
                    }
                }
                let mut qmax = 0.0f64;
                for (i, q) in q_in.iter_mut().enumerate() {
                    let f = ni + i;
                    let o = mesh.owner[f];
                    let mut s = 0.0;
                    for m in 0..nd {
                        if sdot[m][f] > 0.0 {
                            s += self.dirs.w[m] * sdot[m][f] / mesh.mag_sf[f] * self.intensity[base + m][o];
                        }
                    }
                    qmax = qmax.max((s - *q).abs() / std::f64::consts::PI);
                    *q = s;
                }
                if dmax.max(qmax) <= self.tol * imax.max(1e-300) {
                    conv = true;
                    break;
                }
                if !dmax.is_finite() {
                    return Err("radiation: intensity is not finite".into());
                }
            }
            res.iterations = res.iterations.max(it);
            res.converged &= conv;
            // band results
            for c in 0..nc {
                let gc: f64 = (0..nd).map(|m| self.dirs.w[m] * self.intensity[base + m][c]).sum();
                res.g[c] += gc;
                res.div_q[c] += kappa * (pi4 * ib[c] - gc);
            }
            for i in 0..nb {
                let f = ni + i;
                let o = mesh.owner[f];
                let mut out = 0.0;
                for m in 0..nd {
                    if sdot[m][f] < 0.0 {
                        out += self.dirs.w[m] * (-sdot[m][f]) / mesh.mag_sf[f]
                            * self.boundary_intensity(i, j, m, o, q_in[i], base);
                    }
                }
                res.wall_incident[i] += q_in[i];
                res.wall_flux[i] += q_in[i] - out;
            }
        }
        for c in 0..nc {
            res.source[c] = -res.div_q[c];
            // dS/dT = −4 d/dT Σ κ_j a_j(T) σT⁴ (central difference in T)
            let e = |tt: f64| {
                (0..nbands).map(|j| self.spectral.kappa(j) * self.spectral.weight(j, tt)).sum::<f64>()
                    * SIGMA_SB
                    * tt.powi(4)
            };
            let h = 1e-3 * t[c].abs().max(1.0);
            res.source_dt[c] = -4.0 * (e(t[c] + h) - e((t[c] - h).max(0.0))) / (t[c] + h - (t[c] - h).max(0.0));
        }
        res.power_medium = (0..nc).map(|c| res.div_q[c] * mesh.cell_volume[c]).sum();
        res.power_boundary = (0..nb).map(|i| res.wall_flux[i] * mesh.mag_sf[ni + i]).sum();
        self.last_g.clone_from(&res.g);
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::fvm::mesh::structured_3d;

    #[test]
    fn do_mrt_exact_in_isothermal_enclosure() {
        // 3x3x3 unit cube with black walls at 310 K, transparent medium (kappa = 0)
        let xs = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let mesh = structured_3d(&xs, &xs, &xs, false)
            .build(&|_, _| "walls".to_string(), &[])
            .expect("mesh build");
        let t_wall = 310.0;
        let bc = vec![RadBc::Wall { t: t_wall, emissivity: 1.0 }; mesh.patches.len()];
        let mut solver = DoSolver::new(&mesh, Quadrature::LevelSymmetric(4), Spectral::Gray { kappa: 0.0 }, 0.0, bc)
            .expect("DoSolver::new");
        let t_cells = vec![300.0; mesh.n_cells()];
        let res = solver.solve(&mesh, &t_cells).expect("DoSolver::solve");
        assert!(res.converged);
        let mrt_center = solver.mean_radiant_temperature_at([0.5, 0.5, 0.5]);
        assert!((mrt_center - t_wall).abs() < 1e-4, "expected {t_wall}, got {mrt_center}");
        let mrt_cell0 = solver.mean_radiant_temperature(0);
        assert!((mrt_cell0 - res.mean_radiant_temperature(0)).abs() < 1e-12);
        assert!((mrt_cell0 - t_wall).abs() < 1e-4);
    }
}

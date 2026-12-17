//! Pure-Rust 3D welding element-birth and staggered thermo-elastoplastic J2 FEM solver.
//!
//! Governing physics and references (all SI units: m, s, K, Pa, W, J, kg):
//! * **Moving heat sources** (Goldak, Chakravarti & Bibby 1984, *Metall. Trans. B* 15B:299–305;
//!   Pavelic et al. 1969): 3D double-ellipsoid volumetric source and Gaussian surface source along
//!   arbitrary piecewise-linear 3D torch trajectories `(t_k, pos_k, up_k, power_k)`.
//! * **Transient heat conduction with phase change** (Bonacina et al. 1973; Hsiao 1985):
//!   temperature-dependent conductivity $k(T)$, specific heat $c_p(T)$, smooth $C^1$ enthalpy
//!   latent heat of fusion $L_f$ across $[T_{\text{solidus}}, T_{\text{liquidus}}]$, convection
//!   $h(T - T_\infty)$ and Stefan–Boltzmann radiation $\varepsilon\sigma(T^4 - T_\infty^4)$ on active
//!   free surface faces.
//! * **Quiet element birth** (Michaleris 2014, *Finite Elem. Anal. Des.* 86:51–60): inactive
//!   elements ($t < t_{\text{act}}(e)$) use quiet property scaling $\alpha_{\text{quiet}} = 10^{-6}$
//!   to keep the sparse CSC symbolic pattern invariant for [`DirectSolver::refactor_values`],
//!   activating seamlessly at $t \ge t_{\text{act}}(e)$ and resetting thermal-strain reference to
//!   $T_{\text{solidus}}$ upon solidification.
//! * **3D small-strain J2 elastoplasticity** (Simo & Hughes 1998, Ch. 3, Box 3.2): radial return
//!   mapping with temperature-dependent $E(T)$, $\sigma_y(T)$, $\alpha(T)$, linear isotropic
//!   hardening $H$, and exact symmetric positive-definite consistent algorithmic tangent.
//! * **Analytical diagnostics**: Rosenthal (1946) 3D moving point-source solution, Eagar–Tsai
//!   (1983) / Nguyen (1999) finite-beam solution, and Hann et al. (2011) / King et al. (2014)
//!   normalized-enthalpy lack-of-fusion vs. keyholing process-window map.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use rayon::prelude::*;

use crate::fe::{ElemShape, Mesh};
use crate::pde::direct::{DirectSolver, Reduction};
use crate::pde::solid::contact3d::{BondedContact3D, ContactFace3d};

const SIGMA_SB: f64 = 5.670_374_419e-8;
const ALPHA_QUIET: f64 = 1.0e-6;

/// Linear algebra helpers for 3D vectors.
#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn norm_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-18 { scale3(a, 1.0 / l) } else { fallback }
}

/// Evaluates a piecewise-linear temperature table `(T_k [K], val)` with endpoint clamping.
fn interp_table(table: &[(f64, f64)], t_k: f64) -> f64 {
    if table.is_empty() {
        return 0.0;
    }
    if t_k <= table[0].0 {
        return table[0].1;
    }
    for w in table.windows(2) {
        if t_k <= w[1].0 {
            let dt = (w[1].0 - w[0].0).max(1e-12);
            let s = (t_k - w[0].0) / dt;
            return w[0].1 + s * (w[1].1 - w[0].1);
        }
    }
    table.last().unwrap().1
}

/// Integrates a piecewise-linear table from `t_a` to `t_b` (`\int_{t_a}^{t_b} f(T)\,dT`).
fn integrate_table(table: &[(f64, f64)], t_a: f64, t_b: f64) -> f64 {
    if (t_b - t_a).abs() < 1e-15 || table.is_empty() {
        return 0.0;
    }
    let (lo, hi, sign) = if t_b >= t_a { (t_a, t_b, 1.0) } else { (t_b, t_a, -1.0) };
    let mut prev_t = lo;
    let mut prev_v = interp_table(table, lo);
    let mut sum = 0.0;
    for &(tk, _) in table {
        if tk > lo && tk < hi {
            let v = interp_table(table, tk);
            sum += 0.5 * (prev_v + v) * (tk - prev_t);
            prev_t = tk;
            prev_v = v;
        }
    }
    let end_v = interp_table(table, hi);
    sum += 0.5 * (prev_v + end_v) * (hi - prev_t);
    sign * sum
}

/// Temperature-dependent thermophysical & J2 elastoplastic alloy properties for 3D welding.
#[derive(Clone, Debug)]
pub struct WeldMaterial {
    pub name: String,
    /// Density $\rho$ [kg/m³].
    pub rho: f64,
    /// Poisson's ratio $\nu$ [-].
    pub poisson: f64,
    /// Isotropic linear hardening modulus $H$ [Pa].
    pub hardening_h: f64,
    /// Solidus temperature $T_{\text{solidus}}$ [K].
    pub t_solidus: f64,
    /// Liquidus temperature $T_{\text{liquidus}}$ [K].
    pub t_liquidus: f64,
    /// Vaporization / boiling temperature $T_{\text{boil}}$ [K] (for keyhole screening).
    pub t_boil: f64,
    /// Latent heat of fusion $L_f$ [J/kg].
    pub latent_heat_j_kg: f64,
    /// Surface emissivity $\varepsilon$ [-].
    pub emissivity: f64,
    /// Thermal conductivity table `(T [K], k [W/(m·K)])`.
    pub k_table: Vec<(f64, f64)>,
    /// Specific heat table `(T [K], cp [J/(kg·K)])`.
    pub cp_table: Vec<(f64, f64)>,
    /// Young's modulus table `(T [K], E [Pa])`.
    pub young_table: Vec<(f64, f64)>,
    /// Yield stress table `(T [K], sigma_y [Pa])`.
    pub yield_table: Vec<(f64, f64)>,
    /// Instantaneous thermal expansion coefficient table `(T [K], alpha [1/K])`.
    pub alpha_table: Vec<(f64, f64)>,
}

impl WeldMaterial {
    /// Structural carbon steel (S355 / ASTM A36 class, open literature properties).
    pub fn structural_steel_s355() -> Self {
        Self {
            name: "Structural Steel S355".into(),
            rho: 7850.0,
            poisson: 0.30,
            hardening_h: 1.5e9,
            t_solidus: 1713.15,
            t_liquidus: 1773.15,
            t_boil: 3134.0,
            latent_heat_j_kg: 2.70e5,
            emissivity: 0.75,
            k_table: vec![(293.15, 50.0), (673.15, 42.0), (1073.15, 28.0), (1473.15, 31.0), (1800.15, 35.0)],
            cp_table: vec![(293.15, 465.0), (673.15, 580.0), (1023.15, 820.0), (1273.15, 650.0), (1800.15, 720.0)],
            young_table: vec![
                (293.15, 205.0e9),
                (673.15, 175.0e9),
                (973.15, 110.0e9),
                (1273.15, 35.0e9),
                (1713.15, 2.0e9),
            ],
            yield_table: vec![
                (293.15, 355.0e6),
                (673.15, 280.0e6),
                (973.15, 120.0e6),
                (1273.15, 25.0e6),
                (1713.15, 10.0e6),
            ],
            alpha_table: vec![(293.15, 1.18e-5), (673.15, 1.38e-5), (1073.15, 1.45e-5), (1713.15, 1.50e-5)],
        }
    }

    /// Austenitic stainless steel 316L.
    pub fn stainless_316l() -> Self {
        Self {
            name: "316L Stainless Steel".into(),
            rho: 7950.0,
            poisson: 0.30,
            hardening_h: 2.2e9,
            t_solidus: 1648.15,
            t_liquidus: 1673.15,
            t_boil: 3090.0,
            latent_heat_j_kg: 2.60e5,
            emissivity: 0.65,
            k_table: vec![(293.15, 14.2), (673.15, 19.8), (1073.15, 25.4), (1473.15, 30.2), (1700.15, 32.0)],
            cp_table: vec![(293.15, 490.0), (673.15, 560.0), (1073.15, 620.0), (1473.15, 670.0), (1700.15, 720.0)],
            young_table: vec![
                (293.15, 193.0e9),
                (673.15, 166.0e9),
                (973.15, 134.0e9),
                (1273.15, 78.0e9),
                (1648.15, 2.0e9),
            ],
            yield_table: vec![
                (293.15, 290.0e6),
                (673.15, 200.0e6),
                (973.15, 145.0e6),
                (1273.15, 55.0e6),
                (1648.15, 10.0e6),
            ],
            alpha_table: vec![(293.15, 1.58e-5), (673.15, 1.78e-5), (1073.15, 1.92e-5), (1648.15, 2.00e-5)],
        }
    }

    /// Titanium alloy Ti-6Al-4V.
    pub fn ti6al4v() -> Self {
        Self {
            name: "Ti-6Al-4V".into(),
            rho: 4430.0,
            poisson: 0.34,
            hardening_h: 1.2e9,
            t_solidus: 1878.15,
            t_liquidus: 1933.15,
            t_boil: 3560.0,
            latent_heat_j_kg: 2.86e5,
            emissivity: 0.55,
            k_table: vec![(293.15, 6.7), (673.15, 10.6), (1073.15, 16.5), (1473.15, 22.0), (1950.15, 28.0)],
            cp_table: vec![(293.15, 526.0), (673.15, 584.0), (1073.15, 670.0), (1473.15, 760.0), (1950.15, 830.0)],
            young_table: vec![
                (293.15, 114.0e9),
                (673.15, 92.0e9),
                (973.15, 64.0e9),
                (1273.15, 20.0e9),
                (1878.15, 1.5e9),
            ],
            yield_table: vec![
                (293.15, 880.0e6),
                (673.15, 600.0e6),
                (973.15, 250.0e6),
                (1273.15, 35.0e6),
                (1878.15, 10.0e6),
            ],
            alpha_table: vec![(293.15, 8.8e-6), (673.15, 9.6e-6), (1073.15, 1.05e-5), (1878.15, 1.12e-5)],
        }
    }

    /// Nickel superalloy Inconel 718.
    pub fn inconel_718() -> Self {
        Self {
            name: "Inconel 718".into(),
            rho: 8190.0,
            poisson: 0.29,
            hardening_h: 2.5e9,
            t_solidus: 1533.15,
            t_liquidus: 1609.15,
            t_boil: 3180.0,
            latent_heat_j_kg: 2.10e5,
            emissivity: 0.70,
            k_table: vec![(293.15, 11.4), (673.15, 17.8), (1073.15, 24.4), (1473.15, 29.6)],
            cp_table: vec![(293.15, 435.0), (673.15, 495.0), (1073.15, 580.0), (1473.15, 660.0)],
            young_table: vec![
                (293.15, 200.0e9),
                (673.15, 178.0e9),
                (973.15, 148.0e9),
                (1273.15, 82.0e9),
                (1533.15, 2.0e9),
            ],
            yield_table: vec![
                (293.15, 1030.0e6),
                (673.15, 910.0e6),
                (973.15, 760.0e6),
                (1273.15, 180.0e6),
                (1533.15, 15.0e6),
            ],
            alpha_table: vec![(293.15, 1.28e-5), (673.15, 1.44e-5), (1073.15, 1.58e-5), (1533.15, 1.65e-5)],
        }
    }

    /// Aluminum alloy 6061-T6 (annealed HAZ response).
    pub fn aluminum_6061() -> Self {
        Self {
            name: "Al 6061".into(),
            rho: 2700.0,
            poisson: 0.33,
            hardening_h: 0.6e9,
            t_solidus: 855.15,
            t_liquidus: 925.15,
            t_boil: 2743.0,
            latent_heat_j_kg: 3.97e5,
            emissivity: 0.25,
            k_table: vec![(293.15, 167.0), (573.15, 180.0), (855.15, 190.0), (950.15, 95.0)],
            cp_table: vec![(293.15, 896.0), (573.15, 1020.0), (855.15, 1130.0), (950.15, 1180.0)],
            young_table: vec![(293.15, 68.9e9), (473.15, 61.0e9), (673.15, 38.0e9), (855.15, 1.0e9)],
            yield_table: vec![(293.15, 276.0e6), (473.15, 195.0e6), (673.15, 45.0e6), (855.15, 5.0e6)],
            alpha_table: vec![(293.15, 2.32e-5), (573.15, 2.55e-5), (855.15, 2.75e-5)],
        }
    }

    pub fn k(&self, t_k: f64) -> f64 {
        interp_table(&self.k_table, t_k).max(1e-3)
    }

    pub fn cp(&self, t_k: f64) -> f64 {
        interp_table(&self.cp_table, t_k).max(1.0)
    }

    pub fn young(&self, t_k: f64) -> f64 {
        interp_table(&self.young_table, t_k).max(1e6)
    }

    pub fn yield_stress(&self, t_k: f64) -> f64 {
        interp_table(&self.yield_table, t_k).max(1e5)
    }

    pub fn alpha(&self, t_k: f64) -> f64 {
        interp_table(&self.alpha_table, t_k).max(0.0)
    }

    pub fn liquid_fraction(&self, t_k: f64) -> f64 {
        let dt = (self.t_liquidus - self.t_solidus).max(1.0);
        let s = ((t_k - self.t_solidus) / dt).clamp(0.0, 1.0);
        0.5 * (1.0 - (PI * s).cos())
    }

    pub fn liquid_fraction_deriv(&self, t_k: f64) -> f64 {
        if t_k <= self.t_solidus || t_k >= self.t_liquidus {
            return 0.0;
        }
        let dt = (self.t_liquidus - self.t_solidus).max(1.0);
        let s = (t_k - self.t_solidus) / dt;
        0.5 * PI * (PI * s).sin() / dt
    }

    /// Volumetric enthalpy $H(T)$ relative to `t_ref_k` [J/m³].
    pub fn volumetric_enthalpy(&self, t_k: f64, t_ref_k: f64) -> f64 {
        let sensible = integrate_table(&self.cp_table, t_ref_k, t_k);
        let latent = self.latent_heat_j_kg * (self.liquid_fraction(t_k) - self.liquid_fraction(t_ref_k));
        self.rho * (sensible + latent)
    }

    /// Apparent volumetric heat capacity $\mathrm{d}H/\mathrm{d}T$ [J/(m³·K)].
    pub fn apparent_capacity(&self, t_k: f64) -> f64 {
        self.rho * (self.cp(t_k) + self.latent_heat_j_kg * self.liquid_fraction_deriv(t_k))
    }

    /// Thermal strain increment `\int_{t_a}^{t_b} alpha(T)\,dT` [-].
    pub fn thermal_strain_increment(&self, t_a: f64, t_b: f64) -> f64 {
        integrate_table(&self.alpha_table, t_a, t_b)
    }
}

/// Element topology for the 3D welding solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeldElemKind {
    Tet4,
    Hex8,
}

/// Element connectivity storage.
#[derive(Clone, Debug)]
pub enum WeldElems {
    Tet4(Vec<[usize; 4]>),
    Hex8(Vec<[usize; 8]>),
}

impl WeldElems {
    pub fn len(&self) -> usize {
        match self {
            WeldElems::Tet4(e) => e.len(),
            WeldElems::Hex8(e) => e.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn kind(&self) -> WeldElemKind {
        match self {
            WeldElems::Tet4(_) => WeldElemKind::Tet4,
            WeldElems::Hex8(_) => WeldElemKind::Hex8,
        }
    }
}

/// 3D `Tet4` or `Hex8` welding mesh with per-element birth times.
#[derive(Clone, Debug)]
pub struct WeldMesh3d {
    pub nodes: Vec<[f64; 3]>,
    pub elems: WeldElems,
    /// Activation time $t_{\text{act}}(e)$ [s] (`0.0` = active from start; `> 0` = quiet until reached).
    pub elem_birth_time: Vec<f64>,
    /// Optional region ID per element.
    pub elem_region: Vec<usize>,
}

impl WeldMesh3d {
    pub fn new(nodes: Vec<[f64; 3]>, elems: WeldElems) -> Self {
        let ne = elems.len();
        Self { nodes, elems, elem_birth_time: vec![0.0; ne], elem_region: vec![0; ne] }
    }

    /// Converts a `crate::fe::Mesh` (`Tet4` or `Hex8`) into a `WeldMesh3d`.
    pub fn from_fe_mesh(mesh: &Mesh) -> Result<Self, String> {
        let nodes = mesh.nodes.clone();
        let elems = match mesh.shape.linear() {
            ElemShape::Tet4 => {
                let mut tets = Vec::with_capacity(mesh.elems.len());
                for e in &mesh.elems {
                    if e.len() < 4 {
                        return Err("Tet4 element has fewer than 4 nodes".into());
                    }
                    tets.push([e[0] as usize, e[1] as usize, e[2] as usize, e[3] as usize]);
                }
                WeldElems::Tet4(tets)
            }
            ElemShape::Hex8 => {
                let mut hexs = Vec::with_capacity(mesh.elems.len());
                for e in &mesh.elems {
                    if e.len() < 8 {
                        return Err("Hex8 element has fewer than 8 nodes".into());
                    }
                    hexs.push([
                        e[0] as usize,
                        e[1] as usize,
                        e[2] as usize,
                        e[3] as usize,
                        e[4] as usize,
                        e[5] as usize,
                        e[6] as usize,
                        e[7] as usize,
                    ]);
                }
                WeldElems::Hex8(hexs)
            }
            other => return Err(format!("WeldMesh3d requires Tet4 or Hex8 mesh (got {other:?})")),
        };
        let mut out = Self::new(nodes, elems);
        if mesh.elem_region.len() == out.elems.len() {
            out.elem_region = mesh.elem_region.iter().map(|&r| r as usize).collect();
        }
        Ok(out)
    }

    /// Structured 3D `Hex8` plate covering `x in [0, lx]`, `y in [-ly/2, ly/2]`, `z in [-lz, 0]`.
    pub fn structured_hex8_plate(lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize) -> Self {
        let (nx, ny, nz) = (nx.max(1), ny.max(1), nz.max(1));
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for k in 0..=nz {
            let z = -lz + lz * k as f64 / nz as f64;
            for j in 0..=ny {
                let y = -0.5 * ly + ly * j as f64 / ny as f64;
                for i in 0..=nx {
                    let x = lx * i as f64 / nx as f64;
                    nodes.push([x, y, z]);
                }
            }
        }
        let nid = |i: usize, j: usize, k: usize| (k * (ny + 1) + j) * (nx + 1) + i;
        let mut elems = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    elems.push([
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        Self::new(nodes, WeldElems::Hex8(elems))
    }

    /// Structured 3D `Tet4` plate (6-tet Kuhn decomposition per cell) covering
    /// `x in [0, lx]`, `y in [-ly/2, ly/2]`, `z in [-lz, 0]`.
    pub fn structured_tet4_plate(lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize) -> Self {
        let hex_mesh = Self::structured_hex8_plate(lx, ly, lz, nx, ny, nz);
        let WeldElems::Hex8(hexs) = hex_mesh.elems else { unreachable!() };
        let mut tets = Vec::with_capacity(hexs.len() * 6);
        for h in hexs {
            tets.push([h[0], h[1], h[2], h[6]]);
            tets.push([h[0], h[5], h[1], h[6]]);
            tets.push([h[0], h[2], h[3], h[6]]);
            tets.push([h[0], h[3], h[7], h[6]]);
            tets.push([h[0], h[4], h[5], h[6]]);
            tets.push([h[0], h[7], h[4], h[6]]);
        }
        Self::new(hex_mesh.nodes, WeldElems::Tet4(tets))
    }

    /// Structured 3D `Hex8` plate with an explicit raised filler-bead layer along `y in [-bead_w/2, bead_w/2]`,
    /// `z in [0, bead_h]` whose birth times are ready for torch-arrival activation.
    pub fn structured_hex8_plate_with_bead(
        lx: f64,
        ly: f64,
        lz: f64,
        nx: usize,
        ny_half: usize,
        nz_plate: usize,
        bead_w: f64,
        bead_h: f64,
    ) -> Self {
        let (nx, ny_h, nz_p) = (nx.max(1), ny_half.max(1), nz_plate.max(1));
        let xs: Vec<f64> = (0..=nx).map(|i| lx * i as f64 / nx as f64).collect();
        let half_w = 0.5 * bead_w.min(0.8 * ly).max(1e-4);
        let mut ys = Vec::new();
        for j in 0..ny_h {
            let s = j as f64 / ny_h as f64;
            ys.push(-0.5 * ly + s * (0.5 * ly - half_w));
        }
        ys.push(-half_w);
        ys.push(0.0);
        ys.push(half_w);
        for j in 1..=ny_h {
            let s = j as f64 / ny_h as f64;
            ys.push(half_w + s * (0.5 * ly - half_w));
        }
        let ny_tot = ys.len() - 1;
        let bead_j0 = ny_h;
        let bead_j1 = ny_h + 1;

        let mut zs: Vec<f64> = (0..=nz_p).map(|k| -lz + lz * k as f64 / nz_p as f64).collect();
        if bead_h > 1e-6 {
            zs.push(bead_h);
        }
        let nz_tot = zs.len() - 1;

        let mut nodes = Vec::with_capacity((nx + 1) * (ny_tot + 1) * (nz_tot + 1));
        for &z in &zs {
            for &y in &ys {
                for &x in &xs {
                    nodes.push([x, y, z]);
                }
            }
        }
        let nid = |i: usize, j: usize, k: usize| (k * (ny_tot + 1) + j) * (nx + 1) + i;

        let mut elems = Vec::new();
        let mut regions = Vec::new();
        for k in 0..nz_tot {
            let is_bead_z = bead_h > 1e-6 && k == nz_tot - 1;
            for j in 0..ny_tot {
                let is_bead_y = j == bead_j0 || j == bead_j1;
                if is_bead_z && !is_bead_y {
                    continue;
                }
                for i in 0..nx {
                    elems.push([
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]);
                    regions.push(usize::from(is_bead_z));
                }
            }
        }
        // Compact unused nodes from skipping non-bead top layer
        let mut used = vec![false; nodes.len()];
        for el in &elems {
            for &n in el {
                used[n] = true;
            }
        }
        let mut remap = vec![usize::MAX; nodes.len()];
        let mut compact_nodes = Vec::new();
        for (old_i, &is_u) in used.iter().enumerate() {
            if is_u {
                remap[old_i] = compact_nodes.len();
                compact_nodes.push(nodes[old_i]);
            }
        }
        for el in &mut elems {
            for n in el.iter_mut() {
                *n = remap[*n];
            }
        }
        let ne = elems.len();
        Self {
            nodes: compact_nodes,
            elems: WeldElems::Hex8(elems),
            elem_birth_time: vec![0.0; ne],
            elem_region: regions,
        }
    }

    pub fn elem_centroid(&self, e: usize) -> [f64; 3] {
        match &self.elems {
            WeldElems::Tet4(tets) => {
                let el = tets[e];
                let mut c = [0.0; 3];
                for &n in &el {
                    c = add3(c, self.nodes[n]);
                }
                scale3(c, 0.25)
            }
            WeldElems::Hex8(hexs) => {
                let el = hexs[e];
                let mut c = [0.0; 3];
                for &n in &el {
                    c = add3(c, self.nodes[n]);
                }
                scale3(c, 0.125)
            }
        }
    }

    /// Assigns element-birth times automatically from a 3D torch trajectory for elements matching
    /// `is_filler(elem_idx, centroid)`: each filler element activates when the active arc first
    /// passes within `activation_radius_m` of its centroid (or at nearest-approach time if never
    /// inside `activation_radius_m`).
    pub fn assign_birth_times_from_path(
        &mut self,
        source: &WeldHeatSource,
        activation_radius_m: f64,
        is_filler: impl Fn(usize, [f64; 3]) -> bool,
    ) {
        let ne = self.elems.len();
        self.elem_birth_time.resize(ne, 0.0);
        let samples = sample_active_path(source, 400);
        if samples.is_empty() {
            return;
        }
        let r2 = activation_radius_m * activation_radius_m;
        for e in 0..ne {
            let cen = self.elem_centroid(e);
            if !is_filler(e, cen) {
                self.elem_birth_time[e] = 0.0;
                continue;
            }
            let mut birth = None;
            let mut best_d2 = f64::INFINITY;
            let mut best_t = samples.last().unwrap().0;
            for &(t, pos, _) in &samples {
                let d = sub3(cen, pos);
                let d2 = dot3(d, d);
                if d2 <= r2 {
                    birth = Some(t);
                    break;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_t = t;
                }
            }
            self.elem_birth_time[e] = birth.unwrap_or(best_t);
        }
    }

    /// Extracts boundary faces matching `pred(centroid)`.
    pub fn boundary_faces_where(&self, pred: impl Fn([f64; 3]) -> bool) -> Vec<ContactFace3d> {
        match &self.elems {
            WeldElems::Tet4(tets) => crate::pde::solid::contact3d::extract_tet4_surface_faces(&self.nodes, tets, pred),
            WeldElems::Hex8(hexs) => crate::pde::solid::contact3d::extract_hex8_surface_faces(&self.nodes, hexs, pred),
        }
    }
}

/// One waypoint on a 3D moving heat-source trajectory.
#[derive(Clone, Copy, Debug)]
pub struct WeldWaypoint {
    /// Timestamp [s].
    pub t_s: f64,
    /// Torch focal position on workpiece surface [m].
    pub pos_m: [f64; 3],
    /// Local surface outward / torch up unit vector [-].
    pub up: [f64; 3],
    /// Electrical / beam power $P(t)$ before efficiency $\eta$ [W] (0 during arc-off / interpass cooling).
    pub power_w: f64,
}

impl WeldWaypoint {
    pub fn new(t_s: f64, pos_m: [f64; 3], up: [f64; 3], power_w: f64) -> Self {
        Self { t_s, pos_m, up, power_w }
    }
}

/// Heat-source spatial distribution model.
#[derive(Clone, Copy, Debug)]
pub enum WeldHeatSourceKind {
    /// Goldak (1984) double-ellipsoid volumetric heat source [W/m³].
    GoldakDoubleEllipsoid {
        a_front_m: f64,
        a_rear_m: f64,
        b_half_m: f64,
        c_depth_m: f64,
        /// Optional front power fraction $f_f \in (0, 2)$ ($f_r = 2 - f_f$).
        /// Defaults to $2 a_f / (a_f + a_r)$ for continuity at $\xi = 0$.
        f_front: Option<f64>,
    },
    /// Pavelic / Eagar-Tsai Gaussian surface disc heat flux [W/m²].
    GaussianSurface { radius_m: f64 },
}

/// Instantaneous evaluated torch coordinate frame and absorbed power at time $t$.
#[derive(Clone, Copy, Debug)]
pub struct TorchState {
    pub active: bool,
    pub pos_m: [f64; 3],
    pub e_fwd: [f64; 3],
    pub e_lat: [f64; 3],
    pub e_up: [f64; 3],
    pub power_eff_w: f64,
}

/// Moving 3D heat source along a piecewise-linear trajectory.
#[derive(Clone, Debug)]
pub struct WeldHeatSource {
    pub kind: WeldHeatSourceKind,
    /// Arc / laser absorption efficiency $\eta \in (0, 1]$ [-].
    pub efficiency: f64,
    /// Piecewise-linear path sorted in non-decreasing time `t_s`.
    pub waypoints: Vec<WeldWaypoint>,
    /// Maximum positive local $\zeta$ above `pos_m` included in Goldak volumetric deposition [m]
    /// (captures raised weld bead reinforcement; defaults to `c_depth_m`).
    pub max_zeta_above_m: Option<f64>,
    /// Optional quadrature normalization so total deposited power matches `power_eff_w` on coarse meshes
    /// when fully inside the workpiece (default `false` = exact analytical Goldak density).
    pub normalize_volumetric: bool,
}

impl WeldHeatSource {
    pub fn straight_goldak(
        start_m: [f64; 3],
        end_m: [f64; 3],
        up: [f64; 3],
        speed_m_s: f64,
        power_w: f64,
        efficiency: f64,
        a_front_m: f64,
        a_rear_m: f64,
        b_half_m: f64,
        c_depth_m: f64,
    ) -> Self {
        let dist = len3(sub3(end_m, start_m));
        let duration = (dist / speed_m_s.max(1e-6)).max(1e-3);
        Self {
            kind: WeldHeatSourceKind::GoldakDoubleEllipsoid { a_front_m, a_rear_m, b_half_m, c_depth_m, f_front: None },
            efficiency,
            waypoints: vec![
                WeldWaypoint::new(0.0, start_m, up, power_w),
                WeldWaypoint::new(duration, end_m, up, power_w),
            ],
            max_zeta_above_m: None,
            normalize_volumetric: false,
        }
    }

    /// Evaluates torch position, orthonormal frame, and effective power $Q = \eta P(t)$ at time `t_s`.
    pub fn evaluate_at(&self, t_s: f64) -> TorchState {
        let empty = TorchState {
            active: false,
            pos_m: [0.0; 3],
            e_fwd: [1.0, 0.0, 0.0],
            e_lat: [0.0, 1.0, 0.0],
            e_up: [0.0, 0.0, 1.0],
            power_eff_w: 0.0,
        };
        if self.waypoints.is_empty() {
            return empty;
        }
        let first = self.waypoints.first().unwrap();
        let last = self.waypoints.last().unwrap();
        if t_s < first.t_s - 1e-12 || t_s > last.t_s + 1e-12 {
            return empty;
        }
        if self.waypoints.len() == 1 {
            let up = norm_or(first.up, [0.0, 0.0, 1.0]);
            let fwd =
                if up[0].abs() < 0.9 { norm_or(cross3([0.0, 1.0, 0.0], up), [1.0, 0.0, 0.0]) } else { [1.0, 0.0, 0.0] };
            let lat = norm_or(cross3(up, fwd), [0.0, 1.0, 0.0]);
            let q = (self.efficiency * first.power_w).max(0.0);
            return TorchState {
                active: q > 0.0,
                pos_m: first.pos_m,
                e_fwd: fwd,
                e_lat: lat,
                e_up: up,
                power_eff_w: q,
            };
        }

        let mut seg = 0usize;
        for i in 0..(self.waypoints.len() - 1) {
            let a = &self.waypoints[i];
            let b = &self.waypoints[i + 1];
            if b.t_s <= a.t_s + 1e-15 {
                continue;
            }
            seg = i;
            if t_s <= b.t_s + 1e-12 {
                break;
            }
        }
        let a = &self.waypoints[seg];
        let b = &self.waypoints[seg + 1];
        let dt = (b.t_s - a.t_s).max(1e-12);
        let alpha = ((t_s - a.t_s) / dt).clamp(0.0, 1.0);
        let pos = add3(a.pos_m, scale3(sub3(b.pos_m, a.pos_m), alpha));
        let power_eff_w = (self.efficiency * (a.power_w + alpha * (b.power_w - a.power_w))).max(0.0);
        let up_raw = add3(scale3(a.up, 1.0 - alpha), scale3(b.up, alpha));
        let mut e_up = norm_or(up_raw, [0.0, 0.0, 1.0]);

        let mut seg_dir = sub3(b.pos_m, a.pos_m);
        if len3(seg_dir) <= 1e-12 {
            // Dwell segment: fall back to nearest non-zero segment tangent
            for w in self.waypoints.windows(2) {
                let d = sub3(w[1].pos_m, w[0].pos_m);
                if len3(d) > 1e-12 {
                    seg_dir = d;
                    break;
                }
            }
        }
        let mut e_fwd = norm_or(seg_dir, [1.0, 0.0, 0.0]);
        // Orthogonalize e_up against e_fwd while preserving e_fwd travel direction
        let up_proj = sub3(e_up, scale3(e_fwd, dot3(e_up, e_fwd)));
        e_up = norm_or(up_proj, if e_fwd[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] });
        e_fwd = norm_or(e_fwd, [1.0, 0.0, 0.0]);
        let e_lat = norm_or(cross3(e_up, e_fwd), [0.0, 1.0, 0.0]);

        TorchState { active: power_eff_w > 0.0, pos_m: pos, e_fwd, e_lat, e_up, power_eff_w }
    }

    /// Evaluates Goldak volumetric heat density [W/m³] at world point `x`.
    pub fn goldak_density(&self, torch: &TorchState, x: [f64; 3]) -> f64 {
        if !torch.active || torch.power_eff_w <= 0.0 {
            return 0.0;
        }
        let WeldHeatSourceKind::GoldakDoubleEllipsoid { a_front_m, a_rear_m, b_half_m, c_depth_m, f_front } = self.kind
        else {
            return 0.0;
        };
        let r = sub3(x, torch.pos_m);
        let xi = dot3(r, torch.e_fwd);
        let eta = dot3(r, torch.e_lat);
        let zeta = dot3(r, torch.e_up);
        let z_cap = self.max_zeta_above_m.unwrap_or(c_depth_m);
        if zeta > z_cap + 1e-12 {
            return 0.0;
        }
        let af = a_front_m.max(1e-6);
        let ar = a_rear_m.max(1e-6);
        let b = b_half_m.max(1e-6);
        let c = c_depth_m.max(1e-6);
        let ff = f_front.unwrap_or_else(|| 2.0 * af / (af + ar)).clamp(0.05, 1.95);
        let fr = 2.0 - ff;
        let (a, f) = if xi >= 0.0 { (af, ff) } else { (ar, fr) };
        let arg = -3.0 * (xi * xi / (a * a) + eta * eta / (b * b) + zeta * zeta / (c * c));
        if arg < -60.0 {
            return 0.0;
        }
        let coef = 6.0 * 3.0_f64.sqrt() * f * torch.power_eff_w / (a * b * c * PI * PI.sqrt());
        coef * arg.exp()
    }

    /// Evaluates Gaussian surface heat flux [W/m²] at world point `x` on a surface with outward normal `n_out`.
    pub fn gaussian_surface_flux(&self, torch: &TorchState, x: [f64; 3], n_out: [f64; 3]) -> f64 {
        if !torch.active || torch.power_eff_w <= 0.0 {
            return 0.0;
        }
        let WeldHeatSourceKind::GaussianSurface { radius_m } = self.kind else {
            return 0.0;
        };
        let cos_inc = dot3(n_out, torch.e_up).max(0.0);
        if cos_inc <= 1e-6 {
            return 0.0;
        }
        let r = sub3(x, torch.pos_m);
        let xi = dot3(r, torch.e_fwd);
        let eta = dot3(r, torch.e_lat);
        let zeta = dot3(r, torch.e_up);
        let r0 = radius_m.max(1e-6);
        if zeta.abs() > 2.0 * r0 {
            return 0.0;
        }
        let arg = -3.0 * (xi * xi + eta * eta) / (r0 * r0);
        if arg < -60.0 {
            return 0.0;
        }
        (3.0 * torch.power_eff_w / (PI * r0 * r0)) * arg.exp() * cos_inc
    }

    /// Total geometric length of all active (`power > 0`) path segments [m].
    pub fn active_path_length_m(&self) -> f64 {
        self.waypoints
            .windows(2)
            .filter(|w| w[0].power_w > 0.0 || w[1].power_w > 0.0)
            .map(|w| len3(sub3(w[1].pos_m, w[0].pos_m)))
            .sum()
    }
}

fn sample_active_path(source: &WeldHeatSource, n_pts: usize) -> Vec<(f64, [f64; 3], [f64; 3])> {
    if source.waypoints.is_empty() {
        return Vec::new();
    }
    let t0 = source.waypoints.first().unwrap().t_s;
    let t1 = source.waypoints.last().unwrap().t_s;
    let mut out = Vec::with_capacity(n_pts + 1);
    for i in 0..=n_pts {
        let t = t0 + (t1 - t0) * i as f64 / n_pts.max(1) as f64;
        let ts = source.evaluate_at(t);
        if ts.active {
            out.push((t, ts.pos_m, ts.e_up));
        }
    }
    out
}

/// Thermal and mechanical boundary conditions for [`WeldBirthSolver`].
#[derive(Clone, Debug)]
pub struct WeldProcessConfig {
    /// Initial / preheat temperature $T_{\text{init}}$ [K].
    pub t_init_k: f64,
    /// Ambient air / shielding-gas temperature $T_\infty$ [K].
    pub t_ambient_k: f64,
    /// Free-surface convective heat transfer coefficient $h$ [W/(m²·K)].
    pub h_conv_w_m2k: f64,
    /// Optional bottom clamping-fixture heat-sink `(h_fixture [W/(m²·K)], T_fixture [K])` applied on faces with `z <= z_min + tol`.
    pub bottom_fixture_conv: Option<(f64, f64)>,
    /// Total simulation duration $t_{\text{end}}$ [s] (heating + post-weld cooling).
    pub t_end_s: f64,
    /// Time step $\Delta t$ [s].
    pub dt_s: f64,
    /// Mechanical Dirichlet boundary conditions `(dof_index, value_m)` where `dof = 3*node + comp`.
    pub fixed_dofs: Vec<(usize, f64)>,
    /// Fixed nodal temperatures `(node_index, temp_k)`.
    pub fixed_temps: Vec<(usize, f64)>,
    /// Maximum Newton iterations per thermal/mechanical step.
    pub max_newton_iters: usize,
    /// Relative residual tolerance for mechanical J2 Newton solve.
    pub mech_rel_tol: f64,
    /// Store full per-step field snapshots (set `false` to save memory on large parametric sweeps).
    pub store_snapshots: bool,
}

impl Default for WeldProcessConfig {
    fn default() -> Self {
        Self {
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_conv_w_m2k: 20.0,
            bottom_fixture_conv: None,
            t_end_s: 6.0,
            dt_s: 0.1,
            fixed_dofs: Vec::new(),
            fixed_temps: Vec::new(),
            max_newton_iters: 20,
            mech_rel_tol: 1.0e-6,
            store_snapshots: false,
        }
    }
}

/// Bonded multi-part thermal & structural interface attached to [`WeldBirthSolver`].
#[derive(Clone, Debug)]
pub struct WeldBondedInterface {
    pub contact: BondedContact3D,
    pub h_conductance_w_m2k: f64,
    pub penalty_n_pa_m: f64,
    pub penalty_t_pa_m: f64,
}

/// Time-history sample of a 3D welding simulation.
#[derive(Clone, Copy, Debug)]
pub struct WeldHistoryPoint {
    pub t_s: f64,
    pub t_max_k: f64,
    pub t_weld_zone_k: f64,
    pub max_distortion_m: f64,
    pub max_vm_stress_pa: f64,
    pub active_power_w: f64,
}

/// Optional field snapshot at a single simulation step.
#[derive(Clone, Debug)]
pub struct WeldSnapshot {
    pub t_s: f64,
    pub temp_k: Vec<f64>,
    pub u_m: Vec<f64>,
    pub vm_stress_node_pa: Vec<f64>,
    pub active_elems: Vec<bool>,
}

/// Complete output of the 3D staggered element-birth thermo-elastoplastic welding solve.
#[derive(Clone, Debug)]
pub struct WeldProcessResult {
    pub times_s: Vec<f64>,
    pub temp_final_k: Vec<f64>,
    pub temp_peak_k: Vec<f64>,
    /// Nodal cooling time $t_{8/5}$ from $1073.15\text{ K}$ ($800\,^\circ\text{C}$) to $773.15\text{ K}$ ($500\,^\circ\text{C}$) [s]; `NaN` if not traversed.
    pub t_85_node_s: Vec<f64>,
    pub t_85_mean_s: f64,
    pub t_85_min_s: f64,
    pub t_85_max_s: f64,
    /// Maximum fusion-zone penetration depth ($T_{\text{peak}} \ge T_{\text{solidus}}$) [m].
    pub fusion_depth_m: f64,
    /// Maximum fusion-zone width ($T_{\text{peak}} \ge T_{\text{solidus}}$) [m].
    pub fusion_width_m: f64,
    /// Total length of the active weld path whose peak temperature reached $T_{\text{solidus}}$ [m].
    pub melted_length_m: f64,
    /// Total length of active weld path segments [m].
    pub path_length_m: f64,
    /// Unmelted arc-loss gap length (`path_length_m - melted_length_m`) [m].
    pub unmelted_gap_m: f64,
    /// Final nodal displacement field (`3 * n_nodes`) [m].
    pub u_final_m: Vec<f64>,
    pub max_distortion_m: f64,
    /// Element-averaged residual von Mises stress [Pa].
    pub vm_stress_elem_pa: Vec<f64>,
    /// Nodal-averaged residual von Mises stress [Pa].
    pub vm_stress_node_pa: Vec<f64>,
    pub max_vm_stress_pa: f64,
    /// Element-averaged equivalent plastic strain $\bar{\varepsilon}_p$ [-].
    pub pbar_elem: Vec<f64>,
    pub max_pbar: f64,
    /// Total arc/laser energy absorbed [J].
    pub energy_input_j: f64,
    /// Cumulative convective + radiative heat loss across active free surfaces [J].
    pub energy_loss_j: f64,
    /// Net enthalpy rise relative to initial state [J].
    pub energy_stored_j: f64,
    /// Normalized thermal energy balance residual `|E_in - E_loss - E_stored| / max(E_in, 1)`.
    pub energy_balance_rel_err: f64,
    pub history: Vec<WeldHistoryPoint>,
    pub snapshots: Vec<WeldSnapshot>,
}

/// 3D J2 radial-return constitutive evaluator (Voigt order `[xx, yy, zz, yz, xz, xy]`, engineering shear).
///
/// Returns `(cauchy_stress, eps_p_new, pbar_new, c_alg)`.
pub fn j2_radial_return(
    eps_e_tr: [f64; 6],
    eps_p_n: [f64; 6],
    pbar_n: f64,
    e_mod: f64,
    nu: f64,
    sig_y: f64,
    hard_h: f64,
) -> ([f64; 6], [f64; 6], f64, [[f64; 6]; 6]) {
    let k_bulk = e_mod / (3.0 * (1.0 - 2.0 * nu));
    let g_shear = e_mod / (2.0 * (1.0 + nu));
    let theta = eps_e_tr[0] + eps_e_tr[1] + eps_e_tr[2];
    let p_mean = k_bulk * theta;

    let s_tr = [
        2.0 * g_shear * (eps_e_tr[0] - theta / 3.0),
        2.0 * g_shear * (eps_e_tr[1] - theta / 3.0),
        2.0 * g_shear * (eps_e_tr[2] - theta / 3.0),
        g_shear * eps_e_tr[3],
        g_shear * eps_e_tr[4],
        g_shear * eps_e_tr[5],
    ];
    let s_norm = (s_tr[0] * s_tr[0]
        + s_tr[1] * s_tr[1]
        + s_tr[2] * s_tr[2]
        + 2.0 * (s_tr[3] * s_tr[3] + s_tr[4] * s_tr[4] + s_tr[5] * s_tr[5]))
        .sqrt();
    let vm_tr = 1.5_f64.sqrt() * s_norm;
    let sy_curr = sig_y + hard_h * pbar_n;
    let f_tr = vm_tr - sy_curr;

    let lam = k_bulk - 2.0 * g_shear / 3.0;
    let mut c_el = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c_el[i][j] = lam;
        }
        c_el[i][i] = lam + 2.0 * g_shear;
        c_el[i + 3][i + 3] = g_shear;
    }

    if f_tr <= 0.0 || vm_tr <= 1e-30 {
        let sig = [s_tr[0] + p_mean, s_tr[1] + p_mean, s_tr[2] + p_mean, s_tr[3], s_tr[4], s_tr[5]];
        return (sig, eps_p_n, pbar_n, c_el);
    }

    let dlam = f_tr / (3.0 * g_shear + hard_h);
    let beta = (1.0 - (3.0 * g_shear * dlam) / vm_tr).max(0.0);
    let sig = [
        beta * s_tr[0] + p_mean,
        beta * s_tr[1] + p_mean,
        beta * s_tr[2] + p_mean,
        beta * s_tr[3],
        beta * s_tr[4],
        beta * s_tr[5],
    ];

    let fac = 1.5 * dlam / vm_tr;
    let eps_p_new = [
        eps_p_n[0] + fac * s_tr[0],
        eps_p_n[1] + fac * s_tr[1],
        eps_p_n[2] + fac * s_tr[2],
        eps_p_n[3] + 2.0 * fac * s_tr[3],
        eps_p_n[4] + 2.0 * fac * s_tr[4],
        eps_p_n[5] + 2.0 * fac * s_tr[5],
    ];
    let pbar_new = pbar_n + dlam;

    let n_vec =
        [s_tr[0] / s_norm, s_tr[1] / s_norm, s_tr[2] / s_norm, s_tr[3] / s_norm, s_tr[4] / s_norm, s_tr[5] / s_norm];
    let gamma_bar = beta - hard_h / (3.0 * g_shear + hard_h);

    let mut c_alg = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let bulk_ij = if i < 3 && j < 3 { k_bulk } else { 0.0 };
            let dev_ij = if i < 3 && j < 3 {
                (if i == j { 1.0 } else { 0.0 }) - 1.0 / 3.0
            } else if i >= 3 && i == j {
                0.5
            } else {
                0.0
            };
            c_alg[i][j] = bulk_ij + 2.0 * g_shear * (beta * dev_ij - gamma_bar * n_vec[i] * n_vec[j]);
        }
    }
    (sig, eps_p_new, pbar_new, c_alg)
}

#[inline]
fn von_mises_stress(s: &[f64; 6]) -> f64 {
    (0.5 * ((s[0] - s[1]).powi(2)
        + (s[1] - s[2]).powi(2)
        + (s[2] - s[0]).powi(2)
        + 6.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])))
        .max(0.0)
        .sqrt()
}

/// Precomputed element shape gradients, quadrature weights, and unit thermal stiffness.
struct ElemGeom {
    nodes: Vec<usize>,
    /// Per Gauss point: `(world_pos, shape_vals, dndx_cols, det_w)`.
    gps: Vec<([f64; 3], Vec<f64>, Vec<[f64; 3]>, f64)>,
    vol: f64,
    /// Precomputed `∫ (∇N_a · ∇N_b) dV` (`m × m` row-major in first `m*m` entries, `m <= 8`).
    k_t_unit: [f64; 64],
}

fn compute_k_t_unit(m: usize, gps: &[([f64; 3], Vec<f64>, Vec<[f64; 3]>, f64)]) -> [f64; 64] {
    let mut k_unit = [0.0_f64; 64];
    for (_, _, dndx, w) in gps {
        for a in 0..m {
            for b in 0..m {
                k_unit[a * m + b] += w * dot3(dndx[a], dndx[b]);
            }
        }
    }
    k_unit
}

/// Precomputes constant isotropic linear-elastic quiet stiffness matrix `K_e(ALPHA_QUIET * e0, nu)`
/// for an element that starts inactive (`elem_birth_time > 0.0`), avoiding Gauss-point quadrature
/// and J2 return-mapping while the element has not yet been deposited.
fn compute_quiet_mech_ke(g: &ElemGeom, e_quiet: f64, nu: f64) -> Box<[f64; 576]> {
    let k_bulk = e_quiet / (3.0 * (1.0 - 2.0 * nu));
    let g_shear = e_quiet / (2.0 * (1.0 + nu));
    let lam = k_bulk - 2.0 * g_shear / 3.0;
    let mut c_el = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c_el[i][j] = lam;
        }
        c_el[i][i] = lam + 2.0 * g_shear;
        c_el[i + 3][i + 3] = g_shear;
    }
    let m = g.nodes.len();
    let ldof = 3 * m;
    let mut ke = Box::new([0.0_f64; 576]);
    let mut cb = [[0.0_f64; 6]; 24];
    for (_, _, dndx, w) in &g.gps {
        for a in 0..m {
            let [bx, by, bz] = dndx[a];
            let base = 3 * a;
            for r in 0..6 {
                cb[base][r] = c_el[r][0] * bx + c_el[r][4] * bz + c_el[r][5] * by;
                cb[base + 1][r] = c_el[r][1] * by + c_el[r][3] * bz + c_el[r][5] * bx;
                cb[base + 2][r] = c_el[r][2] * bz + c_el[r][3] * by + c_el[r][4] * bx;
            }
        }
        for a in 0..m {
            let [bx, by, bz] = dndx[a];
            let r0 = (3 * a) * ldof;
            let r1 = r0 + ldof;
            let r2 = r1 + ldof;
            for col in 0..ldof {
                let v = &cb[col];
                ke[r0 + col] += w * (bx * v[0] + bz * v[4] + by * v[5]);
                ke[r1 + col] += w * (by * v[1] + bz * v[3] + bx * v[5]);
                ke[r2 + col] += w * (bz * v[2] + by * v[3] + bx * v[4]);
            }
        }
    }
    ke
}

/// Per-element thermal assembly output for parallel evaluation + deterministic ordered scatter.
#[derive(Clone, Copy)]
struct ThermElemOut {
    fe: [f64; 8],
    ke: [f64; 64],
}

impl Default for ThermElemOut {
    fn default() -> Self {
        Self { fe: [0.0; 8], ke: [0.0; 64] }
    }
}

/// Per-element mechanical assembly output for parallel evaluation + deterministic ordered scatter.
#[derive(Clone, Copy)]
struct MechElemOut {
    fe: [f64; 24],
    ke: [f64; 576],
}

impl Default for MechElemOut {
    fn default() -> Self {
        Self { fe: [0.0; 24], ke: [0.0; 576] }
    }
}

fn build_elem_geom(mesh: &WeldMesh3d) -> Result<Vec<ElemGeom>, String> {
    let ne = mesh.elems.len();
    let mut out = Vec::with_capacity(ne);
    match &mesh.elems {
        WeldElems::Tet4(tets) => {
            for t in tets {
                let c = [mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]], mesh.nodes[t[3]]];
                let m = [
                    [c[1][0] - c[0][0], c[2][0] - c[0][0], c[3][0] - c[0][0]],
                    [c[1][1] - c[0][1], c[2][1] - c[0][1], c[3][1] - c[0][1]],
                    [c[1][2] - c[0][2], c[2][2] - c[0][2], c[3][2] - c[0][2]],
                ];
                let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
                if det.abs() <= 1e-24 {
                    return Err("degenerate Tet4 element in WeldMesh3d".into());
                }
                let vol = det.abs() / 6.0;
                let inv = [
                    [
                        (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
                        (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
                        (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
                    ],
                    [
                        (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
                        (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
                        (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
                    ],
                    [
                        (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
                        (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
                        (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
                    ],
                ];
                // grad N_k = inv^T * dN_k/dxi
                let dn_ref = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                let mut dndx = Vec::with_capacity(4);
                for g in dn_ref {
                    dndx.push([
                        inv[0][0] * g[0] + inv[1][0] * g[1] + inv[2][0] * g[2],
                        inv[0][1] * g[0] + inv[1][1] * g[1] + inv[2][1] * g[2],
                        inv[0][2] * g[0] + inv[1][2] * g[1] + inv[2][2] * g[2],
                    ]);
                }
                let cen = scale3(add3(add3(c[0], c[1]), add3(c[2], c[3])), 0.25);
                let gps = vec![(cen, vec![0.25; 4], dndx, vol)];
                let k_t_unit = compute_k_t_unit(4, &gps);
                out.push(ElemGeom { nodes: t.to_vec(), gps, vol, k_t_unit });
            }
        }
        WeldElems::Hex8(hexs) => {
            const CORNERS: [[f64; 3]; 8] = [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ];
            let g = 1.0 / 3.0_f64.sqrt();
            let gp = [-g, g];
            for h in hexs {
                let coords: [[f64; 3]; 8] = h.map(|n| mesh.nodes[n]);
                let mut gps = Vec::with_capacity(8);
                let mut vol = 0.0;
                for &xi in &gp {
                    for &eta in &gp {
                        for &zeta in &gp {
                            let mut n_vals = Vec::with_capacity(8);
                            let mut dn_nat = [[0.0_f64; 3]; 8];
                            let mut xq = [0.0; 3];
                            for (a, cr) in CORNERS.iter().enumerate() {
                                let nv = 0.125 * (1.0 + cr[0] * xi) * (1.0 + cr[1] * eta) * (1.0 + cr[2] * zeta);
                                n_vals.push(nv);
                                for d in 0..3 {
                                    xq[d] += nv * coords[a][d];
                                }
                                dn_nat[a][0] = 0.125 * cr[0] * (1.0 + cr[1] * eta) * (1.0 + cr[2] * zeta);
                                dn_nat[a][1] = 0.125 * cr[1] * (1.0 + cr[0] * xi) * (1.0 + cr[2] * zeta);
                                dn_nat[a][2] = 0.125 * cr[2] * (1.0 + cr[0] * xi) * (1.0 + cr[1] * eta);
                            }
                            let mut jac = [[0.0_f64; 3]; 3];
                            for a in 0..8 {
                                for r in 0..3 {
                                    for s in 0..3 {
                                        jac[s][r] += dn_nat[a][s] * coords[a][r];
                                    }
                                }
                            }
                            let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
                                - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
                                + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
                            if !(det > 1e-24) {
                                return Err("inverted or degenerate Hex8 element in WeldMesh3d".into());
                            }
                            let inv = [
                                [
                                    (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
                                    (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
                                    (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
                                ],
                                [
                                    (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
                                    (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
                                    (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
                                ],
                                [
                                    (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
                                    (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
                                    (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
                                ],
                            ];
                            let mut dndx = Vec::with_capacity(8);
                            for a in 0..8 {
                                dndx.push([
                                    inv[0][0] * dn_nat[a][0] + inv[0][1] * dn_nat[a][1] + inv[0][2] * dn_nat[a][2],
                                    inv[1][0] * dn_nat[a][0] + inv[1][1] * dn_nat[a][1] + inv[1][2] * dn_nat[a][2],
                                    inv[2][0] * dn_nat[a][0] + inv[2][1] * dn_nat[a][1] + inv[2][2] * dn_nat[a][2],
                                ]);
                            }
                            vol += det;
                            gps.push((xq, n_vals, dndx, det));
                        }
                    }
                }
                let k_t_unit = compute_k_t_unit(8, &gps);
                out.push(ElemGeom { nodes: h.to_vec(), gps, vol, k_t_unit });
            }
        }
    }
    Ok(out)
}

/// Precomputed boundary face metadata for dynamic active-birth free-surface BCs.
struct MeshFace {
    elem: usize,
    neighbor: Option<usize>,
    nodes: Vec<usize>,
    area: f64,
    centroid: [f64; 3],
    normal: [f64; 3],
    is_bottom: bool,
}

fn build_mesh_faces(mesh: &WeldMesh3d) -> Vec<MeshFace> {
    let mut z_min = f64::INFINITY;
    for p in &mesh.nodes {
        z_min = z_min.min(p[2]);
    }
    let mut key_map: HashMap<Vec<usize>, Vec<(usize, Vec<usize>)>> = HashMap::new();
    match &mesh.elems {
        WeldElems::Tet4(tets) => {
            const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
            for (ei, el) in tets.iter().enumerate() {
                for f in FACES {
                    let fnodes = vec![el[f[0]], el[f[1]], el[f[2]]];
                    let mut key = fnodes.clone();
                    key.sort_unstable();
                    key_map.entry(key).or_default().push((ei, fnodes));
                }
            }
        }
        WeldElems::Hex8(hexs) => {
            const FACES: [[usize; 4]; 6] =
                [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
            for (ei, el) in hexs.iter().enumerate() {
                for f in FACES {
                    let fnodes = vec![el[f[0]], el[f[1]], el[f[2]], el[f[3]]];
                    let mut key = fnodes.clone();
                    key.sort_unstable();
                    key_map.entry(key).or_default().push((ei, fnodes));
                }
            }
        }
    }

    let mut faces = Vec::new();
    for entries in key_map.into_values() {
        for idx in 0..entries.len() {
            let (elem, ref fnodes) = entries[idx];
            let neighbor = if entries.len() == 2 { Some(entries[1 - idx].0) } else { None };
            // Only track faces that are either exterior OR could become exposed due to birth time difference
            if let Some(nbr) = neighbor
                && (mesh.elem_birth_time[elem] - mesh.elem_birth_time[nbr]).abs() < 1e-12
            {
                continue;
            }
            let (area, centroid, normal) = face_geom(&mesh.nodes, fnodes);
            if area <= 1e-18 {
                continue;
            }
            let is_bottom = fnodes.iter().all(|&n| (mesh.nodes[n][2] - z_min).abs() < 1e-6);
            faces.push(MeshFace { elem, neighbor, nodes: fnodes.clone(), area, centroid, normal, is_bottom });
        }
    }
    faces
}

fn face_geom(nodes: &[[f64; 3]], fnodes: &[usize]) -> (f64, [f64; 3], [f64; 3]) {
    if fnodes.len() == 3 {
        let (a, b, c) = (nodes[fnodes[0]], nodes[fnodes[1]], nodes[fnodes[2]]);
        let cr = cross3(sub3(b, a), sub3(c, a));
        let l = len3(cr);
        let cen = scale3(add3(a, add3(b, c)), 1.0 / 3.0);
        (0.5 * l, cen, norm_or(cr, [0.0, 0.0, 1.0]))
    } else {
        let (a, b, c, d) = (nodes[fnodes[0]], nodes[fnodes[1]], nodes[fnodes[2]], nodes[fnodes[3]]);
        let cr1 = cross3(sub3(b, a), sub3(c, a));
        let cr2 = cross3(sub3(c, a), sub3(d, a));
        let cr = add3(cr1, cr2);
        let l = len3(cr);
        let cen = scale3(add3(add3(a, b), add3(c, d)), 0.25);
        (0.5 * l, cen, norm_or(cr, [0.0, 0.0, 1.0]))
    }
}

/// Precomputed fixed CSC-ordered deduplicated triplet buffer and element-to-slot map for
/// zero-allocation Newton Jacobian assembly across steps and iterations.
struct FixedTripletPattern {
    trips: Vec<(u32, u32, f64)>,
    elem_slots: Vec<u32>,
    elem_offsets: Vec<usize>,
    diag_slots: Vec<u32>,
    contact_slots: Vec<(u32, f64)>,
}

impl FixedTripletPattern {
    fn finalize(mut col_rows: Vec<Vec<u32>>) -> (Vec<(u32, u32, f64)>, Vec<usize>, Vec<Vec<u32>>) {
        let n_free = col_rows.len();
        let mut col_ptr = Vec::with_capacity(n_free + 1);
        col_ptr.push(0usize);
        let mut nnz = 0usize;
        for col in &mut col_rows {
            col.sort_unstable();
            col.dedup();
            nnz += col.len();
            col_ptr.push(nnz);
        }
        debug_assert!(nnz < u32::MAX as usize);
        let mut trips = Vec::with_capacity(nnz);
        for (c, rows) in col_rows.iter().enumerate() {
            let cu = c as u32;
            for &r in rows {
                trips.push((r, cu, 0.0));
            }
        }
        (trips, col_ptr, col_rows)
    }

    fn build_thermal(
        n_nodes: usize,
        geoms: &[ElemGeom],
        red: &Reduction,
        contact_trips: &[(u32, u32, f64)],
    ) -> Self {
        let n_free = red.n_free();
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n_free];
        for i in 0..n_nodes {
            let r = red.map[i];
            if r != u32::MAX {
                col_rows[r as usize].push(r);
            }
        }
        let mut total_elem_slots = 0usize;
        for g in geoms {
            let m = g.nodes.len();
            debug_assert!(m <= 8);
            total_elem_slots += m * m;
            let mut free_n = [0u32; 8];
            let mut nf_el = 0usize;
            for &nid in &g.nodes {
                let r = red.map[nid];
                if r != u32::MAX {
                    free_n[nf_el] = r;
                    nf_el += 1;
                }
            }
            for &rb in &free_n[..nf_el] {
                col_rows[rb as usize].extend_from_slice(&free_n[..nf_el]);
            }
        }
        for &(r, c, _) in contact_trips {
            let ra = red.map[r as usize];
            let rb = red.map[c as usize];
            if ra != u32::MAX && rb != u32::MAX {
                col_rows[rb as usize].push(ra);
            }
        }
        let (trips, col_ptr, col_rows) = Self::finalize(col_rows);
        let slot_of = |r: u32, c: u32| -> u32 {
            let cu = c as usize;
            let pos = col_rows[cu].binary_search(&r).expect("thermal pattern entry present");
            (col_ptr[cu] + pos) as u32
        };

        let mut diag_slots = vec![u32::MAX; n_nodes];
        for i in 0..n_nodes {
            let r = red.map[i];
            if r != u32::MAX {
                diag_slots[i] = slot_of(r, r);
            }
        }
        let mut elem_offsets = Vec::with_capacity(geoms.len() + 1);
        let mut elem_slots = Vec::with_capacity(total_elem_slots);
        elem_offsets.push(0);
        for g in geoms {
            for &na in &g.nodes {
                let ra = red.map[na];
                for &nb in &g.nodes {
                    let rb = red.map[nb];
                    let slot = if ra != u32::MAX && rb != u32::MAX { slot_of(ra, rb) } else { u32::MAX };
                    elem_slots.push(slot);
                }
            }
            elem_offsets.push(elem_slots.len());
        }
        let mut contact_slots = Vec::with_capacity(contact_trips.len());
        for &(r, c, v) in contact_trips {
            let ra = red.map[r as usize];
            let rb = red.map[c as usize];
            if ra != u32::MAX && rb != u32::MAX {
                contact_slots.push((slot_of(ra, rb), v));
            }
        }
        Self { trips, elem_slots, elem_offsets, diag_slots, contact_slots }
    }

    fn build_mech(geoms: &[ElemGeom], red: &Reduction, contact_trips: &[(u32, u32, f64)]) -> Self {
        let n_free = red.n_free();
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n_free];
        let mut total_elem_slots = 0usize;
        for g in geoms {
            let m = g.nodes.len();
            debug_assert!(m <= 8);
            let ldof = 3 * m;
            total_elem_slots += ldof * ldof;
            let mut free_d = [0u32; 24];
            let mut nf_el = 0usize;
            for &nid in &g.nodes {
                for comp in 0..3 {
                    let r = red.map[3 * nid + comp];
                    if r != u32::MAX {
                        free_d[nf_el] = r;
                        nf_el += 1;
                    }
                }
            }
            for &rb in &free_d[..nf_el] {
                col_rows[rb as usize].extend_from_slice(&free_d[..nf_el]);
            }
        }
        for &(r, c, _) in contact_trips {
            let ra = red.map[r as usize];
            let rb = red.map[c as usize];
            if ra != u32::MAX && rb != u32::MAX {
                col_rows[rb as usize].push(ra);
            }
        }
        let (trips, col_ptr, col_rows) = Self::finalize(col_rows);
        let slot_of = |r: u32, c: u32| -> u32 {
            let cu = c as usize;
            let pos = col_rows[cu].binary_search(&r).expect("mechanical pattern entry present");
            (col_ptr[cu] + pos) as u32
        };

        let mut elem_offsets = Vec::with_capacity(geoms.len() + 1);
        let mut elem_slots = Vec::with_capacity(total_elem_slots);
        elem_offsets.push(0);
        for g in geoms {
            for &na in &g.nodes {
                for ca in 0..3 {
                    let ra = red.map[3 * na + ca];
                    for &nb in &g.nodes {
                        for cb in 0..3 {
                            let rb = red.map[3 * nb + cb];
                            let slot = if ra != u32::MAX && rb != u32::MAX { slot_of(ra, rb) } else { u32::MAX };
                            elem_slots.push(slot);
                        }
                    }
                }
            }
            elem_offsets.push(elem_slots.len());
        }
        let mut contact_slots = Vec::with_capacity(contact_trips.len());
        for &(r, c, v) in contact_trips {
            let ra = red.map[r as usize];
            let rb = red.map[c as usize];
            if ra != u32::MAX && rb != u32::MAX {
                contact_slots.push((slot_of(ra, rb), v));
            }
        }
        Self { trips, elem_slots, elem_offsets, diag_slots: Vec::new(), contact_slots }
    }

    #[inline]
    fn clear_values(&mut self) {
        for entry in &mut self.trips {
            entry.2 = 0.0;
        }
    }
}

/// Coupled staggered 3D welding element-birth + J2 thermo-elastoplastic FEM solver.
pub struct WeldBirthSolver {
    pub mesh: WeldMesh3d,
    pub mat: WeldMaterial,
    pub source: WeldHeatSource,
    pub cfg: WeldProcessConfig,
    pub contacts: Vec<WeldBondedInterface>,
}

impl WeldBirthSolver {
    pub fn new(mesh: WeldMesh3d, mat: WeldMaterial, source: WeldHeatSource, cfg: WeldProcessConfig) -> Self {
        Self { mesh, mat, source, cfg, contacts: Vec::new() }
    }

    pub fn with_contacts(mut self, contacts: Vec<WeldBondedInterface>) -> Self {
        self.contacts = contacts;
        self
    }

    /// Runs the coupled transient thermal + quiet element-birth J2 mechanical solve.
    pub fn solve(&self) -> Result<WeldProcessResult, String> {
        let n_nodes = self.mesh.nodes.len();
        let ne = self.mesh.elems.len();
        if n_nodes == 0 || ne == 0 {
            return Err("WeldBirthSolver requires a non-empty 3D mesh".into());
        }
        if self.cfg.dt_s <= 0.0 || self.cfg.t_end_s <= 0.0 {
            return Err("WeldBirthSolver dt_s and t_end_s must be positive".into());
        }

        let geoms = build_elem_geom(&self.mesh)?;
        let faces = build_mesh_faces(&self.mesh);
        let ndof_m = 3 * n_nodes;

        let mut fixed_t = vec![false; n_nodes];
        let mut t_curr = vec![self.cfg.t_init_k; n_nodes];
        for &(nid, tk) in &self.cfg.fixed_temps {
            if nid < n_nodes {
                fixed_t[nid] = true;
                t_curr[nid] = tk;
            }
        }
        let red_t = Reduction::new(&fixed_t);

        let mut fixed_m = vec![false; ndof_m];
        let mut u_curr = vec![0.0_f64; ndof_m];
        for &(dof, val) in &self.cfg.fixed_dofs {
            if dof < ndof_m {
                fixed_m[dof] = true;
                u_curr[dof] = val;
            }
        }
        let red_m = Reduction::new(&fixed_m);

        let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &self.mesh.nodes {
            for d in 0..3 {
                bmin[d] = bmin[d].min(p[d]);
                bmax[d] = bmax[d].max(p[d]);
            }
        }
        let l_char = len3(sub3(bmax, bmin)).max(1e-3);
        let e0 = self.mat.young(self.cfg.t_init_k);
        let sy0 = self.mat.yield_stress(self.cfg.t_init_k);

        let mut contact_t_trips: Vec<(u32, u32, f64)> = Vec::new();
        let mut contact_m_trips: Vec<(u32, u32, f64)> = Vec::new();
        for iface in &self.contacts {
            if iface.h_conductance_w_m2k > 0.0 {
                contact_t_trips.extend(iface.contact.thermal_conductance(iface.h_conductance_w_m2k));
            }
            if iface.penalty_n_pa_m > 0.0 || iface.penalty_t_pa_m > 0.0 {
                contact_m_trips.extend(iface.contact.structural_penalty(iface.penalty_n_pa_m, iface.penalty_t_pa_m));
            }
        }

        // Mechanical internal state per element Gauss point
        let mut eps_birth: Vec<Vec<[f64; 6]>> = geoms.iter().map(|g| vec![[0.0; 6]; g.gps.len()]).collect();
        let mut eps_th: Vec<Vec<[f64; 6]>> = geoms.iter().map(|g| vec![[0.0; 6]; g.gps.len()]).collect();
        let mut eps_p: Vec<Vec<[f64; 6]>> = geoms.iter().map(|g| vec![[0.0; 6]; g.gps.len()]).collect();
        let mut pbar: Vec<Vec<f64>> = geoms.iter().map(|g| vec![0.0; g.gps.len()]).collect();
        let mut elem_active: Vec<bool> = (0..ne).map(|e| self.mesh.elem_birth_time[e] <= 0.0).collect();

        let n_steps = (self.cfg.t_end_s / self.cfg.dt_s).ceil().max(1.0) as usize;
        let dt = self.cfg.t_end_s / n_steps as f64;

        let mut temp_peak = t_curr.clone();
        // Cooling time t_85 tracking: time when node drops past 1073.15 K and 773.15 K after peaking >= 1073.15 K
        let mut t_cross_800 = vec![f64::NAN; n_nodes];
        let mut t_cross_500 = vec![f64::NAN; n_nodes];
        let mut reached_800 = vec![false; n_nodes];

        let mut times_s = Vec::with_capacity(n_steps + 1);
        let mut history = Vec::with_capacity(n_steps + 1);
        let mut snapshots = Vec::new();
        times_s.push(0.0);
        history.push(WeldHistoryPoint {
            t_s: 0.0,
            t_max_k: t_curr.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            t_weld_zone_k: self.cfg.t_init_k,
            max_distortion_m: 0.0,
            max_vm_stress_pa: 0.0,
            active_power_w: self.source.evaluate_at(0.0).power_eff_w,
        });

        let mut energy_input_j = 0.0_f64;
        let mut energy_loss_j = 0.0_f64;
        let mut energy_birth_added_j = 0.0_f64;

        let mut thermal_solver: Option<DirectSolver> = None;
        let mut mech_solver: Option<DirectSolver> = None;
        let mut pat_t = FixedTripletPattern::build_thermal(n_nodes, &geoms, &red_t, &contact_t_trips);
        let mut pat_m = FixedTripletPattern::build_mech(&geoms, &red_m, &contact_m_trips);
        let mut res_t = vec![0.0_f64; n_nodes];
        let mut neg_rr_t = vec![0.0_f64; red_t.n_free()];
        let mut dt_full = vec![0.0_f64; n_nodes];
        let mut cand_t = vec![0.0_f64; n_nodes];
        let mut f_int = vec![0.0_f64; ndof_m];
        let mut neg_rr_m = vec![0.0_f64; red_m.n_free()];
        let mut du_full = vec![0.0_f64; ndof_m];
        let mut cand_m = vec![0.0_f64; ndof_m];
        let mut t_elem_prev: Vec<f64> = vec![self.cfg.t_init_k; ne];
        let mut vm_elem = vec![0.0_f64; ne];
        let quiet_ke_m: Vec<Option<Box<[f64; 576]>>> = geoms
            .iter()
            .enumerate()
            .map(|(e, g)| {
                if self.mesh.elem_birth_time[e] > 0.0 {
                    Some(compute_quiet_mech_ke(g, ALPHA_QUIET * e0, self.mat.poisson))
                } else {
                    None
                }
            })
            .collect();
        let mut therm_par_buf: Vec<ThermElemOut> = Vec::new();
        let mut mech_par_buf: Vec<MechElemOut> = Vec::new();

        // Initial lumped volume per node for initial energy baseline
        let mut v_node_init = vec![0.0_f64; n_nodes];
        for (e, g) in geoms.iter().enumerate() {
            let act0 = self.mesh.elem_birth_time[e] <= 0.0;
            let scale = if act0 { 1.0 } else { ALPHA_QUIET };
            for (_, n_vals, _, w) in &g.gps {
                for (a, &nid) in g.nodes.iter().enumerate() {
                    v_node_init[nid] += scale * n_vals[a] * w;
                }
            }
        }
        let h_init_total: f64 = v_node_init
            .iter()
            .zip(&t_curr)
            .map(|(&v, &tk)| v * self.mat.volumetric_enthalpy(tk, self.cfg.t_init_k))
            .sum();

        for step in 0..n_steps {
            let t_mid = (step as f64 + 0.5) * dt;
            let t_next = (step + 1) as f64 * dt;
            let torch = self.source.evaluate_at(t_mid);

            // Detect newly activated elements at t_next
            let prev_active = elem_active.clone();
            for e in 0..ne {
                elem_active[e] = self.mesh.elem_birth_time[e] <= t_next + 1e-12;
            }

            // Track enthalpy of newly activated quiet elements so energy balance closes cleanly
            for (e, g) in geoms.iter().enumerate() {
                if elem_active[e] && !prev_active[e] {
                    for (_, n_vals, _, w) in &g.gps {
                        for (a, &nid) in g.nodes.iter().enumerate() {
                            energy_birth_added_j += (1.0 - ALPHA_QUIET)
                                * n_vals[a]
                                * w
                                * self.mat.volumetric_enthalpy(t_curr[nid], self.cfg.t_init_k);
                        }
                    }
                }
            }

            // 1. Lumped nodal volumes for thermal enthalpy step (invariant active/quiet scaling at t_next)
            let mut v_node = vec![0.0_f64; n_nodes];
            for (e, g) in geoms.iter().enumerate() {
                let scale = if elem_active[e] { 1.0 } else { ALPHA_QUIET };
                for (_, n_vals, _, w) in &g.gps {
                    for (a, &nid) in g.nodes.iter().enumerate() {
                        v_node[nid] += scale * n_vals[a] * w;
                    }
                }
            }

            // 2. Volumetric Goldak source + active free-surface Gaussian flux
            let mut q_nodal = vec![0.0_f64; n_nodes];
            let mut q_raw_sum = 0.0_f64;
            for (e, g) in geoms.iter().enumerate() {
                if !elem_active[e] {
                    continue;
                }
                for (xq, n_vals, _, w) in &g.gps {
                    let qv = self.source.goldak_density(&torch, *xq);
                    if qv > 0.0 {
                        let qw = qv * w;
                        q_raw_sum += qw;
                        for (a, &nid) in g.nodes.iter().enumerate() {
                            q_nodal[nid] += n_vals[a] * qw;
                        }
                    }
                }
            }
            if self.source.normalize_volumetric && q_raw_sum > 0.25 * torch.power_eff_w && torch.power_eff_w > 0.0 {
                let fac = torch.power_eff_w / q_raw_sum;
                for v in &mut q_nodal {
                    *v *= fac;
                }
            }

            // Active free surface faces for Gaussian surface flux + convection/radiation
            let active_faces: Vec<&MeshFace> = faces
                .iter()
                .filter(|f| elem_active[f.elem] && f.neighbor.is_none_or(|nbr| !elem_active[nbr]))
                .collect();

            if matches!(self.source.kind, WeldHeatSourceKind::GaussianSurface { .. }) {
                for f in &active_faces {
                    let qf = self.source.gaussian_surface_flux(&torch, f.centroid, f.normal);
                    if qf > 0.0 {
                        let share = qf * f.area / f.nodes.len() as f64;
                        for &nid in &f.nodes {
                            q_nodal[nid] += share;
                        }
                    }
                }
            }
            let step_q_in: f64 = q_nodal.iter().sum();
            energy_input_j += step_q_in * dt;

            // 3. Implicit enthalpy-conserving thermal solve with Armijo backtracking line search
            //    (breaks limit cycles across the [T_solidus, T_liquidus] latent-heat jump).
            let t_prev = t_curr.clone();
            let h_prev: Vec<f64> =
                t_prev.iter().map(|&tk| self.mat.volumetric_enthalpy(tk, self.cfg.t_init_k)).collect();
            let mut t_iter = t_prev.clone();

            for it in 0..24 {
                self.eval_thermal_system(
                    &t_iter,
                    &v_node,
                    &h_prev,
                    dt,
                    &q_nodal,
                    &geoms,
                    &elem_active,
                    &active_faces,
                    &contact_t_trips,
                    &mut res_t,
                    Some(&mut pat_t),
                    &mut therm_par_buf,
                );
                let mut rn2 = 0.0_f64;
                for (k, &g) in red_t.free.iter().enumerate() {
                    let v = res_t[g as usize];
                    rn2 += v * v;
                    neg_rr_t[k] = -v;
                }
                let rn = rn2.sqrt();
                if it > 0 && rn <= 1e-8 * (step_q_in.abs() + 1.0) {
                    break;
                }
                if red_t.n_free() == 0 {
                    break;
                }
                match &mut thermal_solver {
                    Some(s) => s.refactor_values(red_t.n_free(), &pat_t.trips, true)?,
                    None => thermal_solver = Some(DirectSolver::factor(red_t.n_free(), &pat_t.trips, true)?),
                }
                let dt_free = thermal_solver.as_ref().unwrap().solve(&neg_rr_t);
                red_t.scatter(&dt_free, &mut dt_full);

                let mut alpha = 1.0_f64;
                let mut accepted = false;
                for _ in 0..12 {
                    for i in 0..n_nodes {
                        cand_t[i] = if fixed_t[i] { t_iter[i] } else { (t_iter[i] + alpha * dt_full[i]).max(50.0) };
                    }
                    self.eval_thermal_system(
                        &cand_t,
                        &v_node,
                        &h_prev,
                        dt,
                        &q_nodal,
                        &geoms,
                        &elem_active,
                        &active_faces,
                        &contact_t_trips,
                        &mut res_t,
                        None,
                        &mut therm_par_buf,
                    );
                    let rc_norm = red_t.free.iter().map(|&g| { let v = res_t[g as usize]; v * v }).sum::<f64>().sqrt();
                    if rc_norm < (1.0 - 1e-4 * alpha) * rn || rc_norm <= 1e-10 {
                        t_iter.copy_from_slice(&cand_t);
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for i in 0..n_nodes {
                        if !fixed_t[i] {
                            t_iter[i] = (t_iter[i] + alpha * dt_full[i]).max(50.0);
                        }
                    }
                }
                let step_norm = dt_free.iter().map(|v| alpha * v.abs()).fold(0.0_f64, f64::max);
                if step_norm < 1e-5 {
                    break;
                }
            }
            t_curr = t_iter;

            // Boundary heat loss audit over active free faces (+ fixed-temp boundary sink if any)
            for f in &active_faces {
                let (h_c, t_inf) = if f.is_bottom {
                    self.cfg.bottom_fixture_conv.unwrap_or((self.cfg.h_conv_w_m2k, self.cfg.t_ambient_k))
                } else {
                    (self.cfg.h_conv_w_m2k, self.cfg.t_ambient_k)
                };
                let share_a = f.area / f.nodes.len() as f64;
                for &nid in &f.nodes {
                    let ts = t_curr[nid];
                    let ta = self.cfg.t_ambient_k;
                    let q_loss = h_c * (ts - t_inf) + self.mat.emissivity * SIGMA_SB * (ts.powi(4) - ta.powi(4));
                    energy_loss_j += share_a * q_loss * dt;
                }
            }
            if !self.cfg.fixed_temps.is_empty() {
                self.eval_thermal_system(
                    &t_curr,
                    &v_node,
                    &h_prev,
                    dt,
                    &q_nodal,
                    &geoms,
                    &elem_active,
                    &active_faces,
                    &contact_t_trips,
                    &mut res_t,
                    None,
                    &mut therm_par_buf,
                );
                for (i, &is_f) in fixed_t.iter().enumerate() {
                    if is_f {
                        energy_loss_j += (-res_t[i]) * dt;
                    }
                }
            }

            // Peak T and t_8/5 crossing updates
            for i in 0..n_nodes {
                let tp = t_prev[i];
                let tn = t_curr[i];
                if tn > temp_peak[i] {
                    temp_peak[i] = tn;
                }
                if tn >= 1073.15 {
                    reached_800[i] = true;
                    t_cross_800[i] = f64::NAN;
                    t_cross_500[i] = f64::NAN;
                }
                if reached_800[i] {
                    if tp >= 1073.15 && tn < 1073.15 {
                        let frac = ((1073.15 - tp) / (tn - tp)).clamp(0.0, 1.0);
                        t_cross_800[i] = step as f64 * dt + frac * dt;
                    }
                    if tp >= 773.15 && tn < 773.15 && t_cross_800[i].is_finite() {
                        let frac = ((773.15 - tp) / (tn - tp)).clamp(0.0, 1.0);
                        t_cross_500[i] = step as f64 * dt + frac * dt;
                    }
                }
            }

            // 4. Staggered 3D J2 thermo-elastoplastic mechanical solve with adaptive load-step
            //    sub-stepping, molten-zone elastic floor, Armijo line search, and birth/solidification reset.
            let mut t_elem_curr = vec![self.cfg.t_init_k; ne];
            let mut max_dt_elem = 0.0_f64;
            for (e, g) in geoms.iter().enumerate() {
                t_elem_curr[e] = g.nodes.iter().map(|&n| t_curr[n]).sum::<f64>() / g.nodes.len() as f64;
                max_dt_elem = max_dt_elem.max((t_elem_curr[e] - t_elem_prev[e]).abs());
            }

            // Capture stress-free birth geometry once when an element activates
            for (e, g) in geoms.iter().enumerate() {
                if elem_active[e] && !prev_active[e] {
                    for (gi, (_, _, dndx, _)) in g.gps.iter().enumerate() {
                        eps_birth[e][gi] = elem_strain_at_gp(&g.nodes, dndx, &u_curr);
                        eps_th[e][gi] = [0.0; 6];
                        eps_p[e][gi] = [0.0; 6];
                        pbar[e][gi] = 0.0;
                    }
                }
            }

            let mut n_sub =
                if max_dt_elem > 150.0 { ((max_dt_elem / 150.0).ceil() as usize).clamp(1, 8) } else { 1usize };

            let mut sub_committed = false;
            while n_sub <= 32 {
                let mut u_w = u_curr.clone();
                let mut eb_w = eps_birth.clone();
                let mut eth_w = eps_th.clone();
                let mut ep_w = eps_p.clone();
                let mut pb_w = pbar.clone();
                let mut all_subs_ok = true;

                for sub in 0..n_sub {
                    let f_lo = sub as f64 / n_sub as f64;
                    let f_hi = (sub + 1) as f64 / n_sub as f64;
                    let mut te_sub = vec![self.cfg.t_init_k; ne];
                    for e in 0..ne {
                        let dte = t_elem_curr[e] - t_elem_prev[e];
                        let te_lo = t_elem_prev[e] + f_lo * dte;
                        let te_hi = t_elem_prev[e] + f_hi * dte;
                        te_sub[e] = te_hi;
                        if !elem_active[e] {
                            continue;
                        }
                        if te_hi >= self.mat.t_solidus {
                            let g = &geoms[e];
                            for (gi, (_, _, dndx, _)) in g.gps.iter().enumerate() {
                                eb_w[e][gi] = elem_strain_at_gp(&g.nodes, dndx, &u_w);
                                eth_w[e][gi] = [0.0; 6];
                                ep_w[e][gi] = [0.0; 6];
                                pb_w[e][gi] = 0.0;
                            }
                        } else {
                            let t_start = te_lo.min(self.mat.t_solidus);
                            let d_eps_th = self.mat.thermal_strain_increment(t_start, te_hi);
                            for gi in 0..geoms[e].gps.len() {
                                eth_w[e][gi][0] += d_eps_th;
                                eth_w[e][gi][1] += d_eps_th;
                                eth_w[e][gi][2] += d_eps_th;
                            }
                        }
                    }

                    let mut ref_force_scale = 1.0_f64;
                    let mut sub_ok = false;
                    let max_it = self.cfg.max_newton_iters.max(20);
                    for it in 0..max_it {
                        self.eval_mech_system(
                            &u_w,
                            &geoms,
                            &elem_active,
                            &quiet_ke_m,
                            &te_sub,
                            e0,
                            sy0,
                            &eb_w,
                            &eth_w,
                            &ep_w,
                            &pb_w,
                            &mut f_int,
                            Some(&mut pat_m),
                            &mut mech_par_buf,
                        );
                        let mut rn2 = 0.0_f64;
                        for (k, &g) in red_m.free.iter().enumerate() {
                            let v = f_int[g as usize];
                            rn2 += v * v;
                            neg_rr_m[k] = -v;
                        }
                        let res_norm = rn2.sqrt();
                        if !res_norm.is_finite() {
                            break;
                        }
                        if it == 0 {
                            ref_force_scale = res_norm.max(1.0);
                        }
                        if res_norm <= self.cfg.mech_rel_tol * ref_force_scale || res_norm < 1e-8 {
                            sub_ok = true;
                            break;
                        }
                        if red_m.n_free() == 0 {
                            sub_ok = true;
                            break;
                        }
                        match &mut mech_solver {
                            Some(s) => s.refactor_values(red_m.n_free(), &pat_m.trips, true)?,
                            None => mech_solver = Some(DirectSolver::factor(red_m.n_free(), &pat_m.trips, true)?),
                        }
                        let du_free = mech_solver.as_ref().unwrap().solve(&neg_rr_m);
                        if du_free.iter().any(|v| !v.is_finite()) {
                            break;
                        }
                        red_m.scatter(&du_free, &mut du_full);

                        let du_inf = du_free.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        let mut alpha = if du_inf > 0.05 * l_char { (0.05 * l_char / du_inf).min(1.0) } else { 1.0 };
                        let mut accepted = false;
                        for _ in 0..12 {
                            for k in 0..ndof_m {
                                cand_m[k] = if fixed_m[k] { u_w[k] } else { u_w[k] + alpha * du_full[k] };
                            }
                            self.eval_mech_system(
                                &cand_m,
                                &geoms,
                                &elem_active,
                                &quiet_ke_m,
                                &te_sub,
                                e0,
                                sy0,
                                &eb_w,
                                &eth_w,
                                &ep_w,
                                &pb_w,
                                &mut f_int,
                                None,
                                &mut mech_par_buf,
                            );
                            let rc_norm =
                                red_m.free.iter().map(|&g| { let v = f_int[g as usize]; v * v }).sum::<f64>().sqrt();
                            if rc_norm.is_finite()
                                && (rc_norm < (1.0 - 1e-4 * alpha) * res_norm || rc_norm < 1e-8)
                                && alpha * du_inf <= 0.1 * l_char
                            {
                                u_w.copy_from_slice(&cand_m);
                                accepted = true;
                                break;
                            }
                            alpha *= 0.5;
                        }
                        if !accepted {
                            if res_norm < 1e-4 * ref_force_scale && alpha * du_inf <= 0.1 * l_char {
                                for k in 0..ndof_m {
                                    if !fixed_m[k] {
                                        u_w[k] += alpha * du_full[k];
                                    }
                                }
                            } else {
                                break;
                            }
                        }
                        let step_du = du_free.iter().map(|v| (alpha * v).powi(2)).sum::<f64>().sqrt();
                        if step_du < 1e-13 {
                            sub_ok = true;
                            break;
                        }
                    }

                    if !sub_ok {
                        all_subs_ok = false;
                        break;
                    }

                    // Commit sub-step plastic history
                    for (e, g) in geoms.iter().enumerate() {
                        if !elem_active[e] {
                            continue;
                        }
                        let te = te_sub[e];
                        if te >= self.mat.t_solidus {
                            for (gi, (_, _, dndx, _)) in g.gps.iter().enumerate() {
                                eb_w[e][gi] = elem_strain_at_gp(&g.nodes, dndx, &u_w);
                                ep_w[e][gi] = [0.0; 6];
                                pb_w[e][gi] = 0.0;
                            }
                        } else {
                            let e_mod = self.mat.young(te).max(1e-3 * e0);
                            let sig_y = self.mat.yield_stress(te).max(1e-4 * sy0);
                            let hard_h = self.mat.hardening_h.max(1e-4 * e_mod);
                            for (gi, (_, _, dndx, _)) in g.gps.iter().enumerate() {
                                let eps_tot = elem_strain_at_gp(&g.nodes, dndx, &u_w);
                                let eps_e_tr = [
                                    eps_tot[0] - eb_w[e][gi][0] - eth_w[e][gi][0] - ep_w[e][gi][0],
                                    eps_tot[1] - eb_w[e][gi][1] - eth_w[e][gi][1] - ep_w[e][gi][1],
                                    eps_tot[2] - eb_w[e][gi][2] - eth_w[e][gi][2] - ep_w[e][gi][2],
                                    eps_tot[3] - eb_w[e][gi][3] - eth_w[e][gi][3] - ep_w[e][gi][3],
                                    eps_tot[4] - eb_w[e][gi][4] - eth_w[e][gi][4] - ep_w[e][gi][4],
                                    eps_tot[5] - eb_w[e][gi][5] - eth_w[e][gi][5] - ep_w[e][gi][5],
                                ];
                                let (_, ep_new, pb_new, _) = j2_radial_return(
                                    eps_e_tr,
                                    ep_w[e][gi],
                                    pb_w[e][gi],
                                    e_mod,
                                    self.mat.poisson,
                                    sig_y,
                                    hard_h,
                                );
                                ep_w[e][gi] = ep_new;
                                pb_w[e][gi] = pb_new;
                            }
                        }
                    }
                }

                if all_subs_ok {
                    u_curr = u_w;
                    eps_birth = eb_w;
                    eps_th = eth_w;
                    eps_p = ep_w;
                    pbar = pb_w;
                    sub_committed = true;
                    break;
                }
                n_sub *= 2;
            }
            if !sub_committed {
                return Err(format!(
                    "WeldBirthSolver mechanical J2 Newton failed to converge at t = {t_next:.3} s even after 32 sub-steps"
                ));
            }

            // Compute element von Mises residual stress at converged t_next
            let mut max_vm = 0.0_f64;
            for (e, g) in geoms.iter().enumerate() {
                if !elem_active[e] {
                    vm_elem[e] = 0.0;
                    continue;
                }
                let te = t_elem_curr[e];
                if te >= self.mat.t_solidus {
                    vm_elem[e] = 0.0;
                    continue;
                }
                let e_mod = self.mat.young(te).max(1e-3 * e0);
                let mut vm_sum = 0.0;
                for (gi, (_, _, dndx, w)) in g.gps.iter().enumerate() {
                    let eps_tot = elem_strain_at_gp(&g.nodes, dndx, &u_curr);
                    let eps_el = [
                        eps_tot[0] - eps_birth[e][gi][0] - eps_th[e][gi][0] - eps_p[e][gi][0],
                        eps_tot[1] - eps_birth[e][gi][1] - eps_th[e][gi][1] - eps_p[e][gi][1],
                        eps_tot[2] - eps_birth[e][gi][2] - eps_th[e][gi][2] - eps_p[e][gi][2],
                        eps_tot[3] - eps_birth[e][gi][3] - eps_th[e][gi][3] - eps_p[e][gi][3],
                        eps_tot[4] - eps_birth[e][gi][4] - eps_th[e][gi][4] - eps_p[e][gi][4],
                        eps_tot[5] - eps_birth[e][gi][5] - eps_th[e][gi][5] - eps_p[e][gi][5],
                    ];
                    let (sig, _, _, _) =
                        j2_radial_return(eps_el, eps_p[e][gi], pbar[e][gi], e_mod, self.mat.poisson, 1e30, 0.0);
                    vm_sum += w * von_mises_stress(&sig);
                }
                vm_elem[e] = vm_sum / g.vol.max(1e-24);
                max_vm = max_vm.max(vm_elem[e]);
            }

            t_elem_prev = t_elem_curr;

            let max_disp = u_curr
                .chunks_exact(3)
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .fold(0.0_f64, f64::max);
            let t_max_k = t_curr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let t_weld_zone_k = if torch.active {
                let mut best_d2 = f64::INFINITY;
                let mut best_t = t_max_k;
                for (i, p) in self.mesh.nodes.iter().enumerate() {
                    let d = sub3(*p, torch.pos_m);
                    let d2 = dot3(d, d);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = t_curr[i];
                    }
                }
                best_t
            } else {
                t_max_k
            };

            times_s.push(t_next);
            history.push(WeldHistoryPoint {
                t_s: t_next,
                t_max_k,
                t_weld_zone_k,
                max_distortion_m: max_disp,
                max_vm_stress_pa: max_vm,
                active_power_w: torch.power_eff_w,
            });

            if self.cfg.store_snapshots {
                let vm_node = avg_elem_to_nodes(n_nodes, &geoms, &vm_elem, &elem_active);
                snapshots.push(WeldSnapshot {
                    t_s: t_next,
                    temp_k: t_curr.clone(),
                    u_m: u_curr.clone(),
                    vm_stress_node_pa: vm_node,
                    active_elems: elem_active.clone(),
                });
            }
        }

        // Release solver factorizations and Jacobian scratch buffers before post-processing.
        drop(pat_t);
        drop(pat_m);
        drop(thermal_solver);
        drop(mech_solver);
        drop(res_t);
        drop(neg_rr_t);
        drop(dt_full);
        drop(cand_t);
        drop(f_int);
        drop(neg_rr_m);
        drop(du_full);
        drop(cand_m);
        drop(therm_par_buf);
        drop(mech_par_buf);
        drop(quiet_ke_m);

        // Post-processing: t_85, fusion zone geometry, melted length, nodal stresses, energy audit
        let mut t_85_node_s = vec![f64::NAN; n_nodes];
        let mut valid_t85 = Vec::new();
        for i in 0..n_nodes {
            if t_cross_800[i].is_finite() && t_cross_500[i].is_finite() && t_cross_500[i] >= t_cross_800[i] {
                let dt85 = t_cross_500[i] - t_cross_800[i];
                t_85_node_s[i] = dt85;
                valid_t85.push(dt85);
            }
        }
        let (t_85_mean_s, t_85_min_s, t_85_max_s) = if valid_t85.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let sum: f64 = valid_t85.iter().sum();
            let mn = valid_t85.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = valid_t85.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (sum / valid_t85.len() as f64, mn, mx)
        };

        let (fusion_depth_m, fusion_width_m, melted_length_m, path_length_m) =
            compute_fusion_diagnostics(&self.mesh, &self.source, &temp_peak, self.mat.t_solidus);
        let unmelted_gap_m = (path_length_m - melted_length_m).max(0.0);

        let vm_stress_node_pa = avg_elem_to_nodes(n_nodes, &geoms, &vm_elem, &elem_active);
        let max_vm_stress_pa = vm_elem.iter().copied().fold(0.0_f64, f64::max);
        let max_distortion_m =
            u_curr.chunks_exact(3).map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()).fold(0.0_f64, f64::max);

        let mut pbar_elem = vec![0.0_f64; ne];
        for (e, g) in geoms.iter().enumerate() {
            if elem_active[e] && !g.gps.is_empty() {
                pbar_elem[e] = pbar[e].iter().sum::<f64>() / g.gps.len() as f64;
            }
        }
        let max_pbar = pbar_elem.iter().copied().fold(0.0_f64, f64::max);

        let mut v_node_end = vec![0.0_f64; n_nodes];
        for (e, g) in geoms.iter().enumerate() {
            let scale = if elem_active[e] { 1.0 } else { ALPHA_QUIET };
            for (_, n_vals, _, w) in &g.gps {
                for (a, &nid) in g.nodes.iter().enumerate() {
                    v_node_end[nid] += scale * n_vals[a] * w;
                }
            }
        }
        let h_end_total: f64 = v_node_end
            .iter()
            .zip(&t_curr)
            .map(|(&v, &tk)| v * self.mat.volumetric_enthalpy(tk, self.cfg.t_init_k))
            .sum();
        let energy_stored_j = h_end_total - h_init_total - energy_birth_added_j;
        let energy_balance_rel_err =
            (energy_input_j - energy_loss_j - energy_stored_j).abs() / energy_input_j.abs().max(1.0);

        Ok(WeldProcessResult {
            times_s,
            temp_final_k: t_curr,
            temp_peak_k: temp_peak,
            t_85_node_s,
            t_85_mean_s,
            t_85_min_s,
            t_85_max_s,
            fusion_depth_m,
            fusion_width_m,
            melted_length_m,
            path_length_m,
            unmelted_gap_m,
            u_final_m: u_curr,
            max_distortion_m,
            vm_stress_elem_pa: vm_elem,
            vm_stress_node_pa,
            max_vm_stress_pa,
            pbar_elem,
            max_pbar,
            energy_input_j,
            energy_loss_j,
            energy_stored_j,
            energy_balance_rel_err,
            history,
            snapshots,
        })
    }

    #[inline]
    fn eval_thermal_elem(mat: &WeldMaterial, g: &ElemGeom, is_active: bool, t_iter: &[f64], build_jac: bool) -> ThermElemOut {
        let m = g.nodes.len();
        debug_assert!(m <= 8);
        let scale = if is_active { 1.0 } else { ALPHA_QUIET };
        let t_el = g.nodes.iter().map(|&n| t_iter[n]).sum::<f64>() / m as f64;
        let ke_val = mat.k(t_el) * scale;
        let mut out = ThermElemOut::default();
        for a in 0..m {
            let mut row_s = 0.0;
            let row_off = a * m;
            for b in 0..m {
                let g_ab = ke_val * g.k_t_unit[row_off + b];
                if g_ab != 0.0 {
                    row_s += g_ab * t_iter[g.nodes[b]];
                    if build_jac {
                        out.ke[row_off + b] = g_ab;
                    }
                }
            }
            out.fe[a] = row_s;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_thermal_system(
        &self,
        t_iter: &[f64],
        v_node: &[f64],
        h_prev: &[f64],
        dt: f64,
        q_nodal: &[f64],
        geoms: &[ElemGeom],
        elem_active: &[bool],
        active_faces: &[&MeshFace],
        contact_t_trips: &[(u32, u32, f64)],
        res: &mut [f64],
        mut jac: Option<&mut FixedTripletPattern>,
        par_buf: &mut Vec<ThermElemOut>,
    ) {
        let n_nodes = t_iter.len();
        res.fill(0.0);
        let build_jac = jac.is_some();
        if let Some(pat) = jac.as_deref_mut() {
            pat.clear_values();
        }

        for i in 0..n_nodes {
            let h_c = self.mat.volumetric_enthalpy(t_iter[i], self.cfg.t_init_k);
            res[i] = v_node[i] * (h_c - h_prev[i]) / dt - q_nodal[i];
            if let Some(pat) = jac.as_deref_mut() {
                let slot = pat.diag_slots[i];
                if slot != u32::MAX {
                    let c_eff = self.mat.apparent_capacity(t_iter[i]);
                    pat.trips[slot as usize].2 += v_node[i] * c_eff / dt;
                }
            }
        }

        let mat = &self.mat;
        let active_elems = elem_active.iter().filter(|&&a| a).count();
        let n_threads = crate::exec::threads_for(active_elems, 64);
        if n_threads > 1 {
            par_buf.resize(geoms.len(), ThermElemOut::default());
            crate::exec::run_with_threads(n_threads, || {
                par_buf.par_iter_mut().enumerate().for_each(|(e, out)| {
                    *out = Self::eval_thermal_elem(mat, &geoms[e], elem_active[e], t_iter, build_jac);
                });
            });
            for (e, g) in geoms.iter().enumerate() {
                let out = &par_buf[e];
                for (a, &na) in g.nodes.iter().enumerate() {
                    res[na] += out.fe[a];
                }
                if let Some(pat) = jac.as_deref_mut() {
                    let slots = &pat.elem_slots[pat.elem_offsets[e]..pat.elem_offsets[e + 1]];
                    for (idx, &slot) in slots.iter().enumerate() {
                        if slot != u32::MAX {
                            pat.trips[slot as usize].2 += out.ke[idx];
                        }
                    }
                }
            }
        } else {
            for (e, g) in geoms.iter().enumerate() {
                let out = Self::eval_thermal_elem(mat, g, elem_active[e], t_iter, build_jac);
                for (a, &na) in g.nodes.iter().enumerate() {
                    res[na] += out.fe[a];
                }
                if let Some(pat) = jac.as_deref_mut() {
                    let slots = &pat.elem_slots[pat.elem_offsets[e]..pat.elem_offsets[e + 1]];
                    for (idx, &slot) in slots.iter().enumerate() {
                        if slot != u32::MAX {
                            pat.trips[slot as usize].2 += out.ke[idx];
                        }
                    }
                }
            }
        }

        for f in active_faces {
            let (h_c, t_inf) = if f.is_bottom {
                self.cfg.bottom_fixture_conv.unwrap_or((self.cfg.h_conv_w_m2k, self.cfg.t_ambient_k))
            } else {
                (self.cfg.h_conv_w_m2k, self.cfg.t_ambient_k)
            };
            let share_a = f.area / f.nodes.len() as f64;
            for &nid in &f.nodes {
                let ts = t_iter[nid].max(1.0);
                let ta = self.cfg.t_ambient_k;
                let g_conv = share_a * h_c;
                res[nid] +=
                    g_conv * (ts - t_inf) + share_a * self.mat.emissivity * SIGMA_SB * (ts.powi(4) - ta.powi(4));
                if let Some(pat) = jac.as_deref_mut() {
                    let slot = pat.diag_slots[nid];
                    if slot != u32::MAX {
                        let dh_rad = 4.0 * self.mat.emissivity * SIGMA_SB * ts.powi(3);
                        pat.trips[slot as usize].2 += g_conv + share_a * dh_rad;
                    }
                }
            }
        }

        for &(r, c, v) in contact_t_trips {
            res[r as usize] += v * t_iter[c as usize];
        }
        if let Some(pat) = jac {
            for &(slot, v) in &pat.contact_slots {
                pat.trips[slot as usize].2 += v;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_mech_elem(
        mat: &WeldMaterial,
        g: &ElemGeom,
        is_act: bool,
        quiet_ke: Option<&[f64; 576]>,
        te: f64,
        e0: f64,
        sy0: f64,
        u_vec: &[f64],
        eb_e: &[[f64; 6]],
        eth_e: &[[f64; 6]],
        ep_e: &[[f64; 6]],
        pb_e: &[f64],
        build_jac: bool,
    ) -> MechElemOut {
        let m = g.nodes.len();
        debug_assert!(m <= 8);
        let ldof = 3 * m;
        let mut out = MechElemOut::default();

        // Early fast path for not-yet-deposited quiet elements: reuse precomputed constant
        // linear-elastic stiffness `K_e(ALPHA_QUIET * e0, nu)` and skip all Gauss-point loops
        // and J2 return-mapping.
        if !is_act && let Some(ke_q) = quiet_ke {
            let mut u_loc = [0.0_f64; 24];
            for a in 0..m {
                let nid = g.nodes[a];
                u_loc[3 * a] = u_vec[3 * nid];
                u_loc[3 * a + 1] = u_vec[3 * nid + 1];
                u_loc[3 * a + 2] = u_vec[3 * nid + 2];
            }
            for r in 0..ldof {
                let row_off = r * ldof;
                let mut s = 0.0;
                for c in 0..ldof {
                    s += ke_q[row_off + c] * u_loc[c];
                }
                out.fe[r] = s;
            }
            return out;
        }

        let (e_mod, sig_y, hard_h, molten) = if !is_act {
            (ALPHA_QUIET * e0, 1.0e12, 0.0, false)
        } else if te >= mat.t_solidus {
            let e_molten = (1.0e-3 * e0).max(0.01 * mat.young(mat.t_solidus));
            (e_molten, 1.0e12, 0.0, true)
        } else {
            let e_val = mat.young(te).max(1.0e-3 * e0);
            let sy_val = mat.yield_stress(te).max(1.0e-4 * sy0);
            let hh_val = mat.hardening_h.max(1.0e-4 * e_val);
            (e_val, sy_val, hh_val, false)
        };

        let mut cb = [[0.0_f64; 6]; 24];

        for (gi, (_, _, dndx, w)) in g.gps.iter().enumerate() {
            let eps_tot = elem_strain_at_gp(&g.nodes, dndx, u_vec);
            let (sig, _, _, c_alg) = if !is_act {
                j2_radial_return(eps_tot, [0.0; 6], 0.0, e_mod, mat.poisson, sig_y, hard_h)
            } else if molten {
                let eps_inc = [
                    eps_tot[0] - eb_e[gi][0],
                    eps_tot[1] - eb_e[gi][1],
                    eps_tot[2] - eb_e[gi][2],
                    eps_tot[3] - eb_e[gi][3],
                    eps_tot[4] - eb_e[gi][4],
                    eps_tot[5] - eb_e[gi][5],
                ];
                j2_radial_return(eps_inc, [0.0; 6], 0.0, e_mod, mat.poisson, sig_y, hard_h)
            } else {
                let eps_e_tr = [
                    eps_tot[0] - eb_e[gi][0] - eth_e[gi][0] - ep_e[gi][0],
                    eps_tot[1] - eb_e[gi][1] - eth_e[gi][1] - ep_e[gi][1],
                    eps_tot[2] - eb_e[gi][2] - eth_e[gi][2] - ep_e[gi][2],
                    eps_tot[3] - eb_e[gi][3] - eth_e[gi][3] - ep_e[gi][3],
                    eps_tot[4] - eb_e[gi][4] - eth_e[gi][4] - ep_e[gi][4],
                    eps_tot[5] - eb_e[gi][5] - eth_e[gi][5] - ep_e[gi][5],
                ];
                j2_radial_return(eps_e_tr, ep_e[gi], pb_e[gi], e_mod, mat.poisson, sig_y, hard_h)
            };

            for a in 0..m {
                let [bx, by, bz] = dndx[a];
                out.fe[3 * a] += w * (bx * sig[0] + bz * sig[4] + by * sig[5]);
                out.fe[3 * a + 1] += w * (by * sig[1] + bz * sig[3] + bx * sig[5]);
                out.fe[3 * a + 2] += w * (bz * sig[2] + by * sig[3] + bx * sig[4]);
            }

            if build_jac {
                for a in 0..m {
                    let [bx, by, bz] = dndx[a];
                    let base = 3 * a;
                    for r in 0..6 {
                        cb[base][r] = c_alg[r][0] * bx + c_alg[r][4] * bz + c_alg[r][5] * by;
                        cb[base + 1][r] = c_alg[r][1] * by + c_alg[r][3] * bz + c_alg[r][5] * bx;
                        cb[base + 2][r] = c_alg[r][2] * bz + c_alg[r][3] * by + c_alg[r][4] * bx;
                    }
                }
                for a in 0..m {
                    let [bx, by, bz] = dndx[a];
                    let r0 = (3 * a) * ldof;
                    let r1 = r0 + ldof;
                    let r2 = r1 + ldof;
                    for col in 0..ldof {
                        let v = &cb[col];
                        out.ke[r0 + col] += w * (bx * v[0] + bz * v[4] + by * v[5]);
                        out.ke[r1 + col] += w * (by * v[1] + bz * v[3] + bx * v[5]);
                        out.ke[r2 + col] += w * (bz * v[2] + by * v[3] + bx * v[4]);
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_mech_system(
        &self,
        u_vec: &[f64],
        geoms: &[ElemGeom],
        elem_active: &[bool],
        quiet_ke_m: &[Option<Box<[f64; 576]>>],
        t_elem: &[f64],
        e0: f64,
        sy0: f64,
        eps_birth: &[Vec<[f64; 6]>],
        eps_th: &[Vec<[f64; 6]>],
        eps_p: &[Vec<[f64; 6]>],
        pbar: &[Vec<f64>],
        f_int: &mut [f64],
        mut jac: Option<&mut FixedTripletPattern>,
        par_buf: &mut Vec<MechElemOut>,
    ) {
        f_int.fill(0.0);
        let build_jac = jac.is_some();
        if let Some(pat) = jac.as_deref_mut() {
            pat.clear_values();
        }

        let mat = &self.mat;
        let active_elems = elem_active.iter().filter(|&&a| a).count();
        let n_threads = crate::exec::threads_for(active_elems, 64);

        if n_threads > 1 {
            par_buf.resize(geoms.len(), MechElemOut::default());
            crate::exec::run_with_threads(n_threads, || {
                par_buf.par_iter_mut().enumerate().for_each(|(e, out)| {
                    *out = Self::eval_mech_elem(
                        mat,
                        &geoms[e],
                        elem_active[e],
                        quiet_ke_m[e].as_deref(),
                        t_elem[e],
                        e0,
                        sy0,
                        u_vec,
                        &eps_birth[e],
                        &eps_th[e],
                        &eps_p[e],
                        &pbar[e],
                        build_jac,
                    );
                });
            });
            // Deterministic sequential ordered scatter into `f_int` and `FixedTripletPattern`.
            for (e, g) in geoms.iter().enumerate() {
                let out = &par_buf[e];
                for (a, &nid) in g.nodes.iter().enumerate() {
                    f_int[3 * nid] += out.fe[3 * a];
                    f_int[3 * nid + 1] += out.fe[3 * a + 1];
                    f_int[3 * nid + 2] += out.fe[3 * a + 2];
                }
                if let Some(pat) = jac.as_deref_mut() {
                    let ke_slice: &[f64; 576] = if !elem_active[e] {
                        quiet_ke_m[e].as_deref().unwrap_or(&out.ke)
                    } else {
                        &out.ke
                    };
                    let slots = &pat.elem_slots[pat.elem_offsets[e]..pat.elem_offsets[e + 1]];
                    for (idx, &slot) in slots.iter().enumerate() {
                        if slot != u32::MAX {
                            pat.trips[slot as usize].2 += ke_slice[idx];
                        }
                    }
                }
            }
        } else {
            for (e, g) in geoms.iter().enumerate() {
                let out = Self::eval_mech_elem(
                    mat,
                    g,
                    elem_active[e],
                    quiet_ke_m[e].as_deref(),
                    t_elem[e],
                    e0,
                    sy0,
                    u_vec,
                    &eps_birth[e],
                    &eps_th[e],
                    &eps_p[e],
                    &pbar[e],
                    build_jac,
                );
                for (a, &nid) in g.nodes.iter().enumerate() {
                    f_int[3 * nid] += out.fe[3 * a];
                    f_int[3 * nid + 1] += out.fe[3 * a + 1];
                    f_int[3 * nid + 2] += out.fe[3 * a + 2];
                }
                if let Some(pat) = jac.as_deref_mut() {
                    let ke_slice: &[f64; 576] = if !elem_active[e] {
                        quiet_ke_m[e].as_deref().unwrap_or(&out.ke)
                    } else {
                        &out.ke
                    };
                    let slots = &pat.elem_slots[pat.elem_offsets[e]..pat.elem_offsets[e + 1]];
                    for (idx, &slot) in slots.iter().enumerate() {
                        if slot != u32::MAX {
                            pat.trips[slot as usize].2 += ke_slice[idx];
                        }
                    }
                }
            }
        }

        for iface in &self.contacts {
            if iface.penalty_n_pa_m > 0.0 || iface.penalty_t_pa_m > 0.0 {
                iface.contact.structural_penalty_residual(
                    iface.penalty_n_pa_m,
                    iface.penalty_t_pa_m,
                    u_vec,
                    f_int,
                );
            }
        }
        if let Some(pat) = jac {
            for &(slot, v) in &pat.contact_slots {
                pat.trips[slot as usize].2 += v;
            }
        }
    }
}

fn elem_strain_at_gp(nodes: &[usize], dndx: &[[f64; 3]], u: &[f64]) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (a, &nid) in nodes.iter().enumerate() {
        let ux = u[3 * nid];
        let uy = u[3 * nid + 1];
        let uz = u[3 * nid + 2];
        let [bx, by, bz] = dndx[a];
        eps[0] += bx * ux;
        eps[1] += by * uy;
        eps[2] += bz * uz;
        eps[3] += by * uz + bz * uy;
        eps[4] += bx * uz + bz * ux;
        eps[5] += bx * uy + by * ux;
    }
    eps
}

fn avg_elem_to_nodes(n_nodes: usize, geoms: &[ElemGeom], elem_val: &[f64], active: &[bool]) -> Vec<f64> {
    let mut acc = vec![0.0_f64; n_nodes];
    let mut w_sum = vec![0.0_f64; n_nodes];
    for (e, g) in geoms.iter().enumerate() {
        if !active[e] {
            continue;
        }
        let v = elem_val[e];
        for &nid in &g.nodes {
            acc[nid] += v * g.vol;
            w_sum[nid] += g.vol;
        }
    }
    for i in 0..n_nodes {
        if w_sum[i] > 0.0 {
            acc[i] /= w_sum[i];
        }
    }
    acc
}

fn compute_fusion_diagnostics(
    mesh: &WeldMesh3d,
    source: &WeldHeatSource,
    temp_peak: &[f64],
    t_melt: f64,
) -> (f64, f64, f64, f64) {
    let path_len = source.active_path_length_m();
    if source.waypoints.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    // 1. Melted length along active path segments using nearest-vertex / element-interpolated T_peak
    let mut melted_len = 0.0_f64;
    let n_sub = 200usize;
    for w in source.waypoints.windows(2) {
        if w[0].power_w <= 0.0 && w[1].power_w <= 0.0 {
            continue;
        }
        let seg_v = sub3(w[1].pos_m, w[0].pos_m);
        let seg_l = len3(seg_v);
        if seg_l <= 1e-12 {
            continue;
        }
        let ds = seg_l / n_sub as f64;
        for k in 0..n_sub {
            let s = (k as f64 + 0.5) / n_sub as f64;
            let x = add3(w[0].pos_m, scale3(seg_v, s));
            // Inverse-distance weighted temperature from nearest 4 nodes within element scale
            let t_est = idw_nearest_temp(&mesh.nodes, temp_peak, x);
            if t_est >= t_melt {
                melted_len += ds;
            }
        }
    }

    // 2. Fusion depth and width across melted nodes relative to torch path frame
    let frames = sample_active_path(source, 80);
    let mut max_depth = 0.0_f64;
    let mut min_eta = f64::INFINITY;
    let mut max_eta = f64::NEG_INFINITY;
    let mut any_melted = false;

    let mut update_point = |p: [f64; 3]| {
        any_melted = true;
        if let Some((t_near, pos, e_up)) = frames.iter().min_by(|a, b| {
            let da = len3(sub3(p, a.1));
            let db = len3(sub3(p, b.1));
            da.total_cmp(&db)
        }) {
            let d = sub3(p, *pos);
            let depth = (-dot3(d, *e_up)).max(0.0);
            max_depth = max_depth.max(depth);
            let torch = source.evaluate_at(*t_near);
            let eta = dot3(d, torch.e_lat);
            min_eta = min_eta.min(eta);
            max_eta = max_eta.max(eta);
        }
    };

    for (i, &p) in mesh.nodes.iter().enumerate() {
        if temp_peak[i] >= t_melt {
            update_point(p);
        }
    }
    // Also interpolate the exact T_melt isosurface crossing along edges so coarse meshes report continuous depth/width
    let mut check_edge = |a: usize, b: usize| {
        let ta = temp_peak[a];
        let tb = temp_peak[b];
        if (ta >= t_melt) != (tb >= t_melt) && (ta - tb).abs() > 1e-12 {
            let s = ((t_melt - ta) / (tb - ta)).clamp(0.0, 1.0);
            let p = add3(mesh.nodes[a], scale3(sub3(mesh.nodes[b], mesh.nodes[a]), s));
            update_point(p);
        }
    };
    match &mesh.elems {
        WeldElems::Tet4(tets) => {
            for t in tets {
                for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                    check_edge(t[a], t[b]);
                }
            }
        }
        WeldElems::Hex8(hexs) => {
            for h in hexs {
                for (a, b) in
                    [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
                {
                    check_edge(h[a], h[b]);
                }
            }
        }
    }
    let width = if any_melted && max_eta > min_eta { max_eta - min_eta } else { 0.0 };
    (max_depth, width, melted_len, path_len)
}

fn idw_nearest_temp(nodes: &[[f64; 3]], temp: &[f64], x: [f64; 3]) -> f64 {
    let mut best = [(f64::INFINITY, 0usize); 4];
    for (i, &p) in nodes.iter().enumerate() {
        let d = sub3(p, x);
        let d2 = dot3(d, d);
        if d2 < best[3].0 {
            best[3] = (d2, i);
            best.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
    if best[0].0 < 1e-18 {
        return temp[best[0].1];
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for &(d2, idx) in &best {
        if d2.is_finite() {
            let w = 1.0 / (d2 + 1e-18);
            num += w * temp[idx];
            den += w;
        }
    }
    if den > 0.0 { num / den } else { 0.0 }
}

// =====================================================================================
// Analytical Rosenthal (1946), Eagar-Tsai (1983), and Process-Window Map Diagnostics
// =====================================================================================

/// Rosenthal (1946) 3D semi-infinite plate steady moving point-source temperature [K].
///
/// * `x_rel_m`: axial distance $x - v t$ relative to moving arc (+ ahead, - behind) [m].
/// * `y_m`, `z_m`: transverse and depth coordinates ($z \le 0$) [m].
/// * `power_eff_w`: absorbed power $Q = \eta P$ [W].
pub fn rosenthal_3d_temperature(
    x_rel_m: f64,
    y_m: f64,
    z_m: f64,
    power_eff_w: f64,
    speed_m_s: f64,
    k_w_mk: f64,
    rho: f64,
    cp: f64,
    t0_k: f64,
) -> f64 {
    let alpha = (k_w_mk / (rho * cp).max(1e-12)).max(1e-12);
    let r = (x_rel_m * x_rel_m + y_m * y_m + z_m * z_m).sqrt().max(1e-9);
    t0_k + (power_eff_w / (2.0 * PI * k_w_mk.max(1e-6) * r))
        * (-speed_m_s.max(0.0) * (r + x_rel_m) / (2.0 * alpha)).exp()
}

/// Rosenthal (1946) 3D thick-plate analytical $t_{8/5}$ cooling time [s] between $1073.15\text{ K}$ and $773.15\text{ K}$.
pub fn rosenthal_3d_t85(power_eff_w: f64, speed_m_s: f64, k_w_mk: f64, t0_k: f64) -> f64 {
    let dt5 = (773.15 - t0_k).max(1.0);
    let dt8 = (1073.15 - t0_k).max(2.0);
    (power_eff_w / (2.0 * PI * k_w_mk.max(1e-6) * speed_m_s.max(1e-6))) * (1.0 / dt5 - 1.0 / dt8)
}

/// Eagar–Tsai (1983) / Nguyen (1999) steady-state 3D semi-infinite Gaussian beam temperature [K].
pub fn eagar_tsai_3d_temperature(
    x_rel_m: f64,
    y_m: f64,
    z_m: f64,
    power_eff_w: f64,
    speed_m_s: f64,
    beam_radius_m: f64,
    k_w_mk: f64,
    rho: f64,
    cp: f64,
    t0_k: f64,
) -> f64 {
    let alpha = (k_w_mk / (rho * cp).max(1e-12)).max(1e-12);
    let sigma2 = beam_radius_m.max(1e-6).powi(2) / 6.0;
    let pref = power_eff_w / (rho * cp * PI * (PI * alpha).sqrt());
    // Substitute tau = s^2 so dt / sqrt(tau) = 2 ds
    let s_max = ((12.0 * sigma2 + 0.04) / alpha).sqrt().clamp(0.5, 12.0);
    let n_s = 120usize;
    let ds = s_max / n_s as f64;
    let mut sum = 0.0;
    for i in 0..=n_s {
        let w = if i == 0 || i == n_s { 0.5 } else { 1.0 };
        let s = i as f64 * ds;
        let tau = s * s;
        let denom = 4.0 * alpha * tau + 2.0 * sigma2;
        let dx = x_rel_m + speed_m_s * tau;
        let arg = if tau > 1e-18 {
            -(dx * dx + y_m * y_m) / denom - (z_m * z_m) / (4.0 * alpha * tau)
        } else if z_m.abs() > 1e-9 {
            -100.0
        } else {
            -(dx * dx + y_m * y_m) / denom
        };
        if arg > -60.0 {
            sum += w * 2.0 * arg.exp() / denom;
        }
    }
    t0_k + pref * sum * ds
}

/// Process-window defect classification regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessRegime {
    LackOfFusion,
    ConductionWindow,
    Keyholing,
}

impl ProcessRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            ProcessRegime::LackOfFusion => "lack_of_fusion",
            ProcessRegime::ConductionWindow => "conduction_window",
            ProcessRegime::Keyholing => "keyholing",
        }
    }
}

/// One `(power_w, speed_m_s)` cell of the analytical welding / LPBF process-window map.
#[derive(Clone, Copy, Debug)]
pub struct ProcessWindowCell {
    pub power_w: f64,
    pub speed_m_s: f64,
    pub peak_temp_k: f64,
    pub melt_depth_m: f64,
    pub melt_width_m: f64,
    /// Normalized enthalpy $\Delta H / h_s$ (Hann et al. 2011; King et al. 2014).
    pub normalized_enthalpy: f64,
    pub regime: ProcessRegime,
}

/// Computes an analytical Eagar–Tsai + normalized-enthalpy lack-of-fusion vs. keyholing process map
/// across `(powers_w, speeds_m_s)`.
pub fn process_window_map(
    mat: &WeldMaterial,
    powers_w: &[f64],
    speeds_m_s: &[f64],
    efficiency: f64,
    beam_radius_m: f64,
    target_depth_m: f64,
    t0_k: f64,
) -> Vec<ProcessWindowCell> {
    let t_eval = 0.5 * (t0_k + mat.t_liquidus);
    let k_eff = mat.k(t_eval);
    let cp_eff = mat.cp(t_eval);
    let alpha = (k_eff / (mat.rho * cp_eff)).max(1e-12);
    let h_s = (mat.rho * cp_eff * (mat.t_liquidus - t0_k).max(1.0)).max(1.0);
    let sigma = (beam_radius_m.max(1e-6)) / 6.0_f64.sqrt();

    let mut out = Vec::with_capacity(powers_w.len() * speeds_m_s.len());
    for &pw in powers_w {
        for &sp in speeds_m_s {
            let q = (efficiency * pw).max(0.0);
            let v = sp.max(1e-6);
            // Peak occurs slightly behind arc center along -x
            let mut t_peak = t0_k;
            for k in 0..=20 {
                let xr = -beam_radius_m * k as f64 / 10.0;
                t_peak = t_peak.max(eagar_tsai_3d_temperature(
                    xr,
                    0.0,
                    0.0,
                    q,
                    v,
                    beam_radius_m,
                    k_eff,
                    mat.rho,
                    cp_eff,
                    t0_k,
                ));
            }

            // Bisection for melt depth d and half-width w/2 at T_solidus
            let melt_depth_m = if t_peak < mat.t_solidus {
                0.0
            } else {
                let (mut lo, mut hi) = (0.0_f64, 15.0 * beam_radius_m.max(1e-4));
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    let mut tm = t0_k;
                    for k in 0..=8 {
                        let xr = -beam_radius_m * k as f64 / 4.0;
                        tm = tm.max(eagar_tsai_3d_temperature(
                            xr,
                            0.0,
                            -mid,
                            q,
                            v,
                            beam_radius_m,
                            k_eff,
                            mat.rho,
                            cp_eff,
                            t0_k,
                        ));
                    }
                    if tm >= mat.t_solidus {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };

            let half_w = if t_peak < mat.t_solidus {
                0.0
            } else {
                let (mut lo, mut hi) = (0.0_f64, 15.0 * beam_radius_m.max(1e-4));
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    let mut tm = t0_k;
                    for k in 0..=8 {
                        let xr = -beam_radius_m * k as f64 / 4.0;
                        tm = tm.max(eagar_tsai_3d_temperature(
                            xr,
                            mid,
                            0.0,
                            q,
                            v,
                            beam_radius_m,
                            k_eff,
                            mat.rho,
                            cp_eff,
                            t0_k,
                        ));
                    }
                    if tm >= mat.t_solidus {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            let melt_width_m = 2.0 * half_w;

            // Normalized enthalpy (King et al. 2014, Appl. Phys. Lett. 104, 181906)
            let norm_enthalpy = q / (h_s * (PI * alpha * v * sigma.powi(3)).sqrt()).max(1e-12);
            let aspect = if melt_width_m > 1e-9 { melt_depth_m / melt_width_m } else { 0.0 };
            let regime = if melt_depth_m < target_depth_m || t_peak < mat.t_liquidus {
                ProcessRegime::LackOfFusion
            } else if norm_enthalpy > 6.0 || t_peak > mat.t_boil || aspect > 0.75 {
                ProcessRegime::Keyholing
            } else {
                ProcessRegime::ConductionWindow
            };

            out.push(ProcessWindowCell {
                power_w: pw,
                speed_m_s: sp,
                peak_temp_k: t_peak,
                melt_depth_m,
                melt_width_m,
                normalized_enthalpy: norm_enthalpy,
                regime,
            });
        }
    }
    out
}

/// Converts a [`WeldMesh3d`] outer boundary into triangles `(verts_f32, tris_u32, lines_f32)` for [`FieldResult`].
pub(crate) fn weld_mesh_surface(mesh: &WeldMesh3d) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[[f32; 3]; 2]>) {
    let verts: Vec<[f32; 3]> = mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    let mut tris = Vec::new();
    let mut lines = Vec::new();
    let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
    let faces = mesh.boundary_faces_where(|_| true);
    for f in faces {
        match f {
            ContactFace3d::Tri(t) => {
                let t32 = [t[0] as u32, t[1] as u32, t[2] as u32];
                tris.push(t32);
                for (a, b) in [(t32[0], t32[1]), (t32[1], t32[2]), (t32[2], t32[0])] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if edge_set.insert(key) {
                        lines.push([verts[a as usize], verts[b as usize]]);
                    }
                }
            }
            ContactFace3d::Quad(q) => {
                let q32 = [q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32];
                tris.push([q32[0], q32[1], q32[2]]);
                tris.push([q32[0], q32[2], q32[3]]);
                for (a, b) in [(q32[0], q32[1]), (q32[1], q32[2]), (q32[2], q32[3]), (q32[3], q32[0])] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if edge_set.insert(key) {
                        lines.push([verts[a as usize], verts[b as usize]]);
                    }
                }
            }
        }
    }
    (verts, tris, lines)
}

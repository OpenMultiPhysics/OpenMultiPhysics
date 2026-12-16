//! 2D segment-to-segment mortar contact between non-matching meshes (small deformation).
//!
//! Formulation (Wohlmuth 2000, "A mortar finite element method using dual spaces for the Lagrange
//! multiplier", SINUM 38; Popp, Gee & Wall 2009, "A finite deformation mortar contact formulation
//! using a primal–dual active set strategy", IJNME 79, 1354–1391; Hüeber, Stadler & Wohlmuth 2008,
//! "A primal-dual active set algorithm for three-dimensional contact problems with Coulomb friction",
//! SISC 30, 572–596):
//!
//! * Slave surface Γs (node chain), master surface Γm. Slave nodal normals n_j point from the slave
//!   body towards the master body; tangents τ_j = (−n_y, n_x).
//! * Mortar matrices over the segmented interface (master segments projected onto slave segments
//!   along the interpolated slave normal):
//!   D_jk = ∫Γs Φ_j N_k dγ,  M_jl = ∫Γs Φ_j (N_l ∘ π) dγ  (times the thickness t), with Φ_j the
//!   standard (Φ = N) or dual (Φ1 = (1 − 3ξ)/2, Φ2 = (1 + 3ξ)/2) multiplier basis.
//! * Weighted gap g̃_j = n_j · (Σ_l M_jl x_l − Σ_k D_jk x_k) [m²] (positive when open) and weighted
//!   relative tangential displacement ũ_j = τ_j · (Σ_l M_jl Δu_l − Σ_k D_jk Δu_k).
//! * Contact pressure field λ_h = Σ_j λ_j Φ_j (λ_j in Pa, compression positive); the contact virtual
//!   work Σ_j λ_j δg̃_j gives K u − Gᵀ λ_n − Tᵀ λ_τ = f with G_j = ∂g̃_j/∂u, T_j = ∂ũ_j/∂u.
//! * KKT conditions per slave node: λ_j ≥ 0, g_j ≥ 0, λ_j g_j = 0 (g_j = g̃_j / A_j, A_j = ∫Φ_j);
//!   Coulomb: |λ_τ,j| ≤ μ λ_j, stick ũ_j = 0, slip λ_τ,j = −μ λ_j sign(ũ_j). They are written as the
//!   semi-smooth complementarity functions of Hüeber et al. and solved by the primal-dual active set
//!   (PDAS) method: active if λ_j − c g_j > 0; stick if |λ_τ,j − c ũ_j / A_j| < μ(λ_j − c g_j).
//!   For a linear elastic body the PDAS iteration is a semi-smooth Newton method that terminates once
//!   the sets stop changing.
//!
//! Multiphysics contact: a scalar field (temperature, electric potential) is coupled across the same
//! segmentation by a contact conductance h (W/(m²·K) for `TCC`, S/m² for `ECC`):
//! q = h (φ_s − φ_m), added as ∫ h (φ_s − φ_m)(δφ_s − δφ_m) dγ. The conductance may depend on the
//! local contact pressure (e.g. Cooper, Mikic & Yovanovich 1969, h = 1.25 k_s (m/σ)(p/H_c)^0.95).
//! Sliding contact adds the frictional heat q_f = |λτ| |v_slip| (= μ p |v_slip| in slip) as a surface
//! source, split between the bodies by a partition fraction (a user-given weighting `f`, or the
//! effusivity ratio of Blok 1937): flux into the slave = h (φ_m − φ_s) + f q_f, into the master
//! = h (φ_s − φ_m) + (1 − f) q_f, so the two fluxes add up to q_f (energy balance of the interface).

use super::elem2d::gauss_1d;
use super::solid2d::Trips;
use crate::pde::direct::{DirectSolver, Reduction};

/// Lagrange multiplier basis on the slave side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmBasis {
    Standard,
    Dual,
}

/// One mortar integration point.
#[derive(Clone, Copy, Debug)]
pub struct MortarGp {
    /// slave segment node ids and their shape values
    pub s: [usize; 2],
    pub ns: [f64; 2],
    /// slave chain indices of `s` (multiplier indices)
    pub sl: [usize; 2],
    /// multiplier basis values Φ
    pub phi: [f64; 2],
    /// master segment node ids and shape values at the projected point
    pub m: [usize; 2],
    pub nm: [f64; 2],
    /// weight · |dx/dξ| · thickness (m²)
    pub w: f64,
    /// point on the slave surface
    pub x: [f64; 2],
    /// normal gap at the point in the reference configuration (m)
    pub gap: f64,
}

/// Mortar coupling data of one slave / master surface pair.
#[derive(Clone, Debug)]
pub struct Mortar2d {
    pub slave: Vec<usize>,
    pub master: Vec<usize>,
    /// unit slave nodal normals (towards the master side)
    pub normal: Vec<[f64; 2]>,
    pub tangent: Vec<[f64; 2]>,
    pub gps: Vec<MortarGp>,
    /// per slave index j: (slave node k, D_jk)
    pub d: Vec<Vec<(usize, f64)>>,
    /// per slave index j: (master node l, M_jl)
    pub m: Vec<Vec<(usize, f64)>>,
    /// A_j = ∫ Φ_j dγ · t (m²)
    pub area: Vec<f64>,
    /// weighted reference gap g̃_j (m²)
    pub g0: Vec<f64>,
    /// slave nodes with master coverage
    pub covered: Vec<bool>,
    pub basis: LmBasis,
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn add_to(row: &mut Vec<(usize, f64)>, k: usize, v: f64) {
    if let Some(e) = row.iter_mut().find(|e| e.0 == k) {
        e.1 += v;
    } else {
        row.push((k, v));
    }
}

impl Mortar2d {
    /// Builds the mortar data for slave and master node chains (corner nodes of linear segments) of a
    /// mesh with node coordinates `nodes`. `thickness` multiplies all integrals; `n_gauss` points per
    /// segment overlap; `max_gap` (m) ignores integration points whose normal gap exceeds it.
    pub fn new(
        nodes: &[[f64; 2]],
        slave: &[usize],
        master: &[usize],
        basis: LmBasis,
        thickness: f64,
        n_gauss: usize,
        max_gap: f64,
    ) -> Result<Mortar2d, String> {
        let ns = slave.len();
        if ns < 2 || master.len() < 2 {
            return Err("mortar surfaces need at least two nodes each".into());
        }
        let p = |n: usize| nodes[n];
        // slave nodal normals: average of adjacent segment normals (right of the chain direction)
        let mut normal = vec![[0.0f64; 2]; ns];
        for i in 0..ns - 1 {
            let (a, b) = (p(slave[i]), p(slave[i + 1]));
            let t = [b[0] - a[0], b[1] - a[1]];
            let l = t[0].hypot(t[1]);
            if l <= 0.0 {
                return Err("zero-length slave segment".into());
            }
            let nseg = [t[1] / l, -t[0] / l];
            for k in [i, i + 1] {
                normal[k][0] += nseg[0];
                normal[k][1] += nseg[1];
            }
        }
        for n in normal.iter_mut() {
            let l = n[0].hypot(n[1]).max(1e-300);
            *n = [n[0] / l, n[1] / l];
        }
        // orient towards the master surface
        let cen = |c: &[usize]| {
            let s = c.iter().fold([0.0f64; 2], |a, &n| [a[0] + p(n)[0], a[1] + p(n)[1]]);
            [s[0] / c.len() as f64, s[1] / c.len() as f64]
        };
        let (cs, cm) = (cen(slave), cen(master));
        let dir = [cm[0] - cs[0], cm[1] - cs[1]];
        let score: f64 = normal.iter().map(|n| n[0] * dir[0] + n[1] * dir[1]).sum();
        if score < 0.0 {
            for n in normal.iter_mut() {
                *n = [-n[0], -n[1]];
            }
        }
        let tangent: Vec<[f64; 2]> = normal.iter().map(|n| [-n[1], n[0]]).collect();

        let (gp_s, gp_w) = gauss_1d(n_gauss.max(2));
        let mut d: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
        let mut m: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ns];
        let mut full = vec![0.0f64; ns];
        let mut gps = Vec::new();
        for i in 0..ns - 1 {
            let (xa, xb) = (p(slave[i]), p(slave[i + 1]));
            let (na, nb) = (normal[i], normal[i + 1]);
            let dx = [0.5 * (xb[0] - xa[0]), 0.5 * (xb[1] - xa[1])];
            let jac = dx[0].hypot(dx[1]);
            full[i] += jac * thickness;
            full[i + 1] += jac * thickness;
            let xs = |xi: f64| {
                [
                    0.5 * (1.0 - xi) * xa[0] + 0.5 * (1.0 + xi) * xb[0],
                    0.5 * (1.0 - xi) * xa[1] + 0.5 * (1.0 + xi) * xb[1],
                ]
            };
            let nv = |xi: f64| {
                [
                    0.5 * (1.0 - xi) * na[0] + 0.5 * (1.0 + xi) * nb[0],
                    0.5 * (1.0 - xi) * na[1] + 0.5 * (1.0 + xi) * nb[1],
                ]
            };
            let dn = [0.5 * (nb[0] - na[0]), 0.5 * (nb[1] - na[1])];
            // slave parameter of a master node projected along the interpolated slave normal
            let proj_master = |xm: [f64; 2]| -> Option<f64> {
                let mut xi = 0.0f64;
                for _ in 0..30 {
                    let x = xs(xi);
                    let r = [x[0] - xm[0], x[1] - xm[1]];
                    let f = cross(r, nv(xi));
                    let df = cross(dx, nv(xi)) + cross(r, dn);
                    if df.abs() < 1e-300 {
                        return None;
                    }
                    let step = f / df;
                    xi -= step;
                    if step.abs() < 1e-13 {
                        return Some(xi);
                    }
                    if xi.abs() > 1e6 {
                        return None;
                    }
                }
                Some(xi)
            };
            for q in 0..master.len() - 1 {
                let (xc, xd) = (p(master[q]), p(master[q + 1]));
                let (Some(xi_c), Some(xi_d)) = (proj_master(xc), proj_master(xd)) else {
                    continue;
                };
                let lo = xi_c.min(xi_d).max(-1.0);
                let hi = xi_c.max(xi_d).min(1.0);
                if hi - lo < 1e-12 {
                    continue;
                }
                let mid = [0.5 * (xc[0] + xd[0]), 0.5 * (xc[1] + xd[1])];
                let half = [0.5 * (xd[0] - xc[0]), 0.5 * (xd[1] - xc[1])];
                for (&s, &w) in gp_s.iter().zip(&gp_w) {
                    let xi = lo + 0.5 * (hi - lo) * (s + 1.0);
                    let x = xs(xi);
                    let mut n = nv(xi);
                    let nl = n[0].hypot(n[1]).max(1e-300);
                    n = [n[0] / nl, n[1] / nl];
                    let den = cross(half, n);
                    if den.abs() < 1e-300 {
                        continue;
                    }
                    let eta = -cross([mid[0] - x[0], mid[1] - x[1]], n) / den;
                    if eta.abs() > 1.0 + 1e-9 {
                        continue;
                    }
                    let xm = [mid[0] + eta * half[0], mid[1] + eta * half[1]];
                    let gap = (xm[0] - x[0]) * n[0] + (xm[1] - x[1]) * n[1];
                    if gap.abs() > max_gap {
                        continue;
                    }
                    let wt = w * 0.5 * (hi - lo) * jac * thickness;
                    let nsv = [0.5 * (1.0 - xi), 0.5 * (1.0 + xi)];
                    let phi = match basis {
                        LmBasis::Standard => nsv,
                        LmBasis::Dual => [0.5 * (1.0 - 3.0 * xi), 0.5 * (1.0 + 3.0 * xi)],
                    };
                    let nmv = [0.5 * (1.0 - eta), 0.5 * (1.0 + eta)];
                    for a in 0..2 {
                        let j = i + a;
                        for b in 0..2 {
                            add_to(&mut d[j], slave[i + b], phi[a] * nsv[b] * wt);
                            add_to(&mut m[j], master[q + b], phi[a] * nmv[b] * wt);
                        }
                    }
                    gps.push(MortarGp {
                        s: [slave[i], slave[i + 1]],
                        ns: nsv,
                        sl: [i, i + 1],
                        phi,
                        m: [master[q], master[q + 1]],
                        nm: nmv,
                        w: wt,
                        x,
                        gap,
                    });
                }
            }
        }
        let area: Vec<f64> = d.iter().map(|r| r.iter().map(|e| e.1).sum()).collect();
        let covered: Vec<bool> = (0..ns).map(|j| area[j] > 1e-3 * full[j] * 0.5).collect();
        let g0: Vec<f64> = (0..ns)
            .map(|j| {
                let n = normal[j];
                let mut g = 0.0f64;
                for &(l, v) in &m[j] {
                    g += v * (n[0] * p(l)[0] + n[1] * p(l)[1]);
                }
                for &(k, v) in &d[j] {
                    g -= v * (n[0] * p(k)[0] + n[1] * p(k)[1]);
                }
                g
            })
            .collect();
        Ok(Mortar2d {
            slave: slave.to_vec(),
            master: master.to_vec(),
            normal,
            tangent,
            gps,
            d,
            m,
            area,
            g0,
            covered,
            basis,
        })
    }

    fn row(&self, j: usize, dir: [f64; 2]) -> Vec<(usize, f64)> {
        let mut r = Vec::with_capacity(2 * (self.d[j].len() + self.m[j].len()));
        for &(l, v) in &self.m[j] {
            r.push((2 * l, v * dir[0]));
            r.push((2 * l + 1, v * dir[1]));
        }
        for &(k, v) in &self.d[j] {
            r.push((2 * k, -v * dir[0]));
            r.push((2 * k + 1, -v * dir[1]));
        }
        r
    }

    /// G_j = ∂g̃_j/∂u as (dof, value) (displacement DOFs 2·node + c).
    pub fn gap_row(&self, j: usize) -> Vec<(usize, f64)> {
        self.row(j, self.normal[j])
    }

    /// T_j = ∂ũ_j/∂u (relative tangential displacement of master w.r.t. slave).
    pub fn slip_row(&self, j: usize) -> Vec<(usize, f64)> {
        self.row(j, self.tangent[j])
    }

    /// Nodal normal gap g_j = (g̃0_j + G_j u) / A_j (m).
    pub fn nodal_gap(&self, j: usize, u: &[f64]) -> f64 {
        let gu: f64 = self.gap_row(j).iter().map(|&(k, v)| v * u[k]).sum();
        (self.g0[j] + gu) / self.area[j].max(1e-300)
    }

    /// Contact pressure (Pa) at an integration point from nodal multipliers (standard interpolation).
    /// Frictional heating of a sliding interface as nodal heat loads (W) on scalar DOFs (= node ids,
    /// `n_nodes` of them). The frictional power density q_f = |λτ| · |v_slip| (W/m²) — on slipping
    /// Coulomb nodes |λτ| = μ p — is integrated over the segmented interface; a fraction `f_slave`
    /// enters the slave body, 1 − f_slave the master body (heat partition, e.g. [`effusivity_partition`]).
    /// `traction`: nodal tangential tractions per slave index (Pa, e.g. `ContactState::lambda_t`);
    /// `slip_rate(x)`: magnitude of the relative sliding velocity (m/s) at the interface point x.
    /// Returns the loads and the total generated power Q = ∫ q_f dγ · t (W): Σ loads = Q exactly, and
    /// Q = μ v N for uniform sliding at speed v under the normal force N.
    pub fn frictional_heat(
        &self,
        traction: &[f64],
        slip_rate: &dyn Fn([f64; 2]) -> f64,
        f_slave: f64,
        n_nodes: usize,
    ) -> (Vec<f64>, f64) {
        let mut q = vec![0.0f64; n_nodes];
        let mut total = 0.0f64;
        let fs = f_slave.clamp(0.0, 1.0);
        for g in &self.gps {
            let tau = (g.ns[0] * traction[g.sl[0]] + g.ns[1] * traction[g.sl[1]]).abs();
            let qf = tau * slip_rate(g.x).abs() * g.w;
            if qf == 0.0 {
                continue;
            }
            total += qf;
            for a in 0..2 {
                q[g.s[a]] += fs * qf * g.ns[a];
                q[g.m[a]] += (1.0 - fs) * qf * g.nm[a];
            }
        }
        (q, total)
    }

    pub fn gp_pressure(&self, g: &MortarGp, lambda: &[f64]) -> f64 {
        g.ns[0] * lambda[g.sl[0]] + g.ns[1] * lambda[g.sl[1]]
    }

    /// Contact conductance matrix on scalar DOFs (= node ids): ∫ h (φ_s − φ_m)(δφ_s − δφ_m) dγ.
    /// `h(p, x)`: conductance (W/(m²·K) or S/m²) from the contact pressure p (Pa, 0 without `pressure`)
    /// and the position.
    pub fn conductance(&self, h: &dyn Fn(f64, [f64; 2]) -> f64, pressure: Option<&[f64]>) -> Trips {
        let mut t = Vec::with_capacity(16 * self.gps.len());
        for g in &self.gps {
            let p = pressure.map(|l| self.gp_pressure(g, l)).unwrap_or(0.0);
            let hv = h(p, g.x);
            if hv == 0.0 {
                continue;
            }
            let ids = [g.s[0], g.s[1], g.m[0], g.m[1]];
            let c = [g.ns[0], g.ns[1], -g.nm[0], -g.nm[1]];
            for a in 0..4 {
                for b in 0..4 {
                    t.push((ids[a] as u32, ids[b] as u32, hv * g.w * c[a] * c[b]));
                }
            }
        }
        t
    }

    /// Total flux across the interface from slave to master ∫ h (φ_s − φ_m) dγ (W or A), and the
    /// dissipated power ∫ h (φ_s − φ_m)² dγ (W; Joule heating of an electrical contact).
    pub fn interface_flux(
        &self,
        h: &dyn Fn(f64, [f64; 2]) -> f64,
        pressure: Option<&[f64]>,
        phi: &[f64],
    ) -> (f64, f64) {
        let (mut q, mut pw) = (0.0f64, 0.0f64);
        for g in &self.gps {
            let p = pressure.map(|l| self.gp_pressure(g, l)).unwrap_or(0.0);
            let hv = h(p, g.x);
            let jump = g.ns[0] * phi[g.s[0]] + g.ns[1] * phi[g.s[1]] - g.nm[0] * phi[g.m[0]] - g.nm[1] * phi[g.m[1]];
            q += hv * jump * g.w;
            pw += hv * jump * jump * g.w;
        }
        (q, pw)
    }
}

/// Pressure-dependent contact conductance of Cooper, Mikic & Yovanovich (1969), "Thermal contact
/// conductance", Int. J. Heat Mass Transfer 12, 279–300: h = 1.25 k_s (m/σ) (p / H_c)^0.95.
/// `k_s` harmonic-mean conductivity (W/(m·K)), `slope_m` mean asperity slope, `sigma` RMS roughness
/// (m), `h_c` micro-hardness (Pa), `h_gap` additional gap / interstitial conductance (W/(m²·K)).
pub fn cmy_conductance(k_s: f64, slope_m: f64, sigma: f64, h_c: f64, h_gap: f64, p: f64) -> f64 {
    let pr = (p / h_c).max(0.0);
    1.25 * k_s * (slope_m / sigma) * pr.powf(0.95) + h_gap
}

/// Fraction of the frictional heat that enters body 1, from the thermal effusivities
/// e = √(k ρ c_p) of the two bodies: f1 = e1 / (e1 + e2) (Blok 1937, "Theoretical study of temperature
/// rise at surfaces of actual contact under oiliness lubricating conditions", Proc. Gen. Disc.
/// Lubrication, IMechE 2, 222–235; the partition of two semi-infinite bodies sliding with equal surface
/// temperature, used for brakes and clutches: Kennedy 1984, Wear 100, 453–476). k in W/(m·K),
/// ρ in kg/m³, c_p in J/(kg·K).
pub fn effusivity_partition(k1: f64, rho1: f64, cp1: f64, k2: f64, rho2: f64, cp2: f64) -> f64 {
    let e1 = (k1 * rho1 * cp1).max(0.0).sqrt();
    let e2 = (k2 * rho2 * cp2).max(0.0).sqrt();
    if e1 + e2 > 0.0 { e1 / (e1 + e2) } else { 0.5 }
}

/// Interface behaviour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContactMode {
    Frictionless,
    /// Coulomb friction coefficient μ
    Coulomb(f64),
    /// bonded (tied) interface: zero relative normal and tangential displacement
    Tied,
}

/// PDAS options.
#[derive(Clone, Copy, Debug)]
pub struct ContactOptions {
    /// complementarity parameter c (Pa/m); ≤ 0 = automatic (mean slave stiffness / mean A_j)
    pub c: f64,
    pub max_iter: usize,
}

impl Default for ContactOptions {
    fn default() -> Self {
        ContactOptions { c: 0.0, max_iter: 60 }
    }
}

/// Converged contact state.
#[derive(Clone, Debug)]
pub struct ContactState {
    pub u: Vec<f64>,
    /// nodal contact pressure per slave index (Pa, compression positive)
    pub lambda_n: Vec<f64>,
    /// nodal tangential traction per slave index (Pa, along `Mortar2d::tangent`, acting on the master)
    pub lambda_t: Vec<f64>,
    pub active: Vec<bool>,
    /// stick state (meaningful for active nodes only)
    pub stick: Vec<bool>,
    /// PDAS iterations
    pub iterations: usize,
}

impl ContactState {
    /// Total normal contact force (N) = Σ λ_j A_j.
    pub fn normal_force(&self, mortar: &Mortar2d) -> f64 {
        self.lambda_n.iter().zip(&mortar.area).map(|(l, a)| l * a).sum()
    }
    /// Total tangential contact force (N) = Σ λ_τ,j A_j.
    pub fn tangential_force(&self, mortar: &Mortar2d) -> f64 {
        self.lambda_t.iter().zip(&mortar.area).map(|(l, a)| l * a).sum()
    }
}

/// Solves K u = f + Gᵀ λ_n + Tᵀ λ_τ with the contact conditions on `mortar` and prescribed DOFs
/// `fixed`, by the primal-dual active set method. `prev`: converged state of the previous load step
/// (friction is incremental: slip is measured from `prev.u`; sets start from `prev`).
pub fn solve_contact(
    ndof: usize,
    k: &[(u32, u32, f64)],
    f: &[f64],
    fixed: &[(usize, f64)],
    mortar: &Mortar2d,
    mode: ContactMode,
    prev: Option<&ContactState>,
    opt: ContactOptions,
) -> Result<ContactState, String> {
    let ns = mortar.slave.len();
    let mut is_fixed = vec![false; ndof];
    let mut ud = vec![0.0f64; ndof];
    for &(dof, v) in fixed {
        is_fixed[dof] = true;
        ud[dof] = v;
    }
    let red = Reduction::new(&is_fixed);
    let nf = red.n_free();
    let n = nf + 2 * ns;
    let kr = red.restrict(k);
    let rhs_u = red.lifted_rhs(k, f, &ud);
    let grow: Vec<Vec<(usize, f64)>> = (0..ns).map(|j| mortar.gap_row(j)).collect();
    let trow: Vec<Vec<(usize, f64)>> = (0..ns).map(|j| mortar.slip_row(j)).collect();
    // stiffness scale for the constraint rows and the automatic complementarity parameter
    let mut kdiag = vec![0.0f64; ndof];
    for &(i, j, v) in k {
        if i == j {
            kdiag[i as usize] += v;
        }
    }
    let (mut ks, mut cnt) = (0.0f64, 0usize);
    for &sn in &mortar.slave {
        ks += kdiag[2 * sn].abs() + kdiag[2 * sn + 1].abs();
        cnt += 2;
    }
    let kscale = (ks / cnt.max(1) as f64).max(1e-300);
    let mean_area = mortar.area.iter().copied().filter(|a| *a > 0.0).sum::<f64>() / (ns as f64);
    let c = if opt.c > 0.0 { opt.c } else { kscale / mean_area.max(1e-300) };
    let mu = match mode {
        ContactMode::Coulomb(m) => m.max(0.0),
        _ => 0.0,
    };
    let has_fric = matches!(mode, ContactMode::Coulomb(_)) && mu > 0.0;
    let u_prev: Vec<f64> = prev.map(|p| p.u.clone()).unwrap_or_else(|| vec![0.0; ndof]);
    let row_dot = |r: &[(usize, f64)], u: &[f64]| r.iter().map(|&(d, v)| v * u[d]).sum::<f64>();

    let mut active: Vec<bool>;
    let mut stick: Vec<bool>;
    let mut sign: Vec<f64>;
    match prev {
        Some(p) => {
            active = p.active.clone();
            stick = if has_fric { p.stick.clone() } else { vec![false; ns] };
            sign = p.lambda_t.iter().map(|l| if *l < 0.0 { -1.0 } else { 1.0 }).collect();
        }
        None => {
            active = (0..ns)
                .map(|j| mortar.covered[j] && (mortar.g0[j] + row_dot(&grow[j], &ud)) <= 1e-12 * mortar.area[j])
                .collect();
            stick = vec![has_fric; ns];
            sign = vec![1.0; ns];
        }
    }
    if mode == ContactMode::Tied {
        active = mortar.covered.clone();
    }
    // a slave node whose tangential displacement is prescribed (e.g. on a symmetry plane, up to a
    // tangent within ~6° of the fixed direction) is held by the Dirichlet condition: its stick row
    // would be redundant or degenerate into a second normal constraint (a near-singular multiplier
    // that makes the active set cycle), so its friction traction is left to the support reaction
    let tan_fixed: Vec<bool> = (0..ns)
        .map(|j| {
            let (sn, t) = (mortar.slave[j], mortar.tangent[j]);
            let free: f64 = (0..2).filter(|&c| !is_fixed[2 * sn + c]).map(|c| t[c] * t[c]).sum();
            free < 1e-2
        })
        .collect();
    let lam_n = |j: usize| (nf + j) as u32;
    let lam_t = |j: usize| (nf + ns + j) as u32;

    for it in 1..=opt.max_iter.max(1) {
        let mut t: Vec<(u32, u32, f64)> = kr.clone();
        let mut rhs = rhs_u.clone();
        rhs.resize(n, 0.0);
        for j in 0..ns {
            let cov = mortar.covered[j];
            let sc = kscale / mortar.area[j].max(1e-300);
            // coupling columns K u − Gᵀλ − Tᵀλτ
            if cov {
                for &(dof, v) in &grow[j] {
                    let r = red.map[dof];
                    if r != u32::MAX {
                        t.push((r, lam_n(j), -v));
                    }
                }
                for &(dof, v) in &trow[j] {
                    let r = red.map[dof];
                    if r != u32::MAX {
                        t.push((r, lam_t(j), -v));
                    }
                }
            }
            // normal row
            let geometric_n = cov && (active[j] || mode == ContactMode::Tied);
            if geometric_n {
                let mut fixed_part = 0.0f64;
                for &(dof, v) in &grow[j] {
                    let r = red.map[dof];
                    if r != u32::MAX {
                        t.push((lam_n(j), r, sc * v));
                    } else {
                        fixed_part += v * ud[dof];
                    }
                }
                let target = if mode == ContactMode::Tied { 0.0 } else { -mortar.g0[j] };
                rhs[nf + j] = sc * (target - fixed_part);
            } else {
                t.push((lam_n(j), lam_n(j), kscale));
                rhs[nf + j] = 0.0;
            }
            // tangential row
            let tied_t = cov && mode == ContactMode::Tied;
            let fric = cov && active[j] && !tan_fixed[j] && has_fric;
            if tied_t || (fric && stick[j]) {
                let mut fixed_part = 0.0f64;
                for &(dof, v) in &trow[j] {
                    let r = red.map[dof];
                    if r != u32::MAX {
                        t.push((lam_t(j), r, sc * v));
                    } else {
                        fixed_part += v * ud[dof];
                    }
                }
                let target = if tied_t { 0.0 } else { row_dot(&trow[j], &u_prev) };
                rhs[nf + ns + j] = sc * (target - fixed_part);
            } else if fric {
                // slip: λτ − μ s λn = 0
                t.push((lam_t(j), lam_t(j), kscale));
                t.push((lam_t(j), lam_n(j), -kscale * mu * sign[j]));
                rhs[nf + ns + j] = 0.0;
            } else {
                t.push((lam_t(j), lam_t(j), kscale));
                rhs[nf + ns + j] = 0.0;
            }
        }
        let solver = DirectSolver::factor(n, &t, false)?;
        let x = solver.solve(&rhs);
        if x.iter().any(|v| !v.is_finite()) {
            return Err("contact saddle-point solve failed (singular system: unsupported body?)".into());
        }
        let mut u = ud.clone();
        red.scatter(&x[..nf], &mut u);
        let ln: Vec<f64> = (0..ns).map(|j| x[nf + j]).collect();
        let lt: Vec<f64> = (0..ns).map(|j| x[nf + ns + j]).collect();
        if mode == ContactMode::Tied {
            return Ok(ContactState { u, lambda_n: ln, lambda_t: lt, active, stick: vec![true; ns], iterations: it });
        }
        let mut new_active = vec![false; ns];
        let mut new_stick = vec![has_fric; ns];
        let mut new_sign = sign.clone();
        for j in 0..ns {
            if !mortar.covered[j] {
                continue;
            }
            let a = mortar.area[j].max(1e-300);
            let g = (mortar.g0[j] + row_dot(&grow[j], &u)) / a;
            let trial_n = ln[j] - c * g;
            new_active[j] = trial_n > 1e-12 * c * a.sqrt();
            if new_active[j] && has_fric && !tan_fixed[j] {
                let du: Vec<f64> = u.iter().zip(&u_prev).map(|(x, y)| x - y).collect();
                let slip = row_dot(&trow[j], &du) / a;
                let trial_t = lt[j] - c * slip;
                let bound = mu * trial_n.max(0.0);
                new_stick[j] = trial_t.abs() <= bound * (1.0 + 1e-10);
                new_sign[j] = if trial_t < 0.0 { -1.0 } else { 1.0 };
            }
        }
        let sign_same = (0..ns).all(|j| !new_active[j] || new_stick[j] || new_sign[j] == sign[j]);
        if new_active == active && (!has_fric || (new_stick == stick && sign_same)) {
            return Ok(ContactState { u, lambda_n: ln, lambda_t: lt, active, stick, iterations: it });
        }
        active = new_active;
        stick = new_stick;
        sign = new_sign;
    }
    Err(format!("contact active set did not converge in {} iterations", opt.max_iter))
}

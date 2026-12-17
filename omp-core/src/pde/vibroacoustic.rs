//! Two-way structural–acoustic (vibroacoustic) coupling of a vibrating structure and an enclosed acoustic fluid:
//! finite-element pressure in the cavity, modal structure, energy-consistent interface terms.
//!
//! # Formulation (harmonic, `e^{jωt}`, SI)
//!
//! Fluid (ρ [kg/m³], c [m/s]), pressure `p` [Pa] in the cavity Ω with P1 / P2 Lagrange elements:
//! `∇²p + (ω/c)² p = 0`, rigid walls `∂p/∂n = 0`, locally reacting absorbing walls `p = Z v_n` (Z [Pa s/m]),
//! and on the wetted structural surface Γ the momentum balance `∂p/∂n = −ρ ω² w` with `n` the outward normal of the
//! fluid and `w` the structural displacement positive *into* the fluid. Structure: modal expansion
//! `w(x) = Σ_n φ_n(x) q_n` with natural angular frequencies ω_n [rad/s], modal masses m_n [kg], structural loss
//! factor η, and the pressure acting on it as the generalized force `−∫_Γ p φ_n dΓ`.
//! Galerkin weak form (Zienkiewicz & Taylor, *The Finite Element Method* vol. 1, §19 "(u, p) formulation";
//! Everstine 1981, *J. Sound Vib.* 79:157–160; Fahy & Gardonio 2007, *Sound and Structural Vibration*, 2nd ed.,
//! ch. 7):
//!
//! ```text
//!   m_n (ω_n²(1 + jη) − ω²) q_n + Σ_j C_nj p_j = F_n                        (structure, n = 1..N_s)
//!   (K_f − ω² M_f + jω (ρ/Z) B) p + ρ ω² Cᵀ q = g                           (fluid)
//!   K_f = ∫ ∇N_i·∇N_j,   M_f = (1/c²) ∫ N_i N_j,   B = ∫_{Γ_Z} N_i N_j,   C_nj = ∫_Γ φ_n N_j
//! ```
//!
//! `g` holds acoustic sources: a monopole of volume velocity Q [m³/s] at x_s, `∇²p + k²p = −jωρQ δ(x − x_s)`
//! (Pierce 1989, *Acoustics*, §4.1), gives `g_j = jωρQ N_j(x_s)` ([`point_source`]).
//!
//! The same matrix `C` carries the structural velocity into the fluid and the fluid pressure onto the structure,
//! so the discrete interface power is conservative: with `v = jωq`, the power delivered by the structure,
//! `½ Re ∫_Γ p v_n*`, equals exactly the power absorbed by the walls, `½ Re(1/Z) pᴴ B p` (both follow from the
//! imaginary part of `pᴴ` times the fluid equation), and the power of the modal forces `½ Re Fᴴ v` equals the
//! structural dissipation plus that interface power. With sources, `pᴴ` times the fluid equation gives
//! `P_walls = P_fluid + Im(pᴴ g)/(2ωρ)`, the last term being the source power `½ Re(p(x_s) Q*)`.
//! [`HarmonicResponse`] reports the four terms.
//!
//! # Coupled modes (Dowell, Gorman & Smith 1977, *J. Sound Vib.* 52:519–542; Pretlove 1965, *J. Sound Vib.*
//! 2:197–209)
//!
//! With mass-normalized structural modes, the rigid-wall cavity modes `ψ_r` (M_f-orthonormal, `K_f ψ_r = Ω_r² M_f ψ_r`)
//! and `L = C Ψ`, the unsymmetric pencil of the (u, p) form is turned into a symmetric definite one by the change of
//! variables `a = s + ρ Lᵀ q`, `s_r = ρ Ω_r² t_r` (cavity modal amplitudes `a`), which slaves the constant-pressure
//! mode(s) `Ω_r = 0` to the structure (the compressibility "air spring") and removes the spurious zero-frequency
//! mode of the pressure formulation:
//!
//! ```text
//!   [ Ω_s² + ρ L Lᵀ    ρ L₊ Ω₊² ] [q]       [ I + ρ C R Cᵀ     0     ] [q]
//!   [ ρ Ω₊² L₊ᵀ        ρ Ω₊⁴    ] [t]  = λ  [ 0            ρ Ω₊²    ] [t]      (λ = ω²)
//! ```
//!
//! (`₊`: cavity modes with Ω_r > 0). The stiffness is `diag(Ω_s², 0) + ρ GᵀG` with `G = [Lᵀ  Ω₊²]`, positive
//! semi-definite. `R = K_f⁺ − Σ_{kept} ψ_r ψ_rᵀ/Ω_r²` is the residual flexibility of the truncated cavity modes
//! (static correction: their quasi-static contribution `ρ λ C R Cᵀ` is an added mass), which makes few cavity modes
//! sufficient. Prototype (numpy, piston of 0.05 kg on 2·10⁴ N/m closing a 1 m rigid tube, 0.01 m²): exact
//! transcendental roots 98.960, 175.916, 342.247 Hz; the reduced form with 5 / 10 / 20 cavity modes and the residual
//! correction gives 98.963 / 98.960 / 98.960 Hz (without: 99.43 / 99.18 / 99.07 Hz), identical to the unsymmetric
//! eigenproblem of the full FE system.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use faer::MatMut;
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMat, Triplet};
use rayon::prelude::*;

use super::assembly::{Trip, assemble_scalar, locate};
use super::direct::{Csr, DirectSolver};
use super::eigen::{dense_gen_eig, sym_eigs};
use super::mesh::SimplexMesh;
use super::quad;
use super::space::{Space, lagrange_ref};
use super::sparse::{C64, CsrMatrix};
use super::weakform::{Coef, ScalarPde};

/// Normal displacement of structural mode `n` at a point of the wetted surface, positive into the fluid
/// [m per unit modal coordinate].
pub type ModeShape = Arc<dyn Fn(usize, [f64; 3]) -> f64 + Send + Sync>;

/// Modal model of the structure (in vacuo): from an analytic solution, a Chrono modal study or any FE model.
#[derive(Clone)]
pub struct StructuralModes {
    /// natural angular frequencies ω_n [rad/s] (> 0)
    pub omega: Vec<f64>,
    /// modal masses m_n = ∫ ρ_s |Φ_n|² dV [kg] for the shapes of `shape`
    pub mass: Vec<f64>,
    pub shape: ModeShape,
}

impl StructuralModes {
    pub fn len(&self) -> usize {
        self.omega.len()
    }
    pub fn is_empty(&self) -> bool {
        self.omega.is_empty()
    }
}

/// Acoustic cavity discretized with Lagrange elements: fluid matrices and the coupling to the structure.
pub struct Cavity {
    pub rho: f64,
    pub c: f64,
    pub n: usize,
    /// K_f = ∫ ∇N_i·∇N_j [m^(d−2)]
    pub kf: Vec<Trip<f64>>,
    /// M_f = (1/c²) ∫ N_i N_j
    pub mf: Vec<Trip<f64>>,
    /// C (N_s × n, dense rows), C_nj = ∫_Γ φ_n N_j
    pub coupling: Vec<Vec<f64>>,
    /// absorbing walls: (B = ∫ N_i N_j over the wall, specific acoustic impedance Z [Pa s/m])
    pub walls: Vec<(Vec<Trip<f64>>, C64)>,
}

/// Quadrature over the boundary facets with one of `tags`: calls `f(x, weight, N(x) values, cell dofs)`.
fn facet_quadrature(
    mesh: &SimplexMesh,
    space: &Space,
    tags: &[u32],
    deg: usize,
    mut f: impl FnMut([f64; 3], f64, &[f64], &[u32]),
) {
    let rule = quad::simplex(mesh.dim - 1, deg);
    let ref_measure = if mesh.dim == 3 { 0.5 } else { 1.0 };
    let order = space.kind.order();
    for b in mesh.boundary_facets(Some(tags)) {
        let c = b.cell as usize;
        let (_, _, meas) = mesh.facet_geometry(b);
        let lv = mesh.facet_local(b.local as usize);
        let p: Vec<[f64; 3]> = lv.iter().map(|&v| mesh.nodes[mesh.cells[c][v] as usize]).collect();
        let (g, _) = mesh.bary_grads(c);
        let p0 = mesh.nodes[mesh.cells[c][0] as usize];
        let dofs = space.cell_dofs(c);
        for (s, &w) in rule.pts.iter().zip(&rule.w) {
            let mut x = p[0];
            for i in 0..3 {
                x[i] += s[0] * (p[1][i] - p[0][i]);
                if p.len() > 2 {
                    x[i] += s[1] * (p[2][i] - p[0][i]);
                }
            }
            let d = [x[0] - p0[0], x[1] - p0[1], x[2] - p0[2]];
            let mut xi = [0.0; 3];
            for j in 0..mesh.dim {
                xi[j] = g[j + 1][0] * d[0] + g[j + 1][1] * d[1] + g[j + 1][2] * d[2];
            }
            let (nb, _) = lagrange_ref(mesh.dim, order, xi);
            f(x, w * meas / ref_measure, &nb[..space.nloc], dofs);
        }
    }
}

impl Cavity {
    /// Assembles the fluid matrices on a Lagrange space of `mesh` (2D: per unit depth, 3D) and the coupling to
    /// `modes` over the boundary facets tagged `interface` (straight-sided cells; quadrature of degree `deg`
    /// for the mode shapes, e.g. 8).
    pub fn new(
        mesh: &SimplexMesh,
        space: &Space,
        rho: f64,
        c: f64,
        interface: &[u32],
        modes: &StructuralModes,
        deg: usize,
    ) -> Result<Self, String> {
        if !(rho > 0.0 && c > 0.0) {
            return Err(format!("vibroacoustic cavity: density {rho} and sound speed {c} must be positive"));
        }
        if !space.kind.is_lagrange() {
            return Err("vibroacoustic cavity: the pressure needs a Lagrange space".into());
        }
        if mesh.curved {
            return Err("vibroacoustic cavity: straight-sided cells only".into());
        }
        if modes.omega.len() != modes.mass.len() || modes.omega.iter().chain(&modes.mass).any(|v| !(*v > 0.0)) {
            return Err("vibroacoustic cavity: every structural mode needs a positive frequency and modal mass".into());
        }
        let mut pde: ScalarPde<f64> = ScalarPde::poisson(Coef::constant(1.0), Coef::constant(0.0));
        pde.da = Coef::constant(1.0 / (c * c));
        let sys = assemble_scalar(mesh, space, &pde, 0.0, true)?;
        let n = space.ndof;
        let mut coupling = vec![vec![0.0f64; n]; modes.len()];
        let mut touched = false;
        facet_quadrature(mesh, space, interface, deg, |x, w, nb, dofs| {
            touched = true;
            for (row, cm) in coupling.iter_mut().enumerate() {
                let phi = (modes.shape)(row, x) * w;
                for (k, &d) in dofs.iter().enumerate() {
                    cm[d as usize] += phi * nb[k];
                }
            }
        });
        if !touched {
            return Err("vibroacoustic cavity: no boundary facet carries the interface tags".into());
        }
        Ok(Self { rho, c, n, kf: sys.full_k(), mf: sys.m, coupling, walls: Vec::new() })
    }

    /// Adds a locally reacting absorbing wall (boundary facets tagged `tags`) of specific acoustic impedance `z`
    /// [Pa s/m] (`ρc` is anechoic for normal incidence).
    pub fn add_wall(&mut self, mesh: &SimplexMesh, space: &Space, tags: &[u32], z: C64) -> Result<(), String> {
        if !(z.norm() > 0.0) {
            return Err("vibroacoustic cavity: the wall impedance must be non-zero".into());
        }
        let mut b: Vec<Trip<f64>> = Vec::new();
        facet_quadrature(mesh, space, tags, 2 * space.kind.order() + 1, |_, w, nb, dofs| {
            for (i, &di) in dofs.iter().enumerate() {
                for (j, &dj) in dofs.iter().enumerate() {
                    b.push((di, dj, w * nb[i] * nb[j]));
                }
            }
        });
        if b.is_empty() {
            return Err("vibroacoustic cavity: no boundary facet carries the wall tags".into());
        }
        self.walls.push((b, z));
        Ok(())
    }

    /// Rigid-wall cavity modes: the `nev` lowest eigenpairs `K_f ψ = Ω² M_f ψ` (Ω² [1/s²], M_f-orthonormal).
    pub fn cavity_modes(&self, nev: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let kd = Csr::from_triplets(self.n, &self.kf).diag();
        let md = Csr::from_triplets(self.n, &self.mf).diag();
        let scale = kd.iter().sum::<f64>() / md.iter().sum::<f64>().max(1e-300);
        let r = sym_eigs(self.n, &self.kf, &self.mf, nev, -1e-4 * scale, None, 1e-10, 500)?;
        let mc = Csr::from_triplets(self.n, &self.mf);
        let mut vecs = r.vectors;
        for v in vecs.iter_mut() {
            let mv = mc.mul(v);
            let nn: f64 = v.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= nn);
        }
        let vals = r.values.iter().map(|&l| if l.abs() < 1e-9 * scale { 0.0 } else { l }).collect();
        Ok((vals, vecs))
    }

    /// Coupled natural frequencies (rigid cavity walls) from `nf` cavity modes, with the residual-flexibility
    /// correction of the truncated ones when `residual`. Returns ω² [1/s²] ascending and the structural modal
    /// coordinates of every coupled mode (in the units of `modes`).
    pub fn coupled_modes(&self, modes: &StructuralModes, nf: usize, residual: bool) -> Result<CoupledModes, String> {
        let ns = modes.len();
        let (om2, psi) = self.cavity_modes(nf.max(1))?;
        let zero: Vec<bool> = om2.iter().map(|&v| v == 0.0).collect();
        if zero.iter().filter(|z| **z).count() > 1 {
            return Err(
                "vibroacoustic cavity: more than one constant-pressure mode (disconnected fluid regions)".into()
            );
        }
        // mass-normalized coupling Ĉ = diag(1/√m) C and L = Ĉ Ψ
        let chat: Vec<Vec<f64>> =
            self.coupling.iter().zip(&modes.mass).map(|(row, m)| row.iter().map(|v| v / m.sqrt()).collect()).collect();
        let l: Vec<Vec<f64>> = chat
            .iter()
            .map(|row| psi.iter().map(|p| row.iter().zip(p).map(|(a, b)| a * b).sum::<f64>()).collect())
            .collect();
        let plus: Vec<usize> = (0..om2.len()).filter(|&r| !zero[r]).collect();
        let nt = plus.len();
        let rho = self.rho;
        let mut ma = vec![vec![0.0f64; ns]; ns];
        for (i, row) in ma.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        if residual {
            let y = self.pseudo_inverse_solves(&chat, &psi, &zero)?;
            for a in 0..ns {
                for b in 0..ns {
                    let mut s: f64 = chat[a].iter().zip(&y[b]).map(|(u, v)| u * v).sum();
                    for &r in &plus {
                        s -= l[a][r] * l[b][r] / om2[r];
                    }
                    ma[a][b] += rho * s;
                }
            }
            // symmetrize round-off
            for a in 0..ns {
                for b in 0..a {
                    let m = 0.5 * (ma[a][b] + ma[b][a]);
                    ma[a][b] = m;
                    ma[b][a] = m;
                }
            }
        }
        let nn = ns + nt;
        let mut k = vec![vec![0.0f64; nn]; nn];
        let mut m = vec![vec![0.0f64; nn]; nn];
        for a in 0..ns {
            k[a][a] = modes.omega[a] * modes.omega[a];
            for b in 0..ns {
                k[a][b] += rho * (0..om2.len()).map(|r| l[a][r] * l[b][r]).sum::<f64>();
                m[a][b] = ma[a][b];
            }
            for (ti, &r) in plus.iter().enumerate() {
                k[a][ns + ti] = rho * l[a][r] * om2[r];
                k[ns + ti][a] = k[a][ns + ti];
            }
        }
        for (ti, &r) in plus.iter().enumerate() {
            k[ns + ti][ns + ti] = rho * om2[r] * om2[r];
            m[ns + ti][ns + ti] = rho * om2[r];
        }
        // diagonal scaling for conditioning: x = D y, D = diag(M)^{-1/2}
        let d: Vec<f64> = (0..nn).map(|i| 1.0 / m[i][i].sqrt()).collect();
        let ks: Vec<Vec<f64>> = (0..nn).map(|i| (0..nn).map(|j| k[i][j] * d[i] * d[j]).collect()).collect();
        let msc: Vec<Vec<f64>> = (0..nn).map(|i| (0..nn).map(|j| m[i][j] * d[i] * d[j]).collect()).collect();
        let (vals, vecs) = dense_gen_eig(&ks, &msc)?;
        let q: Vec<Vec<f64>> =
            vecs.iter().map(|y| (0..ns).map(|a| y[a] * d[a] / modes.mass[a].sqrt()).collect()).collect();
        let structural_fraction = vecs
            .iter()
            .map(|y| {
                let x: Vec<f64> = (0..nn).map(|i| y[i] * d[i]).collect();
                let form = |lo: usize, hi: usize| -> f64 {
                    (lo..hi).map(|i| (lo..hi).map(|j| x[i] * m[i][j] * x[j]).sum::<f64>()).sum()
                };
                let tot = form(0, nn);
                if tot > 0.0 { form(0, ns) / tot } else { 0.0 }
            })
            .collect();
        Ok(CoupledModes { omega2: vals, q, structural_fraction, cavity_omega2: om2 })
    }

    /// `Y[n] = K_f⁺ Ĉ_nᵀ` (M-orthogonal to the constant mode when the cavity is closed).
    fn pseudo_inverse_solves(
        &self,
        chat: &[Vec<f64>],
        psi: &[Vec<f64>],
        zero: &[bool],
    ) -> Result<Vec<Vec<f64>>, String> {
        let n = self.n;
        let mc = Csr::from_triplets(n, &self.mf);
        let z: Option<&Vec<f64>> = psi.iter().zip(zero).find(|(_, z)| **z).map(|(p, _)| p);
        // pin DOF 0 when a constant mode exists (K_f singular)
        let trips: Vec<Trip<f64>> = match z {
            Some(_) => self
                .kf
                .iter()
                .copied()
                .filter(|&(i, j, _)| i != 0 && j != 0)
                .chain(std::iter::once((0u32, 0u32, 1.0)))
                .collect(),
            None => self.kf.clone(),
        };
        let solver = DirectSolver::factor(n, &trips, true)?;
        let mut out = Vec::with_capacity(chat.len());
        for row in chat {
            let mut rhs = row.clone();
            if let Some(z0) = z {
                // project out the constant-mode component: rhs − M ψ₀ (ψ₀ᵀ rhs)
                let a: f64 = z0.iter().zip(&rhs).map(|(u, v)| u * v).sum();
                let mz = mc.mul(z0);
                for (r, m) in rhs.iter_mut().zip(&mz) {
                    *r -= a * m;
                }
                rhs[0] = 0.0;
            }
            let mut y = solver.solve(&rhs);
            if y.iter().any(|v| !v.is_finite()) {
                return Err("vibroacoustic cavity: the cavity stiffness is singular".into());
            }
            if let Some(z0) = z {
                let my = mc.mul(&y);
                let a: f64 = z0.iter().zip(&my).map(|(u, v)| u * v).sum();
                for (yi, zi) in y.iter_mut().zip(z0) {
                    *yi -= a * zi;
                }
            }
            out.push(y);
        }
        Ok(out)
    }

    /// Monolithic harmonic response at angular frequency `w` [rad/s] to the modal forces `f` [N per unit modal
    /// coordinate] with structural loss factor `eta`.
    pub fn harmonic_response(
        &self,
        modes: &StructuralModes,
        f: &[C64],
        w: f64,
        eta: f64,
    ) -> Result<HarmonicResponse, String> {
        self.harmonic_response_with_sources(modes, f, &[], w, eta)
    }

    /// [`Self::harmonic_response`] with acoustic sources: `g` = (DOF, value) entries of the fluid right-hand side
    /// (e.g. from [`point_source`] scaled by jωρQ), summed.
    pub fn harmonic_response_with_sources(
        &self,
        modes: &StructuralModes,
        f: &[C64],
        g: &[(u32, C64)],
        w: f64,
        eta: f64,
    ) -> Result<HarmonicResponse, String> {
        let ns = modes.len();
        if f.len() != ns {
            return Err(format!("vibroacoustic response: {} modal forces for {ns} modes", f.len()));
        }
        if g.iter().any(|&(d, _)| d as usize >= self.n) {
            return Err("vibroacoustic response: source DOF out of range".into());
        }
        if !(w > 0.0) {
            return Err("vibroacoustic response: the angular frequency must be positive".into());
        }
        let n = self.n;
        let nn = ns + n;
        let j = C64::new(0.0, 1.0);
        let mut trips: Vec<(usize, usize, C64)> = Vec::with_capacity(self.kf.len() + self.mf.len() + 2 * ns * n / 4);
        for a in 0..ns {
            let om2 = modes.omega[a] * modes.omega[a];
            trips.push((a, a, C64::new(om2, om2 * eta) * modes.mass[a] - C64::new(w * w * modes.mass[a], 0.0)));
            for (jj, &cv) in self.coupling[a].iter().enumerate() {
                if cv != 0.0 {
                    trips.push((a, ns + jj, C64::new(cv, 0.0)));
                    trips.push((ns + jj, a, C64::new(self.rho * w * w * cv, 0.0)));
                }
            }
        }
        for &(i, jj, v) in &self.kf {
            trips.push((ns + i as usize, ns + jj as usize, C64::new(v, 0.0)));
        }
        for &(i, jj, v) in &self.mf {
            trips.push((ns + i as usize, ns + jj as usize, C64::new(-w * w * v, 0.0)));
        }
        for (b, z) in &self.walls {
            let y = j * (w * self.rho) * z.inv();
            for &(i, jj, v) in b {
                trips.push((ns + i as usize, ns + jj as usize, y * v));
            }
        }
        let a = CsrMatrix::from_triplets(nn, nn, &trips)?;
        let mut rhs = vec![C64::new(0.0, 0.0); nn];
        rhs[..ns].copy_from_slice(f);
        for &(d, v) in g {
            rhs[ns + d as usize] += v;
        }
        let x = a.direct_solve(&rhs)?;
        let q = x[..ns].to_vec();
        let p = x[ns..].to_vec();
        // power balance
        let v: Vec<C64> = q.iter().map(|qi| j * w * *qi).collect();
        let p_in = 0.5 * f.iter().zip(&v).map(|(fi, vi)| (*fi * vi.conj()).re).sum::<f64>();
        let p_struct = 0.5
            * (0..ns).map(|a| w * eta * modes.mass[a] * modes.omega[a] * modes.omega[a] * q[a].norm_sqr()).sum::<f64>();
        // ∫ p v_n* = Σ_n v_n* (C p)_n
        let p_fluid = 0.5
            * (0..ns)
                .map(|a| (self.coupling[a].iter().zip(&p).map(|(c, pj)| *pj * *c).sum::<C64>() * v[a].conj()).re)
                .sum::<f64>();
        let mut p_wall = 0.0;
        for (b, z) in &self.walls {
            let re_adm = z.inv().re;
            let s: C64 = b.iter().map(|&(i, jj, bv)| p[i as usize].conj() * p[jj as usize] * bv).sum();
            p_wall += 0.5 * re_adm * s.re;
        }
        // source power Im(pᴴ g) / (2ωρ)
        let pg: C64 = g.iter().map(|&(d, v)| p[d as usize].conj() * v).sum();
        let p_src = pg.im / (2.0 * w * self.rho);
        Ok(HarmonicResponse {
            q,
            p,
            power_in: p_in,
            power_structure: p_struct,
            power_to_fluid: p_fluid,
            power_walls: p_wall,
            power_sources: p_src,
        })
    }

    /// Precomputes the frequency-invariant CSC sparsity pattern, affine matrix value arrays
    /// $A(\omega) = A_0 + \omega A_1 + \omega^2 A_2$, and a single fill-reducing symbolic LU
    /// factorization for fast parallel frequency-response sweeps via [`HarmonicSweepPlan`].
    pub fn prepare_harmonic_sweep(&self, modes: &StructuralModes, eta: f64) -> Result<HarmonicSweepPlan, String> {
        let ns = modes.len();
        let n = self.n;
        let nn = ns + n;
        let j = C64::new(0.0, 1.0);

        let mut coupling_nz: Vec<Vec<(usize, f64)>> = Vec::with_capacity(ns);
        let mut pat_trips: Vec<Triplet<usize, usize, f64>> =
            Vec::with_capacity(ns + self.kf.len() + self.mf.len() + 2 * ns * (n / 8).max(1));
        for a in 0..ns {
            pat_trips.push(Triplet::new(a, a, 1.0));
            let mut row_nz = Vec::new();
            for (jj, &cv) in self.coupling[a].iter().enumerate() {
                if cv != 0.0 {
                    row_nz.push((jj, cv));
                    pat_trips.push(Triplet::new(a, ns + jj, 1.0));
                    pat_trips.push(Triplet::new(ns + jj, a, 1.0));
                }
            }
            coupling_nz.push(row_nz);
        }
        for &(i, jj, _) in &self.kf {
            pat_trips.push(Triplet::new(ns + i as usize, ns + jj as usize, 1.0));
        }
        for &(i, jj, _) in &self.mf {
            pat_trips.push(Triplet::new(ns + i as usize, ns + jj as usize, 1.0));
        }
        for (b, _) in &self.walls {
            for &(i, jj, _) in b {
                pat_trips.push(Triplet::new(ns + i as usize, ns + jj as usize, 1.0));
            }
        }

        let pat_mat = SparseColMat::<usize, f64>::try_new_from_triplets(nn, nn, &pat_trips)
            .map_err(|e| format!("vibroacoustic sweep pattern assembly failed: {e:?}"))?;
        let (sym_csc, _) = pat_mat.into_parts();
        let nnz = sym_csc.compute_nnz();

        let sym_ref = sym_csc.as_ref();
        let slot_of = |row: usize, col: usize| -> usize {
            let range = sym_ref.col_range(col);
            let rows = &sym_ref.row_idx()[range.clone()];
            let pos = rows
                .binary_search(&row)
                .ok()
                .or_else(|| rows.iter().position(|&r| r == row))
                .expect("vibroacoustic entry present in freshly built CSC pattern");
            range.start + pos
        };

        let mut a0 = vec![C64::new(0.0, 0.0); nnz];
        let mut a1 = vec![C64::new(0.0, 0.0); nnz];
        let mut a2 = vec![0.0f64; nnz];
        let mut modes_m_om2_eta = Vec::with_capacity(ns);

        for a in 0..ns {
            let om2 = modes.omega[a] * modes.omega[a];
            let m_a = modes.mass[a];
            modes_m_om2_eta.push(m_a * om2 * eta);
            let s_diag = slot_of(a, a);
            a0[s_diag] += C64::new(om2 * m_a, om2 * eta * m_a);
            a2[s_diag] -= m_a;
            for &(jj, cv) in &coupling_nz[a] {
                a0[slot_of(a, ns + jj)] += C64::new(cv, 0.0);
                a2[slot_of(ns + jj, a)] += self.rho * cv;
            }
        }
        for &(i, jj, v) in &self.kf {
            a0[slot_of(ns + i as usize, ns + jj as usize)] += C64::new(v, 0.0);
        }
        for &(i, jj, v) in &self.mf {
            a2[slot_of(ns + i as usize, ns + jj as usize)] -= v;
        }
        let mut wall_terms = Vec::with_capacity(self.walls.len());
        for (b, z) in &self.walls {
            let y1 = j * self.rho * z.inv();
            for &(i, jj, v) in b {
                a1[slot_of(ns + i as usize, ns + jj as usize)] += y1 * v;
            }
            wall_terms.push((0.5 * z.inv().re, b.clone()));
        }

        let sym_lu = faer::sparse::linalg::lu::factorize_symbolic_lu(sym_csc.as_ref(), Default::default())
            .map_err(|e| format!("vibroacoustic symbolic LU failed: {e:?}"))?;

        Ok(HarmonicSweepPlan {
            ns,
            n,
            nn,
            rho: self.rho,
            has_walls: !self.walls.is_empty(),
            sym_csc,
            a0,
            a1,
            a2,
            sym_lu: Arc::new(sym_lu),
            coupling_nz,
            modes_m_om2_eta,
            wall_terms,
        })
    }
}

/// Precomputed invariant CSC sparsity pattern, affine frequency matrices
/// $A(\omega) = A_0 + \omega A_1 + \omega^2 A_2$, and shared symbolic LU ordering for parallel
/// harmonic frequency sweeps of a [`Cavity`].
pub struct HarmonicSweepPlan {
    ns: usize,
    n: usize,
    nn: usize,
    rho: f64,
    has_walls: bool,
    sym_csc: SymbolicSparseColMat<usize>,
    a0: Vec<C64>,
    a1: Vec<C64>,
    a2: Vec<f64>,
    sym_lu: Arc<faer::sparse::linalg::lu::SymbolicLu<usize>>,
    coupling_nz: Vec<Vec<(usize, f64)>>,
    modes_m_om2_eta: Vec<f64>,
    wall_terms: Vec<(f64, Vec<Trip<f64>>)>,
}

fn vibro_sweep_worker_count(n_items: usize, est_bytes_per_worker: usize) -> usize {
    if n_items <= 1 {
        return 1;
    }
    let perf = crate::exec::performance_cores().min(crate::exec::thread_budget()).max(1);
    let budget_mb: usize = std::env::var("OMP_SWEEP_MEM_BUDGET_MB")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(2048);
    let budget_bytes = budget_mb.saturating_mul(1024 * 1024);
    let mem_cap = (budget_bytes / est_bytes_per_worker.max(1)).max(1);
    perf.min(mem_cap).min(n_items).max(1)
}

impl HarmonicSweepPlan {
    #[allow(clippy::too_many_arguments)]
    fn solve_one_freq(
        &self,
        freq_hz: f64,
        f: &[C64],
        unit_src: &[(u32, f64)],
        q_src: f64,
        numeric: &mut faer::sparse::linalg::lu::NumericLu<usize, C64>,
        fac_buf: &mut faer::dyn_stack::MemBuffer,
        sol_buf: &mut faer::dyn_stack::MemBuffer,
        vals: &mut [C64],
        rhs: &mut [C64],
    ) -> Result<HarmonicResponse, String> {
        let w = 2.0 * std::f64::consts::PI * freq_hz;
        if !(w > 0.0) {
            return Err("vibroacoustic response: the angular frequency must be positive".into());
        }
        let w2 = w * w;
        if self.has_walls {
            for (((v, &c0), &c1), &c2) in vals.iter_mut().zip(&self.a0).zip(&self.a1).zip(&self.a2) {
                *v = C64::new(c0.re + w * c1.re + w2 * c2, c0.im + w * c1.im);
            }
        } else {
            for ((v, &c0), &c2) in vals.iter_mut().zip(&self.a0).zip(&self.a2) {
                *v = C64::new(c0.re + w2 * c2, c0.im);
            }
        }

        let mat_ref = SparseColMatRef::new(self.sym_csc.as_ref(), vals);
        self.sym_lu
            .factorize_numeric_lu::<C64>(
                numeric,
                mat_ref,
                faer::Par::Seq,
                faer::dyn_stack::MemStack::new(fac_buf),
                Default::default(),
            )
            .map_err(|e| format!("vibroacoustic numeric LU failed at {freq_hz} Hz: {e:?}"))?;

        rhs[..self.ns].copy_from_slice(f);
        rhs[self.ns..].fill(C64::new(0.0, 0.0));
        let src_scale = w * self.rho * q_src;
        for &(d, v) in unit_src {
            rhs[self.ns + d as usize] += C64::new(0.0, src_scale * v);
        }

        faer::sparse::linalg::lu::LuRef::new_unchecked(&self.sym_lu, numeric).solve_in_place_with_conj(
            faer::Conj::No,
            MatMut::from_column_major_slice_mut(rhs, self.nn, 1),
            faer::Par::Seq,
            faer::dyn_stack::MemStack::new(sol_buf),
        );

        let q = rhs[..self.ns].to_vec();
        let p = rhs[self.ns..].to_vec();
        let j = C64::new(0.0, 1.0);
        let mut p_in = 0.0;
        let mut p_struct = 0.0;
        let mut p_fluid = 0.0;
        for a in 0..self.ns {
            let va = j * w * q[a];
            let va_conj = va.conj();
            p_in += (f[a] * va_conj).re;
            p_struct += w * self.modes_m_om2_eta[a] * q[a].norm_sqr();
            let cp: C64 = self.coupling_nz[a].iter().map(|&(jj, c)| p[jj] * c).sum();
            p_fluid += (cp * va_conj).re;
        }
        p_in *= 0.5;
        p_struct *= 0.5;
        p_fluid *= 0.5;

        let mut p_wall = 0.0;
        for (half_re_adm, b) in &self.wall_terms {
            let s: C64 = b.iter().map(|&(i, jj, bv)| p[i as usize].conj() * p[jj as usize] * bv).sum();
            p_wall += half_re_adm * s.re;
        }
        let mut pg = C64::new(0.0, 0.0);
        for &(d, v) in unit_src {
            pg += p[d as usize].conj() * C64::new(0.0, src_scale * v);
        }
        let p_src = pg.im / (2.0 * w * self.rho);

        Ok(HarmonicResponse {
            q,
            p,
            power_in: p_in,
            power_structure: p_struct,
            power_to_fluid: p_fluid,
            power_walls: p_wall,
            power_sources: p_src,
        })
    }

    /// Sweeps `freqs` [Hz] in parallel across bounded Rayon workers (strictly `Par::Seq` inside
    /// each worker, reusing per-worker `NumericLu` and scratch buffers) and applies `extract` to
    /// each frequency response immediately so full cavity pressure vectors are not retained across
    /// all frequencies. Returns outputs in exact deterministic `0..freqs.len()` order.
    pub fn solve_sweep_map<R, F>(
        &self,
        freqs: &[f64],
        f: &[C64],
        unit_src: &[(u32, f64)],
        q_src: f64,
        cancel: &AtomicBool,
        extract: F,
    ) -> Result<Vec<R>, String>
    where
        R: Send,
        F: Fn(usize, f64, &HarmonicResponse) -> R + Sync,
    {
        if f.len() != self.ns {
            return Err(format!("vibroacoustic response: {} modal forces for {} modes", f.len(), self.ns));
        }
        if unit_src.iter().any(|&(d, _)| d as usize >= self.n) {
            return Err("vibroacoustic response: source DOF out of range".into());
        }
        if freqs.is_empty() {
            return Ok(Vec::new());
        }

        let nnz = self.a0.len();
        let make_worker_bufs = || -> Result<
            (
                faer::sparse::linalg::lu::NumericLu<usize, C64>,
                faer::dyn_stack::MemBuffer,
                faer::dyn_stack::MemBuffer,
                Vec<C64>,
                Vec<C64>,
            ),
            String,
        > {
            let fac_req = self.sym_lu.factorize_numeric_lu_scratch::<C64>(faer::Par::Seq, Default::default());
            let sol_req = self.sym_lu.solve_in_place_scratch::<C64>(1, faer::Par::Seq);
            let fac_buf = faer::dyn_stack::MemBuffer::try_new(fac_req)
                .map_err(|_| "vibroacoustic LU scratch allocation failed".to_string())?;
            let sol_buf = faer::dyn_stack::MemBuffer::try_new(sol_req)
                .map_err(|_| "vibroacoustic solve scratch allocation failed".to_string())?;
            Ok((
                faer::sparse::linalg::lu::NumericLu::new(),
                fac_buf,
                sol_buf,
                vec![C64::new(0.0, 0.0); nnz],
                vec![C64::new(0.0, 0.0); self.nn],
            ))
        };

        let est_worker_bytes = (nnz.saturating_mul(256) + self.nn.saturating_mul(256)).max(64 * 1024);
        let n_workers = vibro_sweep_worker_count(freqs.len(), est_worker_bytes);
        if n_workers <= 1 {
            let (mut numeric, mut fac_buf, mut sol_buf, mut vals, mut rhs) = make_worker_bufs()?;
            let mut out = Vec::with_capacity(freqs.len());
            for (idx, &freq) in freqs.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(crate::run::STOPPED.into());
                }
                let resp = self.solve_one_freq(
                    freq,
                    f,
                    unit_src,
                    q_src,
                    &mut numeric,
                    &mut fac_buf,
                    &mut sol_buf,
                    &mut vals,
                    &mut rhs,
                )?;
                out.push(extract(idx, freq, &resp));
            }
            return Ok(out);
        }

        crate::exec::run_with_threads(n_workers, || {
            freqs
                .par_iter()
                .enumerate()
                .map_init(make_worker_bufs, |bufs_res, (idx, &freq)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(crate::run::STOPPED.into());
                    }
                    let (numeric, fac_buf, sol_buf, vals, rhs) = bufs_res.as_mut().map_err(|e| e.clone())?;
                    crate::exec::with_thread_budget(Some(1), || {
                        let resp =
                            self.solve_one_freq(freq, f, unit_src, q_src, numeric, fac_buf, sol_buf, vals, rhs)?;
                        Ok(extract(idx, freq, &resp))
                    })
                })
                .collect()
        })
    }

    /// Convenience wrapper over [`Self::solve_sweep_map`] returning all [`HarmonicResponse`] structs
    /// in deterministic frequency order.
    pub fn solve_sweep(
        &self,
        freqs: &[f64],
        f: &[C64],
        unit_src: &[(u32, f64)],
        q_src: f64,
        cancel: &AtomicBool,
    ) -> Result<Vec<HarmonicResponse>, String> {
        self.solve_sweep_map(freqs, f, unit_src, q_src, cancel, |_, _, r| r.clone())
    }
}

/// Coupled modes of [`Cavity::coupled_modes`].
#[derive(Clone, Debug)]
pub struct CoupledModes {
    /// ω² [1/s²], ascending
    pub omega2: Vec<f64>,
    /// structural modal coordinates of every coupled mode
    pub q: Vec<Vec<f64>>,
    /// share of the generalized mass (kinetic energy) in the structure, 0..1
    pub structural_fraction: Vec<f64>,
    /// rigid-wall cavity eigenvalues Ω² used [1/s²]
    pub cavity_omega2: Vec<f64>,
}

impl CoupledModes {
    /// Natural frequencies [Hz].
    pub fn frequencies_hz(&self) -> Vec<f64> {
        self.omega2.iter().map(|l| l.max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect()
    }
}

/// Monolithic harmonic response of [`Cavity::harmonic_response`] (peak amplitudes) and its power balance [W]:
/// `power_in = power_structure + power_to_fluid`, `power_walls = power_to_fluid + power_sources`.
#[derive(Clone, Debug)]
pub struct HarmonicResponse {
    /// structural modal coordinates
    pub q: Vec<C64>,
    /// cavity pressure at the DOFs [Pa]
    pub p: Vec<C64>,
    /// time-averaged power of the modal forces `½ Re Σ F_n v_n*`
    pub power_in: f64,
    /// structural (hysteretic) dissipation
    pub power_structure: f64,
    /// power through the wetted surface into the fluid `½ Re ∫ p v_n*`
    pub power_to_fluid: f64,
    /// power absorbed by the impedance walls `½ Re(1/Z) ∫ |p|²`
    pub power_walls: f64,
    /// power of the acoustic sources `Im(pᴴ g)/(2ωρ)` (monopoles: `½ Re(p(x_s) Q*)`)
    pub power_sources: f64,
}

/// Shape-function values `N_j(x)` of the Lagrange space at a point of the mesh, as (DOF, value) pairs: the
/// load vector of a unit point source. `None` outside the mesh.
pub fn point_source(mesh: &SimplexMesh, space: &Space, x: [f64; 3]) -> Option<Vec<(u32, f64)>> {
    let (c, xi) = locate(mesh, x)?;
    let (nb, _) = lagrange_ref(mesh.dim, space.kind.order(), xi);
    let dofs = space.cell_dofs(c);
    Some((0..space.nloc).map(|k| (dofs[k], nb[k])).collect())
}

/// Complex field value at a point (real and imaginary parts interpolated separately); `None` outside the mesh.
pub fn point_value_c(mesh: &SimplexMesh, space: &Space, u: &[C64], x: [f64; 3]) -> Option<C64> {
    let w = point_source(mesh, space, x)?;
    Some(w.iter().map(|&(d, v)| u[d as usize] * v).sum::<C64>())
}

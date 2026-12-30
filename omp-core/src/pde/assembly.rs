//! Assembly and solution of scalar coefficient-form PDEs ([`ScalarPde`]) with Lagrange P1 / P2
//! elements on triangles (Tri3 / Tri6) and tetrahedra (Tet4 / Tet10), isoparametric on curved
//! meshes: stationary (elliptic, Helmholtz, convection–diffusion), eigenvalue and transient (BDF2)
//! problems, forward sensitivities with `Dual64` coefficients, and post-processing (errors, point
//! values, gradients, conservative boundary fluxes).
//!
//! Element integrals use the reference-cell rules of [`super::quad`] of degree 2p + 1 (affine) or
//! 2p + 3 (curved), p the element order; boundary integrals use the facet rules mapped into the cell
//! (surface element |J t| for edges, |J e₁ × J e₂| for faces).
//!
//! Dirichlet conditions are imposed by elimination (interpolation at the boundary nodes, lifting of
//! the right-hand side), so the reduced matrices of symmetric problems stay symmetric and the
//! sparse Cholesky factorization applies.

use super::amg::{Amg, AmgOptions};
use super::direct::{Csr, DirectSolver, Reduction};
use super::eigen::{EigenResult, sym_eigs};
use super::gpu::{self, Device, GpuKrylov};
use super::krylov::{Preconditioner, SolverOptions, bicgstab, cg, gmres};
use super::mesh::SimplexMesh;
use super::precond::Jacobi;
use super::quad::{self, QuadRule};
use super::rsamg::RsOptions;
use super::space::{Space, lagrange_ref};
use super::sparse::CsrMatrix;
use super::weakform::{At, Bc, FeScalar, ScalarPde};
use crate::opt::ad::Dual64;
use rayon::prelude::*;

/// Sparse matrix entry (row, column, value); duplicates are summed.
pub type Trip<T> = (u32, u32, T);

/// Assembled scalar problem. Volume and boundary parts are kept apart for the flux recovery.
#[derive(Clone, Debug)]
pub struct ScalarSystem<T: FeScalar> {
    pub n: usize,
    /// volume operator: diffusion, convection, absorption
    pub k: Vec<Trip<T>>,
    /// Robin boundary operator ∫ q u v
    pub kb: Vec<Trip<T>>,
    /// mass matrix ∫ d_a u v (empty unless requested)
    pub m: Vec<Trip<T>>,
    /// volume load ∫ f v
    pub f: Vec<T>,
    /// boundary load ∫ g v (Neumann) + ∫ q u_∞ v (Robin)
    pub fb: Vec<T>,
    /// Dirichlet DOFs
    pub fixed: Vec<bool>,
    /// Dirichlet values (meaningful on fixed DOFs)
    pub u_fixed: Vec<T>,
    /// whether K is symmetric (no convection)
    pub symmetric: bool,
}

#[derive(Default)]
struct Local<T: FeScalar> {
    k: Vec<Trip<T>>,
    m: Vec<Trip<T>>,
    f: Vec<(u32, T)>,
}

fn check_lagrange(space: &Space) -> Result<(), String> {
    if space.kind.is_lagrange() {
        Ok(())
    } else {
        Err(format!("scalar PDE assembly needs a Lagrange space (got {})", space.kind.name()))
    }
}

/// Quadrature rule for cell integrals of a space of order `order`.
pub fn cell_rule(mesh: &SimplexMesh, order: usize) -> QuadRule {
    quad::simplex(mesh.dim, 2 * order + 1 + if mesh.curved { 2 } else { 0 })
}

/// Reference point of a facet quadrature point: facet parameter (s[, t]) of local facet k.
pub(crate) fn facet_ref_point(mesh: &SimplexMesh, k: usize, s: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let rv = mesh.ref_vertices();
    let lv = mesh.facet_local(k);
    let v0 = rv[lv[0]];
    let e1 = [rv[lv[1]][0] - v0[0], rv[lv[1]][1] - v0[1], rv[lv[1]][2] - v0[2]];
    let e2 = if lv.len() > 2 { [rv[lv[2]][0] - v0[0], rv[lv[2]][1] - v0[1], rv[lv[2]][2] - v0[2]] } else { [0.0; 3] };
    let xi =
        [v0[0] + s[0] * e1[0] + s[1] * e2[0], v0[1] + s[0] * e1[1] + s[1] * e2[1], v0[2] + s[0] * e1[2] + s[1] * e2[2]];
    (xi, e1, e2)
}

/// Surface element of a facet at a mapped quadrature point (length or area per unit reference measure).
pub(crate) fn facet_jacobian(mesh: &SimplexMesh, map: &super::mesh::CellMap, e1: [f64; 3], e2: [f64; 3]) -> f64 {
    let a = map.push(e1);
    if mesh.dim == 2 {
        (a[0] * a[0] + a[1] * a[1]).sqrt()
    } else {
        let b = map.push(e2);
        let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    }
}

/// Facet quadrature rule (segment or triangle) of degree `deg`.
pub fn facet_rule(mesh: &SimplexMesh, deg: usize) -> QuadRule {
    quad::simplex(mesh.dim - 1, deg)
}

/// Position of local Lagrange DOF k of cell c.
pub fn local_dof_point(mesh: &SimplexMesh, c: usize, k: usize) -> [f64; 3] {
    let nv = mesh.nv();
    if k < nv { mesh.nodes[mesh.cells[c][k] as usize] } else { mesh.edge_mid[mesh.cell_edges[c][k - nv] as usize] }
}

/// Assembles a scalar coefficient-form PDE at time `t`; `mass`: also the d_a mass matrix
/// (transient and eigenvalue problems).
pub fn assemble_scalar<T: FeScalar>(
    mesh: &SimplexMesh,
    space: &Space,
    pde: &ScalarPde<T>,
    t: f64,
    mass: bool,
) -> Result<ScalarSystem<T>, String> {
    check_lagrange(space)?;
    if space.dim != mesh.dim {
        return Err("the space belongs to a mesh of another dimension".into());
    }
    let order = space.kind.order();
    let rule = cell_rule(mesh, order);
    let nl = space.nloc;
    let dim = mesh.dim;
    let skip_a = pde.a.is_zero();
    let skip_f = pde.f.is_zero();
    let locals: Vec<Result<Local<T>, String>> = (0..mesh.n_cells())
        .into_par_iter()
        .fold(
            || Ok(Local::<T>::default()),
            |acc: Result<Local<T>, String>, c: usize| -> Result<Local<T>, String> {
                let mut acc = acc?;
                let zero = T::from(0.0);
                let mut ke = [[zero; 10]; 10];
                let mut me = [[zero; 10]; 10];
                let mut fe = [zero; 10];
                for (xi, &wq) in rule.pts.iter().zip(&rule.w) {
                    let map = mesh.map(c, *xi);
                    if !(map.det > 0.0) {
                        return Err(format!("cell {c} is inverted or degenerate (det J = {:e})", map.det));
                    }
                    let (nb, dnb) = lagrange_ref(dim, order, *xi);
                    let mut g = [[0.0; 3]; 10];
                    for k in 0..nl {
                        g[k] = map.grad(dnb[k]);
                    }
                    let at = At { x: map.x, region: mesh.region[c], t };
                    let w = T::from(wq * map.det);
                    let cc = pde.c.at(&at) * w;
                    let aa = if skip_a { zero } else { pde.a.at(&at) * w };
                    let beta: Option<[T; 3]> = pde
                        .beta
                        .as_ref()
                        .map(|b| [b[0].at(&at) * w, b[1].at(&at) * w, if dim == 3 { b[2].at(&at) * w } else { zero }]);
                    if !skip_f {
                        let ff = pde.f.at(&at) * w;
                        for i in 0..nl {
                            fe[i] += ff * T::from(nb[i]);
                        }
                    }
                    let dd = if mass { pde.da.at(&at) * w } else { zero };
                    for i in 0..nl {
                        for j in 0..nl {
                            let gg = g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2];
                            let nn = nb[i] * nb[j];
                            let mut v = cc * T::from(gg);
                            if !skip_a {
                                v += aa * T::from(nn);
                            }
                            if let Some(b) = beta {
                                v += (b[0] * T::from(g[j][0]) + b[1] * T::from(g[j][1]) + b[2] * T::from(g[j][2]))
                                    * T::from(nb[i]);
                            }
                            ke[i][j] += v;
                            if mass {
                                me[i][j] += dd * T::from(nn);
                            }
                        }
                    }
                }
                let dofs = space.cell_dofs(c);
                for i in 0..nl {
                    for j in 0..nl {
                        acc.k.push((dofs[i], dofs[j], ke[i][j]));
                        if mass {
                            acc.m.push((dofs[i], dofs[j], me[i][j]));
                        }
                    }
                    if !skip_f {
                        acc.f.push((dofs[i], fe[i]));
                    }
                }
                Ok(acc)
            },
        )
        .collect();
    let n = space.ndof;
    let zero = T::from(0.0);
    let mut sys = ScalarSystem {
        n,
        k: Vec::with_capacity(mesh.n_cells() * nl * nl),
        kb: Vec::new(),
        m: Vec::new(),
        f: vec![zero; n],
        fb: vec![zero; n],
        fixed: vec![false; n],
        u_fixed: vec![zero; n],
        symmetric: pde.symmetric(),
    };
    for l in locals {
        let l = l?;
        sys.k.extend(l.k);
        sys.m.extend(l.m);
        for (i, v) in l.f {
            sys.f[i as usize] += v;
        }
    }
    // boundary conditions
    let frule = facet_rule(mesh, 2 * order + 2);
    for b in &mesh.bnd {
        let Some(bc) = pde.bc(b.tag) else { continue };
        let c = b.cell as usize;
        let k = b.local as usize;
        let fl = space.facet_local_dofs(mesh, k);
        let dofs = space.cell_dofs(c);
        let region = mesh.region[c];
        match bc {
            Bc::Dirichlet(r) => {
                for &l in &fl {
                    let d = dofs[l] as usize;
                    if !sys.fixed[d] {
                        sys.fixed[d] = true;
                        sys.u_fixed[d] = r.at(&At { x: local_dof_point(mesh, c, l), region, t });
                    }
                }
            }
            Bc::Neumann(gc) => {
                for (s, &wq) in frule.pts.iter().zip(&frule.w) {
                    let (xi, e1, e2) = facet_ref_point(mesh, k, *s);
                    let map = mesh.map(c, xi);
                    let ds = wq * facet_jacobian(mesh, &map, e1, e2);
                    let (nb, _) = lagrange_ref(dim, order, xi);
                    let gv = gc.at(&At { x: map.x, region, t }) * T::from(ds);
                    for &l in &fl {
                        sys.fb[dofs[l] as usize] += gv * T::from(nb[l]);
                    }
                }
            }
            Bc::Robin { q, u_inf } => {
                for (s, &wq) in frule.pts.iter().zip(&frule.w) {
                    let (xi, e1, e2) = facet_ref_point(mesh, k, *s);
                    let map = mesh.map(c, xi);
                    let ds = wq * facet_jacobian(mesh, &map, e1, e2);
                    let (nb, _) = lagrange_ref(dim, order, xi);
                    let at = At { x: map.x, region, t };
                    let qv = q.at(&at) * T::from(ds);
                    let rv = qv * u_inf.at(&at);
                    for &i in &fl {
                        sys.fb[dofs[i] as usize] += rv * T::from(nb[i]);
                        for &j in &fl {
                            sys.kb.push((dofs[i], dofs[j], qv * T::from(nb[i] * nb[j])));
                        }
                    }
                }
            }
        }
    }
    Ok(sys)
}

fn values(t: &[Trip<f64>]) -> Vec<Trip<f64>> {
    t.to_vec()
}

/// a·A + b·B as one triplet list.
pub fn combine(a: &[Trip<f64>], sa: f64, b: &[Trip<f64>], sb: f64) -> Vec<Trip<f64>> {
    a.iter().map(|&(i, j, v)| (i, j, sa * v)).chain(b.iter().map(|&(i, j, v)| (i, j, sb * v))).collect()
}

// ------------------------------------------------------------------------------ linear solvers

/// Linear solver of the reduced (free-DOF) systems of [`ScalarSystem::solve_with`] and
/// [`transient_bdf2_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarSolver {
    /// Sparse Cholesky (symmetric) or LU (faer, or the native Accelerate / oneMKL backend).
    Direct,
    /// CG (symmetric operator) or GMRES(50) (nonsymmetric) preconditioned by one AMG V-cycle:
    /// classical Ruge–Stüben coarsening (`rs = true`, see [`super::rsamg`]) or smoothed
    /// aggregation; stops at ‖b − A x‖ ≤ rtol ‖b‖. For symmetric positive definite operators
    /// (diffusion, BDF2 steps of the heat equation); indefinite Helmholtz problems need `Direct`.
    Amg { rs: bool, rtol: f64 },
    /// Jacobi-preconditioned CG (symmetric) or BiCGStab (nonsymmetric) on the GPU when an adapter exists and
    /// the matrix has at least about 4·10⁵ stored entries ([`super::gpu`], `Device::Auto`), on the CPU
    /// otherwise (also after a GPU breakdown, from the GPU iterate). Needs about √cond iterations: AMG is
    /// usually faster for Poisson-type problems.
    Jacobi { rtol: f64 },
}

impl ScalarSolver {
    /// CG + classical Ruge–Stüben AMG, rtol 1e-10.
    pub const fn rs_amg() -> Self {
        ScalarSolver::Amg { rs: true, rtol: 1e-10 }
    }
    /// CG + smoothed-aggregation AMG, rtol 1e-10.
    pub const fn sa_amg() -> Self {
        ScalarSolver::Amg { rs: false, rtol: 1e-10 }
    }
    /// Jacobi-CG / BiCGStab with the GPU used when worthwhile, rtol 1e-10.
    pub const fn jacobi_gpu_auto() -> Self {
        ScalarSolver::Jacobi { rtol: 1e-10 }
    }
    pub fn is_iterative(&self) -> bool {
        matches!(self, ScalarSolver::Amg { .. } | ScalarSolver::Jacobi { .. })
    }
}

/// A reduced operator ready for (repeated) solves: a sparse factorization, or a Krylov method with
/// its AMG hierarchy (set up once, reused for every right-hand side).
pub struct PreparedSolver {
    kind: Prepared,
}

enum Prepared {
    Direct(DirectSolver),
    Krylov { a: CsrMatrix<f64>, p: Box<dyn Preconditioner<f64>>, symmetric: bool, opts: SolverOptions, gpu: bool },
}

impl PreparedSolver {
    /// Factorizes (`Direct`) or builds the AMG hierarchy of the n × n matrix given by `t`.
    pub fn new(n: usize, t: &[Trip<f64>], symmetric: bool, solver: ScalarSolver) -> Result<Self, String> {
        match solver {
            ScalarSolver::Direct => Ok(Self { kind: Prepared::Direct(DirectSolver::factor(n, t, symmetric)?) }),
            ScalarSolver::Amg { rs, rtol } => {
                let trips: Vec<(usize, usize, f64)> = t.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect();
                let a: CsrMatrix<f64> = CsrMatrix::from_triplets(n, n, &trips)?;
                let o: AmgOptions =
                    if rs { AmgOptions::ruge_stuben(RsOptions::default()) } else { AmgOptions::default() };
                let p: Amg<f64> = Amg::new(&a, &o)?;
                let opts = SolverOptions {
                    rtol,
                    atol: 0.0,
                    max_iter: if symmetric { 500 } else { 2000 },
                    restart: 50,
                    history: false,
                };
                Ok(Self { kind: Prepared::Krylov { a, p: Box::new(p), symmetric, opts, gpu: false } })
            }
            ScalarSolver::Jacobi { rtol } => {
                let trips: Vec<(usize, usize, f64)> = t.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect();
                let a: CsrMatrix<f64> = CsrMatrix::from_triplets(n, n, &trips)?;
                let p: Jacobi<f64> = Jacobi::new(&a)?;
                let opts = SolverOptions {
                    rtol,
                    atol: 0.0,
                    max_iter: (20 * n).clamp(1000, 200_000),
                    restart: 50,
                    history: false,
                };
                Ok(Self { kind: Prepared::Krylov { a, p: Box::new(p), symmetric, opts, gpu: true } })
            }
        }
    }

    /// Short description for logs ("faer llt", "cg + rs-amg(4 levels)", ...).
    pub fn label(&self) -> String {
        match &self.kind {
            Prepared::Direct(d) => d.backend_label().to_string(),
            Prepared::Krylov { p, symmetric, gpu, .. } => {
                let m = match (*symmetric, *gpu) {
                    (true, _) => "cg",
                    (false, true) => "bicgstab",
                    (false, false) => "gmres(50)",
                };
                format!("{m} + {}{}", p.name(), if *gpu { " (GPU when worthwhile)" } else { "" })
            }
        }
    }

    /// Solves A x = b; `x0` is the initial guess of the iterative methods (ignored by `Direct`).
    /// Returns x and the iteration count (0 for `Direct`). Non-convergence is an error.
    pub fn solve(&self, b: &[f64], x0: Option<&[f64]>) -> Result<(Vec<f64>, usize), String> {
        match &self.kind {
            Prepared::Direct(d) => Ok((d.solve(b), 0)),
            Prepared::Krylov { a, p, symmetric, opts, gpu } => {
                let mut x: Vec<f64> = match x0 {
                    Some(g) if g.len() == b.len() => g.to_vec(),
                    _ => vec![0.0; b.len()],
                };
                if b.is_empty() {
                    return Ok((x, 0));
                }
                if *gpu {
                    let kind = if *symmetric { GpuKrylov::Cg } else { GpuKrylov::BiCgStab };
                    if let Some(st) = gpu::try_solve(a, b, &mut x, kind, true, opts, Device::Auto)
                        && st.converged
                    {
                        return Ok((x, st.iterations));
                    }
                }
                let st = match (*symmetric, *gpu) {
                    (true, _) => cg(a, b, &mut x, p.as_ref(), opts),
                    (false, true) => bicgstab(a, b, &mut x, p.as_ref(), opts),
                    (false, false) => gmres(a, b, &mut x, p.as_ref(), opts),
                };
                if !st.converged {
                    return Err(format!(
                        "{} did not converge ({:?} after {} iterations, relative residual {:.2e}): choose the direct solver",
                        self.label(),
                        st.reason,
                        st.iterations,
                        st.relative_residual
                    ));
                }
                Ok((x, st.iterations))
            }
        }
    }
}

impl ScalarSystem<f64> {
    /// Full operator K + K_Robin.
    pub fn full_k(&self) -> Vec<Trip<f64>> {
        combine(&self.k, 1.0, &self.kb, 1.0)
    }
    /// Full load F + F_boundary.
    pub fn full_f(&self) -> Vec<f64> {
        self.f.iter().zip(&self.fb).map(|(a, b)| a + b).collect()
    }

    /// Solves the stationary problem K u = F with the Dirichlet values (sparse direct).
    pub fn solve(&self) -> Result<Vec<f64>, String> {
        self.solve_with(ScalarSolver::Direct).map(|r| r.0)
    }

    /// Solves the stationary problem K u = F with the Dirichlet values and the given linear solver.
    /// Returns u, the iteration count (0 for `Direct`) and the solver label.
    pub fn solve_with(&self, solver: ScalarSolver) -> Result<(Vec<f64>, usize, String), String> {
        let red = Reduction::new(&self.fixed);
        let kf = self.full_k();
        let mut u: Vec<f64> = (0..self.n).map(|i| if self.fixed[i] { self.u_fixed[i] } else { 0.0 }).collect();
        let a = red.restrict(&kf);
        let rhs = red.lifted_rhs(&kf, &self.full_f(), &u);
        let s = PreparedSolver::new(red.n_free(), &a, self.symmetric, solver)?;
        let (x, its) = s.solve(&rhs, None)?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(
                "the linear system is singular (a pure-Neumann problem needs a Dirichlet or Robin boundary, or a ≠ 0)"
                    .into(),
            );
        }
        red.scatter(&x, &mut u);
        Ok((u, its, s.label()))
    }

    /// Residual K_vol u − F_vol (+ M u̇): at boundary DOFs the discrete inward boundary flux.
    pub fn volume_residual(&self, u: &[f64], udot: Option<&[f64]>) -> Vec<f64> {
        let k = Csr::from_triplets(self.n, &values(&self.k));
        let mut r = k.mul(u);
        for (ri, fi) in r.iter_mut().zip(&self.f) {
            *ri -= fi;
        }
        if let Some(ud) = udot
            && !self.m.is_empty()
        {
            let m = Csr::from_triplets(self.n, &self.m);
            for (ri, mi) in r.iter_mut().zip(m.mul(ud)) {
                *ri += mi;
            }
        }
        r
    }
}

/// Stationary solve and forward sensitivities: K(p) u = F(p) with coefficients carrying N
/// derivative lanes. Returns u and du/dp_l for every lane (one factorization; every lane costs one
/// back substitution): K du = dF − dK u, du = dr on Dirichlet DOFs.
pub fn solve_with_sensitivity<const N: usize>(
    sys: &ScalarSystem<Dual64<N>>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = sys.n;
    let all_k: Vec<Trip<Dual64<N>>> = sys.k.iter().chain(&sys.kb).copied().collect();
    let k0: Vec<Trip<f64>> = all_k.iter().map(|&(i, j, v)| (i, j, v.val)).collect();
    let f_full: Vec<Dual64<N>> = sys.f.iter().zip(&sys.fb).map(|(a, b)| *a + *b).collect();
    let red = Reduction::new(&sys.fixed);
    let mut u: Vec<f64> = (0..n).map(|i| if sys.fixed[i] { sys.u_fixed[i].val } else { 0.0 }).collect();
    let solver = DirectSolver::factor(red.n_free(), &red.restrict(&k0), sys.symmetric)?;
    let f0: Vec<f64> = f_full.iter().map(|v| v.val).collect();
    let x = solver.solve(&red.lifted_rhs(&k0, &f0, &u));
    red.scatter(&x, &mut u);
    let mut du_all = Vec::with_capacity(N);
    for l in 0..N {
        let dk: Vec<Trip<f64>> = all_k.iter().map(|&(i, j, v)| (i, j, v.grad[l])).collect();
        let dku = Csr::from_triplets(n, &dk).mul(&u);
        let rhs: Vec<f64> = f_full.iter().zip(&dku).map(|(f, d)| f.grad[l] - d).collect();
        let mut du: Vec<f64> = (0..n).map(|i| if sys.fixed[i] { sys.u_fixed[i].grad[l] } else { 0.0 }).collect();
        let x = solver.solve(&red.lifted_rhs(&k0, &rhs, &du));
        red.scatter(&x, &mut du);
        du_all.push(du);
    }
    Ok((u, du_all))
}

/// Eigenpairs −∇·(c∇u) + a u = λ d_a u nearest `sigma` (homogeneous Dirichlet on the fixed DOFs,
/// Robin terms included, Neumann loads ignored). `sys` must hold the mass matrix. Vectors are full
/// length (zero on Dirichlet DOFs) and M-orthonormal.
pub fn scalar_eigen(sys: &ScalarSystem<f64>, nev: usize, sigma: f64, tol: f64) -> Result<EigenResult, String> {
    if !sys.symmetric {
        return Err("eigenvalue problems need a symmetric operator (no convection β)".into());
    }
    if sys.m.is_empty() {
        return Err("eigenvalue problems need the mass matrix (assemble with mass = true)".into());
    }
    let red = Reduction::new(&sys.fixed);
    let k = red.restrict(&sys.full_k());
    let m = red.restrict(&sys.m);
    let mut r = sym_eigs(red.n_free(), &k, &m, nev, sigma, None, tol, 500)?;
    for v in r.vectors.iter_mut() {
        let mut full = vec![0.0; sys.n];
        red.scatter(v, &mut full);
        *v = full;
    }
    Ok(r)
}

/// Transient solution of d_a u̇ − ∇·(c∇u) + β·∇u + a u = f by BDF2 (first step backward Euler):
/// (3/2 M/Δt + K) uⁿ⁺¹ = Fⁿ⁺¹ + M (2uⁿ − ½uⁿ⁻¹)/Δt. Second order, L-stable (Hairer & Wanner 1996,
/// "Solving ODEs II", §V.1). `operator_constant`: K and M do not change with time (one factorization),
/// otherwise the system is reassembled and refactorized every step (loads and Dirichlet values are
/// always re-evaluated). `out(t, u)` is called after every step; returning false stops the run.
/// Sparse direct solves; [`transient_bdf2_with`] takes the linear solver.
pub fn transient_bdf2(
    mesh: &SimplexMesh,
    space: &Space,
    pde: &ScalarPde<f64>,
    u0: &[f64],
    t0: f64,
    t_end: f64,
    dt: f64,
    operator_constant: bool,
    out: &mut dyn FnMut(f64, &[f64]) -> bool,
) -> Result<Vec<f64>, String> {
    transient_bdf2_with(mesh, space, pde, u0, t0, t_end, dt, operator_constant, ScalarSolver::Direct, out).map(|r| r.0)
}

/// [`transient_bdf2`] with the linear solver of the steps. The iterative solvers start every step
/// from the previous solution and keep the AMG hierarchy while the operator is constant. Returns
/// the final u and the total number of Krylov iterations.
pub fn transient_bdf2_with(
    mesh: &SimplexMesh,
    space: &Space,
    pde: &ScalarPde<f64>,
    u0: &[f64],
    t0: f64,
    t_end: f64,
    dt: f64,
    operator_constant: bool,
    solver: ScalarSolver,
    out: &mut dyn FnMut(f64, &[f64]) -> bool,
) -> Result<(Vec<f64>, usize), String> {
    if !(dt > 0.0) || !(t_end > t0) {
        return Err(format!("transient: needs t_end > t0 and dt > 0 (t0 = {t0}, t_end = {t_end}, dt = {dt})"));
    }
    let nsteps = ((t_end - t0) / dt - 1e-9).ceil().max(1.0) as usize;
    let h = (t_end - t0) / nsteps as f64;
    let mut sys = assemble_scalar(mesh, space, pde, t0 + h, true)?;
    let red = Reduction::new(&sys.fixed);
    let mut u_prev: Vec<f64> = u0.to_vec();
    let mut u: Vec<f64> = u0.to_vec();
    let mut cached: Option<(f64, PreparedSolver, Vec<Trip<f64>>)> = None;
    let mut iterations = 0usize;
    for step in 1..=nsteps {
        let t = t0 + h * step as f64;
        if step > 1 {
            sys = if operator_constant {
                let mut s = assemble_scalar(
                    mesh,
                    space,
                    &ScalarPde { c: super::weakform::Coef::zero(), ..pde.clone() },
                    t,
                    false,
                )?;
                // only the loads and the Dirichlet values change
                s.k = std::mem::take(&mut sys.k);
                s.kb = std::mem::take(&mut sys.kb);
                s.m = std::mem::take(&mut sys.m);
                s
            } else {
                assemble_scalar(mesh, space, pde, t, true)?
            };
        }
        let (c1, hist): (f64, Vec<f64>) = if step == 1 {
            (1.0 / h, u.iter().map(|x| x / h).collect())
        } else {
            (1.5 / h, u.iter().zip(&u_prev).map(|(a, b)| (2.0 * a - 0.5 * b) / h).collect())
        };
        let refactor = !operator_constant || cached.as_ref().is_none_or(|(c, _, _)| (c - c1).abs() > 1e-14 * c1);
        if refactor {
            let a = combine(&sys.full_k(), 1.0, &sys.m, c1);
            let s = PreparedSolver::new(red.n_free(), &red.restrict(&a), sys.symmetric, solver)?;
            cached = Some((c1, s, a));
        }
        let (_, ps, a) = cached.as_ref().expect("factorization");
        let mh = Csr::from_triplets(sys.n, &sys.m).mul(&hist);
        let rhs: Vec<f64> = sys.full_f().iter().zip(&mh).map(|(f, m)| f + m).collect();
        let mut un: Vec<f64> = (0..sys.n).map(|i| if sys.fixed[i] { sys.u_fixed[i] } else { 0.0 }).collect();
        let guess = red.gather(&u);
        let (x, its) = ps.solve(&red.lifted_rhs(a, &rhs, &un), Some(&guess))?;
        iterations += its;
        red.scatter(&x, &mut un);
        u_prev = std::mem::replace(&mut u, un);
        if !out(t, &u) {
            break;
        }
    }
    Ok((u, iterations))
}

// ------------------------------------------------------------------------------ post-processing

/// Nodal interpolant of a function in a Lagrange space.
pub fn interpolate(mesh: &SimplexMesh, space: &Space, f: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    space.dof_points(mesh).into_iter().map(f).collect()
}

/// Value and gradient of a Lagrange field in cell c at reference point xi (with the cell map).
pub fn eval_in_cell(
    mesh: &SimplexMesh,
    space: &Space,
    u: &[f64],
    c: usize,
    xi: [f64; 3],
) -> (f64, [f64; 3], super::mesh::CellMap) {
    let map = mesh.map(c, xi);
    let (nb, dnb) = lagrange_ref(mesh.dim, space.kind.order(), xi);
    let dofs = space.cell_dofs(c);
    let mut v = 0.0;
    let mut g = [0.0; 3];
    for k in 0..space.nloc {
        let uk = u[dofs[k] as usize];
        v += nb[k] * uk;
        let gk = map.grad(dnb[k]);
        for i in 0..3 {
            g[i] += gk[i] * uk;
        }
    }
    (v, g, map)
}

/// L² error ‖u_h − u‖ and H¹ seminorm error ‖∇u_h − ∇u‖ (when `grad` is given) with a rule of degree `deg`.
pub fn errors(
    mesh: &SimplexMesh,
    space: &Space,
    u: &[f64],
    exact: &dyn Fn([f64; 3]) -> f64,
    grad: Option<&dyn Fn([f64; 3]) -> [f64; 3]>,
    deg: usize,
) -> (f64, f64) {
    let rule = quad::simplex(mesh.dim, deg);
    let (mut e0, mut e1) = (0.0, 0.0);
    for c in 0..mesh.n_cells() {
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let (v, g, map) = eval_in_cell(mesh, space, u, c, *xi);
            let wd = w * map.det.abs();
            e0 += wd * (v - exact(map.x)).powi(2);
            if let Some(gf) = grad {
                let ge = gf(map.x);
                e1 += wd * ((g[0] - ge[0]).powi(2) + (g[1] - ge[1]).powi(2) + (g[2] - ge[2]).powi(2));
            }
        }
    }
    (e0.sqrt(), e1.sqrt())
}

/// ∫ w(x, u_h, ∇u_h) dΩ.
pub fn integrate(mesh: &SimplexMesh, space: &Space, u: &[f64], w: &dyn Fn([f64; 3], f64, [f64; 3]) -> f64) -> f64 {
    let rule = cell_rule(mesh, space.kind.order());
    let mut s = 0.0;
    for c in 0..mesh.n_cells() {
        for (xi, &wq) in rule.pts.iter().zip(&rule.w) {
            let (v, g, map) = eval_in_cell(mesh, space, u, c, *xi);
            s += wq * map.det.abs() * w(map.x, v, g);
        }
    }
    s
}

/// Cell containing point p and its (affine) reference coordinates, if any.
pub fn locate(mesh: &SimplexMesh, p: [f64; 3]) -> Option<(usize, [f64; 3])> {
    let mut best: Option<(usize, [f64; 3], f64)> = None;
    for c in 0..mesh.n_cells() {
        let (g, _) = mesh.bary_grads(c);
        let x0 = mesh.nodes[mesh.cells[c][0] as usize];
        let d = [p[0] - x0[0], p[1] - x0[1], p[2] - x0[2]];
        let mut lam = [0.0; 4];
        for j in 1..mesh.nv() {
            lam[j] = g[j][0] * d[0] + g[j][1] * d[1] + g[j][2] * d[2];
        }
        lam[0] = 1.0 - lam[1..mesh.nv()].iter().sum::<f64>();
        let worst = lam[..mesh.nv()].iter().fold(f64::MAX, |a, &b| a.min(b));
        if worst >= -1e-10 {
            return Some((c, [lam[1], lam[2], if mesh.dim == 3 { lam[3] } else { 0.0 }]));
        }
        if best.as_ref().is_none_or(|b| worst > b.2) {
            best = Some((c, [lam[1], lam[2], if mesh.dim == 3 { lam[3] } else { 0.0 }], worst));
        }
    }
    // points just outside a curved boundary: nearest cell if close
    best.filter(|b| b.2 > -0.05).map(|b| (b.0, b.1))
}

/// Value of a Lagrange field at point p (None outside the mesh).
pub fn point_value(mesh: &SimplexMesh, space: &Space, u: &[f64], p: [f64; 3]) -> Option<f64> {
    locate(mesh, p).map(|(c, xi)| eval_in_cell(mesh, space, u, c, xi).0)
}

/// Gradient of a Lagrange field at every cell centroid.
pub fn cell_gradients(mesh: &SimplexMesh, space: &Space, u: &[f64]) -> Vec<[f64; 3]> {
    let xi = if mesh.dim == 2 { [1.0 / 3.0, 1.0 / 3.0, 0.0] } else { [0.25; 3] };
    (0..mesh.n_cells()).map(|c| eval_in_cell(mesh, space, u, c, xi).1).collect()
}

/// Inward boundary flux ∫ n·(c∇u) per boundary tag, recovered from the residual of the volume
/// equations (Hughes et al. 2000, "The continuous Galerkin method is locally conservative", JCP 163):
/// R = K_vol u − F_vol (+ M u̇) vanishes at interior DOFs and equals the consistent boundary flux at
/// boundary DOFs. At corner DOFs where an active (Dirichlet / Neumann / Robin) boundary meets an
/// adiabatic (zero-flux) boundary, the residual is assigned exclusively to the active facets rather
/// than leaking onto the zero-flux tag; at Dirichlet/Robin-or-Neumann corners the known `fb − K_b u`
/// share goes to the active natural boundary and `R − (fb − K_b u)` to the Dirichlet boundary. The
/// fluxes of all tags still sum identically to Σ R_d = ∫(a u − f + d_a u̇) (discrete conservation).
pub fn boundary_inflow(
    mesh: &SimplexMesh,
    space: &Space,
    sys: &ScalarSystem<f64>,
    u: &[f64],
    udot: Option<&[f64]>,
) -> Vec<f64> {
    let r = sys.volume_residual(u, udot);
    let ntag = mesh.bnd.iter().map(|b| b.tag as usize + 1).max().unwrap_or(0).max(mesh.tag_names.len());

    // Known natural-BC (Neumann/Robin) nodal inflow q_nr = fb - K_b u, and which DOFs carry natural BCs.
    let mut q_nr = sys.fb.clone();
    let mut nr_dof: Vec<bool> = sys.fb.iter().map(|&v| v != 0.0).collect();
    for &(i, j, v) in &sys.kb {
        if v != 0.0 {
            let ii = i as usize;
            q_nr[ii] -= v * u[j as usize];
            nr_dof[ii] = true;
        }
    }

    // Track per-DOF facet incidence and tag ownership so we can classify Dirichlet vs active natural
    // vs zero-flux (adiabatic) boundary tags.
    let mut share_all = vec![0u32; space.ndof];
    let mut dof_tag: Vec<Option<u32>> = vec![None; space.ndof];
    let mut dof_multi_tag = vec![false; space.ndof];
    let mut tag_has_facets = vec![false; ntag];
    let mut tag_all_fixed = vec![true; ntag];
    let mut facet_all_fixed = vec![false; mesh.bnd.len()];

    for (bi, b) in mesh.bnd.iter().enumerate() {
        let tag = b.tag as usize;
        tag_has_facets[tag] = true;
        let dofs = space.cell_dofs(b.cell as usize);
        let mut all_fix = true;
        for l in space.facet_local_dofs(mesh, b.local as usize) {
            let d = dofs[l] as usize;
            share_all[d] += 1;
            if !sys.fixed[d] {
                all_fix = false;
                tag_all_fixed[tag] = false;
            }
            match dof_tag[d] {
                None => dof_tag[d] = Some(b.tag),
                Some(prev) if prev != b.tag => dof_multi_tag[d] = true,
                _ => {}
            }
        }
        facet_all_fixed[bi] = all_fix;
    }

    let tag_is_dirichlet: Vec<bool> =
        (0..ntag).map(|t| tag_has_facets[t] && tag_all_fixed[t]).collect();

    // A non-Dirichlet tag is an active natural (Neumann/Robin) tag if any DOF exclusive to that tag
    // carries a `kb`/`fb` entry (or, if a tiny single-facet tag has no exclusive DOFs, all its DOFs do).
    let mut tag_has_excl_dof = vec![false; ntag];
    let mut tag_has_excl_nr = vec![false; ntag];
    let mut tag_all_nr = vec![true; ntag];
    for b in &mesh.bnd {
        let tag = b.tag as usize;
        let dofs = space.cell_dofs(b.cell as usize);
        for l in space.facet_local_dofs(mesh, b.local as usize) {
            let d = dofs[l] as usize;
            if !dof_multi_tag[d] {
                tag_has_excl_dof[tag] = true;
                if nr_dof[d] {
                    tag_has_excl_nr[tag] = true;
                }
            }
            if !nr_dof[d] {
                tag_all_nr[tag] = false;
            }
        }
    }
    let tag_is_natural: Vec<bool> = (0..ntag)
        .map(|t| {
            tag_has_facets[t]
                && !tag_is_dirichlet[t]
                && if tag_has_excl_dof[t] { tag_has_excl_nr[t] } else { tag_all_nr[t] }
        })
        .collect();

    let mut share_dir = vec![0u32; space.ndof];
    let mut share_nr = vec![0u32; space.ndof];
    for (bi, b) in mesh.bnd.iter().enumerate() {
        let tag = b.tag as usize;
        let is_dir = tag_is_dirichlet[tag] && facet_all_fixed[bi];
        let is_nr = tag_is_natural[tag];
        let dofs = space.cell_dofs(b.cell as usize);
        for l in space.facet_local_dofs(mesh, b.local as usize) {
            let d = dofs[l] as usize;
            if is_dir {
                share_dir[d] += 1;
            } else if is_nr {
                share_nr[d] += 1;
            }
        }
    }

    let mut flux = vec![0.0; ntag];
    for (bi, b) in mesh.bnd.iter().enumerate() {
        let tag = b.tag as usize;
        let is_dir = tag_is_dirichlet[tag] && facet_all_fixed[bi];
        let is_nr = tag_is_natural[tag];
        let dofs = space.cell_dofs(b.cell as usize);
        for l in space.facet_local_dofs(mesh, b.local as usize) {
            let d = dofs[l] as usize;
            let contrib = if sys.fixed[d] {
                let nd = share_dir[d];
                let nn = share_nr[d];
                if nd > 0 && nn > 0 {
                    if is_dir {
                        (r[d] - q_nr[d]) / nd as f64
                    } else if is_nr {
                        q_nr[d] / nn as f64
                    } else {
                        0.0
                    }
                } else if nd > 0 {
                    if is_dir { r[d] / nd as f64 } else { 0.0 }
                } else {
                    r[d] / share_all[d].max(1) as f64
                }
            } else {
                let nn = share_nr[d];
                if nn > 0 {
                    if is_nr { r[d] / nn as f64 } else { 0.0 }
                } else {
                    r[d] / share_all[d].max(1) as f64
                }
            };
            flux[tag] += contrib;
        }
    }
    flux
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::space::SpaceKind;
    use crate::pde::weakform::Coef;

    #[test]
    fn p2_reproduces_quadratic_exactly() {
        // −Δu = −4 with u = x² + y² on the unit square: P2 is exact
        let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 3, 3).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let ex = |x: [f64; 3]| x[0] * x[0] + x[1] * x[1];
        let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::constant(-4.0));
        for tag in 0..4 {
            pde = pde.with_bc(tag, Bc::Dirichlet(Coef::field(move |a: &At| a.x[0] * a.x[0] + a.x[1] * a.x[1])));
        }
        let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
        let u = sys.solve().unwrap();
        let (e0, _) = errors(&m, &sp, &u, &ex, None, 6);
        assert!(e0 < 1e-12, "{e0}");
    }

    #[test]
    fn boundary_inflow_does_not_leak_onto_adiabatic_corners() {
        // 1D steady heat generation -d/dx(10 dT/dx) = 10000 on [0, 1] x [0, 0.4] with T(0) = T(1) = 300 K
        // and insulated (zero-flux) bottom/top walls. Exact inflows: Q_left = Q_right = -2000 W, Q_bottom = Q_top = 0 W.
        let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 0.4, 20, 8).unwrap();
        let sp = Space::new(&m, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(Coef::constant(10.0), Coef::constant(10_000.0))
            .with_bc(0, Bc::Dirichlet(Coef::constant(300.0)))
            .with_bc(1, Bc::Dirichlet(Coef::constant(300.0)));
        let sys = assemble_scalar(&m, &sp, &pde, 0.0, false).unwrap();
        let u = sys.solve().unwrap();
        let fl = boundary_inflow(&m, &sp, &sys, &u, None);
        assert!((fl[0] - (-2000.0)).abs() < 1e-9, "left inflow got {}, expected -2000.0", fl[0]);
        assert!((fl[1] - (-2000.0)).abs() < 1e-9, "right inflow got {}, expected -2000.0", fl[1]);
        assert!(fl[2].abs() < 1e-10, "adiabatic bottom leaked {}", fl[2]);
        assert!(fl[3].abs() < 1e-10, "adiabatic top leaked {}", fl[3]);
    }
}

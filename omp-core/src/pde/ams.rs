//! Auxiliary-space Maxwell solver (AMS): the Hiptmair–Xu preconditioner for H(curl) systems
//!
//! ```text
//!   A = K + β M,    K_ij = ∫ ν curl φ_i · curl φ_j,   M_ij = ∫ σ φ_i · φ_j     (β σ > 0)
//! ```
//!
//! with lowest-order Nédélec (edge) elements ([`super::maxwell::assemble_curl_curl`]), e.g. eddy currents
//! (β σ = iωσ approximated by its magnitude), implicit time steps of Maxwell's equations, or the shifted operator of
//! a curl–curl eigen solve. Point smoothers fail on the large near-null space of the curl (all discrete gradients),
//! so the iteration counts of Gauss–Seidel / Jacobi-PCG grow like 1/h. The auxiliary-space decomposition
//! (Hiptmair & Xu 2007, "Nodal auxiliary space preconditioning in H(curl) and H(div) spaces", *SIAM J. Numer.
//! Anal.* 45:2483–2509; Kolev & Vassilevski 2009, "Parallel auxiliary space AMG for H(curl) problems", *J. Comput.
//! Math.* 27:604–623) of every edge field
//!
//! ```text
//!   u_h = ũ_h + G ψ + Π z,     ψ ∈ P1 (scalar),  z ∈ (P1)^d (vector),  ũ_h high-frequency
//! ```
//!
//! uses
//! * the discrete gradient `G` (edges × vertices, `G[e][head] = +1`, `G[e][tail] = −1`;
//!   [`super::maxwell::discrete_gradient`]): `A_G = Gᵀ A G = β Gᵀ M G` is a weighted P1 Laplacian;
//! * the Nédélec interpolation `Π = [Π_x Π_y (Π_z)]` of nodal P1 vector fields: the DOF of edge `e = (a, b)`
//!   is the circulation `∫_e u·dx = ½ (u_a + u_b)·(x_b − x_a)`, i.e. `Π_d[e][a] = Π_d[e][b] = ½ (x_b − x_a)_d`;
//!   `A_Πd = Π_dᵀ A Π_d` behaves like a vector Laplacian component;
//! * scalar AMG V-cycles for `A_G` and every `A_Πd` (component-wise "AMS cycle 1", Kolev & Vassilevski §3), and
//!   Gauss–Seidel on `A` for the remainder.
//!
//! One application is the symmetric multiplicative cycle "01210": forward Gauss–Seidel on `A`, gradient
//! correction, vector-nodal correction (the components additively from one residual), gradient correction,
//! backward Gauss–Seidel. It is symmetric positive definite for SPD `A`, so it preconditions CG. The numpy
//! prototype (same algorithm, RS-AMG subspace solves) gives PCG iteration counts h-independent: 12 / 13 / 13 / 13 on
//! 2D meshes with 176 … 12160 free edges and 10 / 11 / 12 on 3D Kuhn bricks with 117 … 10836 free edges
//! (β = 1 and β = 0.01), against 88 → 700 (2D) and 39 → 225 (3D) for symmetric Gauss–Seidel PCG.
//!
//! Dirichlet (PEC, `n × E = 0`) edges are eliminated: `A` acts on the free edges, `G` keeps the vertices not
//! touched by a fixed edge (their gradients satisfy the boundary condition exactly), `Π_d` keeps the vertices with
//! a non-zero column in the free rows. `Π_d` (and `G` for β → 0) can have a null space (e.g. a checkerboard
//! vertex field with zero circulation on every edge of a structured mesh), so the auxiliary operators are
//! regularized by `reg · diag` before their AMG setup (Kolev & Vassilevski handle the same singular, consistent
//! auxiliary systems with AMG).

use super::amg::{Amg, AmgOptions};
use super::direct::Reduction;
use super::krylov::{Preconditioner, SolveStats, SolverOptions, cg};
use super::mesh::SimplexMesh;
use super::precond::diagonal_positions;
use super::rsamg::RsOptions;
use super::sparse::{CsrMatrix, axpy};

/// Parameters of [`Ams`].
#[derive(Clone, Debug)]
pub struct AmsOptions {
    /// AMG of the auxiliary (vertex) problems; default: classical Ruge–Stüben, V-cycle, Gauss–Seidel.
    pub amg: AmgOptions,
    /// Gauss–Seidel sweeps on `A` before and after the auxiliary corrections.
    pub sweeps: usize,
    /// Relative diagonal regularization of the auxiliary operators.
    pub reg: f64,
}

impl Default for AmsOptions {
    fn default() -> Self {
        Self { amg: AmgOptions::ruge_stuben(RsOptions::default()), sweeps: 1, reg: 1e-8 }
    }
}

struct Aux {
    /// prolongation from the auxiliary space to the edges (n_e × n_aux) and its transpose
    p: CsrMatrix<f64>,
    pt: CsrMatrix<f64>,
    amg: Amg<f64>,
}

/// Hiptmair–Xu / AMS preconditioner of an SPD edge-element system.
pub struct Ams {
    a: CsrMatrix<f64>,
    diag_pos: Vec<usize>,
    inv_diag: Vec<f64>,
    grad: Aux,
    nodal: Vec<Aux>,
    sweeps: usize,
}

/// Nédélec interpolation components `Π_d` (d < `dim`) for the edges `rows[k] = (tail, head)` (row k of the edge
/// system, global vertex indices into `coords`). Columns with only zero entries are dropped; returns per component
/// the matrix (rows × used vertices).
pub fn nedelec_interpolation(
    rows: &[[u32; 2]],
    coords: &[[f64; 3]],
    dim: usize,
) -> Result<Vec<CsrMatrix<f64>>, String> {
    let mut out = Vec::with_capacity(dim);
    for d in 0..dim {
        let mut col_of = vec![usize::MAX; coords.len()];
        let mut ncol = 0usize;
        let mut trips: Vec<(usize, usize, f64)> = Vec::with_capacity(2 * rows.len());
        for (r, e) in rows.iter().enumerate() {
            let (a, b) = (e[0] as usize, e[1] as usize);
            let h = 0.5 * (coords[b][d] - coords[a][d]);
            let scale = (0..dim).map(|k| (coords[b][k] - coords[a][k]).abs()).fold(0.0f64, f64::max);
            if h.abs() <= 1e-12 * scale {
                continue;
            }
            for v in [a, b] {
                if col_of[v] == usize::MAX {
                    col_of[v] = ncol;
                    ncol += 1;
                }
                trips.push((r, col_of[v], h));
            }
        }
        out.push(CsrMatrix::from_triplets(rows.len(), ncol, &trips)?);
    }
    Ok(out)
}

/// Discrete gradient restricted to the edge rows `rows[k] = (tail, head)`, with columns for the vertices where
/// `vertex_free` holds (renumbered in increasing order).
pub fn restricted_gradient(rows: &[[u32; 2]], vertex_free: &[bool]) -> Result<CsrMatrix<f64>, String> {
    let mut col_of = vec![usize::MAX; vertex_free.len()];
    let mut n = 0usize;
    for (v, &f) in vertex_free.iter().enumerate() {
        if f {
            col_of[v] = n;
            n += 1;
        }
    }
    let mut trips = Vec::with_capacity(2 * rows.len());
    for (r, e) in rows.iter().enumerate() {
        for (v, s) in [(e[0] as usize, -1.0), (e[1] as usize, 1.0)] {
            if col_of[v] != usize::MAX {
                trips.push((r, col_of[v], s));
            }
        }
    }
    CsrMatrix::from_triplets(rows.len(), n, &trips)
}

fn galerkin_regularized(
    a: &CsrMatrix<f64>,
    p: &CsrMatrix<f64>,
    reg: f64,
) -> Result<(CsrMatrix<f64>, CsrMatrix<f64>), String> {
    let pt = p.transpose();
    let ap = pt.matmul(&a.matmul(p));
    let a_diag = a.diagonal();
    let mut p_energy = vec![0.0f64; p.ncols()];
    for r in 0..p.nrows() {
        let ad = a_diag[r].abs();
        let (cols, vals) = p.row(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            p_energy[c] += v * v * ad;
        }
    }
    let ap_diag = ap.diagonal();
    let d: Vec<f64> = ap_diag
        .iter()
        .zip(p_energy.iter())
        .map(|(&x, &pe)| {
            let floor = (reg * x.abs()).max(reg * pe);
            if x <= 0.0 { (-x) + 1e-2 * pe.max(1e-30) } else { floor }
        })
        .collect();
    let ar = ap.add_scaled(1.0, &CsrMatrix::from_diagonal(&d), 1.0)?;
    Ok((ar, pt))
}

impl Ams {
    /// AMS for the edge system `a` (n_e × n_e, SPD), the discrete gradient `g` (n_e × n_v) and the Nédélec
    /// interpolation components `pi` (each n_e × n_v,d).
    pub fn new(
        a: &CsrMatrix<f64>,
        g: &CsrMatrix<f64>,
        pi: Vec<CsrMatrix<f64>>,
        opts: &AmsOptions,
    ) -> Result<Self, String> {
        Self::new_with_grad_op(a, g, None, pi, opts)
    }

    /// Like [`Self::new`], optionally using a pre-assembled, cancellation-free gradient-space
    /// operator `grad_op` ($G^T M_\beta G$) instead of forming $G^T A G$ numerically.
    pub fn new_with_grad_op(
        a: &CsrMatrix<f64>,
        g: &CsrMatrix<f64>,
        grad_op: Option<&CsrMatrix<f64>>,
        pi: Vec<CsrMatrix<f64>>,
        opts: &AmsOptions,
    ) -> Result<Self, String> {
        let n = a.nrows();
        if a.ncols() != n || g.nrows() != n || pi.iter().any(|p| p.nrows() != n) {
            return Err("AMS: the gradient and interpolation matrices need one row per edge of the system".into());
        }
        let diag_pos = diagonal_positions(a).map_err(|e| format!("AMS: {e}"))?;
        let inv_diag: Vec<f64> = diag_pos.iter().map(|&p| 1.0 / a.values()[p]).collect();
        let mk = |p: &CsrMatrix<f64>, what: &str| -> Result<Aux, String> {
            let (ap, pt) = galerkin_regularized(a, p, opts.reg)?;
            let amg = Amg::new(&ap, &opts.amg).map_err(|e| format!("AMS {what} space: {e}"))?;
            Ok(Aux { p: p.clone(), pt, amg })
        };
        if g.ncols() == 0 {
            return Err("AMS: no free vertex for the gradient space".into());
        }
        let grad = match grad_op {
            Some(ag) => {
                if ag.nrows() != g.ncols() || ag.ncols() != g.ncols() {
                    return Err(format!(
                        "AMS: gradient operator is {}×{}, expected {}×{}",
                        ag.nrows(),
                        ag.ncols(),
                        g.ncols(),
                        g.ncols()
                    ));
                }
                let pt = g.transpose();
                let d: Vec<f64> = ag.diagonal().iter().map(|x| opts.reg * x.abs()).collect();
                let ar = ag.add_scaled(1.0, &CsrMatrix::from_diagonal(&d), 1.0)?;
                let amg = Amg::new(&ar, &opts.amg).map_err(|e| format!("AMS gradient space: {e}"))?;
                Aux { p: g.clone(), pt, amg }
            }
            None => mk(g, "gradient")?,
        };
        let mut nodal = Vec::with_capacity(pi.len());
        for (d, p) in pi.iter().enumerate() {
            if p.ncols() > 0 {
                nodal.push(mk(p, &format!("nodal component {d}"))?);
            }
        }
        Ok(Self { a: a.clone(), diag_pos, inv_diag, grad, nodal, sweeps: opts.sweeps.max(1) })
    }

    /// AMS for an edge system over the free edges of `mesh` (`fixed_edges[e]`: PEC / Dirichlet edge, eliminated;
    /// the free edges are numbered in increasing global order as by [`Reduction::new`], e.g. the matrices of
    /// [`super::maxwell::cavity`]).
    pub fn for_mesh(
        mesh: &SimplexMesh,
        a: &CsrMatrix<f64>,
        fixed_edges: &[bool],
        opts: &AmsOptions,
    ) -> Result<Self, String> {
        if fixed_edges.len() != mesh.edges.len() {
            return Err("AMS: the edge mask needs one entry per mesh edge".into());
        }
        let red = Reduction::new(fixed_edges);
        if red.n_free() != a.nrows() {
            return Err(format!("AMS: {} free edges but the matrix has {} rows", red.n_free(), a.nrows()));
        }
        let rows: Vec<[u32; 2]> = red.free.iter().map(|&e| mesh.edges[e as usize]).collect();
        let mut vfree = vec![true; mesh.nodes.len()];
        for (e, &f) in fixed_edges.iter().enumerate() {
            if f {
                vfree[mesh.edges[e][0] as usize] = false;
                vfree[mesh.edges[e][1] as usize] = false;
            }
        }
        let g = restricted_gradient(&rows, &vfree)?;
        let pi = nedelec_interpolation(&rows, &mesh.nodes, mesh.dim)?;
        Self::new(a, &g, pi, opts)
    }

    /// Number of edge unknowns.
    pub fn n(&self) -> usize {
        self.a.nrows()
    }

    fn gauss_seidel(&self, b: &[f64], x: &mut [f64], forward: bool) {
        let rp = self.a.row_ptr();
        let ci = self.a.col_idx();
        let v = self.a.values();
        let n = self.a.nrows();
        let mut sweep = |i: usize| {
            let mut s = b[i];
            for k in rp[i]..rp[i + 1] {
                if k != self.diag_pos[i] {
                    s -= v[k] * x[ci[k]];
                }
            }
            x[i] = s * self.inv_diag[i];
        };
        for _ in 0..self.sweeps {
            if forward {
                (0..n).for_each(&mut sweep);
            } else {
                (0..n).rev().for_each(&mut sweep);
            }
        }
    }

    /// x += P B (Pᵀ res) for one auxiliary space (one AMG V-cycle as B).
    fn correct(aux: &Aux, res: &[f64], x: &mut [f64], tmp: &mut [f64]) {
        let rc = aux.pt.mul_vec(res);
        let mut ec = vec![0.0f64; rc.len()];
        aux.amg.cycle(&rc, &mut ec);
        aux.p.spmv(&ec, tmp);
        axpy(1.0, tmp, x);
    }
}

impl Preconditioner<f64> for Ams {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        let n = self.a.nrows();
        z.iter_mut().for_each(|v| *v = 0.0);
        let mut res = vec![0.0f64; n];
        let mut tmp = vec![0.0f64; n];
        self.gauss_seidel(r, z, true);
        self.a.residual(r, z, &mut res);
        Self::correct(&self.grad, &res, z, &mut tmp);
        self.a.residual(r, z, &mut res);
        for aux in &self.nodal {
            Self::correct(aux, &res, z, &mut tmp);
        }
        self.a.residual(r, z, &mut res);
        Self::correct(&self.grad, &res, z, &mut tmp);
        self.gauss_seidel(r, z, false);
    }
    fn name(&self) -> String {
        format!("ams({} nodal components)", self.nodal.len())
    }
}

/// Solves an SPD edge-element system `A x = b` by CG preconditioned with [`Ams`], for callers that assemble their own
/// H(curl) matrix (e.g. a regularized magnetostatic Newton step).
///
/// * `trips`: the matrix over the `rows.len()` unknowns (duplicates are summed);
/// * `rows[k] = (tail, head)`: global vertices of the edge of unknown k, oriented like the unknown (its sign
///   convention must match `x`: the circulation from tail to head);
/// * `vertex_free[v]`: vertex v is not on a Dirichlet (PEC) edge, so its gradient is an admissible field;
/// * `coords`: vertex positions [m], `dim` 2 or 3.
///
/// `x` holds the initial guess on entry. Returns the CG statistics; an error when the setup fails or CG does not
/// reach the tolerance (callers then fall back to a direct solver).
pub fn solve_edge_system_cg(
    rows: &[[u32; 2]],
    vertex_free: &[bool],
    coords: &[[f64; 3]],
    dim: usize,
    trips: &[(usize, usize, f64)],
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    ams: &AmsOptions,
) -> Result<SolveStats, String> {
    solve_edge_system_cg_with_grad_op(rows, vertex_free, coords, dim, trips, None, b, x, opts, ams)
}

/// Like [`solve_edge_system_cg`], optionally accepting a pre-assembled, cancellation-free
/// gradient-space operator `grad_op` ($G^T M_\beta G$).
#[allow(clippy::too_many_arguments)]
pub fn solve_edge_system_cg_with_grad_op(
    rows: &[[u32; 2]],
    vertex_free: &[bool],
    coords: &[[f64; 3]],
    dim: usize,
    trips: &[(usize, usize, f64)],
    grad_op: Option<&CsrMatrix<f64>>,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    ams: &AmsOptions,
) -> Result<SolveStats, String> {
    let n = rows.len();
    if b.len() != n || x.len() != n {
        return Err(format!("AMS-CG: {n} edge unknowns but b has {} and x {} entries", b.len(), x.len()));
    }
    if n == 0 {
        let empty: CsrMatrix<f64> = CsrMatrix::from_triplets(0, 0, &[])?;
        return Ok(cg(&empty, b, x, &super::krylov::IdentityPrecond, opts));
    }
    let a = CsrMatrix::from_triplets(n, n, trips)?;
    let g = restricted_gradient(rows, vertex_free)?;
    let pi = nedelec_interpolation(rows, coords, dim)?;
    let pre = Ams::new_with_grad_op(&a, &g, grad_op, pi, ams)?;
    let st = cg(&a, b, x, &pre, opts);
    if !st.converged {
        return Err(format!(
            "AMS-CG did not converge in {} iterations (residual {:.3e}, reason: {:?})",
            st.iterations, st.residual_norm, st.reason
        ));
    }
    Ok(st)
}

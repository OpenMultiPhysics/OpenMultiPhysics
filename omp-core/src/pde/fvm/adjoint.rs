//! Discrete adjoint of the steady incompressible finite-volume equations (laminar, or with a frozen
//! eddy viscosity) on 2D polygonal meshes, with shape sensitivities with respect to the mesh nodes.
//!
//! # Discrete equations
//!
//! Collocated unknowns per cell: velocity (u, v) [m/s] and kinematic pressure p̂ = p/ρ [m²/s²]. The
//! residual is the one of the SIMPLE solver ([`super::solver`]) at convergence, written as one
//! coupled system R(w; x) = 0 (w the state, x the node coordinates):
//!
//! ```text
//!   momentum:   Σ_f F_f u_f − Σ_f ν_f [ (|E|/|d|)_f (u_N − u_P) + (∇u)_f · T_f ] + (∇p̂)_P V_P = 0
//!   continuity: Σ_f F_f = 0
//!   Rhie–Chow:  F_f = ū_f · S_f − D_f (|E|/|d|)_f [ (p̂_N − p̂_P) − (∇p̂)_f · d_f ]
//! ```
//!
//! with first-order upwind or linear-upwind face values u_f, Green–Gauss gradients, the over-relaxed
//! non-orthogonal split S = E + T (Jasak 1996, eq. 3.36) and linear interpolation. The Rhie & Chow
//! (1983) pressure-dissipation coefficient is frozen to a geometric value
//! D_P = V_P / Σ_f (ν_f |E|/|d| + ½ U_ref |S_f|) [s] instead of the state-dependent V/a_P of SIMPLE:
//! the dissipation is O(h³) either way and the frozen form keeps the residual a smooth function of
//! the state, so that the Newton solve of the primal converges quadratically and the discrete
//! adjoint is exact. The SIMPLE solution is a good initial guess (`init_from`).
//!
//! # Adjoint and sensitivities
//!
//! The primal is solved by Newton's method with the exact Jacobian ∂R/∂w and a sparse LU
//! (`pde::direct`). For an objective J(w, x) the adjoint λ solves (∂R/∂w)ᵀ λ = −(∂J/∂w)ᵀ, and the
//! total derivative with respect to the node coordinates is
//!
//! ```text
//!   dJ/dx = ∂J/∂x + λᵀ ∂R/∂x.
//! ```
//!
//! All partial derivatives are exact: the residual, the mesh geometry (face areas and centres, cell
//! volumes and centroids, interpolation weights, |E|/|d|, T) and the objectives are written once,
//! generic over a scalar type, and evaluated with forward-mode dual numbers. Jacobian columns are
//! compressed by a distance-2 colouring of the stencil graph (Curtis, Powell & Reid 1974;
//! Gebremedhin, Manne & Pothen 2005, SIAM Rev. 47:629), so ∂R/∂w costs 3·(number of colours)
//! residual evaluations and λᵀ ∂R/∂x costs 2·(node colours) evaluations.
//!
//! Objectives: pressure drop between two patches, force on wall patches along a direction (drag /
//! lift), and the flow non-uniformity at an outlet. With an RBF morph of the volume mesh
//! ([`super::morph`]) the node sensitivities chain to the boundary displacements
//! ([`super::morph::morph_gradient`]), which is the gradient of a shape-optimisation loop.
//!
//! Frozen turbulence: a given cell eddy viscosity ν_t is held constant (its variation with the
//! state and the shape is neglected), the usual "frozen-turbulence" approximation of adjoint
//! solvers (Othmer 2008, Int. J. Numer. Meth. Fluids 58:861).

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use super::mesh::{Mesh, V3};
use crate::pde::direct::DirectSolver;

// ------------------------------------------------------------------------------------------------
// scalars
// ------------------------------------------------------------------------------------------------

/// Scalar of the generic residual: `f64` or a forward-mode [`Dual`].
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    fn c(v: f64) -> Self;
    fn re(self) -> f64;
    fn sqrt_(self) -> Self;
}

impl Real for f64 {
    #[inline]
    fn c(v: f64) -> Self {
        v
    }
    #[inline]
    fn re(self) -> f64 {
        self
    }
    #[inline]
    fn sqrt_(self) -> Self {
        self.sqrt()
    }
}

/// Dual number v + d ε (ε² = 0).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual {
    pub v: f64,
    pub d: f64,
}

impl Dual {
    #[inline]
    pub fn new(v: f64, d: f64) -> Self {
        Dual { v, d }
    }
}

impl Add for Dual {
    type Output = Dual;
    #[inline]
    fn add(self, o: Dual) -> Dual {
        Dual { v: self.v + o.v, d: self.d + o.d }
    }
}
impl Sub for Dual {
    type Output = Dual;
    #[inline]
    fn sub(self, o: Dual) -> Dual {
        Dual { v: self.v - o.v, d: self.d - o.d }
    }
}
impl Mul for Dual {
    type Output = Dual;
    #[inline]
    fn mul(self, o: Dual) -> Dual {
        Dual { v: self.v * o.v, d: self.d * o.v + self.v * o.d }
    }
}
impl Div for Dual {
    type Output = Dual;
    #[inline]
    fn div(self, o: Dual) -> Dual {
        Dual { v: self.v / o.v, d: (self.d * o.v - self.v * o.d) / (o.v * o.v) }
    }
}
impl Neg for Dual {
    type Output = Dual;
    #[inline]
    fn neg(self) -> Dual {
        Dual { v: -self.v, d: -self.d }
    }
}
impl AddAssign for Dual {
    #[inline]
    fn add_assign(&mut self, o: Dual) {
        self.v += o.v;
        self.d += o.d;
    }
}
impl SubAssign for Dual {
    #[inline]
    fn sub_assign(&mut self, o: Dual) {
        self.v -= o.v;
        self.d -= o.d;
    }
}
impl Real for Dual {
    #[inline]
    fn c(v: f64) -> Self {
        Dual { v, d: 0.0 }
    }
    #[inline]
    fn re(self) -> f64 {
        self.v
    }
    #[inline]
    fn sqrt_(self) -> Self {
        let s = self.v.sqrt();
        Dual { v: s, d: if s > 0.0 { 0.5 * self.d / s } else { 0.0 } }
    }
}

#[inline]
fn dot2<T: Real>(a: [T; 2], b: [T; 2]) -> T {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn sub2<T: Real>(a: [T; 2], b: [T; 2]) -> [T; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn sc2<T: Real>(a: [T; 2], s: T) -> [T; 2] {
    [a[0] * s, a[1] * s]
}

// ------------------------------------------------------------------------------------------------
// problem definition
// ------------------------------------------------------------------------------------------------

/// Boundary condition of one patch.
#[derive(Clone, Debug)]
pub enum AdjBc {
    /// fixed velocity per face of the patch [m/s]
    Inlet { u: Vec<V3> },
    /// fixed static pressure [Pa], zero normal velocity gradient
    Outlet { p: f64 },
    /// no-slip wall moving tangentially with `u` [m/s]
    Wall { u: V3 },
    /// slip plane
    Symmetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convection {
    Upwind,
    LinearUpwind,
}

/// Objective function.
#[derive(Clone, Debug)]
pub enum Objective {
    /// area-mean static pressure of `inlet` minus that of `outlet` [Pa]
    PressureDrop { inlet: usize, outlet: usize },
    /// force of the fluid on the faces of `patches` along the unit vector `dir` [N] (per metre depth
    /// times the mesh depth): pressure plus viscous stress, consistent with the discrete momentum flux
    Force { patches: Vec<usize>, dir: V3 },
    /// flow non-uniformity at an outlet patch, Σ (u_n − ū)² A_f / (ū² A) [-]
    OutletUniformity { patch: usize },
}

#[derive(Clone, Copy, Debug)]
enum Bk {
    Inlet(usize),
    Outlet(f64),
    Wall([f64; 2]),
    Sym,
}

/// Result of [`AdjointProblem::sensitivities`].
#[derive(Clone, Debug)]
pub struct Sensitivity {
    /// objective value J
    pub objective: f64,
    /// adjoint state λ (3 per cell: u, v, continuity)
    pub adjoint: Vec<f64>,
    /// dJ/dx at every mesh point [J-unit / m] (total derivative with the other points fixed)
    pub dj_dx: Vec<V3>,
}

/// Steady incompressible problem with its discrete adjoint (2D meshes).
pub struct AdjointProblem {
    pub mesh: Mesh,
    /// density [kg/m³]
    pub rho: f64,
    /// kinematic viscosity [m²/s]
    pub nu: f64,
    /// frozen eddy viscosity per cell [m²/s]
    pub nut: Vec<f64>,
    /// reference speed of the Rhie–Chow coefficient [m/s]
    pub u_ref: f64,
    pub convection: Convection,
    pub bc: Vec<AdjBc>,
    pub objective: Objective,
    /// current node coordinates [m] (start: the mesh points)
    pub points: Vec<V3>,
    /// state, interleaved per cell: u, v [m/s], p/ρ [m²/s²]
    pub state: Vec<f64>,
    fa: Vec<usize>,
    fb: Vec<usize>,
    fsign: Vec<f64>,
    csign: Vec<f64>,
    bk: Vec<Bk>,
    has_outlet: bool,
    /// cells within RING face-neighbour steps of every cell (rows depending on a column)
    ring: Vec<Vec<usize>>,
    cell_color: Vec<usize>,
    n_cell_colors: usize,
    node_cells: Vec<Vec<usize>>,
    node_rows: Vec<Vec<usize>>,
    node_color: Vec<usize>,
    n_node_colors: usize,
}

/// Stencil depth (in face-neighbour steps) of the residual: Green–Gauss gradients at the neighbours
/// make it 2; 3 leaves a safety margin for the colouring.
const RING: usize = 3;

fn bfs(adj: &[Vec<usize>], seeds: &[usize], depth: usize, mark: &mut [usize], stamp: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &s in seeds {
        if mark[s] != stamp {
            mark[s] = stamp;
            out.push(s);
        }
    }
    let mut front = out.clone();
    for _ in 0..depth {
        let mut next = Vec::new();
        for &c in &front {
            for &n in &adj[c] {
                if mark[n] != stamp {
                    mark[n] = stamp;
                    out.push(n);
                    next.push(n);
                }
            }
        }
        front = next;
    }
    out
}

struct Geo<T> {
    s: Vec<[T; 2]>,
    cf: Vec<[T; 2]>,
    xc: Vec<[T; 2]>,
    vol: Vec<T>,
    d: Vec<[T; 2]>,
    dc: Vec<T>,
    w: Vec<T>,
    t: Vec<[T; 2]>,
    mag: Vec<T>,
    nuf: Vec<T>,
    dr: Vec<T>,
}

impl AdjointProblem {
    /// Sets up the problem on a 2D mesh; the state starts at rest with p = 0.
    pub fn new(
        mesh: Mesh,
        rho: f64,
        mu: f64,
        nut: Option<Vec<f64>>,
        u_ref: f64,
        convection: Convection,
        bc: Vec<AdjBc>,
        objective: Objective,
    ) -> Result<Self, String> {
        if mesh.dim != 2 {
            return Err("adjoint: 2D meshes only".into());
        }
        if bc.len() != mesh.patches.len() {
            return Err(format!("adjoint: {} boundary conditions for {} patches", bc.len(), mesh.patches.len()));
        }
        if mesh.nb_shift.iter().any(|s| s[0] != 0.0 || s[1] != 0.0) {
            return Err("adjoint: periodic patches are not supported".into());
        }
        if rho <= 0.0 || mu <= 0.0 {
            return Err("adjoint: density and viscosity must be positive".into());
        }
        let nc = mesh.n_cells();
        let nf = mesh.n_faces();
        let ni = mesh.n_internal;
        let nut = nut.unwrap_or_else(|| vec![0.0; nc]);
        if nut.len() != nc {
            return Err("adjoint: eddy viscosity needs one value per cell".into());
        }
        let mut bk = vec![Bk::Sym; nf - ni];
        let mut has_outlet = false;
        for (pi, p) in mesh.patches.iter().enumerate() {
            if let AdjBc::Inlet { u } = &bc[pi]
                && u.len() != p.size
            {
                return Err(format!("adjoint: inlet '{}' needs {} velocities", p.name, p.size));
            }
            for f in p.faces() {
                bk[f - ni] = match &bc[pi] {
                    AdjBc::Inlet { .. } => Bk::Inlet(pi),
                    AdjBc::Outlet { p } => {
                        has_outlet = true;
                        Bk::Outlet(*p / rho)
                    }
                    AdjBc::Wall { u } => Bk::Wall([u[0], u[1]]),
                    AdjBc::Symmetry => Bk::Sym,
                };
            }
        }
        let fa: Vec<usize> = mesh.face_nodes.iter().map(|n| n[0]).collect();
        let fb: Vec<usize> = mesh.face_nodes.iter().map(|n| n[1]).collect();
        let depth = mesh.depth;
        let fsign: Vec<f64> = (0..nf)
            .map(|f| {
                let a = mesh.points[fa[f]];
                let b = mesh.points[fb[f]];
                let s = [(b[1] - a[1]) * depth, -(b[0] - a[0]) * depth];
                if s[0] * mesh.sf[f][0] + s[1] * mesh.sf[f][1] >= 0.0 { 1.0 } else { -1.0 }
            })
            .collect();
        let csign: Vec<f64> = mesh
            .cell_nodes
            .iter()
            .map(|p| {
                let n = p.len();
                let o = mesh.points[p[0]];
                let mut a2 = 0.0;
                for i in 0..n {
                    let a = mesh.points[p[i]];
                    let b = mesh.points[p[(i + 1) % n]];
                    a2 += (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
                }
                if a2 >= 0.0 { 1.0 } else { -1.0 }
            })
            .collect();
        // cell adjacency and colouring of the state Jacobian columns
        let mut adj = vec![Vec::new(); nc];
        for f in 0..ni {
            adj[mesh.owner[f]].push(mesh.neighbour[f]);
            adj[mesh.neighbour[f]].push(mesh.owner[f]);
        }
        let mut mark = vec![usize::MAX; nc];
        let mut stamp = 0usize;
        let mut ring = Vec::with_capacity(nc);
        for c in 0..nc {
            ring.push(bfs(&adj, &[c], RING, &mut mark, stamp));
            stamp += 1;
        }
        let mut cell_color = vec![usize::MAX; nc];
        let mut n_cell_colors = 0;
        let mut used: Vec<bool> = Vec::new();
        for c in 0..nc {
            let near = bfs(&adj, &[c], 2 * RING, &mut mark, stamp);
            stamp += 1;
            used.iter_mut().for_each(|u| *u = false);
            for &k in &near {
                let col = cell_color[k];
                if col != usize::MAX {
                    if col >= used.len() {
                        used.resize(col + 1, false);
                    }
                    used[col] = true;
                }
            }
            let col = (0..).find(|&i| i >= used.len() || !used[i]).unwrap_or(0);
            cell_color[c] = col;
            n_cell_colors = n_cell_colors.max(col + 1);
        }
        // nodes: their cells, the residual rows they influence, and a colouring
        let np = mesh.points.len();
        let mut node_cells = vec![Vec::new(); np];
        for (c, nodes) in mesh.cell_nodes.iter().enumerate() {
            for &n in nodes {
                node_cells[n].push(c);
            }
        }
        let mut node_rows = Vec::with_capacity(np);
        for n in 0..np {
            node_rows.push(bfs(&adj, &node_cells[n], RING, &mut mark, stamp));
            stamp += 1;
        }
        let mut node_color = vec![usize::MAX; np];
        let mut n_node_colors = 0;
        let mut nmark = vec![usize::MAX; np];
        for n in 0..np {
            let near = bfs(&adj, &node_cells[n], 2 * RING, &mut mark, stamp);
            stamp += 1;
            used.iter_mut().for_each(|u| *u = false);
            for &c in &near {
                for &m in &mesh.cell_nodes[c] {
                    if nmark[m] == n {
                        continue;
                    }
                    nmark[m] = n;
                    let col = node_color[m];
                    if col != usize::MAX {
                        if col >= used.len() {
                            used.resize(col + 1, false);
                        }
                        used[col] = true;
                    }
                }
            }
            let col = (0..).find(|&i| i >= used.len() || !used[i]).unwrap_or(0);
            node_color[n] = col;
            n_node_colors = n_node_colors.max(col + 1);
        }
        let points = mesh.points.clone();
        Ok(AdjointProblem {
            mesh,
            rho,
            nu: mu / rho,
            nut,
            u_ref: u_ref.abs().max(1e-12),
            convection,
            bc,
            objective,
            points,
            state: vec![0.0; 3 * nc],
            fa,
            fb,
            fsign,
            csign,
            bk,
            has_outlet,
            ring,
            cell_color,
            n_cell_colors,
            node_cells,
            node_rows,
            node_color,
            n_node_colors,
        })
    }

    /// Initial state from cell velocities [m/s] and kinematic pressure p/ρ [m²/s²] (e.g. the
    /// `FlowSolver` fields `f.u[0]`, `f.u[1]`, `f.p`).
    pub fn init_from(&mut self, ux: &[f64], uy: &[f64], p_kin: &[f64]) {
        for c in 0..self.mesh.n_cells() {
            self.state[3 * c] = ux[c];
            self.state[3 * c + 1] = uy[c];
            self.state[3 * c + 2] = p_kin[c];
        }
    }

    /// Uniform initial velocity [m/s].
    pub fn init_uniform(&mut self, u: V3) {
        for c in 0..self.mesh.n_cells() {
            self.state[3 * c] = u[0];
            self.state[3 * c + 1] = u[1];
            self.state[3 * c + 2] = 0.0;
        }
    }

    /// Number of colours of the state and node Jacobians (cost diagnostics).
    pub fn colors(&self) -> (usize, usize) {
        (self.n_cell_colors, self.n_node_colors)
    }

    pub fn n_unknowns(&self) -> usize {
        self.state.len()
    }

    // ------------------------------------------------------------------ generic evaluation

    fn geometry<T: Real>(&self, pts: &[[T; 2]]) -> Geo<T> {
        let m = &self.mesh;
        let nf = m.n_faces();
        let nc = m.n_cells();
        let ni = m.n_internal;
        let depth = T::c(m.depth);
        let half = T::c(0.5);
        let mut s = Vec::with_capacity(nf);
        let mut cf = Vec::with_capacity(nf);
        for f in 0..nf {
            let a = pts[self.fa[f]];
            let b = pts[self.fb[f]];
            let sg = T::c(self.fsign[f]);
            s.push([(b[1] - a[1]) * depth * sg, -(b[0] - a[0]) * depth * sg]);
            cf.push([(a[0] + b[0]) * half, (a[1] + b[1]) * half]);
        }
        let mut xc = Vec::with_capacity(nc);
        let mut vol = Vec::with_capacity(nc);
        for (c, p) in m.cell_nodes.iter().enumerate() {
            let n = p.len();
            let o = pts[p[0]];
            let (mut a2, mut cx, mut cy) = (T::c(0.0), T::c(0.0), T::c(0.0));
            for i in 0..n {
                let a = sub2(pts[p[i]], o);
                let b = sub2(pts[p[(i + 1) % n]], o);
                let cr = a[0] * b[1] - a[1] * b[0];
                a2 += cr;
                cx += (a[0] + b[0]) * cr;
                cy += (a[1] + b[1]) * cr;
            }
            let three = T::c(3.0) * a2;
            xc.push([o[0] + cx / three, o[1] + cy / three]);
            vol.push(half * a2 * depth * T::c(self.csign[c]));
        }
        let mut d = Vec::with_capacity(nf);
        let mut dc = Vec::with_capacity(nf);
        let mut w = Vec::with_capacity(nf);
        let mut t = Vec::with_capacity(nf);
        let mut mag = Vec::with_capacity(nf);
        let mut nuf = Vec::with_capacity(nf);
        for f in 0..nf {
            let o = m.owner[f];
            let sf = s[f];
            let dd = if f < ni { sub2(xc[m.neighbour[f]], xc[o]) } else { sub2(cf[f], xc[o]) };
            let ds = dot2(dd, sf);
            let c = dot2(sf, sf) / ds;
            let wf = if f < ni { dot2(sf, sub2(xc[m.neighbour[f]], cf[f])) / ds } else { T::c(1.0) };
            let nu = if f < ni {
                let wr = wf.re();
                self.nu + wr * self.nut[o] + (1.0 - wr) * self.nut[m.neighbour[f]]
            } else {
                self.nu + self.nut[o]
            };
            d.push(dd);
            dc.push(c);
            w.push(wf);
            t.push(sub2(sf, sc2(dd, c)));
            mag.push(dot2(sf, sf).sqrt_());
            nuf.push(T::c(nu));
        }
        // nu_f uses the value of the weight only: the frozen viscosity does not move with the mesh
        let mut den = vec![T::c(0.0); nc];
        let ur = T::c(0.5 * self.u_ref);
        for f in 0..nf {
            let q = nuf[f] * dc[f] + ur * mag[f];
            den[m.owner[f]] += q;
            if f < ni {
                den[m.neighbour[f]] += q;
            }
        }
        let dr: Vec<T> = (0..nc).map(|c| vol[c] / den[c]).collect();
        Geo { s, cf, xc, vol, d, dc, w, t, mag, nuf, dr }
    }

    fn gradient<T: Real>(&self, g: &Geo<T>, phi: &[T], pb: &[T]) -> Vec<[T; 2]> {
        let m = &self.mesh;
        let ni = m.n_internal;
        let mut out = vec![[T::c(0.0); 2]; m.n_cells()];
        for f in 0..m.n_faces() {
            let o = m.owner[f];
            let pf = if f < ni {
                let n = m.neighbour[f];
                g.w[f] * phi[o] + (T::c(1.0) - g.w[f]) * phi[n]
            } else {
                pb[f - ni]
            };
            let q = sc2(g.s[f], pf);
            out[o][0] += q[0];
            out[o][1] += q[1];
            if f < ni {
                let n = m.neighbour[f];
                out[n][0] -= q[0];
                out[n][1] -= q[1];
            }
        }
        for (c, v) in out.iter_mut().enumerate() {
            *v = [v[0] / g.vol[c], v[1] / g.vol[c]];
        }
        out
    }

    /// Residual (3 per cell) and objective for node coordinates `pts` and state `w`; `conv` scales
    /// the convection term (continuation from Stokes flow).
    fn eval<T: Real>(&self, pts: &[[T; 2]], w: &[T], conv: f64, want_obj: bool) -> (Vec<T>, T) {
        let m = &self.mesh;
        let nc = m.n_cells();
        let ni = m.n_internal;
        let nb = m.n_boundary();
        let g = self.geometry(pts);
        let zero = T::c(0.0);
        let one = T::c(1.0);
        let u: Vec<T> = (0..nc).map(|c| w[3 * c]).collect();
        let v: Vec<T> = (0..nc).map(|c| w[3 * c + 1]).collect();
        let p: Vec<T> = (0..nc).map(|c| w[3 * c + 2]).collect();
        // boundary values
        let mut ub = vec![zero; nb];
        let mut vb = vec![zero; nb];
        let mut pb = vec![zero; nb];
        for i in 0..nb {
            let f = ni + i;
            let o = m.owner[f];
            match self.bk[i] {
                Bk::Inlet(pi) => {
                    let j = f - m.patches[pi].start;
                    if let AdjBc::Inlet { u: uin } = &self.bc[pi] {
                        ub[i] = T::c(uin[j][0]);
                        vb[i] = T::c(uin[j][1]);
                    }
                    pb[i] = p[o];
                }
                Bk::Wall(uw) => {
                    ub[i] = T::c(uw[0]);
                    vb[i] = T::c(uw[1]);
                    pb[i] = p[o];
                }
                Bk::Sym => {
                    let n = sc2(g.s[f], one / g.mag[f]);
                    let un = u[o] * n[0] + v[o] * n[1];
                    ub[i] = u[o] - un * n[0];
                    vb[i] = v[o] - un * n[1];
                    pb[i] = p[o];
                }
                Bk::Outlet(pk) => {
                    ub[i] = u[o];
                    vb[i] = v[o];
                    pb[i] = T::c(pk);
                }
            }
        }
        let gu = self.gradient(&g, &u, &ub);
        let gv = self.gradient(&g, &v, &vb);
        let gp = self.gradient(&g, &p, &pb);
        // face fluxes
        let mut flux = vec![zero; m.n_faces()];
        for f in 0..ni {
            let o = m.owner[f];
            let n = m.neighbour[f];
            let wf = g.w[f];
            let wn = one - wf;
            let uf = [wf * u[o] + wn * u[n], wf * v[o] + wn * v[n]];
            let gpf = [wf * gp[o][0] + wn * gp[n][0], wf * gp[o][1] + wn * gp[n][1]];
            let df = wf * g.dr[o] + wn * g.dr[n];
            flux[f] = dot2(uf, g.s[f]) - df * g.dc[f] * ((p[n] - p[o]) - dot2(gpf, g.d[f]));
        }
        for i in 0..nb {
            let f = ni + i;
            let o = m.owner[f];
            flux[f] = match self.bk[i] {
                Bk::Sym => zero,
                Bk::Outlet(_) => {
                    dot2([u[o], v[o]], g.s[f]) - g.dr[o] * g.dc[f] * ((pb[i] - p[o]) - dot2(gp[o], g.d[f]))
                }
                _ => dot2([ub[i], vb[i]], g.s[f]),
            };
        }
        let mut res = vec![zero; 3 * nc];
        let cv = T::c(conv);
        let lud = self.convection == Convection::LinearUpwind;
        for (k, (phi, phib, gr)) in [(&u, &ub, &gu), (&v, &vb, &gv)].into_iter().enumerate() {
            for f in 0..ni {
                let o = m.owner[f];
                let n = m.neighbour[f];
                let fl = flux[f];
                let (up, xu) = if fl.re() >= 0.0 { (o, g.xc[o]) } else { (n, g.xc[n]) };
                let mut pf = phi[up];
                if lud {
                    pf += dot2(gr[up], sub2(g.cf[f], xu));
                }
                let wf = g.w[f];
                let gf = [wf * gr[o][0] + (one - wf) * gr[n][0], wf * gr[o][1] + (one - wf) * gr[n][1]];
                let q = cv * fl * pf - g.nuf[f] * (g.dc[f] * (phi[n] - phi[o]) + dot2(gf, g.t[f]));
                res[3 * o + k] += q;
                res[3 * n + k] -= q;
            }
            for i in 0..nb {
                let f = ni + i;
                let o = m.owner[f];
                let mut q = cv * flux[f] * phib[i];
                if !matches!(self.bk[i], Bk::Outlet(_)) {
                    q -= g.nuf[f] * (g.dc[f] * (phib[i] - phi[o]) + dot2(gr[o], g.t[f]));
                }
                res[3 * o + k] += q;
            }
            for c in 0..nc {
                res[3 * c + k] += gp[c][k] * g.vol[c];
            }
        }
        for f in 0..m.n_faces() {
            res[3 * m.owner[f] + 2] += flux[f];
            if f < ni {
                res[3 * m.neighbour[f] + 2] -= flux[f];
            }
        }
        if !self.has_outlet {
            res[2] = p[0];
        }
        if !want_obj {
            return (res, zero);
        }
        // objective
        let rho = T::c(self.rho);
        let obj = match &self.objective {
            Objective::PressureDrop { inlet, outlet } => {
                let mean = |pi: usize| {
                    let (mut s, mut a) = (zero, zero);
                    for f in m.patches[pi].faces() {
                        s += pb[f - ni] * g.mag[f];
                        a += g.mag[f];
                    }
                    s / a
                };
                rho * (mean(*inlet) - mean(*outlet))
            }
            Objective::Force { patches, dir } => {
                let e = [T::c(dir[0]), T::c(dir[1])];
                let mut s = zero;
                for &pi in patches {
                    for f in m.patches[pi].faces() {
                        let i = f - ni;
                        let o = m.owner[f];
                        let fv = [
                            pb[i] * g.s[f][0] - g.nuf[f] * (g.dc[f] * (ub[i] - u[o]) + dot2(gu[o], g.t[f]))
                                + cv * flux[f] * ub[i],
                            pb[i] * g.s[f][1] - g.nuf[f] * (g.dc[f] * (vb[i] - v[o]) + dot2(gv[o], g.t[f]))
                                + cv * flux[f] * vb[i],
                        ];
                        s += dot2(fv, e);
                    }
                }
                rho * s
            }
            Objective::OutletUniformity { patch } => {
                let (mut q, mut a) = (zero, zero);
                for f in m.patches[*patch].faces() {
                    q += flux[f];
                    a += g.mag[f];
                }
                let um = q / a;
                let mut s = zero;
                for f in m.patches[*patch].faces() {
                    let du = flux[f] / g.mag[f] - um;
                    s += du * du * g.mag[f];
                }
                s / (um * um * a)
            }
        };
        (res, obj)
    }

    fn pts_f64(&self) -> Vec<[f64; 2]> {
        self.points.iter().map(|p| [p[0], p[1]]).collect()
    }
    fn pts_dual(&self) -> Vec<[Dual; 2]> {
        self.points.iter().map(|p| [Dual::new(p[0], 0.0), Dual::new(p[1], 0.0)]).collect()
    }
    fn state_dual(&self) -> Vec<Dual> {
        self.state.iter().map(|&x| Dual::new(x, 0.0)).collect()
    }

    /// Residual at the current state and points.
    pub fn residual(&self) -> Vec<f64> {
        self.eval(&self.pts_f64(), &self.state, 1.0, false).0
    }

    /// Objective at the current state and points.
    pub fn objective_value(&self) -> f64 {
        self.eval(&self.pts_f64(), &self.state, 1.0, true).1
    }

    /// Sparse Jacobian ∂R/∂w as (row, column, value) triplets.
    fn jacobian(&self, conv: f64) -> Vec<(u32, u32, f64)> {
        let nc = self.mesh.n_cells();
        let pts = self.pts_dual();
        let mut trips = Vec::new();
        let mut cells_of: Vec<Vec<usize>> = vec![Vec::new(); self.n_cell_colors];
        for c in 0..nc {
            cells_of[self.cell_color[c]].push(c);
        }
        let mut row_col = vec![usize::MAX; nc];
        let mut w = self.state_dual();
        for cells in &cells_of {
            for &j in cells {
                for &i in &self.ring[j] {
                    row_col[i] = j;
                }
            }
            for k in 0..3 {
                for &j in cells {
                    w[3 * j + k].d = 1.0;
                }
                let (r, _) = self.eval(&pts, &w, conv, false);
                for &j in cells {
                    w[3 * j + k].d = 0.0;
                }
                for i in 0..nc {
                    let j = row_col[i];
                    for e in 0..3 {
                        let val = r[3 * i + e].d;
                        if val != 0.0 && j != usize::MAX {
                            trips.push(((3 * i + e) as u32, (3 * j + k) as u32, val));
                        }
                    }
                }
            }
            for &j in cells {
                for &i in &self.ring[j] {
                    row_col[i] = usize::MAX;
                }
            }
        }
        trips
    }

    /// Jacobian-vector check: max |J z − (∂R/∂w) z| / max |J z| for a pseudo-random z, comparing the
    /// coloured Jacobian with one directional dual evaluation (verifies the colouring).
    pub fn jacobian_check(&self) -> f64 {
        let n = self.state.len();
        let mut seed: u64 = 0x2545F4914F6CDD1D;
        let z: Vec<f64> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 10_000) as f64 / 10_000.0 - 0.5
            })
            .collect();
        let trips = self.jacobian(1.0);
        let mut jz = vec![0.0; n];
        for &(i, j, v) in &trips {
            jz[i as usize] += v * z[j as usize];
        }
        let w: Vec<Dual> = self.state.iter().zip(&z).map(|(&x, &d)| Dual::new(x, d)).collect();
        let (r, _) = self.eval(&self.pts_dual(), &w, 1.0, false);
        let scale = r.iter().fold(0.0f64, |m, x| m.max(x.d.abs())).max(1e-300);
        r.iter().zip(&jz).fold(0.0f64, |m, (a, b)| m.max((a.d - b).abs())) / scale
    }

    /// Solves R(w) = 0 by Newton's method with backtracking; with `continuation` the convection
    /// term is ramped 0 → ½ → 1 (Stokes start). Returns (Newton iterations, final max |R|).
    pub fn solve(&mut self, max_iter: usize, tol: f64, continuation: bool) -> Result<(usize, f64), String> {
        let stages: Vec<f64> = if continuation { vec![0.0, 0.5, 1.0] } else { vec![1.0] };
        let pts = self.pts_f64();
        let n = self.state.len();
        let mut total = 0;
        for &cv in &stages {
            let last = cv == 1.0;
            for _ in 0..max_iter {
                let (r, _) = self.eval(&pts, &self.state, cv, false);
                let rn = r.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                if !rn.is_finite() {
                    return Err("adjoint primal: residual is not finite".into());
                }
                if rn < tol || (!last && rn < tol.max(1e-8)) {
                    break;
                }
                let jac = self.jacobian(cv);
                let lu = DirectSolver::factor(n, &jac, false)?;
                let dx = lu.solve(&r);
                if dx.iter().any(|v| !v.is_finite()) {
                    return Err("adjoint primal: singular Jacobian".into());
                }
                let mut step = 1.0;
                let w0 = self.state.clone();
                for _ in 0..12 {
                    for i in 0..n {
                        self.state[i] = w0[i] - step * dx[i];
                    }
                    let (r1, _) = self.eval(&pts, &self.state, cv, false);
                    let rn1 = r1.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                    if rn1.is_finite() && rn1 < (1.0 - 1e-4 * step) * rn {
                        break;
                    }
                    step *= 0.5;
                }
                total += 1;
            }
        }
        let (r, _) = self.eval(&pts, &self.state, 1.0, false);
        let rn = r.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        Ok((total, rn))
    }

    /// Cells whose state or geometry the objective depends on.
    fn objective_cells(&self) -> Vec<usize> {
        let m = &self.mesh;
        let patches: Vec<usize> = match &self.objective {
            Objective::PressureDrop { inlet, outlet } => vec![*inlet, *outlet],
            Objective::Force { patches, .. } => patches.clone(),
            Objective::OutletUniformity { patch } => vec![*patch],
        };
        let mut cells: Vec<usize> = Vec::new();
        for pi in patches {
            for f in m.patches[pi].faces() {
                cells.push(m.owner[f]);
            }
        }
        cells.sort_unstable();
        cells.dedup();
        let mut out: Vec<usize> = Vec::new();
        for c in cells {
            out.extend(self.ring[c].iter().copied());
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Adjoint solve and node sensitivities dJ/dx at the current (converged) state.
    pub fn sensitivities(&self) -> Result<Sensitivity, String> {
        let m = &self.mesh;
        let nc = m.n_cells();
        let n = self.state.len();
        let np = self.points.len();
        let pts = self.pts_dual();
        let objective = self.objective_value();
        // ∂J/∂w (one dual pass per unknown of the cells near the objective patches)
        let obj_cells = self.objective_cells();
        let mut djdw = vec![0.0; n];
        let mut w = self.state_dual();
        for &c in &obj_cells {
            for k in 0..3 {
                w[3 * c + k].d = 1.0;
                let (_, j) = self.eval(&pts, &w, 1.0, true);
                w[3 * c + k].d = 0.0;
                djdw[3 * c + k] = j.d;
            }
        }
        // adjoint: (∂R/∂w)ᵀ λ = −∂J/∂w
        let jt: Vec<(u32, u32, f64)> = self.jacobian(1.0).into_iter().map(|(i, j, v)| (j, i, v)).collect();
        let lu = DirectSolver::factor(n, &jt, false)?;
        let rhs: Vec<f64> = djdw.iter().map(|v| -v).collect();
        let lambda = lu.solve(&rhs);
        if lambda.iter().any(|v| !v.is_finite()) {
            return Err("adjoint: singular transposed Jacobian".into());
        }
        // λᵀ ∂R/∂x by node colours
        let mut dj_dx = vec![[0.0; 3]; np];
        let wd = self.state_dual();
        let mut nodes_of: Vec<Vec<usize>> = vec![Vec::new(); self.n_node_colors];
        for (i, &c) in self.node_color.iter().enumerate() {
            if !self.node_cells[i].is_empty() {
                nodes_of[c].push(i);
            }
        }
        let mut row_node = vec![usize::MAX; nc];
        let mut pd = pts.clone();
        for nodes in &nodes_of {
            for &nn in nodes {
                for &r in &self.node_rows[nn] {
                    row_node[r] = nn;
                }
            }
            for k in 0..2 {
                for &nn in nodes {
                    pd[nn][k].d = 1.0;
                }
                let (r, _) = self.eval(&pd, &wd, 1.0, false);
                for &nn in nodes {
                    pd[nn][k].d = 0.0;
                }
                for c in 0..nc {
                    let nn = row_node[c];
                    if nn == usize::MAX {
                        continue;
                    }
                    let s = lambda[3 * c] * r[3 * c].d
                        + lambda[3 * c + 1] * r[3 * c + 1].d
                        + lambda[3 * c + 2] * r[3 * c + 2].d;
                    dj_dx[nn][k] += s;
                }
            }
            for &nn in nodes {
                for &r in &self.node_rows[nn] {
                    row_node[r] = usize::MAX;
                }
            }
        }
        // ∂J/∂x: one dual pass per coordinate of the nodes of the cells near the objective patches
        let mut onodes: Vec<usize> = obj_cells.iter().flat_map(|&c| m.cell_nodes[c].iter().copied()).collect();
        onodes.sort_unstable();
        onodes.dedup();
        for nn in onodes {
            for k in 0..2 {
                pd[nn][k].d = 1.0;
                let (_, j) = self.eval(&pd, &wd, 1.0, true);
                pd[nn][k].d = 0.0;
                dj_dx[nn][k] += j.d;
            }
        }
        Ok(Sensitivity { objective, adjoint: lambda, dj_dx })
    }

    /// Directional derivative dJ/dx · ẋ of a converged state for node velocities `xdot` [m per unit
    /// design change], from one dual evaluation: ∂J/∂x ẋ + λᵀ (∂R/∂x ẋ).
    pub fn directional(&self, sens: &Sensitivity, xdot: &[V3]) -> f64 {
        let pd: Vec<[Dual; 2]> =
            self.points.iter().zip(xdot).map(|(p, d)| [Dual::new(p[0], d[0]), Dual::new(p[1], d[1])]).collect();
        let (r, j) = self.eval(&pd, &self.state_dual(), 1.0, true);
        j.d + r.iter().zip(&sens.adjoint).map(|(a, l)| a.d * l).sum::<f64>()
    }

    /// Objective after moving the nodes to `pts` and re-solving the primal from the current state
    /// (finite-difference checks, line searches); the problem keeps the new points and state.
    pub fn objective_at(&mut self, pts: &[V3], max_iter: usize, tol: f64) -> Result<f64, String> {
        self.points = pts.to_vec();
        self.solve(max_iter, tol, false)?;
        Ok(self.objective_value())
    }

    /// Normal shape sensitivity at the nodes of a patch: dJ/dx_n · n̂_n with the area-weighted node
    /// normal n̂ pointing out of the fluid [J-unit / m]. Returns (node, value) pairs; a positive value
    /// means that moving the boundary outwards (enlarging the fluid domain) increases J.
    pub fn surface_sensitivity(&self, sens: &Sensitivity, patch: usize) -> Vec<(usize, f64)> {
        let m = &self.mesh;
        let mut nrm: std::collections::BTreeMap<usize, V3> = std::collections::BTreeMap::new();
        for f in m.patches[patch].faces() {
            for &n in &m.face_nodes[f] {
                let e = nrm.entry(n).or_insert([0.0; 3]);
                e[0] += m.sf[f][0];
                e[1] += m.sf[f][1];
            }
        }
        nrm.into_iter()
            .map(|(n, s)| {
                let l = (s[0] * s[0] + s[1] * s[1]).sqrt().max(1e-300);
                (n, (sens.dj_dx[n][0] * s[0] + sens.dj_dx[n][1] * s[1]) / l)
            })
            .collect()
    }

    /// Velocity components and pressure [Pa] per cell.
    pub fn fields(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let nc = self.mesh.n_cells();
        (
            (0..nc).map(|c| self.state[3 * c]).collect(),
            (0..nc).map(|c| self.state[3 * c + 1]).collect(),
            (0..nc).map(|c| self.rho * self.state[3 * c + 2]).collect(),
        )
    }
}

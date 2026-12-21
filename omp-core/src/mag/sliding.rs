//! Fixed-topology 1D/2D circular & linear air-gap sliding-band mortar / Lagrange-multiplier coupling.
//!
//! Couples a stationary stator [`Fem2dModel`] and a moving rotor/mover [`Fem2dModel`] across a
//! circular or linear sliding interface $\Gamma_s$ using exact segment-intersection 1D mortar
//! projection:
//! $$\int_{\Gamma_s} \psi_k(\theta)\,\left[A_z^{(1)}(\theta) - \sigma_{\text{per}}^m A_z^{(2)}(\theta - \theta_{\text{rot}})\right] d\Gamma = 0.$$
//!
//! Because both sub-meshes keep fixed topology across every rotor angle / linear stroke, torque
//! and force waveforms $T(\theta), F(x)$ are completely free of remeshing sawtooth noise.

use super::fem2d::{
    Fem2dHarmonicSolution, Fem2dModel, Fem2dSolution, HarmonicExcitation, TransientExcitation, edge1d_quad5, mix_u64,
    shape_edge2, shape_edge3,
};
use super::linalg::{SolveSymmetry, SparseComplexCache, SparseRealCache};
use super::{NU0, sweep_worker_count};
use crate::circuit::engine::Coef;
use crate::exec::{ParSparseLlt as Llt, ParSparseLu as Lu, ParSymbolicLlt as SymbolicLlt, ParSymbolicLu as SymbolicLu};
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, MatMut, Side};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Geometry and periodicity of a 1D/2D sliding air-gap interface.
#[derive(Clone, Debug)]
pub enum SlidingGeometry {
    /// Circular air-gap band of radius `radius` [m] centered at `center` [m].
    /// `period_rad` is $2\pi$ for a full 360° model, or $2\pi / N_{\text{sym}}$ for a sector model.
    Circular { center: [f64; 2], radius: f64, period_rad: f64, anti_periodic: bool },
    /// Linear sliding interface through `origin` along unit `tangent` direction.
    /// Optional `period_len` enables periodic wrapping across sector ends.
    Linear { origin: [f64; 2], tangent: [f64; 2], period_len: Option<f64>, anti_periodic: bool },
}

/// Interface edge lists `[n0, n1, mid_or_u32max]` on both sides of the air gap.
#[derive(Clone, Debug)]
pub struct SlidingInterface {
    pub geom: SlidingGeometry,
    pub stator_edges: Vec<[u32; 3]>,
    pub rotor_edges: Vec<[u32; 3]>,
}

/// Pre-assembled 1D mortar projection blocks $\mathbf{M} \mathbf{a}_1 - \mathbf{D} \mathbf{a}_2 = \mathbf{f}_{\text{c}}$
/// over free DOFs of stator and rotor.
#[derive(Clone, Debug)]
pub struct MortarCoupling {
    /// Triplets for $\mathbf{M}$ of shape `(n_mult, n_free_stator)`.
    pub m_trips: Vec<(usize, usize, f64)>,
    /// Triplets for $\mathbf{D}$ of shape `(n_mult, n_free_rotor)`.
    pub d_trips: Vec<(usize, usize, f64)>,
    /// Fixed-Dirichlet offset `rhs_c = D * a2_fixed - M * a1_fixed` (constraint: `M a1 - D a2 = rhs_c`).
    pub rhs_c: Vec<f64>,
    /// Inactive multiplier row indices (e.g. non-overlapping linear mover ends) pinned via $\lambda_k = 0$.
    pub inactive_rows: Vec<usize>,
    pub n_mult: usize,
}

/// Combined solution of a sliding-band 2D model.
#[derive(Clone, Debug)]
pub struct SlidingSolution {
    pub stator: Fem2dSolution,
    pub rotor: Fem2dSolution,
    pub multipliers: Vec<f64>,
    pub shift: f64,
    pub newton_iters: usize,
}

/// Combined harmonic MQS solution of a sliding-band 2D model.
#[derive(Clone, Debug)]
pub struct SlidingHarmonicSolution {
    pub stator: Fem2dHarmonicSolution,
    pub rotor: Fem2dHarmonicSolution,
    pub multipliers: Vec<C64>,
    pub shift: f64,
}

/// Parameterized 1D boundary segment `[s0, s1]` in reference frame.
#[derive(Clone, Debug)]
struct ParamSeg {
    s0: f64,
    s1: f64,
    nodes: Vec<usize>,
    is_tri6: bool,
}

impl SlidingGeometry {
    fn period(&self) -> Option<f64> {
        match *self {
            SlidingGeometry::Circular { period_rad, .. } => Some(period_rad),
            SlidingGeometry::Linear { period_len, .. } => period_len,
        }
    }

    fn anti(&self) -> bool {
        match *self {
            SlidingGeometry::Circular { anti_periodic, .. } => anti_periodic,
            SlidingGeometry::Linear { anti_periodic, .. } => anti_periodic,
        }
    }

    fn metric_scale(&self) -> f64 {
        match *self {
            SlidingGeometry::Circular { radius, .. } => radius.max(1e-12),
            SlidingGeometry::Linear { .. } => 1.0,
        }
    }

    fn param_of(&self, pt: [f64; 2]) -> f64 {
        match *self {
            SlidingGeometry::Circular { center, period_rad, .. } => {
                let mut th = (pt[1] - center[1]).atan2(pt[0] - center[0]);
                if th < 0.0 {
                    th += 2.0 * PI;
                }
                if period_rad > 0.0 {
                    th = th.rem_euclid(period_rad);
                }
                th
            }
            SlidingGeometry::Linear { origin, tangent, .. } => {
                let l = tangent[0].hypot(tangent[1]).max(1e-12);
                ((pt[0] - origin[0]) * tangent[0] + (pt[1] - origin[1]) * tangent[1]) / l
            }
        }
    }
}

fn build_param_segs(
    geom: &SlidingGeometry,
    nodes: &[[f64; 2]],
    edges: &[[u32; 3]],
    is_tri6_mesh: bool,
) -> Vec<ParamSeg> {
    let period = geom.period();
    let mut segs = Vec::with_capacity(edges.len());
    for &ed in edges {
        let is_q = ed[2] != u32::MAX && is_tri6_mesh;
        let idx = if is_q {
            vec![ed[0] as usize, ed[1] as usize, ed[2] as usize]
        } else {
            vec![ed[0] as usize, ed[1] as usize]
        };
        let mut s0 = geom.param_of(nodes[idx[0]]);
        let mut s1 = geom.param_of(nodes[idx[1]]);
        if let Some(p) = period {
            // Unwrap s1 across periodic cut so |s1 - s0| <= p/2
            let diff = s1 - s0;
            if diff > 0.5 * p {
                s1 -= p;
            } else if diff < -0.5 * p {
                s1 += p;
            }
            if s1 < s0 {
                // Reverse orientation so s0 < s1
                let rev_nodes = if is_q { vec![idx[1], idx[0], idx[2]] } else { vec![idx[1], idx[0]] };
                std::mem::swap(&mut s0, &mut s1);
                segs.push(ParamSeg { s0, s1, nodes: rev_nodes, is_tri6: is_q });
                continue;
            }
        } else if s1 < s0 {
            let rev_nodes = if is_q { vec![idx[1], idx[0], idx[2]] } else { vec![idx[1], idx[0]] };
            std::mem::swap(&mut s0, &mut s1);
            segs.push(ParamSeg { s0, s1, nodes: rev_nodes, is_tri6: is_q });
            continue;
        }
        segs.push(ParamSeg { s0, s1, nodes: idx, is_tri6: is_q });
    }
    segs
}

/// Assembles 1D exact segment-intersection mortar matrices `M` and `D` at displacement/angle `shift`.
///
/// For circular interfaces, `shift` is rotor rotation angle $\theta_{\text{rot}}$ [rad];
/// for linear interfaces, `shift` is mover displacement $\Delta s$ [m].
pub fn assemble_mortar(
    stator: &Fem2dModel,
    rotor: &Fem2dModel,
    interface: &SlidingInterface,
    shift: f64,
) -> Result<MortarCoupling, String> {
    let segs1 = build_param_segs(&interface.geom, &stator.nodes, &interface.stator_edges, stator.is_tri6);
    let segs2 = build_param_segs(&interface.geom, &rotor.nodes, &interface.rotor_edges, rotor.is_tri6);
    assemble_mortar_segs(stator, rotor, interface, &segs1, &segs2, shift)
}

fn assemble_mortar_segs(
    stator: &Fem2dModel,
    rotor: &Fem2dModel,
    interface: &SlidingInterface,
    segs1: &[ParamSeg],
    segs2: &[ParamSeg],
    shift: f64,
) -> Result<MortarCoupling, String> {
    // Assign multiplier rows to free rotor DOFs appearing on rotor interface segments
    let mut mult_of_dof: HashMap<usize, usize> = HashMap::new();
    let mut n_mult = 0usize;
    for s2 in segs2 {
        for &n in &s2.nodes {
            if let Some(d2) = rotor.dof_map.dof[n] {
                mult_of_dof.entry(d2).or_insert_with(|| {
                    let id = n_mult;
                    n_mult += 1;
                    id
                });
            }
        }
    }

    let mut d_trips: Vec<(usize, usize, f64)> = Vec::with_capacity(segs2.len() * 9);
    let mut m_trips: Vec<(usize, usize, f64)> = Vec::with_capacity(segs2.len() * 12);
    let mut rhs_c = vec![0.0; n_mult];
    let mut row_has_master = vec![false; n_mult];
    let mut row_has_diag = vec![false; n_mult];

    let gp = edge1d_quad5();
    let metric = interface.geom.metric_scale();
    let period = interface.geom.period();
    let anti = interface.geom.anti();

    // Split a shifted segment [a, b] into pieces within [0, P] with wrap index k
    let wrap_pieces = |a: f64, b: f64| -> Vec<(f64, f64, f64, f64, f64)> {
        match period {
            None => vec![(a, b, a, b, 1.0)],
            Some(p) => {
                let k0 = (a / p).floor() as i64;
                let k1 = ((b - 1e-14 * p) / p).floor() as i64;
                let mut out = Vec::new();
                for k in k0..=k1 {
                    let shift_k = (k as f64) * p;
                    let lo = (a - shift_k).max(0.0);
                    let hi = (b - shift_k).min(p);
                    if hi > lo + 1e-14 * p {
                        let sgn = if anti && (k.rem_euclid(2) == 1) { -1.0 } else { 1.0 };
                        out.push((lo, hi, a - shift_k, b - shift_k, sgn));
                    }
                }
                out
            }
        }
    };

    // Unwrapped stator pieces in [0, P], sorted by `lo` for O(N2 log N1) interval intersection
    let mut stator_pieces: Vec<(f64, f64, f64, f64, f64, &ParamSeg)> = Vec::with_capacity(segs1.len() + 4);
    let mut max_len1 = 0.0f64;
    for s1 in segs1 {
        for (lo, hi, ra, rb, sgn) in wrap_pieces(s1.s0, s1.s1) {
            max_len1 = max_len1.max(hi - lo);
            stator_pieces.push((lo, hi, ra, rb, sgn, s1));
        }
    }
    stator_pieces.sort_by(|a, b| a.0.total_cmp(&b.0));

    let scale_p = period.unwrap_or(1.0);
    let tol_p = 1e-14 * scale_p;

    for s2 in segs2 {
        let len2 = s2.s1 - s2.s0;
        if len2 <= 1e-18 {
            continue;
        }
        let a2_shift = s2.s0 + shift;
        let b2_shift = s2.s1 + shift;
        for (lo2, hi2, ra2, rb2, sgn2) in wrap_pieces(a2_shift, b2_shift) {
            // Self-side D matrix integrated over [lo2, hi2]
            let sub_len2 = (hi2 - lo2) * metric;
            for &(tq, wq) in &gp {
                let sq = lo2 + tq * (hi2 - lo2);
                let xi2 = (sq - ra2) / (rb2 - ra2);
                let n2 = if s2.is_tri6 {
                    shape_edge3(xi2).0
                } else {
                    let s = shape_edge2(xi2).0;
                    [s[0], s[1], 0.0]
                };
                let wt = wq * sub_len2;
                for (a, &na) in s2.nodes.iter().enumerate() {
                    let Some(da) = rotor.dof_map.dof[na] else {
                        continue;
                    };
                    let row = mult_of_dof[&da];
                    let sa = rotor.dof_map.sgn[na] * sgn2;
                    for (b, &nb) in s2.nodes.iter().enumerate() {
                        let val = wt * sa * n2[a] * (sgn2 * n2[b]);
                        if let Some(db) = rotor.dof_map.dof[nb] {
                            let sb = rotor.dof_map.sgn[nb];
                            d_trips.push((row, db, val * sb));
                            if row == mult_of_dof.get(&db).copied().unwrap_or(usize::MAX) {
                                row_has_diag[row] = true;
                            }
                        } else {
                            rhs_c[row] += val * rotor.dof_map.fixed_val[nb];
                        }
                    }
                }
            }

            // Cross-side M matrix against overlapping stator pieces via sorted interval scan
            let start_lo = lo2 - max_len1 - tol_p;
            let start_idx = stator_pieces.partition_point(|p| p.0 < start_lo);
            for &(lo1, hi1, ra1, rb1, sgn1, s1) in &stator_pieces[start_idx..] {
                if lo1 >= hi2 - tol_p {
                    break;
                }
                let lo = lo2.max(lo1);
                let hi = hi2.min(hi1);
                if hi <= lo + tol_p {
                    continue;
                }
                let sub_len = (hi - lo) * metric;
                if sub_len <= 1e-18 {
                    continue;
                }
                for &(tq, wq) in &gp {
                    let sq = lo + tq * (hi - lo);
                    let xi2 = (sq - ra2) / (rb2 - ra2);
                    let xi1 = (sq - ra1) / (rb1 - ra1);
                    let n2 = if s2.is_tri6 {
                        shape_edge3(xi2).0
                    } else {
                        let s = shape_edge2(xi2).0;
                        [s[0], s[1], 0.0]
                    };
                    let n1 = if s1.is_tri6 {
                        shape_edge3(xi1).0
                    } else {
                        let s = shape_edge2(xi1).0;
                        [s[0], s[1], 0.0]
                    };
                    let wt = wq * sub_len;
                    for (a, &na) in s2.nodes.iter().enumerate() {
                        let Some(da) = rotor.dof_map.dof[na] else {
                            continue;
                        };
                        let row = mult_of_dof[&da];
                        let sa = rotor.dof_map.sgn[na] * sgn2;
                        for (b, &nb) in s1.nodes.iter().enumerate() {
                            let val = wt * sa * n2[a] * (sgn1 * n1[b]);
                            if let Some(db) = stator.dof_map.dof[nb] {
                                let sb = stator.dof_map.sgn[nb];
                                m_trips.push((row, db, val * sb));
                                row_has_master[row] = true;
                            } else {
                                rhs_c[row] -= val * stator.dof_map.fixed_val[nb];
                            }
                        }
                    }
                }
            }
        }
    }

    let mut inactive_rows = Vec::new();
    for r in 0..n_mult {
        if !row_has_diag[r] || !row_has_master[r] {
            inactive_rows.push(r);
        }
    }

    Ok(MortarCoupling { m_trips, d_trips, rhs_c, inactive_rows, n_mult })
}

#[derive(Clone, Copy, Debug)]
enum SlotTarget {
    Ignore,
    II(usize),
    IB(usize, usize),
    BI(usize, usize),
    BB(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct ElemSlotOp {
    target: SlotTarget,
    sgn: f64,
}

#[derive(Clone, Copy, Debug)]
struct ConstSlotOp {
    target: SlotTarget,
    val: f64,
}

#[derive(Clone, Debug)]
struct SubdomainPlan {
    ep: u64,
    include_mass: bool,
    nf: usize,
    ngs: usize,
    ni: usize,
    nloc_stride: usize,
    i_dofs: Vec<usize>,
    gap_dofs: Vec<usize>,
    dof_to_pos: Vec<(bool, usize)>,
    csc_ii_template: SparseColMat<usize, f64>,
    sym_llt: Option<SymbolicLlt>,
    sym_lu: Option<SymbolicLu>,
    elem_slots: Vec<ElemSlotOp>,
    robin_slots: Vec<ConstSlotOp>,
    mass_slots: Vec<ConstSlotOp>,
}

#[derive(Clone, Debug)]
struct SubdomainWorkspace {
    r_i: Vec<f64>,
    r_b: Vec<f64>,
    csc_ii: SparseColMat<usize, f64>,
    a_ib: Mat<f64>,
    a_bi_nz: Vec<(usize, usize, f64)>,
    a_bb: Mat<f64>,
    x_sub: Vec<f64>,
}

enum InteriorFactor {
    Empty,
    Llt(Llt<f64>),
    Lu(Lu<f64>),
}

impl InteriorFactor {
    #[inline]
    fn solve_mat(&self, rhs: &Mat<f64>) -> Mat<f64> {
        match self {
            InteriorFactor::Empty => Mat::zeros(0, rhs.ncols()),
            InteriorFactor::Llt(llt) => llt.solve(rhs),
            InteriorFactor::Lu(lu) => lu.solve(rhs),
        }
    }

    #[inline]
    fn solve_vec_into(&self, r_i: &[f64]) -> Vec<f64> {
        if r_i.is_empty() {
            return Vec::new();
        }
        let mut y = r_i.to_vec();
        let view = MatMut::from_column_major_slice_mut(&mut y, r_i.len(), 1);
        match self {
            InteriorFactor::Empty => {}
            InteriorFactor::Llt(llt) => llt.solve_in_place(view),
            InteriorFactor::Lu(lu) => lu.solve_in_place(view),
        }
        y
    }
}

struct SubdomainSchurFactors {
    key: u64,
    ni: usize,
    nb: usize,
    factor: InteriorFactor,
    w_ib: Mat<f64>,
    a_bi_nz: Vec<(usize, usize, f64)>,
    k_gamma: Mat<f64>,
}

impl SubdomainSchurFactors {
    fn condense_rhs(&self, r_i: &[f64], r_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let y_i = self.factor.solve_vec_into(r_i);
        let mut r_g = r_b.to_vec();
        for &(b, i, v) in &self.a_bi_nz {
            r_g[b] -= v * y_i[i];
        }
        (y_i, r_g)
    }

    fn recover_interior(&self, y_i: &[f64], du_b: &[f64]) -> Vec<f64> {
        let mut du_i = vec![0.0; self.ni];
        for i in 0..self.ni {
            du_i[i] = -y_i[i];
        }
        for c in 0..self.nb {
            let dc = du_b[c];
            if dc != 0.0 {
                for i in 0..self.ni {
                    du_i[i] -= self.w_ib[(i, c)] * dc;
                }
            }
        }
        du_i
    }
}

struct SubdomainSchurSlot {
    plan: SubdomainPlan,
    ws: SubdomainWorkspace,
    factors: Option<SubdomainSchurFactors>,
}

impl Clone for SubdomainSchurSlot {
    fn clone(&self) -> Self {
        Self {
            plan: self.plan.clone(),
            ws: SubdomainWorkspace {
                r_i: self.ws.r_i.clone(),
                r_b: self.ws.r_b.clone(),
                csc_ii: self.plan.csc_ii_template.clone(),
                a_ib: Mat::zeros(self.ws.a_ib.nrows(), self.ws.a_ib.ncols()),
                a_bi_nz: Vec::new(),
                a_bb: Mat::zeros(self.ws.a_bb.nrows(), self.ws.a_bb.ncols()),
                x_sub: Vec::new(),
            },
            factors: None,
        }
    }
}

struct ComplexSubdomainSlot {
    ep: u64,
    ni: usize,
    ngs: usize,
    i_dofs: Vec<usize>,
    dof_to_pos: Vec<(bool, usize)>,
    csc_ii: SparseColMat<usize, C64>,
    sym_lu: Option<SymbolicLu>,
    ii_slots: Vec<(usize, usize, usize)>,
    // Cached complex Schur condensation for fixed `(omega, subdomain params)` across rotor angles
    harm_key: u64,
    lu_ii: Option<Lu<C64>>,
    w_ib: Mat<C64>,
    a_bi_nz: Vec<(usize, usize, C64)>,
    k_gamma: Mat<C64>,
}

impl Clone for ComplexSubdomainSlot {
    fn clone(&self) -> Self {
        Self {
            ep: self.ep,
            ni: self.ni,
            ngs: self.ngs,
            i_dofs: self.i_dofs.clone(),
            dof_to_pos: self.dof_to_pos.clone(),
            csc_ii: self.csc_ii.clone(),
            sym_lu: self.sym_lu.clone(),
            ii_slots: self.ii_slots.clone(),
            harm_key: 0,
            lu_ii: None,
            w_ib: Mat::zeros(0, 0),
            a_bi_nz: Vec::new(),
            k_gamma: Mat::zeros(0, 0),
        }
    }
}

#[derive(Clone, Default)]
struct SlidingSchurCache {
    real_stator: Option<SubdomainSchurSlot>,
    real_rotor: Option<SubdomainSchurSlot>,
    cplx_stator: Option<ComplexSubdomainSlot>,
    cplx_rotor: Option<ComplexSubdomainSlot>,
}

impl std::fmt::Debug for SlidingSchurCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SlidingSchurCache")
    }
}

#[inline]
fn find_csc_slot<T>(csc: &SparseColMat<usize, T>, r: usize, c: usize) -> usize {
    let sym = csc.symbolic();
    let range = sym.col_range(c);
    let rows = &sym.row_idx()[range.clone()];
    let pos = if rows.len() <= 16 {
        rows.iter().position(|&row| row == r).expect("row present in CSC")
    } else {
        rows.binary_search(&r).expect("row present in CSC")
    };
    range.start + pos
}

fn build_subdomain_plan(
    m: &Fem2dModel,
    ep: u64,
    gap_dofs: &[usize],
    include_mass: bool,
) -> Result<SubdomainPlan, String> {
    let nf = m.dof_map.n_free;
    let ngs = gap_dofs.len();
    let mut is_b = vec![false; nf];
    let mut dof_to_pos = vec![(false, 0usize); nf];
    for (b, &d) in gap_dofs.iter().enumerate() {
        is_b[d] = true;
        dof_to_pos[d] = (true, b);
    }
    let mut i_dofs = Vec::with_capacity(nf.saturating_sub(ngs));
    for d in 0..nf {
        if !is_b[d] {
            dof_to_pos[d] = (false, i_dofs.len());
            i_dofs.push(d);
        }
    }
    let ni = i_dofs.len();

    let (csc_ii_template, sym_llt) = if ni > 0 {
        let mut ii_trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(
            ni + m.elems.len() * 9 + m.robin_trips.len() + if include_mass { m.mass_trips.len() } else { 0 },
        );
        for i in 0..ni {
            ii_trips.push(Triplet::new(i, i, 0.0));
        }
        for elem in &m.elems {
            for &na in elem {
                if let Some(da) = m.dof_map.dof[na]
                    && !is_b[da]
                {
                    let ri = dof_to_pos[da].1;
                    for &nb in elem {
                        if let Some(db) = m.dof_map.dof[nb]
                            && !is_b[db]
                        {
                            ii_trips.push(Triplet::new(ri, dof_to_pos[db].1, 0.0));
                        }
                    }
                }
            }
        }
        for &(r, c, _) in &m.robin_trips {
            if !is_b[r] && !is_b[c] {
                ii_trips.push(Triplet::new(dof_to_pos[r].1, dof_to_pos[c].1, 0.0));
            }
        }
        if include_mass {
            for &(r, c, _) in &m.mass_trips {
                if !is_b[r] && !is_b[c] {
                    ii_trips.push(Triplet::new(dof_to_pos[r].1, dof_to_pos[c].1, 0.0));
                }
            }
        }
        let csc = SparseColMat::<usize, f64>::try_new_from_triplets(ni, ni, &ii_trips)
            .map_err(|e| format!("interior CSC assembly failed: {e:?}"))?;
        let sym_llt = SymbolicLlt::try_new(csc.symbolic(), Side::Lower).ok();
        (csc, sym_llt)
    } else {
        let empty: Vec<Triplet<usize, usize, f64>> = Vec::new();
        let csc = SparseColMat::<usize, f64>::try_new_from_triplets(0, 0, &empty)
            .map_err(|e| format!("empty CSC failed: {e:?}"))?;
        (csc, None)
    };

    let resolve = |da: usize, db: usize| -> SlotTarget {
        match (dof_to_pos[da], dof_to_pos[db]) {
            ((false, ri), (false, ci)) => SlotTarget::II(find_csc_slot(&csc_ii_template, ri, ci)),
            ((false, ri), (true, cb)) => SlotTarget::IB(ri, cb),
            ((true, rb), (false, ci)) => SlotTarget::BI(rb, ci),
            ((true, rb), (true, cb)) => SlotTarget::BB(rb, cb),
        }
    };

    let nloc_stride = if m.is_tri6 { 6 } else { 3 };
    let mut elem_slots = Vec::with_capacity(m.elems.len() * nloc_stride * nloc_stride);
    for elem in &m.elems {
        let nloc = elem.len();
        for a in 0..nloc {
            let da_opt = m.dof_map.dof[elem[a]];
            let sa = m.dof_map.sgn[elem[a]];
            for b in 0..nloc {
                if let (Some(da), Some(db)) = (da_opt, m.dof_map.dof[elem[b]]) {
                    elem_slots.push(ElemSlotOp { target: resolve(da, db), sgn: sa * m.dof_map.sgn[elem[b]] });
                } else {
                    elem_slots.push(ElemSlotOp { target: SlotTarget::Ignore, sgn: 0.0 });
                }
            }
        }
    }

    let robin_slots = m.robin_trips.iter().map(|&(r, c, v)| ConstSlotOp { target: resolve(r, c), val: v }).collect();

    let mass_slots = if include_mass {
        m.mass_trips.iter().map(|&(r, c, v)| ConstSlotOp { target: resolve(r, c), val: v }).collect()
    } else {
        Vec::new()
    };

    Ok(SubdomainPlan {
        ep,
        include_mass,
        nf,
        ngs,
        ni,
        nloc_stride,
        i_dofs,
        gap_dofs: gap_dofs.to_vec(),
        dof_to_pos,
        csc_ii_template,
        sym_llt,
        sym_lu: None,
        elem_slots,
        robin_slots,
        mass_slots,
    })
}

fn subdomain_cache_key(
    m: &Fem2dModel,
    ep: u64,
    n_v: usize,
    v_idx: &[Option<usize>],
    a0: f64,
    is_transient: bool,
) -> u64 {
    let mut h = mix_u64(ep, is_transient as u64);
    h = mix_u64(h, n_v as u64);
    let a0_eff = if is_transient && (!m.mass_trips.is_empty() || n_v > 0) { a0.to_bits() } else { 0 };
    h = mix_u64(h, a0_eff);
    let mut reg_mix = 0u64;
    for (&rid, rp) in &m.regions {
        let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
        rh = mix_u64(rh, rp.effective_sigma().to_bits());
        reg_mix ^= rh;
    }
    h = mix_u64(h, reg_mix);
    for (wk, w) in m.windings.iter().enumerate() {
        let is_v = v_idx.get(wk).copied().flatten().is_some() as u64;
        h = mix_u64(h, ((wk as u64) << 1) | is_v);
        if is_v != 0 {
            h = mix_u64(h, w.resistance_at_temp().to_bits());
            h = mix_u64(h, w.l_end.to_bits());
        }
    }
    h
}

fn assemble_subdomain_real(
    m: &Fem2dModel,
    slot: &mut SubdomainSchurSlot,
    x_global: &[f64],
    a_off: usize,
    v_idx_global: &[Option<usize>],
    n_v: usize,
    static_rhs: Option<&[f64]>,
    transient: Option<(Coef, &[TransientExcitation], &[f64], &[f64])>,
    with_tangent: bool,
) -> Result<(), String> {
    let plan = &slot.plan;
    let ws = &mut slot.ws;
    let nf = plan.nf;
    let ni = plan.ni;
    let nb = plan.ngs + n_v;
    let stride = plan.nloc_stride;

    ws.x_sub.resize(nf + n_v, 0.0);
    ws.x_sub[..nf].copy_from_slice(&x_global[a_off..a_off + nf]);
    let mut v_cursor = 0usize;
    let mut v_local_pos = vec![None; m.windings.len()];
    for (wk, vi_opt) in v_idx_global.iter().enumerate() {
        if let Some(vg) = vi_opt {
            ws.x_sub[nf + v_cursor] = x_global[*vg];
            v_local_pos[wk] = Some(plan.ngs + v_cursor);
            v_cursor += 1;
        }
    }

    if ws.r_i.len() != ni {
        ws.r_i.resize(ni, 0.0);
    }
    ws.r_i.fill(0.0);
    if ws.r_b.len() != nb {
        ws.r_b.resize(nb, 0.0);
    }
    ws.r_b.fill(0.0);

    for (d, &nrhs) in m.neumann_rhs.iter().enumerate() {
        let (is_b, pos) = plan.dof_to_pos[d];
        if is_b {
            ws.r_b[pos] -= nrhs;
        } else {
            ws.r_i[pos] -= nrhs;
        }
    }
    for &(r, c, v) in &m.robin_trips {
        let val = v * ws.x_sub[c];
        let (is_b, pos) = plan.dof_to_pos[r];
        if is_b {
            ws.r_b[pos] += val;
        } else {
            ws.r_i[pos] += val;
        }
    }
    if let Some(f_rhs) = static_rhs {
        for (d, &fv) in f_rhs.iter().enumerate() {
            let (is_b, pos) = plan.dof_to_pos[d];
            if is_b {
                ws.r_b[pos] -= fv;
            } else {
                ws.r_i[pos] -= fv;
            }
        }
    }

    let a_full = m.dof_map.expand(&ws.x_sub[..nf]);
    let elem_out = m.eval_magnetic_elems(&a_full, with_tangent, false)?;

    for (ei, elem) in m.elems.iter().enumerate() {
        let (re, _, _) = &elem_out[ei];
        for (a, &na) in elem.iter().enumerate() {
            if let Some(da) = m.dof_map.dof[na] {
                let contrib = m.dof_map.sgn[na] * re[a];
                let (is_b, pos) = plan.dof_to_pos[da];
                if is_b {
                    ws.r_b[pos] += contrib;
                } else {
                    ws.r_i[pos] += contrib;
                }
            }
        }
    }

    if with_tangent {
        if ni > 0 {
            let (_, vals) = ws.csc_ii.parts_mut();
            vals.fill(0.0);
        }
        if ws.a_ib.nrows() != ni || ws.a_ib.ncols() != nb {
            ws.a_ib = Mat::zeros(ni, nb);
        } else {
            for c in 0..nb {
                for r in 0..ni {
                    ws.a_ib[(r, c)] = 0.0;
                }
            }
        }
        ws.a_bi_nz.clear();
        if ws.a_bb.nrows() != nb || ws.a_bb.ncols() != nb {
            ws.a_bb = Mat::zeros(nb, nb);
        } else {
            for c in 0..nb {
                for r in 0..nb {
                    ws.a_bb[(r, c)] = 0.0;
                }
            }
        }

        let (_, ii_vals) = ws.csc_ii.parts_mut();
        let stamp_op = |target: SlotTarget,
                        val: f64,
                        ii_vals: &mut [f64],
                        a_ib: &mut Mat<f64>,
                        a_bi_nz: &mut Vec<(usize, usize, f64)>,
                        a_bb: &mut Mat<f64>| {
            match target {
                SlotTarget::Ignore => {}
                SlotTarget::II(s) => ii_vals[s] += val,
                SlotTarget::IB(i, b) => a_ib[(i, b)] += val,
                SlotTarget::BI(b, i) => a_bi_nz.push((b, i, val)),
                SlotTarget::BB(br, bc) => a_bb[(br, bc)] += val,
            }
        };

        for (ei, elem) in m.elems.iter().enumerate() {
            let (_, ke, _) = &elem_out[ei];
            let nloc = elem.len();
            let base = ei * stride * stride;
            for a in 0..nloc {
                for b in 0..nloc {
                    let op = plan.elem_slots[base + a * nloc + b];
                    if !matches!(op.target, SlotTarget::Ignore) {
                        stamp_op(
                            op.target,
                            op.sgn * ke[a * nloc + b],
                            ii_vals,
                            &mut ws.a_ib,
                            &mut ws.a_bi_nz,
                            &mut ws.a_bb,
                        );
                    }
                }
            }
        }
        for op in &plan.robin_slots {
            stamp_op(op.target, op.val, ii_vals, &mut ws.a_ib, &mut ws.a_bi_nz, &mut ws.a_bb);
        }
        if let Some((cf, _, _, _)) = transient {
            for op in &plan.mass_slots {
                stamp_op(op.target, cf.a0 * op.val, ii_vals, &mut ws.a_ib, &mut ws.a_bi_nz, &mut ws.a_bb);
            }
        }
    }

    if let Some((cf, exc_list, h_a, mh_free)) = transient {
        for (d, &mh) in mh_free.iter().enumerate() {
            let (is_b, pos) = plan.dof_to_pos[d];
            if is_b {
                ws.r_b[pos] += mh;
            } else {
                ws.r_i[pos] += mh;
            }
        }
        for &(r, c, v) in &m.mass_trips {
            let val = cf.a0 * v * ws.x_sub[c];
            let (is_b, pos) = plan.dof_to_pos[r];
            if is_b {
                ws.r_b[pos] += val;
            } else {
                ws.r_i[pos] += val;
            }
        }
        for (wk, w) in m.windings.iter().enumerate() {
            if w.solid {
                continue;
            }
            let cw = &m.compiled_windings[wk];
            let exc = exc_list.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
            let b_col = v_local_pos[wk];
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => ws.x_sub[nf + (b_col.unwrap() - plan.ngs)],
            };
            for arm in &cw.arms {
                for d in 0..nf {
                    let av = arm.vec_free[d];
                    if av != 0.0 {
                        let (is_b, pos) = plan.dof_to_pos[d];
                        if is_b {
                            ws.r_b[pos] -= cur * av;
                        } else {
                            ws.r_i[pos] -= cur * av;
                        }
                        if with_tangent && let Some(bc) = b_col {
                            if is_b {
                                ws.a_bb[(pos, bc)] -= av;
                            } else {
                                ws.a_ib[(pos, bc)] -= av;
                            }
                        }
                    }
                }
            }
            if let TransientExcitation::Voltage(vt) = exc {
                let bc = b_col.unwrap();
                let r_t = w.resistance_at_temp();
                let h_i = cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                let mut dpsi_dt = 0.0;
                for arm in &cw.arms {
                    for d in 0..nf {
                        let av = arm.vec_free[d];
                        if av != 0.0 {
                            dpsi_dt += m.depth * av * (cf.a0 * ws.x_sub[d] + h_a[d]);
                            if with_tangent {
                                let w_val = cf.a0 * m.depth * av;
                                let (is_b, pos) = plan.dof_to_pos[d];
                                if is_b {
                                    ws.a_bb[(bc, pos)] += w_val;
                                } else {
                                    ws.a_bi_nz.push((bc, pos, w_val));
                                }
                            }
                        }
                    }
                }
                ws.r_b[bc] += r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt - vt;
                if with_tangent {
                    ws.a_bb[(bc, bc)] += r_t + cf.a0 * w.l_end;
                }
            }
        }
    }
    Ok(())
}

fn factor_subdomain_schur(slot: &mut SubdomainSchurSlot, key: u64, nb: usize) -> Result<(), String> {
    let plan = &mut slot.plan;
    let ws = &slot.ws;
    let ni = plan.ni;

    if ni == 0 {
        slot.factors = Some(SubdomainSchurFactors {
            key,
            ni: 0,
            nb,
            factor: InteriorFactor::Empty,
            w_ib: Mat::zeros(0, nb),
            a_bi_nz: Vec::new(),
            k_gamma: ws.a_bb.clone(),
        });
        return Ok(());
    }

    let factor = if let Some(sym_llt) = plan.sym_llt.as_ref()
        && let Ok(llt) = Llt::try_new_with_symbolic(sym_llt.clone(), ws.csc_ii.as_ref(), Side::Lower)
    {
        InteriorFactor::Llt(llt)
    } else {
        if plan.sym_lu.is_none() {
            plan.sym_lu = Some(
                SymbolicLu::try_new(ws.csc_ii.symbolic()).map_err(|e| format!("interior symbolic LU failed: {e:?}"))?,
            );
        }
        let lu = Lu::try_new_with_symbolic(plan.sym_lu.as_ref().unwrap().clone(), ws.csc_ii.as_ref())
            .map_err(|e| format!("interior numeric LU failed: {e:?}"))?;
        InteriorFactor::Lu(lu)
    };

    let w_ib = factor.solve_mat(&ws.a_ib);
    let mut k_gamma = ws.a_bb.clone();
    for c in 0..nb {
        for &(b, i, v) in &ws.a_bi_nz {
            k_gamma[(b, c)] -= v * w_ib[(i, c)];
        }
    }
    slot.factors = Some(SubdomainSchurFactors { key, ni, nb, factor, w_ib, a_bi_nz: ws.a_bi_nz.clone(), k_gamma });
    Ok(())
}

struct EquilInterfaceSystem {
    s_mat: Mat<f64>,
    s_m: f64,
    k_scale: f64,
    inactive_mask: Vec<bool>,
}

impl EquilInterfaceSystem {
    fn build(
        f1: &SubdomainSchurFactors,
        f2: &SubdomainSchurFactors,
        mortar: &MortarCoupling,
        gap_s_pos: &HashMap<usize, usize>,
        gap_r_pos: &HashMap<usize, usize>,
    ) -> Self {
        let nb1 = f1.nb;
        let nb2 = f2.nb;
        let nm = mortar.n_mult;
        let n_if = nb1 + nb2 + nm;
        let mut inactive_mask = vec![false; nm];
        for &r in &mortar.inactive_rows {
            if r < nm {
                inactive_mask[r] = true;
            }
        }

        let mut k_scale = 1.0f64;
        for b in 0..nb1 {
            k_scale = k_scale.max(f1.k_gamma[(b, b)].abs());
        }
        for b in 0..nb2 {
            k_scale = k_scale.max(f2.k_gamma[(b, b)].abs());
        }
        let mut m_scale = 1.0e-30f64;
        for &(row, _, v) in &mortar.m_trips {
            if !inactive_mask[row] {
                m_scale = m_scale.max(v.abs());
            }
        }
        for &(row, _, v) in &mortar.d_trips {
            if !inactive_mask[row] {
                m_scale = m_scale.max(v.abs());
            }
        }
        let s_m = k_scale / m_scale;

        let mut s_mat = Mat::zeros(n_if, n_if);
        for c in 0..nb1 {
            for r in 0..nb1 {
                s_mat[(r, c)] = f1.k_gamma[(r, c)];
            }
        }
        for c in 0..nb2 {
            for r in 0..nb2 {
                s_mat[(nb1 + r, nb1 + c)] = f2.k_gamma[(r, c)];
            }
        }
        let off_m = nb1 + nb2;
        for &(row, col, v) in &mortar.m_trips {
            if !inactive_mask[row] {
                let b = gap_s_pos[&col];
                let sv = s_m * v;
                s_mat[(b, off_m + row)] += sv;
                s_mat[(off_m + row, b)] += sv;
            }
        }
        for &(row, col, v) in &mortar.d_trips {
            if !inactive_mask[row] {
                let b = gap_r_pos[&col];
                let sv = -s_m * v;
                s_mat[(nb1 + b, off_m + row)] += sv;
                s_mat[(off_m + row, nb1 + b)] += sv;
            }
        }
        for &r in &mortar.inactive_rows {
            s_mat[(off_m + r, off_m + r)] = k_scale;
        }
        Self { s_mat, s_m, k_scale, inactive_mask }
    }
}

/// Coupled 2D stator + rotor sliding-band solver supporting nonlinear static, transient MQS,
/// and time-harmonic MQS analyses without remeshing.
#[derive(Clone, Debug)]
pub struct SlidingModel2D {
    pub stator: Fem2dModel,
    pub rotor: Fem2dModel,
    pub interface: SlidingInterface,
    cache_real: SparseRealCache,
    cache_cplx: SparseComplexCache,
    schur: SlidingSchurCache,
    cached_segs1: Vec<ParamSeg>,
    cached_segs2: Vec<ParamSeg>,
    gap_stator_dofs: Vec<usize>,
    gap_stator_pos: HashMap<usize, usize>,
    gap_rotor_dofs: Vec<usize>,
    gap_rotor_pos: HashMap<usize, usize>,
    last_lam: Vec<f64>,
    rt_newton_tol: Option<f64>,
    avg_seg_param: f64,
    lagrange_scale: f64,
    fac_shift: f64,
    fac_key: Option<u64>,
    fac_reuse_steps: usize,
    last_step_factorizations: usize,
    total_factorizations: usize,
    prepared: bool,
    prepared_stator_epoch: u64,
    prepared_rotor_epoch: u64,
    epoch: u64,
}

impl SlidingModel2D {
    pub fn new(stator: Fem2dModel, rotor: Fem2dModel, interface: SlidingInterface) -> Self {
        Self {
            stator,
            rotor,
            interface,
            cache_real: SparseRealCache::default(),
            cache_cplx: SparseComplexCache::default(),
            schur: SlidingSchurCache::default(),
            cached_segs1: Vec::new(),
            cached_segs2: Vec::new(),
            gap_stator_dofs: Vec::new(),
            gap_stator_pos: HashMap::new(),
            gap_rotor_dofs: Vec::new(),
            gap_rotor_pos: HashMap::new(),
            last_lam: Vec::new(),
            rt_newton_tol: None,
            avg_seg_param: 0.0,
            lagrange_scale: NU0,
            fac_shift: 0.0,
            fac_key: None,
            fac_reuse_steps: 0,
            last_step_factorizations: 0,
            total_factorizations: 0,
            prepared: false,
            prepared_stator_epoch: 0,
            prepared_rotor_epoch: 0,
            epoch: 1,
        }
    }

    /// Number of sparse matrix factorizations performed during the most recent static/transient solve.
    pub fn last_step_factorizations(&self) -> usize {
        self.last_step_factorizations
    }

    /// Cumulative sparse matrix factorizations performed across all static/transient solves on this model.
    pub fn total_factorizations(&self) -> usize {
        self.total_factorizations
    }

    #[inline]
    fn shift_dist(&self, a: f64, b: f64) -> f64 {
        let d = (a - b).abs();
        if let Some(p) = self.interface.geom.period()
            && p > 0.0
        {
            let m = d.rem_euclid(p);
            m.min(p - m)
        } else {
            d
        }
    }

    /// Overrides the Newton-Raphson relative convergence tolerance on both subdomains and the coupled
    /// sliding interface (`None` restores the strict `1e-11` default). Intended solely for real-time fast profiles.
    pub fn set_rt_newton_tol(&mut self, tol: Option<f64>) {
        self.rt_newton_tol = tol.map(|t| t.clamp(1e-13, 1e-2));
        self.stator.set_rt_newton_tol(tol);
        self.rotor.set_rt_newton_tol(tol);
    }

    pub fn prepare(&mut self) -> Result<(), String> {
        self.stator.prepare()?;
        self.rotor.prepare()?;
        self.cached_segs1 = build_param_segs(
            &self.interface.geom,
            &self.stator.nodes,
            &self.interface.stator_edges,
            self.stator.is_tri6,
        );
        self.cached_segs2 =
            build_param_segs(&self.interface.geom, &self.rotor.nodes, &self.interface.rotor_edges, self.rotor.is_tri6);

        let mut segs1_sorted = self.cached_segs1.clone();
        segs1_sorted.sort_by(|a, b| a.s0.total_cmp(&b.s0));
        self.gap_stator_dofs.clear();
        self.gap_stator_pos.clear();
        let mut stator_dof_params: Vec<(f64, usize)> = Vec::new();
        for s in &segs1_sorted {
            for &n in &s.nodes {
                if let Some(d) = self.stator.dof_map.dof[n]
                    && self.gap_stator_pos.insert(d, 0).is_none()
                {
                    let param = self.interface.geom.param_of(self.stator.nodes[n]);
                    stator_dof_params.push((param, d));
                }
            }
        }
        // Sort strictly by circumferential angle / linear coordinate so tri6 mid-edge nodes and
        // periodic-cut wraps stay contiguous and `gap_band_pattern_for` hits `scatter_into_csc`
        // without mid-transient CSC pattern rebuilds.
        stator_dof_params.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        self.gap_stator_pos.clear();
        for (pos, &(_, d)) in stator_dof_params.iter().enumerate() {
            self.gap_stator_dofs.push(d);
            self.gap_stator_pos.insert(d, pos);
        }

        self.gap_rotor_dofs.clear();
        self.gap_rotor_pos.clear();
        let mut rotor_dof_params: Vec<(f64, usize)> = Vec::new();
        for s in &self.cached_segs2 {
            for &n in &s.nodes {
                if let Some(d) = self.rotor.dof_map.dof[n]
                    && self.gap_rotor_pos.insert(d, 0).is_none()
                {
                    let param = self.interface.geom.param_of(self.rotor.nodes[n]);
                    rotor_dof_params.push((param, d));
                }
            }
        }
        rotor_dof_params.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        self.gap_rotor_pos.clear();
        for (pos, &(_, d)) in rotor_dof_params.iter().enumerate() {
            self.gap_rotor_dofs.push(d);
            self.gap_rotor_pos.insert(d, pos);
        }

        self.schur = SlidingSchurCache::default();
        self.last_lam.clear();
        self.fac_key = None;
        self.fac_reuse_steps = 0;
        let metric = self.interface.geom.metric_scale();
        let mut param_sum = 0.0f64;
        let mut seg_cnt = 0usize;
        for s in &self.cached_segs2 {
            let dp = (s.s1 - s.s0).abs();
            if dp > 1e-18 {
                param_sum += dp;
                seg_cnt += 1;
            }
        }
        self.avg_seg_param = if seg_cnt > 0 { param_sum / (seg_cnt as f64) } else { 0.0 };
        let avg_seg_len = (self.avg_seg_param * metric).max(1e-9);
        self.lagrange_scale = NU0 / avg_seg_len;
        self.prepared_stator_epoch = self.stator.epoch;
        self.prepared_rotor_epoch = self.rotor.epoch;
        self.prepared = true;
        self.epoch += 1;
        Ok(())
    }

    fn ensure_prepared(&mut self) -> Result<(), String> {
        if !self.prepared
            || !self.stator.prepared
            || !self.rotor.prepared
            || self.stator.epoch != self.prepared_stator_epoch
            || self.rotor.epoch != self.prepared_rotor_epoch
        {
            self.prepare()?;
        }
        Ok(())
    }

    fn assemble_mortar_prepared(&self, shift: f64) -> Result<MortarCoupling, String> {
        assemble_mortar_segs(&self.stator, &self.rotor, &self.interface, &self.cached_segs1, &self.cached_segs2, shift)
    }

    /// Builds a narrow sliding-window gap sparsity pattern (`half_win = 8` for `ng > 24`) so small
    /// rotor motion steps scatter into a reused symbolic factorization without creating a dense
    /// `ng x ng` frontal clique in the sparse direct solver.
    fn gap_band_pattern_for(
        gap_stator_dofs: &[usize],
        gap_stator_pos: &HashMap<usize, usize>,
        mortar: &MortarCoupling,
        nf1: usize,
        nf2: usize,
    ) -> Vec<(usize, usize)> {
        let ng = gap_stator_dofs.len();
        let base_m = nf1 + nf2;
        if ng == 0 {
            return (0..mortar.n_mult).map(|r| (base_m + r, base_m + r)).collect();
        }
        let half_win = if ng <= 24 { ng / 2 } else { 8usize.min(ng / 2) };
        let span = (2 * half_win + 1).min(ng);
        let mut out = Vec::with_capacity(mortar.n_mult * span * 2 + mortar.n_mult);
        for r in 0..mortar.n_mult {
            out.push((base_m + r, base_m + r));
        }
        if span == ng {
            for r in 0..mortar.n_mult {
                for &sc in gap_stator_dofs {
                    out.push((sc, base_m + r));
                    out.push((base_m + r, sc));
                }
            }
            return out;
        }
        let mut seen_row = vec![false; mortar.n_mult];
        for &(row, col, _) in &mortar.m_trips {
            if seen_row[row] {
                continue;
            }
            if let Some(&idx) = gap_stator_pos.get(&col) {
                seen_row[row] = true;
                for delta in 0..span {
                    let k = (idx + ng + delta - half_win) % ng;
                    let sc = gap_stator_dofs[k];
                    out.push((sc, base_m + row));
                    out.push((base_m + row, sc));
                }
            }
        }
        out
    }

    #[inline]
    fn scale_saddle_neg_rhs(
        res: &[f64],
        base_m: usize,
        nm: usize,
        inactive_mask: &[bool],
        s_m: f64,
        k_scale: f64,
    ) -> Vec<f64> {
        let mut neg = Vec::with_capacity(res.len());
        for (idx, &v) in res.iter().enumerate() {
            if idx >= base_m && idx < base_m + nm {
                let r = idx - base_m;
                if inactive_mask[r] {
                    neg.push(-(k_scale / s_m) * v);
                } else {
                    neg.push(-s_m * v);
                }
            } else {
                neg.push(-v);
            }
        }
        neg
    }

    #[inline]
    fn unscale_saddle_dx(dx: &mut [f64], base_m: usize, nm: usize, s_m: f64) {
        for r in 0..nm {
            dx[base_m + r] *= s_m;
        }
    }

    fn run_real_schur_newton(
        &mut self,
        mortar: &MortarCoupling,
        x: &mut [f64],
        static_f1: Option<&[f64]>,
        static_f2: Option<&[f64]>,
        transient: Option<(Coef, &[TransientExcitation], &[TransientExcitation], &[f64], &[f64], &[f64], &[f64])>,
        v_idx1: &[Option<usize>],
        n_v1: usize,
        v_idx2: &[Option<usize>],
        n_v2: usize,
    ) -> Result<usize, String> {
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let base_v1 = nf1 + nf2 + nm;
        let base_v2 = base_v1 + n_v1;
        let n_tot = base_v2 + n_v2;
        let ngs1 = self.gap_stator_dofs.len();
        let ngs2 = self.gap_rotor_dofs.len();
        let is_transient = transient.is_some();
        let a0 = transient.map_or(0.0, |t| t.0.a0);

        let include_mass1 = is_transient && !self.stator.mass_trips.is_empty();
        let include_mass2 = is_transient && !self.rotor.mass_trips.is_empty();
        let ep1 = self.stator.epoch;
        let ep2 = self.rotor.epoch;

        if self.schur.real_stator.as_ref().is_none_or(|s| s.plan.ep != ep1 || s.plan.include_mass != include_mass1) {
            let plan = build_subdomain_plan(&self.stator, ep1, &self.gap_stator_dofs, include_mass1)?;
            let ni = plan.ni;
            let ws = SubdomainWorkspace {
                r_i: vec![0.0; ni],
                r_b: vec![0.0; ngs1 + n_v1],
                csc_ii: plan.csc_ii_template.clone(),
                a_ib: Mat::zeros(ni, ngs1 + n_v1),
                a_bi_nz: Vec::new(),
                a_bb: Mat::zeros(ngs1 + n_v1, ngs1 + n_v1),
                x_sub: Vec::with_capacity(nf1 + n_v1),
            };
            self.schur.real_stator = Some(SubdomainSchurSlot { plan, ws, factors: None });
        }
        if self.schur.real_rotor.as_ref().is_none_or(|s| s.plan.ep != ep2 || s.plan.include_mass != include_mass2) {
            let plan = build_subdomain_plan(&self.rotor, ep2, &self.gap_rotor_dofs, include_mass2)?;
            let ni = plan.ni;
            let ws = SubdomainWorkspace {
                r_i: vec![0.0; ni],
                r_b: vec![0.0; ngs2 + n_v2],
                csc_ii: plan.csc_ii_template.clone(),
                a_ib: Mat::zeros(ni, ngs2 + n_v2),
                a_bi_nz: Vec::new(),
                a_bb: Mat::zeros(ngs2 + n_v2, ngs2 + n_v2),
                x_sub: Vec::with_capacity(nf2 + n_v2),
            };
            self.schur.real_rotor = Some(SubdomainSchurSlot { plan, ws, factors: None });
        }

        let key1 = subdomain_cache_key(&self.stator, ep1, n_v1, v_idx1, a0, is_transient);
        let key2 = subdomain_cache_key(&self.rotor, ep2, n_v2, v_idx2, a0, is_transient);
        let linear1 = self.stator.is_linear();
        let linear2 = self.rotor.is_linear();

        let mut inactive_mask = vec![false; nm];
        for &r in &mortar.inactive_rows {
            if r < nm {
                inactive_mask[r] = true;
            }
        }
        let tr1 = transient.map(|t| (t.0, t.1, t.3, t.4));
        let tr2 = transient.map(|t| (t.0, t.2, t.5, t.6));

        let stator = &self.stator;
        let rotor = &self.rotor;
        let gap_s_pos = &self.gap_stator_pos;
        let gap_r_pos = &self.gap_rotor_pos;
        let slot1 = self.schur.real_stator.as_mut().unwrap();
        let slot2 = self.schur.real_rotor.as_mut().unwrap();

        let eval_both = |x_vec: &[f64],
                         slot1: &mut SubdomainSchurSlot,
                         slot2: &mut SubdomainSchurSlot,
                         need_t1: bool,
                         need_t2: bool|
         -> Result<(f64, Vec<f64>), String> {
            assemble_subdomain_real(stator, slot1, x_vec, 0, v_idx1, n_v1, static_f1, tr1, need_t1)?;
            assemble_subdomain_real(rotor, slot2, x_vec, nf1, v_idx2, n_v2, static_f2, tr2, need_t2)?;
            let mut r_lam: Vec<f64> = mortar.rhs_c.iter().map(|&v| -v).collect();
            for &(row, col, v) in &mortar.m_trips {
                if !inactive_mask[row] {
                    slot1.ws.r_b[gap_s_pos[&col]] += v * x_vec[nf1 + nf2 + row];
                    r_lam[row] += v * x_vec[col];
                }
            }
            for &(row, col, v) in &mortar.d_trips {
                if !inactive_mask[row] {
                    slot2.ws.r_b[gap_r_pos[&col]] -= v * x_vec[nf1 + nf2 + row];
                    r_lam[row] -= v * x_vec[nf1 + col];
                }
            }
            for &r in &mortar.inactive_rows {
                r_lam[r] = x_vec[nf1 + nf2 + r];
            }
            let r2 = slot1.ws.r_i.iter().map(|v| v * v).sum::<f64>()
                + slot1.ws.r_b.iter().map(|v| v * v).sum::<f64>()
                + slot2.ws.r_i.iter().map(|v| v * v).sum::<f64>()
                + slot2.ws.r_b.iter().map(|v| v * v).sum::<f64>()
                + r_lam.iter().map(|v| v * v).sum::<f64>();
            Ok((r2, r_lam))
        };

        let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
        let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
        let solve_schur_dx =
            |slot1: &SubdomainSchurSlot,
             slot2: &SubdomainSchurSlot,
             r_lam: &[f64],
             step_s_lu: &mut Option<(faer::linalg::solvers::PartialPivLu<f64>, f64, f64, Vec<bool>)>|
             -> Vec<f64> {
                let f1 = slot1.factors.as_ref().unwrap();
                let f2 = slot2.factors.as_ref().unwrap();
                let (y1, rg1) = f1.condense_rhs(&slot1.ws.r_i, &slot1.ws.r_b);
                let (y2, rg2) = f2.condense_rhs(&slot2.ws.r_i, &slot2.ws.r_b);
                if step_s_lu.is_none() {
                    let eq = EquilInterfaceSystem::build(f1, f2, mortar, gap_s_pos, gap_r_pos);
                    let lu = eq.s_mat.partial_piv_lu();
                    *step_s_lu = Some((lu, eq.s_m, eq.k_scale, eq.inactive_mask));
                }
                let (s_lu, s_m, k_scale, inact) = step_s_lu.as_ref().unwrap();
                let nb1 = f1.nb;
                let nb2 = f2.nb;
                let n_if = nb1 + nb2 + nm;
                let rhs_if = Mat::<f64>::from_fn(n_if, 1, |row, _| {
                    if row < nb1 {
                        -rg1[row]
                    } else if row < nb1 + nb2 {
                        -rg2[row - nb1]
                    } else {
                        let mr = row - nb1 - nb2;
                        if inact[mr] { -(*k_scale / *s_m) * r_lam[mr] } else { -(*s_m) * r_lam[mr] }
                    }
                });
                let sol = Solve::solve(s_lu, &rhs_if);
                let du1_b: Vec<f64> = (0..nb1).map(|i| sol[(i, 0)]).collect();
                let du2_b: Vec<f64> = (0..nb2).map(|i| sol[(nb1 + i, 0)]).collect();
                let du1_i = f1.recover_interior(&y1, &du1_b);
                let du2_i = f2.recover_interior(&y2, &du2_b);

                let mut dx = vec![0.0; n_tot];
                for (idx, &d) in slot1.plan.i_dofs.iter().enumerate() {
                    dx[d] = du1_i[idx];
                }
                for (b, &d) in slot1.plan.gap_dofs.iter().enumerate() {
                    dx[d] = du1_b[b];
                }
                let mut vc = 0usize;
                for vg in v_idx1.iter().flatten() {
                    dx[*vg] = du1_b[ngs1 + vc];
                    vc += 1;
                }
                for (idx, &d) in slot2.plan.i_dofs.iter().enumerate() {
                    dx[nf1 + d] = du2_i[idx];
                }
                for (b, &d) in slot2.plan.gap_dofs.iter().enumerate() {
                    dx[nf1 + d] = du2_b[b];
                }
                let mut vc2 = 0usize;
                for vg in v_idx2.iter().flatten() {
                    dx[*vg] = du2_b[ngs2 + vc2];
                    vc2 += 1;
                }
                for r in 0..nm {
                    dx[nf1 + nf2 + r] = *s_m * sol[(nb1 + nb2 + r, 0)];
                }
                dx
            };

        let mut step_s_lu = None;
        let mut cur_r2 = 0.0f64;
        let mut cur_r_lam = Vec::new();
        let mut has_cached_res = false;
        let mut scale_ref = 1.0f64;
        let mut chord_streak = 0usize;
        let mut iters = 0usize;
        let mut step_facs = 0usize;

        for it in 0..40 {
            iters = it + 1;
            if !has_cached_res {
                let (r2, r_lam) = eval_both(x, slot1, slot2, false, false)?;
                cur_r2 = r2;
                cur_r_lam = r_lam;
                has_cached_res = true;
            }
            let r_norm = cur_r2.sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                break;
            }

            let have_cached_factors = chord_streak < 6
                && slot1.factors.as_ref().is_some_and(|f| f.key == key1)
                && slot2.factors.as_ref().is_some_and(|f| f.key == key2);

            if have_cached_factors {
                let dx = solve_schur_dx(slot1, slot2, &cur_r_lam, &mut step_s_lu);

                let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + di).collect();
                let (r2_try, r_lam_try) = eval_both(&x_try, slot1, slot2, false, false)?;
                let r_try_norm = r2_try.sqrt();
                if r2_try <= 0.36 * cur_r2 || r_try_norm <= rel_tol * scale_ref || r_try_norm <= abs_tol {
                    let step_n = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
                    x.copy_from_slice(&x_try);
                    cur_r2 = r2_try;
                    cur_r_lam = r_lam_try;
                    has_cached_res = true;
                    chord_streak += 1;
                    let x_n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_try_norm <= rel_tol * scale_ref
                        || r_try_norm <= abs_tol
                        || (step_n <= 1e-12 * (1.0 + x_n) && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                    {
                        break;
                    }
                    continue;
                }
                // Chord step did not contract sufficiently: force exact tangent assembly at x.
                has_cached_res = false;
            }

            let need_t1 = !linear1 || slot1.factors.as_ref().is_none_or(|f| f.key != key1);
            let need_t2 = !linear2 || slot2.factors.as_ref().is_none_or(|f| f.key != key2);
            if need_t1 || need_t2 || !has_cached_res {
                let (r2, r_lam) = eval_both(x, slot1, slot2, need_t1, need_t2)?;
                cur_r2 = r2;
                cur_r_lam = r_lam;
                has_cached_res = true;
                if need_t1 {
                    factor_subdomain_schur(slot1, key1, ngs1 + n_v1)?;
                    step_s_lu = None;
                    step_facs += 1;
                }
                if need_t2 {
                    factor_subdomain_schur(slot2, key2, ngs2 + n_v2)?;
                    step_s_lu = None;
                    step_facs += 1;
                }
            }

            let r_norm_now = cur_r2.sqrt();
            if r_norm_now <= rel_tol * scale_ref || r_norm_now <= abs_tol {
                break;
            }

            let dx = solve_schur_dx(slot1, slot2, &cur_r_lam, &mut step_s_lu);

            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                let (r2_try, r_lam_try) = eval_both(&x_try, slot1, slot2, false, false)?;
                if r2_try <= (1.0 - 1e-4 * alpha) * cur_r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                    x.copy_from_slice(&x_try);
                    cur_r2 = r2_try;
                    cur_r_lam = r_lam_try;
                    has_cached_res = true;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for k in 0..n_tot {
                    x[k] += alpha * dx[k];
                }
                has_cached_res = false;
            }
            chord_streak = 0;
            let step_n = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            let x_n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if accepted {
                let rn = cur_r2.sqrt();
                if rn <= rel_tol * scale_ref
                    || rn <= abs_tol
                    || (step_n <= 1e-12 * (1.0 + x_n) && rn <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                {
                    break;
                }
            }
        }
        self.last_step_factorizations = step_facs;
        self.total_factorizations += step_facs;
        Ok(iters)
    }

    /// Solves nonlinear 2D magnetostatics across the sliding band at rotor angle/displacement `shift`.
    pub fn solve_static(
        &mut self,
        shift: f64,
        stator_currents: &[f64],
        rotor_currents: &[f64],
    ) -> Result<SlidingSolution, String> {
        self.ensure_prepared()?;
        let mortar = self.assemble_mortar_prepared(shift)?;
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let n_tot = nf1 + nf2 + nm;

        // Precompute stranded winding RHS
        let mut f1 = vec![0.0; nf1];
        for (wk, cw) in self.stator.compiled_windings.iter().enumerate() {
            if self.stator.windings[wk].solid {
                continue;
            }
            let cur = stator_currents.get(wk).copied().unwrap_or(0.0);
            for arm in &cw.arms {
                for d in 0..nf1 {
                    f1[d] += cur * arm.vec_free[d];
                }
            }
        }
        let mut f2 = vec![0.0; nf2];
        for (wk, cw) in self.rotor.compiled_windings.iter().enumerate() {
            if self.rotor.windings[wk].solid {
                continue;
            }
            let cur = rotor_currents.get(wk).copied().unwrap_or(0.0);
            for arm in &cw.arms {
                for d in 0..nf2 {
                    f2[d] += cur * arm.vec_free[d];
                }
            }
        }

        let mut x = vec![0.0; n_tot];
        for i in 0..self.stator.nodes.len() {
            if let Some(d) = self.stator.dof_map.dof[i] {
                x[d] = self.stator.dof_map.sgn[i] * self.stator.a_curr[i];
            }
        }
        for i in 0..self.rotor.nodes.len() {
            if let Some(d) = self.rotor.dof_map.dof[i] {
                x[nf1 + d] = self.rotor.dof_map.sgn[i] * self.rotor.a_curr[i];
            }
        }

        let n_if = self.gap_stator_dofs.len() + self.gap_rotor_dofs.len() + nm;
        let both_linear = self.stator.is_linear() && self.rotor.is_linear();
        let iters = if (both_linear && n_if <= 600) || n_if <= 160 {
            self.run_real_schur_newton(&mortar, &mut x, Some(&f1), Some(&f2), None, &[], 0, &[], 0)?
        } else {
            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let ep = self.epoch;
            let base_m = nf1 + nf2;
            let s_m = self.lagrange_scale;
            let k_scale = NU0;
            let sys_key = mix_u64(
                subdomain_cache_key(&self.stator, self.stator.epoch, 0, &[], 0.0, false),
                subdomain_cache_key(&self.rotor, self.rotor.epoch, 0, &[], 0.0, false),
            );
            let mut inactive_mask = vec![false; nm];
            for &r in &mortar.inactive_rows {
                if r < nm {
                    inactive_mask[r] = true;
                }
            }
            let max_reuse_shift = 0.5 * self.avg_seg_param;

            let mut iters = 0usize;
            let mut step_facs = 0usize;
            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            let mut chord_streak = 0usize;
            let mut counted_cross_step = false;

            for it in 0..40 {
                iters = it + 1;
                // Lazy tangent: evaluate residual-only first (or reuse post-line-search residual).
                let res_cur = match cached_res.take() {
                    Some(r) => r,
                    None => self.eval_static_sys(&x, &mortar, &inactive_mask, &f1, &f2, n_tot, false)?.0,
                };
                let r2: f64 = res_cur.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                if it == 0 {
                    scale_ref = r_norm.max(1.0);
                }
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }

                // Modified / chord Newton: reuse cached symmetric LDL^T / LU factor across Newton
                // iterations and across steps while contraction rate stays fast (||r_k|| / ||r_{k-1}|| < 0.3)
                // and rotor shift stays within the reuse window.
                let can_chord = chord_streak < 8
                    && self.fac_key == Some(sys_key)
                    && self.fac_reuse_steps < 8
                    && self.shift_dist(shift, self.fac_shift) <= max_reuse_shift
                    && self.cache_real.has_numeric(n_tot, ep, sys_key);
                if can_chord {
                    let neg_res = Self::scale_saddle_neg_rhs(&res_cur, base_m, nm, &inactive_mask, s_m, k_scale);
                    if let Some(mut dx) = self.cache_real.solve_cached_numeric_only(n_tot, ep, sys_key, &neg_res) {
                        Self::unscale_saddle_dx(&mut dx, base_m, nm, s_m);
                        let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + di).collect();
                        let (r_try, _) =
                            self.eval_static_sys(&x_try, &mortar, &inactive_mask, &f1, &f2, n_tot, false)?;
                        let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                        let r_try_norm = r2_try.sqrt();
                        if r_try_norm <= 0.3 * r_norm
                            || r_try_norm <= rel_tol * scale_ref
                            || r_try_norm <= abs_tol
                        {
                            let step_n = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
                            x = x_try;
                            chord_streak += 1;
                            if step_facs == 0 && !counted_cross_step {
                                self.fac_reuse_steps += 1;
                                counted_cross_step = true;
                            }
                            if r_try_norm <= rel_tol * scale_ref
                                || r_try_norm <= abs_tol
                                || (step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                                    && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                            {
                                break;
                            }
                            cached_res = Some(r_try);
                            continue;
                        }
                    }
                }

                // Exact tangent assembly + equilibrated symmetric indefinite factorization (in-place refactor when pattern matches).
                let (res, trips) = self.eval_static_sys(&x, &mortar, &inactive_mask, &f1, &f2, n_tot, true)?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }
                let neg_res = Self::scale_saddle_neg_rhs(&res, base_m, nm, &inactive_mask, s_m, k_scale);
                let mut dx = self.cache_real.solve_and_cache_sym_with_pattern_lazy(
                    n_tot,
                    ep,
                    &trips,
                    || Self::gap_band_pattern_for(&self.gap_stator_dofs, &self.gap_stator_pos, &mortar, nf1, nf2),
                    &neg_res,
                    SolveSymmetry::SymIndef,
                    sys_key,
                )?;
                Self::unscale_saddle_dx(&mut dx, base_m, nm, s_m);
                self.fac_shift = shift;
                self.fac_key = Some(sys_key);
                self.fac_reuse_steps = 0;
                step_facs += 1;

                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let (r_try, _) = self.eval_static_sys(&x_try, &mortar, &inactive_mask, &f1, &f2, n_tot, false)?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                let step_n: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                chord_streak = 0;
                if let Some(ref r_acc) = accepted_r {
                    let r_acc_norm = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_acc_norm <= rel_tol * scale_ref || r_acc_norm <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                    && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref
                {
                    break;
                }
            }
            self.last_step_factorizations = step_facs;
            self.total_factorizations += step_facs;
            iters
        };

        let a1_full = self.stator.dof_map.expand(&x[..nf1]);
        let a2_full = self.rotor.dof_map.expand(&x[nf1..nf1 + nf2]);
        let lam = x[nf1 + nf2..].to_vec();

        self.stator.a_curr = a1_full.clone();
        self.stator.a_prev = a1_full.clone();
        self.stator.a_prev2 = a1_full.clone();
        self.stator.da_dt_prev.fill(0.0);
        for (wk, w) in self.stator.windings.iter().enumerate() {
            let cur = if w.solid { 0.0 } else { stator_currents.get(wk).copied().unwrap_or(0.0) };
            self.stator.i_curr[wk] = cur;
            self.stator.i_prev[wk] = cur;
            self.stator.i_prev2[wk] = cur;
        }

        self.rotor.a_curr = a2_full.clone();
        self.rotor.a_prev = a2_full.clone();
        self.rotor.a_prev2 = a2_full.clone();
        self.rotor.da_dt_prev.fill(0.0);
        for (wk, w) in self.rotor.windings.iter().enumerate() {
            let cur = if w.solid { 0.0 } else { rotor_currents.get(wk).copied().unwrap_or(0.0) };
            self.rotor.i_curr[wk] = cur;
            self.rotor.i_prev[wk] = cur;
            self.rotor.i_prev2[wk] = cur;
        }

        let s_sol = self.stator.postprocess(
            &a1_full,
            &self.stator.i_curr.clone(),
            &vec![0.0; self.stator.windings.len()],
            None,
            iters,
        )?;
        let r_sol = self.rotor.postprocess(
            &a2_full,
            &self.rotor.i_curr.clone(),
            &vec![0.0; self.rotor.windings.len()],
            None,
            iters,
        )?;

        Ok(SlidingSolution { stator: s_sol, rotor: r_sol, multipliers: lam, shift, newton_iters: iters })
    }

    pub fn commit_step(&mut self, cf: Coef) {
        self.stator.commit_step(cf);
        self.rotor.commit_step(cf);
    }

    /// Evaluates one coupled transient MQS step across the sliding band at rotor angle/displacement `shift`.
    /// Supports current- or voltage-driven stranded windings on both stator and rotor.
    pub fn step_transient(
        &mut self,
        cf: Coef,
        shift: f64,
        stator_exc: &[TransientExcitation],
        rotor_exc: &[TransientExcitation],
    ) -> Result<SlidingSolution, String> {
        self.ensure_prepared()?;
        let mortar = self.assemble_mortar_prepared(shift)?;
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;

        let build_hist = |m: &Fem2dModel| -> (Vec<f64>, Vec<f64>) {
            let nf = m.dof_map.n_free;
            let mut h_a = vec![0.0; nf];
            for i in 0..m.nodes.len() {
                if let Some(d) = m.dof_map.dof[i] {
                    let ha = cf.a1 * m.a_prev[i] + cf.a2 * m.a_prev2[i] + cf.b1 * m.da_dt_prev[i];
                    h_a[d] = m.dof_map.sgn[i] * ha;
                }
            }
            let mut mh = vec![0.0; nf];
            for &(r, c, v) in &m.mass_trips {
                mh[r] += v * h_a[c];
            }
            (h_a, mh)
        };
        let (h1, mh1) = build_hist(&self.stator);
        let (h2, mh2) = build_hist(&self.rotor);

        // Voltage-driven winding current unknowns after [a1_free, a2_free, lam]
        let base_v1 = nf1 + nf2 + nm;
        let mut v_idx1 = vec![None; self.stator.windings.len()];
        let mut n_v1 = 0usize;
        for (wk, w) in self.stator.windings.iter().enumerate() {
            if !w.solid && matches!(stator_exc.get(wk), Some(TransientExcitation::Voltage(_))) {
                v_idx1[wk] = Some(base_v1 + n_v1);
                n_v1 += 1;
            }
        }
        let base_v2 = base_v1 + n_v1;
        let mut v_idx2 = vec![None; self.rotor.windings.len()];
        let mut n_v2 = 0usize;
        for (wk, w) in self.rotor.windings.iter().enumerate() {
            if !w.solid && matches!(rotor_exc.get(wk), Some(TransientExcitation::Voltage(_))) {
                v_idx2[wk] = Some(base_v2 + n_v2);
                n_v2 += 1;
            }
        }

        let n_tot = base_v2 + n_v2;
        let mut x = vec![0.0; n_tot];
        for i in 0..self.stator.nodes.len() {
            if let Some(d) = self.stator.dof_map.dof[i] {
                x[d] = self.stator.dof_map.sgn[i] * self.stator.a_curr[i];
            }
        }
        for i in 0..self.rotor.nodes.len() {
            if let Some(d) = self.rotor.dof_map.dof[i] {
                x[nf1 + d] = self.rotor.dof_map.sgn[i] * self.rotor.a_curr[i];
            }
        }
        if self.last_lam.len() == nm {
            x[nf1 + nf2..base_v1].copy_from_slice(&self.last_lam);
        }
        for (wk, vi) in v_idx1.iter().enumerate() {
            if let Some(id) = vi {
                x[*id] = self.stator.i_curr[wk];
            }
        }
        for (wk, vi) in v_idx2.iter().enumerate() {
            if let Some(id) = vi {
                x[*id] = self.rotor.i_curr[wk];
            }
        }

        let n_if = self.gap_stator_dofs.len() + n_v1 + self.gap_rotor_dofs.len() + n_v2 + nm;
        let both_linear = self.stator.is_linear() && self.rotor.is_linear();
        let iters = if (both_linear && n_if <= 600) || n_if <= 512 {
            self.run_real_schur_newton(
                &mortar,
                &mut x,
                None,
                None,
                Some((cf, stator_exc, rotor_exc, &h1, &mh1, &h2, &mh2)),
                &v_idx1,
                n_v1,
                &v_idx2,
                n_v2,
            )?
        } else {
            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let ep = self.epoch + 10_000 + (n_v1 as u64) * 100 + (n_v2 as u64);
            let base_m = nf1 + nf2;
            let s_m = self.lagrange_scale;
            let k_scale = NU0;
            let sym = if n_v1 == 0 && n_v2 == 0 { SolveSymmetry::SymIndef } else { SolveSymmetry::General };
            let sys_key = mix_u64(
                subdomain_cache_key(&self.stator, self.stator.epoch, n_v1, &v_idx1, cf.a0, true),
                subdomain_cache_key(&self.rotor, self.rotor.epoch, n_v2, &v_idx2, cf.a0, true),
            );
            let mut inactive_mask = vec![false; nm];
            for &r in &mortar.inactive_rows {
                if r < nm {
                    inactive_mask[r] = true;
                }
            }
            let max_reuse_shift = 0.5 * self.avg_seg_param;

            let mut iters = 0usize;
            let mut step_facs = 0usize;
            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            let mut chord_streak = 0usize;
            let mut counted_cross_step = false;
            let mut trips_buf: Vec<(usize, usize, f64)> = Vec::new();

            for it in 0..40 {
                iters = it + 1;
                // Lazy tangent: evaluate residual-only first (or reuse post-line-search residual).
                let res_cur = match cached_res.take() {
                    Some(r) => r,
                    None => self.eval_transient_sys(
                        &x,
                        cf,
                        &mortar,
                        &inactive_mask,
                        &h1,
                        &mh1,
                        &h2,
                        &mh2,
                        stator_exc,
                        rotor_exc,
                        &v_idx1,
                        &v_idx2,
                        n_tot,
                        false,
                        &mut trips_buf,
                    )?,
                };
                let r2: f64 = res_cur.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                if it == 0 {
                    scale_ref = r_norm.max(1.0);
                }
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }

                // Modified / chord Newton: reuse cached factor across Newton iterations and across
                // steps while contraction stays rapid (||r_k|| / ||r_{k-1}|| < 0.3) and rotor angle
                // remains within the reuse window.
                let can_chord = chord_streak < 8
                    && self.fac_key == Some(sys_key)
                    && self.fac_reuse_steps < 8
                    && self.shift_dist(shift, self.fac_shift) <= max_reuse_shift
                    && self.cache_real.has_numeric(n_tot, ep, sys_key);
                if can_chord {
                    let neg_res = Self::scale_saddle_neg_rhs(&res_cur, base_m, nm, &inactive_mask, s_m, k_scale);
                    if let Some(mut dx) = self.cache_real.solve_cached_numeric_only(n_tot, ep, sys_key, &neg_res) {
                        Self::unscale_saddle_dx(&mut dx, base_m, nm, s_m);
                        let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + di).collect();
                        let r_try = self.eval_transient_sys(
                            &x_try,
                            cf,
                            &mortar,
                            &inactive_mask,
                            &h1,
                            &mh1,
                            &h2,
                            &mh2,
                            stator_exc,
                            rotor_exc,
                            &v_idx1,
                            &v_idx2,
                            n_tot,
                            false,
                            &mut trips_buf,
                        )?;
                        let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                        let r_try_norm = r2_try.sqrt();
                        if r_try_norm <= 0.3 * r_norm
                            || r_try_norm <= rel_tol * scale_ref
                            || r_try_norm <= abs_tol
                        {
                            let step_n = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
                            x = x_try;
                            chord_streak += 1;
                            if step_facs == 0 && !counted_cross_step {
                                self.fac_reuse_steps += 1;
                                counted_cross_step = true;
                            }
                            if r_try_norm <= rel_tol * scale_ref
                                || r_try_norm <= abs_tol
                                || (step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                                    && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                            {
                                break;
                            }
                            cached_res = Some(r_try);
                            continue;
                        }
                    }
                }

                // Exact tangent assembly + equilibrated symmetric LDL^T (or LU for voltage-driven windings).
                let res = self.eval_transient_sys(
                    &x,
                    cf,
                    &mortar,
                    &inactive_mask,
                    &h1,
                    &mh1,
                    &h2,
                    &mh2,
                    stator_exc,
                    rotor_exc,
                    &v_idx1,
                    &v_idx2,
                    n_tot,
                    true,
                    &mut trips_buf,
                )?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }
                let neg_res = Self::scale_saddle_neg_rhs(&res, base_m, nm, &inactive_mask, s_m, k_scale);
                let mut dx = self.cache_real.solve_and_cache_sym_with_pattern_lazy(
                    n_tot,
                    ep,
                    &trips_buf,
                    || Self::gap_band_pattern_for(&self.gap_stator_dofs, &self.gap_stator_pos, &mortar, nf1, nf2),
                    &neg_res,
                    sym,
                    sys_key,
                )?;
                Self::unscale_saddle_dx(&mut dx, base_m, nm, s_m);
                self.fac_shift = shift;
                self.fac_key = Some(sys_key);
                self.fac_reuse_steps = 0;
                step_facs += 1;

                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let r_try = self.eval_transient_sys(
                        &x_try,
                        cf,
                        &mortar,
                        &inactive_mask,
                        &h1,
                        &mh1,
                        &h2,
                        &mh2,
                        stator_exc,
                        rotor_exc,
                        &v_idx1,
                        &v_idx2,
                        n_tot,
                        false,
                        &mut trips_buf,
                    )?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                let step_n: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                chord_streak = 0;
                if let Some(ref r_acc) = accepted_r {
                    let r_acc_norm = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_acc_norm <= rel_tol * scale_ref || r_acc_norm <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                    && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref
                {
                    break;
                }
            }
            self.last_step_factorizations = step_facs;
            self.total_factorizations += step_facs;
            iters
        };

        let a1_full = self.stator.dof_map.expand(&x[..nf1]);
        let a2_full = self.rotor.dof_map.expand(&x[nf1..nf1 + nf2]);
        let lam = x[nf1 + nf2..base_v1].to_vec();
        self.last_lam = lam.clone();

        self.stator.a_curr = a1_full.clone();
        self.rotor.a_curr = a2_full.clone();

        let extract_wv = |m: &mut Fem2dModel,
                          exc_list: &[TransientExcitation],
                          v_idx: &[Option<usize>],
                          a_full: &[f64]|
         -> (Vec<f64>, Vec<f64>) {
            let mut wc = vec![0.0; m.windings.len()];
            let mut wv = vec![0.0; m.windings.len()];
            for (wk, w) in m.windings.iter().enumerate() {
                let exc = exc_list.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                let cur = match exc {
                    TransientExcitation::Current(iv) => iv,
                    TransientExcitation::Voltage(_) => x[v_idx[wk].unwrap()],
                };
                m.i_curr[wk] = cur;
                wc[wk] = cur;
                let r_t = w.resistance_at_temp();
                let h_i = cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                let mut dpsi_dt = 0.0;
                for arm in &m.compiled_windings[wk].arms {
                    for i in 0..m.nodes.len() {
                        let da =
                            cf.a0 * a_full[i] + cf.a1 * m.a_prev[i] + cf.a2 * m.a_prev2[i] + cf.b1 * m.da_dt_prev[i];
                        dpsi_dt += m.depth * arm.vec_full[i] * da;
                    }
                }
                wv[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt,
                };
            }
            (wc, wv)
        };

        let (wc1, wv1) = extract_wv(&mut self.stator, stator_exc, &v_idx1, &a1_full);
        let (wc2, wv2) = extract_wv(&mut self.rotor, rotor_exc, &v_idx2, &a2_full);
        let s_sol = self.stator.postprocess(&a1_full, &wc1, &wv1, Some(cf), iters)?;
        let r_sol = self.rotor.postprocess(&a2_full, &wc2, &wv2, Some(cf), iters)?;

        Ok(SlidingSolution { stator: s_sol, rotor: r_sol, multipliers: lam, shift, newton_iters: iters })
    }

    fn eval_static_sys(
        &self,
        xc: &[f64],
        mortar: &MortarCoupling,
        inactive_mask: &[bool],
        f1: &[f64],
        f2: &[f64],
        n_tot: usize,
        with_tangent: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let s_m = self.lagrange_scale;
        let a1_full = self.stator.dof_map.expand(&xc[..nf1]);
        let a2_full = self.rotor.dof_map.expand(&xc[nf1..nf1 + nf2]);
        let lam = &xc[nf1 + nf2..];
        let (r1, t1, _) = self.stator.assemble_magnetic_opts(&a1_full, with_tangent, false)?;
        let (r2, t2, _) = self.rotor.assemble_magnetic_opts(&a2_full, with_tangent, false)?;

        let mut res = vec![0.0; n_tot];
        for d in 0..nf1 {
            res[d] = r1[d] - f1[d];
        }
        for d in 0..nf2 {
            res[nf1 + d] = r2[d] - f2[d];
        }
        for r in 0..nm {
            res[nf1 + nf2 + r] = -mortar.rhs_c[r];
        }

        let mut trips = if with_tangent {
            let mut t =
                Vec::with_capacity(t1.len() + t2.len() + 2 * (mortar.m_trips.len() + mortar.d_trips.len()) + 16);
            t.extend(t1);
            for (r, c, v) in t2 {
                t.push((nf1 + r, nf1 + c, v));
            }
            t
        } else {
            Vec::new()
        };
        for &(row, col, v) in &mortar.m_trips {
            if inactive_mask[row] {
                continue;
            }
            res[col] += v * lam[row];
            res[nf1 + nf2 + row] += v * xc[col];
            if with_tangent {
                let sv = s_m * v;
                trips.push((col, nf1 + nf2 + row, sv));
                trips.push((nf1 + nf2 + row, col, sv));
            }
        }
        for &(row, col, v) in &mortar.d_trips {
            if inactive_mask[row] {
                continue;
            }
            res[nf1 + col] -= v * lam[row];
            res[nf1 + nf2 + row] -= v * xc[nf1 + col];
            if with_tangent {
                let sv = -s_m * v;
                trips.push((nf1 + col, nf1 + nf2 + row, sv));
                trips.push((nf1 + nf2 + row, nf1 + col, sv));
            }
        }
        for &r in &mortar.inactive_rows {
            res[nf1 + nf2 + r] = lam[r];
            if with_tangent {
                trips.push((nf1 + nf2 + r, nf1 + nf2 + r, NU0));
            }
        }
        Ok((res, trips))
    }

    fn eval_transient_sys(
        &self,
        xc: &[f64],
        cf: Coef,
        mortar: &MortarCoupling,
        inactive_mask: &[bool],
        h1: &[f64],
        mh1: &[f64],
        h2: &[f64],
        mh2: &[f64],
        stator_exc: &[TransientExcitation],
        rotor_exc: &[TransientExcitation],
        v_idx1: &[Option<usize>],
        v_idx2: &[Option<usize>],
        n_tot: usize,
        with_tangent: bool,
        trips: &mut Vec<(usize, usize, f64)>,
    ) -> Result<Vec<f64>, String> {
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let base_v1 = nf1 + nf2 + nm;
        let s_m = self.lagrange_scale;
        let a1_f = &xc[..nf1];
        let a2_f = &xc[nf1..nf1 + nf2];
        let lam = &xc[nf1 + nf2..base_v1];
        let a1_full = self.stator.dof_map.expand(a1_f);
        let a2_full = self.rotor.dof_map.expand(a2_f);
        let (r1, t1, _) = self.stator.assemble_magnetic_opts(&a1_full, with_tangent, false)?;
        let (r2, t2, _) = self.rotor.assemble_magnetic_opts(&a2_full, with_tangent, false)?;

        let mut res = vec![0.0; n_tot];
        for d in 0..nf1 {
            res[d] = r1[d] + mh1[d];
        }
        for d in 0..nf2 {
            res[nf1 + d] = r2[d] + mh2[d];
        }
        for r in 0..nm {
            res[nf1 + nf2 + r] = -mortar.rhs_c[r];
        }

        trips.clear();
        if with_tangent {
            let need = t1.len()
                + t2.len()
                + self.stator.mass_trips.len()
                + self.rotor.mass_trips.len()
                + 2 * (mortar.m_trips.len() + mortar.d_trips.len());
            if trips.capacity() < need {
                trips.reserve(need - trips.capacity());
            }
            trips.extend(t1);
            for (r, c, v) in t2 {
                trips.push((nf1 + r, nf1 + c, v));
            }
        }
        for &(r, c, v) in &self.stator.mass_trips {
            res[r] += cf.a0 * v * a1_f[c];
            if with_tangent {
                trips.push((r, c, cf.a0 * v));
            }
        }
        for &(r, c, v) in &self.rotor.mass_trips {
            res[nf1 + r] += cf.a0 * v * a2_f[c];
            if with_tangent {
                trips.push((nf1 + r, nf1 + c, cf.a0 * v));
            }
        }

        for &(row, col, v) in &mortar.m_trips {
            if inactive_mask[row] {
                continue;
            }
            res[col] += v * lam[row];
            res[nf1 + nf2 + row] += v * a1_f[col];
            if with_tangent {
                let sv = s_m * v;
                trips.push((col, nf1 + nf2 + row, sv));
                trips.push((nf1 + nf2 + row, col, sv));
            }
        }
        for &(row, col, v) in &mortar.d_trips {
            if inactive_mask[row] {
                continue;
            }
            res[nf1 + col] -= v * lam[row];
            res[nf1 + nf2 + row] -= v * a2_f[col];
            if with_tangent {
                let sv = -s_m * v;
                trips.push((nf1 + col, nf1 + nf2 + row, sv));
                trips.push((nf1 + nf2 + row, nf1 + col, sv));
            }
        }
        for &r in &mortar.inactive_rows {
            res[nf1 + nf2 + r] = lam[r];
            if with_tangent {
                trips.push((nf1 + nf2 + r, nf1 + nf2 + r, NU0));
            }
        }

        let stamp_windings = |m: &Fem2dModel,
                              exc_list: &[TransientExcitation],
                              v_idx: &[Option<usize>],
                              a_f: &[f64],
                              h_a: &[f64],
                              offset: usize,
                              res: &mut [f64],
                              trips: &mut Vec<(usize, usize, f64)>| {
            for (wk, w) in m.windings.iter().enumerate() {
                if w.solid {
                    continue;
                }
                let cw = &m.compiled_windings[wk];
                let exc = exc_list.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                let cur = match exc {
                    TransientExcitation::Current(iv) => iv,
                    TransientExcitation::Voltage(_) => xc[v_idx[wk].unwrap()],
                };
                for arm in &cw.arms {
                    for d in 0..a_f.len() {
                        if arm.vec_free[d] != 0.0 {
                            res[offset + d] -= cur * arm.vec_free[d];
                            if with_tangent && let Some(vi) = v_idx[wk] {
                                trips.push((offset + d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(vt) = exc {
                    let vi = v_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i = cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..a_f.len() {
                            if arm.vec_free[d] != 0.0 {
                                dpsi_dt += m.depth * arm.vec_free[d] * (cf.a0 * a_f[d] + h_a[d]);
                                if with_tangent {
                                    trips.push((vi, offset + d, cf.a0 * m.depth * arm.vec_free[d]));
                                }
                            }
                        }
                    }
                    res[vi] = r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt - vt;
                    if with_tangent {
                        trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                    }
                }
            }
        };
        stamp_windings(&self.stator, stator_exc, v_idx1, a1_f, h1, 0, &mut res, trips);
        stamp_windings(&self.rotor, rotor_exc, v_idx2, a2_f, h2, nf1, &mut res, trips);
        Ok(res)
    }

    /// Linearized time-harmonic MQS solve across the sliding band at rotor position `shift`.
    pub fn solve_harmonic(
        &mut self,
        omega: f64,
        shift: f64,
        stator_exc: &[HarmonicExcitation],
        rotor_exc: &[HarmonicExcitation],
    ) -> Result<SlidingHarmonicSolution, String> {
        self.ensure_prepared()?;
        let mortar = self.assemble_mortar_prepared(shift)?;
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;

        let count_extra =
            |m: &Fem2dModel, exc_list: &[HarmonicExcitation], base: usize| -> (usize, Vec<Option<usize>>, usize) {
                let ns: usize = m
                    .windings
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.solid)
                    .map(|(k, _)| m.compiled_windings[k].arms.len())
                    .sum();
                let mut v_idx = vec![None; m.windings.len()];
                let mut nv = 0usize;
                for (wk, _) in m.windings.iter().enumerate() {
                    if matches!(exc_list.get(wk), Some(HarmonicExcitation::Voltage(_))) {
                        v_idx[wk] = Some(base + ns + nv);
                        nv += 1;
                    }
                }
                (ns, v_idx, nv)
            };

        let s1_off = nf1 + nf2 + nm;
        let (ns1, v_idx1, nv1) = count_extra(&self.stator, stator_exc, s1_off);
        let s2_off = s1_off + ns1 + nv1;
        let (ns2, v_idx2, nv2) = count_extra(&self.rotor, rotor_exc, s2_off);
        let n_tot = s2_off + ns2 + nv2;

        let nu1 = self.stator.initial_linear_nu();
        let nu2 = self.rotor.initial_linear_nu();
        let (k1_trips, k1_rhs) = self.stator.assemble_linear_stiffness(&nu1)?;
        let (k2_trips, k2_rhs) = self.rotor.assemble_linear_stiffness(&nu2)?;

        let ngs1 = self.gap_stator_dofs.len();
        let ngs2 = self.gap_rotor_dofs.len();
        let n_if = ngs1 + ns1 + nv1 + ngs2 + ns2 + nv2 + nm;

        let build_harm_sub_windings = |m: &Fem2dModel,
                                       exc_list: &[HarmonicExcitation],
                                       v_idx_global: &[Option<usize>],
                                       nf: usize|
         -> (Vec<(usize, usize, C64)>, Vec<C64>) {
            let mut v_loc = vec![None; m.windings.len()];
            let ns: usize = m
                .windings
                .iter()
                .enumerate()
                .filter(|(_, w)| w.solid)
                .map(|(k, _)| m.compiled_windings[k].arms.len())
                .sum();
            let mut vc = 0usize;
            for (wk, vo) in v_idx_global.iter().enumerate() {
                if vo.is_some() {
                    v_loc[wk] = Some(nf + ns + vc);
                    vc += 1;
                }
            }
            let nv = vc;
            let mut trips = Vec::new();
            let mut rhs = vec![C64::new(0.0, 0.0); nf + ns + nv];
            let mut s_cur = 0usize;
            for (wk, w) in m.windings.iter().enumerate() {
                let cw = &m.compiled_windings[wk];
                let exc = exc_list.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
                if !w.solid {
                    for arm in &cw.arms {
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        rhs[d] += i_ac * arm.vec_free[d];
                                    }
                                }
                            }
                            HarmonicExcitation::Voltage(_) => {
                                let vi = v_loc[wk].unwrap();
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((d, vi, C64::new(-arm.vec_free[d], 0.0)));
                                        trips.push((vi, d, C64::new(0.0, omega * m.depth * arm.vec_free[d])));
                                    }
                                }
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = v_loc[wk].unwrap();
                        let r_t = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_t, omega * w.l_end)));
                        rhs[vi] = v_ac;
                    }
                } else {
                    for arm in &cw.arms {
                        let s_idx = nf + s_cur;
                        s_cur += 1;
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let coef = arm.polarity * arm.vec_free[d];
                                trips.push((d, s_idx, C64::new(-coef, 0.0)));
                                trips.push((s_idx, d, C64::new(0.0, -omega * coef)));
                            }
                        }
                        trips.push((s_idx, s_idx, C64::new(arm.g_arm, 0.0)));
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                rhs[s_idx] = i_ac;
                            }
                            HarmonicExcitation::Voltage(_) => {
                                trips.push((s_idx, v_loc[wk].unwrap(), C64::new(-1.0, 0.0)));
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = v_loc[wk].unwrap();
                        let r_end = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_end, omega * w.l_end)));
                        let base = nf + s_cur - cw.arms.len();
                        for k in 0..cw.arms.len() {
                            trips.push((vi, base + k, C64::new(m.depth, 0.0)));
                        }
                        rhs[vi] = v_ac;
                    }
                }
            }
            (trips, rhs)
        };

        let sol = if n_if <= 480 {
            let harm_key = |m: &Fem2dModel, ep: u64, v_idx: &[Option<usize>], ns: usize| -> u64 {
                let mut h = mix_u64(ep, omega.to_bits());
                h = mix_u64(h, ns as u64);
                let mut reg_mix = 0u64;
                for (&rid, rp) in &m.regions {
                    let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
                    rh = mix_u64(rh, rp.effective_sigma().to_bits());
                    reg_mix ^= rh;
                }
                h = mix_u64(h, reg_mix);
                for (wk, w) in m.windings.iter().enumerate() {
                    let is_v = v_idx.get(wk).copied().flatten().is_some() as u64;
                    h = mix_u64(h, ((wk as u64) << 1) | is_v);
                    h = mix_u64(h, w.resistance_at_temp().to_bits());
                    h = mix_u64(h, w.l_end.to_bits());
                }
                h
            };

            let condense_complex_sub = |m: &Fem2dModel,
                                        slot_opt: &mut Option<ComplexSubdomainSlot>,
                                        ep: u64,
                                        gap_dofs: &[usize],
                                        k_trips: &[(usize, usize, f64)],
                                        k_rhs: &[f64],
                                        exc_list: &[HarmonicExcitation],
                                        v_idx: &[Option<usize>],
                                        ns: usize,
                                        nv: usize|
             -> Result<(Vec<usize>, Vec<C64>, Vec<C64>), String> {
                let nf = m.dof_map.n_free;
                let ngs = gap_dofs.len();
                let n_extra = ns + nv;
                let nb = ngs + n_extra;

                if slot_opt.as_ref().is_none_or(|s| s.ep != ep) {
                    let mut is_b = vec![false; nf];
                    let mut dof_to_pos = vec![(false, 0usize); nf];
                    for (b, &d) in gap_dofs.iter().enumerate() {
                        is_b[d] = true;
                        dof_to_pos[d] = (true, b);
                    }
                    let mut i_dofs = Vec::with_capacity(nf.saturating_sub(ngs));
                    for d in 0..nf {
                        if !is_b[d] {
                            dof_to_pos[d] = (false, i_dofs.len());
                            i_dofs.push(d);
                        }
                    }
                    let ni = i_dofs.len();
                    let (csc_ii, sym_lu, ii_slots) = if ni > 0 {
                        let mut ii_trips: Vec<Triplet<usize, usize, C64>> =
                            Vec::with_capacity(ni + k_trips.len() + m.mass_trips.len());
                        for i in 0..ni {
                            ii_trips.push(Triplet::new(i, i, C64::new(0.0, 0.0)));
                        }
                        for &(r, c, _) in k_trips {
                            if !is_b[r] && !is_b[c] {
                                ii_trips.push(Triplet::new(dof_to_pos[r].1, dof_to_pos[c].1, C64::new(0.0, 0.0)));
                            }
                        }
                        for &(r, c, _) in &m.mass_trips {
                            if !is_b[r] && !is_b[c] {
                                ii_trips.push(Triplet::new(dof_to_pos[r].1, dof_to_pos[c].1, C64::new(0.0, 0.0)));
                            }
                        }
                        let csc = SparseColMat::<usize, C64>::try_new_from_triplets(ni, ni, &ii_trips)
                            .map_err(|e| format!("complex interior CSC failed: {e:?}"))?;
                        let sym = SymbolicLu::try_new(csc.symbolic())
                            .map_err(|e| format!("complex interior symbolic LU failed: {e:?}"))?;
                        let mut slots = Vec::with_capacity(k_trips.len() + m.mass_trips.len());
                        for (idx, &(r, c, _)) in k_trips.iter().enumerate() {
                            if !is_b[r] && !is_b[c] {
                                slots.push((idx, find_csc_slot(&csc, dof_to_pos[r].1, dof_to_pos[c].1), 0usize));
                            }
                        }
                        for (idx, &(r, c, _)) in m.mass_trips.iter().enumerate() {
                            if !is_b[r] && !is_b[c] {
                                slots.push((idx, find_csc_slot(&csc, dof_to_pos[r].1, dof_to_pos[c].1), 1usize));
                            }
                        }
                        (csc, Some(sym), slots)
                    } else {
                        let empty: Vec<Triplet<usize, usize, C64>> = Vec::new();
                        let csc = SparseColMat::<usize, C64>::try_new_from_triplets(0, 0, &empty)
                            .map_err(|e| format!("empty complex CSC failed: {e:?}"))?;
                        (csc, None, Vec::new())
                    };
                    *slot_opt = Some(ComplexSubdomainSlot {
                        ep,
                        ni,
                        ngs,
                        i_dofs,
                        dof_to_pos,
                        csc_ii,
                        sym_lu,
                        ii_slots,
                        harm_key: 0,
                        lu_ii: None,
                        w_ib: Mat::zeros(0, 0),
                        a_bi_nz: Vec::new(),
                        k_gamma: Mat::zeros(0, 0),
                    });
                }

                let slot = slot_opt.as_mut().unwrap();
                let ni = slot.ni;
                let hkey = harm_key(m, ep, v_idx, ns);
                let (w_trips, mut rhs_sub) = build_harm_sub_windings(m, exc_list, v_idx, nf);
                for (d, &v) in k_rhs.iter().enumerate() {
                    rhs_sub[d] += C64::new(v, 0.0);
                }

                #[inline]
                fn harm_pos(dof_to_pos: &[(bool, usize)], nf: usize, ngs: usize, idx: usize) -> (bool, usize) {
                    if idx < nf { dof_to_pos[idx] } else { (true, ngs + (idx - nf)) }
                }

                let mut r_i = vec![C64::new(0.0, 0.0); ni];
                let mut r_b = vec![C64::new(0.0, 0.0); nb];
                for (idx, &rv) in rhs_sub.iter().enumerate() {
                    let (is_b, p) = harm_pos(&slot.dof_to_pos, nf, ngs, idx);
                    if is_b {
                        r_b[p] += rv;
                    } else {
                        r_i[p] += rv;
                    }
                }

                let need_factor = slot.harm_key != hkey || (ni > 0 && slot.lu_ii.is_none());
                if need_factor {
                    let mut a_ib = Mat::<C64>::zeros(ni, nb);
                    let mut a_bi_nz = Vec::new();
                    let mut a_bb = Mat::<C64>::zeros(nb, nb);

                    if ni > 0 {
                        let (_, vals) = slot.csc_ii.parts_mut();
                        vals.fill(C64::new(0.0, 0.0));
                        for &(src_idx, csc_slot, kind) in &slot.ii_slots {
                            if kind == 0 {
                                vals[csc_slot] += C64::new(k_trips[src_idx].2, 0.0);
                            } else {
                                vals[csc_slot] += C64::new(0.0, omega * m.mass_trips[src_idx].2);
                            }
                        }
                    }

                    let dtp = &slot.dof_to_pos;
                    let mut stamp_c =
                        |r: usize, c: usize, val: C64| match (harm_pos(dtp, nf, ngs, r), harm_pos(dtp, nf, ngs, c)) {
                            ((false, _), (false, _)) => {}
                            ((false, ri), (true, cb)) => a_ib[(ri, cb)] += val,
                            ((true, rb), (false, ci)) => a_bi_nz.push((rb, ci, val)),
                            ((true, rb), (true, cb)) => a_bb[(rb, cb)] += val,
                        };

                    for &(r, c, v) in k_trips {
                        let (ba, _) = harm_pos(dtp, nf, ngs, r);
                        let (bb, _) = harm_pos(dtp, nf, ngs, c);
                        if ba || bb {
                            stamp_c(r, c, C64::new(v, 0.0));
                        }
                    }
                    for &(r, c, v) in &m.mass_trips {
                        let (ba, _) = harm_pos(dtp, nf, ngs, r);
                        let (bb, _) = harm_pos(dtp, nf, ngs, c);
                        if ba || bb {
                            stamp_c(r, c, C64::new(0.0, omega * v));
                        }
                    }
                    for &(r, c, val) in &w_trips {
                        stamp_c(r, c, val);
                    }

                    if ni > 0 {
                        let lu = Lu::try_new_with_symbolic(slot.sym_lu.as_ref().unwrap().clone(), slot.csc_ii.as_ref())
                            .map_err(|e| format!("complex interior LU failed: {e:?}"))?;
                        let w_ib = lu.solve(&a_ib);
                        let mut k_gamma = a_bb;
                        for c in 0..nb {
                            for &(b, i, v) in &a_bi_nz {
                                k_gamma[(b, c)] -= v * w_ib[(i, c)];
                            }
                        }
                        slot.lu_ii = Some(lu);
                        slot.w_ib = w_ib;
                        slot.a_bi_nz = a_bi_nz;
                        slot.k_gamma = k_gamma;
                    } else {
                        slot.lu_ii = None;
                        slot.w_ib = Mat::zeros(0, nb);
                        slot.a_bi_nz = Vec::new();
                        slot.k_gamma = a_bb;
                    }
                    slot.harm_key = hkey;
                }

                let y_i = if ni > 0 {
                    let mut y = r_i;
                    let view = MatMut::from_column_major_slice_mut(&mut y, ni, 1);
                    slot.lu_ii.as_ref().unwrap().solve_in_place(view);
                    y
                } else {
                    Vec::new()
                };
                let mut r_g = r_b;
                for &(b, i, v) in &slot.a_bi_nz {
                    r_g[b] -= v * y_i[i];
                }
                Ok((slot.i_dofs.clone(), y_i, r_g))
            };

            let (i_dofs1, y1_i, rg1) = condense_complex_sub(
                &self.stator,
                &mut self.schur.cplx_stator,
                self.stator.epoch,
                &self.gap_stator_dofs,
                &k1_trips,
                &k1_rhs,
                stator_exc,
                &v_idx1,
                ns1,
                nv1,
            )?;
            let (i_dofs2, y2_i, rg2) = condense_complex_sub(
                &self.rotor,
                &mut self.schur.cplx_rotor,
                self.rotor.epoch,
                &self.gap_rotor_dofs,
                &k2_trips,
                &k2_rhs,
                rotor_exc,
                &v_idx2,
                ns2,
                nv2,
            )?;

            let c1 = self.schur.cplx_stator.as_ref().unwrap();
            let c2 = self.schur.cplx_rotor.as_ref().unwrap();
            let nb1 = ngs1 + ns1 + nv1;
            let nb2 = ngs2 + ns2 + nv2;
            let mut inactive_mask = vec![false; nm];
            for &r in &mortar.inactive_rows {
                if r < nm {
                    inactive_mask[r] = true;
                }
            }
            let mut k_scale = 1.0f64;
            for b in 0..nb1 {
                k_scale = k_scale.max(c1.k_gamma[(b, b)].norm());
            }
            for b in 0..nb2 {
                k_scale = k_scale.max(c2.k_gamma[(b, b)].norm());
            }
            let mut m_scale = 1.0e-30f64;
            for &(row, _, v) in &mortar.m_trips {
                if !inactive_mask[row] {
                    m_scale = m_scale.max(v.abs());
                }
            }
            for &(row, _, v) in &mortar.d_trips {
                if !inactive_mask[row] {
                    m_scale = m_scale.max(v.abs());
                }
            }
            let s_m = k_scale / m_scale;

            let s_dim = nb1 + nb2 + nm;
            let mut s_mat = Mat::<C64>::zeros(s_dim, s_dim);
            for c in 0..nb1 {
                for r in 0..nb1 {
                    s_mat[(r, c)] = c1.k_gamma[(r, c)];
                }
            }
            for c in 0..nb2 {
                for r in 0..nb2 {
                    s_mat[(nb1 + r, nb1 + c)] = c2.k_gamma[(r, c)];
                }
            }
            let off_m = nb1 + nb2;
            for &(row, col, v) in &mortar.m_trips {
                if !inactive_mask[row] {
                    let b = self.gap_stator_pos[&col];
                    let sv = C64::new(s_m * v, 0.0);
                    s_mat[(b, off_m + row)] += sv;
                    s_mat[(off_m + row, b)] += sv;
                }
            }
            for &(row, col, v) in &mortar.d_trips {
                if !inactive_mask[row] {
                    let b = self.gap_rotor_pos[&col];
                    let sv = C64::new(-s_m * v, 0.0);
                    s_mat[(nb1 + b, off_m + row)] += sv;
                    s_mat[(off_m + row, nb1 + b)] += sv;
                }
            }
            for &r in &mortar.inactive_rows {
                s_mat[(off_m + r, off_m + r)] = C64::new(k_scale, 0.0);
            }

            let rhs_if = Mat::<C64>::from_fn(s_dim, 1, |row, _| {
                if row < nb1 {
                    rg1[row]
                } else if row < nb1 + nb2 {
                    rg2[row - nb1]
                } else {
                    let mr = row - off_m;
                    if inactive_mask[mr] { C64::new(0.0, 0.0) } else { C64::new(s_m * mortar.rhs_c[mr], 0.0) }
                }
            });
            let s_lu = s_mat.partial_piv_lu();
            let x_if = Solve::solve(&s_lu, &rhs_if);

            let u1_b: Vec<C64> = (0..nb1).map(|i| x_if[(i, 0)]).collect();
            let u2_b: Vec<C64> = (0..nb2).map(|i| x_if[(nb1 + i, 0)]).collect();
            let mut u1_i = y1_i;
            for c in 0..nb1 {
                let uc = u1_b[c];
                if uc != C64::new(0.0, 0.0) {
                    for i in 0..c1.ni {
                        u1_i[i] -= c1.w_ib[(i, c)] * uc;
                    }
                }
            }
            let mut u2_i = y2_i;
            for c in 0..nb2 {
                let uc = u2_b[c];
                if uc != C64::new(0.0, 0.0) {
                    for i in 0..c2.ni {
                        u2_i[i] -= c2.w_ib[(i, c)] * uc;
                    }
                }
            }

            let mut out = vec![C64::new(0.0, 0.0); n_tot];
            for (idx, &d) in i_dofs1.iter().enumerate() {
                out[d] = u1_i[idx];
            }
            for (b, &d) in self.gap_stator_dofs.iter().enumerate() {
                out[d] = u1_b[b];
            }
            for k in 0..(ns1 + nv1) {
                out[s1_off + k] = u1_b[ngs1 + k];
            }
            for (idx, &d) in i_dofs2.iter().enumerate() {
                out[nf1 + d] = u2_i[idx];
            }
            for (b, &d) in self.gap_rotor_dofs.iter().enumerate() {
                out[nf1 + d] = u2_b[b];
            }
            for k in 0..(ns2 + nv2) {
                out[s2_off + k] = u2_b[ngs2 + k];
            }
            for r in 0..nm {
                out[nf1 + nf2 + r] = x_if[(off_m + r, 0)] * s_m;
            }
            out
        } else {
            let mut trips: Vec<(usize, usize, C64)> = Vec::new();
            let mut rhs = vec![C64::new(0.0, 0.0); n_tot];

            for (r, c, v) in k1_trips {
                trips.push((r, c, C64::new(v, 0.0)));
            }
            for (d, &v) in k1_rhs.iter().enumerate() {
                rhs[d] += C64::new(v, 0.0);
            }
            for &(r, c, v) in &self.stator.mass_trips {
                trips.push((r, c, C64::new(0.0, omega * v)));
            }

            for (r, c, v) in k2_trips {
                trips.push((nf1 + r, nf1 + c, C64::new(v, 0.0)));
            }
            for (d, &v) in k2_rhs.iter().enumerate() {
                rhs[nf1 + d] += C64::new(v, 0.0);
            }
            for &(r, c, v) in &self.rotor.mass_trips {
                trips.push((nf1 + r, nf1 + c, C64::new(0.0, omega * v)));
            }

            let (w1, r1) = build_harm_sub_windings(&self.stator, stator_exc, &v_idx1, nf1);
            for (r, c, v) in w1 {
                let gr = if r < nf1 { r } else { s1_off + (r - nf1) };
                let gc = if c < nf1 { c } else { s1_off + (c - nf1) };
                trips.push((gr, gc, v));
            }
            for (idx, &v) in r1.iter().enumerate() {
                let gi = if idx < nf1 { idx } else { s1_off + (idx - nf1) };
                rhs[gi] += v;
            }

            let (w2, r2) = build_harm_sub_windings(&self.rotor, rotor_exc, &v_idx2, nf2);
            for (r, c, v) in w2 {
                let gr = if r < nf2 { nf1 + r } else { s2_off + (r - nf2) };
                let gc = if c < nf2 { nf1 + c } else { s2_off + (c - nf2) };
                trips.push((gr, gc, v));
            }
            for (idx, &v) in r2.iter().enumerate() {
                let gi = if idx < nf2 { nf1 + idx } else { s2_off + (idx - nf2) };
                rhs[gi] += v;
            }

            let inactive_set: HashSet<usize> = mortar.inactive_rows.iter().copied().collect();
            for &(row, col, v) in &mortar.m_trips {
                if !inactive_set.contains(&row) {
                    trips.push((col, nf1 + nf2 + row, C64::new(v, 0.0)));
                    trips.push((nf1 + nf2 + row, col, C64::new(v, 0.0)));
                }
            }
            for &(row, col, v) in &mortar.d_trips {
                if !inactive_set.contains(&row) {
                    trips.push((nf1 + col, nf1 + nf2 + row, C64::new(-v, 0.0)));
                    trips.push((nf1 + nf2 + row, nf1 + col, C64::new(-v, 0.0)));
                }
            }
            for (r, &vc) in mortar.rhs_c.iter().enumerate() {
                if !inactive_set.contains(&r) {
                    rhs[nf1 + nf2 + r] = C64::new(vc, 0.0);
                }
            }
            for &r in &mortar.inactive_rows {
                trips.push((nf1 + nf2 + r, nf1 + nf2 + r, C64::new(1.0, 0.0)));
            }

            let ep_cplx = self.epoch + 40_000 + (nv1 as u64) * 100 + nv2 as u64;
            self.cache_cplx.solve(n_tot, ep_cplx, &trips, &rhs)?
        };
        let a1 = self.stator.dof_map.expand_complex(&sol[..nf1]);
        let a2 = self.rotor.dof_map.expand_complex(&sol[nf1..nf1 + nf2]);
        let lam = sol[nf1 + nf2..s1_off].to_vec();

        let extract_harm = |m: &Fem2dModel,
                            exc_list: &[HarmonicExcitation],
                            az: &[C64],
                            s_off: usize,
                            ns: usize,
                            v_idx: &[Option<usize>]|
         -> (Vec<C64>, Vec<C64>, Vec<C64>) {
            let solid_psi: Vec<C64> = (0..ns).map(|s| sol[s_off + s]).collect();
            let mut wc = Vec::with_capacity(m.windings.len());
            let mut wv = Vec::with_capacity(m.windings.len());
            let mut s_cur = 0usize;
            for (wk, w) in m.windings.iter().enumerate() {
                let cw = &m.compiled_windings[wk];
                let exc = exc_list.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
                let cur = match exc {
                    HarmonicExcitation::Current(i_ac) => i_ac,
                    HarmonicExcitation::Voltage(_) => sol[v_idx[wk].unwrap()],
                };
                wc.push(cur);
                if !w.solid {
                    let mut psi_link = C64::new(0.0, 0.0);
                    for arm in &cw.arms {
                        for (i, &c) in arm.vec_full.iter().enumerate() {
                            psi_link += az[i] * (m.depth * c);
                        }
                    }
                    let r_t = w.resistance_at_temp();
                    let v = match exc {
                        HarmonicExcitation::Voltage(va) => va,
                        HarmonicExcitation::Current(_) => {
                            cur * C64::new(r_t, omega * w.l_end) + C64::new(0.0, omega) * psi_link
                        }
                    };
                    wv.push(v);
                } else {
                    let mut sum_psi = C64::new(0.0, 0.0);
                    for _ in &cw.arms {
                        sum_psi += solid_psi[s_cur];
                        s_cur += 1;
                    }
                    let r_end = w.resistance_at_temp();
                    let v = match exc {
                        HarmonicExcitation::Voltage(va) => va,
                        HarmonicExcitation::Current(_) => cur * C64::new(r_end, omega * w.l_end) + sum_psi * m.depth,
                    };
                    wv.push(v);
                }
            }
            (solid_psi, wc, wv)
        };

        let (sp1, wc1, wv1) = extract_harm(&self.stator, stator_exc, &a1, s1_off, ns1, &v_idx1);
        let (sp2, wc2, wv2) = extract_harm(&self.rotor, rotor_exc, &a2, s2_off, ns2, &v_idx2);

        let s_sol = self.stator.postprocess_harmonic(omega, a1, wc1, wv1, &sp1, Some(&nu1))?;
        let r_sol = self.rotor.postprocess_harmonic(omega, a2, wc2, wv2, &sp2, Some(&nu2))?;

        Ok(SlidingHarmonicSolution { stator: s_sol, rotor: r_sol, multipliers: lam, shift })
    }

    /// Solves a time-harmonic sweep across `(omegas[k], shifts[k], stator_excs[k], rotor_excs[k])`,
    /// reusing symbolic complex LU factorizations and per-subdomain condensations across workers
    /// bounded by `performance_cores().min(thread_budget())` and available memory, using strictly
    /// `Par::Seq` inside each worker to prevent nested Rayon contention.
    pub fn solve_harmonic_sweep(
        &mut self,
        omegas: &[f64],
        shifts: &[f64],
        stator_excs: &[Vec<HarmonicExcitation>],
        rotor_excs: &[Vec<HarmonicExcitation>],
    ) -> Result<Vec<SlidingHarmonicSolution>, String> {
        let n = omegas.len();
        if shifts.len() != n || stator_excs.len() != n || rotor_excs.len() != n {
            return Err("solve_harmonic_sweep: sweep slice lengths differ".into());
        }
        self.ensure_prepared()?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_dofs = self.stator.dof_map.n_free + self.rotor.dof_map.n_free + self.gap_rotor_dofs.len();
        let est_bytes = n_dofs.saturating_mul(2048).max(4 * 1024 * 1024);
        let n_workers = sweep_worker_count(n, est_bytes);
        if n_workers <= 1 {
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                out.push(self.solve_harmonic(omegas[k], shifts[k], &stator_excs[k], &rotor_excs[k])?);
            }
            return Ok(out);
        }
        let chunk = n.div_ceil(n_workers);
        let base_model = &*self;
        let per_chunk: Vec<Result<Vec<(usize, SlidingHarmonicSolution)>, String>> =
            crate::exec::run_with_threads(n_workers, || {
                (0..n_workers)
                    .into_par_iter()
                    .map(|w| {
                        crate::exec::with_thread_budget(Some(1), || {
                            let start = w * chunk;
                            let end = ((w + 1) * chunk).min(n);
                            if start >= end {
                                return Ok(Vec::new());
                            }
                            let mut local = base_model.clone();
                            let mut res = Vec::with_capacity(end - start);
                            for k in start..end {
                                let sol = local.solve_harmonic(omegas[k], shifts[k], &stator_excs[k], &rotor_excs[k])?;
                                res.push((k, sol));
                            }
                            Ok(res)
                        })
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<SlidingHarmonicSolution>> = vec![None; n];
        for chunk_res in per_chunk {
            for (k, sol) in chunk_res? {
                ordered[k] = Some(sol);
            }
        }
        Ok(ordered.into_iter().map(|s| s.unwrap()).collect())
    }
}

/// Combined solution of a multi-band 2D sliding model (one stator coupled to $K \ge 1$
/// independent moving sub-meshes across $K$ disjoint sliding interfaces).
#[derive(Clone, Debug)]
pub struct MultiSlidingSolution {
    pub stator: Fem2dSolution,
    pub movers: Vec<Fem2dSolution>,
    pub shifts: Vec<f64>,
    pub newton_iters: usize,
}

/// Coupled 2D mortar solver supporting multiple independent moving bands (`movers[k]`,
/// `interfaces[k]`) against a shared stationary `stator` sub-mesh.
///
/// Assembles the saddle-point system
/// $$\begin{bmatrix} K_s & 0 & M^T \\ 0 & \operatorname{diag}(K_{r,k}) & -D^T \\ M & -D & 0 \end{bmatrix}
/// \begin{bmatrix} a_s \\ a_r \\ \lambda \end{bmatrix} = \begin{bmatrix} f_s \\ f_r \\ f_c \end{bmatrix}$$
/// with independent shifts $\theta_k$ / $x_k$ on each band.
pub struct MultiSlidingModel2D {
    pub stator: Fem2dModel,
    pub movers: Vec<Fem2dModel>,
    pub interfaces: Vec<SlidingInterface>,
    cache_real: SparseRealCache,
    cached_stator_segs: Vec<Vec<ParamSeg>>,
    cached_mover_segs: Vec<Vec<ParamSeg>>,
    rt_newton_tol: Option<f64>,
    prepared: bool,
    step_seq: u64,
}

impl MultiSlidingModel2D {
    pub fn new(stator: Fem2dModel, movers: Vec<Fem2dModel>, interfaces: Vec<SlidingInterface>) -> Self {
        Self {
            stator,
            movers,
            interfaces,
            cache_real: SparseRealCache::default(),
            cached_stator_segs: Vec::new(),
            cached_mover_segs: Vec::new(),
            rt_newton_tol: None,
            prepared: false,
            step_seq: 0,
        }
    }

    /// Overrides the Newton-Raphson relative convergence tolerance on the coupled multi-band solver
    /// (`None` restores the strict `1e-11` default).
    pub fn set_rt_newton_tol(&mut self, tol: Option<f64>) {
        self.rt_newton_tol = tol.map(|t| t.clamp(1e-13, 1e-2));
        self.stator.set_rt_newton_tol(tol);
        for m in &mut self.movers {
            m.set_rt_newton_tol(tol);
        }
    }

    pub fn prepare(&mut self) -> Result<(), String> {
        if self.movers.len() != self.interfaces.len() {
            return Err("MultiSlidingModel2D: movers and interfaces count mismatch".into());
        }
        self.stator.prepare()?;
        self.cached_stator_segs.clear();
        self.cached_mover_segs.clear();
        for (m, iface) in self.movers.iter_mut().zip(&self.interfaces) {
            m.prepare()?;
            self.cached_stator_segs.push(build_param_segs(
                &iface.geom,
                &self.stator.nodes,
                &iface.stator_edges,
                self.stator.is_tri6,
            ));
            self.cached_mover_segs.push(build_param_segs(&iface.geom, &m.nodes, &iface.rotor_edges, m.is_tri6));
        }
        self.prepared = true;
        Ok(())
    }

    fn ensure_prepared(&mut self) -> Result<(), String> {
        if !self.prepared || !self.stator.prepared || self.movers.iter().any(|m| !m.prepared) {
            self.prepare()?;
        }
        Ok(())
    }

    pub fn commit_step(&mut self, cf: Coef) {
        self.stator.commit_step(cf);
        for m in &mut self.movers {
            m.commit_step(cf);
        }
    }

    fn assemble_mortars(&self, shifts: &[f64]) -> Result<Vec<MortarCoupling>, String> {
        let mut out = Vec::with_capacity(self.movers.len());
        for k in 0..self.movers.len() {
            let sh = shifts.get(k).copied().unwrap_or(0.0);
            out.push(assemble_mortar_segs(
                &self.stator,
                &self.movers[k],
                &self.interfaces[k],
                &self.cached_stator_segs[k],
                &self.cached_mover_segs[k],
                sh,
            )?);
        }
        Ok(out)
    }

    fn static_rhs(m: &Fem2dModel, currents: &[f64]) -> Vec<f64> {
        let nf = m.dof_map.n_free;
        let mut f = vec![0.0; nf];
        for (wk, cw) in m.compiled_windings.iter().enumerate() {
            if m.windings[wk].solid {
                continue;
            }
            let cur = currents.get(wk).copied().unwrap_or(0.0);
            if cur == 0.0 {
                continue;
            }
            for arm in &cw.arms {
                for d in 0..nf {
                    f[d] += cur * arm.vec_free[d];
                }
            }
        }
        f
    }

    /// Solves nonlinear 2D magnetostatics across all sliding bands at independent `shifts[k]`.
    pub fn solve_static(
        &mut self,
        shifts: &[f64],
        stator_currents: &[f64],
        mover_currents: &[Vec<f64>],
    ) -> Result<MultiSlidingSolution, String> {
        self.ensure_prepared()?;
        let mortars = self.assemble_mortars(shifts)?;
        let nb = self.movers.len();
        let nf_s = self.stator.dof_map.n_free;
        let mut off_m = Vec::with_capacity(nb);
        let mut cur_off = nf_s;
        for m in &self.movers {
            off_m.push(cur_off);
            cur_off += m.dof_map.n_free;
        }
        let mut off_l = Vec::with_capacity(nb);
        for mc in &mortars {
            off_l.push(cur_off);
            cur_off += mc.n_mult;
        }
        let n_tot = cur_off;

        let f_s = Self::static_rhs(&self.stator, stator_currents);
        let f_m: Vec<Vec<f64>> = self
            .movers
            .iter()
            .enumerate()
            .map(|(k, m)| {
                let mc = mover_currents.get(k).map(Vec::as_slice).unwrap_or(&[]);
                Self::static_rhs(m, mc)
            })
            .collect();
        let inactive_sets: Vec<HashSet<usize>> =
            mortars.iter().map(|mc| mc.inactive_rows.iter().copied().collect()).collect();

        let mut x = vec![0.0; n_tot];
        for i in 0..self.stator.nodes.len() {
            if let Some(d) = self.stator.dof_map.dof[i] {
                x[d] = self.stator.dof_map.sgn[i] * self.stator.a_curr[i];
            }
        }
        for (k, m) in self.movers.iter().enumerate() {
            for i in 0..m.nodes.len() {
                if let Some(d) = m.dof_map.dof[i] {
                    x[off_m[k] + d] = m.dof_map.sgn[i] * m.a_curr[i];
                }
            }
        }

        self.step_seq += 1;
        let ep = self.step_seq;
        let mut iters = 0usize;
        {
            let stator = &self.stator;
            let movers = &self.movers;
            let cache_real = &mut self.cache_real;
            let eval_sys = |xc: &[f64], with_tangent: bool| -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
                let as_full = stator.dof_map.expand(&xc[..nf_s]);
                let (rs, ts, _) = stator.assemble_magnetic_opts(&as_full, with_tangent, false)?;
                let mut res = vec![0.0; n_tot];
                for d in 0..nf_s {
                    res[d] = rs[d] - f_s[d];
                }
                let mut trips = if with_tangent { ts } else { Vec::new() };
                for (k, m) in movers.iter().enumerate() {
                    let nfk = m.dof_map.n_free;
                    let ak_full = m.dof_map.expand(&xc[off_m[k]..off_m[k] + nfk]);
                    let (rk, tk, _) = m.assemble_magnetic_opts(&ak_full, with_tangent, false)?;
                    for d in 0..nfk {
                        res[off_m[k] + d] = rk[d] - f_m[k][d];
                    }
                    if with_tangent {
                        for (r, c, v) in tk {
                            trips.push((off_m[k] + r, off_m[k] + c, v));
                        }
                    }
                    let mc = &mortars[k];
                    let inact = &inactive_sets[k];
                    let lo = off_l[k];
                    for r in 0..mc.n_mult {
                        res[lo + r] = -mc.rhs_c[r];
                    }
                    for &(row, col, v) in &mc.m_trips {
                        if inact.contains(&row) {
                            continue;
                        }
                        res[col] += v * xc[lo + row];
                        res[lo + row] += v * xc[col];
                        if with_tangent {
                            trips.push((col, lo + row, v));
                            trips.push((lo + row, col, v));
                        }
                    }
                    for &(row, col, v) in &mc.d_trips {
                        if inact.contains(&row) {
                            continue;
                        }
                        res[off_m[k] + col] -= v * xc[lo + row];
                        res[lo + row] -= v * xc[off_m[k] + col];
                        if with_tangent {
                            trips.push((off_m[k] + col, lo + row, -v));
                            trips.push((lo + row, off_m[k] + col, -v));
                        }
                    }
                    for &r in &mc.inactive_rows {
                        res[lo + r] = xc[lo + r];
                        if with_tangent {
                            trips.push((lo + r, lo + r, 1.0));
                        }
                    }
                }
                Ok((res, trips))
            };

            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            for it in 0..40 {
                iters = it + 1;
                let res_chk = match cached_res.take() {
                    Some(r) => r,
                    None => eval_sys(&x, false)?.0,
                };
                let r2_chk: f64 = res_chk.iter().map(|v| v * v).sum();
                let r_norm_chk = r2_chk.sqrt();
                if it == 0 {
                    scale_ref = r_norm_chk.max(1.0);
                }
                if r_norm_chk <= rel_tol * scale_ref || r_norm_chk <= abs_tol {
                    break;
                }
                let (res, trips) = eval_sys(&x, true)?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
                let dx = cache_real.solve_sym_indef(n_tot, ep, &trips, &neg_res)?;
                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let (r_try, _) = eval_sys(&x_try, false)?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                let step_n = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                let x_n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                if let Some(ref r_acc) = accepted_r {
                    let rn = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if rn <= rel_tol * scale_ref || rn <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x_n) && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref {
                    break;
                }
            }
        }

        let as_full = self.stator.dof_map.expand(&x[..nf_s]);
        self.stator.a_curr = as_full.clone();
        self.stator.a_prev = as_full.clone();
        self.stator.a_prev2 = as_full.clone();
        self.stator.da_dt_prev.fill(0.0);
        for (wk, w) in self.stator.windings.iter().enumerate() {
            let cur = if w.solid { 0.0 } else { stator_currents.get(wk).copied().unwrap_or(0.0) };
            self.stator.i_curr[wk] = cur;
            self.stator.i_prev[wk] = cur;
            self.stator.i_prev2[wk] = cur;
        }
        let s_sol = self.stator.postprocess(
            &as_full,
            &self.stator.i_curr.clone(),
            &vec![0.0; self.stator.windings.len()],
            None,
            iters,
        )?;

        let mut m_sols = Vec::with_capacity(nb);
        for (k, m) in self.movers.iter_mut().enumerate() {
            let nfk = m.dof_map.n_free;
            let ak_full = m.dof_map.expand(&x[off_m[k]..off_m[k] + nfk]);
            m.a_curr = ak_full.clone();
            m.a_prev = ak_full.clone();
            m.a_prev2 = ak_full.clone();
            m.da_dt_prev.fill(0.0);
            let mc = mover_currents.get(k).map(Vec::as_slice).unwrap_or(&[]);
            for (wk, w) in m.windings.iter().enumerate() {
                let cur = if w.solid { 0.0 } else { mc.get(wk).copied().unwrap_or(0.0) };
                m.i_curr[wk] = cur;
                m.i_prev[wk] = cur;
                m.i_prev2[wk] = cur;
            }
            m_sols.push(m.postprocess(&ak_full, &m.i_curr.clone(), &vec![0.0; m.windings.len()], None, iters)?);
        }

        Ok(MultiSlidingSolution { stator: s_sol, movers: m_sols, shifts: shifts.to_vec(), newton_iters: iters })
    }

    /// Evaluates one coupled transient MQS step across all sliding bands at `shifts[k]`.
    pub fn step_transient(
        &mut self,
        cf: Coef,
        shifts: &[f64],
        stator_exc: &[TransientExcitation],
        mover_excs: &[Vec<TransientExcitation>],
    ) -> Result<MultiSlidingSolution, String> {
        self.ensure_prepared()?;
        let mortars = self.assemble_mortars(shifts)?;
        let nb = self.movers.len();
        let nf_s = self.stator.dof_map.n_free;
        let mut off_m = Vec::with_capacity(nb);
        let mut cur_off = nf_s;
        for m in &self.movers {
            off_m.push(cur_off);
            cur_off += m.dof_map.n_free;
        }
        let mut off_l = Vec::with_capacity(nb);
        for mc in &mortars {
            off_l.push(cur_off);
            cur_off += mc.n_mult;
        }

        let assign_v_idx = |m: &Fem2dModel, excs: &[TransientExcitation], cur_off: &mut usize| -> Vec<Option<usize>> {
            let mut v = vec![None; m.windings.len()];
            for (wk, w) in m.windings.iter().enumerate() {
                if !w.solid && matches!(excs.get(wk), Some(TransientExcitation::Voltage(_))) {
                    v[wk] = Some(*cur_off);
                    *cur_off += 1;
                }
            }
            v
        };
        let v_idx_s = assign_v_idx(&self.stator, stator_exc, &mut cur_off);
        let mut v_idx_m = Vec::with_capacity(nb);
        for (k, m) in self.movers.iter().enumerate() {
            let excs = mover_excs.get(k).map(Vec::as_slice).unwrap_or(&[]);
            v_idx_m.push(assign_v_idx(m, excs, &mut cur_off));
        }
        let n_tot = cur_off;

        let build_hist = |m: &Fem2dModel| -> (Vec<f64>, Vec<f64>) {
            let nf = m.dof_map.n_free;
            let mut h_a = vec![0.0; nf];
            for i in 0..m.nodes.len() {
                if let Some(d) = m.dof_map.dof[i] {
                    let s = m.dof_map.sgn[i];
                    h_a[d] = s * (cf.a1 * m.a_prev[i] + cf.a2 * m.a_prev2[i] + cf.b1 * m.da_dt_prev[i]);
                }
            }
            let mut mh = vec![0.0; nf];
            for &(r, c, v) in &m.mass_trips {
                mh[r] += v * h_a[c];
            }
            (h_a, mh)
        };
        let (h_s, mh_s) = build_hist(&self.stator);
        let h_m: Vec<(Vec<f64>, Vec<f64>)> = self.movers.iter().map(build_hist).collect();
        let inactive_sets: Vec<HashSet<usize>> =
            mortars.iter().map(|mc| mc.inactive_rows.iter().copied().collect()).collect();

        let mut x = vec![0.0; n_tot];
        for i in 0..self.stator.nodes.len() {
            if let Some(d) = self.stator.dof_map.dof[i] {
                x[d] = self.stator.dof_map.sgn[i] * self.stator.a_curr[i];
            }
        }
        for (wk, vi) in v_idx_s.iter().enumerate() {
            if let Some(idx) = *vi {
                x[idx] = self.stator.i_curr[wk];
            }
        }
        for (k, m) in self.movers.iter().enumerate() {
            for i in 0..m.nodes.len() {
                if let Some(d) = m.dof_map.dof[i] {
                    x[off_m[k] + d] = m.dof_map.sgn[i] * m.a_curr[i];
                }
            }
            for (wk, vi) in v_idx_m[k].iter().enumerate() {
                if let Some(idx) = *vi {
                    x[idx] = m.i_curr[wk];
                }
            }
        }

        let stamp_windings = |m: &Fem2dModel,
                              exc_list: &[TransientExcitation],
                              v_idx: &[Option<usize>],
                              a_f: &[f64],
                              h_a: &[f64],
                              offset: usize,
                              xc: &[f64],
                              with_tangent: bool,
                              res: &mut [f64],
                              trips: &mut Vec<(usize, usize, f64)>| {
            for (wk, w) in m.windings.iter().enumerate() {
                if w.solid {
                    continue;
                }
                let cw = &m.compiled_windings[wk];
                let exc = exc_list.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                let cur = match exc {
                    TransientExcitation::Current(iv) => iv,
                    TransientExcitation::Voltage(_) => xc[v_idx[wk].unwrap()],
                };
                for arm in &cw.arms {
                    for d in 0..a_f.len() {
                        if arm.vec_free[d] != 0.0 {
                            res[offset + d] -= cur * arm.vec_free[d];
                            if with_tangent && let Some(vi) = v_idx[wk] {
                                trips.push((offset + d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(vt) = exc {
                    let vi = v_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i = cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..a_f.len() {
                            if arm.vec_free[d] != 0.0 {
                                dpsi_dt += m.depth * arm.vec_free[d] * (cf.a0 * a_f[d] + h_a[d]);
                                if with_tangent {
                                    trips.push((vi, offset + d, cf.a0 * m.depth * arm.vec_free[d]));
                                }
                            }
                        }
                    }
                    res[vi] = r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt - vt;
                    if with_tangent {
                        trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                    }
                }
            }
        };

        self.step_seq += 1;
        let ep = self.step_seq;
        let mut iters = 0usize;
        {
            let stator = &self.stator;
            let movers = &self.movers;
            let cache_real = &mut self.cache_real;
            let eval_sys = |xc: &[f64], with_tangent: bool| -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
                let as_f = &xc[..nf_s];
                let as_full = stator.dof_map.expand(as_f);
                let (rs, ts, _) = stator.assemble_magnetic_opts(&as_full, with_tangent, false)?;
                let mut res = vec![0.0; n_tot];
                for d in 0..nf_s {
                    res[d] = rs[d] + mh_s[d];
                }
                let mut trips = if with_tangent { ts } else { Vec::new() };
                for &(r, c, v) in &stator.mass_trips {
                    res[r] += cf.a0 * v * as_f[c];
                    if with_tangent {
                        trips.push((r, c, cf.a0 * v));
                    }
                }
                stamp_windings(stator, stator_exc, &v_idx_s, as_f, &h_s, 0, xc, with_tangent, &mut res, &mut trips);

                for (k, m) in movers.iter().enumerate() {
                    let nfk = m.dof_map.n_free;
                    let ak_f = &xc[off_m[k]..off_m[k] + nfk];
                    let ak_full = m.dof_map.expand(ak_f);
                    let (rk, tk, _) = m.assemble_magnetic_opts(&ak_full, with_tangent, false)?;
                    for d in 0..nfk {
                        res[off_m[k] + d] = rk[d] + h_m[k].1[d];
                    }
                    if with_tangent {
                        for (r, c, v) in tk {
                            trips.push((off_m[k] + r, off_m[k] + c, v));
                        }
                    }
                    for &(r, c, v) in &m.mass_trips {
                        res[off_m[k] + r] += cf.a0 * v * ak_f[c];
                        if with_tangent {
                            trips.push((off_m[k] + r, off_m[k] + c, cf.a0 * v));
                        }
                    }
                    let excs = mover_excs.get(k).map(Vec::as_slice).unwrap_or(&[]);
                    stamp_windings(
                        m,
                        excs,
                        &v_idx_m[k],
                        ak_f,
                        &h_m[k].0,
                        off_m[k],
                        xc,
                        with_tangent,
                        &mut res,
                        &mut trips,
                    );

                    let mc = &mortars[k];
                    let inact = &inactive_sets[k];
                    let lo = off_l[k];
                    for r in 0..mc.n_mult {
                        res[lo + r] = -mc.rhs_c[r];
                    }
                    for &(row, col, v) in &mc.m_trips {
                        if inact.contains(&row) {
                            continue;
                        }
                        res[col] += v * xc[lo + row];
                        res[lo + row] += v * as_f[col];
                        if with_tangent {
                            trips.push((col, lo + row, v));
                            trips.push((lo + row, col, v));
                        }
                    }
                    for &(row, col, v) in &mc.d_trips {
                        if inact.contains(&row) {
                            continue;
                        }
                        res[off_m[k] + col] -= v * xc[lo + row];
                        res[lo + row] -= v * ak_f[col];
                        if with_tangent {
                            trips.push((off_m[k] + col, lo + row, -v));
                            trips.push((lo + row, off_m[k] + col, -v));
                        }
                    }
                    for &r in &mc.inactive_rows {
                        res[lo + r] = xc[lo + r];
                        if with_tangent {
                            trips.push((lo + r, lo + r, 1.0));
                        }
                    }
                }
                Ok((res, trips))
            };

            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            let is_sym_saddle = v_idx_s.iter().all(|v| v.is_none())
                && v_idx_m.iter().all(|row| row.iter().all(|v| v.is_none()));
            for it in 0..40 {
                iters = it + 1;
                let res_chk = match cached_res.take() {
                    Some(r) => r,
                    None => eval_sys(&x, false)?.0,
                };
                let r2_chk: f64 = res_chk.iter().map(|v| v * v).sum();
                let r_norm_chk = r2_chk.sqrt();
                if it == 0 {
                    scale_ref = r_norm_chk.max(1.0);
                }
                if r_norm_chk <= rel_tol * scale_ref || r_norm_chk <= abs_tol {
                    break;
                }
                let (res, trips) = eval_sys(&x, true)?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
                let dx = if is_sym_saddle {
                    cache_real.solve_sym_indef(n_tot, ep, &trips, &neg_res)?
                } else {
                    cache_real.solve(n_tot, ep, &trips, &neg_res)?
                };
                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let (r_try, _) = eval_sys(&x_try, false)?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                let step_n = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                let x_n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                if let Some(ref r_acc) = accepted_r {
                    let rn = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if rn <= rel_tol * scale_ref || rn <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x_n) && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref {
                    break;
                }
            }
        }

        let finish_sub = |m: &mut Fem2dModel,
                          a_f: &[f64],
                          excs: &[TransientExcitation],
                          v_idx: &[Option<usize>]|
         -> Result<Fem2dSolution, String> {
            let a_full = m.dof_map.expand(a_f);
            m.a_curr = a_full.clone();
            let mut w_cur = vec![0.0; m.windings.len()];
            let mut w_volt = vec![0.0; m.windings.len()];
            for (wk, w) in m.windings.iter().enumerate() {
                if w.solid {
                    continue;
                }
                match excs.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0)) {
                    TransientExcitation::Current(iv) => {
                        w_cur[wk] = iv;
                        let r_t = w.resistance_at_temp();
                        let di_dt =
                            cf.a0 * iv + cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                        let mut dpsi_dt = 0.0;
                        for arm in &m.compiled_windings[wk].arms {
                            for (i, &c) in arm.vec_full.iter().enumerate() {
                                if c != 0.0 {
                                    let da = cf.a0 * a_full[i]
                                        + cf.a1 * m.a_prev[i]
                                        + cf.a2 * m.a_prev2[i]
                                        + cf.b1 * m.da_dt_prev[i];
                                    dpsi_dt += m.depth * c * da;
                                }
                            }
                        }
                        w_volt[wk] = r_t * iv + w.l_end * di_dt + dpsi_dt;
                    }
                    TransientExcitation::Voltage(vt) => {
                        w_cur[wk] = x[v_idx[wk].unwrap()];
                        w_volt[wk] = vt;
                    }
                }
                m.i_curr[wk] = w_cur[wk];
            }
            m.postprocess(&a_full, &w_cur, &w_volt, Some(cf), iters)
        };

        let s_sol = finish_sub(&mut self.stator, &x[..nf_s], stator_exc, &v_idx_s)?;
        let mut m_sols = Vec::with_capacity(nb);
        for (k, m) in self.movers.iter_mut().enumerate() {
            let nfk = m.dof_map.n_free;
            let excs = mover_excs.get(k).map(Vec::as_slice).unwrap_or(&[]);
            m_sols.push(finish_sub(m, &x[off_m[k]..off_m[k] + nfk], excs, &v_idx_m[k])?);
        }

        Ok(MultiSlidingSolution { stator: s_sol, movers: m_sols, shifts: shifts.to_vec(), newton_iters: iters })
    }
}

#[cfg(test)]
mod tests {
    use super::super::fem2d::{Bc2D, RegionProp2D, Winding2D};
    use super::super::materials::MagMaterial;
    use super::*;
    use crate::fe::{ElemShape, Mesh};

    fn build_annular_domain(
        r_in: f64,
        r_out: f64,
        nr: usize,
        nt: usize,
        reg_fn: impl Fn(f64, f64) -> u32,
    ) -> (Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>, Vec<u32>) {
        let mut nodes = Vec::with_capacity((nr + 1) * nt);
        for ir in 0..=nr {
            let r = r_in + (r_out - r_in) * (ir as f64 / nr as f64);
            for it in 0..nt {
                let th = 2.0 * PI * (it as f64) / (nt as f64);
                nodes.push([r * th.cos(), r * th.sin(), 0.0]);
            }
        }
        let mut elems = Vec::with_capacity(2 * nr * nt);
        let mut elem_region = Vec::with_capacity(2 * nr * nt);
        for ir in 0..nr {
            for it in 0..nt {
                let it1 = (it + 1) % nt;
                let n00 = (ir * nt + it) as u32;
                let n01 = (ir * nt + it1) as u32;
                let n10 = ((ir + 1) * nt + it) as u32;
                let n11 = ((ir + 1) * nt + it1) as u32;
                for tri in [[n00, n10, n11], [n00, n11, n01]] {
                    let cx = (nodes[tri[0] as usize][0] + nodes[tri[1] as usize][0] + nodes[tri[2] as usize][0]) / 3.0;
                    let cy = (nodes[tri[0] as usize][1] + nodes[tri[1] as usize][1] + nodes[tri[2] as usize][1]) / 3.0;
                    elem_region.push(reg_fn(cx, cy));
                    elems.push(tri.to_vec());
                }
            }
        }
        let inner_edges: Vec<[u32; 3]> = (0..nt).map(|it| [it as u32, ((it + 1) % nt) as u32, u32::MAX]).collect();
        let outer_edges: Vec<[u32; 3]> =
            (0..nt).map(|it| [((nr * nt) + it) as u32, ((nr * nt) + (it + 1) % nt) as u32, u32::MAX]).collect();
        let inner_nodes: Vec<u32> = (0..nt).map(|it| it as u32).collect();
        let outer_nodes: Vec<u32> = (0..nt).map(|it| (nr * nt + it) as u32).collect();
        let mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region, ..Default::default() };
        (mesh, inner_edges, outer_edges, inner_nodes, outer_nodes)
    }

    fn make_sliding_motor(pm_rotor: bool, sigma_rotor: f64) -> SlidingModel2D {
        let r_gap = 0.033;
        let (s_mesh, s_in_edges, _, _, s_out_nodes) = build_annular_domain(r_gap, 0.062, 5, 36, |x, y| {
            let r = x.hypot(y);
            if r > 0.050 {
                2 // nonlinear steel yoke
            } else if r > 0.038 {
                3 // winding coil slot region
            } else {
                1 // air gap stator side
            }
        });
        let (r_mesh, _, r_out_edges, _, _) = build_annular_domain(0.018, r_gap, 4, 30, |x, y| {
            let r = x.hypot(y);
            if r < 0.025 {
                11 // rotor core
            } else if pm_rotor && r < 0.031 {
                12 // PM ring
            } else {
                10 // air gap rotor side
            }
        });

        let mut stator = Fem2dModel::new(s_mesh, 0.05).unwrap();
        stator.set_region(1, RegionProp2D::default());
        stator.set_region(
            2,
            RegionProp2D { mat: MagMaterial::preset("M19"), sigma_override: Some(0.0), ..Default::default() },
        );
        stator.set_region(3, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.add_bc(Bc2D::Dirichlet { nodes: s_out_nodes.clone(), values: vec![0.0; s_out_nodes.len()] });
        stator.add_winding(Winding2D {
            name: "CoilA".into(),
            arms: vec![(3, 1.0)],
            turns: 20.0,
            r_dc: 0.25,
            l_end: 5e-4,
            ..Default::default()
        });

        let mut rotor = Fem2dModel::new(r_mesh, 0.05).unwrap();
        rotor.set_region(10, RegionProp2D::default());
        rotor.set_region(
            11,
            RegionProp2D { mat: MagMaterial::preset("M19"), sigma_override: Some(sigma_rotor), ..Default::default() },
        );
        if pm_rotor {
            let mut dirs = Vec::with_capacity(rotor.elems.len());
            for (ei, el) in rotor.elems.iter().enumerate() {
                if rotor.mesh.elem_region_of(ei) == 12 {
                    let cx = (rotor.nodes[el[0]][0] + rotor.nodes[el[1]][0] + rotor.nodes[el[2]][0]) / 3.0;
                    let cy = (rotor.nodes[el[0]][1] + rotor.nodes[el[1]][1] + rotor.nodes[el[2]][1]) / 3.0;
                    let th = cy.atan2(cx);
                    let sgn = if (2.0 * th).cos() >= 0.0 { 1.0 } else { -1.0 };
                    dirs.push(Some([sgn * th.cos(), sgn * th.sin()]));
                } else {
                    dirs.push(None);
                }
            }
            rotor.set_region(
                12,
                RegionProp2D { mat: MagMaterial::preset("N42"), sigma_override: Some(0.0), ..Default::default() },
            );
            rotor.set_elem_pm_dirs(dirs).unwrap();
        }

        let iface = SlidingInterface {
            geom: SlidingGeometry::Circular {
                center: [0.0, 0.0],
                radius: r_gap,
                period_rad: 2.0 * PI,
                anti_periodic: false,
            },
            stator_edges: s_in_edges,
            rotor_edges: r_out_edges,
        };
        SlidingModel2D::new(stator, rotor, iface)
    }

    #[test]
    fn floating_rotor_schur_matches_monolithic_and_chord_reuses_factors() {
        let mut model = make_sliding_motor(true, 0.0);
        let sol0 = model.solve_static(0.15, &[12.0], &[]).unwrap();
        assert!(sol0.stator.max_b > 0.1);
        assert!(sol0.rotor.max_b > 0.1);

        // Verify residual of exact monolithic static equations at Schur solution is < 1e-10
        let mortar = model.assemble_mortar_prepared(0.15).unwrap();
        let nf1 = model.stator.dof_map.n_free;
        let nf2 = model.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let mut x = vec![0.0; nf1 + nf2 + nm];
        for i in 0..model.stator.nodes.len() {
            if let Some(d) = model.stator.dof_map.dof[i] {
                x[d] = model.stator.dof_map.sgn[i] * sol0.stator.az[i];
            }
        }
        for i in 0..model.rotor.nodes.len() {
            if let Some(d) = model.rotor.dof_map.dof[i] {
                x[nf1 + d] = model.rotor.dof_map.sgn[i] * sol0.rotor.az[i];
            }
        }
        x[nf1 + nf2..].copy_from_slice(&sol0.multipliers);
        let mut f1 = vec![0.0; nf1];
        for arm in &model.stator.compiled_windings[0].arms {
            for d in 0..nf1 {
                f1[d] += 12.0 * arm.vec_free[d];
            }
        }
        let mut inactive = vec![false; nm];
        for &r in &mortar.inactive_rows {
            if r < nm {
                inactive[r] = true;
            }
        }
        let (r0_mono, _) = model
            .eval_static_sys(&vec![0.0; x.len()], &mortar, &inactive, &f1, &vec![0.0; nf2], x.len(), false)
            .unwrap();
        let r0_norm: f64 = r0_mono.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        let (r_mono, _) = model.eval_static_sys(&x, &mortar, &inactive, &f1, &vec![0.0; nf2], x.len(), false).unwrap();
        let r_norm: f64 = r_mono.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            r_norm <= 1e-10 * r0_norm,
            "monolithic residual at Schur solution: {r_norm} (rel = {}, r0 = {r0_norm})",
            r_norm / r0_norm
        );

        // 5-step transient rotation with voltage-driven winding + cross-step Chord-Schur reuse
        let cf = Coef::be(1e-3);
        for step in 1..=5 {
            let shift = 0.15 + 0.08 * (step as f64);
            let s_tr = model
                .step_transient(
                    cf,
                    shift,
                    &[TransientExcitation::Voltage(24.0 * (50.0 * step as f64 * 1e-3).cos())],
                    &[],
                )
                .unwrap();
            assert!(s_tr.newton_iters > 0 && s_tr.newton_iters < 20);
            model.commit_step(cf);
        }

        // RT relaxed tolerance path converges in equal or fewer iterations
        let mut model_rt = make_sliding_motor(true, 0.0);
        model_rt.set_rt_newton_tol(Some(1e-5));
        let sol_rt = model_rt.solve_static(0.15, &[12.0], &[]).unwrap();
        assert!(sol_rt.newton_iters <= sol0.newton_iters);
    }

    #[test]
    fn harmonic_schur_and_sweep_preserve_epoch_and_match_single() {
        let mut model = make_sliding_motor(false, 2.5e5);
        model.prepare().unwrap();
        let ep_before = model.epoch;

        let omegas = [100.0, 400.0, 1000.0];
        let shifts = [0.05, 0.20, 0.35];
        let s_excs = vec![vec![HarmonicExcitation::Voltage(C64::new(15.0, 0.0))]; 3];
        let r_excs = vec![Vec::new(); 3];

        let sweep = model.solve_harmonic_sweep(&omegas, &shifts, &s_excs, &r_excs).unwrap();
        assert_eq!(model.epoch, ep_before, "solve_harmonic must not bump epoch");

        for k in 0..omegas.len() {
            let single = model.solve_harmonic(omegas[k], shifts[k], &s_excs[k], &r_excs[k]).unwrap();
            let err_s: f64 =
                sweep[k].stator.az.iter().zip(&single.stator.az).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max);
            let err_r: f64 =
                sweep[k].rotor.az.iter().zip(&single.rotor.az).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max);
            assert!(err_s < 1e-12 && err_r < 1e-12, "harmonic sweep diff {err_s}/{err_r}");
        }
        assert_eq!(model.epoch, ep_before);
    }
}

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
    Fem2dHarmonicSolution, Fem2dModel, Fem2dSolution, HarmonicExcitation, TransientExcitation,
    edge1d_quad5, shape_edge2, shape_edge3,
};
use super::linalg::{SparseComplexCache, SparseRealCache};
use crate::circuit::engine::Coef;
use num_complex::Complex64 as C64;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Geometry and periodicity of a 1D/2D sliding air-gap interface.
#[derive(Clone, Debug)]
pub enum SlidingGeometry {
    /// Circular air-gap band of radius `radius` [m] centered at `center` [m].
    /// `period_rad` is $2\pi$ for a full 360° model, or $2\pi / N_{\text{sym}}$ for a sector model.
    Circular {
        center: [f64; 2],
        radius: f64,
        period_rad: f64,
        anti_periodic: bool,
    },
    /// Linear sliding interface through `origin` along unit `tangent` direction.
    /// Optional `period_len` enables periodic wrapping across sector ends.
    Linear {
        origin: [f64; 2],
        tangent: [f64; 2],
        period_len: Option<f64>,
        anti_periodic: bool,
    },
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
            SlidingGeometry::Circular {
                center, period_rad, ..
            } => {
                let mut th = (pt[1] - center[1]).atan2(pt[0] - center[0]);
                if th < 0.0 {
                    th += 2.0 * PI;
                }
                if period_rad > 0.0 {
                    th = th.rem_euclid(period_rad);
                }
                th
            }
            SlidingGeometry::Linear {
                origin, tangent, ..
            } => {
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
                let rev_nodes = if is_q {
                    vec![idx[1], idx[0], idx[2]]
                } else {
                    vec![idx[1], idx[0]]
                };
                std::mem::swap(&mut s0, &mut s1);
                segs.push(ParamSeg {
                    s0,
                    s1,
                    nodes: rev_nodes,
                    is_tri6: is_q,
                });
                continue;
            }
        } else if s1 < s0 {
            let rev_nodes = if is_q {
                vec![idx[1], idx[0], idx[2]]
            } else {
                vec![idx[1], idx[0]]
            };
            std::mem::swap(&mut s0, &mut s1);
            segs.push(ParamSeg {
                s0,
                s1,
                nodes: rev_nodes,
                is_tri6: is_q,
            });
            continue;
        }
        segs.push(ParamSeg {
            s0,
            s1,
            nodes: idx,
            is_tri6: is_q,
        });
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
    let segs1 = build_param_segs(
        &interface.geom,
        &stator.nodes,
        &interface.stator_edges,
        stator.is_tri6,
    );
    let segs2 = build_param_segs(
        &interface.geom,
        &rotor.nodes,
        &interface.rotor_edges,
        rotor.is_tri6,
    );

    // Assign multiplier rows to free rotor DOFs appearing on rotor interface segments
    let mut mult_of_dof: HashMap<usize, usize> = HashMap::new();
    let mut n_mult = 0usize;
    for s2 in &segs2 {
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

    let mut d_trips: Vec<(usize, usize, f64)> = Vec::new();
    let mut m_trips: Vec<(usize, usize, f64)> = Vec::new();
    let mut rhs_c = vec![0.0; n_mult];
    let mut row_has_master = vec![false; n_mult];
    let mut row_has_diag = vec![false; n_mult];

    let gp = edge1d_quad5();
    let metric = interface.geom.metric_scale();
    let period = interface.geom.period();
    let anti = interface.geom.anti();

    // Split a shifted segment [a, b] into pieces within [0, P] with wrap index k
    let wrap_pieces = |a: f64, b: f64| -> Vec<(f64, f64, f64, f64, f64)> {
        // Returns (seg_lo_in_0P, seg_hi_in_0P, unshifted_ref_a, unshifted_ref_b, parity_sign)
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
                        let sgn = if anti && (k.rem_euclid(2) == 1) {
                            -1.0
                        } else {
                            1.0
                        };
                        out.push((lo, hi, a - shift_k, b - shift_k, sgn));
                    }
                }
                out
            }
        }
    };

    // Unwrapped stator pieces in [0, P]
    let mut stator_pieces: Vec<(f64, f64, f64, f64, f64, &ParamSeg)> = Vec::new();
    for s1 in &segs1 {
        for (lo, hi, ra, rb, sgn) in wrap_pieces(s1.s0, s1.s1) {
            stator_pieces.push((lo, hi, ra, rb, sgn, s1));
        }
    }

    for s2 in &segs2 {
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
                let n2: Vec<f64> = if s2.is_tri6 {
                    shape_edge3(xi2).0.to_vec()
                } else {
                    shape_edge2(xi2).0.to_vec()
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

            // Cross-side M matrix against overlapping stator pieces
            for &(lo1, hi1, ra1, rb1, sgn1, s1) in &stator_pieces {
                let lo = lo2.max(lo1);
                let hi = hi2.min(hi1);
                let scale_p = period.unwrap_or(1.0);
                if hi <= lo + 1e-14 * scale_p {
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
                    let n2: Vec<f64> = if s2.is_tri6 {
                        shape_edge3(xi2).0.to_vec()
                    } else {
                        shape_edge2(xi2).0.to_vec()
                    };
                    let n1: Vec<f64> = if s1.is_tri6 {
                        shape_edge3(xi1).0.to_vec()
                    } else {
                        shape_edge2(xi1).0.to_vec()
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

    Ok(MortarCoupling {
        m_trips,
        d_trips,
        rhs_c,
        inactive_rows,
        n_mult,
    })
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
            epoch: 1,
        }
    }

    pub fn prepare(&mut self) -> Result<(), String> {
        self.stator.prepare()?;
        self.rotor.prepare()?;
        self.epoch += 1;
        Ok(())
    }

    /// Solves nonlinear 2D magnetostatics across the sliding band at rotor angle/displacement `shift`.
    pub fn solve_static(
        &mut self,
        shift: f64,
        stator_currents: &[f64],
        rotor_currents: &[f64],
    ) -> Result<SlidingSolution, String> {
        if !self.stator.prepared || !self.rotor.prepared {
            self.prepare()?;
        }
        let mortar = assemble_mortar(&self.stator, &self.rotor, &self.interface, shift)?;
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

        self.epoch += 1;
        let ep = self.epoch;
        let inactive_set: HashSet<usize> = mortar.inactive_rows.iter().copied().collect();

        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;
        for it in 0..40 {
            iters = it + 1;
            let (res, trips) = self.eval_static_sys(&x, &mortar, &inactive_set, &f1, &f2, n_tot)?;
            let r2: f64 = res.iter().map(|v| v * v).sum();
            let r_norm = r2.sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= 1e-11 * scale_ref || r_norm <= 1e-13 {
                break;
            }
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let dx = self.cache_real.solve(n_tot, ep, &trips, &neg_res)?;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                let (r_try, _) =
                    self.eval_static_sys(&x_try, &mortar, &inactive_set, &f1, &f2, n_tot)?;
                let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= 1e-12 {
                    x = x_try;
                    accepted = true;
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
            if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                && r_norm <= 1e-9 * scale_ref
            {
                break;
            }
        }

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

        Ok(SlidingSolution {
            stator: s_sol,
            rotor: r_sol,
            multipliers: lam,
            shift,
            newton_iters: iters,
        })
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
        if !self.stator.prepared || !self.rotor.prepared {
            self.prepare()?;
        }
        let mortar = assemble_mortar(&self.stator, &self.rotor, &self.interface, shift)?;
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

        self.epoch += 1;
        let ep = self.epoch;
        let inactive_set: HashSet<usize> = mortar.inactive_rows.iter().copied().collect();

        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;
        for it in 0..40 {
            iters = it + 1;
            let (res, trips) = self.eval_transient_sys(
                &x,
                cf,
                &mortar,
                &inactive_set,
                &h1,
                &mh1,
                &h2,
                &mh2,
                stator_exc,
                rotor_exc,
                &v_idx1,
                &v_idx2,
                n_tot,
            )?;
            let r2: f64 = res.iter().map(|v| v * v).sum();
            let r_norm = r2.sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= 1e-11 * scale_ref || r_norm <= 1e-13 {
                break;
            }
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let dx = self.cache_real.solve(n_tot, ep, &trips, &neg_res)?;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                let (r_try, _) = self.eval_transient_sys(
                    &x_try,
                    cf,
                    &mortar,
                    &inactive_set,
                    &h1,
                    &mh1,
                    &h2,
                    &mh2,
                    stator_exc,
                    rotor_exc,
                    &v_idx1,
                    &v_idx2,
                    n_tot,
                )?;
                let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= 1e-12 {
                    x = x_try;
                    accepted = true;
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
            if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                && r_norm <= 1e-9 * scale_ref
            {
                break;
            }
        }

        let a1_full = self.stator.dof_map.expand(&x[..nf1]);
        let a2_full = self.rotor.dof_map.expand(&x[nf1..nf1 + nf2]);
        let lam = x[nf1 + nf2..base_v1].to_vec();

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
                let exc = exc_list
                    .get(wk)
                    .copied()
                    .unwrap_or(TransientExcitation::Current(0.0));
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
                        let da = cf.a0 * a_full[i]
                            + cf.a1 * m.a_prev[i]
                            + cf.a2 * m.a_prev2[i]
                            + cf.b1 * m.da_dt_prev[i];
                        dpsi_dt += m.depth * arm.vec_full[i] * da;
                    }
                }
                wv[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => {
                        r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt
                    }
                };
            }
            (wc, wv)
        };

        let (wc1, wv1) = extract_wv(&mut self.stator, stator_exc, &v_idx1, &a1_full);
        let (wc2, wv2) = extract_wv(&mut self.rotor, rotor_exc, &v_idx2, &a2_full);
        let s_sol = self.stator.postprocess(&a1_full, &wc1, &wv1, Some(cf), iters)?;
        let r_sol = self.rotor.postprocess(&a2_full, &wc2, &wv2, Some(cf), iters)?;

        Ok(SlidingSolution {
            stator: s_sol,
            rotor: r_sol,
            multipliers: lam,
            shift,
            newton_iters: iters,
        })
    }

    fn eval_static_sys(
        &self,
        xc: &[f64],
        mortar: &MortarCoupling,
        inactive_set: &HashSet<usize>,
        f1: &[f64],
        f2: &[f64],
        n_tot: usize,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let a1_full = self.stator.dof_map.expand(&xc[..nf1]);
        let a2_full = self.rotor.dof_map.expand(&xc[nf1..nf1 + nf2]);
        let lam = &xc[nf1 + nf2..];
        let (r1, t1, _) = self.stator.assemble_magnetic(&a1_full)?;
        let (r2, t2, _) = self.rotor.assemble_magnetic(&a2_full)?;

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

        let mut trips = Vec::with_capacity(
            t1.len() + t2.len() + 2 * (mortar.m_trips.len() + mortar.d_trips.len()) + 16,
        );
        trips.extend(t1);
        for (r, c, v) in t2 {
            trips.push((nf1 + r, nf1 + c, v));
        }
        for &(row, col, v) in &mortar.m_trips {
            if inactive_set.contains(&row) {
                continue;
            }
            res[col] += v * lam[row];
            res[nf1 + nf2 + row] += v * xc[col];
            trips.push((col, nf1 + nf2 + row, v));
            trips.push((nf1 + nf2 + row, col, v));
        }
        for &(row, col, v) in &mortar.d_trips {
            if inactive_set.contains(&row) {
                continue;
            }
            res[nf1 + col] -= v * lam[row];
            res[nf1 + nf2 + row] -= v * xc[nf1 + col];
            trips.push((nf1 + col, nf1 + nf2 + row, -v));
            trips.push((nf1 + nf2 + row, nf1 + col, -v));
        }
        for &r in &mortar.inactive_rows {
            res[nf1 + nf2 + r] = lam[r];
            trips.push((nf1 + nf2 + r, nf1 + nf2 + r, 1.0));
        }
        Ok((res, trips))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_transient_sys(
        &self,
        xc: &[f64],
        cf: Coef,
        mortar: &MortarCoupling,
        inactive_set: &HashSet<usize>,
        h1: &[f64],
        mh1: &[f64],
        h2: &[f64],
        mh2: &[f64],
        stator_exc: &[TransientExcitation],
        rotor_exc: &[TransientExcitation],
        v_idx1: &[Option<usize>],
        v_idx2: &[Option<usize>],
        n_tot: usize,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;
        let base_v1 = nf1 + nf2 + nm;
        let a1_f = &xc[..nf1];
        let a2_f = &xc[nf1..nf1 + nf2];
        let lam = &xc[nf1 + nf2..base_v1];
        let a1_full = self.stator.dof_map.expand(a1_f);
        let a2_full = self.rotor.dof_map.expand(a2_f);
        let (r1, t1, _) = self.stator.assemble_magnetic(&a1_full)?;
        let (r2, t2, _) = self.rotor.assemble_magnetic(&a2_full)?;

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

        let mut trips = Vec::with_capacity(
            t1.len()
                + t2.len()
                + self.stator.mass_trips.len()
                + self.rotor.mass_trips.len()
                + 2 * (mortar.m_trips.len() + mortar.d_trips.len()),
        );
        trips.extend(t1);
        for (r, c, v) in t2 {
            trips.push((nf1 + r, nf1 + c, v));
        }
        for &(r, c, v) in &self.stator.mass_trips {
            res[r] += cf.a0 * v * a1_f[c];
            trips.push((r, c, cf.a0 * v));
        }
        for &(r, c, v) in &self.rotor.mass_trips {
            res[nf1 + r] += cf.a0 * v * a2_f[c];
            trips.push((nf1 + r, nf1 + c, cf.a0 * v));
        }

        for &(row, col, v) in &mortar.m_trips {
            if inactive_set.contains(&row) {
                continue;
            }
            res[col] += v * lam[row];
            res[nf1 + nf2 + row] += v * a1_f[col];
            trips.push((col, nf1 + nf2 + row, v));
            trips.push((nf1 + nf2 + row, col, v));
        }
        for &(row, col, v) in &mortar.d_trips {
            if inactive_set.contains(&row) {
                continue;
            }
            res[nf1 + col] -= v * lam[row];
            res[nf1 + nf2 + row] -= v * a2_f[col];
            trips.push((nf1 + col, nf1 + nf2 + row, -v));
            trips.push((nf1 + nf2 + row, nf1 + col, -v));
        }
        for &r in &mortar.inactive_rows {
            res[nf1 + nf2 + r] = lam[r];
            trips.push((nf1 + nf2 + r, nf1 + nf2 + r, 1.0));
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
                let exc = exc_list
                    .get(wk)
                    .copied()
                    .unwrap_or(TransientExcitation::Current(0.0));
                let cur = match exc {
                    TransientExcitation::Current(iv) => iv,
                    TransientExcitation::Voltage(_) => xc[v_idx[wk].unwrap()],
                };
                for arm in &cw.arms {
                    for d in 0..a_f.len() {
                        if arm.vec_free[d] != 0.0 {
                            res[offset + d] -= cur * arm.vec_free[d];
                            if let Some(vi) = v_idx[wk] {
                                trips.push((offset + d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(vt) = exc {
                    let vi = v_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i =
                        cf.a1 * m.i_prev[wk] + cf.a2 * m.i_prev2[wk] + cf.b1 * m.di_dt_prev[wk];
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..a_f.len() {
                            if arm.vec_free[d] != 0.0 {
                                dpsi_dt += m.depth * arm.vec_free[d] * (cf.a0 * a_f[d] + h_a[d]);
                                trips.push((vi, offset + d, cf.a0 * m.depth * arm.vec_free[d]));
                            }
                        }
                    }
                    res[vi] = r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt - vt;
                    trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                }
            }
        };
        stamp_windings(&self.stator, stator_exc, v_idx1, a1_f, h1, 0, &mut res, &mut trips);
        stamp_windings(&self.rotor, rotor_exc, v_idx2, a2_f, h2, nf1, &mut res, &mut trips);
        Ok((res, trips))
    }

    /// Linearized time-harmonic MQS solve across the sliding band at rotor position `shift`.
    pub fn solve_harmonic(
        &mut self,
        omega: f64,
        shift: f64,
        stator_exc: &[HarmonicExcitation],
        rotor_exc: &[HarmonicExcitation],
    ) -> Result<SlidingHarmonicSolution, String> {
        if !self.stator.prepared || !self.rotor.prepared {
            self.prepare()?;
        }
        let mortar = assemble_mortar(&self.stator, &self.rotor, &self.interface, shift)?;
        let nf1 = self.stator.dof_map.n_free;
        let nf2 = self.rotor.dof_map.n_free;
        let nm = mortar.n_mult;

        let count_extra = |m: &Fem2dModel, exc_list: &[HarmonicExcitation], base: usize| -> (usize, Vec<Option<usize>>, usize) {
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

        let stamp_harm_windings = |m: &Fem2dModel,
                                   exc_list: &[HarmonicExcitation],
                                   a_off: usize,
                                   s_off: usize,
                                   v_idx: &[Option<usize>],
                                   trips: &mut Vec<(usize, usize, C64)>,
                                   rhs: &mut [C64]| {
            let nf = m.dof_map.n_free;
            let mut s_cur = 0usize;
            for (wk, w) in m.windings.iter().enumerate() {
                let cw = &m.compiled_windings[wk];
                let exc = exc_list
                    .get(wk)
                    .copied()
                    .unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
                if !w.solid {
                    for arm in &cw.arms {
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        rhs[a_off + d] += i_ac * arm.vec_free[d];
                                    }
                                }
                            }
                            HarmonicExcitation::Voltage(_) => {
                                let vi = v_idx[wk].unwrap();
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((a_off + d, vi, C64::new(-arm.vec_free[d], 0.0)));
                                        trips.push((
                                            vi,
                                            a_off + d,
                                            C64::new(0.0, omega * m.depth * arm.vec_free[d]),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = v_idx[wk].unwrap();
                        let r_t = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_t, omega * w.l_end)));
                        rhs[vi] = v_ac;
                    }
                } else {
                    for arm in &cw.arms {
                        let s_idx = s_off + s_cur;
                        s_cur += 1;
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let coef = arm.polarity * arm.vec_free[d];
                                trips.push((a_off + d, s_idx, C64::new(-coef, 0.0)));
                                trips.push((s_idx, a_off + d, C64::new(0.0, -omega * coef)));
                            }
                        }
                        trips.push((s_idx, s_idx, C64::new(arm.g_arm, 0.0)));
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                rhs[s_idx] = i_ac;
                            }
                            HarmonicExcitation::Voltage(_) => {
                                trips.push((s_idx, v_idx[wk].unwrap(), C64::new(-1.0, 0.0)));
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = v_idx[wk].unwrap();
                        let r_end = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_end, omega * w.l_end)));
                        let base = s_off + s_cur - cw.arms.len();
                        for k in 0..cw.arms.len() {
                            trips.push((vi, base + k, C64::new(m.depth, 0.0)));
                        }
                        rhs[vi] = v_ac;
                    }
                }
            }
        };

        stamp_harm_windings(&self.stator, stator_exc, 0, s1_off, &v_idx1, &mut trips, &mut rhs);
        stamp_harm_windings(&self.rotor, rotor_exc, nf1, s2_off, &v_idx2, &mut trips, &mut rhs);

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

        self.epoch += 1;
        let sol = self.cache_cplx.solve(n_tot, self.epoch, &trips, &rhs)?;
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
                let exc = exc_list
                    .get(wk)
                    .copied()
                    .unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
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
                        HarmonicExcitation::Current(_) => {
                            cur * C64::new(r_end, omega * w.l_end) + sum_psi * m.depth
                        }
                    };
                    wv.push(v);
                }
            }
            (solid_psi, wc, wv)
        };

        let (sp1, wc1, wv1) = extract_harm(&self.stator, stator_exc, &a1, s1_off, ns1, &v_idx1);
        let (sp2, wc2, wv2) = extract_harm(&self.rotor, rotor_exc, &a2, s2_off, ns2, &v_idx2);

        let s_sol = self
            .stator
            .postprocess_harmonic(omega, a1, wc1, wv1, &sp1, Some(&nu1))?;
        let r_sol = self
            .rotor
            .postprocess_harmonic(omega, a2, wc2, wv2, &sp2, Some(&nu2))?;

        Ok(SlidingHarmonicSolution {
            stator: s_sol,
            rotor: r_sol,
            multipliers: lam,
            shift,
        })
    }
}

//! Construction and solution of the wave model (Pluymers 2006, §3.2.3–3.2.5, §5.2.3, A.2.5) and
//! post-processing of the resulting pressure expansions.
//!
//! For every subdomain `α` the boundary and continuity residuals are orthogonalised with
//! respect to the wave functions of `α` (Galerkin weighting, eq. 3.21/5.11):
//!
//! * velocity:  `∫ Φᵀ (L_v p − v̄_n)`                (3.25, 3.34)
//! * impedance: `∫ Φᵀ (L_v p − p/Z_n)`              (3.26, 3.35)
//! * pressure:  `∫ −L_v(Φ)ᵀ (p − p̄)`                (3.27, 3.36)
//! * interface: `∫ Φᵀ (L_eq+^α p^α − L_eq−^β p^β)`  (5.14, 5.15, 5.17, 5.18)
//!
//! with `L_v = j/(ρω) ∂/∂n` and the impedance ("equivalent normal velocity") coupling of
//! chapter 5 using the coupling factor `Z_int` (default `ρc`).
//!
//! Extensions from B. Bergen, *Wave based modelling techniques for unbounded acoustic
//! problems* (PhD thesis, KU Leuven, 2010):
//!
//! * semi-unbounded subdomains above a rigid baffle (ch. 5): baffle-symmetric wave
//!   functions, mirrored sources and a reflected incident wave;
//! * the multi-level WBM (ch. 6): each scatterer has its own truncation; in the shared
//!   unbounded region the pressure is the superposition of all outgoing expansions, and
//!   residuals on truncation `Γ_t,i` are weighted with the functions of level `i` (eq. 6.9);
//! * the hybrid FE–WB method (ch. 7): an FE region coupled to the unbounded WB model by
//!   pressure continuity on the WB side and velocity continuity on the FE side
//!   (eq. 7.13–7.18), solved by condensing the FE unknowns (eq. 7.19–7.22).

use crate::geom::{QPoint, V3};
use crate::model::{Bc, PFace, Prepared, SourceKind, SubKind};
use crate::special::hankel2_01;
use crate::wavefun::WaveSet;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{FullPivLu, PartialPivLu, Solve};
use faer::{Accum, Mat, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const CANCELLED: &str = crate::fe::CANCELLED;

const J: C64 = C64 { re: 0.0, im: 1.0 };
const ZERO: C64 = C64 { re: 0.0, im: 0.0 };

/// Numerical settings of a wave based analysis.
#[derive(Clone, Debug)]
pub struct Settings {
    pub freq: f64,
    /// Truncation factor `N` of the bounded wave function sets (Pluymers 2006, eq. 4.5).
    pub n_trunc: f64,
    /// Truncation factor for the unbounded set (`n_max ≈ N_ext k R`).
    pub n_ext: f64,
    /// Minimum order of the unbounded set.
    pub min_ext_order: usize,
    /// Minimum upper bound of the integers `w_i` of the bounded sets (low-frequency floor,
    /// see the remark at the end of Pluymers 2006, §4.2.2).
    pub w_min: usize,
    /// Geometric resolution factor `f_geo`: the truncation wave number of a bounded
    /// subdomain is `max(N k, f_geo π / h)` with `h` its smallest boundary feature (an
    /// opening, a membrane, a short interface). Captures localised boundary data that the
    /// purely frequency dependent rule misses at low frequencies.
    pub geo_factor: f64,
    /// Impedance coupling factor as a multiple of `ρc`.
    pub z_int_factor: f64,
    /// Quadrature density multiplier.
    pub quad_density: f64,
    /// Parallelism inside dense linear algebra.
    pub par: Par,
}

impl Settings {
    pub fn new(freq: f64, n_trunc: f64) -> Self {
        Settings {
            freq,
            n_trunc,
            n_ext: n_trunc,
            min_ext_order: 8,
            w_min: 2,
            geo_factor: 2.0,
            z_int_factor: 1.0,
            quad_density: 1.0,
            par: Par::rayon(0),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub ndof: usize,
    /// Number of FE nodal unknowns (hybrid models).
    pub fe_ndof: usize,
    pub dofs_per_sub: Vec<usize>,
    pub n_quad: usize,
    pub t_assembly: f64,
    pub t_solve: f64,
    /// Relative residual `‖A x − b‖ / ‖b‖` of the linear solve.
    pub residual: f64,
}

/// The solved wave model.
#[derive(Clone)]
pub struct Solution {
    pub prep: Arc<Prepared>,
    pub freq: f64,
    pub omega: f64,
    pub k: C64,
    pub rho: f64,
    pub c: C64,
    pub z_int: C64,
    pub sets: Vec<WaveSet>,
    pub offsets: Vec<usize>,
    pub coeffs: Vec<C64>,
    /// Nodal pressures of the FE region (hybrid models).
    pub fe_values: Arc<Vec<C64>>,
    pub stats: Stats,
}

/// Pressure and gradient at a point.
#[derive(Clone, Copy, Debug)]
pub struct FieldPoint {
    pub sub: usize,
    /// Total pressure.
    pub p: C64,
    pub grad: [C64; 3],
    /// Incident pressure (zero if there is no incident wave).
    pub p_inc: C64,
    pub grad_inc: [C64; 3],
}

impl FieldPoint {
    /// Acoustic particle velocity `v = j/(ρω) ∇p` (eq. 2.8).
    pub fn velocity(&self, rho: f64, omega: f64) -> [C64; 3] {
        let g = J / (rho * omega);
        [self.grad[0] * g, self.grad[1] * g, self.grad[2] * g]
    }
    /// Active intensity `I = ½ Re(p v*)` (eq. 2.9).
    pub fn intensity(&self, rho: f64, omega: f64) -> V3 {
        let v = self.velocity(rho, omega);
        V3::new(0.5 * (self.p * v[0].conj()).re, 0.5 * (self.p * v[1].conj()).re, 0.5 * (self.p * v[2].conj()).re)
    }
}

/// Build the wave function set of every subdomain for the given frequency.
pub fn build_sets(prep: &Prepared, k: C64, s: &Settings) -> Result<Vec<WaveSet>, String> {
    let dim3 = prep.is_3d();
    let mut sets = Vec::new();
    for sub in &prep.subs {
        let ws = match &sub.kind {
            SubKind::Bounded { bbox } => {
                let mut kt = s.n_trunc * k.re.abs();
                if sub.feature.is_finite() && s.geo_factor > 0.0 {
                    kt = kt.max(s.geo_factor * PI / sub.feature);
                }
                WaveSet::cartesian(bbox, dim3, k, kt, s.w_min)
            }
            SubKind::Exterior { center, radius, half, .. } => {
                if k.im.abs() > 1e-12 * k.re.abs() {
                    return Err(
                        "fluid damping (complex sound speed) is not supported together with an unbounded domain".into(),
                    );
                }
                let kr = k.re.abs() * radius;
                let nmax = ((s.n_ext * kr).ceil() as usize).max((kr + 4.0).ceil() as usize).max(s.min_ext_order);
                let ws = if dim3 {
                    WaveSet::sph_hankel3d(*center, *radius, k.re, nmax)
                } else {
                    WaveSet::hankel2d(*center, *radius, k.re, nmax)
                };
                if half.is_some() { ws.baffle_symmetric() } else { ws }
            }
            SubKind::Fe => WaveSet::Fe { nodes: prep.fe.as_ref().map(|m| m.n_nodes()).unwrap_or(0) },
        };
        sets.push(ws);
    }
    Ok(sets)
}

struct Ctx<'a> {
    prep: &'a Prepared,
    sets: &'a [WaveSet],
    k: C64,
    rho: f64,
    omega: f64,
    zc: C64,
    z_int: C64,
}

impl Ctx<'_> {
    /// Particular solution of subdomain `s` (sources inside `s` + incident wave).
    fn particular(&self, s: usize, x: V3) -> (C64, [C64; 3]) {
        particular_solution(self.prep, s, x, self.k, self.rho, self.omega, true)
    }
}

/// Free-field pressure and gradient of one source.
pub fn source_field(src: &crate::model::Source, x: V3, k: C64, rho: f64, omega: f64, dim3: bool) -> (C64, [C64; 3]) {
    let mut d = x - V3::from_arr(src.pos);
    if !dim3 {
        d.z = 0.0;
    }
    let r = d.norm().max(1e-9);
    let (val, dval) = if dim3 {
        let amp = match src.kind {
            SourceKind::VolumeVelocity => J * rho * omega * src.strength / (4.0 * PI),
            SourceKind::Amplitude => src.strength,
        };
        let e = (-J * k * r).exp() / r;
        (amp * e, amp * e * (-J * k - 1.0 / r))
    } else {
        let amp = match src.kind {
            SourceKind::VolumeVelocity => rho * omega * src.strength / 4.0,
            SourceKind::Amplitude => src.strength,
        };
        let (h0, h1) = hankel2_01(k * r);
        (amp * h0, -amp * k * h1)
    };
    let u = d / r;
    (val, [dval * u.x, dval * u.y, dval * u.z])
}

/// Evaluate `f` at `x` and, when a baffle is present, add its mirror image `f(Rx)` (with
/// mirrored gradient) so that the rigid baffle condition is satisfied (Bergen 2010, fig. 5.4).
fn with_mirror(prep: &Prepared, x: V3, f: impl Fn(V3) -> (C64, [C64; 3])) -> (C64, [C64; 3]) {
    let (mut p, mut g) = f(x);
    if let Some(xm) = prep.mirror(x) {
        let (pm, mut gm) = f(xm);
        let a = prep.model.baffle_axis();
        gm[a] = -gm[a];
        p += pm;
        for i in 0..3 {
            g[i] += gm[i];
        }
    }
    (p, g)
}

/// Incident field (plus its reflection on the baffle) as present in subdomain `s`.
pub fn incident_in(prep: &Prepared, s: usize, x: V3, k: C64) -> (C64, [C64; 3]) {
    match &prep.model.incident {
        Some(pw) if prep.has_incident(s) => with_mirror(prep, x, |y| incident_field(pw, y, k)),
        _ => (ZERO, [ZERO; 3]),
    }
}

/// Particular solution of subdomain `s`: the sources it contains (for an unbounded
/// subdomain: all sources in its shared unbounded region), their baffle images and the
/// incident wave (if `with_incident`).
pub fn particular_solution(
    prep: &Prepared,
    s: usize,
    x: V3,
    k: C64,
    rho: f64,
    omega: f64,
    with_incident: bool,
) -> (C64, [C64; 3]) {
    let mut p = ZERO;
    let mut g = [ZERO; 3];
    if prep.fe_index == Some(s) {
        // FE regions carry sources as nodal loads, and the incident wave enters through the coupling
        return (p, g);
    }
    let dim3 = prep.is_3d();
    let members = prep.group_members(s);
    for (i, src) in prep.model.sources.iter().enumerate() {
        if !members.contains(&prep.source_owner[i]) {
            continue;
        }
        let (ps, gs) = with_mirror(prep, x, |y| source_field(src, y, k, rho, omega, dim3));
        p += ps;
        for a in 0..3 {
            g[a] += gs[a];
        }
    }
    if with_incident {
        let (pi, gi) = incident_in(prep, s, x, k);
        p += pi;
        for a in 0..3 {
            g[a] += gi[a];
        }
    }
    (p, g)
}

pub fn incident_field(pw: &crate::model::PlaneWave, x: V3, k: C64) -> (C64, [C64; 3]) {
    let d = V3::from_arr(pw.dir).normalized();
    let p = pw.amp * (-J * k * d.dot(x)).exp();
    let g = -J * k * p;
    (p, [g * d.x, g * d.y, g * d.z])
}

/// Evaluated wave functions on a set of quadrature points.
struct Evals {
    phi: Mat<C64>,
    dn: Mat<C64>,
}

fn eval_on(ws: &WaveSet, pts: &[QPoint], sign: f64) -> Evals {
    let n = ws.len();
    let q = pts.len();
    let mut phi = Mat::<C64>::zeros(q, n);
    let mut dn = Mat::<C64>::zeros(q, n);
    let mut row = vec![ZERO; n];
    let mut grad = vec![[ZERO; 3]; n];
    for (i, qp) in pts.iter().enumerate() {
        ws.eval(qp.pos, &mut row, &mut grad);
        let nn = qp.normal * sign;
        for j in 0..n {
            phi[(i, j)] = row[j];
            dn[(i, j)] = grad[j][0] * nn.x + grad[j][1] * nn.y + grad[j][2] * nn.z;
        }
    }
    Evals { phi, dn }
}

/// Contribution of one face: matrix blocks `(row_sub, col_sub, block)` and load vectors.
struct FaceContrib {
    blocks: Vec<(usize, usize, Mat<C64>)>,
    loads: Vec<(usize, Vec<C64>)>,
    nq: usize,
}

/// `Φᵀ W X` for `Φ` (q×m), weights `w` and `X` (q×n).
fn wtx(phi: &Mat<C64>, w: &[f64], x: &Mat<C64>, alpha: C64, par: Par) -> Mat<C64> {
    let mut wphi = phi.clone();
    for i in 0..wphi.nrows() {
        for j in 0..wphi.ncols() {
            wphi[(i, j)] *= w[i];
        }
    }
    let mut out = Mat::<C64>::zeros(phi.ncols(), x.ncols());
    matmul(&mut out, Accum::Replace, wphi.transpose(), x, alpha, par);
    out
}

fn wtv(phi: &Mat<C64>, w: &[f64], f: &[C64]) -> Vec<C64> {
    let mut out = vec![ZERO; phi.ncols()];
    for i in 0..phi.nrows() {
        let wf = f[i] * w[i];
        for j in 0..phi.ncols() {
            out[j] += phi[(i, j)] * wf;
        }
    }
    out
}

/// Linear combination `a·X + b·Y` of two equally sized matrices.
fn lin(a: C64, x: &Mat<C64>, b: C64, y: &Mat<C64>) -> Mat<C64> {
    Mat::from_fn(x.nrows(), x.ncols(), |i, j| a * x[(i, j)] + b * y[(i, j)])
}

/// One side of a face: test functions of the row subdomain and trial functions of all
/// subdomains whose expansions describe the field there (a single subdomain, or all
/// unbounded subdomains of a multi-level group).
struct Side {
    row: usize,
    trial: Vec<(usize, Evals)>,
    own: usize,
    part: Vec<(C64, C64)>,
}

impl Side {
    fn test(&self) -> &Evals {
        &self.trial[self.own].1
    }
}

fn make_side(ctx: &Ctx, s: usize, pts: &[QPoint]) -> Side {
    let members = ctx.prep.group_members(s);
    let trial: Vec<(usize, Evals)> = members.iter().map(|&m| (m, eval_on(&ctx.sets[m], pts, 1.0))).collect();
    let own = members.iter().position(|&m| m == s).unwrap();
    let part = pts
        .iter()
        .map(|q| {
            let (p, gr) = ctx.particular(s, q.pos);
            (p, gr[0] * q.normal.x + gr[1] * q.normal.y + gr[2] * q.normal.z)
        })
        .collect();
    Side { row: s, trial, own, part }
}

fn side_kmax(ctx: &Ctx, s: usize) -> f64 {
    ctx.prep.group_members(s).iter().map(|&m| ctx.sets[m].max_wavenumber()).fold(0.0, f64::max)
}

fn face_contribution(ctx: &Ctx, face: &PFace, density: f64, par: Par) -> FaceContrib {
    let s = face.owner;
    let mut kmax = side_kmax(ctx, s);
    if let Some(t) = face.neighbor {
        kmax = kmax.max(side_kmax(ctx, t));
    }
    let mut pts = face.geom.quadrature(kmax, density);
    if face.flip {
        for q in pts.iter_mut() {
            q.normal = -q.normal;
        }
    }
    let w: Vec<f64> = pts.iter().map(|q| q.w).collect();
    let g = J / (ctx.rho * ctx.omega);
    let ss = make_side(ctx, s, &pts);
    let mut blocks = Vec::new();
    let mut loads = Vec::new();
    let one = C64::new(1.0, 0.0);
    match &face.bc {
        Bc::Rigid | Bc::Velocity { .. } => {
            // convention of Pluymers (2006): v̄_n along the outward normal of the fluid
            let vbar = match &face.bc {
                Bc::Velocity { vn } => -*vn,
                _ => ZERO,
            };
            for (c, ev) in &ss.trial {
                blocks.push((s, *c, wtx(&ss.test().phi, &w, &ev.dn, g, par)));
            }
            let f: Vec<C64> = ss.part.iter().map(|(_, dp)| vbar - g * dp).collect();
            loads.push((s, wtv(&ss.test().phi, &w, &f)));
        }
        Bc::Impedance { .. } | Bc::Absorbing => {
            let z = match &face.bc {
                Bc::Impedance { z } => *z,
                _ => ctx.zc,
            };
            for (c, ev) in &ss.trial {
                let x = lin(g, &ev.dn, -one / z, &ev.phi);
                blocks.push((s, *c, wtx(&ss.test().phi, &w, &x, one, par)));
            }
            let f: Vec<C64> = ss.part.iter().map(|(p, dp)| *p / z - g * dp).collect();
            loads.push((s, wtv(&ss.test().phi, &w, &f)));
        }
        Bc::Pressure { p: pbar } => {
            for (c, ev) in &ss.trial {
                blocks.push((s, *c, wtx(&ss.test().dn, &w, &ev.phi, -g, par)));
            }
            let f: Vec<C64> = ss.part.iter().map(|(p, _)| g * (p - pbar)).collect();
            loads.push((s, wtv(&ss.test().dn, &w, &f)));
        }
        Bc::Interface => {
            let t = face.neighbor.expect("interface without neighbour");
            let st = make_side(ctx, t, &pts);
            let zi = ctx.z_int;
            // Rows of s (normal n = n_s):  L(X) = g ∂_n X − X / Z_int, residual L(p_s) − L(p_t)
            for (sign, side) in [(one, &ss), (-one, &st)] {
                for (c, ev) in &side.trial {
                    let l = lin(g, &ev.dn, -one / zi, &ev.phi);
                    blocks.push((s, *c, wtx(&ss.test().phi, &w, &l, sign, par)));
                }
            }
            let fs: Vec<C64> = ss
                .part
                .iter()
                .zip(&st.part)
                .map(|((ps, dps), (pt, dpt))| (g * dpt - pt / zi) - (g * dps - ps / zi))
                .collect();
            loads.push((s, wtv(&ss.test().phi, &w, &fs)));
            // Rows of t (normal n_t = −n):  L(X) = −g ∂_n X − X / Z_int, residual L(p_t) − L(p_s)
            for (sign, side) in [(one, &st), (-one, &ss)] {
                for (c, ev) in &side.trial {
                    let l = lin(-g, &ev.dn, -one / zi, &ev.phi);
                    blocks.push((t, *c, wtx(&st.test().phi, &w, &l, sign, par)));
                }
            }
            let ft: Vec<C64> = ss
                .part
                .iter()
                .zip(&st.part)
                .map(|((ps, dps), (pt, dpt))| (-g * dps - ps / zi) - (-g * dpt - pt / zi))
                .collect();
            loads.push((t, wtv(&st.test().phi, &w, &ft)));
        }
    }
    let _ = ss.row;
    FaceContrib { blocks, loads, nq: pts.len() }
}

/// Coupling data between the FE region and the unbounded WB model on the truncation sphere.
struct FeCoupling {
    /// WB contributions (blocks, loads) of the WB rows.
    wb: FaceContrib,
    /// FE interface nodes (global FE node ids).
    nodes: Vec<usize>,
    /// `C_WB-FE`: rows of the coupled exterior × interface nodes.
    c_wb_fe: Mat<C64>,
    /// `C_FE-WB`: interface nodes × (sub, block) for every trial subdomain.
    c_fe_wb: Vec<(usize, Mat<C64>)>,
    /// FE load contributions at interface nodes.
    f_fe: Vec<C64>,
}

fn fe_coupling(
    ctx: &Ctx,
    mesh: &crate::fe::FeMesh,
    e: usize,
    par: Par,
    cancel: Option<&AtomicBool>,
) -> Result<FeCoupling, String> {
    let kmax = side_kmax(ctx, e);
    let order = (3 + (kmax * mesh.cell[0].max(mesh.cell[1]).max(mesh.cell[2]) * 1.5).ceil() as usize).min(10);
    // Interface node numbering in deterministic outer-face order.
    let mut map: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    let mut nodes = Vec::new();
    for f in &mesh.outer {
        for &n in &f.nodes {
            map.entry(n).or_insert_with(|| {
                nodes.push(n);
                nodes.len() - 1
            });
        }
    }
    let ni = nodes.len();
    let members = ctx.prep.group_members(e);
    let ne = ctx.sets[e].len();
    let one = C64::new(1.0, 0.0);
    let mut wb_blocks: Vec<Mat<C64>> = members.iter().map(|&c| Mat::<C64>::zeros(ne, ctx.sets[c].len())).collect();
    let mut wb_load = vec![ZERO; ne];
    let mut c_wb_fe = Mat::<C64>::zeros(ne, ni);
    let mut c_fe_wb: Vec<(usize, Mat<C64>)> =
        members.iter().map(|&c| (c, Mat::<C64>::zeros(ni, ctx.sets[c].len()))).collect();
    let mut f_fe = vec![ZERO; ni];
    let mut nq = 0usize;

    // Process outer coupling faces in small batches so wave-function evaluations stay cache-sized
    // instead of materializing all quadrature points simultaneously.
    for outer_chunk in mesh.outer.chunks(64) {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        let mut pts: Vec<QPoint> = Vec::with_capacity(outer_chunk.len() * order * order);
        let mut shp: Vec<([usize; 4], [f64; 4])> = Vec::with_capacity(outer_chunk.len() * order * order);
        for f in outer_chunk {
            for (pos, n, w, nn) in crate::fe::quad_points(&mesh.nodes, &f.nodes, order) {
                let n = if (pos - mesh.center).dot(n) < 0.0 { -n } else { n };
                pts.push(QPoint { pos, normal: n, w });
                shp.push((f.nodes, nn));
            }
        }
        nq += pts.len();
        let w: Vec<f64> = pts.iter().map(|q| q.w).collect();
        let side = make_side(ctx, e, &pts);
        let test_dn = &side.test().dn;
        let mut w_dn = test_dn.clone();
        for i in 0..w_dn.nrows() {
            let wi = w[i];
            for j in 0..w_dn.ncols() {
                w_dn[(i, j)] *= wi;
            }
        }
        for (blk_out, (_, ev)) in wb_blocks.iter_mut().zip(&side.trial) {
            matmul(blk_out, Accum::Add, w_dn.transpose(), &ev.phi, one, par);
        }
        for (i, (p, _)) in side.part.iter().enumerate() {
            let wf = -*p * w[i];
            for j in 0..ne {
                wb_load[j] += test_dn[(i, j)] * wf;
            }
        }
        for (q, (qn, nn)) in shp.iter().enumerate() {
            for c in 0..4 {
                let col = map[&qn[c]];
                let wn = w[q] * nn[c];
                if wn == 0.0 {
                    continue;
                }
                for r in 0..ne {
                    c_wb_fe[(r, col)] -= test_dn[(q, r)] * wn;
                }
                for ((_, blk), (_, ev)) in c_fe_wb.iter_mut().zip(&side.trial) {
                    for j in 0..ev.dn.ncols() {
                        blk[(col, j)] -= ev.dn[(q, j)] * wn;
                    }
                }
                f_fe[col] += side.part[q].1 * wn;
            }
        }
    }
    let blocks = members.into_iter().zip(wb_blocks).map(|(c, blk)| (e, c, blk)).collect();
    let loads = vec![(e, wb_load)];
    Ok(FeCoupling { wb: FaceContrib { blocks, loads, nq }, nodes, c_wb_fe, c_fe_wb, f_fe })
}

/// Factored dense linear solver for the equilibrated WBM matrix `A_s = D_r A D_c`.
#[derive(Clone, Debug)]
pub enum DenseLu {
    Partial(PartialPivLu<C64>),
    Full(FullPivLu<C64>),
}

/// Adjoint solver retaining the equilibrated LU factors and model metadata so exact
/// discrete sensitivities can be computed without re-assembling or re-factoring `A`.
pub struct AdjointSolver {
    pub lu: DenseLu,
    pub rs: Vec<f64>,
    pub cs: Vec<f64>,
    pub a: Mat<C64>,
    pub b: Mat<C64>,
    pub n: usize,
    pub prep: Arc<Prepared>,
    pub settings: Settings,
    pub k: C64,
    pub z_int: C64,
    pub sets: Vec<WaveSet>,
    pub offsets: Vec<usize>,
}

/// Threshold above which the dense FE-WB condensation RHS block `[C_FE-WB | f_FE]` is solved in
/// bounded column batches instead of allocating all `n_fe_nodes x (n_wb + 1)` columns at once.
pub const FE_RHS_BATCH_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;

/// Column batch width for condensing the FE-WB coupling matrix `[C_FE-WB | f_FE]`.
/// When `nfe * ncols * 16` exceeds 64 MiB, columns are processed in bounded batches (up to 128
/// columns and <= 32 MiB per complex batch buffer, keeping combined solver scratch <= 64 MiB).
pub fn fe_rhs_batch_cols(nfe: usize, ncols: usize) -> usize {
    if nfe == 0 || ncols == 0 {
        return ncols.max(1);
    }
    let full_bytes = nfe.saturating_mul(ncols).saturating_mul(std::mem::size_of::<C64>());
    if full_bytes <= FE_RHS_BATCH_THRESHOLD_BYTES {
        ncols
    } else {
        const TARGET_BATCH_BYTES: usize = 32 * 1024 * 1024;
        let row_bytes = nfe.saturating_mul(std::mem::size_of::<C64>()).max(1);
        (TARGET_BATCH_BYTES / row_bytes).clamp(1, 128).min(ncols)
    }
}

/// Estimated peak working-set bytes of the batched FE RHS buffers for `(nfe, ncols)`.
pub fn fe_rhs_working_bytes(nfe: usize, ncols: usize) -> usize {
    if nfe == 0 || ncols == 0 {
        return 0;
    }
    let cols = fe_rhs_batch_cols(nfe, ncols);
    let mult = match crate::sparse::Backend::current() {
        crate::sparse::Backend::Faer => 1,
        crate::sparse::Backend::Accelerate => 2,
        crate::sparse::Backend::Pardiso => 3,
    };
    nfe.saturating_mul(cols).saturating_mul(std::mem::size_of::<C64>()).saturating_mul(mult)
}

fn accumulate_face(a: &mut Mat<C64>, b: &mut Mat<C64>, nq: &mut usize, offsets: &[usize], fc: FaceContrib) {
    *nq += fc.nq;
    for (rs, cs, blk) in &fc.blocks {
        let (r0, c0) = (offsets[*rs], offsets[*cs]);
        for j in 0..blk.ncols() {
            for i in 0..blk.nrows() {
                a[(r0 + i, c0 + j)] += blk[(i, j)];
            }
        }
    }
    for (rs, v) in &fc.loads {
        let r0 = offsets[*rs];
        for (i, val) in v.iter().enumerate() {
            b[(r0 + i, 0)] += *val;
        }
    }
}

fn fmt_footprint() -> String {
    match crate::sparse::process_footprint_bytes() {
        Some(b) => format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)),
        None => "n/a".into(),
    }
}

/// Assemble and solve the wave model at one frequency.
pub fn solve(prep: Arc<Prepared>, s: &Settings) -> Result<Solution, String> {
    solve_impl(prep, s, false, None).map(|(sol, _)| sol)
}

/// Assemble and solve the wave model at one frequency, checking `cancel` between assembly and solve stages.
pub fn solve_cancellable(prep: Arc<Prepared>, s: &Settings, cancel: &AtomicBool) -> Result<Solution, String> {
    solve_impl(prep, s, false, Some(cancel)).map(|(sol, _)| sol)
}

/// Assemble and solve the wave model at one frequency, returning both [`Solution`] and
/// an [`AdjointSolver`] holding the factored equilibrated LU decomposition.
pub fn solve_with_adjoint(prep: Arc<Prepared>, s: &Settings) -> Result<(Solution, AdjointSolver), String> {
    solve_impl(prep, s, true, None).map(|(sol, adj)| (sol, adj.expect("adjoint solver")))
}

fn solve_impl(
    prep: Arc<Prepared>,
    s: &Settings,
    with_adjoint: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(Solution, Option<AdjointSolver>), String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CANCELLED.into());
    }
    let timing = std::env::var("WBM_TIMING").is_ok();
    let t0 = Instant::now();
    let fluid = &prep.model.fluid;
    let omega = 2.0 * PI * s.freq;
    let c = fluid.c_complex();
    let k = omega / c;
    let rho = fluid.rho;
    let zc = C64::new(rho, 0.0) * c;
    let z_int = zc * s.z_int_factor;
    let sets = build_sets(&prep, k, s)?;
    let mut offsets = vec![0usize];
    for ws in &sets {
        offsets.push(offsets.last().unwrap() + ws.len());
    }
    let n = *offsets.last().unwrap();
    if n == 0 {
        return Err("no degrees of freedom".into());
    }

    // Scope borrows of `prep` (context + FE factored handle) inside a block so every temporary
    // matrix and sparse numeric factorization is dropped before `prep` moves into `Solution`.
    let (coeffs, fe_values, adj, nq, fe_ndof, t_assembly, t_solve, residual) = {
        let ctx = Ctx { prep: &prep, sets: &sets, k, rho, omega, zc, z_int };
        // Faces run in bounded parallel batches; the work inside one face stays sequential so
        // face contributions stream directly into `(a, b)` instead of holding all face blocks alive.
        let inner_par = Par::Seq;
        let mut a = Mat::<C64>::zeros(n, n);
        let mut b = Mat::<C64>::zeros(n, 1);
        let mut nq = 0usize;
        if matches!(s.par, Par::Seq) || crate::sparse::active_parallel_solves() > 1 {
            for f in &prep.faces {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(CANCELLED.into());
                }
                let fc = face_contribution(&ctx, f, s.quad_density, inner_par);
                accumulate_face(&mut a, &mut b, &mut nq, &offsets, fc);
            }
        } else {
            let face_batch = rayon::current_num_threads().clamp(1, 16);
            for chunk in prep.faces.chunks(face_batch) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(CANCELLED.into());
                }
                let batch: Vec<FaceContrib> =
                    chunk.par_iter().map(|f| face_contribution(&ctx, f, s.quad_density, inner_par)).collect();
                for fc in batch {
                    accumulate_face(&mut a, &mut b, &mut nq, &offsets, fc);
                }
            }
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        let coupling = match (&prep.fe, prep.fe_exterior) {
            (Some(mesh), Some(e)) => {
                let cp = fe_coupling(&ctx, mesh, e, inner_par, cancel)?;
                let FeCoupling { wb, nodes, c_wb_fe, c_fe_wb, f_fe } = cp;
                // Accumulate and drop WB coupling blocks immediately before FE assembly/factorization.
                accumulate_face(&mut a, &mut b, &mut nq, &offsets, wb);
                Some((nodes, c_wb_fe, c_fe_wb, f_fe))
            }
            _ => None,
        };
        if timing {
            eprintln!(
                "wbm faces+coupling {:.3}s (n_wb = {n}, nq = {nq}, rss = {})",
                t0.elapsed().as_secs_f64(),
                fmt_footprint()
            );
        }

        // Hybrid FE-WB: factorize K_FE once, condense Schur complement in bounded RHS column
        // batches (avoiding a full n_fe x (n + 1) dense matrix), then recover p_FE via a single
        // back-substitution once `coeffs` is solved (Bergen 2010, eq. 7.19-7.22).
        let mut fe_state: Option<(crate::sparse::FactoredFe<'_>, Vec<usize>, Vec<(usize, Mat<C64>)>, Vec<C64>)> = None;
        let mut fe_ndof = 0usize;
        if let (Some(mesh), Some((nodes, c_wb_fe, c_fe_wb, f_fe))) = (&prep.fe, coupling) {
            let tm = Instant::now();
            let sys = crate::fe::assemble_cancellable(mesh, &prep.fe_bc, &prep.fe_vel, k, rho, omega, zc, cancel)?;
            let nfe = mesh.n_nodes();
            fe_ndof = nfe;
            let n_trips = sys.triplets.len();
            let crate::fe::FeSystem { triplets, rhs: mut rhs_fe } = sys;
            for (i, &node) in nodes.iter().enumerate() {
                rhs_fe[node] += f_fe[i];
            }
            drop(f_fe);
            // sources inside the FE region: nodal loads jρωQ N(x_s)
            for (si, src) in prep.model.sources.iter().enumerate() {
                if Some(prep.source_owner[si]) != prep.fe_index {
                    continue;
                }
                if let Some((el, xi)) = mesh.locate(V3::from_arr(src.pos)) {
                    let load = match src.kind {
                        SourceKind::VolumeVelocity => J * rho * omega * src.strength,
                        SourceKind::Amplitude => src.strength * (4.0 * PI),
                    };
                    let (nsh, _) = crate::fe::shape(xi);
                    for i in 0..8 {
                        rhs_fe[mesh.elems[el][i]] += load * nsh[i];
                    }
                }
            }
            if timing {
                eprintln!(
                    "fe assemble {:.3}s (nfe = {nfe}, triplets = {n_trips}, rss = {})",
                    tm.elapsed().as_secs_f64(),
                    fmt_footprint()
                );
            }
            let mut factored = crate::sparse::FactoredFe::factor(&prep.fe_cache, nfe, triplets, cancel)?;
            let ncols = n + 1;
            let batch_cols = fe_rhs_batch_cols(nfe, ncols);
            let n_batches = ncols.div_ceil(batch_cols);
            if timing {
                eprintln!(
                    "fe factor ({}) {:.3}s (batch_cols = {batch_cols}/{ncols} in {n_batches} batches, rss = {})",
                    crate::sparse::Backend::current().name(),
                    tm.elapsed().as_secs_f64(),
                    fmt_footprint()
                );
            }
            let e = prep.fe_exterior.unwrap();
            let r0 = offsets[e];
            let ni = nodes.len();
            let mut r_batch = Mat::<C64>::zeros(nfe, batch_cols);
            for c0 in (0..ncols).step_by(batch_cols) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(CANCELLED.into());
                }
                let c1 = (c0 + batch_cols).min(ncols);
                let w = c1 - c0;
                if w < r_batch.ncols() {
                    // Drop the larger buffer before allocating the smaller tail batch.
                    drop(r_batch);
                    r_batch = Mat::<C64>::zeros(nfe, w);
                } else if c0 > 0 {
                    for j in 0..w {
                        for i in 0..nfe {
                            r_batch[(i, j)] = ZERO;
                        }
                    }
                }
                for (c, blk) in &c_fe_wb {
                    let blk_c0 = offsets[*c];
                    let blk_c1 = blk_c0 + blk.ncols();
                    let ov0 = c0.max(blk_c0);
                    let ov1 = c1.min(blk_c1);
                    if ov0 < ov1 {
                        for (i, &node) in nodes.iter().enumerate() {
                            for col in ov0..ov1 {
                                r_batch[(node, col - c0)] += blk[(i, col - blk_c0)];
                            }
                        }
                    }
                }
                if c0 <= n && n < c1 {
                    let j_rhs = n - c0;
                    for i in 0..nfe {
                        r_batch[(i, j_rhs)] = rhs_fe[i];
                    }
                }
                factored.solve_in_place(&mut r_batch, cancel)?;
                // A_WB − C_WB-FE H_batch ,  b − C_WB-FE h
                let mut xi_batch = Mat::<C64>::zeros(ni, w);
                for (i, &node) in nodes.iter().enumerate() {
                    for j in 0..w {
                        xi_batch[(i, j)] = r_batch[(node, j)];
                    }
                }
                let corr = &c_wb_fe * &xi_batch;
                drop(xi_batch);
                for i in 0..corr.nrows() {
                    for j in 0..w {
                        let col = c0 + j;
                        if col < n {
                            a[(r0 + i, col)] -= corr[(i, j)];
                        } else {
                            b[(r0 + i, 0)] -= corr[(i, j)];
                        }
                    }
                }
            }
            drop(r_batch);
            drop(c_wb_fe);
            if timing {
                eprintln!(
                    "fe condensation + {ncols} rhs ({}) {:.3}s (rss = {})",
                    crate::sparse::Backend::current().name(),
                    tm.elapsed().as_secs_f64(),
                    fmt_footprint()
                );
            }
            fe_state = Some((factored, nodes, c_fe_wb, rhs_fe));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        let t_assembly = t0.elapsed().as_secs_f64();

        // Equilibrate (row and column scaling) and solve with partial pivoting LU.
        // Without adjoints, equilibrate `(a, b)` in-place to avoid duplicating an `n x n` matrix.
        let t1 = Instant::now();
        let mut rs = vec![0.0f64; n];
        for i in 0..n {
            let mut m: f64 = 0.0;
            for j in 0..n {
                m = m.max(a[(i, j)].norm());
            }
            rs[i] = if m > 0.0 { 1.0 / m } else { 1.0 };
        }
        let mut cs = vec![0.0f64; n];
        for j in 0..n {
            let mut m: f64 = 0.0;
            for i in 0..n {
                m = m.max(a[(i, j)].norm() * rs[i]);
            }
            cs[j] = if m > 0.0 { 1.0 / m } else { 1.0 };
        }
        let (coeffs, residual, adj) = if with_adjoint {
            let a_s = Mat::from_fn(n, n, |i, j| a[(i, j)] * (rs[i] * cs[j]));
            let b_s = Mat::from_fn(n, 1, |i, _| b[(i, 0)] * rs[i]);
            let lu_p = a_s.partial_piv_lu();
            let mut y = lu_p.solve(&b_s);
            let resid = |y: &Mat<C64>| -> f64 {
                let r = &a_s * y - &b_s;
                r.norm_l2() / b_s.norm_l2().max(1e-300)
            };
            let mut residual = resid(&y);
            let mut lu_full: Option<FullPivLu<C64>> = None;
            if !(residual < 1e-6) {
                let lf = a_s.full_piv_lu();
                let y2 = lf.solve(&b_s);
                let r2 = resid(&y2);
                if r2 < residual || !residual.is_finite() {
                    y = y2;
                    residual = r2;
                    lu_full = Some(lf);
                }
            }
            drop(a_s);
            drop(b_s);
            let coeffs: Vec<C64> = (0..n).map(|i| y[(i, 0)] * cs[i]).collect();
            drop(y);
            if coeffs.iter().any(|c| !c.is_finite()) {
                return Err("linear solve failed (singular wave model)".into());
            }
            let lu = match lu_full {
                Some(lf) => DenseLu::Full(lf),
                None => DenseLu::Partial(lu_p),
            };
            let adj = Some(AdjointSolver {
                lu,
                rs,
                cs,
                a,
                b,
                n,
                prep: Arc::clone(&prep),
                settings: s.clone(),
                k,
                z_int,
                sets: sets.clone(),
                offsets: offsets.clone(),
            });
            (coeffs, residual, adj)
        } else {
            for j in 0..n {
                let cj = cs[j];
                for i in 0..n {
                    a[(i, j)] *= rs[i] * cj;
                }
            }
            for i in 0..n {
                b[(i, 0)] *= rs[i];
            }
            let lu_p = a.partial_piv_lu();
            let mut y = lu_p.solve(&b);
            let b_norm = b.norm_l2().max(1e-300);
            let mut residual = (&a * &y - &b).norm_l2() / b_norm;
            drop(lu_p);
            if !(residual < 1e-6) {
                let lf = a.full_piv_lu();
                let y2 = lf.solve(&b);
                let r2 = (&a * &y2 - &b).norm_l2() / b_norm;
                if r2 < residual || !residual.is_finite() {
                    y = y2;
                    residual = r2;
                }
            }
            drop(a);
            drop(b);
            drop(rs);
            let coeffs: Vec<C64> = (0..n).map(|i| y[(i, 0)] * cs[i]).collect();
            drop(y);
            drop(cs);
            if coeffs.iter().any(|c| !c.is_finite()) {
                return Err("linear solve failed (singular wave model)".into());
            }
            (coeffs, residual, None)
        };

        // Recover FE nodal pressures via one single back-substitution: K_FE p_FE = f_FE - C_FE-WB w,
        // then drop the numeric FE factorization immediately.
        let fe_values: Vec<C64> = match fe_state {
            Some((mut factored, nodes, c_fe_wb, rhs_fe)) => {
                let nfe = rhs_fe.len();
                let mut r_final = Mat::<C64>::from_fn(nfe, 1, |i, _| rhs_fe[i]);
                drop(rhs_fe);
                for (c, blk) in &c_fe_wb {
                    let c0 = offsets[*c];
                    for (i, &node) in nodes.iter().enumerate() {
                        let mut sum = ZERO;
                        for j in 0..blk.ncols() {
                            sum += blk[(i, j)] * coeffs[c0 + j];
                        }
                        r_final[(node, 0)] -= sum;
                    }
                }
                drop(c_fe_wb);
                drop(nodes);
                factored.solve_in_place(&mut r_final, cancel)?;
                drop(factored);
                (0..nfe).map(|i| r_final[(i, 0)]).collect()
            }
            None => vec![],
        };
        let t_solve = t1.elapsed().as_secs_f64();
        if timing {
            eprintln!(
                "wbm solve+recover {:.3}s (residual = {residual:.1e}, rss = {})",
                t_solve,
                fmt_footprint()
            );
        }
        (coeffs, fe_values, adj, nq, fe_ndof, t_assembly, t_solve, residual)
    };
    let stats = Stats {
        ndof: n,
        fe_ndof,
        dofs_per_sub: sets.iter().map(|w| w.len()).collect(),
        n_quad: nq,
        t_assembly,
        t_solve,
        residual,
    };
    let sol = Solution {
        prep,
        freq: s.freq,
        omega,
        k,
        rho,
        c,
        z_int,
        sets,
        offsets,
        coeffs,
        fe_values: Arc::new(fe_values),
        stats,
    };
    Ok((sol, adj))
}

impl AdjointSolver {
    /// Solves the unconjugated transpose system `A^T lambda = g` using the equilibrated LU factors:
    /// `A = D_r^{-1} A_s D_c^{-1} => A_s^T (D_r^{-1} lambda) = D_c g => lambda = D_r (A_s^{-T} (D_c g))`.
    pub fn solve_adjoint(&self, dj_dw: &[C64]) -> Vec<C64> {
        assert_eq!(dj_dw.len(), self.n, "solve_adjoint: dj_dw length mismatch");
        let rhs = Mat::from_fn(self.n, 1, |i, _| dj_dw[i] * self.cs[i]);
        let lam_tilde = match &self.lu {
            DenseLu::Partial(lu) => lu.solve_transpose(&rhs),
            DenseLu::Full(lu) => lu.solve_transpose(&rhs),
        };
        (0..self.n).map(|i| lam_tilde[(i, 0)] * self.rs[i]).collect()
    }

    /// Wirtinger gradient `∂SPL/∂w` at microphone `mic` (satisfying `δSPL = 2 Re(Σ ∂SPL/∂w_j · δw_j)`),
    /// or `None` if `mic` is outside the fluid or inside an FE subdomain.
    pub fn spl_grad_w(&self, sol: &Solution, mic: V3) -> Option<Vec<C64>> {
        let sub = self.prep.locate(mic)?;
        if self.prep.fe_index == Some(sub) {
            return None;
        }
        let fp = sol.eval_in(sub, mic);
        let p = fp.p;
        let p_norm_sq = p.norm_sqr();
        let mut grad = vec![ZERO; self.n];
        let rms_ratio = p.norm() / std::f64::consts::SQRT_2 / P_REF;
        if !rms_ratio.is_finite() || rms_ratio <= 1e-12 || p_norm_sq <= 1e-300 {
            return Some(grad);
        }
        let dspl_dp = p.conj() * (10.0 / (10.0_f64.ln() * p_norm_sq));
        for m in self.prep.group_members(sub) {
            let ws = &self.sets[m];
            let nw = ws.len();
            let mut phi = vec![ZERO; nw];
            let mut gbuf = vec![[ZERO; 3]; nw];
            ws.eval(mic, &mut phi, &mut gbuf);
            let off = self.offsets[m];
            for i in 0..nw {
                grad[off + i] = dspl_dp * phi[i];
            }
        }
        Some(grad)
    }

    /// Exact total derivative `dJ / dx = dj_dx_explicit + 2 Re(lambda^T (db - dA * w))` for a real parameter `x`.
    pub fn sensitivity(
        &self,
        lambda: &[C64],
        sol: &Solution,
        da: Option<&Mat<C64>>,
        db: Option<&Mat<C64>>,
        dj_dx_explicit: f64,
    ) -> f64 {
        assert_eq!(lambda.len(), self.n, "sensitivity: lambda length mismatch");
        assert_eq!(sol.coeffs.len(), self.n, "sensitivity: sol.coeffs length mismatch");
        let mut acc = ZERO;
        if let Some(db) = db {
            for i in 0..self.n {
                acc += lambda[i] * db[(i, 0)];
            }
        }
        if let Some(da) = da {
            for i in 0..self.n {
                let mut row_w = ZERO;
                for j in 0..self.n {
                    row_w += da[(i, j)] * sol.coeffs[j];
                }
                acc -= lambda[i] * row_w;
            }
        }
        dj_dx_explicit + 2.0 * acc.re
    }

    fn ctx(&self) -> Ctx<'_> {
        let fluid = &self.prep.model.fluid;
        let omega = 2.0 * PI * self.settings.freq;
        let rho = fluid.rho;
        let zc = C64::new(rho, 0.0) * fluid.c_complex();
        Ctx { prep: &self.prep, sets: &self.sets, k: self.k, rho, omega, zc, z_int: self.z_int }
    }

    /// Exact sensitivities `(d_vel_amp_re, d_vel_amp_im, d_imp_yn_re, d_imp_yn_im, d_pres_re, d_pres_im)`
    /// for the boundary condition on `prep.faces[face_idx]` using a single-face evaluation (zero LU solve).
    /// Here `yn = 1/z` is the surface admittance on `Bc::Impedance` / `Bc::Absorbing` faces.
    pub fn face_bc_sensitivity(
        &self,
        sol: &Solution,
        lambda: &[C64],
        face_idx: usize,
    ) -> (f64, f64, f64, f64, f64, f64) {
        assert_eq!(lambda.len(), self.n, "face_bc_sensitivity: lambda length mismatch");
        assert_eq!(sol.coeffs.len(), self.n, "face_bc_sensitivity: sol.coeffs length mismatch");
        let Some(face) = self.prep.faces.get(face_idx) else {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        };
        if matches!(face.bc, Bc::Rigid | Bc::Interface) {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let ctx = self.ctx();
        let s = face.owner;
        let mut kmax = side_kmax(&ctx, s);
        if let Some(t) = face.neighbor {
            kmax = kmax.max(side_kmax(&ctx, t));
        }
        let mut pts = face.geom.quadrature(kmax, self.settings.quad_density);
        if face.flip {
            for q in pts.iter_mut() {
                q.normal = -q.normal;
            }
        }
        let g = J / (ctx.rho * ctx.omega);
        let ss = make_side(&ctx, s, &pts);
        let lam_s = &lambda[self.offsets[s]..self.offsets[s + 1]];
        match &face.bc {
            Bc::Velocity { .. } => {
                let phi = &ss.test().phi;
                let mut acc = ZERO;
                for (q, qp) in pts.iter().enumerate() {
                    let mut psi = ZERO;
                    for i in 0..phi.ncols() {
                        psi += phi[(q, i)] * lam_s[i];
                    }
                    acc -= qp.w * psi;
                }
                (2.0 * acc.re, -2.0 * acc.im, 0.0, 0.0, 0.0, 0.0)
            }
            Bc::Impedance { .. } | Bc::Absorbing => {
                let phi = &ss.test().phi;
                let mut acc = ZERO;
                for (q, qp) in pts.iter().enumerate() {
                    let mut psi = ZERO;
                    for i in 0..phi.ncols() {
                        psi += phi[(q, i)] * lam_s[i];
                    }
                    let mut p_tot = ss.part[q].0;
                    for (c, ev) in &ss.trial {
                        let w_c = &sol.coeffs[self.offsets[*c]..self.offsets[*c + 1]];
                        for j in 0..ev.phi.ncols() {
                            p_tot += ev.phi[(q, j)] * w_c[j];
                        }
                    }
                    acc += qp.w * psi * p_tot;
                }
                (0.0, 0.0, 2.0 * acc.re, -2.0 * acc.im, 0.0, 0.0)
            }
            Bc::Pressure { .. } => {
                let dn = &ss.test().dn;
                let mut acc = ZERO;
                for (q, qp) in pts.iter().enumerate() {
                    let mut dpsi = ZERO;
                    for i in 0..dn.ncols() {
                        dpsi += dn[(q, i)] * lam_s[i];
                    }
                    acc -= g * qp.w * dpsi;
                }
                (0.0, 0.0, 0.0, 0.0, 2.0 * acc.re, -2.0 * acc.im)
            }
            Bc::Rigid | Bc::Interface => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        }
    }

    /// Indirect wave-expansion sensitivities `(dJ/d(strength.re), dJ/d(strength.im))` for
    /// source `source_idx` via `2 Re/Im(lambda^T db/d(strength))` with zero LU factorization.
    ///
    /// Note: if the objective `J` is evaluated inside the source's subdomain group (so the
    /// particular solution contributes explicitly at the evaluation point), add the explicit term
    /// (e.g. from [`Self::spl_source_explicit`]).
    pub fn source_sensitivity(&self, _sol: &Solution, lambda: &[C64], source_idx: usize) -> (f64, f64) {
        assert_eq!(lambda.len(), self.n, "source_sensitivity: lambda length mismatch");
        let Some(src) = self.prep.model.sources.get(source_idx) else {
            return (0.0, 0.0);
        };
        let owner = self.prep.source_owner[source_idx];
        if self.prep.fe_index == Some(owner) {
            return (0.0, 0.0);
        }
        let ctx = self.ctx();
        let dim3 = self.prep.is_3d();
        let g = J / (ctx.rho * ctx.omega);
        let zi = ctx.z_int;
        let unit_src = crate::model::Source { pos: src.pos, strength: C64::new(1.0, 0.0), kind: src.kind };
        let unit_at = |x: V3, n: V3| -> (C64, C64) {
            let (pu, gu) = with_mirror(&self.prep, x, |y| source_field(&unit_src, y, ctx.k, ctx.rho, ctx.omega, dim3));
            (pu, gu[0] * n.x + gu[1] * n.y + gu[2] * n.z)
        };
        let dot_ev = |mat: &Mat<C64>, pts: &[QPoint], f: &[C64], lam_sub: &[C64]| -> C64 {
            let mut sum = ZERO;
            for (q, qp) in pts.iter().enumerate() {
                let mut psi = ZERO;
                for i in 0..mat.ncols() {
                    psi += mat[(q, i)] * lam_sub[i];
                }
                sum += qp.w * psi * f[q];
            }
            sum
        };

        let mut acc = ZERO;
        for face in &self.prep.faces {
            let s = face.owner;
            let s_has = self.prep.group_members(s).contains(&owner);
            let t_opt = face.neighbor;
            let t_has = t_opt.is_some_and(|t| self.prep.group_members(t).contains(&owner));
            if !s_has && !t_has {
                continue;
            }
            let mut kmax = side_kmax(&ctx, s);
            if let Some(t) = t_opt {
                kmax = kmax.max(side_kmax(&ctx, t));
            }
            let mut pts = face.geom.quadrature(kmax, self.settings.quad_density);
            if face.flip {
                for q in pts.iter_mut() {
                    q.normal = -q.normal;
                }
            }
            let upart: Vec<(C64, C64)> = pts.iter().map(|q| unit_at(q.pos, q.normal)).collect();
            let lam_s = &lambda[self.offsets[s]..self.offsets[s + 1]];
            match &face.bc {
                Bc::Rigid | Bc::Velocity { .. } => {
                    let ev = eval_on(&self.sets[s], &pts, 1.0);
                    let f: Vec<C64> = upart.iter().map(|(_, dpu)| -g * dpu).collect();
                    acc += dot_ev(&ev.phi, &pts, &f, lam_s);
                }
                Bc::Impedance { .. } | Bc::Absorbing => {
                    let z = match &face.bc {
                        Bc::Impedance { z } => *z,
                        _ => ctx.zc,
                    };
                    let ev = eval_on(&self.sets[s], &pts, 1.0);
                    let f: Vec<C64> = upart.iter().map(|(pu, dpu)| *pu / z - g * dpu).collect();
                    acc += dot_ev(&ev.phi, &pts, &f, lam_s);
                }
                Bc::Pressure { .. } => {
                    let ev = eval_on(&self.sets[s], &pts, 1.0);
                    let f: Vec<C64> = upart.iter().map(|(pu, _)| g * pu).collect();
                    acc += dot_ev(&ev.dn, &pts, &f, lam_s);
                }
                Bc::Interface => {
                    let t = t_opt.expect("interface without neighbour");
                    let lam_t = &lambda[self.offsets[t]..self.offsets[t + 1]];
                    let ev_s = eval_on(&self.sets[s], &pts, 1.0);
                    let ev_t = eval_on(&self.sets[t], &pts, 1.0);
                    let mut fs = vec![ZERO; pts.len()];
                    let mut ft = vec![ZERO; pts.len()];
                    if s_has {
                        for (q, (pu, dpu)) in upart.iter().enumerate() {
                            fs[q] -= g * dpu - pu / zi;
                            ft[q] += -g * dpu - pu / zi;
                        }
                    }
                    if t_has {
                        for (q, (pu, dpu)) in upart.iter().enumerate() {
                            fs[q] += g * dpu - pu / zi;
                            ft[q] -= -g * dpu - pu / zi;
                        }
                    }
                    acc += dot_ev(&ev_s.phi, &pts, &fs, lam_s);
                    acc += dot_ev(&ev_t.phi, &pts, &ft, lam_t);
                }
            }
        }
        (2.0 * acc.re, -2.0 * acc.im)
    }

    /// Explicit SPL sensitivity `(∂SPL/∂(strength.re), ∂SPL/∂(strength.im))` at `mic` due to the
    /// direct particular-solution contribution of `source_idx` (non-zero when `mic` lies in the
    /// source's subdomain group).
    pub fn spl_source_explicit(&self, sol: &Solution, mic: V3, source_idx: usize) -> (f64, f64) {
        let Some(sub) = self.prep.locate(mic) else {
            return (0.0, 0.0);
        };
        if self.prep.fe_index == Some(sub) {
            return (0.0, 0.0);
        }
        let Some(src) = self.prep.model.sources.get(source_idx) else {
            return (0.0, 0.0);
        };
        if !self.prep.group_members(sub).contains(&self.prep.source_owner[source_idx]) {
            return (0.0, 0.0);
        }
        let p = sol.eval_in(sub, mic).p;
        let p_norm_sq = p.norm_sqr();
        let rms_ratio = p.norm() / std::f64::consts::SQRT_2 / P_REF;
        if !rms_ratio.is_finite() || rms_ratio <= 1e-12 || p_norm_sq <= 1e-300 {
            return (0.0, 0.0);
        }
        let dspl_dp = p.conj() * (10.0 / (10.0_f64.ln() * p_norm_sq));
        let ctx = self.ctx();
        let unit_src = crate::model::Source { pos: src.pos, strength: C64::new(1.0, 0.0), kind: src.kind };
        let (pu, _) =
            with_mirror(&self.prep, mic, |y| source_field(&unit_src, y, ctx.k, ctx.rho, ctx.omega, self.prep.is_3d()));
        let v = dspl_dp * pu;
        (2.0 * v.re, -2.0 * v.im)
    }
}

impl Solution {
    /// Evaluate the pressure of subdomain `sub` at `x` (no point location). For an
    /// unbounded subdomain the expansions of its whole multi-level group are summed.
    pub fn eval_in(&self, sub: usize, x: V3) -> FieldPoint {
        let (p_inc, grad_inc) = incident_in(&self.prep, sub, x, self.k);
        if self.prep.fe_index == Some(sub) {
            let mesh = self.prep.fe.as_ref().unwrap();
            let (p, grad) = match mesh.locate(x) {
                Some((e, xi)) => mesh.interpolate(&self.fe_values, e, xi),
                None => (ZERO, [ZERO; 3]),
            };
            return FieldPoint { sub, p, grad, p_inc, grad_inc };
        }
        let (mut p, mut g) = particular_solution(&self.prep, sub, x, self.k, self.rho, self.omega, true);
        for m in self.prep.group_members(sub) {
            let ws = &self.sets[m];
            let n = ws.len();
            let mut phi = vec![ZERO; n];
            let mut grad = vec![[ZERO; 3]; n];
            ws.eval(x, &mut phi, &mut grad);
            let c = &self.coeffs[self.offsets[m]..self.offsets[m + 1]];
            for i in 0..n {
                p += c[i] * phi[i];
                for a in 0..3 {
                    g[a] += c[i] * grad[i][a];
                }
            }
        }
        FieldPoint { sub, p, grad: g, p_inc, grad_inc }
    }

    /// Pressure at `x`, or `None` when `x` is not inside the fluid.
    pub fn eval(&self, x: V3) -> Option<FieldPoint> {
        self.prep.locate(x).map(|s| self.eval_in(s, x))
    }

    /// Evaluate on many points in parallel.
    pub fn eval_many(&self, pts: &[V3]) -> Vec<Option<FieldPoint>> {
        pts.par_iter().map(|p| self.eval(*p)).collect()
    }

    /// Far-field pattern of the scattered/radiated field: `p ≈ F(r̂) e^{−jkr}/√r` (2D) or
    /// `F(r̂) e^{−jkr}/r` (3D), relative to the centre of the first truncation boundary.
    /// For semi-unbounded models only directions on the fluid side of the baffle are
    /// meaningful (zero is returned elsewhere).
    pub fn far_field(&self, dir: V3) -> Option<C64> {
        let first = *self.prep.exteriors.first()?;
        let d = dir.normalized();
        let ba = self.prep.model.baffle_axis();
        // unbounded subdomains whose region extends in direction d
        let visible = |e: usize| match &self.prep.subs[e].kind {
            SubKind::Exterior { half: Some(h), .. } => h.signum() * d.get(ba) >= 0.0,
            _ => true,
        };
        let Some(&e0) = self.prep.exteriors.iter().find(|&&e| visible(e)) else { return Some(ZERO) };
        let cref = match &self.prep.subs[first].kind {
            SubKind::Exterior { center, .. } => *center,
            _ => V3::ZERO,
        };
        let k = self.k.re;
        let shift = |p: V3| C64::from_polar(1.0, k * d.dot(p - cref)); // e^{jk r̂·(p − c_ref)}
        let mut val = ZERO;
        for e in self.prep.group_members(e0) {
            let ws = &self.sets[e];
            let mut f = vec![ZERO; ws.len()];
            ws.far_field(d, &mut f);
            let c = &self.coeffs[self.offsets[e]..self.offsets[e + 1]];
            let centre = match &self.prep.subs[e].kind {
                SubKind::Exterior { center, .. } => *center,
                _ => cref,
            };
            val += f.iter().zip(c).map(|(a, b)| a * b).sum::<C64>() * shift(centre);
        }
        // sources located in the unbounded region (and their baffle images)
        let members = self.prep.group_members(e0);
        for (i, src) in self.prep.model.sources.iter().enumerate() {
            if !members.contains(&self.prep.source_owner[i]) {
                continue;
            }
            let mut positions = vec![V3::from_arr(src.pos)];
            if let Some(m) = self.prep.mirror(V3::from_arr(src.pos)) {
                positions.push(m);
            }
            for pos in positions {
                if self.prep.is_3d() {
                    let amp = match src.kind {
                        SourceKind::VolumeVelocity => J * self.rho * self.omega * src.strength / (4.0 * PI),
                        SourceKind::Amplitude => src.strength,
                    };
                    val += amp * shift(pos);
                } else {
                    let amp = match src.kind {
                        SourceKind::VolumeVelocity => self.rho * self.omega * src.strength / 4.0,
                        SourceKind::Amplitude => src.strength,
                    };
                    val += amp * (2.0 / (PI * k)).sqrt() * C64::from_polar(1.0, PI / 4.0) * shift(pos);
                }
            }
        }
        Some(val)
    }

    /// Scattering width (2D, m) or differential cross-section ×4π (3D, m²) for incident-wave problems:
    /// `σ = 2π|F|²/|A|²` (2D), `σ = 4π|F|²/|A|²` (3D).
    pub fn scattering_cross_section(&self, dir: V3) -> Option<f64> {
        let pw = self.prep.model.incident.as_ref()?;
        let f = self.far_field(dir)?;
        let factor = if self.prep.is_3d() { 4.0 * PI } else { 2.0 * PI };
        Some(factor * f.norm_sqr() / pw.amp.norm_sqr())
    }

    /// Boundary/continuity error indicator along all faces: for each sample point the
    /// normalised residual (pressure residuals relative to the reference level, velocity
    /// residuals multiplied by `ρc`). Useful to judge WBM convergence (Pluymers 2006, §3.3).
    pub fn boundary_errors(&self, samples_per_face: usize) -> Vec<(usize, V3, f64)> {
        let zc = self.c * self.rho;
        let g = J / (self.rho * self.omega);
        let mut pref: f64 = 1e-12;
        let mut raw = Vec::new();
        for (fi, face) in self.prep.faces.iter().enumerate() {
            let mut pts = face.geom.quadrature(1.0, 0.25);
            let step = (pts.len() / samples_per_face.max(1)).max(1);
            pts = pts.into_iter().step_by(step).collect();
            for q in pts {
                let n = if face.flip { -q.normal } else { q.normal };
                let fs = self.eval_in(face.owner, q.pos);
                let dn = |f: &FieldPoint| f.grad[0] * n.x + f.grad[1] * n.y + f.grad[2] * n.z;
                pref = pref.max(fs.p.norm()).max((g * dn(&fs)).norm() * zc.norm());
                let err = match &face.bc {
                    Bc::Rigid => (g * dn(&fs)).norm() * zc.norm(),
                    Bc::Velocity { vn } => (g * dn(&fs) + vn).norm() * zc.norm(),
                    Bc::Impedance { z } => (g * dn(&fs) - fs.p / z).norm() * zc.norm(),
                    Bc::Absorbing => (g * dn(&fs) - fs.p / zc).norm() * zc.norm(),
                    Bc::Pressure { p } => (fs.p - p).norm(),
                    Bc::Interface => {
                        let ft = self.eval_in(face.neighbor.unwrap(), q.pos);
                        let dp = (fs.p - ft.p).norm();
                        let dv = (g * (dn(&fs) - dn(&ft))).norm() * zc.norm();
                        dp.max(dv)
                    }
                };
                raw.push((fi, q.pos, err));
            }
        }
        if let (Some(mesh), Some(e), Some(fi)) = (&self.prep.fe, self.prep.fe_exterior, self.prep.fe_index) {
            let step = (mesh.outer.len() / 400).max(1);
            for f in mesh.outer.iter().step_by(step) {
                let c =
                    (mesh.nodes[f.nodes[0]] + mesh.nodes[f.nodes[1]] + mesh.nodes[f.nodes[2]] + mesh.nodes[f.nodes[3]])
                        * 0.25;
                let pf = self.eval_in(fi, c);
                let pw = self.eval_in(e, c);
                pref = pref.max(pf.p.norm());
                raw.push((usize::MAX, c, (pf.p - pw.p).norm()));
            }
        }
        raw.into_iter().map(|(f, p, e)| (f, p, e / pref)).collect()
    }

    /// Time-averaged power radiated through the truncation boundary by the scattered field
    /// (exterior problems), computed from the far field.
    pub fn radiated_power(&self) -> Option<f64> {
        self.prep.exterior_index?;
        if self
            .prep
            .exteriors
            .iter()
            .any(|&e| matches!(self.prep.subs[e].kind, SubKind::Exterior { group, .. } if group != 0))
        {
            return None; // several disjoint unbounded regions
        }
        let zc = (self.rho * self.c).re;
        let nth = 360;
        if self.prep.is_3d() {
            let rule = crate::special::gauss_legendre(48);
            let mut w = 0.0;
            for (x, wx) in rule.0.iter().zip(&rule.1) {
                let st = (1.0 - x * x).sqrt();
                for j in 0..96 {
                    let ph = 2.0 * PI * j as f64 / 96.0;
                    let f = self.far_field(V3::new(st * ph.cos(), st * ph.sin(), *x))?;
                    w += f.norm_sqr() / (2.0 * zc) * wx * 2.0 * PI / 96.0;
                }
            }
            Some(w)
        } else {
            let mut w = 0.0;
            for i in 0..nth {
                let t = 2.0 * PI * i as f64 / nth as f64;
                let f = self.far_field(V3::xy(t.cos(), t.sin()))?;
                w += f.norm_sqr() / (2.0 * zc) * 2.0 * PI / nth as f64;
            }
            Some(w)
        }
    }
}

/// Reference pressure for SPL: 20 µPa.
pub const P_REF: f64 = 20e-6;

pub fn spl(p: C64) -> f64 {
    // p is a complex amplitude: RMS = |p|/√2
    20.0 * (p.norm() / std::f64::consts::SQRT_2 / P_REF).max(1e-12).log10()
}

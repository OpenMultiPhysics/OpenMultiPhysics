//! Construction and solution of the wave model (thesis §3.2.3–3.2.5, §5.2.3, A.2.5) and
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
use faer::prelude::*;
use faer::{Accum, Mat, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

const J: C64 = C64 { re: 0.0, im: 1.0 };
const ZERO: C64 = C64 { re: 0.0, im: 0.0 };

/// Numerical settings of a wave based analysis.
#[derive(Clone, Debug)]
pub struct Settings {
    pub freq: f64,
    /// Truncation factor `N` of the bounded wave function sets (thesis eq. 4.5).
    pub n_trunc: f64,
    /// Truncation factor for the unbounded set (`n_max ≈ N_ext k R`).
    pub n_ext: f64,
    /// Minimum order of the unbounded set.
    pub min_ext_order: usize,
    /// Minimum upper bound of the integers `w_i` of the bounded sets (low-frequency floor,
    /// see the remark at the end of thesis §4.2.2).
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
        Settings { freq, n_trunc, n_ext: n_trunc, min_ext_order: 8, w_min: 2, geo_factor: 2.0, z_int_factor: 1.0, quad_density: 1.0, par: Par::rayon(0) }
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
                    return Err("fluid damping (complex sound speed) is not supported together with an unbounded domain".into());
                }
                let nmax = ((s.n_ext * k.re * radius).ceil() as usize).max(s.min_ext_order);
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
/// mirrored gradient) so that the rigid baffle condition is satisfied (Bergen fig. 5.4).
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
pub fn particular_solution(prep: &Prepared, s: usize, x: V3, k: C64, rho: f64, omega: f64, with_incident: bool) -> (C64, [C64; 3]) {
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
            // thesis convention: v̄_n along the outward normal of the fluid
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

fn fe_coupling(ctx: &Ctx, mesh: &crate::fe::FeMesh, e: usize, par: Par) -> FeCoupling {
    let kmax = side_kmax(ctx, e);
    let order = (3 + (kmax * mesh.cell[0].max(mesh.cell[1]).max(mesh.cell[2]) * 1.5).ceil() as usize).min(10);
    let mut pts: Vec<QPoint> = Vec::new();
    let mut shp: Vec<([usize; 4], [f64; 4])> = Vec::new();
    for f in &mesh.outer {
        for (pos, n, w, nn) in crate::fe::quad_points(&mesh.nodes, &f.nodes, order) {
            let n = if (pos - mesh.center).dot(n) < 0.0 { -n } else { n };
            pts.push(QPoint { pos, normal: n, w });
            shp.push((f.nodes, nn));
        }
    }
    let w: Vec<f64> = pts.iter().map(|q| q.w).collect();
    let side = make_side(ctx, e, &pts);
    let one = C64::new(1.0, 0.0);
    // interface node numbering
    let mut map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut nodes = Vec::new();
    for (q, _) in &shp {
        for &n in q {
            map.entry(n).or_insert_with(|| {
                nodes.push(n);
                nodes.len() - 1
            });
        }
    }
    let ni = nodes.len();
    // WB rows: pressure continuity weighted with ∂Φ/∂n (Bergen eq. 7.9, 7.17, 7.18)
    let mut blocks = Vec::new();
    for (c, ev) in &side.trial {
        blocks.push((e, *c, wtx(&side.test().dn, &w, &ev.phi, one, par)));
    }
    let f: Vec<C64> = side.part.iter().map(|(p, _)| -*p).collect();
    let loads = vec![(e, wtv(&side.test().dn, &w, &f))];
    // The shape functions are local (4 nodes per point): accumulate the couplings directly.
    let test_dn = &side.test().dn;
    let ne = test_dn.ncols();
    let mut c_wb_fe = Mat::<C64>::zeros(ne, ni);
    let mut c_fe_wb: Vec<(usize, Mat<C64>)> = side.trial.iter().map(|(c, ev)| (*c, Mat::<C64>::zeros(ni, ev.dn.ncols()))).collect();
    let mut f_fe = vec![ZERO; ni];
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
    FeCoupling { wb: FaceContrib { blocks, loads, nq: pts.len() }, nodes, c_wb_fe, c_fe_wb, f_fe }
}

/// Assemble and solve the wave model at one frequency.
pub fn solve(prep: Arc<Prepared>, s: &Settings) -> Result<Solution, String> {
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
    let ctx = Ctx { prep: &prep, sets: &sets, k, rho, omega, zc, z_int };
    let inner_par = if matches!(s.par, Par::Seq) { Par::Seq } else { Par::Seq };
    let contribs: Vec<FaceContrib> = if matches!(s.par, Par::Seq) {
        prep.faces.iter().map(|f| face_contribution(&ctx, f, s.quad_density, inner_par)).collect()
    } else {
        prep.faces.par_iter().map(|f| face_contribution(&ctx, f, s.quad_density, inner_par)).collect()
    };
    let mut a = Mat::<C64>::zeros(n, n);
    let mut b = Mat::<C64>::zeros(n, 1);
    let mut nq = 0;
    let coupling = match (&prep.fe, prep.fe_exterior) {
        (Some(mesh), Some(e)) => Some(fe_coupling(&ctx, mesh, e, inner_par)),
        _ => None,
    };
    for fc in contribs.iter().chain(coupling.as_ref().map(|c| &c.wb)) {
        nq += fc.nq;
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
    drop(contribs);

    // Hybrid FE-WB: condense the FE unknowns (Bergen eq. 7.19-7.22).
    let mut fe_x: Option<Mat<C64>> = None;
    let mut fe_ndof = 0;
    if let (Some(mesh), Some(cp)) = (&prep.fe, &coupling) {
        let tm = Instant::now();
        let timing = std::env::var("WBM_TIMING").is_ok();
        let sys = crate::fe::assemble(mesh, &prep.fe_bc, k, rho, omega, zc);
        if timing {
            eprintln!("fe assemble {:.3}s (coupling done before: {:.3}s)", tm.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64());
        }
        let nfe = mesh.n_nodes();
        fe_ndof = nfe;
        let mut rhs_fe = sys.rhs;
        for (i, &node) in cp.nodes.iter().enumerate() {
            rhs_fe[node] += cp.f_fe[i];
        }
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
        let trips: Vec<faer::sparse::Triplet<usize, usize, C64>> =
            sys.triplets.iter().map(|(i, j, v)| faer::sparse::Triplet::new(*i, *j, *v)).collect();
        let afe = faer::sparse::SparseColMat::<usize, C64>::try_new_from_triplets(nfe, nfe, &trips).map_err(|e| format!("FE matrix: {e:?}"))?;
        let lu = afe.sp_lu().map_err(|e| format!("FE factorisation failed: {e:?}"))?;
        if timing {
            eprintln!("fe lu {:.3}s  nnz {}", tm.elapsed().as_secs_f64(), afe.compute_nnz());
        }
        // right-hand sides [C_FE-WB | f_FE]
        let mut r = Mat::<C64>::zeros(nfe, n + 1);
        for (c, blk) in &cp.c_fe_wb {
            let c0 = offsets[*c];
            for (i, &node) in cp.nodes.iter().enumerate() {
                for j in 0..blk.ncols() {
                    r[(node, c0 + j)] += blk[(i, j)];
                }
            }
        }
        for i in 0..nfe {
            r[(i, n)] = rhs_fe[i];
        }
        let x = lu.solve(&r);
        if timing {
            eprintln!("fe solve {} rhs {:.3}s", n + 1, tm.elapsed().as_secs_f64());
        }
        // A_WB − C_WB-FE H ,  b − C_WB-FE h
        let e = prep.fe_exterior.unwrap();
        let r0 = offsets[e];
        let mut xi_rows = Mat::<C64>::zeros(cp.nodes.len(), n + 1);
        for (i, &node) in cp.nodes.iter().enumerate() {
            for j in 0..=n {
                xi_rows[(i, j)] = x[(node, j)];
            }
        }
        let corr = &cp.c_wb_fe * &xi_rows;
        for i in 0..corr.nrows() {
            for j in 0..n {
                a[(r0 + i, j)] -= corr[(i, j)];
            }
            b[(r0 + i, 0)] -= corr[(i, n)];
        }
        fe_x = Some(x);
    }
    let t_assembly = t0.elapsed().as_secs_f64();

    // Equilibrate (row and column scaling) and solve with partial pivoting LU.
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
    let a_s = Mat::from_fn(n, n, |i, j| a[(i, j)] * (rs[i] * cs[j]));
    let b_s = Mat::from_fn(n, 1, |i, _| b[(i, 0)] * rs[i]);
    let mut y = a_s.partial_piv_lu().solve(&b_s);
    let resid = |y: &Mat<C64>| -> f64 {
        let r = &a_s * y - &b_s;
        r.norm_l2() / b_s.norm_l2().max(1e-300)
    };
    let mut residual = resid(&y);
    if !(residual < 1e-6) {
        let y2 = a_s.full_piv_lu().solve(&b_s);
        let r2 = resid(&y2);
        if r2 < residual || !residual.is_finite() {
            y = y2;
            residual = r2;
        }
    }
    let coeffs: Vec<C64> = (0..n).map(|i| y[(i, 0)] * cs[i]).collect();
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err("linear solve failed (singular wave model)".into());
    }
    let fe_values: Vec<C64> = match fe_x {
        Some(x) => {
            let nfe = x.nrows();
            (0..nfe)
                .map(|i| {
                    let mut v = x[(i, n)];
                    for j in 0..n {
                        v -= x[(i, j)] * coeffs[j];
                    }
                    v
                })
                .collect()
        }
        None => vec![],
    };
    let t_solve = t1.elapsed().as_secs_f64();
    let stats = Stats {
        ndof: n,
        fe_ndof,
        dofs_per_sub: sets.iter().map(|w| w.len()).collect(),
        n_quad: nq,
        t_assembly,
        t_solve,
        residual,
    };
    Ok(Solution { prep, freq: s.freq, omega, k, rho, c, z_int, sets, offsets, coeffs, fe_values: Arc::new(fe_values), stats })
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
    /// residuals multiplied by `ρc`). Useful to judge WBM convergence (thesis §3.3).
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
                let c = (mesh.nodes[f.nodes[0]] + mesh.nodes[f.nodes[1]] + mesh.nodes[f.nodes[2]] + mesh.nodes[f.nodes[3]]) * 0.25;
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
        if self.prep.exteriors.iter().any(|&e| matches!(self.prep.subs[e].kind, SubKind::Exterior { group, .. } if group != 0)) {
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

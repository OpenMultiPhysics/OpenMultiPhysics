use super::{Coef, Elem, ElemSlots, GMIN, Kind, Mode, Node, PatternSink, R_MIN, St};
use crate::circuit::devices::SwitchKind;
use crate::circuit::linalg::CircuitMatrix;
use crate::circuit::machines::y3;

pub(super) enum Out {
    Done(f64),
    Retry(f64),
}

/// How to continue after a switching margin crossed inside a step (see [`Circuit::shorten`]).
pub(super) enum Crossing {
    Shorten(f64),
    Keep,
    Resolve,
}

/// Shortenings of one step to locate a crossing of a switching margin before the states are iterated to consistency.
pub(super) const EV_TRIES_MAX: usize = 8;

/// Earliest time in (ta, tb] at which a margin goes from consistent to violated (linear interpolation).
pub(super) fn cross_time(ma: &[f64], ta: f64, mb: &[f64], tb: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for k in 0..ma.len().min(mb.len()) {
        if mb[k] < 0.0 && ma[k] >= 0.0 && ma[k].is_finite() {
            let th = ma[k] / (ma[k] - mb[k]);
            let tc = ta + th * (tb - ta);
            if best.is_none_or(|b| tc < b) {
                best = Some(tc);
            }
        }
    }
    best
}

/// Snaps an adaptive step size down onto a half-octave geometric grid (`h_base * 2^(k/2)`) so
/// repeated step-size levels reuse cached numeric LU factorizations.
#[inline]
pub(super) fn quantize_step(hn: f64, h_base: f64) -> f64 {
    if hn <= 0.0 || h_base <= 0.0 || !hn.is_finite() || !h_base.is_finite() {
        return hn;
    }
    let k = (2.0 * (hn / h_base).log2()).floor();
    h_base * (0.5 * k).exp2()
}

/// Builds per-slot absolute LTE tolerances matching `Circuit::slots` order.
/// Voltage/current/flux slots use `at` (`lte_abstol`); semiconductor charge slots (`Mosfet`,
/// `Bjt`, `Shockley`) use capacitance-scaled charge tolerances (`c_char * at`, capped at SPICE
/// `CHGTOL = 1e-14 C`) so nanoscale MOSFET charges (~fC) are not masked by a 1e-6 C floor.
pub(super) fn build_lte_abstol(elems: &[Elem], at: f64) -> Vec<f64> {
    let chgtol_cap = 1e-14 * (at / 1e-6).max(1e-6);
    let charge_at =
        |c_char: f64| -> f64 { if c_char > 0.0 { (c_char * at).clamp(1e-20, chgtol_cap) } else { chgtol_cap } };
    let mut out = Vec::new();
    for e in elems {
        match &e.kind {
            Kind::C { .. } | Kind::Dcm(_) | Kind::SatInd(_) | Kind::Solenoid(_) => out.push(at),
            Kind::Ind(l) => {
                out.push(at);
                if l.nw > 1 {
                    out.push(at);
                }
            }
            Kind::Pmsm(_) | Kind::OpAmp(_) => {
                out.push(at);
                out.push(at);
            }
            Kind::Im(_) => out.extend_from_slice(&[at; 4]),
            Kind::Batt(b) => out.resize(out.len() + b.rc.len(), at),
            Kind::Mosfet(m) => {
                let qa = charge_at(m.params.char_cap());
                out.extend_from_slice(&[qa; 3]);
            }
            Kind::Bjt(b) => {
                let qa = charge_at(b.char_cap());
                out.extend_from_slice(&[qa; 2]);
            }
            Kind::Shockley(s) => out.push(charge_at(s.params.cj0.max(0.0))),
            _ => {}
        }
    }
    out
}

/// Builds the union sparsity pattern, pre-stamped static linear baseline `a_lin`, diagonal slots,
/// and per-element pre-resolved MNA value slots once at [`Circuit::new`].
pub(super) fn build_stamp_plan(
    elems: &[Elem],
    n_nodes: usize,
    n_unk: usize,
    sparse_threshold: usize,
) -> (CircuitMatrix, Vec<f64>, Vec<usize>, Vec<ElemSlots>, bool) {
    if n_unk == 0 {
        return (
            CircuitMatrix::with_threshold(0, sparse_threshold),
            Vec::new(),
            Vec::new(),
            vec![ElemSlots::StaticOnly; elems.len()],
            false,
        );
    }
    let nn = n_nodes;
    let rw = St::row;
    let cf_pat = Coef::be(1.0);

    // 1. Collect union structural sparsity pattern (only needed for sparse CSC construction).
    let mut mat = if n_unk >= sparse_threshold {
        let mut pat = PatternSink { entries: Vec::with_capacity(n_unk * 6) };
        for k in 1..nn {
            pat.entries.push((k - 1, k - 1));
        }
        let push_inc = |pat: &mut PatternSink, p: Node, n: Node, row: usize| {
            pat.push_opt(rw(p), Some(row));
            pat.push_opt(rw(n), Some(row));
            pat.push_opt(Some(row), rw(p));
            pat.push_opt(Some(row), rw(n));
        };
        for e in elems {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a, b: q, .. } | Kind::C { a, b: q, .. } => pat.push_cond(*a, *q),
                Kind::Diode { a, k, .. } => pat.push_cond(*a, *k),
                Kind::Sw(s) => pat.push_cond(s.d, s.s),
                Kind::Pv(c) => pat.push_cond(c.p, c.n),
                Kind::Shockley(s) => pat.push_cond(s.a, s.k),
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        push_inc(&mut pat, l.p[w], l.n[w], b + w);
                        for j in 0..l.nw {
                            pat.entries.push((b + w, b + j));
                        }
                    }
                    if l.r_core > 0.0 {
                        pat.push_cond(l.p[0], l.n[0]);
                    }
                }
                Kind::V(s) => push_inc(&mut pat, s.p, s.n, b),
                Kind::Ammeter(m) => push_inc(&mut pat, m.p, m.n, b),
                Kind::Dcm(m) => {
                    push_inc(&mut pat, m.p, m.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Batt(bt) => {
                    push_inc(&mut pat, bt.p, bt.n, b);
                    pat.entries.push((b, b));
                }
                Kind::P2dCell(c) => {
                    push_inc(&mut pat, c.p, c.n, b);
                    pat.entries.push((b, b));
                }
                Kind::FuelCell(fc) => {
                    push_inc(&mut pat, fc.p, fc.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Tec(m) => {
                    push_inc(&mut pat, m.p, m.n, b);
                    pat.entries.push((b, b));
                }
                Kind::MagPort { p, n, .. } => {
                    push_inc(&mut pat, *p, *n, b);
                    pat.entries.push((b, b));
                }
                Kind::SatInd(s) => {
                    push_inc(&mut pat, s.p, s.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Solenoid(s) => {
                    push_inc(&mut pat, s.p, s.n, b);
                    pat.entries.push((b, b));
                }
                Kind::Vcvs { p, n, cp, cn, .. } => {
                    push_inc(&mut pat, *p, *n, b);
                    pat.push_opt(Some(b), rw(*cp));
                    pat.push_opt(Some(b), rw(*cn));
                }
                Kind::Vccs { p, n, cp, cn, .. } => {
                    pat.push_opt(rw(*p), rw(*cp));
                    pat.push_opt(rw(*p), rw(*cn));
                    pat.push_opt(rw(*n), rw(*cp));
                    pat.push_opt(rw(*n), rw(*cn));
                }
                Kind::Ccvs { p, n, sp, sn, .. } => {
                    push_inc(&mut pat, *sp, *sn, b);
                    push_inc(&mut pat, *p, *n, b + 1);
                    pat.entries.push((b + 1, b));
                }
                Kind::Cccs { p, n, sp, sn, .. } => {
                    push_inc(&mut pat, *sp, *sn, b);
                    pat.push_opt(rw(*p), Some(b));
                    pat.push_opt(rw(*n), Some(b));
                }
                Kind::Xfmr { p1, n1, p2, n2, .. } => {
                    push_inc(&mut pat, *p1, *n1, b);
                    push_inc(&mut pat, *p2, *n2, b);
                }
                Kind::AvgLeg { dcp, dcn, out, .. } => {
                    pat.push_opt(rw(*dcp), Some(b));
                    pat.push_opt(rw(*dcn), Some(b));
                    pat.push_opt(rw(*out), Some(b));
                    pat.push_opt(Some(b), rw(*out));
                    pat.push_opt(Some(b), rw(*dcp));
                    pat.push_opt(Some(b), rw(*dcn));
                    pat.push_opt(Some(b), Some(b));
                }
                Kind::Pmsm(m) => {
                    for k in 0..3 {
                        for j in 0..3 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Im(m) => {
                    for k in 0..3 {
                        for j in 0..3 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Mosfet(m) => {
                    for k in 0..4 {
                        for j in 0..4 {
                            pat.push_opt(rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                    for k in 0..3 {
                        if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                            pat.push_cond(bj.nodes[k], bj.int_nodes[k]);
                        }
                        for j in 0..3 {
                            pat.push_opt(rw(bj.int_nodes[k]), rw(bj.int_nodes[j]));
                        }
                    }
                }
                Kind::OpAmp(o) => o.stamp(&mut pat, b, Some(cf_pat)),
                Kind::Comparator(c) => c.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Schmitt(s) => s.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Gate(g) => g.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Dff(d) => d.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::DLatch(l) => l.stamp(&mut pat, 0.0, 0.0, Some(cf_pat)),
                Kind::Clock(c) => c.stamp(&mut pat, 0.0, false),
                Kind::Pattern(p) => p.stamp(&mut pat, 0.0, false),
                Kind::Adc(a) => a.stamp(&mut pat, Some(cf_pat)),
                Kind::Dac(d) => d.stamp(&mut pat, false),
                Kind::LossSum { dcp, dcn, .. } => pat.push_cond(*dcp, *dcn),
                Kind::ConvHeat(ch) => {
                    if !ch.avg_idx.is_empty() {
                        pat.push_cond(ch.dcp, ch.dcn);
                    }
                }
                Kind::I(_) | Kind::Voltmeter(_) | Kind::Zprobe { .. } | Kind::PiezoPort(_) => {}
            }
        }
        match CircuitMatrix::from_pattern(n_unk, sparse_threshold, &pat.entries) {
            Ok(m) => m,
            Err(_) => {
                return (
                    CircuitMatrix::with_threshold(n_unk, sparse_threshold),
                    Vec::new(),
                    Vec::new(),
                    vec![ElemSlots::Generic; elems.len()],
                    true,
                );
            }
        }
    } else {
        CircuitMatrix::with_threshold(n_unk, sparse_threshold)
    };

    // 2. Stamp strictly static linear baseline entries into `mat` and snapshot `a_lin`.
    let add_opt = |mat: &mut CircuitMatrix, r: Option<usize>, c: Option<usize>, v: f64| {
        if v != 0.0
            && let (Some(r), Some(c)) = (r, c)
        {
            mat.add(r, c, v);
        }
    };
    let add_inc = |mat: &mut CircuitMatrix, p: Node, n: Node, row: usize| {
        add_opt(mat, rw(p), Some(row), 1.0);
        add_opt(mat, rw(n), Some(row), -1.0);
        add_opt(mat, Some(row), rw(p), 1.0);
        add_opt(mat, Some(row), rw(n), -1.0);
    };
    for e in elems {
        let b = nn - 1 + e.br;
        match &e.kind {
            Kind::Ind(l) => {
                for w in 0..l.nw {
                    add_inc(&mut mat, l.p[w], l.n[w], b + w);
                }
                if l.r_core > 0.0 {
                    let g = 1.0 / l.r_core;
                    add_opt(&mut mat, rw(l.p[0]), rw(l.p[0]), g);
                    add_opt(&mut mat, rw(l.n[0]), rw(l.n[0]), g);
                    add_opt(&mut mat, rw(l.p[0]), rw(l.n[0]), -g);
                    add_opt(&mut mat, rw(l.n[0]), rw(l.p[0]), -g);
                }
            }
            Kind::V(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Ammeter(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::Dcm(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::Batt(bt) => add_inc(&mut mat, bt.p, bt.n, b),
            Kind::P2dCell(c) => add_inc(&mut mat, c.p, c.n, b),
            Kind::FuelCell(fc) => add_inc(&mut mat, fc.p, fc.n, b),
            Kind::Tec(m) => add_inc(&mut mat, m.p, m.n, b),
            Kind::MagPort { p, n, .. } => add_inc(&mut mat, *p, *n, b),
            Kind::SatInd(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Solenoid(s) => add_inc(&mut mat, s.p, s.n, b),
            Kind::Vcvs { p, n, cp, cn, mu } => {
                add_inc(&mut mat, *p, *n, b);
                add_opt(&mut mat, Some(b), rw(*cp), -mu);
                add_opt(&mut mat, Some(b), rw(*cn), *mu);
            }
            Kind::Vccs { p, n, cp, cn, gm } => {
                add_opt(&mut mat, rw(*p), rw(*cp), -gm);
                add_opt(&mut mat, rw(*p), rw(*cn), *gm);
                add_opt(&mut mat, rw(*n), rw(*cp), *gm);
                add_opt(&mut mat, rw(*n), rw(*cn), -gm);
            }
            Kind::Ccvs { p, n, sp, sn, rm } => {
                add_inc(&mut mat, *sp, *sn, b);
                add_inc(&mut mat, *p, *n, b + 1);
                add_opt(&mut mat, Some(b + 1), Some(b), -rm);
            }
            Kind::Cccs { p, n, sp, sn, beta } => {
                add_inc(&mut mat, *sp, *sn, b);
                add_opt(&mut mat, rw(*p), Some(b), -beta);
                add_opt(&mut mat, rw(*n), Some(b), *beta);
            }
            Kind::Xfmr { p1, n1, p2, n2, ratio } => {
                add_inc(&mut mat, *p1, *n1, b);
                add_opt(&mut mat, rw(*p2), Some(b), -ratio);
                add_opt(&mut mat, rw(*n2), Some(b), *ratio);
                add_opt(&mut mat, Some(b), rw(*p2), -ratio);
                add_opt(&mut mat, Some(b), rw(*n2), *ratio);
            }
            Kind::Bjt(bj) => {
                let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                for k in 0..3 {
                    if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                        let g = 1.0 / ohms[k].max(R_MIN);
                        let (ra, rb) = (rw(bj.nodes[k]), rw(bj.int_nodes[k]));
                        add_opt(&mut mat, ra, ra, g);
                        add_opt(&mut mat, rb, rb, g);
                        add_opt(&mut mat, ra, rb, -g);
                        add_opt(&mut mat, rb, ra, -g);
                    }
                }
            }
            _ => {}
        }
    }
    let mut a_lin = Vec::new();
    mat.copy_vals_into(&mut a_lin);
    mat.clear();

    // 3. Pre-resolve diagonal and per-element dynamic value slots.
    let slot_opt = |mat: &CircuitMatrix, r: Option<usize>, c: Option<usize>| -> usize {
        match (r, c) {
            (Some(r), Some(c)) => mat.find_slot(r, c).unwrap_or(usize::MAX),
            _ => usize::MAX,
        }
    };
    let cond_slots = |mat: &CircuitMatrix, a: Node, b: Node| -> [usize; 4] {
        let (ra, rb) = (rw(a), rw(b));
        [slot_opt(mat, ra, ra), slot_opt(mat, rb, rb), slot_opt(mat, ra, rb), slot_opt(mat, rb, ra)]
    };
    let diag_slots: Vec<usize> = (1..nn).map(|k| mat.find_slot(k - 1, k - 1).unwrap_or(usize::MAX)).collect();
    let mut has_generic = false;
    let elem_slots: Vec<ElemSlots> = elems
        .iter()
        .map(|e| {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::V(_)
                | Kind::I(_)
                | Kind::Vcvs { .. }
                | Kind::Vccs { .. }
                | Kind::Ccvs { .. }
                | Kind::Cccs { .. }
                | Kind::Xfmr { .. }
                | Kind::Ammeter(_)
                | Kind::Voltmeter(_)
                | Kind::Zprobe { .. }
                | Kind::PiezoPort(_) => ElemSlots::StaticOnly,
                Kind::LossSum { dcp, dcn, .. } => ElemSlots::Cond(cond_slots(&mat, *dcp, *dcn)),
                Kind::ConvHeat(ch) => {
                    if !ch.avg_idx.is_empty() {
                        ElemSlots::Cond(cond_slots(&mat, ch.dcp, ch.dcn))
                    } else {
                        ElemSlots::StaticOnly
                    }
                }
                Kind::R { a, b: q, .. } | Kind::C { a, b: q, .. } => ElemSlots::Cond(cond_slots(&mat, *a, *q)),
                Kind::Diode { a, k, .. } => ElemSlots::Cond(cond_slots(&mat, *a, *k)),
                Kind::Sw(s) => ElemSlots::Cond(cond_slots(&mat, s.d, s.s)),
                Kind::Pv(c) => ElemSlots::Cond(cond_slots(&mat, c.p, c.n)),
                Kind::Shockley(s) => ElemSlots::Cond(cond_slots(&mat, s.a, s.k)),
                Kind::Dcm(_)
                | Kind::Batt(_)
                | Kind::P2dCell(_)
                | Kind::FuelCell(_)
                | Kind::Tec(_)
                | Kind::MagPort { .. }
                | Kind::SatInd(_)
                | Kind::Solenoid(_) => ElemSlots::BranchDiag(mat.find_slot(b, b).unwrap_or(usize::MAX)),
                Kind::Ind(l) => {
                    let mut sl = [[usize::MAX; 2]; 2];
                    for w in 0..l.nw {
                        for j in 0..l.nw {
                            sl[w][j] = mat.find_slot(b + w, b + j).unwrap_or(usize::MAX);
                        }
                    }
                    ElemSlots::IndBlock(sl)
                }
                Kind::AvgLeg { dcp, dcn, out, .. } => ElemSlots::AvgLeg([
                    slot_opt(&mat, rw(*dcp), Some(b)),
                    slot_opt(&mat, rw(*dcn), Some(b)),
                    slot_opt(&mat, rw(*out), Some(b)),
                    slot_opt(&mat, Some(b), rw(*out)),
                    slot_opt(&mat, Some(b), rw(*dcp)),
                    slot_opt(&mat, Some(b), rw(*dcn)),
                    mat.find_slot(b, b).unwrap_or(usize::MAX),
                ]),
                Kind::Pmsm(m) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat3(sl)
                }
                Kind::Im(m) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat3(sl)
                }
                Kind::Mosfet(m) => {
                    let mut sl = [[usize::MAX; 4]; 4];
                    for k in 0..4 {
                        for j in 0..4 {
                            sl[k][j] = slot_opt(&mat, rw(m.nodes[k]), rw(m.nodes[j]));
                        }
                    }
                    ElemSlots::Mat4(sl)
                }
                Kind::Bjt(bj) => {
                    let mut sl = [[usize::MAX; 3]; 3];
                    for k in 0..3 {
                        for j in 0..3 {
                            sl[k][j] = slot_opt(&mat, rw(bj.int_nodes[k]), rw(bj.int_nodes[j]));
                        }
                    }
                    ElemSlots::Bjt3(sl)
                }
                Kind::OpAmp(_)
                | Kind::Comparator(_)
                | Kind::Schmitt(_)
                | Kind::Gate(_)
                | Kind::Dff(_)
                | Kind::DLatch(_)
                | Kind::Clock(_)
                | Kind::Pattern(_)
                | Kind::Adc(_)
                | Kind::Dac(_) => {
                    has_generic = true;
                    ElemSlots::Generic
                }
            }
        })
        .collect();

    (mat, a_lin, diag_slots, elem_slots, has_generic)
}

#[inline]
pub(super) fn add_cond_slots(vals: &mut [f64], sl: [usize; 4], g: f64) {
    if g == 0.0 {
        return;
    }
    if sl[0] != usize::MAX {
        vals[sl[0]] += g;
    }
    if sl[1] != usize::MAX {
        vals[sl[1]] += g;
    }
    if sl[2] != usize::MAX {
        vals[sl[2]] -= g;
    }
    if sl[3] != usize::MAX {
        vals[sl[3]] -= g;
    }
}

#[inline]
pub(super) fn inj_z(z: &mut [f64], n: Node, i: f64) {
    if n != 0 {
        z[n - 1] += i;
    }
}

/// Stamps one element's dynamic matrix entries directly into pre-resolved raw value slots `vals`
/// and right-hand side `z` (static incidence entries are already copied from `a_lin`).
#[inline]
pub(super) fn stamp_elem_fast(
    e: &Elem,
    slots: ElemSlots,
    vals: &mut [f64],
    z: &mut [f64],
    mode: Mode,
    t: f64,
    nn: usize,
    dc_scale: f64,
    ptc: bool,
) {
    let b = nn - 1 + e.br;
    let dc_src = matches!(mode, Mode::Dc) || ptc;
    let cf_opt = match mode {
        Mode::Dc => None,
        Mode::Tran { cf, .. } => Some(cf),
    };
    match slots {
        ElemSlots::StaticOnly => match &e.kind {
            Kind::V(s) => {
                let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
                z[b] += val;
            }
            Kind::I(s) => {
                let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
                inj_z(z, s.p, val);
                inj_z(z, s.n, -val);
            }
            Kind::PiezoPort(mp) => {
                if matches!(mode, Mode::Tran { .. }) {
                    let i_em = mp.ratio * mp.v_bar;
                    inj_z(z, mp.p, -i_em);
                    inj_z(z, mp.n, i_em);
                }
            }
            _ => {}
        },
        ElemSlots::Cond(sl) => match &e.kind {
            Kind::R { r, .. } => add_cond_slots(vals, sl, 1.0 / r.max(R_MIN)),
            Kind::C { a, b: q, c, esr, v0, vm, i0, .. } => {
                if let Mode::Tran { cf, .. } = mode {
                    let gc = cf.a0 * c;
                    let denom = 1.0 + gc * esr;
                    add_cond_slots(vals, sl, gc / denom);
                    let k = (c * (cf.a1 * v0 + cf.a2 * vm) + cf.b1 * i0) / denom;
                    inj_z(z, *a, -k);
                    inj_z(z, *q, k);
                }
            }
            Kind::Diode { a, k, is, nvt, vd, id } => {
                let g = is / nvt * (vd / nvt).min(80.0).exp() + GMIN;
                let ieq = id - g * vd;
                add_cond_slots(vals, sl, g);
                inj_z(z, *a, -ieq);
                inj_z(z, *k, ieq);
            }
            Kind::Sw(s) => {
                let mut g_tot = 0.0;
                if s.has_tr() {
                    match s.spec.kind {
                        SwitchKind::Igbt => {
                            if s.tr_on {
                                let g = 1.0 / s.r_ce;
                                g_tot += g;
                                inj_z(z, s.d, g * s.v_ce0);
                                inj_z(z, s.s, -g * s.v_ce0);
                            } else {
                                g_tot += s.spec.g_off;
                            }
                        }
                        _ => g_tot += if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off },
                    }
                }
                if s.spec.diode.is_some() {
                    if s.d_on {
                        let g = 1.0 / s.rd;
                        g_tot += g;
                        inj_z(z, s.s, g * s.vf);
                        inj_z(z, s.d, -g * s.vf);
                    } else {
                        g_tot += s.spec.g_off;
                    }
                }
                add_cond_slots(vals, sl, g_tot);
            }
            Kind::Pv(c) => {
                let g = (-c.g_op).max(GMIN);
                let ieq = c.i_op - c.g_op * c.v0;
                add_cond_slots(vals, sl, g);
                inj_z(z, c.p, ieq);
                inj_z(z, c.n, -ieq);
            }
            Kind::Shockley(s) => {
                let (g, ieq) = s.companion_stamp();
                add_cond_slots(vals, sl, g);
                inj_z(z, s.a, -ieq);
                inj_z(z, s.k, ieq);
            }
            Kind::LossSum { g_sw, .. } => {
                if matches!(mode, Mode::Tran { .. }) && *g_sw > 0.0 {
                    add_cond_slots(vals, sl, *g_sw);
                }
            }
            Kind::ConvHeat(ch) => {
                if matches!(mode, Mode::Tran { .. }) && ch.g_loss > 0.0 {
                    add_cond_slots(vals, sl, ch.g_loss);
                }
            }
            _ => {}
        },
        ElemSlots::BranchDiag(slot) => match &e.kind {
            Kind::Dcm(m) => match mode {
                Mode::Dc => {
                    if slot != usize::MAX {
                        vals[slot] -= m.ra.max(R_MIN);
                    }
                    z[b] += m.k * m.mech.omega;
                }
                Mode::Tran { h, cf } => {
                    if slot != usize::MAX {
                        vals[slot] -= m.ra.max(R_MIN) + cf.a0 * m.la;
                    }
                    let w = m.mech.predict(t - h, h);
                    z[b] += m.k * w + m.la * (cf.a1 * m.i + cf.a2 * m.i_m) + cf.b1 * m.vl;
                }
            },
            Kind::Batt(bt) => {
                let (r, emf) = bt.thevenin(match mode {
                    Mode::Dc => None,
                    Mode::Tran { h, .. } => Some(h),
                });
                if slot != usize::MAX {
                    vals[slot] -= r.max(R_MIN);
                }
                z[b] += emf;
            }
            Kind::P2dCell(c) => {
                let (r, emf) = c.thevenin();
                if slot != usize::MAX {
                    vals[slot] -= r.max(R_MIN);
                }
                z[b] += emf;
            }
            Kind::FuelCell(fc) => {
                let (r, emf) = fc.thevenin();
                if slot != usize::MAX {
                    vals[slot] -= r.max(R_MIN);
                }
                z[b] += emf;
            }
            Kind::Tec(m) => {
                if slot != usize::MAX {
                    vals[slot] -= m.r.max(R_MIN);
                }
                z[b] += m.emf();
            }
            Kind::MagPort { r_th, v_th, r_dc, .. } => {
                let (r_eff, v_eff) = if dc_src { (r_dc.max(R_MIN), 0.0) } else { (r_th.max(R_MIN), *v_th) };
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += v_eff;
            }
            Kind::SatInd(s) => {
                let (r_eff, rhs) = s.branch_stamp(cf_opt);
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += rhs;
            }
            Kind::Solenoid(s) => {
                let (r_eff, rhs) = s.branch_stamp(cf_opt);
                if slot != usize::MAX {
                    vals[slot] -= r_eff;
                }
                z[b] += rhs;
            }
            _ => {}
        },
        ElemSlots::IndBlock(sl) => {
            if let Kind::Ind(l) = &e.kind {
                match mode {
                    Mode::Dc => {
                        for w in 0..l.nw {
                            let s = sl[w][w];
                            if s != usize::MAX {
                                vals[s] -= l.r[w].max(R_MIN);
                            }
                        }
                    }
                    Mode::Tran { cf, .. } => {
                        for w in 0..l.nw {
                            let mut rhs = cf.b1 * l.vl0[w];
                            for j in 0..l.nw {
                                let rr = if j == w { l.r[w].max(R_MIN) } else { 0.0 };
                                let s = sl[w][j];
                                if s != usize::MAX {
                                    vals[s] -= rr + cf.a0 * l.l[w][j];
                                }
                                rhs += l.l[w][j] * (cf.a1 * l.i0[j] + cf.a2 * l.im[j]);
                            }
                            z[b + w] += rhs;
                        }
                    }
                }
            }
        }
        ElemSlots::AvgLeg(sl) => {
            if let Kind::AvgLeg { duty, r_on, .. } = &e.kind {
                let d1 = 1.0 - *duty;
                if sl[0] != usize::MAX {
                    vals[sl[0]] -= *duty;
                }
                if sl[1] != usize::MAX {
                    vals[sl[1]] -= d1;
                }
                if sl[2] != usize::MAX {
                    vals[sl[2]] += 1.0;
                }
                if sl[3] != usize::MAX {
                    vals[sl[3]] += 1.0;
                }
                if sl[4] != usize::MAX {
                    vals[sl[4]] -= *duty;
                }
                if sl[5] != usize::MAX {
                    vals[sl[5]] -= d1;
                }
                if *r_on > 0.0 && sl[6] != usize::MAX {
                    vals[sl[6]] -= *r_on;
                }
            }
        }
        ElemSlots::Mat3(sl) => {
            if let Mode::Tran { .. } = mode {
                let (nodes, y, ieq) = match &e.kind {
                    Kind::Pmsm(m) => (m.nodes, m.y, m.ieq),
                    Kind::Im(m) => (m.nodes, m.y, m.ieq),
                    _ => return,
                };
                let y3m = y3(y);
                let ie = crate::circuit::machines::clarke_inv(ieq);
                for k in 0..3 {
                    inj_z(z, nodes[k], -ie[k]);
                    for j in 0..3 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y3m[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Mat4(sl) => {
            if let Kind::Mosfet(m) = &e.kind {
                let (y, rhs) = m.companion_stamp(cf_opt);
                for k in 0..4 {
                    inj_z(z, m.nodes[k], rhs[k]);
                    for j in 0..4 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Bjt3(sl) => {
            if let Kind::Bjt(bj) = &e.kind {
                let (y, rhs) = bj.companion_stamp_intrinsic(cf_opt);
                for k in 0..3 {
                    inj_z(z, bj.int_nodes[k], rhs[k]);
                    for j in 0..3 {
                        let s = sl[k][j];
                        if s != usize::MAX {
                            vals[s] += y[k][j];
                        }
                    }
                }
            }
        }
        ElemSlots::Generic => {}
    }
}

// ----------------------------------------------------------------------------------- element stamps

pub(super) fn stamp_elem(e: &Elem, st: &mut St, mode: Mode, t: f64, nn: usize, x: &[f64], dc_scale: f64, ptc: bool) {
    let b = nn - 1 + e.br;
    let rw = St::row;
    let dc_src = matches!(mode, Mode::Dc) || ptc;
    let cf_opt = match mode {
        Mode::Dc => None,
        Mode::Tran { cf, .. } => Some(cf),
    };
    let vol = |nd: Node| if nd == 0 { 0.0 } else { x.get(nd - 1).copied().unwrap_or(0.0) };
    match &e.kind {
        Kind::R { a, b: q, r, .. } => st.cond(*a, *q, 1.0 / r.max(R_MIN)),
        Kind::C { a, b: q, c, esr, v0, vm, i0, .. } => {
            if let Mode::Tran { cf, .. } = mode {
                // Series C + ESR: i = (g_c·v + i_hist) / (1 + g_c·ESR)
                let gc = cf.a0 * c;
                let denom = 1.0 + gc * esr;
                st.cond(*a, *q, gc / denom);
                let k = (c * (cf.a1 * v0 + cf.a2 * vm) + cf.b1 * i0) / denom;
                st.inj(*a, -k);
                st.inj(*q, k);
            }
        }
        Kind::Ind(l) => {
            if l.r_core > 0.0 {
                st.cond(l.p[0], l.n[0], 1.0 / l.r_core);
            }
            for w in 0..l.nw {
                let row = b + w;
                st.m(rw(l.p[w]), Some(row), 1.0);
                st.m(rw(l.n[w]), Some(row), -1.0);
                st.m(Some(row), rw(l.p[w]), 1.0);
                st.m(Some(row), rw(l.n[w]), -1.0);
                match mode {
                    Mode::Dc => st.m(Some(row), Some(row), -l.r[w].max(R_MIN)),
                    Mode::Tran { cf, .. } => {
                        // v = R i + L (a0 i + a1 i0 + a2 im) + b1 vl0
                        let mut rhs = cf.b1 * l.vl0[w];
                        for j in 0..l.nw {
                            let rr = if j == w { l.r[w].max(R_MIN) } else { 0.0 };
                            st.m(Some(row), Some(b + j), -(rr + cf.a0 * l.l[w][j]));
                            rhs += l.l[w][j] * (cf.a1 * l.i0[j] + cf.a2 * l.im[j]);
                        }
                        st.rhs(row, rhs);
                    }
                }
            }
        }
        Kind::V(s) => {
            let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
            st.m(rw(s.p), Some(b), 1.0);
            st.m(rw(s.n), Some(b), -1.0);
            st.m(Some(b), rw(s.p), 1.0);
            st.m(Some(b), rw(s.n), -1.0);
            st.rhs(b, val);
        }
        Kind::I(s) => {
            let val = if dc_src { s.wave.dc_value() * dc_scale } else { s.last };
            st.inj(s.p, val);
            st.inj(s.n, -val);
        }
        Kind::Vcvs { p, n, cp, cn, mu } => {
            st.m(rw(*p), Some(b), 1.0);
            st.m(rw(*n), Some(b), -1.0);
            st.m(Some(b), rw(*p), 1.0);
            st.m(Some(b), rw(*n), -1.0);
            st.m(Some(b), rw(*cp), -mu);
            st.m(Some(b), rw(*cn), *mu);
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            // current gm·(vcp − vcn) delivered out of p
            st.m(rw(*p), rw(*cp), -gm);
            st.m(rw(*p), rw(*cn), *gm);
            st.m(rw(*n), rw(*cp), *gm);
            st.m(rw(*n), rw(*cn), -gm);
        }
        Kind::Ccvs { p, n, sp, sn, rm } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b + 1), 1.0);
            st.m(rw(*n), Some(b + 1), -1.0);
            st.m(Some(b + 1), rw(*p), 1.0);
            st.m(Some(b + 1), rw(*n), -1.0);
            st.m(Some(b + 1), Some(b), -rm);
        }
        Kind::Cccs { p, n, sp, sn, beta } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b), -beta);
            st.m(rw(*n), Some(b), *beta);
        }
        Kind::Xfmr { p1, n1, p2, n2, ratio } => {
            st.m(rw(*p1), Some(b), 1.0);
            st.m(rw(*n1), Some(b), -1.0);
            st.m(rw(*p2), Some(b), -ratio);
            st.m(rw(*n2), Some(b), *ratio);
            st.m(Some(b), rw(*p1), 1.0);
            st.m(Some(b), rw(*n1), -1.0);
            st.m(Some(b), rw(*p2), -ratio);
            st.m(Some(b), rw(*n2), *ratio);
        }
        Kind::Diode { a, k, is, nvt, vd, id } => {
            let g = is / nvt * (vd / nvt).min(80.0).exp() + GMIN;
            let ieq = id - g * vd;
            st.cond(*a, *k, g);
            st.inj(*a, -ieq);
            st.inj(*k, ieq);
        }
        Kind::Sw(s) => {
            if s.has_tr() {
                match s.spec.kind {
                    SwitchKind::Igbt => {
                        if s.tr_on {
                            let g = 1.0 / s.r_ce;
                            st.cond(s.d, s.s, g);
                            st.inj(s.d, g * s.v_ce0);
                            st.inj(s.s, -g * s.v_ce0);
                        } else {
                            st.cond(s.d, s.s, s.spec.g_off);
                        }
                    }
                    _ => st.cond(s.d, s.s, if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off }),
                }
            }
            if s.spec.diode.is_some() {
                // anode = source, cathode = drain
                if s.d_on {
                    let g = 1.0 / s.rd;
                    st.cond(s.d, s.s, g);
                    st.inj(s.s, g * s.vf);
                    st.inj(s.d, -g * s.vf);
                } else {
                    st.cond(s.d, s.s, s.spec.g_off);
                }
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, r_on, .. } => {
            st.m(rw(*dcp), Some(b), -duty);
            st.m(rw(*dcn), Some(b), -(1.0 - duty));
            st.m(rw(*out), Some(b), 1.0);
            st.m(Some(b), rw(*out), 1.0);
            st.m(Some(b), rw(*dcp), -duty);
            st.m(Some(b), rw(*dcn), -(1.0 - duty));
            if *r_on > 0.0 {
                st.m(Some(b), Some(b), -r_on);
            }
        }
        Kind::Dcm(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
            match mode {
                Mode::Dc => {
                    st.m(Some(b), Some(b), -m.ra.max(R_MIN));
                    st.rhs(b, m.k * m.mech.omega);
                }
                Mode::Tran { h, cf } => {
                    st.m(Some(b), Some(b), -(m.ra.max(R_MIN) + cf.a0 * m.la));
                    let w = m.mech.predict(t - h, h);
                    st.rhs(b, m.k * w + m.la * (cf.a1 * m.i + cf.a2 * m.i_m) + cf.b1 * m.vl);
                }
            }
        }
        Kind::Ammeter(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
        }
        Kind::Batt(bt) => {
            let (r, emf) = bt.thevenin(match mode {
                Mode::Dc => None,
                Mode::Tran { h, .. } => Some(h),
            });
            st.m(rw(bt.p), Some(b), 1.0);
            st.m(rw(bt.n), Some(b), -1.0);
            st.m(Some(b), rw(bt.p), 1.0);
            st.m(Some(b), rw(bt.n), -1.0);
            st.m(Some(b), Some(b), -r.max(R_MIN));
            st.rhs(b, emf);
        }
        Kind::P2dCell(c) => {
            let (r, emf) = c.thevenin();
            st.m(rw(c.p), Some(b), 1.0);
            st.m(rw(c.n), Some(b), -1.0);
            st.m(Some(b), rw(c.p), 1.0);
            st.m(Some(b), rw(c.n), -1.0);
            st.m(Some(b), Some(b), -r.max(R_MIN));
            st.rhs(b, emf);
        }
        Kind::FuelCell(fc) => {
            let (r, emf) = fc.thevenin();
            st.m(rw(fc.p), Some(b), 1.0);
            st.m(rw(fc.n), Some(b), -1.0);
            st.m(Some(b), rw(fc.p), 1.0);
            st.m(Some(b), rw(fc.n), -1.0);
            st.m(Some(b), Some(b), -r.max(R_MIN));
            st.rhs(b, emf);
        }
        Kind::Tec(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
            st.m(Some(b), Some(b), -m.r.max(R_MIN));
            st.rhs(b, m.emf());
        }
        Kind::Pv(c) => {
            // I(V) ≈ i_op + g_op·(V − v0) delivered into p (g_op = dI/dV < 0)
            let g = (-c.g_op).max(GMIN);
            let ieq = c.i_op - c.g_op * c.v0;
            st.cond(c.p, c.n, g);
            st.inj(c.p, ieq);
            st.inj(c.n, -ieq);
        }
        Kind::Pmsm(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Im(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Mosfet(m) => m.stamp(st, cf_opt),
        Kind::Bjt(bj) => bj.stamp(st, cf_opt),
        Kind::Shockley(s) => s.stamp(st),
        Kind::OpAmp(o) => o.stamp(st, b, cf_opt),
        Kind::Comparator(c) => c.stamp(st, vol(c.vdd), vol(c.vss), cf_opt),
        Kind::Schmitt(s) => s.stamp(st, vol(s.vdd), vol(s.vss), cf_opt),
        Kind::Gate(g) => g.stamp(st, vol(g.vdd), vol(g.vss), cf_opt),
        Kind::Dff(d) => d.stamp(st, vol(d.vdd), vol(d.vss), cf_opt),
        Kind::DLatch(l) => l.stamp(st, vol(l.vdd), vol(l.vss), cf_opt),
        Kind::Clock(c) => {
            if dc_src && dc_scale != 1.0 {
                let mut c_scaled = c.clone();
                c_scaled.v_lo *= dc_scale;
                c_scaled.v_hi *= dc_scale;
                c_scaled.stamp(st, t, true);
            } else {
                c.stamp(st, t, dc_src);
            }
        }
        Kind::Pattern(p) => {
            if dc_src && dc_scale != 1.0 {
                let mut p_scaled = p.clone();
                p_scaled.v_lo *= dc_scale;
                p_scaled.v_hi *= dc_scale;
                p_scaled.stamp(st, t, true);
            } else {
                p.stamp(st, t, dc_src);
            }
        }
        Kind::Adc(a) => a.stamp(st, cf_opt),
        Kind::Dac(d) => {
            if dc_src && dc_scale != 1.0 {
                let mut d_scaled = d.clone();
                d_scaled.v_target *= dc_scale;
                d_scaled.stamp(st, true);
            } else {
                d.stamp(st, dc_src);
            }
        }
        Kind::SatInd(s) => s.stamp(st, b, cf_opt),
        Kind::Solenoid(s) => s.stamp(st, b, cf_opt),
        Kind::MagPort { p, n, r_th, v_th, r_dc, .. } => {
            st.m(rw(*p), Some(b), 1.0);
            st.m(rw(*n), Some(b), -1.0);
            st.m(Some(b), rw(*p), 1.0);
            st.m(Some(b), rw(*n), -1.0);
            let (r_eff, v_eff) = if dc_src { (r_dc.max(R_MIN), 0.0) } else { (r_th.max(R_MIN), *v_th) };
            st.m(Some(b), Some(b), -r_eff);
            st.rhs(b, v_eff);
        }
        Kind::LossSum { dcp, dcn, g_sw, .. } => {
            if matches!(mode, Mode::Tran { .. }) && *g_sw > 0.0 {
                st.cond(*dcp, *dcn, *g_sw);
            }
        }
        Kind::ConvHeat(ch) => {
            if matches!(mode, Mode::Tran { .. }) && ch.g_loss > 0.0 {
                st.cond(ch.dcp, ch.dcn, ch.g_loss);
            }
        }
        Kind::PiezoPort(mp) => {
            if matches!(mode, Mode::Tran { .. }) {
                let i_em = mp.ratio * mp.v_bar;
                st.inj(mp.p, -i_em);
                st.inj(mp.n, i_em);
            }
        }
        Kind::Voltmeter(_) | Kind::Zprobe { .. } => {}
    }
}

/// Three-terminal Norton equivalent: current into the machine at terminal k = Σ Y3[k][j] v_j + i_eq[k].
pub(super) fn stamp_norton(st: &mut St, nodes: [Node; 3], y: [[f64; 2]; 2], ieq: [f64; 2]) {
    let y3m = y3(y);
    let ie = crate::circuit::machines::clarke_inv(ieq);
    for k in 0..3 {
        for j in 0..3 {
            st.m(St::row(nodes[k]), St::row(nodes[j]), y3m[k][j]);
        }
        st.inj(nodes[k], -ie[k]);
    }
}

// ----------------------------------------------------------------------------------- outputs

/// Emits (label, unit, value) of an element's channels from its committed state.
pub fn emit(e: &Elem, x: &[f64], nn: usize, t: f64, f: &mut dyn FnMut(&str, &str, f64)) {
    let vol = |n: Node| if n == 0 { 0.0 } else { x.get(n - 1).copied().unwrap_or(0.0) };
    let br = nn - 1 + e.br;
    let cur = |k: usize| x.get(br + k).copied().unwrap_or(0.0);
    match &e.kind {
        Kind::R { a, b, r, heat, .. } => {
            let v = vol(*a) - vol(*b);
            f("voltage", "V", v);
            f("current", "A", v / r.max(R_MIN));
            f("power", "W", v * v / r.max(R_MIN));
            if let Some(h) = heat {
                f("resistance", "Ω", *r);
                f("temperature", "°C", h.t);
                f("heat energy", "J", h.e);
                if let Some(hy) = &h.hyst {
                    f("contacts closed", "-", if hy.closed { 1.0 } else { 0.0 });
                    f("switching operations", "-", hy.ops as f64);
                }
            }
        }
        Kind::C { a, b, c, esr, i, heat, .. } => {
            let v = vol(*a) - vol(*b);
            if crate::circuit::piezo::emit(&e.tag, *c, v, *i, f) {
                return;
            }
            let vc = v - *esr * *i;
            f("voltage", "V", v);
            f("current", "A", *i);
            f("energy", "J", 0.5 * c * vc * vc);
            if *esr > 0.0 {
                f("ESR loss", "W", *esr * *i * *i);
            }
            if let Some(h) = heat {
                f("temperature", "°C", h.t);
                f("heat energy", "J", h.e);
            }
        }
        Kind::Ind(l) => {
            f("current", "A", cur(0));
            let v1 = vol(l.p[0]) - vol(l.n[0]);
            f("voltage", "V", v1);
            if l.nw > 1 {
                f("current 2", "A", cur(1));
                f("voltage 2", "V", vol(l.p[1]) - vol(l.n[1]));
            }
            let (i1, i2) = (cur(0), if l.nw > 1 { cur(1) } else { 0.0 });
            f("energy", "J", 0.5 * (l.l[0][0] * i1 * i1 + 2.0 * l.l[0][1] * i1 * i2 + l.l[1][1] * i2 * i2));
            let p_core = if l.r_core > 0.0 { v1 * v1 / l.r_core } else { 0.0 };
            if l.r_core > 0.0 {
                f("core loss", "W", p_core);
            }
            if let Some(h) = &l.heat {
                f("winding resistance", "Ω", l.r[0]);
                f("winding temperature", "°C", h.t);
                let p_cu = l.r[0] * i1 * i1 + if l.nw > 1 { l.r[1] * i2 * i2 } else { 0.0 };
                f("winding loss", "W", p_cu);
                if l.r_core > 0.0 {
                    f("total loss", "W", h.p);
                }
            }
        }
        Kind::V(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", -cur(0));
            f("power delivered", "W", -cur(0) * (vol(s.p) - vol(s.n)));
            f("energy delivered", "J", s.e_del);
        }
        Kind::I(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", s.wave.eval(t));
            f("power delivered", "W", s.wave.eval(t) * (vol(s.p) - vol(s.n)));
            f("energy delivered", "J", s.e_del);
        }
        Kind::Vcvs { p, n, .. } | Kind::Ccvs { p, n, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", -cur(if matches!(e.kind, Kind::Ccvs { .. }) { 1 } else { 0 }));
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", gm * (vol(*cp) - vol(*cn)));
        }
        Kind::Cccs { p, n, beta, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", beta * cur(0));
        }
        Kind::Xfmr { p1, n1, p2, n2, .. } => {
            f("primary voltage", "V", vol(*p1) - vol(*n1));
            f("secondary voltage", "V", vol(*p2) - vol(*n2));
            f("primary current", "A", cur(0));
        }
        Kind::Diode { a, k, id, .. } => {
            f("voltage", "V", vol(*a) - vol(*k));
            f("current", "A", *id);
        }
        Kind::Sw(s) => {
            if s.spec.kind == SwitchKind::Diode {
                // a diode is wired with d = cathode, s = anode: report anode -> cathode like the Shockley diode
                f("voltage", "V", -s.v_ds);
                f("current", "A", s.i_d - s.i_tr);
            } else {
                f("voltage Vds", "V", s.v_ds);
                f("current", "A", s.i_tr - s.i_d);
            }
            if s.spec.kind != SwitchKind::Ideal {
                f("junction temperature", "°C", s.tj);
                let tt = t.max(1e-12);
                let sw = s.e_on + s.e_off + s.e_rr;
                if !e.detail {
                    f("total loss (average)", "W", (sw + s.e_cond) / tt);
                    return;
                }
                f("conduction loss", "W", s.p_cond);
                f("switching loss (average)", "W", sw / tt);
                f("total loss (average)", "W", (sw + s.e_cond) / tt);
                f("turn-on energy", "J", s.e_on);
                f("turn-off energy", "J", s.e_off);
                f("recovery energy", "J", s.e_rr);
                f("conduction energy", "J", s.e_cond);
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            f("duty", "-", *duty);
            f("output voltage", "V", vol(*out) - vol(*dcn));
            f("output current", "A", -cur(0));
            f("DC link voltage", "V", vol(*dcp) - vol(*dcn));
        }
        Kind::Pmsm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("id", "A", m.idq[0]);
            f("iq", "A", m.idq[1]);
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.idq[0].hypot(m.idq[1]));
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(lr) = e.pmsm_lut.as_deref() {
                f("flux linkage psi_d", "Wb", m.psi[0]);
                f("flux linkage psi_q", "Wb", m.psi[1]);
                f("stator core loss", "W", lr.p_stator_core);
                f("rotor loss", "W", lr.p_rotor);
                f("winding AC loss", "W", lr.p_winding_ac);
                f("total loss", "W", m.p_cu + lr.p_winding_ac + lr.p_stator_core + lr.p_rotor);
            }
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
            let v_star = (m.vabc[0] + m.vabc[1] + m.vabc[2]) / 3.0;
            f("phase voltage a", "V", m.vabc[0] - v_star);
            f("phase voltage b", "V", m.vabc[1] - v_star);
            f("phase voltage c", "V", m.vabc[2] - v_star);
        }
        Kind::Im(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.iab[0].hypot(m.iab[1]));
            f("rotor flux", "Wb", m.psi_r());
            f("stator flux", "Wb", m.x[0].hypot(m.x[1]));
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
        }
        Kind::Batt(b) => {
            f("terminal voltage", "V", b.v);
            f("current (discharge +)", "A", b.i);
            f("power (discharge +)", "W", b.v * b.i);
            f("state of charge", "%", 100.0 * b.soc);
            f("open-circuit voltage", "V", b.ocv_pack());
            for (k, rc) in b.rc.iter().enumerate() {
                f(if k == 0 { "RC 1 voltage" } else { "RC 2 voltage" }, "V", rc.v);
            }
            f("heat generation", "W", b.p_heat);
            f("heat energy", "J", b.e_heat);
            f("charge delivered", "A·h", b.ah / 3600.0);
            f("energy delivered", "W·h", b.e_out / 3600.0);
            if let Some(h) = &b.heat {
                f("temperature", "°C", h.t);
                f("series resistance R0", "Ω", b.r0);
            }
        }
        Kind::P2dCell(c) => {
            f("voltage", "V", c.v);
            f("cell voltage", "V", c.v_cell);
            f("current", "A", c.i);
            f("current density", "A/m^2", c.i / c.area.max(1e-9));
            f("power", "W", c.v * c.i);
            f("state of charge", "%", 100.0 * c.soc);
            f("SOC", "-", c.soc);
            f("open-circuit voltage", "V", c.ocv);
            f("overpotential", "V", c.ocv - c.v_cell);
            f("internal impedance", "Ω", c.r_eff);
            f("heat generation", "W/m^2", c.p_heat / c.area.max(1e-9));
            f("total heat", "W", c.p_heat);
            f("irreversible heat", "W", c.p_heat_irrev);
            f("reversible heat", "W", c.p_heat_rev);
            f("cell temperature", "K", c.temp_k);
            f("charge transferred", "Ah", c.ah);
            f("electrical energy", "J", c.e_elec_j);
            f("thermal energy", "J", c.e_heat_j);
            f("chemical energy", "J", c.e_chem_j);
        }
        Kind::FuelCell(fc) => {
            f("stack voltage", "V", fc.v);
            f("cell voltage", "V", fc.v_cell);
            f("current", "A", fc.i);
            f("current density", "A/m^2", fc.i / fc.solver.cfg.active_area_m2.max(1e-9));
            f("stack power", "W", fc.p_elec);
            f("Nernst voltage", "V", fc.e_nernst);
            f("anode pressure", "Pa", fc.solver.cfg.p_anode_pa);
            f("cathode pressure", "Pa", fc.solver.cfg.p_cathode_pa);
            f("H2 flow", "kg/s", fc.mdot_h2);
            f("O2 flow", "kg/s", fc.mdot_o2);
            f("H2O flow", "kg/s", fc.mdot_h2o);
            f("H2 consumed", "kg", fc.m_h2_tot_kg);
            f("heat generation", "W", fc.p_heat);
            f("stack temperature", "K", fc.solver.cfg.temp_k);
            f("stack efficiency", "-", fc.eff_stack);
            f("electrical energy", "J", fc.e_elec_j);
            f("thermal energy", "J", fc.e_heat_j);
            f("fuel HHV energy", "J", fc.e_fuel_hhv_j);
            f("fuel LHV energy", "J", fc.e_fuel_lhv_j);
        }
        Kind::Pv(c) => {
            f("voltage", "V", c.v);
            f("current", "A", c.i);
            f("power", "W", c.v * c.i);
            f("irradiance", "W/m²", c.g);
            f("energy", "W·h", c.e / 3600.0);
            f("cell temperature", "°C", c.temp());
        }
        Kind::Tec(m) => {
            f("voltage", "V", m.v);
            f("current", "A", m.i);
            f("electrical power", "W", m.v * m.i);
            f("cooling power Q_c", "W", m.q_c);
            f("heat rejected Q_h", "W", m.q_h);
            let pe = m.v * m.i;
            // COP only while the module is driven: an electrical power below 1e-3 of the heat flows is
            // the leakage of a switched-off module, where Q_c / P is meaningless (it would reach 1e8)
            let driven = pe > 1e-12 && pe > 1e-3 * (m.q_c.abs() + m.q_h.abs());
            f("COP", "-", if driven { m.q_c / pe } else { 0.0 });
            f("generated power", "W", (-pe).max(0.0));
            f("generator efficiency", "-", if pe < -1e-12 && m.q_h < 0.0 { pe / m.q_h } else { 0.0 });
            f("hot side temperature", "K", m.t_h);
            f("cold side temperature", "K", m.t_c);
            f("temperature difference", "K", m.t_h - m.t_c);
            f("Seebeck voltage", "V", m.emf());
            f("electrical energy", "J", m.e_el);
        }
        Kind::Dcm(m) if m.linear => {
            f("velocity", "m/s", m.mech.omega);
            f("displacement", "m", m.mech.theta);
            f("volume velocity", "m³/s", m.sd * m.mech.omega);
            f("force", "N", m.te);
            f("Bl", "T·m", m.k);
            f("current", "A", m.i);
            f("voltage", "V", m.v);
            f("back EMF", "V", m.k * m.mech.omega);
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            if m.rad_m > 0.0 {
                f("radiated power", "W", m.p_rad);
            }
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("coil temperature", "°C", h.t);
                f("coil resistance", "Ω", m.ra);
            }
        }
        Kind::Dcm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("armature current", "A", m.i);
            f("armature voltage", "V", m.v);
            f("back EMF", "V", m.k * m.mech.omega);
            f("electrical power", "W", m.p_el);
            f("electrical energy", "J", m.e_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.ra);
            }
        }
        Kind::Voltmeter(m) => {
            f("voltage", "V", m.val);
            f("RMS (running)", "V", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "V", m.acc / t.max(1e-12));
        }
        Kind::Ammeter(m) => {
            f("current", "A", m.val);
            f("RMS (running)", "A", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "A", m.acc / t.max(1e-12));
            f("power (V·I to ground)", "W", m.pw);
            f("average power", "W", m.e / t.max(1e-12));
            f("energy", "J", m.e);
        }
        Kind::Zprobe { .. } => {}
        Kind::LossSum { .. } => {
            f("conduction loss (average)", "W", 0.0);
            f("switching loss (average)", "W", 0.0);
            f("total loss (average)", "W", 0.0);
            f("peak junction temperature", "°C", 0.0);
        }
        Kind::Mosfet(m) => {
            let (vd, vg, vs, vb) = (vol(m.nodes[0]), vol(m.nodes[1]), vol(m.nodes[2]), vol(m.nodes[3]));
            if m.params.is_pmos {
                f("Vsd", "V", vs - vd);
                f("Vsg", "V", vs - vg);
                f("Vbs", "V", vb - vs);
                f("Isd", "A", -m.eval.ids);
            } else {
                f("Vds", "V", vd - vs);
                f("Vgs", "V", vg - vs);
                f("Vbs", "V", vb - vs);
                f("Ids", "A", m.eval.ids);
            }
            f("gm", "S", m.eval.gm);
            f("gds", "S", m.eval.gds);
            f("power", "W", m.eval.p_diss);
            f("Tj", "°C", m.tj);
        }
        Kind::Bjt(bj) => {
            let (vc, vb, ve) = (vol(bj.nodes[0]), vol(bj.nodes[1]), vol(bj.nodes[2]));
            if bj.params.is_pnp {
                f("Vec", "V", ve - vc);
                f("Veb", "V", ve - vb);
            } else {
                f("Vce", "V", vc - ve);
                f("Vbe", "V", vb - ve);
            }
            f("Ic", "A", bj.i_term[0]);
            f("Ib", "A", bj.i_term[1]);
            f("Ie", "A", bj.i_term[2]);
            f("power", "W", bj.total_power());
            f("Tj", "°C", bj.tj);
        }
        Kind::Shockley(s) => {
            f("voltage", "V", vol(s.a) - vol(s.k));
            f("current", "A", s.i_tot);
            f("power", "W", s.p_cond);
            f("energy", "J", s.e_cond);
            if s.heat.is_some() {
                f("Tj", "°C", s.tj);
            }
        }
        Kind::OpAmp(o) => {
            f("vout", "V", vol(o.out));
            f("vid", "V", vol(o.inp) - vol(o.inm));
            f("iout", "A", o.i_out);
            f("power", "W", o.p_diss);
            if let Some(h) = &o.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Comparator(c) => {
            f("vout", "V", vol(c.out));
            f("vid", "V", vol(c.inp) - vol(c.inm));
            f("state", "-", if c.high { 1.0 } else { 0.0 });
            f("iout", "A", c.i_out);
        }
        Kind::Schmitt(s) => {
            f("vin", "V", vol(s.in_pin));
            f("vout", "V", vol(s.out));
            f("state", "-", if s.target_high() { 1.0 } else { 0.0 });
        }
        Kind::Gate(g) => {
            f("vout", "V", vol(g.out));
            f("logic_out", "-", if g.logic_out { 1.0 } else { 0.0 });
            f("i_vdd", "A", g.i_vdd);
            f("power", "W", g.p_gate);
            if let Some(h) = &g.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Dff(d) => {
            f("q", "V", vol(d.q));
            f("qn", "V", vol(d.qn));
            f("logic_q", "-", if d.logic_q { 1.0 } else { 0.0 });
            f("violations", "-", d.violations as f64);
            f("power", "W", d.p_diss);
            if let Some(h) = &d.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::DLatch(l) => {
            f("q", "V", vol(l.q));
            f("qn", "V", vol(l.qn));
            f("logic_q", "-", if l.logic_q { 1.0 } else { 0.0 });
            f("power", "W", l.p_diss);
            if let Some(h) = &l.heat {
                f("Tj", "°C", h.t);
            }
        }
        Kind::Clock(c) => {
            let v = vol(c.out) - vol(c.vss);
            f("voltage", "V", v);
            f("logic", "-", if c.logic(t) { 1.0 } else { 0.0 });
            f("current", "A", (c.eval(t) - v) / c.rout.max(R_MIN));
        }
        Kind::Pattern(p) => {
            let vs = vol(p.vss);
            for b in 0..p.width.min(8) {
                let lbl = match b {
                    0 => "b0",
                    1 => "b1",
                    2 => "b2",
                    3 => "b3",
                    4 => "b4",
                    5 => "b5",
                    6 => "b6",
                    _ => "b7",
                };
                f(lbl, "V", vol(p.pins[b]) - vs);
            }
            f("bus", "-", p.eval_bus(t) as f64);
        }
        Kind::Adc(a) => {
            let vn = vol(a.vref_n);
            f("code", "-", a.code as f64);
            f("word", "-", a.sig_out);
            f("v_in", "V", vol(a.in_pin) - vn);
            for b in 0..(a.bits as usize).min(12) {
                let lbl = match b {
                    0 => "b0",
                    1 => "b1",
                    2 => "b2",
                    3 => "b3",
                    4 => "b4",
                    5 => "b5",
                    6 => "b6",
                    7 => "b7",
                    8 => "b8",
                    9 => "b9",
                    10 => "b10",
                    _ => "b11",
                };
                f(lbl, "V", vol(a.bit_pins[b]) - vn);
            }
        }
        Kind::Dac(d) => {
            f("vout", "V", vol(d.out) - vol(d.vref_n));
            f("code", "-", d.code as f64);
            f("iout", "A", d.i_out);
        }
        Kind::SatInd(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", cur(0));
            f("flux linkage", "Wb", s.psi_op);
            f("inductance L_diff", "H", s.ld_op);
            f("core loss", "W", s.p_core);
            f("copper loss", "W", s.p_cu);
            if let Some(h) = &s.heat {
                f("temperature", "°C", h.t);
                f("winding resistance", "Ω", s.r);
            }
        }
        Kind::Solenoid(s) => {
            let v = vol(s.p) - vol(s.n);
            let i = cur(0);
            f("voltage", "V", v);
            f("current", "A", i);
            f("flux linkage", "Wb", s.eval.psi);
            f("force", "N", s.eval.f_em);
            f("position", "m", s.mech.theta);
            f("velocity", "m/s", s.mech.omega);
            f("copper loss", "W", s.p_cu);
            f("power", "W", v * i);
            if let Some(h) = &s.heat {
                f("temperature", "°C", h.t);
                f("coil resistance", "Ω", s.r);
            }
        }
        Kind::MagPort { p, n, .. } => {
            let v = vol(*p) - vol(*n);
            let i = cur(0);
            f("voltage", "V", v);
            f("current", "A", i);
            f("power", "W", v * i);
        }
        Kind::ConvHeat(ch) => {
            f("conduction loss", "W", ch.p_cond);
            f("switching loss", "W", ch.p_sw);
            f("total loss", "W", ch.p_cond + ch.p_sw);
            f("temperature", "°C", ch.heat.t);
        }
        Kind::PiezoPort(mp) => {
            let v_el = vol(mp.p) - vol(mp.n);
            f("stroke", "µm", mp.x * 1e6);
            f("velocity", "mm/s", mp.v * 1e3);
            f("elastic force", "N", mp.k * mp.x);
            f("piezo force", "N", mp.total_force(v_el));
        }
    }
}

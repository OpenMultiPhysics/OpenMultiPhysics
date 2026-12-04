//! Linear (small-signal) acoustic network solver in the frequency domain.
//!
//! Intended for pipe networks such as exhaust and intake systems, mufflers
//! and resonators. Only plane waves are modelled (valid below the cut-on
//! frequency of the first higher-order mode of every duct).
//!
//! # Method
//!
//! The network is a set of nodes with acoustic pressure `p` [Pa] and elements
//! that exchange volume velocity `Q` [m^3/s] with the nodes. The complex
//! nodal admittance matrix `Y` is assembled per frequency and the linear
//! system `Y p = q` is solved with a dense complex LU factorisation with
//! partial pivoting.
//!
//! * **Ducts** are piecewise-uniform. Each uniform segment has the plane-wave
//!   transfer matrix `[p; Q]_in = T [p; Q]_out` with
//!   `T = [[cos kL, j Zc sin kL], [j sin kL / Zc, cos kL]]` and
//!   `Zc = rho c / A`. Segment matrices are multiplied from node `a` to node
//!   `b` (area jumps are implicit: `p` and `Q` are continuous) and the total
//!   `[A B; C D]` (determinant 1) is converted to the two-interface admittance form
//!   `Q_a = (D/B) p_a - (1/B) p_b`, `Q_b = -(1/B) p_a + (A/B) p_b`, with both
//!   volume velocities positive into the duct.
//! * **Viscothermal losses** use the Kirchhoff low-reduced-frequency
//!   attenuation `alpha = (1/(r c)) sqrt(nu w / 2) (1 + (gamma-1)/sqrt(Pr))`
//!   and a complex wavenumber `k = w/c - j alpha`.
//! * **Volumes** are lumped compliances `Y = j w V / (rho c^2)`.
//! * **Necks** are lumped series impedances `Z = r + j w rho l_eff / A`.
//! * **Terminations** are admittances to `p = 0`: pressure release, anechoic
//!   (`rho c / A`), unflanged / flanged open-end radiation (low-frequency
//!   Levine-Schwinger expansions), closed (nothing) or a user impedance.
//! * **Sources** inject a volume velocity into a node, either ideal or with
//!   an internal anechoic impedance `rho c / A` (plane-wave source of a
//!   transmission-loss rig).
//!
//! # Conventions
//!
//! Harmonic time dependence `e^{+j w t}`; a travelling wave is
//! `e^{j(w t - k x)}`, so a positive imaginary part of the impedance of a mass
//! (inertance) and a negative imaginary part of `k` give attenuation.
//! All amplitudes are peak values; SPL uses `p_rms = |p| / sqrt(2)` re 20 uPa.
//!
//! Transmission loss is `10 log10(W_inc / W_trans)` where `W_inc = |q|^2 rho c
//! / (8 A)` is the power of the incident wave of a matched plane-wave source
//! and `W_trans` is the power absorbed by the anechoic terminations.
//!
//! # References
//!
//! M. L. Munjal, *Acoustics of Ducts and Mufflers*, 2nd ed., Wiley, 2014.
//! H. Levine and J. Schwinger, "On the radiation of sound from an unflanged
//! circular pipe", Phys. Rev. 73, 1948.

use num_complex::Complex64;

/// Mean-state gas properties of an element.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    pub rho: f64,
    pub c: f64,
    /// Kinematic viscosity [m^2/s].
    pub nu: f64,
    pub gamma: f64,
    pub pr: f64,
}

#[derive(Clone, Debug)]
pub enum TermKind {
    PressureRelease,
    Unflanged,
    Flanged,
    Anechoic,
    Closed,
    Impedance(Complex64),
}

#[derive(Clone, Debug)]
pub enum AcElem {
    /// Duct between nodes a and b: piecewise-uniform segments in order from a to b: (area m^2, length m).
    Duct {
        comp: String,
        a: usize,
        b: usize,
        segs: Vec<(f64, f64)>,
        m: Medium,
        losses: bool,
    },
    /// Lumped compliance (0D volume, plenum, cylinder, resonator cavity) at a node: Y = jwV/(rho c^2).
    Volume {
        comp: String,
        node: usize,
        v: f64,
        m: Medium,
    },
    /// Lumped inertance + resistance (orifice, valve, short neck) between node a and node b
    /// (b = None: to p = 0): Z = r + jw rho l_eff / area.
    Neck {
        comp: String,
        a: usize,
        b: Option<usize>,
        area: f64,
        l_eff: f64,
        r: f64,
        m: Medium,
    },
    /// Termination of an open end at node: radiation / anechoic impedance to p = 0;
    /// `area` = area of the duct it terminates.
    Term {
        comp: String,
        node: usize,
        kind: TermKind,
        area: f64,
        m: Medium,
    },
    /// Volume-velocity source q [m^3/s amplitude] into node; anechoic = internal impedance
    /// rho c / area in parallel (plane-wave source, TL rig), else ideal.
    Source {
        comp: String,
        node: usize,
        q: f64,
        area: f64,
        m: Medium,
        anechoic: bool,
    },
}

/// Far-field microphone: sound radiated by the open end `term` (index into `AcNet::elems`, must be
/// a `Term`) at distance r; `half_space` doubles the pressure (reflecting ground / baffle).
#[derive(Clone, Debug)]
pub struct Mic {
    pub comp: String,
    pub term: usize,
    pub r: f64,
    pub half_space: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AcNet {
    pub n_nodes: usize,
    pub elems: Vec<AcElem>,
    pub mics: Vec<Mic>,
}

/// One output spectrum: (component name, channel name, unit, values per frequency).
pub type Spec = (String, String, String, Vec<f64>);

type C = Complex64;

const J: C = Complex64::new(0.0, 1.0);
const ONE: C = Complex64::new(1.0, 0.0);
const ZERO: C = Complex64::new(0.0, 0.0);
/// Reference pressure for SPL [Pa].
const P_REF: f64 = 20.0e-6;
/// Minimum duct segment length [m].
const L_MIN: f64 = 1.0e-9;
/// Admittance given to nodes with nothing attached [S].
const FLOAT_Y: f64 = 1.0e-15;
/// Minimum lumped impedance magnitude [Pa s/m^3].
const Z_MIN: f64 = 1.0e-3;
/// Lowest frequency evaluated [Hz].
const F_MIN: f64 = 1.0e-3;

/// One output sample: (component, channel, unit, value).
type Entry = (String, &'static str, &'static str, f64);

fn spl(p_amp: f64) -> f64 {
    20.0 * (p_amp.max(1.0e-30) / std::f64::consts::SQRT_2 / P_REF).log10()
}

fn push(out: &mut Vec<Entry>, comp: &str, name: &'static str, unit: &'static str, v: f64) {
    let v = if v.is_finite() { v } else { 0.0 };
    out.push((comp.to_string(), name, unit, v));
}

fn inv_floor(z: C) -> C {
    let z = if z.norm() < Z_MIN { C::new(Z_MIN, 0.0) } else { z };
    ONE / z
}

/// Admittance of an open end to p = 0.
fn term_admittance(kind: &TermKind, area: f64, m: &Medium, w: f64) -> C {
    let z0 = m.rho * m.c / area;
    let ka = w / m.c * (area / std::f64::consts::PI).sqrt();
    match kind {
        TermKind::PressureRelease => C::new(1.0e9 * area / (m.rho * m.c), 0.0),
        TermKind::Closed => ZERO,
        TermKind::Anechoic => C::new(1.0 / z0, 0.0),
        TermKind::Unflanged => {
            inv_floor(z0 * C::new(0.25 * ka * ka, 0.6133 * ka))
        }
        TermKind::Flanged => {
            inv_floor(z0 * C::new(0.5 * ka * ka, 0.8216 * ka))
        }
        TermKind::Impedance(z) => inv_floor(*z),
    }
}

fn mat_mul(a: [C; 4], b: [C; 4]) -> [C; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// Total plane-wave transfer matrix `[A, B, C, D]` of a duct, `[p; Q]_a = T [p; Q]_b`.
fn duct_abcd(segs: &[(f64, f64)], m: &Medium, losses: bool, w: f64) -> [C; 4] {
    let mut t = [ONE, ZERO, ZERO, ONE];
    for &(area, len) in segs {
        let l = len.max(L_MIN);
        let k = if losses {
            let r = (area / std::f64::consts::PI).sqrt();
            let alpha = (1.0 / (r * m.c))
                * (m.nu * w / 2.0).sqrt()
                * (1.0 + (m.gamma - 1.0) / m.pr.sqrt());
            // Kirchhoff viscothermal boundary layer (e^{jωt}, wave e^{−jkx}): k = ω/c + α(1 − j), the attenuation α
            // and the same dispersion (phase speed below c) of the Zwikker–Kosten wide-tube limit
            C::new(w / m.c + alpha, -alpha)
        } else {
            C::new(w / m.c, 0.0)
        };
        let zc = (m.rho * w) / (k * area);
        let kl = k * l;
        let (cs, sn) = (kl.cos(), kl.sin());
        t = mat_mul(t, [cs, J * zc * sn, J * sn / zc, cs]);
    }
    t
}

fn stamp(y: &mut [C], n: usize, i: usize, j: usize, v: C) {
    y[i * n + j] += v;
}

/// Adds admittance `ya` between nodes `a` and `b` (`None` = ground).
fn stamp_branch(y: &mut [C], n: usize, a: usize, b: Option<usize>, ya: C) {
    stamp(y, n, a, a, ya);
    if let Some(b) = b {
        stamp(y, n, b, b, ya);
        stamp(y, n, a, b, -ya);
        stamp(y, n, b, a, -ya);
    }
}

/// Dense complex Gaussian elimination with partial pivoting; solution is left in `b`.
fn lu_solve(a: &mut [C], b: &mut [C], n: usize) -> Result<(), String> {
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].norm();
        for i in (k + 1)..n {
            let v = a[i * n + k].norm();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if !(best > 1.0e-300) {
            return Err(format!("singular acoustic admittance matrix (node {k})"));
        }
        if piv != k {
            for j in 0..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let d = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / d;
            if f == ZERO {
                continue;
            }
            for j in (k + 1)..n {
                let akj = a[k * n + j];
                a[i * n + j] -= f * akj;
            }
            a[i * n + k] = ZERO;
            let bk = b[k];
            b[i] -= f * bk;
        }
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * b[j];
        }
        b[i] = s / a[i * n + i];
    }
    Ok(())
}

fn check_medium(comp: &str, m: &Medium) -> Result<(), String> {
    let ok = m.rho > 0.0
        && m.c > 0.0
        && m.nu >= 0.0
        && m.gamma > 0.0
        && m.pr > 0.0
        && m.rho.is_finite()
        && m.c.is_finite()
        && m.nu.is_finite()
        && m.gamma.is_finite()
        && m.pr.is_finite();
    if ok {
        Ok(())
    } else {
        Err(format!("{comp}: invalid medium properties"))
    }
}

fn check_area(comp: &str, area: f64) -> Result<(), String> {
    if area > 0.0 && area.is_finite() {
        Ok(())
    } else {
        Err(format!("{comp}: area must be positive and finite"))
    }
}

fn check_node(comp: &str, node: usize, n: usize) -> Result<(), String> {
    if node < n {
        Ok(())
    } else {
        Err(format!("{comp}: node {node} out of range (n_nodes = {n})"))
    }
}

fn validate(net: &AcNet) -> Result<(), String> {
    let n = net.n_nodes;
    for e in &net.elems {
        match e {
            AcElem::Duct { comp, a, b, segs, m, .. } => {
                check_node(comp, *a, n)?;
                check_node(comp, *b, n)?;
                check_medium(comp, m)?;
                if segs.is_empty() {
                    return Err(format!("{comp}: duct has no segments"));
                }
                for &(area, len) in segs {
                    check_area(comp, area)?;
                    if !(len >= 0.0 && len.is_finite()) {
                        return Err(format!("{comp}: invalid segment length"));
                    }
                }
            }
            AcElem::Volume { comp, node, v, m } => {
                check_node(comp, *node, n)?;
                check_medium(comp, m)?;
                if !(*v >= 0.0 && v.is_finite()) {
                    return Err(format!("{comp}: invalid volume"));
                }
            }
            AcElem::Neck { comp, a, b, area, l_eff, r, m } => {
                check_node(comp, *a, n)?;
                if let Some(b) = b {
                    check_node(comp, *b, n)?;
                }
                check_medium(comp, m)?;
                check_area(comp, *area)?;
                if !(*l_eff >= 0.0 && l_eff.is_finite() && *r >= 0.0 && r.is_finite()) {
                    return Err(format!("{comp}: invalid neck length or resistance"));
                }
            }
            AcElem::Term { comp, node, area, m, .. } => {
                check_node(comp, *node, n)?;
                check_medium(comp, m)?;
                check_area(comp, *area)?;
            }
            AcElem::Source { comp, node, q, area, m, .. } => {
                check_node(comp, *node, n)?;
                check_medium(comp, m)?;
                check_area(comp, *area)?;
                if !q.is_finite() {
                    return Err(format!("{comp}: non-finite source strength"));
                }
            }
        }
    }
    for mic in &net.mics {
        match net.elems.get(mic.term) {
            Some(AcElem::Term { .. }) => {}
            _ => {
                return Err(format!("{}: microphone term index is not a Term element", mic.comp));
            }
        }
        if !(mic.r > 0.0 && mic.r.is_finite()) {
            return Err(format!("{}: microphone distance must be positive", mic.comp));
        }
    }
    Ok(())
}

/// Index of the single anechoic source, if the net is a TL rig.
fn tl_source(net: &AcNet) -> Option<usize> {
    let has_anechoic_term = net
        .elems
        .iter()
        .any(|e| matches!(e, AcElem::Term { kind: TermKind::Anechoic, .. }));
    if !has_anechoic_term {
        return None;
    }
    let mut found = None;
    for (i, e) in net.elems.iter().enumerate() {
        if let AcElem::Source { anechoic: true, .. } = e {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// Assembles and solves one frequency; returns node pressures.
fn solve_freq(net: &AcNet, w: f64) -> Result<Vec<C>, String> {
    let n = net.n_nodes;
    let mut y = vec![ZERO; n * n];
    let mut rhs = vec![ZERO; n];
    let mut touched = vec![false; n];

    for e in &net.elems {
        match e {
            AcElem::Duct { a, b, segs, m, losses, .. } => {
                let t = duct_abcd(segs, m, *losses, w);
                let mut bb = t[1];
                if bb.norm() < 1.0e-300 {
                    bb = C::new(1.0e-300, 0.0);
                }
                let (aa, dd) = (t[0], t[3]);
                stamp(&mut y, n, *a, *a, dd / bb);
                stamp(&mut y, n, *a, *b, -ONE / bb);
                stamp(&mut y, n, *b, *a, -ONE / bb);
                stamp(&mut y, n, *b, *b, aa / bb);
                touched[*a] = true;
                touched[*b] = true;
            }
            AcElem::Volume { node, v, m, .. } => {
                stamp(&mut y, n, *node, *node, J * (w * v / (m.rho * m.c * m.c)));
                touched[*node] = true;
            }
            AcElem::Neck { a, b, area, l_eff, r, m, .. } => {
                let z = C::new(*r, w * m.rho * l_eff / area);
                if Some(*a) != *b {
                    stamp_branch(&mut y, n, *a, *b, inv_floor(z));
                }
                touched[*a] = true;
                if let Some(b) = b {
                    touched[*b] = true;
                }
            }
            AcElem::Term { node, kind, area, m, .. } => {
                if !matches!(kind, TermKind::Closed) {
                    stamp(&mut y, n, *node, *node, term_admittance(kind, *area, m, w));
                    touched[*node] = true;
                }
            }
            AcElem::Source { node, q, area, m, anechoic, .. } => {
                rhs[*node] += *q;
                if *anechoic {
                    stamp(&mut y, n, *node, *node, C::new(area / (m.rho * m.c), 0.0));
                }
                touched[*node] = true;
            }
        }
    }
    for (i, t) in touched.iter().enumerate() {
        if !t {
            y[i * n + i] += FLOAT_Y;
        }
    }
    lu_solve(&mut y, &mut rhs, n)
        .map_err(|e| format!("{e} at f = {:.6} Hz", w / (2.0 * std::f64::consts::PI)))?;
    Ok(rhs)
}

/// Computes all output samples for one frequency. The set/order of entries is independent of `w`.
fn outputs(net: &AcNet, p: &[C], w: f64, tl_src: Option<usize>) -> Vec<Entry> {
    let mut out: Vec<Entry> = Vec::new();
    for (idx, e) in net.elems.iter().enumerate() {
        match e {
            AcElem::Duct { comp, a, b, segs, m, losses } => {
                let t = duct_abcd(segs, m, *losses, w);
                let mut bb = t[1];
                if bb.norm() < 1.0e-300 {
                    bb = C::new(1.0e-300, 0.0);
                }
                let (pa, pb) = (p[*a], p[*b]);
                let q_out = (pa - t[0] * pb) / bb;
                push(&mut out, comp, "pressure a amplitude", "Pa", pa.norm());
                push(&mut out, comp, "pressure b amplitude", "Pa", pb.norm());
                push(&mut out, comp, "SPL a", "dB", spl(pa.norm()));
                push(&mut out, comp, "SPL b", "dB", spl(pb.norm()));
                push(&mut out, comp, "volume velocity b amplitude", "m3/s", q_out.norm());
            }
            AcElem::Volume { comp, node, .. } => {
                let a = p[*node].norm();
                push(&mut out, comp, "pressure amplitude", "Pa", a);
                push(&mut out, comp, "SPL", "dB", spl(a));
            }
            AcElem::Neck { .. } => {}
            AcElem::Term { comp, node, kind, area, m } => {
                let pt = p[*node];
                let q = pt * term_admittance(kind, *area, m, w);
                let power = 0.5 * (pt * q.conj()).re;
                push(&mut out, comp, "pressure amplitude", "Pa", pt.norm());
                push(&mut out, comp, "radiated power", "W", power);
                push(&mut out, comp, "SPL", "dB", spl(pt.norm()));
            }
            AcElem::Source { comp, node, q, .. } => {
                // the imposed volume velocity, the pressure it drives at its node and the acoustic power it delivers
                let ps = p[*node];
                push(&mut out, comp, "volume velocity amplitude", "m3/s", q.abs());
                push(&mut out, comp, "pressure amplitude", "Pa", ps.norm());
                push(&mut out, comp, "SPL", "dB", spl(ps.norm()));
                push(&mut out, comp, "acoustic power delivered", "W", 0.5 * (ps * *q).re);
                if *q != 0.0 {
                    let z = p[*node] / *q;
                    push(&mut out, comp, "input impedance |Z|", "Pa s/m3", z.norm());
                    push(&mut out, comp, "input impedance phase", "deg", z.arg().to_degrees());
                    if tl_src == Some(idx) {
                        let (area, m) = match e {
                            AcElem::Source { area, m, .. } => (*area, *m),
                            _ => unreachable!(),
                        };
                        let w_inc = q * q * m.rho * m.c / (8.0 * area);
                        let mut w_tr = 0.0;
                        for t in &net.elems {
                            if let AcElem::Term { node, kind: TermKind::Anechoic, area, m, .. } = t
                            {
                                w_tr += p[*node].norm_sqr() * area / (2.0 * m.rho * m.c);
                            }
                        }
                        let tl = 10.0 * (w_inc.max(1.0e-300) / w_tr.max(1.0e-300)).log10();
                        push(&mut out, comp, "transmission loss", "dB", tl);
                    }
                }
            }
        }
    }
    for mic in &net.mics {
        if let Some(AcElem::Term { node, kind, area, m, .. }) = net.elems.get(mic.term) {
            let q = p[*node] * term_admittance(kind, *area, m, w);
            let mut amp = w * m.rho * q.norm() / (4.0 * std::f64::consts::PI * mic.r);
            if mic.half_space {
                amp *= 2.0;
            }
            push(&mut out, &mic.comp, "sound pressure amplitude", "Pa", amp);
            push(&mut out, &mic.comp, "SPL", "dB", spl(amp));
        }
    }
    out
}

/// Solves the network at every frequency and returns spectra.
pub fn solve(net: &AcNet, freqs: &[f64]) -> Result<Vec<Spec>, String> {
    validate(net)?;
    let tl_src = tl_source(net);
    let mut specs: Vec<Spec> = Vec::new();
    for (fi, &f) in freqs.iter().enumerate() {
        if !f.is_finite() {
            return Err(format!("non-finite frequency at index {fi}"));
        }
        let w = 2.0 * std::f64::consts::PI * f.max(F_MIN);
        let p = solve_freq(net, w)?;
        let entries = outputs(net, &p, w, tl_src);
        if fi == 0 {
            specs = entries
                .iter()
                .map(|(c, n, u, _)| {
                    (c.clone(), n.to_string(), u.to_string(), Vec::with_capacity(freqs.len()))
                })
                .collect();
        }
        for (spec, entry) in specs.iter_mut().zip(entries.iter()) {
            spec.3.push(entry.3);
        }
    }
    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn air() -> Medium {
        Medium { rho: 1.2, c: 343.0, nu: 1.5e-5, gamma: 1.4, pr: 0.71 }
    }

    fn get<'a>(specs: &'a [Spec], comp: &str, ch: &str) -> &'a Vec<f64> {
        &specs
            .iter()
            .find(|s| s.0 == comp && s.1 == ch)
            .unwrap_or_else(|| panic!("missing {comp}/{ch}"))
            .3
    }

    fn src(node: usize, area: f64, anechoic: bool) -> AcElem {
        AcElem::Source { comp: "src".into(), node, q: 1.0e-3, area, m: air(), anechoic }
    }

    fn term(node: usize, area: f64, kind: TermKind) -> AcElem {
        AcElem::Term { comp: "term".into(), node, kind, area, m: air() }
    }

    fn duct(a: usize, b: usize, segs: Vec<(f64, f64)>, losses: bool, name: &str) -> AcElem {
        AcElem::Duct { comp: name.into(), a, b, segs, m: air(), losses }
    }

    #[test]
    fn straight_duct_has_zero_tl() {
        let a = 1.0e-3;
        let net = AcNet {
            n_nodes: 2,
            elems: vec![
                src(0, a, true),
                duct(0, 1, vec![(a, 0.7)], false, "pipe"),
                term(1, a, TermKind::Anechoic),
            ],
            mics: vec![],
        };
        let f: Vec<f64> = (1..40).map(|i| 25.0 * i as f64).collect();
        let s = solve(&net, &f).unwrap();
        for tl in get(&s, "src", "transmission loss") {
            assert!(tl.abs() < 1.0e-6, "tl = {tl}");
        }
    }

    #[test]
    fn expansion_chamber_matches_analytic_tl() {
        let a = 1.0e-3;
        let m = 9.0;
        let l = 0.3;
        let net = AcNet {
            n_nodes: 4,
            elems: vec![
                src(0, a, true),
                duct(0, 1, vec![(a, 0.1)], false, "in"),
                duct(1, 2, vec![(m * a, l)], false, "chamber"),
                duct(2, 3, vec![(a, 0.1)], false, "out"),
                term(3, a, TermKind::Anechoic),
            ],
            mics: vec![],
        };
        let f = [40.0, 90.0, 150.0, 333.0, 500.0, 777.0, 1000.0];
        let s = solve(&net, &f).unwrap();
        let tl = get(&s, "src", "transmission loss");
        for (i, &fi) in f.iter().enumerate() {
            let k = 2.0 * std::f64::consts::PI * fi / 343.0;
            let r = m - 1.0 / m;
            let exact = 10.0 * (1.0 + 0.25 * r * r * (k * l).sin().powi(2)).log10();
            assert!((tl[i] - exact).abs() < 0.01, "f = {fi}: {} vs {exact}", tl[i]);
        }
    }

    #[test]
    fn closed_closed_duct_resonates_at_half_wavelength() {
        let a = 1.0e-3;
        let l = 1.0;
        let net = AcNet {
            n_nodes: 2,
            elems: vec![
                src(0, a, false),
                duct(0, 1, vec![(a, l)], true, "tube"),
                term(1, a, TermKind::Closed),
            ],
            mics: vec![],
        };
        let f: Vec<f64> = (40..800).map(|i| 0.5 * i as f64).collect();
        let s = solve(&net, &f).unwrap();
        let p = get(&s, "tube", "pressure b amplitude");
        let (imax, _) = p
            .iter()
            .enumerate()
            .fold((0, 0.0), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        let f0 = 343.0 / (2.0 * l);
        assert!((f[imax] - f0).abs() < 3.0, "peak at {} Hz, expected {f0}", f[imax]);
    }

    #[test]
    fn helmholtz_resonator_tl_peak() {
        let a = 1.0e-3;
        let (sn, l_eff, v) = (2.0e-4, 0.05, 1.0e-3);
        let net = AcNet {
            n_nodes: 4,
            elems: vec![
                src(0, a, true),
                duct(0, 1, vec![(a, 0.2)], false, "up"),
                duct(1, 2, vec![(a, 0.2)], false, "down"),
                term(2, a, TermKind::Anechoic),
                AcElem::Neck {
                    comp: "neck".into(),
                    a: 1,
                    b: Some(3),
                    area: sn,
                    l_eff,
                    r: 0.0,
                    m: air(),
                },
                AcElem::Volume { comp: "cavity".into(), node: 3, v, m: air() },
            ],
            mics: vec![],
        };
        let f: Vec<f64> = (40..800).map(|i| 0.5 * i as f64).collect();
        let s = solve(&net, &f).unwrap();
        let tl = get(&s, "src", "transmission loss");
        let (imax, _) = tl
            .iter()
            .enumerate()
            .fold((0, f64::MIN), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        let f0 = 343.0 / (2.0 * std::f64::consts::PI) * (sn / (v * l_eff)).sqrt();
        assert!((f[imax] - f0).abs() < 3.0, "peak at {} Hz, expected {f0}", f[imax]);
    }
}

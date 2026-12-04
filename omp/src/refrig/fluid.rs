//! Refrigerant properties: real-fluid equations of state of Cantera's pure fluids (`liquidvapor.yaml`,
//! PureFluidPhase / tpx: HFC-134a, carbon dioxide, water, methane) tabulated once per fluid and process.
//!
//! The table has rows of constant pressure (uniform in ln p). Every row holds the saturated liquid and
//! vapor states and two single-phase segments: compressed liquid from T_min up to the saturated liquid
//! enthalpy h_l(p) and superheated vapor from h_v(p) up to T_max (nodes clustered towards the dome). Above
//! the critical pressure the row is split at the critical enthalpy instead (liquid-like and gas-like
//! segments), so the dome closes continuously at the critical point. A state (p, h) is found by
//! interpolating between the two rows that bracket p at the same position ξ within the segment; in the
//! two-phase dome T = T_sat(p) and v, s follow the lever rule. The inverse functions (h of p and T,
//! h of p and s, p_sat of T) solve the same interpolant, so they are consistent with it.
//!
//! Enthalpy and entropy use the usual refrigeration reference states (IIR: h = 200 kJ/kg and
//! s = 1 kJ/(kg·K) for saturated liquid at 0 °C; water: 0 for saturated liquid at the triple point;
//! methane: 0 for saturated liquid at the normal boiling point).

use crate::gas::cantera::{self, Gas};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Reference state of h and s.
#[derive(Clone, Copy, Debug)]
enum RefState {
    /// h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C
    Iir,
    /// h = 0, s = 0 for saturated liquid at this temperature [K]
    ZeroAt(f64),
    /// h = 0, s = 0 for saturated liquid at 1 atm
    Nbp,
}

struct Spec {
    label: &'static str,
    phase: &'static str,
    t_min: f64,
    t_max: f64,
    p_max: f64,
    reference: RefState,
}

const SPECS: &[Spec] = &[
    Spec { label: "R-134a (HFC-134a)", phase: "HFC-134a", t_min: 200.0, t_max: 450.0, p_max: 9e6, reference: RefState::Iir },
    Spec { label: "R-744 (carbon dioxide)", phase: "carbon-dioxide", t_min: 218.0, t_max: 500.0, p_max: 18e6, reference: RefState::Iir },
    Spec { label: "R-718 (water)", phase: "water", t_min: 275.0, t_max: 800.0, p_max: 4e6, reference: RefState::ZeroAt(273.16) },
    Spec { label: "R-50 (methane)", phase: "methane", t_min: 95.0, t_max: 450.0, p_max: 12e6, reference: RefState::Nbp },
    Spec { label: "R-728 (nitrogen)", phase: "nitrogen", t_min: 66.0, t_max: 400.0, p_max: 8e6, reference: RefState::Nbp },
    Spec { label: "R-732 (oxygen)", phase: "oxygen", t_min: 58.0, t_max: 400.0, p_max: 1e7, reference: RefState::Nbp },
    Spec { label: "R-702 (hydrogen)", phase: "hydrogen", t_min: 15.0, t_max: 300.0, p_max: 4e6, reference: RefState::Nbp },
];

/// Refrigerants available (attribute choices).
pub const FLUIDS: &[&str] = &["R-134a (HFC-134a)", "R-744 (carbon dioxide)", "R-718 (water)", "R-50 (methane)", "R-728 (nitrogen)", "R-732 (oxygen)", "R-702 (hydrogen)"];

/// Cantera mechanism file with the pure fluids.
pub const FILE: &str = "liquidvapor.yaml";

/// Fraction of the critical pressure above which a table row is built as supercritical (no dome: the
/// liquid and vapor states of the row coincide at the critical state). Cantera's saturation setters
/// (and the fallback bisection on T_sat) lose accuracy or fail within about 0.1 % of the critical
/// pressure, where the dome is also negligibly narrow; the dome of the interpolated rows closes
/// continuously at the first such row.
pub const NEAR_CRIT: f64 = 0.999;
const NROWS: usize = 120;
const NL: usize = 32;
const NV: usize = 48;

/// Node values of a segment: temperature [K], specific volume [m³/kg], entropy [J/(kg·K)].
type Node = [f64; 3];

#[derive(Clone, Debug)]
struct Row {
    tsat: f64,
    hl: f64,
    hv: f64,
    vl: f64,
    vv: f64,
    sl: f64,
    sv: f64,
    hmin: f64,
    hmax: f64,
    liq: Vec<Node>,
    vap: Vec<Node>,
}

/// Saturation properties at a pressure (at and above the critical pressure: the critical point).
#[derive(Clone, Copy, Debug)]
pub struct Sat {
    pub t: f64,
    pub hl: f64,
    pub hv: f64,
    pub vl: f64,
    pub vv: f64,
    pub sl: f64,
    pub sv: f64,
}

/// State at (p, h).
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub p: f64,
    pub h: f64,
    pub t: f64,
    /// specific volume [m³/kg]
    pub v: f64,
    pub s: f64,
    /// vapor fraction (h − h_l)/(h_v − h_l), not clamped: < 0 subcooled liquid, > 1 superheated vapor
    /// (supercritical: −1 below the critical enthalpy, 2 above)
    pub x: f64,
    /// saturation temperature at p (the critical temperature above it)
    pub tsat: f64,
    pub sub: bool,
}

impl State {
    pub fn rho(&self) -> f64 {
        1.0 / self.v
    }
    /// Whether the state is inside the two-phase dome.
    pub fn two_phase(&self) -> bool {
        self.sub && self.x > 0.0 && self.x < 1.0
    }
    /// Vapor fraction clamped to [0, 1] (quality of the outlet channels).
    pub fn quality(&self) -> f64 {
        self.x.clamp(0.0, 1.0)
    }
}

/// Tabulated refrigerant.
pub struct Fluid {
    pub name: String,
    pub tc: f64,
    pub pc: f64,
    pub hc: f64,
    pub t_min: f64,
    pub t_max: f64,
    pub p_min: f64,
    pub p_max: f64,
    lp0: f64,
    dlp: f64,
    rows: Vec<Row>,
}

fn lerp(a: f64, b: f64, w: f64) -> f64 {
    a + (b - a) * w
}

/// Position of node k in a segment (liquid nodes cluster towards ξ = 1, vapor nodes towards ξ = 0).
fn xi_of(k: usize, n: usize, liquid: bool) -> f64 {
    let u = k as f64 / n as f64;
    if liquid {
        1.0 - (1.0 - u) * (1.0 - u)
    } else {
        u * u
    }
}

/// Value `idx` of a segment at ξ (linear between nodes, linear extrapolation beyond the ends).
fn seg(nodes: &[Node], liquid: bool, xi: f64, idx: usize) -> f64 {
    let n = nodes.len() - 1;
    let kf = if xi <= 0.0 {
        0.0
    } else if xi >= 1.0 {
        n as f64
    } else if liquid {
        n as f64 * (1.0 - (1.0 - xi).sqrt())
    } else {
        n as f64 * xi.sqrt()
    };
    let k = (kf.floor() as usize).min(n - 1);
    let (x0, x1) = (xi_of(k, n, liquid), xi_of(k + 1, n, liquid));
    let w = (xi - x0) / (x1 - x0).max(1e-300);
    lerp(nodes[k][idx], nodes[k + 1][idx], w)
}

/// Illinois (regula falsi) root of an increasing function on [a, b], bracket widened when needed.
pub(crate) fn root(f: &dyn Fn(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let (mut fa, mut fb) = (f(a), f(b));
    let mut k = 0;
    while fa > 0.0 && k < 30 {
        let w = b - a;
        b = a;
        fb = fa;
        a -= 2.0 * w.max(1e-6);
        fa = f(a);
        k += 1;
    }
    while fb < 0.0 && k < 60 {
        let w = b - a;
        a = b;
        fa = fb;
        b += 2.0 * w.max(1e-6);
        fb = f(b);
        k += 1;
    }
    if fa > 0.0 {
        return a;
    }
    if fb < 0.0 {
        return b;
    }
    let mut side = 0;
    let mut c = 0.5 * (a + b);
    for _ in 0..80 {
        c = if (fb - fa).abs() > 1e-300 { (a * fb - b * fa) / (fb - fa) } else { 0.5 * (a + b) };
        let fc = f(c);
        if fc.abs() < 1e-14 || (b - a).abs() < tol {
            break;
        }
        if fc < 0.0 {
            a = c;
            fa = fc;
            if side == -1 {
                fb *= 0.5;
            }
            side = -1;
        } else {
            b = c;
            fb = fc;
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        }
    }
    c
}

impl Fluid {
    fn build(spec: &Spec) -> Result<Fluid, String> {
        if !cantera::available() {
            return Err("refrigerant properties come from Cantera's pure fluids, but this build has no Cantera (scripts/build_cantera.sh)".into());
        }
        let g = Gas::new(FILE, spec.phase).map_err(|e| format!("{}: cannot load the pure fluid '{}' from {FILE}: {e}", spec.label, spec.phase))?;
        let (tc, pc, rhoc) = g.pure_crit()?;
        // reference-state offsets
        let r0 = match spec.reference {
            RefState::Iir => g.pure_state("TX", 273.15, 0.0)?,
            RefState::ZeroAt(t) => g.pure_state("TX", t, 0.0)?,
            RefState::Nbp => g.pure_state("PX", 101325.0, 0.0)?,
        };
        let (dh, ds) = match spec.reference {
            RefState::Iir => (200e3 - r0.h, 1000.0 - r0.s),
            _ => (-r0.h, -r0.s),
        };
        let st = |m: &str, a: f64, b: f64| -> Option<Node> { g.pure_state(m, a, b).ok().map(|s| [s.t, 1.0 / s.rho, s.s + ds]) };
        // (T, p): Cantera's TP setter, else (near the critical pressure, where it fails) bisection on the
        // density along the isotherm (p increases with the density on the liquid branch and above T_c)
        let h_tp = |t: f64, p: f64| -> Result<(f64, Node), String> {
            let s = match g.pure_state("TP", t, p) {
                Ok(s) => s,
                Err(e) => {
                    let (mut lo, mut hi) = if t >= tc {
                        (1e-4f64, 6.0 * rhoc)
                    } else {
                        let l = g.pure_state("TX", t, 0.0)?;
                        let v = g.pure_state("TX", t, 1.0)?;
                        if p > l.p { (l.rho, 6.0 * rhoc) } else { (1e-6, v.rho) }
                    };
                    let mut best = None;
                    for _ in 0..80 {
                        let m = (lo * hi).sqrt();
                        match g.pure_state("TD", t, m) {
                            Ok(st) => {
                                if st.p < p {
                                    lo = m;
                                } else {
                                    hi = m;
                                }
                                best = Some(st);
                            }
                            Err(_) => hi = m,
                        }
                        if hi / lo < 1.0 + 1e-11 {
                            break;
                        }
                    }
                    best.ok_or(e)?
                }
            };
            Ok((s.h + dh, [s.t, 1.0 / s.rho, s.s + ds]))
        };
        let crit = g.pure_state("TD", tc, rhoc)?;
        let (hc, sc, vc) = (crit.h + dh, crit.s + ds, 1.0 / rhoc);
        // lowest pressure: saturated at T_min + 2 K (a liquid segment exists on every row)
        let p_min = g.pure_state("TX", spec.t_min + 2.0, 0.0)?.p;
        let p_max = spec.p_max.max(1.2 * pc);
        let (lp0, lp1) = (p_min.ln(), p_max.ln());
        let dlp = (lp1 - lp0) / (NROWS - 1) as f64;
        let mut rows = Vec::with_capacity(NROWS);
        for i in 0..NROWS {
            let p = (lp0 + dlp * i as f64).exp();
            let sub = p < NEAR_CRIT * pc;
            // saturated state at p: Cantera's Psat setter, else (it may not converge close to the critical
            // point) bisection on the saturation temperature with the Tsat setter
            let sat_px = |x: f64| -> Result<crate::gas::cantera::PureState, String> {
                g.pure_state("PX", p, x).or_else(|e| {
                    let (mut lo, mut hi) = (spec.t_min, tc);
                    for _ in 0..100 {
                        let m = 0.5 * (lo + hi);
                        match g.pure_state("TX", m, x) {
                            Ok(s) if s.p < p => lo = m,
                            _ => hi = m,
                        }
                    }
                    g.pure_state("TX", 0.5 * (lo + hi), x).map_err(|_| format!("{}: saturation at {p:.0} Pa: {e}", spec.label))
                })
            };
            let (tsat, hl, hv, vl, vv, sl, sv) = if sub {
                let l = sat_px(0.0)?;
                let v = sat_px(1.0)?;
                (l.t, l.h + dh, v.h + dh, 1.0 / l.rho, 1.0 / v.rho, l.s + ds, v.s + ds)
            } else {
                (tc, hc, hc, vc, vc, sc, sc)
            };
            let (hmin, lo) = h_tp(spec.t_min, p).map_err(|e| format!("{}: liquid at {} K, {p:.0} Pa: {e}", spec.label, spec.t_min))?;
            let (hmax, hi) = h_tp(spec.t_max, p).map_err(|e| format!("{}: vapor at {} K, {p:.0} Pa: {e}", spec.label, spec.t_max))?;
            let hl_seg = if sub { hl } else { hc };
            let hv_seg = if sub { hv } else { hc };
            let mut liq: Vec<Option<Node>> = (0..=NL)
                .map(|k| {
                    if k == 0 {
                        return Some(lo);
                    }
                    if k == NL && sub {
                        return Some([tsat, vl, sl]);
                    }
                    let h = hmin + xi_of(k, NL, true) * (hl_seg - hmin);
                    st("HP", h - dh, p)
                })
                .collect();
            let mut vap: Vec<Option<Node>> = (0..=NV)
                .map(|k| {
                    if k == NV {
                        return Some(hi);
                    }
                    if k == 0 && sub {
                        return Some([tsat, vv, sv]);
                    }
                    let h = hv_seg + xi_of(k, NV, false) * (hmax - hv_seg);
                    st("HP", h - dh, p)
                })
                .collect();
            let fill = |v: &mut Vec<Option<Node>>| -> Vec<Node> {
                // nodes where Cantera failed: linear between valid neighbours (the ends always exist)
                let n = v.len();
                let mut out: Vec<Node> = vec![[0.0; 3]; n];
                let mut last = 0;
                for k in 0..n {
                    if let Some(x) = v[k] {
                        out[k] = x;
                        if k > last + 1 {
                            for j in last + 1..k {
                                let w = (j - last) as f64 / (k - last) as f64;
                                for q in 0..3 {
                                    out[j][q] = lerp(out[last][q], x[q], w);
                                }
                            }
                        }
                        last = k;
                    }
                }
                v.clear();
                out
            };
            let liq = fill(&mut liq);
            let vap = fill(&mut vap);
            rows.push(Row { tsat, hl: hl_seg, hv: hv_seg, vl, vv, sl, sv, hmin, hmax, liq, vap });
        }
        Ok(Fluid { name: spec.label.to_string(), tc, pc, hc, t_min: spec.t_min, t_max: spec.t_max, p_min, p_max, lp0, dlp, rows })
    }

    /// Bracketing rows of p (clamped to the table) and the weight of the upper one.
    fn locate(&self, p: f64) -> (usize, f64) {
        let x = ((p.max(1e-300).ln() - self.lp0) / self.dlp).clamp(0.0, (NROWS - 1) as f64 - 1e-9);
        let j = x.floor() as usize;
        (j, x - j as f64)
    }

    /// Saturation properties at p (the critical point at and above p_c).
    pub fn sat(&self, p: f64) -> Sat {
        let (j, w) = self.locate(p);
        let (a, b) = (&self.rows[j], &self.rows[j + 1]);
        Sat {
            t: 1.0 / lerp(1.0 / a.tsat, 1.0 / b.tsat, w),
            hl: lerp(a.hl, b.hl, w),
            hv: lerp(a.hv, b.hv, w),
            vl: lerp(a.vl, b.vl, w),
            vv: lerp(a.vv, b.vv, w),
            sl: lerp(a.sl, b.sl, w),
            sv: lerp(a.sv, b.sv, w),
        }
    }

    /// Saturation temperature at p.
    pub fn tsat(&self, p: f64) -> f64 {
        self.sat(p).t
    }

    /// Saturation pressure at T (p_c at and above T_c, p_min below the table).
    pub fn psat(&self, t: f64) -> f64 {
        if t >= self.tc {
            return self.pc;
        }
        let lp = root(&|lp: f64| self.tsat(lp.exp()) - t, self.lp0, self.pc.ln(), 1e-10);
        lp.exp().clamp(self.p_min, self.pc)
    }

    /// Value `idx` of a segment interpolated between the bracketing rows of p at ξ.
    fn seg_at(&self, j: usize, w: f64, liquid: bool, xi: f64, idx: usize) -> f64 {
        let (a, b) = (&self.rows[j], &self.rows[j + 1]);
        if liquid {
            lerp(seg(&a.liq, true, xi, idx), seg(&b.liq, true, xi, idx), w)
        } else {
            lerp(seg(&a.vap, false, xi, idx), seg(&b.vap, false, xi, idx), w)
        }
    }

    /// Enthalpy bounds of p: (h_min, h_l, h_v, h_max).
    fn bounds(&self, j: usize, w: f64) -> (f64, f64, f64, f64) {
        let (a, b) = (&self.rows[j], &self.rows[j + 1]);
        (lerp(a.hmin, b.hmin, w), lerp(a.hl, b.hl, w), lerp(a.hv, b.hv, w), lerp(a.hmax, b.hmax, w))
    }

    /// State at pressure p [Pa] and specific enthalpy h [J/kg].
    pub fn state(&self, p: f64, h: f64) -> State {
        let (j, w) = self.locate(p);
        let (hmin, hl, hv, hmax) = self.bounds(j, w);
        let sat = self.sat(p);
        let sub = p < self.pc;
        let dome = (hv - hl).max(1e-9);
        // the segments interpolate T_sat linearly between the rows, the dome in 1/T: the difference (mK)
        // fades out along the segment so that T is continuous across the saturation lines
        let jump = |liquid: bool, xi_sat: f64| if sub { sat.t - self.seg_at(j, w, liquid, xi_sat, 0) } else { 0.0 };
        if h < hl {
            let xi = (h - hmin) / (hl - hmin).max(1e-6);
            let (t, v, s) = (self.seg_at(j, w, true, xi, 0), self.seg_at(j, w, true, xi, 1), self.seg_at(j, w, true, xi, 2));
            let t = t + jump(true, 1.0) * xi.clamp(0.0, 1.0);
            let x = if sub { (h - hl) / dome } else { -1.0 };
            State { p, h, t, v: v.max(1e-9), s, x, tsat: sat.t, sub }
        } else if h > hv {
            let xi = (h - hv) / (hmax - hv).max(1e-6);
            let (t, v, s) = (self.seg_at(j, w, false, xi, 0), self.seg_at(j, w, false, xi, 1), self.seg_at(j, w, false, xi, 2));
            let t = t + jump(false, 0.0) * (1.0 - xi).clamp(0.0, 1.0);
            let x = if sub { 1.0 + (h - hv) / dome } else { 2.0 };
            State { p, h, t, v: v.max(1e-9), s, x, tsat: sat.t, sub }
        } else {
            let x = ((h - hl) / dome).clamp(0.0, 1.0);
            State { p, h, t: sat.t, v: sat.vl + x * (sat.vv - sat.vl), s: sat.sl + x * (sat.sv - sat.sl), x, tsat: sat.t, sub }
        }
    }

    /// Solves value `idx` (0 = T, 2 = s, increasing along the segment) = `target` for h on a segment of p.
    fn h_on_seg(&self, p: f64, liquid: bool, idx: usize, target: f64) -> f64 {
        let (j, w) = self.locate(p);
        let (hmin, hl, hv, hmax) = self.bounds(j, w);
        let xi = root(&|xi: f64| self.seg_at(j, w, liquid, xi, idx) - target, 0.0, 1.0, 1e-10);
        if liquid {
            hmin + xi * (hl - hmin)
        } else {
            hv + xi * (hmax - hv)
        }
    }

    /// Specific enthalpy at p and T (single phase; at T = T_sat the saturated vapor).
    pub fn h_pt(&self, p: f64, t: f64) -> f64 {
        let (j, w) = self.locate(p);
        if p < self.pc {
            let sat = self.sat(p);
            if t < sat.t {
                return self.h_on_seg(p, true, 0, t);
            }
            if t <= sat.t {
                return sat.hv;
            }
            return self.h_on_seg(p, false, 0, t);
        }
        // supercritical: liquid-like segment up to the critical enthalpy
        let t_b = self.seg_at(j, w, true, 1.0, 0);
        self.h_on_seg(p, t < t_b, 0, t)
    }

    /// Specific enthalpy at p and entropy s (isentropic compression and expansion).
    pub fn h_ps(&self, p: f64, s: f64) -> f64 {
        let (j, w) = self.locate(p);
        if p < self.pc {
            let sat = self.sat(p);
            if s < sat.sl {
                return self.h_on_seg(p, true, 2, s);
            }
            if s > sat.sv {
                return self.h_on_seg(p, false, 2, s);
            }
            let x = (s - sat.sl) / (sat.sv - sat.sl).max(1e-12);
            return sat.hl + x * (sat.hv - sat.hl);
        }
        let s_b = self.seg_at(j, w, true, 1.0, 2);
        self.h_on_seg(p, s < s_b, 2, s)
    }

    /// Mean density of a state for the refrigerant charge: two-phase states with the Zivi void fraction
    /// (slip between the phases), single phase as is.
    pub fn rho_charge(&self, st: &State) -> f64 {
        if !st.two_phase() {
            return st.rho();
        }
        let sat = self.sat(st.p);
        let (rl, rv) = (1.0 / sat.vl, 1.0 / sat.vv);
        let x = st.x.clamp(1e-6, 1.0 - 1e-6);
        let alpha = 1.0 / (1.0 + (1.0 - x) / x * (rv / rl).powf(2.0 / 3.0));
        alpha * rv + (1.0 - alpha) * rl
    }

    /// Enthalpy range of the table at p.
    pub fn h_range(&self, p: f64) -> (f64, f64) {
        let (j, w) = self.locate(p);
        let (hmin, _, _, hmax) = self.bounds(j, w);
        (hmin, hmax)
    }

    /// Saturation dome for diagrams: (h_l, h_v, s_l, s_v, T_sat, p) from p_min up to the critical point.
    pub fn dome(&self, n: usize) -> Vec<(f64, f64, f64, f64, f64, f64)> {
        let lp1 = (NEAR_CRIT * self.pc).ln();
        let mut v: Vec<(f64, f64, f64, f64, f64, f64)> = (0..n)
            .map(|i| {
                let p = (self.lp0 + (lp1 - self.lp0) * i as f64 / (n - 1) as f64).exp();
                let s = self.sat(p);
                (s.hl, s.hv, s.sl, s.sv, s.t, p)
            })
            .collect();
        let s = self.sat(self.pc);
        v.push((self.hc, self.hc, s.sl, s.sv, self.tc, self.pc));
        v
    }
}

/// One slot per refrigerant: its tabulation is built under the slot's own lock, so cases that need different
/// refrigerants build them at the same time and cases that need the same one wait for a single build.
type Slot = Arc<Mutex<Option<Arc<Fluid>>>>;
static CACHE: OnceLock<Mutex<HashMap<String, Slot>>> = OnceLock::new();

/// The tabulated refrigerant of a choice label (built on first use, shared by all models and cases).
pub fn fluid(label: &str) -> Result<Arc<Fluid>, String> {
    let spec = SPECS.iter().find(|s| s.label == label).ok_or_else(|| format!("unknown refrigerant '{label}'"))?;
    let slot: Slot = {
        let mut g = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| "refrigerant property cache poisoned".to_string())?;
        g.entry(label.to_string()).or_default().clone()
    };
    let mut f = slot.lock().map_err(|_| "refrigerant property cache poisoned".to_string())?;
    if let Some(f) = f.as_ref() {
        return Ok(f.clone());
    }
    let built = Arc::new(Fluid::build(spec)?);
    *f = Some(built.clone());
    Ok(built)
}

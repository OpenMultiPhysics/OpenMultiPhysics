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
//!
//! A second set of refrigerants ([`EOS_SPECS`]) comes from the pure-Rust multiparameter Helmholtz
//! equations of state of [`crate::fluids`] (CoolProp's coefficients): R-290, R-600a, R-32, R-1234yf,
//! R-1234ze(E), R-717, R-410A (pseudo-pure), R-1233zd(E), R-1336mzz(Z), and R-134a, R-744 and R-718 from
//! their reference equations. They are tabulated in the same layout, so the loops see no difference.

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
    Spec {
        label: "R-134a (HFC-134a)",
        phase: "HFC-134a",
        t_min: 200.0,
        t_max: 450.0,
        p_max: 9e6,
        reference: RefState::Iir,
    },
    Spec {
        label: "R-744 (carbon dioxide)",
        phase: "carbon-dioxide",
        t_min: 218.0,
        t_max: 500.0,
        p_max: 18e6,
        reference: RefState::Iir,
    },
    Spec {
        label: "R-718 (water)",
        phase: "water",
        t_min: 275.0,
        t_max: 800.0,
        p_max: 4e6,
        reference: RefState::ZeroAt(273.16),
    },
    Spec {
        label: "R-50 (methane)",
        phase: "methane",
        t_min: 95.0,
        t_max: 450.0,
        p_max: 12e6,
        reference: RefState::Nbp,
    },
    Spec {
        label: "R-728 (nitrogen)",
        phase: "nitrogen",
        t_min: 66.0,
        t_max: 400.0,
        p_max: 8e6,
        reference: RefState::Nbp,
    },
    Spec { label: "R-732 (oxygen)", phase: "oxygen", t_min: 58.0, t_max: 400.0, p_max: 1e7, reference: RefState::Nbp },
    Spec {
        label: "R-702 (hydrogen)",
        phase: "hydrogen",
        t_min: 15.0,
        t_max: 300.0,
        p_max: 4e6,
        reference: RefState::Nbp,
    },
];

/// A refrigerant of the Helmholtz-energy library [`crate::fluids`]: its id there and the table range.
pub struct EosSpec {
    pub label: &'static str,
    pub id: &'static str,
    pub t_min: f64,
    pub t_max: f64,
    pub p_max: f64,
}

/// Refrigerants from [`crate::fluids`] (reference state IIR, water: u = s = 0 for the triple-point liquid).
pub const EOS_SPECS: &[EosSpec] = &[
    EosSpec { label: "R-290 (propane)", id: "R290", t_min: 200.0, t_max: 450.0, p_max: 9e6 },
    EosSpec { label: "R-600a (isobutane)", id: "R600a", t_min: 220.0, t_max: 450.0, p_max: 6e6 },
    EosSpec { label: "R-32 (difluoromethane)", id: "R32", t_min: 200.0, t_max: 435.0, p_max: 1e7 },
    EosSpec { label: "R-1234yf", id: "R1234yf", t_min: 200.0, t_max: 410.0, p_max: 7e6 },
    EosSpec { label: "R-1234ze(E)", id: "R1234ze(E)", t_min: 200.0, t_max: 420.0, p_max: 7e6 },
    EosSpec { label: "R-717 (ammonia)", id: "R717", t_min: 200.0, t_max: 550.0, p_max: 2e7 },
    EosSpec { label: "R-410A (pseudo-pure)", id: "R410A", t_min: 205.0, t_max: 450.0, p_max: 1e7 },
    EosSpec { label: "R-1233zd(E)", id: "R1233zd(E)", t_min: 220.0, t_max: 450.0, p_max: 6e6 },
    EosSpec { label: "R-1336mzz(Z)", id: "R1336mzz(Z)", t_min: 230.0, t_max: 500.0, p_max: 5e6 },
    EosSpec { label: "R-134a (Tillner-Roth EOS)", id: "R134a", t_min: 200.0, t_max: 450.0, p_max: 9e6 },
    EosSpec { label: "R-744 (Span-Wagner EOS)", id: "R744", t_min: 218.0, t_max: 500.0, p_max: 18e6 },
    EosSpec { label: "R-718 (IAPWS-95)", id: "R718", t_min: 275.0, t_max: 800.0, p_max: 4e6 },
];

/// A refrigerant blend of [`crate::fluids`] (multi-fluid mixture model at the nominal composition).
pub struct MixSpec {
    pub label: &'static str,
    pub id: &'static str,
    pub t_min: f64,
    pub t_max: f64,
    pub p_max: f64,
}

/// Refrigerant blends from [`crate::fluids::blend`]: zeotropic R-454B (glide ≈ 1.5 K) and R-454C (≈ 8 K),
/// near-azeotropic R-513A and R-515B. Saturation temperatures of blends are dew points (EN 12900).
pub const MIX_SPECS: &[MixSpec] = &[
    MixSpec { label: "R-454B (R-32/R-1234yf blend)", id: "R454B", t_min: 200.0, t_max: 410.0, p_max: 1e7 },
    MixSpec { label: "R-454C (R-32/R-1234yf blend)", id: "R454C", t_min: 200.0, t_max: 410.0, p_max: 8e6 },
    MixSpec { label: "R-513A (R-1234yf/R-134a blend)", id: "R513A", t_min: 205.0, t_max: 410.0, p_max: 7e6 },
    MixSpec { label: "R-515B (R-1234ze(E)/R-227ea blend)", id: "R515B", t_min: 215.0, t_max: 420.0, p_max: 7e6 },
];

/// Refrigerants available (attribute choices): Cantera's pure fluids first (the default stays R-134a of
/// Cantera), then those of [`EOS_SPECS`] and the blends of [`MIX_SPECS`].
pub const FLUIDS: &[&str] = &[
    "R-134a (HFC-134a)",
    "R-744 (carbon dioxide)",
    "R-718 (water)",
    "R-50 (methane)",
    "R-728 (nitrogen)",
    "R-732 (oxygen)",
    "R-702 (hydrogen)",
    "R-290 (propane)",
    "R-600a (isobutane)",
    "R-32 (difluoromethane)",
    "R-1234yf",
    "R-1234ze(E)",
    "R-717 (ammonia)",
    "R-410A (pseudo-pure)",
    "R-1233zd(E)",
    "R-1336mzz(Z)",
    "R-134a (Tillner-Roth EOS)",
    "R-744 (Span-Wagner EOS)",
    "R-718 (IAPWS-95)",
    "R-454B (R-32/R-1234yf blend)",
    "R-454C (R-32/R-1234yf blend)",
    "R-513A (R-1234yf/R-134a blend)",
    "R-515B (R-1234ze(E)/R-227ea blend)",
];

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
/// two-phase nodes of blends with glide
const NT: usize = 16;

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
    /// bubble-point temperature (= `tsat`, the dew point, for pure fluids)
    tl: f64,
    /// blends with glide: two-phase nodes (T, v, s, mass quality) uniform in h from the bubble to the dew
    /// point (empty for pure fluids and above the critical pressure)
    tp: Vec<[f64; 4]>,
}

/// Saturation properties at a pressure (at and above the critical pressure: the critical point). For blends
/// with temperature glide `t` is the dew point and `tl` the bubble point (equal for pure fluids).
#[derive(Clone, Copy, Debug)]
pub struct Sat {
    pub t: f64,
    pub tl: f64,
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
    /// saturation temperature at p (the critical temperature above it); the dew point of blends
    pub tsat: f64,
    /// bubble-point temperature at p (= `tsat` for pure fluids)
    pub tsat_l: f64,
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
    /// blend with temperature glide: the two-phase states vary in temperature at constant pressure
    pub glide: bool,
    lp0: f64,
    dlp: f64,
    rows: Vec<Row>,
    /// the fluid of [`crate::fluids`] behind the table (none for Cantera's fluids): transport properties
    eos: Option<&'static crate::fluids::PureFluid>,
    /// the blend of [`crate::fluids`] behind the table
    mix: Option<&'static crate::fluids::mixture::Mixture>,
}

fn lerp(a: f64, b: f64, w: f64) -> f64 {
    a + (b - a) * w
}

/// Position of node k in a segment (liquid nodes cluster towards ξ = 1, vapor nodes towards ξ = 0).
fn xi_of(k: usize, n: usize, liquid: bool) -> f64 {
    let u = k as f64 / n as f64;
    if liquid { 1.0 - (1.0 - u) * (1.0 - u) } else { u * u }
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
        let g = Gas::new(FILE, spec.phase)
            .map_err(|e| format!("{}: cannot load the pure fluid '{}' from {FILE}: {e}", spec.label, spec.phase))?;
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
        let crit = g.pure_state("TD", tc, rhoc)?;
        let (hc, sc, vc) = (crit.h + dh, crit.s + ds, 1.0 / rhoc);
        // lowest pressure: saturated at T_min + 2 K (a liquid segment exists on every row)
        let p_min = g.pure_state("TX", spec.t_min + 2.0, 0.0)?.p;
        let p_max = spec.p_max.max(1.2 * pc);
        let (lp0, lp1) = (p_min.ln(), p_max.ln());
        let dlp = (lp1 - lp0) / (NROWS - 1) as f64;
        // Drop the setup handle before launching workers; each worker initializes its own Gas handle
        // under a creation mutex (Cantera Gas is Send, not Sync).
        drop(g);
        let init_lock = Mutex::new(());
        let phase = spec.phase;
        let label = spec.label;
        let (t_min, t_max) = (spec.t_min, spec.t_max);
        use rayon::prelude::*;
        let rows_res: Result<Vec<Row>, String> = crate::exec::run_with_budget(|| {
            let chunk_size = (NROWS / crate::exec::thread_budget().max(1)).clamp(1, 16);
            let chunks: Vec<std::ops::Range<usize>> =
                (0..NROWS).step_by(chunk_size).map(|s| s..(s + chunk_size).min(NROWS)).collect();
            let built_chunks: Result<Vec<Vec<Row>>, String> = chunks
                .into_par_iter()
                .map_init(
                    || {
                        let _guard = init_lock.lock().unwrap_or_else(|e| e.into_inner());
                        Gas::new(FILE, phase)
                            .map_err(|e| format!("{label}: cannot load the pure fluid '{phase}' from {FILE}: {e}"))
                    },
                    |g_res, range| {
                        let g = g_res.as_ref().map_err(|e| e.clone())?;
                        let st = |m: &str, a: f64, b: f64| -> Option<Node> {
                            g.pure_state(m, a, b).ok().map(|s| [s.t, 1.0 / s.rho, s.s + ds])
                        };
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
                        let mut out_rows = Vec::with_capacity(range.len());
                        for i in range {
                            let p = (lp0 + dlp * i as f64).exp();
                            let sub = p < NEAR_CRIT * pc;
                            // saturated state at p: Cantera's Psat setter, else (it may not converge close to the critical
                            // point) bisection on the saturation temperature with the Tsat setter
                            let sat_px = |x: f64| -> Result<crate::gas::cantera::PureState, String> {
                                g.pure_state("PX", p, x).or_else(|e| {
                                    let (mut lo, mut hi) = (t_min, tc);
                                    for _ in 0..100 {
                                        let m = 0.5 * (lo + hi);
                                        match g.pure_state("TX", m, x) {
                                            Ok(s) if s.p < p => lo = m,
                                            _ => hi = m,
                                        }
                                    }
                                    g.pure_state("TX", 0.5 * (lo + hi), x)
                                        .map_err(|_| format!("{label}: saturation at {p:.0} Pa: {e}"))
                                })
                            };
                            let (tsat, hl, hv, vl, vv, sl, sv) = if sub {
                                let l = sat_px(0.0)?;
                                let v = sat_px(1.0)?;
                                (l.t, l.h + dh, v.h + dh, 1.0 / l.rho, 1.0 / v.rho, l.s + ds, v.s + ds)
                            } else {
                                (tc, hc, hc, vc, vc, sc, sc)
                            };
                            let (hmin, lo) = h_tp(t_min, p)
                                .map_err(|e| format!("{label}: liquid at {t_min} K, {p:.0} Pa: {e}"))?;
                            let (hmax, hi) = h_tp(t_max, p)
                                .map_err(|e| format!("{label}: vapor at {t_max} K, {p:.0} Pa: {e}"))?;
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
                            out_rows.push(Row {
                                tsat,
                                hl: hl_seg,
                                hv: hv_seg,
                                vl,
                                vv,
                                sl,
                                sv,
                                hmin,
                                hmax,
                                liq,
                                vap,
                                tl: tsat,
                                tp: Vec::new(),
                            });
                        }
                        Ok(out_rows)
                    },
                )
                .collect();
            let mut rows = Vec::with_capacity(NROWS);
            for chunk in built_chunks? {
                rows.extend(chunk);
            }
            Ok(rows)
        });
        let rows = rows_res?;
        Ok(Fluid {
            name: spec.label.to_string(),
            tc,
            pc,
            hc,
            t_min: spec.t_min,
            t_max: spec.t_max,
            p_min,
            p_max,
            glide: false,
            lp0,
            dlp,
            rows,
            eos: None,
            mix: None,
        })
    }

    /// Tabulation of a refrigerant of [`crate::fluids`] (same layout as [`Fluid::build`]): saturation at the
    /// row pressure by the Maxwell criterion, nodes by p–h flashes, continued from node to node.
    fn build_eos(spec: &EosSpec) -> Result<Fluid, String> {
        let f = crate::fluids::pure_fluid(spec.id)?;
        let label = spec.label;
        let (tc, pc, rhoc) = (f.tc, f.pc, f.rhoc);
        let crit = f.props_single(tc, rhoc);
        let (hc, sc, vc) = (crit.h, crit.s, 1.0 / rhoc);
        let p_min = f.sat_t(spec.t_min + 2.0).map_err(|e| format!("{label}: {e}"))?.p;
        let p_max = spec.p_max.max(1.2 * pc);
        let (lp0, lp1) = (p_min.ln(), p_max.ln());
        let dlp = (lp1 - lp0) / (NROWS - 1) as f64;
        let node = |s: &crate::fluids::Props| -> Node { [s.t, 1.0 / s.rho, s.s] };
        let mut rows = Vec::with_capacity(NROWS);
        for i in 0..NROWS {
            let p = (lp0 + dlp * i as f64).exp();
            let sub = p < NEAR_CRIT * pc;
            let (tsat, hl, hv, vl, vv, sl, sv) = if sub {
                let s = f.sat_p(p).map_err(|e| format!("{label}: {e}"))?;
                let l = f.props_single(s.t, s.rho_l);
                let v = f.props_single(s.t, s.rho_v);
                (s.t, l.h, v.h, 1.0 / s.rho_l, 1.0 / s.rho_v, l.s, v.s)
            } else {
                (tc, hc, hc, vc, vc, sc, sc)
            };
            let lo = f.pt(p, spec.t_min).map_err(|e| format!("{label}: liquid at {} K, {p:.0} Pa: {e}", spec.t_min))?;
            let hi = f.pt(p, spec.t_max).map_err(|e| format!("{label}: vapor at {} K, {p:.0} Pa: {e}", spec.t_max))?;
            let (hmin, hmax) = (lo.h, hi.h);
            let hl_seg = if sub { hl } else { hc };
            let hv_seg = if sub { hv } else { hc };
            // p–h state of a node: Newton from the previous node, else the bracketed flash
            let flash = |h: f64, prev: &crate::fluids::Props| -> Option<crate::fluids::Props> {
                f.ph_near(p, h, prev.t, prev.rho).or_else(|| f.ph(p, h).ok())
            };
            let mut liq: Vec<Option<Node>> = Vec::with_capacity(NL + 1);
            let mut prev = lo;
            for k in 0..=NL {
                if k == 0 {
                    liq.push(Some(node(&lo)));
                } else if k == NL && sub {
                    liq.push(Some([tsat, vl, sl]));
                } else {
                    let h = hmin + xi_of(k, NL, true) * (hl_seg - hmin);
                    let s = flash(h, &prev);
                    if let Some(s) = s {
                        prev = s;
                    }
                    liq.push(s.as_ref().map(node));
                }
            }
            let mut vap: Vec<Option<Node>> = vec![None; NV + 1];
            let mut prev = hi;
            for k in (0..=NV).rev() {
                if k == NV {
                    vap[k] = Some(node(&hi));
                } else if k == 0 && sub {
                    vap[k] = Some([tsat, vv, sv]);
                } else {
                    let h = hv_seg + xi_of(k, NV, false) * (hmax - hv_seg);
                    let s = flash(h, &prev);
                    if let Some(s) = s {
                        prev = s;
                    }
                    vap[k] = s.as_ref().map(node);
                }
            }
            let fill = |v: &[Option<Node>]| -> Vec<Node> {
                // nodes where the flash failed: linear between valid neighbours (the ends always exist)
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
                out
            };
            rows.push(Row {
                tsat,
                hl: hl_seg,
                hv: hv_seg,
                vl,
                vv,
                sl,
                sv,
                hmin,
                hmax,
                liq: fill(&liq),
                vap: fill(&vap),
                tl: tsat,
                tp: Vec::new(),
            });
        }
        Ok(Fluid {
            name: label.to_string(),
            tc,
            pc,
            hc,
            t_min: spec.t_min,
            t_max: spec.t_max,
            p_min,
            p_max,
            glide: false,
            lp0,
            dlp,
            rows,
            eos: Some(f),
            mix: None,
        })
    }

    /// Tabulation of a blend of [`crate::fluids`] at its nominal composition (same layout as
    /// [`Fluid::build`]): bubble and dew points at the row pressure, two-phase nodes at uniform enthalpy
    /// steps between them (temperature glide), single-phase nodes by p–h flashes of the fixed composition.
    /// The composition is the same everywhere (no fractionation between liquid and vapor hold-up).
    fn build_mix(spec: &MixSpec) -> Result<Fluid, String> {
        use crate::fluids::mixture::{Equilibrium, MixProps};
        let m = crate::fluids::blend(spec.id)?;
        let label = spec.label;
        let e = |s: String| format!("{label}: {s}");
        let (tc, pc, rhomc) = m.crit.ok_or_else(|| e("no critical point estimate".into()))?;
        let crit = m.props(tc, rhomc, &m.z);
        let (hc, sc, vc) = (crit.h, crit.s, 1.0 / crit.rho);
        let p_min = m.flash_t_beta(spec.t_min + 2.0, 0.0, None).map_err(e)?.p;
        let p_max = spec.p_max.max(1.2 * pc);
        let (lp0, lp1) = (p_min.ln(), p_max.ln());
        let dlp = (lp1 - lp0) / (NROWS - 1) as f64;
        // T(p, h) on one branch of the fixed composition: safeguarded Newton (dh/dT = c_p) in [lo, hi]
        let flash = |p: f64, h: f64, lo: f64, hi: f64, liquid: bool, g: &MixProps| -> Option<MixProps> {
            let (mut a, mut b) = (lo, hi);
            let mut t = g.t.clamp(lo, hi);
            let mut rho = Some(g.rhom);
            for _ in 0..80 {
                let s = m.pt(p, t, liquid, rho).or_else(|| m.pt(p, t, liquid, None))?;
                rho = Some(s.rhom);
                let f = s.h - h;
                if f.abs() < 1e-9 * h.abs().max(1e4) {
                    return Some(s);
                }
                if f > 0.0 {
                    b = t;
                } else {
                    a = t;
                }
                let tn = t - f / s.cp.max(1e-3);
                t = if tn > a && tn < b { tn } else { 0.5 * (a + b) };
                if b - a < 1e-10 * t {
                    return m.pt(p, t, liquid, rho);
                }
            }
            None
        };
        let node = |s: &MixProps| -> Node { [s.t, 1.0 / s.rho, s.s] };
        let mut rows = Vec::with_capacity(NROWS);
        let mut prev: Option<(Equilibrium, Equilibrium)> = None;
        for i in 0..NROWS {
            let p = (lp0 + dlp * i as f64).exp();
            let mut sub = p < NEAR_CRIT * pc;
            let mut bd = None;
            if sub {
                match m.bubble_dew(p, prev.as_ref().map(|(b, d)| (b, d))) {
                    Ok(x) => bd = Some(x),
                    // within a fraction of a percent of the critical point the phase split may not resolve
                    Err(_) if p > 0.98 * pc => sub = false,
                    Err(er) => return Err(e(er)),
                }
            }
            let lo_liq =
                m.pt(p, spec.t_min, true, None).ok_or_else(|| e(format!("liquid at {} K, {p:.0} Pa", spec.t_min)))?;
            let hi_vap = m
                .pt(p, spec.t_max, false, None)
                .or_else(|| m.pt(p, spec.t_max, true, None))
                .ok_or_else(|| e(format!("vapor at {} K, {p:.0} Pa", spec.t_max)))?;
            let (hmin, hmax) = (lo_liq.h, hi_vap.h);
            let (tsat, tl, hl, hv, vl, vv, sl, sv, tp) = if let Some((b, d)) = &bd {
                // two-phase nodes at uniform enthalpy steps: molar vapor fraction β by the secant method on
                // h(β), each equilibrium started from the previous one
                let mut tp: Vec<[f64; 4]> = Vec::with_capacity(NT + 1);
                tp.push([b.t, 1.0 / b.liq.rho, b.liq.s, 0.0]);
                let mut g = b.clone();
                let slope0 = d.h - b.h;
                let mut slope = slope0;
                for k in 1..NT {
                    let h = b.h + (d.h - b.h) * k as f64 / NT as f64;
                    let mut beta = (g.beta + (h - g.h) / slope).clamp(1e-12, 1.0 - 1e-12);
                    let mut eq = None;
                    for _ in 0..40 {
                        let x = m.flash_p_beta(p, beta, Some(&g)).map_err(&e)?;
                        let f = x.h - h;
                        if (x.beta - g.beta).abs() > 1e-13 {
                            slope = (x.h - g.h) / (x.beta - g.beta);
                        }
                        if !(slope > 0.0) {
                            slope = slope0;
                        }
                        g = x.clone();
                        if f.abs() < 1e-9 * h.abs().max(1e4) {
                            eq = Some(x);
                            break;
                        }
                        beta = (beta - f / slope).clamp(1e-12, 1.0 - 1e-12);
                    }
                    let x = eq.ok_or_else(|| e(format!("two-phase node at {p:.0} Pa did not converge")))?;
                    tp.push([x.t, x.v, x.s, x.q]);
                }
                tp.push([d.t, 1.0 / d.vap.rho, d.vap.s, 1.0]);
                (d.t, b.t, b.h, d.h, 1.0 / b.liq.rho, 1.0 / d.vap.rho, b.liq.s, d.vap.s, tp)
            } else {
                (tc, tc, hc, hc, vc, vc, sc, sc, Vec::new())
            };
            let (t_liq_end, t_vap_end) = if sub { (tl, tsat) } else { (spec.t_max, spec.t_min) };
            let mut liq: Vec<Option<Node>> = Vec::with_capacity(NL + 1);
            let mut g = lo_liq;
            for k in 0..=NL {
                if k == 0 {
                    liq.push(Some(node(&lo_liq)));
                } else if k == NL && sub {
                    liq.push(Some([tl, vl, sl]));
                } else {
                    let h = hmin + xi_of(k, NL, true) * (hl - hmin);
                    // above the critical pressure the segment ends at h_c: the branch of T < T_c
                    let s = flash(p, h, spec.t_min, t_liq_end, true, &g);
                    if let Some(s) = s {
                        g = s;
                    }
                    liq.push(s.as_ref().map(node));
                }
            }
            let mut vap: Vec<Option<Node>> = vec![None; NV + 1];
            let mut g = hi_vap;
            for k in (0..=NV).rev() {
                if k == NV {
                    vap[k] = Some(node(&hi_vap));
                } else if k == 0 && sub {
                    vap[k] = Some([tsat, vv, sv]);
                } else {
                    let h = hv + xi_of(k, NV, false) * (hmax - hv);
                    let s = flash(p, h, t_vap_end, spec.t_max, false, &g);
                    if let Some(s) = s {
                        g = s;
                    }
                    vap[k] = s.as_ref().map(node);
                }
            }
            let fill = |v: &[Option<Node>]| -> Vec<Node> {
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
                out
            };
            rows.push(Row { tsat, hl, hv, vl, vv, sl, sv, hmin, hmax, liq: fill(&liq), vap: fill(&vap), tl, tp });
            prev = bd;
        }
        Ok(Fluid {
            name: label.to_string(),
            tc,
            pc,
            hc,
            t_min: spec.t_min,
            t_max: spec.t_max,
            p_min,
            p_max,
            glide: true,
            lp0,
            dlp,
            rows,
            eos: None,
            mix: Some(m),
        })
    }

    /// Dynamic viscosity [Pa·s] at T [K] and density ρ [kg/m³] from the fluid's correlation (None for the
    /// fluids of Cantera, which have no transport data). Fluids without a fitted correlation use the
    /// extended corresponding-states estimate of [`crate::fluids`] (about ±15 %); blends combine their
    /// components at equal reduced density ([`crate::fluids::mixture::Mixture::viscosity`], about ±10 %).
    pub fn viscosity(&self, t: f64, rho: f64) -> Option<f64> {
        if let Some(m) = self.mix {
            return m.viscosity(t, rho / m.molar_mass(&m.z), &m.z).ok();
        }
        self.eos?.viscosity(t, rho).ok()
    }

    /// Thermal conductivity [W/(m·K)] at T [K] and ρ [kg/m³] (None for the fluids of Cantera).
    pub fn conductivity(&self, t: f64, rho: f64) -> Option<f64> {
        if let Some(m) = self.mix {
            return m.conductivity(t, rho / m.molar_mass(&m.z), &m.z).ok();
        }
        self.eos?.conductivity(t, rho).ok()
    }

    /// Viscosities of the saturated liquid and vapor [Pa·s] at T [K] (clamped to the table range below the
    /// critical point; None for the fluids of Cantera).
    pub fn sat_viscosity(&self, t: f64) -> Option<(f64, f64)> {
        if let Some(m) = self.mix {
            // blend: liquid at the bubble point and vapor at the dew point of the dew pressure of T (table)
            let s = self.sat(self.psat(t.clamp(self.t_min, 0.995 * self.tc)));
            let mz = m.molar_mass(&m.z);
            return Some((
                m.viscosity(s.tl, 1.0 / (s.vl * mz), &m.z).ok()?,
                m.viscosity(s.t, 1.0 / (s.vv * mz), &m.z).ok()?,
            ));
        }
        let f = self.eos?;
        let s = f.sat_t(t.clamp(f.t_triple.max(self.t_min), 0.995 * f.tc)).ok()?;
        Some((f.viscosity(s.t, s.rho_l).ok()?, f.viscosity(s.t, s.rho_v).ok()?))
    }

    /// Surface tension [N/m] at T [K] below T_c (correlation, else the Brock–Bird–Miller estimate; None for
    /// the fluids of Cantera).
    pub fn surface_tension(&self, t: f64) -> Option<f64> {
        if let Some(m) = self.mix {
            return m.surface_tension(t, &m.z).ok();
        }
        let f = self.eos?;
        f.surface_tension(t).or_else(|_| f.surface_tension_estimate(t)).ok()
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
            tl: 1.0 / lerp(1.0 / a.tl, 1.0 / b.tl, w),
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

    /// Bubble-point pressure at T: the pressure whose bubble point is T (equal to [`Fluid::psat`] for pure
    /// fluids; above it by the glide for blends).
    pub fn psat_bubble(&self, t: f64) -> f64 {
        if !self.glide {
            return self.psat(t);
        }
        if t >= self.tc {
            return self.pc;
        }
        let lp = root(&|lp: f64| self.sat(lp.exp()).tl - t, self.lp0, self.pc.ln(), 1e-10);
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
        let jump = |liquid: bool, xi_sat: f64| {
            if sub { (if liquid { sat.tl } else { sat.t }) - self.seg_at(j, w, liquid, xi_sat, 0) } else { 0.0 }
        };
        if h < hl {
            let xi = (h - hmin) / (hl - hmin).max(1e-6);
            let (t, v, s) =
                (self.seg_at(j, w, true, xi, 0), self.seg_at(j, w, true, xi, 1), self.seg_at(j, w, true, xi, 2));
            let t = t + jump(true, 1.0) * xi.clamp(0.0, 1.0);
            let x = if sub { (h - hl) / dome } else { -1.0 };
            State { p, h, t, v: v.max(1e-9), s, x, tsat: sat.t, tsat_l: sat.tl, sub }
        } else if h > hv {
            let xi = (h - hv) / (hmax - hv).max(1e-6);
            let (t, v, s) =
                (self.seg_at(j, w, false, xi, 0), self.seg_at(j, w, false, xi, 1), self.seg_at(j, w, false, xi, 2));
            let t = t + jump(false, 0.0) * (1.0 - xi).clamp(0.0, 1.0);
            let x = if sub { 1.0 + (h - hv) / dome } else { 2.0 };
            State { p, h, t, v: v.max(1e-9), s, x, tsat: sat.t, tsat_l: sat.tl, sub }
        } else if self.glide {
            // blend: temperature, volume, entropy and mass quality from the two-phase nodes
            let xi = ((h - hl) / dome).clamp(0.0, 1.0);
            let x = self.tp_at(j, w, xi, 3).clamp(0.0, 1.0);
            State {
                p,
                h,
                t: self.tp_t(j, w, xi, &sat),
                v: self.tp_at(j, w, xi, 1).max(1e-9),
                s: self.tp_at(j, w, xi, 2),
                x,
                tsat: sat.t,
                tsat_l: sat.tl,
                sub,
            }
        } else {
            let x = ((h - hl) / dome).clamp(0.0, 1.0);
            State {
                p,
                h,
                t: sat.t,
                v: sat.vl + x * (sat.vv - sat.vl),
                s: sat.sl + x * (sat.sv - sat.sl),
                x,
                tsat: sat.t,
                tsat_l: sat.tl,
                sub,
            }
        }
    }

    /// Value `idx` (0 T, 1 v, 2 s, 3 mass quality) of the two-phase nodes of a blend at ξ = (h − h_l)/(h_v − h_l)
    /// between the bracketing rows (a row without nodes, at or above the critical pressure, is linear).
    fn tp_at(&self, j: usize, w: f64, xi: f64, idx: usize) -> f64 {
        let at = |r: &Row| -> f64 {
            if r.tp.len() < 2 {
                return match idx {
                    0 => lerp(r.tl, r.tsat, xi),
                    1 => lerp(r.vl, r.vv, xi),
                    2 => lerp(r.sl, r.sv, xi),
                    _ => xi,
                };
            }
            let n = r.tp.len() - 1;
            let kf = (xi * n as f64).clamp(0.0, n as f64);
            let k = (kf.floor() as usize).min(n - 1);
            lerp(r.tp[k][idx], r.tp[k + 1][idx], kf - k as f64)
        };
        lerp(at(&self.rows[j]), at(&self.rows[j + 1]), w)
    }

    /// Two-phase temperature of a blend at ξ, matched to the bubble and dew points of `sat` at the ends (the
    /// rows interpolate linearly, the saturation temperatures in 1/T).
    fn tp_t(&self, j: usize, w: f64, xi: f64, sat: &Sat) -> f64 {
        let (t0, t1) = (self.tp_at(j, w, 0.0, 0), self.tp_at(j, w, 1.0, 0));
        self.tp_at(j, w, xi, 0) + (sat.tl - t0) * (1.0 - xi) + (sat.t - t1) * xi
    }

    /// Solves value `idx` (0 = T, 2 = s, increasing along the segment) = `target` for h on a segment of p.
    fn h_on_seg(&self, p: f64, liquid: bool, idx: usize, target: f64) -> f64 {
        let (j, w) = self.locate(p);
        let (hmin, hl, hv, hmax) = self.bounds(j, w);
        // Match the saturation-line continuity adjustment applied in `state()` for temperature (idx == 0).
        let jump = if idx == 0 && p < self.pc {
            let sat = self.sat(p);
            let xi_sat = if liquid { 1.0 } else { 0.0 };
            (if liquid { sat.tl } else { sat.t }) - self.seg_at(j, w, liquid, xi_sat, 0)
        } else {
            0.0
        };
        let xi = root(
            &|xi: f64| {
                let adj = if liquid { jump * xi.clamp(0.0, 1.0) } else { jump * (1.0 - xi).clamp(0.0, 1.0) };
                self.seg_at(j, w, liquid, xi, idx) + adj - target
            },
            0.0,
            1.0,
            1e-10,
        );
        if liquid { hmin + xi * (hl - hmin) } else { hv + xi * (hmax - hv) }
    }

    /// Specific enthalpy at p and T (single phase; at T = T_sat the saturated vapor).
    pub fn h_pt(&self, p: f64, t: f64) -> f64 {
        let (j, w) = self.locate(p);
        if p < self.pc && self.glide {
            let sat = self.sat(p);
            if t < sat.tl {
                return self.h_on_seg(p, true, 0, t);
            }
            if t <= sat.t {
                // inside the glide: the two-phase state of temperature t
                let xi = root(&|xi: f64| self.tp_t(j, w, xi, &sat) - t, 0.0, 1.0, 1e-12);
                return sat.hl + xi * (sat.hv - sat.hl);
            }
            return self.h_on_seg(p, false, 0, t);
        }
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
            if self.glide {
                let xi = root(&|xi: f64| self.tp_at(j, w, xi, 2) - s, 0.0, 1.0, 1e-12);
                return sat.hl + xi * (sat.hv - sat.hl);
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

    /// Saturation dome for diagrams: (h_l, h_v, s_l, s_v, T_sat (dew), p, T_bubble) from p_min up to the
    /// critical point.
    pub fn dome(&self, n: usize) -> Vec<(f64, f64, f64, f64, f64, f64, f64)> {
        let lp1 = (NEAR_CRIT * self.pc).ln();
        let mut v: Vec<(f64, f64, f64, f64, f64, f64, f64)> = (0..n)
            .map(|i| {
                let p = (self.lp0 + (lp1 - self.lp0) * i as f64 / (n - 1) as f64).exp();
                let s = self.sat(p);
                (s.hl, s.hv, s.sl, s.sv, s.t, p, s.tl)
            })
            .collect();
        let s = self.sat(self.pc);
        v.push((self.hc, self.hc, s.sl, s.sv, self.tc, self.pc, self.tc));
        v
    }
}

/// Process-wide cache key uniquely identifying a tabulated refrigerant and its range.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FluidCacheKey {
    label: String,
    t_min_bits: u64,
    t_max_bits: u64,
    p_max_bits: u64,
}

/// One slot per refrigerant: its tabulation is built under the slot's own lock, so cases that need different
/// refrigerants build them at the same time and cases that need the same one wait for a single build.
type Slot = Arc<Mutex<Option<Arc<Fluid>>>>;
static CACHE: OnceLock<Mutex<HashMap<FluidCacheKey, Slot>>> = OnceLock::new();

/// The tabulated refrigerant of a choice label (built on first use, shared by all models and cases).
pub fn fluid(label: &str) -> Result<Arc<Fluid>, String> {
    let spec = SPECS.iter().find(|s| s.label == label);
    let eos = EOS_SPECS.iter().find(|s| s.label == label);
    let mix = MIX_SPECS.iter().find(|s| s.label == label);
    let key = match (spec, eos, mix) {
        (Some(s), _, _) => FluidCacheKey {
            label: label.to_string(),
            t_min_bits: s.t_min.to_bits(),
            t_max_bits: s.t_max.to_bits(),
            p_max_bits: s.p_max.to_bits(),
        },
        (None, Some(e), _) => FluidCacheKey {
            label: label.to_string(),
            t_min_bits: e.t_min.to_bits(),
            t_max_bits: e.t_max.to_bits(),
            p_max_bits: e.p_max.to_bits(),
        },
        (None, None, Some(m)) => FluidCacheKey {
            label: label.to_string(),
            t_min_bits: m.t_min.to_bits(),
            t_max_bits: m.t_max.to_bits(),
            p_max_bits: m.p_max.to_bits(),
        },
        (None, None, None) => return Err(format!("unknown refrigerant '{label}'")),
    };
    let slot: Slot = {
        let mut g = CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| "refrigerant property cache poisoned".to_string())?;
        g.entry(key).or_default().clone()
    };
    let mut f = slot.lock().map_err(|_| "refrigerant property cache poisoned".to_string())?;
    if let Some(f) = f.as_ref() {
        return Ok(f.clone());
    }
    let built = Arc::new(match (spec, eos, mix) {
        (Some(s), _, _) => Fluid::build(s)?,
        (None, Some(e), _) => Fluid::build_eos(e)?,
        (None, None, Some(m)) => Fluid::build_mix(m)?,
        (None, None, None) => return Err(format!("unknown refrigerant '{label}'")),
    });
    *f = Some(built.clone());
    Ok(built)
}

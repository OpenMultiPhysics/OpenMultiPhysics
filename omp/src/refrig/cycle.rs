//! Vapor-compression cycle of one refrigerant loop, solved as a quasi-steady state.
//!
//! The loop is the ring of components from the compressor discharge back to its suction. The
//! elements between the discharge and the expansion valve are on the high-pressure side, the rest on
//! the low-pressure side (pressure drops neglected). Unknowns: the two pressures, the suction
//! enthalpy and the heat duty of every internal heat exchanger. A march around the ring from the
//! suction state gives the residuals:
//!
//! * the enthalpy at the end of the ring equals the suction enthalpy (energy balance of the loop);
//! * low side: the superheat at the outlet of the evaporator ahead of the compressor equals the setpoint
//!   of a thermostatic valve, or the flow through a fixed orifice / capillary equals the compressor flow,
//!   or the gas leaving a suction accumulator is saturated vapor;
//! * high side: the liquid leaving a receiver is saturated, or the high pressure equals the setpoint of a
//!   high-pressure control valve (transcritical CO2), or the condenser outlet subcooling / the refrigerant
//!   charge of the heat exchangers equals the value set on the compressor;
//! * internal heat exchangers: duty = ε · the maximum duty of the two inlet states.
//!
//! The heat exchangers are marched in segments along the refrigerant path: per segment the refrigerant
//! temperature at the midpoint enthalpy exchanges heat with the secondary side (an air or liquid stream
//! in cross, counter or parallel flow, or a wall at a fixed / thermal node temperature) with the
//! segment effectiveness ε = 1 − exp(−UA/C), never beyond the secondary temperature. The conductance
//! applies to the two-phase part, a factor of it to the single-phase parts. The system of residuals is
//! solved by a damped Newton method (finite-difference Jacobian), warm-started from the last state.

use super::fluid::{Fluid, State};
use crate::model::FnSpec;
use std::sync::Arc;

pub const HS: f64 = 1e5;
pub const QS: f64 = 1e3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arr {
    Cross,
    Counter,
    Parallel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sec {
    /// air or liquid stream: capacity rate ṁ·c_p [W/K] at full fan / pump speed
    Stream { c: f64, arr: Arr },
    /// wall at the secondary temperature (infinite capacity)
    Wall,
}

#[derive(Clone, Debug)]
pub struct Hx {
    pub comp: String,
    pub evap: bool,
    pub ua: f64,
    /// conductance factor of the single-phase refrigerant parts
    pub ua1: f64,
    pub nseg: usize,
    /// internal volume [m³]
    pub vol: f64,
    pub sec: Sec,
    pub fan: FnSpec,
    pub t_in_fn: FnSpec,
    /// thermal network coupling of the heat interface
    pub ext: Option<usize>,
    // inputs of the solve
    pub t_sec: f64,
    pub fan_now: f64,
    // results
    /// heat into the refrigerant [W] (positive in evaporators)
    pub q: f64,
    pub h_in: f64,
    pub h_out: f64,
    pub out: Option<State>,
    pub t_sec_out: f64,
    pub mass: f64,
    /// dQ/dT_sec [W/K] for the implicit coupling to the thermal network
    pub g: f64,
    pub path: Vec<(f64, f64)>,
}

#[derive(Clone, Debug)]
pub enum VMode {
    /// thermostatic / electronic valve: superheat setpoint [K]
    Txv(f64),
    /// fixed orifice or capillary tube: C_d·A [m²]
    Orifice(f64),
    /// high-pressure control valve: pressure setpoint function [Pa]
    HighP(FnSpec),
}

#[derive(Clone, Debug)]
pub struct Valve {
    pub comp: String,
    pub mode: VMode,
    pub p_set: f64,
    // results
    pub inlet: Option<State>,
    pub outlet: Option<State>,
    /// equivalent flow area C_d·A [m²]
    pub cda: f64,
}

#[derive(Clone, Debug)]
pub struct Ihx {
    pub comp: String,
    pub eps: f64,
    pub q: f64,
    pub hot_in: (f64, f64),
    pub cold_in: (f64, f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Elem {
    Hx(usize),
    Valve,
    Receiver(usize),
    Accum(usize),
    IhxHot(usize),
    IhxCold(usize),
}

#[derive(Clone, Copy, Debug)]
pub enum EtaV {
    Const(f64),
    /// clearance ratio, polytropic exponent of the re-expansion, factor (leakage, suction heating)
    Clearance(f64, f64, f64),
}

#[derive(Clone, Copy, Debug)]
pub enum HiClosure {
    Subcool(f64),
    /// refrigerant charge [kg] of the heat exchangers
    Charge(f64),
}

#[derive(Clone, Debug)]
pub struct Compressor {
    pub comp: String,
    /// displacement [m³/rev]
    pub disp: f64,
    pub eta_v: EtaV,
    pub eta_is: f64,
    pub f_loss: f64,
    pub eta_motor: f64,
    /// speed of the solve [rpm]
    pub n: f64,
    // results
    pub mdot: f64,
    pub p_shaft: f64,
    pub torque: f64,
    pub eta_v_now: f64,
    pub dis: Option<State>,
    pub suc: Option<State>,
}

/// One refrigerant loop.
pub struct Loop {
    pub fluid: Arc<Fluid>,
    pub comp: Compressor,
    pub seq: Vec<Elem>,
    pub hxs: Vec<Hx>,
    pub valve: Valve,
    pub receivers: Vec<(String, Option<State>)>,
    pub accums: Vec<(String, Option<State>)>,
    pub ihx: Vec<Ihx>,
    pub closure: HiClosure,
    /// evaporator whose outlet superheat a thermostatic valve controls
    pub bulb: Option<usize>,
    /// last condenser before the valve (subcooling closure)
    pub last_cond: Option<usize>,
    /// unknowns: ln p_low, ln p_high, h_suction / HS, IHX duties / QS
    pub x: Vec<f64>,
    pub started: bool,
    pub p_low: f64,
    pub p_high: f64,
    pub residual: f64,
    pub iterations: usize,
    pub charge: f64,
    /// compression path (p, h) of the last solve
    pub comp_path: Vec<(f64, f64)>,
}

fn norm(r: &[f64]) -> f64 {
    r.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Dense linear solve with partial pivoting; None when singular.
fn gauss(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let piv = (k..n).max_by(|&i, &j| a[i][k].abs().partial_cmp(&a[j][k].abs()).unwrap_or(std::cmp::Ordering::Equal))?;
        if a[piv][k].abs() < 1e-14 {
            return None;
        }
        a.swap(k, piv);
        b.swap(k, piv);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - s) / a[k][k];
    }
    Some(x)
}

impl Hx {
    /// Conductance of one segment spanning the enthalpies h0 → h1: the two-phase part of the interval at
    /// UA, the single-phase parts at the factor (continuous as the segment crosses the saturation lines).
    fn ua_seg(&self, f: &Fluid, p: f64, h0: f64, h1: f64) -> f64 {
        let base = self.ua / self.nseg as f64;
        if p >= f.pc {
            return base * self.ua1;
        }
        let sat = f.sat(p);
        let (lo, hi) = (h0.min(h1), h0.max(h1));
        let frac = if hi - lo < 1e-6 {
            f64::from(u8::from(lo > sat.hl && lo < sat.hv))
        } else {
            ((hi.min(sat.hv) - lo.max(sat.hl)).max(0.0)) / (hi - lo)
        };
        base * (frac + (1.0 - frac) * self.ua1)
    }

    /// Heat into the refrigerant of one segment entered at enthalpy `h` with the secondary at `ts`
    /// (local for counter / parallel flow, the inlet for cross flow): (q, outlet enthalpy, mass, ε·C_min).
    ///
    /// ε-NTU of the segment with the refrigerant capacity rate ṁ·c_p,eff over the segment's predicted
    /// enthalpy interval (infinite while boiling / condensing), so single-phase parts approach but never
    /// cross the secondary temperature; everything is continuous as a segment crosses the dome edge.
    fn segment(&self, f: &Fluid, p: f64, h: f64, mdot: f64, ts: f64, c_sec: f64) -> (f64, f64, f64, f64) {
        let n = self.nseg as f64;
        let c_s = match self.sec {
            Sec::Wall => f64::INFINITY,
            Sec::Stream { arr, .. } => {
                if arr == Arr::Cross {
                    c_sec / n
                } else {
                    c_sec
                }
            }
        };
        let s0 = f.state(p, h);
        let dt = ts - s0.t;
        // predictor with the two-phase conductance and an infinite refrigerant capacity
        let ua_full = self.ua / n;
        let k_pred = if c_s.is_finite() { if c_s > 1e-12 { c_s * (1.0 - (-ua_full / c_s).exp()) } else { 0.0 } } else { ua_full };
        let h1 = h + k_pred * dt / mdot;
        let s1 = f.state(p, h1);
        let dtr = (s1.t - s0.t).abs();
        let c_r = if dtr > 1e-9 { mdot * (h1 - h).abs() / dtr } else { f64::INFINITY };
        let ua = self.ua_seg(f, p, h, h1);
        let (c_min, c_max) = if c_r < c_s { (c_r, c_s) } else { (c_s, c_r) };
        let k = if !c_min.is_finite() {
            ua
        } else if c_min <= 1e-12 {
            0.0
        } else {
            let ntu = ua / c_min;
            let cr = if c_max.is_finite() { c_min / c_max } else { 0.0 };
            let eps = if (1.0 - cr).abs() < 1e-6 {
                ntu / (1.0 + ntu)
            } else {
                let e = (-ntu * (1.0 - cr)).exp();
                (1.0 - e) / (1.0 - cr * e)
            };
            eps * c_min
        };
        let mut q = k * dt;
        // safety: never beyond the secondary temperature
        let se = f.state(p, h + q / mdot);
        if (q > 0.0 && se.t > ts) || (q < 0.0 && se.t < ts) {
            let hc = f.h_pt(p, ts);
            q = if q > 0.0 { q.min(mdot * (hc - h).max(0.0)) } else { q.max(mdot * (hc - h).min(0.0)) };
        }
        let mass = self.vol / n * f.rho_charge(&f.state(p, h + 0.5 * q / mdot));
        (q, h + q / mdot, mass, k)
    }

    /// One pass along the segments with the secondary at `ts0` at the refrigerant inlet:
    /// (outlet enthalpy, duty, mass, secondary temperature at the refrigerant outlet, conductance dQ/dT_sec).
    ///
    /// The conductance of the segments already is effectiveness based (k = ε·C_min ≤ C_sec). Cross flow and a
    /// wall secondary: every segment sees the inlet temperature, the conductances add. A stream through the
    /// segments in series (counter / parallel flow): a change of its inlet temperature reaches the outlet
    /// decayed by Π(1 − k/C_sec), so dQ/dT_sec = C_sec·(1 − Π(1 − k/C_sec)).
    #[allow(clippy::too_many_arguments)]
    fn pass(&self, f: &Fluid, p: f64, h_in: f64, mdot: f64, ts0: f64, c_sec: f64, mut path: Option<&mut Vec<(f64, f64)>>) -> (f64, f64, f64, f64, f64) {
        let arr = match self.sec {
            Sec::Stream { arr, .. } => Some(arr),
            Sec::Wall => None,
        };
        let (mut h, mut ts, mut m, mut q, mut g) = (h_in, ts0, 0.0, 0.0, 0.0);
        let mut surv = 1.0;
        for _ in 0..self.nseg {
            let local = if matches!(arr, Some(Arr::Counter | Arr::Parallel)) { ts } else { ts0 };
            let (dq, hn, dm, k) = self.segment(f, p, h, mdot, local, c_sec);
            h = hn;
            m += dm;
            q += dq;
            g += k;
            if matches!(arr, Some(Arr::Counter | Arr::Parallel)) && c_sec > 1e-9 {
                surv *= (1.0 - k / c_sec).clamp(0.0, 1.0);
            }
            match arr {
                // counter flow: marching against the secondary, which lost dq on its way through the segment
                Some(Arr::Counter) => ts += dq / c_sec,
                Some(Arr::Parallel) => ts -= dq / c_sec,
                _ => {}
            }
            if let Some(pp) = path.as_deref_mut() {
                pp.push((p, h));
            }
        }
        if matches!(arr, Some(Arr::Counter | Arr::Parallel)) {
            g = if c_sec > 1e-9 { c_sec * (1.0 - surv) } else { 0.0 };
        }
        (h, q, m, ts, g)
    }

    /// March from (p, h_in): returns the outlet enthalpy; duty, mass, secondary outlet temperature and the
    /// linear conductance go into `self` (and the path and outlet state when `rec`).
    fn march(&mut self, f: &Fluid, p: f64, h_in: f64, mdot: f64, rec: bool) -> f64 {
        let ts_in = self.t_sec;
        let (c_sec, arr) = match self.sec {
            Sec::Stream { c, arr } => (c * self.fan_now.max(0.0), Some(arr)),
            Sec::Wall => (f64::INFINITY, None),
        };
        self.h_in = h_in;
        let mut path = std::mem::take(&mut self.path);
        path.clear();
        path.push((p, h_in));
        let (h_out, q, m, ts_out, g) = match arr {
            Some(Arr::Counter) if c_sec > 1e-9 => {
                // shoot the secondary outlet temperature (at the refrigerant inlet) so the secondary enters at ts_in
                let t_r = f.state(p, h_in).t;
                let (lo, hi) = (ts_in.min(t_r) - 1.0, ts_in.max(t_r) + 1.0);
                let tso = super::fluid::root(&|tso: f64| self.pass(f, p, h_in, mdot, tso, c_sec, None).3 - ts_in, lo, hi, 1e-5);
                let r = self.pass(f, p, h_in, mdot, tso, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, tso, r.4)
            }
            Some(Arr::Counter | Arr::Parallel) => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, if arr == Some(Arr::Parallel) { r.3 } else { ts_in }, r.4)
            }
            Some(Arr::Cross) => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, if c_sec > 1e-9 { ts_in - r.1 / c_sec } else { ts_in }, r.4)
            }
            None => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, ts_in, r.4)
            }
        };
        self.path = path;
        self.q = q;
        self.mass = m;
        self.t_sec_out = ts_out;
        self.g = g;
        self.h_out = h_out;
        if rec {
            self.out = Some(f.state(p, h_out));
        }
        h_out
    }

    /// Superheat at the outlet (negative inside the dome: enthalpy deficit over 2 kJ/(kg·K)).
    fn superheat(&self, f: &Fluid, p: f64, h: f64) -> f64 {
        let sat = f.sat(p);
        if h >= sat.hv {
            f.state(p, h).t - sat.t
        } else {
            (h - sat.hv) / 2000.0
        }
    }

    fn subcooling(&self, f: &Fluid, p: f64, h: f64) -> f64 {
        let sat = f.sat(p);
        if h <= sat.hl {
            sat.t - f.state(p, h).t
        } else {
            -(h - sat.hl) / 2000.0
        }
    }
}

impl Compressor {
    pub(super) fn eta_v_at(&self, pr: f64) -> f64 {
        match self.eta_v {
            EtaV::Const(e) => e,
            EtaV::Clearance(c, n, k) => k * (1.0 - c * (pr.max(1.0).powf(1.0 / n.max(0.5)) - 1.0)),
        }
        .clamp(0.02, 1.0)
    }
}

impl Loop {
    /// Verifies that the loop's low-side and high-side pressure closures are uniquely specified
    /// (so no residual equation is dropped or overwritten in [`Loop::eval`]).
    pub fn check_closures(&self) -> Result<(), String> {
        let low_closures = self.accums.len() + usize::from(!matches!(self.valve.mode, VMode::HighP(_)));
        if low_closures != 1 {
            return Err(if !self.accums.is_empty() && !matches!(self.valve.mode, VMode::HighP(_)) {
                "a thermostatic / orifice valve and a suction accumulator both fix the low pressure: remove one (or use a high-pressure control valve)".into()
            } else if self.accums.len() > 1 {
                "multiple suction accumulators fix the low pressure twice: keep one".into()
            } else {
                "a high-pressure control valve needs a suction accumulator to fix the low pressure".into()
            });
        }
        let high_closures = self.receivers.len() + usize::from(matches!(self.valve.mode, VMode::HighP(_)));
        if high_closures > 1 {
            return Err("the high pressure is fixed twice (receivers / high-pressure control valve): keep one".into());
        }
        Ok(())
    }

    /// Whether the compressor runs (solvable cycle).
    pub fn running(&self) -> bool {
        self.comp.n > 1.0 && self.comp.disp > 0.0
    }

    /// Starting point of the Newton iteration from the secondary temperatures.
    pub fn initial_guess(&mut self) {
        let f = self.fluid.clone();
        let t_lo = self.hxs.iter().filter(|h| h.evap).map(|h| h.t_sec).fold(f64::INFINITY, f64::min);
        let t_hi = self.hxs.iter().filter(|h| !h.evap).map(|h| h.t_sec).fold(f64::NEG_INFINITY, f64::max);
        let t_lo = if t_lo.is_finite() { t_lo } else { 273.15 };
        // condensing guess above the evaporating guess even when the high-side secondary is the colder one
        let t_hi = if t_hi.is_finite() { t_hi } else { 308.15 }.max(t_lo - 4.0);
        let pl = f.psat((t_lo - 8.0).min(f.tc - 2.0)).max(f.p_min * 1.05);
        let ph = match &self.valve.mode {
            VMode::HighP(_) => self.valve.p_set,
            _ => {
                if t_hi + 10.0 < f.tc - 1.0 {
                    f.psat(t_hi + 10.0)
                } else {
                    1.3 * f.pc
                }
            }
        }
        .max(pl * 1.5)
        .min(f.p_max * 0.95);
        let sat = f.sat(pl);
        let hs = f.h_pt(pl, sat.t + 5.0);
        self.x = vec![pl.ln(), ph.ln(), hs / HS];
        self.x.extend(self.ihx.iter().map(|_| 0.0));
    }

    fn clamp(&self, x: &mut [f64]) {
        let f = &self.fluid;
        let lo = (f.p_min * 1.02).ln();
        let hi = (f.p_max * 0.98).ln();
        x[0] = x[0].clamp(lo, hi - 0.02);
        x[1] = x[1].clamp(x[0] + 0.002, hi);
        let (hmin, hmax) = f.h_range(x[0].exp());
        x[2] = x[2].clamp(hmin / HS, hmax / HS);
    }

    /// Residuals at the unknowns `x` (and the results of the state when `rec`).
    fn eval(&mut self, x: &[f64], rec: bool) -> Vec<f64> {
        let f = self.fluid.clone();
        let (pl, ph, hs) = (x[0].exp(), x[1].exp(), x[2] * HS);
        let qk: Vec<f64> = x[3..].iter().map(|v| v * QS).collect();
        let suc = f.state(pl, hs);
        let c = &mut self.comp;
        let eta_v = c.eta_v_at(ph / pl);
        let mdot = (eta_v * suc.rho() * c.disp * c.n / 60.0).max(1e-12);
        let h2s = f.h_ps(ph, suc.s);
        let w = (h2s - hs) / c.eta_is.max(0.05);
        let h2 = hs + (1.0 - c.f_loss) * w;
        if rec {
            c.mdot = mdot;
            c.eta_v_now = eta_v;
            c.p_shaft = mdot * w;
            c.suc = Some(suc);
            c.dis = Some(f.state(ph, h2));
            self.comp_path = (0..=8)
                .map(|i| {
                    let p = (pl.ln() + (ph.ln() - pl.ln()) * i as f64 / 8.0).exp();
                    let hsi = f.h_ps(p, suc.s);
                    (p, hs + (1.0 - c.f_loss) * (hsi - hs) / c.eta_is.max(0.05))
                })
                .collect();
        }
        let (mut r_low, mut r_high) = (f64::NAN, f64::NAN);
        let mut r_ihx = vec![0.0; self.ihx.len()];
        let mut h = h2;
        let mut p = ph;
        let mut mass = 0.0;
        let seq = self.seq.clone();
        for e in &seq {
            match *e {
                Elem::Hx(i) => {
                    h = self.hxs[i].march(&f, p, h, mdot, rec);
                    mass += self.hxs[i].mass;
                }
                Elem::Valve => {
                    let st = f.state(p, h);
                    match &self.valve.mode {
                        VMode::Orifice(cda) => {
                            debug_assert!(r_low.is_nan(), "low-side closure equation overwritten by orifice");
                            let m_v = cda * (2.0 * st.rho() * (ph - pl).max(0.0)).sqrt();
                            r_low = (m_v - mdot) / mdot.max(1e-6);
                        }
                        VMode::HighP(_) => {
                            debug_assert!(r_high.is_nan(), "high-side closure equation overwritten by high-pressure valve");
                            r_high = (ph - self.valve.p_set) / self.valve.p_set;
                        }
                        VMode::Txv(_) => {}
                    }
                    if rec {
                        self.valve.inlet = Some(st);
                        self.valve.outlet = Some(f.state(pl, h));
                        self.valve.cda = mdot / (2.0 * st.rho() * (ph - pl).max(1.0)).sqrt();
                    }
                    p = pl;
                }
                Elem::Receiver(k) => {
                    debug_assert!(r_high.is_nan(), "high-side closure equation overwritten by receiver");
                    let sat = f.sat(p);
                    r_high = (h - sat.hl) / HS * 10.0;
                    h = sat.hl;
                    if rec {
                        self.receivers[k].1 = Some(f.state(p, h));
                    }
                }
                Elem::Accum(k) => {
                    debug_assert!(r_low.is_nan(), "low-side closure equation overwritten by accumulator");
                    let sat = f.sat(p);
                    r_low = (h - sat.hv) / HS * 10.0;
                    h = sat.hv;
                    if rec {
                        self.accums[k].1 = Some(f.state(p, h));
                    }
                }
                Elem::IhxHot(k) => {
                    self.ihx[k].hot_in = (p, h);
                    h -= qk[k] / mdot;
                }
                Elem::IhxCold(k) => {
                    self.ihx[k].cold_in = (p, h);
                    h += qk[k] / mdot;
                }
            }
        }
        let r_loop = (h - hs) / HS * 10.0;
        if let VMode::Txv(sh) = self.valve.mode
            && let Some(b) = self.bulb {
                debug_assert!(r_low.is_nan(), "low-side closure equation overwritten by TXV");
                let hb = self.hxs[b].h_out;
                r_low = (self.hxs[b].superheat(&f, pl, hb) - sh) / 10.0;
            }
        if r_high.is_nan() {
            r_high = match self.closure {
                HiClosure::Subcool(sc) => match self.last_cond {
                    Some(c) => {
                        let hc = self.hxs[c].h_out;
                        (self.hxs[c].subcooling(&f, ph, hc) - sc) / 10.0
                    }
                    None => 0.0,
                },
                HiClosure::Charge(m) => (mass - m) / m.max(1e-6),
            };
        }
        for k in 0..self.ihx.len() {
            let ix = &self.ihx[k];
            let (ph_, hh) = ix.hot_in;
            let (pc_, hc) = ix.cold_in;
            let (th, tcold) = (f.state(ph_, hh).t, f.state(pc_, hc).t);
            let dh_hot = hh - f.h_pt(ph_, tcold);
            let dh_cold = f.h_pt(pc_, th) - hc;
            let qmax = mdot * dh_hot.min(dh_cold).max(0.0);
            r_ihx[k] = (qk[k] - self.ihx[k].eps * qmax) / QS;
            if rec {
                self.ihx[k].q = qk[k];
            }
        }
        if rec {
            self.p_low = pl;
            self.p_high = ph;
            self.charge = mass;
        }
        let mut r = vec![r_loop, r_low, r_high];
        r.extend(r_ihx);
        r.iter_mut().for_each(|v| {
            if !v.is_finite() {
                *v = 1e3;
            }
        });
        r
    }

    /// Solves the cycle at the current inputs (secondary temperatures, speed, setpoints), warm-started
    /// from the last state; when that fails, once more from the initial guess. Returns the residual norm.
    pub fn solve(&mut self) -> f64 {
        let warm = self.started && self.x.len() == 3 + self.ihx.len();
        if !warm {
            self.initial_guess();
        }
        let x0 = self.x.clone();
        let (x, nr, it) = self.newton(x0);
        let (x, nr, it) = if warm && nr > 1e-3 {
            self.initial_guess();
            let x1 = self.x.clone();
            let (xb, nb, ib) = self.newton(x1);
            if nb < nr { (xb, nb, it + ib) } else { (x, nr, it + ib) }
        } else {
            (x, nr, it)
        };
        self.eval(&x, true);
        self.x = x;
        self.started = true;
        self.residual = nr;
        self.iterations = it;
        nr
    }

    /// Damped Newton iteration from `x`: (solution, residual norm, iterations).
    fn newton(&mut self, x0: Vec<f64>) -> (Vec<f64>, f64, usize) {
        let mut x = x0;
        self.clamp(&mut x);
        let n = x.len();
        let mut r = self.eval(&x, false);
        let mut nr = norm(&r);
        let mut it = 0;
        // finite-difference step: fine, coarser after a stalled line search (kinks of the heat exchanger marches)
        let mut fd = 1e-6;
        while it < 60 && nr > 1e-8 {
            it += 1;
            let mut jac = vec![vec![0.0; n]; n];
            for k in 0..n {
                let mut xk = x.clone();
                let d = fd * (1.0 + x[k].abs());
                xk[k] += d;
                let rk = self.eval(&xk, false);
                for i in 0..n {
                    jac[i][k] = (rk[i] - r[i]) / d;
                }
            }
            let Some(mut dx) = gauss(jac, r.iter().map(|v| -v).collect()) else { break };
            // step limits: 25 % in pressure, 30 kJ/kg in enthalpy
            let mut s = 1.0f64;
            s = s.min(0.25 / dx[0].abs().max(1e-12)).min(0.25 / dx[1].abs().max(1e-12)).min(0.3 / dx[2].abs().max(1e-12));
            dx.iter_mut().for_each(|v| *v *= s);
            let mut lam = 1.0;
            let mut best: Option<(Vec<f64>, Vec<f64>, f64)> = None;
            for _ in 0..12 {
                let mut xn: Vec<f64> = x.iter().zip(&dx).map(|(a, b)| a + lam * b).collect();
                self.clamp(&mut xn);
                let rn = self.eval(&xn, false);
                let nn = norm(&rn);
                if best.as_ref().is_none_or(|b| nn < b.2) {
                    best = Some((xn.clone(), rn.clone(), nn));
                }
                if nn < (1.0 - 1e-4 * lam) * nr {
                    break;
                }
                lam *= 0.5;
            }
            let (xn, rn, nn) = best.unwrap();
            if nn >= nr {
                if fd < 1e-4 {
                    fd = 1e-4;
                    continue;
                }
                if nr < 1e-5 {
                    break;
                }
            } else {
                fd = 1e-6;
            }
            x = xn;
            r = rn;
            nr = nn;
        }
        (x, nr, it)
    }

    /// Compressor stopped: no flow, pressures equalized at the saturation pressure of the mean
    /// secondary temperature, no heat exchanged.
    pub fn idle(&mut self) {
        let f = self.fluid.clone();
        let n = self.hxs.len().max(1) as f64;
        let t_m: f64 = self.hxs.iter().map(|h| h.t_sec).sum::<f64>() / n;
        let p = f.psat(t_m.min(f.tc - 0.5));
        self.p_low = p;
        self.p_high = p;
        let c = &mut self.comp;
        c.mdot = 0.0;
        c.p_shaft = 0.0;
        c.torque = 0.0;
        c.eta_v_now = 0.0;
        for h in self.hxs.iter_mut() {
            h.q = 0.0;
            h.g = 0.0;
            h.t_sec_out = h.t_sec;
            h.out = Some(f.state(p, f.h_pt(p, h.t_sec)));
        }
        for ix in self.ihx.iter_mut() {
            ix.q = 0.0;
        }
        if let HiClosure::Charge(m) = self.closure {
            self.charge = m;
        }
    }
}


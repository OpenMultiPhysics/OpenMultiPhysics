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
    /// moist-air coil: humidity of the entering air and the frost resistance (None: dry air stream)
    pub moist: Option<super::frost::Moist>,
    /// latent part of the heat into the refrigerant [W] (the condensation heat of the air's moisture)
    pub q_lat: f64,
    /// tube and fin geometry (volume and pressure drop of the design cycle)
    pub geo: Option<super::hxgeom::Geom>,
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
    /// electronic expansion valve (stepper and characteristic); its mode is `Txv` with the setpoint of the moment
    pub eev: Option<super::eev::Eev>,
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
    /// performance map (AHRI 540 polynomials) instead of the displacement and efficiency model
    pub map: Option<super::ahri::Map>,
    /// isentropic efficiency of the last solve (that of the map's operating point for a mapped compressor)
    pub eta_is_now: f64,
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

/// Cached converged quasi-steady cycle inputs and unscaled solution snapshot so repeated steps
/// with identical operating inputs (within `1e-12` relative tolerance) reuse the solved cycle in
/// zero Newton iterations.
#[derive(Clone, Debug)]
pub(crate) struct CycleCache {
    inputs: CycleInputs,
    snap: CycleSnapshot,
}

#[derive(Clone, Debug)]
struct HxInput {
    t_sec: f64,
    fan_now: f64,
    ua: f64,
    moist: Option<(f64, f64, f64, f64)>,
}

#[derive(Clone, Debug)]
struct CycleInputs {
    speed_rpm: f64,
    valve_tag: u8,
    valve_val: f64,
    closure_tag: u8,
    closure_val: f64,
    hxs: Vec<HxInput>,
}

#[inline]
fn approx_eq_rel(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs());
    if scale == 0.0 { true } else { (a - b).abs() <= 1e-12 * scale }
}

impl CycleInputs {
    fn matches(&self, other: &Self) -> bool {
        if self.valve_tag != other.valve_tag
            || self.closure_tag != other.closure_tag
            || self.hxs.len() != other.hxs.len()
            || !approx_eq_rel(self.speed_rpm, other.speed_rpm)
            || !approx_eq_rel(self.valve_val, other.valve_val)
            || !approx_eq_rel(self.closure_val, other.closure_val)
        {
            return false;
        }
        for (a, b) in self.hxs.iter().zip(&other.hxs) {
            if !approx_eq_rel(a.t_sec, b.t_sec)
                || !approx_eq_rel(a.fan_now, b.fan_now)
                || !approx_eq_rel(a.ua, b.ua)
            {
                return false;
            }
            match (a.moist, b.moist) {
                (None, None) => {}
                (Some(ma), Some(mb)) => {
                    if !approx_eq_rel(ma.0, mb.0)
                        || !approx_eq_rel(ma.1, mb.1)
                        || !approx_eq_rel(ma.2, mb.2)
                        || !approx_eq_rel(ma.3, mb.3)
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
struct HxSnap {
    h_in: f64,
    h_out: f64,
    q: f64,
    q_lat: f64,
    mass: f64,
    t_sec_out: f64,
    g: f64,
    out: Option<State>,
    path: Vec<(f64, f64)>,
}

#[derive(Clone, Debug)]
struct CycleSnapshot {
    x: Vec<f64>,
    p_low: f64,
    p_high: f64,
    residual: f64,
    charge: f64,
    comp_path: Vec<(f64, f64)>,
    mdot: f64,
    eta_v_now: f64,
    eta_is_now: f64,
    p_shaft: f64,
    suc: Option<State>,
    dis: Option<State>,
    hxs: Vec<HxSnap>,
    valve_inlet: Option<State>,
    valve_outlet: Option<State>,
    valve_cda: f64,
    receivers: Vec<Option<State>>,
    accums: Vec<Option<State>>,
    ihx: Vec<(f64, (f64, f64), (f64, f64))>,
}

pub(super) fn norm(r: &[f64]) -> f64 {
    r.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Dense linear solve with partial pivoting; None when singular.
pub(super) fn gauss(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let piv =
            (k..n).max_by(|&i, &j| a[i][k].abs().partial_cmp(&a[j][k].abs()).unwrap_or(std::cmp::Ordering::Equal))?;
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
    ///
    /// A heat flow that would carry the refrigerant across a saturation line (superheated vapor that starts
    /// to condense, two-phase refrigerant that dries out or becomes subcooled, ...) splits the segment at the
    /// line: the part up to it uses the fraction φ of the segment's area that brings it there, the rest the
    /// remaining area with the refrigerant temperature at the line (and, for counter / parallel flow, the
    /// secondary temperature after the first part; in cross flow each part gets its area's share of the
    /// segment's stream, see `seg_q`). Without the split the inlet difference of one zone
    /// drives the next one too (the hot superheated vapor drives condensation), and the duty of the segment
    /// jumps by that excess when the secondary temperature crosses the saturation temperature: the
    /// counter-flow shooting then has no root and the cycle Newton iteration stalls at a pinch.
    fn segment(&self, f: &Fluid, p: f64, h: f64, mdot: f64, ts: f64, c_sec: f64) -> (f64, f64, f64, f64, f64) {
        let n = self.nseg as f64;
        let (c_s, arr) = match self.sec {
            Sec::Wall => (f64::INFINITY, None),
            Sec::Stream { arr, .. } => (if arr == Arr::Cross { c_sec / n } else { c_sec }, Some(arr)),
        };
        let s0 = f.state(p, h);
        // predictor with the two-phase conductance and an infinite refrigerant capacity
        let ua_full = self.ua / n;
        let k_pred = if c_s.is_finite() {
            if c_s > 1e-12 { c_s * (1.0 - (-ua_full / c_s).exp()) } else { 0.0 }
        } else {
            ua_full
        };
        // moist air: the latent potential (condensation / frost) adds to the temperature difference
        let dlat = match (&self.moist, self.sec) {
            (Some(m), Sec::Stream { .. }) => m.wet(ts, s0.t, k_pred, n).0,
            _ => 0.0,
        };
        let ts = ts + dlat;
        let dt = ts - s0.t;
        let (mut q, mut k) = self.seg_q(f, p, h, s0.t, mdot, ts, c_s, 1.0);
        // a heat flow that carries the refrigerant across a saturation line: split the segment there
        if p < f.pc && mdot > 1e-12 && dt.abs() > 1e-12 {
            let sat = f.sat(p);
            let (mut hc, mut tc, mut tsc, mut rest, mut acc, mut split) = (h, s0.t, ts, 1.0, 0.0, false);
            for _ in 0..3 {
                let (qc, _) = self.seg_q(f, p, hc, tc, mdot, tsc, c_s, rest);
                // the next saturation line in the direction of the heat flow (vapor line, then liquid line
                // when cooling; liquid line, then vapor line when heating)
                let tol = 1e-9 * hc.abs().max(1e3);
                let edge = if dt < 0.0 {
                    [(sat.hv, sat.t), (sat.hl, sat.tl)].into_iter().find(|e| e.0 < hc - tol)
                } else {
                    [(sat.hl, sat.tl), (sat.hv, sat.t)].into_iter().find(|e| e.0 > hc + tol)
                };
                let Some((he, te)) = edge.filter(|e| (qc - mdot * (e.0 - hc)) * dt > 0.0 && (e.1 - tsc) * dt < 0.0)
                else {
                    acc += qc;
                    break;
                };
                // area fraction of the part up to the line (the duty grows with the area)
                let q1 = mdot * (he - hc);
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..30 {
                    let m = 0.5 * (lo + hi);
                    if (self.seg_q(f, p, hc, tc, mdot, tsc, c_s, m * rest).0 - q1) * dt > 0.0 {
                        hi = m;
                    } else {
                        lo = m;
                    }
                }
                acc += q1;
                rest *= 1.0 - 0.5 * (lo + hi);
                tsc = match arr {
                    Some(Arr::Counter) if c_s > 1e-12 => tsc + q1 / c_s,
                    Some(Arr::Parallel) if c_s > 1e-12 => tsc - q1 / c_s,
                    _ => tsc,
                };
                (hc, tc, split) = (he, te, true);
                if (tsc - tc) * dt <= 0.0 || rest <= 1e-12 {
                    break;
                }
            }
            if split {
                q = acc;
                k = (q / dt).max(0.0);
            }
        }
        // safety: never beyond the secondary inlet temperature of the segment
        let c_s_lim = match self.sec {
            Sec::Stream { c, arr: Arr::Counter } => c * self.fan_now.max(0.0),
            _ => f64::INFINITY,
        };
        let ts_lim = if c_s_lim.is_finite() && c_s_lim > 1e-12 { ts + q / c_s_lim } else { ts };
        let se = f.state(p, h + q / mdot);
        if (q > 0.0 && se.t > ts_lim) || (q < 0.0 && se.t < ts_lim) {
            let hc = f.h_pt(p, ts_lim);
            q = if q > 0.0 { q.min(mdot * (hc - h).max(0.0)) } else { q.max(mdot * (hc - h).min(0.0)) };
        }
        let mass = self.vol / n * f.rho_charge(&f.state(p, h + 0.5 * q / mdot));
        let ql = if q > 0.0 && dt > 1e-12 { (q * dlat / dt).clamp(0.0, q) } else { 0.0 };
        (q, h + q / mdot, mass, k, ql)
    }

    /// ε-NTU heat flow into the refrigerant (and ε·C_min) of the fraction `frac` of a segment's area,
    /// entered at enthalpy `h` (temperature `t0`) with the secondary at `ts` (capacity rate `c_s` of the
    /// whole segment, infinite for a wall), with the refrigerant capacity rate and conductance of the
    /// inlet's zone (subcooled, two-phase or superheated), without the limit at the secondary temperature.
    ///
    /// In cross flow the secondary passes the segment's area once, in parallel: the fraction `frac` of the
    /// area sees the same fraction of the segment's stream, so its capacity rate is `frac`·`c_s` (and the
    /// parts of a split segment never heat or cool the stream past the refrigerant temperature). In counter
    /// and parallel flow the whole stream passes the parts in series (`c_s` for each, with the secondary
    /// temperature carried from one part to the next by `segment`).
    fn seg_q(&self, f: &Fluid, p: f64, h: f64, t0: f64, mdot: f64, ts: f64, c_s: f64, frac: f64) -> (f64, f64) {
        let ua_full = self.ua / self.nseg as f64 * frac;
        let c_s = if matches!(self.sec, Sec::Stream { arr: Arr::Cross, .. }) { c_s * frac } else { c_s };
        let k_pred = if c_s.is_finite() {
            if c_s > 1e-12 { c_s * (1.0 - (-ua_full / c_s).exp()) } else { 0.0 }
        } else {
            ua_full
        };
        let dt = ts - t0;
        let mut h1 = h + k_pred * dt / mdot;
        // the capacity rate and the conductance are those of the zone of the inlet: the predicted interval
        // ends at the next saturation line (the segment is split there, see `segment`)
        if p < f.pc {
            let sat = f.sat(p);
            let tol = 1e-9 * h.abs().max(1e3);
            h1 = if dt < 0.0 {
                [sat.hv, sat.hl].into_iter().find(|e| *e < h - tol).map_or(h1, |e| h1.max(e))
            } else {
                [sat.hl, sat.hv].into_iter().find(|e| *e > h + tol).map_or(h1, |e| h1.min(e))
            };
        }
        let s1 = f.state(p, h1);
        let dtr = (s1.t - t0).abs();
        let c_r = if dtr > 1e-9 { mdot * (h1 - h).abs() / dtr } else { f64::INFINITY };
        let ua = self.ua_seg(f, p, h, h1) * frac;
        let (c_min, c_max) = if c_r < c_s { (c_r, c_s) } else { (c_s, c_r) };
        let is_parallel = matches!(self.sec, Sec::Stream { arr: Arr::Parallel, .. });
        let is_counter = matches!(self.sec, Sec::Stream { arr: Arr::Counter, .. });
        let k = if !c_min.is_finite() {
            ua
        } else if c_min <= 1e-12 {
            0.0
        } else {
            let ntu = ua / c_min;
            let cr = if c_max.is_finite() { c_min / c_max } else { 0.0 };
            let eps = if is_parallel {
                (1.0 - (-ntu * (1.0 + cr)).exp()) / (1.0 + cr)
            } else if (1.0 - cr).abs() < 1e-6 {
                ntu / (1.0 + ntu)
            } else {
                let e = (-ntu * (1.0 - cr)).exp();
                (1.0 - e) / (1.0 - cr * e)
            };
            eps * c_min
        };
        // In counterflow, `ts` is the secondary OUTLET temperature of this segment (`T_{s,in} = ts + q/c_s`),
        // so solving `q = k * (ts + q/c_s - t0)` gives `q = k / (1 - k/c_s) * (ts - t0)`.
        let q = if is_counter && c_s.is_finite() && c_s > 1e-12 {
            k / (1.0 - k / c_s).max(1e-12) * dt
        } else {
            k * dt
        };
        (q, k)
    }

    /// One pass along the segments with the secondary at `ts0` at the refrigerant inlet:
    /// (outlet enthalpy, duty, mass, secondary temperature at the refrigerant outlet, conductance dQ/dT_sec).
    ///
    /// The conductance of the segments already is effectiveness based (k = ε·C_min ≤ C_sec). Cross flow and a
    /// wall secondary: every segment sees the inlet temperature, the conductances add. A stream through the
    /// segments in series (counter / parallel flow): a change of its inlet temperature reaches the outlet
    /// decayed by Π(1 − k/C_sec), so dQ/dT_sec = C_sec·(1 − Π(1 − k/C_sec)).
    fn pass(
        &self,
        f: &Fluid,
        p: f64,
        h_in: f64,
        mdot: f64,
        ts0: f64,
        c_sec: f64,
        mut path: Option<&mut Vec<(f64, f64)>>,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let arr = match self.sec {
            Sec::Stream { arr, .. } => Some(arr),
            Sec::Wall => None,
        };
        let (mut h, mut ts, mut m, mut q, mut g, mut lat) = (h_in, ts0, 0.0, 0.0, 0.0, 0.0);
        let mut surv = 1.0;
        for _ in 0..self.nseg {
            let local = if matches!(arr, Some(Arr::Counter | Arr::Parallel)) { ts } else { ts0 };
            let (dq, hn, dm, k, dql) = self.segment(f, p, h, mdot, local, c_sec);
            h = hn;
            m += dm;
            q += dq;
            g += k;
            lat += dql;
            if matches!(arr, Some(Arr::Counter | Arr::Parallel)) && c_sec > 1e-9 {
                surv *= (1.0 - k / c_sec).clamp(0.0, 1.0);
            }
            if c_sec > 1e-12 {
                match arr {
                    // counter flow: marching against the secondary, which lost dq on its way through the segment
                    Some(Arr::Counter) => ts += (dq - dql) / c_sec,
                    Some(Arr::Parallel) => ts -= (dq - dql) / c_sec,
                    _ => {}
                }
            }
            if let Some(pp) = path.as_deref_mut() {
                pp.push((p, h));
            }
        }
        if matches!(arr, Some(Arr::Counter | Arr::Parallel)) {
            g = if c_sec > 1e-9 { c_sec * (1.0 - surv) } else { 0.0 };
        }
        (h, q, m, ts, g, lat)
    }

    /// March from (p, h_in): returns the outlet enthalpy; duty, mass, secondary outlet temperature and the
    /// linear conductance go into `self` (and the path and outlet state when `rec`).
    pub(super) fn march(&mut self, f: &Fluid, p: f64, h_in: f64, mdot: f64, rec: bool) -> f64 {
        let ts_in = self.t_sec;
        let (c_sec, arr) = match self.sec {
            Sec::Stream { c, arr } => (c * self.fan_now.max(0.0), Some(arr)),
            Sec::Wall => (f64::INFINITY, None),
        };
        self.h_in = h_in;
        let mut path = std::mem::take(&mut self.path);
        path.clear();
        path.push((p, h_in));
        let (h_out, q, m, ts_out, g, lat) = match arr {
            Some(Arr::Counter) if c_sec > 1e-9 => {
                // shoot the secondary outlet temperature (at the refrigerant inlet) so the secondary enters at
                // ts_in; tight tolerance: at large NTU the outlet enthalpy is sensitive to the shot temperature,
                // and a looser one leaves noise in the cycle residuals that stalls the finite-difference Newton
                let t_r = f.state(p, h_in).t;
                let (lo, hi) = (ts_in.min(t_r) - 1.0, ts_in.max(t_r) + 1.0);
                let tso = super::fluid::root(
                    &|tso: f64| self.pass(f, p, h_in, mdot, tso, c_sec, None).3 - ts_in,
                    lo,
                    hi,
                    1e-9,
                );
                let r = self.pass(f, p, h_in, mdot, tso, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, tso, r.4, r.5)
            }
            Some(Arr::Counter | Arr::Parallel) => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, if arr == Some(Arr::Parallel) { r.3 } else { ts_in }, r.4, r.5)
            }
            Some(Arr::Cross) => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, if c_sec > 1e-9 { ts_in - (r.1 - r.5) / c_sec } else { ts_in }, r.4, r.5)
            }
            None => {
                let r = self.pass(f, p, h_in, mdot, ts_in, c_sec, if rec { Some(&mut path) } else { None });
                (r.0, r.1, r.2, ts_in, r.4, r.5)
            }
        };
        self.path = path;
        self.q = q;
        self.q_lat = lat;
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
        if h >= sat.hv { f.state(p, h).t - sat.t } else { (h - sat.hv) / 2000.0 }
    }

    pub(super) fn subcooling(&self, f: &Fluid, p: f64, h: f64) -> f64 {
        let sat = f.sat(p);
        if h <= sat.hl {
            // below the bubble point (the dew point `sat.t` for blends with glide)
            sat.tl - f.state(p, h).t
        } else {
            -(h - sat.hl) / 2000.0
        }
    }
}

impl Compressor {
    /// Mass flow [kg/s], specific work [J/kg], volumetric efficiency and isentropic efficiency of the
    /// compressor at the suction state `suc` and the discharge pressure `p_d` [Pa], at the speed `n`.
    ///
    /// Displacement model: ṁ = η_v·ρ_suc·V_d·n, w = (h_2s − h_1)/η_is. Map: ṁ and the power from the AHRI 540
    /// polynomials (speed and suction density corrected), w = P/ṁ, η_is = (h_2s − h_1)/w and the volumetric
    /// efficiency ṁ/(ρ_suc·V_d·n) of the displacement given for reference.
    pub(super) fn flow_work(&self, f: &Fluid, suc: &State, p_d: f64) -> (f64, f64, f64, f64) {
        let h2s = f.h_ps(p_d, suc.s);
        match &self.map {
            None => {
                let eta_v = self.eta_v_at(p_d / suc.p);
                let mdot = eta_v * suc.rho() * self.disp * self.n / 60.0;
                (mdot, (h2s - suc.h) / self.eta_is.max(0.05), eta_v, self.eta_is)
            }
            Some(m) => {
                let (mdot, power) = m.at(f, suc, p_d, self.n);
                let w_s = (h2s - suc.h).max(1e-3);
                let w = if mdot > 1e-12 { (power / mdot).max(0.2 * w_s) } else { w_s / self.eta_is.max(0.05) };
                let swept = suc.rho() * self.disp * m.scale.max(1e-12) * self.n / 60.0;
                let eta_v = if swept > 1e-12 { (mdot / swept).clamp(0.0, 1.0) } else { 0.0 };
                (mdot, w, eta_v, (w_s / w).clamp(0.05, 1.0))
            }
        }
    }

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
        let (mdot, w, eta_v, eta_is) = c.flow_work(&f, &suc, ph);
        let mdot = mdot.max(1e-12);
        let h2 = hs + (1.0 - c.f_loss) * w;
        if rec {
            c.mdot = mdot;
            c.eta_v_now = eta_v;
            c.eta_is_now = eta_is;
            c.p_shaft = mdot * w;
            c.suc = Some(suc);
            c.dis = Some(f.state(ph, h2));
            self.comp_path = (0..=8)
                .map(|i| {
                    let p = (pl.ln() + (ph.ln() - pl.ln()) * i as f64 / 8.0).exp();
                    let hsi = f.h_ps(p, suc.s);
                    (p, hs + (1.0 - c.f_loss) * (hsi - hs) / eta_is.max(0.05))
                })
                .collect();
        }
        let (mut r_low, mut r_high) = (f64::NAN, f64::NAN);
        let mut r_ihx = vec![0.0; self.ihx.len()];
        let mut h = h2;
        let mut p = ph;
        let mut mass = 0.0;
        for idx in 0..self.seq.len() {
            match self.seq[idx] {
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
                            debug_assert!(
                                r_high.is_nan(),
                                "high-side closure equation overwritten by high-pressure valve"
                            );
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
            && let Some(b) = self.bulb
        {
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

    fn capture_inputs(&self) -> CycleInputs {
        let (valve_tag, valve_val) = match self.valve.mode {
            VMode::Txv(sh) => (0u8, sh),
            VMode::Orifice(cda) => (1u8, cda),
            VMode::HighP(_) => (2u8, self.valve.p_set),
        };
        let (closure_tag, closure_val) = match self.closure {
            HiClosure::Subcool(sc) => (0u8, sc),
            HiClosure::Charge(m) => (1u8, m),
        };
        let hxs = self
            .hxs
            .iter()
            .map(|h| HxInput {
                t_sec: h.t_sec,
                fan_now: h.fan_now,
                ua: h.ua,
                moist: h.moist.map(|m| (m.w_in, m.p, m.cp, m.ua_fr)),
            })
            .collect();
        CycleInputs { speed_rpm: self.comp.n, valve_tag, valve_val, closure_tag, closure_val, hxs }
    }

    fn capture_snapshot(&self) -> CycleSnapshot {
        CycleSnapshot {
            x: self.x.clone(),
            p_low: self.p_low,
            p_high: self.p_high,
            residual: self.residual,
            charge: self.charge,
            comp_path: self.comp_path.clone(),
            mdot: self.comp.mdot,
            eta_v_now: self.comp.eta_v_now,
            eta_is_now: self.comp.eta_is_now,
            p_shaft: self.comp.p_shaft,
            suc: self.comp.suc,
            dis: self.comp.dis,
            hxs: self
                .hxs
                .iter()
                .map(|h| HxSnap {
                    h_in: h.h_in,
                    h_out: h.h_out,
                    q: h.q,
                    q_lat: h.q_lat,
                    mass: h.mass,
                    t_sec_out: h.t_sec_out,
                    g: h.g,
                    out: h.out,
                    path: h.path.clone(),
                })
                .collect(),
            valve_inlet: self.valve.inlet,
            valve_outlet: self.valve.outlet,
            valve_cda: self.valve.cda,
            receivers: self.receivers.iter().map(|(_, s)| *s).collect(),
            accums: self.accums.iter().map(|(_, s)| *s).collect(),
            ihx: self.ihx.iter().map(|ix| (ix.q, ix.hot_in, ix.cold_in)).collect(),
        }
    }

    fn restore_snapshot(&mut self, snap: &CycleSnapshot) {
        self.x.clone_from(&snap.x);
        self.started = true;
        self.p_low = snap.p_low;
        self.p_high = snap.p_high;
        self.residual = snap.residual;
        self.iterations = 0;
        self.charge = snap.charge;
        self.comp_path.clone_from(&snap.comp_path);
        self.comp.mdot = snap.mdot;
        self.comp.eta_v_now = snap.eta_v_now;
        self.comp.eta_is_now = snap.eta_is_now;
        self.comp.p_shaft = snap.p_shaft;
        self.comp.suc = snap.suc;
        self.comp.dis = snap.dis;
        for (h, hs) in self.hxs.iter_mut().zip(&snap.hxs) {
            h.h_in = hs.h_in;
            h.h_out = hs.h_out;
            h.q = hs.q;
            h.q_lat = hs.q_lat;
            h.mass = hs.mass;
            h.t_sec_out = hs.t_sec_out;
            h.g = hs.g;
            h.out = hs.out;
            h.path.clone_from(&hs.path);
        }
        self.valve.inlet = snap.valve_inlet;
        self.valve.outlet = snap.valve_outlet;
        self.valve.cda = snap.valve_cda;
        for (r, &s) in self.receivers.iter_mut().zip(&snap.receivers) {
            r.1 = s;
        }
        for (a, &s) in self.accums.iter_mut().zip(&snap.accums) {
            a.1 = s;
        }
        for (ix, &(q, hi, ci)) in self.ihx.iter_mut().zip(&snap.ihx) {
            ix.q = q;
            ix.hot_in = hi;
            ix.cold_in = ci;
        }
    }

    /// Solves the cycle using `cache`: if all operating inputs match the last converged solve
    /// within `1e-12` relative tolerance, restores the cached unscaled solution in zero iterations.
    /// Returns `(residual_norm, cache_hit)`.
    pub(crate) fn solve_cached(&mut self, cache: &mut Option<CycleCache>) -> (f64, bool) {
        let inputs = self.capture_inputs();
        if let Some(c) = cache.as_ref()
            && c.inputs.matches(&inputs)
        {
            self.restore_snapshot(&c.snap);
            return (c.snap.residual, true);
        }
        let nr = self.solve();
        if nr.is_finite() && nr <= 1e-5 && self.p_high > self.p_low {
            *cache = Some(CycleCache { inputs, snap: self.capture_snapshot() });
        }
        (nr, false)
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

    /// Likely cause of an unconverged solve, for the warning (empty when none of the known limits applies).
    ///
    /// * Subcooling closure near the critical pressure: the condenser outlet cannot be subcooled below the
    ///   critical pressure (an undersized condenser for the compressor at its secondary temperature, or a
    ///   transcritical cycle), so the closure has no subcritical root.
    /// * No lift: the high-side pressure came down to the low-side one (the high-side secondary is not
    ///   warmer than the low-side one), outside the range of a vapor-compression cycle.
    pub fn hint(&self) -> String {
        let f = &self.fluid;
        let subcool = matches!(self.closure, HiClosure::Subcool(_))
            && self.receivers.is_empty()
            && !matches!(self.valve.mode, VMode::HighP(_));
        if subcool && self.p_high > 0.95 * f.pc {
            format!(
                "; the condensing pressure ({:.1} bar) reached the critical pressure ({:.1} bar) before the condenser outlet was subcooled: the condenser is too small for the compressor at its secondary temperature (or the cycle is transcritical: use a gas cooler with a high-pressure control valve)",
                self.p_high / 1e5,
                f.pc / 1e5
            )
        } else if self.p_high < 1.05 * self.p_low {
            format!(
                "; the high pressure ({:.2} bar) came down to the low pressure ({:.2} bar): the high-side secondary is not warmer than the low-side one, so the cycle has no lift",
                self.p_high / 1e5,
                self.p_low / 1e5
            )
        } else {
            String::new()
        }
    }

    /// Whether a heat exchanger has positive conductance and (for a stream secondary) positive
    /// secondary capacity rate ṁ·c_p·f_fan [W/K].
    fn hx_active(hx: &Hx) -> bool {
        if hx.ua <= 1e-12 {
            return false;
        }
        match hx.sec {
            Sec::Wall => true,
            Sec::Stream { c, .. } => c * hx.fan_now.max(0.0) > 1e-12,
        }
    }

    /// Checks hard thermodynamic boundaries outside which no quasi-steady vapor-compression cycle
    /// can exist:
    /// * zero heat-transfer capability (UA = 0 or secondary capacity rate ṁ·c_p·f_fan = 0) on all
    ///   evaporators or on all condensers (so the required heat absorption or rejection is zero);
    /// * all active evaporators at or below the refrigerant's minimum saturation temperature
    ///   T_sat(p_min) [K] (second law: heat cannot enter the evaporator at any pressure p ≥ p_min).
    pub fn out_of_envelope(&self) -> Option<String> {
        let has_evap = self.hxs.iter().any(|h| h.evap);
        let has_cond = self.hxs.iter().any(|h| !h.evap);
        if has_evap && !self.hxs.iter().any(|h| h.evap && Self::hx_active(h)) {
            return Some("no active evaporator heat transfer (UA or secondary flow is zero)".into());
        }
        if has_cond && !self.hxs.iter().any(|h| !h.evap && Self::hx_active(h)) {
            return Some("no active condenser heat transfer (UA or secondary flow is zero)".into());
        }
        if has_evap {
            let t_min = self.fluid.tsat(self.fluid.p_min);
            let t_evap_max = self
                .hxs
                .iter()
                .filter(|h| h.evap && Self::hx_active(h))
                .map(|h| h.t_sec)
                .fold(f64::NEG_INFINITY, f64::max);
            if t_evap_max <= t_min {
                return Some(format!(
                    "evaporator secondary temperature ({t_evap_max:.1} K) is at or below the refrigerant minimum saturation temperature ({t_min:.1} K)"
                ));
            }
        }
        None
    }

    /// Relative First-Law energy imbalance of the quasi-steady cycle:
    /// |Q_cond − (Q_evap + (1 − f_loss)·P_shaft)| / max(|Q_cond|, |Q_evap + (1 − f_loss)·P_shaft|, P_shaft, 1 W).
    /// Vanishes for a converged closed loop (h_end = h_suc); stays non-zero when Newton fails to
    /// satisfy loop enthalpy closure.
    pub fn energy_imbalance(&self) -> f64 {
        let q_evap: f64 = self.hxs.iter().filter(|h| h.evap).map(|h| h.q).sum();
        let q_cond: f64 = self.hxs.iter().filter(|h| !h.evap).map(|h| -h.q).sum();
        let q_in = q_evap + (1.0 - self.comp.f_loss) * self.comp.p_shaft;
        let scale = q_cond.abs().max(q_in.abs()).max(self.comp.p_shaft.abs()).max(1.0);
        (q_cond - q_in).abs() / scale
    }

    /// Damped Newton iteration from `x`: (solution, residual norm, iterations).
    fn newton(&mut self, x0: Vec<f64>) -> (Vec<f64>, f64, usize) {
        let mut x = x0;
        self.clamp(&mut x);
        let n = x.len();
        let mut r = self.eval(&x, false);
        let mut nr = norm(&r);
        let mut best_sol = (x.clone(), nr);
        let mut it = 0;
        // finite-difference step: fine, coarser after a stalled line search (kinks of the heat exchanger marches)
        let mut fd = 1e-6;
        let mut stalls = 0usize;
        let mut xk = vec![0.0; n];
        while it < 60 && nr > 1e-8 {
            it += 1;
            let mut jac = vec![vec![0.0; n]; n];
            for k in 0..n {
                xk.copy_from_slice(&x);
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
            s = s
                .min(0.25 / dx[0].abs().max(1e-12))
                .min(0.25 / dx[1].abs().max(1e-12))
                .min(0.3 / dx[2].abs().max(1e-12));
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
            if nn < best_sol.1 {
                best_sol = (xn.clone(), nn);
            }
            if nn >= nr {
                if fd < 1e-4 {
                    fd = 1e-4;
                    continue;
                }
                if nr < 1e-5 {
                    break;
                }
                stalls += 1;
                if stalls >= 4 {
                    break;
                }
            } else {
                fd = 1e-6;
                if nn < 0.999 * nr {
                    stalls = 0;
                } else {
                    stalls += 1;
                    if stalls >= 6 {
                        break;
                    }
                }
            }
            x = xn;
            r = rn;
            nr = nn;
        }
        (best_sol.0, best_sol.1, it)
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
            h.q_lat = 0.0;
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

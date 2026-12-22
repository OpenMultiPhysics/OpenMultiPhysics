//! Power cycle (Rankine / organic Rankine) of one refrigerant loop, solved as a quasi-steady state.
//!
//! The loop is the ring of components from the feed pump's discharge back to its suction:
//! pump → [cold side of a recuperator] → evaporators (boiler, superheater) → turbine →
//! [hot side of the recuperator] → condensers → [receiver] → pump. The elements between the pump and the
//! turbine are on the high-pressure side, the others on the low-pressure side (pressure drops neglected).
//! Unknowns: the two pressures, the pump suction enthalpy and the heat duty of every recuperator. A march
//! around the ring from the pump suction state gives the residuals:
//!
//! * the enthalpy at the end of the ring equals the pump suction enthalpy (energy balance of the loop);
//! * the turbine passes the mass flow the pump delivers (this sets the high pressure, see below);
//! * low pressure: the liquid leaving a receiver is saturated, or the subcooling at the condenser outlet /
//!   the refrigerant charge of the heat exchangers equals the value set on the pump;
//! * recuperators: duty = ε · the maximum duty of the two inlet states.
//!
//! Turbine (Stodola's cone law for a multistage machine, Dixon & Hall, *Fluid Mechanics and Thermodynamics
//! of Turbomachinery*, ch. 8; Stodola, *Steam and Gas Turbines*, 1927). The swallowing capacity follows the
//! ellipse law with the inlet state and the outlet pressure
//!
//! ```text
//!   ṁ·√T_in / p_in = K·√(1 − (p_out/p_in)²)     (temperature form)
//!   ṁ / √(p_in·ρ_in) = K'·√(1 − (p_out/p_in)²)  (density form, real vapors close to the dome)
//! ```
//!
//! with K (K') fixed by one design point (ṁ_d, p_in,d, T_in,d, p_out,d). The pump flow is imposed, so the
//! high pressure is the one at which the turbine swallows it. The expansion is adiabatic with the isentropic
//! efficiency η_is (constant, or a parabola over the velocity ratio ν = u/√(2Δh_s) of the wheel):
//! h_out = h_in − η_is·(h_in − h_out,s), P = ṁ·(h_in − h_out). The velocity ratio is scaled to its design
//! value ν/ν_d = (n/n_d)·√(Δh_s,d/Δh_s), so no blade geometry is needed, and η = η_d·(1 − c·(ν/ν_d − 1)²).
//!
//! Feed pump: ṁ = η_v·ρ·V_d·n (displacement) or the quadratic head curve Δp = Δp_0·[(n/n_r)² − (Q/Q_max)²]
//! (centrifugal), shaft power ṁ·(h_2s − h_1)/η_is with h_2s the isentropic enthalpy at the discharge
//! pressure.
//!
//! The heat exchangers are those of the vapor-compression loops ([`Hx`], marched per segment with ε-NTU):
//! an evaporator heats the working fluid from a (sub-cooled) liquid, through boiling to superheated vapor,
//! from a hot stream (exhaust gas, thermal oil, hot water) or a wall; a condenser cools it against a
//! coolant. The system of residuals is solved by the same damped Newton method as the vapor-compression
//! cycle (finite-difference Jacobian), warm-started from the last state.

use super::cycle::{HS, Hx, Ihx, QS, gauss, norm};
use super::fluid::{Fluid, State};
use std::sync::Arc;

/// Feed pump performance model.
#[derive(Clone, Copy, Debug)]
pub enum PumpPerf {
    /// ṁ = η_v·ρ_suc·V_d·n: displacement [m³/rev] and volumetric efficiency
    Displacement { disp: f64, eta_v: f64 },
    /// centrifugal pump: shut-off pressure rise [Pa], free-delivery volume flow [m³/s], both at the rated
    /// speed [rpm]; Δp = Δp_0·[(n/n_r)² − (Q/Q_max)²]
    Head { dp0: f64, q_max: f64, n_ref: f64 },
}

/// Feed pump of a power cycle (the owner of the loop).
#[derive(Clone, Debug)]
pub struct Pump {
    pub comp: String,
    pub perf: PumpPerf,
    /// overall isentropic efficiency: shaft power = ṁ·(h_2s − h_1)/η_is
    pub eta_is: f64,
    /// motor efficiency (electrical input = shaft power / η for a speed-driven pump)
    pub eta_motor: f64,
    /// speed of the solve [rpm]
    pub n: f64,
    // results
    pub mdot: f64,
    pub p_shaft: f64,
    pub torque: f64,
    pub suc: Option<State>,
    pub dis: Option<State>,
}

impl Pump {
    /// Mass flow [kg/s] and specific work [J/kg] of the pump at the suction state `suc` and the discharge
    /// pressure `p_d` [Pa], at the speed `n`.
    pub(super) fn flow_work(&self, f: &Fluid, suc: &State, p_d: f64) -> (f64, f64) {
        let w = self.ideal_work(f, suc, p_d) / self.eta_is.max(0.05);
        let mdot = match self.perf {
            PumpPerf::Displacement { disp, eta_v } => eta_v * suc.rho() * disp * self.n / 60.0,
            PumpPerf::Head { dp0, q_max, n_ref } => {
                let r = self.n / n_ref.max(1.0);
                let dp = (p_d - suc.p).max(0.0);
                suc.rho() * q_max * (r * r - dp / dp0.max(1.0)).max(0.0).sqrt()
            }
        };
        (mdot, w)
    }
}

impl Pump {
    /// Isentropic specific work [J/kg] from the suction state to the discharge pressure `p_d`. A liquid is
    /// compressed with the mean specific volume of its two ends, w_s = ½(v_1 + v_2)·Δp (v_2 at the
    /// incompressible end enthalpy): the isentropic enthalpy of the property table cannot resolve the small
    /// entropy change of a liquid. Anything else (supercritical suction) follows the table, h_2s − h_1.
    pub(super) fn ideal_work(&self, f: &Fluid, suc: &State, p_d: f64) -> f64 {
        let dp = (p_d - suc.p).max(0.0);
        if suc.sub && suc.x <= 0.0 {
            let v2 = f.state(p_d, suc.h + suc.v * dp).v;
            0.5 * (suc.v + v2) * dp
        } else {
            (f.h_ps(p_d, suc.s) - suc.h).max(0.0)
        }
    }
}

/// Form of Stodola's law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stodola {
    /// ṁ·√T_in / p_in = K·√(1 − (p_out/p_in)²)
    Temperature,
    /// ṁ / √(p_in·ρ_in) = K·√(1 − (p_out/p_in)²)
    Density,
}

/// Isentropic efficiency model of the turbine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TurbEta {
    Const,
    /// η = η_d·(1 − c·(ν/ν_d − 1)²) over the velocity ratio, with the curvature c
    VelRatio(f64),
}

/// Turbine / expander of a power cycle.
#[derive(Clone, Debug)]
pub struct Turbine {
    pub comp: String,
    // design point of the swallowing law
    pub mdot_d: f64,
    pub p_in_d: f64,
    pub t_in_d: f64,
    pub rho_in_d: f64,
    pub p_out_d: f64,
    pub form: Stodola,
    /// isentropic efficiency at the design point
    pub eta_d: f64,
    pub eta_kind: TurbEta,
    /// design speed [rpm] and isentropic enthalpy drop [J/kg] of the design point
    pub n_d: f64,
    pub dh_s_d: f64,
    /// outlet quality below which the wet expansion is reported (0: never)
    pub x_wet: f64,
    /// speed of the solve [rpm]
    pub n: f64,
    // results
    pub mdot: f64,
    pub power: f64,
    pub torque: f64,
    pub eta_now: f64,
    pub dh_s: f64,
    pub inlet: Option<State>,
    pub outlet: Option<State>,
}

impl Turbine {
    /// Turbine whose swallowing law and isentropic enthalpy drop come from the design point
    /// (ṁ_d, p_in,d, T_in,d, p_out,d) with the properties of `f`. Errors: the design point is no expansion.
    #[allow(clippy::too_many_arguments)]
    pub fn design(
        comp: &str,
        f: &Fluid,
        mdot_d: f64,
        p_in_d: f64,
        t_in_d: f64,
        p_out_d: f64,
        form: Stodola,
        eta_d: f64,
        eta_kind: TurbEta,
        n_d: f64,
        x_wet: f64,
    ) -> Result<Self, String> {
        if !(mdot_d > 0.0) || !(p_in_d > 0.0) || !(t_in_d > 0.0) {
            return Err("the design mass flow, inlet pressure and inlet temperature must be positive".into());
        }
        if !(p_out_d > 0.0 && p_out_d < p_in_d) {
            return Err("the design outlet pressure must lie below the design inlet pressure".into());
        }
        if p_in_d > f.p_max || p_out_d < f.p_min {
            return Err(format!(
                "the design pressures ({:.3} to {:.3} bar) lie outside the property table of {} ({:.4} to {:.1} bar)",
                p_out_d / 1e5,
                p_in_d / 1e5,
                f.name,
                f.p_min / 1e5,
                f.p_max / 1e5
            ));
        }
        let h_in = f.h_pt(p_in_d, t_in_d);
        let st = f.state(p_in_d, h_in);
        let dh_s_d = h_in - f.h_ps(p_out_d, st.s);
        if !(dh_s_d > 0.0) {
            return Err(format!(
                "the design point has no isentropic enthalpy drop ({:.1} bar, {:.1} K to {:.2} bar): check the inlet state against the saturation temperature ({:.1} K at {:.1} bar)",
                p_in_d / 1e5,
                t_in_d,
                p_out_d / 1e5,
                st.tsat,
                p_in_d / 1e5
            ));
        }
        Ok(Self {
            comp: comp.to_string(),
            mdot_d,
            p_in_d,
            t_in_d,
            rho_in_d: st.rho(),
            p_out_d,
            form,
            eta_d: eta_d.clamp(0.05, 1.0),
            eta_kind,
            n_d: n_d.max(1.0),
            dh_s_d,
            x_wet,
            n: 0.0,
            mdot: 0.0,
            power: 0.0,
            torque: 0.0,
            eta_now: 0.0,
            dh_s: 0.0,
            inlet: None,
            outlet: None,
        })
    }

    /// Mass flow [kg/s] the turbine swallows at the inlet state and the outlet pressure `p_out` (Stodola).
    pub fn swallow(&self, inlet: &State, p_out: f64) -> f64 {
        let ell = |p_in: f64, p_o: f64| {
            let pr = (p_o / p_in).clamp(0.0, 1.0);
            (1.0 - pr * pr).max(0.0).sqrt()
        };
        let k = match self.form {
            Stodola::Temperature => (inlet.p / self.p_in_d) * (self.t_in_d / inlet.t.max(1.0)).sqrt(),
            Stodola::Density => ((inlet.p * inlet.rho()) / (self.p_in_d * self.rho_in_d)).sqrt(),
        };
        self.mdot_d * k * ell(inlet.p, p_out) / ell(self.p_in_d, self.p_out_d)
    }

    /// Isentropic efficiency at the isentropic enthalpy drop `dh_s` [J/kg] and the speed `self.n`.
    pub fn eta_at(&self, dh_s: f64) -> f64 {
        match self.eta_kind {
            TurbEta::Const => self.eta_d,
            TurbEta::VelRatio(c) => {
                let x = (self.n / self.n_d) * (self.dh_s_d / dh_s.max(1e-6)).sqrt();
                (self.eta_d * (1.0 - c * (x - 1.0) * (x - 1.0))).clamp(0.0, 1.0)
            }
        }
    }

    /// Adiabatic expansion from `inlet` to `p_out`: (swallowed mass flow [kg/s], outlet enthalpy [J/kg],
    /// isentropic efficiency, isentropic enthalpy drop [J/kg]).
    pub(super) fn expand(&self, f: &Fluid, inlet: &State, p_out: f64) -> (f64, f64, f64, f64) {
        let dh_s = (inlet.h - f.h_ps(p_out, inlet.s)).max(0.0);
        let eta = self.eta_at(dh_s);
        (self.swallow(inlet, p_out), inlet.h - eta * dh_s, eta, dh_s)
    }
}

/// Element of a power loop in flow order from the pump discharge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PElem {
    Hx(usize),
    Turbine,
    Receiver(usize),
    /// hot side of a recuperator (turbine exhaust)
    IhxHot(usize),
    /// cold side of a recuperator (pump discharge liquid)
    IhxCold(usize),
}

/// How the low pressure is fixed when no receiver is in the loop.
#[derive(Clone, Copy, Debug)]
pub enum LowClosure {
    /// subcooling [K] of the liquid leaving the last condenser
    Subcool(f64),
    /// refrigerant charge [kg] of the heat exchangers
    Charge(f64),
}

/// One power loop.
pub struct PowerLoop {
    pub fluid: Arc<Fluid>,
    pub pump: Pump,
    pub turbine: Turbine,
    pub seq: Vec<PElem>,
    pub hxs: Vec<Hx>,
    pub receivers: Vec<(String, Option<State>)>,
    pub ihx: Vec<Ihx>,
    pub closure: LowClosure,
    /// last condenser before the pump (subcooling closure)
    pub last_cond: Option<usize>,
    /// unknowns: ln p_low, ln p_high, h_pump_suction / HS, recuperator duties / QS
    pub x: Vec<f64>,
    pub started: bool,
    pub p_low: f64,
    pub p_high: f64,
    pub residual: f64,
    pub iterations: usize,
    pub charge: f64,
    /// compression path (p, h) of the pump and expansion path of the turbine in the last solve
    pub pump_path: Vec<(f64, f64)>,
    pub turb_path: Vec<(f64, f64)>,
}

impl PowerLoop {
    /// Verifies the low-pressure closure is uniquely specified.
    pub fn check_closures(&self) -> Result<(), String> {
        if self.receivers.len() > 1 {
            return Err("multiple receivers fix the low pressure twice: keep one".into());
        }
        Ok(())
    }

    /// Whether the pump runs (solvable cycle).
    pub fn running(&self) -> bool {
        self.pump.n > 1.0
    }

    /// Heat into the working fluid in the evaporators (boiler, superheater) [W].
    pub fn q_in(&self) -> f64 {
        self.hxs.iter().filter(|h| h.evap).map(|h| h.q).filter(|q| q.is_finite()).sum()
    }

    /// Heat rejected in the condensers [W].
    pub fn q_out(&self) -> f64 {
        self.hxs.iter().filter(|h| !h.evap).map(|h| -h.q).filter(|q| q.is_finite()).sum()
    }

    /// Net shaft power: turbine minus pump [W].
    pub fn p_net(&self) -> f64 {
        let (t, p) = (self.turbine.power, self.pump.p_shaft);
        if t.is_finite() && p.is_finite() { t - p } else { 0.0 }
    }

    /// Starting point of the Newton iteration from the secondary temperatures: the pump flow fixes the high
    /// pressure through the swallowing law of the turbine, below the saturation pressure of the hot source.
    pub fn initial_guess(&mut self) {
        let f = self.fluid.clone();
        let t_src = self.hxs.iter().filter(|h| h.evap).map(|h| h.t_sec).fold(f64::NEG_INFINITY, f64::max);
        let t_snk = self.hxs.iter().filter(|h| !h.evap).map(|h| h.t_sec).fold(f64::INFINITY, f64::min);
        let t_src = if t_src.is_finite() { t_src } else { 400.0 };
        let t_snk = if t_snk.is_finite() { t_snk } else { 300.0 }.min(t_src - 5.0);
        let pl = f.psat((t_snk + 8.0).min(f.tc - 2.0)).max(f.p_min * 1.05);
        let sat = f.sat(pl);
        let hs = f.h_pt(pl, (sat.tl - 3.0).max(f.t_min + 1.0));
        let suc = f.state(pl, hs);
        let t_ev = (t_src - 12.0).max(t_snk + 5.0);
        let (m, _) = self.pump.flow_work(&f, &suc, f.psat(t_ev.min(f.tc - 2.0)).max(pl * 2.0));
        let tur = &self.turbine;
        let form = match tur.form {
            Stodola::Temperature => (tur.t_in_d / (t_ev + 5.0)).sqrt(),
            Stodola::Density => 1.0,
        };
        let mut ph = tur.p_in_d * m / tur.mdot_d * form;
        if t_src - 3.0 < f.tc - 1.0 {
            ph = ph.min(f.psat(t_src - 3.0));
        }
        let ph = ph.max(pl * 1.5).min(f.p_max * 0.95);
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
        let (mdot, w) = self.pump.flow_work(&f, &suc, ph);
        let mdot = mdot.max(1e-12);
        let h2 = hs + w;
        if rec {
            self.pump.mdot = mdot;
            self.pump.p_shaft = mdot * w;
            self.pump.suc = Some(suc);
            self.pump.dis = Some(f.state(ph, h2));
            let eta = self.pump.eta_is.max(0.05);
            self.pump_path = (0..=8)
                .map(|i| {
                    let p = (pl.ln() + (ph.ln() - pl.ln()) * i as f64 / 8.0).exp();
                    (p, if i == 8 { h2 } else { hs + suc.v * (p - pl) / eta })
                })
                .collect();
        }
        let (mut r_flow, mut r_low) = (f64::NAN, f64::NAN);
        let mut r_ihx = vec![0.0; self.ihx.len()];
        let (mut h, mut p) = (h2, ph);
        let mut mass = 0.0;
        for idx in 0..self.seq.len() {
            match self.seq[idx] {
                PElem::Hx(i) => {
                    h = self.hxs[i].march(&f, p, h, mdot, rec);
                    mass += self.hxs[i].mass;
                }
                PElem::Turbine => {
                    let inlet = f.state(p, h);
                    let (m_t, h_out, eta, dh_s) = self.turbine.expand(&f, &inlet, pl);
                    r_flow = (m_t - mdot) / mdot;
                    if rec {
                        let t = &mut self.turbine;
                        t.mdot = mdot;
                        t.eta_now = eta;
                        t.dh_s = dh_s;
                        t.power = mdot * (inlet.h - h_out);
                        t.inlet = Some(inlet);
                        t.outlet = Some(f.state(pl, h_out));
                        self.turb_path = (0..=8)
                            .map(|i| {
                                let pi = (ph.ln() + (pl.ln() - ph.ln()) * i as f64 / 8.0).exp();
                                (pi, inlet.h - eta * (inlet.h - f.h_ps(pi, inlet.s)))
                            })
                            .collect();
                    }
                    h = h_out;
                    p = pl;
                }
                PElem::Receiver(k) => {
                    debug_assert!(r_low.is_nan(), "low-pressure closure equation overwritten by receiver");
                    let sat = f.sat(p);
                    r_low = (h - sat.hl) / HS * 10.0;
                    h = sat.hl;
                    if rec {
                        self.receivers[k].1 = Some(f.state(p, h));
                    }
                }
                PElem::IhxHot(k) => {
                    self.ihx[k].hot_in = (p, h);
                    h -= qk[k] / mdot;
                }
                PElem::IhxCold(k) => {
                    self.ihx[k].cold_in = (p, h);
                    h += qk[k] / mdot;
                }
            }
        }
        let r_loop = (h - hs) / HS * 10.0;
        if r_low.is_nan() {
            r_low = match self.closure {
                LowClosure::Subcool(sc) => match self.last_cond {
                    Some(c) => {
                        let hc = self.hxs[c].h_out;
                        (self.hxs[c].subcooling(&f, pl, hc) - sc) / 10.0
                    }
                    None => 0.0,
                },
                LowClosure::Charge(m) => (mass - m) / m.max(1e-6),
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
        let mut r = vec![r_loop, r_low, r_flow];
        r.extend(r_ihx);
        r.iter_mut().for_each(|v| {
            if !v.is_finite() {
                *v = 1e3;
            }
        });
        r
    }

    /// Solves the cycle at the current inputs (secondary temperatures, speeds), warm-started from the last
    /// state; when that fails, once more from the initial guess. Returns the residual norm.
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
    pub fn hint(&self) -> String {
        let f = &self.fluid;
        if self.p_high < 1.05 * self.p_low {
            format!(
                "; the high pressure ({:.2} bar) came down to the low pressure ({:.2} bar): the turbine swallows the pump flow without a pressure ratio (check the design point of its swallowing law against the pump flow, and that the hot source is warmer than the coolant)",
                self.p_high / 1e5,
                self.p_low / 1e5
            )
        } else if self.p_high > 0.95 * f.p_max {
            format!(
                "; the high pressure ({:.1} bar) reached the upper limit of the property table of {} ({:.1} bar): the turbine passes too little for the pump flow (raise its design flow or lower the pump speed)",
                self.p_high / 1e5,
                f.name,
                f.p_max / 1e5
            )
        } else {
            String::new()
        }
    }

    /// Checks hard boundaries outside which no power cycle exists: no active evaporator or condenser, or a
    /// heat source that is not warmer than the coolant (second law).
    pub fn out_of_envelope(&self) -> Option<String> {
        use super::cycle::Sec;
        let active = |h: &Hx| {
            h.ua > 1e-12
                && match h.sec {
                    Sec::Wall => true,
                    Sec::Stream { c, .. } => c * h.fan_now.max(0.0) > 1e-12,
                }
        };
        if !self.hxs.iter().any(|h| h.evap && active(h)) {
            return Some("no active evaporator heat transfer (UA or secondary flow is zero)".into());
        }
        if !self.hxs.iter().any(|h| !h.evap && active(h)) {
            return Some("no active condenser heat transfer (UA or secondary flow is zero)".into());
        }
        let t_src = self.hxs.iter().filter(|h| h.evap && active(h)).map(|h| h.t_sec).fold(f64::NEG_INFINITY, f64::max);
        let t_snk = self.hxs.iter().filter(|h| !h.evap && active(h)).map(|h| h.t_sec).fold(f64::INFINITY, f64::min);
        if t_src <= t_snk {
            return Some(format!("the heat source ({t_src:.1} K) is not warmer than the coolant ({t_snk:.1} K)"));
        }
        None
    }

    /// Relative First-Law imbalance of the cycle: |Q_in + P_pump − Q_out − P_turbine| over the larger flow.
    pub fn energy_imbalance(&self) -> f64 {
        let lhs = self.q_in() + self.pump.p_shaft;
        let rhs = self.q_out() + self.turbine.power;
        let scale = lhs.abs().max(rhs.abs()).max(1.0);
        (lhs - rhs).abs() / scale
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

    /// Pump stopped: no flow, pressures equalized at the saturation pressure of the mean secondary
    /// temperature, no heat exchanged.
    pub fn idle(&mut self) {
        let f = self.fluid.clone();
        let n = self.hxs.len().max(1) as f64;
        let t_m: f64 = self.hxs.iter().map(|h| h.t_sec).sum::<f64>() / n;
        let p = f.psat(t_m.min(f.tc - 0.5));
        self.p_low = p;
        self.p_high = p;
        let c = &mut self.pump;
        c.mdot = 0.0;
        c.p_shaft = 0.0;
        c.torque = 0.0;
        c.suc = None;
        c.dis = None;
        let t = &mut self.turbine;
        t.mdot = 0.0;
        t.power = 0.0;
        t.torque = 0.0;
        t.eta_now = 0.0;
        t.dh_s = 0.0;
        t.inlet = None;
        t.outlet = None;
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
        if let LowClosure::Charge(m) = self.closure {
            self.charge = m;
        }
    }

    /// p–h path of the running cycle in flow order (closed at the pump suction state).
    pub fn diagram(&self) -> Vec<(f64, f64)> {
        let f = &self.fluid;
        let mut d: Vec<(f64, f64)> = self.pump_path.clone();
        let mdot = self.pump.mdot.max(1e-12);
        let mut h = d.last().map(|x| x.1).unwrap_or(0.0);
        let mut p = self.p_high;
        for e in &self.seq {
            match *e {
                PElem::Hx(i) => {
                    d.extend(self.hxs[i].path.iter().skip(1).copied());
                    h = self.hxs[i].h_out;
                }
                PElem::Turbine => {
                    d.extend(self.turb_path.iter().skip(1).copied());
                    p = self.p_low;
                    h = self.turb_path.last().map(|x| x.1).unwrap_or(h);
                }
                PElem::Receiver(_) => {
                    h = f.sat(p).hl;
                    d.push((p, h));
                }
                PElem::IhxHot(k) => {
                    h -= self.ihx[k].q / mdot;
                    d.push((p, h));
                }
                PElem::IhxCold(k) => {
                    h += self.ihx[k].q / mdot;
                    d.push((p, h));
                }
            }
        }
        if let Some(first) = self.pump_path.first() {
            d.push(*first);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::super::cycle::{Arr, Sec};
    use super::super::fluid;
    use super::*;
    use crate::model::FnSpec;

    fn test_hx(name: &str, evap: bool, ua: f64, sec: Sec, t_sec: f64) -> Hx {
        Hx {
            comp: name.into(),
            evap,
            ua,
            ua1: 0.6,
            nseg: 20,
            vol: 0.0,
            sec,
            fan: FnSpec::Const { v: 1.0 },
            t_in_fn: FnSpec::Const { v: t_sec },
            ext: None,
            t_sec,
            fan_now: 1.0,
            q: 0.0,
            h_in: 0.0,
            h_out: 0.0,
            out: None,
            t_sec_out: 0.0,
            mass: 0.0,
            g: 0.0,
            path: vec![],
            moist: None,
            q_lat: 0.0,
            geo: None,
        }
    }

    /// Turbine of the design point 15 bar / 400 K to 2 bar with R-1233zd(E).
    fn orc_turbine(f: &Fluid, kind: TurbEta, form: Stodola) -> Turbine {
        Turbine::design("T", f, 0.2, 15e5, 400.0, 2e5, form, 0.8, kind, 6000.0, 0.0).unwrap()
    }

    #[test]
    fn turbine_isentropic_drop_matches_the_tables() {
        let f = fluid::fluid("R-1233zd(E)").unwrap();
        let t = orc_turbine(&f, TurbEta::Const, Stodola::Temperature);
        let inlet = f.state(15e5, f.h_pt(15e5, 400.0));
        let (_, h_out, eta, dh_s) = t.expand(&f, &inlet, 2e5);
        // the isentropic outlet state has the inlet entropy (to the interpolation error of the table)
        let st_s = f.state(2e5, inlet.h - dh_s);
        assert!((st_s.s - inlet.s).abs() < 2.0, "ds = {} J/(kg K)", st_s.s - inlet.s);
        assert!(dh_s > 15e3 && dh_s < 60e3, "isentropic drop {dh_s} J/kg");
        assert!((eta - 0.8).abs() < 1e-12);
        assert!((h_out - (inlet.h - 0.8 * dh_s)).abs() < 1e-6);
        // the design isentropic drop is that of the design point
        assert!((t.dh_s_d - dh_s).abs() < 1e-6 * dh_s);
    }

    #[test]
    fn stodola_law_returns_the_design_flow_and_scales() {
        let f = fluid::fluid("R-1233zd(E)").unwrap();
        for form in [Stodola::Temperature, Stodola::Density] {
            let t = orc_turbine(&f, TurbEta::Const, form);
            let d = f.state(15e5, f.h_pt(15e5, 400.0));
            assert!((t.swallow(&d, 2e5) - 0.2).abs() < 1e-6, "{form:?}");
            // same pressure ratio at half the inlet pressure: the flow follows p_in (temperature form: also √T)
            let half = f.state(7.5e5, f.h_pt(7.5e5, 400.0));
            let m = t.swallow(&half, 1e5);
            if form == Stodola::Temperature {
                assert!((m - 0.1).abs() < 1e-6, "{m}");
            } else {
                assert!(m > 0.04 && m < 0.12, "{m}");
            }
            // the ellipse: no flow at p_out = p_in, choked flow limit at p_out = 0 above the design flow
            assert!(t.swallow(&d, 15e5).abs() < 1e-9);
            assert!(t.swallow(&d, 0.0) > 0.2);
            // the swallowing is a function of the pressure ratio of the ellipse, ṁ ∝ √(1 − π²)
            let pr = 0.5;
            let ratio = t.swallow(&d, pr * 15e5) / t.swallow(&d, 2e5);
            let want = (1.0 - pr * pr).sqrt() / (1.0 - (2.0f64 / 15.0).powi(2)).sqrt();
            assert!((ratio - want).abs() < 1e-9);
        }
    }

    #[test]
    fn velocity_ratio_efficiency_peaks_at_the_design_speed() {
        let f = fluid::fluid("R-1233zd(E)").unwrap();
        let mut t = orc_turbine(&f, TurbEta::VelRatio(1.0), Stodola::Temperature);
        let dh = t.dh_s_d;
        t.n = t.n_d;
        assert!((t.eta_at(dh) - 0.8).abs() < 1e-12);
        t.n = 0.5 * t.n_d;
        assert!((t.eta_at(dh) - 0.8 * 0.75).abs() < 1e-12);
        t.n = 0.0;
        assert!(t.eta_at(dh).abs() < 1e-12);
        // a larger enthalpy drop at the same speed lowers the velocity ratio
        t.n = t.n_d;
        assert!(t.eta_at(1.5 * dh) < 0.8);
    }

    /// Ideal steam Rankine cycle, saturated vapor at 8 MPa, saturated liquid at 10 kPa: η = 0.365 from
    /// steam-table values (Moran & Shapiro, example 8.1: 0.368 at 8 kPa).
    #[test]
    fn ideal_steam_rankine_cycle_efficiency() {
        let f = fluid::fluid("R-718 (IAPWS-95)").unwrap();
        let (p_hi, p_lo) = (8e6, 1e4);
        let sat_hi = f.sat(p_hi);
        let (h1, s1) = (sat_hi.hv, sat_hi.sv);
        let h2 = f.h_ps(p_lo, s1);
        let sat_lo = f.sat(p_lo);
        let h3 = sat_lo.hl;
        let h4 = h3 + sat_lo.vl * (p_hi - p_lo);
        let eta = ((h1 - h2) - (h4 - h3)) / (h1 - h4);
        assert!((eta - 0.365).abs() < 0.01, "ideal Rankine efficiency {eta}");
        // the textbook state points: h1 = 2758 kJ/kg, x2s = 0.679, wp = v (p2 - p1) ≈ 8.1 kJ/kg
        assert!((h1 / 1e3 - 2758.0).abs() < 8.0, "h1 = {}", h1 / 1e3);
        assert!(((h4 - h3) / 1e3 - 8.1).abs() < 1.0, "pump work {}", (h4 - h3) / 1e3);
        let x2 = (h2 - sat_lo.hl) / (sat_lo.hv - sat_lo.hl);
        assert!((x2 - 0.679).abs() < 0.01, "x2s = {x2}");
    }

    #[test]
    fn feed_pump_displacement_flow_and_work() {
        let f = fluid::fluid("R-1233zd(E)").unwrap();
        let pump = Pump {
            comp: "P".into(),
            perf: PumpPerf::Displacement { disp: 2e-6, eta_v: 0.9 },
            eta_is: 0.6,
            eta_motor: 0.9,
            n: 3000.0,
            mdot: 0.0,
            p_shaft: 0.0,
            torque: 0.0,
            suc: None,
            dis: None,
        };
        let suc = f.state(2e5, f.h_pt(2e5, 300.0));
        let (m, w) = pump.flow_work(&f, &suc, 15e5);
        assert!((m - 0.9 * suc.rho() * 2e-6 * 50.0).abs() < 1e-12);
        // liquid: w = v·Δp/η_is to the table's accuracy
        let w_ideal = suc.v * 13e5 / 0.6;
        assert!((w - w_ideal).abs() < 0.03 * w_ideal, "w = {w}, v dp/eta = {w_ideal}");
    }

    /// An organic Rankine cycle with R-1233zd(E): 150 °C oil heats it, 25 °C water cools it.
    #[test]
    fn orc_cycle_balances_energy_and_stays_below_carnot() {
        let f = fluid::fluid("R-1233zd(E)").unwrap();
        let turbine = orc_turbine(&f, TurbEta::Const, Stodola::Temperature);
        let pump = Pump {
            comp: "P".into(),
            perf: PumpPerf::Displacement { disp: 2.5e-6, eta_v: 0.95 },
            eta_is: 0.65,
            eta_motor: 0.9,
            n: 2000.0,
            mdot: 0.0,
            p_shaft: 0.0,
            torque: 0.0,
            suc: None,
            dis: None,
        };
        let evap = test_hx("Boiler", true, 3000.0, Sec::Stream { c: 1.0 * 2100.0, arr: Arr::Counter }, 423.15);
        let cond = test_hx("Condenser", false, 2500.0, Sec::Stream { c: 2.0 * 4180.0, arr: Arr::Counter }, 298.15);
        let mut lp = PowerLoop {
            fluid: f.clone(),
            pump,
            turbine,
            seq: vec![PElem::Hx(0), PElem::Turbine, PElem::Hx(1)],
            hxs: vec![evap, cond],
            receivers: vec![],
            ihx: vec![],
            closure: LowClosure::Subcool(3.0),
            last_cond: Some(1),
            x: vec![],
            started: false,
            p_low: 0.0,
            p_high: 0.0,
            residual: 0.0,
            iterations: 0,
            charge: 0.0,
            pump_path: vec![],
            turb_path: vec![],
        };
        lp.turbine.n = 6000.0;
        let r = lp.solve();
        assert!(r < 1e-5, "cycle residual {r}");
        assert!(lp.p_high > 2.0 * lp.p_low, "p_high {} p_low {}", lp.p_high, lp.p_low);
        // the turbine swallows the pump flow, energy balance of the loop
        assert!((lp.turbine.mdot - lp.pump.mdot).abs() < 1e-9);
        assert!(lp.energy_imbalance() < 1e-4, "imbalance {}", lp.energy_imbalance());
        let eta = lp.p_net() / lp.q_in();
        let carnot = 1.0 - 298.15 / 423.15;
        assert!(eta > 0.01 && eta < carnot, "thermal efficiency {eta} against Carnot {carnot}");
        // boiler outlet superheated, condenser outlet subcooled by the closure
        let out = lp.hxs[0].out.unwrap();
        assert!(out.x >= 1.0, "boiler outlet quality {}", out.x);
        assert!((lp.hxs[1].subcooling(&f, lp.p_low, lp.hxs[1].h_out) - 3.0).abs() < 1e-3);
    }
}

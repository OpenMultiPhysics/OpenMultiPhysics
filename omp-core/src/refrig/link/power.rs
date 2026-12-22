//! Power cycles (Rankine / organic Rankine) of a model: the loops owned by a `ref_pump`, built from the
//! `ref_*` components, solved at every study step (quasi-steady, see [`crate::refrig::rankine`]) with the
//! temperatures of the thermal network and the speeds of Chrono shafts, and coupled back through the heat
//! flows of the heat exchangers and the torques of the turbine (driving) and the pump (loading).

use super::{Drive, Settle, ctxe, cx_speed, make_hx, publish_heat, settle_debts};
use crate::assemble::Ctx;
use crate::model::{FnSpec, Project};
use crate::params::P;
use crate::refrig::cycle::Ihx;
use crate::refrig::rankine::{LowClosure, PElem, PowerLoop, Pump, PumpPerf, Stodola, TurbEta, Turbine};
use crate::refrig::{
    CLOSURES, PUMP_PERF, PWR_DRIVES, RefIhxParams, RefPumpParams, RefReceiverParams, RefTurbineParams, Role, STODOLA,
    TURB_ETA, Topo, fluid,
};
use std::collections::HashMap;
use std::f64::consts::PI;

/// One power loop with its drives and bookkeeping.
pub(super) struct PowerRt {
    pub(super) pl: PowerLoop,
    pump_drive: Drive,
    pump_rpm: FnSpec,
    pump_rpm_static: f64,
    pump_tau: f64,
    pump_n_eff: f64,
    /// (Chrono shaft, torque item)
    pump_shaft: Option<(i32, i32)>,
    turb_drive: Drive,
    turb_rpm: FnSpec,
    turb_rpm_static: f64,
    /// Speed of the turbine in the last step [rpm] (the model may evaluate it at a floor speed, see `step`).
    turb_n: f64,
    turb_shaft: Option<(i32, i32)>,
    // integrals over the run [J] and the time running / total [s]
    e_in: f64,
    e_turb: f64,
    e_pump: f64,
    e_out: f64,
    t_on: f64,
    t_total: f64,
    /// p–h path of the last running state
    diagram: Vec<(f64, f64)>,
    settle: Vec<Settle>,
    warned_wet: bool,
    warned_cav: bool,
}

/// Chrono shaft coupling of a component with a 'Shaft (shaft interface)' drive: (shaft, torque item), whose
/// reaction goes to the body wired to 'housing' (or the ground).
fn shaft_drive(
    cx: &mut Ctx,
    comp: u32,
    name: &str,
    drive: Drive,
    axis: [f64; 3],
    shaft_interfaces: &HashMap<(u32, String), i32>,
) -> Result<Option<(i32, i32)>, String> {
    let ce = ctxe(name);
    let gs = cx.ground_shaft_id();
    match (drive, shaft_interfaces.get(&(comp, "shaft".to_string()))) {
        (Drive::Shaft, Some(&sid)) if Some(sid) != gs => {
            let g = cx.reaction_shaft(comp, "housing", axis).map_err(&ce)?;
            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
            Ok(Some((sid, item)))
        }
        (Drive::Shaft, _) => Err(ce("the shaft drive needs a shaft wired to the 'shaft' interface".into())),
        _ => Ok(None),
    }
}

/// Builds the power loop `t` (owned by a feed pump).
pub(super) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    t: &Topo,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<PowerRt, String> {
    let pc = project.comp(t.comp).ok_or("missing pump")?;
    let p = P { comp: pc, project, case };
    let ce = ctxe(&pc.name);
    let pp = RefPumpParams::try_read(&p).map_err(&ce)?;
    let fl = fluid::fluid(&pp.fluid).map_err(&ce)?;
    let perf = if pp.perf == PUMP_PERF[0] {
        let disp = pp.disp * 1e-6;
        if disp <= 0.0 {
            return Err(ce("pump displacement must be positive".into()));
        }
        PumpPerf::Displacement { disp, eta_v: pp.eta_v.clamp(0.05, 1.0) }
    } else {
        PumpPerf::Head { dp0: pp.dp0.max(1e-3) * 1e5, q_max: pp.q_max.max(1e-9) * 1e-3, n_ref: pp.n_ref.max(1.0) }
    };
    let pump = Pump {
        comp: pc.name.clone(),
        perf,
        eta_is: pp.eta_is.clamp(0.05, 1.0),
        eta_motor: pp.eta_motor.clamp(0.05, 1.0),
        n: 0.0,
        mdot: 0.0,
        p_shaft: 0.0,
        torque: 0.0,
        suc: None,
        dis: None,
    };
    let mut seq = vec![];
    let mut hxs = vec![];
    let mut receivers = vec![];
    let mut ihx: Vec<Ihx> = vec![];
    let mut ihx_idx: HashMap<u32, usize> = HashMap::new();
    let mut last_cond = None;
    let mut turbine: Option<(Turbine, RefTurbineParams, u32)> = None;
    for (id, role) in &t.seq {
        let c = project.comp(*id).ok_or("missing component")?;
        let q = P { comp: c, project, case };
        let e = ctxe(&c.name);
        match role {
            Role::Hx => {
                let evap = c.kind == "ref_evaporator";
                hxs.push(make_hx(c, &q, evap, thermal)?);
                if !evap {
                    last_cond = Some(hxs.len() - 1);
                }
                seq.push(PElem::Hx(hxs.len() - 1));
            }
            Role::Turbine => {
                let tp = RefTurbineParams::try_read(&q).map_err(&e)?;
                let form = if tp.stodola == STODOLA[1] { Stodola::Density } else { Stodola::Temperature };
                let kind =
                    if tp.eta_model == TURB_ETA[1] { TurbEta::VelRatio(tp.c_nu.max(0.0)) } else { TurbEta::Const };
                let tb = Turbine::design(
                    &c.name,
                    &fl,
                    tp.mdot_d,
                    tp.p_in_d * 1e5,
                    tp.t_in_d,
                    tp.p_out_d * 1e5,
                    form,
                    tp.eta_is,
                    kind,
                    tp.rpm_d,
                    tp.x_wet.clamp(0.0, 1.0),
                )
                .map_err(&e)?;
                turbine = Some((tb, tp, c.id));
                seq.push(PElem::Turbine);
            }
            Role::Receiver => {
                RefReceiverParams::try_read(&q).map_err(&e)?;
                receivers.push((c.name.clone(), None));
                seq.push(PElem::Receiver(receivers.len() - 1));
            }
            Role::IhxHot | Role::IhxCold => {
                let ip = RefIhxParams::try_read(&q).map_err(&e)?;
                let k = *ihx_idx.entry(c.id).or_insert_with(|| {
                    ihx.push(Ihx {
                        comp: c.name.clone(),
                        eps: ip.eps.clamp(0.0, 1.0),
                        q: 0.0,
                        hot_in: (0.0, 0.0),
                        cold_in: (0.0, 0.0),
                    });
                    ihx.len() - 1
                });
                seq.push(if *role == Role::IhxHot { PElem::IhxHot(k) } else { PElem::IhxCold(k) });
            }
            Role::Valve | Role::Accum => return Err(e("not an element of a power cycle".into())),
        }
    }
    let (turbine, tp, turb_id) = turbine.ok_or_else(|| ce("the power cycle has no turbine".into()))?;
    let drive_of = |s: &str| if s == PWR_DRIVES[1] { Drive::Shaft } else { Drive::Speed };
    let pump_drive = drive_of(&pp.drive);
    let turb_drive = drive_of(&tp.drive);
    let pump_shaft = shaft_drive(cx, pc.id, &pc.name, pump_drive, pp.housing_axis, shaft_interfaces)?;
    let turb_shaft = shaft_drive(cx, turb_id, &turbine.comp, turb_drive, tp.housing_axis, shaft_interfaces)?;
    let closure = if pp.closure == CLOSURES[1] {
        LowClosure::Charge(pp.charge.max(1e-6))
    } else {
        LowClosure::Subcool(pp.subcool.max(0.0))
    };
    let nhx = hxs.len();
    let pl = PowerLoop {
        fluid: fl,
        pump,
        turbine,
        seq,
        hxs,
        receivers,
        ihx,
        closure,
        last_cond,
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
    pl.check_closures().map_err(&ce)?;
    cx.log.push(format!(
        "power cycle {} ({}): {} heat exchanger(s), turbine {} (design {:.3} kg/s, {:.2} to {:.2} bar, isentropic drop {:.1} kJ/kg), quasi-steady",
        pc.name,
        pl.fluid.name,
        nhx,
        pl.turbine.comp,
        pl.turbine.mdot_d,
        pl.turbine.p_in_d / 1e5,
        pl.turbine.p_out_d / 1e5,
        pl.turbine.dh_s_d / 1e3
    ));
    Ok(PowerRt {
        pl,
        pump_drive,
        pump_rpm: pp.rpm,
        pump_rpm_static: pp.rpm_static,
        pump_tau: pp.tau.max(0.0),
        pump_n_eff: 0.0,
        pump_shaft,
        turb_drive,
        turb_rpm: tp.rpm,
        turb_rpm_static: tp.rpm_static,
        turb_n: 0.0,
        turb_shaft,
        e_in: 0.0,
        e_turb: 0.0,
        e_pump: 0.0,
        e_out: 0.0,
        t_on: 0.0,
        t_total: 0.0,
        diagram: vec![],
        settle: vec![Settle::default(); nhx],
        warned_wet: false,
        warned_cav: false,
    })
}

impl PowerRt {
    /// Sets the speed command [rpm] of the feed pump `comp` (control blocks; 'Speed over time' drive).
    pub(super) fn set_speed(&mut self, comp: &str, rpm: f64) -> bool {
        if self.pl.pump.comp == comp && self.pump_drive == Drive::Speed {
            self.pump_rpm = FnSpec::Const { v: rpm.max(0.0) };
            return true;
        }
        if self.pl.turbine.comp == comp && self.turb_drive == Drive::Speed {
            self.turb_rpm = FnSpec::Const { v: rpm.max(0.0) };
            return true;
        }
        false
    }

    /// Whether the pump or turbine `comp` has a speed input a controller can set.
    pub(super) fn has_speed_input(&self, comp: &str) -> bool {
        (self.pl.pump.comp == comp && self.pump_drive == Drive::Speed)
            || (self.pl.turbine.comp == comp && self.turb_drive == Drive::Speed)
    }

    /// Inputs at time `t`, cycle solve, coupling to the thermal network and the shafts. `dt`: the step (None:
    /// initial state or a Static iteration).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t: f64,
        dt: Option<f64>,
        steady: bool,
        publish: bool,
        warnings: &mut Vec<String>,
        n_warn: &mut usize,
        solves: &mut usize,
    ) -> Result<(), String> {
        settle_debts(thermal.as_deref(), dt, &self.pl.hxs, &mut self.settle);
        for hx in self.pl.hxs.iter_mut() {
            hx.t_sec = match (hx.ext, thermal.as_deref()) {
                (Some(i), Some(th)) => th.ext_temp(i),
                _ => hx.t_in_fn.eval(t),
            };
            hx.fan_now = hx.fan.eval(t).max(0.0);
        }
        let cmd = match self.pump_drive {
            Drive::Shaft if steady => self.pump_rpm_static.max(0.0),
            Drive::Shaft => cx_speed(sim, self.pump_shaft),
            _ => self.pump_rpm.eval(t).max(0.0),
        };
        self.pump_n_eff = match dt {
            // start-up lag on acceleration only: a stop is immediate
            Some(h) if self.pump_tau > 0.0 && self.pump_drive != Drive::Shaft && cmd > self.pump_n_eff && cmd > 0.0 => {
                self.pump_n_eff + (cmd - self.pump_n_eff) * (1.0 - (-h / self.pump_tau).exp())
            }
            _ => cmd,
        };
        let n_turb = match self.turb_drive {
            Drive::Shaft if steady => self.turb_rpm_static.max(0.0),
            Drive::Shaft => cx_speed(sim, self.turb_shaft),
            _ => self.turb_rpm.eval(t).max(0.0),
        };
        self.pl.pump.n = self.pump_n_eff;
        // A turbine free on a shaft is evaluated at no less than 5 % of its design speed, the speed whose torque
        // stands for the stall torque below (with the velocity-ratio efficiency the torque P/ω tends to a finite
        // value as the speed goes to 0, but P itself vanishes at standstill and a stopped set would never start).
        self.turb_n = n_turb;
        self.pl.turbine.n = match self.turb_drive {
            Drive::Shaft => n_turb.max(0.05 * self.pl.turbine.n_d),
            _ => n_turb,
        };
        let mut run = self.pump_n_eff > 1.0;
        let name = self.pl.pump.comp.clone();
        if run {
            if !steady && let Some(reason) = self.pl.out_of_envelope() {
                *n_warn += 1;
                if warnings.len() < 5 {
                    warnings.push(format!("{name}: power cycle stopped at t = {t:.3} s ({reason})"));
                }
                self.pl.idle();
                self.pl.started = false;
                run = false;
            } else {
                let r = self.pl.solve();
                *solves += 1;
                let bad_solve = r > 5e-3;
                let no_lift = !steady && self.pl.p_high < 1.01 * self.pl.p_low;
                let trip = !steady
                    && (no_lift
                        || (bad_solve && (self.pl.energy_imbalance() > 0.02 || self.pl.p_high < 1.05 * self.pl.p_low)));
                if bad_solve || no_lift {
                    *n_warn += 1;
                    if warnings.len() < 5 {
                        warnings.push(format!(
                            "{name}: the power cycle did not converge at t = {t:.3} s (residual {r:.2e}, {} iterations{}{})",
                            self.pl.iterations,
                            self.pl.hint(),
                            if trip { "; stopped for this step" } else { "" }
                        ));
                    }
                }
                if trip {
                    self.pl.idle();
                    self.pl.started = false;
                    run = false;
                } else {
                    let w_p = (self.pump_n_eff * 2.0 * PI / 60.0).max(1e-9);
                    self.pl.pump.torque = self.pl.pump.p_shaft / w_p;
                    // at standstill the torque is that of the smallest speed of 5 % of the design speed (finite stall torque)
                    let w_t = (n_turb * 2.0 * PI / 60.0).max(0.05 * self.pl.turbine.n_d * 2.0 * PI / 60.0);
                    self.pl.turbine.torque = self.pl.turbine.power / w_t;
                    self.diagram = self.pl.diagram();
                    if self.pl.turbine.x_wet > 0.0
                        && !self.warned_wet
                        && let Some(o) = self.pl.turbine.outlet
                        && o.sub
                        && o.x < self.pl.turbine.x_wet
                    {
                        self.warned_wet = true;
                        *n_warn += 1;
                        if warnings.len() < 5 {
                            warnings.push(format!(
                                "{}: wet expansion at t = {t:.3} s: the outlet vapor quality is {:.3}, below {:.2} (droplet erosion of the blades); raise the inlet superheat or lower the pressure ratio",
                                self.pl.turbine.comp, o.x, self.pl.turbine.x_wet
                            ));
                        }
                    }
                    if !self.warned_cav
                        && let Some(s) = self.pl.pump.suc
                        && s.sub
                        && s.x > 0.0
                    {
                        self.warned_cav = true;
                        *n_warn += 1;
                        if warnings.len() < 5 {
                            warnings.push(format!(
                                "{name}: the pump inlet is not subcooled liquid at t = {t:.3} s (vapor quality {:.3}): cavitation; raise the condenser subcooling or the receiver",
                                s.x
                            ));
                        }
                    }
                }
            }
        } else {
            self.pl.idle();
        }
        if let Some(th) = thermal.as_deref_mut() {
            publish_heat(th, &self.pl.hxs, &mut self.settle, run, dt, publish);
        }
        let torque_on = run && !steady;
        if let Some((sid, item)) = self.pump_shaft {
            // load torque against the rotation, whichever way the shaft turns
            let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
            sim.shaft_torque_set(item, if torque_on { -sgn * self.pl.pump.torque } else { 0.0 });
        }
        if let Some((sid, item)) = self.turb_shaft {
            // driving torque along the rotation (from rest: along the positive direction)
            let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
            sim.shaft_torque_set(item, if torque_on { sgn * self.pl.turbine.torque } else { 0.0 });
        }
        if let Some(h) = dt {
            let (qi, qo) = (self.pl.q_in(), self.pl.q_out());
            let (pt, pp) = (self.pl.turbine.power, self.pl.pump.p_shaft);
            if run {
                self.e_in += qi * h;
                self.e_out += qo * h;
                self.e_turb += pt * h;
                self.e_pump += pp * h;
                self.t_on += h;
            }
            self.t_total += h;
        }
        Ok(())
    }

    /// Source / sink inlet temperatures [K]: the hottest evaporator and the coldest condenser secondary.
    fn reservoirs(&self) -> (f64, f64) {
        let hi = self.pl.hxs.iter().filter(|h| h.evap).map(|h| h.t_sec).fold(f64::NEG_INFINITY, f64::max);
        let lo = self.pl.hxs.iter().filter(|h| !h.evap).map(|h| h.t_sec).fold(f64::INFINITY, f64::min);
        (hi, lo)
    }

    /// Channel names and units, in the order of [`PowerRt::outputs`].
    pub(super) fn labels(&self, v: &mut Vec<(String, String, String)>) {
        let mut lab = |c: &str, n: &str, u: &str| v.push((c.to_string(), n.to_string(), u.to_string()));
        let pl = &self.pl;
        let c = &pl.pump.comp;
        let p_in = if self.pump_drive == Drive::Shaft { "power input (shaft)" } else { "electrical power" };
        for (n, u) in [
            ("speed", "rpm"),
            ("running", "-"),
            ("mass flow", "kg/s"),
            ("shaft power", "W"),
            (p_in, "W"),
            ("torque", "N·m"),
            ("inlet pressure", "Pa"),
            ("outlet pressure", "Pa"),
            ("pressure ratio", "-"),
            ("inlet temperature", "K"),
            ("inlet subcooling", "K"),
            ("outlet temperature", "K"),
            ("evaporating temperature", "K"),
            ("condensing temperature", "K"),
            ("net power", "W"),
            ("heat input", "W"),
            ("heat rejected", "W"),
            ("thermal efficiency", "-"),
            ("back-work ratio", "-"),
            ("Carnot efficiency (source and sink inlet)", "-"),
            ("Curzon-Ahlborn efficiency (source and sink inlet)", "-"),
            ("refrigerant in heat exchangers", "kg"),
            ("net energy", "J"),
        ] {
            lab(c, n, u);
        }
        let c = &pl.turbine.comp;
        for (n, u) in [
            ("speed", "rpm"),
            ("mass flow", "kg/s"),
            ("inlet pressure", "Pa"),
            ("outlet pressure", "Pa"),
            ("pressure ratio", "-"),
            ("inlet temperature", "K"),
            ("outlet temperature", "K"),
            ("outlet quality", "-"),
            ("isentropic efficiency", "-"),
            ("isentropic enthalpy drop", "J/kg"),
            ("shaft power", "W"),
            ("torque", "N·m"),
        ] {
            lab(c, n, u);
        }
        for hx in &pl.hxs {
            for (n, u) in [
                (if hx.evap { "heat absorbed" } else { "heat rejected" }, "W"),
                ("refrigerant outlet temperature", "K"),
                ("outlet quality", "-"),
                (if hx.evap { "outlet superheat" } else { "outlet subcooling" }, "K"),
                ("saturation temperature", "K"),
                ("secondary inlet temperature", "K"),
                ("secondary outlet temperature", "K"),
                ("refrigerant mass", "kg"),
            ] {
                lab(&hx.comp, n, u);
            }
        }
        for (c, _) in &pl.receivers {
            lab(c, "pressure", "Pa");
            lab(c, "temperature", "K");
        }
        for ix in &pl.ihx {
            lab(&ix.comp, "heat flow", "W");
        }
    }

    /// Channel values, in the order of [`PowerRt::labels`].
    pub(super) fn outputs(&self, o: &mut Vec<f64>) {
        let pl = &self.pl;
        let f = &pl.fluid;
        let (pu, tu) = (&pl.pump, &pl.turbine);
        let run = pu.mdot > 0.0;
        let t_ev = f.tsat(pl.p_high.min(f.pc));
        let t_co = f.tsat(pl.p_low);
        let (qi, qo, net) = (pl.q_in(), pl.q_out(), pl.p_net());
        let up = |b: bool| f64::from(u8::from(b));
        let (t_src, t_snk) = self.reservoirs();
        let (carnot, ca) = if run && t_src.is_finite() && t_snk.is_finite() && t_src > t_snk {
            (1.0 - t_snk / t_src, 1.0 - (t_snk / t_src).sqrt())
        } else {
            (0.0, 0.0)
        };
        let suc = pu.suc.filter(|_| run);
        let dis = pu.dis.filter(|_| run);
        o.extend([
            pu.n * up(run),
            up(run),
            pu.mdot,
            pu.p_shaft,
            if self.pump_drive == Drive::Shaft { pu.p_shaft } else { pu.p_shaft / pu.eta_motor },
            pu.torque * up(run),
            pl.p_low,
            pl.p_high,
            pl.p_high / pl.p_low.max(1.0),
            suc.map(|s| s.t).unwrap_or(t_co),
            suc.map(|s| if s.x <= 0.0 { (s.tsat_l - s.t).max(0.0) } else { -s.x * 10.0 }).unwrap_or(0.0),
            dis.map(|s| s.t).unwrap_or(t_co),
            t_ev,
            t_co,
            net,
            qi,
            qo,
            if run && qi > 1e-9 { net / qi } else { 0.0 },
            if run && tu.power > 1e-9 { pu.p_shaft / tu.power } else { 0.0 },
            carnot,
            ca,
            pl.charge,
            self.e_turb - self.e_pump,
        ]);
        let inl = tu.inlet.filter(|_| run);
        let outl = tu.outlet.filter(|_| run);
        o.extend([
            self.turb_n * up(run),
            tu.mdot,
            inl.map(|s| s.p).unwrap_or(pl.p_high),
            outl.map(|s| s.p).unwrap_or(pl.p_low),
            pl.p_high / pl.p_low.max(1.0) * up(run),
            inl.map(|s| s.t).unwrap_or(t_ev),
            outl.map(|s| s.t).unwrap_or(t_co),
            outl.map(|s| if s.sub { s.x.clamp(0.0, 1.0) } else { 1.0 }).unwrap_or(0.0),
            tu.eta_now,
            tu.dh_s,
            tu.power,
            tu.torque * up(run),
        ]);
        for hx in &pl.hxs {
            let st = hx.out;
            let t_out = st.map(|s| s.t).unwrap_or(hx.t_sec);
            let margin = match st {
                Some(s) if run => {
                    if hx.evap {
                        (s.t - s.tsat).max(0.0) * up(s.x >= 1.0)
                    } else {
                        (s.tsat_l - s.t).max(0.0) * up(s.x <= 0.0 && s.sub)
                    }
                }
                _ => 0.0,
            };
            o.extend([
                if hx.evap { hx.q } else { -hx.q },
                t_out,
                st.map(|s| {
                    if s.sub {
                        s.quality()
                    } else if s.x > 1.0 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0),
                margin,
                if hx.evap { t_ev } else { t_co },
                hx.t_sec,
                if run { hx.t_sec_out } else { hx.t_sec },
                if run { hx.mass } else { 0.0 },
            ]);
        }
        for (_, st) in &pl.receivers {
            o.push(pl.p_low);
            o.push(st.filter(|_| run).map(|s| s.t).unwrap_or(t_co));
        }
        for ix in &pl.ihx {
            o.push(if run { ix.q } else { 0.0 });
        }
    }

    /// Run metrics: energies and mean efficiency (Transient), or the operating point (Static).
    pub(super) fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let c = self.pl.pump.comp.clone();
        let mut m = |n: &str, v: f64, u: &str| {
            out.push((c.clone(), n.to_string(), if v.is_finite() { v } else { 0.0 }, u.to_string()))
        };
        if self.t_total > 0.0 {
            let net = self.e_turb - self.e_pump;
            m("net energy", net / 3.6e6, "kWh");
            m("turbine energy", self.e_turb / 3.6e6, "kWh");
            m("pump energy", self.e_pump / 3.6e6, "kWh");
            m("heat input energy", self.e_in / 3.6e6, "kWh");
            m("mean thermal efficiency", if self.e_in > 0.0 { net / self.e_in } else { 0.0 }, "-");
            m("mean back-work ratio", if self.e_turb > 0.0 { self.e_pump / self.e_turb } else { 0.0 }, "-");
            m("duty cycle", 100.0 * self.t_on / self.t_total, "%");
        } else {
            let (qi, net) = (self.pl.q_in(), self.pl.p_net());
            m("net power", net, "W");
            m("heat input", qi, "W");
            m("thermal efficiency", if qi > 1e-9 { net / qi } else { 0.0 }, "-");
            m(
                "back-work ratio",
                if self.pl.turbine.power > 1e-9 { self.pl.pump.p_shaft / self.pl.turbine.power } else { 0.0 },
                "-",
            );
            m("high pressure", self.pl.p_high / 1e5, "bar");
            m("low pressure", self.pl.p_low / 1e5, "bar");
        }
    }

    /// The p–h path of the last running state (empty before the first running step).
    pub(super) fn diagram(&self) -> &[(f64, f64)] {
        &self.diagram
    }

    /// One summary line of the loop.
    pub(super) fn summary(&self) -> String {
        let pl = &self.pl;
        let (qi, net) = (pl.q_in(), pl.p_net());
        format!(
            "\n  {} ({}, power cycle): p_low {:.3} bar, p_high {:.3} bar, ṁ {:.4} kg/s, turbine {:.0} W, pump {:.0} W, net {:.0} W, heat input {:.0} W{}",
            pl.pump.comp,
            pl.fluid.name,
            pl.p_low / 1e5,
            pl.p_high / 1e5,
            pl.pump.mdot,
            pl.turbine.power,
            pl.pump.p_shaft,
            net,
            qi,
            if qi > 1e-9 { format!(", thermal efficiency {:.1} %", 100.0 * net / qi) } else { String::new() }
        )
    }
}

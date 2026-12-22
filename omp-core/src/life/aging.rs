//! Live two-way aging feedback from life monitors (`ctl_life_battery`, `ctl_life_bearing`,
//! `ctl_life_wear`, `ctl_life_gear`) back into the monitored devices during transient runs.
//!
//! When `aging_feedback = false` (default on all monitors), [`AgingFeedbackRt::build`] produces an
//! empty runtime with zero overhead and zero effect on existing models.
//!
//! # Governing Equations
//!
//! ## Battery Electro-Thermal-Aging Feedback (`ctl_life_battery`)
//! Over each macro time step $\Delta t$ [s] with optional acceleration factor `time_accel`
//! ($\Delta t_{\text{eff}} = \text{time\_accel} \cdot \Delta t$):
//! * Midpoint cell current $I_{\text{cell}} = \overline{I}_{\text{pack}} / n_p$ [A],
//!   cell temperature $T$ [K], and cell voltage $V_{\text{cell}} = \overline{V}_{\text{pack}} / n_s$ [V].
//! * Equivalent-age fade integration (`FadeState` for Wang 2011 LiFePO4, `NmcFadeState` for
//!   Schmalstieg 2014 NMC/NCA) advances capacity loss $Q_{\text{loss}}(t)$ [%] and internal
//!   resistance rise $\Delta R_0 / R_0$ [%]:
//!   $$\text{capacity\_scale} = \operatorname{clamp}\!\left(1 - \frac{Q_{\text{loss}}}{100},\; 0.20,\; 1.0\right)$$
//!   $$\text{r\_scale} = \operatorname{clamp}\!\left(1 + \frac{\Delta R_0 / R_0}{100},\; 1.0,\; 10.0\right)$$
//!   (for Wang 2011 LiFePO4 without explicit resistance kinetics, $\Delta R_0/R_0 = 2\,Q_{\text{loss}}$).
//! * Pushing `(capacity_scale, r_scale)` into the monitored `el_battery` shrinks its effective
//!   charge capacity $Q = Q_{\text{nom}} \cdot \text{capacity\_scale}$ [C] and scales $R_0, R_k$ by
//!   `r_scale` (compounding with thermal resistance factor $\alpha(T)$), closing the two-way
//!   electro-thermal-aging loop ($R_{\text{int}}\uparrow \Rightarrow$ voltage sag $\uparrow$ and
//!   Joule heat $I^2 R_{\text{int}}\uparrow \Rightarrow T\uparrow \Rightarrow$ faster Arrhenius fade).
//!
//! ## Bearing / Gear Wear Clearance Feedback (`ctl_life_bearing`, `ctl_life_wear`, `ctl_life_gear`)
//! * `ctl_life_wear` (Archard 1953):
//!   $$\Delta h = \text{time\_accel} \cdot \frac{K}{H A} \, \overline{|F_n| \, |v_s|} \, \Delta t \quad [\text{m}]$$
//! * `ctl_life_bearing` (ISO 281 L10 damage accumulation):
//!   $$\Delta D = \text{time\_accel} \cdot \left(\frac{P_{\text{eq}}}{C}\right)^p \frac{\overline{|\text{rpm}|}\,\Delta t}{60 \cdot 10^6}, \qquad \Delta c = c_{L10} \cdot D \quad [\text{m}]$$
//! * `ctl_life_gear` (power-law fatigue/wear damage accumulation):
//!   $$\Delta D = \text{time\_accel} \cdot \left(\frac{|T_{\text{pin}}|}{T_{\text{ref}}}\right)^3 \frac{\overline{|\text{rpm}|}\,\Delta t}{60 \cdot 10^6}, \qquad \Delta c = c_{L10} \cdot D \quad [\text{m}]$$
//! * Accumulated wear clearance $\Delta c$ [m] is pushed atomically into the monitored bearing/gear
//!   clearance handle each step.

use crate::assemble::{Built, Channel, Ctx, Probe, eval_probe};
use crate::life::battery::{BATTERY_CHEMISTRIES, FadeParams, FadeState, NmcFadeState};
use crate::life::bearing::{self, BearingKind};
use crate::life::monitor::{BEARING_KINDS, T_UNITS};
use crate::life::{LifeBatteryParams, LifeBearingParams, LifeGearParams, LifeWearParams};
use crate::model::{Project, Value};
use crate::params::P;

fn split_spec(s: &str) -> Option<(&str, &str)> {
    s.split_once('|').or_else(|| s.split_once(" / ")).map(|(a, b)| (a.trim(), b.trim()))
}

fn find_ch(channels: &[Channel], spec: &str) -> Option<(usize, String)> {
    let spec = spec.trim();
    if spec.is_empty() {
        return None;
    }
    if let Some((c, n)) = split_spec(spec) {
        if let Some(i) = channels.iter().position(|ch| ch.comp.trim().eq_ignore_ascii_case(c) && ch.name.trim().eq_ignore_ascii_case(n)) {
            return Some((i, channels[i].unit.clone()));
        }
        let nl = n.to_lowercase();
        let cands: Vec<usize> = channels
            .iter()
            .enumerate()
            .filter(|(_, ch)| ch.comp.trim().eq_ignore_ascii_case(c) && ch.name.to_lowercase().starts_with(&nl))
            .map(|(i, _)| i)
            .collect();
        if cands.len() == 1 {
            return Some((cands[0], channels[cands[0]].unit.clone()));
        }
        let cands2: Vec<usize> = channels
            .iter()
            .enumerate()
            .filter(|(_, ch)| ch.comp.trim().eq_ignore_ascii_case(c) && ch.name.to_lowercase().contains(&nl))
            .map(|(i, _)| i)
            .collect();
        if cands2.len() == 1 {
            return Some((cands2[0], channels[cands2[0]].unit.clone()));
        }
    }
    None
}

fn infer_target(explicit: &str, meas_spec: &str) -> String {
    let t = explicit.trim();
    if !t.is_empty() {
        return t.to_string();
    }
    split_spec(meas_spec).map(|(c, _)| c.to_string()).unwrap_or_default()
}

fn scalar_to_kelvin(val: f64, ch_unit: &str, setting: &str) -> f64 {
    let celsius = if setting == T_UNITS[2] {
        true
    } else if setting == T_UNITS[1] {
        false
    } else {
        let u = ch_unit.trim();
        u.contains("°C") || u.eq_ignore_ascii_case("degc") || u.eq_ignore_ascii_case("c")
    };
    if celsius { val + 273.15 } else { val }
}

/// Live online battery aging feedback instance (`ctl_life_battery` with `aging_feedback = true`).
#[derive(Clone, Debug)]
struct BatteryAgingFb {
    comp: String,
    target_comp: String,
    meas: String,
    t_meas: String,
    t_unit: String,
    t_cell_k: f64,
    v_meas: String,
    v_cal: f64,
    t_skip: f64,
    time_accel: f64,
    is_nmc: bool,
    fp: FadeParams,
    /// Pack series/parallel counts of target `el_battery` (1, 1 if unknown) for pack→cell conversion.
    ns: f64,
    np: f64,
    /// Resolved channel indices and units: `(idx, unit)`.
    ch_i: Option<(usize, String)>,
    ch_t: Option<(usize, String)>,
    ch_v: Option<(usize, String)>,
    channels_resolved: bool,
    /// Fade integrators.
    lfp: FadeState,
    nmc: NmcFadeState,
    /// Previous sample for midpoint integration.
    t_prev: Option<f64>,
    i_prev: f64,
    tk_prev: f64,
    v_prev: f64,
    /// Effective running DOD estimate for NMC cycle slope.
    soc_cur: f64,
    soc_min: f64,
    soc_max: f64,
    soc0: f64,
    /// Output channel Chrono function ids: `[cap_scale, r_scale, q_loss_pct, r_rise_pct]`.
    fns: [i32; 4],
}

impl BatteryAgingFb {
    fn reset_state(&mut self) {
        self.lfp = FadeState::default();
        self.nmc = NmcFadeState::default();
        self.t_prev = None;
        self.i_prev = 0.0;
        self.tk_prev = self.t_cell_k;
        self.v_prev = self.v_cal;
        self.soc_cur = self.soc0;
        self.soc_min = self.soc0;
        self.soc_max = self.soc0;
    }

    fn current_scales(&self) -> (f64, f64, f64, f64) {
        let (q_loss_pct, r_rise_pct) = if self.is_nmc {
            (self.nmc.loss(), self.nmc.resistance_rise_pct())
        } else {
            let ql = self.lfp.loss();
            // Empirical SEI resistance rise coupling for LiFePO4 (2× fractional capacity loss).
            (ql, 2.0 * ql)
        };
        let cap_scale = (1.0 - q_loss_pct / 100.0).clamp(0.20, 1.0);
        let r_scale = (1.0 + r_rise_pct / 100.0).clamp(1.0, 10.0);
        (cap_scale, r_scale, q_loss_pct, r_rise_pct)
    }
}

/// Wear law variant for live clearance feedback (`ctl_life_bearing`, `ctl_life_wear`, `ctl_life_gear`).
#[derive(Clone, Debug)]
enum WearLaw {
    Bearing {
        kind: BearingKind,
        c_dyn: f64,
        x_fac: f64,
        y_fac: f64,
        rpm_const: f64,
        clearance_at_l10: f64,
    },
    Archard {
        k_over_ha: f64,
        v_const: f64,
        wear_limit_m: f64,
    },
    Gear {
        t_ref_nm: f64,
        rpm_const: f64,
        clearance_at_l10: f64,
    },
}

/// Live online wear/clearance feedback instance (`ctl_life_bearing`, `ctl_life_wear`, `ctl_life_gear`).
#[derive(Clone, Debug)]
struct WearAgingFb {
    comp: String,
    target_comp: String,
    meas: String,
    scale: f64,
    offset: f64,
    aux_meas: String,
    aux_scale: f64,
    speed_meas: String,
    speed_scale: f64,
    t_skip: f64,
    time_accel: f64,
    law: WearLaw,
    ch_main: Option<usize>,
    ch_aux: Option<usize>,
    ch_speed: Option<usize>,
    channels_resolved: bool,
    t_prev: Option<f64>,
    main_prev: f64,
    aux_prev: f64,
    speed_prev: f64,
    damage: f64,
    clearance_delta: f64,
    /// Output channel Chrono function ids: `[clearance_delta_m, damage]`.
    fns: [i32; 2],
}

impl WearAgingFb {
    fn reset_state(&mut self) {
        self.t_prev = None;
        self.main_prev = 0.0;
        self.aux_prev = 0.0;
        self.speed_prev = 0.0;
        self.damage = 0.0;
        self.clearance_delta = 0.0;
    }
}

/// Runtime manager for all active live aging feedback monitors (`aging_feedback = true`).
#[derive(Clone, Debug, Default)]
pub struct AgingFeedbackRt {
    batteries: Vec<BatteryAgingFb>,
    wears: Vec<WearAgingFb>,
}

impl AgingFeedbackRt {
    pub fn is_empty(&self) -> bool {
        self.batteries.is_empty() && self.wears.is_empty()
    }

    pub fn reset_state(&mut self) {
        for b in &mut self.batteries {
            b.reset_state();
        }
        for w in &mut self.wears {
            w.reset_state();
        }
    }

    /// Scans `project` for life monitors with `aging_feedback = true` and registers their live
    /// feedback channels.
    pub(crate) fn build(cx: &mut Ctx, project: &Project, case: usize) -> Result<Self, String> {
        let mut rt = AgingFeedbackRt::default();
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "ctl_life_battery" => {
                    let bp = LifeBatteryParams::try_read(&p)?;
                    if !bp.aging_feedback {
                        continue;
                    }
                    let target_comp = infer_target(&bp.target_comp, &bp.meas);
                    if target_comp.is_empty() {
                        return Err(format!(
                            "{}: aging_feedback enabled but no target battery could be inferred (set 'target_comp' or 'meas')",
                            c.name
                        ));
                    }
                    // Look up pack ns/np from the target el_battery component if present.
                    let (ns, np) = project
                        .components
                        .iter()
                        .find(|x| x.kind == "el_battery" && x.name.eq_ignore_ascii_case(&target_comp))
                        .map(|bat| {
                            let bp_bat = P { comp: bat, project, case };
                            let ns = bp_bat.num("ns").unwrap_or(1.0).round().max(1.0);
                            let np = bp_bat.num("np").unwrap_or(1.0).round().max(1.0);
                            (ns, np)
                        })
                        .unwrap_or((1.0, 1.0));
                    let mut fp = FadeParams::new(bp.cap_ah.max(1e-6));
                    fp.cycle_scale = bp.cycle_scale.max(0.0);
                    fp.cal_scale = bp.cal_scale.max(0.0);
                    fp.calendar = bp.calendar;
                    let is_nmc = bp.chemistry == BATTERY_CHEMISTRIES[1];
                    let fns = [
                        cx.sim.function(0, &[1.0])?,
                        cx.sim.function(0, &[1.0])?,
                        cx.sim.function(0, &[0.0])?,
                        cx.sim.function(0, &[0.0])?,
                    ];
                    cx.ch(&c.name, "live capacity scale", "-", Probe::Func(fns[0], 1.0));
                    cx.ch(&c.name, "live resistance scale", "-", Probe::Func(fns[1], 1.0));
                    cx.ch(&c.name, "live capacity loss", "%", Probe::Func(fns[2], 1.0));
                    cx.ch(&c.name, "live resistance rise", "%", Probe::Func(fns[3], 1.0));
                    let soc0 = bp.soc0.clamp(0.0, 1.0);
                    rt.batteries.push(BatteryAgingFb {
                        comp: c.name.clone(),
                        target_comp,
                        meas: bp.meas,
                        t_meas: bp.t_meas,
                        t_unit: bp.t_unit,
                        t_cell_k: bp.t_cell + 273.15,
                        v_meas: bp.v_meas,
                        v_cal: bp.v_cal,
                        t_skip: bp.t_skip.max(0.0),
                        time_accel: bp.time_accel.max(0.0),
                        is_nmc,
                        fp,
                        ns,
                        np,
                        ch_i: None,
                        ch_t: None,
                        ch_v: None,
                        channels_resolved: false,
                        lfp: FadeState::default(),
                        nmc: NmcFadeState::default(),
                        t_prev: None,
                        i_prev: 0.0,
                        tk_prev: bp.t_cell + 273.15,
                        v_prev: bp.v_cal,
                        soc_cur: soc0,
                        soc_min: soc0,
                        soc_max: soc0,
                        soc0,
                        fns,
                    });
                }
                "ctl_life_bearing" => {
                    let bp = LifeBearingParams::try_read(&p)?;
                    if !bp.aging_feedback {
                        continue;
                    }
                    let target_comp = infer_target(&bp.target_comp, &bp.meas);
                    if target_comp.is_empty() {
                        return Err(format!(
                            "{}: aging_feedback enabled but no target bearing could be inferred",
                            c.name
                        ));
                    }
                    let kind =
                        if bp.bearing_type == BEARING_KINDS[1] { BearingKind::Roller } else { BearingKind::Ball };
                    let fns = [cx.sim.function(0, &[0.0])?, cx.sim.function(0, &[0.0])?];
                    cx.ch(&c.name, "live wear clearance", "m", Probe::Func(fns[0], 1.0));
                    cx.ch(&c.name, "live wear damage", "-", Probe::Func(fns[1], 1.0));
                    rt.wears.push(WearAgingFb {
                        comp: c.name.clone(),
                        target_comp,
                        meas: bp.meas,
                        scale: bp.scale,
                        offset: bp.offset,
                        aux_meas: bp.ax_meas,
                        aux_scale: bp.ax_scale,
                        speed_meas: bp.speed_meas,
                        speed_scale: bp.speed_scale,
                        t_skip: bp.t_skip.max(0.0),
                        time_accel: bp.time_accel.max(0.0),
                        law: WearLaw::Bearing {
                            kind,
                            c_dyn: bp.c_dyn.max(1e-6),
                            x_fac: bp.x_fac,
                            y_fac: bp.y_fac,
                            rpm_const: bp.rpm.abs(),
                            clearance_at_l10: bp.clearance_at_l10.max(0.0),
                        },
                        ch_main: None,
                        ch_aux: None,
                        ch_speed: None,
                        channels_resolved: false,
                        t_prev: None,
                        main_prev: 0.0,
                        aux_prev: 0.0,
                        speed_prev: bp.rpm.abs(),
                        damage: 0.0,
                        clearance_delta: 0.0,
                        fns,
                    });
                }
                "ctl_life_wear" => {
                    let wp = LifeWearParams::try_read(&p)?;
                    if !wp.aging_feedback {
                        continue;
                    }
                    let target_comp = infer_target(&wp.target_comp, &wp.meas);
                    if target_comp.is_empty() {
                        return Err(format!(
                            "{}: aging_feedback enabled but no target component could be inferred",
                            c.name
                        ));
                    }
                    let k_over_ha =
                        wp.archard_k.max(0.0) / (wp.hardness_pa.max(1.0) * wp.contact_area_m2.max(1e-12));
                    let fns = [cx.sim.function(0, &[0.0])?, cx.sim.function(0, &[0.0])?];
                    cx.ch(&c.name, "live wear clearance", "m", Probe::Func(fns[0], 1.0));
                    cx.ch(&c.name, "live wear damage", "-", Probe::Func(fns[1], 1.0));
                    rt.wears.push(WearAgingFb {
                        comp: c.name.clone(),
                        target_comp,
                        meas: wp.meas,
                        scale: wp.scale,
                        offset: wp.offset,
                        aux_meas: String::new(),
                        aux_scale: 1.0,
                        speed_meas: wp.vel_meas,
                        speed_scale: wp.vel_scale,
                        t_skip: wp.t_skip.max(0.0),
                        time_accel: wp.time_accel.max(0.0),
                        law: WearLaw::Archard {
                            k_over_ha,
                            v_const: wp.v_const.abs(),
                            wear_limit_m: wp.wear_limit_m.max(1e-12),
                        },
                        ch_main: None,
                        ch_aux: None,
                        ch_speed: None,
                        channels_resolved: false,
                        t_prev: None,
                        main_prev: 0.0,
                        aux_prev: 0.0,
                        speed_prev: wp.v_const.abs(),
                        damage: 0.0,
                        clearance_delta: 0.0,
                        fns,
                    });
                }
                "ctl_life_gear" => {
                    let gp = LifeGearParams::try_read(&p)?;
                    if !gp.aging_feedback {
                        continue;
                    }
                    let target_comp = infer_target(&gp.target_comp, &gp.meas);
                    if target_comp.is_empty() {
                        return Err(format!(
                            "{}: aging_feedback enabled but no target component could be inferred",
                            c.name
                        ));
                    }
                    // Reference rated torque ~100 N·m scaled by face width & module for L10 wear proxy
                    let t_ref_nm = (gp.mn_mm.max(0.5) * gp.face_width_mm.max(2.0) * 2.0).max(10.0);
                    let fns = [cx.sim.function(0, &[0.0])?, cx.sim.function(0, &[0.0])?];
                    cx.ch(&c.name, "live wear clearance", "m", Probe::Func(fns[0], 1.0));
                    cx.ch(&c.name, "live wear damage", "-", Probe::Func(fns[1], 1.0));
                    rt.wears.push(WearAgingFb {
                        comp: c.name.clone(),
                        target_comp,
                        meas: gp.meas,
                        scale: gp.torque_scale,
                        offset: 0.0,
                        aux_meas: String::new(),
                        aux_scale: 1.0,
                        speed_meas: gp.speed_meas,
                        speed_scale: gp.speed_scale,
                        t_skip: gp.t_skip.max(0.0),
                        time_accel: gp.time_accel.max(0.0),
                        law: WearLaw::Gear {
                            t_ref_nm,
                            rpm_const: gp.rpm.abs(),
                            clearance_at_l10: gp.clearance_at_l10.max(0.0),
                        },
                        ch_main: None,
                        ch_aux: None,
                        ch_speed: None,
                        channels_resolved: false,
                        t_prev: None,
                        main_prev: 0.0,
                        aux_prev: 0.0,
                        speed_prev: gp.rpm.abs(),
                        damage: 0.0,
                        clearance_delta: 0.0,
                        fns,
                    });
                }
                _ => {}
            }
        }
        // Silence unused import warning when Value is not needed directly
        let _ = Value::Bool(false);
        Ok(rt)
    }

    /// Advances all active aging feedback monitors to time `t` [s] and pushes updated capacity,
    /// internal resistance, and wear clearance values back into the live devices.
    pub(crate) fn step(&mut self, b: &mut Built, t: f64) -> Result<(), String> {
        if self.is_empty() {
            return Ok(());
        }
        // Lazily resolve channel indices on first step (after all domain channels exist).
        for fb in &mut self.batteries {
            if !fb.channels_resolved {
                fb.ch_i = find_ch(&b.channels, &fb.meas);
                if fb.ch_i.is_none() && !fb.meas.trim().is_empty() {
                    return Err(format!("{}: current channel '{}' not found", fb.comp, fb.meas));
                }
                if !fb.t_meas.trim().is_empty() {
                    fb.ch_t = find_ch(&b.channels, &fb.t_meas);
                }
                if !fb.v_meas.trim().is_empty() {
                    fb.ch_v = find_ch(&b.channels, &fb.v_meas);
                }
                fb.channels_resolved = true;
            }
        }
        for fb in &mut self.wears {
            if !fb.channels_resolved {
                fb.ch_main = find_ch(&b.channels, &fb.meas).map(|x| x.0);
                if fb.ch_main.is_none() && !fb.meas.trim().is_empty() {
                    return Err(format!("{}: load/force channel '{}' not found", fb.comp, fb.meas));
                }
                if !fb.aux_meas.trim().is_empty() {
                    fb.ch_aux = find_ch(&b.channels, &fb.aux_meas).map(|x| x.0);
                }
                if !fb.speed_meas.trim().is_empty() {
                    fb.ch_speed = find_ch(&b.channels, &fb.speed_meas).map(|x| x.0);
                }
                fb.channels_resolved = true;
            }
        }

        // Sample measured channels without conflicting borrows
        let mut bat_samples: Vec<(f64, f64, f64)> = Vec::with_capacity(self.batteries.len());
        let mut wear_samples: Vec<(f64, f64, f64)> = Vec::with_capacity(self.wears.len());
        {
            let Built { sim, channels, domains, .. } = b;
            let mut cache = domains.eval_cache(Default::default());
            for fb in &self.batteries {
                let i_pack = fb
                    .ch_i
                    .as_ref()
                    .map(|(ci, _)| eval_probe(sim, &mut cache, &channels[*ci].probe))
                    .unwrap_or(0.0);
                let i_cell = if i_pack.is_finite() { i_pack / fb.np } else { 0.0 };
                let tk = match &fb.ch_t {
                    Some((ci, u)) => {
                        let raw = eval_probe(sim, &mut cache, &channels[*ci].probe);
                        if raw.is_finite() { scalar_to_kelvin(raw, u, &fb.t_unit) } else { fb.t_cell_k }
                    }
                    None => fb.t_cell_k,
                };
                let v_cell = match &fb.ch_v {
                    Some((ci, _)) => {
                        let raw = eval_probe(sim, &mut cache, &channels[*ci].probe);
                        if raw.is_finite() && raw > 0.0 { raw / fb.ns } else { fb.v_cal }
                    }
                    None => fb.v_cal,
                };
                bat_samples.push((i_cell, tk, v_cell));
            }
            for fb in &self.wears {
                let m_raw = fb
                    .ch_main
                    .map(|ci| eval_probe(sim, &mut cache, &channels[ci].probe))
                    .unwrap_or(0.0);
                let main_v = if m_raw.is_finite() { m_raw * fb.scale + fb.offset } else { 0.0 };
                let aux_v = fb
                    .ch_aux
                    .map(|ci| {
                        let r = eval_probe(sim, &mut cache, &channels[ci].probe);
                        if r.is_finite() { r * fb.aux_scale } else { 0.0 }
                    })
                    .unwrap_or(0.0);
                let sp_v = match fb.ch_speed {
                    Some(ci) => {
                        let r = eval_probe(sim, &mut cache, &channels[ci].probe);
                        if r.is_finite() { r.abs() * fb.speed_scale } else { 0.0 }
                    }
                    None => match fb.law {
                        WearLaw::Bearing { rpm_const, .. } | WearLaw::Gear { rpm_const, .. } => rpm_const,
                        WearLaw::Archard { v_const, .. } => v_const,
                    },
                };
                wear_samples.push((main_v, aux_v, sp_v));
            }
        }

        // Advance battery fade models and push (capacity_scale, r_scale) into el_battery
        let mut bat_pushes: Vec<(String, f64, f64)> = Vec::with_capacity(self.batteries.len());
        let mut fn_updates: Vec<(i32, f64)> = Vec::new();
        for (fb, (i_cell, tk, v_cell)) in self.batteries.iter_mut().zip(bat_samples) {
            if let Some(tp) = fb.t_prev {
                let dt = (t - tp).max(0.0);
                if dt > 0.0 && t >= fb.t_skip && fb.time_accel > 0.0 {
                    let i_mid = 0.5 * (fb.i_prev + i_cell);
                    let tk_mid = 0.5 * (fb.tk_prev + tk);
                    let v_mid = 0.5 * (fb.v_prev + v_cell);
                    // Track SOC excursion on unaccelerated time for DOD estimate
                    fb.soc_cur = (fb.soc_cur - i_mid * dt / (3600.0 * fb.fp.cap_ah)).clamp(0.0, 1.0);
                    fb.soc_min = fb.soc_min.min(fb.soc_cur);
                    fb.soc_max = fb.soc_max.max(fb.soc_cur);
                    let dod = (fb.soc_max - fb.soc_min).clamp(0.05, 1.0);
                    let dt_eff = dt * fb.time_accel;
                    if fb.is_nmc {
                        fb.nmc.step(&fb.fp, i_mid, tk_mid, v_mid, dod, dt_eff);
                    } else {
                        fb.lfp.step(&fb.fp, i_mid, tk_mid, v_mid, dt_eff);
                    }
                }
            }
            fb.t_prev = Some(t);
            fb.i_prev = i_cell;
            fb.tk_prev = tk;
            fb.v_prev = v_cell;
            let (cap_scale, r_scale, q_loss_pct, r_rise_pct) = fb.current_scales();
            bat_pushes.push((fb.target_comp.clone(), cap_scale, r_scale));
            fn_updates.push((fb.fns[0], cap_scale));
            fn_updates.push((fb.fns[1], r_scale));
            fn_updates.push((fb.fns[2], q_loss_pct));
            fn_updates.push((fb.fns[3], r_rise_pct));
        }

        // Advance wear/clearance models and push clearance_delta into bearing/gear handles
        let mut wear_pushes: Vec<(String, f64, bool)> = Vec::with_capacity(self.wears.len());
        for (fb, (main_v, aux_v, sp_v)) in self.wears.iter_mut().zip(wear_samples) {
            if let Some(tp) = fb.t_prev {
                let dt = (t - tp).max(0.0);
                if dt > 0.0 && t >= fb.t_skip && fb.time_accel > 0.0 {
                    let m_mid = 0.5 * (fb.main_prev + main_v);
                    let a_mid = 0.5 * (fb.aux_prev + aux_v);
                    let s_mid = 0.5 * (fb.speed_prev + sp_v).abs();
                    let dt_eff = dt * fb.time_accel;
                    match fb.law {
                        WearLaw::Bearing { kind, c_dyn, x_fac, y_fac, clearance_at_l10, .. } => {
                            let peq = bearing::equivalent_load(m_mid, a_mid, x_fac, y_fac);
                            let revs = s_mid * dt_eff / 60.0;
                            let dd = (peq / c_dyn).powf(kind.p()) * (revs / 1.0e6);
                            fb.damage += dd.max(0.0);
                            fb.clearance_delta = clearance_at_l10 * fb.damage;
                        }
                        WearLaw::Archard { k_over_ha, wear_limit_m, .. } => {
                            let dh = k_over_ha * m_mid.abs() * s_mid * dt_eff;
                            fb.clearance_delta += dh.max(0.0);
                            fb.damage = fb.clearance_delta / wear_limit_m;
                        }
                        WearLaw::Gear { t_ref_nm, clearance_at_l10, .. } => {
                            let revs = s_mid * dt_eff / 60.0;
                            let dd = (m_mid.abs() / t_ref_nm).powi(3) * (revs / 1.0e6);
                            fb.damage += dd.max(0.0);
                            fb.clearance_delta = clearance_at_l10 * fb.damage;
                        }
                    }
                }
            }
            fb.t_prev = Some(t);
            fb.main_prev = main_v;
            fb.aux_prev = aux_v;
            fb.speed_prev = sp_v;
            let is_gear = matches!(fb.law, WearLaw::Gear { .. });
            wear_pushes.push((fb.target_comp.clone(), fb.clearance_delta, is_gear));
            fn_updates.push((fb.fns[0], fb.clearance_delta));
            fn_updates.push((fb.fns[1], fb.damage));
        }

        // Apply device updates
        if !bat_pushes.is_empty()
            && let Some(circ) = b.circuit_mut()
        {
            for (comp, cap_scale, r_scale) in bat_pushes {
                circ.set_battery_aging(&comp, cap_scale, r_scale);
            }
        }
        for (comp, delta_m, is_gear) in wear_pushes {
            if is_gear {
                if !b.set_gear_backlash_delta(&comp, delta_m) {
                    b.set_bearing_clearance_delta(&comp, delta_m);
                }
            } else {
                b.set_bearing_clearance_delta(&comp, delta_m);
            }
        }
        for (fid, val) in fn_updates {
            b.sim.function_set_const(fid, val);
        }
        Ok(())
    }
}
